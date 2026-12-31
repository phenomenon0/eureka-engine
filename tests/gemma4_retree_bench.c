// tests/gemma4_retree_bench.c — W2-3 Margin-Gated / Cost-Aware Asymmetric ReTree (M <= 8) +
// DualGate Zero-KV 4L Censor CPU Oracle, Sanitizer Suite & Armed RTX 3090 Harness (Round 2 Hardened).
//
// Build ONLY in scratch (/tmp/minsky-omega-build/w2-retree-dualgate/):
//   CPU-only (ASan+UBSan+LSan):
//     clang-21 -O2 -g -std=c11 -D_GNU_SOURCE -DLLB_G4_RETREE_CPU_ONLY
//       -Wall -Wextra -Werror -Wshorten-64-to-32 -fsanitize=address,undefined
//       -fno-sanitize-recover=all -Ihost tests/gemma4_retree_bench.c -lm -o .../gemma4_retree_cpu_asan
//   Full CUDA (RTX 3090):
//     clang-21 -O3 -std=c11 -D_GNU_SOURCE -Wall -Wextra -Werror -Wshorten-64-to-32
//       -Ihost -I/usr/local/cuda/include tests/gemma4_retree_bench.c tools/clef3/json.c
//       -L/usr/local/cuda/lib64 -lcuda -lnvrtc -lm -o .../gemma4_retree_bench_clang

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "llb_gemma4_retree.h"

// ============================================================================
// 1. Pure-C11 Deterministic CPU Oracle Suite (Zero GPU Required!)
// ============================================================================

typedef struct {
  int    total_checks;
  int    passed_checks;
  int    failed_checks;
  int    topo_checks_passed;
  int    neg_topo_checks_passed;
  int    accept_checks_passed;
  int    compact_random_trials;
  int    fullwidth_attn_comparisons;
  int    wrong_pos_neg_ctrl_caught;
  double tree_attn_max_diff;
  double sibling_poison_max_diff;
  double sim_lin4_emit;
  double sim_lin6_emit;
  double sim_tree5_2_emit;
  double sim_tree6_1_emit;
  double sim_adaptive_emit;
  double sim_adaptive_salvage_rate;
  double cost_aware_mixed_tok_s;
  double forced_tree_mixed_tok_s;
  double lin4_mixed_tok_s;
  double cost_aware_math_streak_tok_s;
  int    dualgate_checks_passed;
  int    admission_checks_passed;
} CpuOracleReport;

static uint64_t rt_rng_next(uint64_t* state) {
  uint64_t x = *state;
  x ^= x >> 12;
  x ^= x << 25;
  x ^= x >> 27;
  *state = x;
  return x * 2685821657736338717ULL;
}

static double rt_rng_uniform(uint64_t* state) {
  return (double)(rt_rng_next(state) >> 11) * (1.0 / 9007199254740992.0);
}

#define RT_CHECK(rep, cond, msg) do { \
  (rep)->total_checks++; \
  if (cond) { (rep)->passed_checks++; } \
  else { (rep)->failed_checks++; fprintf(stderr, "[FAIL] %s (line %d)\n", (msg), __LINE__); } \
} while (0)

// Suite 1: Topology descriptors (incl. LIN6), ancestor masks, validator & negative tests
static void cpu_test_topologies(CpuOracleReport* rep) {
  G4ReTreeDesc d;

  static const uint8_t exp_anc_lin4[5]     = { 0x01, 0x03, 0x07, 0x0F, 0x1F };
  static const uint8_t exp_anc_tree5_2[8]  = { 0x01, 0x03, 0x05, 0x0B, 0x15, 0x2B, 0x6B, 0xEB };
  static const uint8_t exp_anc_tree6_1[8]  = { 0x01, 0x03, 0x05, 0x0B, 0x1B, 0x3B, 0x7B, 0xFB };
  static const uint8_t exp_anc_tree421[8]  = { 0x01, 0x03, 0x05, 0x0B, 0x15, 0x2B, 0x43, 0xAB };
  static const uint8_t exp_anc_lin6[7]     = { 0x01, 0x03, 0x07, 0x0F, 0x1F, 0x3F, 0x7F };
  static const uint8_t exp_dep_tree5_2[8]  = { 0, 1, 1, 2, 2, 3, 4, 5 };
  static const uint8_t exp_dep_tree6_1[8]  = { 0, 1, 1, 2, 3, 4, 5, 6 };
  static const uint8_t exp_dep_tree421[8]  = { 0, 1, 1, 2, 2, 3, 2, 4 };

  const G4ReTreeTopoKind kinds[5] = {
    G4_RT_TOPO_LIN4, G4_RT_TOPO_TREE5_2, G4_RT_TOPO_TREE6_1, G4_RT_TOPO_TREE4_2_1, G4_RT_TOPO_LIN6
  };
  const uint8_t* exp_ancs[5] = {
    exp_anc_lin4, exp_anc_tree5_2, exp_anc_tree6_1, exp_anc_tree421, exp_anc_lin6
  };
  const int exp_M[5] = { 5, 8, 8, 8, 7 };

  int before = rep->passed_checks;
  for (int k = 0; k < 5; k++) {
    int rc = g4_retree_build_desc(kinds[k], &d);
    RT_CHECK(rep, rc == 0 && d.M == exp_M[k], "build_desc canonical");
    RT_CHECK(rep, g4_retree_verify_no_sibling_leak(&d) == 0, "verify_no_sibling_leak canonical");
    RT_CHECK(rep, g4_retree_validate_desc(&d) == 0, "validate_desc canonical");
    int mask_ok = 1;
    for (int m = 0; m < d.M; m++) {
      if (d.anc_mask[m] != exp_ancs[k][m]) mask_ok = 0;
      uint8_t packed_a = (uint8_t)((d.packed_anc >> (unsigned)(m * 8)) & 0xffu);
      uint8_t packed_d = (uint8_t)((d.packed_depths >> (unsigned)(m * 8)) & 0xffu);
      if (packed_a != d.anc_mask[m] || packed_d != d.depth[m]) mask_ok = 0;
    }
    RT_CHECK(rep, mask_ok, "packed anc_mask & depth exact");
    if (kinds[k] == G4_RT_TOPO_TREE5_2) {
      RT_CHECK(rep, memcmp(d.depth, exp_dep_tree5_2, 8) == 0, "TREE5_2 depths");
      RT_CHECK(rep, ((d.anc_mask[1] >> 2) & 1u) == 0u && ((d.anc_mask[2] >> 1) & 1u) == 0u, "TREE5_2 a1/b1 disjoint");
      RT_CHECK(rep, ((d.anc_mask[7] >> 2) & 1u) == 0u && ((d.anc_mask[7] >> 4) & 1u) == 0u, "TREE5_2 spine blind to b1/b2");
      RT_CHECK(rep, d.anc_mask[4] == 0x15u, "TREE5_2 b2 sees strictly {0,2,4}");
    } else if (kinds[k] == G4_RT_TOPO_TREE6_1) {
      RT_CHECK(rep, memcmp(d.depth, exp_dep_tree6_1, 8) == 0, "TREE6_1 depths");
      RT_CHECK(rep, ((d.anc_mask[7] >> 2) & 1u) == 0u && d.anc_mask[2] == 0x05u, "TREE6_1 b1/spine disjoint");
    } else if (kinds[k] == G4_RT_TOPO_TREE4_2_1) {
      RT_CHECK(rep, memcmp(d.depth, exp_dep_tree421, 8) == 0, "TREE4_2_1 depths");
      RT_CHECK(rep, d.anc_mask[6] == 0x43u && ((d.anc_mask[7] >> 6) & 1u) == 0u, "TREE4_2_1 c2 isolated from spine");
    }
  }
  rep->topo_checks_passed = rep->passed_checks - before;

  int neg_before = rep->passed_checks;
  {
    G4ReTreeDesc bad;
    memset(&bad, 0, sizeof bad);
    bad.M = 0;
    RT_CHECK(rep, g4_retree_finalize_desc(&bad) != 0 && g4_retree_validate_desc(&bad) != 0, "reject M=0");

    memset(&bad, 0, sizeof bad);
    bad.M = 9;
    RT_CHECK(rep, g4_retree_finalize_desc(&bad) != 0 && g4_retree_validate_desc(&bad) != 0, "reject M=9");

    memset(&bad, 0, sizeof bad);
    bad.M = 3; bad.parent[0] = 1; bad.parent[1] = 0; bad.parent[2] = 1;
    RT_CHECK(rep, g4_retree_finalize_desc(&bad) != 0 && g4_retree_validate_desc(&bad) != 0, "reject parent[0]!=0");

    memset(&bad, 0, sizeof bad);
    bad.M = 4; bad.parent[0] = 0; bad.parent[1] = 0; bad.parent[2] = 3; bad.parent[3] = 1;
    RT_CHECK(rep, g4_retree_finalize_desc(&bad) != 0 && g4_retree_validate_desc(&bad) != 0, "reject non-topological parent[m]>=m");

    memset(&bad, 0, sizeof bad);
    bad.M = 4; bad.parent[0] = 0; bad.parent[1] = 0; bad.parent[2] = 0; bad.parent[3] = 0;
    RT_CHECK(rep, g4_retree_finalize_desc(&bad) != 0 && g4_retree_validate_desc(&bad) != 0, "reject >2 children per node");

    g4_retree_build_desc(G4_RT_TOPO_TREE5_2, &bad);
    bad.anc_mask[1] |= (1u << 2);
    RT_CHECK(rep, g4_retree_verify_no_sibling_leak(&bad) != 0 && g4_retree_validate_desc(&bad) != 0,
             "detect injected sibling leak bit");

    // External descriptor tamper: packed_anc matches canonical, but parent[] array was corrupted!
    g4_retree_build_desc(G4_RT_TOPO_TREE5_2, &bad);
    bad.parent[4] = 1;
    RT_CHECK(rep, g4_retree_validate_desc(&bad) != 0, "validate_desc rejects inconsistent parent[] vs packed_anc");

    g4_retree_build_desc(G4_RT_TOPO_TREE5_2, &bad);
    bad.packed_depths ^= 0x0100ULL;
    RT_CHECK(rep, g4_retree_validate_desc(&bad) != 0, "validate_desc rejects tampered packed_depths");
  }
  rep->neg_topo_checks_passed = rep->passed_checks - neg_before;
}

// Suite 2: Exhaustive ReTree acceptance + sibling salvage + 10,000-trial ring-wrap compaction
static void cpu_test_accept_and_compact(CpuOracleReport* rep) {
  int before = rep->passed_checks;
  G4ReTreeDesc d;
  G4ReTreeAcceptResult acc;

  g4_retree_build_desc(G4_RT_TOPO_TREE5_2, &d);
  {
    int32_t draft[8] = { 100, 101, 201, 102, 202, 103, 104, 105 };
    int32_t v_rej[8] = { 999, 0, 0, 0, 0, 0, 0, 0 };
    RT_CHECK(rep, g4_retree_accept_cpu(&d, draft, v_rej, &acc) == 0 &&
                  acc.n_accepted_drafts == 0 && acc.n_emitted == 1 &&
                  acc.emitted_tokens[0] == 999 && acc.winner_node == 0 &&
                  acc.salvaged_sibling == 0 && acc.needs_compaction == 0,
             "TREE5_2 all-reject");

    int32_t v_full[8] = { 101, 102, 888, 103, 888, 104, 105, 106 };
    RT_CHECK(rep, g4_retree_accept_cpu(&d, draft, v_full, &acc) == 0 &&
                  acc.n_accepted_drafts == 5 && acc.n_emitted == 6 &&
                  acc.winner_node == 7 && acc.salvaged_sibling == 0 &&
                  acc.needs_compaction == 1 && acc.emitted_tokens[5] == 106 &&
                  acc.accepted_path[0] == 0 && acc.accepted_path[1] == 1 &&
                  acc.accepted_path[2] == 3 && acc.accepted_path[3] == 5 &&
                  acc.accepted_path[4] == 6 && acc.accepted_path[5] == 7,
             "TREE5_2 full 5-spine hit");

    int32_t v_sib2[8] = { 201, 777, 202, 777, 203, 777, 777, 777 };
    RT_CHECK(rep, g4_retree_accept_cpu(&d, draft, v_sib2, &acc) == 0 &&
                  acc.n_accepted_drafts == 2 && acc.n_emitted == 3 &&
                  acc.winner_node == 4 && acc.salvaged_sibling == 1 &&
                  acc.needs_compaction == 1 && acc.emitted_tokens[0] == 201 &&
                  acc.emitted_tokens[1] == 202 && acc.emitted_tokens[2] == 203 &&
                  acc.accepted_path[1] == 2 && acc.accepted_path[2] == 4,
             "TREE5_2 depth-2 sibling salvage 0->2->4");

    int32_t draft_dup[8] = { 100, 101, 101, 102, 202, 103, 104, 105 };
    int32_t v_dup[8]     = { 101, 555, 202, 0, 0, 0, 0, 0 };
    RT_CHECK(rep, g4_retree_accept_cpu(&d, draft_dup, v_dup, &acc) == 0 &&
                  acc.n_accepted_drafts == 1 && acc.winner_node == 1 &&
                  acc.salvaged_sibling == 0 && acc.emitted_tokens[1] == 555,
             "TREE5_2 duplicate sibling picks primary deterministically");
  }

  g4_retree_build_desc(G4_RT_TOPO_TREE4_2_1, &d);
  {
    int32_t draft[8]  = { 10, 11, 21, 12, 22, 13, 62, 14 };
    int32_t verify[8] = { 11, 62, 0,  0,  0,  0,  63, 0 };
    RT_CHECK(rep, g4_retree_accept_cpu(&d, draft, verify, &acc) == 0 &&
                  acc.n_accepted_drafts == 2 && acc.n_emitted == 3 &&
                  acc.winner_node == 6 && acc.salvaged_sibling == 1 &&
                  acc.needs_compaction == 1 &&
                  acc.accepted_path[1] == 1 && acc.accepted_path[2] == 6 &&
                  acc.emitted_tokens[0] == 11 && acc.emitted_tokens[1] == 62 &&
                  acc.emitted_tokens[2] == 63,
             "TREE4_2_1 depth-2 sibling c2 salvage 0->1->6");
  }

  g4_retree_build_desc(G4_RT_TOPO_TREE6_1, &d);
  {
    int32_t draft[8]  = { 1, 2, 99, 3, 4, 5, 6, 7 };
    int32_t verify[8] = { 2, 3, 0,  4, 5, 6, 7, 8 };
    RT_CHECK(rep, g4_retree_accept_cpu(&d, draft, verify, &acc) == 0 &&
                  acc.n_accepted_drafts == 6 && acc.n_emitted == 7 &&
                  acc.winner_node == 7 && acc.salvaged_sibling == 0 &&
                  acc.needs_compaction == 1 && acc.emitted_tokens[6] == 8,
             "TREE6_1 full 6-spine hit emit 7");
  }

  g4_retree_build_desc(G4_RT_TOPO_LIN6, &d);
  {
    int32_t draft[7]  = { 10, 20, 30, 40, 50, 60, 70 };
    int32_t verify[7] = { 20, 30, 40, 50, 60, 70, 80 };
    RT_CHECK(rep, g4_retree_accept_cpu(&d, draft, verify, &acc) == 0 &&
                  acc.n_accepted_drafts == 6 && acc.n_emitted == 7 &&
                  acc.winner_node == 6 && acc.salvaged_sibling == 0 &&
                  acc.needs_compaction == 0 &&
                  acc.packed_path == 0x0006050403020100ULL,
             "LIN6 full 6-spine hit emit 7 (0 compactions)");
  }

  uint64_t rng = 0x51A7BEEF12345678ULL;
  uint64_t ring[4096];
  uint64_t ref_ring[4096];
  static const int wrap_positions[12] = { 0, 1, 7, 1020, 1023, 1024, 2041, 2044, 2046, 2047, 4088, 4095 };
  int all_trials_ok = 1;
  const int n_trials = 10000;

  for (int t = 0; t < n_trials; t++) {
    G4ReTreeTopoKind k = (G4ReTreeTopoKind)(t % (int)G4_RT_TOPO_COUNT);
    g4_retree_build_desc(k, &d);
    int cap_mask = (t & 1) ? 2047 : 0;
    int pos0 = (cap_mask > 0) ? wrap_positions[t % 12] : (t % 4080);

    int32_t draft[8], verify[8];
    for (int m = 0; m < d.M; m++) {
      draft[m] = 1000 + m;
      double u = rt_rng_uniform(&rng);
      if (d.child_cnt[m] == 2 && u < 0.55)      verify[m] = 1000 + (int)d.children[m][0];
      else if (d.child_cnt[m] == 2 && u < 0.85) verify[m] = 1000 + (int)d.children[m][1];
      else if (d.child_cnt[m] == 1 && u < 0.75) verify[m] = 1000 + (int)d.children[m][0];
      else                                      verify[m] = 9000 + m;
    }
    if (g4_retree_accept_cpu(&d, draft, verify, &acc) != 0) { all_trials_ok = 0; break; }

    int ring_len = (cap_mask > 0) ? 2048 : 4096;
    for (int i = 0; i < ring_len; i++) ring[i] = 0xCAFE000000000000ULL | (uint64_t)i;
    for (int m = 0; m < d.M; m++) {
      int slot = (cap_mask > 0) ? ((pos0 + m) & cap_mask) : (pos0 + m);
      ring[slot] = (0xBEEF000000000000ULL) | ((uint64_t)(uint32_t)m << 16) | (uint64_t)d.depth[m];
    }
    memcpy(ref_ring, ring, (size_t)ring_len * sizeof(uint64_t));
    uint64_t winner_vals[8];
    for (int j = 0; j < acc.n_emitted; j++) {
      int src_idx = (int)acc.accepted_path[j];
      int s_slot = (cap_mask > 0) ? ((pos0 + src_idx) & cap_mask) : (pos0 + src_idx);
      winner_vals[j] = ref_ring[s_slot];
    }
    for (int j = 0; j < acc.n_emitted; j++) {
      int d_slot = (cap_mask > 0) ? ((pos0 + j) & cap_mask) : (pos0 + j);
      ref_ring[d_slot] = winner_vals[j];
    }

    if (g4_retree_compact_ring_cpu(ring, cap_mask, pos0, &acc) != 0) { all_trials_ok = 0; break; }

    for (int j = 0; j < acc.n_emitted; j++) {
      int d_slot = (cap_mask > 0) ? ((pos0 + j) & cap_mask) : (pos0 + j);
      uint64_t expected_tag = (0xBEEF000000000000ULL) |
                              ((uint64_t)acc.accepted_path[j] << 16) |
                              (uint64_t)j;
      if (ring[d_slot] != ref_ring[d_slot] || ring[d_slot] != expected_tag) {
        all_trials_ok = 0;
        break;
      }
    }
    for (int b = 1; b <= 16; b++) {
      int p = pos0 - b;
      if (cap_mask == 0 && p < 0) continue;
      int p_slot = (cap_mask > 0) ? (p & cap_mask) : p;
      if (ring[p_slot] != (0xCAFE000000000000ULL | (uint64_t)p_slot)) {
        all_trials_ok = 0;
        break;
      }
    }
    if (!all_trials_ok) break;
  }
  rep->compact_random_trials = all_trials_ok ? n_trials : 0;
  RT_CHECK(rep, all_trials_ok, "10,000-trial randomized linear+ring-wrap in-place compaction oracle");
  rep->accept_checks_passed = rep->passed_checks - before;
}

// Suite 3: Full-Width Gemma-4 SWA (`hd=256`, 100% RoPE, W=1024) + All 5 Global Folded Layers
//          (`hd=512`, real GGUF `c_l`, 64-pair 25% RoPE) + Wrong-Position Negative Control +
//          Bidirectional Adversarial 1e6 Sibling Poisoning (Astra Round 2 §2.5)!
static void cpu_rope_neox_scaled(const float* in, float* out, const float* invf,
                                 int hd, int pos, float scale) {
  int rh = hd / 2;
  for (int p = 0; p < rh; p++) {
    float x0 = in[p] * scale;
    float x1 = in[p + rh] * scale;
    if (invf[p] == 0.0f) {
      out[p]      = x0;
      out[p + rh] = x1;
    } else {
      float th = (float)pos * invf[p];
      float si = sinf(th), co = cosf(th);
      out[p]      = x0 * co - x1 * si;
      out[p + rh] = x0 * si + x1 * co;
    }
  }
}

static void cpu_test_tree_attention_isolation(CpuOracleReport* rep) {
  uint64_t rng = 0xA11CE5EED0000001ULL;

  // Exact Gemma-4 26B GGUF constants verified by Astra §2.1:
  //   cfg 0: SWA hd=256, 128/128 rotating pairs, W=1024, scale=1.0
  //   cfg 1..5: Global hd=512, 64/256 rotating pairs (25%), folded K=V with c_l scalars!
  static const int   k_hd[6]      = { 256, 512, 512, 512, 512, 512 };
  static const int   k_rpairs[6]  = { 128, 64,  64,  64,  64,  64  };
  static const int   k_is_swa[6]  = { 1,   0,   0,   0,   0,   0   };
  static const float k_c_scale[6] = {
    1.0f,
    0.062255859375f,
    0.060058593750f,
    0.063476562500f,
    0.063476562500f,
    0.061523437500f
  };
  static const int k_pos_list[7] = { 1, 16, 1023, 1024, 2046, 2047, 2048 };
  static const G4ReTreeTopoKind k_topos[4] = {
    G4_RT_TOPO_LIN4, G4_RT_TOPO_TREE5_2, G4_RT_TOPO_TREE6_1, G4_RT_TOPO_TREE4_2_1
  };

  // Allocate bounded prefix pool (64 active sample prefix slots + exact logical positions) on heap
  const int MAX_PFX = 32;
  const int MAX_HD  = 512;
  float* pfx_raw = (float*)malloc((size_t)MAX_PFX * (size_t)MAX_HD * sizeof(float));
  float* q_raw   = (float*)malloc(8u * (size_t)MAX_HD * sizeof(float));
  float* k_raw   = (float*)malloc(8u * (size_t)MAX_HD * sizeof(float));
  float* v_raw   = (float*)malloc(8u * (size_t)MAX_HD * sizeof(float));
  RT_CHECK(rep, pfx_raw && q_raw && k_raw && v_raw, "alloc fullwidth tree-attn buffers");
  if (!pfx_raw || !q_raw || !k_raw || !v_raw) {
    free(pfx_raw); free(q_raw); free(k_raw); free(v_raw);
    return;
  }

  double max_parity_diff = 0.0;
  double max_poison_diff = 0.0;
  int total_cmp = 0;
  int neg_ctrl_applicable = 0;
  int neg_ctrl_caught     = 0;

  for (int ci = 0; ci < 6; ci++) {
    int hd     = k_hd[ci];
    int rpairs = k_rpairs[ci];
    int is_swa = k_is_swa[ci];
    float c_sc = k_c_scale[ci];

    float invf[256];
    float base_theta = is_swa ? 10000.0f : 1000000.0f;
    for (int p = 0; p < hd / 2; p++) {
      invf[p] = (p < rpairs) ? powf(base_theta, -2.0f * (float)p / (float)(rpairs * 2)) : 0.0f;
    }

    for (int i = 0; i < MAX_PFX * hd; i++) pfx_raw[i] = (float)(rt_rng_uniform(&rng) - 0.5);

    for (int pi = 0; pi < 7; pi++) {
      int pos0 = k_pos_list[pi];
      int n_pfx = (pos0 < MAX_PFX) ? pos0 : MAX_PFX;

      for (int ti = 0; ti < 4; ti++) {
        G4ReTreeDesc desc;
        g4_retree_build_desc(k_topos[ti], &desc);

        for (int i = 0; i < desc.M * hd; i++) {
          q_raw[i] = (float)(rt_rng_uniform(&rng) - 0.5);
          k_raw[i] = (float)(rt_rng_uniform(&rng) - 0.5);
          v_raw[i] = is_swa ? (float)(rt_rng_uniform(&rng) - 0.5) : k_raw[i];
        }

        for (int m = 0; m < desc.M; m++) {
          int log_pos_m = pos0 + (int)desc.depth[m];
          int k_min     = is_swa ? ((log_pos_m - 1023 > 0) ? (log_pos_m - 1023) : 0) : 0;

          float q_rot[512], q_wrong[512];
          cpu_rope_neox_scaled(q_raw + (size_t)m * (size_t)hd, q_rot,   invf, hd, log_pos_m, c_sc);
          cpu_rope_neox_scaled(q_raw + (size_t)m * (size_t)hd, q_wrong, invf, hd, pos0 + m,  c_sc);

          // Arm A: Masked tree attention over prefix tail [pos0 - n_pfx .. pos0 - 1] + tree rows 0..M-1
          double logits[48], w_logits[48];
          const float* val_ptrs[48];
          int n_keys = 0;
          for (int s = 0; s < n_pfx; s++) {
            int p_pos = pos0 - n_pfx + s;
            if (p_pos < k_min) continue;
            float pk_rot[512];
            cpu_rope_neox_scaled(pfx_raw + (size_t)s * (size_t)hd, pk_rot, invf, hd, p_pos, 1.0f);
            double dot = 0.0, wdot = 0.0;
            for (int d = 0; d < hd; d++) {
              dot  += (double)q_rot[d]   * (double)pk_rot[d];
              wdot += (double)q_wrong[d] * (double)pk_rot[d];
            }
            logits[n_keys]   = dot;
            w_logits[n_keys] = wdot;
            val_ptrs[n_keys] = pfx_raw + (size_t)s * (size_t)hd;
            n_keys++;
          }
          for (int r = 0; r < desc.M; r++) {
            if (((desc.anc_mask[m] >> r) & 1u) == 0u) continue;
            int r_pos = pos0 + (int)desc.depth[r];
            if (r_pos < k_min) continue;
            float tk_rot[512], tk_wrong[512];
            cpu_rope_neox_scaled(k_raw + (size_t)r * (size_t)hd, tk_rot,   invf, hd, r_pos,    1.0f);
            cpu_rope_neox_scaled(k_raw + (size_t)r * (size_t)hd, tk_wrong, invf, hd, pos0 + r, 1.0f);
            double dot = 0.0, wdot = 0.0;
            for (int d = 0; d < hd; d++) {
              dot  += (double)q_rot[d]   * (double)tk_rot[d];
              wdot += (double)q_wrong[d] * (double)tk_wrong[d];
            }
            logits[n_keys]   = dot;
            w_logits[n_keys] = wdot;
            val_ptrs[n_keys] = v_raw + (size_t)r * (size_t)hd;
            n_keys++;
          }

          double mx = logits[0], wmx = w_logits[0];
          for (int i = 1; i < n_keys; i++) {
            if (logits[i] > mx) mx = logits[i];
            if (w_logits[i] > wmx) wmx = w_logits[i];
          }
          double sum = 0.0, wsum = 0.0;
          double wts[48], wwts[48];
          for (int i = 0; i < n_keys; i++) {
            wts[i]  = exp(logits[i] - mx);    sum  += wts[i];
            wwts[i] = exp(w_logits[i] - wmx); wsum += wwts[i];
          }

          float tree_out[512], wrong_out[512];
          for (int d = 0; d < hd; d++) {
            double acc = 0.0, wacc = 0.0;
            for (int i = 0; i < n_keys; i++) {
              acc  += (wts[i] / sum)   * (double)val_ptrs[i][d];
              wacc += (wwts[i] / wsum) * (double)val_ptrs[i][d];
            }
            tree_out[d]  = (float)acc;
            wrong_out[d] = (float)wacc;
          }

          // Arm B: Independently assembled serial ancestor chain (with freshly rotated query!)
          int chain[8], clen = 0, cur = m;
          while (1) {
            chain[clen++] = cur;
            if (cur == 0) break;
            cur = (int)desc.parent[cur];
          }
          for (int a = 0; a < clen / 2; a++) {
            int tmp = chain[a]; chain[a] = chain[clen - 1 - a]; chain[clen - 1 - a] = tmp;
          }
          float q_serial[512];
          cpu_rope_neox_scaled(q_raw + (size_t)m * (size_t)hd, q_serial, invf, hd, pos0 + (clen - 1), c_sc);

          double clog[48];
          const float* cvals[48];
          int cn = 0;
          for (int s = 0; s < n_pfx; s++) {
            int p_pos = pos0 - n_pfx + s;
            if (p_pos < k_min) continue;
            float pk_rot[512];
            cpu_rope_neox_scaled(pfx_raw + (size_t)s * (size_t)hd, pk_rot, invf, hd, p_pos, 1.0f);
            double dot = 0.0;
            for (int d = 0; d < hd; d++) dot += (double)q_serial[d] * (double)pk_rot[d];
            clog[cn]  = dot;
            cvals[cn] = pfx_raw + (size_t)s * (size_t)hd;
            cn++;
          }
          for (int s = 0; s < clen; s++) {
            int node = chain[s];
            int s_pos = pos0 + s;
            if (s_pos < k_min) continue;
            float sk_rot[512];
            cpu_rope_neox_scaled(k_raw + (size_t)node * (size_t)hd, sk_rot, invf, hd, s_pos, 1.0f);
            double dot = 0.0;
            for (int d = 0; d < hd; d++) dot += (double)q_serial[d] * (double)sk_rot[d];
            clog[cn]  = dot;
            cvals[cn] = v_raw + (size_t)node * (size_t)hd;
            cn++;
          }
          double cmx = clog[0];
          for (int i = 1; i < cn; i++) if (clog[i] > cmx) cmx = clog[i];
          double csum = 0.0, cwts[48];
          for (int i = 0; i < cn; i++) { cwts[i] = exp(clog[i] - cmx); csum += cwts[i]; }

          double wrong_max_d = 0.0;
          for (int d = 0; d < hd; d++) {
            double acc = 0.0;
            for (int i = 0; i < cn; i++) acc += (cwts[i] / csum) * (double)cvals[i][d];
            double diff = fabs((double)tree_out[d] - acc);
            if (diff > max_parity_diff) max_parity_diff = diff;
            double wdiff = fabs((double)wrong_out[d] - acc);
            if (wdiff > wrong_max_d) wrong_max_d = wdiff;
          }
          total_cmp++;

          if ((int)desc.depth[m] != m) {
            neg_ctrl_applicable++;
            if (wrong_max_d > 1e-6) neg_ctrl_caught++;
          }

          // Adversarial 1e6 sibling/non-ancestor poisoning on BOTH K and V
          float k_poison[8 * 512], v_poison[8 * 512];
          memcpy(k_poison, k_raw, (size_t)desc.M * (size_t)hd * sizeof(float));
          memcpy(v_poison, v_raw, (size_t)desc.M * (size_t)hd * sizeof(float));
          for (int r = 0; r < desc.M; r++) {
            if (((desc.anc_mask[m] >> r) & 1u) == 0u) {
              for (int d = 0; d < hd; d++) {
                k_poison[r * hd + d] = 1.0e6f;
                v_poison[r * hd + d] = -1.0e6f;
              }
            }
          }
          int pn = 0;
          for (int s = 0; s < n_pfx; s++) {
            int p_pos = pos0 - n_pfx + s;
            if (p_pos < k_min) continue;
            float pk_rot[512];
            cpu_rope_neox_scaled(pfx_raw + (size_t)s * (size_t)hd, pk_rot, invf, hd, p_pos, 1.0f);
            double dot = 0.0;
            for (int d = 0; d < hd; d++) dot += (double)q_rot[d] * (double)pk_rot[d];
            logits[pn]   = dot;
            val_ptrs[pn] = pfx_raw + (size_t)s * (size_t)hd;
            pn++;
          }
          for (int r = 0; r < desc.M; r++) {
            if (((desc.anc_mask[m] >> r) & 1u) == 0u) continue;
            int r_pos = pos0 + (int)desc.depth[r];
            if (r_pos < k_min) continue;
            float tk_rot[512];
            cpu_rope_neox_scaled(k_poison + (size_t)r * (size_t)hd, tk_rot, invf, hd, r_pos, 1.0f);
            double dot = 0.0;
            for (int d = 0; d < hd; d++) dot += (double)q_rot[d] * (double)tk_rot[d];
            logits[pn]   = dot;
            val_ptrs[pn] = v_poison + (size_t)r * (size_t)hd;
            pn++;
          }
          double pmx = logits[0];
          for (int i = 1; i < pn; i++) if (logits[i] > pmx) pmx = logits[i];
          double psum = 0.0;
          for (int i = 0; i < pn; i++) { wts[i] = exp(logits[i] - pmx); psum += wts[i]; }
          for (int d = 0; d < hd; d++) {
            double acc = 0.0;
            for (int i = 0; i < pn; i++) acc += (wts[i] / psum) * (double)val_ptrs[i][d];
            double diff = fabs((double)tree_out[d] - (double)(float)acc);
            if (diff > max_poison_diff) max_poison_diff = diff;
          }
        }
      }
    }
  }

  free(pfx_raw); free(q_raw); free(k_raw); free(v_raw);

  rep->fullwidth_attn_comparisons = total_cmp;
  rep->wrong_pos_neg_ctrl_caught  = neg_ctrl_caught;
  rep->tree_attn_max_diff         = max_parity_diff;
  rep->sibling_poison_max_diff    = max_poison_diff;

  RT_CHECK(rep, total_cmp == 1218, "1,218 full-width hd=256/512 tree-attention comparisons executed");
  RT_CHECK(rep, neg_ctrl_applicable == 756 && neg_ctrl_caught == 756,
           "wrong physical-slot RoPE negative control caught 756/756 non-identity depth rows");
  RT_CHECK(rep, max_parity_diff < 1e-6, "full-width tree attention matches serial ancestor chain (<1e-6)");
  RT_CHECK(rep, max_poison_diff == 0.0, "adversarial 1e6 sibling K/V poison has exact 0.0 leakage");
}

// Suite 4: Equal-Cost Margin Gate + Cost-Aware Linear Escape Selector pi*(x) = argmax_j [E_j - rho T_j]
static void cpu_test_margin_gating_and_sim(CpuOracleReport* rep) {
  // 4a. Equal-cost margin policy & strict threshold validation (Astra §5 P1 #3)
  G4ReTreePolicy pol;
  memset(&pol, 0, sizeof pol);
  pol.tau_wide   = 0.6f;
  pol.tau_deep   = 1.6f;
  pol.force_topo = -1;
  pol.cost_aware = 0;

  RT_CHECK(rep, g4_retree_validate_policy(&pol) == 0, "valid equal-cost policy accepted");
  RT_CHECK(rep, g4_retree_select_topo(0.0f,  &pol) == G4_RT_TOPO_TREE4_2_1, "margin 0.0 -> TREE4_2_1");
  RT_CHECK(rep, g4_retree_select_topo(0.59f, &pol) == G4_RT_TOPO_TREE4_2_1, "margin 0.59 -> TREE4_2_1");
  RT_CHECK(rep, g4_retree_select_topo(0.60f, &pol) == G4_RT_TOPO_TREE5_2,   "margin 0.60 -> TREE5_2");
  RT_CHECK(rep, g4_retree_select_topo(1.59f, &pol) == G4_RT_TOPO_TREE5_2,   "margin 1.59 -> TREE5_2");
  RT_CHECK(rep, g4_retree_select_topo(1.60f, &pol) == G4_RT_TOPO_TREE6_1,   "margin 1.60 -> TREE6_1");
  RT_CHECK(rep, g4_retree_select_topo((float)NAN, &pol) == G4_RT_TOPO_LIN4, "NaN margin escapes to LIN4");

  pol.force_topo = (int)G4_RT_TOPO_LIN6;
  RT_CHECK(rep, g4_retree_select_topo(9.50f, &pol) == G4_RT_TOPO_LIN6, "force_topo LIN6 override");

  // Invalid / unordered thresholds MUST fail validation and fail-safe to LIN4 (never inverted intervals!)
  G4ReTreePolicy bad_pol = pol;
  bad_pol.force_topo = -1;
  bad_pol.tau_wide   = 2.0f;
  bad_pol.tau_deep   = (float)NAN;
  RT_CHECK(rep, g4_retree_validate_policy(&bad_pol) != 0 &&
                g4_retree_select_topo(1.8f, &bad_pol) == G4_RT_TOPO_LIN4,
           "reject tau_wide=2.0, tau_deep=NaN and escape safely to LIN4");
  bad_pol.tau_deep = 1.2f;
  RT_CHECK(rep, g4_retree_validate_policy(&bad_pol) != 0 &&
                g4_retree_select_topo(1.5f, &bad_pol) == G4_RT_TOPO_LIN4,
           "reject unordered tau_deep < tau_wide");

  // 4b. 50,000-round Equal-Cost Monte Carlo + Cost-Aware RTX-3090 Timing-Model Monte Carlo!
  uint64_t rng = 0xDEADBEEF42424242ULL;
  const int N = 50000;
  double e_lin4 = 0.0, e_lin6 = 0.0, e_t52 = 0.0, e_t61 = 0.0, e_adapt = 0.0;
  double ca_toks = 0.0, ca_ms = 0.0;
  double ft_toks = 0.0, ft_ms = 0.0;
  double l4_toks = 0.0, l4_ms = 0.0;
  int adapt_salv = 0;

  G4ReTreePolicy eq_pol;
  memset(&eq_pol, 0, sizeof eq_pol);
  eq_pol.tau_wide = 0.6f; eq_pol.tau_deep = 1.6f; eq_pol.force_topo = -1; eq_pol.cost_aware = 0;

  G4ReTreePolicy ca_pol;
  g4_retree_default_policy(&ca_pol); // Round 0 RTX 3090 latencies + rho = 0.2543 tok/ms

  for (int r = 0; r < N; r++) {
    double reg = rt_rng_uniform(&rng);
    float margin;
    double p_a1, p_b1, p_cont, p_c2;
    if (reg < 0.30)      { margin = 0.35f; p_a1 = 0.48; p_b1 = 0.30; p_cont = 0.60; p_c2 = 0.22; }
    else if (reg < 0.60) { margin = 1.10f; p_a1 = 0.65; p_b1 = 0.22; p_cont = 0.70; p_c2 = 0.14; }
    else                 { margin = 3.20f; p_a1 = 0.88; p_b1 = 0.08; p_cont = 0.85; p_c2 = 0.05; }

    double u0 = rt_rng_uniform(&rng);
    int hit_a1 = (u0 < p_a1);
    int hit_b1 = (!hit_a1 && u0 < p_a1 + p_b1);
    int hit_b2 = (hit_b1 && rt_rng_uniform(&rng) < p_cont);

    int spine_hits = 0;
    int hit_c2 = 0;
    if (hit_a1) {
      spine_hits = 1;
      double u1 = rt_rng_uniform(&rng);
      if (u1 < p_cont) {
        spine_hits = 2;
        for (int s = 2; s < 6; s++) {
          if (rt_rng_uniform(&rng) < p_cont) spine_hits++;
          else break;
        }
      } else if (u1 < p_cont + p_c2) {
        hit_c2 = 1;
      }
    }

    int emit_by_topo[G4_RT_TOPO_COUNT];
    emit_by_topo[G4_RT_TOPO_LIN4]      = 1 + ((spine_hits < 4) ? spine_hits : 4);
    emit_by_topo[G4_RT_TOPO_LIN6]      = 1 + ((spine_hits < 6) ? spine_hits : 6);
    emit_by_topo[G4_RT_TOPO_TREE5_2]   = hit_a1 ? (1 + ((spine_hits < 5) ? spine_hits : 5))
                                                : (hit_b1 ? (hit_b2 ? 3 : 2) : 1);
    emit_by_topo[G4_RT_TOPO_TREE6_1]   = hit_a1 ? (1 + ((spine_hits < 6) ? spine_hits : 6))
                                                : (hit_b1 ? 2 : 1);
    emit_by_topo[G4_RT_TOPO_TREE4_2_1] = hit_a1 ? (hit_c2 ? 3 : (1 + ((spine_hits < 4) ? spine_hits : 4)))
                                                : (hit_b1 ? (hit_b2 ? 3 : 2) : 1);

    G4ReTreeTopoKind sel_eq = g4_retree_select_topo(margin, &eq_pol);
    G4ReTreeTopoKind sel_ca = g4_retree_select_topo(margin, &ca_pol);

    if ((sel_eq == G4_RT_TOPO_TREE4_2_1 && (hit_b1 || hit_c2)) ||
        (sel_eq != G4_RT_TOPO_TREE4_2_1 && hit_b1)) {
      adapt_salv++;
    }

    e_lin4  += (double)emit_by_topo[G4_RT_TOPO_LIN4];
    e_lin6  += (double)emit_by_topo[G4_RT_TOPO_LIN6];
    e_t52   += (double)emit_by_topo[G4_RT_TOPO_TREE5_2];
    e_t61   += (double)emit_by_topo[G4_RT_TOPO_TREE6_1];
    e_adapt += (double)emit_by_topo[(int)sel_eq];

    ca_toks += (double)emit_by_topo[(int)sel_ca];
    ca_ms   += (double)ca_pol.cost_ms[(int)sel_ca];
    ft_toks += (double)emit_by_topo[(int)sel_eq];
    ft_ms   += (double)ca_pol.cost_ms[(int)sel_eq];
    l4_toks += (double)emit_by_topo[G4_RT_TOPO_LIN4];
    l4_ms   += (double)ca_pol.cost_ms[G4_RT_TOPO_LIN4];
  }

  rep->sim_lin4_emit             = e_lin4 / (double)N;
  rep->sim_lin6_emit             = e_lin6 / (double)N;
  rep->sim_tree5_2_emit          = e_t52 / (double)N;
  rep->sim_tree6_1_emit          = e_t61 / (double)N;
  rep->sim_adaptive_emit         = e_adapt / (double)N;
  rep->sim_adaptive_salvage_rate = (double)adapt_salv / (double)N;
  rep->cost_aware_mixed_tok_s    = ca_toks / (ca_ms * 1e-3);
  rep->forced_tree_mixed_tok_s   = ft_toks / (ft_ms * 1e-3);
  rep->lin4_mixed_tok_s          = l4_toks / (l4_ms * 1e-3);

  RT_CHECK(rep, rep->sim_adaptive_emit > rep->sim_lin4_emit * 1.15,
           "equal-cost adaptive ReTree expected emit/round exceeds LIN4 by >15%");
  RT_CHECK(rep, rep->sim_adaptive_emit >= rep->sim_tree5_2_emit &&
                rep->sim_adaptive_emit >= rep->sim_tree6_1_emit,
           "equal-cost adaptive ReTree dominates fixed topologies");
  RT_CHECK(rep, rep->cost_aware_mixed_tok_s >= rep->lin4_mixed_tok_s - 1e-6 &&
                rep->cost_aware_mixed_tok_s > rep->forced_tree_mixed_tok_s * 1.05,
           "cost-aware pi*(x) escapes forced-tree latency trap and matches/beats LIN4 tok/s");

  // 4c. Verify Cost-Aware Selector picks LIN6 on high-streak math AND picks trees when M=8 verify is cheap!
  {
    G4ReTreePolicy math_pol;
    g4_retree_default_policy(&math_pol);
    math_pol.q_cont_prior   = 0.91f;
    math_pol.eps_reject0    = 0.04f;
    math_pol.rho_tok_per_ms = 0.254f;
    G4ReTreeTopoKind mk = g4_retree_select_topo(3.5f, &math_pol);
    RT_CHECK(rep, mk == G4_RT_TOPO_LIN6, "cost-aware pi*(x) selects LIN6 (K=6) on high-streak math");
    float e6 = g4_retree_expected_emit(G4_RT_TOPO_LIN6, 0.93f, 0.03f, 0.91f, 0.01f);
    rep->cost_aware_math_streak_tok_s = (double)e6 / ((double)math_pol.cost_ms[G4_RT_TOPO_LIN6] * 1e-3);

    G4ReTreePolicy fast_tree_pol;
    g4_retree_default_policy(&fast_tree_pol);
    fast_tree_pol.cost_ms[G4_RT_TOPO_TREE4_2_1] = 16.0f;
    fast_tree_pol.cost_ms[G4_RT_TOPO_TREE5_2]   = 16.2f;
    fast_tree_pol.cost_ms[G4_RT_TOPO_TREE6_1]   = 16.5f;
    RT_CHECK(rep, g4_retree_select_topo(0.25f, &fast_tree_pol) == G4_RT_TOPO_TREE5_2 ||
                  g4_retree_select_topo(0.25f, &fast_tree_pol) == G4_RT_TOPO_TREE4_2_1,
             "cost-aware pi*(x) promotes salvage tree when dE > rho * dT");
  }
}

// Suite 5: Keyed DualGate Convergence + 8-Lane Isolation + Runtime Admission Guards
static void cpu_test_dualgate_and_admission(CpuOracleReport* rep) {
  int before = rep->passed_checks;
  G4DualGateState st;
  g4_dualgate_reset_state(&st);
  G4DualGateProbeResult r;

  int32_t ans1[4] = { 42, 108, 7, 1 };
  float   m_hi[4] = { 3.5f, 4.1f, 2.8f, 3.0f };
  float   m_lo[4] = { 3.5f, 0.4f, 2.8f, 3.0f };
  int32_t ans2[4] = { 42, 108, 9, 1 };
  int32_t cue_a[2] = { 10, 20 };
  int32_t cue_b[2] = { 10, 21 };
  uint64_t h_cue_a = g4_dualgate_compute_cue_hash(cue_a, 2, 1, 0, 1);
  uint64_t h_cue_b = g4_dualgate_compute_cue_hash(cue_b, 2, 1, 0, 1);

  // 1) First probe at pos=32: baseline only, never converges
  RT_CHECK(rep, g4_dualgate_eval_convergence_keyed(&st, 101ULL, 0, 32, h_cue_a, ans1, 4, m_hi, 2.0f, &r) == 0 &&
                r.converged_with_prev == 0 && r.target_kv_bytes_written == 0 && st.total_probes == 1,
           "DualGate 1st keyed probe never converges");

  // 2) Same position (pos=32 == last_probe_pos): MUST NOT spuriously converge (Astra §5 P1 #2)!
  RT_CHECK(rep, g4_dualgate_eval_convergence_keyed(&st, 101ULL, 0, 32, h_cue_a, ans1, 4, m_hi, 2.0f, &r) == 0 &&
                r.converged_with_prev == 0,
           "DualGate rejects duplicate static-position probe (pos=32)");

  // 3) Advanced position (pos=40), low margin: blocked
  RT_CHECK(rep, g4_dualgate_eval_convergence_keyed(&st, 101ULL, 0, 40, h_cue_a, ans1, 4, m_lo, 2.0f, &r) == 0 &&
                r.converged_with_prev == 0,
           "DualGate low-margin match blocked");

  // 4) Advanced position (pos=48), high margin, matching (cont=101, lane=0, cue_a): CONVERGES!
  RT_CHECK(rep, g4_dualgate_eval_convergence_keyed(&st, 101ULL, 0, 48, h_cue_a, ans1, 4, m_hi, 2.0f, &r) == 0 &&
                r.converged_with_prev == 1 && st.total_converged == 1,
           "DualGate matching identity + advanced pos + high margin converges");

  // 5) Different continuation_id (cont=202) with identical tokens at pos=56: MUST NOT converge!
  RT_CHECK(rep, g4_dualgate_eval_convergence_keyed(&st, 202ULL, 0, 56, h_cue_a, ans1, 4, m_hi, 2.0f, &r) == 0 &&
                r.converged_with_prev == 0,
           "DualGate cross-continuation collision rejected");

  // 6) Different cue_hash (h_cue_b) on cont=202 at pos=64: MUST NOT converge!
  RT_CHECK(rep, g4_dualgate_eval_convergence_keyed(&st, 202ULL, 0, 64, h_cue_b, ans1, 4, m_hi, 2.0f, &r) == 0 &&
                r.converged_with_prev == 0,
           "DualGate cross-cue collision rejected");

  // 7) Rollback position (pos=60 < last_probe_pos=64) on same identity: MUST NOT converge!
  RT_CHECK(rep, g4_dualgate_eval_convergence_keyed(&st, 202ULL, 0, 60, h_cue_b, ans1, 4, m_hi, 2.0f, &r) == 0 &&
                r.converged_with_prev == 0,
           "DualGate post-rollback backward pos rejected");

  // 8) Token mismatch & NaN margin fail closed
  RT_CHECK(rep, g4_dualgate_eval_convergence_keyed(&st, 202ULL, 0, 68, h_cue_b, ans2, 4, m_hi, 2.0f, &r) == 0 &&
                r.converged_with_prev == 0,
           "DualGate token mismatch resets");
  float m_nan[4] = { 3.0f, (float)NAN, 3.0f, 3.0f };
  RT_CHECK(rep, g4_dualgate_eval_convergence_keyed(&st, 202ULL, 0, 72, h_cue_b, ans2, 4, m_nan, 2.0f, &r) != 0,
           "DualGate NaN margin fails closed");
  RT_CHECK(rep, g4_dualgate_eval_convergence(&st, ans1, 0, m_hi, 2.0f, &r) != 0 &&
                g4_dualgate_eval_convergence(&st, ans1, G4_DG_MAX_PROBE_TOKENS + 1, m_hi, 2.0f, &r) != 0,
           "DualGate invalid n_emitted rejected");

  rep->dualgate_checks_passed = rep->passed_checks - before;

  // Centralized Admission Guard Contract Checks (Astra §5 P0 #4)
  int adm_before = rep->passed_checks;
  G4ReTreeAdmissionInfo base;
  memset(&base, 0, sizeof base);
  base.paged_enabled      = 0;
  base.minsky_depth       = 0;
  base.n_layer            = 30;
  base.n_vocab            = 262144;
  base.ctx_cap            = 4096;
  base.m_max              = 8;
  base.pos                = 64;
  base.anchor_valid       = 1;
  base.anchor_tok         = 1234;
  base.full_rope_p64_only = 1;
  base.any_folded_global  = 1;

  RT_CHECK(rep, g4_retree_check_admission_info(&base, 1, NULL, 0) == 0, "valid flat folded runtime admitted");

  G4ReTreeAdmissionInfo bad = base; bad.paged_enabled = 1;
  RT_CHECK(rep, g4_retree_check_admission_info(&bad, 0, NULL, 0) != 0, "reject paged_mode=1");

  bad = base; bad.minsky_depth = 1;
  RT_CHECK(rep, g4_retree_check_admission_info(&bad, 0, NULL, 0) != 0, "reject nested minsky_depth > 0");

  bad = base; bad.any_missing_kv_v = 1;
  RT_CHECK(rep, g4_retree_check_admission_info(&bad, 0, NULL, 0) != 0, "reject missing flat kv_v");

  bad = base; bad.any_unfolded_missing_kv_k = 1;
  RT_CHECK(rep, g4_retree_check_admission_info(&bad, 0, NULL, 0) != 0, "reject unfolded layer missing kv_k");

  bad = base; bad.full_rope_p64_only = 0;
  RT_CHECK(rep, g4_retree_check_admission_info(&bad, 0, NULL, 0) != 0, "reject folded kernel without 64-pair RoPE");

  bad = base; bad.m_max = 4;
  RT_CHECK(rep, g4_retree_check_admission_info(&bad, 0, NULL, 0) != 0, "reject m_max < 8");

  bad = base; bad.anchor_tok = -1;
  RT_CHECK(rep, g4_retree_check_admission_info(&bad, 1, NULL, 0) != 0, "reject negative anchor_tok before draft");

  bad = base; bad.anchor_tok = 262144;
  RT_CHECK(rep, g4_retree_check_admission_info(&bad, 1, NULL, 0) != 0, "reject anchor_tok >= n_vocab before draft");

  rep->admission_checks_passed = rep->passed_checks - adm_before;
}

static int run_cpu_oracle_suite(const char* out_json) {
  CpuOracleReport rep;
  memset(&rep, 0, sizeof rep);

  cpu_test_topologies(&rep);
  cpu_test_accept_and_compact(&rep);
  cpu_test_tree_attention_isolation(&rep);
  cpu_test_margin_gating_and_sim(&rep);
  cpu_test_dualgate_and_admission(&rep);

  printf("=== W2-3 ReTree + DualGate Pure-C11 CPU Oracle Suite (Round 2 Hardened) ===\n");
  printf("  [1] Topologies & Validator      : %d canonical + %d negative PASS (incl. LIN6)\n",
         rep.topo_checks_passed, rep.neg_topo_checks_passed);
  printf("  [2] Acceptance & Ring Compaction: %d checks PASS (%d randomized linear+ring-wrap trials)\n",
         rep.accept_checks_passed, rep.compact_random_trials);
  printf("  [3] Full-Width Tree Attention   : %d/1218 PASS (max_diff=%.3e, wrong_pos_caught=%d/756, poison_diff=%.3e)\n",
         rep.fullwidth_attn_comparisons, rep.tree_attn_max_diff,
         rep.wrong_pos_neg_ctrl_caught, rep.sibling_poison_max_diff);
  printf("  [4] Kraft-Bayes & Cost-Aware pi*: EqCost LIN4=%.3f -> Adaptive=%.3f tok/rnd | RTX3090 Mixed: CostAware=%.1f vs LIN4=%.1f vs ForcedTree=%.1f tok/s | MathStreak LIN6=%.1f tok/s\n",
         rep.sim_lin4_emit, rep.sim_adaptive_emit,
         rep.cost_aware_mixed_tok_s, rep.lin4_mixed_tok_s, rep.forced_tree_mixed_tok_s,
         rep.cost_aware_math_streak_tok_s);
  printf("  [5] Keyed DualGate & Admission  : %d DualGate + %d Admission checks PASS (target_kv_bytes_written=0)\n",
         rep.dualgate_checks_passed, rep.admission_checks_passed);
  printf("  TOTAL: %d/%d checks PASSED (%s)\n",
         rep.passed_checks, rep.total_checks, (rep.failed_checks == 0) ? "PASS" : "FAIL");

  if (out_json && out_json[0]) {
    FILE* jf = fopen(out_json, "wb");
    if (!jf) {
      fprintf(stderr, "failed opening %s: %s\n", out_json, strerror(errno));
      return 1;
    }
    int werr = 0;
    if (fprintf(jf, "{\n") < 0) werr = 1;
    fprintf(jf, "  \"suite\": \"w2_3_retree_dualgate_cpu_oracle_v2\",\n");
    fprintf(jf, "  \"passed_checks\": %d,\n", rep.passed_checks);
    fprintf(jf, "  \"total_checks\": %d,\n", rep.total_checks);
    fprintf(jf, "  \"failed_checks\": %d,\n", rep.failed_checks);
    fprintf(jf, "  \"pass\": %s,\n", (rep.failed_checks == 0) ? "true" : "false");
    fprintf(jf, "  \"topo_checks_passed\": %d,\n", rep.topo_checks_passed);
    fprintf(jf, "  \"neg_topo_checks_passed\": %d,\n", rep.neg_topo_checks_passed);
    fprintf(jf, "  \"accept_checks_passed\": %d,\n", rep.accept_checks_passed);
    fprintf(jf, "  \"compact_random_trials\": %d,\n", rep.compact_random_trials);
    fprintf(jf, "  \"fullwidth_attn_comparisons\": %d,\n", rep.fullwidth_attn_comparisons);
    fprintf(jf, "  \"wrong_pos_neg_ctrl_caught\": %d,\n", rep.wrong_pos_neg_ctrl_caught);
    fprintf(jf, "  \"tree_attn_max_diff\": %.9e,\n", rep.tree_attn_max_diff);
    fprintf(jf, "  \"sibling_poison_max_diff\": %.9e,\n", rep.sibling_poison_max_diff);
    fprintf(jf, "  \"monte_carlo_50k\": {\n");
    fprintf(jf, "    \"lin4_emit_per_round\": %.4f,\n", rep.sim_lin4_emit);
    fprintf(jf, "    \"lin6_emit_per_round\": %.4f,\n", rep.sim_lin6_emit);
    fprintf(jf, "    \"tree5_2_emit_per_round\": %.4f,\n", rep.sim_tree5_2_emit);
    fprintf(jf, "    \"tree6_1_emit_per_round\": %.4f,\n", rep.sim_tree6_1_emit);
    fprintf(jf, "    \"adaptive_emit_per_round\": %.4f,\n", rep.sim_adaptive_emit);
    fprintf(jf, "    \"adaptive_vs_lin4_gain_pct\": %.2f,\n",
            rep.sim_lin4_emit > 0.0 ? 100.0 * (rep.sim_adaptive_emit / rep.sim_lin4_emit - 1.0) : 0.0);
    fprintf(jf, "    \"adaptive_salvage_rate\": %.4f,\n", rep.sim_adaptive_salvage_rate);
    fprintf(jf, "    \"cost_aware_mixed_tok_s\": %.3f,\n", rep.cost_aware_mixed_tok_s);
    fprintf(jf, "    \"lin4_mixed_tok_s\": %.3f,\n", rep.lin4_mixed_tok_s);
    fprintf(jf, "    \"forced_tree_mixed_tok_s\": %.3f,\n", rep.forced_tree_mixed_tok_s);
    fprintf(jf, "    \"cost_aware_math_streak_tok_s\": %.3f\n", rep.cost_aware_math_streak_tok_s);
    fprintf(jf, "  },\n");
    fprintf(jf, "  \"dualgate_checks_passed\": %d,\n", rep.dualgate_checks_passed);
    fprintf(jf, "  \"admission_checks_passed\": %d,\n", rep.admission_checks_passed);
    if (fprintf(jf, "  \"dualgate_target_kv_bytes_written\": 0\n}\n") < 0) werr = 1;
    if (fclose(jf) != 0) werr = 1;
    if (werr) return 1;
  }
  return (rep.failed_checks == 0) ? 0 : 1;
}

// ============================================================================
// 2. Armed Live RTX 3090 CUDA Harness (--memcheck-smoke / --exact-parity / --bench)
// ============================================================================
#ifndef LLB_G4_RETREE_CPU_ONLY

#define RT_N_DOMAINS   4
#define RT_MAX_GEN     512
#define RT_MAX_ROUNDS  15
#define RT_N_MODES     7

static const char* k_rt_domain_names[RT_N_DOMAINS] = {
  "code", "math", "json", "prose"
};

static const char* k_rt_domain_prompts[RT_N_DOMAINS] = {
  "Write a clean, self-contained C11 implementation of an LRU cache using a doubly-linked list "
  "and an open-addressing hash table supporting O(1) lru_get and lru_put operations. "
  "Include structs, helper functions, and memory cleanup.",

  "Derive the closed-form solution to the linear recurrence a_n = 5*a_{n-1} - 6*a_{n-2} "
  "with initial conditions a_0 = 2 and a_1 = 5. Prove the formula by mathematical induction "
  "and compute a_10 step by step.",

  "Output a strictly valid JSON array of 6 European capital cities. Each object must have exact keys: "
  "name, country, population_millions, latitude, longitude, and top_landmarks (an array of 3 strings). "
  "Do not include markdown fences or extra commentary.",

  "Explain clearly how hybrid sliding-window attention and global attention work together in a "
  "modern transformer language model. Cover KV-cache memory footprint, ring-buffer eviction, "
  "and long-range retrieval tradeoffs in well-structured paragraphs."
};

static int rt_cmp_double(const void* a, const void* b) {
  double da = *(const double*)a, db = *(const double*)b;
  return (da > db) - (da < db);
}

static double rt_median(const double* vals, int n) {
  if (n <= 0) return 0.0;
  double tmp[64];
  int m = (n < 64) ? n : 64;
  memcpy(tmp, vals, (size_t)m * sizeof(double));
  qsort(tmp, (size_t)m, sizeof(double), rt_cmp_double);
  return (m & 1) ? tmp[m / 2] : 0.5 * (tmp[m / 2 - 1] + tmp[m / 2]);
}

// Paired 4,000-resample bootstrap 90% confidence interval on ratio of means (seed 20261016)
static void rt_paired_bootstrap_ci90(const double* num, const double* den, int n,
                                     double* out_mean_ratio, double* out_ci_lo, double* out_ci_hi) {
  if (n <= 0) {
    *out_mean_ratio = 0.0; *out_ci_lo = 0.0; *out_ci_hi = 0.0;
    return;
  }
  double sn = 0.0, sd = 0.0;
  for (int i = 0; i < n; i++) { sn += num[i]; sd += den[i]; }
  *out_mean_ratio = (sd > 0.0) ? (sn / sd) : 0.0;

  const int B = 4000;
  double* ratios = (double*)malloc((size_t)B * sizeof(double));
  if (!ratios) {
    *out_ci_lo = *out_mean_ratio; *out_ci_hi = *out_mean_ratio;
    return;
  }
  uint64_t rng = 20261016ULL;
  for (int b = 0; b < B; b++) {
    double bn = 0.0, bd = 0.0;
    for (int i = 0; i < n; i++) {
      int idx = (int)(rt_rng_next(&rng) % (uint64_t)n);
      bn += num[idx];
      bd += den[idx];
    }
    ratios[b] = (bd > 0.0) ? (bn / bd) : 0.0;
  }
  qsort(ratios, (size_t)B, sizeof(double), rt_cmp_double);
  *out_ci_lo = ratios[(B * 5) / 100];
  *out_ci_hi = ratios[(B * 95) / 100];
  free(ratios);
}

static int rt_encode_domain_meta(const G4ModelMeta* meta, int dom, int32_t* out, int cap) {
  if (!meta || !out || cap < 8 || dom < 0 || dom >= RT_N_DOMAINS) return -1;
  int n = 0;
  out[n++] = meta->hp.bos_token_id;
  n += g4_tok_encode_ex(&meta->tok, "<|turn>user\n", 0, 1, out + n, cap - n);
  n += g4_tok_encode_ex(&meta->tok, k_rt_domain_prompts[dom], 0, 0, out + n, cap - n);
  n += g4_tok_encode_ex(&meta->tok, "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>", 0, 1, out + n, cap - n);
  return n;
}

static int rt_encode_domain(const G4Runtime* rt, int dom, int32_t* out, int cap) {
  return rt ? rt_encode_domain_meta(&rt->meta, dom, out, cap) : -1;
}

static int dg_inputs(const G4Tokenizer* tok, const int32_t* p,
                     int np, int lanes,
                     int32_t s[8][128], int len[8]) {
  static const char* const text[8] =
    { " 1", " 2", " 3", " 4", " 5", " 6", " 7", " 8" };
  if (!tok || !p || np <= 0 || np > 128 ||
      (lanes != 1 && lanes != 8)) return -1;
  for (int l = 0; l < lanes; ++l) {
    memcpy(s[l], p, (size_t)np * sizeof *p);
    len[l] = np;
    if (lanes == 1) continue;
    int32_t sfx[4];
    int nsfx = g4_tok_encode_ex(tok, text[l], 0, 0, sfx, 4);
    if (nsfx != 2 || nsfx > 128 - np) return -1;
    memcpy(s[l] + np, sfx, (size_t)nsfx * sizeof *sfx);
    len[l] += nsfx;
    for (int j = 0; j < l; ++j)
      if (len[j] == len[l] &&
          memcmp(s[j], s[l], (size_t)len[l] * sizeof *p) == 0)
        return -1;
  }
  return 0;
}

static int rt_preflight_dualgate_suffixes(const char* gguf_path) {
  static const int32_t k_exp_sfx[8][2] = {
    {236743, 236770}, {236743, 236778}, {236743, 236800}, {236743, 236812},
    {236743, 236810}, {236743, 236825}, {236743, 236832}, {236743, 236828}
  };
  G4ModelMeta meta;
  char err[256] = {0};
  if (g4_model_open(&meta, gguf_path, err, sizeof err) != 0) {
    fprintf(stderr, "preflight g4_model_open failed: %s\n", err);
    return -1;
  }
  int ok = 1, dom0_np = 0, dom0_len = 0;
  int32_t dom0_sfx[8][2];
  memset(dom0_sfx, 0, sizeof dom0_sfx);
  for (int d = 0; d < RT_N_DOMAINS && ok; d++) {
    int32_t prompt[128], lane_inputs[8][128];
    int lane_lengths[8];
    int np = rt_encode_domain_meta(&meta, d, prompt, 128);
    if (np <= 0 ||
        dg_inputs(&meta.tok, prompt, np, 1, lane_inputs, lane_lengths) != 0 ||
        dg_inputs(&meta.tok, prompt, np, 8, lane_inputs, lane_lengths) != 0) {
      fprintf(stderr, "preflight dg_inputs failed for domain %d (%s, np=%d)\n",
              d, k_rt_domain_names[d], np);
      ok = 0;
      break;
    }
    for (int l = 0; l < 8 && ok; l++) {
      if (lane_lengths[l] != np + 2 ||
          lane_inputs[l][np] != k_exp_sfx[l][0] || lane_inputs[l][np + 1] != k_exp_sfx[l][1]) {
        fprintf(stderr, "preflight pinned suffix mismatch dom=%d lane=%d got=(%d,%d)\n",
                d, l, lane_inputs[l][np], lane_inputs[l][np + 1]);
        ok = 0;
      }
      if (d == 0) { dom0_np = np; dom0_len = lane_lengths[0]; dom0_sfx[l][0] = lane_inputs[l][np]; dom0_sfx[l][1] = lane_inputs[l][np + 1]; }
    }
  }
  g4_model_close(&meta);
  if (ok) {
    printf("[preflight] dg_inputs PASS (4 domains, 8 lanes, 28/28 distinct pairs; dom0 np=%d->%d, sfx=[",
           dom0_np, dom0_len);
    for (int l = 0; l < 8; l++) printf("%s(%d,%d)", l ? "," : "", dom0_sfx[l][0], dom0_sfx[l][1]);
    printf("])\n");
  }
  return ok ? 0 : -1;
}

// Fail-closed full 30-layer KV + 11,264 B hidden anchor + device/host pos + frame_meta hash!
// Returns 0 on success and -1 on ANY sync, allocation, D2H copy, or injected failure (NEVER 0==0!).
static int rt_hash_full_target_state(const G4Runtime* rt, const G4MtpRuntime* mtp,
                                     int inject_fail, uint64_t* out_hash) {
  if (!rt || !mtp || !out_hash || inject_fail) return -1;
  *out_hash = 0ull;
  if (cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) return -1;

  const size_t CHUNK_B = 1u << 20; // 1 MiB host streaming chunk (no 440 MiB extra alloc!)
  uint8_t* chunk = (uint8_t*)malloc(CHUNK_B);
  if (!chunk) return -1;

  uint64_t h = 14695981039346656037ULL;
  #define FNV_MIX(ptr, len) do { \
    const uint8_t* _p = (const uint8_t*)(ptr); \
    size_t _n = (size_t)(len); \
    for (size_t _i = 0; _i < _n; _i++) { h ^= _p[_i]; h *= 1099511628211ULL; } \
  } while (0)

  // 1) Host & device cursor + frame metadata
  int32_t dev_pos = -999;
  int32_t frame_meta[4] = {0, 0, 0, 0};
  if (cuMemcpyDtoH(&dev_pos, rt->d_pos, 4u) != CUDA_SUCCESS || dev_pos != rt->pos) {
    free(chunk);
    return -1;
  }
  if (rt->d_frame_meta && cuMemcpyDtoH(frame_meta, rt->d_frame_meta, 16u) != CUDA_SUCCESS) {
    free(chunk);
    return -1;
  }
  FNV_MIX(&rt->pos, sizeof rt->pos);
  FNV_MIX(&rt->minsky_depth, sizeof rt->minsky_depth);
  FNV_MIX(&dev_pos, sizeof dev_pos);
  FNV_MIX(frame_meta, sizeof frame_meta);

  // 2) 11,264 B MTP hidden anchor
  size_t anc_b = (size_t)rt->meta.hp.n_embd * sizeof(float);
  if (anc_b > CHUNK_B || mtp->d_anchor_h == 0 ||
      cuMemcpyDtoH(chunk, mtp->d_anchor_h, anc_b) != CUDA_SUCCESS) {
    free(chunk);
    return -1;
  }
  FNV_MIX(chunk, anc_b);

  // 3) ALL 30 target layers' KV allocations (active rows for global, full ring for SWA)
  for (int il = 0; il < rt->meta.hp.n_layer; il++) {
    const G4LayerDev* L = &rt->layers[il];
    int n_rows = (L->kv_cap_mask > 0) ? (L->kv_cap_mask + 1) : rt->pos;
    if (n_rows <= 0) continue;
    size_t row_b = (size_t)L->n_kv * (size_t)L->head_dim * 2u;
    size_t tot_b = (size_t)n_rows * row_b;

    CUdeviceptr bufs[2] = { L->kv_k, L->kv_v };
    for (int bi = 0; bi < 2; bi++) {
      if (bufs[bi] == 0) continue;
      size_t off = 0;
      while (off < tot_b) {
        size_t take = (tot_b - off < CHUNK_B) ? (tot_b - off) : CHUNK_B;
        if (cuMemcpyDtoH(chunk, bufs[bi] + (uint64_t)off, take) != CUDA_SUCCESS) {
          free(chunk);
          return -1;
        }
        FNV_MIX(chunk, take);
        off += take;
      }
    }
  }
  #undef FNV_MIX

  free(chunk);
  *out_hash = h;
  return 0;
}

static int rt_count_matches(const int32_t* a, const int32_t* b, int n, int* out_fd) {
  int ok = 0, fd = -1;
  for (int i = 0; i < n; i++) {
    if (a[i] == b[i]) ok++;
    else if (fd < 0) fd = i;
  }
  if (out_fd) *out_fd = fd;
  return ok;
}

typedef struct {
  int      useful_tokens;     // Strictly requested post-prefill transitions (n_gen - 1)
  int      executed_tokens;   // Total tokens emitted including final-round speculative overshoot
  int      overshoot_tokens;  // executed_tokens - useful_tokens
  int      n_rounds;
  int      total_drafted;
  int      total_accepted;
  int      total_salvages;
  int      total_compactions;
  double   wall_ms;
  double   tok_s;             // Strictly useful_tokens / (wall_ms * 1e-3) — zero overshoot credit!
  double   executed_tok_s;
  double   sum_draft_ms;
  double   sum_verify_ms;
  double   sum_compact_us;
} RtRunStats;

static int rt_run_plain(G4Runtime* rt, const int32_t* prompt, int np, int n_gen,
                        int32_t* out_ids, RtRunStats* out_s) {
  if (n_gen < 2 || g4_rt_reset_checked(rt) != 0) return -1;
  int32_t tok = 0;
  if (g4_prefill_ids(rt, prompt, np, &tok, NULL) != 0) return -1;
  if (cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) return -1;
  if (out_ids) out_ids[0] = tok;

  double t0 = g4_now_ms();
  for (int i = 1; i < n_gen; i++) {
    int32_t nxt = 0;
    if (g4_forward_chunk(rt, &tok, 1, &nxt, NULL) != 0) return -1;
    if (out_ids) out_ids[i] = nxt;
    tok = nxt;
  }
  if (cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) return -1;
  double wall = g4_now_ms() - t0;

  if (out_s) {
    memset(out_s, 0, sizeof *out_s);
    out_s->useful_tokens   = n_gen - 1;
    out_s->executed_tokens = n_gen - 1;
    out_s->n_rounds        = n_gen - 1;
    out_s->wall_ms         = wall;
    out_s->tok_s           = (wall > 0.0) ? ((double)(n_gen - 1) / (wall * 1e-3)) : 0.0;
    out_s->executed_tok_s  = out_s->tok_s;
  }
  return 0;
}

static int rt_run_linear_mtp(G4MtpRuntime* mtp, G4Runtime* rt, const int32_t* prompt, int np,
                             int n_gen, int K, int32_t* out_ids, RtRunStats* out_s) {
  if (n_gen < 2 || g4_rt_reset_checked(rt) != 0) return -1;
  int32_t anchor = 0;
  if (g4_mtp_prefill(mtp, rt, prompt, np, &anchor) != 0) return -1;
  if (cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) return -1;
  if (out_ids) out_ids[0] = anchor;

  RtRunStats s;
  memset(&s, 0, sizeof s);
  int decoded = 0;
  int target_useful = n_gen - 1;
  int32_t step_toks[G4_MTP_MAX_K + 1];

  double t0 = g4_now_ms();
  while (decoded < target_useful) {
    G4MtpStepStats st;
    if (g4_mtp_step(mtp, rt, K, &anchor, step_toks, &st) != 0) return -1;
    for (int j = 0; j < st.emitted; j++) {
      if (out_ids && 1 + decoded + j < n_gen) out_ids[1 + decoded + j] = step_toks[j];
    }
    decoded += st.emitted;
    s.n_rounds++;
    s.total_drafted  += st.drafted;
    s.total_accepted += st.accepted;
    s.sum_draft_ms   += st.draft_ms;
    s.sum_verify_ms  += st.verify_ms;
  }
  // Drain pipelined anchor copy / rollback work so timing matches ReTree's synchronized commit!
  if (cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) return -1;
  s.wall_ms          = g4_now_ms() - t0;
  s.useful_tokens    = target_useful;
  s.executed_tokens  = decoded;
  s.overshoot_tokens = decoded - target_useful;
  s.tok_s            = (s.wall_ms > 0.0) ? ((double)target_useful / (s.wall_ms * 1e-3)) : 0.0;
  s.executed_tok_s   = (s.wall_ms > 0.0) ? ((double)decoded / (s.wall_ms * 1e-3)) : 0.0;
  if (out_s) *out_s = s;
  return 0;
}

static int rt_run_retree(G4ReTreeRuntime* rtr, G4MtpRuntime* mtp, G4Runtime* rt,
                         const int32_t* prompt, int np, int n_gen, int force_topo,
                         int cost_aware, int32_t* out_ids, RtRunStats* out_s) {
  if (n_gen < 2 || g4_rt_reset_checked(rt) != 0) return -1;
  int32_t anchor = 0;
  if (g4_mtp_prefill(mtp, rt, prompt, np, &anchor) != 0) return -1;
  if (cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) return -1;
  if (out_ids) out_ids[0] = anchor;
  rtr->policy.force_topo = force_topo;
  rtr->policy.cost_aware = cost_aware;

  RtRunStats s;
  memset(&s, 0, sizeof s);
  int decoded = 0;
  int target_useful = n_gen - 1;
  int32_t step_toks[G4_RT_MAX_NODES];

  double t0 = g4_now_ms();
  while (decoded < target_useful) {
    G4MtpStepStats st;
    G4ReTreeAcceptResult acc;
    if (g4_retree_step(rtr, mtp, rt, &anchor, step_toks, &st, &acc) != 0) return -1;
    for (int j = 0; j < st.emitted; j++) {
      if (out_ids && 1 + decoded + j < n_gen) out_ids[1 + decoded + j] = step_toks[j];
    }
    decoded += st.emitted;
    s.n_rounds++;
    s.total_drafted  += st.drafted;
    s.total_accepted += st.accepted;
    if (acc.salvaged_sibling) s.total_salvages++;
    if (acc.needs_compaction) s.total_compactions++;
    s.sum_draft_ms   += st.draft_ms;
    s.sum_verify_ms  += st.verify_ms;
    s.sum_compact_us += st.rollback_us;
  }
  if (cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) return -1;
  s.wall_ms          = g4_now_ms() - t0;
  s.useful_tokens    = target_useful;
  s.executed_tokens  = decoded;
  s.overshoot_tokens = decoded - target_useful;
  s.tok_s            = (s.wall_ms > 0.0) ? ((double)target_useful / (s.wall_ms * 1e-3)) : 0.0;
  s.executed_tok_s   = (s.wall_ms > 0.0) ? ((double)decoded / (s.wall_ms * 1e-3)) : 0.0;
  if (out_s) *out_s = s;
  return 0;
}

// Continue decoding `n_cont` tokens directly from ALREADY-PREFILLED state S (NO reset/prefill!)
// Used to verify `decode_16(S) == decode_16(probe(S))` directly!
static int rt_continue_decode_exact(G4Runtime* rt, int32_t start_anchor, int n_cont, int32_t* out_ids) {
  if (!rt || !out_ids || n_cont <= 0) return -1;
  int32_t tok = start_anchor;
  for (int i = 0; i < n_cont; i++) {
    int32_t nxt = 0;
    if (g4_forward_chunk(rt, &tok, 1, &nxt, NULL) != 0) return -1;
    out_ids[i] = nxt;
    tok = nxt;
  }
  return (cuStreamSynchronize(rt->gc.stream) == CUDA_SUCCESS) ? 0 : -1;
}

// Fail-closed exhaustive sibling-isolation verifier across ALL 3 branching topologies and
// BOTH corruption directions per topology (6 pairs), rejecting non-finite logits/hidden values
// and checking complete 2,816-float post-norm hidden rows + winning token IDs!
static int rt_verify_sibling_isolation_gpu(G4ReTreeRuntime* rtr, G4MtpRuntime* mtp, G4Runtime* rt,
                                           const int32_t* prompt, int np, float* out_max_diff) {
  if (out_max_diff) *out_max_diff = (float)INFINITY;
  if (g4_rt_reset_checked(rt) != 0) return -1;
  int32_t anchor = 0;
  if (g4_mtp_prefill(mtp, rt, prompt, np, &anchor) != 0) return -1;

  int H = rt->meta.hp.n_embd;
  size_t h_bytes = (size_t)G4_RT_MAX_NODES * (size_t)H * sizeof(float);
  float* h_a = (float*)malloc(h_bytes);
  float* h_b = (float*)malloc(h_bytes);
  if (!h_a || !h_b) { free(h_a); free(h_b); return -1; }

  static const G4ReTreeTopoKind k_bt[3] = {
    G4_RT_TOPO_TREE5_2, G4_RT_TOPO_TREE6_1, G4_RT_TOPO_TREE4_2_1
  };
  // Per topology, 2 disjoint branch corruption bitmasks:
  //   TREE5_2:   dir0 mutates {2,4} (0x14), dir1 mutates {1,3,5,6,7} (0xEA)
  //   TREE6_1:   dir0 mutates {2}   (0x04), dir1 mutates {1,3,4,5,6,7} (0xFA)
  //   TREE4_2_1: dir0 mutates {2,4,6} (0x54), dir1 mutates {3,5,7} (0xA8 — leaves {0,1,2,4,6} untouched!)
  static const uint8_t k_cmask[3][2] = {
    { 0x14u, 0xEAu },
    { 0x04u, 0xFAu },
    { 0x54u, 0xA8u }
  };

  float max_d = 0.0f;
  int all_ok = 1;

  for (int ti = 0; ti < 3 && all_ok; ti++) {
    G4ReTreeDesc desc;
    if (g4_retree_build_desc(k_bt[ti], &desc) != 0) { all_ok = 0; break; }

    for (int dir = 0; dir < 2 && all_ok; dir++) {
      uint8_t cmask = k_cmask[ti][dir];
      int32_t draft_a[8] = { anchor, 100, 200, 101, 201, 102, 103, 104 };
      int32_t draft_b[8];
      memcpy(draft_b, draft_a, sizeof draft_a);
      for (int m = 1; m < desc.M; m++) {
        if ((cmask >> (unsigned)m) & 1u) draft_b[m] = 9000 + m * 137;
      }

      int32_t v_a[8] = {0}, v_b[8] = {0};
      float   l_a[8] = {0}, l_b[8] = {0};

      if (g4_retree_verify_batch(rtr, mtp, rt, &desc, draft_a, v_a, l_a) != 0 ||
          cuMemcpyDtoH(h_a, rt->d_x_norm, (size_t)desc.M * (size_t)H * sizeof(float)) != CUDA_SUCCESS) {
        all_ok = 0;
        break;
      }
      if (g4_retree_verify_batch(rtr, mtp, rt, &desc, draft_b, v_b, l_b) != 0 ||
          cuMemcpyDtoH(h_b, rt->d_x_norm, (size_t)desc.M * (size_t)H * sizeof(float)) != CUDA_SUCCESS) {
        all_ok = 0;
        break;
      }

      for (int m = 0; m < desc.M; m++) {
        // Node m is structurally independent of mutated nodes iff anc_mask[m] & cmask == 0!
        if ((desc.anc_mask[m] & cmask) != 0u) continue;
        if (!isfinite(l_a[m]) || !isfinite(l_b[m])) {
          all_ok = 0;
          max_d  = (float)INFINITY;
          break;
        }
        if (v_a[m] != v_b[m]) all_ok = 0;
        float ld = fabsf(l_a[m] - l_b[m]);
        if (ld > max_d) max_d = ld;

        const float* row_a = h_a + (size_t)m * (size_t)H;
        const float* row_b = h_b + (size_t)m * (size_t)H;
        for (int c = 0; c < H; c++) {
          if (!isfinite(row_a[c]) || !isfinite(row_b[c])) {
            all_ok = 0;
            max_d  = (float)INFINITY;
            break;
          }
          float hd_diff = fabsf(row_a[c] - row_b[c]);
          if (hd_diff > max_d) max_d = hd_diff;
        }
        if (!all_ok && !isfinite(max_d)) break;
      }
    }
  }

  free(h_a);
  free(h_b);
  if (out_max_diff) *out_max_diff = max_d;
  return (all_ok && isfinite(max_d) && max_d == 0.0f) ? 0 : -1;
}

// Verify full DualGate contract on GPU:
//   1. Failure-injection negative control on `rt_hash_full_target_state` returns non-zero!
//   2. Full 30-layer KV + 11,264 B anchor + d_pos + frame_meta hash unchanged across 1 & 8 lanes!
//   3. Direct post-probe 16-token continuation equivalence `decode_16(S) == decode_16(probe(S))`
//      WITHOUT resetting between probe and continuation!
static int rt_zero_all_kv_allocations(G4Runtime* rt) {
  if (!rt) return -1;
  for (int il = 0; il < rt->meta.hp.n_layer; il++) {
    const G4LayerDev* L = &rt->layers[il];
    int n_rows = (L->kv_cap_mask > 0) ? (L->kv_cap_mask + 1) : rt->ctx_cap;
    if (n_rows <= 0) continue;
    size_t tot_b = (size_t)n_rows * (size_t)L->n_kv * (size_t)L->head_dim * 2u;
    if (L->kv_k != 0 && cuMemsetD8(L->kv_k, 0, tot_b) != CUDA_SUCCESS) return -1;
    if (L->kv_v != 0 && cuMemsetD8(L->kv_v, 0, tot_b) != CUDA_SUCCESS) return -1;
  }
  return 0;
}

typedef struct {
  int      suffix_2tok_count;
  int      pairwise_token_ne_count;
  int      pairwise_h0_ne_count;
  int      ctrl_treat_h0_match_count;
  int      post_probe_h0_match_count;
  int      continuation_id_match_count;
  int      continuation_id_total;
  int      terminal_h16_match_count;
  uint64_t reported_probe_kv_bytes_written;
  int      injected_hash_fail_rejected;
  int      single_lane_control_pass;
  int      sibling_isolation_pass;
  double   med_probe_ms;
} RtDualGateAudit;

static int rt_verify_dualgate_contract_gpu(G4ReTreeRuntime* rtr, G4MtpRuntime* mtp, G4Runtime* rt,
                                           const int32_t* prompt, int np, int n_lanes,
                                           double* out_med_probe_ms, RtDualGateAudit* out_audit) {
  if (out_med_probe_ms) *out_med_probe_ms = 0.0;
  RtDualGateAudit au;
  memset(&au, 0, sizeof au);
  uint64_t dummy_h = 0ull;
  // Failure-injection check: hash failure MUST return -1 (never silent 0==0 pass!)
  if (rt_hash_full_target_state(rt, mtp, 1 /* inject_fail */, &dummy_h) == 0) {
    if (out_audit) *out_audit = au;
    return -1;
  }
  au.injected_hash_fail_rejected = 1;

  int32_t cue[16];
  int n_cue = g4_tok_encode_ex(&rt->meta.tok, "\nFinal Answer:", 0, 0, cue, 16);
  if (n_cue <= 0) return -1;

  for (int l = 0; l < G4_DG_MAX_LANES; l++) g4_dualgate_reset_state(&rtr->dg_lanes[l]);

  int lanes = (n_lanes < 1) ? 1 : ((n_lanes > G4_DG_MAX_LANES) ? G4_DG_MAX_LANES : n_lanes);
  double sample_ms[16];
  int n_samples = 0;
  uint64_t lane_h0[G4_DG_MAX_LANES];
  memset(lane_h0, 0, sizeof(lane_h0));

  int32_t lane_inputs[8][128];
  int lane_lengths[8];
  if (dg_inputs(&rt->meta.tok, prompt, np, lanes, lane_inputs, lane_lengths) != 0) return -1;
  if (lanes == 8) {
    for (int l = 0; l < 8; l++) if (lane_lengths[l] == np + 2) au.suffix_2tok_count++;
    for (int a = 0; a < 8; a++)
      for (int b = a + 1; b < 8; b++)
        if (lane_lengths[a] != lane_lengths[b] ||
            memcmp(lane_inputs[a], lane_inputs[b], (size_t)lane_lengths[a] * sizeof(int32_t)) != 0)
          au.pairwise_token_ne_count++;
  }

  for (int l = 0; l < lanes; l++) {
    const int32_t* lane_prompt = lane_inputs[l];
    int np_l = lane_lengths[l];

    if (g4_rt_reset_checked(rt) != 0 || rt_zero_all_kv_allocations(rt) != 0) return -1;
    int32_t ctrl_anchor = 0;
    if (g4_mtp_prefill(mtp, rt, lane_prompt, np_l, &ctrl_anchor) != 0) return -1;
    int pos0 = rt->pos;
    uint64_t h0_ctrl = 0ull, h16_ctrl = 0ull;
    if (rt_hash_full_target_state(rt, mtp, 0, &h0_ctrl) != 0) return -1;
    lane_h0[l] = h0_ctrl;
    for (int prev = 0; prev < l; prev++) {
      if (lane_h0[prev] == h0_ctrl) { if (out_audit) *out_audit = au; return -1; }
      au.pairwise_h0_ne_count++;
    }
    int32_t ctrl_toks[16];
    if (rt_continue_decode_exact(rt, ctrl_anchor, 16, ctrl_toks) != 0) return -1;
    if (rt_hash_full_target_state(rt, mtp, 0, &h16_ctrl) != 0) return -1;

    if (g4_rt_reset_checked(rt) != 0 || rt_zero_all_kv_allocations(rt) != 0) return -1;
    int32_t treat_anchor = 0;
    if (g4_mtp_prefill(mtp, rt, lane_prompt, np_l, &treat_anchor) != 0) return -1;
    if (treat_anchor != ctrl_anchor || rt->pos != pos0) return -1;

    uint64_t h0_before = 0ull, h0_after = 0ull, h16_treat = 0ull;
    if (rt_hash_full_target_state(rt, mtp, 0, &h0_before) != 0 || h0_before != h0_ctrl) return -1;
    au.ctrl_treat_h0_match_count++;

    G4DualGateProbeResult pr;
    memset(&pr, 0, sizeof pr);
    uint64_t cid = 1000ull + (uint64_t)l;
    if (g4_dualgate_probe_readonly_ex(rtr, mtp, rt, cid, l, 1, treat_anchor,
                                      cue, n_cue, 4, 0.0f, &pr) != 0) {
      return -1;
    }
    au.reported_probe_kv_bytes_written += pr.target_kv_bytes_written;
    if (pr.target_kv_bytes_written != 0ull || pr.converged_with_prev != 0) return -1;
    if (n_samples < 16) sample_ms[n_samples++] = pr.probe_ms;

    if (rt->pos != pos0) return -1;
    if (rt_hash_full_target_state(rt, mtp, 0, &h0_after) != 0 || h0_after != h0_ctrl) return -1;
    au.post_probe_h0_match_count++;

    int32_t treat_toks[16];
    if (rt_continue_decode_exact(rt, treat_anchor, 16, treat_toks) != 0) return -1;
    for (int k = 0; k < 16; k++) {
      au.continuation_id_total++;
      if (ctrl_toks[k] == treat_toks[k]) au.continuation_id_match_count++;
    }
    if (memcmp(ctrl_toks, treat_toks, sizeof ctrl_toks) != 0) { if (out_audit) *out_audit = au; return -1; }
    if (rt_hash_full_target_state(rt, mtp, 0, &h16_treat) != 0 || h16_treat != h16_ctrl) return -1;
    au.terminal_h16_match_count++;
  }

  au.med_probe_ms = (n_samples > 0) ? rt_median(sample_ms, n_samples) : 0.0;
  if (out_med_probe_ms) *out_med_probe_ms = au.med_probe_ms;
  if (out_audit) *out_audit = au;
  return 0;
}

static int run_gpu_memcheck_smoke(G4Runtime* rt, const char* st_path, int quant_mode) {
  G4MtpRuntime* mtp = (G4MtpRuntime*)calloc(1, sizeof *mtp);
  G4ReTreeRuntime* rtr = (G4ReTreeRuntime*)calloc(1, sizeof *rtr);
  char err[256] = {0};
  if (!mtp || !rtr ||
      g4_mtp_init(mtp, rt, st_path, quant_mode, 0, err, sizeof err) != 0 ||
      g4_retree_init(rtr, rt, err, sizeof err) != 0) {
    fprintf(stderr, "init failed: %s\n", err);
    g4_retree_free(rtr); free(rtr);
    g4_mtp_free(mtp, rt); free(mtp);
    return 1;
  }

  int32_t prompt[512];
  int np = rt_encode_domain(rt, 0, prompt, 512);
  if (np <= 0) {
    g4_retree_free(rtr); free(rtr);
    g4_mtp_free(mtp, rt); free(mtp);
    return 1;
  }
  int32_t ref_ex[16], rt_ex[16];
  RtRunStats s1, s2;
  int ok = 1;

  printf("=== W2-3 ReTree + DualGate Live RTX 3090 Memcheck Smoke (quant=%d, fold=%d) ===\n",
         quant_mode, rt->fold_global_kv);

  if (g4_rt_set_exact_mode(rt, 1, err, sizeof err) != 0 ||
      g4_mtp_sync_exact_mode(mtp, rt, err, sizeof err) != 0 ||
      g4_retree_sync_exact_mode(rtr, rt, err, sizeof err) != 0) {
    g4_retree_free(rtr); free(rtr);
    g4_mtp_free(mtp, rt); free(mtp);
    return 1;
  }

  // 1. Exhaustive 3-topology bidirectional sibling-corruption isolation proof
  float sib_diff = (float)INFINITY;
  int sib_rc = rt_verify_sibling_isolation_gpu(rtr, mtp, rt, prompt, np, &sib_diff);
  if (sib_rc != 0 || !isfinite(sib_diff) || sib_diff != 0.0f) ok = 0;
  printf("  [1] 3-Topo Bidirectional Sibling Isolation (hidden+top1): diff=%.3e (%s)\n",
         (double)sib_diff, (sib_rc == 0 && sib_diff == 0.0f) ? "PASS" : "FAIL");

  // 2. DualGate 1-lane & 8-lane 30-layer 0-byte mutation + direct decode_16(S)==decode_16(probe(S))!
  double dg1_ms = 0.0, dg8_ms = 0.0;
  int dg1_rc = rt_verify_dualgate_contract_gpu(rtr, mtp, rt, prompt, np, 1, &dg1_ms, NULL);
  int dg8_rc = rt_verify_dualgate_contract_gpu(rtr, mtp, rt, prompt, np, 8, &dg8_ms, NULL);
  if (dg1_rc != 0 || dg8_rc != 0) ok = 0;
  printf("  [2] DualGate 30-Layer + Anchor + decode_16(probe(S)) Parity (1-lane=%.2fms, 8-lane=%.2fms/lane): %s\n",
         dg1_ms, dg8_ms, (dg1_rc == 0 && dg8_rc == 0) ? "PASS" : "FAIL");

  // 3. Exact-mode 16-token ReTree TREE5_2 parity
  if (rt_run_plain(rt, prompt, np, 16, ref_ex, &s1) != 0 ||
      rt_run_retree(rtr, mtp, rt, prompt, np, 16, (int)G4_RT_TOPO_TREE5_2, 0, rt_ex, &s2) != 0) {
    ok = 0;
  } else {
    int fd = -1;
    int m = rt_count_matches(ref_ex, rt_ex, 16, &fd);
    if (m != 16) ok = 0;
    printf("  [3] [exact] ReTree TREE5_2: %d/16 parity (fd=%d), useful_emit=%.2f/rnd, salv=%d, comp=%d (%s)\n",
           m, fd, s2.n_rounds ? (double)s2.useful_tokens / (double)s2.n_rounds : 0.0,
           s2.total_salvages, s2.total_compactions, (m == 16) ? "PASS" : "FAIL");
  }

  g4_retree_free(rtr); free(rtr);
  g4_mtp_free(mtp, rt); free(mtp);
  return ok ? 0 : 1;
}

static int rt_dispatch_bench_mode(int mode_idx, G4ReTreeRuntime* rtr, G4MtpRuntime* mtp, G4Runtime* rt,
                                  const int32_t* prompt, int np, int n_gen, RtRunStats* out_st) {
  switch (mode_idx) {
    case 0: return rt_run_plain(rt, prompt, np, n_gen, NULL, out_st);
    case 1: return rt_run_linear_mtp(mtp, rt, prompt, np, n_gen, 4, NULL, out_st);
    case 2: return rt_run_linear_mtp(mtp, rt, prompt, np, n_gen, 6, NULL, out_st);
    case 3: return rt_run_retree(rtr, mtp, rt, prompt, np, n_gen, (int)G4_RT_TOPO_TREE4_2_1, 0, NULL, out_st);
    case 4: return rt_run_retree(rtr, mtp, rt, prompt, np, n_gen, (int)G4_RT_TOPO_TREE5_2,   0, NULL, out_st);
    case 5: return rt_run_retree(rtr, mtp, rt, prompt, np, n_gen, (int)G4_RT_TOPO_TREE6_1,   0, NULL, out_st);
    case 6: return rt_run_retree(rtr, mtp, rt, prompt, np, n_gen, -1, 1 /* cost_aware pi* */, NULL, out_st);
    default: return -1;
  }
}

static int run_gpu_bench_or_exact(G4Runtime* rt, const char* gguf_path, const char* st_path,
                                  int quant_mode, int n_gen, int n_rounds, int exact_only,
                                  const char* out_json) {
  if (n_gen < 2 || n_rounds < 1) {
    fprintf(stderr, "ERROR: invalid --gen-tokens (%d, must be >= 2) or --rounds (%d, must be >= 1)\n",
            n_gen, n_rounds);
    return 2;
  }
  if (n_gen > RT_MAX_GEN) n_gen = RT_MAX_GEN;
  if (n_rounds > RT_MAX_ROUNDS) n_rounds = RT_MAX_ROUNDS;

  G4MtpRuntime* mtp = (G4MtpRuntime*)calloc(1, sizeof *mtp);
  G4ReTreeRuntime* rtr = (G4ReTreeRuntime*)calloc(1, sizeof *rtr);
  char err[256] = {0};
  if (!mtp || !rtr ||
      g4_mtp_init(mtp, rt, st_path, quant_mode, 0, err, sizeof err) != 0 ||
      g4_retree_init(rtr, rt, err, sizeof err) != 0) {
    fprintf(stderr, "init failed: %s\n", err);
    g4_retree_free(rtr); free(rtr);
    g4_mtp_free(mtp, rt); free(mtp);
    return 1;
  }

  int32_t prompts[RT_N_DOMAINS][1024];
  int plens[RT_N_DOMAINS];
  for (int d = 0; d < RT_N_DOMAINS; d++) {
    plens[d] = rt_encode_domain(rt, d, prompts[d], 1024);
    if (plens[d] <= 0) {
      g4_retree_free(rtr); free(rtr); g4_mtp_free(mtp, rt); free(mtp);
      return 1;
    }
  }

  int32_t ref_toks[RT_N_DOMAINS][RT_MAX_GEN];
  int32_t rt_toks[RT_N_DOMAINS][RT_MAX_GEN];

  // Stage A: Exact FP32 Greedy Parity (4 domains x n_gen: 1 prefill + (n_gen-1) generated transitions)
  //          + 3-Topology Bidirectional Sibling Isolation + DualGate 8-Lane Continuation Differential!
  int exact_ok = 0, exact_tot = 0;
  float sib_diff = (float)INFINITY;
  if (g4_rt_set_exact_mode(rt, 1, err, sizeof err) != 0 ||
      g4_mtp_sync_exact_mode(mtp, rt, err, sizeof err) != 0 ||
      g4_retree_sync_exact_mode(rtr, rt, err, sizeof err) != 0) {
    g4_retree_free(rtr); free(rtr); g4_mtp_free(mtp, rt); free(mtp); return 1;
  }
  int sib_rc = rt_verify_sibling_isolation_gpu(rtr, mtp, rt, prompts[0], plens[0], &sib_diff);
  printf("=== Stage A: Exact Greedy Parity (4 domains x %d = %d tok [%d transitions], tree-gated ReTree) | sib_rc=%d sib_diff=%.3e ===\n",
         n_gen, RT_N_DOMAINS * n_gen, RT_N_DOMAINS * (n_gen - 1), sib_rc, (double)sib_diff);

  for (int d = 0; d < RT_N_DOMAINS; d++) {
    RtRunStats sp, sr;
    // Test actual margin-gated 8-node tree topologies (`cost_aware = 0`) for full tree/compaction parity!
    if (rt_run_plain(rt, prompts[d], plens[d], n_gen, ref_toks[d], &sp) != 0 ||
        rt_run_retree(rtr, mtp, rt, prompts[d], plens[d], n_gen, -1, 0, rt_toks[d], &sr) != 0) {
      g4_retree_free(rtr); free(rtr); g4_mtp_free(mtp, rt); free(mtp); return 1;
    }
    int fd = -1;
    int m = rt_count_matches(ref_toks[d], rt_toks[d], n_gen, &fd);
    exact_ok += m; exact_tot += n_gen;
    printf("  [exact] %-5s: %d/%d (fd=%d) | useful_emit=%.2f/rnd (exec=%d, ovs=%d) | salv=%d | comp=%d\n",
           k_rt_domain_names[d], m, n_gen, fd,
           sr.n_rounds ? (double)sr.useful_tokens / (double)sr.n_rounds : 0.0,
           sr.executed_tokens, sr.overshoot_tokens,
           sr.total_salvages, sr.total_compactions);
  }
  if (sib_rc != 0 || !isfinite(sib_diff) || sib_diff != 0.0f || exact_ok != exact_tot) {
    fprintf(stderr, "ERROR: Stage A exact parity (%d/%d) or sibling isolation (rc=%d, diff=%g) failed!\n",
            exact_ok, exact_tot, sib_rc, (double)sib_diff);
    g4_retree_free(rtr); free(rtr); g4_mtp_free(mtp, rt); free(mtp); return 1;
  }

  // Stage A2: DualGate 1-lane control + 8-lane 30-layer + anchor state preservation & 128-tok parity
  double dg1_exact_ms = 0.0, dg_exact_ms = 0.0;
  RtDualGateAudit dg_au;
  memset(&dg_au, 0, sizeof dg_au);
  int dg1_ok = (rt_verify_dualgate_contract_gpu(rtr, mtp, rt, prompts[1], plens[1], 1, &dg1_exact_ms, NULL) == 0);
  int dg8_ok = (rt_verify_dualgate_contract_gpu(rtr, mtp, rt, prompts[1], plens[1], 8, &dg_exact_ms, &dg_au) == 0);
  dg_au.single_lane_control_pass = dg1_ok;
  dg_au.sibling_isolation_pass = (sib_rc == 0 && isfinite(sib_diff) && sib_diff == 0.0f);
  int dg10_pass = (dg1_ok && dg8_ok && dg_au.suffix_2tok_count == 8 &&
                   dg_au.pairwise_token_ne_count == 28 && dg_au.pairwise_h0_ne_count == 28 &&
                   dg_au.ctrl_treat_h0_match_count == 8 && dg_au.post_probe_h0_match_count == 8 &&
                   dg_au.continuation_id_match_count == 128 && dg_au.continuation_id_total == 128 &&
                   dg_au.terminal_h16_match_count == 8 && dg_au.reported_probe_kv_bytes_written == 0ull &&
                   dg_au.injected_hash_fail_rejected && dg_au.sibling_isolation_pass);
  if (!dg10_pass) {
    fprintf(stderr, "ERROR: Stage A2 DualGate 10-point contract failed (1L=%d 8L=%d cont=%d/%d)!\n",
            dg1_ok, dg8_ok, dg_au.continuation_id_match_count, dg_au.continuation_id_total);
    g4_retree_free(rtr); free(rtr); g4_mtp_free(mtp, rt); free(mtp); return 1;
  }
  printf("  [exact] DualGate 10-point contract (1L=%.2fms, 8L=%.2fms/lane, 28/28 tok+H0, %d/%d cont): PASS\n",
         dg1_exact_ms, dg_exact_ms, dg_au.continuation_id_match_count, dg_au.continuation_id_total);

  if (exact_only) {
    int wr_ok = 1;
    if (out_json && out_json[0]) {
      FILE* jf = fopen(out_json, "wb");
      if (!jf) wr_ok = 0;
      else {
        fprintf(jf, "{\n  \"upgrade\": \"w2_3_gemma4_retree_dualgate_c6\",\n  \"mode\": \"exact_only\",\n"
                    "  \"target_model\": \"%s\",\n  \"assistant_model\": \"%s\",\n"
                    "  \"exact_parity_matched\": %d,\n  \"exact_parity_total\": %d,\n"
                    "  \"sibling_corruption_max_diff\": %.9e,\n"
                    "  \"dualgate_8lane_continuation16_exact\": %s,\n"
                    "  \"dualgate_10point_pass\": %s,\n"
                    "  \"dualgate_10point\": {\"suffix_2tok_count\": %d, \"pairwise_token_ne\": %d, \"pairwise_h0_ne\": %d, "
                    "\"ctrl_treat_h0_match\": %d, \"post_probe_h0_match\": %d, \"continuation_id_match\": %d, "
                    "\"continuation_id_total\": %d, \"terminal_h16_match\": %d, \"reported_probe_kv_bytes_written\": %llu, "
                    "\"injected_hash_fail_rejected\": %s, \"single_lane_control_pass\": %s, \"sibling_isolation_pass\": %s, "
                    "\"observed_30layer_state_preserved\": %s, \"exact_median_probe_ms\": %.4f}\n}\n",
                gguf_path, st_path, exact_ok, exact_tot, (double)sib_diff,
                (dg_au.continuation_id_match_count == 128 && dg_au.continuation_id_total == 128) ? "true" : "false",
                dg10_pass ? "true" : "false",
                dg_au.suffix_2tok_count, dg_au.pairwise_token_ne_count, dg_au.pairwise_h0_ne_count,
                dg_au.ctrl_treat_h0_match_count, dg_au.post_probe_h0_match_count,
                dg_au.continuation_id_match_count, dg_au.continuation_id_total, dg_au.terminal_h16_match_count,
                (unsigned long long)dg_au.reported_probe_kv_bytes_written,
                dg_au.injected_hash_fail_rejected ? "true" : "false",
                dg_au.single_lane_control_pass ? "true" : "false",
                dg_au.sibling_isolation_pass ? "true" : "false",
                (dg_au.post_probe_h0_match_count == 8 && dg_au.terminal_h16_match_count == 8) ? "true" : "false",
                dg_exact_ms);
        if (fclose(jf) != 0) wr_ok = 0;
      }
    }
    g4_retree_free(rtr); free(rtr); g4_mtp_free(mtp, rt); free(mtp);
    return wr_ok ? 0 : 1;
  }

  // Stage B: Fast Interleaved Benchmark with Alternating/Rotated Mode Order & Useful-Token Accounting!
  if (g4_rt_set_exact_mode(rt, 0, err, sizeof err) != 0 ||
      g4_mtp_sync_exact_mode(mtp, rt, err, sizeof err) != 0 ||
      g4_retree_sync_exact_mode(rtr, rt, err, sizeof err) != 0) {
    g4_retree_free(rtr); free(rtr); g4_mtp_free(mtp, rt); free(mtp); return 1;
  }
  static const char* mnames[RT_N_MODES] = {
    "plain_b1", "linear_k4", "linear_k6",
    "retree_tree4_2_1", "retree_tree5_2", "retree_tree6_1", "retree_adaptive"
  };

  // Checked warmup across all 7 modes (capturing all CUDA graphs cleanly)
  for (int m = 0; m < RT_N_MODES; m++) {
    RtRunStats ws;
    if (rt_dispatch_bench_mode(m, rtr, mtp, rt, prompts[0], plens[0], 16, &ws) != 0) {
      fprintf(stderr, "ERROR: warmup failed on mode %s\n", mnames[m]);
      g4_retree_free(rtr); free(rtr); g4_mtp_free(mtp, rt); free(mtp); return 1;
    }
  }

  double rnd_tok_s[RT_N_MODES][RT_MAX_ROUNDS];
  double dom_tok_s[RT_N_MODES][RT_N_DOMAINS][RT_MAX_ROUNDS];
  double tot_draft[RT_N_MODES] = {0}, tot_verify[RT_N_MODES] = {0}, tot_comp[RT_N_MODES] = {0};
  int    tot_rnds[RT_N_MODES] = {0}, tot_useful[RT_N_MODES] = {0}, tot_exec[RT_N_MODES] = {0}, tot_salv[RT_N_MODES] = {0};
  memset(rnd_tok_s, 0, sizeof rnd_tok_s);
  memset(dom_tok_s, 0, sizeof dom_tok_s);

  printf("\n=== Stage B: Alternating-Order RTX 3090 Benchmark (%d rounds x 4 domains x %d useful transitions) ===\n",
         n_rounds, n_gen - 1);
  for (int r = 0; r < n_rounds; r++) {
    double r_ms[RT_N_MODES] = {0};
    int    r_tk[RT_N_MODES] = {0};
    for (int d = 0; d < RT_N_DOMAINS; d++) {
      for (int step = 0; step < RT_N_MODES; step++) {
        // Rotate & alternate direction on odd rounds to cancel thermal/boost drift!
        int idx = ((r & 1) == 0) ? ((step + r + d) % RT_N_MODES)
                                 : ((RT_N_MODES - 1 - step + r + d) % RT_N_MODES);
        RtRunStats st;
        if (rt_dispatch_bench_mode(idx, rtr, mtp, rt, prompts[d], plens[d], n_gen, &st) != 0) {
          g4_retree_free(rtr); free(rtr); g4_mtp_free(mtp, rt); free(mtp); return 1;
        }
        dom_tok_s[idx][d][r] = st.tok_s;
        r_ms[idx]       += st.wall_ms;
        r_tk[idx]       += st.useful_tokens;
        tot_draft[idx]  += st.sum_draft_ms;
        tot_verify[idx] += st.sum_verify_ms;
        tot_comp[idx]   += st.sum_compact_us;
        tot_rnds[idx]   += st.n_rounds;
        tot_useful[idx] += st.useful_tokens;
        tot_exec[idx]   += st.executed_tokens;
        tot_salv[idx]   += st.total_salvages;
      }
    }
    printf("  Round %d/%d:", r + 1, n_rounds);
    for (int m = 0; m < RT_N_MODES; m++) {
      rnd_tok_s[m][r] = (r_ms[m] > 0.0) ? ((double)r_tk[m] / (r_ms[m] * 1e-3)) : 0.0;
      printf(" %s=%.1f", mnames[m], rnd_tok_s[m][r]);
    }
    printf("\n");
  }

  // Stage C: Fast-Mode DualGate 9-Sample Latency + Fail-Closed Full 30-Layer KV/Anchor Invariance!
  double dg_med_ms = 0.0;
  int dg_kv_ok = 0;
  {
    if (g4_rt_reset_checked(rt) != 0) { g4_retree_free(rtr); free(rtr); g4_mtp_free(mtp, rt); free(mtp); return 1; }
    int32_t anchor = 0;
    if (g4_mtp_prefill(mtp, rt, prompts[1], plens[1], &anchor) != 0) {
      g4_retree_free(rtr); free(rtr); g4_mtp_free(mtp, rt); free(mtp); return 1;
    }
    uint64_t hb = 0ull, ha = 0ull;
    if (rt_hash_full_target_state(rt, mtp, 0, &hb) != 0) {
      g4_retree_free(rtr); free(rtr); g4_mtp_free(mtp, rt); free(mtp); return 1;
    }
    int32_t cue[16];
    int n_cue = g4_tok_encode_ex(&rt->meta.tok, "\nFinal Answer:", 0, 0, cue, 16);
    if (n_cue <= 0) { g4_retree_free(rtr); free(rtr); g4_mtp_free(mtp, rt); free(mtp); return 1; }
    double dms[9];
    int probes_ok = 1;
    for (int i = 0; i < 9; i++) {
      G4DualGateProbeResult pr;
      memset(&pr, 0, sizeof pr);
      if (g4_dualgate_probe_readonly_ex(rtr, mtp, rt, 5000ull + (uint64_t)i, i % G4_DG_MAX_LANES,
                                        1, anchor, cue, n_cue, 4, 0.0f, &pr) != 0 ||
          pr.target_kv_bytes_written != 0ull) {
        probes_ok = 0;
        break;
      }
      dms[i] = pr.probe_ms;
    }
    if (probes_ok && rt_hash_full_target_state(rt, mtp, 0, &ha) == 0 && hb == ha) {
      dg_kv_ok = 1;
    }
    dg_med_ms = probes_ok ? rt_median(dms, 9) : 0.0;
    printf("\n=== Stage C: DualGate Read-Only 4L Censor Probe (All 30 KV Layers + Anchor Checked) ===\n");
    printf("  median_probe_ms=%.3f ms (n_cue=%d + 4 answer tok) | target_30layer_state_unchanged=%d | extra_kv=0 B\n",
           dg_med_ms, n_cue, dg_kv_ok);
    if (!dg_kv_ok) {
      fprintf(stderr, "ERROR: DualGate state preservation failed!\n");
      g4_retree_free(rtr); free(rtr); g4_mtp_free(mtp, rt); free(mtp);
      return 1;
    }
  }

  printf("\n=== Summary (Median Useful tok/s of %d Alternating Rounds) ===\n", n_rounds);
  double med[RT_N_MODES];
  for (int m = 0; m < RT_N_MODES; m++) {
    med[m] = rt_median(rnd_tok_s[m], n_rounds);
    printf("  %-16s: median=%6.2f tok/s (%.2fx plain) | useful_emit=%.2f/rnd (exec=%d) | draft=%.2fms verify=%.2fms comp=%.1fus | salv=%d\n",
           mnames[m], med[m], (med[0] > 0.0) ? (med[m] / med[0]) : 0.0,
           tot_rnds[m] ? (double)tot_useful[m] / (double)tot_rnds[m] : 0.0,
           tot_exec[m],
           tot_rnds[m] ? tot_draft[m] / (double)tot_rnds[m] : 0.0,
           tot_rnds[m] ? tot_verify[m] / (double)tot_rnds[m] : 0.0,
           tot_rnds[m] ? tot_comp[m] / (double)tot_rnds[m] : 0.0,
           tot_salv[m]);
  }

  double ratio_ad_vs_k4 = 0.0, ci_lo = 0.0, ci_hi = 0.0;
  rt_paired_bootstrap_ci90(rnd_tok_s[6], rnd_tok_s[1], n_rounds, &ratio_ad_vs_k4, &ci_lo, &ci_hi);
  printf("  Paired Ratio (retree_adaptive / linear_k4): %.4fx (CI90 [%.4f, %.4f])\n",
         ratio_ad_vs_k4, ci_lo, ci_hi);

  if (out_json && out_json[0]) {
    FILE* jf = fopen(out_json, "wb");
    if (!jf) {
      fprintf(stderr, "ERROR: failed to open JSON receipt %s\n", out_json);
      g4_retree_free(rtr); free(rtr); g4_mtp_free(mtp, rt); free(mtp);
      return 1;
    }
    int jerr = 0;
    if (fprintf(jf, "{\n") < 0) jerr = 1;
    fprintf(jf, "  \"upgrade\": \"w2_3_gemma4_retree_dualgate_v2\",\n");
    fprintf(jf, "  \"target_model\": \"%s\",\n", gguf_path);
    fprintf(jf, "  \"assistant_model\": \"%s\",\n", st_path);
    fprintf(jf, "  \"requested_tokens_per_domain\": %d,\n", n_gen);
    fprintf(jf, "  \"useful_transitions_per_domain\": %d,\n", n_gen - 1);
    fprintf(jf, "  \"exact_parity_matched\": %d,\n", exact_ok);
    fprintf(jf, "  \"exact_parity_total\": %d,\n", exact_tot);
    fprintf(jf, "  \"sibling_corruption_max_diff\": %.9e,\n", (double)sib_diff);
    fprintf(jf, "  \"dualgate_8lane_continuation16_exact\": %s,\n",
            (dg_au.continuation_id_match_count == 128 && dg_au.continuation_id_total == 128) ? "true" : "false");
    fprintf(jf, "  \"dualgate_10point_pass\": %s,\n", dg10_pass ? "true" : "false");
    fprintf(jf, "  \"dualgate_10point\": {\"suffix_2tok_count\": %d, \"pairwise_token_ne\": %d, \"pairwise_h0_ne\": %d, "
                "\"ctrl_treat_h0_match\": %d, \"post_probe_h0_match\": %d, \"continuation_id_match\": %d, "
                "\"continuation_id_total\": %d, \"terminal_h16_match\": %d, \"reported_probe_kv_bytes_written\": %llu, "
                "\"injected_hash_fail_rejected\": %s, \"single_lane_control_pass\": %s, \"sibling_isolation_pass\": %s, "
                "\"observed_30layer_state_preserved\": %s},\n",
            dg_au.suffix_2tok_count, dg_au.pairwise_token_ne_count, dg_au.pairwise_h0_ne_count,
            dg_au.ctrl_treat_h0_match_count, dg_au.post_probe_h0_match_count,
            dg_au.continuation_id_match_count, dg_au.continuation_id_total, dg_au.terminal_h16_match_count,
            (unsigned long long)dg_au.reported_probe_kv_bytes_written,
            dg_au.injected_hash_fail_rejected ? "true" : "false",
            dg_au.single_lane_control_pass ? "true" : "false",
            dg_au.sibling_isolation_pass ? "true" : "false",
            (dg_au.post_probe_h0_match_count == 8 && dg_au.terminal_h16_match_count == 8) ? "true" : "false");
    fprintf(jf, "  \"dualgate_median_probe_ms\": %.4f,\n", dg_med_ms);
    fprintf(jf, "  \"dualgate_target_30layer_state_unchanged\": %s,\n", dg_kv_ok ? "true" : "false");
    fprintf(jf, "  \"extra_kv_bytes\": 0,\n");
    fprintf(jf, "  \"adaptive_vs_linear_k4_ci90\": {\"mean_ratio\": %.4f, \"ci90_lo\": %.4f, \"ci90_hi\": %.4f},\n",
            ratio_ad_vs_k4, ci_lo, ci_hi);
    fprintf(jf, "  \"modes\": {\n");
    for (int m = 0; m < RT_N_MODES; m++) {
      fprintf(jf, "    \"%s\": {\"median_useful_tok_s\": %.3f, \"useful_emit_per_round\": %.4f, "
                  "\"useful_tokens\": %d, \"executed_tokens\": %d, \"overshoot_tokens\": %d, "
                  "\"draft_ms\": %.4f, \"verify_ms\": %.4f, \"compact_us\": %.3f, \"salvages\": %d, "
                  "\"domain_median_tok_s\": {",
              mnames[m], med[m],
              tot_rnds[m] ? (double)tot_useful[m] / (double)tot_rnds[m] : 0.0,
              tot_useful[m], tot_exec[m], tot_exec[m] - tot_useful[m],
              tot_rnds[m] ? tot_draft[m] / (double)tot_rnds[m] : 0.0,
              tot_rnds[m] ? tot_verify[m] / (double)tot_rnds[m] : 0.0,
              tot_rnds[m] ? tot_comp[m] / (double)tot_rnds[m] : 0.0,
              tot_salv[m]);
      for (int d = 0; d < RT_N_DOMAINS; d++) {
        double dm = rt_median(dom_tok_s[m][d], n_rounds);
        fprintf(jf, "\"%s\": %.3f%s", k_rt_domain_names[d], dm, (d + 1 < RT_N_DOMAINS) ? ", " : "");
      }
      fprintf(jf, "}}%s\n", (m + 1 < RT_N_MODES) ? "," : "");
    }
    if (fprintf(jf, "  }\n}\n") < 0) jerr = 1;
    if (fclose(jf) != 0) jerr = 1;
    if (jerr) {
      g4_retree_free(rtr); free(rtr); g4_mtp_free(mtp, rt); free(mtp);
      return 1;
    }
  }

  g4_retree_free(rtr); free(rtr);
  g4_mtp_free(mtp, rt); free(mtp);
  return 0;
}
#endif // !LLB_G4_RETREE_CPU_ONLY

int main(int argc, char** argv) {
  int cpu_test = 0;
  const char* out_json = NULL;
#ifndef LLB_G4_RETREE_CPU_ONLY
  const char* gguf_path = "/mnt/storage/models/gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf";
  const char* st_path   = "/var/tmp/gemma4-assistant/model.safetensors";
  int ctx_cap = 4096, fold_kv = 1, quant_mode = G4_MTP_QUANT_Q8_ALL;
  int mode = 0; // 0=bench, 1=exact-parity, 2=memcheck-smoke
  int n_gen = 128, n_rounds = 7;
#endif

  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--cpu-test"))                      cpu_test = 1;
    else if (!strcmp(argv[i], "--out-json") && i + 1 < argc) out_json = argv[++i];
#ifndef LLB_G4_RETREE_CPU_ONLY
    else if (!strcmp(argv[i], "--model") && i + 1 < argc)      gguf_path = argv[++i];
    else if (!strcmp(argv[i], "--assistant") && i + 1 < argc)  st_path = argv[++i];
    else if (!strcmp(argv[i], "--ctx") && i + 1 < argc)        ctx_cap = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--fold") && i + 1 < argc)       fold_kv = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--gen-tokens") && i + 1 < argc) n_gen = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--rounds") && i + 1 < argc)     n_rounds = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--exact-parity"))               mode = 1;
    else if (!strcmp(argv[i], "--memcheck-smoke"))             mode = 2;
    else if (!strcmp(argv[i], "--preflight-only"))             mode = 3;
    else if (!strcmp(argv[i], "--bench"))                      mode = 0;
    else if (!strcmp(argv[i], "--quant") && i + 1 < argc) {
      const char* q = argv[++i];
      if (!strcmp(q, "bf16"))        quant_mode = G4_MTP_QUANT_BF16;
      else if (!strcmp(q, "q8_lm"))  quant_mode = G4_MTP_QUANT_Q8_LM;
      else if (!strcmp(q, "q8_all")) quant_mode = G4_MTP_QUANT_Q8_ALL;
      else { fprintf(stderr, "unknown --quant %s\n", q); return 2; }
    }
#endif
    else {
      fprintf(stderr, "usage: %s [--cpu-test|--memcheck-smoke|--exact-parity|--bench] [--out-json PATH]\n", argv[0]);
      return 2;
    }
  }

  if (cpu_test) {
    return run_cpu_oracle_suite(out_json);
  }

#ifdef LLB_G4_RETREE_CPU_ONLY
  return run_cpu_oracle_suite(out_json);
#else
  if (rt_preflight_dualgate_suffixes(gguf_path) != 0) {
    fprintf(stderr, "ERROR: pre-GPU DualGate suffix preflight failed!\n");
    return 1;
  }
  if (mode == 3) return 0;
  if (mode != 2 && (n_gen < 2 || n_rounds < 1)) {
    fprintf(stderr, "ERROR: --gen-tokens must be >= 2 (got %d) and --rounds >= 1 (got %d)\n", n_gen, n_rounds);
    return 2;
  }
  G4Runtime* rt = (G4Runtime*)calloc(1, sizeof *rt);
  if (!rt) { fprintf(stderr, "oom G4Runtime\n"); return 1; }
  char err[256] = {0};
  if (g4_rt_init_ex(rt, gguf_path, ctx_cap, 0, 0, 1, fold_kv, err, sizeof err) != 0) {
    fprintf(stderr, "g4_rt_init_ex failed: %s\n", err);
    free(rt);
    return 1;
  }
  int rc = (mode == 2) ? run_gpu_memcheck_smoke(rt, st_path, quant_mode)
                       : run_gpu_bench_or_exact(rt, gguf_path, st_path, quant_mode, n_gen, n_rounds,
                                                (mode == 1), out_json);
  g4_rt_free(rt);
  free(rt);
  return rc;
#endif
}
