// host/llb_gemma4_retree.h — W2-3 Margin-Gated Asymmetric ReTree (M <= 8) +
// DualGate Zero-KV 4-Layer KV-Borrowing Censor for Gemma-4 26B-A4B (Astra Round 2 Hardened).
//
// Additive header layered cleanly on host/llb_gemma4_mtp.h (0 modifications to existing MTP!).
// Define `LLB_G4_RETREE_CPU_ONLY` before including to compile pure C11 CPU tree/salvage/DualGate,
// admission-contract, and cost-aware Kraft-Bayes selector logic with ZERO CUDA headers.
#ifndef LLB_GEMMA4_RETREE_H
#define LLB_GEMMA4_RETREE_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// 1. Pure-C11 ReTree Topology, Ancestor Bitmasks, Cost-Aware Selector & DualGate
// ============================================================================

#define G4_RT_MAX_NODES          8
#define G4_RT_MAX_CHILDREN       2
#define G4_DG_MAX_PROBE_TOKENS  16
#define G4_DG_MAX_CUE_TOKENS    64
#define G4_DG_MAX_LANES          8

typedef enum {
  G4_RT_TOPO_LIN4      = 0,  // Baseline K=4 linear (M=5): 0->1->2->3->4
  G4_RT_TOPO_TREE5_2   = 1,  // Asymmetric 5-spine + d1 alt (M=8): 0->1->3->5->6->7, 0->2->4
  G4_RT_TOPO_TREE6_1   = 2,  // Deep 6-spine + d1 alt (M=8):       0->1->3->4->5->6->7, 0->2
  G4_RT_TOPO_TREE4_2_1 = 3,  // Prose wide 4-spine + d1(2) + d2(1): 0->1->3->5->7, 0->2->4, 1->6
  G4_RT_TOPO_LIN6      = 4,  // High-streak K=6 linear escape (M=7): 0->1->2->3->4->5->6
  G4_RT_TOPO_COUNT     = 5
} G4ReTreeTopoKind;

typedef struct {
  G4ReTreeTopoKind kind;
  int32_t          M;                                        // 1 <= M <= 8
  uint8_t          parent[G4_RT_MAX_NODES];                  // parent[0]=0; parent[m] < m for m>0
  uint8_t          depth[G4_RT_MAX_NODES];                   // RoPE offset from pos0
  uint8_t          anc_mask[G4_RT_MAX_NODES];                // bit r == 1 iff r is ancestor/self of m
  uint8_t          child_cnt[G4_RT_MAX_NODES];
  uint8_t          children[G4_RT_MAX_NODES][G4_RT_MAX_CHILDREN];
  uint64_t         packed_depths;                            // byte m = depth[m]
  uint64_t         packed_anc;                               // byte m = anc_mask[m]
} G4ReTreeDesc;

typedef struct {
  int32_t  emitted_tokens[G4_RT_MAX_NODES];  // accepted drafts + 1 bonus token
  uint8_t  accepted_path[G4_RT_MAX_NODES];   // node indices 0 = path[0] < path[1] < ... < path[L_acc]
  int      n_accepted_drafts;                // L_acc (0 .. max_depth)
  int      n_emitted;                        // L_acc + 1
  int      winner_node;                      // accepted_path[L_acc] (row for next d_anchor_h)
  int      salvaged_sibling;                 // 1 if an alternate non-primary child was taken!
  int      needs_compaction;                 // 1 if any k in 1..L_acc has path[k] != k
  uint64_t packed_path;                      // byte k = accepted_path[k]
} G4ReTreeAcceptResult;

// Cost-aware Kraft-Bayes selector policy:
//   - When `cost_aware == 0`: equal-cost margin gate across {TREE4_2_1, TREE5_2, TREE6_1} using
//     validated finite ordered thresholds `0 <= tau_wide <= tau_deep` (falls back to LIN4 if invalid!).
//   - When `cost_aware != 0`: evaluates pi*(x) = argmax_{j in {LIN4, LIN6, TREE4_2_1, TREE5_2, TREE6_1}}
//     [E_j(x) - rho * T_j], selecting an M=8 tree ONLY when marginal emission gain dE > rho * dT!
typedef struct {
  float            tau_wide;                     // margin < tau_wide -> TREE4_2_1 (default 0.6f)
  float            tau_deep;                     // margin >= tau_deep -> TREE6_1  (default 1.6f)
  int              force_topo;                   // -1 = adaptive, else forced G4ReTreeTopoKind (0..4)
  int              cost_aware;                   // 1 = cost-aware pi*(x) w/ LIN4 & LIN6 escape routes
  float            rho_tok_per_ms;               // reference throughput tok/ms (Round 0 K=4: 0.254305f)
  float            q_cont_prior;                 // conditional continuation rate q in (0, 1) (default 0.78f)
  float            eps_reject0;                  // step-0 neither-top-2 reject mass (default 0.12f)
  float            cost_ms[G4_RT_TOPO_COUNT];    // expected round latency T_j (ms) per topology 0..4
} G4ReTreePolicy;

// Keyed DualGate convergence tracker: prevents cross-continuation, cross-lane, cross-cue,
// same-position, or post-rollback false convergence!
typedef struct {
  uint64_t continuation_id;
  uint64_t cue_hash;
  int      lane_id;
  int      last_probe_pos;
  int      min_pos_separation;                   // default 1 (requires logical position advance >= 1)
  int32_t  last_probe_tokens[G4_DG_MAX_PROBE_TOKENS];
  int      last_n_emitted;
  int      has_prev_probe;
  int      total_probes;
  int      total_converged;
} G4DualGateState;

typedef struct {
  int32_t  probe_tokens[G4_DG_MAX_PROBE_TOKENS];
  int      n_emitted;
  float    mean_top1_margin;
  float    min_top1_margin;
  int      converged_with_prev;
  double   probe_ms;
  uint64_t target_kv_bytes_written;              // Invariant: STRICTLY 0 B!
  uint64_t continuation_id;
  uint64_t cue_hash;
  int      lane_id;
  int      probe_pos;
} G4DualGateProbeResult;

// Pure-C11 Admission Contract Descriptor (shared by CPU oracle tests and live CUDA runtime!)
typedef struct {
  int      paged_enabled;
  int      minsky_depth;
  int      n_layer;
  int      n_vocab;
  int      ctx_cap;
  int      m_max;
  int      pos;
  int      anchor_valid;
  int32_t  anchor_tok;
  int      full_rope_p64_only;
  int      any_missing_kv_v;
  int      any_unfolded_missing_kv_k;
  int      any_folded_global;
} G4ReTreeAdmissionInfo;

static inline int g4_retree_check_admission_info(const G4ReTreeAdmissionInfo* info,
                                                 int require_step_ready,
                                                 char* err, size_t err_cap) {
  if (!info) {
    if (err && err_cap) snprintf(err, err_cap, "null admission info");
    return -1;
  }
  if (info->paged_enabled) {
    if (err && err_cap) snprintf(err, err_cap, "paged KV mode is unsupported by ReTree/DualGate");
    return -1;
  }
  if (info->minsky_depth != 0) {
    if (err && err_cap) snprintf(err, err_cap, "nested minsky stack depth (%d) unsupported by ReTree", info->minsky_depth);
    return -1;
  }
  if (info->n_layer <= 0 || info->n_vocab <= 0 || info->ctx_cap <= 0 || info->m_max < G4_RT_MAX_NODES) {
    if (err && err_cap) snprintf(err, err_cap, "invalid runtime geometry (layers=%d vocab=%d ctx=%d m_max=%d)",
                                 info->n_layer, info->n_vocab, info->ctx_cap, info->m_max);
    return -1;
  }
  if (info->any_missing_kv_v || info->any_unfolded_missing_kv_k) {
    if (err && err_cap) snprintf(err, err_cap, "missing flat KV device allocation (missing_v=%d, missing_k=%d)",
                                 info->any_missing_kv_v, info->any_unfolded_missing_kv_k);
    return -1;
  }
  if (info->any_folded_global && !info->full_rope_p64_only) {
    if (err && err_cap) snprintf(err, err_cap, "folded global tree kernel requires verified 64-pair (25%%) RoPE");
    return -1;
  }
  if (require_step_ready) {
    if (!info->anchor_valid) {
      if (err && err_cap) snprintf(err, err_cap, "assistant hidden anchor is invalid");
      return -1;
    }
    if (info->pos <= 0 || info->pos >= info->ctx_cap) {
      if (err && err_cap) snprintf(err, err_cap, "invalid runtime cursor pos=%d (ctx_cap=%d)", info->pos, info->ctx_cap);
      return -1;
    }
    if (info->anchor_tok < 0 || info->anchor_tok >= info->n_vocab) {
      if (err && err_cap) snprintf(err, err_cap, "anchor_tok=%d out of range [0, %d)", (int)info->anchor_tok, info->n_vocab);
      return -1;
    }
  }
  return 0;
}

static inline const char* g4_retree_topo_name(G4ReTreeTopoKind k) {
  switch (k) {
    case G4_RT_TOPO_LIN4:      return "lin4";
    case G4_RT_TOPO_TREE5_2:   return "tree5_2";
    case G4_RT_TOPO_TREE6_1:   return "tree6_1";
    case G4_RT_TOPO_TREE4_2_1: return "tree4_2_1";
    case G4_RT_TOPO_LIN6:      return "lin6";
    default:                   return "unknown";
  }
}

static inline int g4_retree_finalize_desc(G4ReTreeDesc* d) {
  if (!d || d->M < 1 || d->M > G4_RT_MAX_NODES) return -1;
  memset(d->depth, 0, sizeof d->depth);
  memset(d->anc_mask, 0, sizeof d->anc_mask);
  memset(d->child_cnt, 0, sizeof d->child_cnt);
  memset(d->children, 0, sizeof d->children);
  d->packed_depths = 0ull;
  d->packed_anc = 0ull;

  if (d->parent[0] != 0u) return -1;
  d->depth[0] = 0u;
  d->anc_mask[0] = 1u;

  for (int m = 1; m < d->M; m++) {
    uint8_t p = d->parent[m];
    if ((int)p >= m) return -1;
    if (d->child_cnt[p] >= G4_RT_MAX_CHILDREN) return -1;
    d->children[p][d->child_cnt[p]++] = (uint8_t)m;
    d->depth[m] = (uint8_t)(d->depth[p] + 1u);
    d->anc_mask[m] = (uint8_t)(d->anc_mask[p] | (1u << (unsigned)m));
  }
  for (int m = 0; m < d->M; m++) {
    d->packed_depths |= ((uint64_t)d->depth[m]) << (unsigned)(m * 8);
    d->packed_anc    |= ((uint64_t)d->anc_mask[m]) << (unsigned)(m * 8);
  }
  return 0;
}

static inline int g4_retree_build_desc(G4ReTreeTopoKind kind, G4ReTreeDesc* out) {
  if (!out) return -1;
  memset(out, 0, sizeof *out);
  out->kind = kind;
  switch (kind) {
    case G4_RT_TOPO_LIN4: {
      static const uint8_t p[5] = { 0, 0, 1, 2, 3 };
      out->M = 5;
      memcpy(out->parent, p, 5);
      break;
    }
    case G4_RT_TOPO_TREE5_2: {
      static const uint8_t p[8] = { 0, 0, 0, 1, 2, 3, 5, 6 };
      out->M = 8;
      memcpy(out->parent, p, 8);
      break;
    }
    case G4_RT_TOPO_TREE6_1: {
      static const uint8_t p[8] = { 0, 0, 0, 1, 3, 4, 5, 6 };
      out->M = 8;
      memcpy(out->parent, p, 8);
      break;
    }
    case G4_RT_TOPO_TREE4_2_1: {
      static const uint8_t p[8] = { 0, 0, 0, 1, 2, 3, 1, 5 };
      out->M = 8;
      memcpy(out->parent, p, 8);
      break;
    }
    case G4_RT_TOPO_LIN6: {
      static const uint8_t p[7] = { 0, 0, 1, 2, 3, 4, 5 };
      out->M = 7;
      memcpy(out->parent, p, 7);
      break;
    }
    default:
      return -1;
  }
  return g4_retree_finalize_desc(out);
}

static inline int g4_retree_verify_no_sibling_leak(const G4ReTreeDesc* d) {
  if (!d || d->M < 1 || d->M > G4_RT_MAX_NODES) return -1;
  for (int m = 0; m < d->M; m++) {
    uint8_t expected = 0u;
    int cur = m;
    int hops = 0;
    while (1) {
      expected |= (uint8_t)(1u << (unsigned)cur);
      if (cur == 0) break;
      if ((int)d->parent[cur] >= cur) return -1;
      cur = (int)d->parent[cur];
      hops++;
      if (hops > d->M) return -1;
    }
    if (d->anc_mask[m] != expected) return -1;
    if ((int)d->depth[m] != hops) return -1;
    if ((d->anc_mask[m] & (uint8_t)~((1u << (unsigned)d->M) - 1u)) != 0u) return -1;
  }
  return 0;
}

// Non-mutating full structural + packed-word validator for externally supplied descriptors!
static inline int g4_retree_validate_desc(const G4ReTreeDesc* d) {
  if (!d || d->M < 1 || d->M > G4_RT_MAX_NODES) return -1;
  G4ReTreeDesc canon;
  memset(&canon, 0, sizeof canon);
  canon.kind = d->kind;
  canon.M    = d->M;
  memcpy(canon.parent, d->parent, (size_t)d->M);
  if (g4_retree_finalize_desc(&canon) != 0) return -1;
  if (g4_retree_verify_no_sibling_leak(d) != 0) return -1;
  if (d->packed_depths != canon.packed_depths || d->packed_anc != canon.packed_anc) return -1;
  for (int m = 0; m < d->M; m++) {
    if (d->depth[m] != canon.depth[m] || d->anc_mask[m] != canon.anc_mask[m]) return -1;
    if (d->child_cnt[m] != canon.child_cnt[m]) return -1;
    for (int c = 0; c < (int)canon.child_cnt[m]; c++) {
      if (d->children[m][c] != canon.children[m][c]) return -1;
    }
  }
  return 0;
}

// Initialize default Cost-Aware policy grounded in Round 0 RTX 3090 latencies (Astra §8.3-8.4)
static inline void g4_retree_default_policy(G4ReTreePolicy* pol) {
  if (!pol) return;
  memset(pol, 0, sizeof *pol);
  pol->tau_wide       = 0.6f;
  pol->tau_deep       = 1.6f;
  pol->force_topo     = -1;
  pol->cost_aware     = 1;
  pol->rho_tok_per_ms = 0.254304835f; // Round 0 mixed K=4: 3.8797 tok / 15.2561 ms
  pol->q_cont_prior   = 0.78f;
  pol->eps_reject0    = 0.12f;
  pol->cost_ms[G4_RT_TOPO_LIN4]      = 15.2561f;
  pol->cost_ms[G4_RT_TOPO_TREE5_2]   = 20.2350f;
  pol->cost_ms[G4_RT_TOPO_TREE6_1]   = 20.8780f;
  pol->cost_ms[G4_RT_TOPO_TREE4_2_1] = 19.5130f;
  pol->cost_ms[G4_RT_TOPO_LIN6]      = 19.2391f;
}

static inline int g4_retree_validate_policy(const G4ReTreePolicy* pol) {
  if (!pol) return -1;
  if (pol->force_topo != -1 && (pol->force_topo < 0 || pol->force_topo >= (int)G4_RT_TOPO_COUNT)) {
    return -1;
  }
  if (!isfinite(pol->tau_wide) || !isfinite(pol->tau_deep) ||
      pol->tau_wide < 0.0f || pol->tau_deep < pol->tau_wide) {
    return -1;
  }
  if (pol->cost_aware) {
    if (!isfinite(pol->rho_tok_per_ms) || pol->rho_tok_per_ms < 0.0f) return -1;
    if (!isfinite(pol->q_cont_prior) || pol->q_cont_prior < 0.0f || pol->q_cont_prior > 1.0f) return -1;
    if (!isfinite(pol->eps_reject0) || pol->eps_reject0 < 0.0f || pol->eps_reject0 >= 1.0f) return -1;
    for (int j = 0; j < (int)G4_RT_TOPO_COUNT; j++) {
      if (!isfinite(pol->cost_ms[j]) || pol->cost_ms[j] < 0.0f) return -1;
    }
  }
  return 0;
}

// Exact analytic expected emitted tokens E_j(a, b, q, c) (Astra Round 2 §8.1)
static inline float g4_retree_expected_emit(G4ReTreeTopoKind kind,
                                            float a, float b, float q, float c) {
  float q2 = q * q, q3 = q2 * q, q4 = q3 * q, q5 = q4 * q;
  float e4 = 1.0f + a * (1.0f + q + q2 + q3);
  switch (kind) {
    case G4_RT_TOPO_LIN4:      return e4;
    case G4_RT_TOPO_LIN6:      return e4 + a * (q4 + q5);
    case G4_RT_TOPO_TREE4_2_1: return e4 + b * (1.0f + q) + a * c;
    case G4_RT_TOPO_TREE5_2:   return e4 + a * q4 + b * (1.0f + q);
    case G4_RT_TOPO_TREE6_1:   return e4 + a * (q4 + q5) + b;
    default:                   return e4;
  }
}

static inline G4ReTreeTopoKind g4_retree_select_topo(float step0_margin, const G4ReTreePolicy* pol) {
  if (pol && pol->force_topo >= 0 && pol->force_topo < (int)G4_RT_TOPO_COUNT) {
    return (G4ReTreeTopoKind)pol->force_topo;
  }
  if (!isfinite(step0_margin)) return G4_RT_TOPO_LIN4;
  if (!pol) {
    if (step0_margin < 0.6f) return G4_RT_TOPO_TREE4_2_1;
    if (step0_margin >= 1.6f) return G4_RT_TOPO_TREE6_1;
    return G4_RT_TOPO_TREE5_2;
  }
  // Fail-safe to baseline LIN4 on invalid/unordered thresholds (e.g. tau_wide=2.0, tau_deep=NaN)
  if (g4_retree_validate_policy(pol) != 0) {
    return G4_RT_TOPO_LIN4;
  }

  if (pol->cost_aware) {
    static const float k_def_cost[G4_RT_TOPO_COUNT] = {
      15.2561f, 20.2350f, 20.8780f, 19.5130f, 19.2391f
    };
    int all_zero_cost = 1;
    for (int j = 0; j < (int)G4_RT_TOPO_COUNT; j++) {
      if (pol->cost_ms[j] > 0.0f) { all_zero_cost = 0; break; }
    }

    float m   = (step0_margin > 0.0f) ? step0_margin : 0.0f;
    float em  = expf(-m);
    float eps = (pol->eps_reject0 > 0.0f && pol->eps_reject0 < 0.95f) ? pol->eps_reject0 : 0.12f;
    float a   = (1.0f - eps) / (1.0f + em);
    float b   = a * em;
    float q   = (pol->q_cont_prior > 0.0f && pol->q_cont_prior < 1.0f) ? pol->q_cont_prior : 0.78f;
    float c   = 0.5f * b;
    if (c > 1.0f - q) c = 1.0f - q;
    if (c < 0.0f) c = 0.0f;

    // Evaluate pi*(m) = argmax_j [E_j(m) - rho * T_j], preferring cheaper linear arms on ties!
    static const G4ReTreeTopoKind k_order[G4_RT_TOPO_COUNT] = {
      G4_RT_TOPO_LIN4, G4_RT_TOPO_LIN6, G4_RT_TOPO_TREE4_2_1, G4_RT_TOPO_TREE5_2, G4_RT_TOPO_TREE6_1
    };
    G4ReTreeTopoKind best_k = G4_RT_TOPO_LIN4;
    float best_u = -1.0e30f;
    for (int idx = 0; idx < (int)G4_RT_TOPO_COUNT; idx++) {
      G4ReTreeTopoKind k = k_order[idx];
      float ej = g4_retree_expected_emit(k, a, b, q, c);
      float tj = all_zero_cost ? k_def_cost[(int)k] : pol->cost_ms[(int)k];
      float uj = ej - pol->rho_tok_per_ms * tj;
      if (idx == 0 || uj > best_u + 1.0e-6f) {
        best_u = uj;
        best_k = k;
      }
    }
    return best_k;
  }

  if (step0_margin < pol->tau_wide) return G4_RT_TOPO_TREE4_2_1;
  if (step0_margin >= pol->tau_deep) return G4_RT_TOPO_TREE6_1;
  return G4_RT_TOPO_TREE5_2;
}

// Fast check: when cost_aware policy chooses the SAME linear topology (LIN4 or LIN6) across the
// entire margin grid m in [0, inf), g4_retree_step can dispatch single-graph g4_mtp_step directly
// (1 host sync/round instead of 6-8 host syncs/round)!
static inline int g4_retree_uniform_linear_escape(const G4ReTreePolicy* pol, G4ReTreeTopoKind* out_k) {
  if (!pol) return 0;
  if (pol->force_topo == (int)G4_RT_TOPO_LIN4 || pol->force_topo == (int)G4_RT_TOPO_LIN6) {
    if (out_k) *out_k = (G4ReTreeTopoKind)pol->force_topo;
    return 1;
  }
  if (pol->force_topo != -1 || !pol->cost_aware) return 0;
  if (g4_retree_validate_policy(pol) != 0) {
    if (out_k) *out_k = G4_RT_TOPO_LIN4;
    return 1;
  }
  static const float k_probe_m[7] = { 0.0f, 0.25f, 0.55f, 1.0f, 1.6f, 2.5f, 6.0f };
  G4ReTreeTopoKind k0 = g4_retree_select_topo(k_probe_m[0], pol);
  if (k0 != G4_RT_TOPO_LIN4 && k0 != G4_RT_TOPO_LIN6) return 0;
  for (int i = 1; i < 7; i++) {
    if (g4_retree_select_topo(k_probe_m[i], pol) != k0) return 0;
  }
  if (out_k) *out_k = k0;
  return 1;
}

// Exact ReTree greedy acceptance & sibling-salvage path walk (pure C11, CPU & GPU verified!)
static inline int g4_retree_accept_cpu(
    const G4ReTreeDesc* d, const int32_t* draft_ids, const int32_t* verify_ids,
    G4ReTreeAcceptResult* out) {
  if (!d || !draft_ids || !verify_ids || !out || d->M < 1 || d->M > G4_RT_MAX_NODES) return -1;
  memset(out, 0, sizeof *out);
  int u = 0;
  int acc = 0;
  out->accepted_path[0] = 0u;
  out->packed_path = 0ull;

  while (1) {
    int32_t target_tok = verify_ids[u];
    int next_u = -1;
    int child_slot = -1;
    for (int c = 0; c < (int)d->child_cnt[u]; c++) {
      int ch = (int)d->children[u][c];
      if (draft_ids[ch] == target_tok) {
        next_u = ch;
        child_slot = c;
        break;
      }
    }
    if (next_u < 0) {
      out->emitted_tokens[acc] = target_tok;
      break;
    }
    if (child_slot > 0) out->salvaged_sibling = 1;
    out->emitted_tokens[acc] = target_tok;
    acc++;
    out->accepted_path[acc] = (uint8_t)next_u;
    out->packed_path |= ((uint64_t)(uint8_t)next_u) << (unsigned)(acc * 8);
    if (next_u != acc) out->needs_compaction = 1;
    u = next_u;
  }

  out->n_accepted_drafts = acc;
  out->n_emitted = acc + 1;
  out->winner_node = u;

  for (int k = 1; k <= acc; k++) {
    if ((int)out->accepted_path[k] < k) return -1;
    if (out->accepted_path[k] <= out->accepted_path[k - 1]) return -1;
  }
  return 0;
}

static inline int g4_retree_compact_ring_cpu(
    uint64_t* ring, int cap_mask, int pos0, const G4ReTreeAcceptResult* acc) {
  if (!ring || !acc) return -1;
  int plen = acc->n_accepted_drafts + 1;
  for (int k = 1; k < plen; k++) {
    int src_idx = (int)acc->accepted_path[k];
    if (src_idx == k) continue;
    int s_slot = (cap_mask > 0) ? ((pos0 + src_idx) & cap_mask) : (pos0 + src_idx);
    int d_slot = (cap_mask > 0) ? ((pos0 + k) & cap_mask)       : (pos0 + k);
    ring[d_slot] = ring[s_slot];
  }
  return 0;
}

// ---- Keyed DualGate Convergence Helpers -------------------------------------
static inline uint64_t g4_dualgate_compute_cue_hash(
    const int32_t* cue_ids, int n_cue, int consume_anchor_first, int exact_mode, int fold_mode) {
  uint64_t h = 14695981039346656037ULL;
  uint32_t meta[4];
  meta[0] = (uint32_t)(n_cue >= 0 ? n_cue : 0);
  meta[1] = (uint32_t)(consume_anchor_first ? 1 : 0);
  meta[2] = (uint32_t)(exact_mode ? 1 : 0);
  meta[3] = (uint32_t)(fold_mode ? 1 : 0);
  for (int k = 0; k < 4; k++) {
    uint32_t v = meta[k];
    for (unsigned b = 0u; b < 4u; b++) {
      h ^= (uint64_t)((v >> (b * 8u)) & 0xffu);
      h *= 1099511628211ULL;
    }
  }
  if (cue_ids && n_cue > 0) {
    for (int i = 0; i < n_cue; i++) {
      uint32_t v = (uint32_t)cue_ids[i];
      for (unsigned b = 0u; b < 4u; b++) {
        h ^= (uint64_t)((v >> (b * 8u)) & 0xffu);
        h *= 1099511628211ULL;
      }
    }
  }
  return h;
}

static inline void g4_dualgate_reset_state(G4DualGateState* st) {
  if (!st) return;
  memset(st, 0, sizeof *st);
  st->min_pos_separation = 1;
}

static inline int g4_dualgate_eval_convergence_keyed(
    G4DualGateState* st, uint64_t continuation_id, int lane_id, int cur_pos, uint64_t cue_hash,
    const int32_t* probe_toks, int n_emitted, const float* margins, float tau_min_margin,
    G4DualGateProbeResult* out) {
  if (!st || !probe_toks || !margins || !out ||
      lane_id < 0 || lane_id >= G4_DG_MAX_LANES || cur_pos <= 0 ||
      n_emitted <= 0 || n_emitted > G4_DG_MAX_PROBE_TOKENS || !isfinite(tau_min_margin)) {
    return -1;
  }
  memset(out, 0, sizeof *out);
  out->n_emitted = n_emitted;
  out->target_kv_bytes_written = 0ull;
  out->continuation_id = continuation_id;
  out->cue_hash        = cue_hash;
  out->lane_id         = lane_id;
  out->probe_pos       = cur_pos;

  float sum_m = 0.0f, min_m = margins[0];
  for (int i = 0; i < n_emitted; i++) {
    if (!isfinite(margins[i])) return -1;
    out->probe_tokens[i] = probe_toks[i];
    sum_m += margins[i];
    if (margins[i] < min_m) min_m = margins[i];
  }
  out->mean_top1_margin = sum_m / (float)n_emitted;
  out->min_top1_margin  = min_m;

  int min_sep = (st->min_pos_separation >= 0) ? st->min_pos_separation : 1;
  if (min_sep == 0) min_sep = 1; // Enforce >= 1 logical step advance for live convergence!

  int same_identity = (st->has_prev_probe &&
                       st->continuation_id == continuation_id &&
                       st->lane_id == lane_id &&
                       st->cue_hash == cue_hash);
  int pos_advanced  = (same_identity && cur_pos >= st->last_probe_pos + min_sep);

  int match = 0;
  if (pos_advanced && st->last_n_emitted == n_emitted) {
    match = 1;
    for (int i = 0; i < n_emitted; i++) {
      if (st->last_probe_tokens[i] != probe_toks[i]) { match = 0; break; }
    }
  }
  out->converged_with_prev = (match && min_m >= tau_min_margin) ? 1 : 0;

  // Record/replace baseline under current (continuation_id, lane_id, cur_pos, cue_hash)
  st->continuation_id = continuation_id;
  st->cue_hash        = cue_hash;
  st->lane_id         = lane_id;
  st->last_probe_pos  = cur_pos;
  memcpy(st->last_probe_tokens, probe_toks, (size_t)n_emitted * sizeof(int32_t));
  st->last_n_emitted  = n_emitted;
  st->has_prev_probe  = 1;
  st->total_probes++;
  if (out->converged_with_prev) st->total_converged++;
  return 0;
}

// Backwards-compatible single-lane sequential helper (advances logical position monotonically)
static inline int g4_dualgate_eval_convergence(
    G4DualGateState* st, const int32_t* probe_toks, int n_emitted,
    const float* margins, float tau_min_margin, G4DualGateProbeResult* out) {
  if (!st) return -1;
  uint64_t cid  = (st->continuation_id != 0ull) ? st->continuation_id : 1ull;
  int      lane = (st->lane_id >= 0 && st->lane_id < G4_DG_MAX_LANES) ? st->lane_id : 0;
  int      sep  = (st->min_pos_separation > 0) ? st->min_pos_separation : 1;
  int      pos  = st->has_prev_probe ? (st->last_probe_pos + sep) : 1;
  return g4_dualgate_eval_convergence_keyed(
      st, cid, lane, pos, st->cue_hash, probe_toks, n_emitted, margins, tau_min_margin, out);
}

#ifdef __cplusplus
}
#endif

// ============================================================================
// 2. CUDA ReTree + DualGate Runtime Layered on G4MtpRuntime (Zero Changes to MTP!)
// ============================================================================
#ifndef LLB_G4_RETREE_CPU_ONLY

#include "llb_gemma4_mtp.h"

#ifndef LLB_G4_RETREE_DEV_EXTERNAL_CUH
#ifdef __CPPCHECK__
static const char g4_retree_cuh_embedded[] = "";
#else
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"
#endif
static const char g4_retree_cuh_embedded[] = {
#embed "llb_gemma4_retree.cuh"
  , 0
};
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
#endif
#endif

typedef struct {
  CUmodule   mod;
  int        fast_math;
  CUfunction fn_lm_top2_q8s;
  CUfunction fn_lm_top2_bf16;
  CUfunction fn_top2_merge;
  CUfunction fn_rmsnorm_bf16w_b2;
  CUfunction fn_post_attn_pre_ffn_bf16w_b2;
  CUfunction fn_post_ffn_scale_bf16w_b2;
  CUfunction fn_q_norm_rope_b2_dpos;
  CUfunction fn_gemv_b2_q8s;
  CUfunction fn_gemv_b2_bf16;
  CUfunction fn_mlp_gu_geglu_b2_q8s;
  CUfunction fn_mlp_gu_geglu_b2_bf16;
  CUfunction fn_lm_top2_b2_q8s;
  CUfunction fn_lm_top2_b2_bf16;
  CUfunction fn_qkv_norm_rope_kv_tree_dpos;
  CUfunction fn_qkv_norm_rope_kv_folded_tree_dpos;
  CUfunction fn_flash_prefill_tree_dpos;
  CUfunction fn_flash_prefill_folded_512_tree_dpos;
  CUfunction fn_compact_kv_path;
} G4ReTreeCuda;

typedef struct {
  G4ReTreeCuda    rc;
  G4ReTreePolicy  policy;
  G4DualGateState dg_state;                      // primary lane-0 alias for API compatibility
  G4DualGateState dg_lanes[G4_DG_MAX_LANES];     // 8 isolated continuation-keyed DualGate lanes

  // Persistent host staging buffers (eliminates ALL host stack-pointer async HtoD DMA hazards!)
  int32_t         h_stage_tok;
  int32_t         h_stage_b2_toks[2];
  int32_t         h_stage_pos[2];
  int32_t         h_stage_verify_ids[G4_RT_MAX_NODES];
  int32_t         h_stage_cue_ids[G4_DG_MAX_CUE_TOKENS + 1];

  // Dedicated 8-byte [pos_q, kv_last] pair + B=1/B=2 assistant scratch (~1.5 MiB; 0 B persistent KV!)
  CUdeviceptr     d_pos_pair;     // i32[2] = { pos_q, kv_last }
  CUdeviceptr     d_cue_tok_ids;  // i32[G4_DG_MAX_CUE_TOKENS + 1] device-staged cue tokens
  CUdeviceptr     d_b1_fb;        // f32[2816] fixed output feedback for B=1 graph
  CUdeviceptr     d_b2_tok_ids;   // i32[2]
  CUdeviceptr     d_b2_comb;      // f32[2 * 5632]
  CUdeviceptr     d_b2_h;         // f32[2 * 1024]
  CUdeviceptr     d_b2_h_norm;    // f32[2 * 1024]
  CUdeviceptr     d_b2_o;         // f32[2 * 1024]
  CUdeviceptr     d_b2_x_q8;      // G4BlockQ8_1[2 * 256]
  CUdeviceptr     d_b2_q;         // f32[2 * 8192]
  CUdeviceptr     d_b2_attn_out;  // f32[2 * 8192]
  CUdeviceptr     d_b2_mlp_act;   // f32[2 * 8192]
  CUdeviceptr     d_b2_mlp_out;   // f32[2 * 1024]
  CUdeviceptr     d_b2_fb;        // f32[2 * 2816] post_proj feedback for both lanes
  CUdeviceptr     d_top2_part_v;  // f32[2 * G4_MTP_LM_PARTS * 2]
  CUdeviceptr     d_top2_part_i;  // i32[2 * G4_MTP_LM_PARTS * 2]
  CUdeviceptr     d_top2_ids;     // i32[4]  (b=0: [0..1], b=1: [2..3])
  CUdeviceptr     d_top2_vals;    // f32[6]  (b=0: [0..2], b=1: [3..5])
  CUdeviceptr     d_fb_slots;     // f32[G4_RT_MAX_NODES * 2816] cached draft hidden states per tree node

  // Compact KV table (rebuilt automatically whenever effective fold mask changes!)
  int             n_kv_bufs;
  int             kv_table_cap;
  CUdeviceptr     d_kv_buf_ptrs;  // u64[kv_table_cap]
  CUdeviceptr     d_kv_row_u4s;   // i32[kv_table_cap]
  CUdeviceptr     d_kv_cap_masks; // i32[kv_table_cap]
  uint64_t        scratch_bytes;

  // Per-topology CUDA Graphs (keyed by full 30-layer effective fold bitmask + exact_mode!)
  int             graph_disabled;
  uint64_t        graph_fold_mask;
  int             graph_fold_ready;
  int             graph_exact_key;
  CUgraph         draft_b1_graph;
  CUgraphExec     draft_b1_exec;
  int             draft_b1_graph_ready;
  CUgraph         draft_b2_graph;
  CUgraphExec     draft_b2_exec;
  int             draft_b2_graph_ready;
  CUgraph         verify_graph[G4_RT_TOPO_COUNT];
  CUgraphExec     verify_exec[G4_RT_TOPO_COUNT];
  int             verify_graph_ready[G4_RT_TOPO_COUNT];

  // GPU timing events
  CUevent         ev_d0;
  CUevent         ev_d1;
  CUevent         ev_v0;
  CUevent         ev_v1;
  CUevent         ev_c0;
  CUevent         ev_c1;

  // Stats
  uint64_t        rounds_total;
  uint64_t        rounds_topo[G4_RT_TOPO_COUNT];
  uint64_t        sibling_salvages;
  uint64_t        compactions;
  double          sum_compact_us;
} G4ReTreeRuntime;

// Unified effective folding predicate across target verifier, 4L borrower, KV compactor, and graph keys!
static inline int g4_retree_layer_is_folded(const G4Runtime* rt, const G4LayerDev* L) {
  if (!rt || !L) return 0;
  int has_v = (L->wv.ptr != 0);
  return (!L->is_swa && L->head_dim == 512 && !has_v && L->k_norm_is_scalar &&
          (L->kv_folded || rt->fold_global_kv)) ? 1 : 0;
}

static inline uint64_t g4_retree_compute_fold_mask(const G4Runtime* rt) {
  if (!rt) return 0ull;
  uint64_t mask = 0ull;
  int nl = rt->meta.hp.n_layer;
  if (nl > 64) nl = 64;
  for (int il = 0; il < nl; il++) {
    if (g4_retree_layer_is_folded(rt, &rt->layers[il])) {
      mask |= (1ull << (unsigned)il);
    }
  }
  return mask;
}

// Centralized live runtime admission guard (rejects paged KV, nested stack_depth > 0,
// missing flat KV buffers, unverified 64-pair folded RoPE, and out-of-range anchor tokens!)
static inline int g4_retree_check_admission(const G4MtpRuntime* mtp, const G4Runtime* rt,
                                            int require_step_ready, int32_t anchor_tok,
                                            char* err, size_t err_cap) {
  if (!rt) {
    if (err && err_cap) snprintf(err, err_cap, "null G4Runtime");
    return -1;
  }
  G4ReTreeAdmissionInfo info;
  memset(&info, 0, sizeof info);
  info.paged_enabled     = rt->paged.enabled;
  info.minsky_depth      = rt->minsky_depth;
  info.n_layer           = rt->meta.hp.n_layer;
  info.n_vocab           = rt->meta.hp.n_vocab;
  info.ctx_cap           = rt->ctx_cap;
  info.m_max             = rt->m_max;
  info.pos               = rt->pos;
  info.anchor_valid      = (mtp != NULL && mtp->anchor_valid && mtp->d_anchor_h != 0) ? 1 : 0;
  info.anchor_tok        = anchor_tok;
  info.full_rope_p64_only= rt->full_rope_p64_only;

  for (int il = 0; il < rt->meta.hp.n_layer; il++) {
    const G4LayerDev* L = &rt->layers[il];
    if (L->kv_v == 0) info.any_missing_kv_v = 1;
    if (g4_retree_layer_is_folded(rt, L)) {
      info.any_folded_global = 1;
    } else if (L->kv_k == 0) {
      info.any_unfolded_missing_kv_k = 1;
    }
  }
  if (require_step_ready && mtp) {
    if (mtp->swa_target_layer < 0 || mtp->swa_target_layer >= rt->meta.hp.n_layer ||
        mtp->full_target_layer < 0 || mtp->full_target_layer >= rt->meta.hp.n_layer) {
      if (err && err_cap) snprintf(err, err_cap, "invalid assistant target borrow layer indices");
      return -1;
    }
  }
  return g4_retree_check_admission_info(&info, require_step_ready, err, err_cap);
}

static inline int g4_retree_compile_cuda(G4ReTreeCuda* out, int sm_maj, int sm_min, int want_fm,
                                         char* err, size_t err_cap) {
  if (out->mod) { cuModuleUnload(out->mod); out->mod = NULL; }
  memset(out, 0, sizeof *out);
  nvrtcProgram prog;
  if (nvrtcCreateProgram(&prog, g4_retree_cuh_embedded, "llb_gemma4_retree.cuh", 0, NULL, NULL) != NVRTC_SUCCESS) {
    if (err && err_cap) snprintf(err, err_cap, "nvrtcCreateProgram(retree) failed");
    return -1;
  }
  char arch[64];
  snprintf(arch, sizeof arch, "--gpu-architecture=sm_%d%d", sm_maj, sm_min);
  const char* opts[4];
  int n_opts = 0;
  opts[n_opts++] = arch;
  opts[n_opts++] = "--std=c++17";
  if (want_fm) opts[n_opts++] = "--use_fast_math";
  nvrtcResult rc = nvrtcCompileProgram(prog, n_opts, opts);
  if (rc != NVRTC_SUCCESS) {
    size_t lsz = 0;
    nvrtcGetProgramLogSize(prog, &lsz);
    if (lsz > 1) {
      char* log = (char*)calloc(lsz + 1u, 1);
      if (log) {
        nvrtcGetProgramLog(prog, log);
        fprintf(stderr, "gemma4_retree NVRTC log:\n%s\n", log);
        free(log);
      }
    }
    if (err && err_cap) snprintf(err, err_cap, "NVRTC compile(retree) failed for sm_%d%d", sm_maj, sm_min);
    nvrtcDestroyProgram(&prog);
    return -1;
  }
  size_t bsz = 0;
  int use_cubin = (nvrtcGetCUBINSize(prog, &bsz) == NVRTC_SUCCESS && bsz > 0);
  if (!use_cubin) nvrtcGetPTXSize(prog, &bsz);
  char* bin = (char*)malloc(bsz + 1u);
  if (!bin) { nvrtcDestroyProgram(&prog); return -1; }
  if (use_cubin) nvrtcGetCUBIN(prog, bin);
  else nvrtcGetPTX(prog, bin);
  nvrtcDestroyProgram(&prog);

  if (cuModuleLoadData(&out->mod, bin) != CUDA_SUCCESS) {
    free(bin);
    if (err && err_cap) snprintf(err, err_cap, "cuModuleLoadData(retree) failed");
    return -1;
  }
  free(bin);
  out->fast_math = want_fm;

  struct { CUfunction* fn; const char* name; } tbl[] = {
    { &out->fn_lm_top2_q8s,                        "g4r_lm_top2_q8s" },
    { &out->fn_lm_top2_bf16,                       "g4r_lm_top2_bf16" },
    { &out->fn_top2_merge,                         "g4r_top2_merge" },
    { &out->fn_rmsnorm_bf16w_b2,                   "g4r_rmsnorm_bf16w_b2" },
    { &out->fn_post_attn_pre_ffn_bf16w_b2,         "g4r_post_attn_pre_ffn_bf16w_b2" },
    { &out->fn_post_ffn_scale_bf16w_b2,            "g4r_post_ffn_scale_bf16w_b2" },
    { &out->fn_q_norm_rope_b2_dpos,                "g4r_q_norm_rope_b2_dpos" },
    { &out->fn_gemv_b2_q8s,                        "g4r_gemv_b2_q8s" },
    { &out->fn_gemv_b2_bf16,                       "g4r_gemv_b2_bf16" },
    { &out->fn_mlp_gu_geglu_b2_q8s,                "g4r_mlp_gu_geglu_b2_q8s" },
    { &out->fn_mlp_gu_geglu_b2_bf16,               "g4r_mlp_gu_geglu_b2_bf16" },
    { &out->fn_lm_top2_b2_q8s,                     "g4r_lm_top2_b2_q8s" },
    { &out->fn_lm_top2_b2_bf16,                    "g4r_lm_top2_b2_bf16" },
    { &out->fn_qkv_norm_rope_kv_tree_dpos,         "g4r_qkv_norm_rope_kv_tree_dpos" },
    { &out->fn_qkv_norm_rope_kv_folded_tree_dpos,  "g4r_qkv_norm_rope_kv_folded_tree_dpos" },
    { &out->fn_flash_prefill_tree_dpos,            "g4r_flash_prefill_tree_dpos" },
    { &out->fn_flash_prefill_folded_512_tree_dpos, "g4r_flash_prefill_folded_512_tree_dpos" },
    { &out->fn_compact_kv_path,                    "g4r_compact_kv_path" },
  };
  for (size_t i = 0; i < sizeof(tbl) / sizeof(tbl[0]); i++) {
    if (cuModuleGetFunction(tbl[i].fn, out->mod, tbl[i].name) != CUDA_SUCCESS) {
      if (err && err_cap) snprintf(err, err_cap, "missing retree kernel %s", tbl[i].name);
      cuModuleUnload(out->mod);
      out->mod = NULL;
      return -1;
    }
  }
  return 0;
}

static inline void g4_retree_free_graphs(G4ReTreeRuntime* rtr) {
  if (!rtr) return;
  if (rtr->draft_b1_exec) { cuGraphExecDestroy(rtr->draft_b1_exec); rtr->draft_b1_exec = NULL; }
  if (rtr->draft_b1_graph) { cuGraphDestroy(rtr->draft_b1_graph); rtr->draft_b1_graph = NULL; }
  rtr->draft_b1_graph_ready = 0;
  if (rtr->draft_b2_exec) { cuGraphExecDestroy(rtr->draft_b2_exec); rtr->draft_b2_exec = NULL; }
  if (rtr->draft_b2_graph) { cuGraphDestroy(rtr->draft_b2_graph); rtr->draft_b2_graph = NULL; }
  rtr->draft_b2_graph_ready = 0;
  for (int k = 0; k < (int)G4_RT_TOPO_COUNT; k++) {
    if (rtr->verify_exec[k]) { cuGraphExecDestroy(rtr->verify_exec[k]); rtr->verify_exec[k] = NULL; }
    if (rtr->verify_graph[k]) { cuGraphDestroy(rtr->verify_graph[k]); rtr->verify_graph[k] = NULL; }
    rtr->verify_graph_ready[k] = 0;
  }
}

static inline void g4_retree_free(G4ReTreeRuntime* rtr) {
  if (!rtr) return;
  g4_retree_free_graphs(rtr);
  if (rtr->ev_d0) { cuEventDestroy(rtr->ev_d0); rtr->ev_d0 = NULL; }
  if (rtr->ev_d1) { cuEventDestroy(rtr->ev_d1); rtr->ev_d1 = NULL; }
  if (rtr->ev_v0) { cuEventDestroy(rtr->ev_v0); rtr->ev_v0 = NULL; }
  if (rtr->ev_v1) { cuEventDestroy(rtr->ev_v1); rtr->ev_v1 = NULL; }
  if (rtr->ev_c0) { cuEventDestroy(rtr->ev_c0); rtr->ev_c0 = NULL; }
  if (rtr->ev_c1) { cuEventDestroy(rtr->ev_c1); rtr->ev_c1 = NULL; }
  g4_dfree(&rtr->d_pos_pair);
  g4_dfree(&rtr->d_cue_tok_ids);
  g4_dfree(&rtr->d_b1_fb);
  g4_dfree(&rtr->d_b2_tok_ids);
  g4_dfree(&rtr->d_b2_comb);
  g4_dfree(&rtr->d_b2_h);
  g4_dfree(&rtr->d_b2_h_norm);
  g4_dfree(&rtr->d_b2_o);
  g4_dfree(&rtr->d_b2_x_q8);
  g4_dfree(&rtr->d_b2_q);
  g4_dfree(&rtr->d_b2_attn_out);
  g4_dfree(&rtr->d_b2_mlp_act);
  g4_dfree(&rtr->d_b2_mlp_out);
  g4_dfree(&rtr->d_b2_fb);
  g4_dfree(&rtr->d_top2_part_v);
  g4_dfree(&rtr->d_top2_part_i);
  g4_dfree(&rtr->d_top2_ids);
  g4_dfree(&rtr->d_top2_vals);
  g4_dfree(&rtr->d_fb_slots);
  g4_dfree(&rtr->d_kv_buf_ptrs);
  g4_dfree(&rtr->d_kv_row_u4s);
  g4_dfree(&rtr->d_kv_cap_masks);
  if (rtr->rc.mod) { cuModuleUnload(rtr->rc.mod); rtr->rc.mod = NULL; }
  memset(rtr, 0, sizeof *rtr);
}

static inline int g4_retree_rebuild_kv_table(G4ReTreeRuntime* rtr, const G4Runtime* rt) {
  if (!rtr || !rt || rtr->kv_table_cap <= 0) return -1;
  uint64_t* h_ptrs = (uint64_t*)calloc((size_t)rtr->kv_table_cap, sizeof(uint64_t));
  int32_t*  h_ru4  = (int32_t*)calloc((size_t)rtr->kv_table_cap, sizeof(int32_t));
  int32_t*  h_msk  = (int32_t*)calloc((size_t)rtr->kv_table_cap, sizeof(int32_t));
  if (!h_ptrs || !h_ru4 || !h_msk) {
    free(h_ptrs); free(h_ru4); free(h_msk);
    return -1;
  }
  int nb = 0;
  for (int il = 0; il < rt->meta.hp.n_layer; il++) {
    const G4LayerDev* L = &rt->layers[il];
    int row_b  = L->n_kv * L->head_dim * 2;
    int ru4    = row_b / 16;
    int folded = g4_retree_layer_is_folded(rt, L);
    if (!folded && L->kv_k != 0 && nb < rtr->kv_table_cap) {
      h_ptrs[nb] = (uint64_t)L->kv_k;
      h_ru4[nb]  = ru4;
      h_msk[nb]  = L->kv_cap_mask;
      nb++;
    }
    if (L->kv_v != 0 && nb < rtr->kv_table_cap) {
      h_ptrs[nb] = (uint64_t)L->kv_v;
      h_ru4[nb]  = ru4;
      h_msk[nb]  = L->kv_cap_mask;
      nb++;
    }
  }
  int ok = 1;
  if (nb > 0) {
    ok &= (cuMemcpyHtoD(rtr->d_kv_buf_ptrs,  h_ptrs, (size_t)nb * 8u) == CUDA_SUCCESS);
    ok &= (cuMemcpyHtoD(rtr->d_kv_row_u4s,   h_ru4,  (size_t)nb * 4u) == CUDA_SUCCESS);
    ok &= (cuMemcpyHtoD(rtr->d_kv_cap_masks, h_msk,  (size_t)nb * 4u) == CUDA_SUCCESS);
  }
  free(h_ptrs); free(h_ru4); free(h_msk);
  if (!ok) return -1;
  rtr->n_kv_bufs = nb;
  return 0;
}

static inline int g4_retree_init(G4ReTreeRuntime* rtr, const G4Runtime* rt,
                                 char* err, size_t err_cap) {
  if (!rtr || !rt) return -1;
  memset(rtr, 0, sizeof *rtr);
  if (g4_retree_check_admission(NULL, rt, 0, 0, err, err_cap) != 0) {
    return -1;
  }
  g4_retree_default_policy(&rtr->policy);
  g4_dualgate_reset_state(&rtr->dg_state);
  for (int l = 0; l < G4_DG_MAX_LANES; l++) {
    g4_dualgate_reset_state(&rtr->dg_lanes[l]);
    rtr->dg_lanes[l].lane_id = l;
  }
  rtr->graph_fold_ready = 0;
  rtr->graph_exact_key  = -1;

  if (g4_retree_compile_cuda(&rtr->rc, rt->gc.sm_maj, rt->gc.sm_min, !rt->exact_mode, err, err_cap) != 0) {
    return -1;
  }

  int ok = 1;
  size_t sb = 0;
  #define R_ALLOC(ptr, bytes) do { size_t _b = (bytes); ok &= (g4_dalloc(&(ptr), _b) == 0); sb += _b; } while (0)
  R_ALLOC(rtr->d_pos_pair,    8u);
  R_ALLOC(rtr->d_cue_tok_ids, (size_t)(G4_DG_MAX_CUE_TOKENS + 1) * 4u);
  R_ALLOC(rtr->d_b1_fb,       (size_t)G4_MTP_H_BACKBONE * 4u);
  R_ALLOC(rtr->d_b2_tok_ids,  8u);
  R_ALLOC(rtr->d_b2_comb,     2u * 2u * G4_MTP_H_BACKBONE * 4u);
  R_ALLOC(rtr->d_b2_h,        2u * G4_MTP_H_DRAFT * 4u);
  R_ALLOC(rtr->d_b2_h_norm,   2u * G4_MTP_H_DRAFT * 4u);
  R_ALLOC(rtr->d_b2_o,        2u * G4_MTP_H_DRAFT * 4u);
  R_ALLOC(rtr->d_b2_x_q8,     2u * 256u * 40u);
  R_ALLOC(rtr->d_b2_q,        2u * 8192u * 4u);
  R_ALLOC(rtr->d_b2_attn_out, 2u * 8192u * 4u);
  R_ALLOC(rtr->d_b2_mlp_act,  2u * G4_MTP_FF_DRAFT * 4u);
  R_ALLOC(rtr->d_b2_mlp_out,  2u * G4_MTP_H_DRAFT * 4u);
  R_ALLOC(rtr->d_b2_fb,       2u * G4_MTP_H_BACKBONE * 4u);
  R_ALLOC(rtr->d_top2_part_v, 2u * G4_MTP_LM_PARTS * 2u * 4u);
  R_ALLOC(rtr->d_top2_part_i, 2u * G4_MTP_LM_PARTS * 2u * 4u);
  R_ALLOC(rtr->d_top2_ids,    4u * 4u);
  R_ALLOC(rtr->d_top2_vals,   6u * 4u);
  R_ALLOC(rtr->d_fb_slots,    G4_RT_MAX_NODES * G4_MTP_H_BACKBONE * 4u);

  int max_bufs = rt->meta.hp.n_layer * 2;
  rtr->kv_table_cap = max_bufs;
  R_ALLOC(rtr->d_kv_buf_ptrs,  (size_t)max_bufs * 8u);
  R_ALLOC(rtr->d_kv_row_u4s,   (size_t)max_bufs * 4u);
  R_ALLOC(rtr->d_kv_cap_masks, (size_t)max_bufs * 4u);
  #undef R_ALLOC

  ok &= (cuEventCreate(&rtr->ev_d0, CU_EVENT_DEFAULT) == CUDA_SUCCESS);
  ok &= (cuEventCreate(&rtr->ev_d1, CU_EVENT_DEFAULT) == CUDA_SUCCESS);
  ok &= (cuEventCreate(&rtr->ev_v0, CU_EVENT_DEFAULT) == CUDA_SUCCESS);
  ok &= (cuEventCreate(&rtr->ev_v1, CU_EVENT_DEFAULT) == CUDA_SUCCESS);
  ok &= (cuEventCreate(&rtr->ev_c0, CU_EVENT_DEFAULT) == CUDA_SUCCESS);
  ok &= (cuEventCreate(&rtr->ev_c1, CU_EVENT_DEFAULT) == CUDA_SUCCESS);

  if (!ok || g4_retree_rebuild_kv_table(rtr, rt) != 0) {
    g4_retree_free(rtr);
    return -1;
  }
  rtr->graph_fold_mask  = g4_retree_compute_fold_mask(rt);
  rtr->graph_fold_ready = 1;
  rtr->graph_exact_key  = rt->exact_mode;
  rtr->scratch_bytes    = (uint64_t)sb;
  return 0;
}

static inline int g4_retree_sync_exact_mode(G4ReTreeRuntime* rtr, const G4Runtime* rt,
                                            char* err, size_t err_cap) {
  if (!rtr || !rt) return -1;
  if (g4_retree_check_admission(NULL, rt, 0, 0, err, err_cap) != 0) return -1;
  int want_fm = rt->exact_mode ? 0 : 1;
  g4_dualgate_reset_state(&rtr->dg_state);
  for (int l = 0; l < G4_DG_MAX_LANES; l++) g4_dualgate_reset_state(&rtr->dg_lanes[l]);
  if (rtr->rc.mod != NULL && rtr->rc.fast_math == want_fm) return 0;
  g4_retree_free_graphs(rtr);
  return g4_retree_compile_cuda(&rtr->rc, rt->gc.sm_maj, rt->gc.sm_min, want_fm, err, err_cap);
}

static inline int g4_retree_sync_layout(G4ReTreeRuntime* rtr, const G4Runtime* rt) {
  if (!rtr || !rt) return -1;
  uint64_t fold_mask = g4_retree_compute_fold_mask(rt);
  int exact_key = rt->exact_mode;
  if (!rtr->graph_fold_ready || rtr->graph_fold_mask != fold_mask || rtr->graph_exact_key != exact_key) {
    if (rt->gc.stream && cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) return -1;
    g4_retree_free_graphs(rtr);
    if (g4_retree_rebuild_kv_table(rtr, rt) != 0) return -1;
    g4_dualgate_reset_state(&rtr->dg_state);
    for (int l = 0; l < G4_DG_MAX_LANES; l++) g4_dualgate_reset_state(&rtr->dg_lanes[l]);
    rtr->graph_fold_mask  = fold_mask;
    rtr->graph_fold_ready = 1;
    rtr->graph_exact_key  = exact_key;
  }
  return 0;
}

// ---- Helper: Single B=1 4L Draft Step Returning Top-2 + Margin + Feedback ---
static inline int g4r_emit_draft_step_b1_top2(
    G4ReTreeRuntime* rtr, const G4MtpRuntime* mtp, const G4Runtime* rt, int emit_lm) {
  CUstream st = rt->gc.stream;
  const G4LayerDev* tgt_swa = &rt->layers[mtp->swa_target_layer];
  const G4LayerDev* tgt_ful = &rt->layers[mtp->full_target_layer];
  int ful_folded = g4_retree_layer_is_folded(rt, tgt_ful);
  int one = 1, H_bb = G4_MTP_H_BACKBONE, H_d = G4_MTP_H_DRAFT, FF_d = G4_MTP_FF_DRAFT;
  int comb_dim = 2 * H_bb, n_head = G4_MTP_N_HEAD;
  float eps = G4_MTP_RMS_EPS;
  CUdeviceptr null_p = 0;
  CUdeviceptr d_pos_q   = rtr->d_pos_pair;
  CUdeviceptr d_kv_last = rtr->d_pos_pair + 4ull;

  {
    int ty = (int)rt->tok_embd.ty;
    float esc = sqrtf((float)H_bb);
    void* args[] = { (void*)&rt->tok_embd.ptr, &ty, (void*)&mtp->d_tok_id, (void*)&mtp->d_comb, &one, &H_bb, &esc };
    if (g4_launch(rt->gc.fn_embed_scale, st, 1, 1, 1, 256, 1, 1, args) != 0) return -1;
  }
  if (mtp->pre_proj.is_q8s) {
    int nb = comb_dim >> 5;
    void* qargs[] = { (void*)&mtp->d_comb, (void*)&mtp->d_x_q8, &one, &comb_dim };
    if (g4_launch(rt->gc.fn_quantize_q8_1, st, (unsigned)((nb + 7) / 8), 1, 1, 256, 1, 1, qargs) != 0) return -1;
  }
  if (g4m_dispatch_gemv(mtp, rt, &mtp->pre_proj, mtp->d_comb, mtp->d_x_q8, mtp->d_h, H_d, comb_dim) != 0) return -1;

  for (int il = 0; il < G4_MTP_N_LAYERS; il++) {
    const G4MtpLayerDev* L = &mtp->layers[il];
    int hd = L->head_dim, q_dim = n_head * hd, n_kv = L->n_kv;
    {
      CUdeviceptr yf = L->q_proj.is_q8s ? null_p : mtp->d_h_norm;
      CUdeviceptr yq = L->q_proj.is_q8s ? mtp->d_x_q8 : null_p;
      void* args[] = { (void*)&mtp->d_h, (void*)&L->in_norm, &yf, &yq, &H_d, &eps };
      if (g4_launch(mtp->mc.fn_rmsnorm_bf16w, st, 1, 1, 1, 256, 1, 1, args) != 0) return -1;
    }
    if (g4m_dispatch_gemv(mtp, rt, &L->q_proj, mtp->d_h_norm, mtp->d_x_q8, mtp->d_q, q_dim, H_d) != 0) return -1;
    {
      int use_fold = (!L->is_swa && ful_folded);
      float fold_c = use_fold ? tgt_ful->k_norm_scalar : 1.0f;
      CUdeviceptr rope_inv = L->is_swa ? rt->d_rope_inv_swa : rt->d_rope_inv_full;
      void* args[] = { (void*)&mtp->d_q, (void*)&L->q_norm, &rope_inv, &d_pos_q, &n_head, &hd, &fold_c, &eps };
      if (g4_launch(mtp->mc.fn_q_norm_rope_dpos, st, (unsigned)n_head, 1, 1, 256, 1, 1, args) != 0) return -1;
    }
    {
      int sk = L->is_swa ? G4_SPLIT_K_SWA : G4_SPLIT_K_FUL;
      if (L->is_swa) {
        int swa_win = rt->meta.hp.sliding_window, kv_mask = tgt_swa->kv_cap_mask;
        void* args[] = { (void*)&mtp->d_q, (void*)&tgt_swa->kv_k, (void*)&tgt_swa->kv_v,
                         (void*)&mtp->d_part_o, (void*)&mtp->d_part_ml,
                         &d_kv_last, &n_head, &n_kv, &swa_win, &kv_mask, &sk };
        if (g4_launch(rt->gc.fn_flash_decode_256_dpos, st, (unsigned)n_kv, (unsigned)sk, 1, 64, 1, 1, args) != 0) return -1;
      } else if (ful_folded) {
        void* args[] = { (void*)&mtp->d_q, (void*)&tgt_ful->kv_v, (void*)&rt->d_rope_inv_full,
                         (void*)&mtp->d_part_o, (void*)&mtp->d_part_ml, &d_kv_last, &n_head, &n_kv, &sk };
        if (g4_launch(rt->gc.fn_flash_decode_512_folded_dpos, st, (unsigned)n_kv, (unsigned)sk, 1, 256, 1, 1, args) != 0) return -1;
      } else {
        void* args[] = { (void*)&mtp->d_q, (void*)&tgt_ful->kv_k, (void*)&tgt_ful->kv_v,
                         (void*)&mtp->d_part_o, (void*)&mtp->d_part_ml, &d_kv_last, &n_head, &n_kv, &sk };
        if (g4_launch(rt->gc.fn_flash_decode_512_dpos, st, (unsigned)n_kv, (unsigned)sk, 1, 256, 1, 1, args) != 0) return -1;
      }
      CUdeviceptr of = L->o_proj.is_q8s ? null_p : mtp->d_attn_out;
      CUdeviceptr oq = L->o_proj.is_q8s ? mtp->d_x_q8 : null_p;
      void* rargs[] = { (void*)&mtp->d_part_o, (void*)&mtp->d_part_ml, &of, &oq, &n_head, &hd, &sk };
      if (g4_launch(rt->gc.fn_flash_reduce_q8, st, (unsigned)n_head, 1, 1, 256, 1, 1, rargs) != 0) return -1;
    }
    if (g4m_dispatch_gemv(mtp, rt, &L->o_proj, mtp->d_attn_out, mtp->d_x_q8, mtp->d_o, H_d, q_dim) != 0) return -1;
    {
      CUdeviceptr ff = L->gate_proj.is_q8s ? null_p : mtp->d_h_norm;
      CUdeviceptr fq = L->gate_proj.is_q8s ? mtp->d_x_q8 : null_p;
      void* args[] = { (void*)&mtp->d_o, (void*)&mtp->d_h, (void*)&L->post_attn_norm, (void*)&L->pre_ffn_norm, &ff, &fq, &H_d, &eps };
      if (g4_launch(mtp->mc.fn_post_attn_pre_ffn_bf16w, st, 1, 1, 1, 256, 1, 1, args) != 0) return -1;
    }
    if (L->gate_proj.is_q8s) {
      void* args[] = { (void*)&L->gate_proj.ptr, (void*)&L->up_proj.ptr, (void*)&mtp->d_x_q8, (void*)&mtp->d_mlp_act, &FF_d, &H_d };
      if (g4_launch(mtp->mc.fn_mlp_gu_geglu_q8s, st, (unsigned)((FF_d + 3) / 4), 1, 1, 128, 1, 1, args) != 0) return -1;
    } else {
      void* args[] = { (void*)&L->gate_proj.ptr, (void*)&L->up_proj.ptr, (void*)&mtp->d_h_norm, (void*)&mtp->d_mlp_act, &FF_d, &H_d };
      if (g4_launch(mtp->mc.fn_mlp_gu_geglu_bf16, st, (unsigned)((FF_d + 3) / 4), 1, 1, 128, 1, 1, args) != 0) return -1;
    }
    if (L->down_proj.is_q8s) {
      int nb = FF_d >> 5;
      void* qargs[] = { (void*)&mtp->d_mlp_act, (void*)&mtp->d_x_q8, &one, &FF_d };
      if (g4_launch(rt->gc.fn_quantize_q8_1, st, (unsigned)((nb + 7) / 8), 1, 1, 256, 1, 1, qargs) != 0) return -1;
    }
    if (g4m_dispatch_gemv(mtp, rt, &L->down_proj, mtp->d_mlp_act, mtp->d_x_q8, mtp->d_mlp_out, H_d, FF_d) != 0) return -1;
    {
      float lsc = L->layer_scalar;
      void* args[] = { (void*)&mtp->d_mlp_out, (void*)&mtp->d_h, (void*)&L->post_ffn_norm, &lsc, &H_d, &eps };
      if (g4_launch(mtp->mc.fn_post_ffn_scale_bf16w, st, 1, 1, 1, 256, 1, 1, args) != 0) return -1;
    }
  }

  {
    int need_f32 = (!mtp->post_proj.is_q8s || (emit_lm && !mtp->lm_head.is_q8s));
    int need_q8  = (mtp->post_proj.is_q8s || (emit_lm && mtp->lm_head.is_q8s));
    CUdeviceptr yf = need_f32 ? mtp->d_h_norm : null_p;
    CUdeviceptr yq = need_q8  ? mtp->d_x_q8   : null_p;
    void* args[] = { (void*)&mtp->d_h, (void*)&mtp->final_norm, &yf, &yq, &H_d, &eps };
    if (g4_launch(mtp->mc.fn_rmsnorm_bf16w, st, 1, 1, 1, 256, 1, 1, args) != 0) return -1;
  }
  if (g4m_dispatch_gemv(mtp, rt, &mtp->post_proj, mtp->d_h_norm, mtp->d_x_q8, rtr->d_b1_fb, H_bb, H_d) != 0) return -1;

  if (emit_lm) {
    int V = G4_MTP_VOCAB, n_parts = G4_MTP_LM_PARTS;
    if (mtp->lm_head.is_q8s) {
      void* largs[] = { (void*)&mtp->lm_head.ptr, (void*)&mtp->d_x_q8,
                        &rtr->d_top2_part_v, &rtr->d_top2_part_i, &V, &H_d };
      if (g4_launch(rtr->rc.fn_lm_top2_q8s, st, (unsigned)n_parts, 1, 1, 128, 1, 1, largs) != 0) return -1;
    } else {
      void* largs[] = { (void*)&mtp->lm_head.ptr, (void*)&mtp->d_h_norm,
                        &rtr->d_top2_part_v, &rtr->d_top2_part_i, &V, &H_d };
      if (g4_launch(rtr->rc.fn_lm_top2_bf16, st, (unsigned)n_parts, 1, 1, 128, 1, 1, largs) != 0) return -1;
    }
    void* margs[] = { &rtr->d_top2_part_v, &rtr->d_top2_part_i, &rtr->d_top2_ids, &rtr->d_top2_vals, &n_parts };
    if (g4_launch(rtr->rc.fn_top2_merge, st, 1, 1, 1, 256, 1, 1, margs) != 0) return -1;
  }
  return 0;
}

// Device-token B=1 draft step (`d_tok_src != 0` uses DtoDAsync -> zero host stack lifetime dependency!)
static inline int g4r_draft_step_b1_top2_ex(
    G4ReTreeRuntime* rtr, const G4MtpRuntime* mtp, const G4Runtime* rt,
    int32_t tok_id, CUdeviceptr d_tok_src, CUdeviceptr d_fb_in, CUdeviceptr d_fb_out,
    int32_t out_top2_ids[2], float out_top2_vals[3]) {
  CUstream st = rt->gc.stream;
  int H_bb = G4_MTP_H_BACKBONE;
  int emit_lm = (out_top2_ids != NULL || out_top2_vals != NULL);
  if (g4_retree_sync_layout(rtr, rt) != 0) return -1;

  if (d_tok_src != 0) {
    if (cuMemcpyDtoDAsync(mtp->d_tok_id, d_tok_src, 4, st) != CUDA_SUCCESS) return -1;
  } else {
    rtr->h_stage_tok = tok_id;
    if (cuMemcpyHtoDAsync(mtp->d_tok_id, &rtr->h_stage_tok, 4, st) != CUDA_SUCCESS) return -1;
  }
  if (d_fb_in != mtp->d_comb + (uint64_t)H_bb * 4ull) {
    if (cuMemcpyDtoDAsync(mtp->d_comb + (uint64_t)H_bb * 4ull, d_fb_in, (size_t)H_bb * 4u, st) != CUDA_SUCCESS) return -1;
  }

  int ran_graph = 0;
  if (emit_lm && !rtr->graph_disabled && !mtp->graph_disabled) {
    if (!rtr->draft_b1_graph_ready) {
      if (cuStreamSynchronize(st) != CUDA_SUCCESS) return -1;
      if (cuStreamBeginCapture(st, CU_STREAM_CAPTURE_MODE_RELAXED) == CUDA_SUCCESS) {
        int rc = g4r_emit_draft_step_b1_top2(rtr, mtp, rt, 1);
        CUresult er = cuStreamEndCapture(st, &rtr->draft_b1_graph);
        if (rc == 0 && er == CUDA_SUCCESS && rtr->draft_b1_graph != NULL) {
          if (cuGraphInstantiate(&rtr->draft_b1_exec, rtr->draft_b1_graph, 0) == CUDA_SUCCESS) {
            rtr->draft_b1_graph_ready = 1;
          } else {
            cuGraphDestroy(rtr->draft_b1_graph);
            rtr->draft_b1_graph = NULL;
          }
        }
      }
    }
    if (rtr->draft_b1_graph_ready) {
      if (cuGraphLaunch(rtr->draft_b1_exec, st) != CUDA_SUCCESS) return -1;
      ran_graph = 1;
    }
  }
  if (!ran_graph) {
    if (g4r_emit_draft_step_b1_top2(rtr, mtp, rt, emit_lm) != 0) return -1;
  }

  if (d_fb_out != 0 && d_fb_out != rtr->d_b1_fb) {
    if (cuMemcpyDtoDAsync(d_fb_out, rtr->d_b1_fb, (size_t)H_bb * 4u, st) != CUDA_SUCCESS) return -1;
  }
  if (emit_lm) {
    if (out_top2_ids && cuMemcpyDtoHAsync(out_top2_ids, rtr->d_top2_ids, 8, st) != CUDA_SUCCESS) return -1;
    if (out_top2_vals && cuMemcpyDtoHAsync(out_top2_vals, rtr->d_top2_vals, 12, st) != CUDA_SUCCESS) return -1;
    if (cuStreamSynchronize(st) != CUDA_SUCCESS) return -1;
  }
  return 0;
}

static inline int g4r_draft_step_b1_top2(
    G4ReTreeRuntime* rtr, const G4MtpRuntime* mtp, const G4Runtime* rt,
    int32_t tok_id, CUdeviceptr d_fb_in, CUdeviceptr d_fb_out,
    int32_t out_top2_ids[2], float out_top2_vals[3]) {
  return g4r_draft_step_b1_top2_ex(rtr, mtp, rt, tok_id, 0, d_fb_in, d_fb_out, out_top2_ids, out_top2_vals);
}

// ---- Helper: True B=2 Batched 4L Draft Step (1 Weight Read for 2 Siblings!) -
static inline int g4r_dispatch_gemv_b2(
    const G4ReTreeRuntime* rtr, const G4Runtime* rt, const G4MtpWeight* W,
    CUdeviceptr x_f32, CUdeviceptr x_q8, CUdeviceptr y_f32, int N, int K) {
  CUstream st = rt->gc.stream;
  unsigned gx = (unsigned)((N + 3) / 4);
  if (W->is_q8s) {
    void* args[] = { (void*)&W->ptr, &x_q8, &y_f32, &N, &K };
    return g4_launch(rtr->rc.fn_gemv_b2_q8s, st, gx, 1, 1, 128, 1, 1, args);
  }
  void* args[] = { (void*)&W->ptr, &x_f32, &y_f32, &N, &K };
  return g4_launch(rtr->rc.fn_gemv_b2_bf16, st, gx, 1, 1, 128, 1, 1, args);
}

static inline int g4r_emit_draft_step_b2_top2(
    G4ReTreeRuntime* rtr, const G4MtpRuntime* mtp, const G4Runtime* rt) {
  CUstream st = rt->gc.stream;
  const G4LayerDev* tgt_swa = &rt->layers[mtp->swa_target_layer];
  const G4LayerDev* tgt_ful = &rt->layers[mtp->full_target_layer];
  int ful_folded = g4_retree_layer_is_folded(rt, tgt_ful);
  int two = 2, one = 1, H_bb = G4_MTP_H_BACKBONE, H_d = G4_MTP_H_DRAFT, FF_d = G4_MTP_FF_DRAFT;
  int comb_dim = 2 * H_bb, n_head = G4_MTP_N_HEAD;
  float eps = G4_MTP_RMS_EPS;
  CUdeviceptr null_p = 0;
  CUdeviceptr d_pos_q   = rtr->d_pos_pair;
  CUdeviceptr d_kv_last = rtr->d_pos_pair + 4ull;

  {
    int ty = (int)rt->tok_embd.ty;
    float esc = sqrtf((float)H_bb);
    CUdeviceptr t0_p = rtr->d_b2_tok_ids;
    CUdeviceptr t1_p = rtr->d_b2_tok_ids + 4ull;
    CUdeviceptr c0_p = rtr->d_b2_comb;
    CUdeviceptr c1_p = rtr->d_b2_comb + (uint64_t)comb_dim * 4ull;
    void* a0[] = { (void*)&rt->tok_embd.ptr, &ty, &t0_p, &c0_p, &one, &H_bb, &esc };
    void* a1[] = { (void*)&rt->tok_embd.ptr, &ty, &t1_p, &c1_p, &one, &H_bb, &esc };
    if (g4_launch(rt->gc.fn_embed_scale, st, 1, 1, 1, 256, 1, 1, a0) != 0 ||
        g4_launch(rt->gc.fn_embed_scale, st, 1, 1, 1, 256, 1, 1, a1) != 0) return -1;
  }

  if (mtp->pre_proj.is_q8s) {
    int nb = comb_dim >> 5;
    void* qargs[] = { &rtr->d_b2_comb, &rtr->d_b2_x_q8, &two, &comb_dim };
    if (g4_launch(rt->gc.fn_quantize_q8_1, st, (unsigned)((nb + 7) / 8), 2, 1, 256, 1, 1, qargs) != 0) return -1;
  }
  if (g4r_dispatch_gemv_b2(rtr, rt, &mtp->pre_proj, rtr->d_b2_comb, rtr->d_b2_x_q8, rtr->d_b2_h, H_d, comb_dim) != 0) return -1;

  for (int il = 0; il < G4_MTP_N_LAYERS; il++) {
    const G4MtpLayerDev* L = &mtp->layers[il];
    int hd = L->head_dim, q_dim = n_head * hd, n_kv = L->n_kv;
    {
      CUdeviceptr yf = L->q_proj.is_q8s ? null_p : rtr->d_b2_h_norm;
      CUdeviceptr yq = L->q_proj.is_q8s ? rtr->d_b2_x_q8 : null_p;
      void* args[] = { &rtr->d_b2_h, (void*)&L->in_norm, &yf, &yq, &H_d, &eps };
      if (g4_launch(rtr->rc.fn_rmsnorm_bf16w_b2, st, 2, 1, 1, 256, 1, 1, args) != 0) return -1;
    }
    if (g4r_dispatch_gemv_b2(rtr, rt, &L->q_proj, rtr->d_b2_h_norm, rtr->d_b2_x_q8, rtr->d_b2_q, q_dim, H_d) != 0) return -1;
    {
      int use_fold = (!L->is_swa && ful_folded);
      float fold_c = use_fold ? tgt_ful->k_norm_scalar : 1.0f;
      CUdeviceptr rope_inv = L->is_swa ? rt->d_rope_inv_swa : rt->d_rope_inv_full;
      void* args[] = { &rtr->d_b2_q, (void*)&L->q_norm, &rope_inv, &d_pos_q, &n_head, &hd, &fold_c, &eps };
      if (g4_launch(rtr->rc.fn_q_norm_rope_b2_dpos, st, (unsigned)n_head, 2, 1, 256, 1, 1, args) != 0) return -1;
    }
    for (int b = 0; b < 2; b++) {
      CUdeviceptr qb = rtr->d_b2_q + (uint64_t)b * (uint64_t)q_dim * 4ull;
      int sk = L->is_swa ? G4_SPLIT_K_SWA : G4_SPLIT_K_FUL;
      if (L->is_swa) {
        int swa_win = rt->meta.hp.sliding_window, kv_mask = tgt_swa->kv_cap_mask;
        void* args[] = { &qb, (void*)&tgt_swa->kv_k, (void*)&tgt_swa->kv_v,
                         (void*)&mtp->d_part_o, (void*)&mtp->d_part_ml,
                         &d_kv_last, &n_head, &n_kv, &swa_win, &kv_mask, &sk };
        if (g4_launch(rt->gc.fn_flash_decode_256_dpos, st, (unsigned)n_kv, (unsigned)sk, 1, 64, 1, 1, args) != 0) return -1;
      } else if (ful_folded) {
        void* args[] = { &qb, (void*)&tgt_ful->kv_v, (void*)&rt->d_rope_inv_full,
                         (void*)&mtp->d_part_o, (void*)&mtp->d_part_ml, &d_kv_last, &n_head, &n_kv, &sk };
        if (g4_launch(rt->gc.fn_flash_decode_512_folded_dpos, st, (unsigned)n_kv, (unsigned)sk, 1, 256, 1, 1, args) != 0) return -1;
      } else {
        void* args[] = { &qb, (void*)&tgt_ful->kv_k, (void*)&tgt_ful->kv_v,
                         (void*)&mtp->d_part_o, (void*)&mtp->d_part_ml, &d_kv_last, &n_head, &n_kv, &sk };
        if (g4_launch(rt->gc.fn_flash_decode_512_dpos, st, (unsigned)n_kv, (unsigned)sk, 1, 256, 1, 1, args) != 0) return -1;
      }
      CUdeviceptr of = L->o_proj.is_q8s ? null_p : (rtr->d_b2_attn_out + (uint64_t)b * (uint64_t)q_dim * 4ull);
      CUdeviceptr oq = L->o_proj.is_q8s ? (rtr->d_b2_x_q8 + (uint64_t)b * (uint64_t)(q_dim >> 5) * 40ull) : null_p;
      void* rargs[] = { (void*)&mtp->d_part_o, (void*)&mtp->d_part_ml, &of, &oq, &n_head, &hd, &sk };
      if (g4_launch(rt->gc.fn_flash_reduce_q8, st, (unsigned)n_head, 1, 1, 256, 1, 1, rargs) != 0) return -1;
    }
    if (g4r_dispatch_gemv_b2(rtr, rt, &L->o_proj, rtr->d_b2_attn_out, rtr->d_b2_x_q8, rtr->d_b2_o, H_d, q_dim) != 0) return -1;
    {
      CUdeviceptr ff = L->gate_proj.is_q8s ? null_p : rtr->d_b2_h_norm;
      CUdeviceptr fq = L->gate_proj.is_q8s ? rtr->d_b2_x_q8 : null_p;
      void* args[] = { &rtr->d_b2_o, &rtr->d_b2_h, (void*)&L->post_attn_norm, (void*)&L->pre_ffn_norm, &ff, &fq, &H_d, &eps };
      if (g4_launch(rtr->rc.fn_post_attn_pre_ffn_bf16w_b2, st, 2, 1, 1, 256, 1, 1, args) != 0) return -1;
    }
    if (L->gate_proj.is_q8s) {
      void* args[] = { (void*)&L->gate_proj.ptr, (void*)&L->up_proj.ptr, &rtr->d_b2_x_q8, &rtr->d_b2_mlp_act, &FF_d, &H_d };
      if (g4_launch(rtr->rc.fn_mlp_gu_geglu_b2_q8s, st, (unsigned)((FF_d + 3) / 4), 1, 1, 128, 1, 1, args) != 0) return -1;
    } else {
      void* args[] = { (void*)&L->gate_proj.ptr, (void*)&L->up_proj.ptr, &rtr->d_b2_h_norm, &rtr->d_b2_mlp_act, &FF_d, &H_d };
      if (g4_launch(rtr->rc.fn_mlp_gu_geglu_b2_bf16, st, (unsigned)((FF_d + 3) / 4), 1, 1, 128, 1, 1, args) != 0) return -1;
    }
    if (L->down_proj.is_q8s) {
      int nb = FF_d >> 5;
      void* qargs[] = { &rtr->d_b2_mlp_act, &rtr->d_b2_x_q8, &two, &FF_d };
      if (g4_launch(rt->gc.fn_quantize_q8_1, st, (unsigned)((nb + 7) / 8), 2, 1, 256, 1, 1, qargs) != 0) return -1;
    }
    if (g4r_dispatch_gemv_b2(rtr, rt, &L->down_proj, rtr->d_b2_mlp_act, rtr->d_b2_x_q8, rtr->d_b2_mlp_out, H_d, FF_d) != 0) return -1;
    {
      float lsc = L->layer_scalar;
      void* args[] = { &rtr->d_b2_mlp_out, &rtr->d_b2_h, (void*)&L->post_ffn_norm, &lsc, &H_d, &eps };
      if (g4_launch(rtr->rc.fn_post_ffn_scale_bf16w_b2, st, 2, 1, 1, 256, 1, 1, args) != 0) return -1;
    }
  }

  {
    int need_f32 = (!mtp->post_proj.is_q8s || !mtp->lm_head.is_q8s);
    int need_q8  = (mtp->post_proj.is_q8s || mtp->lm_head.is_q8s);
    CUdeviceptr yf = need_f32 ? rtr->d_b2_h_norm : null_p;
    CUdeviceptr yq = need_q8  ? rtr->d_b2_x_q8   : null_p;
    void* args[] = { &rtr->d_b2_h, (void*)&mtp->final_norm, &yf, &yq, &H_d, &eps };
    if (g4_launch(rtr->rc.fn_rmsnorm_bf16w_b2, st, 2, 1, 1, 256, 1, 1, args) != 0) return -1;
  }
  if (g4r_dispatch_gemv_b2(rtr, rt, &mtp->post_proj, rtr->d_b2_h_norm, rtr->d_b2_x_q8, rtr->d_b2_fb, H_bb, H_d) != 0) return -1;

  {
    int V = G4_MTP_VOCAB, n_parts = G4_MTP_LM_PARTS;
    if (mtp->lm_head.is_q8s) {
      void* largs[] = { (void*)&mtp->lm_head.ptr, &rtr->d_b2_x_q8, &rtr->d_top2_part_v, &rtr->d_top2_part_i, &V, &H_d };
      if (g4_launch(rtr->rc.fn_lm_top2_b2_q8s, st, (unsigned)n_parts, 1, 1, 128, 1, 1, largs) != 0) return -1;
    } else {
      void* largs[] = { (void*)&mtp->lm_head.ptr, &rtr->d_b2_h_norm, &rtr->d_top2_part_v, &rtr->d_top2_part_i, &V, &H_d };
      if (g4_launch(rtr->rc.fn_lm_top2_b2_bf16, st, (unsigned)n_parts, 1, 1, 128, 1, 1, largs) != 0) return -1;
    }
    for (int b = 0; b < 2; b++) {
      CUdeviceptr pv = rtr->d_top2_part_v + (uint64_t)b * (uint64_t)(n_parts * 2) * 4ull;
      CUdeviceptr pi = rtr->d_top2_part_i + (uint64_t)b * (uint64_t)(n_parts * 2) * 4ull;
      CUdeviceptr oi = rtr->d_top2_ids  + (uint64_t)b * 2ull * 4ull;
      CUdeviceptr ov = rtr->d_top2_vals + (uint64_t)b * 3ull * 4ull;
      void* margs[] = { &pv, &pi, &oi, &ov, &n_parts };
      if (g4_launch(rtr->rc.fn_top2_merge, st, 1, 1, 1, 256, 1, 1, margs) != 0) return -1;
    }
  }
  return 0;
}

static inline int g4r_draft_step_b2_top2(
    G4ReTreeRuntime* rtr, const G4MtpRuntime* mtp, const G4Runtime* rt,
    const int32_t tok_ids[2], CUdeviceptr d_fb_in0, CUdeviceptr d_fb_in1,
    CUdeviceptr d_fb_out0, CUdeviceptr d_fb_out1,
    int32_t out_top2_ids[2][2], float out_top2_vals[2][3]) {
  CUstream st = rt->gc.stream;
  int H_bb = G4_MTP_H_BACKBONE, comb_dim = 2 * H_bb;
  if (g4_retree_sync_layout(rtr, rt) != 0) return -1;

  rtr->h_stage_b2_toks[0] = tok_ids[0];
  rtr->h_stage_b2_toks[1] = tok_ids[1];
  CUdeviceptr c0_p = rtr->d_b2_comb;
  CUdeviceptr c1_p = rtr->d_b2_comb + (uint64_t)comb_dim * 4ull;
  if (cuMemcpyHtoDAsync(rtr->d_b2_tok_ids, rtr->h_stage_b2_toks, 8, st) != CUDA_SUCCESS ||
      cuMemcpyDtoDAsync(c0_p + (uint64_t)H_bb * 4ull, d_fb_in0, (size_t)H_bb * 4u, st) != CUDA_SUCCESS ||
      cuMemcpyDtoDAsync(c1_p + (uint64_t)H_bb * 4ull, d_fb_in1, (size_t)H_bb * 4u, st) != CUDA_SUCCESS) {
    return -1;
  }

  int ran_graph = 0;
  if (!rtr->graph_disabled && !mtp->graph_disabled) {
    if (!rtr->draft_b2_graph_ready) {
      if (cuStreamSynchronize(st) != CUDA_SUCCESS) return -1;
      if (cuStreamBeginCapture(st, CU_STREAM_CAPTURE_MODE_RELAXED) == CUDA_SUCCESS) {
        int rc = g4r_emit_draft_step_b2_top2(rtr, mtp, rt);
        CUresult er = cuStreamEndCapture(st, &rtr->draft_b2_graph);
        if (rc == 0 && er == CUDA_SUCCESS && rtr->draft_b2_graph != NULL) {
          if (cuGraphInstantiate(&rtr->draft_b2_exec, rtr->draft_b2_graph, 0) == CUDA_SUCCESS) {
            rtr->draft_b2_graph_ready = 1;
          } else {
            cuGraphDestroy(rtr->draft_b2_graph);
            rtr->draft_b2_graph = NULL;
          }
        }
      }
    }
    if (rtr->draft_b2_graph_ready) {
      if (cuGraphLaunch(rtr->draft_b2_exec, st) != CUDA_SUCCESS) return -1;
      ran_graph = 1;
    }
  }
  if (!ran_graph) {
    if (g4r_emit_draft_step_b2_top2(rtr, mtp, rt) != 0) return -1;
  }

  if (d_fb_out0 != 0 && cuMemcpyDtoDAsync(d_fb_out0, rtr->d_b2_fb, (size_t)H_bb * 4u, st) != CUDA_SUCCESS) return -1;
  if (d_fb_out1 != 0 && cuMemcpyDtoDAsync(d_fb_out1, rtr->d_b2_fb + (uint64_t)H_bb * 4ull, (size_t)H_bb * 4u, st) != CUDA_SUCCESS) return -1;
  if (cuMemcpyDtoHAsync(out_top2_ids, rtr->d_top2_ids, 16, st) != CUDA_SUCCESS ||
      cuMemcpyDtoHAsync(out_top2_vals, rtr->d_top2_vals, 24, st) != CUDA_SUCCESS ||
      cuStreamSynchronize(st) != CUDA_SUCCESS) return -1;
  return 0;
}

// ---- Ancestor-Masked Small-M Target Tree Verification (M <= 8) --------------
static inline int g4_retree_emit_verify_batch(
    G4ReTreeRuntime* rtr, G4MtpRuntime* mtp, G4Runtime* rt,
    const G4ReTreeDesc* desc) {
  int M = desc->M;
  const G4HParams* hp = &rt->meta.hp;
  CUstream st = rt->gc.stream;
  int H = hp->n_embd, V = hp->n_vocab, E = hp->n_expert, K_used = hp->n_expert_used;
  int FF = hp->n_ff, FF_exp = hp->n_ff_exp, n_head = hp->n_head;
  float eps = hp->rms_eps;
  int exact = rt->exact_mode;
  CUdeviceptr null_p = 0;

  {
    int ty = (int)rt->tok_embd.ty;
    float esc = sqrtf((float)H);
    void* args[] = { &rt->tok_embd.ptr, &ty, &mtp->d_verify_ids, &rt->d_x, &M, &H, &esc };
    if (g4_launch(rt->gc.fn_embed_scale, st, (unsigned)M, 1, 1, 256, 1, 1, args) != 0) return -1;
  }

  uint64_t p_depths = desc->packed_depths;
  uint64_t p_anc    = desc->packed_anc;
  int use_lora = (rt->lora != NULL && rt->lora->active && rt->lora->rank > 0);
  int use_bias = (rt->lora != NULL && rt->lora->active && rt->lora->d_router_bias != 0);

  for (int il = 0; il < hp->n_layer; il++) {
    const G4LayerDev* L = &rt->layers[il];
    int n_kv = L->n_kv, hd_l = L->head_dim;
    int q_dim = n_head * hd_l, kv_dim = n_kv * hd_l;
    int has_v = (L->wv.ptr != 0);
    int use_fold = g4_retree_layer_is_folded(rt, L);
    CUdeviceptr rope_inv = L->is_swa ? rt->d_rope_inv_swa : rt->d_rope_inv_full;

    {
      CUdeviceptr y_f32 = (exact || use_lora) ? rt->d_x_norm : null_p;
      CUdeviceptr y_q8  = exact ? null_p : rt->d_x_q8;
      void* args[] = { &rt->d_x, (void*)&L->attn_norm.ptr, &y_f32, &y_q8, &M, &H, &eps };
      if (g4_launch(rt->gc.fn_rmsnorm_q8, st, (unsigned)M, 1, 1, 256, 1, 1, args) != 0) return -1;
    }

    if (!exact && M >= 2 && M <= 8) {
      int ty_q = (int)L->wq.ty, ty_k = (int)L->wk.ty, ty_v = (int)L->wv.ty;
      int nv = has_v ? kv_dim : 0, tot = q_dim + kv_dim + nv;
      void* args[] = { (void*)&L->wq.ptr, &ty_q, (void*)&L->wk.ptr, &ty_k, (void*)&L->wv.ptr, &ty_v,
                       &rt->d_x_q8, &rt->d_q, &rt->d_k, &rt->d_v, &M, &q_dim, &kv_dim, &nv, &H };
      if (g4_launch(mtp->mc.fn_qkv_proj_q8_smallm, st, (unsigned)((tot + 3) / 4), 1, 1, 128, 1, 1, args) != 0) return -1;
    } else {
      if (g4m_verify_linear(mtp, rt, &L->wq, rt->d_x_norm, rt->d_x_q8, rt->d_q, M, q_dim, H) != 0) return -1;
      if (g4m_verify_linear(mtp, rt, &L->wk, rt->d_x_norm, rt->d_x_q8, rt->d_k, M, kv_dim, H) != 0) return -1;
      if (has_v && g4m_verify_linear(mtp, rt, &L->wv, rt->d_x_norm, rt->d_x_q8, rt->d_v, M, kv_dim, H) != 0) return -1;
    }
    if (use_lora) {
      if (g4_apply_lora_pair(rt, &rt->lora->proj[il][0], rt->d_x_norm, rt->d_q, M, 1) != 0) return -1;
      if (g4_apply_lora_pair(rt, &rt->lora->proj[il][1], rt->d_x_norm, rt->d_k, M, 1) != 0) return -1;
      if (has_v && g4_apply_lora_pair(rt, &rt->lora->proj[il][2], rt->d_x_norm, rt->d_v, M, 1) != 0) return -1;
    }

    {
      unsigned gx = (unsigned)(n_head + n_kv);
      if (use_fold) {
        float fc = L->k_norm_scalar;
        void* args[] = { &rt->d_q, &rt->d_k, (void*)&L->attn_q_norm.ptr, &rope_inv,
                         (void*)&L->kv_v, &rt->d_pos, &p_depths, &M, &n_head, &n_kv, &hd_l, &fc, &eps };
        if (g4_launch(rtr->rc.fn_qkv_norm_rope_kv_folded_tree_dpos, st, gx, (unsigned)M, 1, 256, 1, 1, args) != 0) return -1;
      } else {
        CUdeviceptr v_src = has_v ? rt->d_v : null_p;
        int kv_mask = L->kv_cap_mask;
        void* args[] = { &rt->d_q, &rt->d_k, &v_src, (void*)&L->attn_q_norm.ptr, (void*)&L->attn_k_norm.ptr,
                         &rope_inv, (void*)&L->kv_k, (void*)&L->kv_v,
                         &rt->d_pos, &p_depths, &M, &n_head, &n_kv, &hd_l, &kv_mask, &eps };
        if (g4_launch(rtr->rc.fn_qkv_norm_rope_kv_tree_dpos, st, gx, (unsigned)M, 1, 256, 1, 1, args) != 0) return -1;
      }
    }

    {
      int swa_win = L->is_swa ? hp->sliding_window : 0;
      int kv_mask = L->kv_cap_mask;
      if (use_fold) {
        void* args[] = { &rt->d_q, (void*)&L->kv_v, &rope_inv, &rt->d_attn_out,
                         &rt->d_pos, &p_depths, &p_anc, &M, &n_head, &n_kv };
        if (g4_launch(rtr->rc.fn_flash_prefill_folded_512_tree_dpos, st, (unsigned)n_head, (unsigned)M, 1, 128, 1, 1, args) != 0) return -1;
      } else {
        void* args[] = { &rt->d_q, (void*)&L->kv_k, (void*)&L->kv_v, &rt->d_attn_out,
                         &rt->d_pos, &p_depths, &p_anc, &M, &n_head, &n_kv, &hd_l, &swa_win, &kv_mask };
        if (g4_launch(rtr->rc.fn_flash_prefill_tree_dpos, st, (unsigned)n_head, (unsigned)M, 1, 128, 1, 1, args) != 0) return -1;
      }
      if (!exact) {
        int nb = q_dim >> 5;
        void* qargs[] = { &rt->d_attn_out, &rt->d_x_q8, &M, &q_dim };
        if (g4_launch(rt->gc.fn_quantize_q8_1, st, (unsigned)((nb + 7) / 8), (unsigned)M, 1, 256, 1, 1, qargs) != 0) return -1;
      }
    }

    if (g4m_verify_linear(mtp, rt, &L->wo, rt->d_attn_out, rt->d_x_q8, rt->d_o_proj, M, H, q_dim) != 0) return -1;
    if (use_lora && g4_apply_lora_pair(rt, &rt->lora->proj[il][3], rt->d_attn_out, rt->d_o_proj, M, 1) != 0) return -1;

    {
      CUdeviceptr mf = (exact || use_lora) ? rt->d_mlp_f32 : null_p;
      CUdeviceptr mq = exact ? null_p : rt->d_mlp_q8;
      CUdeviceptr ef = exact ? rt->d_moe_f32 : null_p;
      CUdeviceptr eq = exact ? null_p : rt->d_moe_q8;
      void* args[] = { &rt->d_o_proj, &rt->d_x, (void*)&L->post_attn_norm.ptr, (void*)&L->ffn_norm.ptr,
                       (void*)&L->pre_ffw_norm_2.ptr, (void*)&L->ffn_gate_inp_scale.ptr,
                       &rt->d_res_attn, &mf, &mq, &ef, &eq, &rt->d_router_in, &M, &H, &eps };
      if (g4_launch(rt->gc.fn_post_attn_prep_ffn, st, (unsigned)M, 1, 1, 256, 1, 1, args) != 0) return -1;
    }

    {
      void* rargs[] = { (void*)&L->ffn_gate_inp.ptr, &rt->d_router_in, &rt->d_router_log, &M, &E, &H };
      if (g4_launch(rt->gc.fn_router_gemv_f32, st, (unsigned)((E + 1) / 2), (unsigned)M, 1, 64, 1, 1, rargs) != 0) return -1;
      if (use_bias) {
        CUdeviceptr bp = rt->lora->d_router_bias + (uint64_t)il * (uint64_t)E * 2ull;
        void* targs[] = { &rt->d_router_log, &bp, (void*)&L->ffn_down_exps_scale.ptr,
                          &rt->d_top_ids, &rt->d_top_w, &M, &E, &K_used };
        if (g4_launch(rt->gc.fn_router_topk8_bias_w32, st, (unsigned)M, 1, 1, 32, 1, 1, targs) != 0) return -1;
      } else {
        void* targs[] = { &rt->d_router_log, (void*)&L->ffn_down_exps_scale.ptr,
                          &rt->d_top_ids, &rt->d_top_w, &M, &E, &K_used };
        if (g4_launch(rt->gc.fn_router_topk8_w32, st, (unsigned)M, 1, 1, 32, 1, 1, targs) != 0) return -1;
      }
    }

    if (!exact && !use_lora && M >= 2 && M <= 8 && L->ffn_gate.ty == L->ffn_up.ty &&
        (L->ffn_gate.ty == G4_TY_Q8_SPLIT || L->ffn_gate.ty == G4_TY_Q5_K ||
         L->ffn_gate.ty == G4_TY_Q4_K || L->ffn_gate.ty == G4_TY_Q6K_SPLIT)) {
      int ty_gu = (int)L->ffn_gate.ty;
      void* gargs[] = { (void*)&L->ffn_gate.ptr, (void*)&L->ffn_up.ptr, &ty_gu, &rt->d_mlp_q8, &rt->d_sh_gate, &M, &H, &FF };
      if (g4_launch(mtp->mc.fn_shexp_gu_geglu_q8_smallm, st, (unsigned)((FF + 3) / 4), 1, 1, 128, 1, 1, gargs) != 0) return -1;
      int nb = FF >> 5;
      void* qargs[] = { &rt->d_sh_gate, &rt->d_sh_act_q8, &M, &FF };
      if (g4_launch(rt->gc.fn_quantize_q8_1, st, (unsigned)((nb + 7) / 8), (unsigned)M, 1, 256, 1, 1, qargs) != 0) return -1;
      if (g4m_verify_linear(mtp, rt, &L->ffn_down, null_p, rt->d_sh_act_q8, rt->d_mlp_out, M, H, FF) != 0) return -1;
    } else {
      if (g4m_verify_linear(mtp, rt, &L->ffn_gate, rt->d_mlp_f32, rt->d_mlp_q8, rt->d_sh_gate, M, FF, H) != 0) return -1;
      if (use_lora && g4_apply_lora_pair(rt, &rt->lora->proj[il][4], rt->d_mlp_f32, rt->d_sh_gate, M, 1) != 0) return -1;
      if (g4m_verify_linear(mtp, rt, &L->ffn_up, rt->d_mlp_f32, rt->d_mlp_q8, rt->d_sh_up, M, FF, H) != 0) return -1;
      if (use_lora && g4_apply_lora_pair(rt, &rt->lora->proj[il][5], rt->d_mlp_f32, rt->d_sh_up, M, 1) != 0) return -1;
      int tot_ff = M * FF;
      void* aargs[] = { &rt->d_sh_gate, &rt->d_sh_up, &tot_ff };
      if (g4_launch(rt->gc.fn_geglu_mul_inplace, st, (unsigned)((tot_ff + 255) / 256), 1, 1, 256, 1, 1, aargs) != 0) return -1;
      if (!exact) {
        int nb = FF >> 5;
        void* qargs[] = { &rt->d_sh_gate, &rt->d_sh_act_q8, &M, &FF };
        if (g4_launch(rt->gc.fn_quantize_q8_1, st, (unsigned)((nb + 7) / 8), (unsigned)M, 1, 256, 1, 1, qargs) != 0) return -1;
      }
      if (g4m_verify_linear(mtp, rt, &L->ffn_down, rt->d_sh_gate, rt->d_sh_act_q8, rt->d_mlp_out, M, H, FF) != 0) return -1;
      if (use_lora && g4_apply_lora_pair(rt, &rt->lora->proj[il][6], rt->d_sh_gate, rt->d_mlp_out, M, 1) != 0) return -1;
    }

    if (exact) {
      int ty_gu = (int)L->ffn_gate_up_exps.ty, ty_dn = (int)L->ffn_down_exps.ty;
      uint64_t str_gu = L->ffn_gate_up_exps.stride0, str_dn = L->ffn_down_exps.stride0;
      void* gargs[] = { (void*)&L->ffn_gate_up_exps.ptr, &ty_gu, &str_gu, &rt->d_top_ids,
                        &rt->d_moe_f32, &rt->d_moe_act_f32, &M, &H, &FF_exp, &K_used };
      if (g4_launch(rt->gc.fn_moe_gu_geglu_f32, st, (unsigned)((FF_exp + 3) / 4), (unsigned)(M * K_used), 1, 128, 1, 1, gargs) != 0) return -1;
      void* dargs[] = { (void*)&L->ffn_down_exps.ptr, &ty_dn, &str_dn, &rt->d_top_ids, &rt->d_top_w,
                        &rt->d_moe_act_f32, &rt->d_moe_out, &M, &H, &FF_exp, &K_used };
      if (g4_launch(rt->gc.fn_moe_dn_reduce_f32, st, (unsigned)((H + 3) / 4), (unsigned)M, 1, 128, 1, 1, dargs) != 0) return -1;
    } else if (M >= 2 && M <= 8) {
      int max_t = G4_MAX_TILES;
      int grid_t = M * K_used;
      if (grid_t > max_t) grid_t = max_t;
      int ty_gu = (int)L->ffn_gate_up_exps.ty, ty_dn = (int)L->ffn_down_exps.ty;
      uint64_t str_gu = L->ffn_gate_up_exps.stride0, str_dn = L->ffn_down_exps.stride0;
      void* bargs[] = { &rt->d_top_ids, &rt->d_tile_exp, &rt->d_tile_cnt, &rt->d_tile_toks,
                        &rt->d_tile_slots, &rt->d_n_tiles, &M, &K_used, &E, &max_t };
      if (g4_launch(rt->gc.fn_moe_build_tiles64, st, 1, 1, 1, 128, 1, 1, bargs) != 0) return -1;
      void* gargs[] = { (void*)&L->ffn_gate_up_exps.ptr, &ty_gu, &str_gu, &rt->d_moe_q8,
                        &rt->d_tile_exp, &rt->d_tile_cnt, &rt->d_tile_toks, &rt->d_tile_slots,
                        &rt->d_n_tiles, &rt->d_moe_act_f32, &H, &FF_exp };
      if (g4_launch(mtp->mc.fn_moe_gu_geglu_q8_grouped, st, (unsigned)((FF_exp + 3) / 4), (unsigned)grid_t, 1, 128, 1, 1, gargs) != 0) return -1;
      int m_slots = M * K_used, nb = FF_exp >> 5;
      void* qargs[] = { &rt->d_moe_act_f32, &rt->d_moe_act_q8, &m_slots, &FF_exp };
      if (g4_launch(rt->gc.fn_quantize_q8_1, st, (unsigned)((nb + 7) / 8), (unsigned)m_slots, 1, 256, 1, 1, qargs) != 0) return -1;
      void* dargs[] = { (void*)&L->ffn_down_exps.ptr, &ty_dn, &str_dn, &rt->d_moe_act_q8,
                        &rt->d_tile_exp, &rt->d_tile_cnt, &rt->d_tile_slots, &rt->d_n_tiles,
                        &rt->d_moe_slot_out, &H, &FF_exp };
      if (g4_launch(mtp->mc.fn_moe_dn_q8_grouped, st, (unsigned)((H + 3) / 4), (unsigned)grid_t, 1, 128, 1, 1, dargs) != 0) return -1;
      void* rargs[] = { &rt->d_moe_slot_out, &rt->d_top_w, &rt->d_moe_out, &M, &H, &K_used };
      if (g4_launch(rt->gc.fn_moe_reduce_slots, st, (unsigned)((H + 255) / 256), (unsigned)M, 1, 256, 1, 1, rargs) != 0) return -1;
    } else {
      int ty_gu = (int)L->ffn_gate_up_exps.ty, ty_dn = (int)L->ffn_down_exps.ty;
      uint64_t str_gu = L->ffn_gate_up_exps.stride0, str_dn = L->ffn_down_exps.stride0;
      int m_slots = M * K_used;
      void* gargs[] = { (void*)&L->ffn_gate_up_exps.ptr, &ty_gu, &str_gu, &rt->d_top_ids,
                        &rt->d_moe_q8, &rt->d_moe_act_f32, &M, &H, &FF_exp, &K_used };
      if (g4_launch(rt->gc.fn_moe_gu_geglu_f32_m1, st, (unsigned)((FF_exp + 3) / 4), (unsigned)m_slots, 1, 128, 1, 1, gargs) != 0) return -1;
      int nb = FF_exp >> 5;
      void* qargs[] = { &rt->d_moe_act_f32, &rt->d_moe_act_q8, &m_slots, &FF_exp };
      if (g4_launch(rt->gc.fn_quantize_q8_1, st, (unsigned)((nb + 7) / 8), (unsigned)m_slots, 1, 256, 1, 1, qargs) != 0) return -1;
      void* dargs[] = { (void*)&L->ffn_down_exps.ptr, &ty_dn, &str_dn, &rt->d_top_ids, &rt->d_top_w,
                        &rt->d_moe_act_q8, &rt->d_moe_out, &M, &H, &FF_exp, &K_used };
      if (g4_launch(rt->gc.fn_moe_dn_reduce_q8, st, (unsigned)((H + 3) / 4), (unsigned)M, 1, 128, 1, 1, dargs) != 0) return -1;
    }

    {
      CUdeviceptr lsc = L->layer_out_scale.ptr;
      void* args[] = { &rt->d_mlp_out, &rt->d_moe_out, &rt->d_res_attn,
                       (void*)&L->post_ffw_norm_1.ptr, (void*)&L->post_ffw_norm_2.ptr,
                       (void*)&L->post_ffw_norm.ptr, &lsc, &rt->d_x, &M, &H, &eps };
      if (g4_launch(rt->gc.fn_post_ffn_combine_scale, st, (unsigned)M, 1, 1, 256, 1, 1, args) != 0) return -1;
    }
  }

  {
    CUdeviceptr y_q8 = exact ? null_p : rt->d_x_q8;
    void* args[] = { &rt->d_x, &rt->output_norm.ptr, &rt->d_x_norm, &y_q8, &M, &H, &eps };
    if (g4_launch(rt->gc.fn_rmsnorm_q8, st, (unsigned)M, 1, 1, 256, 1, 1, args) != 0) return -1;
  }
  {
    int n_parts = G4_MTP_LM_PARTS;
    int ty = (int)rt->tok_embd.ty;
    if (exact && (ty == G4_TY_Q8_SPLIT || ty == G4_TY_Q6K_SPLIT)) {
      void* largs[] = { &rt->tok_embd.ptr, &ty, &rt->d_x_norm, &mtp->d_lm_part_v, &mtp->d_lm_part_i, &M, &V, &H };
      if (g4_launch(mtp->mc.fn_lm_f32_argmax_smallm, st, (unsigned)n_parts, 1, 1, 128, 1, 1, largs) != 0) return -1;
      void* margs[] = { &mtp->d_lm_part_v, &mtp->d_lm_part_i, &mtp->d_v_out_ids, &mtp->d_v_out_vals, &M, &n_parts };
      if (g4_launch(mtp->mc.fn_argmax_merge_batch, st, (unsigned)M, 1, 1, 256, 1, 1, margs) != 0) return -1;
    } else if (!exact && (ty == G4_TY_Q8_SPLIT || ty == G4_TY_Q6K_SPLIT)) {
      unsigned smem = ((H >> 5) <= 88) ? (unsigned)(M * (H >> 5) * 40) : 0u;
      CUfunction fn_lm = (ty == G4_TY_Q8_SPLIT) ? mtp->mc.fn_lm_q8s_argmax_smallm : mtp->mc.fn_lm_q6ks_argmax_smallm;
      void* largs[] = { &rt->tok_embd.ptr, &rt->d_x_q8, &mtp->d_lm_part_v, &mtp->d_lm_part_i, &M, &V, &H };
      if (g4m_launch_smem(fn_lm, st, (unsigned)n_parts, 1, 1, 128, 1, 1, smem, largs) != 0) return -1;
      void* margs[] = { &mtp->d_lm_part_v, &mtp->d_lm_part_i, &mtp->d_v_out_ids, &mtp->d_v_out_vals, &M, &n_parts };
      if (g4_launch(mtp->mc.fn_argmax_merge_batch, st, (unsigned)M, 1, 1, 256, 1, 1, margs) != 0) return -1;
    } else {
      for (int m = 0; m < M; m++) {
        CUdeviceptr xm_f = rt->d_x_norm + (uint64_t)m * (uint64_t)H * 4ull;
        CUdeviceptr xm_q = rt->d_x_q8 + (uint64_t)m * (uint64_t)(H >> 5) * 40ull;
        if (g4_dispatch_linear(rt, &rt->tok_embd, xm_f, xm_q, rt->d_logits, 1, V, H) != 0) return -1;
        int np = 256;
        void* pargs[] = { &rt->d_logits, &rt->d_part_v, &rt->d_part_i, &V };
        if (g4_launch(rt->gc.fn_argmax_part, st, (unsigned)np, 1, 1, 256, 1, 1, pargs) != 0) return -1;
        CUdeviceptr oid = mtp->d_v_out_ids + (uint64_t)m * 4ull;
        CUdeviceptr oval = mtp->d_v_out_vals + (uint64_t)m * 4ull;
        void* margs[] = { &rt->d_part_v, &rt->d_part_i, &oid, &oval, &np };
        if (g4_launch(rt->gc.fn_argmax_merge_256, st, 1, 1, 1, 256, 1, 1, margs) != 0) return -1;
      }
    }
  }
  return 0;
}

static inline int g4_retree_verify_batch(
    G4ReTreeRuntime* rtr, G4MtpRuntime* mtp, G4Runtime* rt,
    const G4ReTreeDesc* desc, const int32_t* draft_ids,
    int32_t* out_verify_ids, float* out_verify_vals) {
  if (!rtr || !mtp || !rt || !desc || !draft_ids || !out_verify_ids) return -1;
  if (g4_retree_check_admission(mtp, rt, 0, 0, NULL, 0) != 0) return -1;
  // Validate externally supplied descriptor strictly BEFORE eager or graph launch!
  if (g4_retree_validate_desc(desc) != 0) return -1;

  int M = desc->M;
  int pos0 = rt->pos;
  if (pos0 < 0 || pos0 + M > rt->ctx_cap || M > rt->m_max) return -1;
  int n_vocab = rt->meta.hp.n_vocab;
  for (int i = 0; i < M; i++) {
    if (draft_ids[i] < 0 || draft_ids[i] >= n_vocab) return -1;
    rtr->h_stage_verify_ids[i] = draft_ids[i];
  }
  if (g4_validate_swa_batch(rt, pos0, M) != 0) return -1;
  if (g4_minsky_on_pre_write(rt, pos0, M) != 0) return -1;
  if (g4_retree_sync_layout(rtr, rt) != 0) return -1;

  CUstream st = rt->gc.stream;
  if (cuMemcpyHtoDAsync(mtp->d_verify_ids, rtr->h_stage_verify_ids, (size_t)M * 4u, st) != CUDA_SUCCESS) return -1;

  int ran_graph = 0;
  int k = (int)desc->kind;
  if (!rtr->graph_disabled && !mtp->graph_disabled && rt->lora == NULL &&
      k >= 0 && k < (int)G4_RT_TOPO_COUNT) {
    G4ReTreeDesc std_d;
    if (g4_retree_build_desc((G4ReTreeTopoKind)k, &std_d) == 0 &&
        std_d.M == desc->M && std_d.packed_depths == desc->packed_depths &&
        std_d.packed_anc == desc->packed_anc) {
      if (!rtr->verify_graph_ready[k]) {
        if (cuStreamSynchronize(st) != CUDA_SUCCESS) return -1;
        if (cuStreamBeginCapture(st, CU_STREAM_CAPTURE_MODE_RELAXED) == CUDA_SUCCESS) {
          int rc = g4_retree_emit_verify_batch(rtr, mtp, rt, desc);
          CUresult er = cuStreamEndCapture(st, &rtr->verify_graph[k]);
          if (rc == 0 && er == CUDA_SUCCESS && rtr->verify_graph[k] != NULL) {
            if (cuGraphInstantiate(&rtr->verify_exec[k], rtr->verify_graph[k], 0) == CUDA_SUCCESS) {
              rtr->verify_graph_ready[k] = 1;
            } else {
              cuGraphDestroy(rtr->verify_graph[k]);
              rtr->verify_graph[k] = NULL;
            }
          }
        }
      }
      if (rtr->verify_graph_ready[k]) {
        if (cuGraphLaunch(rtr->verify_exec[k], st) != CUDA_SUCCESS) return -1;
        ran_graph = 1;
      }
    }
  }
  if (!ran_graph) {
    if (g4_retree_emit_verify_batch(rtr, mtp, rt, desc) != 0) return -1;
  }

  if (cuMemcpyDtoHAsync(out_verify_ids, mtp->d_v_out_ids, (size_t)M * 4u, st) != CUDA_SUCCESS) return -1;
  if (out_verify_vals && cuMemcpyDtoHAsync(out_verify_vals, mtp->d_v_out_vals, (size_t)M * 4u, st) != CUDA_SUCCESS) return -1;
  if (cuStreamSynchronize(st) != CUDA_SUCCESS) return -1;
  return 0;
}

// Helper: bridge single-sync linear `g4_mtp_step` (K in {0..6}) with full anchor refresh & packed_path!
static inline int g4_retree_run_linear_fallback(
    G4ReTreeRuntime* rtr, G4MtpRuntime* mtp, G4Runtime* rt, int K_req,
    G4ReTreeTopoKind topo_tag, int32_t* io_anchor_tok, int32_t* out_tokens,
    G4MtpStepStats* out_stats, G4ReTreeAcceptResult* out_acc) {
  int pos0 = rt->pos;
  int rem  = rt->ctx_cap - pos0;
  int K    = (K_req < rem - 1) ? K_req : (rem - 1);
  if (K < 0) K = 0;

  int saved_kv_folded[G4_MAX_LAYERS];
  int nl_rt = rt->meta.hp.n_layer;
  if (nl_rt > G4_MAX_LAYERS) nl_rt = G4_MAX_LAYERS;
  for (int il = 0; il < nl_rt; il++) {
    saved_kv_folded[il] = rt->layers[il].kv_folded;
    rt->layers[il].kv_folded = g4_retree_layer_is_folded(rt, &rt->layers[il]);
  }

  G4MtpStepStats fb_st;
  memset(&fb_st, 0, sizeof fb_st);
  int rc = g4_mtp_step(mtp, rt, K, io_anchor_tok, out_tokens, &fb_st);
  for (int il = 0; il < nl_rt; il++) {
    rt->layers[il].kv_folded = saved_kv_folded[il];
  }
  if (rc != 0) return rc;

  CUstream st = rt->gc.stream;
  int H_bb = rt->meta.hp.n_embd;
  // When K == 0 (final context slot), g4_mtp_step skips refreshing mtp->d_anchor_h: refresh it now!
  if (K == 0) {
    CUdeviceptr src_base = mtp->use_pre_norm_hidden ? rt->d_x : rt->d_x_norm;
    if (cuMemcpyDtoDAsync(mtp->d_anchor_h, src_base, (size_t)H_bb * 4u, st) != CUDA_SUCCESS) return -1;
  }
  if (cuStreamSynchronize(st) != CUDA_SUCCESS) return -1;

  rtr->rounds_total++;
  if ((int)topo_tag >= 0 && (int)topo_tag < (int)G4_RT_TOPO_COUNT) {
    rtr->rounds_topo[(int)topo_tag]++;
  }
  if (out_stats) *out_stats = fb_st;
  if (out_acc) {
    memset(out_acc, 0, sizeof *out_acc);
    out_acc->n_accepted_drafts = fb_st.accepted;
    out_acc->n_emitted         = fb_st.emitted;
    out_acc->winner_node       = fb_st.accepted;
    out_acc->packed_path       = 0ull;
    for (int i = 0; i < fb_st.emitted && i < G4_RT_MAX_NODES; i++) {
      out_acc->emitted_tokens[i] = out_tokens[i];
      out_acc->accepted_path[i]  = (uint8_t)i;
      out_acc->packed_path      |= ((uint64_t)(uint8_t)i) << (unsigned)(i * 8);
    }
  }
  return 0;
}

// ---- Execute ONE Full Margin-Gated / Cost-Aware Asymmetric ReTree Round -----
static inline int g4_retree_step(
    G4ReTreeRuntime* rtr, G4MtpRuntime* mtp, G4Runtime* rt,
    int32_t* io_anchor_tok, int32_t* out_tokens,
    G4MtpStepStats* out_stats, G4ReTreeAcceptResult* out_acc) {
  if (!rtr || !mtp || !rt || !io_anchor_tok || !out_tokens) return -1;
  // Validate admission + `*io_anchor_tok` range BEFORE any drafting kernel launch!
  if (g4_retree_check_admission(mtp, rt, 1, *io_anchor_tok, NULL, 0) != 0) return -1;
  if (g4_retree_validate_policy(&rtr->policy) != 0) return -1;

  int pos0 = rt->pos;
  int rem  = rt->ctx_cap - pos0;
  if (rem < G4_RT_MAX_NODES) {
    return g4_retree_run_linear_fallback(
        rtr, mtp, rt, (rem > 1) ? (rem - 1) : 0, G4_RT_TOPO_LIN4,
        io_anchor_tok, out_tokens, out_stats, out_acc);
  }

  // Cost-Aware Single-Sync Linear Escape Route (LIN4 K=4 or LIN6 K=6):
  // When pi*(m) selects a linear arm uniformly across margins, run single-graph g4_mtp_step
  // directly (1 host sync instead of 6-8 host syncs)!
  G4ReTreeTopoKind uni_lin = G4_RT_TOPO_LIN4;
  if (rtr->policy.cost_aware && g4_retree_uniform_linear_escape(&rtr->policy, &uni_lin)) {
    int K_lin = (uni_lin == G4_RT_TOPO_LIN6) ? 6 : 4;
    return g4_retree_run_linear_fallback(
        rtr, mtp, rt, K_lin, uni_lin, io_anchor_tok, out_tokens, out_stats, out_acc);
  }

  CUstream st = rt->gc.stream;
  int H_bb = G4_MTP_H_BACKBONE;
  rtr->h_stage_pos[0] = (pos0 - 1) + mtp->pos_q_offset;
  rtr->h_stage_pos[1] = pos0 - 1;
  if (cuMemcpyHtoDAsync(rtr->d_pos_pair, rtr->h_stage_pos, 8, st) != CUDA_SUCCESS) return -1;

  double t_d0 = g4_now_ms();
  int32_t draft_ids[G4_RT_MAX_NODES] = {0};
  draft_ids[0] = *io_anchor_tok;

  int32_t top2_0[2] = {0, 0};
  float vals_0[3] = {0.0f, 0.0f, 0.0f};
  CUdeviceptr fb0 = rtr->d_fb_slots;
  if (g4r_draft_step_b1_top2(rtr, mtp, rt, draft_ids[0], mtp->d_anchor_h, fb0, top2_0, vals_0) != 0) return -1;

  G4ReTreeTopoKind kind = g4_retree_select_topo(vals_0[2], &rtr->policy);
  G4ReTreeDesc desc;
  if (g4_retree_build_desc(kind, &desc) != 0) return -1;

  draft_ids[1] = top2_0[0];
  if (kind == G4_RT_TOPO_LIN4 || kind == G4_RT_TOPO_LIN6) {
    int K_lin = (kind == G4_RT_TOPO_LIN6) ? 6 : 4;
    CUdeviceptr prev_fb = fb0;
    for (int d = 1; d < K_lin; d++) {
      int32_t t2[2]; float v2[3];
      CUdeviceptr cur_fb = rtr->d_fb_slots + (uint64_t)d * (uint64_t)H_bb * 4ull;
      if (g4r_draft_step_b1_top2(rtr, mtp, rt, draft_ids[d], prev_fb, cur_fb, t2, v2) != 0) return -1;
      draft_ids[d + 1] = t2[0];
      prev_fb = cur_fb;
    }
  } else if (kind == G4_RT_TOPO_TREE5_2) {
    draft_ids[2] = top2_0[1];
    int32_t b2_in[2] = { draft_ids[1], draft_ids[2] };
    int32_t b2_out[2][2]; float b2_vals[2][3];
    CUdeviceptr fb1 = rtr->d_fb_slots + 1ull * (uint64_t)H_bb * 4ull;
    CUdeviceptr fb2 = rtr->d_fb_slots + 2ull * (uint64_t)H_bb * 4ull;
    if (g4r_draft_step_b2_top2(rtr, mtp, rt, b2_in, fb0, fb0, fb1, fb2, b2_out, b2_vals) != 0) return -1;
    draft_ids[3] = b2_out[0][0];
    draft_ids[4] = b2_out[1][0];
    int32_t t2[2]; float v2[3];
    CUdeviceptr fb3 = rtr->d_fb_slots + 3ull * (uint64_t)H_bb * 4ull;
    CUdeviceptr fb5 = rtr->d_fb_slots + 5ull * (uint64_t)H_bb * 4ull;
    CUdeviceptr fb6 = rtr->d_fb_slots + 6ull * (uint64_t)H_bb * 4ull;
    if (g4r_draft_step_b1_top2(rtr, mtp, rt, draft_ids[3], fb1, fb3, t2, v2) != 0) return -1;
    draft_ids[5] = t2[0];
    if (g4r_draft_step_b1_top2(rtr, mtp, rt, draft_ids[5], fb3, fb5, t2, v2) != 0) return -1;
    draft_ids[6] = t2[0];
    if (g4r_draft_step_b1_top2(rtr, mtp, rt, draft_ids[6], fb5, fb6, t2, v2) != 0) return -1;
    draft_ids[7] = t2[0];
  } else if (kind == G4_RT_TOPO_TREE6_1) {
    draft_ids[2] = top2_0[1];
    int32_t t2[2]; float v2[3];
    int seq[6] = { 1, 3, 4, 5, 6, 7 };
    CUdeviceptr prev_fb = fb0;
    for (int s = 0; s < 5; s++) {
      CUdeviceptr nxt_fb = rtr->d_fb_slots + (uint64_t)(s + 1) * (uint64_t)H_bb * 4ull;
      if (g4r_draft_step_b1_top2(rtr, mtp, rt, draft_ids[seq[s]], prev_fb, nxt_fb, t2, v2) != 0) return -1;
      draft_ids[seq[s + 1]] = t2[0];
      prev_fb = nxt_fb;
    }
  } else {
    draft_ids[2] = top2_0[1];
    int32_t b2_in[2] = { draft_ids[1], draft_ids[2] };
    int32_t b2_out[2][2]; float b2_vals[2][3];
    CUdeviceptr fb1 = rtr->d_fb_slots + 1ull * (uint64_t)H_bb * 4ull;
    CUdeviceptr fb2 = rtr->d_fb_slots + 2ull * (uint64_t)H_bb * 4ull;
    if (g4r_draft_step_b2_top2(rtr, mtp, rt, b2_in, fb0, fb0, fb1, fb2, b2_out, b2_vals) != 0) return -1;
    draft_ids[3] = b2_out[0][0];
    draft_ids[6] = b2_out[0][1];
    draft_ids[4] = b2_out[1][0];
    int32_t t2[2]; float v2[3];
    CUdeviceptr fb3 = rtr->d_fb_slots + 3ull * (uint64_t)H_bb * 4ull;
    CUdeviceptr fb5 = rtr->d_fb_slots + 5ull * (uint64_t)H_bb * 4ull;
    if (g4r_draft_step_b1_top2(rtr, mtp, rt, draft_ids[3], fb1, fb3, t2, v2) != 0) return -1;
    draft_ids[5] = t2[0];
    if (g4r_draft_step_b1_top2(rtr, mtp, rt, draft_ids[5], fb3, fb5, t2, v2) != 0) return -1;
    draft_ids[7] = t2[0];
  }
  double draft_ms = g4_now_ms() - t_d0;

  double t_v0 = g4_now_ms();
  int32_t verify_ids[G4_RT_MAX_NODES] = {0};
  if (g4_retree_verify_batch(rtr, mtp, rt, &desc, draft_ids, verify_ids, NULL) != 0) return -1;
  double verify_ms = g4_now_ms() - t_v0;

  G4ReTreeAcceptResult acc;
  if (g4_retree_accept_cpu(&desc, draft_ids, verify_ids, &acc) != 0) return -1;
  for (int i = 0; i < acc.n_emitted; i++) out_tokens[i] = acc.emitted_tokens[i];

  if (cuEventRecord(rtr->ev_c0, st) != CUDA_SUCCESS) return -1;
  if (acc.needs_compaction && rtr->n_kv_bufs > 0) {
    int plen = acc.n_emitted;
    uint64_t ppath = acc.packed_path;
    void* cargs[] = { &rtr->d_kv_buf_ptrs, &rtr->d_kv_row_u4s, &rtr->d_kv_cap_masks,
                      &pos0, &ppath, &plen };
    if (g4_launch(rtr->rc.fn_compact_kv_path, st, (unsigned)rtr->n_kv_bufs, 1, 1, 256, 1, 1, cargs) != 0) return -1;
    rtr->compactions++;
  }
  int new_pos = pos0 + acc.n_emitted;
  if (g4_minsky_set_device_state(rt, new_pos, 0) != 0) return -1;
  {
    CUdeviceptr src_base = mtp->use_pre_norm_hidden ? rt->d_x : rt->d_x_norm;
    CUdeviceptr src_row  = src_base + (uint64_t)acc.winner_node * (uint64_t)H_bb * 4ull;
    if (cuMemcpyDtoDAsync(mtp->d_anchor_h, src_row, (size_t)H_bb * 4u, st) != CUDA_SUCCESS) return -1;
  }
  if (cuEventRecord(rtr->ev_c1, st) != CUDA_SUCCESS ||
      cuEventSynchronize(rtr->ev_c1) != CUDA_SUCCESS) return -1;
  float c_ms = 0.0f;
  cuEventElapsedTime(&c_ms, rtr->ev_c0, rtr->ev_c1);
  double compact_us = (double)c_ms * 1000.0;

  rtr->rounds_total++;
  rtr->rounds_topo[(int)kind]++;
  if (acc.salvaged_sibling) rtr->sibling_salvages++;
  rtr->sum_compact_us += compact_us;

  *io_anchor_tok = acc.emitted_tokens[acc.n_accepted_drafts];
  if (out_acc) *out_acc = acc;
  if (out_stats) {
    out_stats->draft_ms       = draft_ms;
    out_stats->verify_ms      = verify_ms;
    out_stats->rollback_us    = compact_us;
    out_stats->drafted        = desc.M - 1;
    out_stats->accepted       = acc.n_accepted_drafts;
    out_stats->emitted        = acc.n_emitted;
    out_stats->extra_kv_bytes = 0;
  }
  return 0;
}

// ---- DualGate Zero-KV 4L Borrower Read-Only Censor Probe (Keyed & Device-Staged!) ---
static inline int g4_dualgate_probe_readonly_ex(
    G4ReTreeRuntime* rtr, const G4MtpRuntime* mtp, const G4Runtime* rt,
    uint64_t continuation_id, int lane_id, int consume_anchor_first,
    int32_t anchor_tok, const int32_t* cue_ids, int n_cue,
    int n_answer, float tau_min_margin, G4DualGateProbeResult* out) {
  if (!rtr || !mtp || !rt || !out) return -1;
  memset(out, 0, sizeof *out);
  if (lane_id < 0 || lane_id >= G4_DG_MAX_LANES) return -1;
  if (n_answer <= 0 || n_answer > G4_DG_MAX_PROBE_TOKENS) return -1;
  if (n_cue < 0 || n_cue > G4_DG_MAX_CUE_TOKENS || !isfinite(tau_min_margin)) return -1;
  if (n_cue > 0 && !cue_ids) return -1;
  if (g4_retree_check_admission(mtp, rt, 1, anchor_tok, NULL, 0) != 0) return -1;

  int n_vocab = rt->meta.hp.n_vocab;
  for (int i = 0; i < n_cue; i++) {
    if (cue_ids[i] < 0 || cue_ids[i] >= n_vocab) return -1;
  }

  CUstream st = rt->gc.stream;
  int H_bb = G4_MTP_H_BACKBONE;
  rtr->h_stage_pos[0] = (rt->pos - 1) + mtp->pos_q_offset;
  rtr->h_stage_pos[1] = rt->pos - 1;
  if (cuMemcpyHtoDAsync(rtr->d_pos_pair, rtr->h_stage_pos, 8, st) != CUDA_SUCCESS) return -1;

  // Stage full prefix sequence into persistent host + device `d_cue_tok_ids` (0 stack DMA hazard!)
  int n_pref = 0;
  if (n_cue > 0) {
    if (consume_anchor_first) {
      rtr->h_stage_cue_ids[n_pref++] = anchor_tok;
    }
    for (int i = 0; i < n_cue; i++) {
      rtr->h_stage_cue_ids[n_pref++] = cue_ids[i];
    }
    if (cuMemcpyHtoDAsync(rtr->d_cue_tok_ids, rtr->h_stage_cue_ids,
                          (size_t)n_pref * 4u, st) != CUDA_SUCCESS) {
      return -1;
    }
  }

  double t0 = g4_now_ms();
  CUdeviceptr cur_fb      = mtp->d_anchor_h; // STRICTLY READ-ONLY!
  CUdeviceptr scratch_fb0 = rtr->d_fb_slots + 6ull * (uint64_t)H_bb * 4ull;
  CUdeviceptr scratch_fb1 = rtr->d_fb_slots + 7ull * (uint64_t)H_bb * 4ull;

  int32_t next_tok = anchor_tok;
  int32_t t2[2] = {0, 0};
  float   v2[3] = {0.0f, 0.0f, 0.0f};
  for (int i = 0; i < n_pref; i++) {
    CUdeviceptr dst_fb = (i & 1) ? scratch_fb1 : scratch_fb0;
    CUdeviceptr d_tok  = rtr->d_cue_tok_ids + (uint64_t)i * 4ull;
    int need_logits    = (i == n_pref - 1);
    if (g4r_draft_step_b1_top2_ex(rtr, mtp, rt, 0, d_tok, cur_fb, dst_fb,
                                  need_logits ? t2 : NULL, need_logits ? v2 : NULL) != 0) {
      return -1;
    }
    cur_fb = dst_fb;
    if (need_logits) next_tok = t2[0];
  }

  int32_t probed[G4_DG_MAX_PROBE_TOKENS];
  float   margins[G4_DG_MAX_PROBE_TOKENS];
  int start_idx = 0;
  if (n_pref > 0) {
    probed[0]  = next_tok;
    margins[0] = v2[2];
    start_idx  = 1;
  }
  for (int i = start_idx; i < n_answer; i++) {
    CUdeviceptr dst_fb = ((n_pref + i) & 1) ? scratch_fb1 : scratch_fb0;
    int32_t in_tok = (i == 0) ? anchor_tok : probed[i - 1];
    if (g4r_draft_step_b1_top2(rtr, mtp, rt, in_tok, cur_fb, dst_fb, t2, v2) != 0) return -1;
    probed[i]  = t2[0];
    margins[i] = v2[2];
    cur_fb = dst_fb;
  }
  double probe_ms = g4_now_ms() - t0;

  int fold_mode = g4_retree_layer_is_folded(rt, &rt->layers[mtp->full_target_layer]);
  uint64_t cue_h = g4_dualgate_compute_cue_hash(cue_ids, n_cue, consume_anchor_first,
                                                rt->exact_mode, fold_mode);
  G4DualGateState* lst = &rtr->dg_lanes[lane_id];
  if (g4_dualgate_eval_convergence_keyed(
          lst, continuation_id, lane_id, rt->pos, cue_h,
          probed, n_answer, margins, tau_min_margin, out) != 0) {
    return -1;
  }
  if (lane_id == 0) rtr->dg_state = *lst;
  out->probe_ms = probe_ms;
  // Constant read-only API contract report (0 target KV writes); independent 30-layer
  // target-state preservation MUST be verified externally by full-state hashing.
  out->target_kv_bytes_written = 0ull;
  return 0;
}

static inline int g4_dualgate_probe_readonly(
    G4ReTreeRuntime* rtr, const G4MtpRuntime* mtp, const G4Runtime* rt,
    int32_t anchor_tok, const int32_t* cue_ids, int n_cue,
    int n_answer, float tau_min_margin, G4DualGateProbeResult* out) {
  return g4_dualgate_probe_readonly_ex(
      rtr, mtp, rt, 1ull, 0, 1 /* append cue after pending anchor_tok */,
      anchor_tok, cue_ids, n_cue, n_answer, tau_min_margin, out);
}

#endif // !LLB_G4_RETREE_CPU_ONLY
#endif // LLB_GEMMA4_RETREE_H
