// host/llb_gemma4_suffix_batch.h — Zero-Alloc Ring-Slack Shared-Prefix Suffix-Batch Engine
// (`G4SuffixBatch`), Per-Lane Orthogonal AIM-516 Router Agency Bank (`G4AgencyBank`),
// and Zero-Extra-Weight Telemetry Monitor (`LlbMonitor`) for Gemma-4 26B-A4B.
//
// Key properties:
//   - 0 B added KV allocation: packs B <= 8 sibling suffixes of depth D (B*D <= C - W = 1024)
//     into the flat SWA ring's already-allocated C - W slack slots and Global linear headroom.
//   - Zero sibling leakage: addr_i(j) = (j < root_pos) ? j : (j + i*D) [mod C on SWA, linear on Global].
//   - Reuses llb_gemma4_mtp.cuh small-M dense QKV, shared MLP, grouped-MoE, and all-row LM head
//     WITHOUT loading or allocating the 4-layer drafter (total non-KV scratch <= 9 MiB!).
//   - 60 KiB G4AgencyBank ([8, 30, 128] BF16) with AIM-516 level-banded Sylvester-Hadamard H_128
//     orthogonal agencies + compile-on-pop repulsive bias helper, ZERO graph resets on policy update!
#ifndef LLB_GEMMA4_SUFFIX_BATCH_H
#define LLB_GEMMA4_SUFFIX_BATCH_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifndef LLB_G4_SUFFIX_CPU_ONLY
#include "llb_gemma4_mtp.h"
#elif !defined(G4_MAX_LAYERS)
#define G4_MAX_LAYERS 64
#endif

#define G4_SUFFIX_MAX_LANES     8
#define G4_AGENCY_DEFAULT_POLS  8
#define G4_AGENCY_MAX_POLICIES  16

// ---- LlbMonitor (Device/Host Cognitive Telemetry, Zero Extra Weight Reads) ---
enum {
  LLB_MON_FLAG_LOW_MARGIN    = (1u << 0),
  LLB_MON_FLAG_LOW_ROUTE_GAP = (1u << 1),
  LLB_MON_FLAG_REPEATED_SPAN = (1u << 2)
};

typedef struct {
  float    entropy_ema;
  float    margin_ema;
  float    router_gap_ema;
  float    hidden_change_ema;

  uint64_t recent_hash[4];
  uint64_t workspace_epoch;

  uint32_t repeated_spans;
  uint32_t unchanged_steps;
  uint32_t flags;
  uint32_t last_progress;
} LlbMonitor;

enum {
  G4S_META_ROOT   = 0,
  G4S_META_DEPTH  = 1,
  G4S_META_STEP   = 2,
  G4S_META_LANES  = 3,
  G4S_META_ACTIVE = 4
};

// ---- Core Suffix-Batch Descriptor & Host Address Helper ---------------------
typedef struct {
  int32_t root_pos;
  int32_t depth;
  int32_t lanes;
  int32_t step;
  int32_t active;
} G4SuffixBatch;

typedef struct {
  uint64_t   batch_gen, rng_state;
  int32_t    lane, accepted, next_token, hidden_dim;
  LlbMonitor monitor;
  float     *h_x, *h_x_norm; // caller-owned [hidden_dim] pre/post-norm hidden anchors
} G4LaneTerminal;

static inline int g4_suffix_validate_terminal_cpu(
    uint64_t batch_gen, int lanes, int step, int hidden_dim,
    int lane, int accepted, const G4LaneTerminal* term) {
  if (lane < 0 || lane >= lanes || accepted < 0 || accepted > step) return -1;
  if (!term) return (accepted == step) ? 0 : -1;
  return (term->batch_gen == batch_gen && term->lane == lane && term->accepted == accepted &&
          term->hidden_dim == hidden_dim && term->h_x && term->h_x_norm) ? 0 : -1;
}

static inline int g4_suffix_first_destructive_step_cpu(int accepted, int swa_win) {
  return (accepted >= swa_win) ? accepted : swa_win;
}

static inline int g4_suffix_validate_promotion_cpu(
    uint64_t batch_gen, int lanes, int step, int hidden_dim,
    int unbounded_swa_max_lanes, int promotion_poisoned, int parent_anchor_valid,
    const int32_t* written, int lane, int accepted, const G4LaneTerminal* term) {
  if (promotion_poisoned != 0) return -1;
  if (g4_suffix_validate_terminal_cpu(batch_gen, lanes, step, hidden_dim, lane, accepted, term) != 0) return -1;
  if (accepted == 0 && !parent_anchor_valid) return -1;
  if (unbounded_swa_max_lanes > 0) {
    if (!written || lane < 0 || lane >= G4_SUFFIX_MAX_LANES) return -1;
    if (accepted != written[lane]) return -1;
  }
  return 0;
}

static inline uint64_t g4_suffix_expected_copied_bytes_cpu(
    int unbounded_swa, int swa_win, int n_swa_layers, int swa_row_bytes,
    uint64_t glob_active_row_bytes, int winner_lane, int accepted) {
  if (accepted <= 0 || winner_lane < 0) return UINT64_C(0);
  uint64_t swa_per_tok = (n_swa_layers > 0 && swa_row_bytes > 0)
      ? ((uint64_t)n_swa_layers * 2ull * (uint64_t)swa_row_bytes) : UINT64_C(0);
  if (unbounded_swa) {
    int n_copy = (swa_win > 0 && accepted > swa_win) ? swa_win : accepted;
    uint64_t swa_b = (uint64_t)n_copy * swa_per_tok;
    uint64_t glb_b = (winner_lane > 0) ? ((uint64_t)accepted * glob_active_row_bytes) : UINT64_C(0);
    return swa_b + glb_b;
  }
  return (winner_lane > 0) ? ((uint64_t)accepted * (swa_per_tok + glob_active_row_bytes)) : UINT64_C(0);
}

static inline int g4_suffix_slot(int logical, int lane, int root_pos, int depth, int kv_cap_mask) {
  int physical = (logical < root_pos) ? logical : (logical + lane * depth);
  return (kv_cap_mask > 0) ? (physical & kv_cap_mask) : physical;
}

static inline uint64_t g4_agency_splitmix64(uint64_t* state) {
  uint64_t z = (*state += 0x9e3779b97f4a7c15ull);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
  return z ^ (z >> 31);
}

static inline float g4_agency_band_weight(int layer, int l_min, int l_max, float mu, float sigma) {
  if (layer < l_min || layer > l_max || sigma <= 0.0f) return 0.0f;
  float dl = (float)layer - mu;
  return expf(-0.5f * (dl * dl) / (sigma * sigma));
}

static inline uint16_t g4_suffix_f2bf16(float f) {
  uint32_t u = 0;
  memcpy(&u, &f, 4);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
  uint32_t r = u + 0x7FFFu + ((u >> 16) & 1u);
  return (uint16_t)(r >> 16);
}

static inline float g4_suffix_bf162f(uint16_t b) {
  uint32_t u = (uint32_t)b << 16;
  float f = 0.0f;
  memcpy(&f, &u, 4);
  return f;
}

static inline int32_t g4_suffix_bf16_to_ord(uint16_t b) {
  uint16_t mag = (uint16_t)(b & 0x7FFFu);
  if (mag == 0u) return 0;
  return (b & 0x8000u) ? -(int32_t)mag : (int32_t)mag;
}

static inline uint16_t g4_suffix_ord_to_bf16(int32_t ord) {
  if (ord == 0) return 0u;
  return (ord > 0) ? (uint16_t)ord : (uint16_t)(0x8000u | (uint32_t)(-ord));
}

static inline uint16_t g4_suffix_f2bf16_cap(float f, uint16_t bmax) {
  if (!isfinite(f)) return 0u;
  uint16_t b = g4_suffix_f2bf16(f);
  uint16_t mag = (uint16_t)(b & 0x7FFFu);
  if (mag == 0u) return 0u;
  if (mag > bmax) b = (uint16_t)((b & 0x8000u) | bmax);
  return b;
}

// Exact Shewchuk floating-point expansion sum over stored BF16 entries:
// Zero catastrophic cancellation across arbitrary exponent spreads (1e+16 .. 1e-38)!
// Returns 0.0 IF AND ONLY IF the exact mathematical sum of all BF16 dyadic values is 0.
static inline double g4_suffix_exact_bf16_sum(const uint16_t* dst, int E) {
  double stack_exp[256];
  double* exp_buf = (E <= 256) ? stack_exp : (double*)malloc((size_t)E * sizeof(double));
  if (!exp_buf) return NAN;
  int n = 0;
  for (int e = 0; e < E; e++) {
    double q = (double)g4_suffix_bf162f(dst[e]);
    if (q == 0.0) continue;
    int out = 0;
    for (int i = 0; i < n; i++) {
      double a = exp_buf[i];
      double s = q + a;
      double bv = s - q;
      double err = (q - (s - bv)) + (a - bv);
      if (err != 0.0) exp_buf[out++] = err;
      q = s;
    }
    if (q != 0.0) exp_buf[out++] = q;
    n = out;
  }
  double total = 0.0;
  if (n > 0) {
    for (int i = 0; i < n; i++) total += exp_buf[i];
    if (total == 0.0) total = exp_buf[n - 1];
  }
  if (exp_buf != stack_exp) free(exp_buf);
  return total;
}

// Pure-CPU exact Euclidean projection onto {v : |v_e| <= floor_bf16(max_abs), sum(v_e) == 0}
// followed by Shewchuk-exact discrete BF16 sum-balancing so EVERY stored BF16 entry strictly
// satisfies |bf16(dst[e])| <= max_abs AND exact mathematical sum(bf16(dst)) == 0.0!
static inline int g4_agency_project_repulsive_layer_bf16_cpu(
    const float* r_fail, const float* r_base, int E, float scale, float max_abs, uint16_t* dst) {
  if (!r_fail || !r_base || !dst || E <= 0 || !isfinite(scale) || !isfinite(max_abs) || max_abs <= 0.0f) {
    return -1;
  }
  memset(dst, 0, (size_t)E * sizeof(uint16_t));
  if (scale == 0.0f) return 0;

  // Largest BF16 value strictly <= max_abs (never exceeds requested max_abs after rounding!).
  uint16_t bmax = g4_suffix_f2bf16(max_abs);
  if (g4_suffix_bf162f(bmax) > max_abs && (bmax & 0x7FFFu) > 0u) bmax--;
  double cap = (double)g4_suffix_bf162f(bmax);
  if (cap <= 0.0) return 0;

  double* raw  = (double*)malloc((size_t)E * sizeof(double));
  double* proj = (double*)malloc((size_t)E * sizeof(double));
  if (!raw || !proj) { free(raw); free(proj); return -1; }

  double mean0 = 0.0;
  for (int e = 0; e < E; e++) {
    double d = (isfinite(r_fail[e]) && isfinite(r_base[e])) ? ((double)r_fail[e] - (double)r_base[e]) : 0.0;
    raw[e] = d;
    mean0 += d;
  }
  mean0 /= (double)E;

  double lo = 1e300, hi = -1e300, s_zero = 0.0;
  for (int e = 0; e < E; e++) {
    raw[e] = (double)scale * (raw[e] - mean0);
    if (raw[e] < lo) lo = raw[e];
    if (raw[e] > hi) hi = raw[e];
    double v0 = raw[e];
    if (v0 >  cap) v0 =  cap;
    if (v0 < -cap) v0 = -cap;
    s_zero += v0;
  }

  // Exact FP64 bisection on f(lam) = sum_e clamp(raw[e] - lam, -cap, +cap) == 0.
  double lam = 0.0;
  if (s_zero != 0.0) {
    double lam_lo = lo - cap, lam_hi = hi + cap;
    for (int it = 0; it < 64; it++) {
      double mid = 0.5 * (lam_lo + lam_hi);
      double s = 0.0;
      for (int e = 0; e < E; e++) {
        double v = raw[e] - mid;
        if (v >  cap) v =  cap;
        if (v < -cap) v = -cap;
        s += v;
      }
      if (s == 0.0) { lam_lo = lam_hi = mid; break; }
      if (s > 0.0) lam_lo = mid; else lam_hi = mid;
    }
    lam = 0.5 * (lam_lo + lam_hi);
  }
  for (int e = 0; e < E; e++) {
    double v = raw[e] - lam;
    if (v >  cap) v =  cap;
    if (v < -cap) v = -cap;
    proj[e] = v;
    dst[e] = g4_suffix_f2bf16_cap((float)v, bmax);
  }

  // Post-BF16 Shewchuk-exact discrete sum-balancing strictly inside [-bmax, +bmax]:
  // Eliminates even 1e-17 symmetric-tie residuals hidden by naive sequential double addition!
  int32_t max_ord = (int32_t)(bmax & 0x7FFFu);
  for (int iter = 0; iter < 512; iter++) {
    double s = g4_suffix_exact_bf16_sum(dst, E);
    double abs_s = fabs(s);
    if (abs_s == 0.0) break;

    int best_e = -1;
    uint16_t best_b = 0u;
    double best_rem = abs_s;
    double best_dist = 1e300;
    int dir = (s > 0.0) ? -1 : 1;

    for (int e = 0; e < E; e++) {
      uint16_t orig_b = dst[e];
      double cur_v = (double)g4_suffix_bf162f(orig_b);
      int32_t ord = g4_suffix_bf16_to_ord(orig_b);
      uint16_t cands[2];
      int n_cand = 0;
      int32_t nord = ord + dir;
      if (nord >= -max_ord && nord <= max_ord) cands[n_cand++] = g4_suffix_ord_to_bf16(nord);
      if (abs_s <= 0.04 * cap) {
        uint16_t ab = g4_suffix_f2bf16_cap((float)(cur_v - s), bmax);
        if (ab != orig_b && (n_cand == 0 || ab != cands[0])) {
          double dist_a = fabs((double)g4_suffix_bf162f(ab) - proj[e]);
          if (dist_a <= 0.05 * cap) cands[n_cand++] = ab;
        }
      }
      for (int ci = 0; ci < n_cand; ci++) {
        uint16_t cb = cands[ci];
        double cv = (double)g4_suffix_bf162f(cb);
        double rem = fabs(s + (cv - cur_v));
        if (rem < best_rem || rem == 0.0) {
          dst[e] = cb;
          double exact_rem = fabs(g4_suffix_exact_bf16_sum(dst, E));
          dst[e] = orig_b;
          double dist = fabs(cv - proj[e]);
          if (exact_rem < best_rem || (exact_rem == best_rem && exact_rem < abs_s && dist < best_dist)) {
            best_rem = exact_rem; best_dist = dist; best_e = e; best_b = cb;
          }
        }
      }
    }
    if (best_e < 0 || best_rem >= abs_s) break;
    dst[best_e] = best_b;
  }

  free(raw);
  free(proj);
  return 0;
}

// ---- Per-Step Telemetry Snapshot --------------------------------------------
typedef struct {
  int32_t  lanes;
  int32_t  n_layer;
  float    top1_logit[G4_SUFFIX_MAX_LANES];
  float    top2_logit[G4_SUFFIX_MAX_LANES];
  float    logit_margin[G4_SUFFIX_MAX_LANES]; // m_t = z_(1) - z_(2)
  float    router_gap[G4_SUFFIX_MAX_LANES][G4_MAX_LAYERS]; // g_l = r_(8) - r_(9)
  float    mean_router_gap[G4_SUFFIX_MAX_LANES];
  float    midband_router_gap[G4_SUFFIX_MAX_LANES];        // l in [6..24]
  int32_t  unique_experts[G4_MAX_LAYERS];                  // U_B per layer
  double   mean_unique_experts;
  uint64_t active_expert_bytes;
  uint64_t total_expert_bytes;
  double   byte_weighted_occupancy;
  double   byte_weighted_u_b;
} G4SuffixStepTelemetry;

#ifndef LLB_G4_SUFFIX_CPU_ONLY
// ---- Per-Lane Agency Router Bias Bank (60 KiB for 8 agencies, 0 Graph Reset) -
typedef struct {
  CUdeviceptr d_bias_bank;    // BF16 [policy_cap, n_layer, n_expert]
  CUdeviceptr d_lane_policy;  // i32  [G4_SUFFIX_MAX_LANES], -1 = unbiased
  uint32_t    policy_cap;
  uint32_t    n_layer;
  uint32_t    n_expert;
  uint32_t    layer_stride;   // n_expert (elements per layer)
  uint64_t    bank_bytes;     // exact VRAM bytes of d_bias_bank
  int32_t     h_lane_policy[G4_SUFFIX_MAX_LANES];
} G4AgencyBank;

// ---- Suffix-Batch CUDA Functions (loaded from shared llb_gemma4_mtp.cuh) ----
typedef struct {
  CUfunction fn_inc_step;
  CUfunction fn_qkv_norm_rope_kv_suffix;
  CUfunction fn_qkv_norm_rope_kv_suffix_unb;
  CUfunction fn_qkv_norm_rope_kv_folded_suffix;
  CUfunction fn_flash_decode_256_suffix_le4;
  CUfunction fn_flash_decode_256_suffix_gt4;
  CUfunction fn_flash_decode_256_suffix_le4_unb;
  CUfunction fn_flash_decode_256_suffix_gt4_unb;
  CUfunction fn_flash_decode_512_folded_suffix;
  CUfunction fn_flash_decode_512_suffix;
  CUfunction fn_flash_reduce_q8_batch;
  CUfunction fn_router_topk8_agency_w32;
  CUfunction fn_moe_build_tiles64_mon;
  CUfunction fn_count_unique_experts;
  CUfunction fn_lm_q8s_top2_smallm;
  CUfunction fn_lm_q6ks_top2_smallm;
  CUfunction fn_lm_f32_top2_smallm;
  CUfunction fn_top2_part_f32;
  CUfunction fn_argmax_top2_merge_batch;
  CUfunction fn_promote_swa_kv;
  CUfunction fn_promote_swa_kv_unb;
  CUfunction fn_promote_glob_kv;
} G4SuffixCuda;

// ---- Standalone Target-Only Suffix-Batch Runtime (NO 4L Drafter!) -----------
typedef struct {
  G4MtpCuda      mc;          // target small-M kernels from llb_gemma4_mtp.cuh
  G4SuffixCuda   sc;          // suffix-batch / agency / monitor / promotion kernels
  G4SuffixBatch  batch;
  G4AgencyBank   agency;
  LlbMonitor     mon[G4_SUFFIX_MAX_LANES];
  int            graph_disabled, monitor_enabled, skip_auto_monitor_update, parent_anchor_valid;
  uint64_t       batch_gen, host_anchor_bytes;
  float         *h_parent_x, *h_parent_x_norm;

  // Exact scratch & optional unbounded-SWA KV accounting
  uint64_t       added_kv_bytes;
  uint64_t       scratch_vram_bytes;
  uint64_t       agency_vram_bytes;

  // Engine V2.1: Optional O(B_max * W) Per-Lane Circular SWA Slabs + META_ACTIVE Retirement
  int            unbounded_swa_max_lanes; // 0 = V2.0 flat slack; 1..8 = O(B_max * W) private SWA
  int            unbounded_swa_win;       // W = 1024
  int            unbounded_swa_mask;      // W - 1 = 1023
  int            promotion_poisoned;      // 1 if mid-promotion CUDA failure occurred before sync
  uint32_t       live_mask;               // host mirror of step_meta[G4S_META_ACTIVE]
  int32_t        written[G4_SUFFIX_MAX_LANES]; // active KV rows written per lane in current batch
  uint64_t       unb_layer_stride_bytes;  // B_max * W * swa_row_bytes (constant across B <= B_max)
  CUdeviceptr    d_unb_swa_k;             // zeroed FP16 [25, B_max, W, 8, 256]
  CUdeviceptr    d_unb_swa_v;             // zeroed FP16 [25, B_max, W, 8, 256]

  // Per-layer packed expert byte table (from G4LayerDev)
  uint64_t       layer_expert_bytes[G4_MAX_LAYERS]; // stride0(gate_up) + stride0(down) for 1 expert
  uint64_t       total_expert_bytes;                // sum_l 128 * layer_expert_bytes[l]
  uint64_t       shared_trunk_bytes;
  uint64_t       lm_head_bytes;

  // Compact device scratch buffers (<= 9 MiB total!)
  CUdeviceptr    d_step_meta;       // i32[8]: { root_pos, depth, step, lanes, live_mask, pad... }
  CUdeviceptr    d_lane_ids;        // i32[8]
  CUdeviceptr    d_part_o;          // f32[8 * 16 * G4_SPLIT_K_FUL * 512] = 8.0 MiB
  CUdeviceptr    d_part_ml;         // f32[8 * 16 * G4_SPLIT_K_FUL * 2]   = 32 KiB
  CUdeviceptr    d_lm_part_v1;      // f32[8 * G4_MTP_LM_PARTS]           = 32 KiB
  CUdeviceptr    d_lm_part_i1;      // i32[8 * G4_MTP_LM_PARTS]           = 32 KiB
  CUdeviceptr    d_lm_part_v2;      // f32[8 * G4_MTP_LM_PARTS]           = 32 KiB
  CUdeviceptr    d_out_ids;         // i32[8]
  CUdeviceptr    d_out_top1;        // f32[8]
  CUdeviceptr    d_out_top2;        // f32[8]
  CUdeviceptr    d_out_margin;      // f32[8]
  CUdeviceptr    d_router_gap;      // f32[8 * G4_MAX_LAYERS]
  CUdeviceptr    d_unique_experts;  // i32[G4_MAX_LAYERS]
  CUdeviceptr    d_glob_kv_k_ptrs;  // u64[G4_MAX_LAYERS]
  CUdeviceptr    d_glob_kv_v_ptrs;  // u64[G4_MAX_LAYERS]

  // Optional router-logit capture buffer (host-owned, non-owning; NULL unless requested)
  float*         capture_rlog_dst;  // [B * n_layer * n_expert]
  int            capture_rlog_lanes;

  // Per-B CUDA Graphs (0 graph resets on agency bias/policy/live_mask update!)
  CUgraph        step_graph[G4_SUFFIX_MAX_LANES + 1];
  CUgraphExec    step_exec[G4_SUFFIX_MAX_LANES + 1];
  int            step_graph_ready[G4_SUFFIX_MAX_LANES + 1];
  int            graph_fold_key;
  int            graph_exact_key;
  int            graph_mon_key;
  int            graph_unb_key;
  uint64_t       graph_capture_count;
  uint64_t       graph_reset_count;
  uint64_t       graph_launch_count;
} G4SuffixRuntime;

// ---- Graph Cleanup & Module Loading -----------------------------------------
static inline void g4_suffix_free_graphs_counted(G4SuffixRuntime* sb, int count_reset) {
  if (!sb) return;
  int had_any = 0;
  for (int b = 0; b <= G4_SUFFIX_MAX_LANES; b++) {
    if (sb->step_graph_ready[b] || sb->step_exec[b] || sb->step_graph[b]) had_any = 1;
    if (sb->step_exec[b])  { cuGraphExecDestroy(sb->step_exec[b]);  sb->step_exec[b]  = NULL; }
    if (sb->step_graph[b]) { cuGraphDestroy(sb->step_graph[b]);     sb->step_graph[b] = NULL; }
    sb->step_graph_ready[b] = 0;
  }
  if (count_reset && had_any) sb->graph_reset_count++;
}

static inline void g4_suffix_free_graphs(G4SuffixRuntime* sb) {
  g4_suffix_free_graphs_counted(sb, 0);
}

static inline int g4_suffix_load_syms(G4SuffixCuda* sc, CUmodule mod, char* err, size_t err_cap) {
  struct { CUfunction* fn; const char* name; } syms[] = {
    { &sc->fn_inc_step,                        "g4s_inc_step" },
    { &sc->fn_qkv_norm_rope_kv_suffix,         "g4s_qkv_norm_rope_kv_suffix" },
    { &sc->fn_qkv_norm_rope_kv_suffix_unb,     "g4s_qkv_norm_rope_kv_suffix_unb" },
    { &sc->fn_qkv_norm_rope_kv_folded_suffix,  "g4s_qkv_norm_rope_kv_folded_suffix" },
    { &sc->fn_flash_decode_256_suffix_le4,     "g4s_flash_decode_256_suffix_le4" },
    { &sc->fn_flash_decode_256_suffix_gt4,     "g4s_flash_decode_256_suffix_gt4" },
    { &sc->fn_flash_decode_256_suffix_le4_unb, "g4s_flash_decode_256_suffix_le4_unb" },
    { &sc->fn_flash_decode_256_suffix_gt4_unb, "g4s_flash_decode_256_suffix_gt4_unb" },
    { &sc->fn_flash_decode_512_folded_suffix,  "g4s_flash_decode_512_folded_suffix" },
    { &sc->fn_flash_decode_512_suffix,         "g4s_flash_decode_512_suffix" },
    { &sc->fn_flash_reduce_q8_batch,           "g4s_flash_reduce_q8_batch" },
    { &sc->fn_router_topk8_agency_w32,         "g4s_router_topk8_agency_w32" },
    { &sc->fn_moe_build_tiles64_mon,           "g4s_moe_build_tiles64_mon" },
    { &sc->fn_count_unique_experts,            "g4s_count_unique_experts" },
    { &sc->fn_lm_q8s_top2_smallm,              "g4s_lm_q8s_top2_smallm" },
    { &sc->fn_lm_q6ks_top2_smallm,             "g4s_lm_q6ks_top2_smallm" },
    { &sc->fn_lm_f32_top2_smallm,              "g4s_lm_f32_top2_smallm" },
    { &sc->fn_top2_part_f32,                   "g4s_top2_part_f32" },
    { &sc->fn_argmax_top2_merge_batch,         "g4s_argmax_top2_merge_batch" },
    { &sc->fn_promote_swa_kv,                  "g4s_promote_swa_kv" },
    { &sc->fn_promote_swa_kv_unb,              "g4s_promote_swa_kv_unb" },
    { &sc->fn_promote_glob_kv,                 "g4s_promote_glob_kv" },
  };
  for (size_t i = 0; i < sizeof(syms) / sizeof(syms[0]); i++) {
    if (cuModuleGetFunction(syms[i].fn, mod, syms[i].name) != CUDA_SUCCESS) {
      if (err && err_cap) snprintf(err, err_cap, "missing suffix-batch kernel: %s", syms[i].name);
      return -1;
    }
  }
  return 0;
}

static inline void g4_suffix_free(G4SuffixRuntime* sb, const G4Runtime* rt) {
  if (!sb) return;
  if (rt && rt->gc.stream) (void)cuStreamSynchronize(rt->gc.stream);
  g4_suffix_free_graphs(sb);

  g4_dfree(&sb->agency.d_bias_bank);
  g4_dfree(&sb->agency.d_lane_policy);
  g4_dfree(&sb->d_step_meta);
  g4_dfree(&sb->d_lane_ids);
  g4_dfree(&sb->d_part_o);
  g4_dfree(&sb->d_part_ml);
  g4_dfree(&sb->d_lm_part_v1);
  g4_dfree(&sb->d_lm_part_i1);
  g4_dfree(&sb->d_lm_part_v2);
  g4_dfree(&sb->d_out_ids);
  g4_dfree(&sb->d_out_top1);
  g4_dfree(&sb->d_out_top2);
  g4_dfree(&sb->d_out_margin);
  g4_dfree(&sb->d_router_gap);
  g4_dfree(&sb->d_unique_experts);
  g4_dfree(&sb->d_glob_kv_k_ptrs);
  g4_dfree(&sb->d_glob_kv_v_ptrs);
  g4_dfree(&sb->d_unb_swa_k);
  g4_dfree(&sb->d_unb_swa_v);
  free(sb->h_parent_x);
  free(sb->h_parent_x_norm);

  if (sb->mc.mod) { cuModuleUnload(sb->mc.mod); sb->mc.mod = NULL; }
  memset(sb, 0, sizeof *sb);
}

static inline int g4_suffix_sync_exact_mode(G4SuffixRuntime* sb, const G4Runtime* rt,
                                            char* err, size_t err_cap) {
  if (!sb || !rt) return -1;
  int want_fm = rt->exact_mode ? 0 : 1;
  if (sb->mc.fast_math != want_fm || sb->mc.mod == NULL) {
    if (rt->gc.stream && cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) return -1;
    g4_suffix_free_graphs_counted(sb, sb->mc.mod != NULL);
    char lerr[256] = {0};
    char* ebuf = (err && err_cap) ? err : lerr;
    size_t ecap = (err && err_cap) ? err_cap : sizeof lerr;
    if (g4m_cuda_load_module(&sb->mc, &rt->gc, want_fm, ebuf, ecap) != 0) return -1;
    if (g4_suffix_load_syms(&sb->sc, sb->mc.mod, ebuf, ecap) != 0) return -1;
  }
  return 0;
}

// ---- Target-Only Initialization (0 B Drafter Weights, 0 B Added KV!) --------
static inline int g4_suffix_init(G4SuffixRuntime* sb, const G4Runtime* rt,
                                 uint32_t policy_cap, int graph_disabled,
                                 char* err, size_t err_cap) {
  if (!sb || !rt) return -1;
  memset(sb, 0, sizeof *sb);
  const G4HParams* hp = &rt->meta.hp;
  if (rt->paged.enabled) {
    if (err && err_cap) snprintf(err, err_cap, "suffix batch requires flat KV (paged enabled)");
    return -1;
  }
  if (hp->n_layer <= 0 || hp->n_layer > G4_MAX_LAYERS || hp->n_expert <= 0 || hp->n_expert > 128) {
    if (err && err_cap) snprintf(err, err_cap, "unsupported Gemma-4 geometry (L=%d E=%d)", hp->n_layer, hp->n_expert);
    return -1;
  }
  if (policy_cap == 0u) policy_cap = G4_AGENCY_DEFAULT_POLS;
  if (policy_cap > G4_AGENCY_MAX_POLICIES) policy_cap = G4_AGENCY_MAX_POLICIES;

  sb->graph_disabled = graph_disabled ? 1 : 0;
  sb->monitor_enabled = 1;
  sb->added_kv_bytes = 0ull;

  if (g4_suffix_sync_exact_mode(sb, rt, err, err_cap) != 0) {
    g4_suffix_free(sb, rt);
    return -1;
  }

  // Record exact packed weight geometry for roofline & byte-weighted expert occupancy
  sb->lm_head_bytes = rt->tok_embd.bytes;
  sb->shared_trunk_bytes = rt->output_norm.bytes;
  sb->total_expert_bytes = 0ull;
  for (int il = 0; il < hp->n_layer; il++) {
    const G4LayerDev* L = &rt->layers[il];
    uint64_t one_exp = L->ffn_gate_up_exps.stride0 + L->ffn_down_exps.stride0;
    sb->layer_expert_bytes[il] = one_exp;
    sb->total_expert_bytes += (uint64_t)hp->n_expert * one_exp;
    sb->shared_trunk_bytes +=
        L->attn_norm.bytes + L->wq.bytes + L->wk.bytes + L->wv.bytes + L->wo.bytes +
        L->attn_q_norm.bytes + L->attn_k_norm.bytes + L->post_attn_norm.bytes +
        L->ffn_norm.bytes + L->ffn_gate.bytes + L->ffn_up.bytes + L->ffn_down.bytes +
        L->post_ffw_norm_1.bytes + L->pre_ffw_norm_2.bytes + L->ffn_gate_inp.bytes +
        L->ffn_gate_inp_scale.bytes + L->ffn_down_exps_scale.bytes +
        L->post_ffw_norm_2.bytes + L->post_ffw_norm.bytes + L->layer_out_scale.bytes;
  }

  // Allocate compact non-KV scratch buffers (<= 9 MiB) + G4AgencyBank (60 KiB for 8 policies)
  int ok = 1;
  size_t sc_tot = 0;
  #define G4S_ALLOC(FIELD, BYTES) do { \
    size_t _b = (BYTES); \
    ok &= (g4_dalloc(&(FIELD), _b) == 0); \
    sc_tot += _b; \
  } while (0)

  size_t part_o_bytes  = (size_t)G4_SUFFIX_MAX_LANES * (size_t)hp->n_head * (size_t)G4_SPLIT_K_FUL * (size_t)hp->head_dim_full * sizeof(float);
  size_t part_ml_bytes = (size_t)G4_SUFFIX_MAX_LANES * (size_t)hp->n_head * (size_t)G4_SPLIT_K_FUL * 2u * sizeof(float);
  size_t lm_part_bytes = (size_t)G4_SUFFIX_MAX_LANES * (size_t)G4_MTP_LM_PARTS * sizeof(float);
  size_t gap_bytes     = (size_t)G4_SUFFIX_MAX_LANES * (size_t)hp->n_layer * sizeof(float);
  size_t glob_pt_bytes = (size_t)(rt->n_glob_layers > 0 ? rt->n_glob_layers : 1) * sizeof(uint64_t);

  G4S_ALLOC(sb->d_step_meta,      8u * sizeof(int32_t));
  G4S_ALLOC(sb->d_lane_ids,       (size_t)G4_SUFFIX_MAX_LANES * sizeof(int32_t));
  G4S_ALLOC(sb->d_part_o,         part_o_bytes);
  G4S_ALLOC(sb->d_part_ml,        part_ml_bytes);
  G4S_ALLOC(sb->d_lm_part_v1,     lm_part_bytes);
  G4S_ALLOC(sb->d_lm_part_i1,     lm_part_bytes);
  G4S_ALLOC(sb->d_lm_part_v2,     lm_part_bytes);
  G4S_ALLOC(sb->d_out_ids,        (size_t)G4_SUFFIX_MAX_LANES * sizeof(int32_t));
  G4S_ALLOC(sb->d_out_top1,       (size_t)G4_SUFFIX_MAX_LANES * sizeof(float));
  G4S_ALLOC(sb->d_out_top2,       (size_t)G4_SUFFIX_MAX_LANES * sizeof(float));
  G4S_ALLOC(sb->d_out_margin,     (size_t)G4_SUFFIX_MAX_LANES * sizeof(float));
  G4S_ALLOC(sb->d_router_gap,     gap_bytes);
  G4S_ALLOC(sb->d_unique_experts, (size_t)hp->n_layer * sizeof(int32_t));
  G4S_ALLOC(sb->d_glob_kv_k_ptrs, glob_pt_bytes);
  G4S_ALLOC(sb->d_glob_kv_v_ptrs, glob_pt_bytes);

  size_t bank_bytes = (size_t)policy_cap * (size_t)hp->n_layer * (size_t)hp->n_expert * sizeof(uint16_t);
  size_t lpol_bytes = (size_t)G4_SUFFIX_MAX_LANES * sizeof(int32_t);
  ok &= (g4_dalloc(&sb->agency.d_bias_bank, bank_bytes) == 0);
  ok &= (g4_dalloc(&sb->agency.d_lane_policy, lpol_bytes) == 0);
  #undef G4S_ALLOC

  if (!ok) {
    if (err && err_cap) snprintf(err, err_cap, "OOM allocating suffix-batch scratch");
    g4_suffix_free(sb, rt);
    return -1;
  }

  sb->agency.policy_cap   = policy_cap;
  sb->agency.n_layer      = (uint32_t)hp->n_layer;
  sb->agency.n_expert     = (uint32_t)hp->n_expert;
  sb->agency.layer_stride = (uint32_t)hp->n_expert;
  sb->agency.bank_bytes  = (uint64_t)bank_bytes;
  sb->agency_vram_bytes  = (uint64_t)(bank_bytes + lpol_bytes);
  sb->scratch_vram_bytes = (uint64_t)sc_tot + sb->agency_vram_bytes;
  size_t h_ab = (size_t)hp->n_embd * sizeof(float);
  sb->h_parent_x = (float*)malloc(h_ab);
  sb->h_parent_x_norm = (float*)malloc(h_ab);
  if (!sb->h_parent_x || !sb->h_parent_x_norm) {
    if (err && err_cap) snprintf(err, err_cap, "OOM allocating host parent anchors");
    g4_suffix_free(sb, rt); return -1;
  }
  sb->host_anchor_bytes = 2ull * (uint64_t)h_ab;

  // Initialize all lane policies to -1 (unbiased) and upload Global KV pointer tables
  for (int m = 0; m < G4_SUFFIX_MAX_LANES; m++) sb->agency.h_lane_policy[m] = -1;
  uint64_t h_gk[G4_MAX_LAYERS] = {0}, h_gv[G4_MAX_LAYERS] = {0};
  for (int gi = 0; gi < rt->n_glob_layers; gi++) {
    int il = rt->glob_layer_map[gi];
    h_gk[gi] = (uint64_t)rt->layers[il].kv_k;
    h_gv[gi] = (uint64_t)rt->layers[il].kv_v;
  }
  if (cuMemcpyHtoD(sb->agency.d_lane_policy, sb->agency.h_lane_policy, lpol_bytes) != CUDA_SUCCESS ||
      (rt->n_glob_layers > 0 &&
       (cuMemcpyHtoD(sb->d_glob_kv_k_ptrs, h_gk, glob_pt_bytes) != CUDA_SUCCESS ||
        cuMemcpyHtoD(sb->d_glob_kv_v_ptrs, h_gv, glob_pt_bytes) != CUDA_SUCCESS))) {
    if (err && err_cap) snprintf(err, err_cap, "failed initializing suffix-batch device tables");
    g4_suffix_free(sb, rt);
    return -1;
  }

  sb->graph_fold_key  = rt->fold_global_kv;
  sb->graph_exact_key = rt->exact_mode;
  sb->graph_mon_key   = sb->monitor_enabled;
  sb->graph_unb_key   = 0;
  return 0;
}

// Enable Engine V2.1 O(B_max * W) Per-Lane Circular SWA Slabs (`--unbounded-swa B_max`):
//   - Canonical SWA ring must remain at default C == 2048 (rejects conflicting --swa-cap != 2048).
//   - Zero-initializes both d_unb_swa_k and d_unb_swa_v via cuMemsetD8 so no slot holds residual NaN/Inf.
static inline int g4_suffix_enable_unbounded_swa(
    G4SuffixRuntime* sb, const G4Runtime* rt, int b_max, char* err, size_t err_cap) {
  if (!sb || !rt || rt->paged.enabled || sb->batch.active || sb->promotion_poisoned) {
    if (err && err_cap) snprintf(err, err_cap, "cannot configure unbounded SWA on active/poisoned/paged runtime");
    return -1;
  }
  if (b_max < 1 || b_max > G4_SUFFIX_MAX_LANES || b_max > rt->m_max) {
    if (err && err_cap) snprintf(err, err_cap, "invalid unbounded SWA B_max=%d (must be 1..%d)", b_max, G4_SUFFIX_MAX_LANES);
    return -1;
  }
  int W = rt->meta.hp.sliding_window;
  if (rt->n_swa_layers <= 0 || W <= 0 || (W & (W - 1)) != 0 || rt->swa_row_bytes <= 0) {
    if (err && err_cap) snprintf(err, err_cap, "invalid SWA geometry for unbounded ring (n_swa=%d W=%d)", rt->n_swa_layers, W);
    return -1;
  }
  if (rt->swa_kv_cap != 2048) {
    if (err && err_cap) {
      snprintf(err, err_cap, "unbounded SWA requires canonical swa_kv_cap == 2048 (got %d; conflict with --swa-cap)",
               rt->swa_kv_cap);
    }
    return -1;
  }
  for (int si = 0; si < rt->n_swa_layers; si++) {
    const G4LayerDev* L = &rt->layers[rt->swa_layer_map[si]];
    if (L->swa_idx != si || L->head_dim != 256 || L->n_kv * 2 != rt->meta.hp.n_head || L->kv_cap_mask != rt->swa_kv_mask) {
      if (err && err_cap) snprintf(err, err_cap, "SWA layer %d swa_idx/geometry mismatch", rt->swa_layer_map[si]);
      return -1;
    }
  }
  if (sb->unbounded_swa_max_lanes == b_max && sb->d_unb_swa_k && sb->d_unb_swa_v) {
    return 0;
  }
  if (rt->gc.stream && cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) return -1;
  g4_suffix_free_graphs_counted(sb, 1);
  g4_dfree(&sb->d_unb_swa_k);
  g4_dfree(&sb->d_unb_swa_v);
  sb->unbounded_swa_max_lanes = 0;
  sb->added_kv_bytes = 0ull;

  uint64_t layer_stride = (uint64_t)b_max * (uint64_t)W * (uint64_t)rt->swa_row_bytes;
  uint64_t slab_bytes   = (uint64_t)rt->n_swa_layers * layer_stride;
  // g4_dalloc() already zero-initializes and synchronizes each allocation cleanly.
  if (g4_dalloc(&sb->d_unb_swa_k, (size_t)slab_bytes) != 0 ||
      g4_dalloc(&sb->d_unb_swa_v, (size_t)slab_bytes) != 0) {
    g4_dfree(&sb->d_unb_swa_k);
    g4_dfree(&sb->d_unb_swa_v);
    if (err && err_cap) snprintf(err, err_cap, "OOM allocating unbounded SWA slabs (%.2f MiB)", (double)(2ull * slab_bytes) / 1048576.0);
    return -1;
  }
  sb->unbounded_swa_max_lanes = b_max;
  sb->unbounded_swa_win       = W;
  sb->unbounded_swa_mask      = W - 1;
  sb->unb_layer_stride_bytes  = layer_stride;
  sb->added_kv_bytes          = 2ull * slab_bytes;
  sb->graph_unb_key           = b_max;
  return 0;
}

static inline void g4_suffix_recover_after_reset(G4SuffixRuntime* sb) {
  if (!sb) return;
  sb->promotion_poisoned  = 0;
  sb->batch.active        = 0;
  sb->batch.step          = 0;
  sb->parent_anchor_valid = 0;
  sb->live_mask           = 0u;
  memset(sb->written, 0, sizeof sb->written);
}

// ---- G4AgencyBank Builders (AIM-516 Level-Banded H_128 + Repulsive Censor) --
// Populate policies [0..n_lanes-1] in G4AgencyBank with AIM-516 level-banded Sylvester-Hadamard H_128:
//   - Policy 0 = stock unmodified (identically 0.0 across all layers & experts)
//   - Policies 1..n_lanes-1 = strictly orthogonal, strictly zero-mean rows of H_128 scaled by alpha * w(l)
//   - Updates device bank via async H2D memcpy -> ZERO graph invalidation, ZERO KV reset!
static inline int g4_agency_bank_set_hadamard_aim516(
    G4SuffixRuntime* sb, const G4Runtime* rt, int n_lanes,
    float alpha, int l_min, int l_max, float mu, float sigma, uint64_t seed) {
  if (!sb || !rt || n_lanes < 1 || n_lanes > G4_SUFFIX_MAX_LANES) return -1;
  if ((uint32_t)n_lanes > sb->agency.policy_cap) return -1;
  if (!isfinite(alpha) || !isfinite(mu) || !isfinite(sigma)) return -1;
  int L = (int)sb->agency.n_layer;
  int E = (int)sb->agency.n_expert;
  if (E != 128) return -1;

  size_t total_elems = (size_t)n_lanes * (size_t)L * (size_t)E;
  uint16_t* h_bank = (uint16_t*)calloc(total_elems, sizeof(uint16_t));
  if (!h_bank) return -1;

  // Deterministic per-layer column bijection preserves exact zero-mean and exact orthogonality!
  int perm[128];
  for (int il = 0; il < L; il++) {
    float wl = g4_agency_band_weight(il, l_min, l_max, mu, sigma);
    float mag = alpha * wl;
    if (mag == 0.0f) continue;

    for (int e = 0; e < 128; e++) perm[e] = e;
    uint64_t rng = seed ^ ((uint64_t)(il + 1) * 0x9e3779b97f4a7c15ull);
    for (int i = 127; i > 0; i--) {
      int j = (int)(g4_agency_splitmix64(&rng) % (uint64_t)(i + 1));
      int tmp = perm[i]; perm[i] = perm[j]; perm[j] = tmp;
    }

    // Policy 0 remains all zero (incumbent stock policy).
    // Policies a in [1..n_lanes-1] use distinct non-zero Hadamard rows r = a.
    for (int a = 1; a < n_lanes; a++) {
      uint16_t* dst = h_bank + ((size_t)a * (size_t)L + (size_t)il) * 128u;
      for (int e = 0; e < 128; e++) {
        unsigned bits = (unsigned)(a & perm[e]);
        int parity = __builtin_popcount(bits) & 1;
        float val = parity ? -mag : mag;
        dst[e] = g4_host_f2bf16(val);
      }
    }
  }

  CUstream st = rt->gc.stream;
  int rc = (cuMemcpyHtoDAsync(sb->agency.d_bias_bank, h_bank, total_elems * sizeof(uint16_t), st) == CUDA_SUCCESS) ? 0 : -1;
  if (rc == 0) {
    // Lane 0 -> -1 (bit-exact unbiased fast path), Lanes 1..n_lanes-1 -> policy 1..n_lanes-1 (if alpha != 0)
    for (int m = 0; m < G4_SUFFIX_MAX_LANES; m++) {
      sb->agency.h_lane_policy[m] = (m >= 1 && m < n_lanes && alpha != 0.0f) ? m : -1;
    }
    if (cuMemcpyHtoDAsync(sb->agency.d_lane_policy, sb->agency.h_lane_policy,
                          sizeof(sb->agency.h_lane_policy), st) != CUDA_SUCCESS) {
      rc = -1;
    }
  }
  if (rc == 0 && cuStreamSynchronize(st) != CUDA_SUCCESS) rc = -1;
  free(h_bank);
  return rc;
}

static inline int g4_agency_bank_clear_policies(G4SuffixRuntime* sb, const G4Runtime* rt) {
  if (!sb || !rt) return -1;
  for (int m = 0; m < G4_SUFFIX_MAX_LANES; m++) sb->agency.h_lane_policy[m] = -1;
  CUstream st = rt->gc.stream;
  if (cuMemcpyHtoDAsync(sb->agency.d_lane_policy, sb->agency.h_lane_policy,
                        sizeof(sb->agency.h_lane_policy), st) != CUDA_SUCCESS) return -1;
  return (cuStreamSynchronize(st) == CUDA_SUCCESS) ? 0 : -1;
}

static inline int g4_agency_bank_set_lane_policies(
    G4SuffixRuntime* sb, const G4Runtime* rt, const int32_t* policies, int n_lanes) {
  if (!sb || !rt || !policies || n_lanes < 1 || n_lanes > G4_SUFFIX_MAX_LANES) return -1;
  for (int m = 0; m < G4_SUFFIX_MAX_LANES; m++) {
    int p = (m < n_lanes) ? policies[m] : -1;
    if (p >= (int)sb->agency.policy_cap || p < -1) return -1;
    sb->agency.h_lane_policy[m] = p;
  }
  CUstream st = rt->gc.stream;
  if (cuMemcpyHtoDAsync(sb->agency.d_lane_policy, sb->agency.h_lane_policy,
                        sizeof(sb->agency.h_lane_policy), st) != CUDA_SUCCESS) return -1;
  return (cuStreamSynchronize(st) == CUDA_SUCCESS) ? 0 : -1;
}

// Compile-on-Pop Repulsive Bias Helper:
//   b_censor[l, e] = -eta * w(l; mu, sigma) * ZeroMean(r_fail[l, e] - r_base[l, e])
// Optionally clamped to [-max_abs, +max_abs] and re-centered to zero-mean, then uploaded
// into `policy_id` in G4AgencyBank with ZERO graph invalidation!
static inline int g4_agency_compile_repulsive_bias(
    G4SuffixRuntime* sb, const G4Runtime* rt, uint32_t policy_id,
    const float* r_fail, const float* r_base,
    float eta, float max_abs, int l_min, int l_max, float mu, float sigma,
    uint16_t* out_bf16_opt) {
  if (!sb || !rt || !r_fail || !r_base || policy_id >= sb->agency.policy_cap) return -1;
  if (!isfinite(eta) || eta < 0.0f || !isfinite(max_abs) || max_abs <= 0.0f) return -1;
  int L = (int)sb->agency.n_layer;
  int E = (int)sb->agency.n_expert;
  size_t n_elems = (size_t)L * (size_t)E;
  uint16_t* h_pol = (uint16_t*)calloc(n_elems, sizeof(uint16_t));
  if (!h_pol) return -1;

  for (int il = 0; il < L; il++) {
    float wl = g4_agency_band_weight(il, l_min, l_max, mu, sigma);
    if (wl == 0.0f || eta == 0.0f) continue;
    const float* rf = r_fail + (size_t)il * (size_t)E;
    const float* rb = r_base + (size_t)il * (size_t)E;
    uint16_t* dst = h_pol + (size_t)il * (size_t)E;
    if (g4_agency_project_repulsive_layer_bf16_cpu(rf, rb, E, -eta * wl, max_abs, dst) != 0) {
      free(h_pol);
      return -1;
    }
  }

  if (out_bf16_opt) memcpy(out_bf16_opt, h_pol, n_elems * sizeof(uint16_t));
  CUdeviceptr dst_d = sb->agency.d_bias_bank + (uint64_t)policy_id * (uint64_t)n_elems * sizeof(uint16_t);
  CUstream st = rt->gc.stream;
  int rc = (cuMemcpyHtoDAsync(dst_d, h_pol, n_elems * sizeof(uint16_t), st) == CUDA_SUCCESS &&
            cuStreamSynchronize(st) == CUDA_SUCCESS) ? 0 : -1;
  free(h_pol);
  return rc;
}

// ---- Suffix-Batch Lifecycle: Begin / Step / Compute Logits / Promote / Abort -
static inline int g4_suffix_validate_geometry_ex(
    const G4Runtime* rt, const G4SuffixRuntime* sb, int root_pos, int lanes, int depth) {
  if (!rt || rt->paged.enabled) return -1;
  if (sb && sb->promotion_poisoned) return -1;
  if (rt->minsky_depth != 0) return -1; // reject nested snapshots cleanly
  if (lanes < 1 || lanes > G4_SUFFIX_MAX_LANES || lanes > rt->m_max) return -1;
  if (depth < 1 || root_pos < 0) return -1;

  int64_t bd = (int64_t)lanes * (int64_t)depth;
  if ((int64_t)root_pos + bd > (int64_t)rt->ctx_cap) return -1;

  const G4HParams* hp = &rt->meta.hp;
  int W = hp->sliding_window;
  if (rt->n_swa_layers > 0) {
    if (rt->swa_kv_mask <= 0 || W <= 0) return -1;
    if (sb && sb->unbounded_swa_max_lanes > 0) {
      if (lanes > sb->unbounded_swa_max_lanes) return -1;
      if (rt->swa_kv_cap != 2048 || sb->unbounded_swa_win != W || (W & (W - 1)) != 0) return -1;
      if (!sb->d_unb_swa_k || !sb->d_unb_swa_v) return -1;
    } else {
      if (bd > (int64_t)rt->swa_kv_cap - (int64_t)W) return -1; // strict B*D <= C - W in flat mode!
    }
    for (int si = 0; si < rt->n_swa_layers; si++) {
      const G4LayerDev* L = &rt->layers[rt->swa_layer_map[si]];
      if (L->swa_idx != si || L->head_dim != 256 || L->n_kv * 2 != hp->n_head || L->kv_cap_mask != rt->swa_kv_mask) return -1;
    }
  }
  return 0;
}

static inline int g4_suffix_validate_geometry(const G4Runtime* rt, int root_pos, int lanes, int depth) {
  return g4_suffix_validate_geometry_ex(rt, NULL, root_pos, lanes, depth);
}

static inline int g4_suffix_begin(G4SuffixRuntime* sb, G4Runtime* rt, int lanes, int depth) {
  if (!sb || !rt) return -1;
  int root_pos = rt->pos;
  if (g4_suffix_validate_geometry_ex(rt, sb, root_pos, lanes, depth) != 0) return -1;
  if (g4_suffix_sync_exact_mode(sb, rt, NULL, 0) != 0) return -1;

  sb->batch.root_pos = root_pos;
  sb->batch.depth    = depth;
  sb->batch.lanes    = lanes;
  sb->batch.step     = 0;
  sb->batch.active   = 1;
  sb->batch_gen++;
  sb->parent_anchor_valid = 0;
  sb->live_mask = (1u << (unsigned)lanes) - 1u;
  memset(sb->written, 0, sizeof sb->written);

  for (int m = 0; m < G4_SUFFIX_MAX_LANES; m++) {
    memset(&sb->mon[m], 0, sizeof(LlbMonitor));
  }

  int32_t meta[5] = { root_pos, depth, 0, lanes, (int32_t)sb->live_mask };
  CUstream st = rt->gc.stream;
  size_t h_bytes = (size_t)rt->meta.hp.n_embd * sizeof(float);
  if (cuMemcpyHtoDAsync(sb->d_step_meta, meta, sizeof meta, st) != CUDA_SUCCESS ||
      cuMemcpyDtoHAsync(sb->h_parent_x, rt->d_x, h_bytes, st) != CUDA_SUCCESS ||
      cuMemcpyDtoHAsync(sb->h_parent_x_norm, rt->d_x_norm, h_bytes, st) != CUDA_SUCCESS) {
    sb->batch.active = 0;
    return -1;
  }
  if (cuStreamSynchronize(st) != CUDA_SUCCESS) {
    sb->batch.active = 0;
    return -1;
  }
  sb->parent_anchor_valid = 1;
  return 0;
}

// Monotonically retire finished lanes on-stream via d_step_meta[G4S_META_ACTIVE] (0 CUDA Graph resets!)
static inline int g4_suffix_set_live_mask(G4SuffixRuntime* sb, const G4Runtime* rt, uint32_t new_mask) {
  if (!sb || !rt || !sb->batch.active || sb->promotion_poisoned) return -1;
  uint32_t valid_bits = (1u << (unsigned)sb->batch.lanes) - 1u;
  new_mask &= valid_bits;
  if ((new_mask & ~sb->live_mask) != 0u) return -1; // retired lanes cannot un-retire mid-batch
  if (new_mask != sb->live_mask) {
    if (cuMemsetD32Async(sb->d_step_meta + (uint64_t)G4S_META_ACTIVE * sizeof(int32_t),
                         new_mask, 1u, rt->gc.stream) != CUDA_SUCCESS) return -1;
    sb->live_mask = new_mask;
  }
  return 0;
}

static inline int g4_suffix_linear(const G4SuffixRuntime* sb, G4Runtime* rt, const G4DevTensor* W,
                                   CUdeviceptr x_f32, CUdeviceptr x_q8, CUdeviceptr y_f32,
                                   int B, int N, int K) {
  CUstream st = rt->gc.stream;
  int ty = (int)W->ty;
  if (rt->exact_mode) {
    void* args[] = { (void*)&W->ptr, &ty, &x_f32, &y_f32, &B, &N, &K };
    return g4_launch(rt->gc.fn_linear_f32, st, (unsigned)((N + 3) / 4), (unsigned)B, 1, 128, 1, 1, args);
  }
  if (B >= 2 && B <= 8 &&
      (W->ty == G4_TY_Q8_SPLIT || W->ty == G4_TY_Q5_K || W->ty == G4_TY_Q4_K ||
       W->ty == G4_TY_Q5_1 || W->ty == G4_TY_Q6K_SPLIT || W->ty == G4_TY_Q8_0)) {
    void* args[] = { (void*)&W->ptr, &ty, &x_q8, &y_f32, &B, &N, &K };
    return g4_launch(sb->mc.fn_linear_q8_smallm, st, (unsigned)((N + 3) / 4), 1, 1, 128, 1, 1, args);
  }
  return g4_dispatch_linear(rt, W, x_f32, x_q8, y_f32, B, N, K);
}

// Emit ONE full 30-layer + LM-head + monitor suffix-batch step (100% Graph-Capture Safe!)
static inline int g4_suffix_emit_step(G4SuffixRuntime* sb, G4Runtime* rt, int B) {
  const G4HParams* hp = &rt->meta.hp;
  CUstream st = rt->gc.stream;
  int H = hp->n_embd, V = hp->n_vocab, E = hp->n_expert, K_used = hp->n_expert_used;
  int FF = hp->n_ff, FF_exp = hp->n_ff_exp, n_head = hp->n_head, n_layer = hp->n_layer;
  float eps = hp->rms_eps;
  int exact = rt->exact_mode;
  int mon_on = sb->monitor_enabled ? 1 : 0;
  CUdeviceptr null_p = 0;

  // 1. Embedding lookup * sqrt(H)
  {
    int ty = (int)rt->tok_embd.ty;
    float esc = sqrtf((float)H);
    void* args[] = { &rt->tok_embd.ptr, &ty, &sb->d_lane_ids, &rt->d_x, &B, &H, &esc };
    if (g4_launch(rt->gc.fn_embed_scale, st, (unsigned)B, 1, 1, 256, 1, 1, args) != 0) return -1;
  }

  // 2. 30 Transformer Layers (single-pass weight loads across all B sibling lanes!)
  int use_lora = (rt->lora != NULL && rt->lora->active && rt->lora->rank > 0);
  for (int il = 0; il < n_layer; il++) {
    const G4LayerDev* L = &rt->layers[il];
    int n_kv = L->n_kv, hd_l = L->head_dim;
    int q_dim = n_head * hd_l, kv_dim = n_kv * hd_l;
    int has_v = (L->wv.ptr != 0);
    int use_fold = (!L->is_swa && hd_l == 512 && !has_v && L->k_norm_is_scalar &&
                    (L->kv_folded || rt->fold_global_kv));
    CUdeviceptr rope_inv = L->is_swa ? rt->d_rope_inv_swa : rt->d_rope_inv_full;

    // 2a. Pre-attention RMSNorm (+ inline Q8_1 when !exact)
    {
      CUdeviceptr y_f32 = (exact || use_lora) ? rt->d_x_norm : null_p;
      CUdeviceptr y_q8  = exact ? null_p : rt->d_x_q8;
      void* args[] = { &rt->d_x, (void*)&L->attn_norm.ptr, &y_f32, &y_q8, &B, &H, &eps };
      if (g4_launch(rt->gc.fn_rmsnorm_q8, st, (unsigned)B, 1, 1, 256, 1, 1, args) != 0) return -1;
    }

    // 2b. Q, K, (optional V) projections (fused 1-launch QKV in fast mode!)
    if (!exact && B == 1) {
      int ty_q = (int)L->wq.ty, ty_k = (int)L->wk.ty, ty_v = (int)L->wv.ty;
      int nv = has_v ? kv_dim : 0;
      int tot = q_dim + kv_dim + nv;
      void* args[] = { (void*)&L->wq.ptr, &ty_q, (void*)&L->wk.ptr, &ty_k, (void*)&L->wv.ptr, &ty_v,
                       &rt->d_x_q8, &rt->d_q, &rt->d_k, &rt->d_v, &q_dim, &kv_dim, &nv, &H };
      if (g4_launch(rt->gc.fn_qkv_proj_m1, st, (unsigned)((tot + 3) / 4), 1, 1, 128, 1, 1, args) != 0) return -1;
    } else if (!exact && B >= 2 && B <= 8) {
      int ty_q = (int)L->wq.ty, ty_k = (int)L->wk.ty, ty_v = (int)L->wv.ty;
      int nv = has_v ? kv_dim : 0;
      int tot = q_dim + kv_dim + nv;
      void* args[] = { (void*)&L->wq.ptr, &ty_q, (void*)&L->wk.ptr, &ty_k, (void*)&L->wv.ptr, &ty_v,
                       &rt->d_x_q8, &rt->d_q, &rt->d_k, &rt->d_v, &B, &q_dim, &kv_dim, &nv, &H };
      if (g4_launch(sb->mc.fn_qkv_proj_q8_smallm, st, (unsigned)((tot + 3) / 4), 1, 1, 128, 1, 1, args) != 0) return -1;
    } else {
      if (g4_suffix_linear(sb, rt, &L->wq, rt->d_x_norm, rt->d_x_q8, rt->d_q, B, q_dim, H) != 0) return -1;
      if (g4_suffix_linear(sb, rt, &L->wk, rt->d_x_norm, rt->d_x_q8, rt->d_k, B, kv_dim, H) != 0) return -1;
      if (has_v) {
        if (g4_suffix_linear(sb, rt, &L->wv, rt->d_x_norm, rt->d_x_q8, rt->d_v, B, kv_dim, H) != 0) return -1;
      }
    }
    if (use_lora) {
      if (g4_apply_lora_pair(rt, &rt->lora->proj[il][0], rt->d_x_norm, rt->d_q, B, 1) != 0) return -1;
      if (g4_apply_lora_pair(rt, &rt->lora->proj[il][1], rt->d_x_norm, rt->d_k, B, 1) != 0) return -1;
      if (has_v && g4_apply_lora_pair(rt, &rt->lora->proj[il][2], rt->d_x_norm, rt->d_v, B, 1) != 0) return -1;
    }

    // 2c. QKV Norm + Logical-Pos RoPE + Private Suffix KV Store (Three-Way Dispatch!)
    const int use_unb_swa = (sb->unbounded_swa_max_lanes > 0 && L->is_swa);
    CUdeviceptr unb_lk = use_unb_swa ? (sb->d_unb_swa_k + (uint64_t)L->swa_idx * sb->unb_layer_stride_bytes) : null_p;
    CUdeviceptr unb_lv = use_unb_swa ? (sb->d_unb_swa_v + (uint64_t)L->swa_idx * sb->unb_layer_stride_bytes) : null_p;
    {
      unsigned gx = (unsigned)(n_head + n_kv);
      if (use_fold) {
        float fc = L->k_norm_scalar;
        void* args[] = { &rt->d_q, &rt->d_k, (void*)&L->attn_q_norm.ptr, &rope_inv,
                         (void*)&L->kv_v, &sb->d_step_meta, &B, &n_head, &n_kv, &hd_l, &fc, &eps };
        if (g4_launch(sb->sc.fn_qkv_norm_rope_kv_folded_suffix, st, gx, (unsigned)B, 1, 256, 1, 1, args) != 0) return -1;
      } else if (use_unb_swa) {
        CUdeviceptr v_src = has_v ? rt->d_v : null_p;
        int swa_w = sb->unbounded_swa_win, swa_m = sb->unbounded_swa_mask;
        void* args[] = { &rt->d_q, &rt->d_k, &v_src, (void*)&L->attn_q_norm.ptr, (void*)&L->attn_k_norm.ptr,
                         &rope_inv, &unb_lk, &unb_lv,
                         &sb->d_step_meta, &B, &n_head, &n_kv, &hd_l, &swa_w, &swa_m, &eps };
        if (g4_launch(sb->sc.fn_qkv_norm_rope_kv_suffix_unb, st, gx, (unsigned)B, 1, 256, 1, 1, args) != 0) return -1;
      } else {
        CUdeviceptr v_src = has_v ? rt->d_v : null_p;
        int kv_mask = L->kv_cap_mask;
        void* args[] = { &rt->d_q, &rt->d_k, &v_src, (void*)&L->attn_q_norm.ptr, (void*)&L->attn_k_norm.ptr,
                         &rope_inv, (void*)&L->kv_k, (void*)&L->kv_v,
                         &sb->d_step_meta, &B, &n_head, &n_kv, &hd_l, &kv_mask, &eps };
        if (g4_launch(sb->sc.fn_qkv_norm_rope_kv_suffix, st, gx, (unsigned)B, 1, 256, 1, 1, args) != 0) return -1;
      }
    }

    // 2d. Shared-Prefix Split-K FlashDecode + Fused Batch Reduce (+ Inline Q8_1!)
    {
      int swa_win = L->is_swa ? hp->sliding_window : 0;
      int kv_mask = L->kv_cap_mask;
      int sk = L->is_swa ? G4_SPLIT_K_SWA : G4_SPLIT_K_FUL;
      if (hd_l == 256 && use_unb_swa) {
        int swa_w = sb->unbounded_swa_win, swa_m = sb->unbounded_swa_mask;
        void* args[] = { &rt->d_q, (void*)&L->kv_k, (void*)&L->kv_v, &unb_lk, &unb_lv,
                         &sb->d_part_o, &sb->d_part_ml,
                         &sb->d_step_meta, &B, &n_head, &n_kv, &swa_w, &swa_m, &kv_mask, &sk };
        if (B <= 4) {
          if (g4_launch(sb->sc.fn_flash_decode_256_suffix_le4_unb, st, (unsigned)n_kv, (unsigned)sk, 1,
                        (unsigned)(64 * B), 1, 1, args) != 0) return -1;
        } else {
          if (g4_launch(sb->sc.fn_flash_decode_256_suffix_gt4_unb, st, (unsigned)n_kv, (unsigned)sk, 1,
                        256, 1, 1, args) != 0) return -1;
        }
      } else if (hd_l == 256) {
        void* args[] = { &rt->d_q, (void*)&L->kv_k, (void*)&L->kv_v,
                         &sb->d_part_o, &sb->d_part_ml,
                         &sb->d_step_meta, &B, &n_head, &n_kv, &swa_win, &kv_mask, &sk };
        if (B <= 4) {
          if (g4_launch(sb->sc.fn_flash_decode_256_suffix_le4, st, (unsigned)n_kv, (unsigned)sk, 1,
                        (unsigned)(64 * B), 1, 1, args) != 0) return -1;
        } else {
          if (g4_launch(sb->sc.fn_flash_decode_256_suffix_gt4, st, (unsigned)n_kv, (unsigned)sk, 1,
                        256, 1, 1, args) != 0) return -1;
        }
      } else if (use_fold) {
        void* args[] = { &rt->d_q, (void*)&L->kv_v, &rope_inv,
                         &sb->d_part_o, &sb->d_part_ml,
                         &sb->d_step_meta, &B, &n_head, &n_kv, &sk };
        if (g4_launch(sb->sc.fn_flash_decode_512_folded_suffix, st, (unsigned)B, (unsigned)n_kv, (unsigned)sk,
                      256, 1, 1, args) != 0) return -1;
      } else {
        void* args[] = { &rt->d_q, (void*)&L->kv_k, (void*)&L->kv_v,
                         &sb->d_part_o, &sb->d_part_ml,
                         &sb->d_step_meta, &B, &n_head, &n_kv, &sk };
        if (g4_launch(sb->sc.fn_flash_decode_512_suffix, st, (unsigned)B, (unsigned)n_kv, (unsigned)sk,
                      256, 1, 1, args) != 0) return -1;
      }
      CUdeviceptr out_f32 = (exact || use_lora) ? rt->d_attn_out : null_p;
      CUdeviceptr out_q8  = exact ? null_p : rt->d_x_q8;
      void* rargs[] = { &sb->d_part_o, &sb->d_part_ml, &out_f32, &out_q8, &B, &n_head, &hd_l, &sk };
      if (g4_launch(sb->sc.fn_flash_reduce_q8_batch, st, (unsigned)n_head, (unsigned)B, 1, 256, 1, 1, rargs) != 0) return -1;
    }

    // 2e. Output projection `wo`
    if (g4_suffix_linear(sb, rt, &L->wo, rt->d_attn_out, rt->d_x_q8, rt->d_o_proj, B, H, q_dim) != 0) return -1;
    if (use_lora && g4_apply_lora_pair(rt, &rt->lora->proj[il][3], rt->d_attn_out, rt->d_o_proj, B, 1) != 0) return -1;

    // 2f. Mega-Fusion A
    {
      CUdeviceptr mf = (exact || use_lora) ? rt->d_mlp_f32 : null_p;
      CUdeviceptr mq = exact ? null_p : rt->d_mlp_q8;
      CUdeviceptr ef = exact ? rt->d_moe_f32 : null_p;
      CUdeviceptr eq = exact ? null_p : rt->d_moe_q8;
      void* args[] = { &rt->d_o_proj, &rt->d_x, (void*)&L->post_attn_norm.ptr, (void*)&L->ffn_norm.ptr,
                       (void*)&L->pre_ffw_norm_2.ptr, (void*)&L->ffn_gate_inp_scale.ptr,
                       &rt->d_res_attn, &mf, &mq, &ef, &eq, &rt->d_router_in, &B, &H, &eps };
      if (g4_launch(rt->gc.fn_post_attn_prep_ffn, st, (unsigned)B, 1, 1, 256, 1, 1, args) != 0) return -1;
    }

    // 2g. Router GEMV + Per-Lane G4AgencyBank Bias + Top-8 + Router Gap g_l = r_(8) - r_(9)
    {
      void* rargs[] = { (void*)&L->ffn_gate_inp.ptr, &rt->d_router_in, &rt->d_router_log, &B, &E, &H };
      if (g4_launch(rt->gc.fn_router_gemv_f32, st, (unsigned)((E + 1) / 2), (unsigned)B, 1, 64, 1, 1, rargs) != 0) return -1;

      // Optional non-graph capture of pre-softmax router logits (for compile-on-pop repulsive bias!)
      if (sb->capture_rlog_dst && sb->capture_rlog_lanes >= B) {
        for (int m = 0; m < B; m++) {
          float* hdst = sb->capture_rlog_dst + ((size_t)m * (size_t)n_layer + (size_t)il) * (size_t)E;
          CUdeviceptr dsrc = rt->d_router_log + (uint64_t)m * (uint64_t)E * sizeof(float);
          if (cuMemcpyDtoHAsync(hdst, dsrc, (size_t)E * sizeof(float), st) != CUDA_SUCCESS) return -1;
        }
      }

      CUdeviceptr gap_dst = mon_on ? sb->d_router_gap : null_p;
      void* targs[] = { &rt->d_router_log, &sb->agency.d_bias_bank, &sb->agency.d_lane_policy,
                        &il, &n_layer, (void*)&L->ffn_down_exps_scale.ptr,
                        &rt->d_top_ids, &rt->d_top_w, &gap_dst, &B, &E, &K_used };
      if (g4_launch(sb->sc.fn_router_topk8_agency_w32, st, (unsigned)B, 1, 1, 32, 1, 1, targs) != 0) return -1;
    }

    // 2h. Shared Dense MLP
    if (!exact && !use_lora && B == 1 && L->ffn_gate.ty == L->ffn_up.ty) {
      int ty_gu = (int)L->ffn_gate.ty;
      void* gargs[] = { (void*)&L->ffn_gate.ptr, (void*)&L->ffn_up.ptr, &ty_gu,
                        &rt->d_mlp_q8, &rt->d_sh_gate, &H, &FF };
      if (g4_launch(rt->gc.fn_shexp_gu_geglu_f32_m1, st, (unsigned)((FF + 3) / 4), 1, 1, 128, 1, 1, gargs) != 0) return -1;
      int nb = FF >> 5;
      void* qargs[] = { &rt->d_sh_gate, &rt->d_sh_act_q8, &B, &FF };
      if (g4_launch(rt->gc.fn_quantize_q8_1, st, (unsigned)((nb + 7) / 8), 1, 1, 256, 1, 1, qargs) != 0) return -1;
      if (g4_dispatch_linear(rt, &L->ffn_down, null_p, rt->d_sh_act_q8, rt->d_mlp_out, 1, H, FF) != 0) return -1;
    } else if (!exact && !use_lora && B >= 2 && B <= 8 && L->ffn_gate.ty == L->ffn_up.ty &&
               (L->ffn_gate.ty == G4_TY_Q8_SPLIT || L->ffn_gate.ty == G4_TY_Q5_K ||
                L->ffn_gate.ty == G4_TY_Q4_K || L->ffn_gate.ty == G4_TY_Q6K_SPLIT)) {
      int ty_gu = (int)L->ffn_gate.ty;
      void* gargs[] = { (void*)&L->ffn_gate.ptr, (void*)&L->ffn_up.ptr, &ty_gu,
                        &rt->d_mlp_q8, &rt->d_sh_gate, &B, &H, &FF };
      if (g4_launch(sb->mc.fn_shexp_gu_geglu_q8_smallm, st, (unsigned)((FF + 3) / 4), 1, 1, 128, 1, 1, gargs) != 0) return -1;
      int nb = FF >> 5;
      void* qargs[] = { &rt->d_sh_gate, &rt->d_sh_act_q8, &B, &FF };
      if (g4_launch(rt->gc.fn_quantize_q8_1, st, (unsigned)((nb + 7) / 8), (unsigned)B, 1, 256, 1, 1, qargs) != 0) return -1;
      if (g4_suffix_linear(sb, rt, &L->ffn_down, null_p, rt->d_sh_act_q8, rt->d_mlp_out, B, H, FF) != 0) return -1;
    } else {
      if (g4_suffix_linear(sb, rt, &L->ffn_gate, rt->d_mlp_f32, rt->d_mlp_q8, rt->d_sh_gate, B, FF, H) != 0) return -1;
      if (use_lora && g4_apply_lora_pair(rt, &rt->lora->proj[il][4], rt->d_mlp_f32, rt->d_sh_gate, B, 1) != 0) return -1;
      if (g4_suffix_linear(sb, rt, &L->ffn_up, rt->d_mlp_f32, rt->d_mlp_q8, rt->d_sh_up, B, FF, H) != 0) return -1;
      if (use_lora && g4_apply_lora_pair(rt, &rt->lora->proj[il][5], rt->d_mlp_f32, rt->d_sh_up, B, 1) != 0) return -1;
      int tot_ff = B * FF;
      void* aargs[] = { &rt->d_sh_gate, &rt->d_sh_up, &tot_ff };
      if (g4_launch(rt->gc.fn_geglu_mul_inplace, st, (unsigned)((tot_ff + 255) / 256), 1, 1, 256, 1, 1, aargs) != 0) return -1;
      if (!exact) {
        int nb = FF >> 5;
        void* qargs[] = { &rt->d_sh_gate, &rt->d_sh_act_q8, &B, &FF };
        if (g4_launch(rt->gc.fn_quantize_q8_1, st, (unsigned)((nb + 7) / 8), (unsigned)B, 1, 256, 1, 1, qargs) != 0) return -1;
      }
      if (g4_suffix_linear(sb, rt, &L->ffn_down, rt->d_sh_gate, rt->d_sh_act_q8, rt->d_mlp_out, B, H, FF) != 0) return -1;
      if (use_lora && g4_apply_lora_pair(rt, &rt->lora->proj[il][6], rt->d_sh_gate, rt->d_mlp_out, B, 1) != 0) return -1;
    }

    // 2i. Routed MoE (Grouped deduplication for B >= 2 in !exact + U_B telemetry!)
    CUdeviceptr u_slot = mon_on ? (sb->d_unique_experts + (uint64_t)il * sizeof(int32_t)) : null_p;
    if (exact) {
      if (mon_on) {
        void* uargs[] = { &rt->d_top_ids, &B, &K_used, &E, &u_slot };
        if (g4_launch(sb->sc.fn_count_unique_experts, st, 1, 1, 1, 32, 1, 1, uargs) != 0) return -1;
      }
      int ty_gu = (int)L->ffn_gate_up_exps.ty, ty_dn = (int)L->ffn_down_exps.ty;
      uint64_t str_gu = L->ffn_gate_up_exps.stride0, str_dn = L->ffn_down_exps.stride0;
      void* gargs[] = { (void*)&L->ffn_gate_up_exps.ptr, &ty_gu, &str_gu, &rt->d_top_ids,
                        &rt->d_moe_f32, &rt->d_moe_act_f32, &B, &H, &FF_exp, &K_used };
      if (g4_launch(rt->gc.fn_moe_gu_geglu_f32, st, (unsigned)((FF_exp + 3) / 4), (unsigned)(B * K_used), 1, 128, 1, 1, gargs) != 0) return -1;
      void* dargs[] = { (void*)&L->ffn_down_exps.ptr, &ty_dn, &str_dn, &rt->d_top_ids, &rt->d_top_w,
                        &rt->d_moe_act_f32, &rt->d_moe_out, &B, &H, &FF_exp, &K_used };
      if (g4_launch(rt->gc.fn_moe_dn_reduce_f32, st, (unsigned)((H + 3) / 4), (unsigned)B, 1, 128, 1, 1, dargs) != 0) return -1;
    } else if (B >= 2 && B <= 8) {
      int max_t = G4_MAX_TILES;
      int grid_t = B * K_used;
      if (grid_t > max_t) grid_t = max_t;
      int ty_gu = (int)L->ffn_gate_up_exps.ty, ty_dn = (int)L->ffn_down_exps.ty;
      uint64_t str_gu = L->ffn_gate_up_exps.stride0, str_dn = L->ffn_down_exps.stride0;
      void* bargs[] = { &rt->d_top_ids, &rt->d_tile_exp, &rt->d_tile_cnt, &rt->d_tile_toks,
                        &rt->d_tile_slots, &rt->d_n_tiles, &u_slot, &B, &K_used, &E, &max_t };
      if (g4_launch(sb->sc.fn_moe_build_tiles64_mon, st, 1, 1, 1, 128, 1, 1, bargs) != 0) return -1;
      void* gargs[] = { (void*)&L->ffn_gate_up_exps.ptr, &ty_gu, &str_gu, &rt->d_moe_q8,
                        &rt->d_tile_exp, &rt->d_tile_cnt, &rt->d_tile_toks, &rt->d_tile_slots,
                        &rt->d_n_tiles, &rt->d_moe_act_f32, &H, &FF_exp };
      if (g4_launch(sb->mc.fn_moe_gu_geglu_q8_grouped, st, (unsigned)((FF_exp + 3) / 4), (unsigned)grid_t, 1, 128, 1, 1, gargs) != 0) return -1;
      int m_slots = B * K_used;
      int nb = FF_exp >> 5;
      void* qargs[] = { &rt->d_moe_act_f32, &rt->d_moe_act_q8, &m_slots, &FF_exp };
      if (g4_launch(rt->gc.fn_quantize_q8_1, st, (unsigned)((nb + 7) / 8), (unsigned)m_slots, 1, 256, 1, 1, qargs) != 0) return -1;
      void* dargs[] = { (void*)&L->ffn_down_exps.ptr, &ty_dn, &str_dn, &rt->d_moe_act_q8,
                        &rt->d_tile_exp, &rt->d_tile_cnt, &rt->d_tile_slots, &rt->d_n_tiles,
                        &rt->d_moe_slot_out, &H, &FF_exp };
      if (g4_launch(sb->mc.fn_moe_dn_q8_grouped, st, (unsigned)((H + 3) / 4), (unsigned)grid_t, 1, 128, 1, 1, dargs) != 0) return -1;
      void* rargs[] = { &rt->d_moe_slot_out, &rt->d_top_w, &rt->d_moe_out, &B, &H, &K_used };
      if (g4_launch(rt->gc.fn_moe_reduce_slots, st, (unsigned)((H + 255) / 256), (unsigned)B, 1, 256, 1, 1, rargs) != 0) return -1;
    } else {
      if (mon_on) {
        void* uargs[] = { &rt->d_top_ids, &B, &K_used, &E, &u_slot };
        if (g4_launch(sb->sc.fn_count_unique_experts, st, 1, 1, 1, 32, 1, 1, uargs) != 0) return -1;
      }
      int ty_gu = (int)L->ffn_gate_up_exps.ty, ty_dn = (int)L->ffn_down_exps.ty;
      uint64_t str_gu = L->ffn_gate_up_exps.stride0, str_dn = L->ffn_down_exps.stride0;
      int m_slots = B * K_used;
      void* gargs[] = { (void*)&L->ffn_gate_up_exps.ptr, &ty_gu, &str_gu, &rt->d_top_ids,
                        &rt->d_moe_q8, &rt->d_moe_act_f32, &B, &H, &FF_exp, &K_used };
      if (g4_launch(rt->gc.fn_moe_gu_geglu_f32_m1, st, (unsigned)((FF_exp + 3) / 4), (unsigned)m_slots, 1, 128, 1, 1, gargs) != 0) return -1;
      int nb = FF_exp >> 5;
      void* qargs[] = { &rt->d_moe_act_f32, &rt->d_moe_act_q8, &m_slots, &FF_exp };
      if (g4_launch(rt->gc.fn_quantize_q8_1, st, (unsigned)((nb + 7) / 8), (unsigned)m_slots, 1, 256, 1, 1, qargs) != 0) return -1;
      void* dargs[] = { (void*)&L->ffn_down_exps.ptr, &ty_dn, &str_dn, &rt->d_top_ids, &rt->d_top_w,
                        &rt->d_moe_act_q8, &rt->d_moe_out, &B, &H, &FF_exp, &K_used };
      if (g4_launch(rt->gc.fn_moe_dn_reduce_q8, st, (unsigned)((H + 3) / 4), (unsigned)B, 1, 128, 1, 1, dargs) != 0) return -1;
    }

    // 2j. Mega-Fusion B
    {
      CUdeviceptr lsc = L->layer_out_scale.ptr;
      void* args[] = { &rt->d_mlp_out, &rt->d_moe_out, &rt->d_res_attn,
                       (void*)&L->post_ffw_norm_1.ptr, (void*)&L->post_ffw_norm_2.ptr,
                       (void*)&L->post_ffw_norm.ptr, &lsc, &rt->d_x, &B, &H, &eps };
      if (g4_launch(rt->gc.fn_post_ffn_combine_scale, st, (unsigned)B, 1, 1, 256, 1, 1, args) != 0) return -1;
    }
  }

  // 3. Final Output Norm on ALL B lanes (preserves BOTH rt->d_x_norm[0..B-1] and rt->d_x[0..B-1]!)
  {
    CUdeviceptr y_q8 = exact ? null_p : rt->d_x_q8;
    void* args[] = { &rt->d_x, &rt->output_norm.ptr, &rt->d_x_norm, &y_q8, &B, &H, &eps };
    if (g4_launch(rt->gc.fn_rmsnorm_q8, st, (unsigned)B, 1, 1, 256, 1, 1, args) != 0) return -1;
  }

  // 4. Single-Pass Batched Tied LM-Head + Top-1/Top-2 Margin m_t = z_(1) - z_(2)
  {
    int n_parts = G4_MTP_LM_PARTS;
    int ty = (int)rt->tok_embd.ty;
    float softcap = hp->final_logit_softcapping;
    if (exact && (ty == G4_TY_Q8_SPLIT || ty == G4_TY_Q6K_SPLIT)) {
      void* largs[] = { &rt->tok_embd.ptr, &ty, &rt->d_x_norm,
                        &sb->d_lm_part_v1, &sb->d_lm_part_i1, &sb->d_lm_part_v2, &B, &V, &H };
      if (g4_launch(sb->sc.fn_lm_f32_top2_smallm, st, (unsigned)n_parts, 1, 1, 128, 1, 1, largs) != 0) return -1;
      void* margs[] = { &sb->d_lm_part_v1, &sb->d_lm_part_i1, &sb->d_lm_part_v2,
                        &sb->d_out_ids, &sb->d_out_top1, &sb->d_out_top2, &sb->d_out_margin,
                        &B, &n_parts, &softcap };
      if (g4_launch(sb->sc.fn_argmax_top2_merge_batch, st, (unsigned)B, 1, 1, 256, 1, 1, margs) != 0) return -1;
    } else if (!exact && ((B >= 2 && (ty == G4_TY_Q8_SPLIT || ty == G4_TY_Q6K_SPLIT)) ||
                          (B == 1 && ty == G4_TY_Q6K_SPLIT))) {
      unsigned smem = ((H >> 5) <= 88) ? (unsigned)(B * (H >> 5) * 40) : 0u;
      CUfunction fn_lm = (ty == G4_TY_Q8_SPLIT) ? sb->sc.fn_lm_q8s_top2_smallm : sb->sc.fn_lm_q6ks_top2_smallm;
      void* largs[] = { &rt->tok_embd.ptr, &rt->d_x_q8,
                        &sb->d_lm_part_v1, &sb->d_lm_part_i1, &sb->d_lm_part_v2, &B, &V, &H };
      if (g4m_launch_smem(fn_lm, st, (unsigned)n_parts, 1, 1, 128, 1, 1, smem, largs) != 0) return -1;
      void* margs[] = { &sb->d_lm_part_v1, &sb->d_lm_part_i1, &sb->d_lm_part_v2,
                        &sb->d_out_ids, &sb->d_out_top1, &sb->d_out_top2, &sb->d_out_margin,
                        &B, &n_parts, &softcap };
      if (g4_launch(sb->sc.fn_argmax_top2_merge_batch, st, (unsigned)B, 1, 1, 256, 1, 1, margs) != 0) return -1;
    } else {
      int np = 256;
      int one = 1;
      for (int m = 0; m < B; m++) {
        CUdeviceptr xm_f = rt->d_x_norm + (uint64_t)m * (uint64_t)H * 4ull;
        CUdeviceptr xm_q = rt->d_x_q8 + (uint64_t)m * (uint64_t)(H >> 5) * 40ull;
        if (g4_dispatch_linear(rt, &rt->tok_embd, xm_f, xm_q, rt->d_logits, 1, V, H) != 0) return -1;
        void* pargs[] = { &rt->d_logits, &sb->d_lm_part_v1, &sb->d_lm_part_i1, &sb->d_lm_part_v2, &V };
        if (g4_launch(sb->sc.fn_top2_part_f32, st, (unsigned)np, 1, 1, 256, 1, 1, pargs) != 0) return -1;
        CUdeviceptr oid = sb->d_out_ids + (uint64_t)m * 4ull;
        CUdeviceptr ot1 = sb->d_out_top1 + (uint64_t)m * 4ull;
        CUdeviceptr ot2 = sb->d_out_top2 + (uint64_t)m * 4ull;
        CUdeviceptr omg = sb->d_out_margin + (uint64_t)m * 4ull;
        void* margs[] = { &sb->d_lm_part_v1, &sb->d_lm_part_i1, &sb->d_lm_part_v2,
                          &oid, &ot1, &ot2, &omg, &one, &np, &softcap };
        if (g4_launch(sb->sc.fn_argmax_top2_merge_batch, st, 1, 1, 1, 256, 1, 1, margs) != 0) return -1;
      }
    }
  }

  // 5. Increment device suffix step cursor (leaves rt->d_pos untouched at root_pos!)
  {
    void* sargs[] = { &sb->d_step_meta };
    if (g4_launch(sb->sc.fn_inc_step, st, 1, 1, 1, 32, 1, 1, sargs) != 0) return -1;
  }
  return 0;
}

static inline void g4_suffix_update_monitors(G4SuffixRuntime* sb, const int32_t* next_ids,
                                             const G4SuffixStepTelemetry* tel) {
  if (!sb || !tel) return;
  const float alpha = 0.25f;
  for (int m = 0; m < tel->lanes; m++) {
    LlbMonitor* mon = &sb->mon[m];
    float mt = tel->logit_margin[m];
    float gt = tel->midband_router_gap[m];
    if (sb->batch.step <= 1) {
      mon->margin_ema     = mt;
      mon->router_gap_ema = gt;
    } else {
      mon->margin_ema     = (1.0f - alpha) * mon->margin_ema     + alpha * mt;
      mon->router_gap_ema = (1.0f - alpha) * mon->router_gap_ema + alpha * gt;
    }
    uint64_t h = (mon->recent_hash[0] * 1099511628211ull) ^ (uint64_t)(uint32_t)(next_ids ? next_ids[m] : 0);
    int rep = 0;
    for (int k = 0; k < 4; k++) {
      if (mon->recent_hash[k] != 0ull && mon->recent_hash[k] == h) rep = 1;
    }
    mon->recent_hash[3] = mon->recent_hash[2];
    mon->recent_hash[2] = mon->recent_hash[1];
    mon->recent_hash[1] = mon->recent_hash[0];
    mon->recent_hash[0] = h;
    if (rep) mon->repeated_spans++;

    mon->flags = 0u;
    if (mon->margin_ema < 0.5f)     mon->flags |= LLB_MON_FLAG_LOW_MARGIN;
    if (mon->router_gap_ema < 0.05f) mon->flags |= LLB_MON_FLAG_LOW_ROUTE_GAP;
    if (mon->repeated_spans >= 2u)  mon->flags |= LLB_MON_FLAG_REPEATED_SPAN;
  }
}

// Execute ONE synchronized suffix-batch decode step across all active B lanes.
// Pass out_tel == NULL during pure timed throughput runs to skip telemetry D2H copies!
static inline int g4_suffix_step(G4SuffixRuntime* sb, G4Runtime* rt,
                                 const int32_t* lane_in_ids, int32_t* out_next_ids,
                                 G4SuffixStepTelemetry* out_tel) {
  if (!sb || !rt || !lane_in_ids || !sb->batch.active || sb->promotion_poisoned) return -1;
  int B = sb->batch.lanes;
  if (sb->batch.step >= sb->batch.depth) return -1;
  int n_vocab = rt->meta.hp.n_vocab;
  for (int m = 0; m < B; m++) {
    if (lane_in_ids[m] < 0 || lane_in_ids[m] >= n_vocab) return -1;
  }

  if (g4_suffix_sync_exact_mode(sb, rt, NULL, 0) != 0) return -1;
  int mon_on = sb->monitor_enabled ? 1 : 0;
  int unb_key = (sb->unbounded_swa_max_lanes > 0) ? sb->unbounded_swa_max_lanes : 0;
  if (sb->graph_fold_key != rt->fold_global_kv ||
      sb->graph_exact_key != rt->exact_mode ||
      sb->graph_mon_key != mon_on ||
      sb->graph_unb_key != unb_key) {
    g4_suffix_free_graphs_counted(sb, 1);
    sb->graph_fold_key  = rt->fold_global_kv;
    sb->graph_exact_key = rt->exact_mode;
    sb->graph_mon_key   = mon_on;
    sb->graph_unb_key   = unb_key;
  }

  CUstream st = rt->gc.stream;
  if (cuMemcpyHtoDAsync(sb->d_lane_ids, lane_in_ids, (size_t)B * sizeof(int32_t), st) != CUDA_SUCCESS) return -1;

  int can_graph = (!sb->graph_disabled && rt->lora == NULL && sb->capture_rlog_dst == NULL);
  if (can_graph) {
    if (!sb->step_graph_ready[B]) {
      if (cuStreamSynchronize(st) != CUDA_SUCCESS) return -1;
      if (cuStreamBeginCapture(st, CU_STREAM_CAPTURE_MODE_RELAXED) == CUDA_SUCCESS) {
        int rc = g4_suffix_emit_step(sb, rt, B);
        CUresult er = cuStreamEndCapture(st, &sb->step_graph[B]);
        if (rc == 0 && er == CUDA_SUCCESS && sb->step_graph[B] != NULL) {
          if (cuGraphInstantiate(&sb->step_exec[B], sb->step_graph[B], 0) == CUDA_SUCCESS) {
            sb->step_graph_ready[B] = 1;
            sb->graph_capture_count++;
          } else {
            cuGraphDestroy(sb->step_graph[B]);
            sb->step_graph[B] = NULL;
          }
        }
      }
    }
    if (sb->step_graph_ready[B]) {
      if (cuGraphLaunch(sb->step_exec[B], st) != CUDA_SUCCESS) return -1;
      sb->graph_launch_count++;
    } else {
      if (g4_suffix_emit_step(sb, rt, B) != 0) return -1;
    }
  } else {
    if (g4_suffix_emit_step(sb, rt, B) != 0) return -1;
  }

  int32_t tmp_ids[G4_SUFFIX_MAX_LANES] = {0};
  int32_t* id_dst = out_next_ids ? out_next_ids : tmp_ids;
  if (cuMemcpyDtoHAsync(id_dst, sb->d_out_ids, (size_t)B * sizeof(int32_t), st) != CUDA_SUCCESS) return -1;

  int n_layer = rt->meta.hp.n_layer;
  if (out_tel) {
    memset(out_tel, 0, sizeof *out_tel);
    out_tel->lanes = B;
    out_tel->n_layer = n_layer;
    if (cuMemcpyDtoHAsync(out_tel->top1_logit,   sb->d_out_top1,   (size_t)B * sizeof(float), st) != CUDA_SUCCESS ||
        cuMemcpyDtoHAsync(out_tel->top2_logit,   sb->d_out_top2,   (size_t)B * sizeof(float), st) != CUDA_SUCCESS ||
        cuMemcpyDtoHAsync(out_tel->logit_margin, sb->d_out_margin, (size_t)B * sizeof(float), st) != CUDA_SUCCESS) {
      return -1;
    }
    if (mon_on) {
      if (cuMemcpyDtoHAsync(out_tel->unique_experts, sb->d_unique_experts, (size_t)n_layer * sizeof(int32_t), st) != CUDA_SUCCESS) return -1;
      for (int m = 0; m < B; m++) {
        CUdeviceptr gsrc = sb->d_router_gap + (uint64_t)m * (uint64_t)n_layer * sizeof(float);
        if (cuMemcpyDtoHAsync(out_tel->router_gap[m], gsrc, (size_t)n_layer * sizeof(float), st) != CUDA_SUCCESS) return -1;
      }
    }
  }

  if (cuStreamSynchronize(st) != CUDA_SUCCESS) return -1;
  sb->batch.step += 1;
  for (int m = 0; m < B; m++) {
    if ((sb->live_mask >> (unsigned)m) & 1u) sb->written[m] += 1;
  }

  if (out_tel) {
    if (mon_on) {
      double u_sum = 0.0;
      uint64_t act_bytes = 0ull;
      for (int il = 0; il < n_layer; il++) {
        int u = out_tel->unique_experts[il];
        u_sum += (double)u;
        act_bytes += (uint64_t)u * sb->layer_expert_bytes[il];
      }
      out_tel->mean_unique_experts = u_sum / (double)n_layer;
      out_tel->active_expert_bytes = act_bytes;
      out_tel->total_expert_bytes  = sb->total_expert_bytes;
      out_tel->byte_weighted_occupancy = (sb->total_expert_bytes > 0ull)
          ? ((double)act_bytes / (double)sb->total_expert_bytes) : 0.0;
      out_tel->byte_weighted_u_b = (double)rt->meta.hp.n_expert * out_tel->byte_weighted_occupancy;

      for (int m = 0; m < B; m++) {
        double g_all = 0.0, g_mid = 0.0;
        int n_mid = 0;
        for (int il = 0; il < n_layer; il++) {
          g_all += (double)out_tel->router_gap[m][il];
          if (il >= 6 && il <= 24) { g_mid += (double)out_tel->router_gap[m][il]; n_mid++; }
        }
        out_tel->mean_router_gap[m]    = (float)(g_all / (double)n_layer);
        out_tel->midband_router_gap[m] = (n_mid > 0) ? (float)(g_mid / (double)n_mid) : 0.0f;
      }
    }
    if (!sb->skip_auto_monitor_update) g4_suffix_update_monitors(sb, id_dst, out_tel);
  }
  return 0;
}

// Audit-only helper: materialize full softcapped [V] logits for one lane using rt->d_logits (0 extra VRAM!)
static inline int g4_suffix_compute_lane_logits(G4SuffixRuntime* sb, G4Runtime* rt,
                                                int lane, float* out_logits_h) {
  if (!sb || !rt || !out_logits_h || !sb->batch.active) return -1;
  if (lane < 0 || lane >= sb->batch.lanes) return -1;
  const G4HParams* hp = &rt->meta.hp;
  int H = hp->n_embd, V = hp->n_vocab;
  CUstream st = rt->gc.stream;
  CUdeviceptr xm_f = rt->d_x_norm + (uint64_t)lane * (uint64_t)H * sizeof(float);
  CUdeviceptr xm_q = rt->d_x_q8   + (uint64_t)lane * (uint64_t)(H >> 5) * 40ull;
  if (g4_dispatch_linear(rt, &rt->tok_embd, xm_f, xm_q, rt->d_logits, 1, V, H) != 0) return -1;
  if (hp->final_logit_softcapping > 0.0f) {
    float cap = hp->final_logit_softcapping;
    void* cargs[] = { &rt->d_logits, &V, &cap };
    if (g4_launch(rt->gc.fn_softcap_f32, st, (unsigned)((V + 255) / 256), 1, 1, 256, 1, 1, cargs) != 0) return -1;
  }
  if (cuMemcpyDtoHAsync(out_logits_h, rt->d_logits, (size_t)V * sizeof(float), st) != CUDA_SUCCESS) return -1;
  return (cuStreamSynchronize(st) == CUDA_SUCCESS) ? 0 : -1;
}

static inline int g4_suffix_capture_lane_terminal(
    const G4SuffixRuntime* sb, const G4Runtime* rt, int lane,
    int32_t next_token, uint64_t rng_state, G4LaneTerminal* out_term) {
  if (!sb || !rt || !out_term || !sb->batch.active || sb->promotion_poisoned ||
      lane < 0 || lane >= sb->batch.lanes || !out_term->h_x || !out_term->h_x_norm) return -1;
  int H = rt->meta.hp.n_embd;
  size_t hb = (size_t)H * sizeof(float);
  int acc = (sb->unbounded_swa_max_lanes > 0) ? sb->written[lane] : sb->batch.step;
  if (acc == 0) {
    if (!sb->parent_anchor_valid) return -1;
    memcpy(out_term->h_x, sb->h_parent_x, hb);
    memcpy(out_term->h_x_norm, sb->h_parent_x_norm, hb);
  } else {
    // Reject late capture after lane retired (padding steps overwrite d_x/d_x_norm!).
    if (acc != sb->batch.step) return -1;
    CUstream st = rt->gc.stream;
    uint64_t off = (uint64_t)lane * (uint64_t)hb;
    if (cuMemcpyDtoHAsync(out_term->h_x, rt->d_x + off, hb, st) != CUDA_SUCCESS ||
        cuMemcpyDtoHAsync(out_term->h_x_norm, rt->d_x_norm + off, hb, st) != CUDA_SUCCESS ||
        cuStreamSynchronize(st) != CUDA_SUCCESS) return -1;
  }
  out_term->batch_gen = sb->batch_gen; out_term->lane = lane; out_term->accepted = acc;
  out_term->next_token = next_token; out_term->hidden_dim = H;
  out_term->rng_state = rng_state; out_term->monitor = sb->mon[lane];
  return 0;
}

// Prefix-Safe Winner-Lane Promotion:
//   - Flat mode: copies `accepted` KV rows for lane > 0 into canonical lane 0.
//   - Unbounded SWA mode: enforces accepted == sb->written[lane], copies n_copy = min(accepted, W)
//     SWA rows for ALL lanes 0..B-1 (including lane == 0!) into canonical SWA ring with atomic
//     ERROR_REQUIRES_RECOVERY poisoning on mid-promotion failure, and copies global KV for lane > 0.
static inline int g4_suffix_promote_prefix(
    G4SuffixRuntime* sb, G4Runtime* rt, int lane, int accepted,
    const G4LaneTerminal* terminal, uint64_t* out_copied_bytes) {
  if (!sb || !rt || !sb->batch.active) return -1;
  int H = rt->meta.hp.n_embd;
  if (g4_suffix_validate_promotion_cpu(
          sb->batch_gen, sb->batch.lanes, sb->batch.step, H,
          sb->unbounded_swa_max_lanes, sb->promotion_poisoned, sb->parent_anchor_valid,
          sb->written, lane, accepted, terminal) != 0) {
    return -1;
  }
  int root_pos = sb->batch.root_pos;
  int depth    = sb->batch.depth;
  int unb_on   = (sb->unbounded_swa_max_lanes > 0);
  uint64_t copied = 0ull;
  CUstream st = rt->gc.stream;
  size_t h_bytes = (size_t)H * sizeof(float);

  // Enter destructive canonical promotion region: poison EVERY path (incl. accepted==0 & flat)
  // and clear exclusively after successful device-state installation and stream sync!
  sb->batch.active = 0;
  sb->promotion_poisoned = 1;

  if (unb_on) {
    if (accepted > 0 && rt->n_swa_layers > 0) {
      int W = sb->unbounded_swa_win;
      int w_mask = sb->unbounded_swa_mask;
      int b_max = sb->unbounded_swa_max_lanes;
      int n_copy = (accepted < W) ? accepted : W;
      int start_pos = root_pos + accepted - n_copy;
      int row_u4 = rt->swa_row_bytes / 16;
      void* sargs[] = { &rt->d_swa_ring_k_ptrs, &rt->d_swa_ring_v_ptrs,
                        &sb->d_unb_swa_k, &sb->d_unb_swa_v,
                        &rt->n_swa_layers, &b_max, &W, &w_mask,
                        &lane, &start_pos, &n_copy, &rt->swa_kv_mask, &row_u4 };
      if (g4_launch(sb->sc.fn_promote_swa_kv_unb, st, (unsigned)n_copy, (unsigned)rt->n_swa_layers, 1,
                    256, 1, 1, sargs) != 0) return -1;
      copied += (uint64_t)n_copy * (uint64_t)rt->n_swa_layers * 2ull * (uint64_t)rt->swa_row_bytes;
    }
  } else if (lane > 0 && accepted > 0 && rt->n_swa_layers > 0) {
    int src_off = lane * depth;
    int row_u4 = rt->swa_row_bytes / 16;
    void* sargs[] = { &rt->d_swa_ring_k_ptrs, &rt->d_swa_ring_v_ptrs,
                      &rt->n_swa_layers, &accepted, &root_pos, &src_off,
                      &rt->swa_kv_mask, &row_u4 };
    if (g4_launch(sb->sc.fn_promote_swa_kv, st, (unsigned)accepted, (unsigned)rt->n_swa_layers, 1,
                  256, 1, 1, sargs) != 0) return -1;
    copied += (uint64_t)accepted * (uint64_t)rt->n_swa_layers * 2ull * (uint64_t)rt->swa_row_bytes;
  }

  if (lane > 0 && accepted > 0 && rt->n_glob_layers > 0) {
    int src_off = lane * depth;
    int row_u4 = rt->glob_row_bytes / 16;
    void* gargs[] = { &sb->d_glob_kv_k_ptrs, &sb->d_glob_kv_v_ptrs,
                      &rt->n_glob_layers, &accepted, &root_pos, &src_off, &row_u4 };
    if (g4_launch(sb->sc.fn_promote_glob_kv, st, (unsigned)accepted, (unsigned)rt->n_glob_layers, 1,
                  128, 1, 1, gargs) != 0) return -1;
    uint64_t g_mult = 0ull;
    for (int gi = 0; gi < rt->n_glob_layers; gi++) {
      const G4LayerDev* L = &rt->layers[rt->glob_layer_map[gi]];
      if (L->kv_v) g_mult += 1ull;
      if (L->kv_k) g_mult += 1ull;
    }
    copied += (uint64_t)accepted * g_mult * (uint64_t)rt->glob_row_bytes;
  }

  if (accepted == 0) {
    if (cuMemcpyHtoDAsync(rt->d_x, sb->h_parent_x, h_bytes, st) != CUDA_SUCCESS ||
        cuMemcpyHtoDAsync(rt->d_x_norm, sb->h_parent_x_norm, h_bytes, st) != CUDA_SUCCESS) {
      return -1;
    }
  } else if (terminal) {
    if (cuMemcpyHtoDAsync(rt->d_x, terminal->h_x, h_bytes, st) != CUDA_SUCCESS ||
        cuMemcpyHtoDAsync(rt->d_x_norm, terminal->h_x_norm, h_bytes, st) != CUDA_SUCCESS) {
      return -1;
    }
  } else if (lane > 0) {
    uint64_t lane_off = (uint64_t)lane * (uint64_t)h_bytes;
    if (cuMemcpyDtoDAsync(rt->d_x, rt->d_x + lane_off, h_bytes, st) != CUDA_SUCCESS ||
        cuMemcpyDtoDAsync(rt->d_x_norm, rt->d_x_norm + lane_off, h_bytes, st) != CUDA_SUCCESS) {
      return -1;
    }
  }

  if (g4_minsky_set_device_state(rt, root_pos + accepted, 0) != 0 ||
      cuStreamSynchronize(st) != CUDA_SUCCESS) return -1;
  sb->promotion_poisoned  = 0;
  sb->batch.step          = 0;
  sb->parent_anchor_valid = 0;
  if (out_copied_bytes) *out_copied_bytes = copied;
  return 0;
}

static inline int g4_suffix_promote_lane(G4SuffixRuntime* sb, G4Runtime* rt, int lane,
                                         uint64_t* out_copied_bytes) {
  if (!sb || lane < 0 || lane >= sb->batch.lanes) return -1;
  int acc = (sb->unbounded_swa_max_lanes > 0) ? sb->written[lane] : sb->batch.step;
  return (acc == sb->batch.step) ? g4_suffix_promote_prefix(sb, rt, lane, acc, NULL, out_copied_bytes) : -1;
}

// Parent Abort / Restore: 0 B KV copied! Restores rt->pos, *rt->d_pos, and parent hidden anchors.
static inline int g4_suffix_abort(G4SuffixRuntime* sb, G4Runtime* rt) {
  if (!sb || !rt || !sb->batch.active || sb->promotion_poisoned) return -1;
  int root_pos = sb->batch.root_pos;
  CUstream st = rt->gc.stream;
  if (sb->parent_anchor_valid && sb->h_parent_x && sb->h_parent_x_norm) {
    size_t h_bytes = (size_t)rt->meta.hp.n_embd * sizeof(float);
    if (cuMemcpyHtoDAsync(rt->d_x, sb->h_parent_x, h_bytes, st) != CUDA_SUCCESS ||
        cuMemcpyHtoDAsync(rt->d_x_norm, sb->h_parent_x_norm, h_bytes, st) != CUDA_SUCCESS) return -1;
  }
  if (g4_minsky_set_device_state(rt, root_pos, 0) != 0 ||
      cuStreamSynchronize(st) != CUDA_SUCCESS) return -1;
  sb->batch.active = 0;
  sb->batch.step = 0;
  sb->parent_anchor_valid = 0;
  return 0;
}
#endif // !LLB_G4_SUFFIX_CPU_ONLY

#endif // LLB_GEMMA4_SUFFIX_BATCH_H
