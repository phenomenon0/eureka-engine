// host/llb_kv_view.h — Via Negativa Universal KV Segment + Portal Visibility View (`LlbKvView`)
// and Monotonic 16-Token Immutable Blackboard (`LlbHogwildBoard`) for Minsky-Omega (W2-1 / W3-1).
//
// Pure C11 header (zero CUDA dependencies; trivially copyable 320-byte POD matching GPU layout).
// Unifies into ONE read-only addressing descriptor (0 B added KV allocation):
//   1. Flat ring / linear KV cache (`kv_cap_mask = 2047` SWA or `0` Global)
//   2. Persistent Paged-SWA-CoW FrameRoot page tables (`LLB_KV_SEG_PAGED`)
//   3. Zero-Alloc `G4SuffixBatch` lane view (`[0, p) || [p + lane*D, p + lane*D + step)`)
//   4. Zero-Prefill Parallel `JOIN` (`P || B_0 || B_1 || ... || B_{k-1} || S_arb`) + Closed-Form `APE`
//   5. `Hogwild!` Live Shared-KV Blackboard (`[Prefix][Immutable 16-Tok Peer Blocks][Private Tail]`)
//   6. `Portal` (arXiv:2612.19499) 1-bit non-LIFO token/page visibility mask
#ifndef LLB_KV_VIEW_H
#define LLB_KV_VIEW_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define LLB_KV_VIEW_MAX_SEGS        16
#define LLB_KV_VIEW_MASK_WORDS       4  // 256 inline visibility bits (256 tok @ shift=0; 4,096 tok @ shift=4!)
#define LLB_KV_HOGWILD_BLOCK_TOK    16  // 16-token immutable commit granularity (matches G4_PAGE_TOK)
#define LLB_KV_HOGWILD_MAX_WORKERS   8
#define LLB_KV_HOGWILD_MAX_BLOCKS   64
#define LLB_KV_HOGWILD_MAX_PEER_SEGS 14 // 1 prefix + 14 peer segs + 1 private tail = 16 (LLB_KV_VIEW_MAX_SEGS)
#define LLB_FRONTIER_MAX_ROWS        8  // unified decode / spec-verify / tree-mask frontier width

// Segment flags (per LlbKvSeg, uint16_t)
enum {
  LLB_KV_SEG_PARALLEL       = (1u << 0), // parallel sibling/peer block -> apply APE T_a
  LLB_KV_SEG_PAGED          = (1u << 1), // phys_base is logical slot resolved via page_table[phys >> 4]
  LLB_KV_SEG_IMMUTABLE_PEER = (1u << 2), // Hogwild! published immutable 16-tok peer block (never re-rotated)
  LLB_KV_SEG_MASKED_OFF     = (1u << 3)  // Portal O(1) whole-segment mute (0.0 attention weight)
};

// View-level flags (LlbKvView.view_flags)
enum {
  LLB_KV_VIEW_KIND_FLAT     = 0u,
  LLB_KV_VIEW_KIND_PAGED    = 1u,
  LLB_KV_VIEW_KIND_SUFFIX   = 2u,
  LLB_KV_VIEW_KIND_JOIN     = 3u,
  LLB_KV_VIEW_KIND_HOGWILD  = 4u,
  LLB_KV_VIEW_KIND_MASK     = 0x0Fu,
  LLB_KV_VIEW_PORTAL_ACTIVE = (1u << 4), // evaluate inline portal_mask[4] shifted by portal_shift (fail-closed!)
  LLB_KV_VIEW_APE_ACTIVE    = (1u << 5), // non-identity APE (ape_temp != 1.0 || ape_log_sink != 0.0)
  LLB_KV_VIEW_INV_QROT      = (1u << 6)  // immutable SWA keys: rotate ONLY Q by R_{-seg.rope_delta} per segment
};

typedef struct {
  int32_t  log_start;   // virtual logical start position [inclusive]
  int32_t  log_end;     // virtual logical end position [exclusive]
  int32_t  phys_base;   // starting physical slot in linear/ring buffer (or logical slot when PAGED)
  uint16_t flags;       // LLB_KV_SEG_* bitflags
  int16_t  rope_delta;  // virtual RoPE offset (virt_start - gen_start) for Inverse Query Rotation
} LlbKvSeg; // EXACTLY 16 bytes!

typedef struct {
  int32_t  n_segs;      // 0..LLB_KV_VIEW_MAX_SEGS
  int32_t  prefix_end;  // shared attention sink boundary p (kpos < p gets +ape_log_sink)
  int32_t  total_len;   // total logical sequence length covered by segments
  int32_t  kv_cap_mask; // (C - 1) for power-of-two SWA ring (e.g. 2047); 0 for linear or paged
  float    ape_temp;    // T_a in (0, 1] for parallel segments (1.0f = exact identity)
  float    ape_log_sink;// ln(alpha_sink) added to kpos < prefix_end (0.0f = exact identity)
  uint32_t view_flags;  // LLB_KV_VIEW_KIND_* | PORTAL_ACTIVE | APE_ACTIVE | INV_QROT
  uint32_t portal_shift;// 0 = 1-bit per token; 4 = 1-bit per 16-tok page (covers 4,096 tok inline!)
  uint64_t portal_mask[LLB_KV_VIEW_MASK_WORDS]; // 256 inline 1-bit visibility bits (1=visible, 0=masked)
  LlbKvSeg segs[LLB_KV_VIEW_MAX_SEGS];          // 16 * 16 = 256 bytes
} LlbKvView; // EXACTLY 320 bytes!

// Ceiling 5.0 Unified Execution Frontier (`88 B`) + Execution Plan (`320 + 88 = 408 B`):
// Unifies B-lane parallel decode, M-token speculative verification, non-linear tree masks,
// and Hogwild! concurrent multi-view execution into ONE fixed-size 408-byte descriptor!
enum {
  LLB_FRONTIER_FLAG_DECODE      = (1u << 0),
  LLB_FRONTIER_FLAG_SPEC_VERIFY = (1u << 1),
  LLB_FRONTIER_FLAG_TREE_MASK   = (1u << 2),
  LLB_FRONTIER_FLAG_INV_QROT    = (1u << 3)
};

typedef struct {
  int32_t  logical_pos[LLB_FRONTIER_MAX_ROWS];   // 32 B: virtual RoPE position per active query row
  int32_t  physical_slot[LLB_FRONTIER_MAX_ROWS]; // 32 B: target KV write slot per active query row
  uint8_t  visible_rows[LLB_FRONTIER_MAX_ROWS];  //  8 B: intra-frontier causal/tree visibility bitmask
  uint8_t  lane_id[LLB_FRONTIER_MAX_ROWS];       //  8 B: agency/worker lane id (0..7)
  uint32_t flags;                                //  4 B: LLB_FRONTIER_FLAG_*
  uint32_t nrows;                                //  4 B: active frontier rows (0..8)
} LlbFrontier; // EXACTLY 88 bytes!

typedef struct {
  LlbKvView   view;     // 320 B
  LlbFrontier frontier; //  88 B
} LlbExecPlan; // EXACTLY 408 bytes!

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(LlbKvSeg) == 16, "LlbKvSeg must be exactly 16 bytes");
_Static_assert(sizeof(LlbKvView) == 320, "LlbKvView must be exactly 320 bytes (<= 320 B budget)");
_Static_assert(sizeof(LlbFrontier) == 88, "LlbFrontier must be exactly 88 bytes");
_Static_assert(sizeof(LlbExecPlan) == 408, "LlbExecPlan must be exactly 408 bytes (320 + 88)");
#endif

// Rebase job descriptor (consumed by g4j_swa_rope_rebase_k_batched)
typedef struct {
  int32_t phys_start;
  int32_t n_toks;
  int32_t delta_pos;
} LlbRebaseJob;

// ---- Validation & Portal Visibility Helpers ---------------------------------

static inline int llb_kv_view_validate(const LlbKvView* v) {
  if (!v) return -1;
  if (v->n_segs < 0 || v->n_segs > LLB_KV_VIEW_MAX_SEGS) return -1;
  if (v->total_len < 0 || v->prefix_end < 0 || v->prefix_end > v->total_len) return -1;
  if (v->kv_cap_mask < 0) return -1;
  if (v->kv_cap_mask > 0 && ((v->kv_cap_mask & (v->kv_cap_mask + 1)) != 0)) return -1;
  if (!isfinite(v->ape_temp) || v->ape_temp <= 0.0f || !isfinite(v->ape_log_sink)) return -1;
  if (v->portal_shift > 12u) return -1;

  if (v->n_segs == 0) {
    return (v->total_len == 0) ? 0 : -1;
  }
  if (v->segs[0].log_start != 0) return -1;
  int32_t expected_start = 0;
  for (int s = 0; s < v->n_segs; s++) {
    const LlbKvSeg* seg = &v->segs[s];
    if (seg->log_start != expected_start) return -1;
    if (seg->log_end <= seg->log_start) return -1;
    if (seg->phys_base < 0) return -1;
    expected_start = seg->log_end;
  }
  return (expected_start == v->total_len) ? 0 : -1;
}

static inline void llb_kv_view_reset_common(LlbKvView* v, uint32_t kind, int32_t kv_cap_mask) {
  memset(v, 0, sizeof *v);
  v->kv_cap_mask = kv_cap_mask;
  v->ape_temp = 1.0f;
  v->ape_log_sink = 0.0f;
  v->view_flags = (kind & LLB_KV_VIEW_KIND_MASK);
  v->portal_shift = 0u;
  for (int i = 0; i < LLB_KV_VIEW_MASK_WORDS; i++) v->portal_mask[i] = ~0ULL;
}

static inline void llb_kv_view_set_ape(LlbKvView* v, float ape_temp, float ape_log_sink) {
  if (!v) return;
  v->ape_temp = ape_temp;
  v->ape_log_sink = ape_log_sink;
  if (ape_temp != 1.0f || ape_log_sink != 0.0f) v->view_flags |= LLB_KV_VIEW_APE_ACTIVE;
  else v->view_flags &= ~LLB_KV_VIEW_APE_ACTIVE;
}

static inline void llb_kv_view_enable_portal(LlbKvView* v, uint32_t portal_shift) {
  if (!v) return;
  v->portal_shift = portal_shift;
  v->view_flags |= LLB_KV_VIEW_PORTAL_ACTIVE;
  for (int i = 0; i < LLB_KV_VIEW_MASK_WORDS; i++) v->portal_mask[i] = ~0ULL;
}

// Set visibility bit (visible=1 or masked=0) for logical range [log_lo, log_hi)
static inline int llb_kv_view_portal_set_range(LlbKvView* v, int32_t log_lo, int32_t log_hi, int visible) {
  if (!v || log_lo < 0 || log_hi < log_lo || v->portal_shift > 12u) return -1;
  v->view_flags |= LLB_KV_VIEW_PORTAL_ACTIVE;
  if (log_lo == log_hi) return 0;
  uint32_t b_lo = (uint32_t)log_lo >> v->portal_shift;
  uint32_t b_hi = (uint32_t)(log_hi - 1) >> v->portal_shift;
  if (b_hi >= (uint32_t)(LLB_KV_VIEW_MASK_WORDS * 64)) return -1;
  for (uint32_t b = b_lo; b <= b_hi; b++) {
    uint32_t w = b >> 6;
    uint64_t bit = 1ULL << (b & 63u);
    if (visible) v->portal_mask[w] |= bit;
    else         v->portal_mask[w] &= ~bit;
  }
  return 0;
}

static inline int llb_frontier_validate(const LlbFrontier* f) {
  if (!f || f->nrows > LLB_FRONTIER_MAX_ROWS) return -1;
  uint32_t row_mask_limit = (f->nrows == 0u) ? 0u : ((1u << f->nrows) - 1u);
  for (uint32_t r = 0u; r < f->nrows; r++) {
    if (f->logical_pos[r] < 0 || f->physical_slot[r] < 0) return -1;
    if (f->lane_id[r] >= LLB_KV_HOGWILD_MAX_WORKERS) return -1;
    if (((uint32_t)f->visible_rows[r] & ~row_mask_limit) != 0u) return -1;
  }
  return 0;
}

static inline int llb_exec_plan_validate(const LlbExecPlan* p) {
  if (!p) return -1;
  if (llb_kv_view_validate(&p->view) != 0) return -1;
  if (llb_frontier_validate(&p->frontier) != 0) return -1;
  return 0;
}

static inline int llb_kv_view_portal_is_visible(const LlbKvView* v, int32_t kpos) {
  if (!v || kpos < 0) return 0;
  if ((v->view_flags & LLB_KV_VIEW_PORTAL_ACTIVE) == 0u) return 1;
  uint32_t b = (uint32_t)kpos >> v->portal_shift;
  // Fail-closed: positions outside the 256-bit inline Portal coverage are strictly invisible!
  if (b >= (uint32_t)(LLB_KV_VIEW_MASK_WORDS * 64)) return 0;
  return (int)((v->portal_mask[b >> 6] >> (b & 63u)) & 1ULL);
}

// Universal O(n_segs <= 16) logical-to-physical resolver (matches GPU g4j_resolve_view identically!)
// Returns physical slot (>= 0), or -1 if out of bounds or fail-closed (e.g. PAGED with page_table == NULL).
// Sets *out_is_parallel (0/1) and *out_visible (0/1) when non-NULL.
static inline int32_t llb_kv_view_resolve(
    const LlbKvView* v, int32_t kpos, const int32_t* page_table,
    int* out_is_parallel, int* out_visible) {
  if (!v || kpos < 0 || kpos >= v->total_len) {
    if (out_is_parallel) *out_is_parallel = 0;
    if (out_visible) *out_visible = 0;
    return -1;
  }
  int portal_vis = llb_kv_view_portal_is_visible(v, kpos);
  for (int s = 0; s < v->n_segs; s++) {
    const LlbKvSeg* seg = &v->segs[s];
    if (kpos >= seg->log_start && kpos < seg->log_end) {
      int seg_vis = ((seg->flags & LLB_KV_SEG_MASKED_OFF) == 0u) ? 1 : 0;
      if (out_is_parallel) *out_is_parallel = ((seg->flags & LLB_KV_SEG_PARALLEL) != 0u) ? 1 : 0;
      int32_t phys = seg->phys_base + (kpos - seg->log_start);
      if ((seg->flags & LLB_KV_SEG_PAGED) != 0u) {
        if (page_table == NULL) {
          // Fail-closed: NEVER fall through to flat indexing when a PAGED segment lacks a page table!
          if (out_visible) *out_visible = 0;
          return -1;
        }
        if (out_visible) *out_visible = (portal_vis && seg_vis) ? 1 : 0;
        int32_t lpage = phys >> 4;
        int32_t off   = phys & 15;
        return (page_table[lpage] << 4) | off;
      }
      if (out_visible) *out_visible = (portal_vis && seg_vis) ? 1 : 0;
      return (v->kv_cap_mask > 0) ? (phys & v->kv_cap_mask) : phys;
    }
  }
  if (out_is_parallel) *out_is_parallel = 0;
  if (out_visible) *out_visible = 0;
  return -1;
}

// ---- Unified View Builders (5 Modes -> 1 LlbKvView!) ------------------------

// 1. Flat Ring (SWA) or Linear (Global)
static inline int llb_kv_view_init_flat(LlbKvView* v, int32_t len, int32_t kv_cap_mask) {
  if (!v || len < 0) return -1;
  llb_kv_view_reset_common(v, LLB_KV_VIEW_KIND_FLAT, kv_cap_mask);
  v->prefix_end = len;
  v->total_len = len;
  if (len > 0) {
    v->n_segs = 1;
    v->segs[0].log_start = 0;
    v->segs[0].log_end = len;
    v->segs[0].phys_base = 0;
    v->segs[0].flags = 0u;
  }
  return llb_kv_view_validate(v);
}

// 2. Paged FrameRoot View (16-token pages via external page_table)
static inline int llb_kv_view_init_paged(LlbKvView* v, int32_t len) {
  if (!v || len < 0) return -1;
  llb_kv_view_reset_common(v, LLB_KV_VIEW_KIND_PAGED, 0);
  v->portal_shift = 4u; // 16-token page granularity
  v->prefix_end = len;
  v->total_len = len;
  if (len > 0) {
    v->n_segs = 1;
    v->segs[0].log_start = 0;
    v->segs[0].log_end = len;
    v->segs[0].phys_base = 0;
    v->segs[0].flags = LLB_KV_SEG_PAGED;
  }
  return llb_kv_view_validate(v);
}

// 3. G4SuffixBatch Lane View (exact match to g4_suffix_slot!)
static inline int llb_kv_view_init_suffix_lane(
    LlbKvView* v, int32_t root_pos, int32_t depth, int32_t lane, int32_t step, int32_t kv_cap_mask) {
  if (!v || root_pos < 0 || depth <= 0 || lane < 0 || step < 0 || step > depth) return -1;
  llb_kv_view_reset_common(v, LLB_KV_VIEW_KIND_SUFFIX, kv_cap_mask);
  v->prefix_end = root_pos;
  v->total_len = root_pos + step;
  int ns = 0;
  if (root_pos > 0) {
    v->segs[ns].log_start = 0;
    v->segs[ns].log_end = root_pos;
    v->segs[ns].phys_base = 0;
    v->segs[ns].flags = 0u;
    ns++;
  }
  if (step > 0) {
    v->segs[ns].log_start = root_pos;
    v->segs[ns].log_end = root_pos + step;
    v->segs[ns].phys_base = root_pos + lane * depth;
    v->segs[ns].flags = 0u;
    ns++;
  }
  v->n_segs = ns;
  return llb_kv_view_validate(v);
}

// 4. Zero-Prefill Parallel JOIN (P || B_0 || B_1 || ... || B_{k-1} [|| S_arb]) + Closed-Form APE
//    Also outputs the exact SWA SO(2) rebase jobs for branches with delta_pos != 0!
static inline int llb_kv_view_init_join(
    LlbKvView* v, int32_t prefix_len, int n_branches,
    const int32_t* branch_phys_bases, const int32_t* branch_lens,
    int32_t arb_phys_base, int32_t arb_len,
    int32_t kv_cap_mask, float ape_temp, float ape_log_sink,
    LlbRebaseJob* out_rebase_jobs, int* out_n_rebase_jobs) {
  if (!v || prefix_len < 0 || n_branches < 1 || !branch_phys_bases || !branch_lens || arb_len < 0) return -1;
  int max_needed = (prefix_len > 0 ? 1 : 0) + n_branches + (arb_len > 0 ? 1 : 0);
  if (max_needed > LLB_KV_VIEW_MAX_SEGS) return -1;

  llb_kv_view_reset_common(v, LLB_KV_VIEW_KIND_JOIN, kv_cap_mask);
  llb_kv_view_set_ape(v, ape_temp, ape_log_sink);
  v->prefix_end = prefix_len;

  int ns = 0;
  int nj = 0;
  int32_t cur_log = 0;

  if (prefix_len > 0) {
    v->segs[ns].log_start = 0;
    v->segs[ns].log_end = prefix_len;
    v->segs[ns].phys_base = 0;
    v->segs[ns].flags = 0u;
    ns++;
    cur_log = prefix_len;
  }

  for (int b = 0; b < n_branches; b++) {
    int32_t blen = branch_lens[b];
    if (blen < 0 || branch_phys_bases[b] < 0) return -1;
    if (blen == 0) continue;
    int32_t delta = cur_log - prefix_len; // branch b was generated starting at logical pos prefix_len!
    if (delta < -32768 || delta > 32767) return -1;
    v->segs[ns].log_start  = cur_log;
    v->segs[ns].log_end    = cur_log + blen;
    v->segs[ns].phys_base  = branch_phys_bases[b];
    v->segs[ns].flags      = (uint16_t)LLB_KV_SEG_PARALLEL;
    v->segs[ns].rope_delta = (int16_t)delta;
    ns++;
    if (delta != 0 && out_rebase_jobs != NULL) {
      out_rebase_jobs[nj].phys_start = branch_phys_bases[b];
      out_rebase_jobs[nj].n_toks     = blen;
      out_rebase_jobs[nj].delta_pos  = delta;
      nj++;
    }
    cur_log += blen;
  }

  if (arb_len > 0) {
    if (arb_phys_base < 0) return -1;
    v->segs[ns].log_start  = cur_log;
    v->segs[ns].log_end    = cur_log + arb_len;
    v->segs[ns].phys_base  = arb_phys_base;
    v->segs[ns].flags      = 0u; // arbiter's own causal tail uses T = 1.0!
    v->segs[ns].rope_delta = 0;
    ns++;
    cur_log += arb_len;
  }

  if (out_rebase_jobs == NULL) {
    v->view_flags |= LLB_KV_VIEW_INV_QROT; // immutable SWA keys: consumer uses R_{-delta} Q!
  }

  v->n_segs = ns;
  v->total_len = cur_log;
  if (out_n_rebase_jobs) *out_n_rebase_jobs = nj;
  return llb_kv_view_validate(v);
}

// 4b. Immutable Multi-View JOIN Builder (explicit per-branch generation positions, 0 B SWA writes!)
//     Allows concurrent agencies to view the EXACT SAME immutable SWA pages at distinct virtual offsets!
static inline int llb_kv_view_init_join_immutable(
    LlbKvView* v, int32_t prefix_len, int n_branches,
    const int32_t* branch_phys_bases, const int32_t* branch_lens,
    const int32_t* branch_gen_positions,
    int32_t arb_phys_base, int32_t arb_len,
    int32_t kv_cap_mask, float ape_temp, float ape_log_sink) {
  if (!v || prefix_len < 0 || n_branches < 1 || !branch_phys_bases || !branch_lens || arb_len < 0) return -1;
  int max_needed = (prefix_len > 0 ? 1 : 0) + n_branches + (arb_len > 0 ? 1 : 0);
  if (max_needed > LLB_KV_VIEW_MAX_SEGS) return -1;

  llb_kv_view_reset_common(v, LLB_KV_VIEW_KIND_JOIN, kv_cap_mask);
  llb_kv_view_set_ape(v, ape_temp, ape_log_sink);
  v->view_flags |= LLB_KV_VIEW_INV_QROT;
  v->prefix_end = prefix_len;

  int ns = 0;
  int32_t cur_log = 0;
  if (prefix_len > 0) {
    v->segs[ns].log_start  = 0;
    v->segs[ns].log_end    = prefix_len;
    v->segs[ns].phys_base  = 0;
    v->segs[ns].flags      = 0u;
    v->segs[ns].rope_delta = 0;
    ns++;
    cur_log = prefix_len;
  }

  for (int b = 0; b < n_branches; b++) {
    int32_t blen = branch_lens[b];
    if (blen < 0 || branch_phys_bases[b] < 0) return -1;
    if (blen == 0) continue;
    int32_t gen_pos = branch_gen_positions ? branch_gen_positions[b] : prefix_len;
    if (gen_pos < 0) return -1;
    int32_t delta = cur_log - gen_pos;
    if (delta < -32768 || delta > 32767) return -1;
    v->segs[ns].log_start  = cur_log;
    v->segs[ns].log_end    = cur_log + blen;
    v->segs[ns].phys_base  = branch_phys_bases[b];
    v->segs[ns].flags      = (uint16_t)LLB_KV_SEG_PARALLEL;
    v->segs[ns].rope_delta = (int16_t)delta;
    ns++;
    cur_log += blen;
  }

  if (arb_len > 0) {
    if (arb_phys_base < 0) return -1;
    v->segs[ns].log_start  = cur_log;
    v->segs[ns].log_end    = cur_log + arb_len;
    v->segs[ns].phys_base  = arb_phys_base;
    v->segs[ns].flags      = 0u;
    v->segs[ns].rope_delta = 0;
    ns++;
    cur_log += arb_len;
  }

  v->n_segs = ns;
  v->total_len = cur_log;
  return llb_kv_view_validate(v);
}

// ---- 5. Hogwild! Monotonic 16-Token Immutable Blackboard --------------------

typedef struct {
  int32_t  virt_pos;     // permanent monotonic virtual start position (assigned ONCE at publish!)
  int32_t  len;          // always LLB_KV_HOGWILD_BLOCK_TOK (16)
  int32_t  phys_base;    // physical slot base where the 16 tokens live
  int32_t  owner_worker; // worker id [0..n_workers-1]
  int32_t  gen_log_pos;  // virtual pos at which block was generated (delta = virt_pos - gen_log_pos)
  int32_t  delta_pos;    // ONE-TIME SO(2) SWA rotation applied at publish
  uint32_t epoch;        // monotonic commit sequence number
  uint32_t rotate_count; // INVARIANT: 1 if delta_pos != 0 else 0; NEVER > 1!
} LlbHogwildBlock;

typedef struct {
  int32_t  prefix_len;
  int32_t  n_workers;
  int32_t  lane_depth;
  int32_t  kv_cap_mask;
  int32_t  committed_toks;  // monotonic sum of published block lengths
  int32_t  n_blocks;
  int32_t  peer_seg_count;  // coalesced non-contiguous peer segment count (strictly <= 14!)
  uint32_t published_epoch; // host publish sequence number (bumped on publish)
  uint32_t ready_epoch;     // GPU-fenced visibility watermark (readers ONLY see blk->epoch <= ready_epoch!)

  // Per-worker private staging state (never readable by peers until full 16-tok commit + ready fence!)
  int32_t  worker_lane_base[LLB_KV_HOGWILD_MAX_WORKERS];     // physical base of worker's lane
  int32_t  worker_written_toks[LLB_KV_HOGWILD_MAX_WORKERS];  // total committed+private toks written in lane
  int32_t  worker_priv_len[LLB_KV_HOGWILD_MAX_WORKERS];      // 0..16 uncommitted private tokens
  int32_t  worker_priv_phys[LLB_KV_HOGWILD_MAX_WORKERS];     // physical start of current private block
  int32_t  worker_priv_gen_pos[LLB_KV_HOGWILD_MAX_WORKERS];  // logical start pos of current private block
  int32_t  worker_snap_blocks[LLB_KV_HOGWILD_MAX_WORKERS];   // snapshot of ready blocks at start of private block

  LlbHogwildBlock blocks[LLB_KV_HOGWILD_MAX_BLOCKS];
} LlbHogwildBoard;

static inline int32_t llb_hogwild_ready_block_count(const LlbHogwildBoard* b) {
  if (!b) return 0;
  int32_t n = 0;
  while (n < b->n_blocks && b->blocks[n].epoch <= b->ready_epoch) n++;
  return n;
}

// Advance GPU publication fence (MUST only be called after GPU KV writes/rebases complete!)
static inline int llb_hogwild_mark_ready(LlbHogwildBoard* b, uint32_t ready_epoch) {
  if (!b || ready_epoch > b->published_epoch) return -1;
  if (ready_epoch > b->ready_epoch) b->ready_epoch = ready_epoch;
  return 0;
}

static inline int llb_hogwild_init(
    LlbHogwildBoard* b, int32_t prefix_len, int32_t n_workers, int32_t lane_depth, int32_t kv_cap_mask) {
  if (!b || prefix_len < 0 || n_workers < 1 || n_workers > LLB_KV_HOGWILD_MAX_WORKERS || lane_depth < LLB_KV_HOGWILD_BLOCK_TOK) {
    return -1;
  }
  if (kv_cap_mask < 0) return -1;
  if (kv_cap_mask > 0 && ((kv_cap_mask & (kv_cap_mask + 1)) != 0)) return -1;
  // Physical slot disjointness invariant (Astra Round 3A §4A):
  //   Live shared prefix [0, prefix_len) + n_workers private/published lanes [prefix_len, prefix_len + n_workers*lane_depth)
  //   MUST NEVER wrap onto each other modulo (kv_cap_mask + 1) or overflow int32!
  int64_t total_phys_span = (int64_t)prefix_len + (int64_t)n_workers * (int64_t)lane_depth;
  if (total_phys_span > (int64_t)INT32_MAX) return -1;
  if (kv_cap_mask > 0 && total_phys_span > (int64_t)kv_cap_mask + 1LL) return -1;
  memset(b, 0, sizeof *b);
  b->prefix_len = prefix_len;
  b->n_workers = n_workers;
  b->lane_depth = lane_depth;
  b->kv_cap_mask = kv_cap_mask;
  for (int w = 0; w < n_workers; w++) {
    b->worker_lane_base[w] = prefix_len + w * lane_depth;
    b->worker_priv_phys[w] = b->worker_lane_base[w];
    b->worker_priv_gen_pos[w] = prefix_len;
    b->worker_snap_blocks[w] = 0;
  }
  return 0;
}

// Advance worker `w` by 1 private token; returns physical write slot and virtual RoPE pos!
// Fails closed if worker has reached 16 uncommitted tokens (must publish first) or exceeds lane_depth.
static inline int llb_hogwild_worker_alloc_token(
    LlbHogwildBoard* b, int worker, int32_t* out_phys_slot, int32_t* out_virt_pos) {
  if (!b || worker < 0 || worker >= b->n_workers) return -1;
  if (b->worker_priv_len[worker] >= LLB_KV_HOGWILD_BLOCK_TOK) return -1;
  if (b->worker_written_toks[worker] >= b->lane_depth) return -1;

  // At the start of a fresh 16-token block, snapshot ALL currently GPU-READY blocks!
  if (b->worker_priv_len[worker] == 0) {
    int32_t n_ready = llb_hogwild_ready_block_count(b);
    b->worker_snap_blocks[worker]  = n_ready;
    b->worker_priv_gen_pos[worker] = b->prefix_len + n_ready * LLB_KV_HOGWILD_BLOCK_TOK;
    b->worker_priv_phys[worker]    = b->worker_lane_base[worker] + b->worker_written_toks[worker];
  }

  int32_t phys = b->worker_priv_phys[worker] + b->worker_priv_len[worker];
  int32_t vpos = b->worker_priv_gen_pos[worker] + b->worker_priv_len[worker];
  b->worker_priv_len[worker]++;
  b->worker_written_toks[worker]++;

  if (out_phys_slot) *out_phys_slot = (b->kv_cap_mask > 0) ? (phys & b->kv_cap_mask) : phys;
  if (out_virt_pos)  *out_virt_pos  = vpos;
  return 0;
}

static inline int llb_hogwild_publish_impl(
    LlbHogwildBoard* b, int worker, int immutable_qrot,
    LlbRebaseJob* out_rebase_job, int* out_needs_rebase) {
  if (!b || worker < 0 || worker >= b->n_workers) return -1;
  if (b->worker_priv_len[worker] != LLB_KV_HOGWILD_BLOCK_TOK) return -1; // strictly full 16-tok blocks!
  if (b->n_blocks >= LLB_KV_HOGWILD_MAX_BLOCKS) return -1;

  int32_t virt_pos = b->prefix_len + b->committed_toks;
  int32_t phys_base = b->worker_priv_phys[worker];
  int32_t gen_pos   = b->worker_priv_gen_pos[worker];
  int32_t delta_pos = virt_pos - gen_pos;
  if (delta_pos < -32768 || delta_pos > 32767) return -1;

  // Enforce explicit 14-segment peer cap BEFORE mutating board state (prevents late view overflow!)
  int coalesces = 0;
  if (b->n_blocks > 0) {
    const LlbHogwildBlock* prev = &b->blocks[b->n_blocks - 1];
    if (prev->phys_base + prev->len == phys_base && prev->delta_pos == delta_pos) {
      coalesces = 1;
    }
  }
  int32_t next_peer_segs = b->peer_seg_count + (coalesces ? 0 : 1);
  if (next_peer_segs > LLB_KV_HOGWILD_MAX_PEER_SEGS) return -1;

  LlbHogwildBlock* blk = &b->blocks[b->n_blocks++];
  blk->virt_pos     = virt_pos;
  blk->len          = LLB_KV_HOGWILD_BLOCK_TOK;
  blk->phys_base    = phys_base;
  blk->owner_worker = worker;
  blk->gen_log_pos  = gen_pos;
  blk->delta_pos    = delta_pos;
  blk->epoch        = ++b->published_epoch;
  blk->rotate_count = (!immutable_qrot && delta_pos != 0) ? 1u : 0u;

  b->peer_seg_count = next_peer_segs;
  b->committed_toks += LLB_KV_HOGWILD_BLOCK_TOK;
  b->worker_priv_len[worker] = 0;

  if (out_needs_rebase) *out_needs_rebase = (!immutable_qrot && delta_pos != 0) ? 1 : 0;
  if (out_rebase_job) {
    out_rebase_job->phys_start = blk->phys_base;
    out_rebase_job->n_toks     = blk->len;
    out_rebase_job->delta_pos  = immutable_qrot ? 0 : blk->delta_pos;
  }
  return 0;
}

// Publish worker `w`'s completed 16-token immutable block (emits ONE-TIME SO(2) SWA rebase job if delta != 0).
// Visibility to peer workers remains gated until `llb_hogwild_mark_ready(b, b->published_epoch)`!
static inline int llb_hogwild_publish_block(
    LlbHogwildBoard* b, int worker, LlbRebaseJob* out_rebase_job, int* out_needs_rebase) {
  return llb_hogwild_publish_impl(b, worker, 0, out_rebase_job, out_needs_rebase);
}

// Publish worker `w`'s completed 16-token block in IMMUTABLE Inverse-Query-Rotation mode
// (0 B SWA key writes, 0 rebase launches, rotate_count == 0; gated by ready_epoch GPU fence!).
static inline int llb_hogwild_publish_block_immutable(LlbHogwildBoard* b, int worker) {
  return llb_hogwild_publish_impl(b, worker, 1, NULL, NULL);
}

// Transactional multi-worker publish batch (Astra Round 3A §4A):
// stages all publications on a local copy so a failure on worker k leaves *b 100% untouched!
static inline int llb_hogwild_publish_batch(
    LlbHogwildBoard* b, uint32_t worker_mask, int immutable_qrot,
    LlbRebaseJob* out_jobs, int* out_n_jobs, uint32_t* out_target_epoch) {
  if (!b) return -1;
  LlbHogwildBoard staged = *b;
  int nj = 0;
  for (int w = 0; w < staged.n_workers; w++) {
    if (((worker_mask >> (unsigned)w) & 1u) == 0u) continue;
    LlbRebaseJob job;
    int needs_rb = 0;
    if (llb_hogwild_publish_impl(&staged, w, immutable_qrot, &job, &needs_rb) != 0) return -1;
    if (needs_rb && out_jobs != NULL) out_jobs[nj++] = job;
  }
  *b = staged;
  if (out_n_jobs) *out_n_jobs = nj;
  if (out_target_epoch) *out_target_epoch = staged.published_epoch;
  return 0;
}

// Compile worker `w`'s immutable LlbKvView (320 B):
//   [0, prefix_len) || [GPU-Ready Blocks 0 .. n_vis-1 (coalesced)] || [My Private Tail 0 .. priv_len)
// Guarantees ZERO partial-block reads, ZERO unready-epoch visibility, and <= 16 segments!
static inline int llb_hogwild_build_worker_view_ex(
    const LlbHogwildBoard* b, int worker, float ape_temp, float ape_log_sink,
    int use_inv_qrot, LlbKvView* out) {
  if (!b || !out || worker < 0 || worker >= b->n_workers) return -1;
  llb_kv_view_reset_common(out, LLB_KV_VIEW_KIND_HOGWILD, b->kv_cap_mask);
  llb_kv_view_set_ape(out, ape_temp, ape_log_sink);
  if (use_inv_qrot) out->view_flags |= LLB_KV_VIEW_INV_QROT;
  out->prefix_end = b->prefix_len;

  int ns = 0;
  int32_t cur_log = 0;
  if (b->prefix_len > 0) {
    out->segs[ns].log_start  = 0;
    out->segs[ns].log_end    = b->prefix_len;
    out->segs[ns].phys_base  = 0;
    out->segs[ns].flags      = 0u;
    out->segs[ns].rope_delta = 0;
    ns++;
    cur_log = b->prefix_len;
  }

  // Strictly fence on ready_epoch: readers NEVER observe published blocks with epoch > ready_epoch!
  int32_t n_ready = llb_hogwild_ready_block_count(b);
  int32_t n_vis_blocks = (b->worker_priv_len[worker] == 0) ? n_ready : b->worker_snap_blocks[worker];
  if (n_vis_blocks > n_ready) n_vis_blocks = n_ready;
  for (int32_t i = 0; i < n_vis_blocks; i++) {
    const LlbHogwildBlock* blk = &b->blocks[i];
    if (blk->epoch > b->ready_epoch) return -1;
    if (blk->virt_pos != cur_log) return -1; // invariant check: monotonic contiguous!
    uint16_t fl = (uint16_t)(LLB_KV_SEG_PARALLEL | LLB_KV_SEG_IMMUTABLE_PEER);
    int16_t rdelta = use_inv_qrot ? (int16_t)blk->delta_pos : (int16_t)0;
    // Coalesce with previous segment iff physically, flag-wise, AND rope_delta contiguous!
    if (ns > 0 && out->segs[ns - 1].flags == fl && out->segs[ns - 1].rope_delta == rdelta &&
        out->segs[ns - 1].phys_base + (out->segs[ns - 1].log_end - out->segs[ns - 1].log_start) == blk->phys_base) {
      out->segs[ns - 1].log_end += blk->len;
    } else {
      if (ns >= LLB_KV_VIEW_MAX_SEGS - (b->worker_priv_len[worker] > 0 ? 1 : 0)) return -1;
      out->segs[ns].log_start  = cur_log;
      out->segs[ns].log_end    = cur_log + blk->len;
      out->segs[ns].phys_base  = blk->phys_base;
      out->segs[ns].flags      = fl;
      out->segs[ns].rope_delta = rdelta;
      ns++;
    }
    cur_log += blk->len;
  }

  // Append ONLY this worker's own private active tail (never visible to any other worker!)
  if (b->worker_priv_len[worker] > 0) {
    if (ns >= LLB_KV_VIEW_MAX_SEGS) return -1;
    out->segs[ns].log_start  = cur_log;
    out->segs[ns].log_end    = cur_log + b->worker_priv_len[worker];
    out->segs[ns].phys_base  = b->worker_priv_phys[worker];
    out->segs[ns].flags      = 0u; // worker's own active causal tail uses T = 1.0 & delta = 0!
    out->segs[ns].rope_delta = 0;
    ns++;
    cur_log += b->worker_priv_len[worker];
  }

  out->n_segs = ns;
  out->total_len = cur_log;
  return llb_kv_view_validate(out);
}

static inline int llb_hogwild_build_worker_view(
    const LlbHogwildBoard* b, int worker, float ape_temp, float ape_log_sink, LlbKvView* out) {
  return llb_hogwild_build_worker_view_ex(b, worker, ape_temp, ape_log_sink, 0, out);
}

#ifdef __cplusplus
}
#endif

#endif // LLB_KV_VIEW_H
