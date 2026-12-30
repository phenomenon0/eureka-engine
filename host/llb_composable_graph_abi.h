// host/llb_composable_graph_abi.h — Frozen Composable Op-Graph IR C ABI (North-Star)
// Pure C11 / C23 / C++17 (ObjC++ / Metal compatible), ZERO CUDA/Vulkan/Metal/POSIX includes.
// ZERO global singletons: pass `const LlbComposableGraph*` explicitly per engine.
#ifndef LLB_COMPOSABLE_GRAPH_ABI_H
#define LLB_COMPOSABLE_GRAPH_ABI_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "llb_common_serve_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

#ifndef LLB_CG_MAX_LAYERS
#define LLB_CG_MAX_LAYERS 160
#endif
#ifndef LLB_CG_MAX_VISITS
#define LLB_CG_MAX_VISITS 256
#endif

#define LLB_CG_ABI_VERSION 1u
#define LLB_CG_OP_MASK_ALL ((1u << 18) - 1u)
#define LLB_CG_QMASK_ALL   ((1u << 12) - 1u)

#if defined(__GNUC__) || defined(__clang__)
#define LLB_CG_INLINE       static inline __attribute__((unused))
#define LLB_CG_MAYBE_UNUSED __attribute__((unused))
#else
#define LLB_CG_INLINE       static inline
#define LLB_CG_MAYBE_UNUSED
#endif

#ifdef __cplusplus
#define LLB_CG_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
#else
#define LLB_CG_STATIC_ASSERT(cond, msg) _Static_assert((cond), msg)
#endif

// ---- Exact 18-Bit Composable Op Vocabulary (`used_ops_mask`) ----------------
typedef enum {
  LLB_OP_BIT_EUQ_TRANSCODE_12 = 0,  LLB_OP_BIT_LINEAR_DENSE     = 1,
  LLB_OP_BIT_EMBED_HEAD       = 2,  LLB_OP_BIT_RES_STANDARD     = 3,
  LLB_OP_BIT_RES_HC4          = 4,  LLB_OP_BIT_RES_ATTNRES_LOOP = 5,
  LLB_OP_BIT_ATTN_PAGED       = 6,  LLB_OP_BIT_ATTN_RELPOS_SINK = 7,
  LLB_OP_BIT_ATTN_QSA_INDEXER = 8,  LLB_OP_BIT_SHORTCONV4       = 9,
  LLB_OP_BIT_GDN_RECURRENT    = 10, LLB_OP_BIT_FFN_DENSE        = 11,
  LLB_OP_BIT_MOE_ROUTED       = 12, LLB_OP_BIT_MOE_PAR_SHARED   = 13,
  LLB_OP_BIT_PLE_VRAM         = 14, LLB_OP_BIT_PLE_NVME_LRU     = 15,
  LLB_OP_BIT_SPEC_MTP_BLK     = 16, LLB_OP_BIT_SPEC_SELF_DRAFT  = 17,
  LLB_OP_BIT_COUNT            = 18,
} LlbOpBit;

#define LLB_OP_EUQ_TRANSCODE_12 (1u << LLB_OP_BIT_EUQ_TRANSCODE_12)
#define LLB_OP_LINEAR_DENSE     (1u << LLB_OP_BIT_LINEAR_DENSE)
#define LLB_OP_EMBED_HEAD       (1u << LLB_OP_BIT_EMBED_HEAD)
#define LLB_OP_RES_STANDARD     (1u << LLB_OP_BIT_RES_STANDARD)
#define LLB_OP_RES_HC4          (1u << LLB_OP_BIT_RES_HC4)
#define LLB_OP_RES_ATTNRES_LOOP (1u << LLB_OP_BIT_RES_ATTNRES_LOOP)
#define LLB_OP_ATTN_PAGED       (1u << LLB_OP_BIT_ATTN_PAGED)
#define LLB_OP_ATTN_RELPOS_SINK (1u << LLB_OP_BIT_ATTN_RELPOS_SINK)
#define LLB_OP_ATTN_QSA_INDEXER (1u << LLB_OP_BIT_ATTN_QSA_INDEXER)
#define LLB_OP_SHORTCONV4       (1u << LLB_OP_BIT_SHORTCONV4)
#define LLB_OP_GDN_RECURRENT    (1u << LLB_OP_BIT_GDN_RECURRENT)
#define LLB_OP_FFN_DENSE        (1u << LLB_OP_BIT_FFN_DENSE)
#define LLB_OP_MOE_ROUTED       (1u << LLB_OP_BIT_MOE_ROUTED)
#define LLB_OP_MOE_PAR_SHARED   (1u << LLB_OP_BIT_MOE_PAR_SHARED)
#define LLB_OP_PLE_VRAM         (1u << LLB_OP_BIT_PLE_VRAM)
#define LLB_OP_PLE_NVME_LRU     (1u << LLB_OP_BIT_PLE_NVME_LRU)
#define LLB_OP_SPEC_MTP_BLK     (1u << LLB_OP_BIT_SPEC_MTP_BLK)
#define LLB_OP_SPEC_SELF_DRAFT  (1u << LLB_OP_BIT_SPEC_SELF_DRAFT)
#define LLB_OP_RECURRENT_MASK   (LLB_OP_GDN_RECURRENT | LLB_OP_PLE_NVME_LRU | LLB_OP_SHORTCONV4)

// ---- Exact 12-Bit Active GGUF Quant Mask (`active_quant_mask`) --------------
typedef enum {
  LLB_QMASK_BIT_F32    = 0,  LLB_QMASK_BIT_F16    = 1,  LLB_QMASK_BIT_BF16   = 2,
  LLB_QMASK_BIT_Q4_0   = 3,  LLB_QMASK_BIT_Q5_0   = 4,  LLB_QMASK_BIT_Q5_1   = 5,
  LLB_QMASK_BIT_Q8_0   = 6,  LLB_QMASK_BIT_Q4_K   = 7,  LLB_QMASK_BIT_Q5_K   = 8,
  LLB_QMASK_BIT_Q6_K   = 9,  LLB_QMASK_BIT_IQ4_NL = 10, LLB_QMASK_BIT_IQ4_XS = 11,
  LLB_QMASK_BIT_COUNT  = 12,
} LlbQuantMaskBit;

#define LLB_QMASK_F32    (1u << LLB_QMASK_BIT_F32)
#define LLB_QMASK_F16    (1u << LLB_QMASK_BIT_F16)
#define LLB_QMASK_BF16   (1u << LLB_QMASK_BIT_BF16)
#define LLB_QMASK_Q4_0   (1u << LLB_QMASK_BIT_Q4_0)
#define LLB_QMASK_Q5_0   (1u << LLB_QMASK_BIT_Q5_0)
#define LLB_QMASK_Q5_1   (1u << LLB_QMASK_BIT_Q5_1)
#define LLB_QMASK_Q8_0   (1u << LLB_QMASK_BIT_Q8_0)
#define LLB_QMASK_Q4_K   (1u << LLB_QMASK_BIT_Q4_K)
#define LLB_QMASK_Q5_K   (1u << LLB_QMASK_BIT_Q5_K)
#define LLB_QMASK_Q6_K   (1u << LLB_QMASK_BIT_Q6_K)
#define LLB_QMASK_IQ4_NL (1u << LLB_QMASK_BIT_IQ4_NL)
#define LLB_QMASK_IQ4_XS (1u << LLB_QMASK_BIT_IQ4_XS)

// ---- Orthogonal Per-Layer & Stream Typed Enums ------------------------------
typedef enum { LLB_TMIX_ATTN = 0, LLB_TMIX_GDN = 1 } LlbTokenMixerKind;
typedef enum { LLB_CMIX_DENSE = 0, LLB_CMIX_MOE = 1, LLB_CMIX_PARALLEL_DENSE_MOE = 2 } LlbChannelMixerKind;
typedef enum { LLB_ACT_SILU = 0, LLB_ACT_GELU_TANH = 1, LLB_ACT_SITU = 2 } LlbFfnActKind;
typedef enum { LLB_MOE_GU_SPLIT = 0, LLB_MOE_GU_FUSED_SPLIT = 1 } LlbMoeGuLayout;
typedef enum { LLB_MOE_ROUTER_SOFTMAX = 0, LLB_MOE_ROUTER_SIGMOID_BIAS = 1, LLB_MOE_ROUTER_NORM_SCALE = 2 } LlbMoeRouterKind;
typedef enum { LLB_NORM_PRENORM = 0, LLB_NORM_SANDWICH = 1, LLB_NORM_POST3_SCALE = 2, LLB_NORM_HC4 = 3, LLB_NORM_ATTNRES_LOOP = 4 } LlbNormTopoKind;
typedef enum { LLB_PLE_NONE = 0, LLB_PLE_VRAM = 1, LLB_PLE_NVME_LRU = 2 } LlbPleModeKind;
typedef enum { LLB_STREAM_STD = 0, LLB_STREAM_HC4 = 1, LLB_STREAM_ATTNRES_LOOP = 2 } LlbStreamTopoKind;
typedef enum { LLB_GDN_GATE_SILU = 0, LLB_GDN_GATE_SIGMOID = 1 } LlbGdnOutGateKind;
typedef enum { LLB_VISIT_FLAG_IN_LOOP = (1u << 0), LLB_VISIT_FLAG_IS_SWA = (1u << 1), LLB_VISIT_FLAG_HAS_LOOP_CTRL = (1u << 2) } LlbVisitFlagBit;

typedef enum {
  LLB_ATTN_FLAG_BIT_IS_SWA = 0,                 LLB_ATTN_FLAG_BIT_QK_NORM = 1,
  LLB_ATTN_FLAG_BIT_QKV_BIAS = 2,               LLB_ATTN_FLAG_BIT_K_EQ_V = 3,
  LLB_ATTN_FLAG_BIT_V_UNWEIGHTED_NORM = 4,      LLB_ATTN_FLAG_BIT_TOP_ROPE_FREQS = 5,
  LLB_ATTN_FLAG_BIT_ROPE_PARTIAL = 6,           LLB_ATTN_FLAG_BIT_RELPOS_SINK = 7,
  LLB_ATTN_FLAG_BIT_QSA_SPARSE = 8,             LLB_ATTN_FLAG_BIT_SHORTCONV4_SWA = 9,
  LLB_ATTN_FLAG_BIT_SHORTCONV4_GLOBAL = 10,     LLB_ATTN_FLAG_BIT_OUT_GATE_SIGMOID_PRE_O = 11,
  LLB_ATTN_FLAG_BIT_OUT_GATE_INTERLEAVED_Q = 12,
} LlbAttnFlagBit;

#define LLB_ATTN_FLAG_IS_SWA                 (1u << LLB_ATTN_FLAG_BIT_IS_SWA)
#define LLB_ATTN_FLAG_QK_NORM                (1u << LLB_ATTN_FLAG_BIT_QK_NORM)
#define LLB_ATTN_FLAG_QKV_BIAS               (1u << LLB_ATTN_FLAG_BIT_QKV_BIAS)
#define LLB_ATTN_FLAG_K_EQ_V                 (1u << LLB_ATTN_FLAG_BIT_K_EQ_V)
#define LLB_ATTN_FLAG_V_UNWEIGHTED_NORM      (1u << LLB_ATTN_FLAG_BIT_V_UNWEIGHTED_NORM)
#define LLB_ATTN_FLAG_TOP_ROPE_FREQS         (1u << LLB_ATTN_FLAG_BIT_TOP_ROPE_FREQS)
#define LLB_ATTN_FLAG_ROPE_PARTIAL           (1u << LLB_ATTN_FLAG_BIT_ROPE_PARTIAL)
#define LLB_ATTN_FLAG_RELPOS_SINK            (1u << LLB_ATTN_FLAG_BIT_RELPOS_SINK)
#define LLB_ATTN_FLAG_QSA_SPARSE             (1u << LLB_ATTN_FLAG_BIT_QSA_SPARSE)
#define LLB_ATTN_FLAG_SHORTCONV4_SWA         (1u << LLB_ATTN_FLAG_BIT_SHORTCONV4_SWA)
#define LLB_ATTN_FLAG_SHORTCONV4_GLOBAL      (1u << LLB_ATTN_FLAG_BIT_SHORTCONV4_GLOBAL)
#define LLB_ATTN_FLAG_OUT_GATE_SIGMOID_PRE_O (1u << LLB_ATTN_FLAG_BIT_OUT_GATE_SIGMOID_PRE_O)
#define LLB_ATTN_FLAG_OUT_GATE_INTERLEAVED_Q (1u << LLB_ATTN_FLAG_BIT_OUT_GATE_INTERLEAVED_Q)
#define LLB_ATTN_FLAG_ALL_MASK               ((1u << 13) - 1u)

// ---- Frozen Composable Graph Structs (Layout-Locked via Static Assert) ------
typedef struct {
  uint8_t  token_mixer, gdn_out_gate, gdn_fused_qkvg, channel_mixer;
  uint8_t  ffn_act, moe_gu_layout, moe_router, moe_has_down_scale;
  uint8_t  has_shared_expert, norm_topo, ple_mode, _pad0;
  uint32_t attn_flags;
  uint16_t head_dim, n_head_kv;
  int16_t  kv_donor_layer;
  uint16_t _pad1;
  float    attn_scale;
  uint32_t swa_window, ffn_hidden, moe_ffn_hidden;
} LlbLayerOpSpec;

typedef struct {
  uint16_t phys_layer, visit_idx, loop_iter;
  int16_t  kv_layer_idx, rec_slot_idx;
  uint16_t flags;
} LlbVisitEntry;

typedef struct {
  uint32_t       abi_version, used_ops_mask, active_quant_mask;
  uint16_t       euq_group_size;
  uint8_t        stream_topo, proposer_kind;
  uint16_t       n_phys_layers, n_logical_visits, n_kv_layers, n_rec_slots;
  int32_t        nvme_ple_tensor_idx;
  uint8_t        has_recurrent_state, _pad0[3];
  uint64_t       recurrent_state_bytes;
  float          logit_softcap, embed_scale;
  uint16_t       qsa_compress_ratio, qsa_top_k, rel_bias_extent, loop_gate_rank;
  LlbLayerOpSpec layers[LLB_CG_MAX_LAYERS];
  LlbVisitEntry  visits[LLB_CG_MAX_VISITS];
} LlbComposableGraph;

LLB_CG_STATIC_ASSERT(sizeof(LlbLayerOpSpec) == 40u, "LlbLayerOpSpec ABI size lock");
LLB_CG_STATIC_ASSERT(sizeof(LlbVisitEntry) == 12u, "LlbVisitEntry ABI size lock");
LLB_CG_STATIC_ASSERT(offsetof(LlbComposableGraph, recurrent_state_bytes) == 32u, "recurrent_state_bytes offset lock");
LLB_CG_STATIC_ASSERT(offsetof(LlbComposableGraph, layers) == 56u, "layers[] offset lock");
LLB_CG_STATIC_ASSERT(offsetof(LlbComposableGraph, visits) == 56u + 40u * LLB_CG_MAX_LAYERS, "visits[] offset lock");
LLB_CG_STATIC_ASSERT(sizeof(LlbComposableGraph) == 56u + 40u * LLB_CG_MAX_LAYERS + 12u * LLB_CG_MAX_VISITS, "LlbComposableGraph ABI size lock");

// ---- Pure-C Inline Helpers (Zero Global Singletons, Zero <math.h>) ----------
LLB_CG_INLINE uint32_t llb_cg_ggml_ty_to_qmask(uint32_t ty) {
  switch (ty) {
    case 0u: return LLB_QMASK_F32;   case 1u: return LLB_QMASK_F16;    case 30u: return LLB_QMASK_BF16;
    case 2u: return LLB_QMASK_Q4_0;  case 6u: return LLB_QMASK_Q5_0;   case 7u:  return LLB_QMASK_Q5_1;
    case 8u: return LLB_QMASK_Q8_0;  case 12u: return LLB_QMASK_Q4_K;  case 13u: return LLB_QMASK_Q5_K;
    case 14u: return LLB_QMASK_Q6_K; case 20u: return LLB_QMASK_IQ4_NL; case 23u: return LLB_QMASK_IQ4_XS;
    default: return 0u;
  }
}

LLB_CG_INLINE int llb_cg_graph_has_op(const LlbComposableGraph* g, uint32_t op_bit) {
  return (g != NULL && op_bit != 0u && (g->used_ops_mask & op_bit) == op_bit) ? 1 : 0;
}

LLB_CG_INLINE int llb_cg_graph_validate(const LlbComposableGraph* g) {
  if (!g || g->abi_version != LLB_CG_ABI_VERSION) return -1;
  if ((g->used_ops_mask & ~LLB_CG_OP_MASK_ALL) != 0u || (g->active_quant_mask & ~LLB_CG_QMASK_ALL) != 0u) return -2;
  if ((g->euq_group_size != 64u && g->euq_group_size != 128u) ||
      g->stream_topo > LLB_STREAM_ATTNRES_LOOP || g->proposer_kind > LLB_PROPOSER_KV_BORROW_MTP) return -2;
  if (g->n_phys_layers == 0u || g->n_phys_layers > LLB_CG_MAX_LAYERS ||
      g->n_logical_visits == 0u || g->n_logical_visits > LLB_CG_MAX_VISITS ||
      g->n_logical_visits > LLB_SRV_MAX_LAYERS) return -3;

  uint32_t req = LLB_OP_LINEAR_DENSE | LLB_OP_EMBED_HEAD |
                 (g->stream_topo == LLB_STREAM_HC4 ? LLB_OP_RES_HC4
                  : (g->stream_topo == LLB_STREAM_ATTNRES_LOOP ? LLB_OP_RES_ATTNRES_LOOP : LLB_OP_RES_STANDARD));

  for (uint16_t i = 0; i < g->n_phys_layers; i++) {
    const LlbLayerOpSpec* L = &g->layers[i];
    if (L->token_mixer > LLB_TMIX_GDN || L->gdn_out_gate > LLB_GDN_GATE_SIGMOID ||
        L->channel_mixer > LLB_CMIX_PARALLEL_DENSE_MOE || L->ffn_act > LLB_ACT_SITU ||
        L->moe_gu_layout > LLB_MOE_GU_FUSED_SPLIT || L->moe_router > LLB_MOE_ROUTER_NORM_SCALE ||
        L->norm_topo > LLB_NORM_ATTNRES_LOOP || L->ple_mode > LLB_PLE_NVME_LRU ||
        (L->attn_flags & ~LLB_ATTN_FLAG_ALL_MASK) != 0u) return -4;

    if (L->token_mixer == LLB_TMIX_GDN) {
      if (L->kv_donor_layer != -1) return -4;
      req |= LLB_OP_GDN_RECURRENT;
    } else {
      req |= LLB_OP_ATTN_PAGED;
      if (L->head_dim == 0u || L->kv_donor_layer < -1 || L->kv_donor_layer >= (int16_t)i) return -4;
      if (L->kv_donor_layer >= 0) {
        const LlbLayerOpSpec* D = &g->layers[L->kv_donor_layer];
        if (D->token_mixer != LLB_TMIX_ATTN || D->kv_donor_layer >= 0) return -4;
      } else if (L->n_head_kv == 0u) return -4;
      if (L->attn_flags & LLB_ATTN_FLAG_RELPOS_SINK) req |= LLB_OP_ATTN_RELPOS_SINK;
      if (L->attn_flags & LLB_ATTN_FLAG_QSA_SPARSE)  req |= LLB_OP_ATTN_QSA_INDEXER;
      if (L->attn_flags & (LLB_ATTN_FLAG_SHORTCONV4_SWA | LLB_ATTN_FLAG_SHORTCONV4_GLOBAL)) req |= LLB_OP_SHORTCONV4;
    }
    if (L->channel_mixer == LLB_CMIX_DENSE) req |= LLB_OP_FFN_DENSE;
    else if (L->channel_mixer == LLB_CMIX_MOE) req |= LLB_OP_MOE_ROUTED;
    else req |= (LLB_OP_FFN_DENSE | LLB_OP_MOE_ROUTED | LLB_OP_MOE_PAR_SHARED);
    if (L->has_shared_expert) req |= LLB_OP_MOE_PAR_SHARED;
    if (L->ple_mode == LLB_PLE_VRAM) req |= LLB_OP_PLE_VRAM;
    else if (L->ple_mode == LLB_PLE_NVME_LRU) req |= LLB_OP_PLE_NVME_LRU;
  }

  uint16_t own_kv = 0u, rec_cnt = 0u;
  for (uint16_t v = 0; v < g->n_logical_visits; v++) {
    const LlbVisitEntry* ve = &g->visits[v];
    if (ve->visit_idx != v || ve->phys_layer >= g->n_phys_layers) return -5;
    const LlbLayerOpSpec* L = &g->layers[ve->phys_layer];
    if (L->token_mixer == LLB_TMIX_ATTN) {
      if (ve->kv_layer_idx < 0 || ve->kv_layer_idx >= (int16_t)g->n_kv_layers) return -5;
      if (L->kv_donor_layer < 0) own_kv++;
    } else if (ve->kv_layer_idx != -1) return -5;
    int is_rec = (L->token_mixer == LLB_TMIX_GDN) ||
                 ((L->attn_flags & (LLB_ATTN_FLAG_SHORTCONV4_SWA | LLB_ATTN_FLAG_SHORTCONV4_GLOBAL)) != 0u);
    if (is_rec) {
      if (ve->rec_slot_idx < 0 || ve->rec_slot_idx >= (int16_t)g->n_rec_slots) return -5;
      rec_cnt++;
    } else if (ve->rec_slot_idx != -1) return -5;
  }

  if (own_kv != g->n_kv_layers || rec_cnt != g->n_rec_slots || (g->used_ops_mask & req) != req) return -6;
  uint8_t want_rec = ((g->used_ops_mask & LLB_OP_RECURRENT_MASK) != 0u) ? 1u : 0u;
  if (g->has_recurrent_state != want_rec || (want_rec && g->recurrent_state_bytes == 0ull)) return -6;
  if (g->proposer_kind == LLB_PROPOSER_MTP_HEAD && !(g->used_ops_mask & LLB_OP_SPEC_MTP_BLK)) return -6;
  if ((g->proposer_kind == LLB_PROPOSER_SELF_DRAFT_4L || g->proposer_kind == LLB_PROPOSER_KV_BORROW_MTP) &&
      !(g->used_ops_mask & LLB_OP_SPEC_SELF_DRAFT)) return -6;
  return 0;
}

LLB_CG_INLINE int llb_cg_graph_fill_kv_geom(
    const LlbComposableGraph* g, uint32_t kv_bytes_per_elem, LlbServeKvGeom* out_geom) {
  if (!out_geom || llb_cg_graph_validate(g) != 0 || g->n_logical_visits > LLB_SRV_MAX_LAYERS) return -1;
  if (kv_bytes_per_elem != 0u && kv_bytes_per_elem != 1u && kv_bytes_per_elem != 2u) return -1;
  uint32_t bpe = (kv_bytes_per_elem == 0u) ? 2u : kv_bytes_per_elem;
  out_geom->n_layers = (int)g->n_logical_visits;
  out_geom->n_kv_layers = (int)g->n_kv_layers;
  out_geom->kv_fmt = (kv_bytes_per_elem == 1u) ? LLB_KV_FMT_Q8_36 : LLB_KV_FMT_FP16;
  out_geom->kv_block_tok = LLB_KV_BLOCK_TOK;
  out_geom->k_eq_v_mask = 0ull;
  out_geom->k_eq_v_mask_ext[0] = 0ull;
  out_geom->k_eq_v_mask_ext[1] = 0ull;
  out_geom->has_recurrent_state = (int)g->has_recurrent_state;
  out_geom->recurrent_state_bytes = (size_t)g->recurrent_state_bytes;
  llb_serve_kv_geom_init_hetero(out_geom);
  memset(out_geom->kv_layer_stride, 0, sizeof(out_geom->kv_layer_stride));

  int16_t phys_own_visit[LLB_CG_MAX_LAYERS];
  for (int i = 0; i < LLB_CG_MAX_LAYERS; i++) phys_own_visit[i] = -1;

  uint32_t max_row = 0u;
  int max_hd = 0, max_kv = 0, swa_win = 0, any_moe = 0;
  for (uint16_t v = 0; v < g->n_logical_visits; v++) {
    const LlbVisitEntry* ve = &g->visits[v];
    const LlbLayerOpSpec* L = &g->layers[ve->phys_layer];
    if (L->channel_mixer != LLB_CMIX_DENSE) any_moe = 1;
    if (L->token_mixer == LLB_TMIX_GDN) continue;
    if ((int)L->head_dim > max_hd) max_hd = (int)L->head_dim;
    if ((int)L->n_head_kv > max_kv) max_kv = (int)L->n_head_kv;
    if (L->swa_window > 0u && swa_win == 0) swa_win = (int)L->swa_window;
    if (L->kv_donor_layer >= 0) {
      int16_t dv = phys_own_visit[L->kv_donor_layer];
      if (dv < 0 || dv >= (int16_t)v) return -1;
      out_geom->shared_kv_donor[v] = dv;
      if ((L->attn_flags & LLB_ATTN_FLAG_K_EQ_V) || llb_serve_kv_is_k_eq_v(out_geom, (int)dv)) {
        llb_serve_kv_set_k_eq_v(out_geom, (int)v);
      }
      continue;
    }
    phys_own_visit[ve->phys_layer] = (int16_t)v;
    uint32_t row_b = (kv_bytes_per_elem == 1u)
        ? (uint32_t)llb_serve_kv_row_bytes(LLB_KV_FMT_Q8_36, (int)L->n_head_kv, (int)L->head_dim)
        : (uint32_t)((size_t)L->n_head_kv * (size_t)L->head_dim * (size_t)bpe);
    if (row_b > max_row) max_row = row_b;
    if (L->attn_flags & LLB_ATTN_FLAG_K_EQ_V) {
      out_geom->kv_layer_stride[v] = row_b;
      llb_serve_kv_set_k_eq_v(out_geom, (int)v);
    } else {
      out_geom->kv_layer_stride[v] = 2u * row_b;
    }
  }
  out_geom->max_kv_row_bytes = max_row;
  out_geom->head_dim = out_geom->value_head_dim = max_hd;
  out_geom->n_head_kv = max_kv;
  out_geom->sliding_window = swa_win;
  out_geom->is_moe = any_moe;
  out_geom->bytes_per_block_all_layers = llb_serve_kv_block_bytes_geom(out_geom);
  return llb_serve_kv_geom_validate_hetero(out_geom);
}

LLB_CG_INLINE float llb_cg_fast_sqrtf(float x) {
  if (x <= 0.0f) return 0.0f;
  float r = x > 1.0f ? x * 0.5f : 1.0f;
  for (int i = 0; i < 12; i++) r = 0.5f * (r + x / r);
  return r;
}

#ifdef __cplusplus
}
#endif
#endif // LLB_COMPOSABLE_GRAPH_ABI_H

// ---- Tensor-Driven Graph Builder + HParams Fallback (`llb_common_gguf.h`) ---
#if defined(LLB_COMMON_GGUF_H) && !defined(LLB_CG_GRAPH_FROM_HPARAMS_DEFINED)
#define LLB_CG_GRAPH_FROM_HPARAMS_DEFINED
#ifdef __cplusplus
extern "C" {
#endif

LLB_CG_INLINE const LlbCgTensor* llb_cg_find_blk(const LlbCgMeta* m, int blk, const char* suf) {
  if (!m || !suf) return NULL;
  char nm[96];
  snprintf(nm, sizeof nm, "blk.%d.%s", blk, suf);
  return llb_cg_find(m, nm);
}

LLB_CG_INLINE int llb_cg_graph_build_impl(const LlbCgHParams* hp, const LlbCgMeta* m, LlbComposableGraph* out_g) {
  if (!hp || !out_g) return -1;
  int n_phys = (hp->n_phys_layers > 0) ? hp->n_phys_layers : hp->n_layer;
  if (n_phys <= 0 || n_phys > LLB_CG_MAX_LAYERS) return -1;

  memset(out_g, 0, sizeof(*out_g));
  out_g->abi_version = LLB_CG_ABI_VERSION;
  out_g->active_quant_mask = LLB_CG_QMASK_ALL;
  out_g->euq_group_size = (hp->euq_group_size == 128) ? 128u : 64u;
  out_g->n_phys_layers = (uint16_t)n_phys;
  out_g->nvme_ple_tensor_idx = -1;
  out_g->qsa_compress_ratio = (uint16_t)(hp->qsa_compress_ratio > 0 ? hp->qsa_compress_ratio : 0);
  out_g->qsa_top_k = (uint16_t)(hp->qsa_top_k > 0 ? hp->qsa_top_k : 0);
  out_g->rel_bias_extent = (uint16_t)(hp->rel_bias_extent > 0 ? hp->rel_bias_extent : 0);
  out_g->loop_gate_rank = (uint16_t)(hp->loop_gate_rank > 0 ? hp->loop_gate_rank : 0);

  const LlbCgTensor* top_rope = m ? llb_cg_find(m, "rope_freqs.weight") : NULL;
  uint64_t top_rope_dim = (top_rope && top_rope->nd >= 1) ? top_rope->ne[0] * 2ull : 0ull;
  int has_hc = (hp->hc_streams >= 2) || (m && (llb_cg_find(m, "output_hc_norm.weight") || llb_cg_find_blk(m, 0, "hc_attn_norm.weight")));
  int has_ares = (hp->has_attn_res || hp->loop_count > 1) || (m && llb_cg_find(m, "output_res_query.weight"));
  uint32_t ops = LLB_OP_LINEAR_DENSE | LLB_OP_EMBED_HEAD;
  out_g->stream_topo = has_hc ? LLB_STREAM_HC4 : (has_ares ? LLB_STREAM_ATTNRES_LOOP : LLB_STREAM_STD);
  ops |= has_hc ? LLB_OP_RES_HC4 : (has_ares ? LLB_OP_RES_ATTNRES_LOOP : LLB_OP_RES_STANDARD);

  const LlbCgTensor* ple_t = m ? llb_cg_find(m, "per_layer_token_embd.weight") : NULL;
  int any_ple_conv = 0, any_ple_gate = 0;
  uint64_t ple_conv_rec_b = 0ull;
  for (int i = 0; m && i < n_phys; i++) {
    const LlbCgTensor* pc = llb_cg_find_blk(m, i, "ple_conv1d.weight");
    if (pc) {
      any_ple_conv = 1;
      uint64_t ch = (pc->nd >= 2 && pc->ne[1] > 0) ? pc->ne[1] : (uint64_t)(hp->n_embd > 0 ? hp->n_embd : 2048);
      ple_conv_rec_b += ((16ull * ch * 4ull + 64ull + 63ull) & ~63ull);
    }
    if (llb_cg_find_blk(m, i, "inp_gate.weight")) any_ple_gate = 1;
  }
  int ple_is_nvme = m ? (ple_t && (any_ple_conv || ple_t->bytes > (4ull << 30) ||
                         (ple_t->bytes > (2ull << 30) && !llb_cg_find(m, "per_layer_model_proj.weight")))) : (hp->has_nvme_ple != 0);
  int ple_is_vram = m ? (ple_t && !ple_is_nvme) : (!hp->has_nvme_ple && hp->ple_dim > 0);
  int is_gdn_m = llb_cg_is_gdn_model(hp);
  float softcap = (hp->logit_softcap > 0.0f) ? hp->logit_softcap : hp->final_logit_softcapping;
  int has_ls = (hp->logit_scale > 0.0f && hp->logit_scale != 1.0f);
  int hp_post3 = (out_g->stream_topo == LLB_STREAM_STD && !is_gdn_m &&
                  ((hp->hd_swa > 0 && hp->hd_full > hp->hd_swa) || hp->shared_kv_layers > 0 ||
                   hp->has_parallel_dense_moe || ple_is_vram || hp->attn_scale == 1.0f));
  int hp_sand = (out_g->stream_topo == LLB_STREAM_STD && !hp_post3 && !is_gdn_m && hp->has_swa_pattern && softcap > 0.0f);
  int is_situ = (hp->has_shortconv4 && hp->rel_bias_extent > 0);
  int own_lim = (hp->shared_kv_layers > 0 && hp->shared_kv_layers < n_phys) ? (n_phys - hp->shared_kv_layers) : n_phys;
  int last_swa = -1, last_glob = -1, any_gdn = 0, any_swa = 0, any_keqv = 0, any_donor = 0, any_post3 = 0, any_sand = 0;

  for (int i = 0; i < n_phys; i++) {
    LlbLayerOpSpec* L = &out_g->layers[i];
    int is_swa = (hp->has_swa_pattern && hp->is_swa[i]) ? 1 : 0;
    if (is_swa && hp->sliding_window > 0) any_swa = 1;
    L->kv_donor_layer = -1;
    int pf1 = m ? (llb_cg_find_blk(m, i, "post_ffw_norm_1.weight") || llb_cg_find_blk(m, i, "layer_output_scale.weight")) : hp_post3;
    int snd = m ? (llb_cg_find_blk(m, i, "post_attention_norm.weight") && llb_cg_find_blk(m, i, "post_ffw_norm.weight")) : hp_sand;
    L->norm_topo = (out_g->stream_topo == LLB_STREAM_HC4 || llb_cg_find_blk(m, i, "hc_attn_norm.weight")) ? LLB_NORM_HC4
                   : ((out_g->stream_topo == LLB_STREAM_ATTNRES_LOOP || llb_cg_find_blk(m, i, "ffn_res_query.weight")) ? LLB_NORM_ATTNRES_LOOP
                      : (pf1 ? LLB_NORM_POST3_SCALE : (snd ? LLB_NORM_SANDWICH : LLB_NORM_PRENORM)));
    any_post3 |= (L->norm_topo == LLB_NORM_POST3_SCALE);
    any_sand |= (L->norm_topo == LLB_NORM_SANDWICH);

    if (m ? (llb_cg_find_blk(m, i, "ssm_conv1d.weight") || llb_cg_find_blk(m, i, "ssm_a")) : (is_gdn_m && llb_cg_is_gdn_layer(hp, i))) {
      any_gdn = 1; L->token_mixer = LLB_TMIX_GDN; ops |= LLB_OP_GDN_RECURRENT;
      L->gdn_fused_qkvg = m ? (llb_cg_find_blk(m, i, "attn_qkv_gate.weight") ? 1u : 0u) : (hp->hc_streams >= 2 ? 1u : 0u);
      L->gdn_out_gate = hp->gdn_out_gate_sigmoid ? LLB_GDN_GATE_SIGMOID
                        : (hp->gdn_out_gate_silu ? LLB_GDN_GATE_SILU : (L->gdn_fused_qkvg ? LLB_GDN_GATE_SIGMOID : LLB_GDN_GATE_SILU));
    } else {
      L->token_mixer = LLB_TMIX_ATTN; ops |= LLB_OP_ATTN_PAGED;
      const LlbCgTensor *tq = llb_cg_find_blk(m, i, "attn_q.weight"), *tk = llb_cg_find_blk(m, i, "attn_k.weight"),
                        *tv = llb_cg_find_blk(m, i, "attn_v.weight"), *to = llb_cg_find_blk(m, i, "attn_output.weight"),
                        *tqn = llb_cg_find_blk(m, i, "attn_q_norm.weight");
      int hd = (tqn && tqn->nd >= 1 && tqn->ne[0] > 0) ? (int)tqn->ne[0]
               : ((is_swa && hp->hd_swa > 0) ? hp->hd_swa : (hp->hd_full > 0 ? hp->hd_full : (hp->head_dim > 0 ? hp->head_dim : 128)));
      int nkv = (tk && tk->nd >= 2 && hd > 0 && (tk->ne[1] % (uint64_t)hd) == 0u) ? (int)(tk->ne[1] / (uint64_t)hd)
                : ((hp->n_head_kv_per_layer[i] > 0) ? hp->n_head_kv_per_layer[i]
                   : ((!is_swa && hp->n_kv_global > 0) ? hp->n_kv_global : (hp->n_head_kv > 0 ? hp->n_head_kv : 1)));
      L->head_dim = (uint16_t)hd; L->n_head_kv = (uint16_t)nkv;
      L->swa_window = (is_swa && hp->sliding_window > 0) ? (uint32_t)hp->sliding_window : 0u;
      int is_p3 = (L->norm_topo == LLB_NORM_POST3_SCALE);
      L->attn_scale = (hp->attn_scale > 0.0f) ? hp->attn_scale : (is_p3 ? 1.0f : (1.0f / llb_cg_fast_sqrtf((float)hd)));
      uint32_t af = (is_swa && hp->sliding_window > 0) ? LLB_ATTN_FLAG_IS_SWA : 0u;
      if (m ? (tqn != NULL) : (is_p3 || L->norm_topo == LLB_NORM_SANDWICH || (is_gdn_m && hp->rel_bias_extent == 0))) af |= LLB_ATTN_FLAG_QK_NORM;
      if (llb_cg_find_blk(m, i, "attn_q.bias")) af |= LLB_ATTN_FLAG_QKV_BIAS;
      if (m ? (top_rope && (!is_swa || top_rope_dim == (uint64_t)hd)) : (is_p3 && !is_swa)) af |= LLB_ATTN_FLAG_TOP_ROPE_FREQS;
      if (m ? (tk && !tv) : (i < 64 && ((hp->k_eq_v_global_mask >> (unsigned)i) & 1ull))) { af |= LLB_ATTN_FLAG_K_EQ_V | LLB_ATTN_FLAG_V_UNWEIGHTED_NORM; any_keqv = 1; }
      if (is_p3 && !llb_cg_find_blk(m, i, "attn_v_norm.weight")) af |= LLB_ATTN_FLAG_V_UNWEIGHTED_NORM;
      if (m ? (llb_cg_find_blk(m, i, "attn_rel_bias.weight") || llb_cg_find_blk(m, i, "attn_sink_proj.weight") || llb_cg_find_blk(m, i, "attn_sink.weight")) : (hp->rel_bias_extent > 0)) {
        af |= LLB_ATTN_FLAG_RELPOS_SINK; ops |= LLB_OP_ATTN_RELPOS_SINK;
      } else if (hp->rope_dim > 0 && hp->rope_dim < hd && !(af & LLB_ATTN_FLAG_TOP_ROPE_FREQS)) af |= LLB_ATTN_FLAG_ROPE_PARTIAL;
      if (hp->qsa_top_k > 0 && !is_swa) { af |= LLB_ATTN_FLAG_QSA_SPARSE; ops |= LLB_OP_ATTN_QSA_INDEXER; }
      int sc4_g = m ? (llb_cg_find_blk(m, i, "attn_k_conv_proj.weight") || llb_cg_find_blk(m, i, "attn_v_conv_proj.weight")) : (hp->has_shortconv4 && !is_swa);
      int sc4_s = m ? (!sc4_g && (llb_cg_find_blk(m, i, "attn_k_conv.weight") || llb_cg_find_blk(m, i, "attn_post_conv.weight"))) : (hp->has_shortconv4 && is_swa);
      if (sc4_g || sc4_s) { af |= sc4_g ? LLB_ATTN_FLAG_SHORTCONV4_GLOBAL : LLB_ATTN_FLAG_SHORTCONV4_SWA; ops |= LLB_OP_SHORTCONV4; }
      if (m ? (tq && to && tq->nd >= 2 && to->nd >= 2 && tq->ne[1] == 2ull * to->ne[0]) : (hp->attn_q_interleaved_gate != 0)) af |= LLB_ATTN_FLAG_OUT_GATE_INTERLEAVED_Q;
      else if (m ? (llb_cg_find_blk(m, i, "attn_gate.weight") != NULL) : ((hp->rel_bias_extent > 0 && hp->has_shortconv4) || (L->norm_topo == LLB_NORM_SANDWICH && has_ls))) af |= LLB_ATTN_FLAG_OUT_GATE_SIGMOID_PRE_O;
      if (m ? (tq && !tk) : (i >= own_lim)) {
        L->kv_donor_layer = (int16_t)(is_swa ? last_swa : last_glob);
        if (L->kv_donor_layer >= 0) {
          const LlbLayerOpSpec* D = &out_g->layers[L->kv_donor_layer];
          any_donor = 1; L->head_dim = D->head_dim; L->n_head_kv = D->n_head_kv;
          if (D->attn_flags & LLB_ATTN_FLAG_K_EQ_V) af |= LLB_ATTN_FLAG_K_EQ_V;
        }
      } else if (is_swa) last_swa = i; else last_glob = i;
      L->attn_flags = af;
    }

    L->ffn_act = is_situ ? LLB_ACT_SITU : ((L->norm_topo == LLB_NORM_POST3_SCALE || (L->norm_topo == LLB_NORM_SANDWICH && !has_ls)) ? LLB_ACT_GELU_TANH : LLB_ACT_SILU);
    const LlbCgTensor *tfg = llb_cg_find_blk(m, i, "ffn_gate.weight"), *tfgu = llb_cg_find_blk(m, i, "ffn_gate_up_exps.weight"), *tfge = llb_cg_find_blk(m, i, "ffn_gate_exps.weight");
    int has_dense = m ? (tfg && llb_cg_find_blk(m, i, "ffn_down.weight")) : (hp->n_experts == 0 || hp->has_parallel_dense_moe);
    int has_moe = m ? (tfgu || tfge) : (hp->n_experts > 0);
    if (has_moe) {
      L->channel_mixer = has_dense ? LLB_CMIX_PARALLEL_DENSE_MOE : LLB_CMIX_MOE;
      L->moe_ffn_hidden = (uint32_t)((tfgu && tfgu->nd >= 2) ? (tfgu->ne[1] / 2ull) : ((tfge && tfge->nd >= 2) ? tfge->ne[1] : (uint64_t)(hp->expert_ffn_dim > 0 ? hp->expert_ffn_dim : hp->n_ff)));
      L->ffn_hidden = has_dense ? (uint32_t)((tfg && tfg->nd >= 2) ? tfg->ne[1] : (uint64_t)(hp->n_ff > 0 ? hp->n_ff : 0)) : 0u;
      L->moe_gu_layout = m ? (tfgu ? LLB_MOE_GU_FUSED_SPLIT : LLB_MOE_GU_SPLIT) : ((hp->has_parallel_dense_moe || hp->has_shortconv4 || hp->has_attn_res) ? LLB_MOE_GU_FUSED_SPLIT : LLB_MOE_GU_SPLIT);
      L->moe_router = m ? (llb_cg_find_blk(m, i, "exp_probs_b.bias") ? LLB_MOE_ROUTER_SIGMOID_BIAS : (llb_cg_find_blk(m, i, "ffn_gate_inp.scale") ? LLB_MOE_ROUTER_NORM_SCALE : LLB_MOE_ROUTER_SOFTMAX))
                        : (((hp->has_moe_gating_func && hp->moe_gating_func == 1) || is_situ) ? LLB_MOE_ROUTER_SIGMOID_BIAS
                           : ((L->norm_topo == LLB_NORM_POST3_SCALE || hp->has_parallel_dense_moe) ? LLB_MOE_ROUTER_NORM_SCALE : LLB_MOE_ROUTER_SOFTMAX));
      L->moe_has_down_scale = m ? (llb_cg_find_blk(m, i, "ffn_down_exps.scale") ? 1u : 0u) : (L->moe_router == LLB_MOE_ROUTER_NORM_SCALE ? 1u : 0u);
      L->has_shared_expert = m ? (llb_cg_find_blk(m, i, "ffn_gate_shexp.weight") ? 1u : 0u) : (hp->has_shared_expert ? 1u : 0u);
      ops |= LLB_OP_MOE_ROUTED | (has_dense ? (LLB_OP_FFN_DENSE | LLB_OP_MOE_PAR_SHARED) : 0u) | (L->has_shared_expert ? LLB_OP_MOE_PAR_SHARED : 0u);
    } else {
      L->channel_mixer = LLB_CMIX_DENSE; ops |= LLB_OP_FFN_DENSE;
      L->ffn_hidden = (uint32_t)((tfg && tfg->nd >= 2) ? tfg->ne[1] : (uint64_t)(hp->n_ff > 0 ? hp->n_ff : 0));
    }
    if (ple_is_nvme && (m ? (llb_cg_find_blk(m, i, "ple_conv1d.weight") || llb_cg_find_blk(m, i, "ple_key.weight")) : (i == 1))) { L->ple_mode = LLB_PLE_NVME_LRU; ops |= LLB_OP_PLE_NVME_LRU; }
    else if (ple_is_vram && (!m || !any_ple_gate || llb_cg_find_blk(m, i, "inp_gate.weight") || llb_cg_find_blk(m, i, "proj.weight"))) { L->ple_mode = LLB_PLE_VRAM; ops |= LLB_OP_PLE_VRAM; }
  }

  out_g->logit_softcap = softcap;
  out_g->embed_scale = ((any_post3 || (any_sand && !has_ls)) && hp->n_embd > 0) ? llb_cg_fast_sqrtf((float)hp->n_embd) : 1.0f;

  uint16_t nv = 0u, nkv = 0u, nrec = 0u, n_gdn_vis = 0u, n_sc4_vis = 0u;
  int16_t pkv[LLB_CG_MAX_LAYERS];
  for (int i = 0; i < LLB_CG_MAX_LAYERS; i++) pkv[i] = -1;
  int lcnt = (hp->loop_count > 1 && hp->loop_start >= 0 && hp->loop_end > hp->loop_start && hp->loop_end <= n_phys) ? hp->loop_count : 1;
  for (int seg = 0; seg < (lcnt > 1 ? 3 : 1); seg++) {
    int iters = (lcnt > 1 && seg == 1) ? lcnt : 1;
    int s0 = (lcnt == 1) ? 0 : (seg == 0 ? 0 : (seg == 1 ? hp->loop_start : hp->loop_end));
    int s1 = (lcnt == 1) ? n_phys : (seg == 0 ? hp->loop_start : (seg == 1 ? hp->loop_end : n_phys));
    for (int it = 0; it < iters; it++) {
      for (int p = s0; p < s1; p++) {
        if (nv >= LLB_CG_MAX_VISITS || nv >= LLB_SRV_MAX_LAYERS) return -1;
        LlbVisitEntry* ve = &out_g->visits[nv];
        const LlbLayerOpSpec* L = &out_g->layers[p];
        int has_lctrl = (lcnt > 1 && seg == 1) && (m ? (llb_cg_find_blk(m, p, "loop_msg_query.weight") || llb_cg_find_blk(m, p, "loop_q_ctrl_down.weight")) : (hp->loop_gate_rank > 0));
        ve->phys_layer = (uint16_t)p; ve->visit_idx = nv; ve->loop_iter = (uint16_t)it;
        ve->flags = (uint16_t)((lcnt > 1 && seg == 1 ? LLB_VISIT_FLAG_IN_LOOP : 0u) |
                               ((L->attn_flags & LLB_ATTN_FLAG_IS_SWA) ? LLB_VISIT_FLAG_IS_SWA : 0u) |
                               (has_lctrl ? LLB_VISIT_FLAG_HAS_LOOP_CTRL : 0u));
        ve->kv_layer_idx = (L->token_mixer == LLB_TMIX_ATTN) ? (L->kv_donor_layer < 0 ? (pkv[p] = (int16_t)(nkv++)) : pkv[L->kv_donor_layer]) : -1;
        int is_gdn_v = (L->token_mixer == LLB_TMIX_GDN), is_sc4_v = ((L->attn_flags & (LLB_ATTN_FLAG_SHORTCONV4_SWA | LLB_ATTN_FLAG_SHORTCONV4_GLOBAL)) != 0u);
        n_gdn_vis += (uint16_t)is_gdn_v; n_sc4_vis += (uint16_t)is_sc4_v;
        ve->rec_slot_idx = (is_gdn_v || is_sc4_v) ? (int16_t)(nrec++) : -1;
        nv++;
      }
    }
  }
  out_g->n_logical_visits = nv; out_g->n_kv_layers = nkv; out_g->n_rec_slots = nrec;

  uint64_t rec_b = 0ull;
  if (ops & LLB_OP_GDN_RECURRENT) {
    uint64_t nk = (uint64_t)(hp->ssm_group_count > 0 ? hp->ssm_group_count : 16);
    uint64_t nvh = (uint64_t)(hp->ssm_time_step_rank > 0 ? hp->ssm_time_step_rank : 32);
    uint64_t ds = (uint64_t)(hp->ssm_state_size > 0 ? hp->ssm_state_size : 128);
    rec_b += (uint64_t)n_gdn_vis * (nvh * ds * ds * 4ull + 4ull * (2ull * nk * ds + nvh * ds) * 4ull);
  }
  if (ops & LLB_OP_PLE_NVME_LRU) {
    uint64_t hc = (uint64_t)(hp->hc_streams >= 2 ? hp->hc_streams : (out_g->stream_topo == LLB_STREAM_HC4 ? 4 : 1));
    uint64_t hd_ple = (uint64_t)(hp->n_embd > 0 ? hp->n_embd : 2048);
    rec_b += ple_conv_rec_b ? ple_conv_rec_b : ((16ull * hc * hd_ple * 4ull + 64ull + 63ull) & ~63ull);
  }
  if (ops & LLB_OP_SHORTCONV4) {
    uint64_t max_kvd = 0ull;
    for (uint16_t v = 0; v < nv; v++) {
      const LlbLayerOpSpec* L = &out_g->layers[out_g->visits[v].phys_layer];
      if (L->attn_flags & (LLB_ATTN_FLAG_SHORTCONV4_SWA | LLB_ATTN_FLAG_SHORTCONV4_GLOBAL)) {
        uint64_t kvd = (uint64_t)L->n_head_kv * (uint64_t)L->head_dim;
        if (kvd > max_kvd) max_kvd = kvd;
      }
    }
    if (!max_kvd) max_kvd = (uint64_t)(hp->n_head_kv > 0 ? hp->n_head_kv : 8) * (uint64_t)(hp->head_dim > 0 ? hp->head_dim : 128);
    rec_b += (uint64_t)n_sc4_vis * 3ull * (2ull * max_kvd + 2ull * (uint64_t)(hp->n_embd > 0 ? hp->n_embd : 2304)) * 4ull;
  }
  out_g->has_recurrent_state = ((ops & LLB_OP_RECURRENT_MASK) != 0u) ? 1u : 0u;
  out_g->recurrent_state_bytes = rec_b;

  int has_mtp = (hp->has_mtp_blk40 || hp->nextn_predict_layers > 0);
  if (m) {
    uint32_t qm = 0u;
    for (size_t ti = 0; ti < m->n_tensors; ti++) {
      qm |= llb_cg_ggml_ty_to_qmask(m->tensors[ti].ty);
      if ((ops & LLB_OP_PLE_NVME_LRU) && !strcmp(m->tensors[ti].name, "per_layer_token_embd.weight")) out_g->nvme_ple_tensor_idx = (int32_t)ti;
      if (!has_mtp && !strncmp(m->tensors[ti].name, "blk.", 4) && atoi(m->tensors[ti].name + 4) >= n_phys) has_mtp = 1;
    }
    if (qm) out_g->active_quant_mask = qm;
  }
  if (has_mtp) { ops |= LLB_OP_SPEC_MTP_BLK; out_g->proposer_kind = LLB_PROPOSER_MTP_HEAD; }
  else if (lcnt > 1) { ops |= LLB_OP_SPEC_SELF_DRAFT; out_g->proposer_kind = LLB_PROPOSER_SELF_DRAFT_4L; }
  else if (!any_gdn && (any_donor || (any_keqv && any_swa))) { ops |= LLB_OP_SPEC_SELF_DRAFT; out_g->proposer_kind = LLB_PROPOSER_KV_BORROW_MTP; }
  out_g->used_ops_mask = ops;
  return llb_cg_graph_validate(out_g);
}

LLB_CG_INLINE int llb_cg_graph_from_hparams(const LlbCgHParams* hp, LlbComposableGraph* out_g) {
  return llb_cg_graph_build_impl(hp, NULL, out_g);
}

LLB_CG_INLINE int llb_cg_graph_from_meta(const LlbCgMeta* m, LlbComposableGraph* out_g) {
  return m ? llb_cg_graph_build_impl(&m->hp, m, out_g) : -1;
}

#ifdef __cplusplus
}
#endif
#endif // LLB_COMMON_GGUF_H && !LLB_CG_GRAPH_FROM_HPARAMS_DEFINED
