// host/llb_common_serve_abi.h — Frozen Universal Serving Engine ABI (Release 6)
// Pure C11/C23 (C++17/ObjC++ compatible), ZERO CUDA/Vulkan/Metal/POSIX includes.
//
// Any Effortless-Eureka backend (cuda, vulkan, mobile_vk, metal, intel, arm, rvv, mock)
// implements `LlbServeEngine` (~40 lines) using Unified Paged-16 KV blocks and inherits
// the entire shared serving core (`llb_common_serve.h`): continuous iteration-level
// batching, chunked prefill, automatic radix prefix KV caching, Minsky warm-slot RAM
// offload/restore, dual lossless speculative decoding (ngram + draft + dflash), full
// sampling + GBNF/JSON-Schema + OpenAI tool calling, and hardened HTTP/1.1 + SSE serving.
#ifndef LLB_COMMON_SERVE_ABI_H
#define LLB_COMMON_SERVE_ABI_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ---- Frozen Serving Constants -----------------------------------------------
#define LLB_KV_BLOCK_TOK       16   // tokens per physical KV page/block
#define LLB_KV_FMT_FP16        0    // FP16 KV cache (2 bytes/elem)
#define LLB_KV_FMT_Q8_36       1    // 4-byte-aligned INT8 Q8_36 KV cache (36 bytes per 32 elems)
#define LLB_SERVE_MAX_SLOTS    64   // maximum logical concurrent request slots
#define LLB_SERVE_LM_STRIPE    16   // max LM-head gather+GEMM+argmax rows per striped pass (A7)
#ifndef LLB_SRV_MAX_LAYERS
#define LLB_SRV_MAX_LAYERS     160  // max layers in heterogeneous per-layer KV geometry
#endif

// Speculative decoding modes (matches Python ServingPlanConfig.spec_mode)
#define LLB_SPEC_OFF           0
#define LLB_SPEC_NGRAM         1
#define LLB_SPEC_DRAFT         2
#define LLB_SPEC_AUTO          3
#define LLB_SPEC_DFLASH        4
#ifndef LLB_SPEC_TREE
#define LLB_SPEC_TREE          5
#endif
#define LLB_SPEC_MTP           6    // Embedded/external MTP head (e.g. Qwen 4 blk.40)
#define LLB_SPEC_SELF_DRAFT_4L 7    // Zero-weight 4-layer self-draft (e.g. Inkling-2-Mini)
#define LLB_SPEC_KV_BORROW_MTP 8    // Zero-weight KV-borrow MTP self-draft (e.g. Gemma 4)

// Unified speculative proposer kind (matches Core-4 Phase-0 contract)
typedef enum {
  LLB_PROPOSER_NONE          = 0,
  LLB_PROPOSER_NGRAM         = 1,
  LLB_PROPOSER_DRAFT_MODEL   = 2,
  LLB_PROPOSER_DFLASH        = 3,
  LLB_PROPOSER_MTP_HEAD      = 4,
  LLB_PROPOSER_SELF_DRAFT_4L = 5,
  LLB_PROPOSER_KV_BORROW_MTP = 6,
} LlbSpecProposerKind;

// Compatibility aliases for existing backends & tests
#define LLB_PROPOSER_MTP_BLK40           LLB_PROPOSER_MTP_HEAD
#define LLB_PROPOSER_GEMMA4_KVBORROW_MTP LLB_PROPOSER_KV_BORROW_MTP

#if defined(__GNUC__) || defined(__clang__)
#define LLB_SERVE_ABI_INLINE static inline __attribute__((unused))
#else
#define LLB_SERVE_ABI_INLINE static inline
#endif

// ---- Exact KV Byte-Sizing Helpers (shared by W1/W2/W3/W4) -------------------
LLB_SERVE_ABI_INLINE size_t llb_serve_kv_row_bytes(int kv_fmt, int n_head_kv, int head_dim) {
  if (n_head_kv <= 0 || head_dim <= 0) return 0;
  size_t elems = (size_t)n_head_kv * (size_t)head_dim;
  if (kv_fmt == LLB_KV_FMT_Q8_36) return ((elems + 31u) / 32u) * 36u;
  return elems * 2u; // LLB_KV_FMT_FP16
}

LLB_SERVE_ABI_INLINE size_t llb_serve_kv_block_bytes(int kv_fmt, int n_layers, int n_head_kv, int head_dim) {
  if (n_layers <= 0) return 0;
  return (size_t)n_layers * 2u * (size_t)LLB_KV_BLOCK_TOK *
         llb_serve_kv_row_bytes(kv_fmt, n_head_kv, head_dim);
}

// ---- Paged KV Geometry & Engine Capabilities --------------------------------
typedef struct {
  int      n_layers;                   // transformer layers in uniform paged KV pool
  int      n_vocab;                    // output logit vocabulary size V
  int      n_head_kv;                  // KV heads per layer
  int      head_dim;                   // K head dimension
  int      value_head_dim;             // V head dimension (0 or == head_dim for standard GQA/MHA)
  int      sliding_window;             // 0 = full attention only; >0 = SWA window (no % kv_cap wrap!)
  int      is_moe;                     // 0 = dense, 1 = MoE
  int      kv_fmt;                     // LLB_KV_FMT_FP16 (0) or LLB_KV_FMT_Q8_36 (1)
  int      kv_block_tok;               // MUST equal LLB_KV_BLOCK_TOK (16)
  int      n_phys_blocks;              // total physical 16-tok blocks in uniform device KV pool
  int      max_slots;                  // supported logical slots (1..LLB_SERVE_MAX_SLOTS)
  int      max_ctx;                    // max logical tokens per slot; max_pages = (max_ctx + 15) / 16
  int      max_batch_tokens;           // max packed tokens per forward_batch() call (e.g. 512 CUDA/VK/CPU, 256 Metal)
  int      has_b1_graph;               // 1 iff decode_b1_graph() is supported & fast-pathed
  int      has_dflash;                 // 1 iff dflash_propose != NULL
  size_t   bytes_per_block_all_layers; // exact byte size of 1 physical block across all layers (K+V)
  uint64_t vram_weights_bytes;         // resident model weight memory
  uint64_t vram_kv_bytes;              // resident paged KV pool memory
  // Release 9 GDN / Hybrid Recurrent-State additive fields (0-default for pure-attention models)
  int      n_kv_layers;                // layers with paged KV (0 => n_layers; GDN hybrid => L/4)
  int      has_recurrent_state;        // 1 iff engine holds per-slot recurrent state (GDN S_T + conv_hist / ShortConv4)
  size_t   recurrent_state_bytes;      // exact byte size of 1 slot's recurrent state snapshot
  // Core-4 Phase-0 additive heterogeneous per-layer KV geometry (0-default = legacy homogeneous!)
  uint32_t max_kv_row_bytes;                        // 0 => legacy homogeneous; >0 => max per-token single-tensor (K or V) row bytes
  uint32_t kv_layer_stride[LLB_SRV_MAX_LAYERS];     // per-layer bytes per token across K+V (0 for shared-KV / recurrent layers)
  uint64_t k_eq_v_mask;                             // bitmask of layers 0..63 where V reuses K slot (e.g. Gemma 4 26B global layers)
  int16_t  shared_kv_donor[LLB_SRV_MAX_LAYERS];     // -1 = own KV, >=0 = donor layer index (e.g. Gemma 4 E4B 24..41 -> 22/23)
  // Additive >64-layer K=V bitmask extension (layers 64..127 in [0], 128..159 in [1]; 0-default!)
  uint64_t k_eq_v_mask_ext[2];
} LlbServeKvGeom;

LLB_SERVE_ABI_INLINE int llb_serve_effective_kv_layers(const LlbServeKvGeom* g) {
  if (!g) return 0;
  return (g->n_kv_layers > 0) ? g->n_kv_layers : g->n_layers;
}

// Query/set per-layer K=V flag across all 0..LLB_SRV_MAX_LAYERS-1 layers (layers 0..63 in
// `k_eq_v_mask`, layers 64..159 in additive `k_eq_v_mask_ext[0..1]`).
LLB_SERVE_ABI_INLINE int llb_serve_kv_is_k_eq_v(const LlbServeKvGeom* g, int layer) {
  if (!g || layer < 0 || layer >= LLB_SRV_MAX_LAYERS) return 0;
  if (layer < 64) return ((g->k_eq_v_mask >> (unsigned)layer) & 1ull) != 0ull;
  int idx = (layer - 64) / 64;
  if (idx >= 2) return 0;
  unsigned bit = (unsigned)((layer - 64) % 64);
  return ((g->k_eq_v_mask_ext[idx] >> bit) & 1ull) != 0ull;
}

LLB_SERVE_ABI_INLINE void llb_serve_kv_set_k_eq_v(LlbServeKvGeom* g, int layer) {
  if (!g || layer < 0 || layer >= LLB_SRV_MAX_LAYERS) return;
  if (layer < 64) {
    g->k_eq_v_mask |= (1ull << (unsigned)layer);
  } else {
    int idx = (layer - 64) / 64;
    if (idx < 2) {
      unsigned bit = (unsigned)((layer - 64) % 64);
      g->k_eq_v_mask_ext[idx] |= (1ull << bit);
    }
  }
}

// Initialize `shared_kv_donor[0..LLB_SRV_MAX_LAYERS-1] = -1` for callers populating heterogeneous KV geometry.
LLB_SERVE_ABI_INLINE void llb_serve_kv_geom_init_hetero(LlbServeKvGeom* g) {
  if (!g) return;
  for (int i = 0; i < LLB_SRV_MAX_LAYERS; i++) g->shared_kv_donor[i] = -1;
}

// Returns 1 iff `g` uses an explicit donor map (at least one entry < 0).
LLB_SERVE_ABI_INLINE int llb_serve_kv_has_donor_map(const LlbServeKvGeom* g) {
  if (!g || g->max_kv_row_bytes == 0u) return 0;
  int n_l = g->n_layers;
  if (n_l > LLB_SRV_MAX_LAYERS) n_l = LLB_SRV_MAX_LAYERS;
  for (int l = 0; l < n_l; l++) {
    if (g->shared_kv_donor[l] < 0) return 1;
  }
  return 0;
}

// Count layers that own physical KV storage (excludes shared-KV borrower layers & recurrent layers).
LLB_SERVE_ABI_INLINE int llb_serve_kv_active_layer_count(const LlbServeKvGeom* g) {
  if (!g) return 0;
  if (g->max_kv_row_bytes == 0u) return llb_serve_effective_kv_layers(g);
  int n_l = g->n_layers;
  if (n_l <= 0) return 0;
  if (n_l > LLB_SRV_MAX_LAYERS) n_l = LLB_SRV_MAX_LAYERS;
  int has_donor = llb_serve_kv_has_donor_map(g);
  int cnt = 0;
  for (int l = 0; l < n_l; l++) {
    if (has_donor && g->shared_kv_donor[l] >= 0) continue;
    if (g->kv_layer_stride[l] > 0u) cnt++;
  }
  return cnt;
}

// Exact physical 16-tok block byte size supporting both legacy homogeneous (max_kv_row_bytes == 0)
// and heterogeneous Core-4 KV layouts (SWA HD=256 + Global HD=512, K=V mask, E4B zero-KV shared layers).
LLB_SERVE_ABI_INLINE size_t llb_serve_kv_block_bytes_geom(const LlbServeKvGeom* g) {
  if (!g) return 0;
  if (g->max_kv_row_bytes == 0u) {
    if (g->has_recurrent_state && g->n_kv_layers == 0 && (g->head_dim == 0 || g->n_head_kv == 0)) return 0;
    return llb_serve_kv_block_bytes(g->kv_fmt, llb_serve_effective_kv_layers(g),
                                    g->n_head_kv, g->head_dim);
  }
  int n_l = g->n_layers;
  if (n_l <= 0) return 0;
  if (n_l > LLB_SRV_MAX_LAYERS) n_l = LLB_SRV_MAX_LAYERS;
  int has_donor = llb_serve_kv_has_donor_map(g);
  size_t per_tok_bytes = 0u;
  for (int l = 0; l < n_l; l++) {
    if (has_donor && g->shared_kv_donor[l] >= 0) continue; // shared-KV borrower consumes 0 extra bytes!
    per_tok_bytes += (size_t)g->kv_layer_stride[l];
  }
  return per_tok_bytes * (size_t)LLB_KV_BLOCK_TOK;
}

// Validate heterogeneous KV geometry bounds so SWA (HD=256) + Global (HD=512) layers never overflow pages.
// Returns 0 on valid geometry, -1 on invalid stride / donor reference.
LLB_SERVE_ABI_INLINE int llb_serve_kv_geom_validate_hetero(const LlbServeKvGeom* g) {
  if (!g) return -1;
  if (g->max_kv_row_bytes == 0u) return 0; // legacy homogeneous
  if (g->n_layers <= 0 || g->n_layers > LLB_SRV_MAX_LAYERS) return -1;
  int has_donor = llb_serve_kv_has_donor_map(g);
  uint64_t max_kv_pair = 2ull * (uint64_t)g->max_kv_row_bytes;
  for (int l = 0; l < g->n_layers; l++) {
    if (has_donor && g->shared_kv_donor[l] >= 0) {
      int donor = (int)g->shared_kv_donor[l];
      if (donor >= l || donor >= g->n_layers) return -1;
      if (g->shared_kv_donor[donor] >= 0 || g->kv_layer_stride[donor] == 0u) return -1;
      if (g->kv_layer_stride[l] != 0u) return -1;
      continue;
    }
    if ((uint64_t)g->kv_layer_stride[l] > max_kv_pair) return -1;
    if (llb_serve_kv_is_k_eq_v(g, l)) {
      if ((uint64_t)g->kv_layer_stride[l] > (uint64_t)g->max_kv_row_bytes) return -1;
    }
  }
  return 0;
}

// ---- Unified Ragged Continuous-Batch Forward Input --------------------------
// Powers B>1 continuous decode, chunked prefill, and K+1 speculative verification
// in a single pass. All slot_ids[0..n_items-1] MUST be strictly unique (backends
// fail closed on duplicate slot_ids or out-of-bounds pos/m_total).
typedef struct {
  int            n_items;     // active slot slices in this step (1..max_slots)
  const int32_t* slot_ids;    // [n_items] strictly unique logical slot indices (0 <= slot < max_slots)
  const int32_t* pos0;        // [n_items] starting logical token position for slice i
  const int32_t* m_per_slot;  // [n_items] token count for slice i (>= 1)
  int            m_total;     // sum(m_per_slot[0..n_items-1]), 1 <= m_total <= max_batch_tokens
  const int32_t* toks;        // [m_total] packed input token IDs concatenated in slice order
  const uint8_t* want_logits; // [m_total] 0 = skip LM-head, 1 = argmax only, 2 = full FP32 logits row
} LlbServeBatchIn;

// ---- Compact Forward Output Packing (A1 Contract) ---------------------------
// Let n_ge1 = count of m in [0..m_total) with want_logits[m] >= 1.
// Let n_eq2 = count of m in [0..m_total) with want_logits[m] == 2.
//
// - out_argmax: packed array of length n_ge1 holding deterministic lowest-ID
//   tie-broken argmax token IDs for every row with want_logits[m] >= 1, in packed
//   row order. May be NULL when n_ge1 == 0 (0 LM-head work!).
// - out_logits: packed array of length (size_t)n_eq2 * (size_t)n_vocab holding
//   raw FP32 logits for every row with want_logits[m] == 2, in packed row order.
//   May be NULL when n_eq2 == 0. Both pointers may be NULL when n_ge1 == 0.
// - For decode_b1_graph(..., want_logits, out, ...):
//     want_logits == 0: 0 LM-head work (out_argmax/out_logits may be NULL).
//     want_logits == 1: writes out->out_argmax[0].
//     want_logits == 2: writes out->out_argmax[0] AND out->out_logits[0..n_vocab-1].
typedef struct {
  int32_t* out_argmax; // [n_ge1] argmax token per row with want_logits >= 1 (NULL iff n_ge1 == 0)
  float*   out_logits; // [n_eq2 * n_vocab] FP32 logits per row with want_logits == 2 (NULL iff n_eq2 == 0)
} LlbServeOut;

// ---- Universal Paged-16 Serving Engine Interface ----------------------------
// Note (A1): LlbServeKvMode, kv_copy_block, and slot_copy_prefix are intentionally
// omitted (all backends use Unified Paged-16 with max_attach_pages = (prompt_len-1)/16).
// slot_reset is unified into slot_rewind(ctx, slot, 0, err, err_cap).
typedef struct {
  void*       ctx;          // opaque backend adapter context passed to all callbacks
  const char* backend_name; // "cuda" | "vulkan" | "mobile_vk" | "metal" | "intel" | "arm" | "rvv" | "mock"
  const char* device_name;  // human-readable accelerator/CPU name
  const char* model_name;   // model identifier returned by /v1/models and completions
  const char* gguf_arch;    // GGUF general.architecture ("llama", "qwen2", "qwen3vlmoe", ...)
  const char* chat_prefix;  // optional fallback chat prompt prefix (may be NULL)
  const char* chat_suffix;  // optional fallback chat prompt suffix (may be NULL)
  const void* gguf_meta;    // borrowed `const LlbCgMeta*` (hparams + tokenizer; 0 duplicate load)

  // 1. Query immutable paged-KV geometry & capacity (returns 0 on success, -1 on error)
  int   (*query_kv_geom)(void* ctx, LlbServeKvGeom* out_geom);

  // 2. Upload logical->physical block map [0..n_pages-1] for `slot` (0-copy prefix sharing!).
  //    n_pages == 0 unmaps all pages for `slot`. Every phys_blocks[i] in [0..n_phys_blocks-1].
  int   (*set_slot_page_table)(void* ctx, int slot, const int32_t* phys_blocks, int n_pages,
                               char* err, size_t err_cap);

  // 3. O(1) cursor rollback for `slot` to `new_pos` (0 bytes KV copied).
  //    `new_pos == 0` performs full slot reset.
  int   (*slot_rewind)(void* ctx, int slot, int32_t new_pos, char* err, size_t err_cap);

  // 4. Unified ragged batched forward (decode + chunked prefill + spec verify).
  //    Stripes selective LM-head gather+GEMM+argmax in <= LLB_SERVE_LM_STRIPE (16) row chunks.
  int   (*forward_batch)(void* ctx, const LlbServeBatchIn* in, LlbServeOut* out,
                         char* err, size_t err_cap);

  // 5. Optional B=1 fast-path decode (CUDA Graph w/ persistent d_b1_meta, Metal 1-encoder,
  //    Vulkan baked descriptor). May be NULL if has_b1_graph == 0 (core uses forward_batch).
  int   (*decode_b1_graph)(void* ctx, int slot, int32_t pos, int32_t tok, uint8_t want_logits,
                           LlbServeOut* out, char* err, size_t err_cap);

  // 6. Minsky warm-slot offload: copy `n_blocks` physical 16-tok KV blocks (all layers, K+V)
  //    from device pool into page-locked `pinned_dst`. Fails closed if dst_bytes is insufficient.
  int   (*ram_warm_save)(void* ctx, const int32_t* phys_blocks, int n_blocks,
                         void* pinned_dst, size_t dst_bytes, char* err, size_t err_cap);

  // 7. Minsky warm-slot restore: copy `n_blocks` physical 16-tok KV blocks from `pinned_src`
  //    back into device pool. Fails closed if src_bytes is insufficient.
  int   (*ram_warm_restore)(void* ctx, const int32_t* phys_blocks, int n_blocks,
                            const void* pinned_src, size_t src_bytes, char* err, size_t err_cap);

  // 8. Page-locked host RAM allocator (cuMemHostAlloc on CUDA; aligned malloc fallback on CPU/VK).
  void* (*alloc_pinned)(void* ctx, size_t bytes);
  void  (*free_pinned)(void* ctx, void* ptr);

  // 9. Query live device memory usage (either out pointer may be NULL).
  void  (*vram_usage)(void* ctx, uint64_t* out_used_bytes, uint64_t* out_total_bytes);

  // 10. Release backend adapter resources (safe on NULL ctx).
  void  (*destroy)(void* ctx);

  // 11. Optional DFlash2 proposer hook (NULL if unavailable; --spec-mode dflash fails closed).
  //     Returns number of proposed tokens in [0..k_max], or < 0 on error.
  int   (*dflash_propose)(void* ctx, int slot, int32_t pos, int32_t cur_tok, int k_max,
                          int32_t* out_draft_toks, char* err, size_t err_cap);

  // 12. Release 9 Design-C Speculative Rollback checkpoint (NULL for pure-attention).
  //     Arms shadow-write bank for `slot` anchored at `anchor_pos` while leaving `live_bank`
  //     untouched at `anchor_pos`, via either a 0-byte step-0 live->shadow bank split (e.g.
  //     Vulkan/Metal GDN+PLE) or an async D2D live->shadow copy (e.g. CUDA GDN+PLE / ShortConv4).
  //     Subsequent forwards write into `shadow_bank` & append recurrent trace frames.
  //     Ending protocol via slot_rewind(ctx, slot, new_pos) (check in this exact order!):
  //       1. new_pos == 0                                  : full slot reset & discard shadow_bank (0 B copied)
  //       2. new_pos == anchor_pos (keep == 0)             : O(1) discard shadow_bank (0 B copied!)
  //       3. new_pos == anchor_pos + trace_len (keep > 0)  : O(1) commit swap live_bank <-> shadow_bank (0 B copied!)
  //       4. anchor_pos < new_pos < anchor_pos + trace_len : 1-pass trace replay of `keep` frames
  //                                                          into untouched live_bank (0-ULP bit-exact!)
  int   (*slot_checkpoint)(void* ctx, int slot, int anchor_pos, char* err, size_t cap);

  // 13. Release 9 GDN Prefix-Checkpoint Ring save (NULL when has_recurrent_state == 0).
  //     Copies `slot`'s committed live recurrent state into page-locked `pinned_dst`.
  //     Fails closed if dst_bytes < geom.recurrent_state_bytes.
  int   (*slot_state_save)(void* ctx, int slot, void* pinned_dst, size_t dst_bytes,
                           char* err, size_t cap);

  // 14. Release 9 GDN Prefix-Checkpoint Ring restore (NULL when has_recurrent_state == 0).
  //     Restores `slot`'s live recurrent state from `pinned_src`, clears any active checkpoint,
  //     and positions cursor at `new_pos`. Fails closed if src_bytes < geom.recurrent_state_bytes.
  int   (*slot_state_restore)(void* ctx, int slot, const void* pinned_src, size_t src_bytes,
                              int new_pos, char* err, size_t cap);

  // 15. Core-4 Phase-0 additive self-draft / MTP proposer hook (0 / NULL default for legacy backends).
  //     Used for embedded/external MTP head (LLB_PROPOSER_MTP_HEAD), 4L self-draft
  //     (LLB_PROPOSER_SELF_DRAFT_4L), and KV-borrow MTP (LLB_PROPOSER_KV_BORROW_MTP).
  //     Returns number of proposed tokens in [0..k_max], or < 0 on error.
  int   spec_proposer_kind; // LlbSpecProposerKind
  int   (*mtp_propose)(void* ctx, int slot, int32_t pos, int32_t cur_tok, int k_max,
                       int32_t* out_draft_toks, char* err, size_t err_cap);
} LlbServeEngine;

// ---- Shared Serving Runtime Configuration (matches Python ServingPlanConfig) -
typedef struct {
  const char* host;            // bind address (default "127.0.0.1")
  int         port;            // TCP port (default 8080; 0 = OS-assigned ephemeral port)
  int         max_batch;       // max concurrent active slots (default 8, <= LLB_SERVE_MAX_SLOTS)
  int         chunk_size;      // prefill chunk size in tokens (default 256)
  int         kv_fmt;          // LLB_KV_FMT_FP16 (0) or LLB_KV_FMT_Q8_36 (1)
  int         prefix_cache;    // 1 = enabled (default), 0 = disabled
  int         warm_slots_mb;   // pinned host RAM cap in MiB for warm offload (default 2048; 0 = off)
  int         spec_mode;       // LLB_SPEC_OFF..LLB_SPEC_KV_BORROW_MTP (default LLB_SPEC_OFF)
  int         spec_k;          // draft depth per step (default 4, clamped 1..8 chain / 1..12 tree)
  int         spec_adaptive;   // 1 = EMA adaptive K (default), 0 = fixed spec_k
  int         max_conns;       // max concurrent HTTP connections (default 128)
  size_t      max_body_bytes;  // max HTTP request body bytes (default 8 MiB)
  int         io_timeout_s;    // total HTTP read deadline & write timeout in seconds (default 30)
  int         req_timeout_s;   // per-request wall timeout in seconds (default 180)
  int         default_max_tok; // fallback max_tokens when request omits it (default 512)
  int         structured_on;   // 1 = enable response_format/json_schema/grammar/tools (default)
  int         cors_on;         // 1 = emit Access-Control-Allow-Origin: * (default 0)
  int         quiet;           // 1 = suppress stderr startup/access logs (default 0)
  const char* api_key;         // optional Bearer auth secret (NULL = disabled)
  const char* ready_file;      // optional path written with "<host>:<port>\n" when listening
  int         draft_kv_mb;           // draft KV memory cap in MiB during backend init (default 256, A10)
  int         kv_mem_mb;             // optional target KV memory cap in MiB (0 = auto-size from free VRAM)
  int         exact_mode;            // 1 = exact deterministic mode (disables approximate fast paths)
  // Release 9 GDN Prefix-Checkpoint Ring & Design-C shadow pool additive knobs
  int         gdn_prefix_ring_slots; // pinned host-RAM GDN prefix-checkpoint ring slots (default 8; 0 = off)
  int         max_spec_shadows;      // Design-C shadow banks (default 0 = auto min(max_batch, 8))
} LlbServeConfig;

LLB_SERVE_ABI_INLINE LlbServeConfig llb_serve_config_default(void) {
  LlbServeConfig c;
  c.host                  = "127.0.0.1";
  c.port                  = 8080;
  c.max_batch             = 8;
  c.chunk_size            = 256;
  c.kv_fmt                = LLB_KV_FMT_FP16;
  c.prefix_cache          = 1;
  c.warm_slots_mb         = 2048;
  c.spec_mode             = LLB_SPEC_OFF;
  c.spec_k                = 4;
  c.spec_adaptive         = 1;
  c.max_conns             = 128;
  c.max_body_bytes        = 8u * 1024u * 1024u;
  c.io_timeout_s          = 30;
  c.req_timeout_s         = 180;
  c.default_max_tok       = 512;
  c.structured_on         = 1;
  c.cors_on               = 0;
  c.quiet                 = 0;
  c.api_key               = NULL;
  c.ready_file            = NULL;
  c.draft_kv_mb           = 256;
  c.kv_mem_mb             = 0;
  c.exact_mode            = 0;
  c.gdn_prefix_ring_slots = 8;
  c.max_spec_shadows      = 0;
  return c;
}

#ifdef __cplusplus
}
#endif

#endif // LLB_COMMON_SERVE_ABI_H
