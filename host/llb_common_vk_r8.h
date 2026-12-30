// host/llb_common_vk_r8.h — Release 8 Vulkan 1.3 Peak-Peak EUQ + GDN + 256D Runtime
//
// Exclusively owned by `r8-vulkan-euq-gdn` in Phase 1.
// Features:
//   - 100% BDA (GL_EXT_buffer_reference) + 112B push constants (ZERO descriptor sets!)
//   - Streaming 64 MiB GPU GGUF->EUQ transcode (raw GGUF NEVER sits in VRAM!)
//   - `.eukc` v1 binary save (`--euq-save`) & zero-transcode CRC32C-verified load (`--euq-load`)
//   - Exact `qwen35` / `qwen35moe` / `clef` GDN + 256D interleaved-gate partial-RoPE + MoE + Shexp
//   - Full EUQ-H4 / EUQ-LM4 / EUQ-Q3H / EUQ-Q25H / EUQ-12G (mix12g) support on BOTH GDN & SWA/Dense models!
//
// 2-pass include contract in `llb_common_vk.h`:
//   Pass 1 (before `LlbVkRuntime`): defines `LlbVkR8ShaderBlob`, `LlbVkEuqTensor`, `LlbVkR8State`
//           (standalone C11/C23 safe without `<vulkan/vulkan.h>`!).
//   Pass 2 (after `LLB_VK_RUNTIME_DEFINED`): defines `struct LlbVkR8Impl` and all inline functions.
#ifndef LLB_VK_R8_STATE_DEFINED
#define LLB_VK_R8_STATE_DEFINED

#include "llb_common_gguf.h"
#include "llb_composable_graph_abi.h"

#define LLB_VK_R8_MAX_SHADERS 48
#define LLB_VK_R8_STAGE_BYTES (64ull << 20)
#define LLB_VK_R8_ARGS_RING_BYTES (4ull << 20)
#define LLB_VK_R8_MAX_PLE_HEADS 32
#define LLB_VK_R8_MAX_PLE_NGRAM 8
#define LLB_VK_R8_PLE_MAX_RAW_ROW 1024u

typedef struct {
  const char*    name;
  const uint8_t* data;
  size_t         size;
  uint32_t       n_bufs;
} LlbVkR8ShaderBlob;

typedef struct {
  uint64_t offset_p0;
  uint64_t offset_p1;
  uint64_t offset_p2;
  uint64_t p0_bytes;
  uint64_t p1_bytes;
  uint64_t p2_bytes;
  uint64_t total_bytes;
  uint64_t exp_stride_p0;
  uint64_t exp_stride_p1;
  uint64_t exp_stride_p2;
  uint32_t ty;          // LLB_TY_EUQ_H4..LLB_TY_EUQ_Q25H (0 = not EUQ)
  uint32_t group_size;  // 64 or 128
  uint32_t n_rows;
  uint32_t k_in;
  uint32_t n_experts;   // 0/1 for 2D, >1 for 3D MoE
  uint32_t slab_idx;
} LlbVkEuqTensor;

struct LlbVkR8Impl;

typedef struct {
  int                 inited;
  int                 euq_ready;
  int                 euq_mode;          // LlbEuqMode (0..5)
  int                 euq_group_size;    // 64 or 128
  int                 euq_keep_lmhead;   // 0 or 1
  int                 gdn_ready;
  int                 is_gdn_model;
  int                 n_gdn_layers;
  int                 n_full_attn_layers;
  int                 gdn_prefill_mode;  // LlbGdnPrefillMode (0..2)
  const char*         euq_save_path;
  const char*         euq_load_path;
  int                 n_pipes_ready;
  uint64_t            vram_euq_bytes;
  uint64_t            vram_gdn_state_bytes;
  double              transcode_ms;
  int                 n_euq_tensors;
  int                 eukc_loaded;
  int                 has_graph;
  uint64_t            nvme_ple_vram_bytes;
  struct LlbVkR8Impl* impl;
} LlbVkR8State;

#endif // LLB_VK_R8_STATE_DEFINED

#if defined(LLB_VK_RUNTIME_DEFINED) && !defined(LLB_COMMON_VK_R8_FUNCS_H)
#define LLB_COMMON_VK_R8_FUNCS_H

#define LLB_VKR8_MAX_SPLITS 16u

// 112-byte BDA push-constant block (exact match to `vulkan_shaders_r8_euq_gdn.py`)
typedef struct {
  uint64_t p0, p1, p2, p3, p4, p5, p6, p7;
  uint32_t u0, u1, u2, u3, u4, u5, u6, u7;
  float    f0, f1, f2, f3;
} LlbVkR8PC;

#ifdef __cplusplus
static_assert(sizeof(LlbVkR8PC) == 112, "LlbVkR8PC must be 112 bytes");
#else
_Static_assert(sizeof(LlbVkR8PC) == 112, "LlbVkR8PC must be 112 bytes");
#endif

// 144-byte device-side MoE EUQ descriptor (exact match to `MoeDescBuf` in `r8_moe_euq`)
typedef struct {
  uint64_t g_p0, g_p1, g_p2;
  uint64_t g_s0, g_s1, g_s2;
  uint64_t u_p0, u_p1, u_p2;
  uint64_t u_s0, u_s1, u_s2;
  uint64_t d_p0, d_p1, d_p2;
  uint64_t d_s0, d_s1, d_s2;
} LlbVkR8MoeDesc;

// 240-byte BDA argument struct (exact match to `ArgsBuf` in composable Vulkan shaders)
typedef struct {
  uint64_t ptrs[20];
  uint32_t u[16];
  float    f[4];
} LlbVkR8Args;

#ifdef __cplusplus
static_assert(sizeof(LlbVkR8Args) == 240, "LlbVkR8Args must be 240 bytes");
#else
_Static_assert(sizeof(LlbVkR8Args) == 240, "LlbVkR8Args must be 240 bytes");
#endif

static inline int llb_vk_r8_is_weight_ty(uint32_t ty) {
  return ty == LLB_TY_F32 || ty == LLB_TY_F16 || ty == LLB_TY_BF16 ||
         ty == LLB_TY_Q4_0 || ty == LLB_TY_Q5_0 || ty == LLB_TY_Q5_1 ||
         ty == LLB_TY_Q8_0 || ty == LLB_TY_Q4_K || ty == LLB_TY_Q5_K ||
         ty == LLB_TY_Q6_K || ty == LLB_TY_IQ4_NL || ty == LLB_TY_IQ4_XS;
}

static inline int llb_vk_r8_check_k_align(uint32_t ty, uint64_t k) {
  if (ty == LLB_TY_Q4_K || ty == LLB_TY_Q5_K || ty == LLB_TY_Q6_K || ty == LLB_TY_IQ4_XS) return (k % 256ull) == 0;
  if (ty == LLB_TY_Q4_0 || ty == LLB_TY_Q5_0 || ty == LLB_TY_Q5_1 || ty == LLB_TY_Q8_0 || ty == LLB_TY_IQ4_NL) return (k % 32ull) == 0;
  return ty == LLB_TY_F32 || ty == LLB_TY_F16 || ty == LLB_TY_BF16;
}

// Generic suffix-based GGUF extra metadata (ZERO hardcoded family checks!)
typedef struct {
  int      hc_count, hc_low_rank;
  int      ple_layer, ple_ngram_size, ple_heads_per_ngram, ple_conv_kernel, ple_eos_token_id, ple_n_heads, ple_head_dim;
  uint64_t ple_multipliers[LLB_VK_R8_MAX_PLE_NGRAM];
  uint32_t ple_head_offsets[LLB_VK_R8_MAX_PLE_HEADS];
  uint32_t ple_head_vocab_sizes[LLB_VK_R8_MAX_PLE_HEADS];
  int      idx_n_head, idx_head_dim;
  int      attn_res_block_size, d_rel, log_scale_floor, vocab_unpadded;
  float    qk_clip, rel_clip, log_scale_alpha;
} LlbVkR8ExtraMeta;

typedef struct {
  int32_t  row_id;
  uint32_t stamp;
  uint8_t  raw[LLB_VK_R8_PLE_MAX_RAW_ROW];
} LlbVkR8PleSlot;

typedef struct {
  int            disabled, fd;
  uint64_t       base_off, n_rows;
  uint32_t       ty, head_dim, row_bytes, n_sets, set_mask, clock;
  float          scale;
  uint64_t       hits, misses;
  LlbVkR8PleSlot* slots;
} LlbVkR8NvmePle;

enum {
  LLB_VKR8_EMBED = 0,
  LLB_VKR8_RMSNORM_RES,
  LLB_VKR8_LINEAR_GGUF_DECODE,
  LLB_VKR8_LINEAR_Q4K_TILED,
  LLB_VKR8_LINEAR_Q8_Q6_TILED,
  LLB_VKR8_QK_ROPE_KV,
  LLB_VKR8_ATTN_DECODE_256,
  LLB_VKR8_ATTN_REDUCE,
  LLB_VKR8_ATTN_PREFILL_256,
  LLB_VKR8_ARGMAX,
  LLB_VKR8_GDN_CONV_PREP,
  LLB_VKR8_GDN_RECURRENCE,
  LLB_VKR8_MOE_ROUTER_TOPK,
  LLB_VKR8_MOE_GROUP_SORT,
  LLB_VKR8_MOE_GGUF,
  LLB_VKR8_MOE_EUQ,
  LLB_VKR8_EUQ_FWHT_Q8,
  LLB_VKR8_EUQ_TRANSCODE,
  LLB_VKR8_EUQ_H4_DECODE,
  LLB_VKR8_EUQ_H4_TILED,
  LLB_VKR8_EUQ_LM4_DECODE,
  LLB_VKR8_EUQ_LM4_TILED,
  LLB_VKR8_EUQ_Q3H_DECODE,
  LLB_VKR8_EUQ_Q3H_TILED,
  LLB_VKR8_EUQ_Q25H_DECODE,
  LLB_VKR8_EUQ_Q25H_TILED,
  LLB_VKR8_PAGED_KV_WRITE,
  LLB_VKR8_PAGED_ATTN,
  LLB_VKR8_HC4_OPS,
  LLB_VKR8_ATTNRES_LOOP,
  LLB_VKR8_SHORTCONV4_RELPOS,
  LLB_VKR8_QSA_INDEXER,
  LLB_VKR8_PLE_OPS,
  LLB_VKR8_SPEC_MTP,
  LLB_VKR8_PIPE_COUNT
};

typedef struct {
  LlbVkTensor    raw;
  LlbVkEuqTensor euq;
  uint64_t       p0_bda;
  uint64_t       p1_bda;
  uint64_t       p2_bda;
  uint64_t       slab_base_off;
} LlbVkR8Weight;

typedef struct {
  int           is_gdn, gdn_idx, is_moe, has_shexp, moe_fused_gu, is_nvme_ple, has_loop_ctrl;
  uint32_t      q_clip_n, rel_clip_n, q_rows, kv_rows, hd, n_kv;
  // Norms & scales (raw F32)
  LlbVkTensor   attn_norm, attn_post_norm, ffn_norm, ffn_post_norm;
  LlbVkTensor   pre_ffw_norm_2, post_ffw_norm_1, post_ffw_norm_2, layer_output_scale;
  LlbVkTensor   ffn_gate_inp_scale, exp_probs_b, ffn_down_exps_scale;
  // Full-Attn weights
  LlbVkR8Weight wq, wk, wv, wo, wgate, wr, ws;
  LlbVkTensor   bq, bk, bv, attn_q_norm, attn_k_norm;
  LlbVkBuf      d_qn_kn;
  // RelPos + ShortConv4 weights
  LlbVkTensor   q_clip, rel_clip, k_conv, v_conv, attn_post_conv, ffn_post_conv;
  LlbVkBuf      d_rel_bias; // transposed [d_rel, extent] F32
  LlbVkR8Weight kd_proj, vd_proj;
  // QSA Indexer weights
  LlbVkR8Weight idx_k, idx_q, idx_w;
  LlbVkTensor   idx_k_norm, idx_q_norm;
  // HC4 weights
  LlbVkTensor   hc_attn_norm, hc_attn_di, hc_attn_up, hc_ffn_norm, hc_ffn_di, hc_ffn_up;
  // AttnRes + LoopGate weights
  LlbVkTensor   attn_res_q, ffn_res_q, k_inp_norm, v_inp_norm, loop_msg_q;
  LlbVkTensor   ctrl_wd[4], ctrl_wg[4], ctrl_wf[4];
  // GDN weights
  LlbVkR8Weight wqkv, ssm_out;
  LlbVkTensor   ssm_alpha, ssm_beta, ssm_ba, ssm_a, ssm_dt_bias, ssm_conv1d, ssm_norm;
  // Dense FFN & MoE weights
  LlbVkR8Weight ffn_gate, ffn_up, ffn_down;
  LlbVkTensor   ffn_gate_inp, shexp_gate_inp;
  LlbVkR8Weight ffn_gate_exps, ffn_up_exps, ffn_down_exps;
  LlbVkR8Weight shexp_gate, shexp_up, shexp_down;
  // PLE weights (VRAM or NVMe)
  LlbVkR8Weight ple_inp_gate, ple_proj, ple_key, ple_value;
  LlbVkTensor   ple_post_norm, ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv1d;
  // MTP-only weights (when this struct is impl->mtp_layer)
  LlbVkTensor   nextn_enorm, nextn_hnorm, nextn_hc_norm, nextn_hc_down, nextn_hc_up;
  LlbVkR8Weight nextn_eh_proj;
} LlbVkR8Layer;

typedef struct LlbVkR8Impl {
  VkPipelineLayout   bda_layout;
  VkPipeline         pipes[LLB_VKR8_PIPE_COUNT];
  LlbComposableGraph graph;
  LlbVkR8ExtraMeta   ex;
  LlbVkR8NvmePle     nvme_ple;

  // Model weights (R8 EUQ-capable wrappers)
  LlbVkR8Weight    output_w;
  LlbVkTensor      tok_embd_norm, out_res_q, out_hc_norm, out_hc_down, out_hc_up;
  LlbVkTensor      ple_tok_embd, ple_proj_norm;
  LlbVkR8Weight    ple_model_proj;
  LlbVkBuf         d_rope_inv_freq;
  LlbVkR8Layer     layers[LLB_CG_MAX_LAYERS];

  // Optional MTP layer (embedded blk.N or external --mtp GGUF)
  int              has_mtp, has_mtp_ext_meta;
  LlbCgMeta        mtp_ext_meta;
  LlbVkR8Layer     mtp_layer;
  LlbVkBuf         d_mtp_top_ids;
  LlbVkBuf         d_mtp_moe_desc;
  uint32_t         mtp_n_vocab_draft;

  // Resolved dims
  uint32_t         n_k_heads, n_v_heads, d_state, value_dim, conv_dim, conv_kernel, rope_dim;
  uint32_t         hc_streams, hc_low_rank, v_mat, v_active, max_hd, max_nkv, ple_dim;
  int              interleaved_q_gate, exact_mode;

  // Coherent host-visible BDA args ring (zero descriptor sets!)
  LlbVkBuf         d_args_ring;
  void*            args_ring_ptr;
  uint64_t         args_ring_pos;

  // Device buffers (all BDA-enabled!)
  LlbVkBuf         d_stage_dev, d_x_euq_q8, d_q_or_qkv, d_attn_partial;
  LlbVkBuf         d_gdn_conv_state, d_gdn_ssm_state;
  LlbVkBuf         d_gdn_conv_out, d_gdn_alpha, d_gdn_beta, d_gdn_decay, d_gdn_betag;
  LlbVkBuf         d_moe_descs, d_moe_exp_offs, d_moe_sorted_mk, d_moe_tiles, d_moe_down_tmp;
} LlbVkR8Impl;

static inline int llb_vk_r8_name_to_id(const char* name) {
  if (!name) return -1;
  if (!strcmp(name, "r8_embed"))              return LLB_VKR8_EMBED;
  if (!strcmp(name, "r8_rmsnorm_res"))        return LLB_VKR8_RMSNORM_RES;
  if (!strcmp(name, "r8_linear_gguf_decode")) return LLB_VKR8_LINEAR_GGUF_DECODE;
  if (!strcmp(name, "r8_linear_q4k_tiled"))   return LLB_VKR8_LINEAR_Q4K_TILED;
  if (!strcmp(name, "r8_linear_q8_q6_tiled")) return LLB_VKR8_LINEAR_Q8_Q6_TILED;
  if (!strcmp(name, "r8_qk_rope_kv"))         return LLB_VKR8_QK_ROPE_KV;
  if (!strcmp(name, "r8_attn_decode_256"))    return LLB_VKR8_ATTN_DECODE_256;
  if (!strcmp(name, "r8_attn_reduce"))        return LLB_VKR8_ATTN_REDUCE;
  if (!strcmp(name, "r8_attn_prefill_256"))   return LLB_VKR8_ATTN_PREFILL_256;
  if (!strcmp(name, "r8_argmax"))             return LLB_VKR8_ARGMAX;
  if (!strcmp(name, "r8_gdn_conv_prep"))      return LLB_VKR8_GDN_CONV_PREP;
  if (!strcmp(name, "r8_gdn_recurrence"))     return LLB_VKR8_GDN_RECURRENCE;
  if (!strcmp(name, "r8_moe_router_topk"))    return LLB_VKR8_MOE_ROUTER_TOPK;
  if (!strcmp(name, "r8_moe_group_sort"))     return LLB_VKR8_MOE_GROUP_SORT;
  if (!strcmp(name, "r8_moe_gguf"))           return LLB_VKR8_MOE_GGUF;
  if (!strcmp(name, "r8_moe_euq"))            return LLB_VKR8_MOE_EUQ;
  if (!strcmp(name, "r8_euq_fwht_q8"))        return LLB_VKR8_EUQ_FWHT_Q8;
  if (!strcmp(name, "r8_euq_transcode"))      return LLB_VKR8_EUQ_TRANSCODE;
  if (!strcmp(name, "r8_euq_h4_decode"))      return LLB_VKR8_EUQ_H4_DECODE;
  if (!strcmp(name, "r8_euq_h4_tiled"))       return LLB_VKR8_EUQ_H4_TILED;
  if (!strcmp(name, "r8_euq_lm4_decode"))     return LLB_VKR8_EUQ_LM4_DECODE;
  if (!strcmp(name, "r8_euq_lm4_tiled"))      return LLB_VKR8_EUQ_LM4_TILED;
  if (!strcmp(name, "r8_euq_q3h_decode"))     return LLB_VKR8_EUQ_Q3H_DECODE;
  if (!strcmp(name, "r8_euq_q3h_tiled"))      return LLB_VKR8_EUQ_Q3H_TILED;
  if (!strcmp(name, "r8_euq_q25h_decode"))    return LLB_VKR8_EUQ_Q25H_DECODE;
  if (!strcmp(name, "r8_euq_q25h_tiled"))     return LLB_VKR8_EUQ_Q25H_TILED;
  if (!strcmp(name, "r8_paged_kv_write"))     return LLB_VKR8_PAGED_KV_WRITE;
  if (!strcmp(name, "r8_paged_attn"))         return LLB_VKR8_PAGED_ATTN;
  if (!strcmp(name, "r8_hc4_ops"))            return LLB_VKR8_HC4_OPS;
  if (!strcmp(name, "r8_attnres_loop"))       return LLB_VKR8_ATTNRES_LOOP;
  if (!strcmp(name, "r8_shortconv4_relpos"))  return LLB_VKR8_SHORTCONV4_RELPOS;
  if (!strcmp(name, "r8_qsa_indexer"))        return LLB_VKR8_QSA_INDEXER;
  if (!strcmp(name, "r8_ple_ops"))            return LLB_VKR8_PLE_OPS;
  if (!strcmp(name, "r8_spec_mtp"))           return LLB_VKR8_SPEC_MTP;
  return -1;
}

static inline int llb_vk_r8_is_active(const LlbVkRuntime* rt) {
  if (!rt) return 0;
  const LlbCgHParams* hp = &rt->meta.hp;
  const LlbEuqCliOpts* opts = llb_euq_global_cli_opts();
  if (rt->gplan.euq_mode > LLB_EUQ_OFF) return 1;
  if (opts && opts->euq_load_path && opts->euq_load_path[0]) return 1;
  if (llb_cg_is_gdn_model(hp)) return 1;
  if (hp->head_dim > 128 || hp->hd_swa > 128 || hp->hd_full > 128 || hp->attn_q_interleaved_gate) return 1;
  if (hp->rope_dim > 0 && hp->head_dim > 0 && hp->rope_dim != hp->head_dim) return 1;
  if (hp->hc_streams >= 2 || hp->has_shortconv4 || hp->has_attn_res || hp->rel_bias_extent > 0 ||
      hp->ple_dim > 0 || hp->loop_count > 1 || hp->shared_kv_layers > 0 || hp->k_eq_v_global_mask != 0ull ||
      hp->has_parallel_dense_moe || hp->qsa_top_k > 0 || hp->has_nvme_ple || hp->has_mtp_blk40) return 1;
  if (rt->spec.n_r8_shaders > 0) return 1;
  return 0;
}

static inline uint64_t llb_vk_r8_push_args(LlbVkRuntime* rt, const LlbVkR8Args* a) {
  LlbVkR8Impl* impl = rt->r8.impl;
  const uint64_t eager_lim = LLB_VK_R8_ARGS_RING_BYTES / 2ull;
  if (impl->args_ring_pos < eager_lim) {
    if (impl->args_ring_pos + 256ull > eager_lim) impl->args_ring_pos = 0ull;
  } else if (impl->args_ring_pos + 256ull > LLB_VK_R8_ARGS_RING_BYTES) {
    impl->args_ring_pos = eager_lim;
  }
  uint64_t off = impl->args_ring_pos;
  memcpy((uint8_t*)impl->args_ring_ptr + off, a, sizeof(*a));
  impl->args_ring_pos += 256ull;
  return impl->d_args_ring.bda + off;
}

static inline int llb_vk_r8_has_w(const LlbVkR8Weight* w) {
  return (w && (w->raw.buf != VK_NULL_HANDLE || w->euq.ty != 0u)) ? 1 : 0;
}

// Generic suffix-based GGUF extra-meta parser (zero arch-name conditionals!)
static inline void llb_vk_r8_read_extra_meta(const LlbCgMeta* meta, LlbVkR8ExtraMeta* ex) {
  memset(ex, 0, sizeof *ex);
  ex->hc_count = meta->hp.hc_streams >= 2 ? meta->hp.hc_streams : 1; ex->hc_low_rank = 256;
  ex->ple_layer = -1; ex->ple_ngram_size = 3; ex->ple_heads_per_ngram = 8; ex->ple_conv_kernel = 4;
  ex->ple_eos_token_id = meta->hp.eos_token_id; ex->idx_n_head = 4; ex->idx_head_dim = 128;
  ex->attn_res_block_size = (meta->hp.loop_start > 0) ? meta->hp.loop_start : 6;
  ex->d_rel = 16; ex->qk_clip = 22.627417f; ex->rel_clip = 8.0f; ex->log_scale_alpha = 0.1f; ex->log_scale_floor = 8192;
  if (meta->fds[0] < 0) return;
  uint8_t* rbuf = (uint8_t*)malloc(1u << 20);
  if (!rbuf) return;
  LlbCgRd r = { meta->fds[0], 0, 0ull, rbuf, 0u, 0u };
  uint32_t magic = llb_cg_u32(&r), ver = llb_cg_u32(&r);
  if (r.bad || magic != 0x46554747u || (ver != 2u && ver != 3u)) { free(rbuf); return; }
  (void)llb_cg_u64(&r);
  uint64_t n_kv = llb_cg_u64(&r);
  const char* arch = meta->hp.arch;
  for (uint64_t i = 0; i < n_kv && !r.bad; i++) {
    char* k = llb_cg_str(&r, 1, NULL); uint32_t vt = llb_cg_u32(&r);
    if (!k) { r.bad = 1; break; }
    if (llb_cg_arch_key(k, arch, "hyper_connection.count")) ex->hc_count = (int)llb_cg_read_u64(&r, vt);
    else if (llb_cg_arch_key(k, arch, "hyper_connection.low_rank")) ex->hc_low_rank = (int)llb_cg_read_u64(&r, vt);
    else if (llb_cg_arch_key(k, arch, "attention.indexer.head_count")) ex->idx_n_head = (int)llb_cg_read_u64(&r, vt);
    else if (llb_cg_arch_key(k, arch, "attention.indexer.head_dim")) ex->idx_head_dim = (int)llb_cg_read_u64(&r, vt);
    else if (llb_cg_arch_key(k, arch, "attn_res.block_size")) ex->attn_res_block_size = (int)llb_cg_read_u64(&r, vt);
    else if (llb_cg_arch_key(k, arch, "attention.relative_dim")) ex->d_rel = (int)llb_cg_read_u64(&r, vt);
    else if (llb_cg_arch_key(k, arch, "attention.qk_clip")) ex->qk_clip = (float)llb_cg_read_f64(&r, vt);
    else if (llb_cg_arch_key(k, arch, "attention.rel_clip")) ex->rel_clip = (float)llb_cg_read_f64(&r, vt);
    else if (llb_cg_arch_key(k, arch, "attention.log_scale_alpha")) ex->log_scale_alpha = (float)llb_cg_read_f64(&r, vt);
    else if (llb_cg_arch_key(k, arch, "attention.log_scale_floor")) ex->log_scale_floor = (int)llb_cg_read_u64(&r, vt);
    else if (llb_cg_arch_key(k, arch, "ple.layers") && vt == 9u) {
      uint32_t et = llb_cg_u32(&r); uint64_t n = llb_cg_u64(&r);
      for (uint64_t j = 0; j < n && !r.bad; j++) { uint64_t v = llb_cg_read_u64(&r, et); if (j == 0) ex->ple_layer = (int)v; }
    } else if (llb_cg_arch_key(k, arch, "ple.ngram_size")) ex->ple_ngram_size = (int)llb_cg_read_u64(&r, vt);
    else if (llb_cg_arch_key(k, arch, "ple.heads_per_ngram")) ex->ple_heads_per_ngram = (int)llb_cg_read_u64(&r, vt);
    else if (llb_cg_arch_key(k, arch, "ple.conv_kernel")) ex->ple_conv_kernel = (int)llb_cg_read_u64(&r, vt);
    else if (llb_cg_arch_key(k, arch, "ple.eos_token_id")) ex->ple_eos_token_id = (int)llb_cg_read_u64(&r, vt);
    else if (llb_cg_arch_key(k, arch, "ple.layer_multipliers") && vt == 9u) {
      uint32_t et = llb_cg_u32(&r); uint64_t n = llb_cg_u64(&r);
      for (uint64_t j = 0; j < n && !r.bad; j++) { uint64_t v = llb_cg_read_u64(&r, et); if (j < LLB_VK_R8_MAX_PLE_NGRAM) ex->ple_multipliers[j] = v; }
    } else if (llb_cg_arch_key(k, arch, "ple.head_offsets") && vt == 9u) {
      uint32_t et = llb_cg_u32(&r); uint64_t n = llb_cg_u64(&r);
      for (uint64_t j = 0; j < n && !r.bad; j++) { uint64_t v = llb_cg_read_u64(&r, et); if (j < LLB_VK_R8_MAX_PLE_HEADS) ex->ple_head_offsets[j] = v > UINT32_MAX ? UINT32_MAX : (uint32_t)v; }
    } else if (llb_cg_arch_key(k, arch, "ple.head_vocab_sizes") && vt == 9u) {
      uint32_t et = llb_cg_u32(&r); uint64_t n = llb_cg_u64(&r);
      for (uint64_t j = 0; j < n && !r.bad; j++) { uint64_t v = llb_cg_read_u64(&r, et); if (j < LLB_VK_R8_MAX_PLE_HEADS) ex->ple_head_vocab_sizes[j] = v > UINT32_MAX ? UINT32_MAX : (uint32_t)v; }
    } else llb_cg_skip(&r, vt);
    free(k);
  }
  free(rbuf);
  if (r.bad) return;
  if (ex->ple_ngram_size >= 2 && ex->ple_ngram_size <= LLB_VK_R8_MAX_PLE_NGRAM &&
      ex->ple_heads_per_ngram > 0 && ex->ple_heads_per_ngram <= LLB_VK_R8_MAX_PLE_HEADS / (ex->ple_ngram_size - 1)) ex->ple_n_heads = (ex->ple_ngram_size - 1) * ex->ple_heads_per_ngram;
  if (ex->ple_n_heads > 0 && meta->hp.n_embd > 0) ex->ple_head_dim = meta->hp.n_embd / ex->ple_n_heads;
  const LlbCgTensor* trb = llb_cg_find(meta, "blk.0.attn_rel_bias.weight");
  if (trb && trb->nd == 2) ex->d_rel = (int)trb->ne[0];
  const LlbCgTensor* te = llb_cg_find(meta, "token_embd.weight");
  if (te && te->nd >= 2) { int vm = (int)te->ne[1]; ex->vocab_unpadded = (meta->tok.n_vocab > 0 && meta->tok.n_vocab < vm) ? meta->tok.n_vocab : vm; }
}

static inline int llb_vk_r8_nvme_ple_init(LlbVkR8NvmePle* ple, const LlbCgMeta* meta, const LlbVkR8ExtraMeta* ex, int cache_mb) {
  memset(ple, 0, sizeof *ple); ple->fd = -1; ple->scale = 1.0f;
  const LlbCgTensor* t = llb_cg_find(meta, "per_layer_token_embd.weight");
  if (!t || t->nd != 2 || ex->ple_layer < 0 || ex->ple_n_heads <= 0 ||
      ex->ple_conv_kernel < 1 || ex->ple_ngram_size < 2 ||
      (int64_t)(ex->ple_conv_kernel - 1) * ex->ple_ngram_size >= 16 ||
      t->ne[0] == 0 || t->ne[0] > INT32_MAX || t->ne[1] > INT32_MAX ||
      t->ne[0] * (uint64_t)ex->ple_n_heads != (uint64_t)meta->hp.n_embd) return -1;
  for (int h = 0; h < ex->ple_n_heads; h++) {
    uint64_t off = ex->ple_head_offsets[h], count = ex->ple_head_vocab_sizes[h];
    if (count == 0 || off + count > t->ne[1]) return -1;
  }
  int bb = 0, el = 1;
  if (!llb_cg_type_info(t->ty, &bb, &el) || t->ne[0] % (uint64_t)el != 0 ||
      t->ne[0] / (uint64_t)el * (uint64_t)bb > LLB_VK_R8_PLE_MAX_RAW_ROW) return -1;
  ple->fd = meta->fds[t->file_idx]; ple->base_off = t->abs_off; ple->ty = t->ty;
  ple->head_dim = (uint32_t)t->ne[0]; ple->n_rows = t->ne[1];
  ple->row_bytes = (uint32_t)((t->ne[0] / (uint64_t)el) * (uint64_t)bb);
  if (ple->row_bytes == 0u || ple->row_bytes > LLB_VK_R8_PLE_MAX_RAW_ROW) { ple->disabled = 1; return -1; }
  const LlbCgTensor* ts = llb_cg_find(meta, "per_layer_token_embd.scale");
  if (ts && ts->bytes >= 4) {
    float sc = 1.0f;
    if (llb_cg_pread_exact(meta->fds[ts->file_idx], &sc, 4u, ts->abs_off) == 0 && isfinite(sc) && sc > 0.0f) ple->scale = sc;
  }
  uint64_t n_slots = ((uint64_t)(cache_mb > 0 ? cache_mb : 64) << 20) / sizeof(LlbVkR8PleSlot);
  uint32_t n_sets = 1024u;
  while ((uint64_t)n_sets * 8ull <= n_slots && n_sets < (1u << 20)) n_sets <<= 1;
  ple->n_sets = n_sets; ple->set_mask = n_sets - 1u;
  ple->slots = (LlbVkR8PleSlot*)malloc((size_t)n_sets * 4u * sizeof(LlbVkR8PleSlot));
  if (!ple->slots) return -1;
  for (uint32_t i = 0; i < n_sets * 4u; i++) { ple->slots[i].row_id = -1; ple->slots[i].stamp = 0u; }
  ple->clock = 1u;
  return 0;
}

static inline int llb_vk_r8_nvme_ple_gather(LlbVkR8NvmePle* ple, const LlbVkR8ExtraMeta* ex,
                                            const int32_t* toks, int M, int32_t* prev_hist, float* out_f32) {
  int nh = ex->ple_n_heads, hd = ex->ple_head_dim, ng = ex->ple_ngram_size, pg = ex->ple_heads_per_ngram, n_prev = ng - 1;
  int64_t eos = (int64_t)ex->ple_eos_token_id;
  for (int m = 0; m < M; m++) {
    int64_t ctx[LLB_VK_R8_MAX_PLE_NGRAM]; ctx[0] = (int64_t)toks[m];
    int cut = 0;
    for (int s = 1; s < ng; s++) {
      int32_t pt = cut ? -1 : prev_hist[s - 1];
      if (pt < 0 || (int64_t)pt == eos) cut = 1;
      ctx[s] = cut ? eos : (int64_t)pt;
    }
    int32_t rows[LLB_VK_R8_MAX_PLE_HEADS];
    for (int n = 2; n <= ng; n++) {
      uint64_t mixed = (uint64_t)ctx[0] * ex->ple_multipliers[0];
      for (int j = 1; j < n; j++) mixed ^= (uint64_t)ctx[j] * ex->ple_multipliers[j];
      for (int g = 0; g < pg; g++) {
        int h = (n - 2) * pg + g;
        rows[h] = (int32_t)(mixed % (uint64_t)ex->ple_head_vocab_sizes[h] + (uint64_t)ex->ple_head_offsets[h]);
      }
    }
    float* dst = out_f32 + (size_t)m * (size_t)nh * (size_t)hd;
    if (ple->disabled || ple->fd < 0) memset(dst, 0, (size_t)nh * (size_t)hd * sizeof(float));
    else for (int h = 0; h < nh; h++) {
      int32_t rid = rows[h]; float* hd_dst = dst + (size_t)h * (size_t)hd;
      if (rid < 0 || (uint64_t)rid >= ple->n_rows) { memset(hd_dst, 0, (size_t)hd * sizeof(float)); continue; }
      uint32_t set_i = ((uint32_t)rid * 2654435761u) & ple->set_mask;
      LlbVkR8PleSlot* set = &ple->slots[set_i * 4u];
      int hit = -1, lru = 0; uint32_t lru_st = UINT32_MAX;
      for (int w = 0; w < 4; w++) {
        if (set[w].row_id == rid) { hit = w; break; }
        if (set[w].row_id < 0) { lru = w; lru_st = 0u; }
        else if (set[w].stamp < lru_st) { lru_st = set[w].stamp; lru = w; }
      }
      int use = hit;
      if (hit >= 0) { set[hit].stamp = ++ple->clock; ple->hits++; }
      else {
        if (llb_cg_pread_exact(ple->fd, set[lru].raw, ple->row_bytes, ple->base_off + (uint64_t)rid * ple->row_bytes) != 0) return -1;
        set[lru].row_id = rid; set[lru].stamp = ++ple->clock; ple->misses++; use = lru;
      }
      llb_cg_dequant_row(set[use].raw, ple->ty, (int)ple->head_dim, hd_dst);
      if (ple->scale != 1.0f) for (uint32_t i = 0; i < ple->head_dim; i++) hd_dst[i] *= ple->scale;
    }
    for (int s = n_prev - 1; s > 0; s--) prev_hist[s] = prev_hist[s - 1];
    if (n_prev > 0) prev_hist[0] = toks[m];
  }
  return 0;
}

static inline void llb_vk_r8_barrier(LlbVkRuntime* rt) {
  VkMemoryBarrier mb;
  memset(&mb, 0, sizeof mb);
  mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  rt->vk.CmdPipelineBarrier(rt->cmd,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      0, 1u, &mb, 0u, NULL, 0u, NULL);
}

static inline int llb_vk_r8_dispatch(
    LlbVkRuntime* rt, int pid, const LlbVkR8PC* pc,
    uint32_t gx, uint32_t gy, uint32_t gz,
    int do_barrier, char* err, size_t cap) {
  if (gx == 0u || gy == 0u || gz == 0u) return 0;
  LlbVkR8Impl* impl = rt->r8.impl;
  if (!impl || pid < 0 || pid >= LLB_VKR8_PIPE_COUNT || !impl->pipes[pid]) {
    snprintf(err, cap, "R8 Vulkan pipeline %d not compiled/available", pid);
    return -1;
  }
  if (!rt->cmd_open && llb_vk_cmd_begin(rt, err, cap) != 0) return -1;
  rt->vk.CmdBindPipeline(rt->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl->pipes[pid]);
  rt->vk.CmdPushConstants(rt->cmd, impl->bda_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u,
                          (uint32_t)sizeof(*pc), pc);
  rt->vk.CmdDispatch(rt->cmd, gx, gy, gz);
  if (do_barrier) llb_vk_r8_barrier(rt);
  return 0;
}

static inline void llb_vk_r8_reset(LlbVkRuntime* rt) {
  if (!rt || !rt->r8.inited || !rt->r8.impl) return;
  LlbVkR8Impl* impl = rt->r8.impl;
  if (!rt->r8.is_gdn_model) return;
  char err[128] = {0};
  (void)llb_vk_flush(rt, err, sizeof err);
  if (llb_vk_cmd_begin(rt, err, sizeof err) == 0) {
    if (impl->d_gdn_conv_state.buf) {
      rt->vk.CmdFillBuffer(rt->cmd, impl->d_gdn_conv_state.buf, 0, impl->d_gdn_conv_state.bytes, 0u);
    }
    if (impl->d_gdn_ssm_state.buf) {
      rt->vk.CmdFillBuffer(rt->cmd, impl->d_gdn_ssm_state.buf, 0, impl->d_gdn_ssm_state.bytes, 0u);
    }
    (void)llb_vk_flush(rt, err, sizeof err);
  }
}

static inline void llb_vk_r8_free(LlbVkRuntime* rt) {
  if (!rt) return;
  LlbVkR8Impl* impl = rt->r8.impl;
  if (impl && rt->dev) {
    for (int i = 0; i < LLB_VKR8_PIPE_COUNT; i++) {
      if (impl->pipes[i]) rt->vk.DestroyPipeline(rt->dev, impl->pipes[i], NULL);
    }
    if (impl->bda_layout) rt->vk.DestroyPipelineLayout(rt->dev, impl->bda_layout, NULL);
    for (int il = 0; il < LLB_CG_MAX_LAYERS; il++) {
      llb_vk_free_buf(rt, &impl->layers[il].d_qn_kn);
      llb_vk_free_buf(rt, &impl->layers[il].d_rel_bias);
    }
    if (impl->args_ring_ptr && impl->d_args_ring.mem) {
      rt->vk.UnmapMemory(rt->dev, impl->d_args_ring.mem);
      impl->args_ring_ptr = NULL;
    }
    LlbVkBuf* bufs[] = {
      &impl->d_args_ring, &impl->d_rope_inv_freq, &impl->d_mtp_top_ids, &impl->d_mtp_moe_desc,
      &impl->d_stage_dev, &impl->d_x_euq_q8, &impl->d_q_or_qkv, &impl->d_attn_partial,
      &impl->d_gdn_conv_state, &impl->d_gdn_ssm_state,
      &impl->d_gdn_conv_out, &impl->d_gdn_alpha, &impl->d_gdn_beta,
      &impl->d_gdn_decay, &impl->d_gdn_betag,
      &impl->d_moe_descs, &impl->d_moe_exp_offs, &impl->d_moe_sorted_mk, &impl->d_moe_tiles, &impl->d_moe_down_tmp
    };
    for (size_t i = 0; i < sizeof(bufs) / sizeof(bufs[0]); i++) llb_vk_free_buf(rt, bufs[i]);
  }
  if (impl) {
    free(impl->nvme_ple.slots);
    if (impl->has_mtp_ext_meta) llb_cg_free(&impl->mtp_ext_meta);
  }
  free(impl);
  memset(&rt->r8, 0, sizeof rt->r8);
}

// Allocate `bytes` (256B aligned) from device-local BDA weight slabs
static inline int llb_vk_r8_slab_alloc(
    LlbVkRuntime* rt, uint64_t bytes,
    uint32_t* out_slab_idx, uint64_t* out_off, uint64_t* out_bda,
    char* err, size_t cap) {
  uint64_t align = (rt->buf_align > LLB_EUQ_PLANE_ALIGN) ? rt->buf_align : LLB_EUQ_PLANE_ALIGN;
  uint64_t need = llb_vk_align_up(bytes ? bytes : 256ull, align);
  int sidx = -1;
  uint64_t best_rem = UINT64_MAX;
  for (int i = 0; i < rt->n_slabs; i++) {
    if (rt->slabs[i].used + need <= rt->slabs[i].bytes) {
      uint64_t rem = rt->slabs[i].bytes - (rt->slabs[i].used + need);
      if (rem < best_rem) { best_rem = rem; sidx = i; }
    }
  }
  if (sidx < 0) {
    if (rt->n_slabs >= LLB_VK_MAX_SLABS) {
      snprintf(err, cap, "R8 exceeded max Vulkan weight slabs (%d)", LLB_VK_MAX_SLABS);
      return -1;
    }
    // Allocate large (>= 64 MiB) tensors exact-size to eliminate 256 MiB half-empty MoE slab waste!
    uint64_t slab_sz = (need >= (64ull << 20)) ? need : LLB_VK_SLAB_BYTES;
    sidx = rt->n_slabs;
    LlbVkSlab* sl = &rt->slabs[sidx];
    memset(sl, 0, sizeof *sl);
    VkBufferUsageFlags u = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                           VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                           VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    if (llb_vk_create_buf(rt, slab_sz, u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                          &sl->buf, &sl->mem, err, cap) != 0) return -1;
    sl->bytes = slab_sz;
    sl->used = 0;
    if (rt->has_bda && rt->vk.GetBufferDeviceAddress) {
      VkBufferDeviceAddressInfo bdi;
      memset(&bdi, 0, sizeof bdi);
      bdi.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
      bdi.buffer = sl->buf;
      sl->bda = rt->vk.GetBufferDeviceAddress(rt->dev, &bdi);
    }
    rt->n_slabs++;
  }
  LlbVkSlab* sl = &rt->slabs[sidx];
  uint64_t off = sl->used;
  sl->used += need;
  *out_slab_idx = (uint32_t)sidx;
  *out_off = off;
  *out_bda = sl->bda + off;
  return 0;
}

typedef struct {
  const LlbCgMeta*   meta;
  const LlbCgTensor* src;
  LlbVkTensor*       dst_raw;    // non-NULL for 1D/exempt raw tensors
  LlbVkR8Weight*     dst_w;      // non-NULL for 2D/3D weight matrices (EUQ-eligible)
  uint64_t           k_in;
  uint64_t           n_rows;     // per expert if 3D
  uint64_t           n_experts;  // 1 if 2D, E if 3D
  uint64_t           exp_stride; // raw GGUF expert stride if 3D
  int                force_f32;  // 1 => dequant F16/BF16 control/norm tensor to F32 on upload
} LlbVkR8Job;

static int llb_vk_r8_cmp_job(const void* a, const void* b) {
  const LlbVkR8Job* x = (const LlbVkR8Job*)a;
  const LlbVkR8Job* y = (const LlbVkR8Job*)b;
  if (x->meta != y->meta) return (x->meta < y->meta) ? -1 : 1;
  if (x->src->file_idx != y->src->file_idx) return (x->src->file_idx < y->src->file_idx) ? -1 : 1;
  return (x->src->abs_off < y->src->abs_off) ? -1 : (x->src->abs_off > y->src->abs_off);
}

static inline int llb_vk_r8_upload_raw_from_meta(
    LlbVkRuntime* rt, const LlbCgMeta* meta, const LlbCgTensor* src,
    LlbVkTensor* dst, uint64_t exp_stride, int force_f32, char* err, size_t cap) {
  memset(dst, 0, sizeof *dst);
  if (!force_f32 && meta == &rt->meta) {
    return llb_vk_slab_alloc_upload(rt, src, dst, exp_stride, err, cap);
  }
  uint64_t nelem = 1ull;
  for (uint32_t d = 0; d < src->nd; d++) nelem *= src->ne[d];
  uint64_t up_bytes = (force_f32 && src->ty != LLB_TY_F32) ? (nelem * 4ull) : src->bytes;
  uint32_t sidx = 0u; uint64_t off = 0ull, bda = 0ull;
  if (llb_vk_r8_slab_alloc(rt, up_bytes, &sidx, &off, &bda, err, cap) != 0) return -1;
  dst->buf = rt->slabs[sidx].buf; dst->offset = off; dst->bytes = up_bytes; dst->bda = bda;
  dst->ty = (force_f32 && src->ty != LLB_TY_F32) ? LLB_TY_F32 : src->ty;
  dst->exp_stride = exp_stride;
  rt->vram_weights_bytes += up_bytes;
  if (force_f32 && src->ty != LLB_TY_F32) {
    void* raw = malloc((size_t)src->bytes);
    float* f32 = (float*)malloc((size_t)up_bytes);
    if (!raw || !f32) { free(raw); free(f32); snprintf(err, cap, "oom f32 conv %s", src->name); return -1; }
    int rc = llb_cg_pread_exact(meta->fds[src->file_idx], raw, (size_t)src->bytes, src->abs_off);
    if (rc == 0) rc = llb_cg_dequant_row(raw, src->ty, (int)nelem, f32);
    if (rc == 0) rc = llb_vk_upload_raw(rt, dst->buf, off, f32, up_bytes, err, cap);
    free(raw); free(f32);
    return rc;
  }
  uint64_t done = 0ull;
  while (done < up_bytes) {
    uint64_t chunk = up_bytes - done;
    if (chunk > rt->stage_cap) chunk = rt->stage_cap;
    if (llb_cg_pread_exact(meta->fds[src->file_idx], rt->stage_ptr, (size_t)chunk, src->abs_off + done) != 0) {
      snprintf(err, cap, "pread(%s) failed", src->name); return -1;
    }
    if (llb_vk_cmd_begin(rt, err, cap) != 0) return -1;
    VkBufferCopy cp = { 0ull, off + done, chunk };
    rt->vk.CmdCopyBuffer(rt->cmd, rt->stage_buf, dst->buf, 1u, &cp);
    if (llb_vk_flush(rt, err, cap) != 0) return -1;
    done += chunk;
  }
  return 0;
}


// Upload or Streaming-GPU-Transcode a single 2D/3D weight into VRAM slabs (+ optional .eukc load/save)
static inline int llb_vk_r8_load_weight_job(
    LlbVkRuntime* rt, const LlbVkR8Job* job,
    const LlbEukcFile* eukc_in, int has_eukc_in,
    LlbEukcWriter* eukc_out, int has_eukc_out,
    uint8_t** save_buf, size_t* save_cap,
    char* err, size_t cap) {
  const LlbCgTensor* src = job->src;
  LlbVkR8Weight* W = job->dst_w;
  memset(W, 0, sizeof *W);
  uint32_t G = (uint32_t)rt->r8.euq_group_size;
  size_t nlen = strlen(src->name);
  int is_hi_prec_dense = (rt->n_experts > 1 && job->n_experts <= 1ull &&
                          (src->ty == LLB_TY_Q8_0 || src->ty == LLB_TY_BF16 || src->ty == LLB_TY_F16 || src->ty == LLB_TY_F32));
  int euq_exempt = is_hi_prec_dense ||
                   (strstr(src->name, "per_layer_token_embd") || strstr(src->name, "per_layer_model_proj") ||
                    strstr(src->name, "output_hc_") || strstr(src->name, "nextn.hc_head_") || strstr(src->name, "indexer.") ||
                    strstr(src->name, "ple_key") || strstr(src->name, "ple_value") || strstr(src->name, "ssm_beta_alpha") ||
                    strstr(src->name, "attn_rel") || strstr(src->name, "attn_sink") || strstr(src->name, "conv_proj") || strstr(src->name, "inp_gate") ||
                    (nlen >= 12u && strcmp(src->name + nlen - 12u, ".proj.weight") == 0));
  uint32_t euq_ty = euq_exempt ? 0u : llb_euq_ty_for_tensor(
      rt->r8.euq_mode, src->name, job->k_in, job->n_rows, G, rt->r8.euq_keep_lmhead);

  // Check if .eukc cartridge carries this tensor (may also infer format!)
  const LlbEukcTensorDesc* ed = (has_eukc_in && eukc_in) ? llb_eukc_find(eukc_in, src->name) : NULL;
  if (ed) {
    uint32_t ft = llb_eukc_fmt_to_euq_ty(ed->fmt);
    if (llb_ggml_is_euq(ft) && (ed->group_size == 64u || ed->group_size == 128u)) {
      euq_ty = ft;
      G = ed->group_size;
    } else {
      ed = NULL;
    }
  }

  if (euq_ty == 0u) {
    return llb_vk_r8_upload_raw_from_meta(rt, job->meta, src, &W->raw, job->exp_stride, 0, err, cap);
  }

  // Verify required runtime EUQ pipelines are compiled into this binary
  LlbVkR8Impl* impl = rt->r8.impl;
  int dec_pid = -1, til_pid = -1;
  if (euq_ty == LLB_TY_EUQ_H4)        { dec_pid = LLB_VKR8_EUQ_H4_DECODE;   til_pid = LLB_VKR8_EUQ_H4_TILED; }
  else if (euq_ty == LLB_TY_EUQ_LM4)  { dec_pid = LLB_VKR8_EUQ_LM4_DECODE;  til_pid = LLB_VKR8_EUQ_LM4_TILED; }
  else if (euq_ty == LLB_TY_EUQ_Q3H)  { dec_pid = LLB_VKR8_EUQ_Q3H_DECODE;  til_pid = LLB_VKR8_EUQ_Q3H_TILED; }
  else if (euq_ty == LLB_TY_EUQ_Q25H) { dec_pid = LLB_VKR8_EUQ_Q25H_DECODE; til_pid = LLB_VKR8_EUQ_Q25H_TILED; }
  if (!impl->pipes[LLB_VKR8_EUQ_FWHT_Q8] ||
      (job->n_experts > 1ull ? !impl->pipes[LLB_VKR8_MOE_EUQ]
                             : (!impl->pipes[dec_pid] || !impl->pipes[til_pid]))) {
    snprintf(err, cap, "EUQ format ty=%u shader not compiled into this binary (tensor %s); recompile with matching --euq",
             euq_ty, src->name);
    return -1;
  }

  uint64_t total_rows = job->n_rows * job->n_experts;
  uint64_t off0 = 0, off1 = 0, off2 = 0, p0_b = 0, p1_b = 0, p2_b = 0;
  uint64_t total_b = llb_euq_plane_offsets(euq_ty, total_rows, job->k_in, G,
                                           &off0, &off1, &off2, &p0_b, &p1_b, &p2_b);
  if (total_b == 0ull) {
    snprintf(err, cap, "llb_euq_plane_offsets failed for %s (ty=%u N=%llu K=%llu G=%u)",
             src->name, euq_ty, (unsigned long long)total_rows, (unsigned long long)job->k_in, G);
    return -1;
  }
  uint64_t ep0 = 0, ep1 = 0, ep2 = 0;
  if (job->n_experts > 1ull) {
    (void)llb_euq_plane_bytes(euq_ty, job->n_rows, job->k_in, G, &ep0, &ep1, &ep2);
  }

  uint32_t sidx = 0u;
  uint64_t base_off = 0ull, base_bda = 0ull;
  if (llb_vk_r8_slab_alloc(rt, total_b, &sidx, &base_off, &base_bda, err, cap) != 0) return -1;

  W->euq.offset_p0     = off0;
  W->euq.offset_p1     = off1;
  W->euq.offset_p2     = off2;
  W->euq.p0_bytes      = p0_b;
  W->euq.p1_bytes      = p1_b;
  W->euq.p2_bytes      = p2_b;
  W->euq.total_bytes   = total_b;
  W->euq.exp_stride_p0 = ep0;
  W->euq.exp_stride_p1 = ep1;
  W->euq.exp_stride_p2 = ep2;
  W->euq.ty            = euq_ty;
  W->euq.group_size    = G;
  W->euq.n_rows        = (uint32_t)job->n_rows;
  W->euq.k_in          = (uint32_t)job->k_in;
  W->euq.n_experts     = (uint32_t)job->n_experts;
  W->euq.slab_idx      = sidx;
  W->p0_bda            = base_bda + off0;
  W->p1_bda            = base_bda + off1;
  W->p2_bda            = p2_b ? (base_bda + off2) : 0ull;
  W->slab_base_off     = base_off;

  rt->vram_weights_bytes += total_b;
  rt->r8.vram_euq_bytes  += total_b;
  rt->r8.n_euq_tensors++;

  VkBuffer dst_buf = rt->slabs[sidx].buf;

  if (ed) {
    // Instant zero-transcode upload from mmap'd .eukc v1 planes!
    const void* src_p0 = llb_eukc_tensor_plane(eukc_in, ed, 0u);
    const void* src_p1 = llb_eukc_tensor_plane(eukc_in, ed, 1u);
    const void* src_p2 = p2_b ? llb_eukc_tensor_plane(eukc_in, ed, 2u) : NULL;
    if (!src_p0 || !src_p1 || (uint64_t)ed->plane_size[0] != p0_b || (uint64_t)ed->plane_size[1] != p1_b ||
        (p2_b && (!src_p2 || (uint64_t)ed->plane_size[2] != p2_b))) {
      snprintf(err, cap, ".eukc tensor '%s' plane size mismatch", src->name);
      return -1;
    }
    if (llb_vk_upload_raw(rt, dst_buf, base_off + off0, src_p0, p0_b, err, cap) != 0) return -1;
    if (llb_vk_upload_raw(rt, dst_buf, base_off + off1, src_p1, p1_b, err, cap) != 0) return -1;
    if (p2_b && llb_vk_upload_raw(rt, dst_buf, base_off + off2, src_p2, p2_b, err, cap) != 0) return -1;
    return 0;
  }

  // Streaming 64 MiB GPU GGUF -> EUQ Transcode (raw GGUF NEVER sits in VRAM!)
  if (!impl->pipes[LLB_VKR8_EUQ_TRANSCODE] || !impl->d_stage_dev.buf) {
    snprintf(err, cap, "R8 EUQ transcode shader/staging buffer missing");
    return -1;
  }
  uint64_t ne_row[4] = { job->k_in, 1ull, 1ull, 1ull };
  uint64_t raw_rb = llb_cg_tensor_bytes(src->ty, 1u, ne_row);
  if (raw_rb == 0ull || raw_rb > rt->stage_cap) {
    snprintf(err, cap, "invalid raw row bytes (%llu) for %s", (unsigned long long)raw_rb, src->name);
    return -1;
  }
  uint64_t max_rows = rt->stage_cap / raw_rb;
  if (max_rows == 0ull) max_rows = 1ull;
  if (max_rows > 65535ull) max_rows = 65535ull; // Vulkan guaranteed min maxComputeWorkGroupCount[1]

  uint64_t r0 = 0ull;
  uint32_t ng = (uint32_t)(job->k_in / (uint64_t)G);
  uint32_t gx = (ng + 3u) / 4u;
  while (r0 < total_rows) {
    uint64_t take = total_rows - r0;
    if (take > max_rows) take = max_rows;
    uint64_t chunk_b = take * raw_rb;
    if (llb_cg_pread_exact(job->meta->fds[src->file_idx], rt->stage_ptr, (size_t)chunk_b,
                           src->abs_off + r0 * raw_rb) != 0) {
      snprintf(err, cap, "pread(%s) failed during EUQ streaming transcode", src->name);
      return -1;
    }
    // Time ONLY GPU staging copy + EUQ transcode shader (exclude disk pread()!)
    double t0 = llb_vk_now_ms();
    if (llb_vk_cmd_begin(rt, err, cap) != 0) return -1;
    VkBufferCopy cp = { 0ull, 0ull, chunk_b };
    rt->vk.CmdCopyBuffer(rt->cmd, rt->stage_buf, impl->d_stage_dev.buf, 1u, &cp);
    VkMemoryBarrier mb;
    memset(&mb, 0, sizeof mb);
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    rt->vk.CmdPipelineBarrier(rt->cmd,
        VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
        0, 1u, &mb, 0u, NULL, 0u, NULL);

    LlbVkR8PC pc;
    memset(&pc, 0, sizeof pc);
    pc.p0 = impl->d_stage_dev.bda;
    pc.p1 = W->p0_bda;
    pc.p2 = W->p1_bda;
    pc.p3 = W->p2_bda;
    pc.u0 = (uint32_t)take;
    pc.u1 = (uint32_t)job->k_in;
    pc.u2 = src->ty;
    pc.u3 = euq_ty;
    pc.u4 = G;
    pc.u5 = (uint32_t)r0;
    pc.u6 = LLB_EUQ_RHT_SEED;
    if (llb_vk_r8_dispatch(rt, LLB_VKR8_EUQ_TRANSCODE, &pc, gx, (uint32_t)take, 1u, 0, err, cap) != 0) {
      return -1;
    }
    if (llb_vk_flush(rt, err, cap) != 0) return -1;
    rt->r8.transcode_ms += (llb_vk_now_ms() - t0);
    r0 += take;
  }

  // Optional `.eukc` v1 save
  if (has_eukc_out && eukc_out) {
    size_t need_host = (size_t)total_b;
    if (need_host > *save_cap) {
      uint8_t* nb = (uint8_t*)realloc(*save_buf, need_host);
      if (!nb) { snprintf(err, cap, "oom save_buf (%zu B)", need_host); return -1; }
      *save_buf = nb;
      *save_cap = need_host;
    }
    if (llb_vk_download_raw(rt, *save_buf, dst_buf, base_off, total_b, err, cap) != 0) return -1;
    const void* pls[LLB_EUKC_MAX_PLANES] = {
      *save_buf + off0, *save_buf + off1, p2_b ? (*save_buf + off2) : NULL, NULL, NULL, NULL
    };
    uint64_t szs[LLB_EUKC_MAX_PLANES] = { p0_b, p1_b, p2_b, 0, 0, 0 };
    uint32_t ndim = (job->n_experts > 1ull) ? 3u : 2u;
    uint64_t shp[4] = { job->k_in, job->n_rows, job->n_experts, 1ull };
    uint32_t tflags = LLB_EUKC_TFLAG_HADAMARD | LLB_EUKC_TFLAG_SPLIT_PLANE |
                      ((G == 128u) ? LLB_EUKC_TFLAG_G128 : 0u);
    if (llb_eukc_write_add_tensor(eukc_out, src->name, euq_ty, tflags, ndim, shp,
                                  G, G, LLB_EUQ_RHT_SEED, pls, szs, err, cap) != 0) {
      return -1;
    }
  }
  return 0;
}

// ---- Unified Composable Graph Vulkan 1.3 Initialization (0 global singletons!) ----
static inline int llb_vk_r8_init_graph(
    LlbVkRuntime* rt, const LlbComposableGraph* graph_in, const char* mtp_path,
    int ctx_cap, const char* vk_device_pref,
    int enable_profile, char* err, size_t err_cap) {
  const LlbVkArchSpec* sp = &rt->spec;
  const LlbCgHParams* hp = &rt->meta.hp;
  const LlbEuqCliOpts* cli = llb_euq_global_cli_opts();

  memset(&rt->r8, 0, sizeof rt->r8);
  rt->r8.euq_mode         = rt->gplan.euq_mode;
  rt->r8.euq_group_size   = (rt->gplan.euq_group_size == 128) ? 128 : 64;
  rt->r8.euq_keep_lmhead  = rt->gplan.euq_keep_lmhead ? 1 : 0;
  rt->r8.gdn_prefill_mode = rt->gplan.gdn_prefill_mode;
  rt->r8.euq_save_path    = cli ? cli->euq_save_path : NULL;
  rt->r8.euq_load_path    = cli ? cli->euq_load_path : NULL;

  LlbEukcFile eukc_in; int has_eukc_in = 0;
  memset(&eukc_in, 0, sizeof eukc_in); eukc_in.fd = -1;
  if (rt->r8.euq_load_path && rt->r8.euq_load_path[0]) {
    if (llb_eukc_open(&eukc_in, rt->r8.euq_load_path, 1, err, err_cap) != 0) return -1;
    has_eukc_in = 1; rt->r8.eukc_loaded = 1;
    if (rt->r8.euq_mode <= LLB_EUQ_OFF) {
      int pm = llb_euq_mode_from_str(eukc_in.hdr.profile);
      if (pm > LLB_EUQ_OFF) rt->r8.euq_mode = pm;
      else if (eukc_in.hdr.n_tensors > 0u) {
        uint32_t ft = llb_eukc_fmt_to_euq_ty(eukc_in.toc[0].fmt);
        if (ft == LLB_TY_EUQ_H4) rt->r8.euq_mode = LLB_EUQ_H4;
        else if (ft == LLB_TY_EUQ_LM4) rt->r8.euq_mode = LLB_EUQ_LM4;
        else if (ft == LLB_TY_EUQ_Q3H) rt->r8.euq_mode = LLB_EUQ_Q3H;
        else if (ft == LLB_TY_EUQ_Q25H) rt->r8.euq_mode = LLB_EUQ_Q25H;
      }
      rt->gplan.euq_mode = rt->r8.euq_mode;
    }
  }

  LlbComposableGraph g_local;
  if (graph_in) {
    if (llb_cg_graph_validate(graph_in) != 0) {
      if (has_eukc_in) llb_eukc_close(&eukc_in);
      snprintf(err, err_cap, "invalid LlbComposableGraph passed to Vulkan runtime"); return -1;
    }
    g_local = *graph_in;
  } else {
    if (llb_cg_graph_from_hparams(hp, &g_local) != 0) {
      if (has_eukc_in) llb_eukc_close(&eukc_in);
      snprintf(err, err_cap, "llb_cg_graph_from_hparams failed"); return -1;
    }
    if (sp->embed_scale_sqrtd && g_local.embed_scale == 1.0f) g_local.embed_scale = sqrtf((float)hp->n_embd);
    if (sp->has_softcap && g_local.logit_softcap <= 0.0f) g_local.logit_softcap = hp->final_logit_softcapping;
    for (uint16_t i = 0; i < g_local.n_phys_layers; i++) {
      char nm[96];
      LlbLayerOpSpec* L = &g_local.layers[i];
      if (sp->qk_norm && L->token_mixer == LLB_TMIX_ATTN) L->attn_flags |= LLB_ATTN_FLAG_QK_NORM;
      if (sp->qkv_bias && L->token_mixer == LLB_TMIX_ATTN) L->attn_flags |= LLB_ATTN_FLAG_QKV_BIAS;
      if (sp->attn_out_gate && !hp->attn_q_interleaved_gate && L->token_mixer == LLB_TMIX_ATTN) L->attn_flags |= LLB_ATTN_FLAG_OUT_GATE_SIGMOID_PRE_O;
      if (sp->sandwich_norm && L->norm_topo == LLB_NORM_PRENORM) L->norm_topo = LLB_NORM_SANDWICH;
      L->ffn_act = (uint8_t)sp->ffn_act;
      snprintf(nm, sizeof nm, "blk.%u.ffn_gate_up_exps.weight", (unsigned)i);
      if (llb_cg_find(&rt->meta, nm)) L->moe_gu_layout = LLB_MOE_GU_FUSED_SPLIT;
      snprintf(nm, sizeof nm, "blk.%u.exp_probs_b.bias", (unsigned)i);
      if (llb_cg_find(&rt->meta, nm)) L->moe_router = LLB_MOE_ROUTER_SIGMOID_BIAS;
      snprintf(nm, sizeof nm, "blk.%u.ffn_gate_inp.scale", (unsigned)i);
      if (llb_cg_find(&rt->meta, nm)) L->moe_router = LLB_MOE_ROUTER_NORM_SCALE;
      snprintf(nm, sizeof nm, "blk.%u.ffn_down_exps.scale", (unsigned)i);
      if (llb_cg_find(&rt->meta, nm)) L->moe_has_down_scale = 1u;
      snprintf(nm, sizeof nm, "blk.%u.post_ffw_norm_1.weight", (unsigned)i);
      if (llb_cg_find(&rt->meta, nm)) L->norm_topo = LLB_NORM_POST3_SCALE;
    }
  }
  int n_phys = (int)g_local.n_phys_layers;
  rt->r8.is_gdn_model = llb_cg_graph_has_op(&g_local, LLB_OP_GDN_RECURRENT);
  rt->n_experts = hp->n_experts > 0 ? hp->n_experts : sp->n_experts;
  rt->n_experts_used = hp->n_experts_used > 0 ? hp->n_experts_used : sp->n_experts_used;
  rt->expert_ffn_dim = hp->expert_ffn_dim > 0 ? hp->expert_ffn_dim : sp->expert_ffn_dim;
  rt->shared_expert_ffn_dim = hp->shared_expert_ffn_dim > 0 ? hp->shared_expert_ffn_dim : sp->shared_expert_ffn_dim;
  rt->moe_gating_func = hp->has_moe_gating_func ? hp->moe_gating_func : sp->moe_gating_func;
  rt->expert_weights_scale = (hp->has_expert_weights_scale && hp->expert_weights_scale > 0.0f)
                                 ? hp->expert_weights_scale
                                 : (sp->expert_weights_scale > 0.0f ? sp->expert_weights_scale : 1.0f);

  if (llb_vk_init_device(rt, vk_device_pref, err, err_cap) != 0) { if (has_eukc_in) llb_eukc_close(&eukc_in); return -1; }
  if (!rt->has_bda || !rt->vk.GetBufferDeviceAddress) {
    if (has_eukc_in) llb_eukc_close(&eukc_in);
    snprintf(err, err_cap, "Vulkan 1.3 BDA required on %s", rt->device_name); return -1;
  }
  if (rt->r8.euq_mode > LLB_EUQ_OFF && !rt->has_dp4a) {
    if (has_eukc_in) llb_eukc_close(&eukc_in);
    snprintf(err, err_cap, "Vulkan 1.3 DP4A required for EUQ on %s", rt->device_name); return -1;
  }
  if (enable_profile && rt->ts_valid_bits > 0u && rt->ts_period_ns > 0.0f) {
    VkQueryPoolCreateInfo qpci; memset(&qpci, 0, sizeof qpci);
    qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP; qpci.queryCount = LLB_VK_TS_MAXQ;
    if (rt->vk.CreateQueryPool(rt->dev, &qpci, NULL, &rt->ts_pool) == VK_SUCCESS) rt->use_ts_queries = 1;
  }

  LlbVkR8Impl* impl = (LlbVkR8Impl*)calloc(1, sizeof(LlbVkR8Impl));
  if (!impl) { if (has_eukc_in) llb_eukc_close(&eukc_in); snprintf(err, err_cap, "oom LlbVkR8Impl"); return -1; }
  rt->r8.impl = impl;
  impl->graph = g_local;
  rt->r8.has_graph = 1;
  llb_vk_r8_read_extra_meta(&rt->meta, &impl->ex);
  impl->hc_streams  = (g_local.stream_topo == LLB_STREAM_HC4) ? (uint32_t)(impl->ex.hc_count >= 2 ? impl->ex.hc_count : 4) : 1u;
  impl->hc_low_rank = (uint32_t)(impl->ex.hc_low_rank > 0 ? impl->ex.hc_low_rank : 256);

  // Coherent 4 MiB BDA args ring (prefer ReBAR DEVICE_LOCAL|HOST_VISIBLE VRAM -> L2 cached, 0 PCIe stall!)
  {
    VkBufferUsageFlags u = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    if (llb_vk_create_buf(rt, LLB_VK_R8_ARGS_RING_BYTES, u,
                          VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0,
                          &impl->d_args_ring.buf, &impl->d_args_ring.mem, err, err_cap) != 0 &&
        llb_vk_create_buf(rt, LLB_VK_R8_ARGS_RING_BYTES, u,
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0,
                          &impl->d_args_ring.buf, &impl->d_args_ring.mem, err, err_cap) != 0) {
      if (has_eukc_in) llb_eukc_close(&eukc_in); return -1;
    }
    impl->d_args_ring.bytes = LLB_VK_R8_ARGS_RING_BYTES;
    VkBufferDeviceAddressInfo bdi; memset(&bdi, 0, sizeof bdi);
    bdi.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO; bdi.buffer = impl->d_args_ring.buf;
    impl->d_args_ring.bda = rt->vk.GetBufferDeviceAddress(rt->dev, &bdi);
    if (rt->vk.MapMemory(rt->dev, impl->d_args_ring.mem, 0, LLB_VK_R8_ARGS_RING_BYTES, 0, &impl->args_ring_ptr) != VK_SUCCESS) {
      if (has_eukc_in) llb_eukc_close(&eukc_in); snprintf(err, err_cap, "vkMapMemory(args_ring) failed"); return -1;
    }
  }

  // Zero-descriptor BDA pipeline layout + compile all embedded SPIR-V shaders (<= 48)
  {
    VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0u, (uint32_t)sizeof(LlbVkR8PC) };
    VkPipelineLayoutCreateInfo plci; memset(&plci, 0, sizeof plci);
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.pushConstantRangeCount = 1u; plci.pPushConstantRanges = &pcr;
    if (rt->vk.CreatePipelineLayout(rt->dev, &plci, NULL, &impl->bda_layout) != VK_SUCCESS) {
      if (has_eukc_in) llb_eukc_close(&eukc_in); snprintf(err, err_cap, "R8 vkCreatePipelineLayout failed"); return -1;
    }
  }
  int n_r8 = sp->n_r8_shaders > LLB_VK_R8_MAX_SHADERS ? LLB_VK_R8_MAX_SHADERS : sp->n_r8_shaders;
  for (int i = 0; i < n_r8; i++) {
    const LlbVkR8ShaderBlob* blob = &sp->r8_shaders[i];
    int pid = llb_vk_r8_name_to_id(blob->name);
    if (pid < 0 || pid >= LLB_VKR8_PIPE_COUNT || impl->pipes[pid]) continue;
    if (!blob->data || blob->size < 20u || (blob->size & 3u) != 0u) {
      if (has_eukc_in) llb_eukc_close(&eukc_in); snprintf(err, err_cap, "invalid R8 SPIR-V '%s'", blob->name ? blob->name : "?"); return -1;
    }
    VkShaderModuleCreateInfo smci; memset(&smci, 0, sizeof smci);
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO; smci.codeSize = blob->size; smci.pCode = (const uint32_t*)blob->data;
    VkShaderModule sm = VK_NULL_HANDLE;
    if (rt->vk.CreateShaderModule(rt->dev, &smci, NULL, &sm) != VK_SUCCESS) {
      if (has_eukc_in) llb_eukc_close(&eukc_in); snprintf(err, err_cap, "vkCreateShaderModule('%s') failed", blob->name); return -1;
    }
    VkComputePipelineCreateInfo cp; memset(&cp, 0, sizeof cp);
    cp.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO; cp.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cp.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; cp.stage.module = sm; cp.stage.pName = "main"; cp.layout = impl->bda_layout;
    VkResult pr = rt->vk.CreateComputePipelines(rt->dev, VK_NULL_HANDLE, 1u, &cp, NULL, &impl->pipes[pid]);
    rt->vk.DestroyShaderModule(rt->dev, sm, NULL);
    if (pr != VK_SUCCESS) {
      if (has_eukc_in) llb_eukc_close(&eukc_in); snprintf(err, err_cap, "vkCreateComputePipelines('%s')=%d", blob->name, (int)pr); return -1;
    }
    rt->r8.n_pipes_ready++;
  }
  if (!impl->pipes[LLB_VKR8_EMBED] || !impl->pipes[LLB_VKR8_RMSNORM_RES] ||
      !impl->pipes[LLB_VKR8_LINEAR_GGUF_DECODE] || !impl->pipes[LLB_VKR8_ARGMAX]) {
    if (has_eukc_in) llb_eukc_close(&eukc_in); snprintf(err, err_cap, "missing core Vulkan BDA pipelines (n=%d)", n_r8); return -1;
  }

  // Resolve GDN & attention max dims across all layers
  impl->rope_dim = (uint32_t)((hp->rope_dim > 0) ? hp->rope_dim : hp->head_dim);
  impl->interleaved_q_gate = hp->attn_q_interleaved_gate ? 1 : 0;
  impl->max_hd = (uint32_t)(hp->head_dim > 0 ? hp->head_dim : 128);
  impl->max_nkv = (uint32_t)(hp->n_head_kv > 0 ? hp->n_head_kv : 1);
  for (int il = 0; il < n_phys; il++) {
    if (g_local.layers[il].token_mixer == LLB_TMIX_ATTN) {
      if (g_local.layers[il].head_dim > impl->max_hd) impl->max_hd = g_local.layers[il].head_dim;
      if (g_local.layers[il].n_head_kv > impl->max_nkv) impl->max_nkv = g_local.layers[il].n_head_kv;
    }
  }
  if (rt->r8.is_gdn_model) {
    impl->n_k_heads   = (uint32_t)(hp->ssm_group_count > 0 ? hp->ssm_group_count : 16);
    impl->n_v_heads   = (uint32_t)(hp->ssm_time_step_rank > 0 ? hp->ssm_time_step_rank : 32);
    impl->d_state     = (uint32_t)(hp->ssm_state_size > 0 ? hp->ssm_state_size : 128);
    impl->conv_kernel = (uint32_t)(hp->ssm_conv_kernel > 0 ? hp->ssm_conv_kernel : 4);
    impl->value_dim   = (uint32_t)((hp->ssm_inner_size > 0) ? hp->ssm_inner_size : (int)(impl->n_v_heads * impl->d_state));
    impl->conv_dim    = 2u * impl->n_k_heads * impl->d_state + impl->value_dim;
    if ((impl->d_state != 32u && impl->d_state != 64u && impl->d_state != 128u) || impl->conv_kernel != 4u ||
        impl->n_k_heads == 0u || impl->n_v_heads == 0u || (impl->n_v_heads % impl->n_k_heads) != 0u) {
      if (has_eukc_in) llb_eukc_close(&eukc_in);
      snprintf(err, err_cap, "unsupported GDN dims k=%u ds=%u nk=%u nv=%u", impl->conv_kernel, impl->d_state, impl->n_k_heads, impl->n_v_heads);
      return -1;
    }
  }
  if (rt->r8.euq_mode > LLB_EUQ_OFF) {
    if (llb_vk_alloc_dev_buf(rt, LLB_VK_R8_STAGE_BYTES, &impl->d_stage_dev, err, err_cap) != 0) {
      if (has_eukc_in) llb_eukc_close(&eukc_in); return -1;
    }
  }

  // Resolve vocab matrix size vs active (unpadded) vocab size
  const LlbCgTensor* te_t = llb_cg_find(&rt->meta, "token_embd.weight");
  uint64_t D_u = (uint64_t)hp->n_embd;
  uint64_t V_mat = (te_t && te_t->nd >= 2) ? te_t->ne[1] : (uint64_t)hp->n_vocab;
  impl->v_mat = (uint32_t)V_mat;
  impl->v_active = (impl->ex.vocab_unpadded > 0 && (uint64_t)impl->ex.vocab_unpadded <= V_mat) ? (uint32_t)impl->ex.vocab_unpadded : (uint32_t)V_mat;

  // Gather graph-driven upload/transcode jobs
  int max_jobs = (n_phys + 2) * 56 + 32;
  LlbVkR8Job* jobs = (LlbVkR8Job*)calloc((size_t)max_jobs, sizeof *jobs);
  if (!jobs) { if (has_eukc_in) llb_eukc_close(&eukc_in); snprintf(err, err_cap, "oom R8 jobs"); return -1; }
  int nj = 0;

  #define R8_ADD_F32(M_, nm, dp, opt) do { \
    const LlbCgTensor* _t = llb_cg_find((M_), nm); \
    if (!_t) { if (!(opt)) { free(jobs); if (has_eukc_in) llb_eukc_close(&eukc_in); snprintf(err, err_cap, "missing tensor: %s", nm); return -1; } } \
    else { jobs[nj].meta = (M_); jobs[nj].src = _t; jobs[nj].dst_raw = (dp); jobs[nj].force_f32 = 1; nj++; } \
  } while (0)
  #define R8_ADD_RAW(M_, nm, dp, opt) do { \
    const LlbCgTensor* _t = llb_cg_find((M_), nm); \
    if (!_t) { if (!(opt)) { free(jobs); if (has_eukc_in) llb_eukc_close(&eukc_in); snprintf(err, err_cap, "missing tensor: %s", nm); return -1; } } \
    else if (!llb_vk_r8_is_weight_ty(_t->ty) || !llb_vk_r8_check_k_align(_t->ty, _t->ne[0])) { \
      free(jobs); if (has_eukc_in) llb_eukc_close(&eukc_in); snprintf(err, err_cap, "invalid raw tensor %s ty=%u", nm, _t->ty); return -1; \
    } else { jobs[nj].meta = (M_); jobs[nj].src = _t; jobs[nj].dst_raw = (dp); nj++; } \
  } while (0)
  #define R8_ADD_W2D(M_, nm, wp, opt) do { \
    const LlbCgTensor* _t = llb_cg_find((M_), nm); \
    if (!_t) { if (!(opt)) { free(jobs); if (has_eukc_in) llb_eukc_close(&eukc_in); snprintf(err, err_cap, "missing weight: %s", nm); return -1; } } \
    else if (!llb_vk_r8_is_weight_ty(_t->ty) || _t->nd != 2 || !llb_vk_r8_check_k_align(_t->ty, _t->ne[0])) { \
      free(jobs); if (has_eukc_in) llb_eukc_close(&eukc_in); snprintf(err, err_cap, "invalid 2D weight %s ty=%u [%llu,%llu]", nm, _t->ty, (unsigned long long)_t->ne[0], (unsigned long long)_t->ne[1]); return -1; \
    } else { jobs[nj].meta = (M_); jobs[nj].src = _t; jobs[nj].dst_w = (wp); jobs[nj].k_in = _t->ne[0]; jobs[nj].n_rows = _t->ne[1]; jobs[nj].n_experts = 1ull; nj++; } \
  } while (0)
  #define R8_ADD_W3D(M_, nm, wp, e_exp) do { \
    const LlbCgTensor* _t = llb_cg_find((M_), nm); \
    if (!_t) { free(jobs); if (has_eukc_in) llb_eukc_close(&eukc_in); snprintf(err, err_cap, "missing 3D MoE: %s", nm); return -1; } \
    uint64_t _st = llb_cg_expert_stride(_t, _t->ne[0], _t->ne[1], (uint64_t)(e_exp)); \
    if (!llb_vk_r8_is_weight_ty(_t->ty) || _st == 0 || !llb_vk_r8_check_k_align(_t->ty, _t->ne[0])) { \
      free(jobs); if (has_eukc_in) llb_eukc_close(&eukc_in); snprintf(err, err_cap, "invalid 3D MoE %s ty=%u", nm, _t->ty); return -1; \
    } \
    jobs[nj].meta = (M_); jobs[nj].src = _t; jobs[nj].dst_w = (wp); jobs[nj].k_in = _t->ne[0]; jobs[nj].n_rows = _t->ne[1]; jobs[nj].n_experts = (uint64_t)(e_exp); jobs[nj].exp_stride = _st; nj++; \
  } while (0)

  R8_ADD_RAW(&rt->meta, "token_embd.weight", &rt->tok_embd, 0);
  R8_ADD_F32(&rt->meta, "token_embd_norm.weight", &impl->tok_embd_norm, 1);
  R8_ADD_F32(&rt->meta, "output_norm.weight", &rt->output_norm, (g_local.stream_topo == LLB_STREAM_HC4) ? 1 : 0);
  if (llb_cg_graph_has_op(&g_local, LLB_OP_RES_ATTNRES_LOOP)) R8_ADD_F32(&rt->meta, "output_res_query.weight", &impl->out_res_q, 1);
  if (llb_cg_graph_has_op(&g_local, LLB_OP_RES_HC4)) {
    R8_ADD_F32(&rt->meta, "output_hc_norm.weight", &impl->out_hc_norm, 0);
    R8_ADD_RAW(&rt->meta, "output_hc_down.weight", &impl->out_hc_down, 0);
    R8_ADD_RAW(&rt->meta, "output_hc_up.weight",   &impl->out_hc_up,   0);
  }
  int has_untied_output = (llb_cg_find(&rt->meta, "output.weight") != NULL);
  if (has_untied_output) R8_ADD_W2D(&rt->meta, "output.weight", &impl->output_w, 0);
  if (llb_cg_graph_has_op(&g_local, LLB_OP_PLE_VRAM)) {
    R8_ADD_RAW(&rt->meta, "per_layer_token_embd.weight", &impl->ple_tok_embd, 0);
    R8_ADD_W2D(&rt->meta, "per_layer_model_proj.weight", &impl->ple_model_proj, 0);
    R8_ADD_F32(&rt->meta, "per_layer_proj_norm.weight",  &impl->ple_proj_norm, 1);
    const LlbCgTensor* tpn = llb_cg_find(&rt->meta, "per_layer_proj_norm.weight");
    const LlbCgTensor* tpe = llb_cg_find(&rt->meta, "per_layer_token_embd.weight");
    impl->ple_dim = (hp->ple_dim > 0) ? (uint32_t)hp->ple_dim
                    : (tpn ? (uint32_t)tpn->ne[0] : (tpe && n_phys > 0 ? (uint32_t)(tpe->ne[0] / (uint64_t)n_phys) : 256u));
  }
  if (llb_cg_graph_has_op(&g_local, LLB_OP_PLE_NVME_LRU)) {
    // ZERO VRAM upload for per_layer_token_embd.weight (host pread + 64 MiB 4-way RAM LRU!)
    if (llb_vk_r8_nvme_ple_init(&impl->nvme_ple, &rt->meta, &impl->ex, 64) != 0) {
      free(jobs); if (has_eukc_in) llb_eukc_close(&eukc_in); snprintf(err, err_cap, "NVMe PLE init failed"); return -1;
    }
    rt->r8.nvme_ple_vram_bytes = 0ull;
  }

  // Precompute optional top-level rope_freqs.weight divisor table on host -> GPU F32 inv_freq[]
  {
    const LlbCgTensor* trf = llb_cg_find(&rt->meta, "rope_freqs.weight");
    if (trf && trf->ne[0] > 0u) {
      uint32_t nf = (uint32_t)trf->ne[0];
      void* raw = malloc((size_t)trf->bytes);
      float* f32 = (float*)malloc((size_t)nf * sizeof(float));
      if (raw && f32 && llb_cg_pread_exact(rt->meta.fds[trf->file_idx], raw, (size_t)trf->bytes, trf->abs_off) == 0 &&
          llb_cg_dequant_row(raw, trf->ty, (int)nf, f32) == 0) {
        double theta = (hp->rope_theta > 0.0f) ? (double)hp->rope_theta : 1000000.0;
        uint32_t rdim_rf = 2u * nf;
        for (uint32_t p = 0; p < nf; p++) {
          float div = f32[p];
          f32[p] = (div >= 1e20f || !isfinite(div) || div <= 0.0f) ? 0.0f : (float)(pow(theta, -2.0 * (double)p / (double)rdim_rf) / (double)div);
        }
        if (llb_vk_alloc_dev_buf(rt, (uint64_t)nf * 4ull, &impl->d_rope_inv_freq, err, err_cap) != 0 ||
            llb_vk_upload_raw(rt, impl->d_rope_inv_freq.buf, 0ull, f32, (uint64_t)nf * 4ull, err, err_cap) != 0) {
          free(raw); free(f32); free(jobs); if (has_eukc_in) llb_eukc_close(&eukc_in); return -1;
        }
      }
      free(raw); free(f32);
    }
  }

  int gdn_counter = 0, fa_counter = 0;
  for (int il = 0; il < n_phys; il++) {
    char nm[128];
    const LlbLayerOpSpec* LS = &g_local.layers[il];
    LlbVkR8Layer* L = &impl->layers[il];
    LlbVkLayer* BL = &rt->layers[il];
    L->is_gdn = (LS->token_mixer == LLB_TMIX_GDN) ? 1 : 0;
    L->hd = LS->head_dim ? LS->head_dim : (uint32_t)hp->head_dim;
    L->n_kv = LS->n_head_kv ? LS->n_head_kv : (uint32_t)hp->n_head_kv;
    BL->is_swa = (!L->is_gdn && (LS->attn_flags & LLB_ATTN_FLAG_IS_SWA)) ? 1 : 0;
    BL->use_rope = (LS->attn_flags & LLB_ATTN_FLAG_RELPOS_SINK) ? 0 : ((sp->rope_style == 2) ? 0 : (sp->rope_swa_only ? BL->is_swa : 1));

    // Stream / Norm weights
    if (g_local.stream_topo == LLB_STREAM_HC4) {
      snprintf(nm, sizeof nm, "blk.%d.hc_attn_norm.weight", il);        R8_ADD_F32(&rt->meta, nm, &L->hc_attn_norm, 0);
      snprintf(nm, sizeof nm, "blk.%d.hc_attn_down_inject.weight", il); R8_ADD_RAW(&rt->meta, nm, &L->hc_attn_di,   0);
      snprintf(nm, sizeof nm, "blk.%d.hc_attn_up.weight", il);          R8_ADD_RAW(&rt->meta, nm, &L->hc_attn_up,   0);
      snprintf(nm, sizeof nm, "blk.%d.hc_ffn_norm.weight", il);         R8_ADD_F32(&rt->meta, nm, &L->hc_ffn_norm,  0);
      snprintf(nm, sizeof nm, "blk.%d.hc_ffn_down_inject.weight", il);  R8_ADD_RAW(&rt->meta, nm, &L->hc_ffn_di,    0);
      snprintf(nm, sizeof nm, "blk.%d.hc_ffn_up.weight", il);           R8_ADD_RAW(&rt->meta, nm, &L->hc_ffn_up,    0);
    } else if (g_local.stream_topo == LLB_STREAM_ATTNRES_LOOP) {
      snprintf(nm, sizeof nm, "blk.%d.attn_res_query.weight", il); R8_ADD_F32(&rt->meta, nm, &L->attn_res_q, 1);
      snprintf(nm, sizeof nm, "blk.%d.ffn_res_query.weight", il);  R8_ADD_F32(&rt->meta, nm, &L->ffn_res_q,  1);
      snprintf(nm, sizeof nm, "blk.%d.attn_q_inp_norm.weight", il);
      if (llb_cg_find(&rt->meta, nm)) {
        R8_ADD_F32(&rt->meta, nm, &L->attn_norm, 0);
        snprintf(nm, sizeof nm, "blk.%d.attn_k_inp_norm.weight", il); R8_ADD_F32(&rt->meta, nm, &L->k_inp_norm, 1);
        snprintf(nm, sizeof nm, "blk.%d.attn_v_inp_norm.weight", il); R8_ADD_F32(&rt->meta, nm, &L->v_inp_norm, 1);
      } else {
        snprintf(nm, sizeof nm, "blk.%d.attn_norm.weight", il); R8_ADD_F32(&rt->meta, nm, &L->attn_norm, 0);
      }
      snprintf(nm, sizeof nm, "blk.%d.ffn_norm.weight", il); R8_ADD_F32(&rt->meta, nm, &L->ffn_norm, 0);
      snprintf(nm, sizeof nm, "blk.%d.loop_msg_query.weight", il);
      if (llb_cg_find(&rt->meta, nm)) {
        L->has_loop_ctrl = 1;
        R8_ADD_F32(&rt->meta, nm, &L->loop_msg_q, 0);
        static const char* const chs[4] = { "q", "k", "v", "ffn" };
        for (int c = 0; c < 4; c++) {
          snprintf(nm, sizeof nm, "blk.%d.loop_%s_ctrl_down.weight", il, chs[c]);   R8_ADD_F32(&rt->meta, nm, &L->ctrl_wd[c], 0);
          snprintf(nm, sizeof nm, "blk.%d.loop_%s_ctrl_gain.weight", il, chs[c]);   R8_ADD_F32(&rt->meta, nm, &L->ctrl_wg[c], 0);
          snprintf(nm, sizeof nm, "blk.%d.loop_%s_ctrl_forget.weight", il, chs[c]); R8_ADD_F32(&rt->meta, nm, &L->ctrl_wf[c], 0);
        }
      }
    } else {
      snprintf(nm, sizeof nm, "blk.%d.attn_norm.weight", il); R8_ADD_F32(&rt->meta, nm, &L->attn_norm, 0);
      snprintf(nm, sizeof nm, "blk.%d.post_attention_norm.weight", il);
      const LlbCgTensor* tpa = llb_cg_find(&rt->meta, nm);
      snprintf(nm, sizeof nm, "blk.%d.ffn_norm.weight", il);
      if (llb_cg_find(&rt->meta, nm)) {
        R8_ADD_F32(&rt->meta, nm, &L->ffn_norm, 0);
        if (tpa) { snprintf(nm, sizeof nm, "blk.%d.post_attention_norm.weight", il); R8_ADD_F32(&rt->meta, nm, &L->attn_post_norm, 1); }
      } else {
        snprintf(nm, sizeof nm, "blk.%d.post_attention_norm.weight", il); R8_ADD_F32(&rt->meta, nm, &L->ffn_norm, 0);
      }
      snprintf(nm, sizeof nm, "blk.%d.post_ffw_norm.weight", il);      R8_ADD_F32(&rt->meta, nm, &L->ffn_post_norm, 1);
      snprintf(nm, sizeof nm, "blk.%d.pre_ffw_norm_2.weight", il);     R8_ADD_F32(&rt->meta, nm, &L->pre_ffw_norm_2, 1);
      snprintf(nm, sizeof nm, "blk.%d.post_ffw_norm_1.weight", il);    R8_ADD_F32(&rt->meta, nm, &L->post_ffw_norm_1, 1);
      snprintf(nm, sizeof nm, "blk.%d.post_ffw_norm_2.weight", il);    R8_ADD_F32(&rt->meta, nm, &L->post_ffw_norm_2, 1);
      snprintf(nm, sizeof nm, "blk.%d.layer_output_scale.weight", il); R8_ADD_F32(&rt->meta, nm, &L->layer_output_scale, 1);
    }

    // Token mixer weights
    if (L->is_gdn) {
      L->gdn_idx = gdn_counter++;
      snprintf(nm, sizeof nm, "blk.%d.attn_qkv_gate.weight", il);
      if (llb_cg_find(&rt->meta, nm)) {
        R8_ADD_W2D(&rt->meta, nm, &L->wqkv, 0);
      } else {
        snprintf(nm, sizeof nm, "blk.%d.attn_qkv.weight", il);  R8_ADD_W2D(&rt->meta, nm, &L->wqkv, 0);
        snprintf(nm, sizeof nm, "blk.%d.attn_gate.weight", il); R8_ADD_W2D(&rt->meta, nm, &L->wgate, 0);
      }
      snprintf(nm, sizeof nm, "blk.%d.ssm_beta_alpha.weight", il);
      if (llb_cg_find(&rt->meta, nm)) {
        R8_ADD_RAW(&rt->meta, nm, &L->ssm_ba, 0);
      } else {
        snprintf(nm, sizeof nm, "blk.%d.ssm_alpha.weight", il); R8_ADD_RAW(&rt->meta, nm, &L->ssm_alpha, 0);
        snprintf(nm, sizeof nm, "blk.%d.ssm_beta.weight", il);  R8_ADD_RAW(&rt->meta, nm, &L->ssm_beta, 0);
      }
      snprintf(nm, sizeof nm, "blk.%d.ssm_a", il);              R8_ADD_F32(&rt->meta, nm, &L->ssm_a, 0);
      snprintf(nm, sizeof nm, "blk.%d.ssm_dt.bias", il);        R8_ADD_F32(&rt->meta, nm, &L->ssm_dt_bias, 0);
      snprintf(nm, sizeof nm, "blk.%d.ssm_norm.weight", il);    R8_ADD_F32(&rt->meta, nm, &L->ssm_norm, 0);
      snprintf(nm, sizeof nm, "blk.%d.ssm_conv1d.weight", il);  R8_ADD_F32(&rt->meta, nm, &L->ssm_conv1d, 0);
      snprintf(nm, sizeof nm, "blk.%d.ssm_out.weight", il);     R8_ADD_W2D(&rt->meta, nm, &L->ssm_out, 0);
    } else {
      fa_counter++;
      snprintf(nm, sizeof nm, "blk.%d.attn_q.weight", il);      R8_ADD_W2D(&rt->meta, nm, &L->wq, 0);
      L->q_rows = (uint32_t)llb_cg_find(&rt->meta, nm)->ne[1];
      snprintf(nm, sizeof nm, "blk.%d.attn_output.weight", il); R8_ADD_W2D(&rt->meta, nm, &L->wo, 0);
      if (LS->kv_donor_layer < 0) {
        snprintf(nm, sizeof nm, "blk.%d.attn_k.weight", il);    R8_ADD_W2D(&rt->meta, nm, &L->wk, 0);
        L->kv_rows = (uint32_t)llb_cg_find(&rt->meta, nm)->ne[1];
        if (!(LS->attn_flags & LLB_ATTN_FLAG_K_EQ_V)) {
          snprintf(nm, sizeof nm, "blk.%d.attn_v.weight", il);  R8_ADD_W2D(&rt->meta, nm, &L->wv, 0);
        }
      }
      snprintf(nm, sizeof nm, "blk.%d.attn_gate.weight", il);   R8_ADD_W2D(&rt->meta, nm, &L->wgate, 1);
      snprintf(nm, sizeof nm, "blk.%d.attn_q.bias", il);        R8_ADD_F32(&rt->meta, nm, &L->bq, 1);
      snprintf(nm, sizeof nm, "blk.%d.attn_k.bias", il);        R8_ADD_F32(&rt->meta, nm, &L->bk, 1);
      snprintf(nm, sizeof nm, "blk.%d.attn_v.bias", il);        R8_ADD_F32(&rt->meta, nm, &L->bv, 1);
      snprintf(nm, sizeof nm, "blk.%d.attn_q_norm.weight", il); R8_ADD_F32(&rt->meta, nm, &L->attn_q_norm, 1);
      snprintf(nm, sizeof nm, "blk.%d.attn_k_norm.weight", il); R8_ADD_F32(&rt->meta, nm, &L->attn_k_norm, 1);
      if (LS->attn_flags & LLB_ATTN_FLAG_RELPOS_SINK) {
        snprintf(nm, sizeof nm, "blk.%d.attn_rel.weight", il);
        if (llb_cg_find(&rt->meta, nm)) { R8_ADD_W2D(&rt->meta, nm, &L->wr, 0); }
        else { snprintf(nm, sizeof nm, "blk.%d.attn_rel_proj.weight", il); R8_ADD_W2D(&rt->meta, nm, &L->wr, 0); }
        snprintf(nm, sizeof nm, "blk.%d.attn_sink_proj.weight", il); R8_ADD_W2D(&rt->meta, nm, &L->ws, 0);
        snprintf(nm, sizeof nm, "blk.%d.attn_q_clip.weight", il);
        const LlbCgTensor* tqc = llb_cg_find(&rt->meta, nm);
        if (tqc) { L->q_clip_n = (uint32_t)(tqc->ne[0] * (tqc->nd >= 2 ? tqc->ne[1] : 1ull)); R8_ADD_F32(&rt->meta, nm, &L->q_clip, 0); }
        snprintf(nm, sizeof nm, "blk.%d.attn_rel_clip.weight", il);
        const LlbCgTensor* trc = llb_cg_find(&rt->meta, nm);
        if (trc) { L->rel_clip_n = (uint32_t)(trc->ne[0] * (trc->nd >= 2 ? trc->ne[1] : 1ull)); R8_ADD_F32(&rt->meta, nm, &L->rel_clip, 0); }
        // Transpose attn_rel_bias [extent, d_rel] (ne=[d_rel, extent]) -> [d_rel, extent] F32 on load!
        snprintf(nm, sizeof nm, "blk.%d.attn_rel_bias.weight", il);
        const LlbCgTensor* trb = llb_cg_find(&rt->meta, nm);
        if (trb && trb->nd == 2) {
          uint32_t dr = (uint32_t)trb->ne[0], rext = (uint32_t)trb->ne[1];
          uint64_t nr = (uint64_t)rext * (uint64_t)dr;
          void* raw = malloc((size_t)trb->bytes); float* src_f = (float*)malloc((size_t)nr * 4u); float* tr_f = (float*)malloc((size_t)nr * 4u);
          if (!raw || !src_f || !tr_f || llb_cg_pread_exact(rt->meta.fds[trb->file_idx], raw, (size_t)trb->bytes, trb->abs_off) != 0 ||
              llb_cg_dequant_row(raw, trb->ty, (int)nr, src_f) != 0) {
            free(raw); free(src_f); free(tr_f); free(jobs); if (has_eukc_in) llb_eukc_close(&eukc_in);
            snprintf(err, err_cap, "failed loading %s", nm); return -1;
          }
          for (uint32_t e = 0; e < rext; e++) for (uint32_t j = 0; j < dr; j++) tr_f[j * rext + e] = src_f[e * dr + j];
          if (llb_vk_alloc_dev_buf(rt, nr * 4ull, &L->d_rel_bias, err, err_cap) != 0 ||
              llb_vk_upload_raw(rt, L->d_rel_bias.buf, 0ull, tr_f, nr * 4ull, err, err_cap) != 0) {
            free(raw); free(src_f); free(tr_f); free(jobs); if (has_eukc_in) llb_eukc_close(&eukc_in); return -1;
          }
          free(raw); free(src_f); free(tr_f);
        }
      }
      if (LS->attn_flags & (LLB_ATTN_FLAG_SHORTCONV4_SWA | LLB_ATTN_FLAG_SHORTCONV4_GLOBAL)) {
        snprintf(nm, sizeof nm, "blk.%d.attn_k_conv.weight", il);      R8_ADD_F32(&rt->meta, nm, &L->k_conv, 0);
        snprintf(nm, sizeof nm, "blk.%d.attn_v_conv.weight", il);      R8_ADD_F32(&rt->meta, nm, &L->v_conv, 0);
        snprintf(nm, sizeof nm, "blk.%d.attn_k_conv_proj.weight", il); R8_ADD_W2D(&rt->meta, nm, &L->kd_proj, 1);
        snprintf(nm, sizeof nm, "blk.%d.attn_v_conv_proj.weight", il); R8_ADD_W2D(&rt->meta, nm, &L->vd_proj, 1);
        snprintf(nm, sizeof nm, "blk.%d.attn_post_conv.weight", il);   R8_ADD_F32(&rt->meta, nm, &L->attn_post_conv, 0);
        snprintf(nm, sizeof nm, "blk.%d.ffn_post_conv.weight", il);    R8_ADD_F32(&rt->meta, nm, &L->ffn_post_conv, 0);
      }
      if (LS->attn_flags & LLB_ATTN_FLAG_QSA_SPARSE) {
        snprintf(nm, sizeof nm, "blk.%d.indexer.k_proj.weight", il);       R8_ADD_W2D(&rt->meta, nm, &L->idx_k, 1);
        snprintf(nm, sizeof nm, "blk.%d.indexer.q_proj.weight", il);       R8_ADD_W2D(&rt->meta, nm, &L->idx_q, 1);
        snprintf(nm, sizeof nm, "blk.%d.indexer.weights_proj.weight", il); R8_ADD_W2D(&rt->meta, nm, &L->idx_w, 1);
        snprintf(nm, sizeof nm, "blk.%d.indexer.k_norm.weight", il);       R8_ADD_F32(&rt->meta, nm, &L->idx_k_norm, 1);
        snprintf(nm, sizeof nm, "blk.%d.indexer.q_norm.weight", il);       R8_ADD_F32(&rt->meta, nm, &L->idx_q_norm, 1);
      }
    }

    // Channel mixer weights (Dense, MoE, or Parallel Dense + MoE!)
    if (LS->channel_mixer == LLB_CMIX_DENSE || LS->channel_mixer == LLB_CMIX_PARALLEL_DENSE_MOE) {
      snprintf(nm, sizeof nm, "blk.%d.ffn_gate.weight", il); R8_ADD_W2D(&rt->meta, nm, &L->ffn_gate, 0);
      snprintf(nm, sizeof nm, "blk.%d.ffn_up.weight", il);   R8_ADD_W2D(&rt->meta, nm, &L->ffn_up, 0);
      snprintf(nm, sizeof nm, "blk.%d.ffn_down.weight", il); R8_ADD_W2D(&rt->meta, nm, &L->ffn_down, 0);
    }
    if (LS->channel_mixer == LLB_CMIX_MOE || LS->channel_mixer == LLB_CMIX_PARALLEL_DENSE_MOE) {
      L->is_moe = 1;
      uint64_t E_u = (uint64_t)rt->n_experts;
      snprintf(nm, sizeof nm, "blk.%d.ffn_gate_inp.weight", il); R8_ADD_RAW(&rt->meta, nm, &L->ffn_gate_inp, 0);
      snprintf(nm, sizeof nm, "blk.%d.ffn_gate_inp.scale", il);  R8_ADD_F32(&rt->meta, nm, &L->ffn_gate_inp_scale, 1);
      snprintf(nm, sizeof nm, "blk.%d.exp_probs_b.bias", il);    R8_ADD_F32(&rt->meta, nm, &L->exp_probs_b, 1);
      snprintf(nm, sizeof nm, "blk.%d.ffn_down_exps.scale", il); R8_ADD_F32(&rt->meta, nm, &L->ffn_down_exps_scale, 1);
      snprintf(nm, sizeof nm, "blk.%d.ffn_gate_up_exps.weight", il);
      if (llb_cg_find(&rt->meta, nm)) {
        L->moe_fused_gu = 1;
        R8_ADD_W3D(&rt->meta, nm, &L->ffn_gate_exps, E_u);
      } else {
        snprintf(nm, sizeof nm, "blk.%d.ffn_gate_exps.weight", il); R8_ADD_W3D(&rt->meta, nm, &L->ffn_gate_exps, E_u);
        snprintf(nm, sizeof nm, "blk.%d.ffn_up_exps.weight", il);   R8_ADD_W3D(&rt->meta, nm, &L->ffn_up_exps, E_u);
      }
      snprintf(nm, sizeof nm, "blk.%d.ffn_down_exps.weight", il); R8_ADD_W3D(&rt->meta, nm, &L->ffn_down_exps, E_u);
      if (LS->has_shared_expert || rt->shared_expert_ffn_dim > 0) {
        snprintf(nm, sizeof nm, "blk.%d.ffn_gate_shexp.weight", il);
        if (llb_cg_find(&rt->meta, nm)) {
          L->has_shexp = 1;
          R8_ADD_W2D(&rt->meta, nm, &L->shexp_gate, 0);
          snprintf(nm, sizeof nm, "blk.%d.ffn_up_shexp.weight", il);       R8_ADD_W2D(&rt->meta, nm, &L->shexp_up, 0);
          snprintf(nm, sizeof nm, "blk.%d.ffn_down_shexp.weight", il);     R8_ADD_W2D(&rt->meta, nm, &L->shexp_down, 0);
          snprintf(nm, sizeof nm, "blk.%d.ffn_gate_inp_shexp.weight", il); R8_ADD_F32(&rt->meta, nm, &L->shexp_gate_inp, 1);
        }
      }
    }

    // Per-layer PLE weights (VRAM or NVMe)
    if (LS->ple_mode == LLB_PLE_VRAM) {
      snprintf(nm, sizeof nm, "blk.%d.inp_gate.weight", il);
      if (!llb_cg_find(&rt->meta, nm)) snprintf(nm, sizeof nm, "blk.%d.per_layer_inp_gate.weight", il);
      R8_ADD_W2D(&rt->meta, nm, &L->ple_inp_gate, 0);
      snprintf(nm, sizeof nm, "blk.%d.proj.weight", il);
      if (!llb_cg_find(&rt->meta, nm)) snprintf(nm, sizeof nm, "blk.%d.per_layer_proj.weight", il);
      R8_ADD_W2D(&rt->meta, nm, &L->ple_proj, 0);
      snprintf(nm, sizeof nm, "blk.%d.post_norm.weight", il);
      if (!llb_cg_find(&rt->meta, nm)) snprintf(nm, sizeof nm, "blk.%d.per_layer_post_norm.weight", il);
      R8_ADD_F32(&rt->meta, nm, &L->ple_post_norm, 0);
    } else if (LS->ple_mode == LLB_PLE_NVME_LRU) {
      L->is_nvme_ple = 1;
      snprintf(nm, sizeof nm, "blk.%d.ple_key.weight", il);        R8_ADD_W2D(&rt->meta, nm, &L->ple_key, 0);
      snprintf(nm, sizeof nm, "blk.%d.ple_value.weight", il);      R8_ADD_W2D(&rt->meta, nm, &L->ple_value, 0);
      snprintf(nm, sizeof nm, "blk.%d.ple_norm_key.weight", il);   R8_ADD_F32(&rt->meta, nm, &L->ple_norm_key, 0);
      snprintf(nm, sizeof nm, "blk.%d.ple_norm_query.weight", il); R8_ADD_F32(&rt->meta, nm, &L->ple_norm_query, 0);
      snprintf(nm, sizeof nm, "blk.%d.ple_norm_conv.weight", il);  R8_ADD_F32(&rt->meta, nm, &L->ple_norm_conv, 0);
      snprintf(nm, sizeof nm, "blk.%d.ple_conv1d.weight", il);
      const LlbCgTensor* conv = llb_cg_find(&rt->meta, nm);
      if (conv && (conv->nd != 2 || conv->ne[0] != (uint64_t)impl->ex.ple_conv_kernel ||
          conv->ne[1] != (uint64_t)impl->hc_streams * (uint64_t)hp->n_embd)) {
        free(jobs); if (has_eukc_in) llb_eukc_close(&eukc_in);
        snprintf(err, err_cap, "invalid PLE convolution shape: %s", nm); return -1;
      }
      R8_ADD_F32(&rt->meta, nm, &L->ple_conv1d, 0);
    }
  }

  // Optional embedded blk.N or external --mtp GGUF MTP head (OP_SPEC_MTP_BLK)
  if (llb_cg_graph_has_op(&g_local, LLB_OP_SPEC_MTP_BLK)) {
    const LlbCgMeta* mm = &rt->meta;
    int mtp_il = n_phys;
    char probe[128];
    snprintf(probe, sizeof probe, "blk.%d.nextn.eh_proj.weight", mtp_il);
    if (mtp_path && mtp_path[0]) {
      char merr[256] = {0};
      if (llb_cg_open(&impl->mtp_ext_meta, mtp_path, merr, sizeof merr) == 0) {
        impl->has_mtp_ext_meta = 1;
        mm = &impl->mtp_ext_meta;
        if (!llb_cg_find(mm, probe)) { mtp_il = 0; snprintf(probe, sizeof probe, "blk.0.nextn.eh_proj.weight"); }
        if (!llb_cg_find(mm, probe)) snprintf(merr, sizeof merr, "missing %s", probe);
      }
      if (merr[0] || !impl->has_mtp_ext_meta) {
        free(jobs); if (has_eukc_in) llb_eukc_close(&eukc_in);
        snprintf(err, err_cap, "MTP override: %s", merr); return -1;
      }
    }
    if (llb_cg_find(mm, probe)) {
      LlbVkR8Layer* M = &impl->mtp_layer;
      char nm[128];
      impl->has_mtp = 1;
      M->hd = impl->max_hd; M->n_kv = (uint32_t)(hp->n_kv_global > 0 ? hp->n_kv_global : hp->n_head_kv);
      snprintf(nm, sizeof nm, "blk.%d.nextn.enorm.weight", mtp_il);        R8_ADD_F32(mm, nm, &M->nextn_enorm, 0);
      snprintf(nm, sizeof nm, "blk.%d.nextn.hnorm.weight", mtp_il);        R8_ADD_F32(mm, nm, &M->nextn_hnorm, 0);
      snprintf(nm, sizeof nm, "blk.%d.nextn.eh_proj.weight", mtp_il);      R8_ADD_W2D(mm, nm, &M->nextn_eh_proj, 0);
      snprintf(nm, sizeof nm, "blk.%d.hc_attn_norm.weight", mtp_il);       R8_ADD_F32(mm, nm, &M->hc_attn_norm, 1);
      snprintf(nm, sizeof nm, "blk.%d.hc_attn_down_inject.weight", mtp_il);R8_ADD_RAW(mm, nm, &M->hc_attn_di, 1);
      snprintf(nm, sizeof nm, "blk.%d.hc_attn_up.weight", mtp_il);         R8_ADD_RAW(mm, nm, &M->hc_attn_up, 1);
      snprintf(nm, sizeof nm, "blk.%d.hc_ffn_norm.weight", mtp_il);        R8_ADD_F32(mm, nm, &M->hc_ffn_norm, 1);
      snprintf(nm, sizeof nm, "blk.%d.hc_ffn_down_inject.weight", mtp_il); R8_ADD_RAW(mm, nm, &M->hc_ffn_di, 1);
      snprintf(nm, sizeof nm, "blk.%d.hc_ffn_up.weight", mtp_il);          R8_ADD_RAW(mm, nm, &M->hc_ffn_up, 1);
      snprintf(nm, sizeof nm, "blk.%d.attn_q.weight", mtp_il);             R8_ADD_W2D(mm, nm, &M->wq, 0);
      M->q_rows = (uint32_t)llb_cg_find(mm, nm)->ne[1];
      snprintf(nm, sizeof nm, "blk.%d.attn_k.weight", mtp_il);             R8_ADD_W2D(mm, nm, &M->wk, 0);
      snprintf(nm, sizeof nm, "blk.%d.attn_v.weight", mtp_il);             R8_ADD_W2D(mm, nm, &M->wv, 0);
      snprintf(nm, sizeof nm, "blk.%d.attn_output.weight", mtp_il);        R8_ADD_W2D(mm, nm, &M->wo, 0);
      snprintf(nm, sizeof nm, "blk.%d.attn_q_norm.weight", mtp_il);        R8_ADD_F32(mm, nm, &M->attn_q_norm, 1);
      snprintf(nm, sizeof nm, "blk.%d.attn_k_norm.weight", mtp_il);        R8_ADD_F32(mm, nm, &M->attn_k_norm, 1);
      snprintf(nm, sizeof nm, "blk.%d.ffn_gate_inp.weight", mtp_il);
      if (llb_cg_find(mm, nm) && rt->n_experts > 0) {
        M->is_moe = 1;
        R8_ADD_RAW(mm, nm, &M->ffn_gate_inp, 0);
        snprintf(nm, sizeof nm, "blk.%d.ffn_gate_exps.weight", mtp_il);    R8_ADD_W3D(mm, nm, &M->ffn_gate_exps, (uint64_t)rt->n_experts);
        snprintf(nm, sizeof nm, "blk.%d.ffn_up_exps.weight", mtp_il);      R8_ADD_W3D(mm, nm, &M->ffn_up_exps,   (uint64_t)rt->n_experts);
        snprintf(nm, sizeof nm, "blk.%d.ffn_down_exps.weight", mtp_il);    R8_ADD_W3D(mm, nm, &M->ffn_down_exps, (uint64_t)rt->n_experts);
        snprintf(nm, sizeof nm, "blk.%d.ffn_gate_shexp.weight", mtp_il);
        if (llb_cg_find(mm, nm)) {
          M->has_shexp = 1;
          R8_ADD_W2D(mm, nm, &M->shexp_gate, 0);
          snprintf(nm, sizeof nm, "blk.%d.ffn_up_shexp.weight", mtp_il);       R8_ADD_W2D(mm, nm, &M->shexp_up, 0);
          snprintf(nm, sizeof nm, "blk.%d.ffn_down_shexp.weight", mtp_il);     R8_ADD_W2D(mm, nm, &M->shexp_down, 0);
          snprintf(nm, sizeof nm, "blk.%d.ffn_gate_inp_shexp.weight", mtp_il); R8_ADD_F32(mm, nm, &M->shexp_gate_inp, 1);
        }
      }
      snprintf(nm, sizeof nm, "blk.%d.nextn.hc_head_norm.weight", mtp_il); R8_ADD_F32(mm, nm, &M->nextn_hc_norm, 1);
      snprintf(nm, sizeof nm, "blk.%d.nextn.hc_head_down.weight", mtp_il); R8_ADD_RAW(mm, nm, &M->nextn_hc_down, 1);
      snprintf(nm, sizeof nm, "blk.%d.nextn.hc_head_up.weight", mtp_il);   R8_ADD_RAW(mm, nm, &M->nextn_hc_up, 1);
      // Load real Top-41K draft vocab IDs via EE_MTP_DRAFT_IDS or <gguf_dir>/draft_ids_40960.bin (fallback: full vocab)
      const char* env_ids = getenv("EE_MTP_DRAFT_IDS");
      char id_cand[1024] = {0};
      if (!env_ids || !env_ids[0]) {
        const char* gp0 = rt->meta.paths[0];
        const char* sl = gp0 ? strrchr(gp0, '/') : NULL;
        if (sl) snprintf(id_cand, sizeof id_cand, "%.*s/draft_ids_40960.bin", (int)(sl - gp0), gp0);
        else snprintf(id_cand, sizeof id_cand, "./draft_ids_40960.bin");
      }
      FILE* idf = fopen((env_ids && env_ids[0]) ? env_ids : id_cand, "rb");
      if (idf) {
        if (fseek(idf, 0, SEEK_END) == 0) {
          long sz = ftell(idf); rewind(idf);
          if (sz >= 4096L && (sz % 4L) == 0L && (uint64_t)(sz / 4L) <= (uint64_t)impl->v_active) {
            uint32_t nd = (uint32_t)(sz / 4L);
            int32_t* ids = (int32_t*)malloc((size_t)sz);
            int ok_ids = (ids && fread(ids, 1u, (size_t)sz, idf) == (size_t)sz);
            for (uint32_t k = 0; ok_ids && k < nd; k++) if (ids[k] < 0 || (uint32_t)ids[k] >= impl->v_active) ok_ids = 0;
            if (ok_ids) {
              if (llb_vk_alloc_dev_buf(rt, (uint64_t)sz, &impl->d_mtp_top_ids, err, err_cap) != 0 ||
                  llb_vk_upload_raw(rt, impl->d_mtp_top_ids.buf, 0ull, ids, (uint64_t)sz, err, err_cap) != 0) {
                free(ids); fclose(idf); free(jobs); if (has_eukc_in) llb_eukc_close(&eukc_in); return -1;
              }
              impl->mtp_n_vocab_draft = nd;
            }
            free(ids);
          }
        }
        fclose(idf);
      }
    }
  }
  #undef R8_ADD_F32
  #undef R8_ADD_RAW
  #undef R8_ADD_W2D
  #undef R8_ADD_W3D

  rt->r8.n_gdn_layers = gdn_counter;
  rt->r8.n_full_attn_layers = fa_counter;

  // Open optional .eukc v1 writer
  LlbEukcWriter eukc_out; int has_eukc_out = 0;
  memset(&eukc_out, 0, sizeof eukc_out); eukc_out.fd = -1;
  if (rt->r8.euq_save_path && rt->r8.euq_save_path[0] && rt->r8.euq_mode > LLB_EUQ_OFF) {
    char meta_j[256];
    snprintf(meta_j, sizeof meta_j, "{\"arch\":\"%s\",\"euq\":\"%s\",\"group_size\":%d,\"keep_lmhead\":%d}",
             hp->arch, llb_euq_mode_name(rt->r8.euq_mode), rt->r8.euq_group_size, rt->r8.euq_keep_lmhead);
    if (llb_eukc_write_open(&eukc_out, rt->r8.euq_save_path, hp->arch,
                            llb_euq_mode_name(rt->r8.euq_mode), 0ull, (uint32_t)(nj + 16),
                            meta_j, err, err_cap) != 0) {
      free(jobs); if (has_eukc_in) llb_eukc_close(&eukc_in); return -1;
    }
    has_eukc_out = 1;
  }

  qsort(jobs, (size_t)nj, sizeof(LlbVkR8Job), llb_vk_r8_cmp_job);
  double t_up = llb_vk_now_ms();
  uint8_t* save_buf = NULL; size_t save_cap = 0u;
  for (int i = 0; i < nj; i++) {
    // The main GGUF cartridge cannot identify weights from a separate MTP file.
    int main_weights = jobs[i].meta == &rt->meta;
    int rc = jobs[i].dst_w
        ? llb_vk_r8_load_weight_job(rt, &jobs[i], &eukc_in, has_eukc_in && main_weights,
                                    &eukc_out, has_eukc_out && main_weights, &save_buf, &save_cap, err, err_cap)
        : llb_vk_r8_upload_raw_from_meta(rt, jobs[i].meta, jobs[i].src, jobs[i].dst_raw, jobs[i].exp_stride, jobs[i].force_f32, err, err_cap);
    if (rc != 0) {
      free(save_buf); free(jobs);
      if (has_eukc_out) llb_eukc_write_abort(&eukc_out);
      if (has_eukc_in) llb_eukc_close(&eukc_in);
      return -1;
    }
  }
  free(save_buf); free(jobs);
  if (has_eukc_in) llb_eukc_close(&eukc_in);
  if (has_eukc_out) {
    if (llb_eukc_write_finish(&eukc_out, err, err_cap) != 0) return -1;
    fprintf(stderr, "[ee-r8-vk] saved .eukc v1 cartridge (%d EUQ tensors) -> %s\n", rt->r8.n_euq_tensors, rt->r8.euq_save_path);
  }
  llb_vk_free_buf(rt, &impl->d_stage_dev);

  if (!has_untied_output) {
    memset(&impl->output_w, 0, sizeof impl->output_w);
    impl->output_w.raw = rt->tok_embd;
  }

  // Pack contiguous [QN, KN] buffers for legacy standalone QK-RoPE path (when QN & KN exist)
  if (ctx_cap >= 0 && sp->qk_norm) {
    for (int il = 0; il < n_phys; il++) {
      LlbVkR8Layer* L = &impl->layers[il];
      if (L->is_gdn || !L->attn_q_norm.buf || !L->attn_k_norm.buf) continue;
      uint64_t qn_bytes = (uint64_t)L->hd * 4ull;
      if (llb_vk_alloc_dev_buf(rt, 2ull * qn_bytes, &L->d_qn_kn, err, err_cap) != 0) return -1;
      if (llb_vk_cmd_begin(rt, err, err_cap) != 0) return -1;
      VkBufferCopy c0 = { L->attn_q_norm.offset, 0ull, qn_bytes };
      VkBufferCopy c1 = { L->attn_k_norm.offset, qn_bytes, qn_bytes };
      rt->vk.CmdCopyBuffer(rt->cmd, L->attn_q_norm.buf, L->d_qn_kn.buf, 1u, &c0);
      rt->vk.CmdCopyBuffer(rt->cmd, L->attn_k_norm.buf, L->d_qn_kn.buf, 1u, &c1);
      if (llb_vk_flush(rt, err, err_cap) != 0) return -1;
    }
  }

  // Upload per-layer MoE EUQ BDA descriptor table (handles BOTH SPLIT & FUSED_SPLIT cleanly!)
  if (rt->n_experts > 0 && rt->r8.euq_mode > LLB_EUQ_OFF) {
    LlbVkR8MoeDesc* h_md = (LlbVkR8MoeDesc*)calloc((size_t)n_phys, sizeof(LlbVkR8MoeDesc));
    if (!h_md) { snprintf(err, err_cap, "oom h_md"); return -1; }
    for (int il = 0; il < n_phys; il++) {
      const LlbVkR8Layer* L = &impl->layers[il];
      h_md[il].g_p0 = L->ffn_gate_exps.p0_bda; h_md[il].g_p1 = L->ffn_gate_exps.p1_bda; h_md[il].g_p2 = L->ffn_gate_exps.p2_bda;
      h_md[il].g_s0 = L->ffn_gate_exps.euq.exp_stride_p0; h_md[il].g_s1 = L->ffn_gate_exps.euq.exp_stride_p1; h_md[il].g_s2 = L->ffn_gate_exps.euq.exp_stride_p2;
      if (L->moe_fused_gu) {
        h_md[il].u_p0 = h_md[il].g_p0 + h_md[il].g_s0 / 2ull;
        h_md[il].u_p1 = h_md[il].g_p1 + h_md[il].g_s1 / 2ull;
        h_md[il].u_p2 = h_md[il].g_p2 ? (h_md[il].g_p2 + h_md[il].g_s2 / 2ull) : 0ull;
        h_md[il].u_s0 = h_md[il].g_s0; h_md[il].u_s1 = h_md[il].g_s1; h_md[il].u_s2 = h_md[il].g_s2;
      } else {
        h_md[il].u_p0 = L->ffn_up_exps.p0_bda; h_md[il].u_p1 = L->ffn_up_exps.p1_bda; h_md[il].u_p2 = L->ffn_up_exps.p2_bda;
        h_md[il].u_s0 = L->ffn_up_exps.euq.exp_stride_p0; h_md[il].u_s1 = L->ffn_up_exps.euq.exp_stride_p1; h_md[il].u_s2 = L->ffn_up_exps.euq.exp_stride_p2;
      }
      h_md[il].d_p0 = L->ffn_down_exps.p0_bda; h_md[il].d_p1 = L->ffn_down_exps.p1_bda; h_md[il].d_p2 = L->ffn_down_exps.p2_bda;
      h_md[il].d_s0 = L->ffn_down_exps.euq.exp_stride_p0; h_md[il].d_s1 = L->ffn_down_exps.euq.exp_stride_p1; h_md[il].d_s2 = L->ffn_down_exps.euq.exp_stride_p2;
    }
    uint64_t md_b = (uint64_t)n_phys * sizeof(LlbVkR8MoeDesc);
    if (llb_vk_alloc_dev_buf(rt, md_b, &impl->d_moe_descs, err, err_cap) != 0 ||
        llb_vk_upload_raw(rt, impl->d_moe_descs.buf, 0ull, h_md, md_b, err, err_cap) != 0) { free(h_md); return -1; }
    free(h_md);
    if (impl->has_mtp && impl->mtp_layer.is_moe) {
      LlbVkR8MoeDesc md; memset(&md, 0, sizeof md);
      const LlbVkR8Layer* M = &impl->mtp_layer;
      md.g_p0 = M->ffn_gate_exps.p0_bda; md.g_p1 = M->ffn_gate_exps.p1_bda; md.g_p2 = M->ffn_gate_exps.p2_bda;
      md.g_s0 = M->ffn_gate_exps.euq.exp_stride_p0; md.g_s1 = M->ffn_gate_exps.euq.exp_stride_p1; md.g_s2 = M->ffn_gate_exps.euq.exp_stride_p2;
      md.u_p0 = M->ffn_up_exps.p0_bda;   md.u_p1 = M->ffn_up_exps.p1_bda;   md.u_p2 = M->ffn_up_exps.p2_bda;
      md.u_s0 = M->ffn_up_exps.euq.exp_stride_p0;   md.u_s1 = M->ffn_up_exps.euq.exp_stride_p1;   md.u_s2 = M->ffn_up_exps.euq.exp_stride_p2;
      md.d_p0 = M->ffn_down_exps.p0_bda; md.d_p1 = M->ffn_down_exps.p1_bda; md.d_p2 = M->ffn_down_exps.p2_bda;
      md.d_s0 = M->ffn_down_exps.euq.exp_stride_p0; md.d_s1 = M->ffn_down_exps.euq.exp_stride_p1; md.d_s2 = M->ffn_down_exps.euq.exp_stride_p2;
      if (llb_vk_alloc_dev_buf(rt, sizeof md, &impl->d_mtp_moe_desc, err, err_cap) != 0 ||
          llb_vk_upload_raw(rt, impl->d_mtp_moe_desc.buf, 0ull, &md, sizeof md, err, err_cap) != 0) return -1;
    }
  }

  fprintf(stderr,
          "[ee-vk-cg] %s ops=0x%x(%dL/%dV) euq=%s(G=%d) uploaded %d tensors (total=%.2f MiB, euq=%.2f MiB [%d], nvme_ple_vram=%llu B, %d slabs, transcode=%.1f ms, load=%.1f ms%s) on %s\n",
          sp->name, g_local.used_ops_mask, n_phys, (int)g_local.n_logical_visits,
          llb_euq_mode_name(rt->r8.euq_mode), rt->r8.euq_group_size, nj,
          (double)rt->vram_weights_bytes / (1024.0 * 1024.0), (double)rt->r8.vram_euq_bytes / (1024.0 * 1024.0),
          rt->r8.n_euq_tensors, (unsigned long long)rt->r8.nvme_ple_vram_bytes, rt->n_slabs,
          rt->r8.transcode_ms, llb_vk_now_ms() - t_up, rt->r8.eukc_loaded ? ", eukc-loaded" : "", rt->device_name);

  int skip_kv = (ctx_cap < 0);
  int req_ctx = (ctx_cap == -1) ? 4096 : (ctx_cap < -1 ? -ctx_cap : ctx_cap);
  rt->ctx_cap = req_ctx > 0 ? req_ctx : 4096;
  if (hp->n_ctx > 0 && rt->ctx_cap > hp->n_ctx) rt->ctx_cap = hp->n_ctx;
  if (!skip_kv) {
    for (int il = 0; il < n_phys; il++) {
      LlbVkLayer* BL = &rt->layers[il];
      if (impl->layers[il].is_gdn || g_local.layers[il].kv_donor_layer >= 0) { BL->kv_cap = 0; continue; }
      int swa_cap = BL->is_swa ? llb_vk_next_pow2(hp->sliding_window + LLB_VK_M_MAX) : rt->ctx_cap;
      BL->kv_cap = (BL->is_swa && swa_cap < rt->ctx_cap) ? swa_cap : rt->ctx_cap;
      uint64_t kv_b = (uint64_t)BL->kv_cap * (uint64_t)impl->layers[il].n_kv * (uint64_t)impl->layers[il].hd * 2ull;
      if (llb_vk_alloc_dev_buf(rt, kv_b, &BL->kv_k, err, err_cap) != 0) return -1;
      if (llb_vk_alloc_dev_buf(rt, kv_b, &BL->kv_v, err, err_cap) != 0) return -1;
      rt->vram_kv_bytes += 2ull * kv_b;
    }
  }
  if (!skip_kv && rt->r8.is_gdn_model && rt->r8.n_gdn_layers > 0) {
    uint64_t conv_b = (uint64_t)rt->r8.n_gdn_layers * 3ull * (uint64_t)impl->conv_dim * 4ull;
    uint64_t ssm_b  = (uint64_t)rt->r8.n_gdn_layers * (uint64_t)impl->n_v_heads * (uint64_t)impl->d_state * (uint64_t)impl->d_state * 4ull;
    if (llb_vk_alloc_dev_buf(rt, conv_b, &impl->d_gdn_conv_state, err, err_cap) != 0) return -1;
    if (llb_vk_alloc_dev_buf(rt, ssm_b,  &impl->d_gdn_ssm_state,  err, err_cap) != 0) return -1;
    rt->r8.vram_gdn_state_bytes = conv_b + ssm_b;
    rt->r8.gdn_ready = 1;
  }

  uint64_t D = D_u, V = (uint64_t)impl->v_active;
  uint64_t NQ = (uint64_t)hp->n_head * (uint64_t)impl->max_hd;
  uint64_t NKV = (uint64_t)impl->max_nkv * (uint64_t)impl->max_hd;
  uint64_t FF = (uint64_t)(hp->n_ff > 0 ? hp->n_ff : (rt->expert_ffn_dim > 0 ? rt->expert_ffn_dim : 1024));
  uint64_t VDIM = (uint64_t)impl->value_dim;
  uint64_t NQ_OR_VD = (VDIM > NQ) ? VDIM : NQ;
  uint64_t QKV_MAX = (2ull * NQ > (uint64_t)impl->conv_dim + VDIM) ? (2ull * NQ) : ((uint64_t)impl->conv_dim + VDIM);
  uint64_t HC_D = (uint64_t)impl->hc_streams * D;

  #define R8_ALLOC(b, sz) do { if (llb_vk_alloc_dev_buf(rt, (sz), &(b), err, err_cap) != 0) return -1; } while (0)
  R8_ALLOC(rt->d_tok,        LLB_VK_M_MAX * 4ull);
  R8_ALLOC(rt->d_emb_tmp,    LLB_VK_M_MAX * D * 4ull);
  R8_ALLOC(rt->d_res,        LLB_VK_M_MAX * HC_D * 4ull);
  R8_ALLOC(rt->d_x,          LLB_VK_M_MAX * D * 4ull);
  R8_ALLOC(rt->d_q,          LLB_VK_M_MAX * NQ_OR_VD * 4ull);
  R8_ALLOC(rt->d_k,          LLB_VK_M_MAX * NKV * 4ull);
  R8_ALLOC(rt->d_v,          LLB_VK_M_MAX * NKV * 4ull);
  R8_ALLOC(rt->d_gate,       LLB_VK_M_MAX * NQ_OR_VD * 4ull);
  R8_ALLOC(rt->d_attn_out,   LLB_VK_M_MAX * NQ_OR_VD * 4ull);
  R8_ALLOC(rt->d_sub_out,    LLB_VK_M_MAX * D * 4ull);
  R8_ALLOC(impl->d_q_or_qkv, LLB_VK_M_MAX * QKV_MAX * 4ull);
  R8_ALLOC(impl->d_attn_partial, (uint64_t)hp->n_head * (uint64_t)LLB_VKR8_MAX_SPLITS * (uint64_t)(impl->max_hd + 2u) * 4ull);
  if (rt->r8.is_gdn_model) {
    R8_ALLOC(impl->d_gdn_conv_out, LLB_VK_M_MAX * (uint64_t)impl->conv_dim * 4ull);
    R8_ALLOC(impl->d_gdn_alpha,    LLB_VK_M_MAX * (uint64_t)impl->n_v_heads * 2ull * 4ull);
    R8_ALLOC(impl->d_gdn_beta,     LLB_VK_M_MAX * (uint64_t)impl->n_v_heads * 4ull);
    R8_ALLOC(impl->d_gdn_decay,    LLB_VK_M_MAX * (uint64_t)impl->n_v_heads * 4ull);
    R8_ALLOC(impl->d_gdn_betag,    LLB_VK_M_MAX * (uint64_t)impl->n_v_heads * 4ull);
  }
  if (llb_cg_graph_has_op(&g_local, LLB_OP_FFN_DENSE)) {
    R8_ALLOC(rt->d_ffn_g, LLB_VK_M_MAX * FF * 4ull);
    R8_ALLOC(rt->d_ffn_u, LLB_VK_M_MAX * FF * 4ull);
    R8_ALLOC(rt->d_ffn_h, LLB_VK_M_MAX * FF * 4ull);
  }
  if (rt->n_experts > 0) {
    uint64_t E = (uint64_t)rt->n_experts, KU = (uint64_t)rt->n_experts_used, EF = (uint64_t)rt->expert_ffn_dim;
    R8_ALLOC(rt->d_router,        LLB_VK_M_MAX * E * 4ull);
    R8_ALLOC(rt->d_moe_ids,       LLB_VK_M_MAX * KU * 4ull);
    R8_ALLOC(rt->d_moe_wts,       LLB_VK_M_MAX * KU * 4ull);
    R8_ALLOC(rt->d_moe_h,         LLB_VK_M_MAX * KU * EF * 4ull);
    R8_ALLOC(impl->d_moe_exp_offs, (E + 1ull) * 4ull);
    R8_ALLOC(impl->d_moe_sorted_mk, LLB_VK_M_MAX * KU * 4ull);
    R8_ALLOC(impl->d_moe_tiles,     (E + LLB_VK_M_MAX * KU + 64ull) * 4ull);
    R8_ALLOC(impl->d_moe_down_tmp,  LLB_VK_M_MAX * KU * D * 4ull);
    if (rt->shared_expert_ffn_dim > 0) {
      uint64_t SF = (uint64_t)rt->shared_expert_ffn_dim;
      R8_ALLOC(rt->d_shexp_g,   LLB_VK_M_MAX * SF * 4ull);
      R8_ALLOC(rt->d_shexp_u,   LLB_VK_M_MAX * SF * 4ull);
      R8_ALLOC(rt->d_shexp_h,   LLB_VK_M_MAX * SF * 4ull);
      R8_ALLOC(rt->d_shexp_out, LLB_VK_M_MAX * D * 4ull);
    }
  }
  if (rt->r8.euq_mode > LLB_EUQ_OFF) {
    uint64_t max_k = D;
    if (FF > max_k) max_k = FF;
    if (NQ_OR_VD > max_k) max_k = NQ_OR_VD;
    if (2ull * D > max_k) max_k = 2ull * D;
    uint64_t q8_dense = (uint64_t)LLB_VK_M_MAX * (max_k / 32ull) * 64ull;
    uint64_t q8_moe = (rt->n_experts > 0)
                        ? ((uint64_t)LLB_VK_M_MAX * (uint64_t)rt->n_experts_used * ((uint64_t)rt->expert_ffn_dim / 32ull) * 64ull) : 0ull;
    R8_ALLOC(impl->d_x_euq_q8, (q8_moe > q8_dense) ? q8_moe : q8_dense);
    rt->r8.euq_ready = 1;
  }
  R8_ALLOC(rt->d_logits,   V * 4ull);
  R8_ALLOC(rt->d_next_tok, 16ull);
  R8_ALLOC(rt->d_next_val, 16ull);
  R8_ALLOC(rt->d_dummy,    16ull);
  #undef R8_ALLOC

  rt->r8.inited = 1;
  llb_vk_r8_reset(rt);
  return 0;
}

static inline int llb_vk_r8_init_full(
    LlbVkRuntime* rt, int ctx_cap, const char* vk_device_pref,
    int enable_profile, char* err, size_t err_cap) {
  return llb_vk_r8_init_graph(rt, NULL, NULL, ctx_cap, vk_device_pref, enable_profile, err, err_cap);
}


// ---- R8 Linear Dispatch Helpers (EUQ DP4A + GGUF Subgroup/Tiled) ------------
static inline int llb_vk_r8_fwht_q8(
    LlbVkRuntime* rt, uint64_t x_bda, uint32_t M, uint32_t K, uint32_t x_row_off,
    int do_barrier, char* err, size_t cap) {
  uint32_t B = (uint32_t)rt->r8.euq_group_size;
  uint32_t n_blks = K / B;
  LlbVkR8PC pc;
  memset(&pc, 0, sizeof pc);
  pc.p0 = x_bda;
  pc.p1 = rt->r8.impl->d_x_euq_q8.bda;
  pc.u0 = M; pc.u1 = K; pc.u2 = B; pc.u3 = LLB_EUQ_RHT_SEED; pc.u4 = x_row_off;
  return llb_vk_r8_dispatch(rt, LLB_VKR8_EUQ_FWHT_Q8, &pc, (n_blks + 3u) / 4u, M, 1u, do_barrier, err, cap);
}

static inline int llb_vk_r8_fwht_act_q8(
    LlbVkRuntime* rt, uint64_t g_bda, uint64_t u_bda, uint32_t act_k,
    uint32_t M, uint32_t K, int do_barrier, char* err, size_t cap) {
  uint32_t B = (uint32_t)rt->r8.euq_group_size;
  uint32_t n_blks = K / B;
  LlbVkR8PC pc;
  memset(&pc, 0, sizeof pc);
  pc.p0 = g_bda;
  pc.p1 = rt->r8.impl->d_x_euq_q8.bda;
  pc.p2 = u_bda;
  pc.u0 = M; pc.u1 = K; pc.u2 = B; pc.u3 = LLB_EUQ_RHT_SEED; pc.u4 = 0u;
  pc.u5 = 1u; pc.u6 = act_k;
  return llb_vk_r8_dispatch(rt, LLB_VKR8_EUQ_FWHT_Q8, &pc, (n_blks + 3u) / 4u, M, 1u, do_barrier, err, cap);
}

static inline int llb_vk_r8_fwht_f16(
    LlbVkRuntime* rt, uint64_t x_bda, uint32_t M, uint32_t K, uint32_t x_row_off,
    int do_barrier, char* err, size_t cap) {
  uint32_t B = (uint32_t)rt->r8.euq_group_size;
  uint32_t n_blks = K / B;
  LlbVkR8PC pc;
  memset(&pc, 0, sizeof pc);
  pc.p0 = x_bda;
  pc.p1 = rt->r8.impl->d_x_euq_q8.bda;
  pc.u0 = M; pc.u1 = K; pc.u2 = B; pc.u3 = LLB_EUQ_RHT_SEED; pc.u4 = x_row_off;
  pc.u7 = 1u;
  return llb_vk_r8_dispatch(rt, LLB_VKR8_EUQ_FWHT_Q8, &pc, (n_blks + 3u) / 4u, M, 1u, do_barrier, err, cap);
}

static inline int llb_vk_r8_fwht_act_f16(
    LlbVkRuntime* rt, uint64_t g_bda, uint64_t u_bda, uint32_t act_k,
    uint32_t M, uint32_t K, int do_barrier, char* err, size_t cap) {
  uint32_t B = (uint32_t)rt->r8.euq_group_size;
  uint32_t n_blks = K / B;
  LlbVkR8PC pc;
  memset(&pc, 0, sizeof pc);
  pc.p0 = g_bda;
  pc.p1 = rt->r8.impl->d_x_euq_q8.bda;
  pc.p2 = u_bda;
  pc.u0 = M; pc.u1 = K; pc.u2 = B; pc.u3 = LLB_EUQ_RHT_SEED; pc.u4 = 0u;
  pc.u5 = 1u; pc.u6 = act_k; pc.u7 = 1u;
  return llb_vk_r8_dispatch(rt, LLB_VKR8_EUQ_FWHT_Q8, &pc, (n_blks + 3u) / 4u, M, 1u, do_barrier, err, cap);
}

static inline int llb_vk_r8_linear_raw(
    LlbVkRuntime* rt, const LlbVkTensor* W, uint64_t x_bda, uint64_t y_bda,
    uint32_t M, uint32_t N, uint32_t K, uint32_t x_row_off,
    int do_barrier, char* err, size_t cap) {
  LlbVkR8PC pc;
  memset(&pc, 0, sizeof pc);
  pc.p0 = W->bda; pc.p1 = x_bda; pc.p2 = y_bda;
  pc.u0 = M; pc.u1 = N; pc.u2 = K; pc.u3 = W->ty; pc.u4 = x_row_off;
  if (!rt->r8.impl->exact_mode && M >= 8u && N >= 32u) {
    if (W->ty == LLB_TY_Q4_K && rt->r8.impl->pipes[LLB_VKR8_LINEAR_Q4K_TILED]) {
      return llb_vk_r8_dispatch(rt, LLB_VKR8_LINEAR_Q4K_TILED, &pc,
                                (N + 63u) / 64u, (M + 31u) / 32u, 1u, do_barrier, err, cap);
    }
    if (rt->r8.impl->pipes[LLB_VKR8_LINEAR_Q8_Q6_TILED]) {
      return llb_vk_r8_dispatch(rt, LLB_VKR8_LINEAR_Q8_Q6_TILED, &pc,
                                (N + 63u) / 64u, (M + 31u) / 32u, 1u, do_barrier, err, cap);
    }
  }
  return llb_vk_r8_dispatch(rt, LLB_VKR8_LINEAR_GGUF_DECODE, &pc,
                            (N + 7u) / 8u, M, 1u, do_barrier, err, cap);
}

// Assumes `d_x_euq_q8` ALREADY holds FWHT+Q8_1 of `x_bda` when `W->euq.ty != 0`!
static inline int llb_vk_r8_linear_w(
    LlbVkRuntime* rt, const LlbVkR8Weight* W, uint64_t x_bda, uint64_t y_bda,
    uint32_t M, uint32_t N, uint32_t K, uint32_t x_row_off,
    int do_barrier, char* err, size_t cap) {
  if (W->euq.ty == 0u) {
    return llb_vk_r8_linear_raw(rt, &W->raw, x_bda, y_bda, M, N, K, x_row_off, do_barrier, err, cap);
  }
  LlbVkR8PC pc;
  memset(&pc, 0, sizeof pc);
  pc.p0 = W->p0_bda; pc.p1 = W->p1_bda; pc.p2 = W->p2_bda;
  pc.p3 = rt->r8.impl->d_x_euq_q8.bda;
  pc.p4 = y_bda;
  pc.u0 = M; pc.u1 = N; pc.u2 = K; pc.u3 = W->euq.group_size;

  int dec_pid = LLB_VKR8_EUQ_H4_DECODE, til_pid = LLB_VKR8_EUQ_H4_TILED;
  if (W->euq.ty == LLB_TY_EUQ_LM4)       { dec_pid = LLB_VKR8_EUQ_LM4_DECODE;  til_pid = LLB_VKR8_EUQ_LM4_TILED; }
  else if (W->euq.ty == LLB_TY_EUQ_Q3H)  { dec_pid = LLB_VKR8_EUQ_Q3H_DECODE;  til_pid = LLB_VKR8_EUQ_Q3H_TILED; }
  else if (W->euq.ty == LLB_TY_EUQ_Q25H) { dec_pid = LLB_VKR8_EUQ_Q25H_DECODE; til_pid = LLB_VKR8_EUQ_Q25H_TILED; }

  if (!rt->r8.impl->exact_mode && M >= 8u) {
    return llb_vk_r8_dispatch(rt, til_pid, &pc, (N + 63u) / 64u, (M + 31u) / 32u, 1u, do_barrier, err, cap);
  }
  return llb_vk_r8_dispatch(rt, dec_pid, &pc, (N + 15u) / 16u, (M + 6u) / 7u, 1u, do_barrier, err, cap);
}

// Row-ID-indexed linear helper (supports Top-41K MTP draft LM-head in BOTH EUQ & GGUF!)
static inline int llb_vk_r8_linear_w_ids(
    LlbVkRuntime* rt, const LlbVkR8Weight* W, uint64_t x_bda, uint64_t y_bda,
    uint64_t row_ids_bda, uint32_t M, uint32_t N, uint32_t K, uint32_t x_row_off,
    int do_barrier, char* err, size_t cap) {
  if (row_ids_bda == 0ull) return llb_vk_r8_linear_w(rt, W, x_bda, y_bda, M, N, K, x_row_off, do_barrier, err, cap);
  LlbVkR8PC pc; memset(&pc, 0, sizeof pc);
  if (W->euq.ty == 0u) {
    pc.p0 = W->raw.bda; pc.p1 = x_bda; pc.p2 = y_bda; pc.p3 = row_ids_bda;
    pc.u0 = M; pc.u1 = N; pc.u2 = K; pc.u3 = W->raw.ty; pc.u4 = x_row_off; pc.u5 = 1u;
    return llb_vk_r8_dispatch(rt, LLB_VKR8_LINEAR_GGUF_DECODE, &pc, (N + 7u) / 8u, M, 1u, do_barrier, err, cap);
  }
  pc.p0 = W->p0_bda; pc.p1 = W->p1_bda; pc.p2 = W->p2_bda; pc.p3 = rt->r8.impl->d_x_euq_q8.bda;
  pc.p4 = y_bda; pc.p5 = row_ids_bda;
  pc.u0 = M; pc.u1 = N; pc.u2 = K; pc.u3 = W->euq.group_size; pc.u5 = 1u;
  int pid = LLB_VKR8_EUQ_H4_DECODE;
  if (W->euq.ty == LLB_TY_EUQ_LM4) pid = LLB_VKR8_EUQ_LM4_DECODE;
  else if (W->euq.ty == LLB_TY_EUQ_Q3H) pid = LLB_VKR8_EUQ_Q3H_DECODE;
  else if (W->euq.ty == LLB_TY_EUQ_Q25H) pid = LLB_VKR8_EUQ_Q25H_DECODE;
  return llb_vk_r8_dispatch(rt, pid, &pc, (N + 15u) / 16u, 1u, 1u, do_barrier, err, cap);
}

// ---- Full Release 8 Single-CommandBuffer Vulkan Forward Pass ----------------
static inline int llb_vk_r8_forward_chunk(
    LlbVkRuntime* rt, const int32_t* toks, int M,
    int32_t* out_tok, float* out_logits,
    int is_decode_prof, char* err, size_t cap) {
  if (M <= 0 || M > LLB_VK_M_MAX) { snprintf(err, cap, "invalid chunk M=%d", M); return -1; }
  if (rt->pos + M > rt->ctx_cap) {
    snprintf(err, cap, "ctx overflow pos=%d M=%d cap=%d", rt->pos, M, rt->ctx_cap);
    return -1;
  }

  const LlbVkArchSpec* sp = &rt->spec;
  const LlbCgHParams* hp = &rt->meta.hp;
  LlbVkR8Impl* impl = rt->r8.impl;
  uint32_t Mu = (uint32_t)M;
  uint32_t D = (uint32_t)hp->n_embd, FF = (uint32_t)hp->n_ff;
  uint32_t H = (uint32_t)hp->n_head, NKV_H = (uint32_t)hp->n_head_kv, HD = (uint32_t)hp->head_dim;
  uint32_t NQ = H * HD, NKV = NKV_H * HD, V = (uint32_t)hp->n_vocab;

  for (int i = 0; i < M; i++) {
    if (toks[i] < 0 || toks[i] >= (int)V) {
      snprintf(err, cap, "token id out of range: %d (vocab=%u)", toks[i], V);
      return -1;
    }
  }
  if (llb_vk_upload_raw(rt, rt->d_tok.buf, 0ull, toks, (uint64_t)M * 4ull, err, cap) != 0) return -1;

  rt->active_stages = rt->profile_enabled ? (is_decode_prof ? &rt->prof_decode : &rt->prof_prefill) : NULL;
  if (llb_vk_cmd_begin(rt, err, cap) != 0) return -1;

  // 1. Embedding lookup (+ optional weightless embed_norm)
  {
    LlbVkStageSpan s = llb_vk_stage_begin(rt, LLB_VK_STG_EMBED, err, cap);
    uint64_t dst_bda = sp->embed_norm ? rt->d_emb_tmp.bda : rt->d_res.bda;
    LlbVkR8PC pc; memset(&pc, 0, sizeof pc);
    pc.p0 = rt->tok_embd.bda; pc.p1 = rt->d_tok.bda; pc.p2 = dst_bda;
    pc.u0 = Mu; pc.u1 = D; pc.u2 = V; pc.u3 = rt->tok_embd.ty;
    pc.f0 = sp->embed_scale_sqrtd ? sqrtf((float)D) : 1.0f;
    if (llb_vk_r8_dispatch(rt, LLB_VKR8_EMBED, &pc, (D + 127u) / 128u, Mu, 1u, 1, err, cap) != 0) return -1;
    if (sp->embed_norm) {
      LlbVkR8PC pc2; memset(&pc2, 0, sizeof pc2);
      pc2.p0 = rt->d_emb_tmp.bda; pc2.p1 = rt->d_dummy.bda; pc2.p2 = rt->d_res.bda;
      pc2.u0 = Mu; pc2.u1 = D; pc2.u2 = 0u; pc2.u3 = 0u; pc2.f0 = hp->rms_eps;
      if (llb_vk_r8_dispatch(rt, LLB_VKR8_RMSNORM_RES, &pc2, Mu, 1u, 1u, 1, err, cap) != 0) return -1;
    }
    llb_vk_stage_end(rt, s, err, cap);
  }

  // 2. Layer 0 pre-attention norm (standard `w`, NOT `1 + w`!)
  if (hp->n_layer > 0) {
    LlbVkStageSpan s = llb_vk_stage_begin(rt, LLB_VK_STG_NORM, err, cap);
    LlbVkR8PC pc; memset(&pc, 0, sizeof pc);
    pc.p0 = rt->d_res.bda; pc.p1 = impl->layers[0].attn_norm.bda; pc.p2 = rt->d_x.bda;
    pc.u0 = Mu; pc.u1 = D; pc.u2 = 0u; pc.u3 = 1u; pc.f0 = hp->rms_eps;
    if (llb_vk_r8_dispatch(rt, LLB_VKR8_RMSNORM_RES, &pc, Mu, 1u, 1u, 1, err, cap) != 0) return -1;
    llb_vk_stage_end(rt, s, err, cap);
  }

  // 3. Layers
  for (int il = 0; il < hp->n_layer; il++) {
    const LlbVkR8Layer* L = &impl->layers[il];
    const LlbVkLayer* BL = &rt->layers[il];

    if (L->is_gdn) {
      // ---- GDN (Gated DeltaNet) Layer ----
      {
        LlbVkStageSpan s = llb_vk_stage_begin(rt, LLB_VK_STG_QKV, err, cap);
        if (L->wqkv.euq.ty || L->wgate.euq.ty) {
          if (llb_vk_r8_fwht_q8(rt, rt->d_x.bda, Mu, D, 0u, 1, err, cap) != 0) return -1;
        }
        // Coalesced parallel projections sharing d_x / d_x_euq_q8!
        if (llb_vk_r8_linear_w(rt, &L->wqkv, rt->d_x.bda, impl->d_q_or_qkv.bda, Mu, impl->conv_dim, D, 0u, 0, err, cap) != 0) return -1;
        if (llb_vk_r8_linear_w(rt, &L->wgate, rt->d_x.bda, rt->d_gate.bda, Mu, impl->value_dim, D, 0u, 0, err, cap) != 0) return -1;
        if (llb_vk_r8_linear_raw(rt, &L->ssm_alpha, rt->d_x.bda, impl->d_gdn_alpha.bda, Mu, impl->n_v_heads, D, 0u, 0, err, cap) != 0) return -1;
        if (llb_vk_r8_linear_raw(rt, &L->ssm_beta,  rt->d_x.bda, impl->d_gdn_beta.bda,  Mu, impl->n_v_heads, D, 0u, 1, err, cap) != 0) return -1;
        llb_vk_stage_end(rt, s, err, cap);
      }

      {
        LlbVkStageSpan s = llb_vk_stage_begin(rt, LLB_VK_STG_ATTN, err, cap);
        uint64_t conv_st_bda = impl->d_gdn_conv_state.bda +
                               (uint64_t)L->gdn_idx * 3ull * (uint64_t)impl->conv_dim * 4ull;
        uint64_t ssm_st_bda  = impl->d_gdn_ssm_state.bda +
                               (uint64_t)L->gdn_idx * (uint64_t)impl->n_v_heads *
                               (uint64_t)impl->d_state * (uint64_t)impl->d_state * 4ull;
        // 3a+3b. Fused Causal depthwise conv1d (k=4) + SiLU + Per-head Q/K L2-norm + concurrent decay/beta (1 barrier!)
        {
          LlbVkR8PC pc; memset(&pc, 0, sizeof pc);
          pc.p0 = impl->d_q_or_qkv.bda; pc.p1 = L->ssm_conv1d.bda;
          pc.p2 = conv_st_bda;          pc.p3 = impl->d_gdn_conv_out.bda;
          pc.u0 = Mu; pc.u1 = impl->conv_dim; pc.u2 = impl->n_k_heads; pc.u3 = impl->n_v_heads;
          pc.u4 = impl->d_state; pc.u7 = 3u; pc.f0 = hp->rms_eps;
          if (llb_vk_r8_dispatch(rt, LLB_VKR8_GDN_CONV_PREP, &pc, 2u * impl->n_k_heads + impl->n_v_heads, 1u, 1u, 0, err, cap) != 0) return -1;
        }
        {
          // Decay & beta runs concurrently with conv+L2 (independent buffers, 0 extra barrier!)
          LlbVkR8PC pc; memset(&pc, 0, sizeof pc);
          pc.p0 = impl->d_gdn_conv_out.bda; pc.p1 = impl->d_gdn_alpha.bda; pc.p2 = impl->d_gdn_beta.bda;
          pc.p3 = L->ssm_dt_bias.bda;       pc.p4 = L->ssm_a.bda;
          pc.p5 = impl->d_gdn_decay.bda;    pc.p6 = impl->d_gdn_betag.bda;
          pc.u0 = Mu; pc.u1 = impl->conv_dim; pc.u2 = 0u; pc.u3 = impl->n_v_heads;
          pc.u4 = impl->d_state; pc.u7 = 1u; pc.f0 = hp->rms_eps;
          if (llb_vk_r8_dispatch(rt, LLB_VKR8_GDN_CONV_PREP, &pc, 1u, Mu, 1u, 1, err, cap) != 0) return -1;
        }
        // 3c. FP32 register-resident DeltaNet recurrence (S_T[n_v, d_s, d_s], modulo h_k = h_v % n_k)
        {
          LlbVkR8PC pc; memset(&pc, 0, sizeof pc);
          pc.p0 = ssm_st_bda; pc.p1 = impl->d_gdn_conv_out.bda;
          pc.p2 = impl->d_gdn_decay.bda; pc.p3 = impl->d_gdn_betag.bda;
          pc.p4 = rt->d_attn_out.bda;
          pc.u0 = Mu; pc.u1 = impl->conv_dim; pc.u2 = impl->n_k_heads; pc.u3 = impl->n_v_heads; pc.u4 = impl->d_state;
          if (llb_vk_r8_dispatch(rt, LLB_VKR8_GDN_RECURRENCE, &pc, impl->n_v_heads, impl->d_state / 16u, 1u, 1, err, cap) != 0) return -1;
        }
        // 3d. Gated per-head RMSNorm: rms_norm_head(o, ssm_norm, eps) * silu(z) -> d_q
        {
          LlbVkR8PC pc; memset(&pc, 0, sizeof pc);
          pc.p0 = rt->d_attn_out.bda; pc.p1 = rt->d_gate.bda;
          pc.p2 = L->ssm_norm.bda;    pc.p3 = rt->d_q.bda;
          pc.u0 = Mu; pc.u1 = impl->n_v_heads; pc.u2 = impl->d_state; pc.u7 = 2u; pc.f0 = hp->rms_eps;
          if (llb_vk_r8_dispatch(rt, LLB_VKR8_GDN_CONV_PREP, &pc, impl->n_v_heads, Mu, 1u, 1, err, cap) != 0) return -1;
        }
        llb_vk_stage_end(rt, s, err, cap);
      }

      // 3e. ssm_out projection -> d_sub_out
      {
        LlbVkStageSpan s = llb_vk_stage_begin(rt, LLB_VK_STG_WO, err, cap);
        if (L->ssm_out.euq.ty) {
          if (llb_vk_r8_fwht_q8(rt, rt->d_q.bda, Mu, impl->value_dim, 0u, 1, err, cap) != 0) return -1;
        }
        if (llb_vk_r8_linear_w(rt, &L->ssm_out, rt->d_q.bda, rt->d_sub_out.bda, Mu, D, impl->value_dim, 0u, 1, err, cap) != 0) return -1;
        llb_vk_stage_end(rt, s, err, cap);
      }
    } else {
      // ---- Full-Attention Layer (HD <= 256, Interleaved or Separate Gate, Partial or Full RoPE) ----
      {
        LlbVkStageSpan s = llb_vk_stage_begin(rt, LLB_VK_STG_QKV, err, cap);
        if (L->wq.euq.ty || L->wk.euq.ty || L->wv.euq.ty || L->wgate.euq.ty) {
          if (llb_vk_r8_fwht_q8(rt, rt->d_x.bda, Mu, D, 0u, 1, err, cap) != 0) return -1;
        }
        uint32_t q_rows = impl->interleaved_q_gate ? (2u * NQ) : NQ;
        uint64_t q_dst  = impl->interleaved_q_gate ? impl->d_q_or_qkv.bda : rt->d_q.bda;
        int has_sep_gate = (sp->attn_out_gate && !impl->interleaved_q_gate) ? 1 : 0;
        if (llb_vk_r8_linear_w(rt, &L->wq, rt->d_x.bda, q_dst,      Mu, q_rows, D, 0u, 0, err, cap) != 0) return -1;
        if (llb_vk_r8_linear_w(rt, &L->wk, rt->d_x.bda, rt->d_k.bda, Mu, NKV,   D, 0u, 0, err, cap) != 0) return -1;
        if (llb_vk_r8_linear_w(rt, &L->wv, rt->d_x.bda, rt->d_v.bda, Mu, NKV,   D, 0u, has_sep_gate ? 0 : 1, err, cap) != 0) return -1;
        if (has_sep_gate) {
          if (llb_vk_r8_linear_w(rt, &L->wgate, rt->d_x.bda, rt->d_gate.bda, Mu, NQ, D, 0u, 1, err, cap) != 0) return -1;
        }
        if (sp->qkv_bias) {
          const LlbVkTensor* bs[3] = { &L->bq, &L->bk, &L->bv };
          uint64_t ds[3] = { rt->d_q.bda, rt->d_k.bda, rt->d_v.bda };
          uint32_t ns[3] = { NQ, NKV, NKV };
          int any_b = 0;
          for (int bi = 0; bi < 3; bi++) {
            if (!bs[bi]->buf) continue;
            LlbVkR8PC pc; memset(&pc, 0, sizeof pc);
            pc.p1 = bs[bi]->bda; pc.p2 = ds[bi];
            pc.u0 = Mu; pc.u1 = ns[bi]; pc.u2 = 2u;
            if (llb_vk_r8_dispatch(rt, LLB_VKR8_RMSNORM_RES, &pc, (ns[bi] + 127u) / 128u, Mu, 1u, 0, err, cap) != 0) return -1;
            any_b = 1;
          }
          if (any_b) llb_vk_r8_barrier(rt);
        }
        llb_vk_stage_end(rt, s, err, cap);
      }

      // QK-Norm + Partial/Full RoPE + Interleaved Q/Gate Split + FP16 KV Cache Write
      {
        LlbVkStageSpan s = llb_vk_stage_begin(rt, LLB_VK_STG_QK_ROPE, err, cap);
        uint32_t flags = (BL->is_swa ? 1u : 0u) |
                         (BL->use_rope ? 2u : 0u) |
                         (((uint32_t)sp->rope_style & 3u) << 2u) |
                         (sp->qk_norm ? 16u : 0u) |
                         (impl->interleaved_q_gate ? 32u : 0u);
        LlbVkR8PC pc; memset(&pc, 0, sizeof pc);
        pc.p0 = impl->interleaved_q_gate ? impl->d_q_or_qkv.bda : rt->d_q.bda;
        pc.p1 = rt->d_q.bda;
        pc.p2 = rt->d_gate.bda;
        pc.p3 = rt->d_k.bda;
        pc.p4 = rt->d_v.bda;
        pc.p5 = sp->qk_norm ? L->d_qn_kn.bda : rt->d_dummy.bda;
        pc.p6 = BL->kv_k.bda;
        pc.p7 = BL->kv_v.bda;
        pc.u0 = Mu; pc.u1 = (uint32_t)rt->pos; pc.u2 = H; pc.u3 = NKV_H;
        pc.u4 = HD; pc.u5 = (uint32_t)BL->kv_cap; pc.u6 = impl->rope_dim; pc.u7 = flags;
        pc.f0 = (BL->is_swa && hp->rope_theta_swa > 0.0f) ? hp->rope_theta_swa : hp->rope_theta;
        pc.f1 = hp->rms_eps;
        if (llb_vk_r8_dispatch(rt, LLB_VKR8_QK_ROPE_KV, &pc, H + NKV_H, Mu, 1u, 1, err, cap) != 0) return -1;
        llb_vk_stage_end(rt, s, err, cap);
      }

      // Causal GQA Attention + Output Sigmoid Gate
      {
        LlbVkStageSpan s = llb_vk_stage_begin(rt, LLB_VK_STG_ATTN, err, cap);
        uint32_t has_gate = (impl->interleaved_q_gate || sp->attn_out_gate) ? 1u : 0u;
        uint32_t aflags = (BL->is_swa ? 1u : 0u) | (has_gate ? 2u : 0u);
        if (M == 1) {
          uint32_t k_len = (BL->is_swa && hp->sliding_window > 0 && rt->pos + 1 > hp->sliding_window)
                             ? (uint32_t)hp->sliding_window : (uint32_t)(rt->pos + 1);
          uint32_t sk = 1u;
          if (k_len >= 1024u || (k_len >= 512u && H <= 16u)) {
            sk = (k_len + 255u) / 256u;
            if (sk > LLB_VKR8_MAX_SPLITS) sk = LLB_VKR8_MAX_SPLITS;
            if (!impl->pipes[LLB_VKR8_ATTN_REDUCE]) sk = 1u;
          }
          LlbVkR8PC pc; memset(&pc, 0, sizeof pc);
          pc.p0 = rt->d_q.bda; pc.p1 = BL->kv_k.bda; pc.p2 = BL->kv_v.bda;
          pc.p3 = rt->d_gate.bda; pc.p4 = rt->d_attn_out.bda; pc.p5 = impl->d_attn_partial.bda;
          pc.u0 = (uint32_t)rt->pos; pc.u1 = H; pc.u2 = NKV_H; pc.u3 = HD;
          pc.u4 = (uint32_t)hp->sliding_window; pc.u5 = (uint32_t)BL->kv_cap; pc.u6 = sk; pc.u7 = aflags;
          if (llb_vk_r8_dispatch(rt, LLB_VKR8_ATTN_DECODE_256, &pc, (H + 3u) / 4u, sk, 1u, 1, err, cap) != 0) return -1;
          if (sk > 1u) {
            LlbVkR8PC pr; memset(&pr, 0, sizeof pr);
            pr.p0 = impl->d_attn_partial.bda; pr.p1 = rt->d_gate.bda; pr.p2 = rt->d_attn_out.bda;
            pr.u0 = H; pr.u1 = HD; pr.u2 = sk; pr.u3 = has_gate;
            if (llb_vk_r8_dispatch(rt, LLB_VKR8_ATTN_REDUCE, &pr, H, 1u, 1u, 1, err, cap) != 0) return -1;
          }
        } else {
          LlbVkR8PC pc; memset(&pc, 0, sizeof pc);
          pc.p0 = rt->d_q.bda; pc.p1 = BL->kv_k.bda; pc.p2 = BL->kv_v.bda;
          pc.p3 = rt->d_gate.bda; pc.p4 = rt->d_attn_out.bda;
          pc.u0 = Mu; pc.u1 = (uint32_t)rt->pos; pc.u2 = H; pc.u3 = NKV_H;
          pc.u4 = HD; pc.u5 = (uint32_t)hp->sliding_window; pc.u6 = (uint32_t)BL->kv_cap; pc.u7 = aflags;
          if (llb_vk_r8_dispatch(rt, LLB_VKR8_ATTN_PREFILL_256, &pc, H, (Mu + 3u) / 4u, 1u, 1, err, cap) != 0) return -1;
        }
        llb_vk_stage_end(rt, s, err, cap);
      }

      // O Projection -> d_sub_out
      {
        LlbVkStageSpan s = llb_vk_stage_begin(rt, LLB_VK_STG_WO, err, cap);
        if (L->wo.euq.ty) {
          if (llb_vk_r8_fwht_q8(rt, rt->d_attn_out.bda, Mu, NQ, 0u, 1, err, cap) != 0) return -1;
        }
        if (llb_vk_r8_linear_w(rt, &L->wo, rt->d_attn_out.bda, rt->d_sub_out.bda, Mu, D, NQ, 0u, 1, err, cap) != 0) return -1;
        llb_vk_stage_end(rt, s, err, cap);
      }
    }

    // Post-Attention Residual + Pre-FFN Norm (`post_attention_norm` on Qwen3.5!)
    {
      LlbVkStageSpan s = llb_vk_stage_begin(rt, LLB_VK_STG_NORM, err, cap);
      LlbVkR8PC pc; memset(&pc, 0, sizeof pc);
      pc.p0 = rt->d_sub_out.bda;
      pc.p1 = sp->sandwich_norm ? L->attn_post_norm.bda : rt->d_dummy.bda;
      pc.p2 = rt->d_res.bda;
      pc.p3 = L->ffn_norm.bda;
      pc.p4 = rt->d_x.bda;
      pc.u0 = Mu; pc.u1 = D; pc.u2 = 1u; pc.u3 = sp->sandwich_norm ? 1u : 0u;
      pc.f0 = hp->rms_eps; pc.f1 = hp->post_norm_eps;
      if (llb_vk_r8_dispatch(rt, LLB_VKR8_RMSNORM_RES, &pc, Mu, 1u, 1u, 1, err, cap) != 0) return -1;
      llb_vk_stage_end(rt, s, err, cap);
    }

    // FFN (MoE + Shared Expert OR Dense SwiGLU/GeGLU)
    {
      LlbVkStageSpan s = llb_vk_stage_begin(rt, LLB_VK_STG_FFN, err, cap);
      if (L->is_moe) {
        uint32_t E = (uint32_t)rt->n_experts, KU = (uint32_t)rt->n_experts_used, EF = (uint32_t)rt->expert_ffn_dim;
        int moe_gu_euq = (L->ffn_gate_exps.euq.ty != 0u && L->ffn_up_exps.euq.ty != 0u);
        int moe_dn_euq = (L->ffn_down_exps.euq.ty != 0u);
        int sh_is_euq  = (L->has_shexp && (L->shexp_gate.euq.ty != 0u || L->shexp_up.euq.ty != 0u));

        // Router + optional shared FWHT(d_x) in parallel!
        if (llb_vk_r8_linear_raw(rt, &L->ffn_gate_inp, rt->d_x.bda, rt->d_router.bda, Mu, E, D, 0u, 0, err, cap) != 0) return -1;
        if (moe_gu_euq || sh_is_euq) {
          if (llb_vk_r8_fwht_q8(rt, rt->d_x.bda, Mu, D, 0u, 0, err, cap) != 0) return -1;
        }
        llb_vk_r8_barrier(rt);

        // Router top-k (softmax -> top-8 lowest-idx -> renorm to 1.0)
        {
          LlbVkR8PC pc; memset(&pc, 0, sizeof pc);
          pc.p0 = rt->d_router.bda; pc.p1 = rt->d_moe_ids.bda; pc.p2 = rt->d_moe_wts.bda;
          pc.u0 = Mu; pc.u1 = E; pc.u2 = KU;
          pc.u3 = (uint32_t)rt->moe_gating_func; pc.u4 = (uint32_t)sp->moe_norm_topk_prob;
          pc.f0 = rt->expert_weights_scale;
          if (llb_vk_r8_dispatch(rt, LLB_VKR8_MOE_ROUTER_TOPK, &pc, Mu, 1u, 1u, 0, err, cap) != 0) return -1;
        }
        // Launch Shared Expert Gate + Up right now while d_x_euq_q8 still holds FWHT(d_x)!
        if (L->has_shexp) {
          uint32_t SF = (uint32_t)rt->shared_expert_ffn_dim;
          if (llb_vk_r8_linear_w(rt, &L->shexp_gate, rt->d_x.bda, rt->d_shexp_g.bda, Mu, SF, D, 0u, 0, err, cap) != 0) return -1;
          if (llb_vk_r8_linear_w(rt, &L->shexp_up,   rt->d_x.bda, rt->d_shexp_u.bda, Mu, SF, D, 0u, 0, err, cap) != 0) return -1;
        }
        llb_vk_r8_barrier(rt);

        int use_grouped = (M >= 4 && E <= 256u && impl->pipes[LLB_VKR8_MOE_GROUP_SORT] != VK_NULL_HANDLE) ? 1 : 0;
        uint64_t md_bda = impl->d_moe_descs.bda + (uint64_t)il * sizeof(LlbVkR8MoeDesc);

        if (use_grouped) {
          // GPU expert bucket sort (<20us)
          {
            LlbVkR8PC ps; memset(&ps, 0, sizeof ps);
            ps.p0 = rt->d_moe_ids.bda; ps.p1 = impl->d_moe_exp_offs.bda; ps.p2 = impl->d_moe_sorted_mk.bda;
            ps.u0 = Mu * KU; ps.u1 = E; ps.u7 = 0u;
            if (llb_vk_r8_dispatch(rt, LLB_VKR8_MOE_GROUP_SORT, &ps, 1u, 1u, 1u, 1, err, cap) != 0) return -1;
          }
          if (moe_gu_euq) {
            // Grouped EUQ Gate+Up+Act
            LlbVkR8PC pg; memset(&pg, 0, sizeof pg);
            pg.p0 = md_bda; pg.p1 = impl->d_x_euq_q8.bda;
            pg.p2 = impl->d_moe_exp_offs.bda; pg.p3 = impl->d_moe_sorted_mk.bda; pg.p4 = rt->d_moe_h.bda;
            pg.u0 = Mu; pg.u1 = KU; pg.u2 = EF; pg.u3 = D;
            pg.u4 = L->ffn_gate_exps.euq.ty; pg.u5 = L->ffn_gate_exps.euq.group_size;
            pg.u6 = (uint32_t)sp->ffn_act; pg.u7 = 2u;
            if (llb_vk_r8_dispatch(rt, LLB_VKR8_MOE_EUQ, &pg, (EF + 15u) / 16u, E, 1u, 1, err, cap) != 0) return -1;
          } else {
            // Grouped GGUF Gate+Up+Act
            LlbVkR8PC pg; memset(&pg, 0, sizeof pg);
            pg.p0 = L->ffn_gate_exps.raw.bda; pg.p1 = L->ffn_up_exps.raw.bda; pg.p2 = rt->d_x.bda;
            pg.p3 = impl->d_moe_exp_offs.bda; pg.p4 = impl->d_moe_sorted_mk.bda; pg.p5 = rt->d_moe_h.bda;
            pg.p6 = L->ffn_gate_exps.raw.exp_stride; pg.p7 = L->ffn_up_exps.raw.exp_stride;
            pg.u0 = Mu; pg.u1 = KU; pg.u2 = EF; pg.u3 = D;
            pg.u4 = L->ffn_gate_exps.raw.ty; pg.u5 = L->ffn_up_exps.raw.ty; pg.u6 = (uint32_t)sp->ffn_act; pg.u7 = 2u;
            if (llb_vk_r8_dispatch(rt, LLB_VKR8_MOE_GGUF, &pg, (EF + 3u) / 4u, E, 1u, 1, err, cap) != 0) return -1;
          }
          if (moe_dn_euq) {
            // FWHT+Q8_1 of H_moe [M*KU, EF] + Grouped EUQ Down -> d_moe_down_tmp
            if (llb_vk_r8_fwht_q8(rt, rt->d_moe_h.bda, Mu * KU, EF, 0u, 1, err, cap) != 0) return -1;
            LlbVkR8PC pd; memset(&pd, 0, sizeof pd);
            pd.p0 = md_bda; pd.p1 = impl->d_x_euq_q8.bda;
            pd.p2 = impl->d_moe_exp_offs.bda; pd.p3 = impl->d_moe_sorted_mk.bda; pd.p4 = impl->d_moe_down_tmp.bda;
            pd.u0 = Mu; pd.u1 = KU; pd.u2 = D; pd.u3 = EF;
            pd.u4 = L->ffn_down_exps.euq.ty; pd.u5 = L->ffn_down_exps.euq.group_size; pd.u7 = 3u;
            if (llb_vk_r8_dispatch(rt, LLB_VKR8_MOE_EUQ, &pd, (D + 15u) / 16u, E, 1u, 1, err, cap) != 0) return -1;
          } else {
            // Grouped GGUF Down -> d_moe_down_tmp
            LlbVkR8PC pd; memset(&pd, 0, sizeof pd);
            pd.p0 = L->ffn_down_exps.raw.bda; pd.p1 = rt->d_moe_h.bda;
            pd.p2 = impl->d_moe_exp_offs.bda; pd.p3 = impl->d_moe_sorted_mk.bda; pd.p4 = impl->d_moe_down_tmp.bda;
            pd.p5 = L->ffn_down_exps.raw.exp_stride;
            pd.u0 = Mu; pd.u1 = KU; pd.u2 = D; pd.u3 = EF; pd.u4 = L->ffn_down_exps.raw.ty; pd.u7 = 3u;
            if (llb_vk_r8_dispatch(rt, LLB_VKR8_MOE_GGUF, &pd, (D + 3u) / 4u, E, 1u, 1, err, cap) != 0) return -1;
          }
          // Deterministic weighted gather-reduce -> d_sub_out
          {
            LlbVkR8PC pr; memset(&pr, 0, sizeof pr);
            pr.p0 = impl->d_moe_down_tmp.bda; pr.p1 = rt->d_moe_wts.bda; pr.p2 = rt->d_sub_out.bda;
            pr.u0 = Mu; pr.u1 = KU; pr.u2 = D; pr.u7 = 1u;
            if (llb_vk_r8_dispatch(rt, LLB_VKR8_MOE_GROUP_SORT, &pr, (D + 255u) / 256u, Mu, 1u, 1, err, cap) != 0) return -1;
          }
        } else {
          // Decode (M=1..3) MoE
          if (moe_gu_euq) {
            LlbVkR8PC pg; memset(&pg, 0, sizeof pg);
            pg.p0 = md_bda; pg.p1 = impl->d_x_euq_q8.bda; pg.p2 = rt->d_moe_ids.bda; pg.p4 = rt->d_moe_h.bda;
            pg.u0 = Mu; pg.u1 = KU; pg.u2 = EF; pg.u3 = D;
            pg.u4 = L->ffn_gate_exps.euq.ty; pg.u5 = L->ffn_gate_exps.euq.group_size;
            pg.u6 = (uint32_t)sp->ffn_act; pg.u7 = 0u;
            if (llb_vk_r8_dispatch(rt, LLB_VKR8_MOE_EUQ, &pg, (EF + 15u) / 16u, Mu * KU, 1u, 1, err, cap) != 0) return -1;
          } else {
            LlbVkR8PC pg; memset(&pg, 0, sizeof pg);
            pg.p0 = L->ffn_gate_exps.raw.bda; pg.p1 = L->ffn_up_exps.raw.bda; pg.p2 = rt->d_x.bda;
            pg.p3 = rt->d_moe_ids.bda; pg.p4 = rt->d_moe_h.bda;
            pg.p5 = L->ffn_gate_exps.raw.exp_stride; pg.p6 = L->ffn_up_exps.raw.exp_stride;
            pg.u0 = Mu; pg.u1 = KU; pg.u2 = EF; pg.u3 = D;
            pg.u4 = L->ffn_gate_exps.raw.ty; pg.u5 = L->ffn_up_exps.raw.ty; pg.u6 = (uint32_t)sp->ffn_act; pg.u7 = 0u;
            if (llb_vk_r8_dispatch(rt, LLB_VKR8_MOE_GGUF, &pg, (EF + 7u) / 8u, Mu * KU, 1u, 1, err, cap) != 0) return -1;
          }
          if (moe_dn_euq) {
            if (llb_vk_r8_fwht_q8(rt, rt->d_moe_h.bda, Mu * KU, EF, 0u, 1, err, cap) != 0) return -1;
            LlbVkR8PC pd; memset(&pd, 0, sizeof pd);
            pd.p0 = md_bda; pd.p1 = impl->d_x_euq_q8.bda; pd.p2 = rt->d_moe_ids.bda;
            pd.p3 = rt->d_moe_wts.bda; pd.p4 = rt->d_sub_out.bda;
            pd.u0 = Mu; pd.u1 = KU; pd.u2 = D; pd.u3 = EF;
            pd.u4 = L->ffn_down_exps.euq.ty; pd.u5 = L->ffn_down_exps.euq.group_size; pd.u7 = 1u;
            if (llb_vk_r8_dispatch(rt, LLB_VKR8_MOE_EUQ, &pd, (D + 15u) / 16u, Mu, 1u, 1, err, cap) != 0) return -1;
          } else {
            LlbVkR8PC pd; memset(&pd, 0, sizeof pd);
            pd.p0 = L->ffn_down_exps.raw.bda; pd.p1 = rt->d_moe_h.bda; pd.p2 = rt->d_moe_ids.bda;
            pd.p3 = rt->d_moe_wts.bda; pd.p4 = rt->d_sub_out.bda; pd.p5 = L->ffn_down_exps.raw.exp_stride;
            pd.u0 = Mu; pd.u1 = KU; pd.u2 = D; pd.u3 = EF; pd.u4 = L->ffn_down_exps.raw.ty; pd.u7 = 1u;
            if (llb_vk_r8_dispatch(rt, LLB_VKR8_MOE_GGUF, &pd, (D + 7u) / 8u, Mu, 1u, 1, err, cap) != 0) return -1;
          }
        }

        // Finish Shared Expert: Fused SwiGLU+FWHT (when EUQ) -> shexp_down -> sigmoid(dot(shexp_gate_inp, d_x)) * out + d_sub_out
        if (L->has_shexp) {
          uint32_t SF = (uint32_t)rt->shared_expert_ffn_dim;
          if (L->shexp_down.euq.ty) {
            if (llb_vk_r8_fwht_act_q8(rt, rt->d_shexp_g.bda, rt->d_shexp_u.bda, (uint32_t)sp->ffn_act, Mu, SF, 1, err, cap) != 0) return -1;
          } else {
            LlbVkR8PC pa; memset(&pa, 0, sizeof pa);
            pa.p0 = rt->d_shexp_g.bda; pa.p1 = rt->d_shexp_u.bda; pa.p2 = rt->d_shexp_h.bda;
            pa.u0 = Mu * SF; pa.u2 = 4u; pa.u3 = (uint32_t)sp->ffn_act;
            if (llb_vk_r8_dispatch(rt, LLB_VKR8_RMSNORM_RES, &pa, (Mu * SF + 127u) / 128u, 1u, 1u, 1, err, cap) != 0) return -1;
          }
          if (llb_vk_r8_linear_w(rt, &L->shexp_down, rt->d_shexp_h.bda, rt->d_shexp_out.bda, Mu, D, SF, 0u, 1, err, cap) != 0) return -1;
          {
            LlbVkR8PC ps; memset(&ps, 0, sizeof ps);
            ps.p0 = rt->d_shexp_out.bda;
            ps.p1 = L->shexp_gate_inp.buf ? L->shexp_gate_inp.bda : rt->d_dummy.bda;
            ps.p2 = rt->d_sub_out.bda;
            ps.p3 = rt->d_x.bda;
            ps.u0 = Mu; ps.u1 = D; ps.u2 = 3u; ps.u3 = L->shexp_gate_inp.buf ? 1u : 0u;
            if (llb_vk_r8_dispatch(rt, LLB_VKR8_RMSNORM_RES, &ps, Mu, 1u, 1u, 1, err, cap) != 0) return -1;
          }
        }
      } else {
        // Dense FFN (Fused SwiGLU/GeGLU + FWHT when EUQ -> eliminates d_ffn_h roundtrip + 1 GPU barrier!)
        if (L->ffn_gate.euq.ty || L->ffn_up.euq.ty) {
          if (llb_vk_r8_fwht_q8(rt, rt->d_x.bda, Mu, D, 0u, 1, err, cap) != 0) return -1;
        }
        if (llb_vk_r8_linear_w(rt, &L->ffn_gate, rt->d_x.bda, rt->d_ffn_g.bda, Mu, FF, D, 0u, 0, err, cap) != 0) return -1;
        if (llb_vk_r8_linear_w(rt, &L->ffn_up,   rt->d_x.bda, rt->d_ffn_u.bda, Mu, FF, D, 0u, 1, err, cap) != 0) return -1;
        if (L->ffn_down.euq.ty) {
          if (llb_vk_r8_fwht_act_q8(rt, rt->d_ffn_g.bda, rt->d_ffn_u.bda, (uint32_t)sp->ffn_act, Mu, FF, 1, err, cap) != 0) return -1;
        } else {
          LlbVkR8PC pa; memset(&pa, 0, sizeof pa);
          pa.p0 = rt->d_ffn_g.bda; pa.p1 = rt->d_ffn_u.bda; pa.p2 = rt->d_ffn_h.bda;
          pa.u0 = Mu * FF; pa.u2 = 4u; pa.u3 = (uint32_t)sp->ffn_act;
          if (llb_vk_r8_dispatch(rt, LLB_VKR8_RMSNORM_RES, &pa, (Mu * FF + 127u) / 128u, 1u, 1u, 1, err, cap) != 0) return -1;
        }
        if (llb_vk_r8_linear_w(rt, &L->ffn_down, rt->d_ffn_h.bda, rt->d_sub_out.bda, Mu, D, FF, 0u, 1, err, cap) != 0) return -1;
      }
      llb_vk_stage_end(rt, s, err, cap);
    }

    // Post-FFN Residual + Next Layer Pre-Attn Norm (or output_norm on il == n_layer - 1)
    {
      LlbVkStageSpan s = llb_vk_stage_begin(rt, LLB_VK_STG_NORM, err, cap);
      uint64_t next_w_bda = (il + 1 < hp->n_layer) ? impl->layers[il + 1].attn_norm.bda : rt->output_norm.bda;
      LlbVkR8PC pc; memset(&pc, 0, sizeof pc);
      pc.p0 = rt->d_sub_out.bda;
      pc.p1 = sp->sandwich_norm ? L->ffn_post_norm.bda : rt->d_dummy.bda;
      pc.p2 = rt->d_res.bda;
      pc.p3 = next_w_bda;
      pc.p4 = rt->d_x.bda;
      pc.u0 = Mu; pc.u1 = D; pc.u2 = 1u; pc.u3 = sp->sandwich_norm ? 1u : 0u;
      pc.f0 = hp->rms_eps; pc.f1 = hp->post_norm_eps;
      if (llb_vk_r8_dispatch(rt, LLB_VKR8_RMSNORM_RES, &pc, Mu, 1u, 1u, 1, err, cap) != 0) return -1;
      llb_vk_stage_end(rt, s, err, cap);
    }
  }

  // 4. LM Head on last token (M - 1) + logit_scale + softcap + deterministic argmax
  {
    LlbVkStageSpan s = llb_vk_stage_begin(rt, LLB_VK_STG_LM_HEAD, err, cap);
    if (impl->output_w.euq.ty) {
      if (llb_vk_r8_fwht_q8(rt, rt->d_x.bda, 1u, D, (uint32_t)(M - 1), 1, err, cap) != 0) return -1;
      if (llb_vk_r8_linear_w(rt, &impl->output_w, rt->d_x.bda, rt->d_logits.bda, 1u, V, D, 0u, 1, err, cap) != 0) return -1;
    } else {
      if (llb_vk_r8_linear_raw(rt, &impl->output_w.raw, rt->d_x.bda, rt->d_logits.bda, 1u, V, D, (uint32_t)(M - 1), 1, err, cap) != 0) return -1;
    }
    LlbVkR8PC pa; memset(&pa, 0, sizeof pa);
    pa.p0 = rt->d_logits.bda; pa.p1 = rt->d_next_tok.bda; pa.p2 = rt->d_next_val.bda;
    pa.u0 = V;
    pa.f0 = sp->has_logit_scale ? hp->logit_scale : 1.0f;
    pa.f1 = sp->has_softcap ? hp->final_logit_softcapping : 0.0f;
    if (llb_vk_r8_dispatch(rt, LLB_VKR8_ARGMAX, &pa, 1u, 1u, 1u, 0, err, cap) != 0) return -1;
    llb_vk_stage_end(rt, s, err, cap);
  }

  if (llb_vk_flush(rt, err, cap) != 0) return -1;
  rt->pos += M;
  if (out_tok) {
    if (llb_vk_download_raw(rt, out_tok, rt->d_next_tok.buf, 0ull, sizeof(int32_t), err, cap) != 0) return -1;
  }
  if (out_logits) {
    if (llb_vk_download_raw(rt, out_logits, rt->d_logits.buf, 0ull, (uint64_t)V * sizeof(float), err, cap) != 0) return -1;
  }
  return 0;
}

#endif // LLB_VK_RUNTIME_DEFINED && !LLB_COMMON_VK_R8_FUNCS_H
