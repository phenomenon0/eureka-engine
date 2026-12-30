// host/llb_common_vk_serve.h — Unified Paged-16 KV Serving Adapter for Vulkan (`vulkan` & `mobile_vk`)
// Release 6 (W3 — Amendments A7 & A9): Pure C11/C23, zero -lvulkan link dependency, implements
// `LlbServeEngine` over `LlbVkRuntime` while preserving all R4/R5 matmul/norm/FFN/MoE + persistent
// descriptor wins!
//
// Key Invariants (A7 + A9):
//   - Separate `LlbVkServeShaderPack` (`<= LLB_VK_SERVE_MAX_SHADERS = 8`) so R5's `r5_shaders[24]`
//     is NEVER overflowed.
//   - Per-layer KV pool buffers (`paged_k`, `paged_v`) strictly clamped to `maxStorageBufferRange`.
//   - Pre-baked persistent serving descriptor sets (`ds_qk_rope_paged[nL]` 9 bufs, `ds_attn_paged[nL]`
//     7 bufs, `ds_gather_rows` 3 bufs, `ds_lm_head_srv` 3 bufs, `ds_argmax_srv` 3 bufs) with 0
//     per-step descriptor allocations; reuses R5 pre-baked backbone descriptor sets whenever active.
//   - Coalesced single-`VkCommandBuffer` metadata uploads (`d_tok`, `d_tok_meta`, `d_sel_idx`, and
//     dirty `d_page_table` rows) recorded directly ahead of compute dispatches (1 submit/step for
//     common `n_ge1 <= 16`!).
//   - Selective LM-head striped in `<= LLB_SERVE_LM_STRIPE` (16) row chunks into dedicated `d_lm_in`
//     + `d_logits_batch[16*V]` (0 LM-head work when `n_ge1 == 0`, zero in-place gather race!).
//   - Batched `ram_warm_save` / `ram_warm_restore` packing all `vkCmdCopyBuffer`s per `stage_cap`
//     chunk (1 submit per 64 MiB instead of 2 * n_layers * n_blocks fence waits!).
#ifndef LLB_COMMON_VK_SERVE_H
#define LLB_COMMON_VK_SERVE_H

#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef LLB_COMMON_VK_H
#include "llb_common_vk.h"
#endif

#include "llb_common_serve_abi.h"
#include "llb_composable_graph_abi.h"
#include "llb_fast_contract.h"

#define LLB_VK_HAS_SERVE_INIT_GRAPH 1
#define LLB_VK_HAS_TEST_A3_SPIKE    1
#define LLB_VK_SERVE_MAX_SHADERS    8
#define LLB_VKSRV_MAX_NBUFS         10u
#define LLB_VKSRV_MAX_TRACE         16

enum {
  LLB_VKSRV_QK_NORM_ROPE_KV_PAGED = 0,
  LLB_VKSRV_ATTN_PAGED_BATCH,
  LLB_VKSRV_ATTN_PAGED_BATCH_SG,
  LLB_VKSRV_GATHER_ROWS_F32,
  LLB_VKSRV_ARGMAX_BATCH,
  LLB_VKSRV_ARGMAX_BATCH_SG,
  LLB_VKSRV_PIPE_COUNT
};

typedef struct {
  VkPipeline pipe;
  const char* visit_mask; // Little-endian hex, one nibble per four logical visits.
} LlbVkServeEuq64;

typedef struct {
  int               n_shaders;
  LlbVkR5ShaderBlob shaders[LLB_VK_SERVE_MAX_SHADERS];
} LlbVkServeShaderPack;

typedef struct {
  VkDescriptorSet ds_qk_rope_paged; // 9 bufs
  VkDescriptorSet ds_attn_paged;    // 7 bufs
} LlbVkServeLayerDesc;

typedef struct {
  LlbVkRuntime*         rt;
  int                   owns_rt;
  LlbServeKvGeom        geom;
  int                   max_pages;
  int                   lm_stripe;
  size_t                kv_row_bytes;
  size_t                layer_blk_bytes;
  int                   has_subgroup_arith;

  // Dedicated serving pipelines (never overflows R5's 24-slot table!)
  VkDescriptorSetLayout dsls[LLB_VKSRV_PIPE_COUNT];
  VkPipelineLayout      layouts[LLB_VKSRV_PIPE_COUNT];
  VkPipeline            pipes[LLB_VKSRV_PIPE_COUNT];
  uint32_t              nbufs[LLB_VKSRV_PIPE_COUNT];

  // Pre-baked persistent serving descriptor sets
  VkDescriptorPool      serve_desc_pool;
  VkDescriptorSetLayout canon_dsl[LLB_VKSRV_MAX_NBUFS + 1u];
  LlbVkServeLayerDesc*  layer_descs;
  VkDescriptorSet       ds_gather_rows; // 3 bufs: d_x, d_sel_idx, d_lm_in
  VkDescriptorSet       ds_lm_head_srv; // 3 bufs: output, d_lm_in, d_logits_batch
  VkDescriptorSet       ds_argmax_srv;  // 3 bufs: d_logits_batch, d_argmax_tok, d_argmax_val
  int                   desc_baked;

  // Flat uniform paged KV device buffers per layer (each <= maxStorageBufferRange)
  LlbVkBuf              paged_k[LLB_CG_MAX_LAYERS];
  LlbVkBuf              paged_v[LLB_CG_MAX_LAYERS];

  // Fixed-address device serving metadata & striped LM-head buffers
  LlbVkBuf              d_tok_meta;     // [2 * M_MAX] int32: {slot, pos}
  LlbVkBuf              d_page_table;   // [max_slots * max_pages] int32
  LlbVkBuf              d_sel_idx;      // [M_MAX] int32
  LlbVkBuf              d_lm_in;        // [lm_stripe * D] float (dedicated gather dst, A7)
  LlbVkBuf              d_logits_batch; // [lm_stripe * V] float (A7)
  LlbVkBuf              d_argmax_tok;   // [lm_stripe] int32
  LlbVkBuf              d_argmax_val;   // [lm_stripe] float

  // Host mirrors & dirty-row tracking for coalesced single-cmd upload (A9)
  int32_t*              host_page_table;
  uint8_t               pt_dirty[LLB_SERVE_MAX_SLOTS];
  int32_t               slot_n_pages[LLB_SERVE_MAX_SLOTS];
  int32_t               slot_pos[LLB_SERVE_MAX_SLOTS];
  int32_t*              host_tok_meta;
  int32_t*              host_sel_rows;
  uint8_t*              host_sel_want;
  char                  model_name[192];

  // Unified North-Star Composable Graph BDA Serving State (allocated ONLY when use_bda_graph == 1)
  int                   use_bda_graph;
  LlbVkServeEuq64        attn_euq64, gdn_euq64;
  VkPipeline            moe_euq_tiled_pipe;
  VkPipeline            vk_tile_euq_cm_pipe;
  VkPipeline            vk_tile_euq_cm64_pipe;
  VkPipeline            vk_tile_gguf_cm_pipe;
  VkPipeline            vk_tile_gguf_cm128_pipe;
  VkPipeline            vk_tile_moe_cm_pipe;
  VkPipeline            vk_tile_flash_cm_pipe;
  VkPipeline            vk_tile_gu_dec_pipe;
  VkPipeline            vk_tile_attn_dec_pipe;
  VkPipeline            vk_tile_norm_p3_pipe;
  VkPipeline            vk_tile_q8_dec_pipe;
  VkPipeline            vk_tile_q8_nr4_pipe;
  VkPipeline            vk_tile_q6k_dec_pipe;
  VkPipeline            vk_tile_ple_dec_pipe;
  VkPipeline            vk_tile_ple_proj_pipe;
  VkPipeline            vk_tile_q8_gu_pipe;
  VkPipeline            vk_tile_lm4_dec_pipe;
  VkCommandBuffer       b1_cmd[2];
  int                   b1_valid[2];
  uint64_t              b1_dl_off[2];
  int                   vk_tile_splice_on;
  int                   xq8_is_f16;
  int                   exact_mode;
  LlbFastContract       fc;
  uint32_t              fc_layer;
  uint32_t              fc_item_m;
  uint32_t              fc_n_items;
  uint32_t              fc_op;
  int                   fc_rc;
  int                   fc_skip_rec;
  uint32_t              fc_kid_r8[LLB_VKR8_PIPE_COUNT];
  uint32_t              fc_kid_euq_sm[4];
  uint32_t              fc_kid_moe_euq_tiled;
  uint32_t              fc_kid_moe_euq_grp;
  uint32_t              fc_kid_moe_gguf_grp;
  uint32_t              fc_kid_attn_prefill;
  uint32_t              fc_kid_vk_tile_euq_cm;
  uint32_t              fc_kid_vk_tile_euq_cm64;
  uint32_t              fc_kid_vk_tile_gguf_cm;
  uint32_t              fc_kid_vk_tile_gguf_cm128;
  uint32_t              fc_kid_vk_tile_moe_cm;
  uint32_t              fc_kid_vk_tile_flash_cm;
  uint32_t              fc_kid_vk_tile_gu_dec;
  uint32_t              fc_kid_vk_tile_attn_dec;
  uint32_t              fc_kid_vk_tile_q8_dec;
  uint32_t              fc_kid_vk_tile_q8_nr4;
  uint32_t              fc_kid_vk_tile_q6k_dec;
  uint32_t              fc_kid_vk_tile_ple_dec;
  uint32_t              fc_kid_vk_tile_ple_proj;
  uint32_t              fc_kid_vk_tile_q8_gu;
  uint32_t              fc_kid_vk_tile_lm4_dec;
  LlbVkBuf              d_argmax_part_v, d_argmax_part_i;
  LlbVkBuf              paged_kv_pool, d_part_o, d_part_m, d_part_l, d_items;
  uint32_t              kv_k_off[LLB_CG_MAX_VISITS], kv_v_off[LLB_CG_MAX_VISITS], kv_row_b[LLB_CG_MAX_VISITS];
  int                   max_shadows, n_banks, n_gdn_layers, n_qsa_layers;
  uint32_t              sc_ch_per_visit, mtp_kv_row_b, mtp_kv_bpb;
  int                   live_bank[LLB_SERVE_MAX_SLOTS], shadow_bank[LLB_SERVE_MAX_SLOTS], trace_slot[LLB_SERVE_MAX_SLOTS];
  int32_t               ckpt_anchor[LLB_SERVE_MAX_SLOTS], trace_len[LLB_SERVE_MAX_SLOTS];
  int32_t               trace_toks[LLB_SERVE_MAX_SLOTS][LLB_VKSRV_MAX_TRACE];
  uint8_t               ckpt_active[LLB_SERVE_MAX_SLOTS], bank_used[LLB_SERVE_MAX_SLOTS + 16], trace_used[16];
  int32_t               ple_prev[LLB_SERVE_MAX_SLOTS][LLB_VK_R8_MAX_PLE_NGRAM];
  int32_t               ckpt_ple_prev[LLB_SERVE_MAX_SLOTS][LLB_VK_R8_MAX_PLE_NGRAM];
  int32_t               mtp_kv_pos[LLB_SERVE_MAX_SLOTS];
  uint8_t               mtp_h_valid[LLB_SERVE_MAX_SLOTS];
  LlbVkBuf*             d_gdn_conv_banks;
  LlbVkBuf*             d_gdn_S_banks;
  LlbVkBuf*             d_trace_qkv;
  LlbVkBuf*             d_trace_cout;
  LlbVkBuf*             d_trace_dec;
  LlbVkBuf*             d_trace_bet;
  float*                h_ple_emb;
  LlbVkBuf              d_ple_emb, d_ple_key, d_ple_val, d_ple_gated, d_ple_normed, d_ple_conv_hist, d_trace_ple_normed;
  LlbVkBuf              d_sconv_banks, d_sconv_trace, d_tok_bank, d_tok_tptr, d_tok_tstep;
  int32_t*              host_tok_bank;
  int32_t*              host_tok_tstep;
  uint64_t*             host_tok_tptr;
  LlbVkBuf              d_hc_xn, d_hc_di, d_hc_lo, d_hc_up, d_hc_inj;
  LlbVkBuf              d_ar_blocks[8], d_ar_pre_blocks[2], d_ar_prelude, d_ar_bank[4], d_ar_bank_out;
  LlbVkBuf              d_ar_mixed, d_ar_msgs, d_ar_inp[3], d_ctrl_cat, d_ctrl_g;
  LlbVkBuf              d_rel_r, d_sinks, d_rel_tbl, d_k_dyn, d_v_dyn;
  LlbVkBuf*             d_idx_raw;
  LlbVkBuf*             d_idx_pool;
  LlbVkBuf              d_idx_k, d_idx_q, d_idx_w, d_idx_sc, d_idx_sel_b, d_idx_sel_c;
  LlbVkBuf              d_ple_proj_all, d_ple_inp, d_ple_gate, d_ple_act, d_ple_out;
  LlbVkBuf              d_mlp_out, d_moe_in, d_router_in;
  LlbVkBuf              d_slot_h_nextn, d_slot_h_verify, d_mtp_sync_hidden, d_mtp_h_cur, d_mtp_tok_emb, d_mtp_eh_cat, d_mtp_kv_pool, d_spec_kv, d_sd_h;
  int                   prof_on;
  VkQueryPool           prof_pool;
  uint32_t              prof_nq;
  uint32_t              prof_nrec;
  uint16_t              prof_rec_stg[2048];
  uint16_t              prof_rec_q0[2048];
  uint16_t              prof_rec_q1[2048];
  double                prof_ms[18];
} LlbVkServeCtx;

// ---- Helpers ----------------------------------------------------------------
static inline void* llb_vk_serve_alloc_aligned(size_t bytes) {
  size_t sz = bytes ? bytes : 64u;
  if (sz > SIZE_MAX - 63u) return NULL;
  sz = (sz + 63u) & ~(size_t)63u;
#if (defined(_POSIX_C_SOURCE) && _POSIX_C_SOURCE >= 200112L) || defined(_GNU_SOURCE) || defined(__APPLE__)
  void* p = NULL;
  if (posix_memalign(&p, 64u, sz) != 0) return NULL;
  return p;
#else
  return aligned_alloc(64u, sz);
#endif
}

static inline int llb_vk_serve_name_to_id(const char* name, int* out_needs_sg) {
  if (!name) return -1;
  *out_needs_sg = 0;
  if (!strcmp(name, "qk_norm_rope_kv_paged")) return LLB_VKSRV_QK_NORM_ROPE_KV_PAGED;
  if (!strcmp(name, "attn_paged_batch"))      return LLB_VKSRV_ATTN_PAGED_BATCH;
  if (!strcmp(name, "attn_paged_batch_sg"))   { *out_needs_sg = 1; return LLB_VKSRV_ATTN_PAGED_BATCH_SG; }
  if (!strcmp(name, "gather_rows_f32"))       return LLB_VKSRV_GATHER_ROWS_F32;
  if (!strcmp(name, "argmax_batch"))          return LLB_VKSRV_ARGMAX_BATCH;
  if (!strcmp(name, "argmax_batch_sg"))       { *out_needs_sg = 1; return LLB_VKSRV_ARGMAX_BATCH_SG; }
  return -1;
}

static inline int llb_vk_serve_create_dsl(LlbVkRuntime* rt, uint32_t nb,
                                          VkDescriptorSetLayout* out_dsl,
                                          char* err, size_t cap) {
  if (nb == 0u || nb > LLB_VKSRV_MAX_NBUFS) {
    snprintf(err, cap, "Vulkan serve invalid binding count %u", nb);
    return -1;
  }
  VkDescriptorSetLayoutBinding binds[LLB_VKSRV_MAX_NBUFS];
  for (uint32_t b = 0; b < nb; b++) {
    memset(&binds[b], 0, sizeof binds[b]);
    binds[b].binding = b;
    binds[b].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    binds[b].descriptorCount = 1u;
    binds[b].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  }
  VkDescriptorSetLayoutCreateInfo dlci;
  memset(&dlci, 0, sizeof dlci);
  dlci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  dlci.bindingCount = nb;
  dlci.pBindings = binds;
  if (rt->vk.CreateDescriptorSetLayout(rt->dev, &dlci, NULL, out_dsl) != VK_SUCCESS) {
    snprintf(err, cap, "Vulkan serve vkCreateDescriptorSetLayout(nb=%u) failed", nb);
    return -1;
  }
  return 0;
}

static inline int llb_vk_serve_bake_set(LlbVkServeCtx* sc, uint32_t nb,
                                        const VkDescriptorBufferInfo* infos,
                                        VkDescriptorSet* out_ds,
                                        char* err, size_t cap) {
  LlbVkRuntime* rt = sc->rt;
  if (nb == 0u || nb > LLB_VKSRV_MAX_NBUFS) {
    snprintf(err, cap, "Vulkan serve bake_set invalid nb=%u", nb);
    return -1;
  }
  if (!sc->canon_dsl[nb]) {
    if (llb_vk_serve_create_dsl(rt, nb, &sc->canon_dsl[nb], err, cap) != 0) return -1;
  }
  VkDescriptorSetAllocateInfo dai;
  memset(&dai, 0, sizeof dai);
  dai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  dai.descriptorPool = sc->serve_desc_pool;
  dai.descriptorSetCount = 1u;
  dai.pSetLayouts = &sc->canon_dsl[nb];
  VkDescriptorSet ds = VK_NULL_HANDLE;
  if (rt->vk.AllocateDescriptorSets(rt->dev, &dai, &ds) != VK_SUCCESS) {
    snprintf(err, cap, "Vulkan serve persistent vkAllocateDescriptorSets(nb=%u) failed", nb);
    return -1;
  }
  VkWriteDescriptorSet writes[LLB_VKSRV_MAX_NBUFS];
  for (uint32_t i = 0; i < nb; i++) {
    memset(&writes[i], 0, sizeof writes[i]);
    writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[i].dstSet = ds;
    writes[i].dstBinding = i;
    writes[i].descriptorCount = 1u;
    writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[i].pBufferInfo = &infos[i];
  }
  rt->vk.UpdateDescriptorSets(rt->dev, nb, writes, 0u, NULL);
  *out_ds = ds;
  return 0;
}

// Dispatch with pre-baked persistent DS (even if R5 desc_mode == 0!)
static inline int llb_vk_serve_dispatch_baked(LlbVkRuntime* rt,
                                              VkPipeline pipe, VkPipelineLayout layout,
                                              VkDescriptorSet ds, const LlbVkPC* pc,
                                              uint32_t gx, uint32_t gy, uint32_t gz,
                                              int do_barrier, char* err, size_t cap) {
  if (gx == 0u || gy == 0u || gz == 0u) return 0;
  if (gx > rt->props.limits.maxComputeWorkGroupCount[0] ||
      gy > rt->props.limits.maxComputeWorkGroupCount[1] ||
      gz > rt->props.limits.maxComputeWorkGroupCount[2]) {
    snprintf(err, cap, "Vulkan serve dispatch grid (%u,%u,%u) exceeds device limits", gx, gy, gz);
    return -1;
  }
  if (!rt->cmd_open && llb_vk_cmd_begin(rt, err, cap) != 0) return -1;
  rt->vk.CmdBindPipeline(rt->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
  rt->vk.CmdBindDescriptorSets(rt->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0u, 1u, &ds, 0u, NULL);
  rt->vk.CmdPushConstants(rt->cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, (uint32_t)sizeof(*pc), pc);
  rt->vk.CmdDispatch(rt->cmd, gx, gy, gz);
  if (do_barrier) llb_vk_r5_compute_barrier(rt);
  return 0;
}

// Linear dispatch reusing ALL R5 tiled/subgroup OR R4 base pipelines AND honoring pre-baked DS!
static inline int llb_vk_serve_linear(LlbVkRuntime* rt, const LlbVkTensor* W,
                                      const LlbVkBuf* X, const LlbVkBuf* Y,
                                      VkDescriptorSet baked_ds,
                                      uint32_t M, uint32_t N, uint32_t K, uint32_t x_row_off,
                                      int do_barrier, char* err, size_t cap) {
  VkDescriptorBufferInfo bufs[3] = {
    llb_vk_tinfo(W, &rt->d_dummy), llb_vk_binfo(X), llb_vk_binfo(Y)
  };
  LlbVkPC pc;
  memset(&pc, 0, sizeof pc);
  pc.u0 = M; pc.u1 = N; pc.u2 = K; pc.u3 = W->ty; pc.u4 = x_row_off;

  VkPipeline pipe = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  uint32_t gx = 0u, gy = M;
  int is_r5 = 0, pid = LLB_VKP_LINEAR_F32;

  if (rt->r5.inited && rt->gplan.vk_prefill_mode >= 1 && M >= 8u) {
    if (W->ty == LLB_TY_Q4_K) {
      if (M >= 64u && rt->r5.pipes[LLB_VKR5_LINEAR_Q4_K_TILED64]) {
        is_r5 = 1; pid = LLB_VKR5_LINEAR_Q4_K_TILED64;
        gx = (N + 63u) / 64u; gy = (M + 63u) / 64u;
      } else if (rt->r5.pipes[LLB_VKR5_LINEAR_Q4_K_TILED]) {
        is_r5 = 1; pid = LLB_VKR5_LINEAR_Q4_K_TILED;
        gx = (N + 63u) / 64u; gy = (M + 31u) / 32u;
      }
    } else if (W->ty == LLB_TY_Q6_K && rt->r5.pipes[LLB_VKR5_LINEAR_Q6_K_TILED]) {
      is_r5 = 1; pid = LLB_VKR5_LINEAR_Q6_K_TILED;
      gx = (N + 63u) / 64u; gy = (M + 31u) / 32u;
    } else if (W->ty == LLB_TY_Q8_0 && rt->r5.pipes[LLB_VKR5_LINEAR_Q8_0_TILED]) {
      is_r5 = 1; pid = LLB_VKR5_LINEAR_Q8_0_TILED;
      gx = (N + 63u) / 64u; gy = (M + 31u) / 32u;
    }
  }
  if (!is_r5 && rt->r5.inited && rt->gplan.vk_decode_mode >= 1 && rt->r5.has_subgroup_arith) {
    if (W->ty == LLB_TY_Q4_K && rt->r5.pipes[LLB_VKR5_LINEAR_Q4_K_SG]) {
      is_r5 = 1; pid = LLB_VKR5_LINEAR_Q4_K_SG; gx = (N + 3u) / 4u; gy = M;
    } else if (W->ty == LLB_TY_Q6_K && rt->r5.pipes[LLB_VKR5_LINEAR_Q6_K_SG]) {
      is_r5 = 1; pid = LLB_VKR5_LINEAR_Q6_K_SG; gx = (N + 3u) / 4u; gy = M;
    } else if (W->ty == LLB_TY_Q8_0 && rt->r5.pipes[LLB_VKR5_LINEAR_Q8_0_SG]) {
      is_r5 = 1; pid = LLB_VKR5_LINEAR_Q8_0_SG; gx = (N + 3u) / 4u; gy = M;
    }
  }
  if (!is_r5) {
    uint32_t wg = (uint32_t)(rt->sched.vk_workgroup_x > 0 ? rt->sched.vk_workgroup_x : 128);
    uint32_t sg = (uint32_t)(rt->sched.vk_subgroup_size > 0 ? rt->sched.vk_subgroup_size : 32);
    uint32_t rpw = (wg >= sg) ? (wg / sg) : 1u;
    if (W->ty == LLB_TY_Q4_K)      pid = LLB_VKP_LINEAR_Q4_K;
    else if (W->ty == LLB_TY_Q6_K) pid = LLB_VKP_LINEAR_Q6_K;
    else if (W->ty == LLB_TY_Q8_0) pid = LLB_VKP_LINEAR_Q8_0;
    else                           pid = LLB_VKP_LINEAR_F32;
    gx = (N + rpw - 1u) / rpw;
    gy = M;
  }

  if (baked_ds != VK_NULL_HANDLE) {
    pipe = is_r5 ? rt->r5.pipes[pid] : rt->pipes[pid];
    layout = is_r5 ? rt->r5.layouts[pid] : rt->layouts[pid];
    return llb_vk_serve_dispatch_baked(rt, pipe, layout, baked_ds, &pc, gx, gy, 1u, do_barrier, err, cap);
  }
  return llb_vk_r5_dispatch(rt, is_r5, pid, VK_NULL_HANDLE, bufs, 3u, &pc, gx, gy, 1u, do_barrier, err, cap);
}

static inline uint64_t llb_vk_serve_total_device_heap(const LlbVkRuntime* rt) {
  uint64_t dev_tot = 0ull, any_tot = 0ull;
  for (uint32_t i = 0; i < rt->mem_props.memoryHeapCount; i++) {
    uint64_t sz = (uint64_t)rt->mem_props.memoryHeaps[i].size;
    if (rt->mem_props.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
      if (sz > dev_tot) dev_tot = sz;
    }
    if (sz > any_tot) any_tot = sz;
  }
  return dev_tot ? dev_tot : any_tot;
}

// ---- LlbServeEngine Vtable Implementations ----------------------------------
static int llb_vk_serve_query_kv_geom(void* vctx, LlbServeKvGeom* out_geom) {
  LlbVkServeCtx* sc = (LlbVkServeCtx*)vctx;
  if (!sc || !out_geom) return -1;
  *out_geom = sc->geom;
  return 0;
}

static int llb_vk_serve_set_slot_page_table(void* vctx, int slot,
                                            const int32_t* phys_blocks, int n_pages,
                                            char* err, size_t err_cap) {
  LlbVkServeCtx* sc = (LlbVkServeCtx*)vctx;
  if (!sc) { snprintf(err, err_cap, "null vk serve ctx"); return -1; }
  if (slot < 0 || slot >= sc->geom.max_slots) {
    snprintf(err, err_cap, "slot %d out of range [0,%d)", slot, sc->geom.max_slots);
    return -1;
  }
  if (n_pages < 0 || n_pages > sc->max_pages) {
    snprintf(err, err_cap, "n_pages %d out of range [0,%d]", n_pages, sc->max_pages);
    return -1;
  }
  if (n_pages > 0 && !phys_blocks) {
    snprintf(err, err_cap, "null phys_blocks with n_pages=%d", n_pages);
    return -1;
  }
  for (int p = 0; p < n_pages; p++) {
    if (phys_blocks[p] < 0 || phys_blocks[p] >= sc->geom.n_phys_blocks) {
      snprintf(err, err_cap, "phys_blocks[%d]=%d out of range [0,%d)",
               p, phys_blocks[p], sc->geom.n_phys_blocks);
      return -1;
    }
  }
  int32_t* dst = sc->host_page_table + (size_t)slot * (size_t)sc->max_pages;
  for (int p = 0; p < n_pages; p++) dst[p] = phys_blocks[p];
  for (int p = n_pages; p < sc->max_pages; p++) dst[p] = -1;
  sc->slot_n_pages[slot] = n_pages;
  sc->pt_dirty[slot] = 1u; // coalesced into next forward VkCommandBuffer (A9!)
  return 0;
}

static int llb_vk_serve_slot_rewind(void* vctx, int slot, int32_t new_pos,
                                    char* err, size_t err_cap) {
  LlbVkServeCtx* sc = (LlbVkServeCtx*)vctx;
  if (!sc) { snprintf(err, err_cap, "null vk serve ctx"); return -1; }
  if (slot < 0 || slot >= sc->geom.max_slots) {
    snprintf(err, err_cap, "slot %d out of range [0,%d)", slot, sc->geom.max_slots);
    return -1;
  }
  if (new_pos < 0 || new_pos > sc->geom.max_ctx) {
    snprintf(err, err_cap, "new_pos %d out of range [0,%d]", new_pos, sc->geom.max_ctx);
    return -1;
  }
  sc->slot_pos[slot] = new_pos;
  if (new_pos == 0) {
    int32_t* dst = sc->host_page_table + (size_t)slot * (size_t)sc->max_pages;
    for (int p = 0; p < sc->max_pages; p++) dst[p] = -1;
    sc->slot_n_pages[slot] = 0;
    sc->pt_dirty[slot] = 1u;
  }
  return 0;
}

static int llb_vk_serve_forward_batch(void* vctx, const LlbServeBatchIn* in,
                                      LlbServeOut* out, char* err, size_t err_cap) {
  LlbVkServeCtx* sc = (LlbVkServeCtx*)vctx;
  if (!sc || !sc->rt || !in) { snprintf(err, err_cap, "invalid vk serve forward args"); return -1; }
  LlbVkRuntime* rt = sc->rt;
  const LlbVkArchSpec* sp = &rt->spec;
  const LlbCgHParams* hp = &rt->meta.hp;

  if (in->n_items <= 0 || in->n_items > sc->geom.max_slots ||
      !in->slot_ids || !in->pos0 || !in->m_per_slot || !in->toks || !in->want_logits) {
    snprintf(err, err_cap, "invalid LlbServeBatchIn header (n_items=%d max_slots=%d)",
             in->n_items, sc->geom.max_slots);
    return -1;
  }
  if (in->m_total <= 0 || in->m_total > sc->geom.max_batch_tokens) {
    snprintf(err, err_cap, "invalid m_total=%d (max=%d)", in->m_total, sc->geom.max_batch_tokens);
    return -1;
  }

  // Validate strict slot uniqueness, pos/page bounds, and pack host_tok_meta
  uint8_t seen[LLB_SERVE_MAX_SLOTS];
  memset(seen, 0, sizeof seen);
  int m_cursor = 0;
  for (int i = 0; i < in->n_items; i++) {
    int32_t slot = in->slot_ids[i];
    int32_t p0 = in->pos0[i];
    int32_t mi = in->m_per_slot[i];
    if (slot < 0 || slot >= sc->geom.max_slots) {
      snprintf(err, err_cap, "slot_ids[%d]=%d out of range", i, slot); return -1;
    }
    if (seen[slot]) {
      snprintf(err, err_cap, "duplicate slot_id=%d in forward_batch", slot); return -1;
    }
    seen[slot] = 1u;
    if (p0 < 0 || mi <= 0 || mi > sc->geom.max_batch_tokens - m_cursor ||
        p0 > sc->geom.max_ctx - mi) {
      snprintf(err, err_cap, "slot %d pos/len OOB (pos0=%d m=%d max_ctx=%d)",
               slot, p0, mi, sc->geom.max_ctx);
      return -1;
    }
    int32_t last_page = (p0 + mi - 1) >> 4;
    if (last_page >= sc->slot_n_pages[slot]) {
      snprintf(err, err_cap, "slot %d missing page %d (mapped=%d)",
               slot, last_page, sc->slot_n_pages[slot]);
      return -1;
    }
    const int32_t* pt = sc->host_page_table + (size_t)slot * (size_t)sc->max_pages;
    for (int32_t lp = 0; lp <= last_page; lp++) {
      if (pt[lp] < 0 || pt[lp] >= sc->geom.n_phys_blocks) {
        snprintf(err, err_cap, "slot %d unmapped page %d (pb=%d)", slot, lp, pt[lp]);
        return -1;
      }
    }
    for (int32_t k = 0; k < mi; k++) {
      int m = m_cursor + k;
      sc->host_tok_meta[2 * m]     = slot;
      sc->host_tok_meta[2 * m + 1] = p0 + k;
    }
    m_cursor += mi;
  }
  if (m_cursor != in->m_total) {
    snprintf(err, err_cap, "m_total mismatch (%d != sum %d)", in->m_total, m_cursor);
    return -1;
  }

  uint32_t M = (uint32_t)in->m_total;
  uint32_t D = (uint32_t)hp->n_embd, FF = (uint32_t)hp->n_ff;
  uint32_t H = (uint32_t)hp->n_head, NKV_H = (uint32_t)hp->n_head_kv, HD = (uint32_t)hp->head_dim;
  uint32_t NQ = H * HD, NKV = NKV_H * HD, V = (uint32_t)hp->n_vocab;
  uint32_t wg = (uint32_t)(rt->sched.vk_workgroup_x > 0 ? rt->sched.vk_workgroup_x : 128);
  uint32_t sg = (uint32_t)(rt->sched.vk_subgroup_size > 0 ? rt->sched.vk_subgroup_size : 32);
  uint32_t rpw = (wg >= sg) ? (wg / sg) : 1u;

  int n_ge1 = 0, n_eq2 = 0;
  for (uint32_t m = 0; m < M; m++) {
    if (in->toks[m] < 0 || in->toks[m] >= (int32_t)V) {
      snprintf(err, err_cap, "toks[%u]=%d out of range [0,%u)", m, in->toks[m], V);
      return -1;
    }
    uint8_t wl = in->want_logits[m];
    if (wl > 2u) {
      snprintf(err, err_cap, "want_logits[%u]=%u invalid", m, (unsigned)wl);
      return -1;
    }
    if (wl >= 1u) {
      sc->host_sel_rows[n_ge1] = (int32_t)m;
      sc->host_sel_want[n_ge1] = wl;
      n_ge1++;
      if (wl == 2u) n_eq2++;
    }
  }
  if (n_ge1 > 0 && (!out || !out->out_argmax)) {
    snprintf(err, err_cap, "out_argmax is NULL with n_ge1=%d", n_ge1); return -1;
  }
  if (n_eq2 > 0 && (!out || !out->out_logits)) {
    snprintf(err, err_cap, "out_logits is NULL with n_eq2=%d", n_eq2); return -1;
  }

  // ---- Coalesced Per-Step Metadata Upload Inside Forward VkCommandBuffer (A9) ----
  if (rt->cmd_open) {
    if (llb_vk_flush(rt, err, err_cap) != 0) return -1;
  }
  uint64_t tok_bytes = (uint64_t)M * sizeof(int32_t);
  uint64_t meta_bytes = (uint64_t)M * 2ull * sizeof(int32_t);
  uint64_t sel_bytes = (uint64_t)(n_ge1 > 0 ? n_ge1 : 1) * sizeof(int32_t);
  uint64_t row_pt_bytes = (uint64_t)sc->max_pages * sizeof(int32_t);

  uint64_t off_tok  = 0ull;
  uint64_t off_meta = llb_vk_align_up(off_tok + tok_bytes, 16ull);
  uint64_t off_sel  = llb_vk_align_up(off_meta + meta_bytes, 16ull);
  uint64_t stg_pos  = llb_vk_align_up(off_sel + sel_bytes, 16ull);

  int dirty_slots[LLB_SERVE_MAX_SLOTS];
  uint64_t dirty_stg_off[LLB_SERVE_MAX_SLOTS];
  int n_dirty = 0;
  for (int s = 0; s < sc->geom.max_slots; s++) {
    if (sc->pt_dirty[s]) {
      if (stg_pos + row_pt_bytes > rt->stage_cap) {
        // Extremely large page table fallback: upload remaining dirty rows individually first
        if (llb_vk_upload_raw(rt, sc->d_page_table.buf, (uint64_t)s * row_pt_bytes,
                              sc->host_page_table + (size_t)s * (size_t)sc->max_pages,
                              row_pt_bytes, err, err_cap) != 0) return -1;
        sc->pt_dirty[s] = 0u;
      } else {
        dirty_slots[n_dirty] = s;
        dirty_stg_off[n_dirty] = stg_pos;
        stg_pos = llb_vk_align_up(stg_pos + row_pt_bytes, 16ull);
        n_dirty++;
      }
    }
  }
  if (stg_pos > rt->stage_cap) {
    snprintf(err, err_cap, "metadata staging bytes (%llu) > stage_cap (%llu)",
             (unsigned long long)stg_pos, (unsigned long long)rt->stage_cap);
    return -1;
  }

  uint8_t* sp_ptr = (uint8_t*)rt->stage_ptr;
  memcpy(sp_ptr + off_tok,  in->toks,          (size_t)tok_bytes);
  memcpy(sp_ptr + off_meta, sc->host_tok_meta, (size_t)meta_bytes);
  if (n_ge1 > 0) {
    memcpy(sp_ptr + off_sel, sc->host_sel_rows, (size_t)((uint64_t)n_ge1 * sizeof(int32_t)));
  }
  for (int di = 0; di < n_dirty; di++) {
    int s = dirty_slots[di];
    memcpy(sp_ptr + dirty_stg_off[di],
           sc->host_page_table + (size_t)s * (size_t)sc->max_pages,
           (size_t)row_pt_bytes);
  }

  rt->active_stages = NULL;
  if (llb_vk_cmd_begin(rt, err, err_cap) != 0) return -1;
  {
    VkBufferCopy c_tok  = { off_tok,  0ull, tok_bytes };
    VkBufferCopy c_meta = { off_meta, 0ull, meta_bytes };
    rt->vk.CmdCopyBuffer(rt->cmd, rt->stage_buf, rt->d_tok.buf,      1u, &c_tok);
    rt->vk.CmdCopyBuffer(rt->cmd, rt->stage_buf, sc->d_tok_meta.buf, 1u, &c_meta);
    if (n_ge1 > 0) {
      VkBufferCopy c_sel = { off_sel, 0ull, (uint64_t)n_ge1 * sizeof(int32_t) };
      rt->vk.CmdCopyBuffer(rt->cmd, rt->stage_buf, sc->d_sel_idx.buf, 1u, &c_sel);
    }
    for (int di = 0; di < n_dirty; di++) {
      int s = dirty_slots[di];
      VkBufferCopy c_pt = { dirty_stg_off[di], (uint64_t)s * row_pt_bytes, row_pt_bytes };
      rt->vk.CmdCopyBuffer(rt->cmd, rt->stage_buf, sc->d_page_table.buf, 1u, &c_pt);
      sc->pt_dirty[s] = 0u;
    }
    llb_vk_barrier(rt);
  }

  int use_r5_sg = (rt->r5.inited && rt->gplan.vk_decode_mode >= 1 && rt->r5.has_subgroup_arith) ? 1 : 0;
  int use_r5_tiled = (rt->r5.inited && rt->gplan.vk_prefill_mode >= 1 && M >= 8u) ? 1 : 0;
  int coalesce = (rt->r5.inited && rt->gplan.vk_desc_mode >= 1) ? 1 : 0;

  // 1. Embedding Lookup (+ optional weightless embed_norm)
  {
    LlbVkBuf* dst = sp->embed_norm ? &rt->d_emb_tmp : &rt->d_res;
    VkDescriptorBufferInfo b[3] = {
      llb_vk_tinfo(&rt->tok_embd, &rt->d_dummy), llb_vk_binfo(&rt->d_tok), llb_vk_binfo(dst)
    };
    LlbVkPC pc; memset(&pc, 0, sizeof pc);
    pc.u0 = M; pc.u1 = D; pc.u2 = V; pc.u3 = rt->tok_embd.ty;
    pc.f0 = sp->embed_scale_sqrtd ? sqrtf((float)D) : 1.0f;
    if (llb_vk_r5_dispatch(rt, 0, LLB_VKP_EMBED,
                           rt->r5.desc_baked ? rt->r5.ds_embed : VK_NULL_HANDLE,
                           b, 3u, &pc, (D + wg - 1u) / wg, M, 1u, 1, err, err_cap) != 0) return -1;
    if (sp->embed_norm) {
      VkDescriptorBufferInfo b2[3] = {
        llb_vk_binfo(&rt->d_emb_tmp), llb_vk_binfo(&rt->d_dummy), llb_vk_binfo(&rt->d_res)
      };
      LlbVkPC pc2; memset(&pc2, 0, sizeof pc2);
      pc2.u0 = M; pc2.u1 = D; pc2.u2 = 0u; pc2.f0 = hp->rms_eps;
      int r5n = (use_r5_sg && rt->r5.pipes[LLB_VKR5_RMSNORM_SG]) ? 1 : 0;
      if (llb_vk_r5_dispatch(rt, r5n, r5n ? LLB_VKR5_RMSNORM_SG : LLB_VKP_RMSNORM,
                             rt->r5.desc_baked ? rt->r5.ds_embed_norm : VK_NULL_HANDLE,
                             b2, 3u, &pc2, M, 1u, 1u, 1, err, err_cap) != 0) return -1;
    }
  }

  // 2. Layer 0 Pre-Attention Norm
  if (hp->n_layer > 0) {
    VkDescriptorBufferInfo b[3] = {
      llb_vk_binfo(&rt->d_res), llb_vk_tinfo(&rt->layers[0].attn_norm, &rt->d_dummy), llb_vk_binfo(&rt->d_x)
    };
    LlbVkPC pc; memset(&pc, 0, sizeof pc);
    pc.u0 = M; pc.u1 = D; pc.u2 = 1u; pc.f0 = hp->rms_eps;
    int r5n = (use_r5_sg && rt->r5.pipes[LLB_VKR5_RMSNORM_SG]) ? 1 : 0;
    if (llb_vk_r5_dispatch(rt, r5n, r5n ? LLB_VKR5_RMSNORM_SG : LLB_VKP_RMSNORM,
                           rt->r5.desc_baked ? rt->r5.ds_l0_attn_norm : VK_NULL_HANDLE,
                           b, 3u, &pc, M, 1u, 1u, 1, err, err_cap) != 0) return -1;
  }

  // 3. Transformer Layers (Reusing R4/R5 matmul/norm/FFN/MoE + R6 Paged KV Kernels!)
  for (int il = 0; il < hp->n_layer; il++) {
    const LlbVkLayer* L = &rt->layers[il];
    const LlbVkR5LayerDesc* LD = rt->r5.desc_baked ? &rt->r5.layer_descs[il] : NULL;
    const LlbVkServeLayerDesc* SD = &sc->layer_descs[il];

    // 3a. QKV (+ optional gate + QKV bias)
    {
      int pure_q4k_qkv = (L->wq.ty == LLB_TY_Q4_K && L->wk.ty == LLB_TY_Q4_K && L->wv.ty == LLB_TY_Q4_K &&
                          rt->r5.pipes[LLB_VKR5_QKV_PROJ_Q4K_SG] != VK_NULL_HANDLE);
      int can_fuse_qkv = (use_r5_sg && !use_r5_tiled &&
                          (pure_q4k_qkv || rt->r5.pipes[LLB_VKR5_QKV_PROJ_SG] != VK_NULL_HANDLE) &&
                          llb_vk_r5_is_quant_ty(L->wq.ty) &&
                          llb_vk_r5_is_quant_ty(L->wk.ty) &&
                          llb_vk_r5_is_quant_ty(L->wv.ty));
      if (can_fuse_qkv) {
        VkDescriptorBufferInfo b[10] = {
          llb_vk_tinfo(&L->wq, &rt->d_dummy), llb_vk_tinfo(&L->wk, &rt->d_dummy), llb_vk_tinfo(&L->wv, &rt->d_dummy),
          llb_vk_binfo(&rt->d_x), llb_vk_binfo(&rt->d_q), llb_vk_binfo(&rt->d_k), llb_vk_binfo(&rt->d_v),
          llb_vk_tinfo(&L->bq, &rt->d_dummy), llb_vk_tinfo(&L->bk, &rt->d_dummy), llb_vk_tinfo(&L->bv, &rt->d_dummy)
        };
        uint32_t bmask = 0u;
        if (sp->qkv_bias) {
          if (L->bq.buf) bmask |= 1u;
          if (L->bk.buf) bmask |= 2u;
          if (L->bv.buf) bmask |= 4u;
        }
        LlbVkPC pc; memset(&pc, 0, sizeof pc);
        pc.u0 = M; pc.u1 = NQ; pc.u2 = NKV; pc.u3 = D;
        pc.u4 = L->wq.ty; pc.u5 = L->wk.ty; pc.u6 = L->wv.ty; pc.u7 = bmask;
        uint32_t gx = ((NQ + 3u) >> 2u) + 2u * ((NKV + 3u) >> 2u);
        int qkv_bar = (coalesce && sp->attn_out_gate) ? 0 : 1;
        int qkv_pipe = pure_q4k_qkv ? LLB_VKR5_QKV_PROJ_Q4K_SG : LLB_VKR5_QKV_PROJ_SG;
        if (llb_vk_r5_dispatch(rt, 1, qkv_pipe, LD ? LD->ds_qkv_fused : VK_NULL_HANDLE,
                               b, 10u, &pc, gx, M, 1u, qkv_bar, err, err_cap) != 0) return -1;
        if (sp->attn_out_gate) {
          if (llb_vk_serve_linear(rt, &L->wgate, &rt->d_x, &rt->d_gate, LD ? LD->ds_wgate : VK_NULL_HANDLE,
                                  M, NQ, D, 0u, 1, err, err_cap) != 0) return -1;
        }
      } else {
        int has_any_bias = (sp->qkv_bias && (L->bq.buf || L->bk.buf || L->bv.buf));
        int bar_mid = coalesce ? 0 : 1;
        int bar_wv = (coalesce && sp->attn_out_gate && !has_any_bias) ? 0 : 1;
        if (llb_vk_serve_linear(rt, &L->wq, &rt->d_x, &rt->d_q, LD ? LD->ds_wq : VK_NULL_HANDLE,
                                M, NQ, D, 0u, bar_mid, err, err_cap) != 0) return -1;
        if (llb_vk_serve_linear(rt, &L->wk, &rt->d_x, &rt->d_k, LD ? LD->ds_wk : VK_NULL_HANDLE,
                                M, NKV, D, 0u, bar_mid, err, err_cap) != 0) return -1;
        if (llb_vk_serve_linear(rt, &L->wv, &rt->d_x, &rt->d_v, LD ? LD->ds_wv : VK_NULL_HANDLE,
                                M, NKV, D, 0u, bar_wv, err, err_cap) != 0) return -1;
        if (sp->attn_out_gate) {
          int bar_wg = (coalesce && has_any_bias) ? 0 : 1;
          if (llb_vk_serve_linear(rt, &L->wgate, &rt->d_x, &rt->d_gate, LD ? LD->ds_wgate : VK_NULL_HANDLE,
                                  M, NQ, D, 0u, bar_wg, err, err_cap) != 0) return -1;
        }
        if (has_any_bias) {
          const LlbVkTensor* bs[3] = { &L->bq, &L->bk, &L->bv };
          const LlbVkBuf*    ds[3] = { &rt->d_q, &rt->d_k, &rt->d_v };
          VkDescriptorSet    cds[3] = {
            LD ? LD->ds_bq : VK_NULL_HANDLE,
            LD ? LD->ds_bk : VK_NULL_HANDLE,
            LD ? LD->ds_bv : VK_NULL_HANDLE
          };
          uint32_t ns[3] = { NQ, NKV, NKV };
          int last_bi = -1;
          for (int bi = 0; bi < 3; bi++) if (bs[bi]->buf) last_bi = bi;
          for (int bi = 0; bi < 3; bi++) {
            if (!bs[bi]->buf) continue;
            VkDescriptorBufferInfo b[5] = {
              llb_vk_binfo(&rt->d_dummy), llb_vk_tinfo(bs[bi], &rt->d_dummy),
              llb_vk_binfo(ds[bi]), llb_vk_binfo(&rt->d_dummy), llb_vk_binfo(&rt->d_dummy)
            };
            LlbVkPC pc; memset(&pc, 0, sizeof pc);
            pc.u0 = M; pc.u1 = ns[bi]; pc.u2 = 2u;
            int bar_b = (coalesce && bi != last_bi) ? 0 : 1;
            int r5r = (use_r5_sg && rt->r5.pipes[LLB_VKR5_RES_NORM_SG]) ? 1 : 0;
            uint32_t bgx = r5r ? (((ns[bi] >> 2u) + 255u) / 256u) : ((ns[bi] + wg - 1u) / wg);
            if (llb_vk_r5_dispatch(rt, r5r, r5r ? LLB_VKR5_RES_NORM_SG : LLB_VKP_RES_NORM,
                                   cds[bi], b, 5u, &pc, bgx, M, 1u, bar_b, err, err_cap) != 0) return -1;
          }
        }
      }
    }

    // 3b. Paged QK-Norm + Per-Token RoPE + Unified Paged-16 KV Write (FP16 or Q8_36, baked 9-buf DS!)
    {
      LlbVkPC pc; memset(&pc, 0, sizeof pc);
      pc.u0  = M;
      pc.u1  = H;
      pc.u2  = NKV_H;
      pc.u3  = HD;
      pc.u4  = (uint32_t)sc->max_pages;
      pc.u5  = (uint32_t)sc->geom.n_phys_blocks;
      pc.u6  = (uint32_t)sc->geom.kv_fmt;
      pc.u7  = (uint32_t)L->use_rope;
      pc.u8  = (uint32_t)sp->rope_style;
      pc.u9  = (uint32_t)sp->qk_norm;
      pc.u10 = (uint32_t)sc->geom.max_slots;
      pc.f0  = (L->is_swa && hp->rope_theta_swa > 0.0f) ? hp->rope_theta_swa : hp->rope_theta;
      pc.f1  = hp->rms_eps;
      if (llb_vk_serve_dispatch_baked(rt,
              sc->pipes[LLB_VKSRV_QK_NORM_ROPE_KV_PAGED],
              sc->layouts[LLB_VKSRV_QK_NORM_ROPE_KV_PAGED],
              SD->ds_qk_rope_paged, &pc, H + NKV_H, M, 1u, 1, err, err_cap) != 0) return -1;
    }

    // 3c. Ragged Multi-Slot Paged Attention (Subgroup on discrete vulkan, portable SPIR-V 1.3 on mobile_vk!)
    {
      LlbVkPC pc; memset(&pc, 0, sizeof pc);
      pc.u0  = M;
      pc.u1  = H;
      pc.u2  = NKV_H;
      pc.u3  = HD;
      pc.u4  = (uint32_t)hp->sliding_window;
      pc.u5  = (uint32_t)L->is_swa;
      pc.u6  = (uint32_t)sp->attn_out_gate;
      pc.u7  = (uint32_t)sc->geom.kv_fmt;
      pc.u8  = (uint32_t)sc->max_pages;
      pc.u9  = (uint32_t)sc->geom.n_phys_blocks;
      pc.u10 = (uint32_t)sc->geom.max_slots;

      int use_attn_sg = (sc->has_subgroup_arith && sc->pipes[LLB_VKSRV_ATTN_PAGED_BATCH_SG] != VK_NULL_HANDLE);
      int apid = use_attn_sg ? LLB_VKSRV_ATTN_PAGED_BATCH_SG : LLB_VKSRV_ATTN_PAGED_BATCH;
      uint32_t agy = use_attn_sg ? ((M + 3u) >> 2u) : M;
      if (llb_vk_serve_dispatch_baked(rt, sc->pipes[apid], sc->layouts[apid],
                                      SD->ds_attn_paged, &pc, H, agy, 1u, 1, err, err_cap) != 0) return -1;
    }

    // 3d. O Projection
    if (llb_vk_serve_linear(rt, &L->wo, &rt->d_attn_out, &rt->d_sub_out,
                            LD ? LD->ds_wo : VK_NULL_HANDLE,
                            M, D, NQ, 0u, 1, err, err_cap) != 0) return -1;

    // 3e. Residual Add (+ optional post_attn_norm) + Pre-FFN Norm
    {
      VkDescriptorBufferInfo b[5] = {
        llb_vk_binfo(&rt->d_sub_out), llb_vk_tinfo(&L->attn_post_norm, &rt->d_dummy),
        llb_vk_binfo(&rt->d_res), llb_vk_tinfo(&L->ffn_norm, &rt->d_dummy), llb_vk_binfo(&rt->d_x)
      };
      LlbVkPC pc; memset(&pc, 0, sizeof pc);
      pc.u0 = M; pc.u1 = D; pc.u2 = sp->sandwich_norm ? 1u : 0u;
      pc.f0 = hp->rms_eps; pc.f1 = hp->post_norm_eps;
      int r5r = (use_r5_sg && rt->r5.pipes[LLB_VKR5_RES_NORM_SG]) ? 1 : 0;
      if (llb_vk_r5_dispatch(rt, r5r, r5r ? LLB_VKR5_RES_NORM_SG : LLB_VKP_RES_NORM,
                             LD ? LD->ds_res_post_attn : VK_NULL_HANDLE,
                             b, 5u, &pc, M, 1u, 1u, 1, err, err_cap) != 0) return -1;
    }

    // 3f. Dense FFN or MoE FFN
    if (L->is_moe) {
      uint32_t E = (uint32_t)rt->n_experts, KU = (uint32_t)rt->n_experts_used, EF = (uint32_t)rt->expert_ffn_dim;
      if (llb_vk_serve_linear(rt, &L->ffn_gate_inp, &rt->d_x, &rt->d_router,
                              LD ? LD->ds_moe_router : VK_NULL_HANDLE,
                              M, E, D, 0u, 1, err, err_cap) != 0) return -1;
      {
        VkDescriptorBufferInfo b[3] = {
          llb_vk_binfo(&rt->d_router), llb_vk_binfo(&rt->d_moe_ids), llb_vk_binfo(&rt->d_moe_wts)
        };
        LlbVkPC pc; memset(&pc, 0, sizeof pc);
        pc.u0 = M; pc.u1 = E; pc.u2 = KU;
        pc.u3 = (uint32_t)rt->moe_gating_func; pc.u4 = (uint32_t)sp->moe_norm_topk_prob;
        pc.f0 = rt->expert_weights_scale;
        if (llb_vk_r5_dispatch(rt, 0, LLB_VKP_MOE_ROUTER_TOPK,
                               rt->r5.desc_baked ? rt->r5.ds_moe_router_topk : VK_NULL_HANDLE,
                               b, 3u, &pc, M, 1u, 1u, 1, err, err_cap) != 0) return -1;
      }
      {
        VkDescriptorBufferInfo b[5] = {
          llb_vk_tinfo(&L->ffn_gate_exps, &rt->d_dummy), llb_vk_tinfo(&L->ffn_up_exps, &rt->d_dummy),
          llb_vk_binfo(&rt->d_x), llb_vk_binfo(&rt->d_moe_ids), llb_vk_binfo(&rt->d_moe_h)
        };
        LlbVkPC pc; memset(&pc, 0, sizeof pc);
        pc.u0 = M; pc.u1 = KU; pc.u2 = EF; pc.u3 = D;
        pc.u4 = (uint32_t)(L->ffn_gate_exps.exp_stride);
        pc.u5 = (uint32_t)(L->ffn_up_exps.exp_stride);
        pc.u6 = L->ffn_gate_exps.ty; pc.u7 = L->ffn_up_exps.ty; pc.u8 = (uint32_t)sp->ffn_act;
        int r5m = (use_r5_sg && rt->r5.pipes[LLB_VKR5_MOE_GU_ACT_SG] &&
                   llb_vk_r5_is_quant_ty(L->ffn_gate_exps.ty) &&
                   llb_vk_r5_is_quant_ty(L->ffn_up_exps.ty)) ? 1 : 0;
        uint32_t gx = r5m ? ((EF + 3u) >> 2u) : ((EF + rpw - 1u) / rpw);
        if (llb_vk_r5_dispatch(rt, r5m, r5m ? LLB_VKR5_MOE_GU_ACT_SG : LLB_VKP_MOE_GU_ACT,
                               LD ? LD->ds_moe_gu : VK_NULL_HANDLE,
                               b, 5u, &pc, gx, M * KU, 1u, 1, err, err_cap) != 0) return -1;
      }
      {
        VkDescriptorBufferInfo b[5] = {
          llb_vk_tinfo(&L->ffn_down_exps, &rt->d_dummy), llb_vk_binfo(&rt->d_moe_h),
          llb_vk_binfo(&rt->d_moe_ids), llb_vk_binfo(&rt->d_moe_wts), llb_vk_binfo(&rt->d_sub_out)
        };
        LlbVkPC pc; memset(&pc, 0, sizeof pc);
        pc.u0 = M; pc.u1 = KU; pc.u2 = D; pc.u3 = EF;
        pc.u4 = (uint32_t)(L->ffn_down_exps.exp_stride);
        pc.u5 = L->ffn_down_exps.ty;
        int r5d = (use_r5_sg && rt->r5.pipes[LLB_VKR5_MOE_DOWN_ACCUM_SG] &&
                   llb_vk_r5_is_quant_ty(L->ffn_down_exps.ty)) ? 1 : 0;
        uint32_t gx = r5d ? ((D + 3u) >> 2u) : ((D + rpw - 1u) / rpw);
        if (llb_vk_r5_dispatch(rt, r5d, r5d ? LLB_VKR5_MOE_DOWN_ACCUM_SG : LLB_VKP_MOE_DOWN_ACCUM,
                               LD ? LD->ds_moe_down : VK_NULL_HANDLE,
                               b, 5u, &pc, gx, M, 1u, 1, err, err_cap) != 0) return -1;
      }
      if (L->has_shexp) {
        uint32_t SF = (uint32_t)rt->shared_expert_ffn_dim;
        int pure_q4k_sh = (L->shexp_gate.ty == LLB_TY_Q4_K && L->shexp_up.ty == LLB_TY_Q4_K &&
                           rt->r5.pipes[LLB_VKR5_FFN_GU_ACT_Q4K_SG] != VK_NULL_HANDLE);
        int fuse_sh = (use_r5_sg && !use_r5_tiled &&
                       (pure_q4k_sh || rt->r5.pipes[LLB_VKR5_FFN_GU_ACT_SG] != VK_NULL_HANDLE) &&
                       llb_vk_r5_is_quant_ty(L->shexp_gate.ty) &&
                       llb_vk_r5_is_quant_ty(L->shexp_up.ty));
        if (fuse_sh) {
          VkDescriptorBufferInfo b[4] = {
            llb_vk_tinfo(&L->shexp_gate, &rt->d_dummy), llb_vk_tinfo(&L->shexp_up, &rt->d_dummy),
            llb_vk_binfo(&rt->d_x), llb_vk_binfo(&rt->d_shexp_h)
          };
          LlbVkPC pc; memset(&pc, 0, sizeof pc);
          pc.u0 = M; pc.u1 = SF; pc.u2 = D;
          pc.u3 = L->shexp_gate.ty; pc.u4 = L->shexp_up.ty; pc.u5 = (uint32_t)sp->ffn_act;
          int sh_pipe = pure_q4k_sh ? LLB_VKR5_FFN_GU_ACT_Q4K_SG : LLB_VKR5_FFN_GU_ACT_SG;
          if (llb_vk_r5_dispatch(rt, 1, sh_pipe, LD ? LD->ds_shexp_gu_fused : VK_NULL_HANDLE,
                                 b, 4u, &pc, (SF + 3u) >> 2u, M, 1u, 1, err, err_cap) != 0) return -1;
        } else {
          if (llb_vk_serve_linear(rt, &L->shexp_gate, &rt->d_x, &rt->d_shexp_g,
                                  LD ? LD->ds_shexp_gate : VK_NULL_HANDLE,
                                  M, SF, D, 0u, coalesce ? 0 : 1, err, err_cap) != 0) return -1;
          if (llb_vk_serve_linear(rt, &L->shexp_up, &rt->d_x, &rt->d_shexp_u,
                                  LD ? LD->ds_shexp_up : VK_NULL_HANDLE,
                                  M, SF, D, 0u, 1, err, err_cap) != 0) return -1;
          VkDescriptorBufferInfo b[3] = {
            llb_vk_binfo(&rt->d_shexp_g), llb_vk_binfo(&rt->d_shexp_u), llb_vk_binfo(&rt->d_shexp_h)
          };
          LlbVkPC pc; memset(&pc, 0, sizeof pc);
          pc.u0 = M * SF; pc.u1 = (uint32_t)sp->ffn_act;
          if (llb_vk_r5_dispatch(rt, 0, LLB_VKP_FFN_ACT,
                                 rt->r5.desc_baked ? rt->r5.ds_shexp_act : VK_NULL_HANDLE,
                                 b, 3u, &pc, (pc.u0 + wg - 1u) / wg, 1u, 1u, 1, err, err_cap) != 0) return -1;
        }
        if (llb_vk_serve_linear(rt, &L->shexp_down, &rt->d_shexp_h, &rt->d_shexp_out,
                                LD ? LD->ds_shexp_down : VK_NULL_HANDLE,
                                M, D, SF, 0u, 1, err, err_cap) != 0) return -1;
        {
          VkDescriptorBufferInfo b[5] = {
            llb_vk_binfo(&rt->d_shexp_out), llb_vk_tinfo(&L->shexp_gate_inp, &rt->d_dummy),
            llb_vk_binfo(&rt->d_sub_out), llb_vk_binfo(&rt->d_x), llb_vk_binfo(&rt->d_dummy)
          };
          LlbVkPC pc; memset(&pc, 0, sizeof pc);
          pc.u0 = M; pc.u1 = D; pc.u2 = 3u;
          pc.u3 = (L->shexp_gate_inp.buf != VK_NULL_HANDLE) ? 1u : 0u;
          int r5r = (use_r5_sg && rt->r5.pipes[LLB_VKR5_RES_NORM_SG]) ? 1 : 0;
          if (llb_vk_r5_dispatch(rt, r5r, r5r ? LLB_VKR5_RES_NORM_SG : LLB_VKP_RES_NORM,
                                 LD ? LD->ds_shexp_add : VK_NULL_HANDLE,
                                 b, 5u, &pc, M, 1u, 1u, 1, err, err_cap) != 0) return -1;
        }
      }
    } else {
      int pure_q4k_gu = (L->ffn_gate.ty == LLB_TY_Q4_K && L->ffn_up.ty == LLB_TY_Q4_K &&
                         rt->r5.pipes[LLB_VKR5_FFN_GU_ACT_Q4K_SG] != VK_NULL_HANDLE);
      int fuse_gu = (use_r5_sg && !use_r5_tiled &&
                     (pure_q4k_gu || rt->r5.pipes[LLB_VKR5_FFN_GU_ACT_SG] != VK_NULL_HANDLE) &&
                     llb_vk_r5_is_quant_ty(L->ffn_gate.ty) &&
                     llb_vk_r5_is_quant_ty(L->ffn_up.ty));
      if (fuse_gu) {
        VkDescriptorBufferInfo b[4] = {
          llb_vk_tinfo(&L->ffn_gate, &rt->d_dummy), llb_vk_tinfo(&L->ffn_up, &rt->d_dummy),
          llb_vk_binfo(&rt->d_x), llb_vk_binfo(&rt->d_ffn_h)
        };
        LlbVkPC pc; memset(&pc, 0, sizeof pc);
        pc.u0 = M; pc.u1 = FF; pc.u2 = D;
        pc.u3 = L->ffn_gate.ty; pc.u4 = L->ffn_up.ty; pc.u5 = (uint32_t)sp->ffn_act;
        int gu_pipe = pure_q4k_gu ? LLB_VKR5_FFN_GU_ACT_Q4K_SG : LLB_VKR5_FFN_GU_ACT_SG;
        if (llb_vk_r5_dispatch(rt, 1, gu_pipe, LD ? LD->ds_ffn_gu_fused : VK_NULL_HANDLE,
                               b, 4u, &pc, (FF + 3u) >> 2u, M, 1u, 1, err, err_cap) != 0) return -1;
      } else {
        if (llb_vk_serve_linear(rt, &L->ffn_gate, &rt->d_x, &rt->d_ffn_g,
                                LD ? LD->ds_ffn_gate : VK_NULL_HANDLE,
                                M, FF, D, 0u, coalesce ? 0 : 1, err, err_cap) != 0) return -1;
        if (llb_vk_serve_linear(rt, &L->ffn_up, &rt->d_x, &rt->d_ffn_u,
                                LD ? LD->ds_ffn_up : VK_NULL_HANDLE,
                                M, FF, D, 0u, 1, err, err_cap) != 0) return -1;
        VkDescriptorBufferInfo b[3] = {
          llb_vk_binfo(&rt->d_ffn_g), llb_vk_binfo(&rt->d_ffn_u), llb_vk_binfo(&rt->d_ffn_h)
        };
        LlbVkPC pc; memset(&pc, 0, sizeof pc);
        pc.u0 = M * FF; pc.u1 = (uint32_t)sp->ffn_act;
        if (llb_vk_r5_dispatch(rt, 0, LLB_VKP_FFN_ACT,
                               rt->r5.desc_baked ? rt->r5.ds_ffn_act : VK_NULL_HANDLE,
                               b, 3u, &pc, (pc.u0 + wg - 1u) / wg, 1u, 1u, 1, err, err_cap) != 0) return -1;
      }
      if (llb_vk_serve_linear(rt, &L->ffn_down, &rt->d_ffn_h, &rt->d_sub_out,
                              LD ? LD->ds_ffn_down : VK_NULL_HANDLE,
                              M, D, FF, 0u, 1, err, err_cap) != 0) return -1;
    }

    // 3g. Residual Add (+ optional post_ffw_norm) + Next Layer Pre-Attn Norm (or output_norm)
    {
      const LlbVkTensor* next_w = (il + 1 < hp->n_layer) ? &rt->layers[il + 1].attn_norm : &rt->output_norm;
      VkDescriptorBufferInfo b[5] = {
        llb_vk_binfo(&rt->d_sub_out), llb_vk_tinfo(&L->ffn_post_norm, &rt->d_dummy),
        llb_vk_binfo(&rt->d_res), llb_vk_tinfo(next_w, &rt->d_dummy), llb_vk_binfo(&rt->d_x)
      };
      LlbVkPC pc; memset(&pc, 0, sizeof pc);
      pc.u0 = M; pc.u1 = D; pc.u2 = sp->sandwich_norm ? 1u : 0u;
      pc.f0 = hp->rms_eps; pc.f1 = hp->post_norm_eps;
      int r5r = (use_r5_sg && rt->r5.pipes[LLB_VKR5_RES_NORM_SG]) ? 1 : 0;
      if (llb_vk_r5_dispatch(rt, r5r, r5r ? LLB_VKR5_RES_NORM_SG : LLB_VKP_RES_NORM,
                             LD ? LD->ds_res_post_ffn : VK_NULL_HANDLE,
                             b, 5u, &pc, M, 1u, 1u, 1, err, err_cap) != 0) return -1;
    }
  }

  // Advance logical cursors for each active slot slice
  for (int i = 0; i < in->n_items; i++) {
    sc->slot_pos[in->slot_ids[i]] = in->pos0[i] + in->m_per_slot[i];
  }

  // 4. Selective Striped LM-Head (A7: 0 LM-head dispatches when n_ge1 == 0!)
  if (n_ge1 == 0) {
    return llb_vk_flush(rt, err, err_cap);
  }

  float lscale = sp->has_logit_scale ? hp->logit_scale : 1.0f;
  float scap = sp->has_softcap ? hp->final_logit_softcapping : 0.0f;
  int use_am_sg = (sc->has_subgroup_arith && sc->pipes[LLB_VKSRV_ARGMAX_BATCH_SG] != VK_NULL_HANDLE);
  int am_pid = use_am_sg ? LLB_VKSRV_ARGMAX_BATCH_SG : LLB_VKSRV_ARGMAX_BATCH;
  int eq2_cursor = 0;

  for (int s0 = 0; s0 < n_ge1; s0 += sc->lm_stripe) {
    int stripe_n = n_ge1 - s0;
    if (stripe_n > sc->lm_stripe) stripe_n = sc->lm_stripe;
    if (!rt->cmd_open && llb_vk_cmd_begin(rt, err, err_cap) != 0) return -1;

    // 4a. Gather selected rows into dedicated d_lm_in (zero in-place race per A7!)
    {
      LlbVkPC pc; memset(&pc, 0, sizeof pc);
      pc.u0 = (uint32_t)stripe_n;
      pc.u1 = D;
      pc.u2 = M;
      pc.u3 = (uint32_t)s0;
      if (llb_vk_serve_dispatch_baked(rt,
              sc->pipes[LLB_VKSRV_GATHER_ROWS_F32],
              sc->layouts[LLB_VKSRV_GATHER_ROWS_F32],
              sc->ds_gather_rows, &pc,
              (D + 127u) / 128u, (uint32_t)stripe_n, 1u, 1, err, err_cap) != 0) return -1;
    }

    // 4b. Batched LM-Head GEMM (d_lm_in -> d_logits_batch, reusing R4/R5 pipelines + baked DS!)
    if (llb_vk_serve_linear(rt, &rt->output, &sc->d_lm_in, &sc->d_logits_batch,
                            sc->ds_lm_head_srv,
                            (uint32_t)stripe_n, V, D, 0u, 1, err, err_cap) != 0) return -1;

    // 4c. Batched Scale + Softcap + Deterministic Argmax over stripe_n rows (baked DS!)
    {
      LlbVkPC pc; memset(&pc, 0, sizeof pc);
      pc.u0 = V;
      pc.u1 = (uint32_t)stripe_n;
      pc.f0 = lscale;
      pc.f1 = scap;
      if (llb_vk_serve_dispatch_baked(rt, sc->pipes[am_pid], sc->layouts[am_pid],
                                      sc->ds_argmax_srv, &pc,
                                      1u, (uint32_t)stripe_n, 1u, 0, err, err_cap) != 0) return -1;
    }

    // Coalesce argmax (+ optional logits when small) download right into the same command buffer!
    uint64_t am_bytes = (uint64_t)stripe_n * sizeof(int32_t);
    int stripe_eq2 = 0;
    for (int r = 0; r < stripe_n; r++) {
      if (sc->host_sel_want[s0 + r] == 2u) stripe_eq2++;
    }
    uint64_t lg_bytes = (uint64_t)stripe_eq2 * (uint64_t)V * sizeof(float);
    uint64_t dl_base = (s0 == 0) ? llb_vk_align_up(stg_pos, 16ull) : 0ull;
    uint64_t dl_lg_off = llb_vk_align_up(dl_base + am_bytes, 16ull);
    int coalesced_dl = (dl_lg_off + lg_bytes <= rt->stage_cap);

    if (coalesced_dl) {
      llb_vk_barrier(rt);
      VkBufferCopy cp_am = { 0ull, dl_base, am_bytes };
      rt->vk.CmdCopyBuffer(rt->cmd, sc->d_argmax_tok.buf, rt->stage_buf, 1u, &cp_am);
      uint64_t dst_off = dl_lg_off;
      uint64_t row_lg_bytes = (uint64_t)V * sizeof(float);
      for (int r = 0; r < stripe_n; r++) {
        if (sc->host_sel_want[s0 + r] == 2u) {
          VkBufferCopy cp_lg = { (uint64_t)r * row_lg_bytes, dst_off, row_lg_bytes };
          rt->vk.CmdCopyBuffer(rt->cmd, sc->d_logits_batch.buf, rt->stage_buf, 1u, &cp_lg);
          dst_off += row_lg_bytes;
        }
      }
      if (llb_vk_flush(rt, err, err_cap) != 0) return -1;
      memcpy(out->out_argmax + s0, (const uint8_t*)rt->stage_ptr + dl_base, (size_t)am_bytes);
      if (stripe_eq2 > 0) {
        memcpy(out->out_logits + (size_t)eq2_cursor * (size_t)V,
               (const uint8_t*)rt->stage_ptr + dl_lg_off,
               (size_t)lg_bytes);
        eq2_cursor += stripe_eq2;
      }
    } else {
      if (llb_vk_flush(rt, err, err_cap) != 0) return -1;
      if (llb_vk_download_raw(rt, out->out_argmax + s0, sc->d_argmax_tok.buf, 0ull, am_bytes, err, err_cap) != 0)
        return -1;
      uint64_t row_lg_bytes = (uint64_t)V * sizeof(float);
      for (int r = 0; r < stripe_n; r++) {
        if (sc->host_sel_want[s0 + r] == 2u) {
          if (llb_vk_download_raw(rt, out->out_logits + (size_t)eq2_cursor * (size_t)V,
                                  sc->d_logits_batch.buf, (uint64_t)r * row_lg_bytes,
                                  row_lg_bytes, err, err_cap) != 0) return -1;
          eq2_cursor++;
        }
      }
    }
  }
  return 0;
}

static int llb_vk_serve_decode_b1_graph(void* vctx, int slot, int32_t pos, int32_t tok,
                                        uint8_t want_logits, LlbServeOut* out,
                                        char* err, size_t err_cap) {
  int32_t s_id = (int32_t)slot;
  int32_t p0 = pos;
  int32_t m1 = 1;
  int32_t t1 = tok;
  uint8_t wl = want_logits;
  LlbServeBatchIn in = { 1, &s_id, &p0, &m1, 1, &t1, &wl };
  return llb_vk_serve_forward_batch(vctx, &in, out, err, err_cap);
}

// Batched `ram_warm_save`/`ram_warm_restore`: packs vkCmdCopyBuffers per `stage_cap` chunk (A9!)
static int llb_vk_serve_ram_warm_xfer(LlbVkServeCtx* sc, const int32_t* phys_blocks, int n_blocks,
                                      void* pinned_buf, size_t buf_bytes, int is_save,
                                      char* err, size_t err_cap) {
  const char* tag = is_save ? "save" : "restore";
  if (!sc || !sc->rt) { snprintf(err, err_cap, "null vk serve ctx"); return -1; }
  if (n_blocks < 0) { snprintf(err, err_cap, "negative n_blocks=%d", n_blocks); return -1; }
  if (n_blocks == 0) return 0;
  if (!phys_blocks || !pinned_buf) { snprintf(err, err_cap, "null warm %s pointers", tag); return -1; }
  size_t bpb = sc->geom.bytes_per_block_all_layers;
  if (bpb == 0u || (size_t)n_blocks > SIZE_MAX / bpb) { snprintf(err, err_cap, "warm %s size overflow", tag); return -1; }
  size_t need = (size_t)n_blocks * bpb;
  if (buf_bytes < need) { snprintf(err, err_cap, "warm %s bytes=%zu < required=%zu", tag, buf_bytes, need); return -1; }
  for (int bi = 0; bi < n_blocks; bi++) {
    if (phys_blocks[bi] < 0 || phys_blocks[bi] >= sc->geom.n_phys_blocks) {
      snprintf(err, err_cap, "warm %s phys_blocks[%d]=%d OOB", tag, bi, phys_blocks[bi]); return -1;
    }
  }
  LlbVkRuntime* rt = sc->rt;
  if (rt->cmd_open && llb_vk_flush(rt, err, err_cap) != 0) return -1;
  uint64_t lb = (uint64_t)sc->layer_blk_bytes, stage_used = 0ull;
  int nL = sc->geom.n_layers;
  uint8_t* hp = (uint8_t*)pinned_buf; uint8_t* stg = (uint8_t*)rt->stage_ptr;
  size_t host_off = 0u;
  if (lb > rt->stage_cap) {
    for (int bi = 0; bi < n_blocks; bi++) {
      uint64_t bo = (uint64_t)phys_blocks[bi] * lb;
      for (int il = 0; il < nL; il++) {
        if ((is_save ? llb_vk_download_raw(rt, hp + host_off, sc->paged_k[il].buf, bo, lb, err, err_cap)
                     : llb_vk_upload_raw(rt, sc->paged_k[il].buf, bo, hp + host_off, lb, err, err_cap)) != 0) return -1;
        host_off += (size_t)lb;
        if ((is_save ? llb_vk_download_raw(rt, hp + host_off, sc->paged_v[il].buf, bo, lb, err, err_cap)
                     : llb_vk_upload_raw(rt, sc->paged_v[il].buf, bo, hp + host_off, lb, err, err_cap)) != 0) return -1;
        host_off += (size_t)lb;
      }
    }
    return 0;
  }
  for (int bi = 0; bi < n_blocks; bi++) {
    uint64_t bo = (uint64_t)phys_blocks[bi] * lb;
    for (int il = 0; il < nL; il++) {
      for (int kv = 0; kv < 2; kv++) {
        if (stage_used + lb > rt->stage_cap) {
          if (llb_vk_flush(rt, err, err_cap) != 0) return -1;
          if (is_save) { memcpy(hp + host_off, stg, (size_t)stage_used); host_off += (size_t)stage_used; }
          stage_used = 0ull;
        }
        if (!rt->cmd_open && llb_vk_cmd_begin(rt, err, err_cap) != 0) return -1;
        VkBuffer dev_buf = (kv == 0) ? sc->paged_k[il].buf : sc->paged_v[il].buf;
        if (is_save) { VkBufferCopy cp = { bo, stage_used, lb }; rt->vk.CmdCopyBuffer(rt->cmd, dev_buf, rt->stage_buf, 1u, &cp); }
        else { memcpy(stg + stage_used, hp + host_off, (size_t)lb); VkBufferCopy cp = { stage_used, bo, lb }; rt->vk.CmdCopyBuffer(rt->cmd, rt->stage_buf, dev_buf, 1u, &cp); host_off += (size_t)lb; }
        stage_used += lb;
      }
    }
  }
  if (stage_used > 0ull) {
    if (llb_vk_flush(rt, err, err_cap) != 0) return -1;
    if (is_save) memcpy(hp + host_off, stg, (size_t)stage_used);
  }
  return 0;
}
static int llb_vk_serve_ram_warm_save(void* vctx, const int32_t* pbs, int nb, void* dst, size_t n, char* err, size_t cap) { return llb_vk_serve_ram_warm_xfer((LlbVkServeCtx*)vctx, pbs, nb, dst, n, 1, err, cap); }
static int llb_vk_serve_ram_warm_restore(void* vctx, const int32_t* pbs, int nb, const void* src, size_t n, char* err, size_t cap) { return llb_vk_serve_ram_warm_xfer((LlbVkServeCtx*)vctx, pbs, nb, (void*)(uintptr_t)src, n, 0, err, cap); }

static void* llb_vk_serve_alloc_pinned(void* vctx, size_t bytes) {
  (void)vctx;
  return llb_vk_serve_alloc_aligned(bytes);
}

static void llb_vk_serve_free_pinned(void* vctx, void* ptr) {
  (void)vctx;
  free(ptr);
}

static void llb_vk_serve_vram_usage(void* vctx, uint64_t* out_used_bytes, uint64_t* out_total_bytes) {
  LlbVkServeCtx* sc = (LlbVkServeCtx*)vctx;
  uint64_t used = sc ? (sc->geom.vram_weights_bytes + sc->geom.vram_kv_bytes) : 0ull;
  uint64_t total = (sc && sc->rt) ? llb_vk_serve_total_device_heap(sc->rt) : used;
  if (out_used_bytes) *out_used_bytes = used;
  if (out_total_bytes) *out_total_bytes = total;
}

static void llb_vk_serve_destroy(void* vctx) {
  LlbVkServeCtx* sc = (LlbVkServeCtx*)vctx;
  if (!sc) return;
  LlbVkRuntime* rt = sc->rt;
  if (rt && rt->dev) {
    if (rt->vk.DeviceWaitIdle) rt->vk.DeviceWaitIdle(rt->dev);
    if (sc->prof_pool && rt->vk.DestroyQueryPool) rt->vk.DestroyQueryPool(rt->dev, sc->prof_pool, NULL);
    if (sc->attn_euq64.pipe) rt->vk.DestroyPipeline(rt->dev, sc->attn_euq64.pipe, NULL);
    if (sc->gdn_euq64.pipe) rt->vk.DestroyPipeline(rt->dev, sc->gdn_euq64.pipe, NULL);
    if (sc->moe_euq_tiled_pipe) rt->vk.DestroyPipeline(rt->dev, sc->moe_euq_tiled_pipe, NULL);
    if (sc->vk_tile_euq_cm_pipe) rt->vk.DestroyPipeline(rt->dev, sc->vk_tile_euq_cm_pipe, NULL);
    if (sc->vk_tile_euq_cm64_pipe) rt->vk.DestroyPipeline(rt->dev, sc->vk_tile_euq_cm64_pipe, NULL);
    if (sc->vk_tile_gguf_cm_pipe) rt->vk.DestroyPipeline(rt->dev, sc->vk_tile_gguf_cm_pipe, NULL);
    if (sc->vk_tile_gguf_cm128_pipe) rt->vk.DestroyPipeline(rt->dev, sc->vk_tile_gguf_cm128_pipe, NULL);
    if (sc->vk_tile_moe_cm_pipe) rt->vk.DestroyPipeline(rt->dev, sc->vk_tile_moe_cm_pipe, NULL);
    if (sc->vk_tile_flash_cm_pipe) rt->vk.DestroyPipeline(rt->dev, sc->vk_tile_flash_cm_pipe, NULL);
    if (sc->vk_tile_gu_dec_pipe) rt->vk.DestroyPipeline(rt->dev, sc->vk_tile_gu_dec_pipe, NULL);
    if (sc->vk_tile_attn_dec_pipe) rt->vk.DestroyPipeline(rt->dev, sc->vk_tile_attn_dec_pipe, NULL);
    if (sc->vk_tile_norm_p3_pipe) rt->vk.DestroyPipeline(rt->dev, sc->vk_tile_norm_p3_pipe, NULL);
    if (sc->vk_tile_q8_dec_pipe) rt->vk.DestroyPipeline(rt->dev, sc->vk_tile_q8_dec_pipe, NULL);
    if (sc->vk_tile_q8_nr4_pipe) rt->vk.DestroyPipeline(rt->dev, sc->vk_tile_q8_nr4_pipe, NULL);
    if (sc->vk_tile_q6k_dec_pipe) rt->vk.DestroyPipeline(rt->dev, sc->vk_tile_q6k_dec_pipe, NULL);
    if (sc->vk_tile_ple_dec_pipe) rt->vk.DestroyPipeline(rt->dev, sc->vk_tile_ple_dec_pipe, NULL);
    if (sc->vk_tile_ple_proj_pipe) rt->vk.DestroyPipeline(rt->dev, sc->vk_tile_ple_proj_pipe, NULL);
    if (sc->vk_tile_q8_gu_pipe) rt->vk.DestroyPipeline(rt->dev, sc->vk_tile_q8_gu_pipe, NULL);
    if (sc->vk_tile_lm4_dec_pipe) rt->vk.DestroyPipeline(rt->dev, sc->vk_tile_lm4_dec_pipe, NULL);
    for (int i = 0; i < LLB_VKSRV_PIPE_COUNT; i++) {
      if (sc->pipes[i])   rt->vk.DestroyPipeline(rt->dev, sc->pipes[i], NULL);
      if (sc->layouts[i]) rt->vk.DestroyPipelineLayout(rt->dev, sc->layouts[i], NULL);
      if (sc->dsls[i])    rt->vk.DestroyDescriptorSetLayout(rt->dev, sc->dsls[i], NULL);
    }
    for (uint32_t nb = 0; nb <= LLB_VKSRV_MAX_NBUFS; nb++) {
      if (sc->canon_dsl[nb]) rt->vk.DestroyDescriptorSetLayout(rt->dev, sc->canon_dsl[nb], NULL);
    }
    if (sc->serve_desc_pool) rt->vk.DestroyDescriptorPool(rt->dev, sc->serve_desc_pool, NULL);
    for (int il = 0; il < LLB_CG_MAX_LAYERS; il++) {
      llb_vk_free_buf(rt, &sc->paged_k[il]);
      llb_vk_free_buf(rt, &sc->paged_v[il]);
    }
    llb_vk_free_buf(rt, &sc->d_tok_meta);
    llb_vk_free_buf(rt, &sc->d_page_table);
    llb_vk_free_buf(rt, &sc->d_sel_idx);
    llb_vk_free_buf(rt, &sc->d_lm_in);
    llb_vk_free_buf(rt, &sc->d_logits_batch);
    llb_vk_free_buf(rt, &sc->d_argmax_tok);
    llb_vk_free_buf(rt, &sc->d_argmax_val);
    if (sc->use_bda_graph) {
      LlbVkBuf* bda_bs[] = {
        &sc->paged_kv_pool, &sc->d_part_o, &sc->d_part_m, &sc->d_part_l, &sc->d_items,
        &sc->d_argmax_part_v, &sc->d_argmax_part_i,
        &sc->d_ple_emb, &sc->d_ple_key, &sc->d_ple_val, &sc->d_ple_gated, &sc->d_ple_normed,
        &sc->d_ple_conv_hist, &sc->d_trace_ple_normed,
        &sc->d_sconv_banks, &sc->d_sconv_trace, &sc->d_tok_bank, &sc->d_tok_tptr, &sc->d_tok_tstep,
        &sc->d_hc_xn, &sc->d_hc_di, &sc->d_hc_lo, &sc->d_hc_up, &sc->d_hc_inj,
        &sc->d_ar_prelude, &sc->d_ar_bank_out, &sc->d_ar_mixed, &sc->d_ar_msgs, &sc->d_ctrl_cat, &sc->d_ctrl_g,
        &sc->d_rel_r, &sc->d_sinks, &sc->d_rel_tbl, &sc->d_k_dyn, &sc->d_v_dyn,
        &sc->d_idx_k, &sc->d_idx_q, &sc->d_idx_w, &sc->d_idx_sc, &sc->d_idx_sel_b, &sc->d_idx_sel_c,
        &sc->d_ple_proj_all, &sc->d_ple_inp, &sc->d_ple_gate, &sc->d_ple_act, &sc->d_ple_out,
        &sc->d_mlp_out, &sc->d_moe_in, &sc->d_router_in,
        &sc->d_slot_h_nextn, &sc->d_slot_h_verify, &sc->d_mtp_sync_hidden, &sc->d_mtp_h_cur, &sc->d_mtp_tok_emb,
        &sc->d_mtp_eh_cat, &sc->d_mtp_kv_pool, &sc->d_spec_kv, &sc->d_sd_h
      };
      for (size_t i = 0; i < sizeof(bda_bs) / sizeof(bda_bs[0]); i++) llb_vk_free_buf(rt, bda_bs[i]);
      for (int i = 0; i < 8; i++) llb_vk_free_buf(rt, &sc->d_ar_blocks[i]);
      for (int i = 0; i < 2; i++) llb_vk_free_buf(rt, &sc->d_ar_pre_blocks[i]);
      for (int i = 0; i < 4; i++) llb_vk_free_buf(rt, &sc->d_ar_bank[i]);
      for (int i = 0; i < 3; i++) llb_vk_free_buf(rt, &sc->d_ar_inp[i]);
      for (int i = 0; i < sc->n_gdn_layers; i++) {
        if (sc->d_gdn_conv_banks) llb_vk_free_buf(rt, &sc->d_gdn_conv_banks[i]);
        if (sc->d_gdn_S_banks)    llb_vk_free_buf(rt, &sc->d_gdn_S_banks[i]);
        if (sc->d_trace_qkv)      llb_vk_free_buf(rt, &sc->d_trace_qkv[i]);
        if (sc->d_trace_cout)     llb_vk_free_buf(rt, &sc->d_trace_cout[i]);
        if (sc->d_trace_dec)      llb_vk_free_buf(rt, &sc->d_trace_dec[i]);
        if (sc->d_trace_bet)      llb_vk_free_buf(rt, &sc->d_trace_bet[i]);
      }
      for (int i = 0; i < sc->n_qsa_layers; i++) {
        if (sc->d_idx_raw)  llb_vk_free_buf(rt, &sc->d_idx_raw[i]);
        if (sc->d_idx_pool) llb_vk_free_buf(rt, &sc->d_idx_pool[i]);
      }
    }
  }
  free(sc->d_gdn_conv_banks); free(sc->d_gdn_S_banks);
  free(sc->d_trace_qkv); free(sc->d_trace_cout); free(sc->d_trace_dec); free(sc->d_trace_bet);
  free(sc->d_idx_raw); free(sc->d_idx_pool);
  free(sc->h_ple_emb); free(sc->host_tok_bank); free(sc->host_tok_tstep); free(sc->host_tok_tptr);
  free(sc->layer_descs);
  free(sc->host_page_table);
  free(sc->host_tok_meta);
  free(sc->host_sel_rows);
  free(sc->host_sel_want);
  if (sc->use_bda_graph && sc->fc.kernel_count > 0u && !sc->exact_mode) {
    const char* dj = getenv("EE_DISPATCH_JSON");
    if (dj && dj[0]) (void)llb_fast_contract_write_json_file(&sc->fc, dj);
  }
  if (sc->owns_rt && rt) {
    llb_vk_free(rt);
    free(rt);
  }
  free(sc);
}

// ---- Engine Attachment & Persistent Descriptor Pre-Baking -------------------
static inline int llb_vk_serve_attach(LlbVkRuntime* rt, int owns_rt,
                                      const LlbVkServeShaderPack* spack,
                                      const LlbServeConfig* cfg_in,
                                      LlbServeEngine* out_engine,
                                      char* err, size_t err_cap) {
  if (!rt || !spack || !out_engine) {
    snprintf(err, err_cap, "null rt, spack, or out_engine");
    return -1;
  }
  LlbServeConfig cfg = cfg_in ? *cfg_in : llb_serve_config_default();
  const LlbCgHParams* hp = &rt->meta.hp;
  if (hp->n_layer <= 0 || hp->n_layer > LLB_CG_MAX_LAYERS) {
    snprintf(err, err_cap, "invalid n_layer=%d", hp->n_layer);
    return -1;
  }
  int kv_fmt = cfg.kv_fmt;
  if (kv_fmt != LLB_KV_FMT_FP16 && kv_fmt != LLB_KV_FMT_Q8_36) {
    snprintf(err, err_cap, "unsupported kv_fmt=%d", kv_fmt);
    return -1;
  }
  int max_slots = cfg.max_batch > 0 ? cfg.max_batch : 8;
  if (max_slots > LLB_SERVE_MAX_SLOTS) max_slots = LLB_SERVE_MAX_SLOTS;
  int max_ctx = (rt->ctx_cap > 0) ? rt->ctx_cap : 4096;
  if (hp->n_ctx > 0 && max_ctx > hp->n_ctx) max_ctx = hp->n_ctx;
  if (max_ctx < LLB_KV_BLOCK_TOK) max_ctx = LLB_KV_BLOCK_TOK;
  int max_pages = (max_ctx + LLB_KV_BLOCK_TOK - 1) / LLB_KV_BLOCK_TOK;

  size_t row_bytes = llb_serve_kv_row_bytes(kv_fmt, hp->n_head_kv, hp->head_dim);
  size_t bpb = llb_serve_kv_block_bytes(kv_fmt, hp->n_layer, hp->n_head_kv, hp->head_dim);
  if (row_bytes == 0u || bpb == 0u) {
    snprintf(err, err_cap, "invalid Vulkan KV geometry");
    return -1;
  }
  size_t layer_blk_bytes = (size_t)LLB_KV_BLOCK_TOK * row_bytes;

  // Release unused contiguous KV buffers when owning runtime to avoid double VRAM footprint
  if (owns_rt) {
    for (int il = 0; il < hp->n_layer; il++) {
      llb_vk_free_buf(rt, &rt->layers[il].kv_k);
      llb_vk_free_buf(rt, &rt->layers[il].kv_v);
    }
    rt->vram_kv_bytes = 0ull;
  }

  // Clamp KV pool safely within BOTH device heap budget AND `maxStorageBufferRange` (A9!)
  uint64_t max_ssbo = (uint64_t)rt->props.limits.maxStorageBufferRange;
  uint64_t ssbo_max_blocks = max_ssbo / (uint64_t)layer_blk_bytes;
  if (ssbo_max_blocks == 0ull) {
    snprintf(err, err_cap, "layer_blk_bytes=%zu exceeds Vulkan maxStorageBufferRange=%llu",
             layer_blk_bytes, (unsigned long long)max_ssbo);
    return -1;
  }

  uint64_t dev_heap = llb_vk_serve_total_device_heap(rt);
  uint64_t headroom = (dev_heap > (4096ull << 20)) ? (512ull << 20) : (256ull << 20);
  uint64_t free_est = (dev_heap > rt->vram_weights_bytes + headroom)
                          ? (dev_heap - rt->vram_weights_bytes - headroom)
                          : (128ull << 20);
  uint64_t budget_bytes = (cfg.kv_mem_mb > 0)
                              ? ((uint64_t)cfg.kv_mem_mb << 20)
                              : free_est;
  if (budget_bytes > free_est && cfg.kv_mem_mb == 0) budget_bytes = free_est;
  uint64_t budget_blocks = budget_bytes / (uint64_t)bpb;
  uint64_t want_blocks = (uint64_t)max_slots * (uint64_t)max_pages + (uint64_t)max_pages;

  uint64_t n_blocks_u = want_blocks;
  if (budget_blocks < n_blocks_u) n_blocks_u = budget_blocks;
  if (ssbo_max_blocks < n_blocks_u) n_blocks_u = ssbo_max_blocks;
  if (n_blocks_u == 0ull || n_blocks_u > (uint64_t)INT_MAX) {
    snprintf(err, err_cap, "Vulkan KV budget (%llu B) insufficient for 1 paged block (%zu B)",
             (unsigned long long)budget_bytes, bpb);
    return -1;
  }
  int n_phys_blocks = (int)n_blocks_u;

  // Clamp LM-head stripe width <= LLB_SERVE_LM_STRIPE (16) and within maxStorageBufferRange
  uint64_t row_lg_bytes = (uint64_t)hp->n_vocab * sizeof(float);
  int lm_stripe = LLB_SERVE_LM_STRIPE;
  if (row_lg_bytes > max_ssbo) {
    snprintf(err, err_cap, "vocab logits row (%llu B) exceeds maxStorageBufferRange (%llu B)",
             (unsigned long long)row_lg_bytes, (unsigned long long)max_ssbo);
    return -1;
  }
  while (lm_stripe > 1 && (uint64_t)lm_stripe * row_lg_bytes > max_ssbo) lm_stripe--;

  LlbVkServeCtx* sc = (LlbVkServeCtx*)calloc(1, sizeof(LlbVkServeCtx));
  if (!sc) { snprintf(err, err_cap, "oom LlbVkServeCtx"); return -1; }
  sc->rt = rt;
  sc->owns_rt = owns_rt;
  sc->max_pages = max_pages;
  sc->lm_stripe = lm_stripe;
  sc->kv_row_bytes = row_bytes;
  sc->layer_blk_bytes = layer_blk_bytes;

  // Probe subgroup arithmetic capability (strictly disabled on mobile_vk / non-32 subgroup widths)
  if (rt->r5.inited) {
    sc->has_subgroup_arith = rt->r5.has_subgroup_arith;
  } else if (!rt->spec.is_mobile && rt->vk.GetPhysicalDeviceProperties2 &&
             rt->props.apiVersion >= VK_API_VERSION_1_1) {
    VkPhysicalDeviceSubgroupProperties sgp;
    memset(&sgp, 0, sizeof sgp);
    sgp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    VkPhysicalDeviceProperties2 p2;
    memset(&p2, 0, sizeof p2);
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &sgp;
    rt->vk.GetPhysicalDeviceProperties2(rt->phys, &p2);
    if ((sgp.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
        (sgp.supportedOperations & VK_SUBGROUP_FEATURE_BASIC_BIT) &&
        (sgp.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) &&
        sgp.subgroupSize == 32u) {
      sc->has_subgroup_arith = 1;
    }
  }

  // Build dedicated serving compute pipelines from `spack->shaders[0..n_shaders-1]` (<= 8, A9)
  int n_sh = spack->n_shaders;
  if (n_sh <= 0 || n_sh > LLB_VK_SERVE_MAX_SHADERS) {
    snprintf(err, err_cap, "invalid Vulkan serve shader count %d (max=%d)", n_sh, LLB_VK_SERVE_MAX_SHADERS);
    sc->owns_rt = 0; llb_vk_serve_destroy(sc); return -1;
  }
  for (int i = 0; i < n_sh; i++) {
    const LlbVkR5ShaderBlob* blob = &spack->shaders[i];
    int needs_sg = 0;
    int pid = llb_vk_serve_name_to_id(blob->name, &needs_sg);
    if (pid < 0 || pid >= LLB_VKSRV_PIPE_COUNT) continue;
    if (needs_sg && !sc->has_subgroup_arith) continue;
    if (sc->pipes[pid]) continue;
    if (!blob->data || blob->size < 20u || (blob->size & 3u) != 0u) {
      snprintf(err, err_cap, "invalid Vulkan serve SPIR-V '%s' (size=%zu)", blob->name, blob->size);
      sc->owns_rt = 0; llb_vk_serve_destroy(sc); return -1;
    }
    uint32_t magic = 0u;
    memcpy(&magic, blob->data, 4u);
    if (magic != LLB_VK_SPV_MAGIC) {
      snprintf(err, err_cap, "bad Vulkan serve SPIR-V magic 0x%08x for '%s'", magic, blob->name);
      sc->owns_rt = 0; llb_vk_serve_destroy(sc); return -1;
    }
    if (llb_vk_serve_create_dsl(rt, blob->n_bufs, &sc->dsls[pid], err, err_cap) != 0) {
      sc->owns_rt = 0; llb_vk_serve_destroy(sc); return -1;
    }
    VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0u, (uint32_t)sizeof(LlbVkPC) };
    VkPipelineLayoutCreateInfo plci;
    memset(&plci, 0, sizeof plci);
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1u;
    plci.pSetLayouts = &sc->dsls[pid];
    plci.pushConstantRangeCount = 1u;
    plci.pPushConstantRanges = &pcr;
    if (rt->vk.CreatePipelineLayout(rt->dev, &plci, NULL, &sc->layouts[pid]) != VK_SUCCESS) {
      snprintf(err, err_cap, "Vulkan serve vkCreatePipelineLayout('%s') failed", blob->name);
      sc->owns_rt = 0; llb_vk_serve_destroy(sc); return -1;
    }
    VkShaderModuleCreateInfo smci;
    memset(&smci, 0, sizeof smci);
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = blob->size;
    smci.pCode = (const uint32_t*)blob->data;
    VkShaderModule sm = VK_NULL_HANDLE;
    if (rt->vk.CreateShaderModule(rt->dev, &smci, NULL, &sm) != VK_SUCCESS) {
      snprintf(err, err_cap, "Vulkan serve vkCreateShaderModule('%s') failed", blob->name);
      sc->owns_rt = 0; llb_vk_serve_destroy(sc); return -1;
    }
    VkComputePipelineCreateInfo cp;
    memset(&cp, 0, sizeof cp);
    cp.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cp.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cp.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cp.stage.module = sm;
    cp.stage.pName = "main";
    cp.layout = sc->layouts[pid];
    VkResult pr = rt->vk.CreateComputePipelines(rt->dev, VK_NULL_HANDLE, 1u, &cp, NULL, &sc->pipes[pid]);
    rt->vk.DestroyShaderModule(rt->dev, sm, NULL);
    if (pr != VK_SUCCESS) {
      snprintf(err, err_cap, "Vulkan serve vkCreateComputePipelines('%s') failed (%d)", blob->name, (int)pr);
      sc->owns_rt = 0; llb_vk_serve_destroy(sc); return -1;
    }
    sc->nbufs[pid] = blob->n_bufs;
  }

  if (!sc->pipes[LLB_VKSRV_QK_NORM_ROPE_KV_PAGED] ||
      (!sc->pipes[LLB_VKSRV_ATTN_PAGED_BATCH] && !sc->pipes[LLB_VKSRV_ATTN_PAGED_BATCH_SG]) ||
      !sc->pipes[LLB_VKSRV_GATHER_ROWS_F32] ||
      (!sc->pipes[LLB_VKSRV_ARGMAX_BATCH] && !sc->pipes[LLB_VKSRV_ARGMAX_BATCH_SG])) {
    snprintf(err, err_cap, "missing required Vulkan serving pipelines");
    sc->owns_rt = 0; llb_vk_serve_destroy(sc); return -1;
  }

  // Allocate flat uniform paged KV device buffers per layer (each <= maxStorageBufferRange)
  uint64_t per_layer_bytes = (uint64_t)n_phys_blocks * (uint64_t)layer_blk_bytes;
  for (int il = 0; il < hp->n_layer; il++) {
    if (llb_vk_alloc_dev_buf(rt, per_layer_bytes, &sc->paged_k[il], err, err_cap) != 0 ||
        llb_vk_alloc_dev_buf(rt, per_layer_bytes, &sc->paged_v[il], err, err_cap) != 0) {
      sc->owns_rt = 0; llb_vk_serve_destroy(sc); return -1;
    }
  }

  // Allocate fixed-address metadata & striped LM-head device buffers (A7)
  uint64_t pt_bytes = (uint64_t)max_slots * (uint64_t)max_pages * sizeof(int32_t);
  if (llb_vk_alloc_dev_buf(rt, (uint64_t)LLB_VK_M_MAX * 2ull * sizeof(int32_t), &sc->d_tok_meta, err, err_cap) != 0 ||
      llb_vk_alloc_dev_buf(rt, pt_bytes, &sc->d_page_table, err, err_cap) != 0 ||
      llb_vk_alloc_dev_buf(rt, (uint64_t)LLB_VK_M_MAX * sizeof(int32_t), &sc->d_sel_idx, err, err_cap) != 0 ||
      llb_vk_alloc_dev_buf(rt, (uint64_t)lm_stripe * (uint64_t)hp->n_embd * sizeof(float), &sc->d_lm_in, err, err_cap) != 0 ||
      llb_vk_alloc_dev_buf(rt, (uint64_t)lm_stripe * (uint64_t)hp->n_vocab * sizeof(float), &sc->d_logits_batch, err, err_cap) != 0 ||
      llb_vk_alloc_dev_buf(rt, (uint64_t)lm_stripe * sizeof(int32_t) + 64ull, &sc->d_argmax_tok, err, err_cap) != 0 ||
      llb_vk_alloc_dev_buf(rt, (uint64_t)lm_stripe * sizeof(float) + 64ull, &sc->d_argmax_val, err, err_cap) != 0) {
    sc->owns_rt = 0; llb_vk_serve_destroy(sc); return -1;
  }

  // Allocate host mirrors
  size_t pt_cnt = (size_t)max_slots * (size_t)max_pages;
  sc->host_page_table = (int32_t*)malloc(pt_cnt * sizeof(int32_t));
  sc->host_tok_meta   = (int32_t*)calloc((size_t)LLB_VK_M_MAX * 2u, sizeof(int32_t));
  sc->host_sel_rows   = (int32_t*)calloc((size_t)LLB_VK_M_MAX, sizeof(int32_t));
  sc->host_sel_want   = (uint8_t*)calloc((size_t)LLB_VK_M_MAX, sizeof(uint8_t));
  sc->layer_descs     = (LlbVkServeLayerDesc*)calloc((size_t)hp->n_layer, sizeof(LlbVkServeLayerDesc));
  if (!sc->host_page_table || !sc->host_tok_meta || !sc->host_sel_rows ||
      !sc->host_sel_want || !sc->layer_descs) {
    snprintf(err, err_cap, "oom Vulkan serve host mirrors");
    sc->owns_rt = 0; llb_vk_serve_destroy(sc); return -1;
  }
  for (size_t i = 0; i < pt_cnt; i++) sc->host_page_table[i] = -1;
  for (int s = 0; s < max_slots; s++) sc->pt_dirty[s] = 1u;

  // Pre-bake persistent serving descriptor pool & sets (A9: 0 per-step descriptor allocs!)
  uint32_t max_sets = (uint32_t)hp->n_layer * 2u + 8u;
  VkDescriptorPoolSize dps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, max_sets * LLB_VKSRV_MAX_NBUFS };
  VkDescriptorPoolCreateInfo dpci;
  memset(&dpci, 0, sizeof dpci);
  dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  dpci.maxSets = max_sets;
  dpci.poolSizeCount = 1u;
  dpci.pPoolSizes = &dps;
  if (rt->vk.CreateDescriptorPool(rt->dev, &dpci, NULL, &sc->serve_desc_pool) != VK_SUCCESS) {
    snprintf(err, err_cap, "Vulkan serve vkCreateDescriptorPool failed");
    sc->owns_rt = 0; llb_vk_serve_destroy(sc); return -1;
  }

  for (int il = 0; il < hp->n_layer; il++) {
    const LlbVkLayer* L = &rt->layers[il];
    VkDescriptorBufferInfo b9[9] = {
      llb_vk_binfo(&rt->d_q),
      llb_vk_binfo(&rt->d_k),
      llb_vk_binfo(&rt->d_v),
      llb_vk_tinfo(&L->attn_q_norm, &rt->d_dummy),
      llb_vk_tinfo(&L->attn_k_norm, &rt->d_dummy),
      llb_vk_binfo(&sc->paged_k[il]),
      llb_vk_binfo(&sc->paged_v[il]),
      llb_vk_binfo(&sc->d_tok_meta),
      llb_vk_binfo(&sc->d_page_table),
    };
    if (llb_vk_serve_bake_set(sc, 9u, b9, &sc->layer_descs[il].ds_qk_rope_paged, err, err_cap) != 0) {
      sc->owns_rt = 0; llb_vk_serve_destroy(sc); return -1;
    }
    VkDescriptorBufferInfo b7[7] = {
      llb_vk_binfo(&rt->d_q),
      llb_vk_binfo(&sc->paged_k[il]),
      llb_vk_binfo(&sc->paged_v[il]),
      llb_vk_binfo(&rt->d_gate),
      llb_vk_binfo(&rt->d_attn_out),
      llb_vk_binfo(&sc->d_tok_meta),
      llb_vk_binfo(&sc->d_page_table),
    };
    if (llb_vk_serve_bake_set(sc, 7u, b7, &sc->layer_descs[il].ds_attn_paged, err, err_cap) != 0) {
      sc->owns_rt = 0; llb_vk_serve_destroy(sc); return -1;
    }
  }
  {
    VkDescriptorBufferInfo bg[3] = {
      llb_vk_binfo(&rt->d_x), llb_vk_binfo(&sc->d_sel_idx), llb_vk_binfo(&sc->d_lm_in)
    };
    if (llb_vk_serve_bake_set(sc, 3u, bg, &sc->ds_gather_rows, err, err_cap) != 0) {
      sc->owns_rt = 0; llb_vk_serve_destroy(sc); return -1;
    }
    VkDescriptorBufferInfo bl[3] = {
      llb_vk_tinfo(&rt->output, &rt->d_dummy), llb_vk_binfo(&sc->d_lm_in), llb_vk_binfo(&sc->d_logits_batch)
    };
    if (llb_vk_serve_bake_set(sc, 3u, bl, &sc->ds_lm_head_srv, err, err_cap) != 0) {
      sc->owns_rt = 0; llb_vk_serve_destroy(sc); return -1;
    }
    VkDescriptorBufferInfo ba[3] = {
      llb_vk_binfo(&sc->d_logits_batch), llb_vk_binfo(&sc->d_argmax_tok), llb_vk_binfo(&sc->d_argmax_val)
    };
    if (llb_vk_serve_bake_set(sc, 3u, ba, &sc->ds_argmax_srv, err, err_cap) != 0) {
      sc->owns_rt = 0; llb_vk_serve_destroy(sc); return -1;
    }
  }
  sc->desc_baked = 1;

  sc->geom.n_layers                   = hp->n_layer;
  sc->geom.n_vocab                    = hp->n_vocab;
  sc->geom.n_head_kv                  = hp->n_head_kv;
  sc->geom.head_dim                   = hp->head_dim;
  sc->geom.value_head_dim             = hp->value_head_dim;
  sc->geom.sliding_window             = hp->sliding_window;
  sc->geom.is_moe                     = (rt->n_experts > 0) ? 1 : 0;
  sc->geom.kv_fmt                     = kv_fmt;
  sc->geom.kv_block_tok               = LLB_KV_BLOCK_TOK;
  sc->geom.n_phys_blocks              = n_phys_blocks;
  sc->geom.max_slots                  = max_slots;
  sc->geom.max_ctx                    = max_ctx;
  sc->geom.max_batch_tokens           = LLB_VK_M_MAX;
  sc->geom.has_b1_graph               = 1; // baked persistent descriptor single-submit fast path!
  sc->geom.has_dflash                 = 0;
  sc->geom.bytes_per_block_all_layers = bpb;
  sc->geom.vram_weights_bytes         = rt->vram_weights_bytes;
  sc->geom.vram_kv_bytes              = (uint64_t)n_phys_blocks * (uint64_t)bpb;

  snprintf(sc->model_name, sizeof sc->model_name, "%s",
           hp->name[0] ? hp->name : (rt->spec.name ? rt->spec.name : "vulkan-model"));

  memset(out_engine, 0, sizeof *out_engine);
  out_engine->ctx                 = sc;
  out_engine->backend_name        = rt->spec.backend_name ? rt->spec.backend_name : "vulkan";
  out_engine->device_name         = rt->device_name;
  out_engine->model_name          = sc->model_name;
  out_engine->gguf_arch           = hp->arch[0] ? hp->arch : rt->spec.gguf_arch;
  out_engine->chat_prefix         = rt->spec.chat_prefix;
  out_engine->chat_suffix         = rt->spec.chat_suffix;
  out_engine->gguf_meta           = &rt->meta;
  out_engine->query_kv_geom       = llb_vk_serve_query_kv_geom;
  out_engine->set_slot_page_table = llb_vk_serve_set_slot_page_table;
  out_engine->slot_rewind         = llb_vk_serve_slot_rewind;
  out_engine->forward_batch       = llb_vk_serve_forward_batch;
  out_engine->decode_b1_graph     = llb_vk_serve_decode_b1_graph;
  out_engine->ram_warm_save       = llb_vk_serve_ram_warm_save;
  out_engine->ram_warm_restore    = llb_vk_serve_ram_warm_restore;
  out_engine->alloc_pinned        = llb_vk_serve_alloc_pinned;
  out_engine->free_pinned         = llb_vk_serve_free_pinned;
  out_engine->vram_usage          = llb_vk_serve_vram_usage;
  out_engine->destroy             = llb_vk_serve_destroy;
  out_engine->dflash_propose      = NULL;
  return 0;
}

// ============================================================================
// ONE Unified Composable Graph BDA Serving Executor (Zero-Descriptor Vulkan 1.3)
// Driven strictly by `const LlbComposableGraph*` — ZERO per-model monoliths!
// ============================================================================
enum {
  LLB_VK_PROF_EMBED = 0, LLB_VK_PROF_STREAM, LLB_VK_PROF_NORM, LLB_VK_PROF_QKV,
  LLB_VK_PROF_KVWR, LLB_VK_PROF_ATTN, LLB_VK_PROF_OPROJ, LLB_VK_PROF_GDN_PROJ,
  LLB_VK_PROF_GDN_REC, LLB_VK_PROF_GDN_OUT, LLB_VK_PROF_DENSE_FFN, LLB_VK_PROF_MOE_RTR,
  LLB_VK_PROF_MOE_GU, LLB_VK_PROF_MOE_DN, LLB_VK_PROF_SHEXP, LLB_VK_PROF_PLE,
  LLB_VK_PROF_LMHEAD, LLB_VK_PROF_COUNT
};
static inline void llb_vk_prof_reset(LlbVkServeCtx* sc) {
  if (!sc->prof_on || !sc->prof_pool) return;
  sc->rt->vk.CmdResetQueryPool(sc->rt->cmd, sc->prof_pool, 0u, 4096u);
  sc->prof_nq = 0u; sc->prof_nrec = 0u;
  memset(sc->prof_ms, 0, sizeof sc->prof_ms);
}
static inline uint16_t llb_vk_prof_beg(LlbVkServeCtx* sc) {
  if (!sc->prof_on || !sc->prof_pool || sc->prof_nq + 2u > 4096u || sc->prof_nrec >= 2048u) return 0xFFFFu;
  uint16_t q0 = (uint16_t)(sc->prof_nq++);
  sc->rt->vk.CmdWriteTimestamp(sc->rt->cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, sc->prof_pool, q0);
  return q0;
}
static inline void llb_vk_prof_end(LlbVkServeCtx* sc, uint16_t q0, uint16_t stg) {
  if (q0 == 0xFFFFu || !sc->prof_on || !sc->prof_pool || sc->prof_nq >= 4096u || sc->prof_nrec >= 2048u) return;
  uint16_t q1 = (uint16_t)(sc->prof_nq++);
  sc->rt->vk.CmdWriteTimestamp(sc->rt->cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, sc->prof_pool, q1);
  sc->prof_rec_stg[sc->prof_nrec] = stg;
  sc->prof_rec_q0[sc->prof_nrec] = q0;
  sc->prof_rec_q1[sc->prof_nrec] = q1;
  sc->prof_nrec++;
}
static inline void llb_vk_prof_collect(LlbVkServeCtx* sc, uint32_t M, int max_pos) {
  if (!sc->prof_on || !sc->prof_pool || sc->prof_nrec == 0u) return;
  LlbVkRuntime* rt = sc->rt;
  uint64_t vals[4096];
  if (rt->vk.GetQueryPoolResults(rt->dev, sc->prof_pool, 0u, sc->prof_nq, sizeof vals, vals,
      sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) != VK_SUCCESS) return;
  uint64_t mask = (rt->ts_valid_bits >= 64u) ? UINT64_MAX : ((1ull << rt->ts_valid_bits) - 1ull);
  double tot = 0.0;
  for (uint32_t i = 0; i < sc->prof_nrec; i++) {
    uint64_t dt = (vals[sc->prof_rec_q1[i]] - vals[sc->prof_rec_q0[i]]) & mask;
    double ms = (double)dt * (double)rt->ts_period_ns * 1e-6;
    if (sc->prof_rec_stg[i] < LLB_VK_PROF_COUNT) { sc->prof_ms[sc->prof_rec_stg[i]] += ms; tot += ms; }
  }
  static const char* const kNames[LLB_VK_PROF_COUNT] = {
    "embed", "stream", "norm", "qkv", "kvwr", "attn", "oproj", "gdn_proj",
    "gdn_rec", "gdn_out", "dense_ffn", "moe_rtr", "moe_gu", "moe_dn", "shexp", "ple", "lmhead"
  };
  fprintf(stderr, "[ee-vk-prof] M=%u pos=%d total_ms=%.3f", M, max_pos, tot);
  for (int i = 0; i < LLB_VK_PROF_COUNT; i++) {
    if (sc->prof_ms[i] > 0.0005) fprintf(stderr, " %s=%.3f", kNames[i], sc->prof_ms[i]);
  }
  fprintf(stderr, "\n");
  sc->prof_nq = 0u; sc->prof_nrec = 0u;
}

static inline int llb_vk_srv_bda_rmsnorm(LlbVkRuntime* rt, uint64_t x, uint64_t w, uint64_t y, uint32_t M, uint32_t D, float eps, char* err, size_t cap) {
  LlbVkR8PC pc; memset(&pc, 0, sizeof pc);
  pc.p0 = x; pc.p1 = w; pc.p2 = y; pc.u0 = M; pc.u1 = D; pc.u2 = 0u; pc.u3 = w ? 1u : 0u; pc.f0 = eps;
  return llb_vk_r8_dispatch(rt, LLB_VKR8_RMSNORM_RES, &pc, M, 1u, 1u, 1, err, cap);
}

static inline int llb_vk_srv_bda_embed(LlbVkRuntime* rt, uint64_t dst, uint32_t M, uint32_t hc, int do_norm, float scale, char* err, size_t cap) {
  const LlbVkR8Impl* impl = rt->r8.impl;
  uint32_t D = (uint32_t)rt->meta.hp.n_embd;
  LlbVkR8PC pc; memset(&pc, 0, sizeof pc);
  pc.p0 = rt->tok_embd.bda; pc.p1 = rt->d_tok.bda; pc.p2 = dst; pc.p3 = impl->tok_embd_norm.bda;
  pc.u0 = M; pc.u1 = D; pc.u2 = impl->v_mat; pc.u3 = rt->tok_embd.ty; pc.u4 = hc; pc.u5 = (uint32_t)do_norm;
  pc.f0 = scale; pc.f1 = rt->meta.hp.rms_eps;
  return llb_vk_r8_dispatch(rt, LLB_VKR8_EMBED, &pc, do_norm ? M : ((D + 127u) / 128u), do_norm ? 1u : M, 1u, 1, err, cap);
}

static inline uint32_t llb_vk_srv_w_quant(const LlbVkR8Weight* W) {
  if (!W) return (uint32_t)LLB_FQUANT_UNKNOWN;
  uint32_t ty = W->euq.ty ? W->euq.ty : W->raw.ty;
  return llb_fast_quant_from_ggml_ty(ty);
}

static inline void llb_vk_srv_fc_expect(LlbVkServeCtx* sc, uint32_t op, uint32_t qid, uint32_t m_rows) {
  if (!sc || !sc->use_bda_graph || sc->exact_mode || sc->fc_skip_rec || sc->fc.in_graph_capture) return;
  if (llb_fast_contract_required_tier(op, qid, llb_fast_m_bucket(m_rows), (uint32_t)LLB_FBACKEND_VULKAN) != (uint32_t)FT_COUNT)
    llb_fast_contract_expect_op(&sc->fc, 1ull);
}

static inline int llb_vk_srv_fc_rec_n(LlbVkServeCtx* sc, uint32_t op, uint32_t qid,
                                      uint32_t m_rows, uint32_t tier, uint32_t kid, uint32_t cov) {
  if (!sc || !sc->use_bda_graph || sc->fc_skip_rec) return 0;
  int r = llb_fast_contract_record(&sc->fc, op, qid, m_rows, tier, sc->fc_layer, kid, cov);
  if (r != 0 && sc->fc_rc == 0) sc->fc_rc = r;
  return r;
}

static inline int llb_vk_srv_fc_rec(LlbVkServeCtx* sc, uint32_t op, uint32_t qid,
                                    uint32_t m_rows, uint32_t tier, uint32_t kid) {
  return llb_vk_srv_fc_rec_n(sc, op, qid, m_rows, tier, kid, 1u);
}

static inline void llb_vk_srv_fc_init(LlbVkServeCtx* sc) {
  if (!sc || !sc->rt || !sc->rt->r8.impl) return;
  const LlbVkR8Impl* impl = sc->rt->r8.impl;
  const char* allow_e = getenv("EE_ALLOW_SLOW");
  llb_fast_contract_init(&sc->fc, (uint32_t)LLB_FBACKEND_VULKAN,
                         (allow_e && strcmp(allow_e, "1") == 0) ? 1 : 0, sc->exact_mode);
  llb_fast_contract_set_loader_manifest_ex(
      &sc->fc, sc->rt->vram_weights_bytes,
      (sc->rt->r8.n_euq_tensors > 0) ? (uint32_t)sc->rt->r8.n_euq_tensors : 0u,
      llb_euq_mode_name(sc->rt->r8.euq_mode), NULL);
  memset(sc->fc_kid_r8, 0, sizeof sc->fc_kid_r8);
  memset(sc->fc_kid_euq_sm, 0, sizeof sc->fc_kid_euq_sm);
  sc->fc_kid_moe_euq_tiled = 0u;
  sc->fc_kid_moe_euq_grp = 0u;
  sc->fc_kid_moe_gguf_grp = 0u;
  sc->fc_kid_attn_prefill = 0u;
  sc->fc_kid_vk_tile_euq_cm = 0u;
  sc->fc_kid_vk_tile_euq_cm64 = 0u;
  sc->fc_kid_vk_tile_gguf_cm = 0u;
  sc->fc_kid_vk_tile_gguf_cm128 = 0u;
  sc->fc_kid_vk_tile_moe_cm = 0u;
  sc->fc_kid_vk_tile_flash_cm = 0u;
  sc->fc_kid_vk_tile_gu_dec = 0u;
  sc->fc_kid_vk_tile_attn_dec = 0u;
  sc->fc_kid_vk_tile_q8_dec = 0u;
  sc->fc_kid_vk_tile_q8_nr4 = 0u;
  sc->fc_kid_vk_tile_q6k_dec = 0u;
  sc->fc_kid_vk_tile_ple_dec = 0u;
  sc->fc_kid_vk_tile_ple_proj = 0u;
  sc->fc_kid_vk_tile_q8_gu = 0u;
  sc->fc_kid_vk_tile_lm4_dec = 0u;
  sc->fc_op = (uint32_t)LLB_FOP_LINEAR;
  struct { int pid; const char* name; uint32_t tier; } tbl[] = {
    { LLB_VKR8_LINEAR_GGUF_DECODE, "r8_linear_gguf_decode", (uint32_t)FT_DECODE_GEMV },
    { LLB_VKR8_LINEAR_Q4K_TILED,   "r8_linear_q4k_tiled",   (uint32_t)FT_HMMA },
    { LLB_VKR8_LINEAR_Q8_Q6_TILED, "r8_linear_q8_q6_tiled", (uint32_t)FT_HMMA },
    { LLB_VKR8_EUQ_H4_DECODE,      "r8_euq_h4_decode",      (uint32_t)FT_DECODE_GEMV },
    { LLB_VKR8_EUQ_H4_TILED,       "r8_euq_h4_tiled",       (uint32_t)FT_IMMA },
    { LLB_VKR8_EUQ_LM4_DECODE,     "r8_euq_lm4_decode",     (uint32_t)FT_DECODE_GEMV },
    { LLB_VKR8_EUQ_LM4_TILED,      "r8_euq_lm4_tiled",      (uint32_t)FT_IMMA },
    { LLB_VKR8_EUQ_Q3H_DECODE,     "r8_euq_q3h_decode",     (uint32_t)FT_DECODE_GEMV },
    { LLB_VKR8_EUQ_Q3H_TILED,      "r8_euq_q3h_tiled",      (uint32_t)FT_IMMA },
    { LLB_VKR8_EUQ_Q25H_DECODE,    "r8_euq_q25h_decode",    (uint32_t)FT_DECODE_GEMV },
    { LLB_VKR8_EUQ_Q25H_TILED,     "r8_euq_q25h_tiled",     (uint32_t)FT_IMMA },
    { LLB_VKR8_MOE_GGUF,           "r8_moe_gguf",           (uint32_t)FT_MOE_DECODE },
    { LLB_VKR8_MOE_EUQ,            "r8_moe_euq",            (uint32_t)FT_MOE_DECODE },
    { LLB_VKR8_PAGED_ATTN,         "r8_paged_attn",         (uint32_t)FT_DECODE_GEMV },
  };
  for (size_t i = 0; i < sizeof(tbl) / sizeof(tbl[0]); i++) {
    if (impl->pipes[tbl[i].pid] != VK_NULL_HANDLE)
      sc->fc_kid_r8[tbl[i].pid] = llb_fast_contract_register_kernel(&sc->fc, tbl[i].name, tbl[i].tier);
  }
  static const int kEuqDec[4] = {
    LLB_VKR8_EUQ_H4_DECODE, LLB_VKR8_EUQ_Q3H_DECODE, LLB_VKR8_EUQ_LM4_DECODE, LLB_VKR8_EUQ_Q25H_DECODE
  };
  static const char* const kEuqSm[4] = {
    "r8_euq_h4_smallm", "r8_euq_q3h_smallm", "r8_euq_lm4_smallm", "r8_euq_q25h_smallm"
  };
  for (int i = 0; i < 4; i++) {
    if (impl->pipes[kEuqDec[i]] != VK_NULL_HANDLE)
      sc->fc_kid_euq_sm[i] = llb_fast_contract_register_kernel(&sc->fc, kEuqSm[i], (uint32_t)FT_SMALL_M);
  }
  if (sc->moe_euq_tiled_pipe != VK_NULL_HANDLE)
    sc->fc_kid_moe_euq_tiled = llb_fast_contract_register_kernel(&sc->fc, "r8_moe_euq_tiled", (uint32_t)FT_MOE_GROUPED);
  if (impl->pipes[LLB_VKR8_MOE_EUQ] != VK_NULL_HANDLE && impl->pipes[LLB_VKR8_MOE_GROUP_SORT] != VK_NULL_HANDLE)
    sc->fc_kid_moe_euq_grp = llb_fast_contract_register_kernel(&sc->fc, "r8_moe_euq_grouped", (uint32_t)FT_MOE_GROUPED);
  if (impl->pipes[LLB_VKR8_MOE_GGUF] != VK_NULL_HANDLE && impl->pipes[LLB_VKR8_MOE_GROUP_SORT] != VK_NULL_HANDLE)
    sc->fc_kid_moe_gguf_grp = llb_fast_contract_register_kernel(&sc->fc, "r8_moe_gguf_grouped", (uint32_t)FT_MOE_GROUPED);
  if (impl->pipes[LLB_VKR8_PAGED_ATTN] != VK_NULL_HANDLE)
    sc->fc_kid_attn_prefill = llb_fast_contract_register_kernel(&sc->fc, "r8_paged_attn_prefill", (uint32_t)FT_FLASH_HMMA);
  if (sc->vk_tile_euq_cm_pipe != VK_NULL_HANDLE)
    sc->fc_kid_vk_tile_euq_cm = llb_fast_contract_register_kernel(&sc->fc, "r8_vk_tile_euq_cm", (uint32_t)FT_IMMA);
  if (sc->vk_tile_euq_cm64_pipe != VK_NULL_HANDLE)
    sc->fc_kid_vk_tile_euq_cm64 = llb_fast_contract_register_kernel(&sc->fc, "r8_vk_tile_euq_cm64", (uint32_t)FT_IMMA);
  if (sc->vk_tile_gguf_cm_pipe != VK_NULL_HANDLE)
    sc->fc_kid_vk_tile_gguf_cm = llb_fast_contract_register_kernel(&sc->fc, "r8_vk_tile_gguf_cm", (uint32_t)FT_HMMA);
  if (sc->vk_tile_gguf_cm128_pipe != VK_NULL_HANDLE)
    sc->fc_kid_vk_tile_gguf_cm128 = llb_fast_contract_register_kernel(&sc->fc, "r8_vk_tile_gguf_cm128", (uint32_t)FT_HMMA);
  if (sc->vk_tile_moe_cm_pipe != VK_NULL_HANDLE)
    sc->fc_kid_vk_tile_moe_cm = llb_fast_contract_register_kernel(&sc->fc, "r8_vk_tile_moe_cm", (uint32_t)FT_MOE_GROUPED);
  if (sc->vk_tile_flash_cm_pipe != VK_NULL_HANDLE)
    sc->fc_kid_vk_tile_flash_cm = llb_fast_contract_register_kernel(&sc->fc, "r8_vk_tile_flash_cm", (uint32_t)FT_FLASH_HMMA);
  if (sc->vk_tile_gu_dec_pipe != VK_NULL_HANDLE)
    sc->fc_kid_vk_tile_gu_dec = llb_fast_contract_register_kernel(&sc->fc, "r8_vk_tile_gu_dec", (uint32_t)FT_FUSED_GATE_UP);
  if (sc->vk_tile_attn_dec_pipe != VK_NULL_HANDLE)
    sc->fc_kid_vk_tile_attn_dec = llb_fast_contract_register_kernel(&sc->fc, "r8_vk_tile_attn_dec", (uint32_t)FT_DECODE_GEMV);
  if (sc->vk_tile_q8_dec_pipe != VK_NULL_HANDLE)
    sc->fc_kid_vk_tile_q8_dec = llb_fast_contract_register_kernel(&sc->fc, "r8_vk_tile_q8_dec", (uint32_t)FT_DECODE_GEMV);
  if (sc->vk_tile_q8_nr4_pipe != VK_NULL_HANDLE)
    sc->fc_kid_vk_tile_q8_nr4 = llb_fast_contract_register_kernel(&sc->fc, "r8_vk_tile_q8_nr4", (uint32_t)FT_DECODE_GEMV);
  if (sc->vk_tile_q6k_dec_pipe != VK_NULL_HANDLE)
    sc->fc_kid_vk_tile_q6k_dec = llb_fast_contract_register_kernel(&sc->fc, "r8_vk_tile_q6k_dec", (uint32_t)FT_DECODE_GEMV);
  if (sc->vk_tile_ple_dec_pipe != VK_NULL_HANDLE)
    sc->fc_kid_vk_tile_ple_dec = llb_fast_contract_register_kernel(&sc->fc, "r8_vk_tile_ple_dec", (uint32_t)FT_DECODE_GEMV);
  if (sc->vk_tile_ple_proj_pipe != VK_NULL_HANDLE)
    sc->fc_kid_vk_tile_ple_proj = llb_fast_contract_register_kernel(&sc->fc, "r8_vk_tile_ple_proj", (uint32_t)FT_DECODE_GEMV);
  if (sc->vk_tile_q8_gu_pipe != VK_NULL_HANDLE)
    sc->fc_kid_vk_tile_q8_gu = llb_fast_contract_register_kernel(&sc->fc, "r8_vk_tile_q8_gu", (uint32_t)FT_FUSED_GATE_UP);
  if (sc->vk_tile_lm4_dec_pipe != VK_NULL_HANDLE)
    sc->fc_kid_vk_tile_lm4_dec = llb_fast_contract_register_kernel(&sc->fc, "r8_vk_tile_lm4_dec", (uint32_t)FT_DECODE_GEMV);
  if (llb_cg_graph_has_op(&impl->graph, LLB_OP_ATTN_QSA_INDEXER)) {
    for (uint32_t qi = (uint32_t)LLB_FQUANT_D64; qi <= (uint32_t)LLB_FQUANT_D512; qi++) {
      for (uint32_t mb = (uint32_t)LLB_FMB_2_8; mb <= (uint32_t)LLB_FMB_33_PLUS; mb++) {
        (void)llb_fast_contract_register_equivalent(&sc->fc, (uint32_t)LLB_FOP_ATTENTION, qi, mb,
                                                    (uint32_t)LLB_FBACKEND_VULKAN, (uint32_t)FT_DECODE_GEMV);
      }
    }
  }
}

static inline int llb_vk_srv_pipe_dispatch(
    LlbVkRuntime* rt, VkPipeline pipe, const LlbVkR8PC* pc,
    uint32_t gx, uint32_t gy, uint32_t gz, int do_barrier, char* err, size_t cap);

static inline int llb_vk_srv_gguf_cm_ok(uint32_t ty, uint32_t K) {
  if (ty == LLB_TY_Q4_K || ty == LLB_TY_Q6_K) return (K & 255u) == 0u;
  return (ty == LLB_TY_Q8_0 || ty == LLB_TY_BF16 || ty == LLB_TY_F16 || ty == LLB_TY_F32) && ((K & 63u) == 0u);
}

static inline int llb_vk_srv_linear_raw(
    LlbVkServeCtx* sc, const LlbVkTensor* W, uint64_t x_bda, uint64_t y_bda,
    uint32_t M, uint32_t N, uint32_t K, uint32_t x_row_off,
    int do_barrier, char* err, size_t cap) {
  LlbVkRuntime* rt = sc->rt;
  LlbVkR8PC pc;
  memset(&pc, 0, sizeof pc);
  pc.p0 = W->bda; pc.p1 = x_bda; pc.p2 = y_bda;
  pc.u0 = M; pc.u1 = N; pc.u2 = K; pc.u3 = W->ty; pc.u4 = x_row_off;
  uint32_t qid = llb_fast_quant_from_ggml_ty(W->ty);
  if (!sc->exact_mode && !rt->r8.impl->exact_mode && sc->vk_tile_splice_on &&
      M >= 16u && llb_vk_srv_gguf_cm_ok(W->ty, K)) {
    if (N >= 4096u && sc->vk_tile_gguf_cm128_pipe != VK_NULL_HANDLE) {
      int fr = llb_vk_srv_fc_rec(sc, sc->fc_op, qid, M, (uint32_t)FT_HMMA, sc->fc_kid_vk_tile_gguf_cm128);
      if (fr != 0) { snprintf(err, cap, "Vulkan fast-path contract violation on CoopMat GGUF-128 linear"); return fr; }
      pc.u7 = 0u;
      return llb_vk_srv_pipe_dispatch(rt, sc->vk_tile_gguf_cm128_pipe, &pc,
                                      (N + 127u) / 128u, (M + 127u) / 128u, 1u, do_barrier, err, cap);
    }
    if (sc->vk_tile_gguf_cm_pipe != VK_NULL_HANDLE) {
      int fr = llb_vk_srv_fc_rec(sc, sc->fc_op, qid, M, (uint32_t)FT_HMMA, sc->fc_kid_vk_tile_gguf_cm);
      if (fr != 0) { snprintf(err, cap, "Vulkan fast-path contract violation on CoopMat GGUF linear"); return fr; }
      int small_n = (N <= 512u && M >= 32u) ? 1 : 0;
      pc.u7 = (uint32_t)small_n;
      return llb_vk_srv_pipe_dispatch(rt, sc->vk_tile_gguf_cm_pipe, &pc,
                                      (N + 63u) / 64u, small_n ? ((M + 31u) / 32u) : ((M + 63u) / 64u), 1u, do_barrier, err, cap);
    }
  }
  if (!sc->exact_mode && !rt->r8.impl->exact_mode && M >= 2u && (K & 31u) == 0u) {
    if (W->ty == LLB_TY_Q4_K && (K & 255u) == 0u && rt->r8.impl->pipes[LLB_VKR8_LINEAR_Q4K_TILED]) {
      int fr = llb_vk_srv_fc_rec(sc, sc->fc_op, qid, M, (uint32_t)FT_HMMA, sc->fc_kid_r8[LLB_VKR8_LINEAR_Q4K_TILED]);
      if (fr != 0) { snprintf(err, cap, "Vulkan fast-path contract violation on Q4_K tiled linear"); return fr; }
      return llb_vk_r8_dispatch(rt, LLB_VKR8_LINEAR_Q4K_TILED, &pc,
                                (N + 63u) / 64u, (M + 31u) / 32u, 1u, do_barrier, err, cap);
    }
    if (W->ty != LLB_TY_Q4_K && rt->r8.impl->pipes[LLB_VKR8_LINEAR_Q8_Q6_TILED]) {
      int fr = llb_vk_srv_fc_rec(sc, sc->fc_op, qid, M, (uint32_t)FT_HMMA, sc->fc_kid_r8[LLB_VKR8_LINEAR_Q8_Q6_TILED]);
      if (fr != 0) { snprintf(err, cap, "Vulkan fast-path contract violation on tiled linear"); return fr; }
      if (M >= 48u && N >= 512u) {
        pc.u7 = 1u;
        return llb_vk_r8_dispatch(rt, LLB_VKR8_LINEAR_Q8_Q6_TILED, &pc,
                                  (N + 63u) / 64u, (M + 63u) / 64u, 1u, do_barrier, err, cap);
      }
      if (M < 16u || N < 512u) {
        pc.u7 = 2u;
        return llb_vk_r8_dispatch(rt, LLB_VKR8_LINEAR_Q8_Q6_TILED, &pc,
                                  (N + 63u) / 64u, (M + 15u) / 16u, 1u, do_barrier, err, cap);
      }
      return llb_vk_r8_dispatch(rt, LLB_VKR8_LINEAR_Q8_Q6_TILED, &pc,
                                (N + 63u) / 64u, (M + 31u) / 32u, 1u, do_barrier, err, cap);
    }
  }
  int use_q8_nr1 = (!sc->exact_mode && !rt->r8.impl->exact_mode && sc->vk_tile_splice_on &&
                    sc->vk_tile_q8_dec_pipe != VK_NULL_HANDLE && M == 1u && W->ty == LLB_TY_Q8_0 &&
                    (do_barrier || K != (uint32_t)rt->meta.hp.n_embd) && N <= 4096u &&
                    rt->has_subgroup_arith && rt->has_subgroup_shuffle && rt->subgroup_size == 32u && (K & 31u) == 0u);
  int use_q8_nr4 = (!use_q8_nr1 && !sc->exact_mode && !rt->r8.impl->exact_mode && sc->vk_tile_splice_on &&
                    sc->vk_tile_q8_nr4_pipe != VK_NULL_HANDLE && M == 1u && W->ty == LLB_TY_Q8_0 &&
                    rt->has_subgroup_arith && rt->has_subgroup_shuffle && rt->subgroup_size == 32u && (K & 31u) == 0u);
  int use_q6k_tile = (!sc->exact_mode && !rt->r8.impl->exact_mode && sc->vk_tile_splice_on &&
                      sc->vk_tile_q6k_dec_pipe != VK_NULL_HANDLE && M == 1u && W->ty == LLB_TY_Q6_K &&
                      rt->has_subgroup_arith && rt->has_subgroup_shuffle && rt->subgroup_size == 32u && (K & 255u) == 0u);
  uint32_t dec_kid = use_q8_nr1 ? sc->fc_kid_vk_tile_q8_dec : (use_q8_nr4 ? sc->fc_kid_vk_tile_q8_nr4 : (use_q6k_tile ? sc->fc_kid_vk_tile_q6k_dec : sc->fc_kid_r8[LLB_VKR8_LINEAR_GGUF_DECODE]));
  int fr = llb_vk_srv_fc_rec(sc, sc->fc_op, qid, M, (uint32_t)FT_DECODE_GEMV, dec_kid);
  if (fr != 0) {
    snprintf(err, cap, "Vulkan fast-path contract violation: missing tiled linear pipeline (ty=%u M=%u N=%u K=%u)",
             W->ty, M, N, K);
    return fr;
  }
  if (use_q8_nr1) {
    return llb_vk_srv_pipe_dispatch(rt, sc->vk_tile_q8_dec_pipe, &pc, (N + 3u) / 4u, 1u, 1u, do_barrier, err, cap);
  }
  if (use_q8_nr4) {
    return llb_vk_srv_pipe_dispatch(rt, sc->vk_tile_q8_nr4_pipe, &pc, (N + 15u) / 16u, 1u, 1u, do_barrier, err, cap);
  }
  if (use_q6k_tile) {
    return llb_vk_srv_pipe_dispatch(rt, sc->vk_tile_q6k_dec_pipe, &pc, (N + 15u) / 16u, 1u, 1u, do_barrier, err, cap);
  }
  if (!sc->exact_mode && !rt->r8.impl->exact_mode && M == 1u &&
      rt->has_subgroup_arith && rt->has_subgroup_shuffle && rt->subgroup_size == 32u &&
      (W->ty == LLB_TY_Q8_0 || W->ty == LLB_TY_Q4_K || W->ty == LLB_TY_Q6_K) && (K & 31u) == 0u) {
    if (W->ty == LLB_TY_Q4_K && N <= 512u) {
      if ((K & 255u) == 0u) {
        pc.u6 = 3u;
        return llb_vk_r8_dispatch(rt, LLB_VKR8_LINEAR_GGUF_DECODE, &pc,
                                  (N + 3u) / 4u, M, 1u, do_barrier, err, cap);
      }
      return llb_vk_r8_dispatch(rt, LLB_VKR8_LINEAR_GGUF_DECODE, &pc,
                                (N + 7u) / 8u, M, 1u, do_barrier, err, cap);
    }
    pc.u6 = 1u;
    return llb_vk_r8_dispatch(rt, LLB_VKR8_LINEAR_GGUF_DECODE, &pc,
                              (N + 15u) / 16u, M, 1u, do_barrier, err, cap);
  }
  return llb_vk_r8_dispatch(rt, LLB_VKR8_LINEAR_GGUF_DECODE, &pc,
                            (N + 7u) / 8u, M, 1u, do_barrier, err, cap);
}

static inline int llb_vk_srv_bda_hc_mix(
    LlbVkServeCtx* sc, uint64_t res_hc, uint64_t blk_out, uint64_t prev_inj, int do_comb,
    uint64_t norm_w, const LlbVkTensor* w_di, const LlbVkTensor* w_up,
    uint64_t out_mixed, uint64_t out_inj, uint32_t M, char* err, size_t cap) {
  LlbVkRuntime* rt = sc->rt; const LlbVkR8Impl* impl = rt->r8.impl;
  uint32_t D = (uint32_t)rt->meta.hp.n_embd, hc = impl->hc_streams, hcd = hc * D, lr = impl->hc_low_rank, di_st = out_inj ? (lr + hc) : lr;
  LlbVkR8PC pc; memset(&pc, 0, sizeof pc);
  pc.p0 = res_hc; pc.p1 = blk_out; pc.p2 = prev_inj; pc.p3 = norm_w; pc.p4 = sc->d_hc_xn.bda;
  pc.u0 = (uint32_t)do_comb; pc.u1 = M; pc.u2 = hc; pc.u3 = D; pc.u4 = norm_w ? 1u : 0u; pc.f0 = rt->meta.hp.rms_eps;
  if (llb_vk_r8_dispatch(rt, LLB_VKR8_HC4_OPS, &pc, M * hc, 1u, 1u, 1, err, cap) != 0) return -1;
  if (llb_vk_srv_linear_raw(sc, w_di, sc->d_hc_xn.bda, sc->d_hc_di.bda, M, di_st, hcd, 0u, 1, err, cap) != 0) return -1;
  memset(&pc, 0, sizeof pc); pc.p0 = sc->d_hc_di.bda; pc.p1 = sc->d_hc_lo.bda; pc.p2 = out_inj;
  pc.u0 = di_st; pc.u1 = M; pc.u2 = lr; pc.u3 = hc; pc.u4 = out_inj ? 1u : 0u; pc.u7 = 2u;
  if (llb_vk_r8_dispatch(rt, LLB_VKR8_HC4_OPS, &pc, M, 1u, 1u, 1, err, cap) != 0) return -1;
  if (llb_vk_srv_linear_raw(sc, w_up, sc->d_hc_lo.bda, sc->d_hc_up.bda, M, hcd, lr, 0u, 1, err, cap) != 0) return -1;
  memset(&pc, 0, sizeof pc); pc.p0 = sc->d_hc_xn.bda; pc.p1 = sc->d_hc_up.bda; pc.p2 = out_mixed;
  pc.u0 = M; pc.u1 = hc; pc.u2 = D; pc.u7 = 3u;
  return llb_vk_r8_dispatch(rt, LLB_VKR8_HC4_OPS, &pc, (D + 255u) / 256u, M, 1u, 1, err, cap);
}

static inline int llb_vk_srv_bda_attn_res(
    LlbVkServeCtx* sc, const uint64_t* st, uint32_t S, uint64_t qbase, uint64_t dst, uint32_t nq,
    uint64_t nw0, uint64_t nw1, uint64_t nw2, uint32_t M, char* err, size_t cap) {
  LlbVkR8Args a; memset(&a, 0, sizeof a);
  for (uint32_t s = 0; s < S && s < 8u; s++) a.ptrs[s] = st[s];
  a.ptrs[8] = qbase; a.ptrs[9] = dst; a.ptrs[10] = nw0; a.ptrs[11] = nw1; a.ptrs[12] = nw2;
  a.u[0] = S; a.u[1] = nq; a.u[2] = M; a.u[3] = (uint32_t)sc->rt->meta.hp.n_embd; a.f[0] = sc->rt->meta.hp.rms_eps;
  LlbVkR8PC pc; memset(&pc, 0, sizeof pc); pc.p0 = llb_vk_r8_push_args(sc->rt, &a);
  return llb_vk_r8_dispatch(sc->rt, LLB_VKR8_ATTNRES_LOOP, &pc, M, 1u, 1u, 1, err, cap);
}

static inline int llb_vk_srv_bda_loop_ctrl(
    LlbVkServeCtx* sc, uint64_t cur, uint64_t msg, uint64_t wd, uint64_t wg, uint64_t wf,
    uint64_t dst, uint32_t M, char* err, size_t cap) {
  LlbVkRuntime* rt = sc->rt; uint32_t D = (uint32_t)rt->meta.hp.n_embd;
  uint32_t rank = rt->r8.impl->graph.loop_gate_rank ? rt->r8.impl->graph.loop_gate_rank : 64u;
  LlbVkR8PC pc; memset(&pc, 0, sizeof pc);
  pc.p0 = cur; pc.p1 = msg; pc.p2 = sc->d_ctrl_cat.bda; pc.u0 = M; pc.u1 = D; pc.u7 = 1u;
  if (llb_vk_r8_dispatch(rt, LLB_VKR8_ATTNRES_LOOP, &pc, M, 1u, 1u, 1, err, cap) != 0) return -1;
  memset(&pc, 0, sizeof pc); pc.p0 = sc->d_ctrl_cat.bda; pc.p1 = wd; pc.p2 = sc->d_ctrl_g.bda; pc.u0 = M; pc.u1 = 2u * D; pc.u2 = rank; pc.u7 = 2u;
  if (llb_vk_r8_dispatch(rt, LLB_VKR8_ATTNRES_LOOP, &pc, rank, M, 1u, 1, err, cap) != 0) return -1;
  memset(&pc, 0, sizeof pc); pc.p0 = cur; pc.p1 = msg; pc.p2 = sc->d_ctrl_g.bda; pc.p3 = wg; pc.p4 = wf; pc.p5 = dst;
  pc.u0 = M; pc.u1 = D; pc.u2 = rank; pc.u7 = 3u;
  return llb_vk_r8_dispatch(rt, LLB_VKR8_ATTNRES_LOOP, &pc, (D + 255u) / 256u, M, 1u, 1, err, cap);
}

static inline int llb_vk_srv_bda_sconv_post(
    LlbVkServeCtx* sc, uint64_t src, uint64_t cw, uint64_t sconv_bda, uint32_t ch_off,
    uint64_t dst, uint32_t M, uint32_t v, uint32_t add_res, char* err, size_t cap) {
  LlbVkRuntime* rt = sc->rt; uint32_t D = (uint32_t)rt->meta.hp.n_embd;
  LlbVkR8Args a; memset(&a, 0, sizeof a);
  a.ptrs[0] = src; a.ptrs[1] = cw; a.ptrs[2] = sconv_bda;
  a.ptrs[3] = sc->d_tok_bank.bda; a.ptrs[4] = sc->d_tok_tptr.bda; a.ptrs[5] = sc->d_tok_tstep.bda; a.ptrs[6] = dst;
  a.u[0] = M; a.u[1] = v; a.u[2] = rt->r8.impl->graph.n_logical_visits; a.u[3] = D; a.u[4] = sc->sc_ch_per_visit; a.u[5] = ch_off; a.u[6] = add_res;
  LlbVkR8PC pc; memset(&pc, 0, sizeof pc); pc.p0 = llb_vk_r8_push_args(rt, &a); pc.u7 = 1u;
  return llb_vk_r8_dispatch(rt, LLB_VKR8_SHORTCONV4_RELPOS, &pc, (D + 127u) / 128u, 1u, 1u, 1, err, cap);
}

static inline int llb_vk_srv_euq64_selected(
    const LlbVkServeEuq64* fused, uint32_t visit, uint32_t M, uint32_t width, uint32_t row_width,
    const LlbVkR8Weight* weight, const LlbVkRuntime* rt) {
  if (!fused->pipe || M != 1u || (width != 128u && width != 256u) ||
      row_width == 0u || row_width % 64u || weight->euq.k_in != row_width ||
      !weight->euq.ty || weight->euq.group_size != 64u || rt->r8.euq_group_size != 64)
    return 0;
  size_t digit = visit / 4u;
  if (digit >= strlen(fused->visit_mask)) return 0;
  char c = fused->visit_mask[digit];
  unsigned bits = (unsigned)(c <= '9' ? c - '0' : c - 'a' + 10);
  return (bits & (1u << (visit % 4u))) != 0u;
}

static inline int llb_vk_srv_euq64_dispatch(
    LlbVkRuntime* rt, VkPipeline pipe, const LlbVkR8PC* pc, uint32_t heads, char* err, size_t cap) {
  if (!rt->cmd_open && llb_vk_cmd_begin(rt, err, cap) != 0) return -1;
  rt->vk.CmdBindPipeline(rt->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
  rt->vk.CmdPushConstants(rt->cmd, rt->r8.impl->bda_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u,
                          (uint32_t)sizeof(*pc), pc);
  rt->vk.CmdDispatch(rt->cmd, heads, 1u, 1u);
  llb_vk_r8_barrier(rt);
  return 0;
}

static inline int llb_vk_srv_pipe_dispatch(
    LlbVkRuntime* rt, VkPipeline pipe, const LlbVkR8PC* pc,
    uint32_t gx, uint32_t gy, uint32_t gz, int do_barrier, char* err, size_t cap) {
  if (gx == 0u || gy == 0u || gz == 0u) return 0;
  if (!rt->cmd_open && llb_vk_cmd_begin(rt, err, cap) != 0) return -1;
  rt->vk.CmdBindPipeline(rt->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
  rt->vk.CmdPushConstants(rt->cmd, rt->r8.impl->bda_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u,
                          (uint32_t)sizeof(*pc), pc);
  rt->vk.CmdDispatch(rt->cmd, gx, gy, gz);
  if (do_barrier) llb_vk_r8_barrier(rt);
  return 0;
}

static inline int llb_vk_srv_euq_cm_ready(const LlbVkServeCtx* sc, uint32_t M, uint32_t K, uint32_t G) {
  return (!sc->exact_mode && !sc->rt->r8.impl->exact_mode && sc->vk_tile_splice_on &&
          M >= 16u && (K & 63u) == 0u && (G == 64u || G == 128u) &&
          sc->vk_tile_euq_cm_pipe != VK_NULL_HANDLE && sc->vk_tile_euq_cm64_pipe != VK_NULL_HANDLE);
}

static inline int llb_vk_srv_moe_cm_ready(const LlbVkServeCtx* sc, uint32_t M, uint32_t K, uint32_t G, uint32_t E, uint32_t KU) {
  return (!sc->exact_mode && !sc->rt->r8.impl->exact_mode && sc->vk_tile_splice_on &&
          M >= 16u && E <= 512u && M * KU <= 4096u &&
          sc->rt->r8.impl->pipes[LLB_VKR8_MOE_GROUP_SORT] != VK_NULL_HANDLE &&
          sc->vk_tile_moe_cm_pipe != VK_NULL_HANDLE &&
          (K & 63u) == 0u && (G == 64u || G == 128u));
}

static inline int llb_vk_srv_fwht(
    LlbVkServeCtx* sc, uint64_t x_bda, uint32_t M, uint32_t K, uint32_t x_row_off,
    int use_f16, int do_barrier, char* err, size_t cap) {
  sc->xq8_is_f16 = use_f16 ? 1 : 0;
  return use_f16 ? llb_vk_r8_fwht_f16(sc->rt, x_bda, M, K, x_row_off, do_barrier, err, cap)
                 : llb_vk_r8_fwht_q8(sc->rt, x_bda, M, K, x_row_off, do_barrier, err, cap);
}

static inline int llb_vk_srv_fwht_act(
    LlbVkServeCtx* sc, uint64_t g_bda, uint64_t u_bda, uint32_t act_k,
    uint32_t M, uint32_t K, int use_f16, int do_barrier, char* err, size_t cap) {
  sc->xq8_is_f16 = use_f16 ? 1 : 0;
  return use_f16 ? llb_vk_r8_fwht_act_f16(sc->rt, g_bda, u_bda, act_k, M, K, do_barrier, err, cap)
                 : llb_vk_r8_fwht_act_q8(sc->rt, g_bda, u_bda, act_k, M, K, do_barrier, err, cap);
}

static inline int llb_vk_srv_linear_w_xq8(
    LlbVkServeCtx* sc, const LlbVkR8Weight* W, uint64_t x_bda, uint64_t x_q8_bda, uint64_t y_bda,
    uint32_t M, uint32_t N, uint32_t K, uint32_t x_row_off,
    int do_barrier, char* err, size_t cap) {
  LlbVkRuntime* rt = sc->rt;
  if (W->euq.ty == 0u) {
    return llb_vk_srv_linear_raw(sc, &W->raw, x_bda, y_bda, M, N, K, x_row_off, do_barrier, err, cap);
  }
  LlbVkR8PC pc;
  memset(&pc, 0, sizeof pc);
  pc.p0 = W->p0_bda; pc.p1 = W->p1_bda; pc.p2 = W->p2_bda;
  pc.p3 = x_q8_bda ? x_q8_bda : rt->r8.impl->d_x_euq_q8.bda;
  pc.p4 = y_bda;
  pc.u0 = M; pc.u1 = N; pc.u2 = K; pc.u3 = W->euq.group_size;

  int dec_pid = LLB_VKR8_EUQ_H4_DECODE, til_pid = LLB_VKR8_EUQ_H4_TILED, sm_i = 0;
  if (W->euq.ty == LLB_TY_EUQ_LM4)       { dec_pid = LLB_VKR8_EUQ_LM4_DECODE;  til_pid = LLB_VKR8_EUQ_LM4_TILED;  sm_i = 2; }
  else if (W->euq.ty == LLB_TY_EUQ_Q3H)  { dec_pid = LLB_VKR8_EUQ_Q3H_DECODE;  til_pid = LLB_VKR8_EUQ_Q3H_TILED;  sm_i = 1; }
  else if (W->euq.ty == LLB_TY_EUQ_Q25H) { dec_pid = LLB_VKR8_EUQ_Q25H_DECODE; til_pid = LLB_VKR8_EUQ_Q25H_TILED; sm_i = 3; }
  uint32_t qid = llb_fast_quant_from_ggml_ty(W->euq.ty);

  if (!sc->exact_mode && sc->vk_tile_splice_on &&
      M >= 16u && (K & 63u) == 0u && (W->euq.group_size == 64u || W->euq.group_size == 128u)) {
    if (N < 4096u && sc->vk_tile_euq_cm64_pipe != VK_NULL_HANDLE) {
      int fr = llb_vk_srv_fc_rec(sc, sc->fc_op, qid, M, (uint32_t)FT_IMMA, sc->fc_kid_vk_tile_euq_cm64);
      if (fr != 0) { snprintf(err, cap, "Vulkan fast-path contract violation on CoopMat EUQ-64 linear"); return fr; }
      pc.u4 = W->euq.ty; pc.u5 = (x_q8_bda == 0ull && sc->xq8_is_f16) ? 1u : 0u; pc.u7 = 0u;
      return llb_vk_srv_pipe_dispatch(rt, sc->vk_tile_euq_cm64_pipe, &pc,
                                      (N + 127u) / 128u, (M + 63u) / 64u, 1u, do_barrier, err, cap);
    }
    if (sc->vk_tile_euq_cm_pipe != VK_NULL_HANDLE) {
      int fr = llb_vk_srv_fc_rec(sc, sc->fc_op, qid, M, (uint32_t)FT_IMMA, sc->fc_kid_vk_tile_euq_cm);
      if (fr != 0) { snprintf(err, cap, "Vulkan fast-path contract violation on CoopMat EUQ linear"); return fr; }
      pc.u4 = W->euq.ty; pc.u5 = (x_q8_bda == 0ull && sc->xq8_is_f16) ? 1u : 0u; pc.u7 = 0u;
      return llb_vk_srv_pipe_dispatch(rt, sc->vk_tile_euq_cm_pipe, &pc,
                                      (N + 127u) / 128u, (M + 127u) / 128u, 1u, do_barrier, err, cap);
    }
  }
  if (!sc->exact_mode && M >= 9u && rt->r8.impl->pipes[til_pid] != VK_NULL_HANDLE) {
    int fr = llb_vk_srv_fc_rec(sc, sc->fc_op, qid, M, (uint32_t)FT_IMMA, sc->fc_kid_r8[til_pid]);
    if (fr != 0) { snprintf(err, cap, "Vulkan fast-path contract violation on EUQ tiled"); return fr; }
    if (M >= 48u) {
      pc.u7 = 1u;
      return llb_vk_r8_dispatch(rt, til_pid, &pc, (N + 63u) / 64u, (M + 63u) / 64u, 1u, do_barrier, err, cap);
    }
    return llb_vk_r8_dispatch(rt, til_pid, &pc, (N + 63u) / 64u, (M + 31u) / 32u, 1u, do_barrier, err, cap);
  }
  if (!sc->exact_mode && M >= 2u && M <= 8u && rt->r8.impl->pipes[dec_pid] != VK_NULL_HANDLE) {
    int fr = llb_vk_srv_fc_rec(sc, sc->fc_op, qid, M, (uint32_t)FT_SMALL_M, sc->fc_kid_euq_sm[sm_i]);
    if (fr != 0) { snprintf(err, cap, "Vulkan fast-path contract violation on EUQ small-M"); return fr; }
    pc.u6 = 1u;
    return llb_vk_r8_dispatch(rt, dec_pid, &pc, (N + 15u) / 16u, (M + 7u) / 8u, 1u, do_barrier, err, cap);
  }
  int use_lm4_tile = (!sc->exact_mode && !rt->r8.impl->exact_mode && sc->vk_tile_splice_on && sc->vk_tile_lm4_dec_pipe != VK_NULL_HANDLE &&
                      M == 1u && W->euq.ty == LLB_TY_EUQ_LM4 && (K & 63u) == 0u &&
                      rt->has_subgroup_shuffle && rt->subgroup_size == 32u);
  int fr = llb_vk_srv_fc_rec(sc, sc->fc_op, qid, M, (uint32_t)FT_DECODE_GEMV,
                             use_lm4_tile ? sc->fc_kid_vk_tile_lm4_dec : sc->fc_kid_r8[dec_pid]);
  if (fr != 0) {
    snprintf(err, cap, "Vulkan fast-path contract violation: missing EUQ tiled pipeline (ty=%u M=%u)", W->euq.ty, M);
    return fr;
  }
  if (use_lm4_tile) {
    return llb_vk_srv_pipe_dispatch(rt, sc->vk_tile_lm4_dec_pipe, &pc, (N + 15u) / 16u, 1u, 1u, do_barrier, err, cap);
  }
  pc.u6 = 1u;
  return llb_vk_r8_dispatch(rt, dec_pid, &pc, (N + 15u) / 16u, (M + 7u) / 8u, 1u, do_barrier, err, cap);
}

static inline int llb_vk_srv_linear_w(
    LlbVkServeCtx* sc, const LlbVkR8Weight* W, uint64_t x_bda, uint64_t y_bda,
    uint32_t M, uint32_t N, uint32_t K, uint32_t x_row_off,
    int do_barrier, char* err, size_t cap) {
  return llb_vk_srv_linear_w_xq8(sc, W, x_bda, 0ull, y_bda, M, N, K, x_row_off, do_barrier, err, cap);
}

static inline int llb_vk_srv_bda_run_attn(
    LlbVkServeCtx* sc, const LlbVkR8Layer* L, const LlbLayerOpSpec* LS,
    uint32_t v_idx, int kv_layer_idx, uint64_t in_q, uint64_t in_k, uint64_t in_v,
    uint32_t M, int max_pos, int kv_only, uint64_t kv_pool_bda, uint64_t kv_bpb,
    uint32_t kv_k_off, uint32_t kv_v_off, uint32_t kv_row_b,
    uint64_t spec_kv_bda, uint32_t sp0, uint32_t scap, int skip_sc, int pre_xq8_ready, char* err, size_t cap) {
  LlbVkRuntime* rt = sc->rt; LlbVkR8Impl* impl = rt->r8.impl; const LlbCgHParams* hp = &rt->meta.hp;
  uint32_t D = (uint32_t)hp->n_embd, H = (uint32_t)hp->n_head, HD = L->hd, NKV_H = L->n_kv, NQ = H * HD, NKV = NKV_H * HD, af = LS->attn_flags;
  const LlbLayerOpSpec* KLS = (LS->kv_donor_layer >= 0) ? &impl->graph.layers[LS->kv_donor_layer] : LS;
  int shared = ((LS->kv_donor_layer >= 0 || skip_sc == 2) && scap == 0u), k_eq_v = ((af | KLS->attn_flags) & LLB_ATTN_FLAG_K_EQ_V) != 0u;
  int inter_qg = (af & LLB_ATTN_FLAG_OUT_GATE_INTERLEAVED_Q) != 0u, sep_gate = ((af & LLB_ATTN_FLAG_OUT_GATE_SIGMOID_PRE_O) && !inter_qg && llb_vk_r8_has_w(&L->wgate));
  int has_rel = (af & LLB_ATTN_FLAG_RELPOS_SINK) != 0u, has_sc4 = (af & (LLB_ATTN_FLAG_SHORTCONV4_SWA | LLB_ATTN_FLAG_SHORTCONV4_GLOBAL)) != 0u;
  int is_swa = (af & LLB_ATTN_FLAG_IS_SWA) != 0u, has_gate = (inter_qg || sep_gate), has_dyn = (!is_swa && has_sc4 && skip_sc != 1 && llb_vk_r8_has_w(&L->kd_proj));

  // 1. Unified Q/K/V (+ Gate/Rel/Sink/DynConv) projections with automatic FWHT input reuse
  uint16_t pq_qkv = llb_vk_prof_beg(sc);
  uint64_t q_dst = inter_qg ? impl->d_q_or_qkv.bda : rt->d_q.bda, fwht_x = pre_xq8_ready ? rt->d_x.bda : 0ull;
  struct { const LlbVkR8Weight* w; uint64_t x, y; uint32_t n; int on; } projs[8] = {
    { &L->wq,      in_q, q_dst,           inter_qg ? 2u * NQ : NQ,          !kv_only },
    { &L->wgate,   in_q, rt->d_gate.bda,  NQ,                               !kv_only && sep_gate },
    { &L->wr,      in_q, sc->d_rel_r.bda, H * (uint32_t)impl->ex.d_rel,     !kv_only && has_rel },
    { &L->ws,      in_q, sc->d_sinks.bda, H,                                !kv_only && has_rel },
    { &L->wk,      in_k, rt->d_k.bda,     NKV,                              !shared },
    { &L->kd_proj, in_k, sc->d_k_dyn.bda, NKV_H * 4u,                       !shared && has_dyn },
    { &L->wv,      in_v, rt->d_v.bda,     NKV,                              !shared && !k_eq_v && llb_vk_r8_has_w(&L->wv) },
    { &L->vd_proj, in_v, sc->d_v_dyn.bda, NKV_H * 4u,                       !shared && !k_eq_v && has_dyn && llb_vk_r8_has_w(&L->vd_proj) },
  };
  for (int pi = 0; pi < 8; pi++) {
    if (!projs[pi].on) continue;
    if (projs[pi].w->euq.ty && projs[pi].x != fwht_x) {
      if (fwht_x) llb_vk_r8_barrier(rt);
      int f16_ok = llb_vk_srv_euq_cm_ready(sc, M, D, projs[pi].w->euq.group_size);
      for (int pj = pi; pj < 8 && f16_ok; pj++) {
        if (projs[pj].on && projs[pj].w->euq.ty && projs[pj].x == projs[pi].x &&
            !llb_vk_srv_euq_cm_ready(sc, M, D, projs[pj].w->euq.group_size)) f16_ok = 0;
      }
      if ((af & LLB_ATTN_FLAG_QSA_SPARSE) && L->idx_k.euq.ty && !llb_vk_srv_euq_cm_ready(sc, M, D, L->idx_k.euq.group_size)) f16_ok = 0;
      if (llb_vk_srv_fwht(sc, projs[pi].x, M, D, 0u, f16_ok, 1, err, cap) != 0) return -1;
      fwht_x = projs[pi].x;
    }
    if (llb_vk_srv_linear_w(sc, projs[pi].w, projs[pi].x, projs[pi].y, M, projs[pi].n, D, 0u, 0, err, cap) != 0) return -1;
  }
  llb_vk_r8_barrier(rt);
  if (af & LLB_ATTN_FLAG_QKV_BIAS) {
    const LlbVkTensor* bs[3] = { &L->bq, &L->bk, &L->bv }; uint64_t ds[3] = { rt->d_q.bda, rt->d_k.bda, rt->d_v.bda }; uint32_t ns[3] = { NQ, NKV, NKV };
    int any = 0;
    for (int bi = 0; bi < 3; bi++) if (bs[bi]->buf && !(bi == 0 && kv_only) && !(bi > 0 && shared)) {
      LlbVkR8PC pc; memset(&pc, 0, sizeof pc); pc.p1 = bs[bi]->bda; pc.p2 = ds[bi]; pc.u0 = M; pc.u1 = ns[bi]; pc.u2 = 2u;
      if (llb_vk_r8_dispatch(rt, LLB_VKR8_RMSNORM_RES, &pc, (ns[bi] + 127u) / 128u, M, 1u, 0, err, cap) != 0) return -1;
      any = 1;
    }
    if (any) llb_vk_r8_barrier(rt);
  }
  llb_vk_prof_end(sc, pq_qkv, LLB_VK_PROF_QKV);

  // 2. Post-QKV + Paged-16 KV Write
  uint16_t pq_kvw = llb_vk_prof_beg(sc);
  uint32_t rdim = (af & LLB_ATTN_FLAG_ROPE_PARTIAL) ? impl->rope_dim : HD;
  float theta = (is_swa && hp->rope_theta_swa > 0.0f) ? hp->rope_theta_swa : (hp->rope_theta > 0.0f ? hp->rope_theta : 10000.0f);
  int neox = (rt->spec.rope_style == 1 || (af & (LLB_ATTN_FLAG_TOP_ROPE_FREQS | LLB_ATTN_FLAG_ROPE_PARTIAL))) ? 1 : 0;
  uint64_t rf_bda = ((af & LLB_ATTN_FLAG_TOP_ROPE_FREQS) && impl->d_rope_inv_freq.buf) ? impl->d_rope_inv_freq.bda : 0ull;
  if (has_rel || has_sc4) {
    uint32_t rext = impl->graph.rel_bias_extent ? impl->graph.rel_bias_extent : 1024u;
    LlbVkR8Args a; memset(&a, 0, sizeof a);
    a.ptrs[0] = rt->d_q.bda; a.ptrs[1] = L->q_clip.bda; a.ptrs[2] = rt->d_k.bda; a.ptrs[3] = rt->d_v.bda;
    a.ptrs[4] = L->k_conv.bda; a.ptrs[5] = L->v_conv.bda; a.ptrs[6] = has_dyn ? sc->d_k_dyn.bda : 0ull; a.ptrs[7] = has_dyn ? sc->d_v_dyn.bda : 0ull;
    a.ptrs[8] = sc->d_rel_r.bda; a.ptrs[9] = L->rel_clip.bda; a.ptrs[10] = L->d_rel_bias.bda; a.ptrs[11] = sc->d_rel_tbl.bda;
    a.ptrs[12] = skip_sc ? 0ull : sc->d_sconv_banks.bda; a.ptrs[13] = (scap > 0u) ? spec_kv_bda : kv_pool_bda;
    a.ptrs[14] = sc->d_page_table.bda; a.ptrs[15] = sc->d_tok_meta.bda; a.ptrs[16] = sc->d_tok_bank.bda;
    a.ptrs[17] = sc->d_tok_tptr.bda; a.ptrs[18] = sc->d_tok_tstep.bda; a.ptrs[19] = kv_bpb;
    a.u[0] = M; a.u[1] = v_idx; a.u[2] = impl->graph.n_logical_visits; a.u[3] = (uint32_t)is_swa | ((scap > 0u ? 1u : 0u) << 1u);
    a.u[4] = H; a.u[5] = NKV_H; a.u[6] = HD; a.u[7] = (uint32_t)impl->ex.d_rel; a.u[8] = rext;
    a.u[9] = (L->q_clip_n & 0xFFFFu) | ((L->rel_clip_n & 0xFFFFu) << 16u);
    a.u[10] = ((uint32_t)sc->max_pages & 0xFFFFu) | (((uint32_t)sc->geom.kv_fmt & 1u) << 16u);
    a.u[11] = sc->sc_ch_per_visit; a.u[12] = (uint32_t)impl->ex.log_scale_floor;
    a.u[13] = kv_k_off; a.u[14] = kv_v_off; a.u[15] = (sp0 & 0xFFFFu) | ((scap & 0xFFFFu) << 16u);
    a.f[0] = impl->ex.qk_clip; a.f[1] = impl->ex.rel_clip; a.f[2] = impl->ex.log_scale_alpha;
    LlbVkR8PC pc; memset(&pc, 0, sizeof pc); pc.p0 = llb_vk_r8_push_args(rt, &a); pc.u6 = (M > 1u) ? 1u : 0u;
    if (llb_vk_r8_dispatch(rt, LLB_VKR8_SHORTCONV4_RELPOS, &pc, 2u * H + 2u * NKV_H, (M > 1u) ? M : 1u, 1u, 1, err, cap) != 0) return -1;
  } else {
    int use_rope = (rt->spec.rope_style == 2) ? 0 : (rt->spec.rope_swa_only ? is_swa : 1);
    int v_unw = ((af & LLB_ATTN_FLAG_V_UNWEIGHTED_NORM) || LS->norm_topo == LLB_NORM_POST3_SCALE) ? 1 : 0;
    uint32_t fl = (use_rope ? 1u : 0u) | (neox ? 2u : 0u) | ((af & LLB_ATTN_FLAG_QK_NORM) ? 4u : 0u) | (inter_qg ? 8u : 0u) |
                  (k_eq_v ? 16u : 0u) | (v_unw ? 32u : 0u) | ((!shared) ? 64u : 0u) | ((scap > 0u) ? 128u : 0u);
    LlbVkR8Args a; memset(&a, 0, sizeof a);
    a.ptrs[0] = q_dst; a.ptrs[1] = rt->d_q.bda; a.ptrs[2] = rt->d_gate.bda; a.ptrs[3] = rt->d_k.bda; a.ptrs[4] = k_eq_v ? 0ull : rt->d_v.bda;
    a.ptrs[5] = L->attn_q_norm.bda; a.ptrs[6] = L->attn_k_norm.bda; a.ptrs[7] = rf_bda;
    a.ptrs[8] = kv_pool_bda; a.ptrs[9] = sc->d_page_table.bda; a.ptrs[10] = sc->d_tok_meta.bda; a.ptrs[11] = spec_kv_bda;
    a.u[0] = M; a.u[1] = H; a.u[2] = NKV_H; a.u[3] = HD; a.u[4] = rdim; a.u[5] = (uint32_t)sc->max_pages; a.u[6] = (uint32_t)sc->geom.kv_fmt; a.u[7] = fl;
    a.u[8] = (uint32_t)kv_bpb; a.u[9] = (uint32_t)(kv_bpb >> 32u); a.u[10] = kv_k_off; a.u[11] = kv_v_off; a.u[12] = kv_row_b; a.u[13] = sp0; a.u[14] = scap;
    a.f[0] = theta; a.f[1] = hp->rms_eps;
    LlbVkR8PC pc; memset(&pc, 0, sizeof pc); pc.p0 = llb_vk_r8_push_args(rt, &a);
    if (llb_vk_r8_dispatch(rt, LLB_VKR8_PAGED_KV_WRITE, &pc, H + NKV_H, M, 1u, 1, err, cap) != 0) return -1;
  }

  // 3. Optional QSA Sparse Indexer (OP_ATTN_QSA_INDEXER)
  int use_qsa = 0; uint32_t kpool = impl->graph.qsa_compress_ratio ? impl->graph.qsa_compress_ratio : 4u;
  uint32_t topk_tokens = impl->graph.qsa_top_k ? impl->graph.qsa_top_k : 2048u;
  if ((af & LLB_ATTN_FLAG_QSA_SPARSE) && kv_layer_idx >= 0 && kv_layer_idx < sc->n_qsa_layers &&
      sc->d_idx_raw && sc->d_idx_raw[kv_layer_idx].buf && llb_vk_r8_has_w(&L->idx_k) && scap == 0u) {
    uint32_t idim = (uint32_t)impl->ex.idx_head_dim, inh = (uint32_t)impl->ex.idx_n_head;
    if (L->idx_k.euq.ty && in_q != fwht_x && llb_vk_srv_fwht(sc, in_q, M, D, 0u, llb_vk_srv_euq_cm_ready(sc, M, D, L->idx_k.euq.group_size), 1, err, cap) != 0) return -1;
    if (llb_vk_srv_linear_w(sc, &L->idx_k, in_q, sc->d_idx_k.bda, M, idim, D, 0u, 1, err, cap) != 0) return -1;
    LlbVkR8PC pc; memset(&pc, 0, sizeof pc);
    pc.p0 = sc->d_idx_k.bda; pc.p1 = sc->d_idx_raw[kv_layer_idx].bda; pc.p2 = sc->d_tok_meta.bda; pc.u0 = M; pc.u1 = idim; pc.u2 = (uint32_t)sc->geom.max_ctx;
    if (llb_vk_r8_dispatch(rt, LLB_VKR8_QSA_INDEXER, &pc, (idim + 127u) / 128u, M, 1u, 1, err, cap) != 0) return -1;
    memset(&pc, 0, sizeof pc); pc.p0 = sc->d_idx_raw[kv_layer_idx].bda; pc.p1 = sc->d_idx_pool[kv_layer_idx].bda; pc.p2 = L->idx_k_norm.bda; pc.p3 = sc->d_tok_meta.bda;
    pc.u0 = M; pc.u1 = idim; pc.u2 = kpool; pc.u3 = (uint32_t)sc->geom.max_ctx; pc.u4 = rdim; pc.u7 = 1u; pc.f0 = theta; pc.f1 = hp->rms_eps;
    if (llb_vk_r8_dispatch(rt, LLB_VKR8_QSA_INDEXER, &pc, M, 1u, 1u, 1, err, cap) != 0) return -1;
    if (!kv_only && (uint32_t)(max_pos + 1) > topk_tokens + kpool - 1u && llb_vk_r8_has_w(&L->idx_q)) {
      if (llb_vk_srv_linear_w(sc, &L->idx_q, in_q, sc->d_idx_q.bda, M, inh * idim, D, 0u, 0, err, cap) != 0) return -1;
      int has_iw = llb_vk_r8_has_w(&L->idx_w);
      if (has_iw && llb_vk_srv_linear_w(sc, &L->idx_w, in_q, sc->d_idx_w.bda, M, inh, D, 0u, 0, err, cap) != 0) return -1;
      llb_vk_r8_barrier(rt);
      memset(&pc, 0, sizeof pc); pc.p0 = sc->d_idx_q.bda; pc.p1 = L->idx_q_norm.bda; pc.p2 = sc->d_tok_meta.bda;
      pc.u0 = M; pc.u1 = inh; pc.u2 = idim; pc.u3 = rdim; pc.u7 = 2u; pc.f0 = theta; pc.f1 = hp->rms_eps;
      if (llb_vk_r8_dispatch(rt, LLB_VKR8_QSA_INDEXER, &pc, inh, M, 1u, 1, err, cap) != 0) return -1;
      memset(&pc, 0, sizeof pc); pc.p0 = sc->d_idx_q.bda; pc.p1 = sc->d_idx_pool[kv_layer_idx].bda; pc.p2 = has_iw ? sc->d_idx_w.bda : 0ull; pc.p3 = sc->d_tok_meta.bda;
      pc.p4 = sc->d_idx_sc.bda; pc.p5 = sc->d_idx_sel_b.bda; pc.p6 = sc->d_idx_sel_c.bda; pc.u0 = M; pc.u1 = inh; pc.u2 = idim; pc.u3 = kpool; pc.u4 = topk_tokens; pc.u5 = (uint32_t)sc->geom.max_ctx; pc.u7 = 3u;
      if (llb_vk_r8_dispatch(rt, LLB_VKR8_QSA_INDEXER, &pc, M, 1u, 1u, 1, err, cap) != 0) return -1;
      use_qsa = 1;
    }
  }
  llb_vk_prof_end(sc, pq_kvw, LLB_VK_PROF_KVWR);
  if (kv_only) return 0;

  // 4. Unified Split-K Paged-16 Flash-GQA + Direct/Reduce (+ Optional Gate) + O-Proj
  uint16_t pq_att = llb_vk_prof_beg(sc);
  uint32_t eff_im = (sc->fc_item_m > 0u) ? sc->fc_item_m : M;
  uint32_t sk = (sc->exact_mode || M > 8u || eff_im >= 2u || max_pos < 32) ? 1u : ((M == 1u) ? ((max_pos >= 64) ? ((H >= 16u) ? 16u : 32u) : 1u) : 4u);
  if (!sc->exact_mode && M == 1u && eff_im == 1u && max_pos >= 64) {
    const char* ske = getenv("EE_VK_ATTN_SK");
    if (ske && ske[0]) { int sv = atoi(ske); if (sv == 1 || sv == 2 || sv == 4 || sv == 8 || sv == 16 || sv == 32 || sv == 64) sk = (uint32_t)sv; }
  }
  int kev_dec_ok = (!k_eq_v || !neox || (rdim == HD && (HD == 256u || HD == 512u)));
  int use_attn_dec_fast = (!sc->exact_mode && sc->vk_tile_splice_on && sc->vk_tile_attn_dec_pipe != VK_NULL_HANDLE &&
                           M == 1u && sc->geom.kv_fmt == LLB_KV_FMT_FP16 && kev_dec_ok && !has_rel && !use_qsa && scap == 0u &&
                           (HD == 64u || HD == 128u || HD == 256u || HD == 512u));
  int use_euq64 = (!use_attn_dec_fast && v_idx < impl->graph.n_logical_visits && LS == &impl->graph.layers[impl->graph.visits[v_idx].phys_layer] &&
                   llb_vk_srv_euq64_selected(&sc->attn_euq64, v_idx, M, HD, NQ, &L->wo, rt));
  int direct_out = (sk == 1u && !use_euq64);
  int use_prefill_tile = (!sc->exact_mode && direct_out && M >= 2u && !use_qsa && scap == 0u);
  int use_flash_cm = (use_prefill_tile && sc->vk_tile_splice_on && sc->vk_tile_flash_cm_pipe != VK_NULL_HANDLE &&
                      M >= 16u && sc->fc_n_items == 1u && sc->geom.kv_fmt == LLB_KV_FMT_FP16 &&
                      !has_rel && (HD == 64u || HD == 128u || HD == 256u || HD == 512u));
  int attn_dec_inline_q8 = (use_attn_dec_fast && L->wo.euq.ty != 0u &&
                            L->wo.euq.group_size == 64u && rt->r8.euq_group_size == 64 && (HD & 63u) == 0u);
  uint32_t afl = (is_swa ? 1u : 0u) | ((sc->geom.kv_fmt == LLB_KV_FMT_Q8_36) ? 2u : 0u) | (k_eq_v ? 4u : 0u) | (neox ? 8u : 0u) |
                 (has_rel ? 16u : 0u) | ((has_rel && llb_vk_r8_has_w(&L->ws)) ? 32u : 0u) | (use_qsa ? 64u : 0u) | ((scap > 0u) ? 128u : 0u) |
                 (direct_out ? 256u : 0u);
  uint32_t rext = impl->graph.rel_bias_extent ? impl->graph.rel_bias_extent : 1024u;
  const LlbVkR8Layer* KL = (LS->kv_donor_layer >= 0) ? &impl->layers[LS->kv_donor_layer] : L;
  LlbVkR8Args a; memset(&a, 0, sizeof a);
  a.ptrs[0] = rt->d_q.bda; a.ptrs[1] = kv_pool_bda; a.ptrs[2] = sc->d_page_table.bda; a.ptrs[3] = sc->d_tok_meta.bda;
  a.ptrs[4] = sc->d_part_o.bda; a.ptrs[5] = sc->d_part_m.bda; a.ptrs[6] = sc->d_part_l.bda; a.ptrs[7] = KL->attn_k_norm.bda; a.ptrs[8] = rf_bda;
  a.ptrs[9] = has_rel ? sc->d_rel_tbl.bda : 0ull; a.ptrs[10] = has_rel ? sc->d_sinks.bda : 0ull;
  a.ptrs[11] = use_qsa ? sc->d_idx_sel_b.bda : 0ull; a.ptrs[12] = use_qsa ? sc->d_idx_sel_c.bda : 0ull; a.ptrs[13] = spec_kv_bda;
  a.ptrs[14] = direct_out ? rt->d_attn_out.bda : 0ull; a.ptrs[15] = (direct_out && has_gate) ? rt->d_gate.bda : 0ull;
  a.ptrs[16] = (direct_out && attn_dec_inline_q8) ? impl->d_x_euq_q8.bda : 0ull;
  a.u[0] = M; a.u[1] = H; a.u[2] = NKV_H; a.u[3] = HD; a.u[4] = rdim; a.u[5] = LS->swa_window; a.u[6] = (uint32_t)sc->max_pages; a.u[7] = afl;
  a.u[8] = (uint32_t)kv_bpb; a.u[9] = (uint32_t)(kv_bpb >> 32u); a.u[10] = kv_k_off; a.u[11] = kv_v_off; a.u[12] = kv_row_b;
  a.u[13] = (sk & 0xFFu) | ((kpool & 0xFFu) << 8u) | ((topk_tokens & 0xFFFFu) << 16u); a.u[14] = (rext & 0xFFFFu) | ((scap & 0xFFFFu) << 16u); a.u[15] = sp0;
  a.f[0] = (LS->attn_scale > 0.0f) ? LS->attn_scale : (1.0f / sqrtf((float)HD)); a.f[1] = theta;
  LlbVkR8PC pc; memset(&pc, 0, sizeof pc); pc.p0 = llb_vk_r8_push_args(rt, &a);
  if (use_flash_cm) {
    int fr = llb_vk_srv_fc_rec(sc, (uint32_t)LLB_FOP_ATTENTION, llb_fast_quant_from_head_dim(HD), eff_im,
                               (uint32_t)FT_FLASH_HMMA, sc->fc_kid_vk_tile_flash_cm);
    if (fr != 0) { snprintf(err, cap, "Vulkan fast-path contract violation on CoopMat FlashAttention"); return fr; }
    if (llb_vk_srv_pipe_dispatch(rt, sc->vk_tile_flash_cm_pipe, &pc, H, (M + 15u) / 16u, 1u, 1, err, cap) != 0) return -1;
    llb_vk_prof_end(sc, pq_att, LLB_VK_PROF_ATTN);
    if (L->wo.euq.ty) {
      uint16_t pq_op0 = llb_vk_prof_beg(sc);
      if (llb_vk_srv_fwht(sc, rt->d_attn_out.bda, M, NQ, 0u, llb_vk_srv_euq_cm_ready(sc, M, NQ, L->wo.euq.group_size), 1, err, cap) != 0) return -1;
      llb_vk_prof_end(sc, pq_op0, LLB_VK_PROF_OPROJ);
    }
  } else if (use_prefill_tile) {
    int fr = llb_vk_srv_fc_rec(sc, (uint32_t)LLB_FOP_ATTENTION, llb_fast_quant_from_head_dim(HD), eff_im,
                               (uint32_t)FT_FLASH_HMMA, sc->fc_kid_attn_prefill);
    if (fr != 0) { snprintf(err, cap, "Vulkan fast-path contract violation on prefill attention"); return fr; }
    pc.u7 = 2u;
    uint32_t bq = (HD <= 256u) ? 8u : 4u;
    if (llb_vk_r8_dispatch(rt, LLB_VKR8_PAGED_ATTN, &pc, H, (M + bq - 1u) / bq, 1u, 1, err, cap) != 0) return -1;
    llb_vk_prof_end(sc, pq_att, LLB_VK_PROF_ATTN);
    if (L->wo.euq.ty) {
      uint16_t pq_op0 = llb_vk_prof_beg(sc);
      if (llb_vk_srv_fwht(sc, rt->d_attn_out.bda, M, NQ, 0u, llb_vk_srv_euq_cm_ready(sc, M, NQ, L->wo.euq.group_size), 1, err, cap) != 0) return -1;
      llb_vk_prof_end(sc, pq_op0, LLB_VK_PROF_OPROJ);
    }
  } else if (direct_out) {
    int fr = llb_vk_srv_fc_rec(sc, (uint32_t)LLB_FOP_ATTENTION, llb_fast_quant_from_head_dim(HD), eff_im,
                               (uint32_t)FT_DECODE_GEMV, use_attn_dec_fast ? sc->fc_kid_vk_tile_attn_dec : sc->fc_kid_r8[LLB_VKR8_PAGED_ATTN]);
    if (fr != 0) { snprintf(err, cap, "Vulkan fast-path contract violation: attention fell off tiled prefill (HD=%u M=%u)", HD, eff_im); return fr; }
    if (use_attn_dec_fast) {
      if (llb_vk_srv_pipe_dispatch(rt, sc->vk_tile_attn_dec_pipe, &pc, H, 1u, 1u, 1, err, cap) != 0) return -1;
      if (attn_dec_inline_q8) sc->xq8_is_f16 = 0;
    } else {
      if (llb_vk_r8_dispatch(rt, LLB_VKR8_PAGED_ATTN, &pc, H, M, 1u, 1, err, cap) != 0) return -1;
    }
    llb_vk_prof_end(sc, pq_att, LLB_VK_PROF_ATTN);
    if (L->wo.euq.ty && !attn_dec_inline_q8) {
      uint16_t pq_op0 = llb_vk_prof_beg(sc);
      if (llb_vk_srv_fwht(sc, rt->d_attn_out.bda, M, NQ, 0u, 0, 1, err, cap) != 0) return -1;
      llb_vk_prof_end(sc, pq_op0, LLB_VK_PROF_OPROJ);
    }
  } else {
    int fr = llb_vk_srv_fc_rec(sc, (uint32_t)LLB_FOP_ATTENTION, llb_fast_quant_from_head_dim(HD), eff_im,
                               (uint32_t)FT_DECODE_GEMV, use_attn_dec_fast ? sc->fc_kid_vk_tile_attn_dec : sc->fc_kid_r8[LLB_VKR8_PAGED_ATTN]);
    if (fr != 0) { snprintf(err, cap, "Vulkan fast-path contract violation: split-K attention used on prefill (HD=%u M=%u)", HD, eff_im); return fr; }
    if (use_attn_dec_fast) {
      if (llb_vk_srv_pipe_dispatch(rt, sc->vk_tile_attn_dec_pipe, &pc, H * sk, 1u, 1u, 1, err, cap) != 0) return -1;
    } else {
      if (llb_vk_r8_dispatch(rt, LLB_VKR8_PAGED_ATTN, &pc, H * sk, M, 1u, 1, err, cap) != 0) return -1;
    }
    memset(&pc, 0, sizeof pc); pc.p0 = sc->d_part_o.bda; pc.p1 = sc->d_part_m.bda; pc.p2 = sc->d_part_l.bda;
    pc.p3 = has_gate ? rt->d_gate.bda : 0ull; pc.p4 = rt->d_attn_out.bda; pc.u0 = M; pc.u1 = H; pc.u2 = HD; pc.u3 = sk; pc.u4 = (uint32_t)has_gate; pc.u7 = 1u;
    if (use_attn_dec_fast) {
      pc.p5 = attn_dec_inline_q8 ? impl->d_x_euq_q8.bda : 0ull;
      if (llb_vk_srv_pipe_dispatch(rt, sc->vk_tile_attn_dec_pipe, &pc, H, M, 1u, 1, err, cap) != 0) return -1;
      if (attn_dec_inline_q8) sc->xq8_is_f16 = 0;
      llb_vk_prof_end(sc, pq_att, LLB_VK_PROF_ATTN);
      if (L->wo.euq.ty && !attn_dec_inline_q8) {
        uint16_t pq_op0 = llb_vk_prof_beg(sc);
        if (llb_vk_srv_fwht(sc, rt->d_attn_out.bda, M, NQ, 0u, 0, 1, err, cap) != 0) return -1;
        llb_vk_prof_end(sc, pq_op0, LLB_VK_PROF_OPROJ);
      }
    } else if (use_euq64) {
      pc.p4 = impl->d_x_euq_q8.bda; sc->xq8_is_f16 = 0;
      if (llb_vk_srv_euq64_dispatch(rt, sc->attn_euq64.pipe, &pc, H, err, cap) != 0) return -1;
      llb_vk_prof_end(sc, pq_att, LLB_VK_PROF_ATTN);
    } else {
      if (llb_vk_r8_dispatch(rt, LLB_VKR8_PAGED_ATTN, &pc, H, M, 1u, 1, err, cap) != 0) return -1;
      llb_vk_prof_end(sc, pq_att, LLB_VK_PROF_ATTN);
      if (L->wo.euq.ty) {
        uint16_t pq_op0 = llb_vk_prof_beg(sc);
        if (llb_vk_srv_fwht(sc, rt->d_attn_out.bda, M, NQ, 0u, 0, 1, err, cap) != 0) return -1;
        llb_vk_prof_end(sc, pq_op0, LLB_VK_PROF_OPROJ);
      }
    }
  }
  uint16_t pq_op = llb_vk_prof_beg(sc);
  int rc_wo = llb_vk_srv_linear_w(sc, &L->wo, rt->d_attn_out.bda, rt->d_sub_out.bda, M, D, NQ, 0u, 1, err, cap);
  llb_vk_prof_end(sc, pq_op, LLB_VK_PROF_OPROJ);
  return rc_wo;
}

static inline int llb_vk_srv_bda_run_gdn(
    LlbVkServeCtx* sc, const LlbVkR8Layer* L, const LlbLayerOpSpec* LS, uint32_t visit, uint64_t x_bda, uint32_t n_items, uint32_t M, char* err, size_t cap) {
  LlbVkRuntime* rt = sc->rt; LlbVkR8Impl* impl = rt->r8.impl;
  uint32_t D = (uint32_t)rt->meta.hp.n_embd, C = impl->conv_dim, VD = impl->value_dim, nk = impl->n_k_heads, nv = impl->n_v_heads, ds = impl->d_state;
  int gi = L->gdn_idx, f_qkvg = (LS->gdn_fused_qkvg || !llb_vk_r8_has_w(&L->wgate)), f_ba = (L->ssm_ba.buf != VK_NULL_HANDLE);
  uint32_t qkv_st = f_qkvg ? (C + VD) : C;
  uint16_t pq_gp = llb_vk_prof_beg(sc);
  if (L->wqkv.euq.ty || L->wgate.euq.ty) {
    int f16_g = (!L->wqkv.euq.ty || llb_vk_srv_euq_cm_ready(sc, M, D, L->wqkv.euq.group_size)) &&
                (f_qkvg || !L->wgate.euq.ty || llb_vk_srv_euq_cm_ready(sc, M, D, L->wgate.euq.group_size));
    if (llb_vk_srv_fwht(sc, x_bda, M, D, 0u, f16_g, 1, err, cap) != 0) return -1;
  }
  if (llb_vk_srv_linear_w(sc, &L->wqkv, x_bda, impl->d_q_or_qkv.bda, M, qkv_st, D, 0u, 0, err, cap) != 0) return -1;
  if (!f_qkvg && llb_vk_srv_linear_w(sc, &L->wgate, x_bda, rt->d_gate.bda, M, VD, D, 0u, 0, err, cap) != 0) return -1;
  if (f_ba) { if (llb_vk_srv_linear_raw(sc, &L->ssm_ba, x_bda, impl->d_gdn_alpha.bda, M, 2u * nv, D, 0u, 1, err, cap) != 0) return -1; }
  else {
    if (llb_vk_srv_linear_raw(sc, &L->ssm_alpha, x_bda, impl->d_gdn_alpha.bda, M, nv, D, 0u, 0, err, cap) != 0) return -1;
    if (llb_vk_srv_linear_raw(sc, &L->ssm_beta,  x_bda, impl->d_gdn_beta.bda,  M, nv, D, 0u, 1, err, cap) != 0) return -1;
  }
  llb_vk_prof_end(sc, pq_gp, LLB_VK_PROF_GDN_PROJ);
  uint16_t pq_gr = llb_vk_prof_beg(sc);
  LlbVkR8PC pc; memset(&pc, 0, sizeof pc);
  pc.p0 = impl->d_q_or_qkv.bda; pc.p1 = L->ssm_conv1d.bda; pc.p2 = sc->d_gdn_conv_banks[gi].bda;
  pc.p3 = impl->d_gdn_conv_out.bda; pc.p4 = sc->d_trace_qkv[gi].bda; pc.p5 = sc->d_items.bda;
  pc.u0 = qkv_st; pc.u1 = n_items; pc.u2 = C; pc.u3 = LLB_VKSRV_MAX_TRACE; pc.u4 = sc->d_trace_qkv[gi].buf ? 1u : 0u; pc.u7 = 4u;
  if (llb_vk_r8_dispatch(rt, LLB_VKR8_GDN_CONV_PREP, &pc, (C + 127u) / 128u, n_items, 1u, 1, err, cap) != 0) return -1;
  if (f_ba) {
    memset(&pc, 0, sizeof pc); pc.p0 = impl->d_gdn_alpha.bda; pc.p1 = L->ssm_dt_bias.bda; pc.p2 = L->ssm_a.bda;
    pc.p3 = impl->d_gdn_betag.bda; pc.p4 = impl->d_gdn_decay.bda; pc.u0 = M; pc.u1 = nv; pc.u7 = 5u;
    if (llb_vk_r8_dispatch(rt, LLB_VKR8_GDN_CONV_PREP, &pc, M, 1u, 1u, 0, err, cap) != 0) return -1;
  }
  memset(&pc, 0, sizeof pc); pc.p0 = impl->d_gdn_conv_out.bda; pc.p1 = f_ba ? 0ull : impl->d_gdn_alpha.bda; pc.p2 = f_ba ? 0ull : impl->d_gdn_beta.bda;
  pc.p3 = L->ssm_dt_bias.bda; pc.p4 = L->ssm_a.bda; pc.p5 = impl->d_gdn_decay.bda; pc.p6 = impl->d_gdn_betag.bda;
  pc.u0 = M; pc.u1 = C; pc.u2 = nk; pc.u3 = nv; pc.u4 = ds; pc.u7 = 1u; pc.f0 = rt->meta.hp.rms_eps;
  if (llb_vk_r8_dispatch(rt, LLB_VKR8_GDN_CONV_PREP, &pc, 2u * nk + (f_ba ? 0u : 1u), M, 1u, 1, err, cap) != 0) return -1;
  LlbVkR8Args a; memset(&a, 0, sizeof a);
  a.ptrs[0] = sc->d_gdn_S_banks[gi].bda; a.ptrs[1] = impl->d_gdn_conv_out.bda; a.ptrs[2] = impl->d_gdn_decay.bda; a.ptrs[3] = impl->d_gdn_betag.bda;
  a.ptrs[4] = rt->d_attn_out.bda; a.ptrs[5] = sc->d_trace_cout[gi].bda; a.ptrs[6] = sc->d_trace_dec[gi].bda; a.ptrs[7] = sc->d_trace_bet[gi].bda; a.ptrs[8] = sc->d_items.bda;
  a.u[0] = C; a.u[1] = nk; a.u[2] = nv; a.u[3] = ds; a.u[4] = n_items; a.u[5] = LLB_VKSRV_MAX_TRACE; a.u[6] = sc->d_trace_cout[gi].buf ? 1u : 0u;
  memset(&pc, 0, sizeof pc); pc.p7 = llb_vk_r8_push_args(rt, &a); pc.u7 = 1u;
  if (llb_vk_r8_dispatch(rt, LLB_VKR8_GDN_RECURRENCE, &pc, nv, (ds >= 16u) ? (ds / 16u) : 1u, n_items, 1, err, cap) != 0) return -1;
  memset(&pc, 0, sizeof pc); pc.p0 = rt->d_attn_out.bda; pc.p1 = f_qkvg ? (impl->d_q_or_qkv.bda + (uint64_t)C * 4ull) : rt->d_gate.bda;
  pc.p2 = L->ssm_norm.bda; pc.p3 = rt->d_q.bda; pc.u0 = M; pc.u1 = nv; pc.u2 = ds;
  pc.u3 = (uint32_t)(LS->gdn_out_gate == LLB_GDN_GATE_SIGMOID); pc.u4 = f_qkvg ? qkv_st : VD; pc.u7 = 2u; pc.f0 = rt->meta.hp.rms_eps;
  // The recurrent output and trace precede this post-norm. Only SSM out consumes the norm result.
  if (VD == nv * ds && llb_vk_srv_euq64_selected(&sc->gdn_euq64, visit, M, ds, VD, &L->ssm_out, rt)) {
    pc.p3 = impl->d_x_euq_q8.bda; sc->xq8_is_f16 = 0;
    if (llb_vk_srv_euq64_dispatch(rt, sc->gdn_euq64.pipe, &pc, nv, err, cap) != 0) return -1;
    llb_vk_prof_end(sc, pq_gr, LLB_VK_PROF_GDN_REC);
  } else {
    if (llb_vk_r8_dispatch(rt, LLB_VKR8_GDN_CONV_PREP, &pc, nv, M, 1u, 1, err, cap) != 0) return -1;
    llb_vk_prof_end(sc, pq_gr, LLB_VK_PROF_GDN_REC);
    if (L->ssm_out.euq.ty) {
      uint16_t pq_go0 = llb_vk_prof_beg(sc);
      if (llb_vk_srv_fwht(sc, rt->d_q.bda, M, VD, 0u, llb_vk_srv_euq_cm_ready(sc, M, VD, L->ssm_out.euq.group_size), 1, err, cap) != 0) return -1;
      llb_vk_prof_end(sc, pq_go0, LLB_VK_PROF_GDN_OUT);
    }
  }
  uint16_t pq_go = llb_vk_prof_beg(sc);
  int rc_so = llb_vk_srv_linear_w(sc, &L->ssm_out, rt->d_q.bda, rt->d_sub_out.bda, M, D, VD, 0u, 1, err, cap);
  llb_vk_prof_end(sc, pq_go, LLB_VK_PROF_GDN_OUT);
  return rc_so;
}

static inline int llb_vk_srv_bda_run_dense(LlbVkServeCtx* sc, const LlbVkR8Layer* L, uint32_t act_k, uint32_t FF, uint64_t x, uint64_t out, uint32_t M, int xq8_ready, char* err, size_t cap) {
  LlbVkRuntime* rt = sc->rt; const LlbVkR8Impl* impl = rt->r8.impl; uint32_t D = (uint32_t)rt->meta.hp.n_embd;
  uint16_t pq_df = llb_vk_prof_beg(sc);
  uint64_t dn_xq8 = 0ull;
  int can_euq_dec_gu = (!sc->exact_mode && sc->vk_tile_splice_on && sc->vk_tile_gu_dec_pipe != VK_NULL_HANDLE &&
                        M == 1u && L->ffn_gate.euq.ty == LLB_TY_EUQ_LM4 && L->ffn_up.euq.ty == LLB_TY_EUQ_LM4 &&
                        L->ffn_gate.euq.group_size == L->ffn_up.euq.group_size && (D & 63u) == 0u &&
                        (L->ffn_gate.euq.group_size == 64u || L->ffn_gate.euq.group_size == 128u));
  int can_q8_dec_gu = (!sc->exact_mode && sc->vk_tile_splice_on && sc->vk_tile_q8_gu_pipe != VK_NULL_HANDLE &&
                       M == 1u && L->ffn_gate.euq.ty == 0u && L->ffn_up.euq.ty == 0u &&
                       L->ffn_gate.raw.ty == LLB_TY_Q8_0 && L->ffn_up.raw.ty == LLB_TY_Q8_0 && (D & 31u) == 0u);
  if (can_euq_dec_gu) {
    if (!xq8_ready && llb_vk_srv_fwht(sc, x, 1u, D, 0u, 0, 1, err, cap) != 0) return -1;
    int inline_q8 = (L->ffn_down.euq.ty != 0u && L->ffn_down.euq.group_size == 64u && rt->r8.euq_group_size == 64 && (FF & 63u) == 0u);
    int fr = llb_vk_srv_fc_rec_n(sc, (uint32_t)LLB_FOP_LINEAR, (uint32_t)LLB_FQUANT_EUQ_LM4,
                                 1u, (uint32_t)FT_FUSED_GATE_UP, sc->fc_kid_vk_tile_gu_dec, 2u);
    if (fr != 0) { snprintf(err, cap, "Vulkan fast-path contract violation on EUQ Dual-GU decode"); return fr; }
    LlbVkR8Args a; memset(&a, 0, sizeof a);
    a.ptrs[0] = L->ffn_gate.p0_bda; a.ptrs[1] = L->ffn_gate.p1_bda;
    a.ptrs[3] = L->ffn_up.p0_bda;   a.ptrs[4] = L->ffn_up.p1_bda;
    a.ptrs[6] = impl->d_x_euq_q8.bda; a.ptrs[7] = rt->d_ffn_h.bda; a.ptrs[8] = inline_q8 ? rt->d_ffn_h.bda : 0ull;
    a.u[0] = 1u; a.u[1] = FF; a.u[2] = D; a.u[3] = L->ffn_gate.euq.group_size; a.u[5] = act_k; a.u[6] = LLB_EUQ_RHT_SEED;
    LlbVkR8PC pc; memset(&pc, 0, sizeof pc); pc.p0 = llb_vk_r8_push_args(rt, &a); pc.u7 = 0u;
    if (llb_vk_srv_pipe_dispatch(rt, sc->vk_tile_gu_dec_pipe, &pc, (FF + 63u) / 64u, 1u, 1u, 1, err, cap) != 0) return -1;
    if (inline_q8) { dn_xq8 = rt->d_ffn_h.bda; sc->xq8_is_f16 = 0; }
    else if (L->ffn_down.euq.ty && llb_vk_srv_fwht(sc, rt->d_ffn_h.bda, 1u, FF, 0u, 0, 1, err, cap) != 0) return -1;
  } else if (can_q8_dec_gu) {
    int fr = llb_vk_srv_fc_rec_n(sc, (uint32_t)LLB_FOP_LINEAR, (uint32_t)LLB_FQUANT_Q8_0,
                                 1u, (uint32_t)FT_FUSED_GATE_UP, sc->fc_kid_vk_tile_q8_gu, 2u);
    if (fr != 0) { snprintf(err, cap, "Vulkan fast-path contract violation on Q8_0 Dual-GU decode"); return fr; }
    LlbVkR8Args a; memset(&a, 0, sizeof a);
    a.ptrs[0] = L->ffn_gate.raw.bda; a.ptrs[1] = L->ffn_up.raw.bda; a.ptrs[2] = x; a.ptrs[3] = rt->d_ffn_h.bda;
    a.u[0] = 1u; a.u[1] = FF; a.u[2] = D; a.u[5] = act_k;
    LlbVkR8PC pc; memset(&pc, 0, sizeof pc); pc.p0 = llb_vk_r8_push_args(rt, &a);
    if (llb_vk_srv_pipe_dispatch(rt, sc->vk_tile_q8_gu_pipe, &pc, (FF + 3u) / 4u, 1u, 1u, 1, err, cap) != 0) return -1;
    if (L->ffn_down.euq.ty && llb_vk_srv_fwht(sc, rt->d_ffn_h.bda, 1u, FF, 0u, 0, 1, err, cap) != 0) return -1;
  } else {
    if (!xq8_ready && (L->ffn_gate.euq.ty || L->ffn_up.euq.ty)) {
      int f16_in = (!L->ffn_gate.euq.ty || llb_vk_srv_euq_cm_ready(sc, M, D, L->ffn_gate.euq.group_size)) &&
                   (!L->ffn_up.euq.ty   || llb_vk_srv_euq_cm_ready(sc, M, D, L->ffn_up.euq.group_size));
      if (llb_vk_srv_fwht(sc, x, M, D, 0u, f16_in, 1, err, cap) != 0) return -1;
    }
    if (llb_vk_srv_linear_w(sc, &L->ffn_gate, x, rt->d_ffn_g.bda, M, FF, D, 0u, 0, err, cap) != 0) return -1;
    if (llb_vk_srv_linear_w(sc, &L->ffn_up,   x, rt->d_ffn_u.bda, M, FF, D, 0u, 1, err, cap) != 0) return -1;
    if (L->ffn_down.euq.ty) {
      int f16_dn = llb_vk_srv_euq_cm_ready(sc, M, FF, L->ffn_down.euq.group_size);
      if (llb_vk_srv_fwht_act(sc, rt->d_ffn_g.bda, rt->d_ffn_u.bda, act_k, M, FF, f16_dn, 1, err, cap) != 0) return -1;
    } else {
      LlbVkR8PC pa; memset(&pa, 0, sizeof pa); pa.p0 = rt->d_ffn_g.bda; pa.p1 = rt->d_ffn_u.bda; pa.p2 = rt->d_ffn_h.bda; pa.u0 = M * FF; pa.u2 = 4u; pa.u3 = act_k;
      if (llb_vk_r8_dispatch(rt, LLB_VKR8_RMSNORM_RES, &pa, (M * FF + 127u) / 128u, 1u, 1u, 1, err, cap) != 0) return -1;
    }
  }
  int rc_dn = llb_vk_srv_linear_w_xq8(sc, &L->ffn_down, rt->d_ffn_h.bda, dn_xq8, out, M, D, FF, 0u, 1, err, cap);
  llb_vk_prof_end(sc, pq_df, LLB_VK_PROF_DENSE_FFN);
  return rc_dn;
}

static inline int llb_vk_srv_bda_run_moe_ex(
    LlbVkServeCtx* sc, const LlbVkR8Layer* L, const LlbLayerOpSpec* LS, uint64_t md_bda,
    uint64_t x, uint64_t rtr_x, uint64_t out, uint32_t M, int router_ready, int xq8_ready, char* err, size_t cap) {
  LlbVkRuntime* rt = sc->rt; LlbVkR8Impl* impl = rt->r8.impl;
  uint32_t D = (uint32_t)rt->meta.hp.n_embd, E = (uint32_t)rt->n_experts, KU = (uint32_t)rt->n_experts_used;
  uint32_t EF = LS->moe_ffn_hidden ? LS->moe_ffn_hidden : (uint32_t)rt->expert_ffn_dim, act_k = (uint32_t)LS->ffn_act;
  int gu_euq = (L->ffn_gate_exps.euq.ty && (L->moe_fused_gu || L->ffn_up_exps.euq.ty)), dn_euq = (L->ffn_down_exps.euq.ty != 0u);
  int sh_euq = (L->has_shexp && (L->shexp_gate.euq.ty || L->shexp_up.euq.ty));
  int grp = (!sc->exact_mode && M >= 2u && E <= 512u && M * KU <= 4096u && impl->pipes[LLB_VKR8_MOE_GROUP_SORT] != VK_NULL_HANDLE);
  LlbVkR8PC pc; memset(&pc, 0, sizeof pc);
  uint16_t pq_rtr = llb_vk_prof_beg(sc);
  int moe_f16_in = (!gu_euq || llb_vk_srv_moe_cm_ready(sc, M, D, L->ffn_gate_exps.euq.group_size, E, KU)) &&
                   (!sh_euq || ((!L->shexp_gate.euq.ty || llb_vk_srv_euq_cm_ready(sc, M, D, L->shexp_gate.euq.group_size)) &&
                                (!L->shexp_up.euq.ty   || llb_vk_srv_euq_cm_ready(sc, M, D, L->shexp_up.euq.group_size))));
  if (!router_ready) {
    if (llb_vk_srv_linear_raw(sc, &L->ffn_gate_inp, rtr_x, rt->d_router.bda, M, E, D, 0u, 0, err, cap) != 0) return -1;
    if (!xq8_ready && (gu_euq || sh_euq) && llb_vk_srv_fwht(sc, x, M, D, 0u, moe_f16_in, 0, err, cap) != 0) return -1;
    llb_vk_r8_barrier(rt);
    pc.p0 = rt->d_router.bda; pc.p1 = rt->d_moe_ids.bda; pc.p2 = rt->d_moe_wts.bda; pc.p3 = L->exp_probs_b.bda; pc.p4 = L->ffn_down_exps_scale.bda;
    pc.u0 = M; pc.u1 = E; pc.u2 = KU; pc.u3 = (LS->moe_router == LLB_MOE_ROUTER_SIGMOID_BIAS || rt->moe_gating_func == 2) ? 1u : 0u;
    pc.u4 = (LS->moe_router != LLB_MOE_ROUTER_SOFTMAX || rt->spec.moe_norm_topk_prob) ? 1u : 0u;
    pc.f0 = (LS->moe_router == LLB_MOE_ROUTER_NORM_SCALE) ? 1.0f : rt->expert_weights_scale;
    if (llb_vk_r8_dispatch(rt, LLB_VKR8_MOE_ROUTER_TOPK, &pc, M, 1u, 1u, 0, err, cap) != 0) return -1;
    if (L->has_shexp) {
      uint32_t SF = (uint32_t)rt->shared_expert_ffn_dim;
      if (llb_vk_srv_linear_w(sc, &L->shexp_gate, x, rt->d_shexp_g.bda, M, SF, D, 0u, 0, err, cap) != 0) return -1;
      if (llb_vk_srv_linear_w(sc, &L->shexp_up,   x, rt->d_shexp_u.bda, M, SF, D, 0u, 0, err, cap) != 0) return -1;
    }
    llb_vk_r8_barrier(rt);
    if (grp) {
      uint32_t max_t = E + (M * KU + 63u) / 64u;
      memset(&pc, 0, sizeof pc); pc.p0 = rt->d_moe_ids.bda; pc.p1 = impl->d_moe_exp_offs.bda; pc.p2 = impl->d_moe_sorted_mk.bda;
      pc.p3 = impl->d_moe_tiles.bda; pc.u0 = M * KU; pc.u1 = E; pc.u2 = max_t;
      if (llb_vk_r8_dispatch(rt, LLB_VKR8_MOE_GROUP_SORT, &pc, 1u, 1u, 1u, 1, err, cap) != 0) return -1;
    }
  } else {
    if (!xq8_ready && (gu_euq || sh_euq) && llb_vk_srv_fwht(sc, x, M, D, 0u, moe_f16_in, 1, err, cap) != 0) return -1;
    if (L->has_shexp) {
      uint32_t SF = (uint32_t)rt->shared_expert_ffn_dim;
      if (llb_vk_srv_linear_w(sc, &L->shexp_gate, x, rt->d_shexp_g.bda, M, SF, D, 0u, 0, err, cap) != 0) return -1;
      if (llb_vk_srv_linear_w(sc, &L->shexp_up,   x, rt->d_shexp_u.bda, M, SF, D, 0u, 0, err, cap) != 0) return -1;
    }
  }
  llb_vk_prof_end(sc, pq_rtr, LLB_VK_PROF_MOE_RTR);
  uint64_t gr = L->ffn_gate_exps.raw.bda, gs = L->ffn_gate_exps.raw.exp_stride;
  uint64_t ur = L->moe_fused_gu ? (gr + gs / 2ull) : L->ffn_up_exps.raw.bda, us = L->moe_fused_gu ? gs : L->ffn_up_exps.raw.exp_stride;
  uint32_t uty = L->moe_fused_gu ? L->ffn_gate_exps.raw.ty : L->ffn_up_exps.raw.ty;
  // Gate+Up+Act (tiled grouped prefill or zero-spill M=1 Tile-IR / subwarp decode)
  uint16_t pq_mgu = llb_vk_prof_beg(sc);
  int moe_h_q8_done = 0;
  memset(&pc, 0, sizeof pc); pc.u0 = M; pc.u1 = KU; pc.u2 = EF; pc.u3 = D; pc.u6 = act_k; pc.u7 = grp ? 2u : 0u;
  if (gu_euq) {
    uint32_t qid_g = llb_fast_quant_from_ggml_ty(L->ffn_gate_exps.euq.ty);
    pc.p0 = md_bda; pc.p1 = impl->d_x_euq_q8.bda; pc.p2 = grp ? impl->d_moe_exp_offs.bda : rt->d_moe_ids.bda;
    pc.p3 = grp ? impl->d_moe_sorted_mk.bda : 0ull; pc.p4 = rt->d_moe_h.bda; pc.u4 = L->ffn_gate_exps.euq.ty; pc.u5 = L->ffn_gate_exps.euq.group_size;
    if (grp && M >= 16u && (D & 63u) == 0u) {
      if (sc->vk_tile_splice_on && sc->vk_tile_moe_cm_pipe != VK_NULL_HANDLE &&
          (L->ffn_gate_exps.euq.group_size == 64u || L->ffn_gate_exps.euq.group_size == 128u)) {
        int fr = llb_vk_srv_fc_rec(sc, (uint32_t)LLB_FOP_MOE, qid_g, M, (uint32_t)FT_MOE_GROUPED, sc->fc_kid_vk_tile_moe_cm);
        if (fr != 0) { snprintf(err, cap, "Vulkan fast-path contract violation on CoopMat MoE EUQ GU"); return fr; }
        uint32_t max_t = E + (M * KU + 63u) / 64u;
        pc.p5 = impl->d_moe_tiles.bda; pc.u7 = sc->xq8_is_f16 ? 2u : 0u;
        if (llb_vk_srv_pipe_dispatch(rt, sc->vk_tile_moe_cm_pipe, &pc, (EF + 63u) / 64u, max_t, 1u, 1, err, cap) != 0) return -1;
      } else if (sc->moe_euq_tiled_pipe != VK_NULL_HANDLE) {
        int fr = llb_vk_srv_fc_rec(sc, (uint32_t)LLB_FOP_MOE, qid_g, M, (uint32_t)FT_MOE_GROUPED, sc->fc_kid_moe_euq_tiled);
        if (fr != 0) { snprintf(err, cap, "Vulkan fast-path contract violation on MoE EUQ tiled GU"); return fr; }
        pc.u7 = 0u;
        if (llb_vk_srv_pipe_dispatch(rt, sc->moe_euq_tiled_pipe, &pc, (EF + 63u) / 64u, E, 1u, 1, err, cap) != 0) return -1;
      } else {
        int fr = llb_vk_srv_fc_rec(sc, (uint32_t)LLB_FOP_MOE, qid_g, M, (uint32_t)FT_MOE_DECODE, sc->fc_kid_r8[LLB_VKR8_MOE_EUQ]);
        if (fr != 0) { snprintf(err, cap, "Vulkan fast-path contract violation: missing r8_moe_euq_tiled pipeline for GU (M=%u D=%u)", M, D); return fr; }
        if (llb_vk_r8_dispatch(rt, LLB_VKR8_MOE_EUQ, &pc, (EF + 15u) / 16u, E, 1u, 1, err, cap) != 0) return -1;
      }
    } else {
      int fr = llb_vk_srv_fc_rec(sc, (uint32_t)LLB_FOP_MOE, qid_g, M,
                                 grp ? (uint32_t)FT_MOE_GROUPED : (uint32_t)FT_MOE_DECODE,
                                 grp ? sc->fc_kid_moe_euq_grp : sc->fc_kid_r8[LLB_VKR8_MOE_EUQ]);
      if (fr != 0) { snprintf(err, cap, "Vulkan fast-path contract violation: ungrouped MoE EUQ GU on M=%u", M); return fr; }
      int moe_inline_q8 = (!sc->exact_mode && !grp && M == 1u && dn_euq &&
                           L->ffn_down_exps.euq.group_size == 64u && rt->r8.euq_group_size == 64 &&
                           (EF & 63u) == 0u && ((EF / 64u) * M * KU) >= 164u &&
                           rt->has_subgroup_shuffle && rt->has_subgroup_arith && rt->subgroup_size == 32u);
      if (moe_inline_q8) {
        pc.p5 = rt->d_moe_h.bda;
        if (llb_vk_r8_dispatch(rt, LLB_VKR8_MOE_EUQ, &pc, (EF + 63u) / 64u, M * KU, 1u, 1, err, cap) != 0) return -1;
        moe_h_q8_done = 1; sc->xq8_is_f16 = 0;
      } else {
        if (llb_vk_r8_dispatch(rt, LLB_VKR8_MOE_EUQ, &pc, (EF + 15u) / 16u, grp ? E : M * KU, 1u, 1, err, cap) != 0) return -1;
      }
    }
  } else {
    uint32_t qid_g = llb_fast_quant_from_ggml_ty(L->ffn_gate_exps.raw.ty);
    int fr = llb_vk_srv_fc_rec(sc, (uint32_t)LLB_FOP_MOE, qid_g, M,
                               grp ? (uint32_t)FT_MOE_GROUPED : (uint32_t)FT_MOE_DECODE,
                               grp ? sc->fc_kid_moe_gguf_grp : sc->fc_kid_r8[LLB_VKR8_MOE_GGUF]);
    if (fr != 0) { snprintf(err, cap, "Vulkan fast-path contract violation: ungrouped MoE GGUF GU on M=%u", M); return fr; }
    pc.p0 = gr; pc.p1 = ur; pc.p2 = x; pc.p3 = grp ? impl->d_moe_exp_offs.bda : rt->d_moe_ids.bda;
    pc.p4 = grp ? impl->d_moe_sorted_mk.bda : rt->d_moe_h.bda; pc.p5 = grp ? rt->d_moe_h.bda : gs; pc.p6 = grp ? gs : us; pc.p7 = grp ? us : 0ull;
    pc.u4 = L->ffn_gate_exps.raw.ty; pc.u5 = uty;
    if (llb_vk_r8_dispatch(rt, LLB_VKR8_MOE_GGUF, &pc, grp ? ((EF + 3u) / 4u) : ((EF + 7u) / 8u), grp ? E : M * KU, 1u, 1, err, cap) != 0) return -1;
  }
  llb_vk_prof_end(sc, pq_mgu, LLB_VK_PROF_MOE_GU);
  // Down (+ gather reduce when grouped; zero silent slow fallback!)
  uint16_t pq_mdn = llb_vk_prof_beg(sc);
  if (dn_euq && !moe_h_q8_done) {
    int moe_f16_dn = llb_vk_srv_moe_cm_ready(sc, M, EF, L->ffn_down_exps.euq.group_size, E, KU);
    if (llb_vk_srv_fwht(sc, rt->d_moe_h.bda, M * KU, EF, 0u, moe_f16_dn, 1, err, cap) != 0) return -1;
  }
  uint64_t dn_xq8_bda = moe_h_q8_done ? rt->d_moe_h.bda : impl->d_x_euq_q8.bda;
  memset(&pc, 0, sizeof pc); pc.u0 = M; pc.u1 = KU; pc.u2 = D; pc.u3 = EF; pc.u7 = grp ? 3u : 1u;
  uint64_t dn_dst = grp ? impl->d_moe_down_tmp.bda : out;
  if (dn_euq) {
    uint32_t qid_d = llb_fast_quant_from_ggml_ty(L->ffn_down_exps.euq.ty);
    pc.p0 = md_bda; pc.p1 = dn_xq8_bda; pc.p2 = grp ? impl->d_moe_exp_offs.bda : rt->d_moe_ids.bda;
    pc.p3 = grp ? impl->d_moe_sorted_mk.bda : rt->d_moe_wts.bda; pc.p4 = dn_dst; pc.u4 = L->ffn_down_exps.euq.ty; pc.u5 = L->ffn_down_exps.euq.group_size;
    if (grp && M >= 16u && (EF & 63u) == 0u) {
      if (sc->vk_tile_splice_on && sc->vk_tile_moe_cm_pipe != VK_NULL_HANDLE &&
          (L->ffn_down_exps.euq.group_size == 64u || L->ffn_down_exps.euq.group_size == 128u)) {
        int fr = llb_vk_srv_fc_rec(sc, (uint32_t)LLB_FOP_MOE, qid_d, M, (uint32_t)FT_MOE_GROUPED, sc->fc_kid_vk_tile_moe_cm);
        if (fr != 0) { snprintf(err, cap, "Vulkan fast-path contract violation on CoopMat MoE EUQ Down"); return fr; }
        uint32_t max_t = E + (M * KU + 63u) / 64u;
        pc.p5 = impl->d_moe_tiles.bda; pc.u7 = 1u | (sc->xq8_is_f16 ? 2u : 0u);
        if (llb_vk_srv_pipe_dispatch(rt, sc->vk_tile_moe_cm_pipe, &pc, (D + 63u) / 64u, max_t, 1u, 1, err, cap) != 0) return -1;
      } else if (sc->moe_euq_tiled_pipe != VK_NULL_HANDLE) {
        int fr = llb_vk_srv_fc_rec(sc, (uint32_t)LLB_FOP_MOE, qid_d, M, (uint32_t)FT_MOE_GROUPED, sc->fc_kid_moe_euq_tiled);
        if (fr != 0) { snprintf(err, cap, "Vulkan fast-path contract violation on MoE EUQ tiled Down"); return fr; }
        pc.u7 = 1u;
        if (llb_vk_srv_pipe_dispatch(rt, sc->moe_euq_tiled_pipe, &pc, (D + 63u) / 64u, E, 1u, 1, err, cap) != 0) return -1;
      } else {
        int fr = llb_vk_srv_fc_rec(sc, (uint32_t)LLB_FOP_MOE, qid_d, M, (uint32_t)FT_MOE_DECODE, sc->fc_kid_r8[LLB_VKR8_MOE_EUQ]);
        if (fr != 0) { snprintf(err, cap, "Vulkan fast-path contract violation: missing r8_moe_euq_tiled pipeline for Down (M=%u EF=%u)", M, EF); return fr; }
        if (llb_vk_r8_dispatch(rt, LLB_VKR8_MOE_EUQ, &pc, (D + 15u) / 16u, E, 1u, 1, err, cap) != 0) return -1;
      }
    } else {
      int fr = llb_vk_srv_fc_rec(sc, (uint32_t)LLB_FOP_MOE, qid_d, M,
                                 grp ? (uint32_t)FT_MOE_GROUPED : (uint32_t)FT_MOE_DECODE,
                                 grp ? sc->fc_kid_moe_euq_grp : sc->fc_kid_r8[LLB_VKR8_MOE_EUQ]);
      if (fr != 0) { snprintf(err, cap, "Vulkan fast-path contract violation: ungrouped MoE EUQ Down on M=%u", M); return fr; }
      if (!sc->exact_mode && !grp && M == 1u && L->ffn_down_exps.euq.ty == LLB_TY_EUQ_LM4 &&
          rt->has_subgroup_shuffle && rt->subgroup_size == 32u) {
        pc.u7 = 4u;
        uint32_t g4 = (KU == 8u) ? ((D + 3u) / 4u) : ((D + 7u) / 8u);
        if (llb_vk_r8_dispatch(rt, LLB_VKR8_MOE_EUQ, &pc, g4, M, 1u, 1, err, cap) != 0) return -1;
      } else {
        if (llb_vk_r8_dispatch(rt, LLB_VKR8_MOE_EUQ, &pc, (D + 15u) / 16u, grp ? E : M, 1u, 1, err, cap) != 0) return -1;
      }
    }
  } else {
    uint32_t qid_d = llb_fast_quant_from_ggml_ty(L->ffn_down_exps.raw.ty);
    int fr = llb_vk_srv_fc_rec(sc, (uint32_t)LLB_FOP_MOE, qid_d, M,
                               grp ? (uint32_t)FT_MOE_GROUPED : (uint32_t)FT_MOE_DECODE,
                               grp ? sc->fc_kid_moe_gguf_grp : sc->fc_kid_r8[LLB_VKR8_MOE_GGUF]);
    if (fr != 0) { snprintf(err, cap, "Vulkan fast-path contract violation: ungrouped MoE GGUF Down on M=%u", M); return fr; }
    pc.p0 = L->ffn_down_exps.raw.bda; pc.p1 = rt->d_moe_h.bda; pc.p2 = grp ? impl->d_moe_exp_offs.bda : rt->d_moe_ids.bda;
    pc.p3 = grp ? impl->d_moe_sorted_mk.bda : rt->d_moe_wts.bda; pc.p4 = dn_dst; pc.p5 = L->ffn_down_exps.raw.exp_stride; pc.u4 = L->ffn_down_exps.raw.ty;
    if (llb_vk_r8_dispatch(rt, LLB_VKR8_MOE_GGUF, &pc, grp ? ((D + 3u) / 4u) : ((D + 7u) / 8u), grp ? E : M, 1u, 1, err, cap) != 0) return -1;
  }
  if (grp) {
    memset(&pc, 0, sizeof pc); pc.p0 = impl->d_moe_down_tmp.bda; pc.p1 = rt->d_moe_wts.bda; pc.p2 = out; pc.u0 = M; pc.u1 = KU; pc.u2 = D; pc.u7 = 1u;
    if (llb_vk_r8_dispatch(rt, LLB_VKR8_MOE_GROUP_SORT, &pc, (D + 255u) / 256u, M, 1u, 1, err, cap) != 0) return -1;
  }
  llb_vk_prof_end(sc, pq_mdn, LLB_VK_PROF_MOE_DN);
  if (L->has_shexp) {
    uint16_t pq_sh = llb_vk_prof_beg(sc);
    uint32_t SF = (uint32_t)rt->shared_expert_ffn_dim;
    if (L->shexp_down.euq.ty) {
      if (llb_vk_srv_fwht_act(sc, rt->d_shexp_g.bda, rt->d_shexp_u.bda, act_k, M, SF, llb_vk_srv_euq_cm_ready(sc, M, SF, L->shexp_down.euq.group_size), 1, err, cap) != 0) return -1;
    } else {
      memset(&pc, 0, sizeof pc); pc.p0 = rt->d_shexp_g.bda; pc.p1 = rt->d_shexp_u.bda; pc.p2 = rt->d_shexp_h.bda; pc.u0 = M * SF; pc.u2 = 4u; pc.u3 = act_k;
      if (llb_vk_r8_dispatch(rt, LLB_VKR8_RMSNORM_RES, &pc, (M * SF + 127u) / 128u, 1u, 1u, 1, err, cap) != 0) return -1;
    }
    if (llb_vk_srv_linear_w(sc, &L->shexp_down, rt->d_shexp_h.bda, rt->d_shexp_out.bda, M, D, SF, 0u, 1, err, cap) != 0) return -1;
    memset(&pc, 0, sizeof pc); pc.p0 = rt->d_shexp_out.bda; pc.p1 = L->shexp_gate_inp.buf ? L->shexp_gate_inp.bda : rt->d_dummy.bda;
    pc.p2 = out; pc.p3 = x; pc.u0 = M; pc.u1 = D; pc.u2 = 3u; pc.u3 = L->shexp_gate_inp.buf ? 1u : 0u;
    if (llb_vk_r8_dispatch(rt, LLB_VKR8_RMSNORM_RES, &pc, M, 1u, 1u, 1, err, cap) != 0) return -1;
    llb_vk_prof_end(sc, pq_sh, LLB_VK_PROF_SHEXP);
  }
  return 0;
}

static inline int llb_vk_srv_bda_run_moe(
    LlbVkServeCtx* sc, const LlbVkR8Layer* L, const LlbLayerOpSpec* LS, uint64_t md_bda,
    uint64_t x, uint64_t rtr_x, uint64_t out, uint32_t M, int xq8_ready, char* err, size_t cap) {
  return llb_vk_srv_bda_run_moe_ex(sc, L, LS, md_bda, x, rtr_x, out, M, 0, xq8_ready, err, cap);
}

static inline int llb_vk_srv_bda_run_par_dense_moe(
    LlbVkServeCtx* sc, const LlbVkR8Layer* L, const LlbLayerOpSpec* LS, uint64_t md_bda,
    uint32_t FF, uint64_t dense_x, uint64_t dense_out, uint64_t moe_x, uint64_t rtr_x, uint64_t moe_out,
    uint32_t M, int moe_xq8_ready, char* err, size_t cap) {
  LlbVkRuntime* rt = sc->rt; LlbVkR8Impl* impl = rt->r8.impl;
  uint32_t D = (uint32_t)rt->meta.hp.n_embd, E = (uint32_t)rt->n_experts, KU = (uint32_t)rt->n_experts_used;
  uint32_t act_k = (uint32_t)LS->ffn_act;
  int grp = (!sc->exact_mode && M >= 2u && E <= 512u && M * KU <= 4096u && impl->pipes[LLB_VKR8_MOE_GROUP_SORT] != VK_NULL_HANDLE);
  int fused_q8_dec = (!sc->exact_mode && sc->vk_tile_splice_on && sc->vk_tile_q8_gu_pipe != VK_NULL_HANDLE &&
                      M == 1u && L->ffn_gate.euq.ty == 0u && L->ffn_up.euq.ty == 0u &&
                      L->ffn_gate.raw.ty == LLB_TY_Q8_0 && L->ffn_up.raw.ty == LLB_TY_Q8_0 && (D & 31u) == 0u);
  // Interleave disjoint MoE router/topk/sort with Dense FFN barriers (saves 2-3 GPU barriers/layer)
  uint16_t pq_df = llb_vk_prof_beg(sc);
  if (fused_q8_dec && !L->ffn_down.euq.ty && !grp) {
    // Disjoint Wave 1: router + Q8_0 Dual-GU (128T 4r/WG = 528 WGs) -> 1 barrier; Wave 2: router topk + ffn_down -> 1 barrier
    if (llb_vk_srv_linear_raw(sc, &L->ffn_gate_inp, rtr_x, rt->d_router.bda, M, E, D, 0u, 0, err, cap) != 0) return -1;
    int fr = llb_vk_srv_fc_rec_n(sc, (uint32_t)LLB_FOP_LINEAR, (uint32_t)LLB_FQUANT_Q8_0,
                                 1u, (uint32_t)FT_FUSED_GATE_UP, sc->fc_kid_vk_tile_q8_gu, 2u);
    if (fr != 0) { snprintf(err, cap, "Vulkan fast-path contract violation on par-dense Q8_0 Dual-GU decode"); return fr; }
    LlbVkR8Args a; memset(&a, 0, sizeof a);
    a.ptrs[0] = L->ffn_gate.raw.bda; a.ptrs[1] = L->ffn_up.raw.bda; a.ptrs[2] = dense_x; a.ptrs[3] = rt->d_ffn_h.bda;
    a.u[0] = 1u; a.u[1] = FF; a.u[2] = D; a.u[5] = act_k;
    LlbVkR8PC pg; memset(&pg, 0, sizeof pg); pg.p0 = llb_vk_r8_push_args(rt, &a);
    if (llb_vk_srv_pipe_dispatch(rt, sc->vk_tile_q8_gu_pipe, &pg, (FF + 3u) / 4u, 1u, 1u, 0, err, cap) != 0) return -1;
    llb_vk_r8_barrier(rt);
    LlbVkR8PC pc; memset(&pc, 0, sizeof pc);
    pc.p0 = rt->d_router.bda; pc.p1 = rt->d_moe_ids.bda; pc.p2 = rt->d_moe_wts.bda; pc.p3 = L->exp_probs_b.bda; pc.p4 = L->ffn_down_exps_scale.bda;
    pc.u0 = M; pc.u1 = E; pc.u2 = KU; pc.u3 = (LS->moe_router == LLB_MOE_ROUTER_SIGMOID_BIAS || rt->moe_gating_func == 2) ? 1u : 0u;
    pc.u4 = (LS->moe_router != LLB_MOE_ROUTER_SOFTMAX || rt->spec.moe_norm_topk_prob) ? 1u : 0u;
    pc.f0 = (LS->moe_router == LLB_MOE_ROUTER_NORM_SCALE) ? 1.0f : rt->expert_weights_scale;
    if (llb_vk_r8_dispatch(rt, LLB_VKR8_MOE_ROUTER_TOPK, &pc, M, 1u, 1u, 0, err, cap) != 0) return -1;
    if (llb_vk_srv_linear_w(sc, &L->ffn_down, rt->d_ffn_h.bda, dense_out, M, D, FF, 0u, 0, err, cap) != 0) return -1;
    llb_vk_r8_barrier(rt);
    llb_vk_prof_end(sc, pq_df, LLB_VK_PROF_DENSE_FFN);
    return llb_vk_srv_bda_run_moe_ex(sc, L, LS, md_bda, moe_x, rtr_x, moe_out, M, 1, moe_xq8_ready, err, cap);
  }
  if (L->ffn_gate.euq.ty || L->ffn_up.euq.ty) {
    int f16_d = (!L->ffn_gate.euq.ty || llb_vk_srv_euq_cm_ready(sc, M, D, L->ffn_gate.euq.group_size)) &&
                (!L->ffn_up.euq.ty   || llb_vk_srv_euq_cm_ready(sc, M, D, L->ffn_up.euq.group_size));
    if (llb_vk_srv_fwht(sc, dense_x, M, D, 0u, f16_d, 0, err, cap) != 0) return -1;
  }
  if (llb_vk_srv_linear_raw(sc, &L->ffn_gate_inp, rtr_x, rt->d_router.bda, M, E, D, 0u, 0, err, cap) != 0) return -1;
  llb_vk_r8_barrier(rt);
  if (fused_q8_dec) {
    int fr = llb_vk_srv_fc_rec_n(sc, (uint32_t)LLB_FOP_LINEAR, (uint32_t)LLB_FQUANT_Q8_0,
                                 1u, (uint32_t)FT_FUSED_GATE_UP, sc->fc_kid_vk_tile_q8_gu, 2u);
    if (fr != 0) { snprintf(err, cap, "Vulkan fast-path contract violation on par-dense Q8_0 Dual-GU decode"); return fr; }
    LlbVkR8Args a; memset(&a, 0, sizeof a);
    a.ptrs[0] = L->ffn_gate.raw.bda; a.ptrs[1] = L->ffn_up.raw.bda; a.ptrs[2] = dense_x; a.ptrs[3] = rt->d_ffn_h.bda;
    a.u[0] = 1u; a.u[1] = FF; a.u[2] = D; a.u[5] = act_k;
    LlbVkR8PC pg; memset(&pg, 0, sizeof pg); pg.p0 = llb_vk_r8_push_args(rt, &a);
    if (llb_vk_srv_pipe_dispatch(rt, sc->vk_tile_q8_gu_pipe, &pg, (FF + 3u) / 4u, 1u, 1u, 0, err, cap) != 0) return -1;
  } else {
    if (llb_vk_srv_linear_w(sc, &L->ffn_gate, dense_x, rt->d_ffn_g.bda, M, FF, D, 0u, 0, err, cap) != 0) return -1;
    if (llb_vk_srv_linear_w(sc, &L->ffn_up,   dense_x, rt->d_ffn_u.bda, M, FF, D, 0u, 0, err, cap) != 0) return -1;
  }
  LlbVkR8PC pc; memset(&pc, 0, sizeof pc);
  pc.p0 = rt->d_router.bda; pc.p1 = rt->d_moe_ids.bda; pc.p2 = rt->d_moe_wts.bda; pc.p3 = L->exp_probs_b.bda; pc.p4 = L->ffn_down_exps_scale.bda;
  pc.u0 = M; pc.u1 = E; pc.u2 = KU; pc.u3 = (LS->moe_router == LLB_MOE_ROUTER_SIGMOID_BIAS || rt->moe_gating_func == 2) ? 1u : 0u;
  pc.u4 = (LS->moe_router != LLB_MOE_ROUTER_SOFTMAX || rt->spec.moe_norm_topk_prob) ? 1u : 0u;
  pc.f0 = (LS->moe_router == LLB_MOE_ROUTER_NORM_SCALE) ? 1.0f : rt->expert_weights_scale;
  if (llb_vk_r8_dispatch(rt, LLB_VKR8_MOE_ROUTER_TOPK, &pc, M, 1u, 1u, 0, err, cap) != 0) return -1;
  llb_vk_r8_barrier(rt);
  if (fused_q8_dec) {
    if (L->ffn_down.euq.ty && llb_vk_srv_fwht(sc, rt->d_ffn_h.bda, M, FF, 0u, 0, 0, err, cap) != 0) return -1;
  } else if (L->ffn_down.euq.ty) {
    if (llb_vk_srv_fwht_act(sc, rt->d_ffn_g.bda, rt->d_ffn_u.bda, act_k, M, FF, llb_vk_srv_euq_cm_ready(sc, M, FF, L->ffn_down.euq.group_size), 0, err, cap) != 0) return -1;
  } else {
    LlbVkR8PC pa; memset(&pa, 0, sizeof pa); pa.p0 = rt->d_ffn_g.bda; pa.p1 = rt->d_ffn_u.bda; pa.p2 = rt->d_ffn_h.bda; pa.u0 = M * FF; pa.u2 = 4u; pa.u3 = act_k;
    if (llb_vk_r8_dispatch(rt, LLB_VKR8_RMSNORM_RES, &pa, (M * FF + 127u) / 128u, 1u, 1u, 0, err, cap) != 0) return -1;
  }
  if (grp) {
    uint32_t max_t = E + (M * KU + 63u) / 64u;
    memset(&pc, 0, sizeof pc); pc.p0 = rt->d_moe_ids.bda; pc.p1 = impl->d_moe_exp_offs.bda; pc.p2 = impl->d_moe_sorted_mk.bda;
    pc.p3 = impl->d_moe_tiles.bda; pc.u0 = M * KU; pc.u1 = E; pc.u2 = max_t;
    if (llb_vk_r8_dispatch(rt, LLB_VKR8_MOE_GROUP_SORT, &pc, 1u, 1u, 1u, 0, err, cap) != 0) return -1;
  }
  llb_vk_r8_barrier(rt);
  if (llb_vk_srv_linear_w(sc, &L->ffn_down, rt->d_ffn_h.bda, dense_out, M, D, FF, 0u, 1, err, cap) != 0) return -1;
  llb_vk_prof_end(sc, pq_df, LLB_VK_PROF_DENSE_FFN);
  return llb_vk_srv_bda_run_moe_ex(sc, L, LS, md_bda, moe_x, rtr_x, moe_out, M, 1, moe_xq8_ready, err, cap);
}

static inline int llb_vk_srv_bda_run_trunk(LlbVkServeCtx* sc, uint32_t n_items, uint32_t M, int max_pos, int sel_single_row, int* out_pruned, char* err, size_t cap) {
  LlbVkRuntime* rt = sc->rt; const LlbVkR8Impl* impl = rt->r8.impl; const LlbComposableGraph* g = &impl->graph; const LlbCgHParams* hp = &rt->meta.hp;
  uint32_t D = (uint32_t)hp->n_embd, hc = impl->hc_streams, hcd = hc * D; uint64_t n_hid_b = (uint64_t)M * D * 4ull, bpb = (uint64_t)sc->geom.bytes_per_block_all_layers;
  int do_en = (impl->tok_embd_norm.buf != VK_NULL_HANDLE || rt->spec.embed_norm);
  int can_tail_prune = (!sc->exact_mode && sel_single_row >= 0 && M > 1u && !g->has_recurrent_state && !impl->has_mtp && g->stream_topo == LLB_STREAM_STD);
  int last_kv_write_v = -1;
  if (can_tail_prune) {
    for (uint16_t vi = 0; vi < g->n_logical_visits; vi++) {
      const LlbLayerOpSpec* lsi = &g->layers[g->visits[vi].phys_layer];
      if (lsi->token_mixer == LLB_TMIX_ATTN && lsi->kv_donor_layer < 0) last_kv_write_v = (int)vi;
      else if (lsi->token_mixer != LLB_TMIX_ATTN) can_tail_prune = 0;
    }
  }
  int tail_pruned = 0;
  if (out_pruned) *out_pruned = 0;
  uint16_t pq_emb = llb_vk_prof_beg(sc);
  if (llb_vk_srv_bda_embed(rt, rt->d_res.bda, M, hc, do_en, (g->embed_scale > 0.0f) ? g->embed_scale : 1.0f, err, cap) != 0) return -1;
  llb_vk_prof_end(sc, pq_emb, LLB_VK_PROF_EMBED);
  if (llb_cg_graph_has_op(g, LLB_OP_PLE_VRAM)) {
    llb_vk_srv_fc_expect(sc, (uint32_t)LLB_FOP_LINEAR, llb_vk_srv_w_quant(&impl->ple_model_proj), M);
    uint16_t pq_pl0 = llb_vk_prof_beg(sc);
    uint32_t P = impl->ple_dim, nP = g->n_phys_layers;
    if (llb_vk_srv_bda_embed(rt, rt->d_emb_tmp.bda, M, 1u, 0, 1.0f, err, cap) != 0) return -1;
    if (impl->ple_model_proj.euq.ty && llb_vk_srv_fwht(sc, rt->d_emb_tmp.bda, M, D, 0u, llb_vk_srv_euq_cm_ready(sc, M, D, impl->ple_model_proj.euq.group_size), 1, err, cap) != 0) return -1;
    if (llb_vk_srv_linear_w(sc, &impl->ple_model_proj, rt->d_emb_tmp.bda, sc->d_ple_proj_all.bda, M, nP * P, D, 0u, 1, err, cap) != 0) return -1;
    LlbVkR8PC pc; memset(&pc, 0, sizeof pc); pc.p0 = sc->d_ple_proj_all.bda; pc.p1 = impl->ple_proj_norm.bda; pc.p2 = impl->ple_tok_embd.bda;
    pc.p3 = rt->d_tok.bda; pc.p4 = sc->d_ple_inp.bda; pc.u0 = M; pc.u1 = nP; pc.u2 = P; pc.u3 = impl->v_mat; pc.u4 = impl->ple_tok_embd.ty; pc.f0 = hp->rms_eps;
    if (llb_vk_r8_dispatch(rt, LLB_VKR8_PLE_OPS, &pc, nP, M, 1u, 1, err, cap) != 0) return -1;
    llb_vk_prof_end(sc, pq_pl0, LLB_VK_PROF_PLE);
  }
  uint64_t b_ptrs[7] = {0}, l_ptrs[8] = {0};
  int nb = 0, npre = 0, nbank = 0, nbst = 0, s_pre = 0, p_iter = -1, blk_sz = impl->ex.attn_res_block_size > 0 ? impl->ex.attn_res_block_size : 6;
  int pre_norm_done = 0, pre_xq8_ready = 0;
  for (uint16_t v = 0; v < g->n_logical_visits; v++) {
    if (can_tail_prune && !tail_pruned && (int)v > last_kv_write_v) {
      pre_norm_done = 0; pre_xq8_ready = 0;
      if (sel_single_row > 0) {
        llb_vk_barrier(rt);
        VkBufferCopy cr = { (uint64_t)sel_single_row * D * 4ull, 0ull, (uint64_t)D * 4ull };
        rt->vk.CmdCopyBuffer(rt->cmd, rt->d_res.buf, rt->d_res.buf, 1u, &cr);
        VkBufferCopy cm = { (uint64_t)sel_single_row * 8ull, 0ull, 8ull };
        rt->vk.CmdCopyBuffer(rt->cmd, sc->d_tok_meta.buf, sc->d_tok_meta.buf, 1u, &cm);
        if (llb_cg_graph_has_op(g, LLB_OP_PLE_VRAM) && sc->d_ple_inp.buf) {
          uint64_t prb = (uint64_t)g->n_phys_layers * (uint64_t)impl->ple_dim * 4ull;
          VkBufferCopy cp_p = { (uint64_t)sel_single_row * prb, 0ull, prb };
          rt->vk.CmdCopyBuffer(rt->cmd, sc->d_ple_inp.buf, sc->d_ple_inp.buf, 1u, &cp_p);
        }
        llb_vk_barrier(rt);
      }
      M = 1u; sc->fc_item_m = 1u; tail_pruned = 1;
      if (out_pruned) *out_pruned = 1;
    }
    const LlbVisitEntry* ve = &g->visits[v]; uint16_t ip = ve->phys_layer;
    const LlbLayerOpSpec* LS = &g->layers[ip]; const LlbVkR8Layer* L = &impl->layers[ip];
    int split_last_kv = (can_tail_prune && !tail_pruned && (int)v == last_kv_write_v && (v + 1u) == g->n_logical_visits &&
                         LS->token_mixer == LLB_TMIX_ATTN &&
                         !(LS->attn_flags & (LLB_ATTN_FLAG_RELPOS_SINK | LLB_ATTN_FLAG_SHORTCONV4_SWA | LLB_ATTN_FLAG_SHORTCONV4_GLOBAL | LLB_ATTN_FLAG_QSA_SPARSE)));
    uint32_t M_post = split_last_kv ? 1u : M;
    sc->fc_layer = (uint32_t)ip;
    if (!sc->exact_mode && !sc->fc_skip_rec) {
      if (LS->ple_mode == LLB_PLE_NVME_LRU && L->is_nvme_ple) {
        llb_vk_srv_fc_expect(sc, (uint32_t)LLB_FOP_LINEAR, llb_vk_srv_w_quant(&L->ple_key), M);
        llb_vk_srv_fc_expect(sc, (uint32_t)LLB_FOP_LINEAR, llb_vk_srv_w_quant(&L->ple_value), M);
      }
      if (g->stream_topo == LLB_STREAM_HC4) {
        llb_vk_srv_fc_expect(sc, (uint32_t)LLB_FOP_LINEAR, llb_fast_quant_from_ggml_ty(L->hc_attn_di.ty), M);
        llb_vk_srv_fc_expect(sc, (uint32_t)LLB_FOP_LINEAR, llb_fast_quant_from_ggml_ty(L->hc_attn_up.ty), M);
        llb_vk_srv_fc_expect(sc, (uint32_t)LLB_FOP_LINEAR, llb_fast_quant_from_ggml_ty(L->hc_ffn_di.ty), M);
        llb_vk_srv_fc_expect(sc, (uint32_t)LLB_FOP_LINEAR, llb_fast_quant_from_ggml_ty(L->hc_ffn_up.ty), M);
      }
      if (LS->token_mixer == LLB_TMIX_GDN) {
        int fq = (LS->gdn_fused_qkvg || !llb_vk_r8_has_w(&L->wgate));
        llb_vk_srv_fc_expect(sc, (uint32_t)LLB_FOP_LINEAR, llb_vk_srv_w_quant(&L->wqkv), M);
        if (!fq) llb_vk_srv_fc_expect(sc, (uint32_t)LLB_FOP_LINEAR, llb_vk_srv_w_quant(&L->wgate), M);
        if (L->ssm_ba.buf != VK_NULL_HANDLE) llb_vk_srv_fc_expect(sc, (uint32_t)LLB_FOP_LINEAR, llb_fast_quant_from_ggml_ty(L->ssm_ba.ty), M);
        else { llb_vk_srv_fc_expect(sc, (uint32_t)LLB_FOP_LINEAR, llb_fast_quant_from_ggml_ty(L->ssm_alpha.ty), M); llb_vk_srv_fc_expect(sc, (uint32_t)LLB_FOP_LINEAR, llb_fast_quant_from_ggml_ty(L->ssm_beta.ty), M); }
        llb_vk_srv_fc_expect(sc, (uint32_t)LLB_FOP_LINEAR, llb_vk_srv_w_quant(&L->ssm_out), M);
      } else {
        uint32_t af_e = LS->attn_flags;
        const LlbLayerOpSpec* KLS_e = (LS->kv_donor_layer >= 0) ? &g->layers[LS->kv_donor_layer] : LS;
        int sh_e = (LS->kv_donor_layer >= 0), kv_e = ((af_e | KLS_e->attn_flags) & LLB_ATTN_FLAG_K_EQ_V) != 0u;
        int iq_e = (af_e & LLB_ATTN_FLAG_OUT_GATE_INTERLEAVED_Q) != 0u;
        int sg_e = ((af_e & LLB_ATTN_FLAG_OUT_GATE_SIGMOID_PRE_O) && !iq_e && llb_vk_r8_has_w(&L->wgate));
        int rl_e = (af_e & LLB_ATTN_FLAG_RELPOS_SINK) != 0u;
        int dy_e = (!(af_e & LLB_ATTN_FLAG_IS_SWA) && (af_e & (LLB_ATTN_FLAG_SHORTCONV4_SWA | LLB_ATTN_FLAG_SHORTCONV4_GLOBAL)) && llb_vk_r8_has_w(&L->kd_proj));
        llb_vk_srv_fc_expect(sc, (uint32_t)LLB_FOP_LINEAR, llb_vk_srv_w_quant(&L->wq), M_post);
        if (sg_e) llb_vk_srv_fc_expect(sc, (uint32_t)LLB_FOP_LINEAR, llb_vk_srv_w_quant(&L->wgate), M_post);
        if (rl_e) { llb_vk_srv_fc_expect(sc, (uint32_t)LLB_FOP_LINEAR, llb_vk_srv_w_quant(&L->wr), M_post); llb_vk_srv_fc_expect(sc, (uint32_t)LLB_FOP_LINEAR, llb_vk_srv_w_quant(&L->ws), M_post); }
        if (!sh_e) {
          llb_vk_srv_fc_expect(sc, (uint32_t)LLB_FOP_LINEAR, llb_vk_srv_w_quant(&L->wk), M);
          if (dy_e) llb_vk_srv_fc_expect(sc, (uint32_t)LLB_FOP_LINEAR, llb_vk_srv_w_quant(&L->kd_proj), M);
          if (!kv_e && llb_vk_r8_has_w(&L->wv)) {
            llb_vk_srv_fc_expect(sc, (uint32_t)LLB_FOP_LINEAR, llb_vk_srv_w_quant(&L->wv), M);
            if (dy_e && llb_vk_r8_has_w(&L->vd_proj)) llb_vk_srv_fc_expect(sc, (uint32_t)LLB_FOP_LINEAR, llb_vk_srv_w_quant(&L->vd_proj), M);
          }
        }
        if ((af_e & LLB_ATTN_FLAG_QSA_SPARSE) && ve->kv_layer_idx >= 0 && ve->kv_layer_idx < sc->n_qsa_layers &&
            sc->d_idx_raw && sc->d_idx_raw[ve->kv_layer_idx].buf && llb_vk_r8_has_w(&L->idx_k)) {
          uint32_t kp_e = g->qsa_compress_ratio ? g->qsa_compress_ratio : 4u, tk_e = g->qsa_top_k ? g->qsa_top_k : 2048u;
          llb_vk_srv_fc_expect(sc, (uint32_t)LLB_FOP_LINEAR, llb_vk_srv_w_quant(&L->idx_k), M);
          if ((uint32_t)(max_pos + 1) > tk_e + kp_e - 1u && llb_vk_r8_has_w(&L->idx_q)) {
            llb_vk_srv_fc_expect(sc, (uint32_t)LLB_FOP_LINEAR, llb_vk_srv_w_quant(&L->idx_q), M);
            if (llb_vk_r8_has_w(&L->idx_w)) llb_vk_srv_fc_expect(sc, (uint32_t)LLB_FOP_LINEAR, llb_vk_srv_w_quant(&L->idx_w), M);
          }
        }
        llb_vk_srv_fc_expect(sc, (uint32_t)LLB_FOP_ATTENTION, llb_fast_quant_from_head_dim(L->hd), split_last_kv ? 1u : (sc->fc_item_m ? sc->fc_item_m : M));
        llb_vk_srv_fc_expect(sc, (uint32_t)LLB_FOP_LINEAR, llb_vk_srv_w_quant(&L->wo), M_post);
      }
      if (LS->channel_mixer != LLB_CMIX_MOE) {
        llb_vk_srv_fc_expect(sc, (uint32_t)LLB_FOP_LINEAR, llb_vk_srv_w_quant(&L->ffn_gate), M_post);
        llb_vk_srv_fc_expect(sc, (uint32_t)LLB_FOP_LINEAR, llb_vk_srv_w_quant(&L->ffn_up), M_post);
        llb_vk_srv_fc_expect(sc, (uint32_t)LLB_FOP_LINEAR, llb_vk_srv_w_quant(&L->ffn_down), M_post);
      }
      if (LS->channel_mixer != LLB_CMIX_DENSE) {
        llb_vk_srv_fc_expect(sc, (uint32_t)LLB_FOP_LINEAR, llb_fast_quant_from_ggml_ty(L->ffn_gate_inp.ty), M_post);
        llb_vk_srv_fc_expect(sc, (uint32_t)LLB_FOP_MOE, llb_vk_srv_w_quant(&L->ffn_gate_exps), M_post);
        llb_vk_srv_fc_expect(sc, (uint32_t)LLB_FOP_MOE, llb_vk_srv_w_quant(&L->ffn_down_exps), M_post);
        if (L->has_shexp) {
          llb_vk_srv_fc_expect(sc, (uint32_t)LLB_FOP_LINEAR, llb_vk_srv_w_quant(&L->shexp_gate), M_post);
          llb_vk_srv_fc_expect(sc, (uint32_t)LLB_FOP_LINEAR, llb_vk_srv_w_quant(&L->shexp_up), M_post);
          llb_vk_srv_fc_expect(sc, (uint32_t)LLB_FOP_LINEAR, llb_vk_srv_w_quant(&L->shexp_down), M_post);
        }
      }
      if (g->stream_topo != LLB_STREAM_HC4 && g->stream_topo != LLB_STREAM_ATTNRES_LOOP &&
          LS->norm_topo == LLB_NORM_POST3_SCALE && LS->ple_mode == LLB_PLE_VRAM) {
        llb_vk_srv_fc_expect(sc, (uint32_t)LLB_FOP_LINEAR, llb_vk_srv_w_quant(&L->ple_inp_gate), M_post);
        llb_vk_srv_fc_expect(sc, (uint32_t)LLB_FOP_LINEAR, llb_vk_srv_w_quant(&L->ple_proj), M_post);
      }
    }
    if (g->stream_topo == LLB_STREAM_ATTNRES_LOOP && (ve->flags & LLB_VISIT_FLAG_IN_LOOP)) {
      VkBufferCopy cp = { 0ull, 0ull, n_hid_b };
      llb_vk_barrier(rt);
      if (!s_pre) {
        rt->vk.CmdCopyBuffer(rt->cmd, rt->d_res.buf, sc->d_ar_prelude.buf, 1u, &cp); npre = nb;
        for (int b = 0; b < npre && b < 2; b++) rt->vk.CmdCopyBuffer(rt->cmd, sc->d_ar_blocks[b].buf, sc->d_ar_pre_blocks[b].buf, 1u, &cp);
        llb_vk_barrier(rt); s_pre = 1; p_iter = (int)ve->loop_iter;
      } else if ((int)ve->loop_iter != p_iter) {
        nbank = nb - (npre + 1); if (nbank < 0) nbank = 0; if (nbank > 4) nbank = 4;
        for (int b = 0; b < nbank; b++) rt->vk.CmdCopyBuffer(rt->cmd, sc->d_ar_blocks[npre + 1 + b].buf, sc->d_ar_bank[b].buf, 1u, &cp);
        rt->vk.CmdCopyBuffer(rt->cmd, rt->d_res.buf, sc->d_ar_bank_out.buf, 1u, &cp);
        llb_vk_barrier(rt);
        rt->vk.CmdCopyBuffer(rt->cmd, sc->d_ar_prelude.buf, rt->d_res.buf, 1u, &cp); nb = npre;
        for (int b = 0; b < npre && b < 2; b++) { rt->vk.CmdCopyBuffer(rt->cmd, sc->d_ar_pre_blocks[b].buf, sc->d_ar_blocks[b].buf, 1u, &cp); b_ptrs[b] = sc->d_ar_blocks[b].bda; }
        llb_vk_barrier(rt);
        for (int b = 0; b < nbank; b++) l_ptrs[b] = sc->d_ar_bank[b].bda;
        l_ptrs[nbank] = sc->d_ar_bank_out.bda; nbst = nbank + 1; p_iter = (int)ve->loop_iter;
      }
    } else if (g->stream_topo == LLB_STREAM_ATTNRES_LOOP && s_pre && !(ve->flags & LLB_VISIT_FLAG_IN_LOOP)) nbst = 0;

    if (LS->ple_mode == LLB_PLE_NVME_LRU && L->is_nvme_ple) {
      uint16_t pq_npl = llb_vk_prof_beg(sc);
      if (L->ple_key.euq.ty || L->ple_value.euq.ty) {
        int f16_p = (!L->ple_key.euq.ty || llb_vk_srv_euq_cm_ready(sc, M, D, L->ple_key.euq.group_size)) &&
                    (!L->ple_value.euq.ty || llb_vk_srv_euq_cm_ready(sc, M, D, L->ple_value.euq.group_size));
        if (llb_vk_srv_fwht(sc, sc->d_ple_emb.bda, M, D, 0u, f16_p, 1, err, cap) != 0) return -1;
      }
      if (llb_vk_srv_linear_w(sc, &L->ple_key, sc->d_ple_emb.bda, sc->d_ple_key.bda, M, hcd, D, 0u, 0, err, cap) != 0) return -1;
      if (llb_vk_srv_linear_w(sc, &L->ple_value, sc->d_ple_emb.bda, sc->d_ple_val.bda, M, D, D, 0u, 1, err, cap) != 0) return -1;
      LlbVkR8PC pc; memset(&pc, 0, sizeof pc); pc.p0 = sc->d_ple_key.bda; pc.p1 = rt->d_res.bda; pc.p2 = sc->d_ple_val.bda;
      pc.p3 = L->ple_norm_key.bda; pc.p4 = L->ple_norm_query.bda; pc.p5 = sc->d_ple_gated.bda; pc.u0 = M; pc.u1 = hc; pc.u2 = D; pc.u7 = 3u; pc.f0 = hp->rms_eps;
      if (llb_vk_r8_dispatch(rt, LLB_VKR8_PLE_OPS, &pc, M * hc, 1u, 1u, 1, err, cap) != 0) return -1;
      memset(&pc, 0, sizeof pc); pc.p0 = sc->d_ple_gated.bda; pc.p3 = L->ple_norm_conv.bda; pc.p4 = sc->d_ple_normed.bda; pc.u1 = M; pc.u2 = hc; pc.u3 = D; pc.u4 = 1u; pc.f0 = hp->rms_eps;
      if (llb_vk_r8_dispatch(rt, LLB_VKR8_HC4_OPS, &pc, M * hc, 1u, 1u, 1, err, cap) != 0) return -1;
      memset(&pc, 0, sizeof pc); pc.p0 = rt->d_res.bda; pc.p1 = sc->d_ple_gated.bda; pc.p2 = sc->d_ple_normed.bda; pc.p3 = L->ple_conv1d.bda;
      pc.p4 = sc->d_ple_conv_hist.bda; pc.p5 = sc->d_trace_ple_normed.bda; pc.p6 = sc->d_items.bda;
      pc.u0 = n_items; pc.u1 = hcd; pc.u2 = (uint32_t)impl->ex.ple_conv_kernel; pc.u3 = (uint32_t)impl->ex.ple_ngram_size; pc.u4 = LLB_VKSRV_MAX_TRACE; pc.u5 = sc->d_trace_ple_normed.buf ? 1u : 0u; pc.u7 = 4u;
      if (llb_vk_r8_dispatch(rt, LLB_VKR8_PLE_OPS, &pc, (hcd + 255u) / 256u, n_items, 1u, 1, err, cap) != 0) return -1;
      llb_vk_prof_end(sc, pq_npl, LLB_VK_PROF_PLE);
    }

    uint64_t in_q = rt->d_x.bda, in_k = rt->d_x.bda, in_v = rt->d_x.bda;
    int has_msg = (g->stream_topo == LLB_STREAM_ATTNRES_LOOP && nbst > 0 && L->has_loop_ctrl);
    uint16_t pq_pre = llb_vk_prof_beg(sc);
    if (g->stream_topo == LLB_STREAM_HC4) {
      if (llb_vk_srv_bda_hc_mix(sc, rt->d_res.bda, 0ull, 0ull, 0, L->hc_attn_norm.bda, &L->hc_attn_di, &L->hc_attn_up, rt->d_x.bda, sc->d_hc_inj.bda, M, err, cap) != 0) return -1;
      llb_vk_prof_end(sc, pq_pre, LLB_VK_PROF_STREAM);
    } else if (g->stream_topo == LLB_STREAM_ATTNRES_LOOP && ip > 0u && L->attn_res_q.buf) {
      int is_swa = (LS->attn_flags & LLB_ATTN_FLAG_IS_SWA) != 0u; uint32_t nq = is_swa ? 1u : 3u;
      uint64_t st[8]; for (int b = 0; b < nb; b++) st[b] = b_ptrs[b]; st[nb] = rt->d_res.bda;
      uint64_t np[3] = { L->attn_norm.bda, L->k_inp_norm.buf ? L->k_inp_norm.bda : L->attn_norm.bda, L->v_inp_norm.buf ? L->v_inp_norm.bda : L->attn_norm.bda };
      if (!has_msg) {
        if (llb_vk_srv_bda_attn_res(sc, st, (uint32_t)(nb + 1), L->attn_res_q.bda, sc->d_ar_mixed.bda, nq, np[0], is_swa ? 0ull : np[1], is_swa ? 0ull : np[2], M, err, cap) != 0) return -1;
        in_q = sc->d_ar_mixed.bda; in_k = is_swa ? in_q : (in_q + n_hid_b); in_v = is_swa ? in_q : (in_q + 2ull * n_hid_b);
      } else {
        if (llb_vk_srv_bda_attn_res(sc, l_ptrs, (uint32_t)nbst, L->loop_msg_q.bda, sc->d_ar_msgs.bda, 4u, 0ull, 0ull, 0ull, M, err, cap) != 0) return -1;
        if (llb_vk_srv_bda_attn_res(sc, st, (uint32_t)(nb + 1), L->attn_res_q.bda, sc->d_ar_mixed.bda, nq, 0ull, 0ull, 0ull, M, err, cap) != 0) return -1;
        uint64_t mp[3] = { sc->d_ar_mixed.bda, is_swa ? sc->d_ar_mixed.bda : (sc->d_ar_mixed.bda + n_hid_b), is_swa ? sc->d_ar_mixed.bda : (sc->d_ar_mixed.bda + 2ull * n_hid_b) };
        for (int ch = 0; ch < 3; ch++) {
          if (llb_vk_srv_bda_loop_ctrl(sc, mp[ch], sc->d_ar_msgs.bda + (uint64_t)ch * n_hid_b, L->ctrl_wd[ch].bda, L->ctrl_wg[ch].bda, L->ctrl_wf[ch].bda, sc->d_ar_inp[ch].bda, M, err, cap) != 0) return -1;
          if (llb_vk_srv_bda_rmsnorm(rt, sc->d_ar_inp[ch].bda, np[ch], sc->d_ar_inp[ch].bda, M, D, hp->rms_eps, err, cap) != 0) return -1;
        }
        in_q = sc->d_ar_inp[0].bda; in_k = sc->d_ar_inp[1].bda; in_v = sc->d_ar_inp[2].bda;
      }
      llb_vk_prof_end(sc, pq_pre, LLB_VK_PROF_STREAM);
    } else {
      if (!pre_norm_done) {
        if (llb_vk_srv_bda_rmsnorm(rt, rt->d_res.bda, L->attn_norm.bda, rt->d_x.bda, M, D, hp->rms_eps, err, cap) != 0) return -1;
        pre_xq8_ready = 0;
      }
      pre_norm_done = 0;
      llb_vk_prof_end(sc, pq_pre, LLB_VK_PROF_NORM);
    }
    int cur_pre_xq8 = pre_xq8_ready; pre_xq8_ready = 0;

    if (LS->token_mixer == LLB_TMIX_GDN) { if (llb_vk_srv_bda_run_gdn(sc, L, LS, v, rt->d_x.bda, n_items, M, err, cap) != 0) return -1; }
    else if (split_last_kv) {
      if (llb_vk_srv_bda_run_attn(sc, L, LS, v, ve->kv_layer_idx, in_q, in_k, in_v, M, max_pos, 1,
                                  sc->paged_kv_pool.bda, bpb, sc->kv_k_off[v], sc->kv_v_off[v], sc->kv_row_b[v], 0ull, 0u, 0u, 0, cur_pre_xq8, err, cap) != 0) return -1;
      if (sel_single_row > 0) {
        llb_vk_barrier(rt);
        VkBufferCopy cr = { (uint64_t)sel_single_row * D * 4ull, 0ull, (uint64_t)D * 4ull };
        rt->vk.CmdCopyBuffer(rt->cmd, rt->d_res.buf, rt->d_res.buf, 1u, &cr);
        rt->vk.CmdCopyBuffer(rt->cmd, rt->d_x.buf, rt->d_x.buf, 1u, &cr);
        VkBufferCopy cm = { (uint64_t)sel_single_row * 8ull, 0ull, 8ull };
        rt->vk.CmdCopyBuffer(rt->cmd, sc->d_tok_meta.buf, sc->d_tok_meta.buf, 1u, &cm);
        if (llb_cg_graph_has_op(g, LLB_OP_PLE_VRAM) && sc->d_ple_inp.buf) {
          uint64_t prb = (uint64_t)g->n_phys_layers * (uint64_t)impl->ple_dim * 4ull;
          VkBufferCopy cp_p = { (uint64_t)sel_single_row * prb, 0ull, prb };
          rt->vk.CmdCopyBuffer(rt->cmd, sc->d_ple_inp.buf, sc->d_ple_inp.buf, 1u, &cp_p);
        }
        llb_vk_barrier(rt);
      }
      M = 1u; sc->fc_item_m = 1u; tail_pruned = 1;
      if (out_pruned) *out_pruned = 1;
      if (llb_vk_srv_bda_run_attn(sc, L, LS, v, ve->kv_layer_idx, rt->d_x.bda, rt->d_x.bda, rt->d_x.bda, 1u, max_pos, 0,
                                  sc->paged_kv_pool.bda, bpb, sc->kv_k_off[v], sc->kv_v_off[v], sc->kv_row_b[v], 0ull, 0u, 0u, 2, 0, err, cap) != 0) return -1;
    } else if (llb_vk_srv_bda_run_attn(sc, L, LS, v, ve->kv_layer_idx, in_q, in_k, in_v, M, max_pos, 0,
                                     sc->paged_kv_pool.bda, bpb, sc->kv_k_off[v], sc->kv_v_off[v], sc->kv_row_b[v], 0ull, 0u, 0u, 0, cur_pre_xq8, err, cap) != 0) return -1;

    uint64_t moe_x = rt->d_x.bda, rtr_x = rt->d_x.bda;
    int ffn_xq8_ready = 0, moe_xq8_ready = 0;
    uint16_t pq_mid = llb_vk_prof_beg(sc);
    if (g->stream_topo == LLB_STREAM_HC4) {
      if (llb_vk_srv_bda_hc_mix(sc, rt->d_res.bda, rt->d_sub_out.bda, sc->d_hc_inj.bda, 1, L->hc_ffn_norm.bda, &L->hc_ffn_di, &L->hc_ffn_up, rt->d_x.bda, sc->d_hc_inj.bda, M, err, cap) != 0) return -1;
      llb_vk_prof_end(sc, pq_mid, LLB_VK_PROF_STREAM);
    } else if (g->stream_topo == LLB_STREAM_ATTNRES_LOOP) {
      int is_blk = (((int)ip % blk_sz) == 0);
      if (is_blk && nb < 7) { llb_vk_barrier(rt); VkBufferCopy cp = { 0ull, 0ull, n_hid_b }; rt->vk.CmdCopyBuffer(rt->cmd, rt->d_res.buf, sc->d_ar_blocks[nb].buf, 1u, &cp); llb_vk_barrier(rt); b_ptrs[nb] = sc->d_ar_blocks[nb].bda; nb++; }
      if (llb_vk_srv_bda_sconv_post(sc, rt->d_sub_out.bda, L->attn_post_conv.bda, sc->d_sconv_banks.bda, 2u * L->n_kv * L->hd, rt->d_res.bda, M, v, is_blk ? 0u : 1u, err, cap) != 0) return -1;
      uint64_t st[8]; for (int b = 0; b < nb; b++) st[b] = b_ptrs[b]; st[nb] = rt->d_res.bda;
      if (has_msg) {
        if (llb_vk_srv_bda_attn_res(sc, st, (uint32_t)(nb + 1), L->ffn_res_q.bda, rt->d_x.bda, 1u, 0ull, 0ull, 0ull, M, err, cap) != 0) return -1;
        if (llb_vk_srv_bda_loop_ctrl(sc, rt->d_x.bda, sc->d_ar_msgs.bda + 3ull * n_hid_b, L->ctrl_wd[3].bda, L->ctrl_wg[3].bda, L->ctrl_wf[3].bda, rt->d_x.bda, M, err, cap) != 0) return -1;
        if (llb_vk_srv_bda_rmsnorm(rt, rt->d_x.bda, L->ffn_norm.bda, rt->d_x.bda, M, D, hp->rms_eps, err, cap) != 0) return -1;
      } else if (L->ffn_res_q.buf) {
        if (llb_vk_srv_bda_attn_res(sc, st, (uint32_t)(nb + 1), L->ffn_res_q.bda, rt->d_x.bda, 1u, L->ffn_norm.bda, 0ull, 0ull, M, err, cap) != 0) return -1;
      } else if (llb_vk_srv_bda_rmsnorm(rt, rt->d_res.bda, L->ffn_norm.bda, rt->d_x.bda, M, D, hp->rms_eps, err, cap) != 0) return -1;
      llb_vk_prof_end(sc, pq_mid, LLB_VK_PROF_STREAM);
    } else if (LS->norm_topo == LLB_NORM_POST3_SCALE) {
      int par = (LS->channel_mixer == LLB_CMIX_PARALLEL_DENSE_MOE);
      int can_q8_d = (!sc->exact_mode && M == 1u && D <= 4096u && (D & 63u) == 0u &&
                      rt->r8.euq_group_size == 64 && rt->has_subgroup_shuffle && rt->has_subgroup_arith && rt->subgroup_size == 32u);
      LlbVkR8Args a; memset(&a, 0, sizeof a);
      a.ptrs[0] = rt->d_sub_out.bda; a.ptrs[1] = rt->d_res.bda; a.ptrs[2] = L->attn_post_norm.bda; a.ptrs[3] = L->ffn_norm.bda;
      a.ptrs[4] = L->pre_ffw_norm_2.bda; a.ptrs[5] = L->ffn_gate_inp_scale.bda; a.ptrs[6] = rt->d_emb_tmp.bda; a.ptrs[7] = rt->d_x.bda;
      a.ptrs[8] = par ? sc->d_moe_in.bda : 0ull; a.ptrs[9] = par ? sc->d_router_in.bda : 0ull;
      LlbVkR8PC pc; memset(&pc, 0, sizeof pc); pc.u0 = M; pc.u1 = D; pc.u2 = 6u; pc.f0 = hp->rms_eps;
      if (!par && can_q8_d && (L->ffn_gate.euq.ty || L->ffn_up.euq.ty) &&
          (!L->ffn_gate.euq.ty || L->ffn_gate.euq.group_size == 64u) && (!L->ffn_up.euq.ty || L->ffn_up.euq.group_size == 64u)) {
        a.ptrs[10] = impl->d_x_euq_q8.bda; pc.u3 = 0u; ffn_xq8_ready = 1; sc->xq8_is_f16 = 0;
      } else if (par && can_q8_d && !L->ffn_gate.euq.ty && !L->ffn_up.euq.ty && !L->ffn_down.euq.ty &&
                 L->ffn_gate_exps.euq.ty != 0u && L->ffn_gate_exps.euq.group_size == 64u &&
                 (!L->has_shexp || ((!L->shexp_gate.euq.ty || L->shexp_gate.euq.group_size == 64u) && (!L->shexp_up.euq.ty || L->shexp_up.euq.group_size == 64u)))) {
        a.ptrs[10] = impl->d_x_euq_q8.bda; pc.u3 = 1u; moe_xq8_ready = 1; sc->xq8_is_f16 = 0;
      }
      pc.p0 = llb_vk_r8_push_args(rt, &a);
      int use_np3 = (!sc->exact_mode && sc->vk_tile_splice_on && sc->vk_tile_norm_p3_pipe != VK_NULL_HANDLE &&
                     M == 1u && D <= 4096u && (D & 3u) == 0u && rt->subgroup_size == 32u);
      if (use_np3) {
        if (llb_vk_srv_pipe_dispatch(rt, sc->vk_tile_norm_p3_pipe, &pc, 1u, 1u, 1u, 1, err, cap) != 0) return -1;
      } else {
        if (llb_vk_r8_dispatch(rt, LLB_VKR8_RMSNORM_RES, &pc, M, 1u, 1u, 1, err, cap) != 0) return -1;
      }
      if (par) { moe_x = sc->d_moe_in.bda; rtr_x = sc->d_router_in.bda; }
      llb_vk_prof_end(sc, pq_mid, LLB_VK_PROF_NORM);
    } else {
      int sand = (LS->norm_topo == LLB_NORM_SANDWICH && L->attn_post_norm.buf);
      LlbVkR8PC pc; memset(&pc, 0, sizeof pc); pc.p0 = rt->d_sub_out.bda; pc.p1 = sand ? L->attn_post_norm.bda : rt->d_dummy.bda;
      pc.p2 = rt->d_res.bda; pc.p3 = L->ffn_norm.bda; pc.p4 = rt->d_x.bda; pc.u0 = M; pc.u1 = D; pc.u2 = 1u; pc.u3 = (uint32_t)sand; pc.f0 = hp->rms_eps; pc.f1 = hp->post_norm_eps;
      if (llb_vk_r8_dispatch(rt, LLB_VKR8_RMSNORM_RES, &pc, M, 1u, 1u, 1, err, cap) != 0) return -1;
      llb_vk_prof_end(sc, pq_mid, LLB_VK_PROF_NORM);
    }

    uint64_t md_bda = impl->d_moe_descs.buf ? (impl->d_moe_descs.bda + (uint64_t)ip * sizeof(LlbVkR8MoeDesc)) : 0ull;
    if (LS->channel_mixer == LLB_CMIX_PARALLEL_DENSE_MOE) {
      uint32_t FF = LS->ffn_hidden ? LS->ffn_hidden : (uint32_t)hp->n_ff;
      if (llb_vk_srv_bda_run_par_dense_moe(sc, L, LS, md_bda, FF, rt->d_x.bda, sc->d_mlp_out.bda, moe_x, rtr_x, rt->d_sub_out.bda, M, moe_xq8_ready, err, cap) != 0) return -1;
    } else {
      if (LS->channel_mixer != LLB_CMIX_MOE) {
        uint32_t FF = LS->ffn_hidden ? LS->ffn_hidden : (uint32_t)hp->n_ff;
        uint64_t dst = (LS->norm_topo == LLB_NORM_POST3_SCALE) ? sc->d_mlp_out.bda : rt->d_sub_out.bda;
        if (llb_vk_srv_bda_run_dense(sc, L, (uint32_t)LS->ffn_act, FF, rt->d_x.bda, dst, M, ffn_xq8_ready, err, cap) != 0) return -1;
      }
      if (LS->channel_mixer != LLB_CMIX_DENSE) {
        if (llb_vk_srv_bda_run_moe(sc, L, LS, md_bda, moe_x, rtr_x, rt->d_sub_out.bda, M, moe_xq8_ready, err, cap) != 0) return -1;
      }
    }

    uint16_t pq_post = llb_vk_prof_beg(sc);
    if (g->stream_topo == LLB_STREAM_HC4) {
      LlbVkR8PC pc; memset(&pc, 0, sizeof pc); pc.p0 = rt->d_res.bda; pc.p1 = rt->d_sub_out.bda; pc.p2 = sc->d_hc_inj.bda; pc.u0 = M; pc.u1 = hc; pc.u2 = D; pc.u7 = 1u;
      if (llb_vk_r8_dispatch(rt, LLB_VKR8_HC4_OPS, &pc, (D + 255u) / 256u, M * hc, 1u, 1, err, cap) != 0) return -1;
      llb_vk_prof_end(sc, pq_post, LLB_VK_PROF_STREAM);
    } else if (g->stream_topo == LLB_STREAM_ATTNRES_LOOP) {
      if (llb_vk_srv_bda_sconv_post(sc, rt->d_sub_out.bda, L->ffn_post_conv.bda, sc->d_sconv_banks.bda, 2u * L->n_kv * L->hd + D, rt->d_res.bda, M, v, 1u, err, cap) != 0) return -1;
      llb_vk_prof_end(sc, pq_post, LLB_VK_PROF_STREAM);
    } else if (LS->norm_topo == LLB_NORM_POST3_SCALE) {
      int par = (LS->channel_mixer == LLB_CMIX_PARALLEL_DENSE_MOE), has_pl = (LS->ple_mode == LLB_PLE_VRAM);
      int can_fuse_next = (g->stream_topo == LLB_STREAM_STD && (v + 1u) < g->n_logical_visits &&
                           !(can_tail_prune && !tail_pruned && (int)(v + 1u) > last_kv_write_v) &&
                           g->layers[g->visits[v + 1u].phys_layer].ple_mode != LLB_PLE_NVME_LRU);
      uint64_t next_anw = can_fuse_next ? impl->layers[g->visits[v + 1u].phys_layer].attn_norm.bda : 0ull;
      int can_q8_next = (!sc->exact_mode && can_fuse_next && M == 1u && D <= 4096u && (D & 63u) == 0u &&
                         rt->r8.euq_group_size == 64 && rt->has_subgroup_shuffle && rt->has_subgroup_arith && rt->subgroup_size == 32u &&
                         g->layers[g->visits[v + 1u].phys_layer].token_mixer == LLB_TMIX_ATTN);
      if (can_q8_next) {
        const LlbVkR8Layer* NL = &impl->layers[g->visits[v + 1u].phys_layer];
        if (!((NL->wq.euq.ty || NL->wk.euq.ty || NL->wv.euq.ty) &&
              (!NL->wq.euq.ty || NL->wq.euq.group_size == 64u) &&
              (!NL->wk.euq.ty || NL->wk.euq.group_size == 64u) &&
              (!NL->wv.euq.ty || NL->wv.euq.group_size == 64u))) can_q8_next = 0;
      }
      int use_np3_post = (!sc->exact_mode && sc->vk_tile_splice_on && sc->vk_tile_norm_p3_pipe != VK_NULL_HANDLE &&
                          M == 1u && D <= 4096u && (D & 3u) == 0u && rt->subgroup_size == 32u);
      if (!has_pl && can_fuse_next && (D & 3u) == 0u) {
        LlbVkR8Args a9; memset(&a9, 0, sizeof a9);
        a9.ptrs[0] = sc->d_mlp_out.bda; a9.ptrs[1] = par ? rt->d_sub_out.bda : 0ull; a9.ptrs[2] = rt->d_emb_tmp.bda;
        a9.ptrs[3] = L->post_ffw_norm_1.bda; a9.ptrs[4] = L->post_ffw_norm_2.bda; a9.ptrs[5] = L->ffn_post_norm.bda;
        a9.ptrs[6] = L->layer_output_scale.bda; a9.ptrs[7] = rt->d_res.bda; a9.ptrs[8] = next_anw; a9.ptrs[9] = rt->d_x.bda;
        if (can_q8_next) { a9.ptrs[10] = impl->d_x_euq_q8.bda; pre_xq8_ready = 1; sc->xq8_is_f16 = 0; }
        LlbVkR8PC pc; memset(&pc, 0, sizeof pc);
        pc.p0 = llb_vk_r8_push_args(rt, &a9); pc.u0 = M; pc.u1 = D; pc.u2 = 9u; pc.u3 = (uint32_t)par; pc.u4 = 1u; pc.f0 = hp->rms_eps;
        if (use_np3_post) {
          if (llb_vk_srv_pipe_dispatch(rt, sc->vk_tile_norm_p3_pipe, &pc, 1u, 1u, 1u, 1, err, cap) != 0) return -1;
        } else {
          if (llb_vk_r8_dispatch(rt, LLB_VKR8_RMSNORM_RES, &pc, M, 1u, 1u, 1, err, cap) != 0) return -1;
        }
        pre_norm_done = 1;
        llb_vk_prof_end(sc, pq_post, LLB_VK_PROF_NORM);
      } else {
        LlbVkR8PC pc; memset(&pc, 0, sizeof pc);
        pc.p0 = sc->d_mlp_out.bda; pc.p1 = par ? rt->d_sub_out.bda : 0ull; pc.p2 = rt->d_emb_tmp.bda;
        pc.p3 = L->post_ffw_norm_1.bda; pc.p4 = L->post_ffw_norm_2.bda; pc.p5 = L->ffn_post_norm.bda; pc.p6 = L->layer_output_scale.bda; pc.p7 = rt->d_res.bda;
        pc.u0 = M; pc.u1 = D; pc.u2 = 7u; pc.u3 = (uint32_t)par; pc.u4 = has_pl ? 0u : 1u; pc.f0 = hp->rms_eps;
        if (use_np3_post && !par) {
          if (llb_vk_srv_pipe_dispatch(rt, sc->vk_tile_norm_p3_pipe, &pc, 1u, 1u, 1u, 1, err, cap) != 0) return -1;
        } else {
          if (llb_vk_r8_dispatch(rt, LLB_VKR8_RMSNORM_RES, &pc, M, 1u, 1u, 1, err, cap) != 0) return -1;
        }
        llb_vk_prof_end(sc, pq_post, LLB_VK_PROF_NORM);
      }
      if (has_pl) {
        uint16_t pq_pl = llb_vk_prof_beg(sc);
        uint32_t P = impl->ple_dim, nP = g->n_phys_layers;
        if (!sc->exact_mode && !rt->r8.impl->exact_mode && M == 1u &&
            !L->ple_inp_gate.euq.ty && L->ple_inp_gate.raw.ty == LLB_TY_Q4_K &&
            P <= 512u && (D & 255u) == 0u && rt->has_subgroup_arith && rt->has_subgroup_shuffle && rt->subgroup_size == 32u) {
          int use_ple_tile = (sc->vk_tile_splice_on && sc->vk_tile_ple_dec_pipe != VK_NULL_HANDLE);
          int fr = llb_vk_srv_fc_rec(sc, (uint32_t)LLB_FOP_LINEAR, (uint32_t)LLB_FQUANT_Q4_K, 1u,
                                     (uint32_t)FT_DECODE_GEMV, use_ple_tile ? sc->fc_kid_vk_tile_ple_dec : sc->fc_kid_r8[LLB_VKR8_LINEAR_GGUF_DECODE]);
          if (fr != 0) { snprintf(err, cap, "Vulkan fast-path contract violation on fused PLE gate"); return fr; }
          LlbVkR8PC pg; memset(&pg, 0, sizeof pg);
          pg.p0 = L->ple_inp_gate.raw.bda; pg.p1 = rt->d_res.bda; pg.p2 = sc->d_ple_act.bda;
          pg.p4 = sc->d_ple_inp.bda + (uint64_t)ip * (uint64_t)P * 4ull;
          pg.u0 = 1u; pg.u1 = P; pg.u2 = D; pg.u3 = LLB_TY_Q4_K; pg.u6 = use_ple_tile ? 0u : 3u;
          if (use_ple_tile) {
            if (llb_vk_srv_pipe_dispatch(rt, sc->vk_tile_ple_dec_pipe, &pg, (P + 3u) / 4u, 1u, 1u, 1, err, cap) != 0) return -1;
          } else {
            if (llb_vk_r8_dispatch(rt, LLB_VKR8_LINEAR_GGUF_DECODE, &pg, (P + 3u) / 4u, 1u, 1u, 1, err, cap) != 0) return -1;
          }
        } else {
          if (L->ple_inp_gate.euq.ty && llb_vk_srv_fwht(sc, rt->d_res.bda, M, D, 0u, llb_vk_srv_euq_cm_ready(sc, M, D, L->ple_inp_gate.euq.group_size), 1, err, cap) != 0) return -1;
          if (llb_vk_srv_linear_w(sc, &L->ple_inp_gate, rt->d_res.bda, sc->d_ple_gate.bda, M, P, D, 0u, 1, err, cap) != 0) return -1;
          LlbVkR8PC pc; memset(&pc, 0, sizeof pc); pc.p0 = sc->d_ple_gate.bda; pc.p1 = sc->d_ple_inp.bda; pc.p2 = sc->d_ple_act.bda; pc.u0 = M; pc.u1 = nP; pc.u2 = ip; pc.u3 = P; pc.u7 = 1u;
          if (llb_vk_r8_dispatch(rt, LLB_VKR8_PLE_OPS, &pc, (P + 255u) / 256u, M, 1u, 1, err, cap) != 0) return -1;
        }
        LlbVkR8PC pc;
        if (!sc->exact_mode && !rt->r8.impl->exact_mode && sc->vk_tile_splice_on && sc->vk_tile_ple_proj_pipe != VK_NULL_HANDLE &&
            M == 1u && !L->ple_proj.euq.ty && L->ple_proj.raw.ty == LLB_TY_Q4_K && P == 256u &&
            rt->has_subgroup_arith && rt->has_subgroup_shuffle && rt->subgroup_size == 32u) {
          int fr = llb_vk_srv_fc_rec(sc, (uint32_t)LLB_FOP_LINEAR, (uint32_t)LLB_FQUANT_Q4_K, 1u,
                                     (uint32_t)FT_DECODE_GEMV, sc->fc_kid_vk_tile_ple_proj);
          if (fr != 0) { snprintf(err, cap, "Vulkan fast-path contract violation on PLE proj"); return fr; }
          LlbVkR8PC pp; memset(&pp, 0, sizeof pp);
          pp.p0 = L->ple_proj.raw.bda; pp.p1 = sc->d_ple_act.bda; pp.p2 = sc->d_ple_out.bda;
          pp.u0 = 1u; pp.u1 = D; pp.u2 = P;
          if (llb_vk_srv_pipe_dispatch(rt, sc->vk_tile_ple_proj_pipe, &pp, (D + 31u) / 32u, 1u, 1u, 1, err, cap) != 0) return -1;
        } else {
          if (L->ple_proj.euq.ty && llb_vk_srv_fwht(sc, sc->d_ple_act.bda, M, P, 0u, llb_vk_srv_euq_cm_ready(sc, M, P, L->ple_proj.euq.group_size), 1, err, cap) != 0) return -1;
          if (llb_vk_srv_linear_w(sc, &L->ple_proj, sc->d_ple_act.bda, sc->d_ple_out.bda, M, D, P, 0u, 1, err, cap) != 0) return -1;
        }
        memset(&pc, 0, sizeof pc); pc.p0 = sc->d_ple_out.bda; pc.p1 = L->ple_post_norm.bda; pc.p2 = L->layer_output_scale.bda; pc.p3 = rt->d_res.bda;
        if (can_fuse_next) { pc.p4 = next_anw; pc.p5 = rt->d_x.bda; pre_norm_done = 1; if (can_q8_next) { pc.p6 = impl->d_x_euq_q8.bda; pre_xq8_ready = 1; sc->xq8_is_f16 = 0; } }
        pc.u0 = M; pc.u1 = D; pc.f0 = hp->rms_eps;
        if (use_np3_post) {
          pc.u2 = 10u;
          if (llb_vk_srv_pipe_dispatch(rt, sc->vk_tile_norm_p3_pipe, &pc, 1u, 1u, 1u, 1, err, cap) != 0) return -1;
        } else {
          pc.u7 = 2u;
          if (llb_vk_r8_dispatch(rt, LLB_VKR8_PLE_OPS, &pc, M, 1u, 1u, 1, err, cap) != 0) return -1;
        }
        llb_vk_prof_end(sc, pq_pl, LLB_VK_PROF_PLE);
      }
    } else {
      int sand = (LS->norm_topo == LLB_NORM_SANDWICH && L->ffn_post_norm.buf);
      LlbVkR8PC pc; memset(&pc, 0, sizeof pc); pc.p0 = rt->d_sub_out.bda; pc.p1 = sand ? L->ffn_post_norm.bda : rt->d_dummy.bda;
      pc.p2 = rt->d_res.bda; pc.p3 = rt->d_dummy.bda; pc.p4 = rt->d_x.bda; pc.u0 = M; pc.u1 = D; pc.u2 = 1u; pc.u3 = (uint32_t)sand; pc.f0 = hp->rms_eps; pc.f1 = hp->post_norm_eps;
      if (llb_vk_r8_dispatch(rt, LLB_VKR8_RMSNORM_RES, &pc, M, 1u, 1u, 1, err, cap) != 0) return -1;
      llb_vk_prof_end(sc, pq_post, LLB_VK_PROF_NORM);
    }
  }
  if (g->stream_topo == LLB_STREAM_HC4) {
    sc->fc_layer = g->n_phys_layers;
    llb_vk_srv_fc_expect(sc, (uint32_t)LLB_FOP_LINEAR, llb_fast_quant_from_ggml_ty(impl->out_hc_down.ty), M);
    llb_vk_srv_fc_expect(sc, (uint32_t)LLB_FOP_LINEAR, llb_fast_quant_from_ggml_ty(impl->out_hc_up.ty), M);
    return llb_vk_srv_bda_hc_mix(sc, rt->d_res.bda, 0ull, 0ull, 0, impl->out_hc_norm.bda, &impl->out_hc_down, &impl->out_hc_up, rt->d_x.bda, 0ull, M, err, cap);
  }
  if (g->stream_topo == LLB_STREAM_ATTNRES_LOOP && impl->out_res_q.buf) {
    uint64_t st[8]; for (int b = 0; b < nb; b++) st[b] = b_ptrs[b]; st[nb] = rt->d_res.bda;
    return llb_vk_srv_bda_attn_res(sc, st, (uint32_t)(nb + 1), impl->out_res_q.bda, rt->d_x.bda, 1u, rt->output_norm.bda, 0ull, 0ull, M, err, cap);
  }
  return llb_vk_srv_bda_rmsnorm(rt, rt->d_res.bda, rt->output_norm.bda, rt->d_x.bda, M, D, hp->rms_eps, err, cap);
}

static inline LlbLayerOpSpec llb_vk_srv_bda_mtp_spec(const LlbVkR8Layer* layer) {
  return (LlbLayerOpSpec){
    .head_dim = (uint16_t)layer->hd, .n_head_kv = (uint16_t)layer->n_kv, .kv_donor_layer = -1,
    .attn_flags = LLB_ATTN_FLAG_QK_NORM | LLB_ATTN_FLAG_ROPE_PARTIAL | LLB_ATTN_FLAG_OUT_GATE_INTERLEAVED_Q,
    .channel_mixer = layer->is_moe ? LLB_CMIX_MOE : LLB_CMIX_DENSE, .has_shared_expert = (uint8_t)layer->has_shexp,
  };
}

static inline int llb_vk_srv_bda_mtp_sync_kv(LlbVkServeCtx* sc, int slot, const int32_t* next_toks, uint64_t h_seq, int pos0, int M, char* err, size_t cap) {
  LlbVkRuntime* rt = sc->rt; const LlbVkR8Impl* impl = rt->r8.impl;
  if (!impl->has_mtp || M <= 0) return 0;
  if (pos0 != sc->mtp_kv_pos[slot]) { snprintf(err, cap, "noncontiguous MTP KV sync"); return -1; }
  const LlbVkR8Layer* ML = &impl->mtp_layer;
  LlbLayerOpSpec mls = llb_vk_srv_bda_mtp_spec(ML);
  uint32_t D = (uint32_t)rt->meta.hp.n_embd, hc = impl->hc_streams, hcd = hc * D;
  int chunk_size = sc->geom.max_batch_tokens < 16 ? sc->geom.max_batch_tokens : 16;
  int prev_skip = sc->fc_skip_rec;
  sc->fc_skip_rec = 1;
  int mtp_rc = 0;
  for (int off = 0; off < M; off += chunk_size) {
    int ch = M - off > chunk_size ? chunk_size : M - off, mt[32];
    for (int i = 0; i < ch; i++) { mt[2*i] = slot; mt[2*i+1] = pos0 + off + i; }
    if (llb_vk_upload_raw(rt, rt->d_tok.buf, 0ull, next_toks + off, (uint64_t)ch * 4ull, err, cap) != 0 ||
        llb_vk_upload_raw(rt, sc->d_tok_meta.buf, 0ull, mt, (uint64_t)ch * 8ull, err, cap) != 0 || llb_vk_cmd_begin(rt, err, cap) != 0) { mtp_rc = -1; break; }
    rt->r8.impl->args_ring_pos = 0ull;
    if (llb_vk_srv_bda_embed(rt, sc->d_mtp_tok_emb.bda, (uint32_t)ch, 1u, 0, 1.0f, err, cap) != 0) { mtp_rc = -1; break; }
    LlbVkR8PC pc; memset(&pc, 0, sizeof pc); pc.p0 = sc->d_mtp_tok_emb.bda; pc.p1 = h_seq + (uint64_t)off * hcd * 4ull;
    pc.p2 = ML->nextn_enorm.bda; pc.p3 = ML->nextn_hnorm.bda; pc.p4 = sc->d_mtp_eh_cat.bda; pc.u0 = (uint32_t)ch; pc.u1 = hc; pc.u2 = D; pc.f0 = rt->meta.hp.rms_eps;
    if (llb_vk_r8_dispatch(rt, LLB_VKR8_SPEC_MTP, &pc, (uint32_t)ch * hc, 1u, 1u, 1, err, cap) != 0) { mtp_rc = -1; break; }
    uint32_t mhc = (uint32_t)ch * hc;
    if (ML->nextn_eh_proj.euq.ty && llb_vk_srv_fwht(sc, sc->d_mtp_eh_cat.bda, mhc, 2u * D, 0u, llb_vk_srv_euq_cm_ready(sc, mhc, 2u * D, ML->nextn_eh_proj.euq.group_size), 1, err, cap) != 0) { mtp_rc = -1; break; }
    if (llb_vk_srv_linear_w(sc, &ML->nextn_eh_proj, sc->d_mtp_eh_cat.bda, rt->d_res.bda, mhc, D, 2u * D, 0u, 1, err, cap) != 0) { mtp_rc = -1; break; }
    if (llb_vk_srv_bda_hc_mix(sc, rt->d_res.bda, 0ull, 0ull, 0, ML->hc_attn_norm.bda, &ML->hc_attn_di, &ML->hc_attn_up, rt->d_x.bda, sc->d_hc_inj.bda, (uint32_t)ch, err, cap) != 0) { mtp_rc = -1; break; }
    if (llb_vk_srv_bda_run_attn(sc, ML, &mls, 0u, -1, rt->d_x.bda, rt->d_x.bda, rt->d_x.bda, (uint32_t)ch, pos0 + off + ch - 1, 1,
                                sc->d_mtp_kv_pool.bda, sc->mtp_kv_bpb, 0u, 16u * sc->mtp_kv_row_b, sc->mtp_kv_row_b, 0ull, 0u, 0u, 0, 0, err, cap) != 0) { mtp_rc = -1; break; }
    if (llb_vk_flush(rt, err, cap) != 0) { mtp_rc = -1; break; }
    sc->mtp_kv_pos[slot] = pos0 + off + ch;
  }
  sc->fc_skip_rec = prev_skip;
  return mtp_rc;
}

static int llb_vk_srv_bda_forward_batch(void* vctx, const LlbServeBatchIn* in, LlbServeOut* out, char* err, size_t err_cap) {
  LlbVkServeCtx* sc = (LlbVkServeCtx*)vctx;
  if (!sc || !sc->rt || !in || in->n_items <= 0 || in->n_items > sc->geom.max_slots || in->m_total <= 0 || in->m_total > sc->geom.max_batch_tokens) {
    snprintf(err, err_cap, "invalid bda forward_batch args"); return -1;
  }
  LlbVkRuntime* rt = sc->rt; LlbVkR8Impl* impl = rt->r8.impl; const LlbComposableGraph* g = &impl->graph; const LlbCgHParams* hp = &rt->meta.hp;
  uint32_t M = (uint32_t)in->m_total, D = (uint32_t)hp->n_embd, V = impl->v_active;
  uint8_t seen[LLB_SERVE_MAX_SLOTS]; memset(seen, 0, sizeof seen);
  int32_t h_items[LLB_SERVE_MAX_SLOTS * 9]; int m_cur = 0, max_pos = 0;
  uint32_t max_item_m = 0u;
  int has_sc4 = llb_cg_graph_has_op(g, LLB_OP_SHORTCONV4), has_nple = llb_cg_graph_has_op(g, LLB_OP_PLE_NVME_LRU);

  for (int i = 0; i < in->n_items; i++) {
    int32_t sl = in->slot_ids[i], p0 = in->pos0[i], mi = in->m_per_slot[i];
    if ((uint32_t)mi > max_item_m) max_item_m = (uint32_t)mi;
    if (sl < 0 || sl >= sc->geom.max_slots || seen[sl] || p0 < 0 || mi <= 0 || p0 + mi > sc->geom.max_ctx || m_cur + mi > in->m_total ||
        (g->n_kv_layers > 0 && ((p0 + mi - 1) >> 4) >= sc->slot_n_pages[sl])) { snprintf(err, err_cap, "bda slot/page OOB"); return -1; }
    seen[sl] = 1u;
    int ck = sc->ckpt_active[sl], sb = ck ? ((sc->trace_len[sl] == 0) ? sc->live_bank[sl] : sc->shadow_bank[sl]) : sc->live_bank[sl];
    int db = ck ? sc->shadow_bank[sl] : sc->live_bank[sl], ts = ck ? sc->trace_slot[sl] : 0, toff = ck ? sc->trace_len[sl] : 0;
    if (ck && toff + mi > LLB_VKSRV_MAX_TRACE) { snprintf(err, err_cap, "Design-C trace overflow (%d > %d)", toff + mi, LLB_VKSRV_MAX_TRACE); return -1; }
    int32_t row9[9] = { sl, sb, db, p0, mi, m_cur, ck, ts, toff }; memcpy(h_items + i * 9, row9, sizeof row9);
    if (has_nple && llb_vk_r8_nvme_ple_gather(&impl->nvme_ple, &impl->ex, in->toks + m_cur, mi, sc->ple_prev[sl], sc->h_ple_emb + (size_t)m_cur * D) != 0) {
      snprintf(err, err_cap, "NVMe PLE gather failed"); return -1;
    }
    uint64_t tp = (has_sc4 && ck) ? (sc->d_sconv_trace.bda + (uint64_t)ts * LLB_VKSRV_MAX_TRACE * g->n_logical_visits * sc->sc_ch_per_visit * 4ull) : 0ull;
    for (int k = 0; k < mi; k++) {
      int m = m_cur + k; sc->host_tok_meta[2*m] = sl; sc->host_tok_meta[2*m+1] = p0 + k; if (p0 + k > max_pos) max_pos = p0 + k;
      if (has_sc4) { sc->host_tok_bank[m] = db; sc->host_tok_tptr[m] = tp; sc->host_tok_tstep[m] = ck ? (toff + k) : -1; }
      if (ck) sc->trace_toks[sl][toff + k] = in->toks[m];
    }
    if (ck) sc->trace_len[sl] += mi;
    m_cur += mi;
  }
  if (m_cur != in->m_total) { snprintf(err, err_cap, "m_total mismatch"); return -1; }
  int n_ge1 = 0, n_eq2 = 0;
  for (uint32_t m = 0; m < M; m++) { uint8_t wl = in->want_logits ? in->want_logits[m] : 0u; if (wl >= 1u) { sc->host_sel_rows[n_ge1] = (int32_t)m; sc->host_sel_want[n_ge1++] = wl; if (wl == 2u) n_eq2++; } }
  if ((n_ge1 > 0 && (!out || !out->out_argmax)) || (n_eq2 > 0 && (!out || !out->out_logits))) { snprintf(err, err_cap, "null out buffers"); return -1; }

  if (rt->cmd_open && llb_vk_flush(rt, err, err_cap) != 0) return -1;
  {
    const char* bg_env = getenv("EE_VK_B1_GRAPH");
    int b1_graph_on = (!bg_env || strcmp(bg_env, "0") != 0) ? 1 : 0;
    uint64_t pt_rb_g = (uint64_t)sc->max_pages * 4ull;
    uint64_t all_pt_b = (uint64_t)sc->geom.max_slots * pt_rb_g;
    int b1_copy_all_pt = (all_pt_b <= 65536ull && (64ull + all_pt_b + 64ull <= rt->stage_cap)) ? 1 : 0;
    int can_b1_graph = (b1_graph_on && sc->b1_cmd[0] != VK_NULL_HANDLE &&
                        in->n_items == 1 && M == 1u && n_ge1 == 1 && n_eq2 == 0 &&
                        sc->host_sel_rows[0] == 0 && (b1_copy_all_pt || in->slot_ids[0] == 0) &&
                        !sc->exact_mode && !impl->exact_mode && !sc->prof_on && !rt->use_ts_queries &&
                        !g->has_recurrent_state && !impl->has_mtp && g->stream_topo == LLB_STREAM_STD &&
                        !llb_cg_graph_has_op(g, LLB_OP_ATTN_QSA_INDEXER) && !has_nple && !has_sc4);
    if (can_b1_graph) {
      int sk_key = (max_pos >= 64) ? 1 : 0;
      uint64_t cp_pt_b = b1_copy_all_pt ? all_pt_b : pt_rb_g;
      uint64_t o_tok = 0ull, o_meta = 16ull, o_sel = 32ull, o_pt = 64ull;
      uint64_t o_dl = llb_vk_align_up(o_pt + cp_pt_b, 16ull);
      uint8_t* sp_g = (uint8_t*)rt->stage_ptr;
      memcpy(sp_g + o_tok, in->toks, 4u);
      memcpy(sp_g + o_meta, sc->host_tok_meta, 8u);
      memcpy(sp_g + o_sel, sc->host_sel_rows, 4u);
      memcpy(sp_g + o_pt, sc->host_page_table, (size_t)cp_pt_b);
      if (b1_copy_all_pt) memset(sc->pt_dirty, 0, (size_t)sc->geom.max_slots);
      else sc->pt_dirty[0] = 0u;
      if (!sc->b1_valid[sk_key]) {
        VkCommandBuffer saved_cmd = rt->cmd;
        rt->cmd = sc->b1_cmd[sk_key];
        if (rt->vk.ResetCommandBuffer(rt->cmd, 0) != VK_SUCCESS) {
          rt->cmd = saved_cmd; snprintf(err, err_cap, "b1 vkResetCommandBuffer failed"); return -1;
        }
        VkCommandBufferBeginInfo bi; memset(&bi, 0, sizeof bi);
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO; bi.flags = 0;
        if (rt->vk.BeginCommandBuffer(rt->cmd, &bi) != VK_SUCCESS) {
          rt->cmd = saved_cmd; snprintf(err, err_cap, "b1 vkBeginCommandBuffer failed"); return -1;
        }
        rt->cmd_open = 1;
        impl->args_ring_pos = ((sk_key == 0) ? 2ull : 3ull) << 20;
        if (llb_fast_contract_begin_graph_capture(&sc->fc, (uint32_t)sk_key) != 0) {
          rt->vk.EndCommandBuffer(rt->cmd); rt->cmd = saved_cmd; rt->cmd_open = 0; impl->args_ring_pos = 0ull;
          snprintf(err, err_cap, "b1 fast_contract begin_graph_capture failed"); return LLB_ERR_FAST_CONTRACT;
        }
        VkBufferCopy c_tok = { o_tok, 0ull, 4ull }, c_meta = { o_meta, 0ull, 8ull }, c_sel = { o_sel, 0ull, 4ull }, c_pt = { o_pt, 0ull, cp_pt_b };
        rt->vk.CmdCopyBuffer(rt->cmd, rt->stage_buf, rt->d_tok.buf, 1u, &c_tok);
        rt->vk.CmdCopyBuffer(rt->cmd, rt->stage_buf, sc->d_tok_meta.buf, 1u, &c_meta);
        rt->vk.CmdCopyBuffer(rt->cmd, rt->stage_buf, sc->d_sel_idx.buf, 1u, &c_sel);
        rt->vk.CmdCopyBuffer(rt->cmd, rt->stage_buf, sc->d_page_table.buf, 1u, &c_pt);
        llb_vk_barrier(rt);
        sc->fc_item_m = 1u; sc->fc_n_items = 1u; sc->fc_rc = 0; sc->fc_op = (uint32_t)LLB_FOP_LINEAR;
        int trunk_pruned_g = 0;
        int cap_rc = llb_vk_srv_bda_run_trunk(sc, 1u, 1u, max_pos, 0, &trunk_pruned_g, err, err_cap);
        if (cap_rc == 0) {
          float lscale = rt->spec.has_logit_scale ? hp->logit_scale : 1.0f;
          float scap = (g->logit_softcap > 0.0f) ? g->logit_softcap : (rt->spec.has_softcap ? hp->final_logit_softcapping : 0.0f);
          uint64_t lm_in_bda = rt->d_x.bda;
          if (impl->output_w.euq.ty) cap_rc = llb_vk_srv_fwht(sc, lm_in_bda, 1u, D, 0u, 0, 1, err, err_cap);
          if (cap_rc == 0) {
            sc->fc_layer = g->n_phys_layers; sc->fc_op = (uint32_t)LLB_FOP_LM_HEAD;
            cap_rc = llb_vk_srv_linear_w(sc, &impl->output_w, lm_in_bda, sc->d_logits_batch.bda, 1u, V, D, 0u, 1, err, err_cap);
            sc->fc_op = (uint32_t)LLB_FOP_LINEAR;
          }
          if (cap_rc == 0) {
            LlbVkR8PC pc; memset(&pc, 0, sizeof pc);
            if (V >= 4096u && sc->d_argmax_part_v.buf && sc->d_argmax_part_i.buf) {
              uint32_t P = 64u, wb = (lscale <= 0.0f) ? 1u : 0u;
              pc.p0 = sc->d_logits_batch.bda; pc.p1 = sc->d_argmax_tok.bda; pc.p2 = sc->d_argmax_val.bda;
              pc.p4 = sc->d_argmax_part_v.bda; pc.p5 = sc->d_argmax_part_i.bda;
              pc.u0 = V; pc.u1 = 1u; pc.u3 = wb; pc.u4 = P; pc.u7 = 0u; pc.f0 = lscale; pc.f1 = scap;
              cap_rc = llb_vk_r8_dispatch(rt, LLB_VKR8_ARGMAX, &pc, P, 1u, 1u, 1, err, err_cap);
              if (cap_rc == 0) { pc.u7 = 1u; cap_rc = llb_vk_r8_dispatch(rt, LLB_VKR8_ARGMAX, &pc, 1u, 1u, 1u, 0, err, err_cap); }
            } else {
              pc.p0 = sc->d_logits_batch.bda; pc.p1 = sc->d_argmax_tok.bda; pc.p2 = sc->d_argmax_val.bda; pc.u0 = V; pc.u1 = 1u; pc.f0 = lscale; pc.f1 = scap;
              cap_rc = llb_vk_r8_dispatch(rt, LLB_VKR8_ARGMAX, &pc, 1u, 1u, 1u, 0, err, err_cap);
            }
          }
          if (cap_rc == 0) {
            llb_vk_barrier(rt);
            VkBufferCopy ca = { 0ull, o_dl, 4ull };
            rt->vk.CmdCopyBuffer(rt->cmd, sc->d_argmax_tok.buf, rt->stage_buf, 1u, &ca);
          }
        }
        int end_fc_rc = llb_fast_contract_end_graph_capture(&sc->fc, (uint32_t)sk_key);
        VkResult end_vr = rt->vk.EndCommandBuffer(rt->cmd);
        rt->cmd = saved_cmd; rt->cmd_open = 0; impl->args_ring_pos = 0ull;
        if (cap_rc != 0) return sc->fc_rc ? sc->fc_rc : cap_rc;
        if (end_fc_rc != 0) { snprintf(err, err_cap, "b1 fast_contract end_graph_capture failed"); return end_fc_rc; }
        if (end_vr != VK_SUCCESS) { snprintf(err, err_cap, "b1 vkEndCommandBuffer failed"); return -1; }
        sc->b1_valid[sk_key] = 1; sc->b1_dl_off[sk_key] = o_dl;
      }
      rt->vk.ResetFences(rt->dev, 1u, &rt->fence);
      VkSubmitInfo si; memset(&si, 0, sizeof si);
      si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO; si.commandBufferCount = 1u; si.pCommandBuffers = &sc->b1_cmd[sk_key];
      if (rt->vk.QueueSubmit(rt->queue, 1u, &si, rt->fence) != VK_SUCCESS) { snprintf(err, err_cap, "b1 vkQueueSubmit failed"); return -1; }
      if (rt->vk.WaitForFences(rt->dev, 1u, &rt->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) { snprintf(err, err_cap, "b1 vkWaitForFences failed"); return -1; }
      rt->cmd_epoch++;
      memcpy(out->out_argmax, sp_g + sc->b1_dl_off[sk_key], 4u);
      if (sc->fc.graphs[sk_key].required_ops > 0ull) llb_fast_contract_expect_op(&sc->fc, sc->fc.graphs[sk_key].required_ops);
      int rep_rc = llb_fast_contract_account_graph_replay(&sc->fc, (uint32_t)sk_key, 1ull);
      sc->slot_pos[in->slot_ids[0]] = in->pos0[0] + 1;
      if (rep_rc != 0) { snprintf(err, err_cap, "b1 fast_contract replay violation (rc=%d)", rep_rc); return rep_rc; }
      return 0;
    }
  }
  impl->args_ring_pos = 0ull;
  uint64_t tok_b = (uint64_t)M * 4ull, meta_b = (uint64_t)M * 8ull, sel_b = (uint64_t)(n_ge1 ? n_ge1 : 1) * 4ull;
  uint64_t it_b = (uint64_t)in->n_items * 36ull, pt_rb = (uint64_t)sc->max_pages * 4ull, ple_b = has_nple ? ((uint64_t)M * D * 4ull) : 0ull;
  uint64_t sc_b = has_sc4 ? ((uint64_t)M * 4ull) : 0ull, sct_b = has_sc4 ? ((uint64_t)M * 8ull) : 0ull;
  uint64_t o_meta = llb_vk_align_up(tok_b, 16ull), o_sel = llb_vk_align_up(o_meta + meta_b, 16ull), o_it = llb_vk_align_up(o_sel + sel_b, 16ull);
  uint64_t o_ple = llb_vk_align_up(o_it + it_b, 16ull), o_scb = llb_vk_align_up(o_ple + ple_b, 16ull), o_sct = llb_vk_align_up(o_scb + sc_b, 16ull);
  uint64_t o_scs = llb_vk_align_up(o_sct + sct_b, 16ull), stg = llb_vk_align_up(o_scs + sc_b, 16ull);
  int dslots[LLB_SERVE_MAX_SLOTS], nd = 0; uint64_t doff[LLB_SERVE_MAX_SLOTS];
  for (int s = 0; s < sc->geom.max_slots; s++) if (sc->pt_dirty[s]) {
    if (stg + pt_rb > rt->stage_cap) {
      if (llb_vk_upload_raw(rt, sc->d_page_table.buf, (uint64_t)s * pt_rb, sc->host_page_table + (size_t)s * (size_t)sc->max_pages, pt_rb, err, err_cap) != 0) return -1;
      sc->pt_dirty[s] = 0u;
    } else { dslots[nd] = s; doff[nd++] = stg; stg = llb_vk_align_up(stg + pt_rb, 16ull); }
  }
  uint8_t* sp = (uint8_t*)rt->stage_ptr;
  memcpy(sp, in->toks, (size_t)tok_b); memcpy(sp + o_meta, sc->host_tok_meta, (size_t)meta_b);
  if (n_ge1 > 0) memcpy(sp + o_sel, sc->host_sel_rows, (size_t)((uint64_t)n_ge1 * 4ull));
  if (sc->d_items.buf) memcpy(sp + o_it, h_items, (size_t)it_b);
  if (has_nple) memcpy(sp + o_ple, sc->h_ple_emb, (size_t)ple_b);
  if (has_sc4) { memcpy(sp + o_scb, sc->host_tok_bank, (size_t)sc_b); memcpy(sp + o_sct, sc->host_tok_tptr, (size_t)sct_b); memcpy(sp + o_scs, sc->host_tok_tstep, (size_t)sc_b); }
  for (int di = 0; di < nd; di++) memcpy(sp + doff[di], sc->host_page_table + (size_t)dslots[di] * (size_t)sc->max_pages, (size_t)pt_rb);

  if (llb_vk_cmd_begin(rt, err, err_cap) != 0) return -1;
  llb_vk_prof_reset(sc);
  #define BDA_CP(so_, dst_, sz_) do { if ((sz_) > 0ull) { VkBufferCopy _c = { (so_), 0ull, (sz_) }; rt->vk.CmdCopyBuffer(rt->cmd, rt->stage_buf, (dst_), 1u, &_c); } } while (0)
  BDA_CP(0ull, rt->d_tok.buf, tok_b); BDA_CP(o_meta, sc->d_tok_meta.buf, meta_b);
  if (n_ge1 > 0) BDA_CP(o_sel, sc->d_sel_idx.buf, (uint64_t)n_ge1 * 4ull);
  if (sc->d_items.buf) BDA_CP(o_it, sc->d_items.buf, it_b);
  if (has_nple) BDA_CP(o_ple, sc->d_ple_emb.buf, ple_b);
  if (has_sc4) { BDA_CP(o_scb, sc->d_tok_bank.buf, sc_b); BDA_CP(o_sct, sc->d_tok_tptr.buf, sct_b); BDA_CP(o_scs, sc->d_tok_tstep.buf, sc_b); }
  #undef BDA_CP
  for (int di = 0; di < nd; di++) { VkBufferCopy _c = { doff[di], (uint64_t)dslots[di] * pt_rb, pt_rb }; rt->vk.CmdCopyBuffer(rt->cmd, rt->stage_buf, sc->d_page_table.buf, 1u, &_c); sc->pt_dirty[dslots[di]] = 0u; }
  llb_vk_barrier(rt);

  sc->fc_item_m = max_item_m;
  sc->fc_n_items = (uint32_t)in->n_items;
  sc->fc_rc = 0;
  sc->fc_op = (uint32_t)LLB_FOP_LINEAR;
  int sel_single_row = (n_ge1 == 1) ? sc->host_sel_rows[0] : -1;
  int trunk_pruned = 0;
  if (llb_vk_srv_bda_run_trunk(sc, (uint32_t)in->n_items, M, max_pos, sel_single_row, &trunk_pruned, err, err_cap) != 0) return sc->fc_rc ? sc->fc_rc : -1;
  if (impl->has_mtp) {
    llb_vk_barrier(rt);
    uint64_t hb = (uint64_t)impl->hc_streams * D * 4ull;
    VkBufferCopy snapshot = { 0ull, 0ull, (uint64_t)M * hb };
    rt->vk.CmdCopyBuffer(rt->cmd, rt->d_res.buf, sc->d_mtp_sync_hidden.buf, 1u, &snapshot);
    for (int i = 0; i < in->n_items; i++) {
      int sl = h_items[i*9], ml = h_items[i*9+4], m0 = h_items[i*9+5];
      if (sc->ckpt_active[sl]) {
        VkBufferCopy r = { (uint64_t)m0 * hb, ((uint64_t)sl * LLB_VKSRV_MAX_TRACE + (uint64_t)h_items[i*9+8]) * hb, (uint64_t)ml * hb };
        rt->vk.CmdCopyBuffer(rt->cmd, rt->d_res.buf, sc->d_slot_h_verify.buf, 1u, &r);
      }
    }
  }

  if (n_ge1 == 0) { if (llb_vk_flush(rt, err, err_cap) != 0) return -1; llb_vk_prof_collect(sc, M, max_pos); }
  else {
    float lscale = rt->spec.has_logit_scale ? hp->logit_scale : 1.0f;
    float scap = (g->logit_softcap > 0.0f) ? g->logit_softcap : (rt->spec.has_softcap ? hp->final_logit_softcapping : 0.0f);
    int eq2_cur = 0;
    for (int s0 = 0; s0 < n_ge1; s0 += sc->lm_stripe) {
      int sn = (n_ge1 - s0 > sc->lm_stripe) ? sc->lm_stripe : (n_ge1 - s0);
      if (!rt->cmd_open && llb_vk_cmd_begin(rt, err, err_cap) != 0) return -1;
      uint16_t pq_lm = llb_vk_prof_beg(sc);
      uint64_t lm_in_bda = sc->d_lm_in.bda;
      if (trunk_pruned && sn == 1 && s0 == 0) {
        lm_in_bda = rt->d_x.bda;
      } else {
        LlbVkR8PC pc; memset(&pc, 0, sizeof pc); pc.p0 = rt->d_x.bda; pc.p1 = sc->d_sel_idx.bda; pc.p2 = sc->d_lm_in.bda; pc.u0 = (uint32_t)sn; pc.u1 = D; pc.u2 = 8u; pc.u3 = (uint32_t)s0;
        if (llb_vk_r8_dispatch(rt, LLB_VKR8_RMSNORM_RES, &pc, (D + 127u) / 128u, (uint32_t)sn, 1u, 1, err, err_cap) != 0) return -1;
      }
      if (impl->output_w.euq.ty && llb_vk_srv_fwht(sc, lm_in_bda, (uint32_t)sn, D, 0u, llb_vk_srv_euq_cm_ready(sc, (uint32_t)sn, D, impl->output_w.euq.group_size), 1, err, err_cap) != 0) return -1;
      sc->fc_layer = g->n_phys_layers;
      sc->fc_op = (uint32_t)LLB_FOP_LM_HEAD;
      llb_vk_srv_fc_expect(sc, (uint32_t)LLB_FOP_LM_HEAD, llb_vk_srv_w_quant(&impl->output_w), (uint32_t)sn);
      int lm_rc = llb_vk_srv_linear_w(sc, &impl->output_w, lm_in_bda, sc->d_logits_batch.bda, (uint32_t)sn, V, D, 0u, 1, err, err_cap);
      sc->fc_op = (uint32_t)LLB_FOP_LINEAR;
      if (lm_rc != 0) return sc->fc_rc ? sc->fc_rc : -1;
      int seq2 = 0; for (int r = 0; r < sn; r++) if (sc->host_sel_want[s0 + r] == 2u) seq2++;
      {
        LlbVkR8PC pc; memset(&pc, 0, sizeof pc);
        if (V >= 4096u && sc->d_argmax_part_v.buf && sc->d_argmax_part_i.buf) {
          uint32_t P = 64u;
          uint32_t wb = (seq2 > 0 || lscale <= 0.0f) ? 1u : 0u;
          pc.p0 = sc->d_logits_batch.bda; pc.p1 = sc->d_argmax_tok.bda; pc.p2 = sc->d_argmax_val.bda;
          pc.p4 = sc->d_argmax_part_v.bda; pc.p5 = sc->d_argmax_part_i.bda;
          pc.u0 = V; pc.u1 = (uint32_t)sn; pc.u3 = wb; pc.u4 = P; pc.u7 = 0u; pc.f0 = lscale; pc.f1 = scap;
          if (llb_vk_r8_dispatch(rt, LLB_VKR8_ARGMAX, &pc, P, (uint32_t)sn, 1u, 1, err, err_cap) != 0) return -1;
          pc.u7 = 1u;
          if (llb_vk_r8_dispatch(rt, LLB_VKR8_ARGMAX, &pc, 1u, (uint32_t)sn, 1u, 0, err, err_cap) != 0) return -1;
        } else {
          pc.p0 = sc->d_logits_batch.bda; pc.p1 = sc->d_argmax_tok.bda; pc.p2 = sc->d_argmax_val.bda; pc.u0 = V; pc.u1 = (uint32_t)sn; pc.f0 = lscale; pc.f1 = scap;
          if (llb_vk_r8_dispatch(rt, LLB_VKR8_ARGMAX, &pc, 1u, (uint32_t)sn, 1u, 0, err, err_cap) != 0) return -1;
        }
      }
      llb_vk_prof_end(sc, pq_lm, LLB_VK_PROF_LMHEAD);
      uint64_t am_b = (uint64_t)sn * 4ull, rlb = (uint64_t)V * 4ull;
      uint64_t dl_b = (s0 == 0) ? llb_vk_align_up(stg, 16ull) : 0ull, dl_l = llb_vk_align_up(dl_b + am_b, 16ull), lg_b = (uint64_t)seq2 * rlb;
      if (dl_l + lg_b <= rt->stage_cap) {
        llb_vk_barrier(rt);
        VkBufferCopy ca = { 0ull, dl_b, am_b }; rt->vk.CmdCopyBuffer(rt->cmd, sc->d_argmax_tok.buf, rt->stage_buf, 1u, &ca);
        uint64_t dst_o = dl_l;
        for (int r = 0; r < sn; r++) if (sc->host_sel_want[s0 + r] == 2u) { VkBufferCopy cl = { (uint64_t)r * rlb, dst_o, rlb }; rt->vk.CmdCopyBuffer(rt->cmd, sc->d_logits_batch.buf, rt->stage_buf, 1u, &cl); dst_o += rlb; }
        if (llb_vk_flush(rt, err, err_cap) != 0) return -1;
        llb_vk_prof_collect(sc, M, max_pos);
        memcpy(out->out_argmax + s0, (const uint8_t*)rt->stage_ptr + dl_b, (size_t)am_b);
        if (seq2 > 0) { memcpy(out->out_logits + (size_t)eq2_cur * V, (const uint8_t*)rt->stage_ptr + dl_l, (size_t)lg_b); eq2_cur += seq2; }
      } else {
        if (llb_vk_flush(rt, err, err_cap) != 0 || llb_vk_download_raw(rt, out->out_argmax + s0, sc->d_argmax_tok.buf, 0ull, am_b, err, err_cap) != 0) return -1;
        llb_vk_prof_collect(sc, M, max_pos);
        for (int r = 0; r < sn; r++) if (sc->host_sel_want[s0 + r] == 2u) {
          if (llb_vk_download_raw(rt, out->out_logits + (size_t)(eq2_cur++) * V, sc->d_logits_batch.buf, (uint64_t)r * rlb, rlb, err, err_cap) != 0) return -1;
        }
      }
    }
  }
  if (impl->has_mtp) {
    uint64_t hb = (uint64_t)impl->hc_streams * D * 4ull;
    for (int i = 0; i < in->n_items; i++) {
      int sl = h_items[i*9], p0 = h_items[i*9+3], ml = h_items[i*9+4], m0 = h_items[i*9+5];
      if (sc->ckpt_active[sl]) continue;
      uint64_t prev = sc->d_slot_h_nextn.bda + (uint64_t)sl * hb;
      uint64_t cur = sc->d_mtp_sync_hidden.bda + (uint64_t)m0 * hb;
      // Position p uses trunk hidden p and the observed token at p+1.
      if (p0 > 0 && (!sc->mtp_h_valid[sl] || sc->mtp_kv_pos[sl] != p0 - 1)) {
        sc->mtp_h_valid[sl] = 0u;
        continue;
      }
      if (p0 == 0) sc->mtp_kv_pos[sl] = 0;
      if (p0 > 0 && llb_vk_srv_bda_mtp_sync_kv(sc, sl, in->toks + m0, prev, p0 - 1, 1, err, err_cap) != 0) return -1;
      if (llb_vk_srv_bda_mtp_sync_kv(sc, sl, in->toks + m0 + 1, cur, p0, ml - 1, err, err_cap) != 0) return -1;
      if (llb_vk_cmd_begin(rt, err, err_cap) != 0) return -1;
      VkBufferCopy cp = { (uint64_t)(m0 + ml - 1) * hb, (uint64_t)sl * hb, hb };
      rt->vk.CmdCopyBuffer(rt->cmd, sc->d_mtp_sync_hidden.buf, sc->d_slot_h_nextn.buf, 1u, &cp);
      if (llb_vk_flush(rt, err, err_cap) != 0) return -1;
      sc->mtp_h_valid[sl] = 1u;
    }
  }
  for (int i = 0; i < in->n_items; i++) sc->slot_pos[in->slot_ids[i]] = in->pos0[i] + in->m_per_slot[i];
  if (sc->fc_rc != 0) { snprintf(err, err_cap, "Vulkan fast-path contract violation (rc=%d)", sc->fc_rc); return sc->fc_rc; }
  return 0;
}

static int llb_vk_srv_bda_decode_b1(void* vctx, int slot, int32_t pos, int32_t tok, uint8_t wl, LlbServeOut* out, char* err, size_t cap) {
  int32_t s = (int32_t)slot, p0 = pos, m1 = 1, t1 = tok; uint8_t w1 = wl;
  LlbServeBatchIn in = { 1, &s, &p0, &m1, 1, &t1, &w1 };
  return llb_vk_srv_bda_forward_batch(vctx, &in, out, err, cap);
}

static int llb_vk_srv_bda_slot_checkpoint(void* vctx, int slot, int anchor_pos, char* err, size_t cap) {
  LlbVkServeCtx* sc = (LlbVkServeCtx*)vctx;
  if (!sc || slot < 0 || slot >= sc->geom.max_slots || anchor_pos < 0) { snprintf(err, cap, "bad slot_checkpoint"); return -1; }
  if (sc->ckpt_active[slot]) { snprintf(err, cap, "slot_checkpoint already active on slot %d", slot); return -1; }
  int sb = -1, ts = -1;
  for (int b = 0; b < sc->n_banks; b++) if (!sc->bank_used[b]) { sb = b; break; }
  for (int t = 0; t < sc->max_shadows; t++) if (!sc->trace_used[t]) { ts = t; break; }
  if (sb < 0 || ts < 0) { snprintf(err, cap, "Design-C shadow pool exhausted"); return -1; }
  sc->bank_used[sb] = 1u; sc->trace_used[ts] = 1u; sc->shadow_bank[slot] = sb; sc->trace_slot[slot] = ts;
  sc->ckpt_active[slot] = 1u; sc->ckpt_anchor[slot] = (int32_t)anchor_pos; sc->trace_len[slot] = 0;
  memcpy(sc->ckpt_ple_prev[slot], sc->ple_prev[slot], sizeof sc->ple_prev[slot]);
  if (sc->d_sconv_banks.buf) {
    uint64_t sb_b = (uint64_t)sc->rt->r8.impl->graph.n_logical_visits * 3ull * sc->sc_ch_per_visit * 4ull;
    if (llb_vk_cmd_begin(sc->rt, err, cap) != 0) goto checkpoint_failed;
    VkBufferCopy cp = { (uint64_t)sc->live_bank[slot] * sb_b, (uint64_t)sb * sb_b, sb_b };
    sc->rt->vk.CmdCopyBuffer(sc->rt->cmd, sc->d_sconv_banks.buf, sc->d_sconv_banks.buf, 1u, &cp);
    if (llb_vk_flush(sc->rt, err, cap) != 0) goto checkpoint_failed;
  }
  return 0;
checkpoint_failed:
  sc->bank_used[sb] = 0u; sc->trace_used[ts] = 0u; sc->ckpt_active[slot] = 0u;
  sc->shadow_bank[slot] = -1; sc->trace_slot[slot] = -1;
  return -1;
}

static int llb_vk_srv_bda_slot_rewind(void* vctx, int slot, int32_t new_pos, char* err, size_t cap) {
  LlbVkServeCtx* sc = (LlbVkServeCtx*)vctx;
  if (!sc || slot < 0 || slot >= sc->geom.max_slots || new_pos < 0 || new_pos > sc->geom.max_ctx) { snprintf(err, cap, "bad bda rewind"); return -1; }
  LlbVkRuntime* rt = sc->rt; const LlbVkR8Impl* impl = rt->r8.impl; const LlbComposableGraph* g = &impl->graph;
  uint32_t C = impl->conv_dim, nk = impl->n_k_heads, nv = impl->n_v_heads, ds = impl->d_state, hcd = impl->hc_streams * (uint32_t)rt->meta.hp.n_embd;
  if (new_pos == 0) {
    if (sc->ckpt_active[slot]) { sc->bank_used[sc->shadow_bank[slot]] = 0u; sc->trace_used[sc->trace_slot[slot]] = 0u; sc->ckpt_active[slot] = 0u; sc->shadow_bank[slot] = -1; sc->trace_slot[slot] = -1; sc->trace_len[slot] = 0; }
    int lb = sc->live_bank[slot];
    if (g->has_recurrent_state) {
      if (llb_vk_cmd_begin(rt, err, cap) != 0) return -1;
      uint64_t sb = (uint64_t)nv * ds * ds * 4ull, cb = 4ull * C * 4ull;
      for (int gi = 0; gi < sc->n_gdn_layers; gi++) { rt->vk.CmdFillBuffer(rt->cmd, sc->d_gdn_S_banks[gi].buf, (uint64_t)lb * sb, sb, 0u); rt->vk.CmdFillBuffer(rt->cmd, sc->d_gdn_conv_banks[gi].buf, (uint64_t)lb * cb, cb, 0u); }
      if (sc->d_ple_conv_hist.buf) rt->vk.CmdFillBuffer(rt->cmd, sc->d_ple_conv_hist.buf, (uint64_t)lb * 16ull * hcd * 4ull, 16ull * hcd * 4ull, 0u);
      if (sc->d_sconv_banks.buf) { uint64_t scb = (uint64_t)g->n_logical_visits * 3ull * sc->sc_ch_per_visit * 4ull; rt->vk.CmdFillBuffer(rt->cmd, sc->d_sconv_banks.buf, (uint64_t)lb * scb, scb, 0u); }
      if (llb_vk_flush(rt, err, cap) != 0) return -1;
    }
    for (int k = 0; k < LLB_VK_R8_MAX_PLE_NGRAM; k++) sc->ple_prev[slot][k] = -1;
    sc->mtp_kv_pos[slot] = 0; sc->mtp_h_valid[slot] = 0u;
    int32_t* pt = sc->host_page_table + (size_t)slot * (size_t)sc->max_pages;
    for (int p = 0; p < sc->max_pages; p++) pt[p] = -1;
    sc->slot_n_pages[slot] = 0; sc->pt_dirty[slot] = 1u; sc->slot_pos[slot] = 0; return 0;
  }
  if (sc->ckpt_active[slot]) {
    int32_t keep = new_pos - sc->ckpt_anchor[slot];
    if (keep < 0 || keep > sc->trace_len[slot] || keep > LLB_VKSRV_MAX_TRACE) {
      snprintf(err, cap, "bad Design-C rewind keep=%d (trace_len=%d)", (int)keep, (int)sc->trace_len[slot]); return -1;
    }
    if (keep == 0) {
      memcpy(sc->ple_prev[slot], sc->ckpt_ple_prev[slot], sizeof sc->ple_prev[slot]);
      sc->bank_used[sc->shadow_bank[slot]] = 0u; sc->trace_used[sc->trace_slot[slot]] = 0u;
      sc->shadow_bank[slot] = -1; sc->trace_slot[slot] = -1; sc->ckpt_active[slot] = 0u; sc->trace_len[slot] = 0; sc->slot_pos[slot] = new_pos; return 0;
    }
    if (keep == sc->trace_len[slot]) {
      int ol = sc->live_bank[slot]; sc->live_bank[slot] = sc->shadow_bank[slot]; sc->bank_used[ol] = 0u; sc->trace_used[sc->trace_slot[slot]] = 0u;
      sc->shadow_bank[slot] = -1; sc->trace_slot[slot] = -1; sc->ckpt_active[slot] = 0u;
    } else {
      int lb = sc->live_bank[slot], ts = sc->trace_slot[slot], ap = sc->ckpt_anchor[slot], kp = (int)keep;
      if (llb_vk_cmd_begin(rt, err, cap) != 0) return -1;
      for (int gi = 0; gi < sc->n_gdn_layers; gi++) {
        LlbVkR8PC pc; memset(&pc, 0, sizeof pc); pc.p0 = sc->d_gdn_conv_banks[gi].bda; pc.p1 = sc->d_trace_qkv[gi].bda;
        pc.u0 = (uint32_t)lb; pc.u1 = (uint32_t)ts; pc.u2 = (uint32_t)ap; pc.u3 = (uint32_t)kp; pc.u4 = C; pc.u5 = LLB_VKSRV_MAX_TRACE; pc.u7 = 6u;
        if (llb_vk_r8_dispatch(rt, LLB_VKR8_GDN_CONV_PREP, &pc, (C + 127u) / 128u, 1u, 1u, 1, err, cap) != 0) return -1;
        memset(&pc, 0, sizeof pc); pc.p0 = sc->d_gdn_S_banks[gi].bda + (uint64_t)lb * nv * ds * ds * 4ull;
        pc.p1 = sc->d_trace_cout[gi].bda; pc.p2 = sc->d_trace_dec[gi].bda; pc.p3 = sc->d_trace_bet[gi].bda;
        pc.u0 = (uint32_t)kp; pc.u1 = C; pc.u2 = nk; pc.u3 = nv; pc.u4 = ds; pc.u5 = (uint32_t)ts; pc.u6 = LLB_VKSRV_MAX_TRACE; pc.u7 = 2u;
        if (llb_vk_r8_dispatch(rt, LLB_VKR8_GDN_RECURRENCE, &pc, nv, (ds >= 16u) ? (ds / 16u) : 1u, 1u, 1, err, cap) != 0) return -1;
      }
      if (sc->d_ple_conv_hist.buf && sc->d_trace_ple_normed.buf) {
        LlbVkR8PC pc; memset(&pc, 0, sizeof pc); pc.p0 = sc->d_ple_conv_hist.bda; pc.p1 = sc->d_trace_ple_normed.bda;
        pc.u0 = (uint32_t)lb; pc.u1 = (uint32_t)ts; pc.u2 = (uint32_t)ap; pc.u3 = (uint32_t)kp; pc.u4 = hcd; pc.u5 = LLB_VKSRV_MAX_TRACE; pc.u7 = 5u;
        if (llb_vk_r8_dispatch(rt, LLB_VKR8_PLE_OPS, &pc, (hcd + 255u) / 256u, 1u, 1u, 1, err, cap) != 0) return -1;
      }
      if (sc->d_sconv_banks.buf && sc->d_sconv_trace.buf) {
        uint64_t sb = (uint64_t)g->n_logical_visits * 3ull * sc->sc_ch_per_visit * 4ull, tb = (uint64_t)LLB_VKSRV_MAX_TRACE * g->n_logical_visits * sc->sc_ch_per_visit * 4ull;
        LlbVkR8PC pc; memset(&pc, 0, sizeof pc); pc.p0 = sc->d_sconv_banks.bda + (uint64_t)lb * sb; pc.p1 = sc->d_sconv_trace.bda + (uint64_t)ts * tb;
        pc.u0 = g->n_logical_visits; pc.u1 = sc->sc_ch_per_visit; pc.u2 = (uint32_t)kp; pc.u7 = 2u;
        if (llb_vk_r8_dispatch(rt, LLB_VKR8_SHORTCONV4_RELPOS, &pc, (sc->sc_ch_per_visit + 127u) / 128u, g->n_logical_visits, 1u, 1, err, cap) != 0) return -1;
      }
      if (llb_vk_flush(rt, err, cap) != 0) return -1;
      memcpy(sc->ple_prev[slot], sc->ckpt_ple_prev[slot], sizeof sc->ple_prev[slot]);
      int n_prev = impl->ex.ple_ngram_size - 1;
      for (int t = 0; t < kp && t < LLB_VKSRV_MAX_TRACE; t++) { for (int s = n_prev - 1; s > 0; s--) sc->ple_prev[slot][s] = sc->ple_prev[slot][s - 1]; if (n_prev > 0) sc->ple_prev[slot][0] = sc->trace_toks[slot][t]; }
      sc->bank_used[sc->shadow_bank[slot]] = 0u; sc->trace_used[sc->trace_slot[slot]] = 0u; sc->shadow_bank[slot] = -1; sc->trace_slot[slot] = -1; sc->ckpt_active[slot] = 0u;
    }
    if (impl->has_mtp && keep >= 1 && keep <= LLB_VKSRV_MAX_TRACE) {
      int anchor = sc->ckpt_anchor[slot];
      if (anchor > 0 && (!sc->mtp_h_valid[slot] || sc->mtp_kv_pos[slot] != anchor - 1)) {
        sc->mtp_h_valid[slot] = 0u;
        sc->trace_len[slot] = 0;
        sc->slot_pos[slot] = new_pos;
        return 0;
      }
      uint64_t hb = (uint64_t)hcd * 4ull, hvo = (uint64_t)slot * LLB_VKSRV_MAX_TRACE * hb;
      if (anchor > 0 && llb_vk_srv_bda_mtp_sync_kv(sc, slot, sc->trace_toks[slot],
          sc->d_slot_h_nextn.bda + (uint64_t)slot * hb, anchor - 1, 1, err, cap) != 0) return -1;
      if (keep > 1 && llb_vk_srv_bda_mtp_sync_kv(sc, slot, sc->trace_toks[slot] + 1, sc->d_slot_h_verify.bda + hvo, sc->ckpt_anchor[slot], keep - 1, err, cap) != 0) return -1;
      if (llb_vk_cmd_begin(rt, err, cap) != 0) return -1;
      VkBufferCopy reg = { hvo + (uint64_t)(keep - 1) * hb, (uint64_t)slot * hb, hb };
      rt->vk.CmdCopyBuffer(rt->cmd, sc->d_slot_h_verify.buf, sc->d_slot_h_nextn.buf, 1u, &reg);
      if (llb_vk_flush(rt, err, cap) != 0) return -1;
      sc->mtp_h_valid[slot] = 1u;
    }
    sc->trace_len[slot] = 0;
  }
  sc->slot_pos[slot] = new_pos; return 0;
}

static int llb_vk_srv_bda_state_xfer(LlbVkServeCtx* sc, int slot, void* buf, size_t nbytes, int is_save, int new_pos, char* err, size_t cap) {
  if (!sc || slot < 0 || slot >= sc->geom.max_slots || !buf || nbytes < sc->geom.recurrent_state_bytes || (!is_save && new_pos < 0)) {
    snprintf(err, cap, "bda state_%s bad args", is_save ? "save" : "restore"); return -1;
  }
  if (llb_cg_graph_has_op(&sc->rt->r8.impl->graph, LLB_OP_ATTN_QSA_INDEXER)) {
    snprintf(err, cap, "QSA prefix history is slot-local"); return -1;
  }
  if (!is_save && sc->ckpt_active[slot]) { sc->bank_used[sc->shadow_bank[slot]] = 0u; sc->trace_used[sc->trace_slot[slot]] = 0u; sc->ckpt_active[slot] = 0u; sc->shadow_bank[slot] = -1; sc->trace_slot[slot] = -1; sc->trace_len[slot] = 0; }
  LlbVkRuntime* rt = sc->rt; const LlbVkR8Impl* impl = rt->r8.impl; int lb = sc->live_bank[slot]; uint8_t* p = (uint8_t*)buf;
  uint64_t sb = (uint64_t)impl->n_v_heads * impl->d_state * impl->d_state * 4ull, cb = 4ull * impl->conv_dim * 4ull;
  for (int gi = 0; gi < sc->n_gdn_layers; gi++) {
    if ((is_save ? llb_vk_download_raw(rt, p, sc->d_gdn_S_banks[gi].buf, (uint64_t)lb * sb, sb, err, cap)
                 : llb_vk_upload_raw(rt, sc->d_gdn_S_banks[gi].buf, (uint64_t)lb * sb, p, sb, err, cap)) != 0) return -1;
    p += sb;
    if ((is_save ? llb_vk_download_raw(rt, p, sc->d_gdn_conv_banks[gi].buf, (uint64_t)lb * cb, cb, err, cap)
                 : llb_vk_upload_raw(rt, sc->d_gdn_conv_banks[gi].buf, (uint64_t)lb * cb, p, cb, err, cap)) != 0) return -1;
    p += cb;
  }
  if (sc->d_ple_conv_hist.buf) {
    uint64_t rb = (uint64_t)impl->hc_streams * (uint64_t)rt->meta.hp.n_embd * 4ull, ring_b = 16ull * rb;
    if ((size_t)(p - (uint8_t*)buf) + (size_t)ring_b + 64u > nbytes) { snprintf(err, cap, "ple ring state buf too small"); return -1; }
    int32_t spos = is_save ? sc->slot_pos[slot] : new_pos;
    if ((is_save ? llb_vk_download_raw(rt, p, sc->d_ple_conv_hist.buf, (uint64_t)lb * ring_b, ring_b, err, cap)
                 : llb_vk_upload_raw(rt, sc->d_ple_conv_hist.buf, (uint64_t)lb * ring_b, p, ring_b, err, cap)) != 0) return -1;
    p += ring_b;
    if (is_save) {
      memset(p, 0, 64u); memcpy(p, "CGR2", 4); memcpy(p + 4, &spos, 4); memcpy(p + 8, sc->ple_prev[slot], sizeof sc->ple_prev[slot]);
      memcpy(p + 40, &sc->mtp_kv_pos[slot], 4); memcpy(p + 44, &sc->mtp_h_valid[slot], 1);
    } else if (memcmp(p, "CGR2", 4) == 0) {
      memcpy(sc->ple_prev[slot], p + 8, sizeof sc->ple_prev[slot]);
      memcpy(&sc->mtp_kv_pos[slot], p + 40, 4); memcpy(&sc->mtp_h_valid[slot], p + 44, 1);
    }
    p += 64u;
  }
  if (sc->d_sconv_banks.buf) {
    uint64_t scb = (uint64_t)impl->graph.n_logical_visits * 3ull * sc->sc_ch_per_visit * 4ull;
    if ((size_t)(p - (uint8_t*)buf) + (size_t)scb > nbytes) { snprintf(err, cap, "sconv state buf too small"); return -1; }
    if ((is_save ? llb_vk_download_raw(rt, p, sc->d_sconv_banks.buf, (uint64_t)lb * scb, scb, err, cap)
                 : llb_vk_upload_raw(rt, sc->d_sconv_banks.buf, (uint64_t)lb * scb, p, scb, err, cap)) != 0) return -1;
  }
  if (!is_save) sc->slot_pos[slot] = new_pos;
  return 0;
}

static int llb_vk_srv_bda_state_save(void* vctx, int slot, void* dst, size_t n, char* err, size_t cap) { return llb_vk_srv_bda_state_xfer((LlbVkServeCtx*)vctx, slot, dst, n, 1, 0, err, cap); }
static int llb_vk_srv_bda_state_restore(void* vctx, int slot, const void* src, size_t n, int pos, char* err, size_t cap) { return llb_vk_srv_bda_state_xfer((LlbVkServeCtx*)vctx, slot, (void*)(uintptr_t)src, n, 0, pos, err, cap); }

static int llb_vk_srv_bda_warm_xfer(LlbVkServeCtx* sc, const int32_t* pbs, int nb, void* buf, size_t n, int is_save, char* err, size_t cap) {
  if (!sc || nb < 0) { snprintf(err, cap, "bda warm bad args"); return -1; }
  uint64_t bpb = (uint64_t)sc->geom.bytes_per_block_all_layers;
  if (nb == 0 || bpb == 0ull) return 0;
  if (!pbs || !buf || n < (size_t)nb * (size_t)bpb) { snprintf(err, cap, "bda warm short buf"); return -1; }
  uint8_t* bp = (uint8_t*)buf;
  for (int i = 0; i < nb; i++) {
    if (pbs[i] < 0 || pbs[i] >= sc->geom.n_phys_blocks) { snprintf(err, cap, "bda warm pb OOB"); return -1; }
    if ((is_save ? llb_vk_download_raw(sc->rt, bp + (size_t)i * (size_t)bpb, sc->paged_kv_pool.buf, (uint64_t)pbs[i] * bpb, bpb, err, cap)
                 : llb_vk_upload_raw(sc->rt, sc->paged_kv_pool.buf, (uint64_t)pbs[i] * bpb, bp + (size_t)i * (size_t)bpb, bpb, err, cap)) != 0) return -1;
  }
  return 0;
}
static int llb_vk_srv_bda_warm_save(void* vctx, const int32_t* pbs, int nb, void* dst, size_t n, char* err, size_t cap) { return llb_vk_srv_bda_warm_xfer((LlbVkServeCtx*)vctx, pbs, nb, dst, n, 1, err, cap); }
static int llb_vk_srv_bda_warm_restore(void* vctx, const int32_t* pbs, int nb, const void* src, size_t n, char* err, size_t cap) { return llb_vk_srv_bda_warm_xfer((LlbVkServeCtx*)vctx, pbs, nb, (void*)(uintptr_t)src, n, 0, err, cap); }

static int llb_vk_srv_bda_mtp_propose_impl(LlbVkServeCtx* sc, int slot, int32_t pos, int32_t cur_tok, int k_max, int32_t* out_toks, char* err, size_t cap) {
  LlbVkRuntime* rt = sc->rt; const LlbVkR8Impl* impl = rt->r8.impl; const LlbComposableGraph* g = &impl->graph; const LlbCgHParams* hp = &rt->meta.hp;
  uint32_t D = (uint32_t)hp->n_embd, V = impl->v_active;
  int K = (k_max > 8) ? 8 : k_max; if (pos + K >= sc->geom.max_ctx) K = sc->geom.max_ctx - pos - 1; if (K <= 0) return 0;

  if (g->proposer_kind == LLB_PROPOSER_MTP_BLK40) {
    if (!impl->has_mtp || !sc->mtp_h_valid[slot] || pos <= 0 || sc->mtp_kv_pos[slot] != pos - 1) return 0;
    const LlbVkR8Layer* ML = &impl->mtp_layer;
    LlbLayerOpSpec mls = llb_vk_srv_bda_mtp_spec(ML);
    uint32_t hc = impl->hc_streams, Vd = (impl->d_mtp_top_ids.buf && impl->mtp_n_vocab_draft) ? impl->mtp_n_vocab_draft : V;
    uint64_t hb = (uint64_t)hc * D * 4ull, rids = (impl->d_mtp_top_ids.buf && impl->mtp_n_vocab_draft) ? impl->d_mtp_top_ids.bda : 0ull;
    if (llb_vk_cmd_begin(rt, err, cap) != 0) return -1;
    VkBufferCopy rc = { (uint64_t)slot * hb, 0ull, hb }; rt->vk.CmdCopyBuffer(rt->cmd, sc->d_slot_h_nextn.buf, sc->d_mtp_h_cur.buf, 1u, &rc);
    if (llb_vk_flush(rt, err, cap) != 0) return -1;
    int32_t tok = cur_tok;
    for (int k = 0; k < K; k++) {
      int32_t p_mtp = pos - 1 + k, tm[2] = { slot, p_mtp };
      if (llb_vk_upload_raw(rt, rt->d_tok.buf, 0ull, &tok, 4ull, err, cap) != 0 || llb_vk_upload_raw(rt, sc->d_tok_meta.buf, 0ull, tm, 8ull, err, cap) != 0 || llb_vk_cmd_begin(rt, err, cap) != 0) return -1;
      rt->r8.impl->args_ring_pos = 0ull;
      if (llb_vk_srv_bda_embed(rt, sc->d_mtp_tok_emb.bda, 1u, 1u, 0, 1.0f, err, cap) != 0) return -1;
      LlbVkR8PC pc; memset(&pc, 0, sizeof pc); pc.p0 = sc->d_mtp_tok_emb.bda; pc.p1 = sc->d_mtp_h_cur.bda; pc.p2 = ML->nextn_enorm.bda; pc.p3 = ML->nextn_hnorm.bda; pc.p4 = sc->d_mtp_eh_cat.bda;
      pc.u0 = 1u; pc.u1 = hc; pc.u2 = D; pc.f0 = hp->rms_eps;
      if (llb_vk_r8_dispatch(rt, LLB_VKR8_SPEC_MTP, &pc, hc, 1u, 1u, 1, err, cap) != 0) return -1;
      if (ML->nextn_eh_proj.euq.ty && llb_vk_srv_fwht(sc, sc->d_mtp_eh_cat.bda, hc, 2u * D, 0u, 0, 1, err, cap) != 0) return -1;
      if (llb_vk_srv_linear_w(sc, &ML->nextn_eh_proj, sc->d_mtp_eh_cat.bda, rt->d_res.bda, hc, D, 2u * D, 0u, 1, err, cap) != 0) return -1;
      if (llb_vk_srv_bda_hc_mix(sc, rt->d_res.bda, 0ull, 0ull, 0, ML->hc_attn_norm.bda, &ML->hc_attn_di, &ML->hc_attn_up, rt->d_x.bda, sc->d_hc_inj.bda, 1u, err, cap) != 0) return -1;
      if (llb_vk_srv_bda_run_attn(sc, ML, &mls, 0u, -1, rt->d_x.bda, rt->d_x.bda, rt->d_x.bda, 1u, p_mtp, 0, sc->d_mtp_kv_pool.bda, sc->mtp_kv_bpb, 0u, 16u * sc->mtp_kv_row_b, sc->mtp_kv_row_b, sc->d_spec_kv.bda, (uint32_t)(pos - 1), 8u, 0, 0, err, cap) != 0) return -1;
      if (llb_vk_srv_bda_hc_mix(sc, rt->d_res.bda, rt->d_sub_out.bda, sc->d_hc_inj.bda, 1, ML->hc_ffn_norm.bda, &ML->hc_ffn_di, &ML->hc_ffn_up, rt->d_x.bda, sc->d_hc_inj.bda, 1u, err, cap) != 0) return -1;
      if (ML->is_moe && llb_vk_srv_bda_run_moe(sc, ML, &mls, impl->d_mtp_moe_desc.bda, rt->d_x.bda, rt->d_x.bda, rt->d_sub_out.bda, 1u, 0, err, cap) != 0) return -1;
      const LlbVkTensor *hhn = ML->nextn_hc_norm.buf ? &ML->nextn_hc_norm : &impl->out_hc_norm, *hhd = ML->nextn_hc_down.buf ? &ML->nextn_hc_down : &impl->out_hc_down, *hhu = ML->nextn_hc_up.buf ? &ML->nextn_hc_up : &impl->out_hc_up;
      if (llb_vk_srv_bda_hc_mix(sc, rt->d_res.bda, rt->d_sub_out.bda, sc->d_hc_inj.bda, 1, hhn->bda, hhd, hhu, rt->d_x.bda, 0ull, 1u, err, cap) != 0) return -1;
      llb_vk_barrier(rt);
      VkBufferCopy ch = { 0ull, 0ull, hb }; rt->vk.CmdCopyBuffer(rt->cmd, rt->d_res.buf, sc->d_mtp_h_cur.buf, 1u, &ch);
      if (impl->output_w.euq.ty && llb_vk_srv_fwht(sc, rt->d_x.bda, 1u, D, 0u, 0, 1, err, cap) != 0) return -1;
      if (llb_vk_r8_linear_w_ids(rt, &impl->output_w, rt->d_x.bda, sc->d_logits_batch.bda, rids, 1u, Vd, D, 0u, 1, err, cap) != 0) return -1;
      memset(&pc, 0, sizeof pc); pc.p0 = sc->d_logits_batch.bda; pc.p1 = sc->d_argmax_tok.bda; pc.p2 = sc->d_argmax_val.bda; pc.p3 = rids;
      pc.u0 = Vd; pc.u1 = 1u; pc.u2 = rids ? 1u : 0u; pc.f0 = 1.0f; pc.f1 = g->logit_softcap;
      if (llb_vk_r8_dispatch(rt, LLB_VKR8_ARGMAX, &pc, 1u, 1u, 1u, 0, err, cap) != 0 || llb_vk_flush(rt, err, cap) != 0 || llb_vk_download_raw(rt, &tok, sc->d_argmax_tok.buf, 0ull, 4ull, err, cap) != 0) return -1;
      if (tok < 0 || (uint32_t)tok >= V) return k; out_toks[k] = tok; if (tok == hp->eos_token_id || tok == hp->eot_token_id) return k + 1;
    }
    return K;
  }

  if (g->proposer_kind == LLB_PROPOSER_SELF_DRAFT_4L || g->proposer_kind == LLB_PROPOSER_GEMMA4_KVBORROW_MTP) {
    uint16_t nv = g->n_logical_visits, fl = 0u, ll = 0u;
    for (uint16_t vi = 0u; vi < nv; vi++) if (g->visits[vi].flags & LLB_VISIT_FLAG_IN_LOOP) { if (!fl) fl = vi; ll = vi; }
    uint16_t picks[4] = { 0u, (fl > 0u) ? (uint16_t)(fl - 1u) : (uint16_t)(nv / 3u), (ll > fl) ? ll : (uint16_t)((2u * nv) / 3u), (uint16_t)(nv ? nv - 1u : 0u) };
    int np = (nv >= 4u) ? 4 : (int)nv, do_en = (impl->tok_embd_norm.buf != VK_NULL_HANDLE || rt->spec.embed_norm);
    uint64_t bpb = (uint64_t)sc->geom.bytes_per_block_all_layers; int32_t tok = cur_tok;
    for (int step = 0; step < K; step++) {
      int32_t cur_pos = pos + step, tm[2] = { slot, cur_pos };
      if (llb_vk_upload_raw(rt, rt->d_tok.buf, 0ull, &tok, 4ull, err, cap) != 0 || llb_vk_upload_raw(rt, sc->d_tok_meta.buf, 0ull, tm, 8ull, err, cap) != 0 || llb_vk_cmd_begin(rt, err, cap) != 0) return -1;
      rt->r8.impl->args_ring_pos = 0ull;
      if (llb_vk_srv_bda_embed(rt, sc->d_sd_h.bda, 1u, 1u, do_en, (g->embed_scale > 0.0f) ? g->embed_scale : 1.0f, err, cap) != 0) return -1;
      for (int pi = 0; pi < np; pi++) {
        uint16_t v = picks[pi], ip = g->visits[v].phys_layer;
        if (g->layers[ip].kv_donor_layer >= 0) { v = (uint16_t)g->layers[ip].kv_donor_layer; ip = g->visits[v].phys_layer; }
        const LlbLayerOpSpec* LS = &g->layers[ip]; const LlbVkR8Layer* L = &impl->layers[ip];
        if (LS->token_mixer != LLB_TMIX_ATTN) continue;
        uint64_t soff = (uint64_t)pi * 16ull * (uint64_t)sc->geom.max_kv_row_bytes;
        if (llb_vk_srv_bda_rmsnorm(rt, sc->d_sd_h.bda, L->attn_norm.bda, rt->d_x.bda, 1u, D, hp->rms_eps, err, cap) != 0) return -1;
        if (llb_vk_srv_bda_run_attn(sc, L, LS, v, -1, rt->d_x.bda, rt->d_x.bda, rt->d_x.bda, 1u, cur_pos, 0, sc->paged_kv_pool.bda, bpb, sc->kv_k_off[v], sc->kv_v_off[v], sc->kv_row_b[v], sc->d_spec_kv.bda + soff, (uint32_t)pos, 8u, 1, 0, err, cap) != 0) return -1;
        if (g->stream_topo == LLB_STREAM_ATTNRES_LOOP) {
          if (llb_vk_srv_bda_sconv_post(sc, rt->d_sub_out.bda, L->attn_post_conv.bda, 0ull, 0u, sc->d_sd_h.bda, 1u, v, 1u, err, cap) != 0) return -1;
          if (llb_vk_srv_bda_rmsnorm(rt, sc->d_sd_h.bda, L->ffn_norm.bda, rt->d_x.bda, 1u, D, hp->rms_eps, err, cap) != 0) return -1;
          uint64_t md = impl->d_moe_descs.buf ? (impl->d_moe_descs.bda + (uint64_t)ip * sizeof(LlbVkR8MoeDesc)) : 0ull;
          if (llb_vk_srv_bda_run_moe(sc, L, LS, md, rt->d_x.bda, rt->d_x.bda, rt->d_sub_out.bda, 1u, 0, err, cap) != 0) return -1;
          if (llb_vk_srv_bda_sconv_post(sc, rt->d_sub_out.bda, L->ffn_post_conv.bda, 0ull, 0u, sc->d_sd_h.bda, 1u, v, 1u, err, cap) != 0) return -1;
        } else {
          LlbVkR8PC pc; memset(&pc, 0, sizeof pc); pc.p0 = rt->d_sub_out.bda; pc.p1 = L->attn_post_norm.buf ? L->attn_post_norm.bda : rt->d_dummy.bda;
          pc.p2 = sc->d_sd_h.bda; pc.p3 = L->ffn_norm.bda; pc.p4 = rt->d_x.bda; pc.u0 = 1u; pc.u1 = D; pc.u2 = 1u; pc.u3 = L->attn_post_norm.buf ? 1u : 0u; pc.f0 = hp->rms_eps; pc.f1 = hp->rms_eps;
          if (llb_vk_r8_dispatch(rt, LLB_VKR8_RMSNORM_RES, &pc, 1u, 1u, 1u, 1, err, cap) != 0) return -1;
          if (llb_vk_srv_bda_run_dense(sc, L, (uint32_t)LS->ffn_act, LS->ffn_hidden ? LS->ffn_hidden : (uint32_t)hp->n_ff, rt->d_x.bda, rt->d_sub_out.bda, 1u, 0, err, cap) != 0) return -1;
          memset(&pc, 0, sizeof pc); pc.p0 = rt->d_sub_out.bda; pc.p1 = L->ffn_post_norm.buf ? L->ffn_post_norm.bda : rt->d_dummy.bda;
          pc.p2 = sc->d_sd_h.bda; pc.p3 = rt->d_dummy.bda; pc.p4 = rt->d_x.bda; pc.u0 = 1u; pc.u1 = D; pc.u2 = 1u; pc.u3 = L->ffn_post_norm.buf ? 1u : 0u; pc.f0 = hp->rms_eps; pc.f1 = hp->rms_eps;
          if (llb_vk_r8_dispatch(rt, LLB_VKR8_RMSNORM_RES, &pc, 1u, 1u, 1u, 1, err, cap) != 0) return -1;
        }
      }
      if (llb_vk_srv_bda_rmsnorm(rt, sc->d_sd_h.bda, rt->output_norm.bda, rt->d_x.bda, 1u, D, hp->rms_eps, err, cap) != 0) return -1;
      if (impl->output_w.euq.ty && llb_vk_srv_fwht(sc, rt->d_x.bda, 1u, D, 0u, 0, 1, err, cap) != 0) return -1;
      if (llb_vk_srv_linear_w(sc, &impl->output_w, rt->d_x.bda, sc->d_logits_batch.bda, 1u, V, D, 0u, 1, err, cap) != 0) return -1;
      LlbVkR8PC pa; memset(&pa, 0, sizeof pa); pa.p0 = sc->d_logits_batch.bda; pa.p1 = sc->d_argmax_tok.bda; pa.p2 = sc->d_argmax_val.bda; pa.u0 = V; pa.u1 = 1u; pa.f0 = 1.0f; pa.f1 = g->logit_softcap;
      if (llb_vk_r8_dispatch(rt, LLB_VKR8_ARGMAX, &pa, 1u, 1u, 1u, 0, err, cap) != 0 || llb_vk_flush(rt, err, cap) != 0 || llb_vk_download_raw(rt, &tok, sc->d_argmax_tok.buf, 0ull, 4ull, err, cap) != 0) return -1;
      if (tok < 0 || (uint32_t)tok >= V) return step; out_toks[step] = tok; if (tok == hp->eos_token_id || tok == hp->eot_token_id) return step + 1;
    }
    return K;
  }
  return 0;
}

static int llb_vk_srv_bda_mtp_propose(void* vctx, int slot, int32_t pos, int32_t cur_tok, int k_max, int32_t* out_toks, char* err, size_t cap) {
  LlbVkServeCtx* sc = (LlbVkServeCtx*)vctx;
  if (!sc || !sc->rt || !out_toks || slot < 0 || slot >= sc->geom.max_slots || pos < 0 || k_max <= 0) return 0;
  int prev_skip = sc->fc_skip_rec;
  sc->fc_skip_rec = 1;
  int rc = llb_vk_srv_bda_mtp_propose_impl(sc, slot, pos, cur_tok, k_max, out_toks, err, cap);
  sc->fc_skip_rec = prev_skip;
  return rc;
}

static inline int llb_vk_srv_euq64_enabled(int exact_mode, const char* no_fused) {
  return !exact_mode && (!no_fused || strcmp(no_fused, "1") != 0);
}

static inline int llb_vk_srv_euq64_init(LlbVkServeCtx* sc, char* err, size_t cap) {
  LlbVkRuntime* rt = sc->rt;
  if (!llb_vk_srv_euq64_enabled(sc->exact_mode, getenv("EE_VK_NO_FUSED")) ||
      rt->spec.is_mobile || rt->r8.euq_group_size != 64 ||
      rt->props.apiVersion < VK_API_VERSION_1_3 ||
      !rt->vk.GetPhysicalDeviceProperties2 || !rt->vk.GetPhysicalDeviceFeatures2)
    return 0;

  VkPhysicalDeviceSubgroupSizeControlProperties sizes = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES };
  VkPhysicalDeviceSubgroupProperties sg = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES, .pNext = &sizes };
  VkPhysicalDeviceProperties2 props = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &sg };
  rt->vk.GetPhysicalDeviceProperties2(rt->phys, &props);
  VkPhysicalDeviceSubgroupSizeControlFeatures control = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES };
  VkPhysicalDeviceFeatures2 features = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &control };
  rt->vk.GetPhysicalDeviceFeatures2(rt->phys, &features);
  // The runtime's VkDevice leaves subgroup size control disabled. Physical
  // support alone cannot authorize a pipeline override. SPIR-V 1.6 supplies
  // full subgroups for our 128- and 256-thread groups when the width is fixed.
  if (sizes.minSubgroupSize != 32u || sizes.maxSubgroupSize != 32u) return 0;
  const VkSubgroupFeatureFlags required = VK_SUBGROUP_FEATURE_BASIC_BIT |
      VK_SUBGROUP_FEATURE_SHUFFLE_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT;
  if (sg.subgroupSize != 32u || !(sg.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) ||
      (sg.supportedOperations & required) != required) return 0;

  const LlbComposableGraph* graph = &rt->r8.impl->graph;
  uint32_t signature = 2166136261u;
  for (uint32_t i = 0; i < graph->n_logical_visits; ++i) {
    const LlbVisitEntry* visit = &graph->visits[i];
    const LlbLayerOpSpec* layer = &graph->layers[visit->phys_layer];
    const uint32_t values[] = { visit->phys_layer, visit->flags, layer->token_mixer, layer->head_dim, layer->attn_flags };
    for (size_t j = 0; j < sizeof values / sizeof values[0]; ++j)
      signature = (signature ^ values[j]) * 16777619u;
  }

  char prefixes[2][32];
  snprintf(prefixes[0], sizeof prefixes[0], "r8_attn_euq64_%08x_", signature);
  snprintf(prefixes[1], sizeof prefixes[1], "r8_gdn_euq64_%08x_", signature);
  LlbVkServeEuq64* outputs[] = { &sc->attn_euq64, &sc->gdn_euq64 };
  for (int i = 0; i < rt->spec.n_r8_shaders && i < LLB_VK_R8_MAX_SHADERS; ++i) {
    const LlbVkR8ShaderBlob* blob = &rt->spec.r8_shaders[i];
    if (!blob->name) continue;
    for (size_t j = 0; j < sizeof outputs / sizeof outputs[0]; ++j) {
      size_t prefix_len = strlen(prefixes[j]);
      if (outputs[j]->pipe || strncmp(blob->name, prefixes[j], prefix_len) != 0) continue;
      const char* mask = blob->name + prefix_len;
      if (!*mask || mask[strspn(mask, "0123456789abcdef")] ||
          !blob->data || blob->size < 20u || (blob->size & 3u)) {
        snprintf(err, cap, "invalid Vulkan EUQ64 shader '%s'", blob->name);
        return -1;
      }
      VkShaderModuleCreateInfo smci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
          .codeSize = blob->size, .pCode = (const uint32_t*)blob->data };
      VkShaderModule module = VK_NULL_HANDLE;
      if (rt->vk.CreateShaderModule(rt->dev, &smci, NULL, &module) != VK_SUCCESS) {
        snprintf(err, cap, "vkCreateShaderModule('%s') failed", blob->name);
        return -1;
      }
      VkComputePipelineCreateInfo cp = { .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
          .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                     .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = module, .pName = "main" },
          .layout = rt->r8.impl->bda_layout, .basePipelineIndex = -1 };
      VkResult result = rt->vk.CreateComputePipelines(rt->dev, VK_NULL_HANDLE, 1u, &cp, NULL, &outputs[j]->pipe);
      rt->vk.DestroyShaderModule(rt->dev, module, NULL);
      if (result != VK_SUCCESS) {
        snprintf(err, cap, "vkCreateComputePipelines('%s')=%d", blob->name, (int)result);
        return -1;
      }
      outputs[j]->visit_mask = mask;
    }
  }
  return 0;
}

static inline int llb_vk_serve_attach_bda(LlbVkRuntime* rt, int owns_rt, const LlbServeConfig* cfg_in, LlbServeEngine* out_engine, char* err, size_t err_cap) {
  LlbServeConfig cfg = cfg_in ? *cfg_in : llb_serve_config_default();
  const LlbVkR8Impl* impl = rt->r8.impl; const LlbComposableGraph* g = &impl->graph; const LlbCgHParams* hp = &rt->meta.hp;
  int kv_fmt = (cfg.kv_fmt == LLB_KV_FMT_Q8_36) ? LLB_KV_FMT_Q8_36 : LLB_KV_FMT_FP16;
  int max_slots = (cfg.max_batch > 0 && cfg.max_batch <= LLB_SERVE_MAX_SLOTS) ? cfg.max_batch : 8;
  int max_ctx = (rt->ctx_cap > 0) ? rt->ctx_cap : 4096; if (hp->n_ctx > 0 && max_ctx > hp->n_ctx) max_ctx = hp->n_ctx; if (max_ctx < 16) max_ctx = 16;
  int max_pages = (max_ctx + 15) / 16;
  LlbVkServeCtx* sc = (LlbVkServeCtx*)calloc(1, sizeof(LlbVkServeCtx));
  if (!sc) { snprintf(err, err_cap, "oom bda serve ctx"); return -1; }
  sc->rt = rt; sc->owns_rt = owns_rt; sc->use_bda_graph = 1; sc->exact_mode = cfg.exact_mode ? 1 : 0; rt->r8.impl->exact_mode = sc->exact_mode;
  sc->max_pages = max_pages; sc->lm_stripe = LLB_SERVE_LM_STRIPE; sc->n_gdn_layers = rt->r8.n_gdn_layers; sc->n_qsa_layers = (int)g->n_kv_layers;
  if (llb_cg_graph_fill_kv_geom(g, (kv_fmt == LLB_KV_FMT_Q8_36) ? 1u : 2u, &sc->geom) != 0) { snprintf(err, err_cap, "fill_kv_geom failed"); sc->owns_rt = 0; llb_vk_serve_destroy(sc); return -1; }
  sc->geom.n_vocab = (int)impl->v_active; sc->geom.max_slots = max_slots; sc->geom.max_ctx = max_ctx; sc->geom.max_batch_tokens = LLB_VK_M_MAX; sc->geom.has_b1_graph = 1; sc->geom.vram_weights_bytes = rt->vram_weights_bytes;

  uint32_t cur_off = 0u;
  for (uint16_t v = 0; v < g->n_logical_visits; v++) {
    const LlbLayerOpSpec* LS = &g->layers[g->visits[v].phys_layer];
    if (LS->token_mixer != LLB_TMIX_ATTN) continue;
    int16_t dn = sc->geom.shared_kv_donor[v];
    if (dn >= 0) { sc->kv_k_off[v] = sc->kv_k_off[dn]; sc->kv_v_off[v] = sc->kv_v_off[dn]; sc->kv_row_b[v] = sc->kv_row_b[dn]; }
    else {
      uint32_t rb = (uint32_t)llb_serve_kv_row_bytes(kv_fmt, (int)LS->n_head_kv, (int)LS->head_dim);
      sc->kv_row_b[v] = rb; sc->kv_k_off[v] = cur_off; cur_off += 16u * rb;
      sc->kv_v_off[v] = (LS->attn_flags & LLB_ATTN_FLAG_K_EQ_V) ? sc->kv_k_off[v] : (cur_off += 16u * rb, cur_off - 16u * rb);
    }
  }
  size_t bpb = sc->geom.bytes_per_block_all_layers; uint64_t heap = llb_vk_serve_total_device_heap(rt);
  uint64_t head = (heap > (8192ull << 20)) ? (1280ull << 20) : (384ull << 20);
  uint64_t free_est = (heap > rt->vram_weights_bytes + head) ? (heap - rt->vram_weights_bytes - head) : (128ull << 20);
  uint64_t bud = (cfg.kv_mem_mb > 0) ? ((uint64_t)cfg.kv_mem_mb << 20) : free_est;
  int npb = 1;
  if (bpb > 0u) {
    uint64_t want = (uint64_t)(max_slots + 1) * (uint64_t)max_pages, can = bud / (uint64_t)bpb;
    if (can < want) want = can;
    if (want == 0ull) { snprintf(err, err_cap, "VRAM budget < 1 KV block"); sc->owns_rt = 0; llb_vk_serve_destroy(sc); return -1; }
    npb = (int)(want > (uint64_t)INT_MAX ? (uint64_t)INT_MAX : want);
  }
  sc->geom.n_phys_blocks = npb; sc->geom.vram_kv_bytes = (uint64_t)npb * (uint64_t)bpb;

  if (llb_vk_srv_euq64_init(sc, err, err_cap) != 0) goto init_failed;
  {
    const char* ts_env = getenv("EE_VK_TILE_IR_SPLICE");
    sc->vk_tile_splice_on = (!ts_env || strcmp(ts_env, "0") != 0) ? 1 : 0;
    uint32_t max_wg_inv = rt->props.limits.maxComputeWorkGroupInvocations;
    uint32_t max_wg_x   = rt->props.limits.maxComputeWorkGroupSize[0];
    uint32_t max_smem   = rt->props.limits.maxComputeSharedMemorySize;
    int can_256 = (max_wg_inv >= 256u && max_wg_x >= 256u) ? 1 : 0;
    int can_512 = (max_wg_inv >= 512u && max_wg_x >= 512u) ? 1 : 0;
    int can_cm  = (rt->has_coopmat_f16 && rt->subgroup_size == 32u && !rt->spec.is_mobile && can_256) ? 1 : 0;
    int can_sg  = (rt->has_subgroup_arith && rt->has_subgroup_shuffle && rt->subgroup_size == 32u && !rt->spec.is_mobile) ? 1 : 0;
    int nr = rt->spec.n_r8_shaders > LLB_VK_R8_MAX_SHADERS ? LLB_VK_R8_MAX_SHADERS : rt->spec.n_r8_shaders;
    for (int i = 0; i < nr; i++) {
      const LlbVkR8ShaderBlob* blob = &rt->spec.r8_shaders[i];
      if (!blob->name) continue;
      VkPipeline* dst_pipe = NULL;
      int is_optional = 0;
      if (strcmp(blob->name, "r8_moe_euq_tiled") == 0) { dst_pipe = &sc->moe_euq_tiled_pipe; }
      else if (strcmp(blob->name, "r8_vk_tile_euq_cm") == 0)     { if (!can_cm || max_smem < 42048u) continue; dst_pipe = &sc->vk_tile_euq_cm_pipe;     is_optional = 1; }
      else if (strcmp(blob->name, "r8_vk_tile_euq_cm64") == 0)   { if (!can_cm || max_smem < 32832u) continue; dst_pipe = &sc->vk_tile_euq_cm64_pipe;   is_optional = 1; }
      else if (strcmp(blob->name, "r8_vk_tile_gguf_cm") == 0)    { if (!can_cm || max_smem < 20480u) continue; dst_pipe = &sc->vk_tile_gguf_cm_pipe;    is_optional = 1; }
      else if (strcmp(blob->name, "r8_vk_tile_gguf_cm128") == 0) { if (!can_cm || max_smem < 24576u) continue; dst_pipe = &sc->vk_tile_gguf_cm128_pipe; is_optional = 1; }
      else if (strcmp(blob->name, "r8_vk_tile_moe_cm") == 0)     { if (!can_cm || max_smem < 24128u) continue; dst_pipe = &sc->vk_tile_moe_cm_pipe;     is_optional = 1; }
      else if (strcmp(blob->name, "r8_vk_tile_flash_cm") == 0)   { if (!can_cm || max_smem < 41536u) continue; dst_pipe = &sc->vk_tile_flash_cm_pipe;   is_optional = 1; }
      else if (strcmp(blob->name, "r8_vk_tile_gu_dec") == 0)     { if (!can_sg || !can_512 || max_smem < 7424u)  continue; dst_pipe = &sc->vk_tile_gu_dec_pipe;   is_optional = 1; }
      else if (strcmp(blob->name, "r8_vk_tile_attn_dec") == 0)   { if (!can_sg || !can_256 || max_smem < 12288u) continue; dst_pipe = &sc->vk_tile_attn_dec_pipe; is_optional = 1; }
      else if (strcmp(blob->name, "r8_vk_tile_norm_p3") == 0)    { if (!can_sg || !can_512 || max_smem < 16832u) continue; dst_pipe = &sc->vk_tile_norm_p3_pipe;  is_optional = 1; }
      else if (strcmp(blob->name, "r8_vk_tile_q8_dec") == 0)     { if (!can_sg || max_smem < 4608u)  continue; dst_pipe = &sc->vk_tile_q8_dec_pipe;   is_optional = 1; }
      else if (strcmp(blob->name, "r8_vk_tile_q8_nr4") == 0)     { if (!can_sg || max_smem < 4608u)  continue; dst_pipe = &sc->vk_tile_q8_nr4_pipe;   is_optional = 1; }
      else if (strcmp(blob->name, "r8_vk_tile_q6k_dec") == 0)    { if (!can_sg || max_smem < 5120u)  continue; dst_pipe = &sc->vk_tile_q6k_dec_pipe;  is_optional = 1; }
      else if (strcmp(blob->name, "r8_vk_tile_ple_dec") == 0)    { if (!can_sg)                      continue; dst_pipe = &sc->vk_tile_ple_dec_pipe;  is_optional = 1; }
      else if (strcmp(blob->name, "r8_vk_tile_ple_proj") == 0)   { if (!can_sg || !can_256 || max_smem < 1024u)  continue; dst_pipe = &sc->vk_tile_ple_proj_pipe; is_optional = 1; }
      else if (strcmp(blob->name, "r8_vk_tile_q8_gu") == 0)      { if (!can_sg || max_smem < 4608u)  continue; dst_pipe = &sc->vk_tile_q8_gu_pipe;    is_optional = 1; }
      else if (strcmp(blob->name, "r8_vk_tile_lm4_dec") == 0)    { if (!can_sg || max_smem < 1024u)  continue; dst_pipe = &sc->vk_tile_lm4_dec_pipe;  is_optional = 1; }
      else continue;
      if (*dst_pipe != VK_NULL_HANDLE) continue;
      if (!blob->data || blob->size < 20u || (blob->size & 3u)) {
        if (is_optional) continue;
        snprintf(err, err_cap, "invalid Vulkan SPIR-V blob for '%s'", blob->name);
        goto init_failed;
      }
      VkShaderModuleCreateInfo smci; memset(&smci, 0, sizeof smci);
      smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
      smci.codeSize = blob->size; smci.pCode = (const uint32_t*)blob->data;
      VkShaderModule sm = VK_NULL_HANDLE;
      VkResult smr = rt->vk.CreateShaderModule(rt->dev, &smci, NULL, &sm);
      if (smr != VK_SUCCESS || sm == VK_NULL_HANDLE) {
        if (is_optional) continue;
        snprintf(err, err_cap, "vkCreateShaderModule('%s') failed (VkResult=%d)", blob->name, (int)smr);
        goto init_failed;
      }
      VkComputePipelineCreateInfo cp; memset(&cp, 0, sizeof cp);
      cp.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
      cp.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
      cp.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; cp.stage.module = sm; cp.stage.pName = "main";
      cp.layout = rt->r8.impl->bda_layout; cp.basePipelineIndex = -1;
      VkResult pr = rt->vk.CreateComputePipelines(rt->dev, VK_NULL_HANDLE, 1u, &cp, NULL, dst_pipe);
      rt->vk.DestroyShaderModule(rt->dev, sm, NULL);
      if (pr != VK_SUCCESS || *dst_pipe == VK_NULL_HANDLE) {
        *dst_pipe = VK_NULL_HANDLE;
        if (is_optional) continue;
        snprintf(err, err_cap, "vkCreateComputePipelines('%s') failed (VkResult=%d)", blob->name, (int)pr);
        goto init_failed;
      }
    }
  }
  llb_vk_srv_fc_init(sc);
  {
    VkCommandBufferAllocateInfo cbai; memset(&cbai, 0, sizeof cbai);
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = rt->cmd_pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 2u;
    if (rt->vk.AllocateCommandBuffers(rt->dev, &cbai, sc->b1_cmd) != VK_SUCCESS) {
      sc->b1_cmd[0] = VK_NULL_HANDLE; sc->b1_cmd[1] = VK_NULL_HANDLE;
    }
  }
  {
    const char* pe = getenv("EE_VK_STAGE_PROF");
    if (pe && pe[0] == '1' && rt->ts_valid_bits > 0u && rt->ts_period_ns > 0.0f &&
        rt->vk.CreateQueryPool && rt->vk.CmdResetQueryPool && rt->vk.CmdWriteTimestamp && rt->vk.GetQueryPoolResults) {
      VkQueryPoolCreateInfo qpci; memset(&qpci, 0, sizeof qpci);
      qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
      qpci.queryType = VK_QUERY_TYPE_TIMESTAMP; qpci.queryCount = 4096u;
      if (rt->vk.CreateQueryPool(rt->dev, &qpci, NULL, &sc->prof_pool) == VK_SUCCESS) sc->prof_on = 1;
    }
  }
  #define BDA_ALLOC(b_, s_) do { if (llb_vk_alloc_dev_buf(rt, (s_) ? (s_) : 64ull, &(b_), err, err_cap) != 0) goto init_failed; } while (0)
  uint64_t D = (uint64_t)hp->n_embd, V = (uint64_t)impl->v_active, H = (uint64_t)hp->n_head, HCD = (uint64_t)impl->hc_streams * D, M_B = (uint64_t)LLB_VK_M_MAX * D * 4ull;
  BDA_ALLOC(sc->paged_kv_pool, (uint64_t)npb * (uint64_t)(bpb ? bpb : 64u));
  BDA_ALLOC(sc->d_tok_meta, (uint64_t)LLB_VK_M_MAX * 8ull); BDA_ALLOC(sc->d_page_table, (uint64_t)max_slots * (uint64_t)max_pages * 4ull);
  BDA_ALLOC(sc->d_sel_idx, (uint64_t)LLB_VK_M_MAX * 4ull); BDA_ALLOC(sc->d_lm_in, (uint64_t)sc->lm_stripe * D * 4ull);
  BDA_ALLOC(sc->d_logits_batch, (uint64_t)sc->lm_stripe * V * 4ull);
  BDA_ALLOC(sc->d_argmax_tok, (uint64_t)sc->lm_stripe * 4ull + 64ull); BDA_ALLOC(sc->d_argmax_val, (uint64_t)sc->lm_stripe * 4ull + 64ull);
  BDA_ALLOC(sc->d_argmax_part_v, (uint64_t)sc->lm_stripe * 64ull * 4ull); BDA_ALLOC(sc->d_argmax_part_i, (uint64_t)sc->lm_stripe * 64ull * 4ull);
  BDA_ALLOC(sc->d_part_o, 512ull * H * impl->max_hd * 4ull); BDA_ALLOC(sc->d_part_m, 512ull * H * 4ull); BDA_ALLOC(sc->d_part_l, 512ull * H * 4ull);
  if (g->has_recurrent_state) {
    sc->max_shadows = (cfg.max_spec_shadows > 0 && cfg.max_spec_shadows <= 16) ? cfg.max_spec_shadows : (max_slots < 4 ? max_slots : 4);
    sc->n_banks = max_slots + sc->max_shadows;
    for (int s = 0; s < max_slots; s++) { sc->live_bank[s] = s; sc->shadow_bank[s] = -1; sc->trace_slot[s] = -1; sc->bank_used[s] = 1u; for (int k = 0; k < LLB_VK_R8_MAX_PLE_NGRAM; k++) sc->ple_prev[s][k] = -1; }
    BDA_ALLOC(sc->d_items, (uint64_t)LLB_SERVE_MAX_SLOTS * 36ull);
    if (llb_cg_graph_has_op(g, LLB_OP_GDN_RECURRENT) && sc->n_gdn_layers > 0) {
      sc->d_gdn_conv_banks = (LlbVkBuf*)calloc((size_t)sc->n_gdn_layers, sizeof(LlbVkBuf)); sc->d_gdn_S_banks = (LlbVkBuf*)calloc((size_t)sc->n_gdn_layers, sizeof(LlbVkBuf));
      sc->d_trace_qkv = (LlbVkBuf*)calloc((size_t)sc->n_gdn_layers, sizeof(LlbVkBuf)); sc->d_trace_cout = (LlbVkBuf*)calloc((size_t)sc->n_gdn_layers, sizeof(LlbVkBuf));
      sc->d_trace_dec = (LlbVkBuf*)calloc((size_t)sc->n_gdn_layers, sizeof(LlbVkBuf)); sc->d_trace_bet = (LlbVkBuf*)calloc((size_t)sc->n_gdn_layers, sizeof(LlbVkBuf));
      if (!sc->d_gdn_conv_banks || !sc->d_gdn_S_banks || !sc->d_trace_qkv || !sc->d_trace_cout || !sc->d_trace_dec || !sc->d_trace_bet) goto host_oom;
      uint64_t cb = (uint64_t)sc->n_banks * 4ull * impl->conv_dim * 4ull, sb = (uint64_t)sc->n_banks * impl->n_v_heads * impl->d_state * impl->d_state * 4ull;
      uint64_t tc = (uint64_t)sc->max_shadows * LLB_VKSRV_MAX_TRACE * impl->conv_dim * 4ull, tv = (uint64_t)sc->max_shadows * LLB_VKSRV_MAX_TRACE * impl->n_v_heads * 4ull;
      for (int gi = 0; gi < sc->n_gdn_layers; gi++) { BDA_ALLOC(sc->d_gdn_conv_banks[gi], cb); BDA_ALLOC(sc->d_gdn_S_banks[gi], sb); BDA_ALLOC(sc->d_trace_qkv[gi], tc); BDA_ALLOC(sc->d_trace_cout[gi], tc); BDA_ALLOC(sc->d_trace_dec[gi], tv); BDA_ALLOC(sc->d_trace_bet[gi], tv); }
      if (llb_vk_cmd_begin(rt, err, err_cap) != 0) goto init_failed;
      for (int gi = 0; gi < sc->n_gdn_layers; gi++) { rt->vk.CmdFillBuffer(rt->cmd, sc->d_gdn_conv_banks[gi].buf, 0ull, cb, 0u); rt->vk.CmdFillBuffer(rt->cmd, sc->d_gdn_S_banks[gi].buf, 0ull, sb, 0u); }
      if (llb_vk_flush(rt, err, err_cap) != 0) goto init_failed;
    }
    if (llb_cg_graph_has_op(g, LLB_OP_PLE_NVME_LRU)) {
      sc->h_ple_emb = (float*)calloc((size_t)LLB_VK_M_MAX * (size_t)D, sizeof(float));
      if (!sc->h_ple_emb) goto host_oom;
      uint64_t ph = (uint64_t)sc->n_banks * 16ull * HCD * 4ull;
      BDA_ALLOC(sc->d_ple_emb, M_B); BDA_ALLOC(sc->d_ple_key, (uint64_t)LLB_VK_M_MAX * HCD * 4ull); BDA_ALLOC(sc->d_ple_val, M_B);
      BDA_ALLOC(sc->d_ple_gated, (uint64_t)LLB_VK_M_MAX * HCD * 4ull); BDA_ALLOC(sc->d_ple_normed, (uint64_t)LLB_VK_M_MAX * HCD * 4ull);
      BDA_ALLOC(sc->d_ple_conv_hist, ph); BDA_ALLOC(sc->d_trace_ple_normed, (uint64_t)sc->max_shadows * LLB_VKSRV_MAX_TRACE * HCD * 4ull);
      if (llb_vk_cmd_begin(rt, err, err_cap) != 0) goto init_failed;
      rt->vk.CmdFillBuffer(rt->cmd, sc->d_ple_conv_hist.buf, 0ull, ph, 0u);
      if (llb_vk_flush(rt, err, err_cap) != 0) goto init_failed;
    }
    if (llb_cg_graph_has_op(g, LLB_OP_SHORTCONV4)) {
      sc->sc_ch_per_visit = 2u * impl->max_nkv * impl->max_hd + 2u * (uint32_t)D;
      uint64_t sb = (uint64_t)sc->n_banks * g->n_logical_visits * 3ull * sc->sc_ch_per_visit * 4ull;
      BDA_ALLOC(sc->d_sconv_banks, sb); BDA_ALLOC(sc->d_sconv_trace, (uint64_t)sc->max_shadows * LLB_VKSRV_MAX_TRACE * g->n_logical_visits * sc->sc_ch_per_visit * 4ull);
      BDA_ALLOC(sc->d_tok_bank, (uint64_t)LLB_VK_M_MAX * 4ull); BDA_ALLOC(sc->d_tok_tptr, (uint64_t)LLB_VK_M_MAX * 8ull); BDA_ALLOC(sc->d_tok_tstep, (uint64_t)LLB_VK_M_MAX * 4ull);
      sc->host_tok_bank = (int32_t*)calloc((size_t)LLB_VK_M_MAX, 4u); sc->host_tok_tptr = (uint64_t*)calloc((size_t)LLB_VK_M_MAX, 8u); sc->host_tok_tstep = (int32_t*)calloc((size_t)LLB_VK_M_MAX, 4u);
      if (!sc->host_tok_bank || !sc->host_tok_tptr || !sc->host_tok_tstep) goto host_oom;
      if (llb_vk_cmd_begin(rt, err, err_cap) != 0) goto init_failed;
      rt->vk.CmdFillBuffer(rt->cmd, sc->d_sconv_banks.buf, 0ull, sb, 0u);
      if (llb_vk_flush(rt, err, err_cap) != 0) goto init_failed;
    }
    uint64_t rn = (uint64_t)sc->n_gdn_layers * (impl->n_v_heads * impl->d_state * impl->d_state * 4ull + 4ull * impl->conv_dim * 4ull) + (sc->d_ple_conv_hist.buf ? 16ull * HCD * 4ull + 64ull : 0ull) + (sc->d_sconv_banks.buf ? (uint64_t)g->n_logical_visits * 3ull * sc->sc_ch_per_visit * 4ull : 0ull);
    if (rn > sc->geom.recurrent_state_bytes) sc->geom.recurrent_state_bytes = (size_t)rn;
  }
  if (llb_cg_graph_has_op(g, LLB_OP_RES_HC4)) {
    BDA_ALLOC(sc->d_hc_xn, (uint64_t)LLB_VK_M_MAX * HCD * 4ull); BDA_ALLOC(sc->d_hc_di, (uint64_t)LLB_VK_M_MAX * (impl->hc_low_rank + impl->hc_streams) * 4ull);
    BDA_ALLOC(sc->d_hc_lo, (uint64_t)LLB_VK_M_MAX * impl->hc_low_rank * 4ull); BDA_ALLOC(sc->d_hc_up, (uint64_t)LLB_VK_M_MAX * HCD * 4ull); BDA_ALLOC(sc->d_hc_inj, (uint64_t)LLB_VK_M_MAX * impl->hc_streams * 4ull);
  }
  if (llb_cg_graph_has_op(g, LLB_OP_RES_ATTNRES_LOOP)) {
    for (int i = 0; i < 8; i++) BDA_ALLOC(sc->d_ar_blocks[i], M_B); for (int i = 0; i < 2; i++) BDA_ALLOC(sc->d_ar_pre_blocks[i], M_B);
    for (int i = 0; i < 4; i++) BDA_ALLOC(sc->d_ar_bank[i], M_B); for (int i = 0; i < 3; i++) BDA_ALLOC(sc->d_ar_inp[i], M_B);
    BDA_ALLOC(sc->d_ar_prelude, M_B); BDA_ALLOC(sc->d_ar_bank_out, M_B); BDA_ALLOC(sc->d_ar_mixed, 3ull * M_B); BDA_ALLOC(sc->d_ar_msgs, 4ull * M_B);
    BDA_ALLOC(sc->d_ctrl_cat, 2ull * M_B); BDA_ALLOC(sc->d_ctrl_g, (uint64_t)LLB_VK_M_MAX * (g->loop_gate_rank ? g->loop_gate_rank : 64u) * 4ull);
  }
  if (llb_cg_graph_has_op(g, LLB_OP_ATTN_RELPOS_SINK)) {
    uint32_t rext = g->rel_bias_extent ? g->rel_bias_extent : 1024u;
    BDA_ALLOC(sc->d_rel_r, (uint64_t)LLB_VK_M_MAX * H * (uint64_t)impl->ex.d_rel * 4ull); BDA_ALLOC(sc->d_sinks, (uint64_t)LLB_VK_M_MAX * H * 4ull);
    BDA_ALLOC(sc->d_rel_tbl, (uint64_t)LLB_VK_M_MAX * H * rext * 4ull); BDA_ALLOC(sc->d_k_dyn, (uint64_t)LLB_VK_M_MAX * impl->max_nkv * 16ull); BDA_ALLOC(sc->d_v_dyn, (uint64_t)LLB_VK_M_MAX * impl->max_nkv * 16ull);
  }
  if (llb_cg_graph_has_op(g, LLB_OP_ATTN_QSA_INDEXER) && sc->n_qsa_layers > 0) {
    uint32_t idim = (uint32_t)impl->ex.idx_head_dim, inh = (uint32_t)impl->ex.idx_n_head, kp = g->qsa_compress_ratio ? g->qsa_compress_ratio : 4u, topk = g->qsa_top_k ? g->qsa_top_k : 2048u;
    uint32_t rank_stride = (topk + 2u * kp - 2u) / kp;
    sc->d_idx_raw = (LlbVkBuf*)calloc((size_t)sc->n_qsa_layers, sizeof(LlbVkBuf)); sc->d_idx_pool = (LlbVkBuf*)calloc((size_t)sc->n_qsa_layers, sizeof(LlbVkBuf));
    if (!sc->d_idx_raw || !sc->d_idx_pool) goto host_oom;
    for (int i = 0; i < sc->n_qsa_layers; i++) { BDA_ALLOC(sc->d_idx_raw[i], (uint64_t)max_slots * (uint64_t)max_ctx * idim * 2ull); BDA_ALLOC(sc->d_idx_pool[i], (uint64_t)max_slots * (uint64_t)(max_ctx / (int)kp + 1) * idim * 2ull); }
    BDA_ALLOC(sc->d_idx_k, (uint64_t)LLB_VK_M_MAX * idim * 4ull); BDA_ALLOC(sc->d_idx_q, (uint64_t)LLB_VK_M_MAX * inh * idim * 4ull); BDA_ALLOC(sc->d_idx_w, (uint64_t)LLB_VK_M_MAX * inh * 4ull); BDA_ALLOC(sc->d_idx_sc, (uint64_t)LLB_VK_M_MAX * (uint64_t)(max_ctx / (int)kp + 1) * 4ull); BDA_ALLOC(sc->d_idx_sel_b, (uint64_t)LLB_VK_M_MAX * rank_stride * 4ull); BDA_ALLOC(sc->d_idx_sel_c, (uint64_t)LLB_VK_M_MAX * 4ull);
  }
  if (llb_cg_graph_has_op(g, LLB_OP_PLE_VRAM)) {
    uint64_t P = impl->ple_dim; BDA_ALLOC(sc->d_ple_proj_all, (uint64_t)LLB_VK_M_MAX * g->n_phys_layers * P * 4ull); BDA_ALLOC(sc->d_ple_inp, (uint64_t)LLB_VK_M_MAX * g->n_phys_layers * P * 4ull);
    BDA_ALLOC(sc->d_ple_gate, (uint64_t)LLB_VK_M_MAX * P * 4ull); BDA_ALLOC(sc->d_ple_act, (uint64_t)LLB_VK_M_MAX * P * 4ull); BDA_ALLOC(sc->d_ple_out, M_B);
  }
  if (llb_cg_graph_has_op(g, LLB_OP_MOE_PAR_SHARED) || llb_cg_graph_has_op(g, LLB_OP_PLE_VRAM)) { BDA_ALLOC(sc->d_mlp_out, M_B); BDA_ALLOC(sc->d_moe_in, M_B); BDA_ALLOC(sc->d_router_in, M_B); }
  if (impl->has_mtp) {
    sc->mtp_kv_row_b = (uint32_t)llb_serve_kv_row_bytes(kv_fmt, (int)impl->mtp_layer.n_kv, (int)impl->mtp_layer.hd); sc->mtp_kv_bpb = 32u * sc->mtp_kv_row_b;
    BDA_ALLOC(sc->d_slot_h_nextn, (uint64_t)max_slots * HCD * 4ull); BDA_ALLOC(sc->d_slot_h_verify, (uint64_t)max_slots * LLB_VKSRV_MAX_TRACE * HCD * 4ull);
    BDA_ALLOC(sc->d_mtp_sync_hidden, (uint64_t)LLB_VK_M_MAX * HCD * 4ull);
    BDA_ALLOC(sc->d_mtp_h_cur, HCD * 4ull); BDA_ALLOC(sc->d_mtp_tok_emb, 16ull * D * 4ull); BDA_ALLOC(sc->d_mtp_eh_cat, 16ull * impl->hc_streams * 2ull * D * 4ull);
    BDA_ALLOC(sc->d_mtp_kv_pool, (uint64_t)npb * sc->mtp_kv_bpb); BDA_ALLOC(sc->d_spec_kv, 16ull * sc->mtp_kv_row_b);
  } else if (llb_cg_graph_has_op(g, LLB_OP_SPEC_SELF_DRAFT)) {
    BDA_ALLOC(sc->d_sd_h, D * 4ull); BDA_ALLOC(sc->d_spec_kv, 64ull * (uint64_t)(sc->geom.max_kv_row_bytes ? sc->geom.max_kv_row_bytes : 2048u));
  }
  #undef BDA_ALLOC

  size_t pt_cnt = (size_t)max_slots * (size_t)max_pages;
  sc->host_page_table = (int32_t*)malloc(pt_cnt * 4u); sc->host_tok_meta = (int32_t*)calloc((size_t)LLB_VK_M_MAX * 2u, 4u);
  sc->host_sel_rows = (int32_t*)calloc((size_t)LLB_VK_M_MAX, 4u); sc->host_sel_want = (uint8_t*)calloc((size_t)LLB_VK_M_MAX, 1u);
  if (!sc->host_page_table || !sc->host_tok_meta || !sc->host_sel_rows || !sc->host_sel_want) { snprintf(err, err_cap, "oom bda host mirrors"); sc->owns_rt = 0; llb_vk_serve_destroy(sc); return -1; }
  for (size_t i = 0; i < pt_cnt; i++) sc->host_page_table[i] = -1;
  for (int s = 0; s < max_slots; s++) sc->pt_dirty[s] = 1u;

  snprintf(sc->model_name, sizeof sc->model_name, "%s", hp->name[0] ? hp->name : (rt->spec.name ? rt->spec.name : "vulkan-cg"));
  memset(out_engine, 0, sizeof *out_engine);
  out_engine->ctx = sc; out_engine->backend_name = rt->spec.backend_name ? rt->spec.backend_name : "vulkan";
  out_engine->device_name = rt->device_name; out_engine->model_name = sc->model_name;
  out_engine->gguf_arch = hp->arch[0] ? hp->arch : rt->spec.gguf_arch; out_engine->chat_prefix = rt->spec.chat_prefix;
  out_engine->chat_suffix = rt->spec.chat_suffix; out_engine->gguf_meta = &rt->meta;
  out_engine->query_kv_geom = llb_vk_serve_query_kv_geom; out_engine->set_slot_page_table = llb_vk_serve_set_slot_page_table;
  out_engine->slot_rewind = llb_vk_srv_bda_slot_rewind; out_engine->forward_batch = llb_vk_srv_bda_forward_batch;
  int qsa = llb_cg_graph_has_op(g, LLB_OP_ATTN_QSA_INDEXER);
  if (qsa) sc->geom.has_recurrent_state = 1; // Slot-local QSA history cannot be restored by the prefix cache.
  out_engine->decode_b1_graph = llb_vk_srv_bda_decode_b1; out_engine->ram_warm_save = qsa ? NULL : llb_vk_srv_bda_warm_save;
  out_engine->ram_warm_restore = qsa ? NULL : llb_vk_srv_bda_warm_restore; out_engine->alloc_pinned = llb_vk_serve_alloc_pinned;
  out_engine->free_pinned = llb_vk_serve_free_pinned; out_engine->vram_usage = llb_vk_serve_vram_usage; out_engine->destroy = llb_vk_serve_destroy;
  if (g->has_recurrent_state) { out_engine->slot_checkpoint = llb_vk_srv_bda_slot_checkpoint; out_engine->slot_state_save = qsa ? NULL : llb_vk_srv_bda_state_save; out_engine->slot_state_restore = qsa ? NULL : llb_vk_srv_bda_state_restore; }
  if (g->proposer_kind != LLB_PROPOSER_NONE) { out_engine->spec_proposer_kind = (int)g->proposer_kind; out_engine->mtp_propose = llb_vk_srv_bda_mtp_propose; }
  return 0;
host_oom:
  snprintf(err, err_cap, "oom bda host state");
init_failed:
  sc->owns_rt = 0;
  llb_vk_serve_destroy(sc);
  return -1;
}

static inline int llb_vk_srv_test_a3_spike(const LlbVkArchSpec* spec, const LlbComposableGraph* graph, const char* vk_device_pref, char* err, size_t err_cap) {
  if (!graph || graph->n_phys_layers == 0 || graph->n_phys_layers > LLB_CG_MAX_LAYERS) {
    snprintf(err, err_cap, "A3 requires an active graph"); return -1;
  }
  uint32_t acts = 0u;
  for (uint16_t i = 0; i < graph->n_phys_layers; i++) {
    uint32_t act = graph->layers[i].ffn_act;
    if (act > 2u) { snprintf(err, err_cap, "unsupported A3 activation %u", act); return -1; }
    acts |= 1u << act;
  }
  LlbVkRuntime* rt = (LlbVkRuntime*)calloc(1, sizeof(LlbVkRuntime));
  if (!rt) { snprintf(err, err_cap, "oom a3 rt"); return -1; }
  rt->spec = *spec;
  if (llb_vk_init_device(rt, vk_device_pref, err, err_cap) != 0) { llb_vk_free(rt); free(rt); return -1; }
  LlbVkR8Impl* impl = (LlbVkR8Impl*)calloc(1, sizeof(LlbVkR8Impl));
  rt->r8.impl = impl;
  VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0u, (uint32_t)sizeof(LlbVkR8PC) };
  VkPipelineLayoutCreateInfo plci; memset(&plci, 0, sizeof plci); plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO; plci.pushConstantRangeCount = 1u; plci.pPushConstantRanges = &pcr;
  if (!impl || rt->vk.CreatePipelineLayout(rt->dev, &plci, NULL, &impl->bda_layout) != VK_SUCCESS) { llb_vk_free(rt); free(rt); snprintf(err, err_cap, "a3 layout failed"); return -1; }
  int nr = spec->n_r8_shaders > LLB_VK_R8_MAX_SHADERS ? LLB_VK_R8_MAX_SHADERS : spec->n_r8_shaders;
  VkPipeline np3_pipe = VK_NULL_HANDLE;
  int can_np3 = (rt->has_subgroup_arith && rt->has_subgroup_shuffle && rt->subgroup_size == 32u && !rt->spec.is_mobile &&
                 rt->props.limits.maxComputeWorkGroupInvocations >= 512u && rt->props.limits.maxComputeWorkGroupSize[0] >= 512u &&
                 rt->props.limits.maxComputeSharedMemorySize >= 16832u) ? 1 : 0;
  for (int i = 0; i < nr; i++) {
    int is_rms = (llb_vk_r8_name_to_id(spec->r8_shaders[i].name) == LLB_VKR8_RMSNORM_RES);
    int is_np3 = (can_np3 && spec->r8_shaders[i].name && strcmp(spec->r8_shaders[i].name, "r8_vk_tile_norm_p3") == 0);
    if (!is_rms && !is_np3) continue;
    VkShaderModuleCreateInfo smci; memset(&smci, 0, sizeof smci); smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO; smci.codeSize = spec->r8_shaders[i].size; smci.pCode = (const uint32_t*)spec->r8_shaders[i].data;
    VkShaderModule sm = VK_NULL_HANDLE;
    VkResult smr = rt->vk.CreateShaderModule(rt->dev, &smci, NULL, &sm);
    if (smr != VK_SUCCESS || sm == VK_NULL_HANDLE) {
      if (is_np3) continue;
      snprintf(err, err_cap, "a3 vkCreateShaderModule failed (VkResult=%d)", (int)smr);
      if (np3_pipe) rt->vk.DestroyPipeline(rt->dev, np3_pipe, NULL);
      llb_vk_free(rt); free(rt); return -1;
    }
    VkComputePipelineCreateInfo cp; memset(&cp, 0, sizeof cp); cp.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO; cp.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO; cp.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT; cp.stage.module = sm; cp.stage.pName = "main"; cp.layout = impl->bda_layout;
    VkPipeline* dst_p = is_rms ? &impl->pipes[LLB_VKR8_RMSNORM_RES] : &np3_pipe;
    VkResult pr = rt->vk.CreateComputePipelines(rt->dev, VK_NULL_HANDLE, 1u, &cp, NULL, dst_p);
    rt->vk.DestroyShaderModule(rt->dev, sm, NULL);
    if (pr != VK_SUCCESS || *dst_p == VK_NULL_HANDLE) {
      *dst_p = VK_NULL_HANDLE;
      if (is_np3) continue;
      snprintf(err, err_cap, "a3 vkCreateComputePipelines failed (VkResult=%d)", (int)pr);
      if (np3_pipe) rt->vk.DestroyPipeline(rt->dev, np3_pipe, NULL);
      llb_vk_free(rt); free(rt); return -1;
    }
  }
  enum { N = 128 };
  float hx[N], out[N], ones[N], zeros[N];
  uint32_t nan_cnt = 0u;
  int mismatch = 0, np3_tested = 0;
  LlbVkBuf d_in = {0}, d_ones = {0}, d_zeros = {0}, d_out = {0};
  int rc = (!impl->pipes[LLB_VKR8_RMSNORM_RES] ||
            llb_vk_alloc_dev_buf(rt, sizeof hx, &d_in, err, err_cap) != 0 ||
            llb_vk_alloc_dev_buf(rt, sizeof ones, &d_ones, err, err_cap) != 0 ||
            llb_vk_alloc_dev_buf(rt, sizeof zeros, &d_zeros, err, err_cap) != 0 ||
            llb_vk_alloc_dev_buf(rt, sizeof out, &d_out, err, err_cap) != 0) ? -1 : 0;
  double ss = 0.0;
  for (uint32_t i = 0; i < N; i++) {
    hx[i] = i == 0u ? 50000.0f : (i == 1u ? -50000.0f : (float)((int)(i % 17u) - 8));
    ones[i] = 1.0f; zeros[i] = 0.0f;
    ss += (double)hx[i] * hx[i];
  }
  if (rc == 0) rc = llb_vk_upload_raw(rt, d_in.buf, 0ull, hx, sizeof hx, err, err_cap);
  if (rc == 0) rc = llb_vk_upload_raw(rt, d_ones.buf, 0ull, ones, sizeof ones, err, err_cap);
  if (rc == 0) rc = llb_vk_upload_raw(rt, d_zeros.buf, 0ull, zeros, sizeof zeros, err, err_cap);
  for (uint32_t mode = 0u; rc == 0 && mode < 4u; mode++) {
    if (mode > 0u && !(acts & (1u << (mode - 1u)))) continue;
    LlbVkR8PC pc = {0};
    pc.p0 = d_in.bda; pc.p1 = d_ones.bda; pc.p2 = d_out.bda;
    pc.u0 = mode == 0u ? 1u : N; pc.u1 = N;
    pc.u2 = mode == 0u ? 0u : 4u; pc.u3 = mode == 0u ? 0u : mode - 1u; pc.f0 = 1e-6f;
    rc = llb_vk_r8_dispatch(rt, LLB_VKR8_RMSNORM_RES, &pc, 1u, 1u, 1u, 0, err, err_cap);
    if (rc == 0) rc = llb_vk_flush(rt, err, err_cap);
    if (rc == 0) rc = llb_vk_download_raw(rt, out, d_out.buf, 0ull, sizeof out, err, err_cap);
    if (rc != 0) break;
    for (uint32_t i = 0; i < N; i++) {
      double x = hx[i], sig = 1.0 / (1.0 + exp(-x)), expected;
      switch (mode) {
        case 0: expected = x / sqrt(ss / N + 1e-6); break;
        case 1: expected = x * sig; break;
        case 2: expected = 0.5 * x * (1.0 + tanh(0.7978845608 * (x + 0.044715 * x * x * x))); break;
        default: expected = 100.0 * tanh(x * 0.25) * sig * tanh(0.04); break;
      }
      if (!isfinite(out[i])) nan_cnt++;
      else if (fabs(out[i] - expected) > 2e-5 * fmax(1.0, fabs(expected))) mismatch = 1;
    }
  }
  if (rc == 0 && np3_pipe != VK_NULL_HANDLE) {
    // Explicitly exercise r8_vk_tile_norm_p3 A3 rescaling branch (gm > 1e10) with |x| = 1e12.
    double ss12 = 0.0;
    for (uint32_t i = 0; i < N; i++) {
      hx[i] = i == 0u ? 1.0e12f : (i == 1u ? -1.0e12f : (float)((int)(i % 17u) - 8) * 1.0e9f);
      double xd = (double)hx[i] * 1.0e-12; ss12 += xd * xd;
    }
    rc = llb_vk_upload_raw(rt, d_in.buf, 0ull, hx, sizeof hx, err, err_cap);
    if (rc == 0) {
      LlbVkR8PC pc = {0};
      pc.p0 = d_in.bda; pc.p2 = d_zeros.bda; pc.p5 = d_ones.bda; pc.p7 = d_out.bda;
      pc.u0 = 1u; pc.u1 = N; pc.u2 = 7u; pc.u4 = 0u; pc.f0 = 1e-6f;
      rc = llb_vk_srv_pipe_dispatch(rt, np3_pipe, &pc, 1u, 1u, 1u, 0, err, err_cap);
    }
    if (rc == 0) rc = llb_vk_flush(rt, err, err_cap);
    if (rc == 0) rc = llb_vk_download_raw(rt, out, d_out.buf, 0ull, sizeof out, err, err_cap);
    if (rc == 0) {
      np3_tested = 1;
      double inv_rms = 1.0e-12 / sqrt(ss12 / (double)N + 1e-6 * 1e-24);
      for (uint32_t i = 0; i < N; i++) {
        double expected = (double)hx[i] * inv_rms;
        if (!isfinite(out[i])) nan_cnt++;
        else if (fabs(out[i] - expected) > 2e-5 * fmax(1.0, fabs(expected))) mismatch = 1;
      }
    }
  }
  if (np3_pipe) rt->vk.DestroyPipeline(rt->dev, np3_pipe, NULL);
  llb_vk_free_buf(rt, &d_in); llb_vk_free_buf(rt, &d_ones); llb_vk_free_buf(rt, &d_zeros); llb_vk_free_buf(rt, &d_out);
  llb_vk_free(rt); free(rt);
  if (rc != 0) return -1;
  int pass = nan_cnt == 0u && !mismatch;
  printf("{\"test\":\"a3_spike\",\"backend\":\"vulkan\",\"spike\":50000.0,\"norm_p3_a3_1e12\":%s,\"nan_count\":%u,\"pass\":%s}\n",
         np3_tested ? "true" : "false", nan_cnt, pass ? "true" : "false");
  return pass ? 0 : 1;
}

static inline int llb_vk_serve_init_graph(
    const LlbVkArchSpec* spec, const LlbScheduleSpec* sched, const LlbGraphPlanSpec* gplan,
    const LlbVkServeShaderPack* spack, const LlbComposableGraph* graph, const char* gguf_path, const char* mtp_path,
    int ctx_cap, const char* vk_device_pref, const LlbServeConfig* cfg, LlbServeEngine* out_engine, char* err, size_t err_cap) {
  LlbVkRuntime* rt = (LlbVkRuntime*)calloc(1, sizeof(LlbVkRuntime));
  if (!rt) { snprintf(err, err_cap, "oom LlbVkRuntime"); return -1; }
  rt->spec = *spec; if (sched) rt->sched = *sched; if (gplan) rt->gplan = *gplan;
  if (spec && spec->n_r8_shaders > 0 && !spec->is_mobile) {
    if (llb_cg_open(&rt->meta, gguf_path, err, err_cap) != 0) { free(rt); return -1; }
    if (llb_vk_r8_init_graph(rt, graph, mtp_path, ctx_cap, vk_device_pref, 0, err, err_cap) != 0 ||
        llb_vk_serve_attach_bda(rt, 1, cfg, out_engine, err, err_cap) != 0) { llb_vk_free(rt); free(rt); return -1; }
    return 0;
  }
  if (llb_vk_init_r5(rt, spec, sched, gplan, gguf_path, ctx_cap, vk_device_pref, 0, err, err_cap) != 0 ||
      llb_vk_serve_attach(rt, 1, spack, cfg, out_engine, err, err_cap) != 0) { llb_vk_free(rt); free(rt); return -1; }
  return 0;
}

static inline int llb_vk_serve_init_gguf(
    const LlbVkArchSpec* spec, const LlbScheduleSpec* sched, const LlbGraphPlanSpec* gplan,
    const LlbVkServeShaderPack* spack, const char* gguf_path, int ctx_cap, const char* vk_device_pref,
    const LlbServeConfig* cfg, LlbServeEngine* out_engine, char* err, size_t err_cap) {
  return llb_vk_serve_init_graph(spec, sched, gplan, spack, NULL, gguf_path, NULL, ctx_cap, vk_device_pref, cfg, out_engine, err, err_cap);
}

#endif // LLB_COMMON_VK_SERVE_H
