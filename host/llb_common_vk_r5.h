// host/llb_common_vk_r5.h — Release 5 Vulkan Subgroup Decode + SMEM-Tiled Prefill + Persistent Descriptors
// W5 (`vulkan-leap`) exclusively owns this file.
// Included twice by `llb_common_vk.h`:
//   1. Before `LlbVkRuntime`: defines `LlbVkR5State` (when `LLB_VK_RUNTIME_DEFINED` is not set).
//   2. After `LlbVkRuntime` + helpers: defines inline init/free/forward functions (when `LLB_VK_RUNTIME_DEFINED` is set).
#ifndef LLB_VK_R5_STATE_DEFINED
#define LLB_VK_R5_STATE_DEFINED

#define LLB_VKR5_MAX_SPLITS 16u
#define LLB_VKR5_MAX_NBUFS  12u

enum {
  LLB_VKR5_LINEAR_Q4_K_SG = 0,
  LLB_VKR5_LINEAR_Q6_K_SG,
  LLB_VKR5_LINEAR_Q8_0_SG,
  LLB_VKR5_QKV_PROJ_Q4K_SG,
  LLB_VKR5_QKV_PROJ_SG,
  LLB_VKR5_FFN_GU_ACT_Q4K_SG,
  LLB_VKR5_FFN_GU_ACT_SG,
  LLB_VKR5_ATTN_DECODE_SPLITK_SG,
  LLB_VKR5_ATTN_DECODE_REDUCE,
  LLB_VKR5_ATTN_PREFILL_SG,
  LLB_VKR5_RES_NORM_SG,
  LLB_VKR5_RMSNORM_SG,
  LLB_VKR5_QK_NORM_ROPE_KV_SG,
  LLB_VKR5_MOE_GU_ACT_SG,
  LLB_VKR5_MOE_DOWN_ACCUM_SG,
  LLB_VKR5_ARGMAX_SG,
  LLB_VKR5_LINEAR_Q4_K_TILED,
  LLB_VKR5_LINEAR_Q6_K_TILED,
  LLB_VKR5_LINEAR_Q8_0_TILED,
  LLB_VKR5_LINEAR_Q4_K_TILED64,
  LLB_VKR5_PIPE_COUNT
};

typedef struct {
  VkDescriptorSet ds_wq;
  VkDescriptorSet ds_wk;
  VkDescriptorSet ds_wv;
  VkDescriptorSet ds_wgate;
  VkDescriptorSet ds_qkv_fused;
  VkDescriptorSet ds_bq;
  VkDescriptorSet ds_bk;
  VkDescriptorSet ds_bv;
  VkDescriptorSet ds_qk_rope;
  VkDescriptorSet ds_attn;
  VkDescriptorSet ds_attn_splitk;
  VkDescriptorSet ds_wo;
  VkDescriptorSet ds_res_post_attn;
  // Dense FFN
  VkDescriptorSet ds_ffn_gate;
  VkDescriptorSet ds_ffn_up;
  VkDescriptorSet ds_ffn_gu_fused;
  VkDescriptorSet ds_ffn_down;
  // MoE FFN
  VkDescriptorSet ds_moe_router;
  VkDescriptorSet ds_moe_gu;
  VkDescriptorSet ds_moe_down;
  VkDescriptorSet ds_shexp_gate;
  VkDescriptorSet ds_shexp_up;
  VkDescriptorSet ds_shexp_gu_fused;
  VkDescriptorSet ds_shexp_down;
  VkDescriptorSet ds_shexp_add;
  // Post-FFN residual + next layer norm (or output_norm on il == nL - 1)
  VkDescriptorSet ds_res_post_ffn;
} LlbVkR5LayerDesc;

typedef struct {
  int                   inited;
  int                   has_subgroup_arith;
  int                   has_coopmat_f16;
  uint32_t              subgroup_size;
  int                   n_pipes_ready;
  VkDescriptorSetLayout dsls[LLB_VKR5_PIPE_COUNT];
  VkPipelineLayout      layouts[LLB_VKR5_PIPE_COUNT];
  VkPipeline            pipes[LLB_VKR5_PIPE_COUNT];
  uint32_t              nbufs[LLB_VKR5_PIPE_COUNT];
  LlbVkBuf              d_attn_partial;

  // Path 5c: Persistent pre-baked descriptor table (0 allocs/updates during inference!)
  int                   desc_baked;
  VkDescriptorPool      persist_pool;
  VkDescriptorSetLayout canon_dsl[LLB_VKR5_MAX_NBUFS + 1u];
  VkDescriptorSet       ds_embed;
  VkDescriptorSet       ds_embed_norm;
  VkDescriptorSet       ds_l0_attn_norm;
  VkDescriptorSet       ds_ffn_act;
  VkDescriptorSet       ds_shexp_act;
  VkDescriptorSet       ds_moe_router_topk;
  VkDescriptorSet       ds_attn_decode_reduce;
  VkDescriptorSet       ds_lm_head;
  VkDescriptorSet       ds_argmax;
  LlbVkR5LayerDesc*     layer_descs;
  int                   n_layer_descs;
} LlbVkR5State;

#endif // LLB_VK_R5_STATE_DEFINED

#if defined(LLB_VK_RUNTIME_DEFINED) && !defined(LLB_COMMON_VK_R5_FUNCS_H)
#define LLB_COMMON_VK_R5_FUNCS_H

static inline int llb_vk_r5_name_to_id(const char* name, int* out_needs_sg) {
  if (!name) return -1;
  *out_needs_sg = 0;
  if (!strcmp(name, "linear_q4_k_sg"))        { *out_needs_sg = 1; return LLB_VKR5_LINEAR_Q4_K_SG; }
  if (!strcmp(name, "linear_q6_k_sg"))        { *out_needs_sg = 1; return LLB_VKR5_LINEAR_Q6_K_SG; }
  if (!strcmp(name, "linear_q8_0_sg"))        { *out_needs_sg = 1; return LLB_VKR5_LINEAR_Q8_0_SG; }
  if (!strcmp(name, "qkv_proj_q4k_sg"))       { *out_needs_sg = 1; return LLB_VKR5_QKV_PROJ_Q4K_SG; }
  if (!strcmp(name, "qkv_proj_sg"))           { *out_needs_sg = 1; return LLB_VKR5_QKV_PROJ_SG; }
  if (!strcmp(name, "ffn_gu_act_q4k_sg"))     { *out_needs_sg = 1; return LLB_VKR5_FFN_GU_ACT_Q4K_SG; }
  if (!strcmp(name, "ffn_gu_act_sg"))         { *out_needs_sg = 1; return LLB_VKR5_FFN_GU_ACT_SG; }
  if (!strcmp(name, "attn_decode_splitk_sg")) { *out_needs_sg = 1; return LLB_VKR5_ATTN_DECODE_SPLITK_SG; }
  if (!strcmp(name, "attn_decode_reduce"))    { *out_needs_sg = 0; return LLB_VKR5_ATTN_DECODE_REDUCE; }
  if (!strcmp(name, "attn_prefill_sg"))       { *out_needs_sg = 1; return LLB_VKR5_ATTN_PREFILL_SG; }
  if (!strcmp(name, "res_norm_sg"))           { *out_needs_sg = 1; return LLB_VKR5_RES_NORM_SG; }
  if (!strcmp(name, "rmsnorm_sg"))            { *out_needs_sg = 1; return LLB_VKR5_RMSNORM_SG; }
  if (!strcmp(name, "qk_norm_rope_kv_sg"))    { *out_needs_sg = 1; return LLB_VKR5_QK_NORM_ROPE_KV_SG; }
  if (!strcmp(name, "moe_gu_act_sg"))         { *out_needs_sg = 1; return LLB_VKR5_MOE_GU_ACT_SG; }
  if (!strcmp(name, "moe_down_accum_sg"))     { *out_needs_sg = 1; return LLB_VKR5_MOE_DOWN_ACCUM_SG; }
  if (!strcmp(name, "argmax_sg"))             { *out_needs_sg = 1; return LLB_VKR5_ARGMAX_SG; }
  if (!strcmp(name, "linear_q4_k_tiled"))     { *out_needs_sg = 0; return LLB_VKR5_LINEAR_Q4_K_TILED; }
  if (!strcmp(name, "linear_q6_k_tiled"))     { *out_needs_sg = 0; return LLB_VKR5_LINEAR_Q6_K_TILED; }
  if (!strcmp(name, "linear_q8_0_tiled"))     { *out_needs_sg = 0; return LLB_VKR5_LINEAR_Q8_0_TILED; }
  if (!strcmp(name, "linear_q4_k_tiled64"))   { *out_needs_sg = 0; return LLB_VKR5_LINEAR_Q4_K_TILED64; }
  return -1;
}

static inline int llb_vk_r5_is_quant_ty(uint32_t ty) {
  return ty == LLB_TY_Q4_K || ty == LLB_TY_Q6_K || ty == LLB_TY_Q8_0;
}

static inline int llb_vk_r5_create_dsl(LlbVkRuntime* rt, uint32_t nb, VkDescriptorSetLayout* out_dsl,
                                       char* err, size_t cap) {
  if (nb == 0u || nb > LLB_VKR5_MAX_NBUFS) {
    snprintf(err, cap, "R5 Vulkan invalid binding count %u", nb);
    return -1;
  }
  VkDescriptorSetLayoutBinding binds[LLB_VKR5_MAX_NBUFS];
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
    snprintf(err, cap, "R5 vkCreateDescriptorSetLayout(nb=%u) failed", nb);
    return -1;
  }
  return 0;
}

static inline int llb_vk_r5_bake_set(LlbVkRuntime* rt, uint32_t nb,
                                     const VkDescriptorBufferInfo* infos,
                                     VkDescriptorSet* out_ds, char* err, size_t cap) {
  if (nb == 0u || nb > LLB_VKR5_MAX_NBUFS) {
    snprintf(err, cap, "R5 bake_set invalid nb=%u", nb);
    return -1;
  }
  if (!rt->r5.canon_dsl[nb]) {
    if (llb_vk_r5_create_dsl(rt, nb, &rt->r5.canon_dsl[nb], err, cap) != 0) return -1;
  }
  VkDescriptorSetAllocateInfo dai;
  memset(&dai, 0, sizeof dai);
  dai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  dai.descriptorPool = rt->r5.persist_pool;
  dai.descriptorSetCount = 1u;
  dai.pSetLayouts = &rt->r5.canon_dsl[nb];
  VkDescriptorSet ds = VK_NULL_HANDLE;
  if (rt->vk.AllocateDescriptorSets(rt->dev, &dai, &ds) != VK_SUCCESS) {
    snprintf(err, cap, "R5 persistent vkAllocateDescriptorSets(nb=%u) failed", nb);
    return -1;
  }
  VkWriteDescriptorSet writes[LLB_VKR5_MAX_NBUFS];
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

static inline void llb_vk_r5_free(LlbVkRuntime* rt) {
  if (!rt) return;
  if (rt->dev) {
    for (int i = 0; i < LLB_VKR5_PIPE_COUNT; i++) {
      if (rt->r5.pipes[i])   rt->vk.DestroyPipeline(rt->dev, rt->r5.pipes[i], NULL);
      if (rt->r5.layouts[i]) rt->vk.DestroyPipelineLayout(rt->dev, rt->r5.layouts[i], NULL);
      if (rt->r5.dsls[i])    rt->vk.DestroyDescriptorSetLayout(rt->dev, rt->r5.dsls[i], NULL);
    }
    for (uint32_t nb = 0; nb <= LLB_VKR5_MAX_NBUFS; nb++) {
      if (rt->r5.canon_dsl[nb]) rt->vk.DestroyDescriptorSetLayout(rt->dev, rt->r5.canon_dsl[nb], NULL);
    }
    if (rt->r5.persist_pool) rt->vk.DestroyDescriptorPool(rt->dev, rt->r5.persist_pool, NULL);
    llb_vk_free_buf(rt, &rt->r5.d_attn_partial);
  }
  free(rt->r5.layer_descs);
  memset(&rt->r5, 0, sizeof rt->r5);
}

static inline int llb_vk_r5_bake_all_descs(LlbVkRuntime* rt, char* err, size_t err_cap) {
  const LlbVkArchSpec* sp = &rt->spec;
  const LlbCgHParams* hp = &rt->meta.hp;
  int nL = hp->n_layer;
  uint32_t max_sets = (uint32_t)nL * 24u + 32u;
  VkDescriptorPoolSize dps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, max_sets * LLB_VKR5_MAX_NBUFS };
  VkDescriptorPoolCreateInfo dpci;
  memset(&dpci, 0, sizeof dpci);
  dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  dpci.maxSets = max_sets;
  dpci.poolSizeCount = 1u;
  dpci.pPoolSizes = &dps;
  if (rt->vk.CreateDescriptorPool(rt->dev, &dpci, NULL, &rt->r5.persist_pool) != VK_SUCCESS) {
    snprintf(err, err_cap, "R5 vkCreateDescriptorPool(persistent) failed");
    return -1;
  }

  rt->r5.layer_descs = (LlbVkR5LayerDesc*)calloc((size_t)(nL > 0 ? nL : 1), sizeof(LlbVkR5LayerDesc));
  if (!rt->r5.layer_descs) {
    snprintf(err, err_cap, "oom R5 layer_descs");
    return -1;
  }
  rt->r5.n_layer_descs = nL;

  // Global pre-baked descriptor sets
  {
    LlbVkBuf* emb_dst = sp->embed_norm ? &rt->d_emb_tmp : &rt->d_res;
    VkDescriptorBufferInfo b[3] = {
      llb_vk_tinfo(&rt->tok_embd, &rt->d_dummy), llb_vk_binfo(&rt->d_tok), llb_vk_binfo(emb_dst)
    };
    if (llb_vk_r5_bake_set(rt, 3u, b, &rt->r5.ds_embed, err, err_cap) != 0) return -1;
  }
  if (sp->embed_norm) {
    VkDescriptorBufferInfo b[3] = {
      llb_vk_binfo(&rt->d_emb_tmp), llb_vk_binfo(&rt->d_dummy), llb_vk_binfo(&rt->d_res)
    };
    if (llb_vk_r5_bake_set(rt, 3u, b, &rt->r5.ds_embed_norm, err, err_cap) != 0) return -1;
  }
  if (nL > 0) {
    VkDescriptorBufferInfo b[3] = {
      llb_vk_binfo(&rt->d_res), llb_vk_tinfo(&rt->layers[0].attn_norm, &rt->d_dummy), llb_vk_binfo(&rt->d_x)
    };
    if (llb_vk_r5_bake_set(rt, 3u, b, &rt->r5.ds_l0_attn_norm, err, err_cap) != 0) return -1;
  }
  if (rt->n_experts == 0) {
    VkDescriptorBufferInfo b[3] = {
      llb_vk_binfo(&rt->d_ffn_g), llb_vk_binfo(&rt->d_ffn_u), llb_vk_binfo(&rt->d_ffn_h)
    };
    if (llb_vk_r5_bake_set(rt, 3u, b, &rt->r5.ds_ffn_act, err, err_cap) != 0) return -1;
  } else {
    VkDescriptorBufferInfo b[3] = {
      llb_vk_binfo(&rt->d_router), llb_vk_binfo(&rt->d_moe_ids), llb_vk_binfo(&rt->d_moe_wts)
    };
    if (llb_vk_r5_bake_set(rt, 3u, b, &rt->r5.ds_moe_router_topk, err, err_cap) != 0) return -1;
    if (rt->shared_expert_ffn_dim > 0) {
      VkDescriptorBufferInfo bs[3] = {
        llb_vk_binfo(&rt->d_shexp_g), llb_vk_binfo(&rt->d_shexp_u), llb_vk_binfo(&rt->d_shexp_h)
      };
      if (llb_vk_r5_bake_set(rt, 3u, bs, &rt->r5.ds_shexp_act, err, err_cap) != 0) return -1;
    }
  }
  if (rt->r5.d_attn_partial.buf) {
    VkDescriptorBufferInfo b[3] = {
      llb_vk_binfo(&rt->r5.d_attn_partial), llb_vk_binfo(&rt->d_gate), llb_vk_binfo(&rt->d_attn_out)
    };
    if (llb_vk_r5_bake_set(rt, 3u, b, &rt->r5.ds_attn_decode_reduce, err, err_cap) != 0) return -1;
  }
  {
    VkDescriptorBufferInfo b[3] = {
      llb_vk_tinfo(&rt->output, &rt->d_dummy), llb_vk_binfo(&rt->d_x), llb_vk_binfo(&rt->d_logits)
    };
    if (llb_vk_r5_bake_set(rt, 3u, b, &rt->r5.ds_lm_head, err, err_cap) != 0) return -1;
  }
  {
    VkDescriptorBufferInfo b[3] = {
      llb_vk_binfo(&rt->d_logits), llb_vk_binfo(&rt->d_next_tok), llb_vk_binfo(&rt->d_next_val)
    };
    if (llb_vk_r5_bake_set(rt, 3u, b, &rt->r5.ds_argmax, err, err_cap) != 0) return -1;
  }

  // Per-layer pre-baked descriptor sets (explicitly separates il < nL-1 vs il == nL-1 output_norm!)
  for (int il = 0; il < nL; il++) {
    const LlbVkLayer* L = &rt->layers[il];
    LlbVkR5LayerDesc* D = &rt->r5.layer_descs[il];
    {
      VkDescriptorBufferInfo b[3] = { llb_vk_tinfo(&L->wq, &rt->d_dummy), llb_vk_binfo(&rt->d_x), llb_vk_binfo(&rt->d_q) };
      if (llb_vk_r5_bake_set(rt, 3u, b, &D->ds_wq, err, err_cap) != 0) return -1;
    }
    {
      VkDescriptorBufferInfo b[3] = { llb_vk_tinfo(&L->wk, &rt->d_dummy), llb_vk_binfo(&rt->d_x), llb_vk_binfo(&rt->d_k) };
      if (llb_vk_r5_bake_set(rt, 3u, b, &D->ds_wk, err, err_cap) != 0) return -1;
    }
    {
      VkDescriptorBufferInfo b[3] = { llb_vk_tinfo(&L->wv, &rt->d_dummy), llb_vk_binfo(&rt->d_x), llb_vk_binfo(&rt->d_v) };
      if (llb_vk_r5_bake_set(rt, 3u, b, &D->ds_wv, err, err_cap) != 0) return -1;
    }
    if (sp->attn_out_gate) {
      VkDescriptorBufferInfo b[3] = { llb_vk_tinfo(&L->wgate, &rt->d_dummy), llb_vk_binfo(&rt->d_x), llb_vk_binfo(&rt->d_gate) };
      if (llb_vk_r5_bake_set(rt, 3u, b, &D->ds_wgate, err, err_cap) != 0) return -1;
    }
    if (rt->r5.pipes[LLB_VKR5_QKV_PROJ_SG] || rt->r5.pipes[LLB_VKR5_QKV_PROJ_Q4K_SG]) {
      VkDescriptorBufferInfo b[10] = {
        llb_vk_tinfo(&L->wq, &rt->d_dummy), llb_vk_tinfo(&L->wk, &rt->d_dummy), llb_vk_tinfo(&L->wv, &rt->d_dummy),
        llb_vk_binfo(&rt->d_x), llb_vk_binfo(&rt->d_q), llb_vk_binfo(&rt->d_k), llb_vk_binfo(&rt->d_v),
        llb_vk_tinfo(&L->bq, &rt->d_dummy), llb_vk_tinfo(&L->bk, &rt->d_dummy), llb_vk_tinfo(&L->bv, &rt->d_dummy)
      };
      if (llb_vk_r5_bake_set(rt, 10u, b, &D->ds_qkv_fused, err, err_cap) != 0) return -1;
    }
    if (sp->qkv_bias) {
      if (L->bq.buf) {
        VkDescriptorBufferInfo b[5] = {
          llb_vk_binfo(&rt->d_dummy), llb_vk_tinfo(&L->bq, &rt->d_dummy),
          llb_vk_binfo(&rt->d_q), llb_vk_binfo(&rt->d_dummy), llb_vk_binfo(&rt->d_dummy)
        };
        if (llb_vk_r5_bake_set(rt, 5u, b, &D->ds_bq, err, err_cap) != 0) return -1;
      }
      if (L->bk.buf) {
        VkDescriptorBufferInfo b[5] = {
          llb_vk_binfo(&rt->d_dummy), llb_vk_tinfo(&L->bk, &rt->d_dummy),
          llb_vk_binfo(&rt->d_k), llb_vk_binfo(&rt->d_dummy), llb_vk_binfo(&rt->d_dummy)
        };
        if (llb_vk_r5_bake_set(rt, 5u, b, &D->ds_bk, err, err_cap) != 0) return -1;
      }
      if (L->bv.buf) {
        VkDescriptorBufferInfo b[5] = {
          llb_vk_binfo(&rt->d_dummy), llb_vk_tinfo(&L->bv, &rt->d_dummy),
          llb_vk_binfo(&rt->d_v), llb_vk_binfo(&rt->d_dummy), llb_vk_binfo(&rt->d_dummy)
        };
        if (llb_vk_r5_bake_set(rt, 5u, b, &D->ds_bv, err, err_cap) != 0) return -1;
      }
    }
    {
      VkDescriptorBufferInfo b[7] = {
        llb_vk_binfo(&rt->d_q), llb_vk_binfo(&rt->d_k), llb_vk_binfo(&rt->d_v),
        llb_vk_tinfo(&L->attn_q_norm, &rt->d_dummy), llb_vk_tinfo(&L->attn_k_norm, &rt->d_dummy),
        llb_vk_binfo(&L->kv_k), llb_vk_binfo(&L->kv_v)
      };
      if (llb_vk_r5_bake_set(rt, 7u, b, &D->ds_qk_rope, err, err_cap) != 0) return -1;
    }
    {
      VkDescriptorBufferInfo b[5] = {
        llb_vk_binfo(&rt->d_q), llb_vk_binfo(&L->kv_k), llb_vk_binfo(&L->kv_v),
        llb_vk_binfo(&rt->d_gate), llb_vk_binfo(&rt->d_attn_out)
      };
      if (llb_vk_r5_bake_set(rt, 5u, b, &D->ds_attn, err, err_cap) != 0) return -1;
    }
    if (rt->r5.pipes[LLB_VKR5_ATTN_DECODE_SPLITK_SG] && rt->r5.d_attn_partial.buf) {
      VkDescriptorBufferInfo b[6] = {
        llb_vk_binfo(&rt->d_q), llb_vk_binfo(&L->kv_k), llb_vk_binfo(&L->kv_v),
        llb_vk_binfo(&rt->d_gate), llb_vk_binfo(&rt->d_attn_out), llb_vk_binfo(&rt->r5.d_attn_partial)
      };
      if (llb_vk_r5_bake_set(rt, 6u, b, &D->ds_attn_splitk, err, err_cap) != 0) return -1;
    }
    {
      VkDescriptorBufferInfo b[3] = { llb_vk_tinfo(&L->wo, &rt->d_dummy), llb_vk_binfo(&rt->d_attn_out), llb_vk_binfo(&rt->d_sub_out) };
      if (llb_vk_r5_bake_set(rt, 3u, b, &D->ds_wo, err, err_cap) != 0) return -1;
    }
    {
      VkDescriptorBufferInfo b[5] = {
        llb_vk_binfo(&rt->d_sub_out), llb_vk_tinfo(&L->attn_post_norm, &rt->d_dummy),
        llb_vk_binfo(&rt->d_res), llb_vk_tinfo(&L->ffn_norm, &rt->d_dummy), llb_vk_binfo(&rt->d_x)
      };
      if (llb_vk_r5_bake_set(rt, 5u, b, &D->ds_res_post_attn, err, err_cap) != 0) return -1;
    }
    if (L->is_moe) {
      {
        VkDescriptorBufferInfo b[3] = { llb_vk_tinfo(&L->ffn_gate_inp, &rt->d_dummy), llb_vk_binfo(&rt->d_x), llb_vk_binfo(&rt->d_router) };
        if (llb_vk_r5_bake_set(rt, 3u, b, &D->ds_moe_router, err, err_cap) != 0) return -1;
      }
      {
        VkDescriptorBufferInfo b[5] = {
          llb_vk_tinfo(&L->ffn_gate_exps, &rt->d_dummy), llb_vk_tinfo(&L->ffn_up_exps, &rt->d_dummy),
          llb_vk_binfo(&rt->d_x), llb_vk_binfo(&rt->d_moe_ids), llb_vk_binfo(&rt->d_moe_h)
        };
        if (llb_vk_r5_bake_set(rt, 5u, b, &D->ds_moe_gu, err, err_cap) != 0) return -1;
      }
      {
        VkDescriptorBufferInfo b[5] = {
          llb_vk_tinfo(&L->ffn_down_exps, &rt->d_dummy), llb_vk_binfo(&rt->d_moe_h),
          llb_vk_binfo(&rt->d_moe_ids), llb_vk_binfo(&rt->d_moe_wts), llb_vk_binfo(&rt->d_sub_out)
        };
        if (llb_vk_r5_bake_set(rt, 5u, b, &D->ds_moe_down, err, err_cap) != 0) return -1;
      }
      if (L->has_shexp) {
        {
          VkDescriptorBufferInfo b[3] = { llb_vk_tinfo(&L->shexp_gate, &rt->d_dummy), llb_vk_binfo(&rt->d_x), llb_vk_binfo(&rt->d_shexp_g) };
          if (llb_vk_r5_bake_set(rt, 3u, b, &D->ds_shexp_gate, err, err_cap) != 0) return -1;
        }
        {
          VkDescriptorBufferInfo b[3] = { llb_vk_tinfo(&L->shexp_up, &rt->d_dummy), llb_vk_binfo(&rt->d_x), llb_vk_binfo(&rt->d_shexp_u) };
          if (llb_vk_r5_bake_set(rt, 3u, b, &D->ds_shexp_up, err, err_cap) != 0) return -1;
        }
        if (rt->r5.pipes[LLB_VKR5_FFN_GU_ACT_SG] || rt->r5.pipes[LLB_VKR5_FFN_GU_ACT_Q4K_SG]) {
          VkDescriptorBufferInfo b[4] = {
            llb_vk_tinfo(&L->shexp_gate, &rt->d_dummy), llb_vk_tinfo(&L->shexp_up, &rt->d_dummy),
            llb_vk_binfo(&rt->d_x), llb_vk_binfo(&rt->d_shexp_h)
          };
          if (llb_vk_r5_bake_set(rt, 4u, b, &D->ds_shexp_gu_fused, err, err_cap) != 0) return -1;
        }
        {
          VkDescriptorBufferInfo b[3] = { llb_vk_tinfo(&L->shexp_down, &rt->d_dummy), llb_vk_binfo(&rt->d_shexp_h), llb_vk_binfo(&rt->d_shexp_out) };
          if (llb_vk_r5_bake_set(rt, 3u, b, &D->ds_shexp_down, err, err_cap) != 0) return -1;
        }
        {
          VkDescriptorBufferInfo b[5] = {
            llb_vk_binfo(&rt->d_shexp_out), llb_vk_tinfo(&L->shexp_gate_inp, &rt->d_dummy),
            llb_vk_binfo(&rt->d_sub_out), llb_vk_binfo(&rt->d_x), llb_vk_binfo(&rt->d_dummy)
          };
          if (llb_vk_r5_bake_set(rt, 5u, b, &D->ds_shexp_add, err, err_cap) != 0) return -1;
        }
      }
    } else {
      {
        VkDescriptorBufferInfo b[3] = { llb_vk_tinfo(&L->ffn_gate, &rt->d_dummy), llb_vk_binfo(&rt->d_x), llb_vk_binfo(&rt->d_ffn_g) };
        if (llb_vk_r5_bake_set(rt, 3u, b, &D->ds_ffn_gate, err, err_cap) != 0) return -1;
      }
      {
        VkDescriptorBufferInfo b[3] = { llb_vk_tinfo(&L->ffn_up, &rt->d_dummy), llb_vk_binfo(&rt->d_x), llb_vk_binfo(&rt->d_ffn_u) };
        if (llb_vk_r5_bake_set(rt, 3u, b, &D->ds_ffn_up, err, err_cap) != 0) return -1;
      }
      if (rt->r5.pipes[LLB_VKR5_FFN_GU_ACT_SG] || rt->r5.pipes[LLB_VKR5_FFN_GU_ACT_Q4K_SG]) {
        VkDescriptorBufferInfo b[4] = {
          llb_vk_tinfo(&L->ffn_gate, &rt->d_dummy), llb_vk_tinfo(&L->ffn_up, &rt->d_dummy),
          llb_vk_binfo(&rt->d_x), llb_vk_binfo(&rt->d_ffn_h)
        };
        if (llb_vk_r5_bake_set(rt, 4u, b, &D->ds_ffn_gu_fused, err, err_cap) != 0) return -1;
      }
      {
        VkDescriptorBufferInfo b[3] = { llb_vk_tinfo(&L->ffn_down, &rt->d_dummy), llb_vk_binfo(&rt->d_ffn_h), llb_vk_binfo(&rt->d_sub_out) };
        if (llb_vk_r5_bake_set(rt, 3u, b, &D->ds_ffn_down, err, err_cap) != 0) return -1;
      }
    }
    {
      const LlbVkTensor* next_w = (il + 1 < nL) ? &rt->layers[il + 1].attn_norm : &rt->output_norm;
      VkDescriptorBufferInfo b[5] = {
        llb_vk_binfo(&rt->d_sub_out), llb_vk_tinfo(&L->ffn_post_norm, &rt->d_dummy),
        llb_vk_binfo(&rt->d_res), llb_vk_tinfo(next_w, &rt->d_dummy), llb_vk_binfo(&rt->d_x)
      };
      if (llb_vk_r5_bake_set(rt, 5u, b, &D->ds_res_post_ffn, err, err_cap) != 0) return -1;
    }
  }

  rt->r5.desc_baked = 1;
  return 0;
}

static inline int llb_vk_r5_init(LlbVkRuntime* rt, char* err, size_t err_cap) {
  memset(&rt->r5, 0, sizeof rt->r5);
  if (rt->gplan.vk_decode_mode <= 0 && rt->gplan.vk_prefill_mode <= 0 && rt->gplan.vk_desc_mode <= 0) {
    return 0;
  }

  // Probe subgroup arithmetic capability (strictly disabled on mobile_vk / non-32 subgroup widths)
  rt->r5.subgroup_size = 32u;
  if (!rt->spec.is_mobile && rt->vk.GetPhysicalDeviceProperties2 &&
      rt->props.apiVersion >= VK_API_VERSION_1_1) {
    VkPhysicalDeviceSubgroupProperties sgp;
    memset(&sgp, 0, sizeof sgp);
    sgp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    VkPhysicalDeviceProperties2 p2;
    memset(&p2, 0, sizeof p2);
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &sgp;
    rt->vk.GetPhysicalDeviceProperties2(rt->phys, &p2);
    rt->r5.subgroup_size = sgp.subgroupSize;
    if ((sgp.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
        (sgp.supportedOperations & VK_SUBGROUP_FEATURE_BASIC_BIT) &&
        (sgp.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) &&
        sgp.subgroupSize == 32u) {
      rt->r5.has_subgroup_arith = 1;
    }
  }

  // Create compute pipelines for embedded R5 SPIR-V blobs
  int n_r5 = rt->spec.n_r5_shaders;
  if (n_r5 > LLB_VK_R5_MAX_SHADERS) n_r5 = LLB_VK_R5_MAX_SHADERS;
  for (int i = 0; i < n_r5; i++) {
    const LlbVkR5ShaderBlob* blob = &rt->spec.r5_shaders[i];
    int needs_sg = 0;
    int rid = llb_vk_r5_name_to_id(blob->name, &needs_sg);
    if (rid < 0 || rid >= LLB_VKR5_PIPE_COUNT) continue;
    if (needs_sg && !rt->r5.has_subgroup_arith) continue;
    if (rt->r5.pipes[rid]) continue;
    if (!blob->data || blob->size < 20u || (blob->size & 3u) != 0u) {
      snprintf(err, err_cap, "invalid R5 SPIR-V blob for '%s' (size=%zu)", blob->name, blob->size);
      llb_vk_r5_free(rt);
      return -1;
    }
    uint32_t magic = 0u;
    memcpy(&magic, blob->data, 4u);
    if (magic != LLB_VK_SPV_MAGIC) {
      snprintf(err, err_cap, "bad R5 SPIR-V magic 0x%08x for '%s'", magic, blob->name);
      llb_vk_r5_free(rt);
      return -1;
    }
    if (llb_vk_r5_create_dsl(rt, blob->n_bufs, &rt->r5.dsls[rid], err, err_cap) != 0) {
      llb_vk_r5_free(rt);
      return -1;
    }
    VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0u, (uint32_t)sizeof(LlbVkPC) };
    VkPipelineLayoutCreateInfo plci;
    memset(&plci, 0, sizeof plci);
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1u;
    plci.pSetLayouts = &rt->r5.dsls[rid];
    plci.pushConstantRangeCount = 1u;
    plci.pPushConstantRanges = &pcr;
    if (rt->vk.CreatePipelineLayout(rt->dev, &plci, NULL, &rt->r5.layouts[rid]) != VK_SUCCESS) {
      snprintf(err, err_cap, "R5 vkCreatePipelineLayout('%s') failed", blob->name);
      llb_vk_r5_free(rt);
      return -1;
    }
    VkShaderModuleCreateInfo smci;
    memset(&smci, 0, sizeof smci);
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = blob->size;
    smci.pCode = (const uint32_t*)blob->data;
    VkShaderModule sm = VK_NULL_HANDLE;
    if (rt->vk.CreateShaderModule(rt->dev, &smci, NULL, &sm) != VK_SUCCESS) {
      snprintf(err, err_cap, "R5 vkCreateShaderModule('%s') failed", blob->name);
      llb_vk_r5_free(rt);
      return -1;
    }
    VkComputePipelineCreateInfo cp;
    memset(&cp, 0, sizeof cp);
    cp.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cp.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cp.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cp.stage.module = sm;
    cp.stage.pName = "main";
    cp.layout = rt->r5.layouts[rid];
    VkResult pr = rt->vk.CreateComputePipelines(rt->dev, VK_NULL_HANDLE, 1u, &cp, NULL, &rt->r5.pipes[rid]);
    rt->vk.DestroyShaderModule(rt->dev, sm, NULL);
    if (pr != VK_SUCCESS) {
      snprintf(err, err_cap, "R5 vkCreateComputePipelines('%s') failed (%d)", blob->name, (int)pr);
      llb_vk_r5_free(rt);
      return -1;
    }
    rt->r5.nbufs[rid] = blob->n_bufs;
    rt->r5.n_pipes_ready++;
  }

  // Allocate Split-K partial buffer if Split-K decode shader is active
  if (rt->r5.pipes[LLB_VKR5_ATTN_DECODE_SPLITK_SG]) {
    uint64_t pbytes = (uint64_t)rt->meta.hp.n_head * (uint64_t)LLB_VKR5_MAX_SPLITS *
                      (uint64_t)(rt->meta.hp.head_dim + 2) * sizeof(float);
    if (llb_vk_alloc_dev_buf(rt, pbytes, &rt->r5.d_attn_partial, err, err_cap) != 0) {
      llb_vk_r5_free(rt);
      return -1;
    }
  }

  // Pre-bake persistent descriptor table when Path 5c (`vk_desc_mode >= 1`) is enabled
  if (rt->gplan.vk_desc_mode >= 1) {
    if (llb_vk_r5_bake_all_descs(rt, err, err_cap) != 0) {
      llb_vk_r5_free(rt);
      return -1;
    }
  }

  rt->r5.inited = 1;
  return 0;
}

// Lightweight compute-to-compute memory barrier (no unnecessary transfer-stage sync!)
static inline void llb_vk_r5_compute_barrier(LlbVkRuntime* rt) {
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

// ---- Unified R5/Base Dispatch (Cached Persistent DS or Transient DS + Coalesced Barrier) ----
static inline int llb_vk_r5_dispatch(
    LlbVkRuntime* rt, int is_r5_pipe, int pid,
    VkDescriptorSet cached_ds,
    const VkDescriptorBufferInfo* infos, uint32_t n_bufs,
    const LlbVkPC* pc, uint32_t gx, uint32_t gy, uint32_t gz,
    int do_barrier, char* err, size_t cap) {
  if (gx == 0u || gy == 0u || gz == 0u) return 0;
  if (gx > rt->props.limits.maxComputeWorkGroupCount[0] ||
      gy > rt->props.limits.maxComputeWorkGroupCount[1] ||
      gz > rt->props.limits.maxComputeWorkGroupCount[2]) {
    snprintf(err, cap, "R5 Vulkan dispatch grid (%u,%u,%u) exceeds device limits", gx, gy, gz);
    return -1;
  }

  VkPipeline pipe = is_r5_pipe ? rt->r5.pipes[pid] : rt->pipes[pid];
  VkPipelineLayout layout = is_r5_pipe ? rt->r5.layouts[pid] : rt->layouts[pid];
  VkDescriptorSetLayout dsl = is_r5_pipe ? rt->r5.dsls[pid] : rt->dsls[pid];
  VkDescriptorSet ds = VK_NULL_HANDLE;

  if (rt->r5.desc_baked && cached_ds != VK_NULL_HANDLE) {
    if (!rt->cmd_open && llb_vk_cmd_begin(rt, err, cap) != 0) return -1;
    ds = cached_ds;
  } else {
    if (rt->sets_used + 2u >= (LLB_VK_DESC_MAXSETS / 2u)) {
      if (llb_vk_flush(rt, err, cap) != 0) return -1;
      if (llb_vk_cmd_begin(rt, err, cap) != 0) return -1;
    }
    if (!rt->cmd_open && llb_vk_cmd_begin(rt, err, cap) != 0) return -1;

    VkDescriptorSetAllocateInfo dai;
    memset(&dai, 0, sizeof dai);
    dai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dai.descriptorPool = rt->desc_pool;
    dai.descriptorSetCount = 1u;
    dai.pSetLayouts = &dsl;
    if (rt->vk.AllocateDescriptorSets(rt->dev, &dai, &ds) != VK_SUCCESS) {
      snprintf(err, cap, "R5 vkAllocateDescriptorSets failed (r5=%d pipe=%d)", is_r5_pipe, pid);
      return -1;
    }
    rt->sets_used++;

    VkWriteDescriptorSet writes[LLB_VKR5_MAX_NBUFS];
    for (uint32_t i = 0; i < n_bufs; i++) {
      memset(&writes[i], 0, sizeof writes[i]);
      writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      writes[i].dstSet = ds;
      writes[i].dstBinding = i;
      writes[i].descriptorCount = 1u;
      writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
      writes[i].pBufferInfo = &infos[i];
    }
    rt->vk.UpdateDescriptorSets(rt->dev, n_bufs, writes, 0u, NULL);
  }

  rt->vk.CmdBindPipeline(rt->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
  rt->vk.CmdBindDescriptorSets(rt->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0u, 1u, &ds, 0u, NULL);
  rt->vk.CmdPushConstants(rt->cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0u, (uint32_t)sizeof(*pc), pc);
  rt->vk.CmdDispatch(rt->cmd, gx, gy, gz);
  if (do_barrier) llb_vk_r5_compute_barrier(rt);
  return 0;
}

static inline int llb_vk_r5_linear(
    LlbVkRuntime* rt, const LlbVkTensor* W,
    const LlbVkBuf* X, const LlbVkBuf* Y,
    VkDescriptorSet cached_ds,
    uint32_t M, uint32_t N, uint32_t K, uint32_t x_row_off,
    int do_barrier, char* err, size_t cap) {
  VkDescriptorBufferInfo bufs[3] = {
    llb_vk_tinfo(W, &rt->d_dummy), llb_vk_binfo(X), llb_vk_binfo(Y)
  };
  LlbVkPC pc;
  memset(&pc, 0, sizeof pc);
  pc.u0 = M; pc.u1 = N; pc.u2 = K; pc.u3 = W->ty; pc.u4 = x_row_off;

  // Path 5b: SMEM-tiled prefill GEMM for M >= 8 (Q4_K / Q6_K / Q8_0, works on BOTH vulkan & mobile_vk!)
  if (rt->gplan.vk_prefill_mode >= 1 && M >= 8u) {
    if (W->ty == LLB_TY_Q4_K) {
      if (M >= 64u && rt->r5.pipes[LLB_VKR5_LINEAR_Q4_K_TILED64]) {
        return llb_vk_r5_dispatch(rt, 1, LLB_VKR5_LINEAR_Q4_K_TILED64, cached_ds, bufs, 3u, &pc,
                                  (N + 63u) / 64u, (M + 63u) / 64u, 1u, do_barrier, err, cap);
      }
      if (rt->r5.pipes[LLB_VKR5_LINEAR_Q4_K_TILED]) {
        return llb_vk_r5_dispatch(rt, 1, LLB_VKR5_LINEAR_Q4_K_TILED, cached_ds, bufs, 3u, &pc,
                                  (N + 63u) / 64u, (M + 31u) / 32u, 1u, do_barrier, err, cap);
      }
    } else if (W->ty == LLB_TY_Q6_K && rt->r5.pipes[LLB_VKR5_LINEAR_Q6_K_TILED]) {
      return llb_vk_r5_dispatch(rt, 1, LLB_VKR5_LINEAR_Q6_K_TILED, cached_ds, bufs, 3u, &pc,
                                (N + 63u) / 64u, (M + 31u) / 32u, 1u, do_barrier, err, cap);
    } else if (W->ty == LLB_TY_Q8_0 && rt->r5.pipes[LLB_VKR5_LINEAR_Q8_0_TILED]) {
      return llb_vk_r5_dispatch(rt, 1, LLB_VKR5_LINEAR_Q8_0_TILED, cached_ds, bufs, 3u, &pc,
                                (N + 63u) / 64u, (M + 31u) / 32u, 1u, do_barrier, err, cap);
    }
  }

  // Path 5a: Coalesced NR=2 subgroup decode GEMV (4 rows/WG = 2 subgroups x 2 rows)
  if (rt->gplan.vk_decode_mode >= 1 && rt->r5.has_subgroup_arith) {
    int r5p = -1;
    if (W->ty == LLB_TY_Q4_K && rt->r5.pipes[LLB_VKR5_LINEAR_Q4_K_SG])      r5p = LLB_VKR5_LINEAR_Q4_K_SG;
    else if (W->ty == LLB_TY_Q6_K && rt->r5.pipes[LLB_VKR5_LINEAR_Q6_K_SG]) r5p = LLB_VKR5_LINEAR_Q6_K_SG;
    else if (W->ty == LLB_TY_Q8_0 && rt->r5.pipes[LLB_VKR5_LINEAR_Q8_0_SG]) r5p = LLB_VKR5_LINEAR_Q8_0_SG;
    if (r5p >= 0) {
      return llb_vk_r5_dispatch(rt, 1, r5p, cached_ds, bufs, 3u, &pc,
                                (N + 3u) / 4u, M, 1u, do_barrier, err, cap);
    }
  }

  // Fallback to base R4 linear pipeline (still preserves cached DS + coalesced barrier when Path 5c active!)
  uint32_t wg = (uint32_t)(rt->sched.vk_workgroup_x > 0 ? rt->sched.vk_workgroup_x : 128);
  uint32_t sg = (uint32_t)(rt->sched.vk_subgroup_size > 0 ? rt->sched.vk_subgroup_size : 32);
  uint32_t rpw = (wg >= sg) ? (wg / sg) : 1u;
  int pid = LLB_VKP_LINEAR_F32;
  if (W->ty == LLB_TY_Q4_K)      pid = LLB_VKP_LINEAR_Q4_K;
  else if (W->ty == LLB_TY_Q6_K) pid = LLB_VKP_LINEAR_Q6_K;
  else if (W->ty == LLB_TY_Q8_0) pid = LLB_VKP_LINEAR_Q8_0;
  return llb_vk_r5_dispatch(rt, 0, pid, cached_ds, bufs, 3u, &pc,
                            (N + rpw - 1u) / rpw, M, 1u, do_barrier, err, cap);
}

// ---- Release 5 Vulkan Forward Pass (Paths 5a + 5b + 5c, Dense + MoE) --------
static inline int llb_vk_r5_forward_chunk(
    LlbVkRuntime* rt, const int32_t* toks, int M,
    int32_t* out_tok, float* out_logits,
    int is_decode_prof, char* err, size_t cap) {
  if (!rt->r5.inited) return 0;
  if (M <= 0 || M > LLB_VK_M_MAX) { snprintf(err, cap, "invalid chunk M=%d", M); return -1; }
  if (rt->pos + M > rt->ctx_cap) {
    snprintf(err, cap, "ctx overflow pos=%d M=%d cap=%d", rt->pos, M, rt->ctx_cap);
    return -1;
  }

  const LlbVkArchSpec* sp = &rt->spec;
  const LlbCgHParams* hp = &rt->meta.hp;
  uint32_t D = (uint32_t)hp->n_embd, FF = (uint32_t)hp->n_ff;
  uint32_t H = (uint32_t)hp->n_head, NKV_H = (uint32_t)hp->n_head_kv, HD = (uint32_t)hp->head_dim;
  uint32_t NQ = H * HD, NKV = NKV_H * HD, V = (uint32_t)hp->n_vocab;
  uint32_t wg = (uint32_t)(rt->sched.vk_workgroup_x > 0 ? rt->sched.vk_workgroup_x : 128);
  uint32_t sg = (uint32_t)(rt->sched.vk_subgroup_size > 0 ? rt->sched.vk_subgroup_size : 32);
  uint32_t rpw = (wg >= sg) ? (wg / sg) : 1u;
  int coalesce = (rt->gplan.vk_desc_mode >= 1) ? 1 : 0;
  int use_sg = (rt->gplan.vk_decode_mode >= 1 && rt->r5.has_subgroup_arith) ? 1 : 0;
  int use_tiled = (rt->gplan.vk_prefill_mode >= 1 && M >= 8) ? 1 : 0;

  for (int i = 0; i < M; i++) {
    if (toks[i] < 0 || toks[i] >= (int)V) {
      snprintf(err, cap, "token id out of range: %d (vocab=%u)", toks[i], V);
      return -1;
    }
  }
  if (llb_vk_upload_raw(rt, rt->d_tok.buf, 0, toks, (uint64_t)M * 4ull, err, cap) != 0) return -1;

  rt->active_stages = rt->profile_enabled ? (is_decode_prof ? &rt->prof_decode : &rt->prof_prefill) : NULL;
  if (llb_vk_cmd_begin(rt, err, cap) != 0) return -1;

  // 1. Embedding lookup (+ optional weightless embed_norm)
  {
    LlbVkStageSpan s = llb_vk_stage_begin(rt, LLB_VK_STG_EMBED, err, cap);
    LlbVkBuf* dst = sp->embed_norm ? &rt->d_emb_tmp : &rt->d_res;
    VkDescriptorBufferInfo b[3] = {
      llb_vk_tinfo(&rt->tok_embd, &rt->d_dummy), llb_vk_binfo(&rt->d_tok), llb_vk_binfo(dst)
    };
    LlbVkPC pc; memset(&pc, 0, sizeof pc);
    pc.u0 = (uint32_t)M; pc.u1 = D; pc.u2 = V; pc.u3 = rt->tok_embd.ty;
    pc.f0 = sp->embed_scale_sqrtd ? sqrtf((float)D) : 1.0f;
    if (llb_vk_r5_dispatch(rt, 0, LLB_VKP_EMBED, rt->r5.ds_embed, b, 3u, &pc,
                           (D + wg - 1u) / wg, (uint32_t)M, 1u, 1, err, cap) != 0) return -1;
    if (sp->embed_norm) {
      VkDescriptorBufferInfo b2[3] = {
        llb_vk_binfo(&rt->d_emb_tmp), llb_vk_binfo(&rt->d_dummy), llb_vk_binfo(&rt->d_res)
      };
      LlbVkPC pc2; memset(&pc2, 0, sizeof pc2);
      pc2.u0 = (uint32_t)M; pc2.u1 = D; pc2.u2 = 0u; pc2.f0 = hp->rms_eps;
      int r5n = (use_sg && rt->r5.pipes[LLB_VKR5_RMSNORM_SG]) ? 1 : 0;
      if (llb_vk_r5_dispatch(rt, r5n, r5n ? LLB_VKR5_RMSNORM_SG : LLB_VKP_RMSNORM,
                             rt->r5.ds_embed_norm, b2, 3u, &pc2,
                             (uint32_t)M, 1u, 1u, 1, err, cap) != 0) return -1;
    }
    llb_vk_stage_end(rt, s, err, cap);
  }

  // 2. Layer 0 pre-attention norm
  if (hp->n_layer > 0) {
    LlbVkStageSpan s = llb_vk_stage_begin(rt, LLB_VK_STG_NORM, err, cap);
    VkDescriptorBufferInfo b[3] = {
      llb_vk_binfo(&rt->d_res), llb_vk_tinfo(&rt->layers[0].attn_norm, &rt->d_dummy), llb_vk_binfo(&rt->d_x)
    };
    LlbVkPC pc; memset(&pc, 0, sizeof pc);
    pc.u0 = (uint32_t)M; pc.u1 = D; pc.u2 = 1u; pc.f0 = hp->rms_eps;
    int r5n = (use_sg && rt->r5.pipes[LLB_VKR5_RMSNORM_SG]) ? 1 : 0;
    if (llb_vk_r5_dispatch(rt, r5n, r5n ? LLB_VKR5_RMSNORM_SG : LLB_VKP_RMSNORM,
                           rt->r5.ds_l0_attn_norm, b, 3u, &pc,
                           (uint32_t)M, 1u, 1u, 1, err, cap) != 0) return -1;
    llb_vk_stage_end(rt, s, err, cap);
  }

  // 3. Transformer layers
  for (int il = 0; il < hp->n_layer; il++) {
    const LlbVkLayer* L = &rt->layers[il];
    const LlbVkR5LayerDesc* LD = rt->r5.desc_baked ? &rt->r5.layer_descs[il] : NULL;

    // 3a. QKV (+ optional gate + QKV bias)
    {
      LlbVkStageSpan s = llb_vk_stage_begin(rt, LLB_VK_STG_QKV, err, cap);
      int pure_q4k_qkv = (L->wq.ty == LLB_TY_Q4_K && L->wk.ty == LLB_TY_Q4_K && L->wv.ty == LLB_TY_Q4_K &&
                          rt->r5.pipes[LLB_VKR5_QKV_PROJ_Q4K_SG] != VK_NULL_HANDLE);
      int can_fuse_qkv = (use_sg && !use_tiled &&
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
        pc.u0 = (uint32_t)M; pc.u1 = NQ; pc.u2 = NKV; pc.u3 = D;
        pc.u4 = L->wq.ty; pc.u5 = L->wk.ty; pc.u6 = L->wv.ty; pc.u7 = bmask;
        uint32_t gx = ((NQ + 3u) >> 2u) + 2u * ((NKV + 3u) >> 2u);
        int qkv_bar = (coalesce && sp->attn_out_gate) ? 0 : 1;
        int qkv_pipe = pure_q4k_qkv ? LLB_VKR5_QKV_PROJ_Q4K_SG : LLB_VKR5_QKV_PROJ_SG;
        if (llb_vk_r5_dispatch(rt, 1, qkv_pipe, LD ? LD->ds_qkv_fused : VK_NULL_HANDLE,
                               b, 10u, &pc, gx, (uint32_t)M, 1u, qkv_bar, err, cap) != 0) return -1;
        if (sp->attn_out_gate) {
          if (llb_vk_r5_linear(rt, &L->wgate, &rt->d_x, &rt->d_gate, LD ? LD->ds_wgate : VK_NULL_HANDLE,
                               (uint32_t)M, NQ, D, 0u, 1, err, cap) != 0) return -1;
        }
      } else {
        // Fork-join barrier coalescing: wq || wk || wv (|| wgate) execute with ONE barrier at the join!
        int has_any_bias = (sp->qkv_bias && (L->bq.buf || L->bk.buf || L->bv.buf));
        int bar_mid = coalesce ? 0 : 1;
        int bar_wv = (coalesce && sp->attn_out_gate && !has_any_bias) ? 0 : 1;
        if (llb_vk_r5_linear(rt, &L->wq, &rt->d_x, &rt->d_q, LD ? LD->ds_wq : VK_NULL_HANDLE,
                             (uint32_t)M, NQ, D, 0u, bar_mid, err, cap) != 0) return -1;
        if (llb_vk_r5_linear(rt, &L->wk, &rt->d_x, &rt->d_k, LD ? LD->ds_wk : VK_NULL_HANDLE,
                             (uint32_t)M, NKV, D, 0u, bar_mid, err, cap) != 0) return -1;
        if (llb_vk_r5_linear(rt, &L->wv, &rt->d_x, &rt->d_v, LD ? LD->ds_wv : VK_NULL_HANDLE,
                             (uint32_t)M, NKV, D, 0u, bar_wv, err, cap) != 0) return -1;
        if (sp->attn_out_gate) {
          int bar_wg = (coalesce && has_any_bias) ? 0 : 1;
          if (llb_vk_r5_linear(rt, &L->wgate, &rt->d_x, &rt->d_gate, LD ? LD->ds_wgate : VK_NULL_HANDLE,
                               (uint32_t)M, NQ, D, 0u, bar_wg, err, cap) != 0) return -1;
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
            pc.u0 = (uint32_t)M; pc.u1 = ns[bi]; pc.u2 = 2u;
            int bar_b = (coalesce && bi != last_bi) ? 0 : 1;
            int r5r = (use_sg && rt->r5.pipes[LLB_VKR5_RES_NORM_SG]) ? 1 : 0;
            uint32_t bgx = r5r ? (((ns[bi] >> 2u) + 255u) / 256u) : ((ns[bi] + wg - 1u) / wg);
            if (llb_vk_r5_dispatch(rt, r5r, r5r ? LLB_VKR5_RES_NORM_SG : LLB_VKP_RES_NORM,
                                   cds[bi], b, 5u, &pc, bgx, (uint32_t)M, 1u,
                                   bar_b, err, cap) != 0) return -1;
          }
        }
      }
      llb_vk_stage_end(rt, s, err, cap);
    }

    // 3b. QK-Norm + RoPE + FP16 KV Cache Write
    {
      LlbVkStageSpan s = llb_vk_stage_begin(rt, LLB_VK_STG_QK_ROPE, err, cap);
      VkDescriptorBufferInfo b[7] = {
        llb_vk_binfo(&rt->d_q), llb_vk_binfo(&rt->d_k), llb_vk_binfo(&rt->d_v),
        llb_vk_tinfo(&L->attn_q_norm, &rt->d_dummy), llb_vk_tinfo(&L->attn_k_norm, &rt->d_dummy),
        llb_vk_binfo(&L->kv_k), llb_vk_binfo(&L->kv_v)
      };
      LlbVkPC pc; memset(&pc, 0, sizeof pc);
      pc.u0 = (uint32_t)M; pc.u1 = (uint32_t)rt->pos; pc.u2 = H; pc.u3 = NKV_H;
      pc.u4 = HD; pc.u5 = (uint32_t)L->kv_cap; pc.u6 = (uint32_t)L->is_swa;
      pc.u7 = (uint32_t)L->use_rope; pc.u8 = (uint32_t)sp->rope_style; pc.u9 = (uint32_t)sp->qk_norm;
      pc.f0 = (L->is_swa && hp->rope_theta_swa > 0.0f) ? hp->rope_theta_swa : hp->rope_theta;
      pc.f1 = hp->rms_eps;
      int r5q = (use_sg && rt->r5.pipes[LLB_VKR5_QK_NORM_ROPE_KV_SG]) ? 1 : 0;
      if (llb_vk_r5_dispatch(rt, r5q, r5q ? LLB_VKR5_QK_NORM_ROPE_KV_SG : LLB_VKP_QK_NORM_ROPE_KV,
                             LD ? LD->ds_qk_rope : VK_NULL_HANDLE, b, 7u, &pc,
                             H + NKV_H, (uint32_t)M, 1u, 1, err, cap) != 0) return -1;
      llb_vk_stage_end(rt, s, err, cap);
    }

    // 3c. Causal + Optional SWA GQA Attention (+ Split-K Subgroup FlashDecode / Subgroup FlashPrefill)
    {
      LlbVkStageSpan s = llb_vk_stage_begin(rt, LLB_VK_STG_ATTN, err, cap);
      LlbVkPC pc; memset(&pc, 0, sizeof pc);
      pc.u0 = (uint32_t)M; pc.u1 = (uint32_t)rt->pos; pc.u2 = H; pc.u3 = NKV_H;
      pc.u4 = HD; pc.u5 = (uint32_t)hp->sliding_window; pc.u6 = (uint32_t)L->kv_cap;
      pc.u7 = (uint32_t)L->is_swa; pc.u8 = (uint32_t)sp->attn_out_gate;

      if (M == 1 && use_sg && rt->r5.pipes[LLB_VKR5_ATTN_DECODE_SPLITK_SG] &&
          rt->r5.pipes[LLB_VKR5_ATTN_DECODE_REDUCE]) {
        uint32_t pos_u = (uint32_t)rt->pos;
        uint32_t swa_u = (uint32_t)hp->sliding_window;
        uint32_t k_lo = (L->is_swa && swa_u > 0u && pos_u + 1u > swa_u) ? (pos_u + 1u - swa_u) : 0u;
        uint32_t k_len = (pos_u + 1u) - k_lo;
        uint32_t split_k = 1u;
        if (rt->sched.flash_decode_split_k > 0) {
          split_k = (uint32_t)rt->sched.flash_decode_split_k;
        } else {
          if (k_len >= 128u)     split_k = 16u;
          else if (k_len >= 16u) split_k = 8u;
          else                   split_k = 1u;
        }
        if (split_k > LLB_VKR5_MAX_SPLITS) split_k = LLB_VKR5_MAX_SPLITS;
        if (split_k > k_len && k_len > 0u) split_k = k_len;
        if (split_k == 0u) split_k = 1u;
        pc.u9 = split_k;

        VkDescriptorBufferInfo b[6] = {
          llb_vk_binfo(&rt->d_q), llb_vk_binfo(&L->kv_k), llb_vk_binfo(&L->kv_v),
          llb_vk_binfo(&rt->d_gate), llb_vk_binfo(&rt->d_attn_out), llb_vk_binfo(&rt->r5.d_attn_partial)
        };
        if (llb_vk_r5_dispatch(rt, 1, LLB_VKR5_ATTN_DECODE_SPLITK_SG,
                               LD ? LD->ds_attn_splitk : VK_NULL_HANDLE, b, 6u, &pc,
                               H, split_k, 1u, 1, err, cap) != 0) return -1;
        if (split_k > 1u) {
          VkDescriptorBufferInfo br[3] = {
            llb_vk_binfo(&rt->r5.d_attn_partial), llb_vk_binfo(&rt->d_gate), llb_vk_binfo(&rt->d_attn_out)
          };
          if (llb_vk_r5_dispatch(rt, 1, LLB_VKR5_ATTN_DECODE_REDUCE,
                                 rt->r5.ds_attn_decode_reduce, br, 3u, &pc,
                                 H, 1u, 1u, 1, err, cap) != 0) return -1;
        }
      } else if (M >= 2 && rt->r5.has_subgroup_arith && rt->r5.pipes[LLB_VKR5_ATTN_PREFILL_SG]) {
        VkDescriptorBufferInfo b[5] = {
          llb_vk_binfo(&rt->d_q), llb_vk_binfo(&L->kv_k), llb_vk_binfo(&L->kv_v),
          llb_vk_binfo(&rt->d_gate), llb_vk_binfo(&rt->d_attn_out)
        };
        if (llb_vk_r5_dispatch(rt, 1, LLB_VKR5_ATTN_PREFILL_SG,
                               LD ? LD->ds_attn : VK_NULL_HANDLE, b, 5u, &pc,
                               H, ((uint32_t)M + 3u) >> 2u, 1u, 1, err, cap) != 0) return -1;
      } else {
        VkDescriptorBufferInfo b[5] = {
          llb_vk_binfo(&rt->d_q), llb_vk_binfo(&L->kv_k), llb_vk_binfo(&L->kv_v),
          llb_vk_binfo(&rt->d_gate), llb_vk_binfo(&rt->d_attn_out)
        };
        if (llb_vk_r5_dispatch(rt, 0, LLB_VKP_ATTN_CAUSAL,
                               LD ? LD->ds_attn : VK_NULL_HANDLE, b, 5u, &pc,
                               H, (uint32_t)M, 1u, 1, err, cap) != 0) return -1;
      }
      llb_vk_stage_end(rt, s, err, cap);
    }

    // 3d. O Projection
    {
      LlbVkStageSpan s = llb_vk_stage_begin(rt, LLB_VK_STG_WO, err, cap);
      if (llb_vk_r5_linear(rt, &L->wo, &rt->d_attn_out, &rt->d_sub_out, LD ? LD->ds_wo : VK_NULL_HANDLE,
                           (uint32_t)M, D, NQ, 0u, 1, err, cap) != 0) return -1;
      llb_vk_stage_end(rt, s, err, cap);
    }

    // 3e. Residual Add (+ optional post_attn_norm) + Pre-FFN Norm
    {
      LlbVkStageSpan s = llb_vk_stage_begin(rt, LLB_VK_STG_NORM, err, cap);
      VkDescriptorBufferInfo b[5] = {
        llb_vk_binfo(&rt->d_sub_out), llb_vk_tinfo(&L->attn_post_norm, &rt->d_dummy),
        llb_vk_binfo(&rt->d_res), llb_vk_tinfo(&L->ffn_norm, &rt->d_dummy), llb_vk_binfo(&rt->d_x)
      };
      LlbVkPC pc; memset(&pc, 0, sizeof pc);
      pc.u0 = (uint32_t)M; pc.u1 = D; pc.u2 = sp->sandwich_norm ? 1u : 0u;
      pc.f0 = hp->rms_eps; pc.f1 = hp->post_norm_eps;
      int r5r = (use_sg && rt->r5.pipes[LLB_VKR5_RES_NORM_SG]) ? 1 : 0;
      if (llb_vk_r5_dispatch(rt, r5r, r5r ? LLB_VKR5_RES_NORM_SG : LLB_VKP_RES_NORM,
                             LD ? LD->ds_res_post_attn : VK_NULL_HANDLE, b, 5u, &pc,
                             (uint32_t)M, 1u, 1u, 1, err, cap) != 0) return -1;
      llb_vk_stage_end(rt, s, err, cap);
    }

    // 3f. Dense FFN or MoE FFN
    {
      LlbVkStageSpan s = llb_vk_stage_begin(rt, LLB_VK_STG_FFN, err, cap);
      if (L->is_moe) {
        uint32_t E = (uint32_t)rt->n_experts, KU = (uint32_t)rt->n_experts_used, EF = (uint32_t)rt->expert_ffn_dim;
        if (llb_vk_r5_linear(rt, &L->ffn_gate_inp, &rt->d_x, &rt->d_router,
                             LD ? LD->ds_moe_router : VK_NULL_HANDLE,
                             (uint32_t)M, E, D, 0u, 1, err, cap) != 0) return -1;
        {
          VkDescriptorBufferInfo b[3] = {
            llb_vk_binfo(&rt->d_router), llb_vk_binfo(&rt->d_moe_ids), llb_vk_binfo(&rt->d_moe_wts)
          };
          LlbVkPC pc; memset(&pc, 0, sizeof pc);
          pc.u0 = (uint32_t)M; pc.u1 = E; pc.u2 = KU;
          pc.u3 = (uint32_t)rt->moe_gating_func; pc.u4 = (uint32_t)sp->moe_norm_topk_prob;
          pc.f0 = rt->expert_weights_scale;
          if (llb_vk_r5_dispatch(rt, 0, LLB_VKP_MOE_ROUTER_TOPK, rt->r5.ds_moe_router_topk, b, 3u, &pc,
                                 (uint32_t)M, 1u, 1u, 1, err, cap) != 0) return -1;
        }
        {
          VkDescriptorBufferInfo b[5] = {
            llb_vk_tinfo(&L->ffn_gate_exps, &rt->d_dummy), llb_vk_tinfo(&L->ffn_up_exps, &rt->d_dummy),
            llb_vk_binfo(&rt->d_x), llb_vk_binfo(&rt->d_moe_ids), llb_vk_binfo(&rt->d_moe_h)
          };
          LlbVkPC pc; memset(&pc, 0, sizeof pc);
          pc.u0 = (uint32_t)M; pc.u1 = KU; pc.u2 = EF; pc.u3 = D;
          pc.u4 = (uint32_t)(L->ffn_gate_exps.exp_stride);
          pc.u5 = (uint32_t)(L->ffn_up_exps.exp_stride);
          pc.u6 = L->ffn_gate_exps.ty; pc.u7 = L->ffn_up_exps.ty; pc.u8 = (uint32_t)sp->ffn_act;
          int r5m = (use_sg && rt->r5.pipes[LLB_VKR5_MOE_GU_ACT_SG] &&
                     llb_vk_r5_is_quant_ty(L->ffn_gate_exps.ty) &&
                     llb_vk_r5_is_quant_ty(L->ffn_up_exps.ty)) ? 1 : 0;
          uint32_t gx = r5m ? ((EF + 3u) >> 2u) : ((EF + rpw - 1u) / rpw);
          if (llb_vk_r5_dispatch(rt, r5m, r5m ? LLB_VKR5_MOE_GU_ACT_SG : LLB_VKP_MOE_GU_ACT,
                                 LD ? LD->ds_moe_gu : VK_NULL_HANDLE, b, 5u, &pc,
                                 gx, (uint32_t)M * KU, 1u, 1, err, cap) != 0) return -1;
        }
        {
          VkDescriptorBufferInfo b[5] = {
            llb_vk_tinfo(&L->ffn_down_exps, &rt->d_dummy), llb_vk_binfo(&rt->d_moe_h),
            llb_vk_binfo(&rt->d_moe_ids), llb_vk_binfo(&rt->d_moe_wts), llb_vk_binfo(&rt->d_sub_out)
          };
          LlbVkPC pc; memset(&pc, 0, sizeof pc);
          pc.u0 = (uint32_t)M; pc.u1 = KU; pc.u2 = D; pc.u3 = EF;
          pc.u4 = (uint32_t)(L->ffn_down_exps.exp_stride);
          pc.u5 = L->ffn_down_exps.ty;
          int r5d = (use_sg && rt->r5.pipes[LLB_VKR5_MOE_DOWN_ACCUM_SG] &&
                     llb_vk_r5_is_quant_ty(L->ffn_down_exps.ty)) ? 1 : 0;
          uint32_t gx = r5d ? ((D + 3u) >> 2u) : ((D + rpw - 1u) / rpw);
          if (llb_vk_r5_dispatch(rt, r5d, r5d ? LLB_VKR5_MOE_DOWN_ACCUM_SG : LLB_VKP_MOE_DOWN_ACCUM,
                                 LD ? LD->ds_moe_down : VK_NULL_HANDLE, b, 5u, &pc,
                                 gx, (uint32_t)M, 1u, 1, err, cap) != 0) return -1;
        }
        if (L->has_shexp) {
          uint32_t SF = (uint32_t)rt->shared_expert_ffn_dim;
          int pure_q4k_sh = (L->shexp_gate.ty == LLB_TY_Q4_K && L->shexp_up.ty == LLB_TY_Q4_K &&
                             rt->r5.pipes[LLB_VKR5_FFN_GU_ACT_Q4K_SG] != VK_NULL_HANDLE);
          int fuse_sh = (use_sg && !use_tiled &&
                         (pure_q4k_sh || rt->r5.pipes[LLB_VKR5_FFN_GU_ACT_SG] != VK_NULL_HANDLE) &&
                         llb_vk_r5_is_quant_ty(L->shexp_gate.ty) &&
                         llb_vk_r5_is_quant_ty(L->shexp_up.ty));
          if (fuse_sh) {
            VkDescriptorBufferInfo b[4] = {
              llb_vk_tinfo(&L->shexp_gate, &rt->d_dummy), llb_vk_tinfo(&L->shexp_up, &rt->d_dummy),
              llb_vk_binfo(&rt->d_x), llb_vk_binfo(&rt->d_shexp_h)
            };
            LlbVkPC pc; memset(&pc, 0, sizeof pc);
            pc.u0 = (uint32_t)M; pc.u1 = SF; pc.u2 = D;
            pc.u3 = L->shexp_gate.ty; pc.u4 = L->shexp_up.ty; pc.u5 = (uint32_t)sp->ffn_act;
            int sh_pipe = pure_q4k_sh ? LLB_VKR5_FFN_GU_ACT_Q4K_SG : LLB_VKR5_FFN_GU_ACT_SG;
            if (llb_vk_r5_dispatch(rt, 1, sh_pipe,
                                   LD ? LD->ds_shexp_gu_fused : VK_NULL_HANDLE, b, 4u, &pc,
                                   (SF + 3u) >> 2u, (uint32_t)M, 1u, 1, err, cap) != 0) return -1;
          } else {
            if (llb_vk_r5_linear(rt, &L->shexp_gate, &rt->d_x, &rt->d_shexp_g,
                                 LD ? LD->ds_shexp_gate : VK_NULL_HANDLE,
                                 (uint32_t)M, SF, D, 0u, coalesce ? 0 : 1, err, cap) != 0) return -1;
            if (llb_vk_r5_linear(rt, &L->shexp_up, &rt->d_x, &rt->d_shexp_u,
                                 LD ? LD->ds_shexp_up : VK_NULL_HANDLE,
                                 (uint32_t)M, SF, D, 0u, 1, err, cap) != 0) return -1;
            VkDescriptorBufferInfo b[3] = {
              llb_vk_binfo(&rt->d_shexp_g), llb_vk_binfo(&rt->d_shexp_u), llb_vk_binfo(&rt->d_shexp_h)
            };
            LlbVkPC pc; memset(&pc, 0, sizeof pc);
            pc.u0 = (uint32_t)M * SF; pc.u1 = (uint32_t)sp->ffn_act;
            if (llb_vk_r5_dispatch(rt, 0, LLB_VKP_FFN_ACT, rt->r5.ds_shexp_act, b, 3u, &pc,
                                   (pc.u0 + wg - 1u) / wg, 1u, 1u, 1, err, cap) != 0) return -1;
          }
          if (llb_vk_r5_linear(rt, &L->shexp_down, &rt->d_shexp_h, &rt->d_shexp_out,
                               LD ? LD->ds_shexp_down : VK_NULL_HANDLE,
                               (uint32_t)M, D, SF, 0u, 1, err, cap) != 0) return -1;
          {
            VkDescriptorBufferInfo b[5] = {
              llb_vk_binfo(&rt->d_shexp_out), llb_vk_tinfo(&L->shexp_gate_inp, &rt->d_dummy),
              llb_vk_binfo(&rt->d_sub_out), llb_vk_binfo(&rt->d_x), llb_vk_binfo(&rt->d_dummy)
            };
            LlbVkPC pc; memset(&pc, 0, sizeof pc);
            pc.u0 = (uint32_t)M; pc.u1 = D; pc.u2 = 3u;
            pc.u3 = (L->shexp_gate_inp.buf != VK_NULL_HANDLE) ? 1u : 0u;
            int r5r = (use_sg && rt->r5.pipes[LLB_VKR5_RES_NORM_SG]) ? 1 : 0;
            if (llb_vk_r5_dispatch(rt, r5r, r5r ? LLB_VKR5_RES_NORM_SG : LLB_VKP_RES_NORM,
                                   LD ? LD->ds_shexp_add : VK_NULL_HANDLE, b, 5u, &pc,
                                   (uint32_t)M, 1u, 1u, 1, err, cap) != 0) return -1;
          }
        }
      } else {
        int pure_q4k_gu = (L->ffn_gate.ty == LLB_TY_Q4_K && L->ffn_up.ty == LLB_TY_Q4_K &&
                           rt->r5.pipes[LLB_VKR5_FFN_GU_ACT_Q4K_SG] != VK_NULL_HANDLE);
        int fuse_gu = (use_sg && !use_tiled &&
                       (pure_q4k_gu || rt->r5.pipes[LLB_VKR5_FFN_GU_ACT_SG] != VK_NULL_HANDLE) &&
                       llb_vk_r5_is_quant_ty(L->ffn_gate.ty) &&
                       llb_vk_r5_is_quant_ty(L->ffn_up.ty));
        if (fuse_gu) {
          VkDescriptorBufferInfo b[4] = {
            llb_vk_tinfo(&L->ffn_gate, &rt->d_dummy), llb_vk_tinfo(&L->ffn_up, &rt->d_dummy),
            llb_vk_binfo(&rt->d_x), llb_vk_binfo(&rt->d_ffn_h)
          };
          LlbVkPC pc; memset(&pc, 0, sizeof pc);
          pc.u0 = (uint32_t)M; pc.u1 = FF; pc.u2 = D;
          pc.u3 = L->ffn_gate.ty; pc.u4 = L->ffn_up.ty; pc.u5 = (uint32_t)sp->ffn_act;
          int gu_pipe = pure_q4k_gu ? LLB_VKR5_FFN_GU_ACT_Q4K_SG : LLB_VKR5_FFN_GU_ACT_SG;
          if (llb_vk_r5_dispatch(rt, 1, gu_pipe,
                                 LD ? LD->ds_ffn_gu_fused : VK_NULL_HANDLE, b, 4u, &pc,
                                 (FF + 3u) >> 2u, (uint32_t)M, 1u, 1, err, cap) != 0) return -1;
        } else {
          // Fork-join barrier coalescing: ffn_gate || ffn_up -> ONE barrier before ffn_act!
          if (llb_vk_r5_linear(rt, &L->ffn_gate, &rt->d_x, &rt->d_ffn_g,
                               LD ? LD->ds_ffn_gate : VK_NULL_HANDLE,
                               (uint32_t)M, FF, D, 0u, coalesce ? 0 : 1, err, cap) != 0) return -1;
          if (llb_vk_r5_linear(rt, &L->ffn_up, &rt->d_x, &rt->d_ffn_u,
                               LD ? LD->ds_ffn_up : VK_NULL_HANDLE,
                               (uint32_t)M, FF, D, 0u, 1, err, cap) != 0) return -1;
          VkDescriptorBufferInfo b[3] = {
            llb_vk_binfo(&rt->d_ffn_g), llb_vk_binfo(&rt->d_ffn_u), llb_vk_binfo(&rt->d_ffn_h)
          };
          LlbVkPC pc; memset(&pc, 0, sizeof pc);
          pc.u0 = (uint32_t)M * FF; pc.u1 = (uint32_t)sp->ffn_act;
          if (llb_vk_r5_dispatch(rt, 0, LLB_VKP_FFN_ACT, rt->r5.ds_ffn_act, b, 3u, &pc,
                                 (pc.u0 + wg - 1u) / wg, 1u, 1u, 1, err, cap) != 0) return -1;
        }
        if (llb_vk_r5_linear(rt, &L->ffn_down, &rt->d_ffn_h, &rt->d_sub_out,
                             LD ? LD->ds_ffn_down : VK_NULL_HANDLE,
                             (uint32_t)M, D, FF, 0u, 1, err, cap) != 0) return -1;
      }
      llb_vk_stage_end(rt, s, err, cap);
    }

    // 3g. Residual Add (+ optional post_ffw_norm) + Next Layer Pre-Attn Norm (or output_norm on il == nL-1)
    {
      LlbVkStageSpan s = llb_vk_stage_begin(rt, LLB_VK_STG_NORM, err, cap);
      const LlbVkTensor* next_w = (il + 1 < hp->n_layer) ? &rt->layers[il + 1].attn_norm : &rt->output_norm;
      VkDescriptorBufferInfo b[5] = {
        llb_vk_binfo(&rt->d_sub_out), llb_vk_tinfo(&L->ffn_post_norm, &rt->d_dummy),
        llb_vk_binfo(&rt->d_res), llb_vk_tinfo(next_w, &rt->d_dummy), llb_vk_binfo(&rt->d_x)
      };
      LlbVkPC pc; memset(&pc, 0, sizeof pc);
      pc.u0 = (uint32_t)M; pc.u1 = D; pc.u2 = sp->sandwich_norm ? 1u : 0u;
      pc.f0 = hp->rms_eps; pc.f1 = hp->post_norm_eps;
      int r5r = (use_sg && rt->r5.pipes[LLB_VKR5_RES_NORM_SG]) ? 1 : 0;
      if (llb_vk_r5_dispatch(rt, r5r, r5r ? LLB_VKR5_RES_NORM_SG : LLB_VKP_RES_NORM,
                             LD ? LD->ds_res_post_ffn : VK_NULL_HANDLE, b, 5u, &pc,
                             (uint32_t)M, 1u, 1u, 1, err, cap) != 0) return -1;
      llb_vk_stage_end(rt, s, err, cap);
    }
  }

  // 4. LM Head on last token (M - 1) + logit_scale + softcap + deterministic argmax
  {
    LlbVkStageSpan s = llb_vk_stage_begin(rt, LLB_VK_STG_LM_HEAD, err, cap);
    if (llb_vk_r5_linear(rt, &rt->output, &rt->d_x, &rt->d_logits, rt->r5.ds_lm_head,
                         1u, V, D, (uint32_t)(M - 1), 1, err, cap) != 0) return -1;
    VkDescriptorBufferInfo b[3] = {
      llb_vk_binfo(&rt->d_logits), llb_vk_binfo(&rt->d_next_tok), llb_vk_binfo(&rt->d_next_val)
    };
    LlbVkPC pc; memset(&pc, 0, sizeof pc);
    pc.u0 = V;
    pc.f0 = sp->has_logit_scale ? hp->logit_scale : 1.0f;
    pc.f1 = sp->has_softcap ? hp->final_logit_softcapping : 0.0f;
    int r5a = (use_sg && rt->r5.pipes[LLB_VKR5_ARGMAX_SG]) ? 1 : 0;
    if (llb_vk_r5_dispatch(rt, r5a, r5a ? LLB_VKR5_ARGMAX_SG : LLB_VKP_ARGMAX,
                           rt->r5.ds_argmax, b, 3u, &pc, 1u, 1u, 1u, 1, err, cap) != 0) return -1;
    llb_vk_stage_end(rt, s, err, cap);
  }

  if (llb_vk_flush(rt, err, cap) != 0) return -1;
  rt->pos += M;
  if (out_tok) {
    if (llb_vk_download_raw(rt, out_tok, rt->d_next_tok.buf, 0, sizeof(int32_t), err, cap) != 0) return -1;
  }
  if (out_logits) {
    if (llb_vk_download_raw(rt, out_logits, rt->d_logits.buf, 0, (uint64_t)V * sizeof(float), err, cap) != 0) return -1;
  }
  return 1;
}

#endif // LLB_VK_RUNTIME_DEFINED && !LLB_COMMON_VK_R5_FUNCS_H
