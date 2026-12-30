// host/llb_common_vk.h — Shared Zero-Link C11/C23 Vulkan Compute Runtime (`dlopen("libvulkan.so.1")`)
// Supports BOTH `vulkan` (discrete hardware GPU, fail-closed) AND `mobile_vk` (Vulkan 1.1 / SPIR-V 1.3 Lavapipe/GPU),
// full Dense + MoE architectures across all 8 weight formats (F32/F16/BF16/Q4_0/Q8_0/Q4_K/Q5_K/Q6_K),
// 256 MiB slab weight uploader, batched VkCommandBuffer execution, Vulkan GPU timestamp profiling (--profile-out),
// --raw-tokens, --logits-out, --decode-logits-out, --bench-pp, --bench-tg, and --vk-device cpu|gpu|<name>.
#ifndef LLB_COMMON_VK_H
#define LLB_COMMON_VK_H

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include <ctype.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "llb_common_gguf.h"

#define LLB_VK_M_MAX        512
#define LLB_VK_MAX_SLABS    256
#define LLB_VK_STAGE_BYTES  (64ull << 20)
#define LLB_VK_SLAB_BYTES   (256ull << 20)
#define LLB_VK_DESC_MAXSETS 4096u
#define LLB_VK_TS_MAXQ        4096u
#define LLB_VK_SPV_MAGIC      0x07230203u
#define LLB_VK_R5_MAX_SHADERS 24

typedef struct {
  const char*    name;
  const uint8_t* data;
  size_t         size;
  uint32_t       n_bufs;
} LlbVkR5ShaderBlob;

#include "llb_common_vk_r8.h"

enum {
  LLB_VKP_EMBED = 0,
  LLB_VKP_RMSNORM,
  LLB_VKP_LINEAR_F32,
  LLB_VKP_LINEAR_Q4_K,
  LLB_VKP_LINEAR_Q6_K,
  LLB_VKP_LINEAR_Q8_0,
  LLB_VKP_QK_NORM_ROPE_KV,
  LLB_VKP_ATTN_CAUSAL,
  LLB_VKP_FFN_ACT,
  LLB_VKP_MOE_ROUTER_TOPK,
  LLB_VKP_MOE_GU_ACT,
  LLB_VKP_MOE_DOWN_ACCUM,
  LLB_VKP_RES_NORM,
  LLB_VKP_ARGMAX,
  LLB_VKP_COUNT
};

static const uint32_t LLB_VK_PIPE_NBUFS[LLB_VKP_COUNT] = {
  3u, // embed
  3u, // rmsnorm
  3u, // linear_f32 (F32/F16/BF16/Q4_0/Q5_K)
  3u, // linear_q4_k
  3u, // linear_q6_k
  3u, // linear_q8_0
  7u, // qk_norm_rope_kv
  5u, // attn_causal
  3u, // ffn_act
  3u, // moe_router_topk
  5u, // moe_gu_act
  5u, // moe_down_accum
  5u, // res_norm
  3u, // argmax
};

// Uniform 64-byte push-constant block (fits Vulkan 1.0+ guaranteed 128B minimum)
typedef struct {
  uint32_t u0, u1, u2, u3, u4, u5, u6, u7, u8, u9, u10, u11;
  float    f0, f1, f2, f3;
} LlbVkPC;

typedef struct {
  VkBuffer        buf;
  VkDeviceMemory  mem;
  uint64_t        bytes;
  uint64_t        used;
  VkDeviceAddress bda;
} LlbVkSlab;

typedef struct {
  VkBuffer        buf;
  VkDeviceMemory  mem;
  uint64_t        bytes;
  VkDeviceAddress bda;
} LlbVkBuf;

typedef struct {
  VkBuffer        buf;
  uint64_t        offset;
  uint64_t        range;
  uint32_t        ty;
  uint64_t        bytes;
  uint64_t        exp_stride;
  VkDeviceAddress bda;
} LlbVkTensor;

typedef struct {
  LlbVkTensor attn_norm;
  LlbVkTensor attn_post_norm;
  LlbVkTensor wq, wk, wv, wo;
  LlbVkTensor bq, bk, bv;
  LlbVkTensor wgate;
  LlbVkTensor attn_q_norm, attn_k_norm;
  LlbVkTensor ffn_norm, ffn_post_norm;
  // Dense FFN
  LlbVkTensor ffn_gate, ffn_up, ffn_down;
  // MoE FFN
  int         is_moe;
  LlbVkTensor ffn_gate_inp;
  LlbVkTensor ffn_gate_exps, ffn_up_exps, ffn_down_exps;
  int         has_shexp;
  LlbVkTensor shexp_gate, shexp_up, shexp_down;
  LlbVkTensor shexp_gate_inp;
  // Packed FP16 KV Cache
  LlbVkBuf    kv_k;
  LlbVkBuf    kv_v;
  int         kv_cap;
  int         is_swa;
  int         use_rope;
} LlbVkLayer;

typedef struct {
  const char*    name;
  const char*    gguf_arch;
  const char*    backend_name; // "vulkan" | "mobile_vk"
  int            is_mobile;    // 0 = discrete GPU default, 1 = mobile/cpu default
  const char*    chat_prefix;
  const char*    chat_suffix;
  int            embed_norm;
  int            embed_scale_sqrtd;
  int            sandwich_norm;
  float          post_norm_eps;
  int            qkv_bias;
  int            qk_norm;
  int            rope_style;
  int            rope_swa_only;
  int            attn_out_gate;
  int            ffn_act;
  int            tied_embeddings;
  int            has_logit_scale;
  int            has_softcap;
  // MoE fields (exact match to Step 0 #73)
  int            n_experts;
  int            n_experts_used;
  int            expert_ffn_dim;
  int            moe_norm_topk_prob;
  int            moe_gating_func;
  int            shared_expert_ffn_dim;
  int            shared_expert_gate;
  float          expert_weights_scale;
  // Compiled SPIR-V binaries (from emit_vulkan.compile_glsl_to_spirv)
  const uint8_t*    spv_data[LLB_VKP_COUNT];
  size_t            spv_size[LLB_VKP_COUNT];
  // Optional Release 5 Vulkan leap SPIR-V binaries (zero-initialized for baseline G0)
  int               n_r5_shaders;
  LlbVkR5ShaderBlob r5_shaders[LLB_VK_R5_MAX_SHADERS];
  // Optional Release 8 Vulkan EUQ + GDN + 256D SPIR-V binaries (zero-initialized for R3-R7)
  int               n_r8_shaders;
  LlbVkR8ShaderBlob r8_shaders[LLB_VK_R8_MAX_SHADERS];
} LlbVkArchSpec;

typedef struct {
  double embed;
  double qkv;
  double qk_rope;
  double attn;
  double wo;
  double ffn_or_moe;
  double norm_res;
  double lm_head;
} LlbVkStages;

enum {
  LLB_VK_STG_EMBED = 0,
  LLB_VK_STG_QKV,
  LLB_VK_STG_QK_ROPE,
  LLB_VK_STG_ATTN,
  LLB_VK_STG_WO,
  LLB_VK_STG_FFN,
  LLB_VK_STG_NORM,
  LLB_VK_STG_LM_HEAD
};

typedef struct {
  int      stage;
  uint32_t q0;
  uint32_t q1;
} LlbVkTsRec;

// Dynamically loaded Vulkan 1.1+ dispatch table (zero -lvulkan link dependency!)
typedef struct {
  void*                                    dl;
  PFN_vkGetInstanceProcAddr                GetInstanceProcAddr;
  PFN_vkEnumerateInstanceVersion           EnumerateInstanceVersion;
  PFN_vkCreateInstance                     CreateInstance;
  PFN_vkDestroyInstance                    DestroyInstance;
  PFN_vkEnumeratePhysicalDevices           EnumeratePhysicalDevices;
  PFN_vkGetPhysicalDeviceProperties        GetPhysicalDeviceProperties;
  PFN_vkGetPhysicalDeviceProperties2       GetPhysicalDeviceProperties2;
  PFN_vkGetPhysicalDeviceFeatures2         GetPhysicalDeviceFeatures2;
  PFN_vkEnumerateDeviceExtensionProperties EnumerateDeviceExtensionProperties;
  PFN_vkGetPhysicalDeviceMemoryProperties  GetPhysicalDeviceMemoryProperties;
  PFN_vkGetPhysicalDeviceQueueFamilyProperties GetPhysicalDeviceQueueFamilyProperties;
  PFN_vkCreateDevice                       CreateDevice;
  PFN_vkGetDeviceProcAddr                  GetDeviceProcAddr;
  PFN_vkDestroyDevice                      DestroyDevice;
  PFN_vkGetDeviceQueue                     GetDeviceQueue;
  PFN_vkCreateCommandPool                  CreateCommandPool;
  PFN_vkDestroyCommandPool                 DestroyCommandPool;
  PFN_vkAllocateCommandBuffers             AllocateCommandBuffers;
  PFN_vkResetCommandBuffer                 ResetCommandBuffer;
  PFN_vkBeginCommandBuffer                 BeginCommandBuffer;
  PFN_vkEndCommandBuffer                   EndCommandBuffer;
  PFN_vkCreateFence                        CreateFence;
  PFN_vkDestroyFence                       DestroyFence;
  PFN_vkResetFences                        ResetFences;
  PFN_vkWaitForFences                      WaitForFences;
  PFN_vkQueueSubmit                        QueueSubmit;
  PFN_vkDeviceWaitIdle                     DeviceWaitIdle;
  PFN_vkCreateBuffer                       CreateBuffer;
  PFN_vkDestroyBuffer                      DestroyBuffer;
  PFN_vkGetBufferMemoryRequirements        GetBufferMemoryRequirements;
  PFN_vkAllocateMemory                     AllocateMemory;
  PFN_vkFreeMemory                         FreeMemory;
  PFN_vkBindBufferMemory                   BindBufferMemory;
  PFN_vkMapMemory                          MapMemory;
  PFN_vkUnmapMemory                        UnmapMemory;
  PFN_vkCreateShaderModule                 CreateShaderModule;
  PFN_vkDestroyShaderModule                DestroyShaderModule;
  PFN_vkCreateDescriptorSetLayout          CreateDescriptorSetLayout;
  PFN_vkDestroyDescriptorSetLayout         DestroyDescriptorSetLayout;
  PFN_vkCreatePipelineLayout               CreatePipelineLayout;
  PFN_vkDestroyPipelineLayout              DestroyPipelineLayout;
  PFN_vkCreateComputePipelines             CreateComputePipelines;
  PFN_vkDestroyPipeline                    DestroyPipeline;
  PFN_vkCreateDescriptorPool               CreateDescriptorPool;
  PFN_vkDestroyDescriptorPool              DestroyDescriptorPool;
  PFN_vkResetDescriptorPool                ResetDescriptorPool;
  PFN_vkAllocateDescriptorSets             AllocateDescriptorSets;
  PFN_vkUpdateDescriptorSets               UpdateDescriptorSets;
  PFN_vkCmdBindPipeline                    CmdBindPipeline;
  PFN_vkCmdBindDescriptorSets              CmdBindDescriptorSets;
  PFN_vkCmdPushConstants                   CmdPushConstants;
  PFN_vkCmdDispatch                        CmdDispatch;
  PFN_vkCmdPipelineBarrier                 CmdPipelineBarrier;
  PFN_vkCmdCopyBuffer                      CmdCopyBuffer;
  PFN_vkCmdFillBuffer                      CmdFillBuffer;
  PFN_vkCreateQueryPool                    CreateQueryPool;
  PFN_vkDestroyQueryPool                   DestroyQueryPool;
  PFN_vkCmdResetQueryPool                  CmdResetQueryPool;
  PFN_vkCmdWriteTimestamp                  CmdWriteTimestamp;
  PFN_vkGetQueryPoolResults                GetQueryPoolResults;
  PFN_vkGetBufferDeviceAddress             GetBufferDeviceAddress;
} LlbVkApi;

#include "llb_common_vk_r5.h"

typedef struct {
  LlbVkApi                         vk;
  VkInstance                       inst;
  VkPhysicalDevice                 phys;
  VkDevice                         dev;
  uint32_t                         qfam;
  VkQueue                          queue;
  VkCommandPool                    cmd_pool;
  VkCommandBuffer                  cmd;
  VkFence                          fence;
  VkDescriptorPool                 desc_pool;
  VkDescriptorSetLayout            dsls[LLB_VKP_COUNT];
  VkPipelineLayout                 layouts[LLB_VKP_COUNT];
  VkPipeline                       pipes[LLB_VKP_COUNT];
  VkPhysicalDeviceProperties       props;
  VkPhysicalDeviceMemoryProperties mem_props;
  uint64_t                         buf_align;
  uint32_t                         ts_valid_bits;
  float                            ts_period_ns;
  VkQueryPool                      ts_pool;
  int                              use_ts_queries;
  uint32_t                         ts_next_q;
  LlbVkTsRec                       ts_recs[LLB_VK_TS_MAXQ / 2u];
  uint32_t                         ts_n_recs;

  // Staging buffer (64 MiB host-visible coherent)
  VkBuffer                         stage_buf;
  VkDeviceMemory                   stage_mem;
  void*                            stage_ptr;
  uint64_t                         stage_cap;

  // Weight slabs
  LlbVkSlab                        slabs[LLB_VK_MAX_SLABS];
  int                              n_slabs;
  uint64_t                         vram_weights_bytes;
  uint64_t                         vram_kv_bytes;

  // Batch command state
  int                              cmd_open;
  uint32_t                         sets_used;
  uint64_t                         cmd_epoch;

  // Model & spec
  LlbVkArchSpec                    spec;
  LlbScheduleSpec                  sched;
  LlbGraphPlanSpec                 gplan;
  LlbVkR5State                     r5;
  LlbVkR8State                     r8;
  int                              has_bda;
  int                              has_dp4a;
  int                              has_int8;
  int                              has_int16;
  int                              has_coopmat_f16;
  int                              has_subgroup_arith;
  int                              has_subgroup_shuffle;
  uint32_t                         subgroup_size;
  LlbCgMeta                        meta;
  LlbVkTensor                      tok_embd;
  LlbVkTensor                      output_norm;
  LlbVkTensor                      output;
  LlbVkLayer                       layers[LLB_CG_MAX_LAYERS];

  // Resolved MoE params
  int                              n_experts;
  int                              n_experts_used;
  int                              expert_ffn_dim;
  int                              shared_expert_ffn_dim;
  int                              moe_gating_func;
  float                            expert_weights_scale;

  // Device scratch buffers
  LlbVkBuf                         d_tok;
  LlbVkBuf                         d_emb_tmp, d_res, d_x;
  LlbVkBuf                         d_q, d_k, d_v, d_gate;
  LlbVkBuf                         d_attn_out, d_sub_out;
  LlbVkBuf                         d_ffn_g, d_ffn_u, d_ffn_h;
  LlbVkBuf                         d_router, d_moe_ids, d_moe_wts, d_moe_h;
  LlbVkBuf                         d_shexp_g, d_shexp_u, d_shexp_h, d_shexp_out;
  LlbVkBuf                         d_logits, d_next_tok, d_next_val, d_dummy;

  int                              ctx_cap;
  int                              pos;
  int                              profile_enabled;
  LlbVkStages                      prof_prefill;
  LlbVkStages                      prof_decode;
  LlbVkStages*                     active_stages;
  char                             device_name[256];
} LlbVkRuntime;

// ---- Helpers ----------------------------------------------------------------
static inline double llb_vk_now_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static inline int llb_vk_next_pow2(int v) {
  int p = 1;
  while (p < v && p < (1 << 24)) p <<= 1;
  return p;
}

static inline uint64_t llb_vk_align_up(uint64_t v, uint64_t a) {
  if (a <= 1ull) return v;
  return ((v + a - 1ull) / a) * a;
}

static inline int llb_vk_str_icontains(const char* hay, const char* needle) {
  if (!hay || !needle || !*needle) return 0;
  size_t nl = strlen(needle);
  for (const char* p = hay; *p; p++) {
    size_t k = 0;
    while (k < nl && p[k] && tolower((unsigned char)p[k]) == tolower((unsigned char)needle[k])) k++;
    if (k == nl) return 1;
  }
  return 0;
}

static inline int llb_vk_is_weight_ty(uint32_t ty) {
  return ty == LLB_TY_F32 || ty == LLB_TY_F16 || ty == LLB_TY_BF16 ||
         ty == LLB_TY_Q4_0 || ty == LLB_TY_Q8_0 || ty == LLB_TY_Q4_K ||
         ty == LLB_TY_Q5_K || ty == LLB_TY_Q6_K;
}

static inline int llb_vk_check_k_align(uint32_t ty, uint64_t k) {
  if (ty == LLB_TY_Q4_K || ty == LLB_TY_Q5_K || ty == LLB_TY_Q6_K) return (k % 256ull) == 0;
  if (ty == LLB_TY_Q4_0 || ty == LLB_TY_Q8_0) return (k % 32ull) == 0;
  return ty == LLB_TY_F32 || ty == LLB_TY_F16 || ty == LLB_TY_BF16;
}

static inline void llb_vk_add_stage(LlbVkStages* st, int idx, double ms) {
  if (!st) return;
  switch (idx) {
    case LLB_VK_STG_EMBED:   st->embed      += ms; break;
    case LLB_VK_STG_QKV:     st->qkv        += ms; break;
    case LLB_VK_STG_QK_ROPE: st->qk_rope    += ms; break;
    case LLB_VK_STG_ATTN:    st->attn       += ms; break;
    case LLB_VK_STG_WO:      st->wo         += ms; break;
    case LLB_VK_STG_FFN:     st->ffn_or_moe += ms; break;
    case LLB_VK_STG_NORM:    st->norm_res   += ms; break;
    case LLB_VK_STG_LM_HEAD: st->lm_head    += ms; break;
    default: break;
  }
}

// ---- Dynamic `libvulkan.so.1` Loader ----------------------------------------
static inline int llb_vk_load_global(LlbVkApi* a, char* err, size_t cap) {
  a->dl = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
  if (!a->dl) a->dl = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
  if (!a->dl) {
    snprintf(err, cap, "dlopen(libvulkan.so.1) failed: %s", dlerror());
    return -1;
  }
  void* sym = dlsym(a->dl, "vkGetInstanceProcAddr");
  if (!sym) {
    snprintf(err, cap, "dlsym(vkGetInstanceProcAddr) failed");
    return -1;
  }
  memcpy(&a->GetInstanceProcAddr, &sym, sizeof a->GetInstanceProcAddr);

  #define VK_LOAD_G(field, name) do { \
    PFN_vkVoidFunction _p = a->GetInstanceProcAddr(NULL, name); \
    memcpy(&a->field, &_p, sizeof a->field); \
  } while (0)
  VK_LOAD_G(EnumerateInstanceVersion, "vkEnumerateInstanceVersion");
  VK_LOAD_G(CreateInstance,           "vkCreateInstance");
  #undef VK_LOAD_G
  if (!a->CreateInstance) { snprintf(err, cap, "vkCreateInstance missing"); return -1; }
  return 0;
}

static inline int llb_vk_load_instance(LlbVkApi* a, VkInstance inst, char* err, size_t cap) {
  #define VK_LOAD_I(field, name) do { \
    PFN_vkVoidFunction _p = a->GetInstanceProcAddr(inst, name); \
    if (!_p) { snprintf(err, cap, "missing Vulkan instance proc: %s", name); return -1; } \
    memcpy(&a->field, &_p, sizeof a->field); \
  } while (0)
  VK_LOAD_I(DestroyInstance,                       "vkDestroyInstance");
  VK_LOAD_I(EnumeratePhysicalDevices,              "vkEnumeratePhysicalDevices");
  VK_LOAD_I(GetPhysicalDeviceProperties,           "vkGetPhysicalDeviceProperties");
  VK_LOAD_I(GetPhysicalDeviceMemoryProperties,     "vkGetPhysicalDeviceMemoryProperties");
  VK_LOAD_I(GetPhysicalDeviceQueueFamilyProperties,"vkGetPhysicalDeviceQueueFamilyProperties");
  VK_LOAD_I(CreateDevice,                          "vkCreateDevice");
  VK_LOAD_I(GetDeviceProcAddr,                     "vkGetDeviceProcAddr");
  #undef VK_LOAD_I
  {
    PFN_vkVoidFunction _p2 = a->GetInstanceProcAddr(inst, "vkGetPhysicalDeviceProperties2");
    if (!_p2) _p2 = a->GetInstanceProcAddr(inst, "vkGetPhysicalDeviceProperties2KHR");
    memcpy(&a->GetPhysicalDeviceProperties2, &_p2, sizeof a->GetPhysicalDeviceProperties2);
    PFN_vkVoidFunction _pf2 = a->GetInstanceProcAddr(inst, "vkGetPhysicalDeviceFeatures2");
    if (!_pf2) _pf2 = a->GetInstanceProcAddr(inst, "vkGetPhysicalDeviceFeatures2KHR");
    memcpy(&a->GetPhysicalDeviceFeatures2, &_pf2, sizeof a->GetPhysicalDeviceFeatures2);
    PFN_vkVoidFunction _pe = a->GetInstanceProcAddr(inst, "vkEnumerateDeviceExtensionProperties");
    memcpy(&a->EnumerateDeviceExtensionProperties, &_pe, sizeof a->EnumerateDeviceExtensionProperties);
  }
  return 0;
}

static inline int llb_vk_load_device(LlbVkApi* a, VkDevice dev, char* err, size_t cap) {
  #define VK_LOAD_D(field, name) do { \
    PFN_vkVoidFunction _p = a->GetDeviceProcAddr(dev, name); \
    if (!_p) { snprintf(err, cap, "missing Vulkan device proc: %s", name); return -1; } \
    memcpy(&a->field, &_p, sizeof a->field); \
  } while (0)
  VK_LOAD_D(DestroyDevice,               "vkDestroyDevice");
  VK_LOAD_D(GetDeviceQueue,              "vkGetDeviceQueue");
  VK_LOAD_D(CreateCommandPool,           "vkCreateCommandPool");
  VK_LOAD_D(DestroyCommandPool,          "vkDestroyCommandPool");
  VK_LOAD_D(AllocateCommandBuffers,      "vkAllocateCommandBuffers");
  VK_LOAD_D(ResetCommandBuffer,          "vkResetCommandBuffer");
  VK_LOAD_D(BeginCommandBuffer,          "vkBeginCommandBuffer");
  VK_LOAD_D(EndCommandBuffer,            "vkEndCommandBuffer");
  VK_LOAD_D(CreateFence,                 "vkCreateFence");
  VK_LOAD_D(DestroyFence,                "vkDestroyFence");
  VK_LOAD_D(ResetFences,                 "vkResetFences");
  VK_LOAD_D(WaitForFences,               "vkWaitForFences");
  VK_LOAD_D(QueueSubmit,                 "vkQueueSubmit");
  VK_LOAD_D(DeviceWaitIdle,              "vkDeviceWaitIdle");
  VK_LOAD_D(CreateBuffer,                "vkCreateBuffer");
  VK_LOAD_D(DestroyBuffer,               "vkDestroyBuffer");
  VK_LOAD_D(GetBufferMemoryRequirements, "vkGetBufferMemoryRequirements");
  VK_LOAD_D(AllocateMemory,              "vkAllocateMemory");
  VK_LOAD_D(FreeMemory,                  "vkFreeMemory");
  VK_LOAD_D(BindBufferMemory,            "vkBindBufferMemory");
  VK_LOAD_D(MapMemory,                   "vkMapMemory");
  VK_LOAD_D(UnmapMemory,                 "vkUnmapMemory");
  VK_LOAD_D(CreateShaderModule,          "vkCreateShaderModule");
  VK_LOAD_D(DestroyShaderModule,         "vkDestroyShaderModule");
  VK_LOAD_D(CreateDescriptorSetLayout,   "vkCreateDescriptorSetLayout");
  VK_LOAD_D(DestroyDescriptorSetLayout,  "vkDestroyDescriptorSetLayout");
  VK_LOAD_D(CreatePipelineLayout,        "vkCreatePipelineLayout");
  VK_LOAD_D(DestroyPipelineLayout,       "vkDestroyPipelineLayout");
  VK_LOAD_D(CreateComputePipelines,      "vkCreateComputePipelines");
  VK_LOAD_D(DestroyPipeline,             "vkDestroyPipeline");
  VK_LOAD_D(CreateDescriptorPool,        "vkCreateDescriptorPool");
  VK_LOAD_D(DestroyDescriptorPool,       "vkDestroyDescriptorPool");
  VK_LOAD_D(ResetDescriptorPool,         "vkResetDescriptorPool");
  VK_LOAD_D(AllocateDescriptorSets,      "vkAllocateDescriptorSets");
  VK_LOAD_D(UpdateDescriptorSets,        "vkUpdateDescriptorSets");
  VK_LOAD_D(CmdBindPipeline,             "vkCmdBindPipeline");
  VK_LOAD_D(CmdBindDescriptorSets,       "vkCmdBindDescriptorSets");
  VK_LOAD_D(CmdPushConstants,            "vkCmdPushConstants");
  VK_LOAD_D(CmdDispatch,                 "vkCmdDispatch");
  VK_LOAD_D(CmdPipelineBarrier,          "vkCmdPipelineBarrier");
  VK_LOAD_D(CmdCopyBuffer,               "vkCmdCopyBuffer");
  VK_LOAD_D(CmdFillBuffer,               "vkCmdFillBuffer");
  VK_LOAD_D(CreateQueryPool,             "vkCreateQueryPool");
  VK_LOAD_D(DestroyQueryPool,            "vkDestroyQueryPool");
  VK_LOAD_D(CmdResetQueryPool,           "vkCmdResetQueryPool");
  VK_LOAD_D(CmdWriteTimestamp,           "vkCmdWriteTimestamp");
  VK_LOAD_D(GetQueryPoolResults,         "vkGetQueryPoolResults");
  #undef VK_LOAD_D
  {
    PFN_vkVoidFunction _pbda = a->GetDeviceProcAddr(dev, "vkGetBufferDeviceAddress");
    if (!_pbda) _pbda = a->GetDeviceProcAddr(dev, "vkGetBufferDeviceAddressKHR");
    memcpy(&a->GetBufferDeviceAddress, &_pbda, sizeof a->GetBufferDeviceAddress);
  }
  return 0;
}

// ---- Buffer & Memory Allocation Helpers -------------------------------------
static inline int llb_vk_find_mem(const LlbVkRuntime* rt, uint32_t type_bits, VkMemoryPropertyFlags req) {
  for (uint32_t i = 0; i < rt->mem_props.memoryTypeCount; i++) {
    if ((type_bits & (1u << i)) && ((rt->mem_props.memoryTypes[i].propertyFlags & req) == req))
      return (int)i;
  }
  return -1;
}

static inline int llb_vk_create_buf(LlbVkRuntime* rt, uint64_t bytes, VkBufferUsageFlags usage,
                                    VkMemoryPropertyFlags pref_flags, VkMemoryPropertyFlags fallback_flags,
                                    VkBuffer* out_buf, VkDeviceMemory* out_mem, char* err, size_t cap) {
  uint64_t sz = llb_vk_align_up(bytes ? bytes : 16ull, 16ull);
  int need_bda = (rt->has_bda && (usage & VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)) ? 1 : 0;
  if (need_bda) usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
  VkBufferCreateInfo bi;
  memset(&bi, 0, sizeof bi);
  bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bi.size = sz;
  bi.usage = usage;
  bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  if (rt->vk.CreateBuffer(rt->dev, &bi, NULL, out_buf) != VK_SUCCESS) {
    snprintf(err, cap, "vkCreateBuffer(%llu) failed", (unsigned long long)sz); return -1;
  }
  VkMemoryRequirements mr;
  rt->vk.GetBufferMemoryRequirements(rt->dev, *out_buf, &mr);
  int mty = llb_vk_find_mem(rt, mr.memoryTypeBits, pref_flags);
  if (mty < 0 && fallback_flags) mty = llb_vk_find_mem(rt, mr.memoryTypeBits, fallback_flags);
  if (mty < 0) {
    rt->vk.DestroyBuffer(rt->dev, *out_buf, NULL); *out_buf = VK_NULL_HANDLE;
    snprintf(err, cap, "no matching Vulkan memory type (bits=0x%x flags=0x%x)", mr.memoryTypeBits, pref_flags);
    return -1;
  }
  VkMemoryAllocateFlagsInfo afi;
  memset(&afi, 0, sizeof afi);
  afi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
  afi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
  VkMemoryAllocateInfo ai;
  memset(&ai, 0, sizeof ai);
  ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  ai.pNext = need_bda ? (void*)&afi : NULL;
  ai.allocationSize = mr.size;
  ai.memoryTypeIndex = (uint32_t)mty;
  if (rt->vk.AllocateMemory(rt->dev, &ai, NULL, out_mem) != VK_SUCCESS) {
    rt->vk.DestroyBuffer(rt->dev, *out_buf, NULL); *out_buf = VK_NULL_HANDLE;
    snprintf(err, cap, "vkAllocateMemory(%llu) failed", (unsigned long long)mr.size); return -1;
  }
  if (rt->vk.BindBufferMemory(rt->dev, *out_buf, *out_mem, 0) != VK_SUCCESS) {
    rt->vk.FreeMemory(rt->dev, *out_mem, NULL);
    rt->vk.DestroyBuffer(rt->dev, *out_buf, NULL);
    *out_buf = VK_NULL_HANDLE; *out_mem = VK_NULL_HANDLE;
    snprintf(err, cap, "vkBindBufferMemory failed"); return -1;
  }
  return 0;
}

static inline int llb_vk_alloc_dev_buf(LlbVkRuntime* rt, uint64_t bytes, LlbVkBuf* out, char* err, size_t cap) {
  memset(out, 0, sizeof *out);
  uint64_t sz = llb_vk_align_up(bytes ? bytes : 16ull, 16ull);
  VkBufferUsageFlags u = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                         VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
  if (llb_vk_create_buf(rt, sz, u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                        &out->buf, &out->mem, err, cap) != 0) return -1;
  out->bytes = sz;
  if (rt->has_bda && rt->vk.GetBufferDeviceAddress) {
    VkBufferDeviceAddressInfo bdi;
    memset(&bdi, 0, sizeof bdi);
    bdi.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    bdi.buffer = out->buf;
    out->bda = rt->vk.GetBufferDeviceAddress(rt->dev, &bdi);
  }
  return 0;
}

static inline void llb_vk_free_buf(LlbVkRuntime* rt, LlbVkBuf* b) {
  if (!b || !rt || !rt->dev) return;
  if (b->buf) rt->vk.DestroyBuffer(rt->dev, b->buf, NULL);
  if (b->mem) rt->vk.FreeMemory(rt->dev, b->mem, NULL);
  memset(b, 0, sizeof *b);
}

// ---- Command Recording, Barriers, Submit, Staging Copy ----------------------
static inline int llb_vk_cmd_begin(LlbVkRuntime* rt, char* err, size_t cap) {
  if (rt->cmd_open) return 0;
  if (rt->vk.ResetCommandBuffer(rt->cmd, 0) != VK_SUCCESS) {
    snprintf(err, cap, "vkResetCommandBuffer failed"); return -1;
  }
  VkCommandBufferBeginInfo bi;
  memset(&bi, 0, sizeof bi);
  bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  if (rt->vk.BeginCommandBuffer(rt->cmd, &bi) != VK_SUCCESS) {
    snprintf(err, cap, "vkBeginCommandBuffer failed"); return -1;
  }
  if (rt->use_ts_queries && rt->ts_pool) {
    rt->vk.CmdResetQueryPool(rt->cmd, rt->ts_pool, 0u, LLB_VK_TS_MAXQ);
    rt->ts_next_q = 0u;
    rt->ts_n_recs = 0u;
  }
  rt->cmd_open = 1;
  return 0;
}

static inline void llb_vk_barrier(LlbVkRuntime* rt) {
  VkMemoryBarrier mb;
  memset(&mb, 0, sizeof mb);
  mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                     VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  rt->vk.CmdPipelineBarrier(rt->cmd,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
      0, 1u, &mb, 0u, NULL, 0u, NULL);
}

static inline int llb_vk_flush(LlbVkRuntime* rt, char* err, size_t cap) {
  if (!rt->cmd_open) return 0;
  if (rt->vk.EndCommandBuffer(rt->cmd) != VK_SUCCESS) {
    rt->cmd_open = 0; snprintf(err, cap, "vkEndCommandBuffer failed"); return -1;
  }
  rt->cmd_open = 0;
  rt->vk.ResetFences(rt->dev, 1u, &rt->fence);
  VkSubmitInfo si;
  memset(&si, 0, sizeof si);
  si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  si.commandBufferCount = 1u;
  si.pCommandBuffers = &rt->cmd;
  if (rt->vk.QueueSubmit(rt->queue, 1u, &si, rt->fence) != VK_SUCCESS) {
    snprintf(err, cap, "vkQueueSubmit failed"); return -1;
  }
  if (rt->vk.WaitForFences(rt->dev, 1u, &rt->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) {
    snprintf(err, cap, "vkWaitForFences failed"); return -1;
  }
  if (rt->sets_used > 0u) {
    rt->vk.ResetDescriptorPool(rt->dev, rt->desc_pool, 0);
    rt->sets_used = 0u;
  }
  rt->cmd_epoch++;
  if (rt->use_ts_queries && rt->ts_pool) {
    if (rt->ts_n_recs > 0u && rt->ts_next_q > 0u && rt->ts_next_q <= LLB_VK_TS_MAXQ && rt->active_stages) {
      uint64_t vals[LLB_VK_TS_MAXQ];
      VkResult qr = rt->vk.GetQueryPoolResults(
          rt->dev, rt->ts_pool, 0u, rt->ts_next_q, sizeof vals, vals, sizeof(uint64_t),
          VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
      if (qr == VK_SUCCESS) {
        uint64_t mask = (rt->ts_valid_bits >= 64u) ? UINT64_MAX : ((1ull << rt->ts_valid_bits) - 1ull);
        for (uint32_t i = 0; i < rt->ts_n_recs; i++) {
          uint32_t q0 = rt->ts_recs[i].q0, q1 = rt->ts_recs[i].q1;
          if (q0 < q1 && q1 < rt->ts_next_q) {
            uint64_t dt = (vals[q1] - vals[q0]) & mask;
            double ms = (double)dt * (double)rt->ts_period_ns * 1e-6;
            llb_vk_add_stage(rt->active_stages, rt->ts_recs[i].stage, ms);
          }
        }
      }
    }
    rt->ts_n_recs = 0u;
    rt->ts_next_q = 0u;
  }
  return 0;
}

static inline int llb_vk_upload_raw(LlbVkRuntime* rt, VkBuffer dst, uint64_t dst_off,
                                    const void* src, uint64_t bytes, char* err, size_t cap) {
  if (llb_vk_flush(rt, err, cap) != 0) return -1;
  const uint8_t* p = (const uint8_t*)src;
  uint64_t done = 0;
  while (done < bytes) {
    uint64_t ch = bytes - done;
    if (ch > rt->stage_cap) ch = rt->stage_cap;
    memcpy(rt->stage_ptr, p + done, (size_t)ch);
    if (llb_vk_cmd_begin(rt, err, cap) != 0) return -1;
    VkBufferCopy cp = { 0, dst_off + done, ch };
    rt->vk.CmdCopyBuffer(rt->cmd, rt->stage_buf, dst, 1u, &cp);
    if (llb_vk_flush(rt, err, cap) != 0) return -1;
    done += ch;
  }
  return 0;
}

static inline int llb_vk_download_raw(LlbVkRuntime* rt, void* dst, VkBuffer src, uint64_t src_off,
                                      uint64_t bytes, char* err, size_t cap) {
  if (llb_vk_flush(rt, err, cap) != 0) return -1;
  uint8_t* p = (uint8_t*)dst;
  uint64_t done = 0;
  while (done < bytes) {
    uint64_t ch = bytes - done;
    if (ch > rt->stage_cap) ch = rt->stage_cap;
    if (llb_vk_cmd_begin(rt, err, cap) != 0) return -1;
    VkBufferCopy cp = { src_off + done, 0, ch };
    rt->vk.CmdCopyBuffer(rt->cmd, src, rt->stage_buf, 1u, &cp);
    if (llb_vk_flush(rt, err, cap) != 0) return -1;
    memcpy(p + done, rt->stage_ptr, (size_t)ch);
    done += ch;
  }
  return 0;
}

// ---- Stage Timestamp Markers (0 overhead when profile_out == NULL!) ---------
typedef struct {
  int      stage;
  uint32_t q0;
  uint64_t epoch;
  double   host_t0;
  int      used_ts;
} LlbVkStageSpan;

static inline LlbVkStageSpan llb_vk_stage_begin(LlbVkRuntime* rt, int stage, char* err, size_t cap) {
  LlbVkStageSpan sp = { stage, 0u, 0ull, 0.0, 0 };
  if (!rt->profile_enabled || !rt->active_stages) return sp;
  if (rt->use_ts_queries && rt->ts_pool) {
    if (rt->sets_used + 16u >= LLB_VK_DESC_MAXSETS ||
        rt->ts_next_q + 2u > LLB_VK_TS_MAXQ ||
        rt->ts_n_recs >= (LLB_VK_TS_MAXQ / 2u)) {
      if (llb_vk_flush(rt, err, cap) != 0 || llb_vk_cmd_begin(rt, err, cap) != 0) return sp;
    } else if (!rt->cmd_open) {
      if (llb_vk_cmd_begin(rt, err, cap) != 0) return sp;
    }
    sp.q0 = rt->ts_next_q++;
    sp.epoch = rt->cmd_epoch;
    rt->vk.CmdWriteTimestamp(rt->cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, rt->ts_pool, sp.q0);
    sp.used_ts = 1;
  } else {
    (void)llb_vk_flush(rt, err, cap);
    sp.host_t0 = llb_vk_now_ms();
    (void)llb_vk_cmd_begin(rt, err, cap);
  }
  return sp;
}

static inline void llb_vk_stage_end(LlbVkRuntime* rt, LlbVkStageSpan sp, char* err, size_t cap) {
  if (!rt->profile_enabled || !rt->active_stages) return;
  if (sp.used_ts && rt->use_ts_queries && rt->ts_pool) {
    if (rt->cmd_open && sp.epoch == rt->cmd_epoch &&
        rt->ts_next_q < LLB_VK_TS_MAXQ && sp.q0 < rt->ts_next_q &&
        rt->ts_n_recs < (LLB_VK_TS_MAXQ / 2u)) {
      uint32_t q1 = rt->ts_next_q++;
      rt->vk.CmdWriteTimestamp(rt->cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, rt->ts_pool, q1);
      rt->ts_recs[rt->ts_n_recs].stage = sp.stage;
      rt->ts_recs[rt->ts_n_recs].q0 = sp.q0;
      rt->ts_recs[rt->ts_n_recs].q1 = q1;
      rt->ts_n_recs++;
    }
  } else {
    (void)llb_vk_flush(rt, err, cap);
    llb_vk_add_stage(rt->active_stages, sp.stage, llb_vk_now_ms() - sp.host_t0);
    (void)llb_vk_cmd_begin(rt, err, cap);
  }
}

// ---- Dispatch Helper (Descriptor Set Allocation + Push Constants + Barrier) -
static inline int llb_vk_dispatch(LlbVkRuntime* rt, int pipe_id,
                                  const VkDescriptorBufferInfo* infos, uint32_t n_bufs,
                                  const LlbVkPC* pc, uint32_t gx, uint32_t gy, uint32_t gz,
                                  char* err, size_t cap) {
  if (gx == 0u || gy == 0u || gz == 0u) return 0;
  if (gx > rt->props.limits.maxComputeWorkGroupCount[0] ||
      gy > rt->props.limits.maxComputeWorkGroupCount[1] ||
      gz > rt->props.limits.maxComputeWorkGroupCount[2]) {
    snprintf(err, cap, "Vulkan dispatch grid (%u,%u,%u) exceeds device limits", gx, gy, gz);
    return -1;
  }
  if (rt->sets_used + 1u >= LLB_VK_DESC_MAXSETS) {
    if (llb_vk_flush(rt, err, cap) != 0) return -1;
    if (llb_vk_cmd_begin(rt, err, cap) != 0) return -1;
  }
  if (!rt->cmd_open && llb_vk_cmd_begin(rt, err, cap) != 0) return -1;

  VkDescriptorSetAllocateInfo dai;
  memset(&dai, 0, sizeof dai);
  dai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  dai.descriptorPool = rt->desc_pool;
  dai.descriptorSetCount = 1u;
  dai.pSetLayouts = &rt->dsls[pipe_id];
  VkDescriptorSet ds = VK_NULL_HANDLE;
  if (rt->vk.AllocateDescriptorSets(rt->dev, &dai, &ds) != VK_SUCCESS) {
    snprintf(err, cap, "vkAllocateDescriptorSets failed (pipe=%d)", pipe_id); return -1;
  }
  rt->sets_used++;

  VkWriteDescriptorSet writes[8];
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
  rt->vk.CmdBindPipeline(rt->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rt->pipes[pipe_id]);
  rt->vk.CmdBindDescriptorSets(rt->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, rt->layouts[pipe_id], 0u, 1u, &ds, 0u, NULL);
  rt->vk.CmdPushConstants(rt->cmd, rt->layouts[pipe_id], VK_SHADER_STAGE_COMPUTE_BIT, 0u, (uint32_t)sizeof(*pc), pc);
  rt->vk.CmdDispatch(rt->cmd, gx, gy, gz);
  llb_vk_barrier(rt);
  return 0;
}

static inline VkDescriptorBufferInfo llb_vk_binfo(const LlbVkBuf* b) {
  VkDescriptorBufferInfo di = { b->buf, 0u, b->bytes };
  return di;
}

static inline VkDescriptorBufferInfo llb_vk_tinfo(const LlbVkTensor* t, const LlbVkBuf* dummy) {
  if (!t || !t->buf) {
    VkDescriptorBufferInfo di = { dummy->buf, 0u, dummy->bytes };
    return di;
  }
  VkDescriptorBufferInfo di = { t->buf, t->offset, t->range };
  return di;
}

// ---- Weight Slab Uploader ---------------------------------------------------
static inline int llb_vk_slab_alloc_upload(LlbVkRuntime* rt, const LlbCgTensor* src,
                                           LlbVkTensor* dst, uint64_t exp_stride,
                                           char* err, size_t cap) {
  uint64_t range = llb_vk_align_up(src->bytes ? src->bytes : 16ull, 4ull);
  uint64_t need = llb_vk_align_up(range, rt->buf_align);
  if (range > (uint64_t)rt->props.limits.maxStorageBufferRange) {
    snprintf(err, cap, "tensor %s (%llu B) exceeds Vulkan maxStorageBufferRange (%u)",
             src->name, (unsigned long long)range, rt->props.limits.maxStorageBufferRange);
    return -1;
  }

  LlbVkSlab* sl = NULL;
  uint64_t best_rem = UINT64_MAX;
  for (int i = 0; i < rt->n_slabs; i++) {
    if (rt->slabs[i].used + need <= rt->slabs[i].bytes) {
      uint64_t rem = rt->slabs[i].bytes - (rt->slabs[i].used + need);
      if (rem < best_rem) { best_rem = rem; sl = &rt->slabs[i]; }
    }
  }
  if (!sl) {
    if (rt->n_slabs >= LLB_VK_MAX_SLABS) { snprintf(err, cap, "exceeded max Vulkan weight slabs"); return -1; }
    // Allocate large (>= 64 MiB) tensors exact-size so 3D MoE weights waste 0 MiB in half-empty 256 MiB slabs!
    uint64_t slab_sz = (need >= (64ull << 20)) ? need : LLB_VK_SLAB_BYTES;
    sl = &rt->slabs[rt->n_slabs];
    memset(sl, 0, sizeof *sl);
    VkBufferUsageFlags u = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                           (rt->has_bda ? VK_BUFFER_USAGE_TRANSFER_SRC_BIT : 0u);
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

  uint64_t off = sl->used;
  sl->used += need;
  dst->buf = sl->buf;
  dst->offset = off;
  dst->range = range;
  dst->ty = src->ty;
  dst->bytes = src->bytes;
  dst->exp_stride = exp_stride;
  dst->bda = sl->bda ? (sl->bda + off) : 0ull;
  rt->vram_weights_bytes += src->bytes;

  uint64_t done = 0;
  while (done < src->bytes) {
    uint64_t ch = src->bytes - done;
    if (ch > rt->stage_cap) ch = rt->stage_cap;
    if (llb_cg_pread_exact(rt->meta.fds[src->file_idx], rt->stage_ptr, (size_t)ch, src->abs_off + done) != 0) {
      snprintf(err, cap, "pread(%s) failed", src->name); return -1;
    }
    if (llb_vk_cmd_begin(rt, err, cap) != 0) return -1;
    VkBufferCopy cp = { 0, off + done, ch };
    rt->vk.CmdCopyBuffer(rt->cmd, rt->stage_buf, sl->buf, 1u, &cp);
    if (llb_vk_flush(rt, err, cap) != 0) return -1;
    done += ch;
  }
  return 0;
}

typedef struct { const LlbCgTensor* src; LlbVkTensor* dst; uint64_t exp_stride; } LlbVkUploadJob;
static int llb_vk_cmp_up(const void* a, const void* b) {
  const LlbVkUploadJob *x = (const LlbVkUploadJob*)a, *y = (const LlbVkUploadJob*)b;
  return (x->src->abs_off < y->src->abs_off) ? -1 : (x->src->abs_off > y->src->abs_off);
}

// ---- Linear Dispatch Wrapper (placed before R5 include so R5 can call it) ---
static inline int llb_vk_linear(LlbVkRuntime* rt, const LlbVkTensor* W,
                                const LlbVkBuf* X, const LlbVkBuf* Y,
                                uint32_t M, uint32_t N, uint32_t K, uint32_t x_row_off,
                                char* err, size_t cap) {
  uint32_t wg = (uint32_t)(rt->sched.vk_workgroup_x > 0 ? rt->sched.vk_workgroup_x : 128);
  uint32_t sg = (uint32_t)(rt->sched.vk_subgroup_size > 0 ? rt->sched.vk_subgroup_size : 32);
  uint32_t rpw = (wg >= sg) ? (wg / sg) : 1u;
  uint32_t gx = (N + rpw - 1u) / rpw;

  VkDescriptorBufferInfo bufs[3] = {
    llb_vk_tinfo(W, &rt->d_dummy), llb_vk_binfo(X), llb_vk_binfo(Y)
  };
  LlbVkPC pc;
  memset(&pc, 0, sizeof pc);
  pc.u0 = M; pc.u1 = N; pc.u2 = K; pc.u3 = W->ty; pc.u4 = x_row_off;
  int pid = LLB_VKP_LINEAR_F32;
  if (W->ty == LLB_TY_Q4_K) pid = LLB_VKP_LINEAR_Q4_K;
  else if (W->ty == LLB_TY_Q6_K) pid = LLB_VKP_LINEAR_Q6_K;
  else if (W->ty == LLB_TY_Q8_0) pid = LLB_VKP_LINEAR_Q8_0;
  if (rt->spec.is_mobile && pid == LLB_VKP_LINEAR_Q4_K) {
    uint32_t tgx = (N + 63u) / 64u;
    uint32_t tgy = (M + 15u) / 16u;
    return llb_vk_dispatch(rt, pid, bufs, 3u, &pc, tgx, tgy, 1u, err, cap);
  }
  return llb_vk_dispatch(rt, pid, bufs, 3u, &pc, gx, M, 1u, err, cap);
}

#define LLB_VK_RUNTIME_DEFINED 1
static inline int llb_vk_init_device(LlbVkRuntime* rt, const char* vk_device_pref, char* err, size_t cap);
#include "llb_common_vk_r5.h"
#include "llb_common_vk_r8.h"

// ---- Cleanup ----------------------------------------------------------------
static inline void llb_vk_free(LlbVkRuntime* rt) {
  if (!rt) return;
  if (rt->dev && rt->vk.DeviceWaitIdle) rt->vk.DeviceWaitIdle(rt->dev);
  llb_vk_r8_free(rt);
  llb_vk_r5_free(rt);
  if (rt->dev) {
    for (int i = 0; i < LLB_VKP_COUNT; i++) {
      if (rt->pipes[i])   rt->vk.DestroyPipeline(rt->dev, rt->pipes[i], NULL);
      if (rt->layouts[i]) rt->vk.DestroyPipelineLayout(rt->dev, rt->layouts[i], NULL);
      if (rt->dsls[i])    rt->vk.DestroyDescriptorSetLayout(rt->dev, rt->dsls[i], NULL);
    }
    for (int il = 0; il < rt->meta.hp.n_layer; il++) {
      llb_vk_free_buf(rt, &rt->layers[il].kv_k);
      llb_vk_free_buf(rt, &rt->layers[il].kv_v);
    }
    LlbVkBuf* sc[] = {
      &rt->d_tok, &rt->d_emb_tmp, &rt->d_res, &rt->d_x,
      &rt->d_q, &rt->d_k, &rt->d_v, &rt->d_gate, &rt->d_attn_out, &rt->d_sub_out,
      &rt->d_ffn_g, &rt->d_ffn_u, &rt->d_ffn_h,
      &rt->d_router, &rt->d_moe_ids, &rt->d_moe_wts, &rt->d_moe_h,
      &rt->d_shexp_g, &rt->d_shexp_u, &rt->d_shexp_h, &rt->d_shexp_out,
      &rt->d_logits, &rt->d_next_tok, &rt->d_next_val, &rt->d_dummy
    };
    for (size_t i = 0; i < sizeof(sc) / sizeof(sc[0]); i++) llb_vk_free_buf(rt, sc[i]);
    for (int i = 0; i < rt->n_slabs; i++) {
      if (rt->slabs[i].buf) rt->vk.DestroyBuffer(rt->dev, rt->slabs[i].buf, NULL);
      if (rt->slabs[i].mem) rt->vk.FreeMemory(rt->dev, rt->slabs[i].mem, NULL);
    }
    if (rt->stage_ptr && rt->stage_mem) rt->vk.UnmapMemory(rt->dev, rt->stage_mem);
    if (rt->stage_buf) rt->vk.DestroyBuffer(rt->dev, rt->stage_buf, NULL);
    if (rt->stage_mem) rt->vk.FreeMemory(rt->dev, rt->stage_mem, NULL);
    if (rt->ts_pool)   rt->vk.DestroyQueryPool(rt->dev, rt->ts_pool, NULL);
    if (rt->desc_pool) rt->vk.DestroyDescriptorPool(rt->dev, rt->desc_pool, NULL);
    if (rt->fence)     rt->vk.DestroyFence(rt->dev, rt->fence, NULL);
    if (rt->cmd_pool)  rt->vk.DestroyCommandPool(rt->dev, rt->cmd_pool, NULL);
    rt->vk.DestroyDevice(rt->dev, NULL);
  }
  if (rt->inst && rt->vk.DestroyInstance) rt->vk.DestroyInstance(rt->inst, NULL);
  if (rt->vk.dl) dlclose(rt->vk.dl);
  llb_cg_free(&rt->meta);
  memset(rt, 0, sizeof *rt);
}

// ---- Vulkan Init & Pipeline Creation ----------------------------------------
static inline int llb_vk_init_device(LlbVkRuntime* rt, const char* vk_device_pref, char* err, size_t cap) {
  if (llb_vk_load_global(&rt->vk, err, cap) != 0) return -1;

  uint32_t inst_ver = VK_API_VERSION_1_1;
  if (rt->vk.EnumerateInstanceVersion) {
    uint32_t v = 0;
    if (rt->vk.EnumerateInstanceVersion(&v) == VK_SUCCESS) {
      if ((!rt->spec.is_mobile || rt->spec.n_r8_shaders > 0) && v >= VK_API_VERSION_1_3) inst_ver = VK_API_VERSION_1_3;
      else if (v >= VK_API_VERSION_1_2) inst_ver = VK_API_VERSION_1_2;
    }
  }

  VkApplicationInfo app;
  memset(&app, 0, sizeof app);
  app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  app.pApplicationName = "llb-vk";
  app.pEngineName = "effortless-eureka";
  app.apiVersion = inst_ver;

  VkInstanceCreateInfo ici;
  memset(&ici, 0, sizeof ici);
  ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  ici.pApplicationInfo = &app;
  if (rt->vk.CreateInstance(&ici, NULL, &rt->inst) != VK_SUCCESS) {
    snprintf(err, cap, "vkCreateInstance failed"); return -1;
  }
  if (llb_vk_load_instance(&rt->vk, rt->inst, err, cap) != 0) return -1;

  uint32_t ndev = 0;
  if (rt->vk.EnumeratePhysicalDevices(rt->inst, &ndev, NULL) != VK_SUCCESS || ndev == 0u) {
    snprintf(err, cap, "no Vulkan physical devices found"); return -1;
  }
  VkPhysicalDevice* devs = (VkPhysicalDevice*)calloc(ndev, sizeof *devs);
  if (!devs) { snprintf(err, cap, "oom devs"); return -1; }
  rt->vk.EnumeratePhysicalDevices(rt->inst, &ndev, devs);

  const char* pref = vk_device_pref;
  if (!pref || !*pref) pref = getenv("EE_VK_DEVICE");
  if (!pref || !*pref) pref = rt->spec.is_mobile ? "cpu" : "gpu";

  int chosen = -1;
  int best_score = -1;
  for (uint32_t i = 0; i < ndev; i++) {
    VkPhysicalDeviceProperties pr;
    rt->vk.GetPhysicalDeviceProperties(devs[i], &pr);
    if (!strcmp(pref, "gpu")) {
      int sc = -1;
      if (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) sc = 1000;
      else if (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) sc = 500;
      if (sc > best_score) { best_score = sc; chosen = (int)i; }
    } else if (!strcmp(pref, "cpu")) {
      if (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU && 100 > best_score) {
        best_score = 100; chosen = (int)i;
      }
    } else {
      if (llb_vk_str_icontains(pr.deviceName, pref)) { chosen = (int)i; break; }
    }
  }
  if (chosen < 0) {
    free(devs);
    snprintf(err, cap, "requested Vulkan device '%s' not found (fail-closed; no silent fallback)", pref);
    return -1;
  }
  rt->phys = devs[chosen];
  free(devs);

  rt->vk.GetPhysicalDeviceProperties(rt->phys, &rt->props);
  rt->vk.GetPhysicalDeviceMemoryProperties(rt->phys, &rt->mem_props);
  snprintf(rt->device_name, sizeof rt->device_name, "%s", rt->props.deviceName);
  rt->buf_align = rt->props.limits.minStorageBufferOffsetAlignment;
  if (rt->buf_align < 256ull) rt->buf_align = 256ull;
  rt->ts_period_ns = rt->props.limits.timestampPeriod;

  uint32_t nqf = 0;
  rt->vk.GetPhysicalDeviceQueueFamilyProperties(rt->phys, &nqf, NULL);
  VkQueueFamilyProperties* qfs = (VkQueueFamilyProperties*)calloc(nqf ? nqf : 1u, sizeof *qfs);
  if (!qfs) { snprintf(err, cap, "oom qfs"); return -1; }
  rt->vk.GetPhysicalDeviceQueueFamilyProperties(rt->phys, &nqf, qfs);
  int qidx = -1;
  const char* qf0_env = getenv("EE_VK_QFAM0");
  int prefer_async = (!qf0_env || strcmp(qf0_env, "1") != 0) ? 1 : 0;
  // Prefer dedicated async compute queue (COMPUTE && !GRAPHICS) unless EE_VK_QFAM0=1.
  if (prefer_async) {
    for (uint32_t i = 0; i < nqf; i++) {
      if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && !(qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && qfs[i].queueCount > 0u) {
        qidx = (int)i;
        rt->ts_valid_bits = qfs[i].timestampValidBits;
        break;
      }
    }
  }
  if (qidx < 0) {
    for (uint32_t i = 0; i < nqf; i++) {
      if ((qfs[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && qfs[i].queueCount > 0u) {
        qidx = (int)i;
        rt->ts_valid_bits = qfs[i].timestampValidBits;
        break;
      }
    }
  }
  free(qfs);
  if (qidx < 0) { snprintf(err, cap, "no Vulkan compute queue family"); return -1; }
  rt->qfam = (uint32_t)qidx;

  float prio = 1.0f;
  VkDeviceQueueCreateInfo qci;
  memset(&qci, 0, sizeof qci);
  qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
  qci.queueFamilyIndex = rt->qfam;
  qci.queueCount = 1u;
  qci.pQueuePriorities = &prio;

  VkDeviceCreateInfo dci;
  memset(&dci, 0, sizeof dci);
  dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  dci.queueCreateInfoCount = 1u;
  dci.pQueueCreateInfos = &qci;

  // Enable Vulkan 1.2/1.3 BDA + DP4A + Int8/16/64 + optional VK_KHR_cooperative_matrix (F16xF16->F32)
  typedef struct {
    VkStructureType sType;
    void*           pNext;
    VkBool32        cooperativeMatrix;
    VkBool32        cooperativeMatrixRobustBufferAccess;
  } LlbVkCoopMatFeaturesKHR;
  typedef struct {
    VkStructureType sType;
    void*           pNext;
    uint32_t        MSize, NSize, KSize;
    int             AType, BType, CType, ResultType;
    VkBool32        saturatingAccumulation;
    int             scope;
  } LlbVkCoopMatPropsKHR;
  typedef VkResult (VKAPI_PTR *LlbPfnGetCoopMatPropsKHR)(VkPhysicalDevice, uint32_t*, LlbVkCoopMatPropsKHR*);

  VkPhysicalDeviceVulkan13Features f13_en;
  VkPhysicalDeviceVulkan12Features f12_en;
  VkPhysicalDevice16BitStorageFeatures f16s_en;
  LlbVkCoopMatFeaturesKHR cm_en;
  VkPhysicalDeviceFeatures2 f2_en;
  const char* dev_exts[2];
  uint32_t n_dev_exts = 0u;
  memset(&f13_en, 0, sizeof f13_en);
  memset(&f12_en, 0, sizeof f12_en);
  memset(&f16s_en, 0, sizeof f16s_en);
  memset(&cm_en, 0, sizeof cm_en);
  memset(&f2_en, 0, sizeof f2_en);
  int cm_ext_avail = 0;
  if (!rt->spec.is_mobile && rt->vk.EnumerateDeviceExtensionProperties) {
    uint32_t nex = 0u;
    if (rt->vk.EnumerateDeviceExtensionProperties(rt->phys, NULL, &nex, NULL) == VK_SUCCESS && nex > 0u) {
      VkExtensionProperties* exs = (VkExtensionProperties*)calloc(nex, sizeof *exs);
      if (exs && rt->vk.EnumerateDeviceExtensionProperties(rt->phys, NULL, &nex, exs) == VK_SUCCESS) {
        for (uint32_t ei = 0u; ei < nex; ei++) {
          if (strcmp(exs[ei].extensionName, "VK_KHR_cooperative_matrix") == 0) { cm_ext_avail = 1; break; }
        }
      }
      free(exs);
    }
  }
  if ((!rt->spec.is_mobile || rt->spec.n_r8_shaders > 0) &&
      rt->props.apiVersion >= VK_API_VERSION_1_2 &&
      rt->vk.GetPhysicalDeviceFeatures2) {
    VkPhysicalDeviceVulkan13Features f13_q;
    VkPhysicalDeviceVulkan12Features f12_q;
    VkPhysicalDevice16BitStorageFeatures f16s_q;
    LlbVkCoopMatFeaturesKHR cm_q;
    VkPhysicalDeviceFeatures2 f2_q;
    memset(&f13_q, 0, sizeof f13_q);
    memset(&f12_q, 0, sizeof f12_q);
    memset(&f16s_q, 0, sizeof f16s_q);
    memset(&cm_q, 0, sizeof cm_q);
    memset(&f2_q, 0, sizeof f2_q);
    cm_q.sType = (VkStructureType)1000506000;
    f13_q.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    f13_q.pNext = cm_ext_avail ? (void*)&cm_q : NULL;
    f12_q.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    f12_q.pNext = (rt->props.apiVersion >= VK_API_VERSION_1_3) ? (void*)&f13_q : (cm_ext_avail ? (void*)&cm_q : NULL);
    f16s_q.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
    f16s_q.pNext = &f12_q;
    f2_q.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2_q.pNext = &f16s_q;
    rt->vk.GetPhysicalDeviceFeatures2(rt->phys, &f2_q);
    if (f12_q.bufferDeviceAddress && f2_q.features.shaderInt64) {
      int want_cm = (cm_ext_avail && cm_q.cooperativeMatrix && f12_q.shaderFloat16 &&
                     f12_q.vulkanMemoryModel && f12_q.vulkanMemoryModelDeviceScope) ? 1 : 0;
      if (want_cm) {
        LlbPfnGetCoopMatPropsKHR fn_cmp = NULL;
        PFN_vkVoidFunction _pcm = rt->vk.GetInstanceProcAddr(rt->inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
        memcpy(&fn_cmp, &_pcm, sizeof fn_cmp);
        int found_f32 = 0, found_f16 = 0;
        if (fn_cmp) {
          uint32_t ncm = 0u;
          if (fn_cmp(rt->phys, &ncm, NULL) == VK_SUCCESS && ncm > 0u) {
            LlbVkCoopMatPropsKHR* cps = (LlbVkCoopMatPropsKHR*)calloc(ncm, sizeof *cps);
            if (cps) {
              for (uint32_t ci = 0u; ci < ncm; ci++) cps[ci].sType = (VkStructureType)1000506001;
              if (fn_cmp(rt->phys, &ncm, cps) == VK_SUCCESS) {
                for (uint32_t ci = 0u; ci < ncm; ci++) {
                  // VK_COMPONENT_TYPE_FLOAT16_KHR=0, FLOAT32_KHR=1, VK_SCOPE_SUBGROUP_KHR=3
                  if (cps[ci].MSize == 16u && cps[ci].NSize == 16u && cps[ci].KSize == 16u &&
                      cps[ci].AType == 0 && cps[ci].BType == 0 && cps[ci].scope == 3) {
                    if (cps[ci].CType == 1 && cps[ci].ResultType == 1) found_f32 = 1;
                    if (cps[ci].CType == 0 && cps[ci].ResultType == 0) found_f16 = 1;
                  }
                }
              }
              free(cps);
            }
          }
        }
        want_cm = (found_f32 && found_f16) ? 1 : 0;
      }
      cm_en.sType = (VkStructureType)1000506000;
      cm_en.cooperativeMatrix = want_cm ? VK_TRUE : VK_FALSE;
      f13_en.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
      f13_en.pNext = want_cm ? (void*)&cm_en : NULL;
      f13_en.shaderIntegerDotProduct = f13_q.shaderIntegerDotProduct;
      f12_en.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
      f12_en.pNext = (rt->props.apiVersion >= VK_API_VERSION_1_3) ? (void*)&f13_en : (want_cm ? (void*)&cm_en : NULL);
      f12_en.bufferDeviceAddress = VK_TRUE;
      f12_en.shaderInt8 = f12_q.shaderInt8;
      f12_en.storageBuffer8BitAccess = f12_q.storageBuffer8BitAccess;
      f12_en.shaderFloat16 = f12_q.shaderFloat16;
      f12_en.vulkanMemoryModel = f12_q.vulkanMemoryModel;
      f12_en.vulkanMemoryModelDeviceScope = f12_q.vulkanMemoryModelDeviceScope;
      f16s_en.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES;
      f16s_en.pNext = &f12_en;
      f16s_en.storageBuffer16BitAccess = f16s_q.storageBuffer16BitAccess;
      f2_en.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
      f2_en.pNext = &f16s_en;
      f2_en.features.shaderInt64 = VK_TRUE;
      f2_en.features.shaderInt16 = f2_q.features.shaderInt16;
      dci.pNext = &f2_en;
      if (want_cm) {
        dev_exts[n_dev_exts++] = "VK_KHR_cooperative_matrix";
        dci.enabledExtensionCount = n_dev_exts;
        dci.ppEnabledExtensionNames = dev_exts;
        rt->has_coopmat_f16 = 1;
      }
      rt->has_bda = 1;
      rt->has_dp4a = (rt->props.apiVersion >= VK_API_VERSION_1_3 && f13_q.shaderIntegerDotProduct) ? 1 : 0;
      rt->has_int8 = (f12_q.shaderInt8 && f12_q.storageBuffer8BitAccess) ? 1 : 0;
      rt->has_int16 = (f2_q.features.shaderInt16 && f16s_q.storageBuffer16BitAccess) ? 1 : 0;
    }
  }
  rt->subgroup_size = 32u;
  if (rt->vk.GetPhysicalDeviceProperties2 && rt->props.apiVersion >= VK_API_VERSION_1_1) {
    VkPhysicalDeviceSubgroupProperties sgp;
    memset(&sgp, 0, sizeof sgp);
    sgp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    VkPhysicalDeviceProperties2 p2;
    memset(&p2, 0, sizeof p2);
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    p2.pNext = &sgp;
    rt->vk.GetPhysicalDeviceProperties2(rt->phys, &p2);
    if (sgp.subgroupSize > 0u) rt->subgroup_size = sgp.subgroupSize;
    if (sgp.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) {
      if (sgp.supportedOperations & VK_SUBGROUP_FEATURE_ARITHMETIC_BIT) rt->has_subgroup_arith = 1;
      if (sgp.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT)    rt->has_subgroup_shuffle = 1;
    }
  }

  if (rt->vk.CreateDevice(rt->phys, &dci, NULL, &rt->dev) != VK_SUCCESS) {
    snprintf(err, cap, "vkCreateDevice failed on %s", rt->device_name); return -1;
  }
  if (llb_vk_load_device(&rt->vk, rt->dev, err, cap) != 0) return -1;
  rt->vk.GetDeviceQueue(rt->dev, rt->qfam, 0u, &rt->queue);

  VkCommandPoolCreateInfo cpci;
  memset(&cpci, 0, sizeof cpci);
  cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  cpci.queueFamilyIndex = rt->qfam;
  if (rt->vk.CreateCommandPool(rt->dev, &cpci, NULL, &rt->cmd_pool) != VK_SUCCESS) {
    snprintf(err, cap, "vkCreateCommandPool failed"); return -1;
  }
  VkCommandBufferAllocateInfo cbai;
  memset(&cbai, 0, sizeof cbai);
  cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  cbai.commandPool = rt->cmd_pool;
  cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cbai.commandBufferCount = 1u;
  if (rt->vk.AllocateCommandBuffers(rt->dev, &cbai, &rt->cmd) != VK_SUCCESS) {
    snprintf(err, cap, "vkAllocateCommandBuffers failed"); return -1;
  }
  VkFenceCreateInfo fci;
  memset(&fci, 0, sizeof fci);
  fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
  if (rt->vk.CreateFence(rt->dev, &fci, NULL, &rt->fence) != VK_SUCCESS) {
    snprintf(err, cap, "vkCreateFence failed"); return -1;
  }

  VkDescriptorPoolSize dps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, LLB_VK_DESC_MAXSETS * 8u };
  VkDescriptorPoolCreateInfo dpci;
  memset(&dpci, 0, sizeof dpci);
  dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  dpci.maxSets = LLB_VK_DESC_MAXSETS;
  dpci.poolSizeCount = 1u;
  dpci.pPoolSizes = &dps;
  if (rt->vk.CreateDescriptorPool(rt->dev, &dpci, NULL, &rt->desc_pool) != VK_SUCCESS) {
    snprintf(err, cap, "vkCreateDescriptorPool failed"); return -1;
  }

  // Staging buffer
  rt->stage_cap = LLB_VK_STAGE_BYTES;
  if (llb_vk_create_buf(rt, rt->stage_cap,
                        VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0,
                        &rt->stage_buf, &rt->stage_mem, err, cap) != 0) return -1;
  if (rt->vk.MapMemory(rt->dev, rt->stage_mem, 0, rt->stage_cap, 0, &rt->stage_ptr) != VK_SUCCESS) {
    snprintf(err, cap, "vkMapMemory(stage) failed"); return -1;
  }

  // Create compute pipelines from compiled SPIR-V binaries
  for (int i = 0; i < LLB_VKP_COUNT; i++) {
    const uint8_t* spv = rt->spec.spv_data[i];
    size_t sz = rt->spec.spv_size[i];
    if (!spv && sz == 0u && rt->spec.n_r8_shaders > 0) continue;
    if (!spv || sz < 20u || (sz & 3u) != 0u) {
      snprintf(err, cap, "invalid SPIR-V blob for pipe %d (size=%zu)", i, sz); return -1;
    }
    uint32_t magic = 0u;
    memcpy(&magic, spv, 4u);
    if (magic != LLB_VK_SPV_MAGIC) {
      snprintf(err, cap, "bad SPIR-V magic 0x%08x for pipe %d", magic, i); return -1;
    }

    VkDescriptorSetLayoutBinding binds[8];
    uint32_t nb = LLB_VK_PIPE_NBUFS[i];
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
    if (rt->vk.CreateDescriptorSetLayout(rt->dev, &dlci, NULL, &rt->dsls[i]) != VK_SUCCESS) {
      snprintf(err, cap, "vkCreateDescriptorSetLayout(%d) failed", i); return -1;
    }

    VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0u, (uint32_t)sizeof(LlbVkPC) };
    VkPipelineLayoutCreateInfo plci;
    memset(&plci, 0, sizeof plci);
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1u;
    plci.pSetLayouts = &rt->dsls[i];
    plci.pushConstantRangeCount = 1u;
    plci.pPushConstantRanges = &pcr;
    if (rt->vk.CreatePipelineLayout(rt->dev, &plci, NULL, &rt->layouts[i]) != VK_SUCCESS) {
      snprintf(err, cap, "vkCreatePipelineLayout(%d) failed", i); return -1;
    }

    VkShaderModuleCreateInfo smci;
    memset(&smci, 0, sizeof smci);
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = sz;
    smci.pCode = (const uint32_t*)spv;
    VkShaderModule sm = VK_NULL_HANDLE;
    if (rt->vk.CreateShaderModule(rt->dev, &smci, NULL, &sm) != VK_SUCCESS) {
      snprintf(err, cap, "vkCreateShaderModule(%d) failed", i); return -1;
    }

    VkComputePipelineCreateInfo cp;
    memset(&cp, 0, sizeof cp);
    cp.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cp.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cp.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cp.stage.module = sm;
    cp.stage.pName = "main";
    cp.layout = rt->layouts[i];
    VkResult pr = rt->vk.CreateComputePipelines(rt->dev, VK_NULL_HANDLE, 1u, &cp, NULL, &rt->pipes[i]);
    rt->vk.DestroyShaderModule(rt->dev, sm, NULL);
    if (pr != VK_SUCCESS) {
      snprintf(err, cap, "vkCreateComputePipelines(%d) failed (%d)", i, (int)pr); return -1;
    }
  }
  return 0;
}

static inline int llb_vk_init_r5(LlbVkRuntime* rt, const LlbVkArchSpec* spec,
                                 const LlbScheduleSpec* sched, const LlbGraphPlanSpec* gplan,
                                 const char* gguf_path, int ctx_cap, const char* vk_device_pref,
                                 int enable_profile, char* err, size_t err_cap) {
  memset(rt, 0, sizeof *rt);
  rt->spec = *spec;
  rt->sched = sched ? *sched : (LlbScheduleSpec)LLB_SCHEDULE_DEFAULT;
  rt->gplan = gplan ? *gplan : (LlbGraphPlanSpec)LLB_GRAPH_PLAN_DEFAULT;

  if (llb_cg_open(&rt->meta, gguf_path, err, err_cap) != 0) return -1;
  if (spec->post_norm_eps > 0.0f) rt->meta.hp.post_norm_eps = spec->post_norm_eps;
  if (llb_vk_r8_is_active(rt)) {
    return llb_vk_r8_init_full(rt, ctx_cap, vk_device_pref, enable_profile, err, err_cap);
  }
  const LlbCgHParams* hp = &rt->meta.hp;

  // Fail-closed unsupported topology checks BEFORE touching Vulkan
  int gguf_has_moe_tensors = 0;
  for (size_t i = 0; i < rt->meta.n_tensors; i++) {
    const char* tn = rt->meta.tensors[i].name;
    if (strstr(tn, "ssm_") || strstr(tn, "shortconv") || strstr(tn, "conv1d") ||
        strstr(tn, "rope_freqs") || strstr(tn, "exp_probs_b") || strstr(tn, "ffn_gate_up_exps") ||
        strstr(tn, "ffn_gate_inp.bias") || strstr(tn, "_exps.bias") || strstr(tn, "_shexp.bias")) {
      snprintf(err, err_cap, "unsupported tensor in Vulkan arch runtime: %s", tn); return -1;
    }
    if (strstr(tn, "_exps") || strstr(tn, "ffn_gate_inp")) gguf_has_moe_tensors = 1;
  }
  int gguf_is_moe = (hp->n_experts > 0 || hp->n_experts_used > 0 || gguf_has_moe_tensors);
  int spec_is_moe = (spec->n_experts > 0);
  if (gguf_is_moe && !spec_is_moe) {
    snprintf(err, err_cap, "unsupported MoE model in dense Vulkan binary (experts=%d/%d)", hp->n_experts_used, hp->n_experts);
    return -1;
  }
  if (!gguf_is_moe && spec_is_moe) {
    snprintf(err, err_cap, "MoE Vulkan binary (spec.n_experts=%d) cannot load dense GGUF", spec->n_experts);
    return -1;
  }
  if (hp->head_dim <= 0 || hp->head_dim > 128 || (hp->head_dim & 31) != 0) {
    snprintf(err, err_cap, "unsupported head_dim=%d (supported: 32..128, mult 32)", hp->head_dim); return -1;
  }
  if (hp->value_head_dim != hp->head_dim) { snprintf(err, err_cap, "unsupported value_head_dim"); return -1; }
  if (hp->rope_dim != hp->head_dim && spec->rope_style != 2) { snprintf(err, err_cap, "unsupported partial RoPE"); return -1; }
  if (hp->has_rope_scaling) { snprintf(err, err_cap, "unsupported RoPE scaling"); return -1; }
  if (hp->attn_logit_softcapping > 0.0f) { snprintf(err, err_cap, "unsupported attention.logit_softcapping"); return -1; }
  if (hp->unsupported_moe_gating_func) {
    snprintf(err, err_cap, "unsupported MoE expert_gating_func=%d", hp->unsupported_moe_gating_func); return -1;
  }
  if (hp->expert_group_count > 1) { snprintf(err, err_cap, "unsupported expert_group_count=%d", hp->expert_group_count); return -1; }
  if (hp->n_deepstack_layers > 0) { snprintf(err, err_cap, "unsupported n_deepstack_layers=%d", hp->n_deepstack_layers); return -1; }
  if (hp->n_head <= 0 || hp->n_head_kv <= 0 || (hp->n_head % hp->n_head_kv) != 0) {
    snprintf(err, err_cap, "invalid GQA heads"); return -1;
  }
  if (hp->n_embd <= 0 || (hp->n_embd & 31) != 0) { snprintf(err, err_cap, "unsupported D=%d", hp->n_embd); return -1; }

  rt->n_experts = hp->n_experts > 0 ? hp->n_experts : spec->n_experts;
  rt->n_experts_used = hp->n_experts_used > 0 ? hp->n_experts_used : spec->n_experts_used;
  rt->expert_ffn_dim = hp->expert_ffn_dim > 0 ? hp->expert_ffn_dim : spec->expert_ffn_dim;
  rt->shared_expert_ffn_dim = hp->shared_expert_ffn_dim > 0 ? hp->shared_expert_ffn_dim : spec->shared_expert_ffn_dim;
  rt->moe_gating_func = hp->has_moe_gating_func ? hp->moe_gating_func : spec->moe_gating_func;
  rt->expert_weights_scale = (hp->has_expert_weights_scale && hp->expert_weights_scale > 0.0f)
                                 ? hp->expert_weights_scale
                                 : (spec->expert_weights_scale > 0.0f ? spec->expert_weights_scale : 1.0f);

  if (rt->n_experts > 0) {
    if (rt->n_experts > 1024 || rt->n_experts_used <= 0 || rt->n_experts_used > rt->n_experts) {
      snprintf(err, err_cap, "invalid MoE experts=%d used=%d", rt->n_experts, rt->n_experts_used); return -1;
    }
    if (rt->expert_ffn_dim <= 0) {
      const LlbCgTensor* ge0 = llb_cg_find(&rt->meta, "blk.0.ffn_gate_exps.weight");
      if (ge0 && ge0->nd == 3) rt->expert_ffn_dim = (int)ge0->ne[1];
      else if (hp->n_ff > 0) rt->expert_ffn_dim = hp->n_ff;
    }
    if (rt->expert_ffn_dim <= 0 || (rt->expert_ffn_dim & 31) != 0) {
      snprintf(err, err_cap, "invalid expert_ffn_dim=%d", rt->expert_ffn_dim); return -1;
    }
    if (rt->shared_expert_ffn_dim == 0) {
      const LlbCgTensor* se0 = llb_cg_find(&rt->meta, "blk.0.ffn_gate_shexp.weight");
      if (se0 && se0->nd == 2) rt->shared_expert_ffn_dim = (int)se0->ne[1];
    }
  } else if (hp->n_ff <= 0 || (hp->n_ff & 31) != 0) {
    snprintf(err, err_cap, "unsupported FF=%d", hp->n_ff); return -1;
  }

  if (llb_vk_init_device(rt, vk_device_pref, err, err_cap) != 0) return -1;

  if (enable_profile && rt->ts_valid_bits > 0u && rt->ts_period_ns > 0.0f) {
    VkQueryPoolCreateInfo qpci;
    memset(&qpci, 0, sizeof qpci);
    qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = LLB_VK_TS_MAXQ;
    if (rt->vk.CreateQueryPool(rt->dev, &qpci, NULL, &rt->ts_pool) == VK_SUCCESS) {
      rt->use_ts_queries = 1;
    }
  }

  // Gather & sort upload jobs by GGUF file offset for sequential I/O
  uint64_t D_u = (uint64_t)hp->n_embd, V_u = (uint64_t)hp->n_vocab;
  uint64_t NQ_u = (uint64_t)hp->n_head * (uint64_t)hp->head_dim;
  uint64_t NKV_u = (uint64_t)hp->n_head_kv * (uint64_t)hp->head_dim;
  LlbVkUploadJob* jobs = (LlbVkUploadJob*)calloc((size_t)(hp->n_layer * 24 + 8), sizeof *jobs);
  if (!jobs) { snprintf(err, err_cap, "oom jobs"); return -1; }
  int nj = 0;

  #define VK_BIND_1D(nm, dp, len, opt) do { \
    const LlbCgTensor* _t = llb_cg_find(&rt->meta, nm); \
    if (!_t) { if (!(opt)) { free(jobs); snprintf(err, err_cap, "missing tensor: %s", nm); return -1; } } \
    else { \
      int _ok = (_t->nd == 1 && _t->ne[0] == (uint64_t)(len)) || (_t->nd == 2 && _t->ne[0] == (uint64_t)(len) && _t->ne[1] == 1); \
      if (_t->ty != LLB_TY_F32 || !_ok) { free(jobs); snprintf(err, err_cap, "invalid 1D F32 %s", nm); return -1; } \
      jobs[nj].src = _t; jobs[nj].dst = (dp); jobs[nj].exp_stride = 0; nj++; \
    } \
  } while (0)
  #define VK_BIND_2D(nm, dp, k_exp, n_exp) do { \
    const LlbCgTensor* _t = llb_cg_find(&rt->meta, nm); \
    if (!_t) { free(jobs); snprintf(err, err_cap, "missing tensor: %s", nm); return -1; } \
    if (!llb_vk_is_weight_ty(_t->ty) || _t->nd != 2 || _t->ne[0] != (uint64_t)(k_exp) || _t->ne[1] != (uint64_t)(n_exp) || !llb_vk_check_k_align(_t->ty, _t->ne[0])) { \
      free(jobs); snprintf(err, err_cap, "invalid 2D weight %s (ty=%u [%llu,%llu])", nm, _t->ty, (unsigned long long)_t->ne[0], (unsigned long long)_t->ne[1]); return -1; \
    } \
    jobs[nj].src = _t; jobs[nj].dst = (dp); jobs[nj].exp_stride = 0; nj++; \
  } while (0)
  #define VK_BIND_3D(nm, dp, k_exp, n_exp, e_exp) do { \
    const LlbCgTensor* _t = llb_cg_find(&rt->meta, nm); \
    if (!_t) { free(jobs); snprintf(err, err_cap, "missing MoE tensor: %s", nm); return -1; } \
    uint64_t _st = llb_cg_expert_stride(_t, (uint64_t)(k_exp), (uint64_t)(n_exp), (uint64_t)(e_exp)); \
    if (!llb_vk_is_weight_ty(_t->ty) || _st == 0 || !llb_vk_check_k_align(_t->ty, _t->ne[0])) { \
      free(jobs); snprintf(err, err_cap, "invalid 3D MoE tensor %s", nm); return -1; \
    } \
    jobs[nj].src = _t; jobs[nj].dst = (dp); jobs[nj].exp_stride = _st; nj++; \
  } while (0)

  VK_BIND_2D("token_embd.weight", &rt->tok_embd, D_u, V_u);
  VK_BIND_1D("output_norm.weight", &rt->output_norm, D_u, 0);
  if (llb_cg_find(&rt->meta, "output.weight")) {
    VK_BIND_2D("output.weight", &rt->output, D_u, V_u);
  } else if (!spec->tied_embeddings) {
    free(jobs); snprintf(err, err_cap, "missing output.weight"); return -1;
  }

  for (int il = 0; il < hp->n_layer; il++) {
    char nm[128];
    LlbVkLayer* L = &rt->layers[il];
    L->is_swa = (hp->sliding_window > 0) ? (hp->has_swa_pattern ? (int)hp->is_swa[il] : 1) : 0;
    L->use_rope = (spec->rope_style == 2) ? 0 : (spec->rope_swa_only ? L->is_swa : 1);
    snprintf(nm, sizeof nm, "blk.%d.attn_norm.weight", il);   VK_BIND_1D(nm, &L->attn_norm, D_u, 0);
    snprintf(nm, sizeof nm, "blk.%d.attn_q.weight", il);      VK_BIND_2D(nm, &L->wq, D_u, NQ_u);
    snprintf(nm, sizeof nm, "blk.%d.attn_k.weight", il);      VK_BIND_2D(nm, &L->wk, D_u, NKV_u);
    snprintf(nm, sizeof nm, "blk.%d.attn_v.weight", il);      VK_BIND_2D(nm, &L->wv, D_u, NKV_u);
    snprintf(nm, sizeof nm, "blk.%d.attn_output.weight", il); VK_BIND_2D(nm, &L->wo, NQ_u, D_u);
    snprintf(nm, sizeof nm, "blk.%d.ffn_norm.weight", il);    VK_BIND_1D(nm, &L->ffn_norm, D_u, 0);
    if (spec->sandwich_norm) {
      snprintf(nm, sizeof nm, "blk.%d.post_attention_norm.weight", il); VK_BIND_1D(nm, &L->attn_post_norm, D_u, 0);
      snprintf(nm, sizeof nm, "blk.%d.post_ffw_norm.weight", il);       VK_BIND_1D(nm, &L->ffn_post_norm, D_u, 0);
    }
    if (spec->qkv_bias) {
      snprintf(nm, sizeof nm, "blk.%d.attn_q.bias", il); VK_BIND_1D(nm, &L->bq, NQ_u, 1);
      snprintf(nm, sizeof nm, "blk.%d.attn_k.bias", il); VK_BIND_1D(nm, &L->bk, NKV_u, 1);
      snprintf(nm, sizeof nm, "blk.%d.attn_v.bias", il); VK_BIND_1D(nm, &L->bv, NKV_u, 1);
    }
    if (spec->qk_norm) {
      snprintf(nm, sizeof nm, "blk.%d.attn_q_norm.weight", il); VK_BIND_1D(nm, &L->attn_q_norm, (uint64_t)hp->head_dim, 0);
      snprintf(nm, sizeof nm, "blk.%d.attn_k_norm.weight", il); VK_BIND_1D(nm, &L->attn_k_norm, (uint64_t)hp->head_dim, 0);
    }
    if (spec->attn_out_gate) {
      snprintf(nm, sizeof nm, "blk.%d.attn_gate.weight", il); VK_BIND_2D(nm, &L->wgate, D_u, NQ_u);
    }
    if (rt->n_experts > 0) {
      L->is_moe = 1;
      uint64_t E_u = (uint64_t)rt->n_experts, EF_u = (uint64_t)rt->expert_ffn_dim;
      snprintf(nm, sizeof nm, "blk.%d.ffn_gate_inp.weight", il);  VK_BIND_2D(nm, &L->ffn_gate_inp, D_u, E_u);
      snprintf(nm, sizeof nm, "blk.%d.ffn_gate_exps.weight", il); VK_BIND_3D(nm, &L->ffn_gate_exps, D_u, EF_u, E_u);
      snprintf(nm, sizeof nm, "blk.%d.ffn_up_exps.weight", il);   VK_BIND_3D(nm, &L->ffn_up_exps,   D_u, EF_u, E_u);
      snprintf(nm, sizeof nm, "blk.%d.ffn_down_exps.weight", il); VK_BIND_3D(nm, &L->ffn_down_exps, EF_u, D_u, E_u);
      if (rt->shared_expert_ffn_dim > 0) {
        uint64_t SF_u = (uint64_t)rt->shared_expert_ffn_dim;
        L->has_shexp = 1;
        snprintf(nm, sizeof nm, "blk.%d.ffn_gate_shexp.weight", il); VK_BIND_2D(nm, &L->shexp_gate, D_u, SF_u);
        snprintf(nm, sizeof nm, "blk.%d.ffn_up_shexp.weight", il);   VK_BIND_2D(nm, &L->shexp_up,   D_u, SF_u);
        snprintf(nm, sizeof nm, "blk.%d.ffn_down_shexp.weight", il); VK_BIND_2D(nm, &L->shexp_down, SF_u, D_u);
        snprintf(nm, sizeof nm, "blk.%d.ffn_gate_inp_shexp.weight", il);
        VK_BIND_1D(nm, &L->shexp_gate_inp, D_u, !spec->shared_expert_gate);
      }
    } else {
      uint64_t FF_u = (uint64_t)hp->n_ff;
      snprintf(nm, sizeof nm, "blk.%d.ffn_gate.weight", il); VK_BIND_2D(nm, &L->ffn_gate, D_u, FF_u);
      snprintf(nm, sizeof nm, "blk.%d.ffn_up.weight", il);   VK_BIND_2D(nm, &L->ffn_up,   D_u, FF_u);
      snprintf(nm, sizeof nm, "blk.%d.ffn_down.weight", il); VK_BIND_2D(nm, &L->ffn_down, FF_u, D_u);
    }
  }
  #undef VK_BIND_1D
  #undef VK_BIND_2D
  #undef VK_BIND_3D

  qsort(jobs, (size_t)nj, sizeof(LlbVkUploadJob), llb_vk_cmp_up);
  double t_up = llb_vk_now_ms();
  for (int i = 0; i < nj; i++) {
    if (llb_vk_slab_alloc_upload(rt, jobs[i].src, jobs[i].dst, jobs[i].exp_stride, err, err_cap) != 0) {
      free(jobs); return -1;
    }
  }
  free(jobs);
  if (!rt->output.buf && spec->tied_embeddings) rt->output = rt->tok_embd;

  fprintf(stderr, "[ee-%s-%s] uploaded %d tensors (%.2f MiB, %d slabs) to %s in %.1f ms\n",
          spec->name, spec->backend_name ? spec->backend_name : "vulkan", nj,
          (double)rt->vram_weights_bytes / (1024.0 * 1024.0), rt->n_slabs,
          rt->device_name, llb_vk_now_ms() - t_up);

  int skip_kv = (ctx_cap < 0);
  int req_ctx = (ctx_cap == -1) ? 4096 : (ctx_cap < -1 ? -ctx_cap : ctx_cap);
  rt->ctx_cap = req_ctx > 0 ? req_ctx : 4096;
  if (hp->n_ctx > 0 && rt->ctx_cap > hp->n_ctx) rt->ctx_cap = hp->n_ctx;
  for (int il = 0; il < hp->n_layer; il++) {
    LlbVkLayer* L = &rt->layers[il];
    if (skip_kv) {
      L->kv_cap = 0;
      if (llb_vk_alloc_dev_buf(rt, 16ull, &L->kv_k, err, err_cap) != 0) return -1;
      if (llb_vk_alloc_dev_buf(rt, 16ull, &L->kv_v, err, err_cap) != 0) return -1;
    } else {
      int swa_cap = L->is_swa ? llb_vk_next_pow2(hp->sliding_window + LLB_VK_M_MAX) : rt->ctx_cap;
      L->kv_cap = (L->is_swa && swa_cap < rt->ctx_cap) ? swa_cap : rt->ctx_cap;
      uint64_t kv_b = (uint64_t)L->kv_cap * (uint64_t)hp->n_head_kv * (uint64_t)hp->head_dim * 2ull;
      if (llb_vk_alloc_dev_buf(rt, kv_b, &L->kv_k, err, err_cap) != 0) return -1;
      if (llb_vk_alloc_dev_buf(rt, kv_b, &L->kv_v, err, err_cap) != 0) return -1;
      rt->vram_kv_bytes += 2ull * kv_b;
    }
  }

  uint64_t D = (uint64_t)hp->n_embd, V = (uint64_t)hp->n_vocab;
  uint64_t NQ = (uint64_t)hp->n_head * (uint64_t)hp->head_dim;
  uint64_t NKV = (uint64_t)hp->n_head_kv * (uint64_t)hp->head_dim;
  uint64_t FF = (uint64_t)(hp->n_ff > 0 ? hp->n_ff : rt->expert_ffn_dim);
  #define VK_ALLOC(b, sz) do { if (llb_vk_alloc_dev_buf(rt, (sz), &(b), err, err_cap) != 0) return -1; } while (0)
  VK_ALLOC(rt->d_tok,      LLB_VK_M_MAX * 4ull);
  VK_ALLOC(rt->d_emb_tmp,  LLB_VK_M_MAX * D * 4ull);
  VK_ALLOC(rt->d_res,      LLB_VK_M_MAX * D * 4ull);
  VK_ALLOC(rt->d_x,        LLB_VK_M_MAX * D * 4ull);
  VK_ALLOC(rt->d_q,        LLB_VK_M_MAX * NQ * 4ull);
  VK_ALLOC(rt->d_k,        LLB_VK_M_MAX * NKV * 4ull);
  VK_ALLOC(rt->d_v,        LLB_VK_M_MAX * NKV * 4ull);
  VK_ALLOC(rt->d_gate,     spec->attn_out_gate ? (LLB_VK_M_MAX * NQ * 4ull) : 16ull);
  VK_ALLOC(rt->d_attn_out, LLB_VK_M_MAX * NQ * 4ull);
  VK_ALLOC(rt->d_sub_out,  LLB_VK_M_MAX * D * 4ull);
  if (rt->n_experts > 0) {
    uint64_t E = (uint64_t)rt->n_experts, KU = (uint64_t)rt->n_experts_used, EF = (uint64_t)rt->expert_ffn_dim;
    VK_ALLOC(rt->d_router,  LLB_VK_M_MAX * E * 4ull);
    VK_ALLOC(rt->d_moe_ids, LLB_VK_M_MAX * KU * 4ull);
    VK_ALLOC(rt->d_moe_wts, LLB_VK_M_MAX * KU * 4ull);
    VK_ALLOC(rt->d_moe_h,   LLB_VK_M_MAX * KU * EF * 4ull);
    if (rt->shared_expert_ffn_dim > 0) {
      uint64_t SF = (uint64_t)rt->shared_expert_ffn_dim;
      VK_ALLOC(rt->d_shexp_g,   LLB_VK_M_MAX * SF * 4ull);
      VK_ALLOC(rt->d_shexp_u,   LLB_VK_M_MAX * SF * 4ull);
      VK_ALLOC(rt->d_shexp_h,   LLB_VK_M_MAX * SF * 4ull);
      VK_ALLOC(rt->d_shexp_out, LLB_VK_M_MAX * D * 4ull);
    }
  } else {
    VK_ALLOC(rt->d_ffn_g, LLB_VK_M_MAX * FF * 4ull);
    VK_ALLOC(rt->d_ffn_u, LLB_VK_M_MAX * FF * 4ull);
    VK_ALLOC(rt->d_ffn_h, LLB_VK_M_MAX * FF * 4ull);
  }
  VK_ALLOC(rt->d_logits,   V * 4ull);
  VK_ALLOC(rt->d_next_tok, 16ull);
  VK_ALLOC(rt->d_next_val, 16ull);
  VK_ALLOC(rt->d_dummy,    16ull);
  #undef VK_ALLOC
  if (llb_vk_r5_init(rt, err, err_cap) != 0) return -1;
  return 0;
}

static inline int llb_vk_init(LlbVkRuntime* rt, const LlbVkArchSpec* spec,
                              const LlbScheduleSpec* sched, const char* gguf_path,
                              int ctx_cap, const char* vk_device_pref, int enable_profile,
                              char* err, size_t err_cap) {
  return llb_vk_init_r5(rt, spec, sched, NULL, gguf_path, ctx_cap, vk_device_pref, enable_profile, err, err_cap);
}

static inline void llb_vk_reset(LlbVkRuntime* rt) {
  rt->pos = 0;
  if (rt->r8.inited) llb_vk_r8_reset(rt);
}

// ---- Full Dense + MoE Vulkan Compute Forward Pass ---------------------------
static inline int llb_vk_forward_chunk(LlbVkRuntime* rt, const int32_t* toks, int M,
                                       int32_t* out_tok, float* out_logits,
                                       int is_decode_prof, char* err, size_t cap) {
  if (rt->r8.inited) {
    return llb_vk_r8_forward_chunk(rt, toks, M, out_tok, out_logits, is_decode_prof, err, cap);
  }
  if (rt->gplan.vk_decode_mode > 0 || rt->gplan.vk_prefill_mode > 0 || rt->gplan.vk_desc_mode > 0) {
    int r5_rc = llb_vk_r5_forward_chunk(rt, toks, M, out_tok, out_logits, is_decode_prof, err, cap);
    if (r5_rc < 0) return -1;
    if (r5_rc > 0) return 0;
  }
  if (M <= 0 || M > LLB_VK_M_MAX) { snprintf(err, cap, "invalid chunk M=%d", M); return -1; }
  if (rt->pos + M > rt->ctx_cap) { snprintf(err, cap, "ctx overflow pos=%d M=%d cap=%d", rt->pos, M, rt->ctx_cap); return -1; }
  const LlbVkArchSpec* sp = &rt->spec;
  const LlbCgHParams* hp = &rt->meta.hp;
  uint32_t D = (uint32_t)hp->n_embd, FF = (uint32_t)hp->n_ff;
  uint32_t H = (uint32_t)hp->n_head, NKV_H = (uint32_t)hp->n_head_kv, HD = (uint32_t)hp->head_dim;
  uint32_t NQ = H * HD, NKV = NKV_H * HD, V = (uint32_t)hp->n_vocab;
  uint32_t wg = (uint32_t)(rt->sched.vk_workgroup_x > 0 ? rt->sched.vk_workgroup_x : 128);
  uint32_t sg = (uint32_t)(rt->sched.vk_subgroup_size > 0 ? rt->sched.vk_subgroup_size : 32);
  uint32_t rpw = (wg >= sg) ? (wg / sg) : 1u;

  for (int i = 0; i < M; i++) {
    if (toks[i] < 0 || toks[i] >= (int)V) {
      snprintf(err, cap, "token id out of range: %d (vocab=%u)", toks[i], V); return -1;
    }
  }
  if (llb_vk_upload_raw(rt, rt->d_tok.buf, 0, toks, (uint64_t)M * 4ull, err, cap) != 0) return -1;

  rt->active_stages = rt->profile_enabled ? (is_decode_prof ? &rt->prof_decode : &rt->prof_prefill) : NULL;
  if (llb_vk_cmd_begin(rt, err, cap) != 0) return -1;

  // 1. Embedding lookup (+ optional weightless embed_norm)
  {
    LlbVkStageSpan s = llb_vk_stage_begin(rt, LLB_VK_STG_EMBED, err, cap);
    LlbVkBuf* dst = sp->embed_norm ? &rt->d_emb_tmp : &rt->d_res;
    VkDescriptorBufferInfo b[3] = { llb_vk_tinfo(&rt->tok_embd, &rt->d_dummy), llb_vk_binfo(&rt->d_tok), llb_vk_binfo(dst) };
    LlbVkPC pc; memset(&pc, 0, sizeof pc);
    pc.u0 = (uint32_t)M; pc.u1 = D; pc.u2 = V; pc.u3 = rt->tok_embd.ty;
    pc.f0 = sp->embed_scale_sqrtd ? sqrtf((float)D) : 1.0f;
    if (llb_vk_dispatch(rt, LLB_VKP_EMBED, b, 3u, &pc, (D + wg - 1u) / wg, (uint32_t)M, 1u, err, cap) != 0) return -1;
    if (sp->embed_norm) {
      VkDescriptorBufferInfo b2[3] = { llb_vk_binfo(&rt->d_emb_tmp), llb_vk_binfo(&rt->d_dummy), llb_vk_binfo(&rt->d_res) };
      LlbVkPC pc2; memset(&pc2, 0, sizeof pc2);
      pc2.u0 = (uint32_t)M; pc2.u1 = D; pc2.u2 = 0u; pc2.f0 = hp->rms_eps;
      if (llb_vk_dispatch(rt, LLB_VKP_RMSNORM, b2, 3u, &pc2, (uint32_t)M, 1u, 1u, err, cap) != 0) return -1;
    }
    llb_vk_stage_end(rt, s, err, cap);
  }

  // 2. Layer 0 pre-attention norm
  {
    LlbVkStageSpan s = llb_vk_stage_begin(rt, LLB_VK_STG_NORM, err, cap);
    VkDescriptorBufferInfo b[3] = { llb_vk_binfo(&rt->d_res), llb_vk_tinfo(&rt->layers[0].attn_norm, &rt->d_dummy), llb_vk_binfo(&rt->d_x) };
    LlbVkPC pc; memset(&pc, 0, sizeof pc);
    pc.u0 = (uint32_t)M; pc.u1 = D; pc.u2 = 1u; pc.f0 = hp->rms_eps;
    if (llb_vk_dispatch(rt, LLB_VKP_RMSNORM, b, 3u, &pc, (uint32_t)M, 1u, 1u, err, cap) != 0) return -1;
    llb_vk_stage_end(rt, s, err, cap);
  }

  // 3. Transformer layers
  for (int il = 0; il < hp->n_layer; il++) {
    LlbVkLayer* L = &rt->layers[il];

    // 3a. QKV (+ optional gate + QKV bias)
    {
      LlbVkStageSpan s = llb_vk_stage_begin(rt, LLB_VK_STG_QKV, err, cap);
      if (llb_vk_linear(rt, &L->wq, &rt->d_x, &rt->d_q, (uint32_t)M, NQ,  D, 0u, err, cap) != 0) return -1;
      if (llb_vk_linear(rt, &L->wk, &rt->d_x, &rt->d_k, (uint32_t)M, NKV, D, 0u, err, cap) != 0) return -1;
      if (llb_vk_linear(rt, &L->wv, &rt->d_x, &rt->d_v, (uint32_t)M, NKV, D, 0u, err, cap) != 0) return -1;
      if (sp->attn_out_gate) {
        if (llb_vk_linear(rt, &L->wgate, &rt->d_x, &rt->d_gate, (uint32_t)M, NQ, D, 0u, err, cap) != 0) return -1;
      }
      if (sp->qkv_bias) {
        LlbVkTensor* bs[3] = { &L->bq, &L->bk, &L->bv };
        LlbVkBuf*    ds[3] = { &rt->d_q, &rt->d_k, &rt->d_v };
        uint32_t     ns[3] = { NQ, NKV, NKV };
        for (int bi = 0; bi < 3; bi++) {
          if (!bs[bi]->buf) continue;
          VkDescriptorBufferInfo b[5] = {
            llb_vk_binfo(&rt->d_dummy), llb_vk_tinfo(bs[bi], &rt->d_dummy),
            llb_vk_binfo(ds[bi]), llb_vk_binfo(&rt->d_dummy), llb_vk_binfo(&rt->d_dummy)
          };
          LlbVkPC pc; memset(&pc, 0, sizeof pc);
          pc.u0 = (uint32_t)M; pc.u1 = ns[bi]; pc.u2 = 2u; // mode 2 = add_bias
          if (llb_vk_dispatch(rt, LLB_VKP_RES_NORM, b, 5u, &pc, (ns[bi] + wg - 1u) / wg, (uint32_t)M, 1u, err, cap) != 0) return -1;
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
      if (llb_vk_dispatch(rt, LLB_VKP_QK_NORM_ROPE_KV, b, 7u, &pc, H + NKV_H, (uint32_t)M, 1u, err, cap) != 0) return -1;
      llb_vk_stage_end(rt, s, err, cap);
    }

    // 3c. Causal + Optional SWA GQA Attention + Optional Sigmoid Gate
    {
      LlbVkStageSpan s = llb_vk_stage_begin(rt, LLB_VK_STG_ATTN, err, cap);
      VkDescriptorBufferInfo b[5] = {
        llb_vk_binfo(&rt->d_q), llb_vk_binfo(&L->kv_k), llb_vk_binfo(&L->kv_v),
        llb_vk_binfo(&rt->d_gate), llb_vk_binfo(&rt->d_attn_out)
      };
      LlbVkPC pc; memset(&pc, 0, sizeof pc);
      pc.u0 = (uint32_t)M; pc.u1 = (uint32_t)rt->pos; pc.u2 = H; pc.u3 = NKV_H;
      pc.u4 = HD; pc.u5 = (uint32_t)hp->sliding_window; pc.u6 = (uint32_t)L->kv_cap;
      pc.u7 = (uint32_t)L->is_swa; pc.u8 = (uint32_t)sp->attn_out_gate;
      if (llb_vk_dispatch(rt, LLB_VKP_ATTN_CAUSAL, b, 5u, &pc, H, (uint32_t)M, 1u, err, cap) != 0) return -1;
      llb_vk_stage_end(rt, s, err, cap);
    }

    // 3d. O Projection
    {
      LlbVkStageSpan s = llb_vk_stage_begin(rt, LLB_VK_STG_WO, err, cap);
      if (llb_vk_linear(rt, &L->wo, &rt->d_attn_out, &rt->d_sub_out, (uint32_t)M, D, NQ, 0u, err, cap) != 0) return -1;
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
      if (llb_vk_dispatch(rt, LLB_VKP_RES_NORM, b, 5u, &pc, (uint32_t)M, 1u, 1u, err, cap) != 0) return -1;
      llb_vk_stage_end(rt, s, err, cap);
    }

    // 3f. Dense FFN or MoE FFN
    {
      LlbVkStageSpan s = llb_vk_stage_begin(rt, LLB_VK_STG_FFN, err, cap);
      if (L->is_moe) {
        uint32_t E = (uint32_t)rt->n_experts, KU = (uint32_t)rt->n_experts_used, EF = (uint32_t)rt->expert_ffn_dim;
        if (llb_vk_linear(rt, &L->ffn_gate_inp, &rt->d_x, &rt->d_router, (uint32_t)M, E, D, 0u, err, cap) != 0) return -1;
        {
          VkDescriptorBufferInfo b[3] = { llb_vk_binfo(&rt->d_router), llb_vk_binfo(&rt->d_moe_ids), llb_vk_binfo(&rt->d_moe_wts) };
          LlbVkPC pc; memset(&pc, 0, sizeof pc);
          pc.u0 = (uint32_t)M; pc.u1 = E; pc.u2 = KU;
          pc.u3 = (uint32_t)rt->moe_gating_func; pc.u4 = (uint32_t)sp->moe_norm_topk_prob;
          pc.f0 = rt->expert_weights_scale;
          if (llb_vk_dispatch(rt, LLB_VKP_MOE_ROUTER_TOPK, b, 3u, &pc, (uint32_t)M, 1u, 1u, err, cap) != 0) return -1;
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
          if (llb_vk_dispatch(rt, LLB_VKP_MOE_GU_ACT, b, 5u, &pc, (EF + rpw - 1u) / rpw, (uint32_t)M * KU, 1u, err, cap) != 0) return -1;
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
          if (llb_vk_dispatch(rt, LLB_VKP_MOE_DOWN_ACCUM, b, 5u, &pc, (D + rpw - 1u) / rpw, (uint32_t)M, 1u, err, cap) != 0) return -1;
        }
        if (L->has_shexp) {
          uint32_t SF = (uint32_t)rt->shared_expert_ffn_dim;
          if (llb_vk_linear(rt, &L->shexp_gate, &rt->d_x, &rt->d_shexp_g, (uint32_t)M, SF, D, 0u, err, cap) != 0) return -1;
          if (llb_vk_linear(rt, &L->shexp_up,   &rt->d_x, &rt->d_shexp_u, (uint32_t)M, SF, D, 0u, err, cap) != 0) return -1;
          {
            VkDescriptorBufferInfo b[3] = { llb_vk_binfo(&rt->d_shexp_g), llb_vk_binfo(&rt->d_shexp_u), llb_vk_binfo(&rt->d_shexp_h) };
            LlbVkPC pc; memset(&pc, 0, sizeof pc);
            pc.u0 = (uint32_t)M * SF; pc.u1 = (uint32_t)sp->ffn_act;
            if (llb_vk_dispatch(rt, LLB_VKP_FFN_ACT, b, 3u, &pc, (pc.u0 + wg - 1u) / wg, 1u, 1u, err, cap) != 0) return -1;
          }
          if (llb_vk_linear(rt, &L->shexp_down, &rt->d_shexp_h, &rt->d_shexp_out, (uint32_t)M, D, SF, 0u, err, cap) != 0) return -1;
          {
            VkDescriptorBufferInfo b[5] = {
              llb_vk_binfo(&rt->d_shexp_out), llb_vk_tinfo(&L->shexp_gate_inp, &rt->d_dummy),
              llb_vk_binfo(&rt->d_sub_out), llb_vk_binfo(&rt->d_x), llb_vk_binfo(&rt->d_dummy)
            };
            LlbVkPC pc; memset(&pc, 0, sizeof pc);
            pc.u0 = (uint32_t)M; pc.u1 = D; pc.u2 = 3u; // mode 3 = shared expert gated add
            pc.u3 = (L->shexp_gate_inp.buf != VK_NULL_HANDLE) ? 1u : 0u;
            if (llb_vk_dispatch(rt, LLB_VKP_RES_NORM, b, 5u, &pc, (uint32_t)M, 1u, 1u, err, cap) != 0) return -1;
          }
        }
      } else {
        if (llb_vk_linear(rt, &L->ffn_gate, &rt->d_x, &rt->d_ffn_g, (uint32_t)M, FF, D, 0u, err, cap) != 0) return -1;
        if (llb_vk_linear(rt, &L->ffn_up,   &rt->d_x, &rt->d_ffn_u, (uint32_t)M, FF, D, 0u, err, cap) != 0) return -1;
        {
          VkDescriptorBufferInfo b[3] = { llb_vk_binfo(&rt->d_ffn_g), llb_vk_binfo(&rt->d_ffn_u), llb_vk_binfo(&rt->d_ffn_h) };
          LlbVkPC pc; memset(&pc, 0, sizeof pc);
          pc.u0 = (uint32_t)M * FF; pc.u1 = (uint32_t)sp->ffn_act;
          if (llb_vk_dispatch(rt, LLB_VKP_FFN_ACT, b, 3u, &pc, (pc.u0 + wg - 1u) / wg, 1u, 1u, err, cap) != 0) return -1;
        }
        if (llb_vk_linear(rt, &L->ffn_down, &rt->d_ffn_h, &rt->d_sub_out, (uint32_t)M, D, FF, 0u, err, cap) != 0) return -1;
      }
      llb_vk_stage_end(rt, s, err, cap);
    }

    // 3g. Residual Add (+ optional post_ffw_norm) + Next Layer Pre-Attn Norm (or output_norm)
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
      if (llb_vk_dispatch(rt, LLB_VKP_RES_NORM, b, 5u, &pc, (uint32_t)M, 1u, 1u, err, cap) != 0) return -1;
      llb_vk_stage_end(rt, s, err, cap);
    }
  }

  // 4. LM Head on last token (M - 1) + logit_scale + softcap + deterministic argmax
  {
    LlbVkStageSpan s = llb_vk_stage_begin(rt, LLB_VK_STG_LM_HEAD, err, cap);
    if (llb_vk_linear(rt, &rt->output, &rt->d_x, &rt->d_logits, 1u, V, D, (uint32_t)(M - 1), err, cap) != 0) return -1;
    VkDescriptorBufferInfo b[3] = { llb_vk_binfo(&rt->d_logits), llb_vk_binfo(&rt->d_next_tok), llb_vk_binfo(&rt->d_next_val) };
    LlbVkPC pc; memset(&pc, 0, sizeof pc);
    pc.u0 = V;
    pc.f0 = sp->has_logit_scale ? hp->logit_scale : 1.0f;
    pc.f1 = sp->has_softcap ? hp->final_logit_softcapping : 0.0f;
    if (llb_vk_dispatch(rt, LLB_VKP_ARGMAX, b, 3u, &pc, 1u, 1u, 1u, err, cap) != 0) return -1;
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
  return 0;
}

static inline int llb_vk_prefill(LlbVkRuntime* rt, const int32_t* ids, int n,
                                 int32_t* out_tok, float* out_logits, char* err, size_t cap) {
  int off = 0;
  while (off < n) {
    int take = (n - off) > LLB_VK_M_MAX ? LLB_VK_M_MAX : (n - off);
    int last = (off + take == n);
    if (llb_vk_forward_chunk(rt, ids + off, take, last ? out_tok : NULL, last ? out_logits : NULL, 0, err, cap) != 0)
      return -1;
    off += take;
  }
  return 0;
}

// ---- Profile JSON Writer (matches Step 0 #73 + #76 required schema) ---------
static inline void llb_vk_json_str(FILE* f, const char* s) {
  fputc('"', f);
  if (s) {
    for (; *s; s++) {
      unsigned char c = (unsigned char)*s;
      if (c == '"' || c == '\\') { fputc('\\', f); fputc((int)c, f); }
      else if (c == '\n') fputs("\\n", f);
      else if (c == '\r') fputs("\\r", f);
      else if (c == '\t') fputs("\\t", f);
      else if (c < 0x20u) fprintf(f, "\\u%04x", (unsigned)c);
      else fputc((int)c, f);
    }
  }
  fputc('"', f);
}

static inline void llb_vk_write_stages(FILE* f, const LlbVkStages* s) {
  fprintf(f, "{\"embed\":%.4f,\"qkv\":%.4f,\"qk_rope\":%.4f,\"attn\":%.4f,"
             "\"wo\":%.4f,\"ffn_or_moe\":%.4f,\"norm_res\":%.4f,\"lm_head\":%.4f}",
          s->embed, s->qkv, s->qk_rope, s->attn, s->wo, s->ffn_or_moe, s->norm_res, s->lm_head);
}

static inline void llb_vk_write_profile(const LlbVkRuntime* rt, const char* path,
                                        int M_prefill, int M_decode,
                                        double pp_ms, double tg_ms) {
  if (!path || !*path) return;
  char tmp_path[1088];
  int use_tmp = (snprintf(tmp_path, sizeof tmp_path, "%s.tmp.%ld", path, (long)getpid()) > 0 &&
                 strlen(tmp_path) < sizeof(tmp_path) - 1u);
  FILE* f = fopen(use_tmp ? tmp_path : path, "wb");
  if (!f && use_tmp) { use_tmp = 0; f = fopen(path, "wb"); }
  if (!f) return;
  LlbVkStages tot = {
    rt->prof_prefill.embed      + rt->prof_decode.embed,
    rt->prof_prefill.qkv        + rt->prof_decode.qkv,
    rt->prof_prefill.qk_rope    + rt->prof_decode.qk_rope,
    rt->prof_prefill.attn       + rt->prof_decode.attn,
    rt->prof_prefill.wo         + rt->prof_decode.wo,
    rt->prof_prefill.ffn_or_moe + rt->prof_decode.ffn_or_moe,
    rt->prof_prefill.norm_res   + rt->prof_decode.norm_res,
    rt->prof_prefill.lm_head    + rt->prof_decode.lm_head,
  };
  double pp_tps = (pp_ms > 0.0 && M_prefill > 0) ? ((double)M_prefill * 1000.0 / pp_ms) : 0.0;
  double tg_tps = (tg_ms > 0.0 && M_decode > 0)  ? ((double)M_decode  * 1000.0 / tg_ms) : 0.0;
  const char* q4k_var = llb_cg_q4k_tile_name(rt->sched.q4k_tile_variant);

  fputs("{\n  \"backend\": ", f);
  llb_vk_json_str(f, rt->spec.backend_name ? rt->spec.backend_name : "vulkan");
  fputs(",\n  \"device_name\": ", f);
  llb_vk_json_str(f, rt->device_name);
  fputs(",\n  \"model_name\": ", f);
  llb_vk_json_str(f, rt->spec.name);
  fprintf(f, ",\n  \"M_prefill\": %d,\n  \"M_decode\": %d,\n", M_prefill, M_decode);
  fprintf(f, "  \"pp_ms\": %.4f,\n  \"tg_ms\": %.4f,\n", pp_ms, tg_ms);
  fprintf(f, "  \"pp_tok_s\": %.4f,\n  \"tg_tok_s\": %.4f,\n", pp_tps, tg_tps);
  fprintf(f, "  \"total_ms\": %.4f,\n  \"graph_enabled\": false,\n", pp_ms + tg_ms);
  fputs("  \"stages_ms\": ", f);           llb_vk_write_stages(f, &tot);
  fputs(",\n  \"stages_prefill_ms\": ", f); llb_vk_write_stages(f, &rt->prof_prefill);
  fputs(",\n  \"stages_decode_ms\": ", f);  llb_vk_write_stages(f, &rt->prof_decode);
  fprintf(f, ",\n  \"schedule\": {"
             "\"q4k_imma_min_m\":%d,\"q4k_imma_128_min_m\":%d,\"q4k_tile_variant\":\"%s\","
             "\"q8_imma_min_m\":%d,\"q6k_imma_min_m\":%d,\"attn_prefill_tiled_min_m\":%d,"
             "\"flash_decode_split_k\":%d,\"use_m1_fused_qkv\":%s,\"use_m1_fused_ffn\":%s,"
             "\"cpu_tile_n\":%d,\"vk_workgroup_x\":%d,\"vk_subgroup_size\":%d},"
             "\n  \"graph_plan\": {"
             "\"moe_prefill_mode\":%d,\"moe_decode_mode\":%d,\"imma_pipeline_mode\":%d,"
             "\"q6k_imma_mode\":%d,\"attn_prefill_mode\":%d,\"qkv_prefill_fusion\":%d,"
             "\"qkv_m1_mixed_fusion\":%d,\"rope_fast_f32\":%d,\"metal_decode_mode\":%d,"
             "\"metal_prefill_mode\":%d,\"vk_decode_mode\":%d,\"vk_prefill_mode\":%d,"
             "\"vk_desc_mode\":%d}\n}\n",
          rt->sched.q4k_imma_min_m, rt->sched.q4k_imma_128_min_m, q4k_var,
          rt->sched.q8_imma_min_m, rt->sched.q6k_imma_min_m, rt->sched.attn_prefill_tiled_min_m,
          rt->sched.flash_decode_split_k,
          rt->sched.use_m1_fused_qkv ? "true" : "false",
          rt->sched.use_m1_fused_ffn ? "true" : "false",
          rt->sched.cpu_tile_n, rt->sched.vk_workgroup_x, rt->sched.vk_subgroup_size,
          rt->gplan.moe_prefill_mode, rt->gplan.moe_decode_mode, rt->gplan.imma_pipeline_mode,
          rt->gplan.q6k_imma_mode, rt->gplan.attn_prefill_mode, rt->gplan.qkv_prefill_fusion,
          rt->gplan.qkv_m1_mixed_fusion, rt->gplan.rope_fast_f32, rt->gplan.metal_decode_mode,
          rt->gplan.metal_prefill_mode, rt->gplan.vk_decode_mode, rt->gplan.vk_prefill_mode,
          rt->gplan.vk_desc_mode);
  fflush(f);
  fclose(f);
  if (use_tmp && rename(tmp_path, path) != 0) unlink(tmp_path);
}

// ---- Universal Vulkan CLI Entrypoint ----------------------------------------
static inline int llb_vk_run_cli_r5(int argc, char** argv, const LlbVkArchSpec* spec,
                                    const LlbScheduleSpec* sched, const LlbGraphPlanSpec* gplan) {
  const char* gguf_path = getenv("LLB_GGUF");
  const char* prompt = NULL;
  const char* raw_tokens = NULL;
  const char* logits_out = NULL;
  const char* decode_logits_out = NULL;
  const char* profile_out = NULL;
  const char* vk_device_pref = NULL;
  int max_tokens = 64, ctx_cap = 4096, bench_pp = 0, bench_tg = 0;
  int raw_prompt = 0, chat_mode = 0;

  LlbGraphPlanSpec gp_eff = gplan ? *gplan : (LlbGraphPlanSpec)LLB_GRAPH_PLAN_DEFAULT;
  const char* bname = spec->backend_name ? spec->backend_name : "vulkan";
  if (llb_euq_apply_cli_overrides(argc, argv, &gp_eff, NULL) != 0) {
    fprintf(stderr, "[ee-%s-%s] invalid --euq / --euq-group option\n", spec->name, bname);
    return 2;
  }

  for (int i = 1; i < argc; i++) {
    if ((!strcmp(argv[i], "-m") || !strcmp(argv[i], "--model")) && i + 1 < argc) gguf_path = argv[++i];
    else if ((!strcmp(argv[i], "-p") || !strcmp(argv[i], "--prompt")) && i + 1 < argc) prompt = argv[++i];
    else if (!strcmp(argv[i], "--raw-tokens") && i + 1 < argc) raw_tokens = argv[++i];
    else if (!strcmp(argv[i], "--logits-out") && i + 1 < argc) logits_out = argv[++i];
    else if (!strcmp(argv[i], "--decode-logits-out") && i + 1 < argc) decode_logits_out = argv[++i];
    else if (!strcmp(argv[i], "--profile-out") && i + 1 < argc) profile_out = argv[++i];
    else if (!strcmp(argv[i], "--vk-device") && i + 1 < argc) vk_device_pref = argv[++i];
    else if (!strcmp(argv[i], "--euq") && i + 1 < argc) i++;
    else if (!strcmp(argv[i], "--euq-group") && i + 1 < argc) i++;
    else if (!strcmp(argv[i], "--euq-keep-lmhead")) { /* handled above */ }
    else if (!strcmp(argv[i], "--euq-save") && i + 1 < argc) i++;
    else if (!strcmp(argv[i], "--euq-load") && i + 1 < argc) i++;
    else if ((!strcmp(argv[i], "-n") || !strcmp(argv[i], "--max-tokens")) && i + 1 < argc) max_tokens = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) ctx_cap = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--bench-pp") && i + 1 < argc) bench_pp = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--bench-tg") && i + 1 < argc) bench_tg = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--exact") || !strcmp(argv[i], "--no-graph")) { /* CLI parity */ }
    else if (!strcmp(argv[i], "--raw")) raw_prompt = 1;
    else if (!strcmp(argv[i], "--chat")) chat_mode = 1;
    else if (argv[i][0] != '-' && strstr(argv[i], ".gguf") != NULL) gguf_path = argv[i];
  }
  if (!gguf_path) {
    fprintf(stderr, "usage: llb-%s-%s -m <model.gguf> [--vk-device cpu|gpu] [--euq off|h4|lm4|q3h|q25h|mix12g] [--euq-save out.eukc | --euq-load in.eukc] [-p <prompt> | --raw-tokens 1,2,3] [-n 64] [--bench-pp 128 --bench-tg 64] [--profile-out p.json]\n",
            spec->name, bname);
    return 2;
  }

  LlbVkRuntime* rt = (LlbVkRuntime*)calloc(1, sizeof(LlbVkRuntime));
  if (!rt) { fprintf(stderr, "oom runtime\n"); return 1; }
  char err[512] = {0};
  if (llb_vk_init_r5(rt, spec, sched, &gp_eff, gguf_path, ctx_cap, vk_device_pref, profile_out != NULL, err, sizeof err) != 0) {
    fprintf(stderr, "[ee-%s-%s] init error: %s\n", spec->name, bname, err);
    llb_vk_free(rt); free(rt); return 1;
  }
  const LlbCgHParams* hp = &rt->meta.hp;
  fprintf(stderr, "[ee-%s-%s] device='%s' arch=%s L=%d D=%d FF=%d H=%d KV=%d HD=%d E=%d/%d V=%d wg=%d sg=%d\n",
          spec->name, bname, rt->device_name, hp->arch,
          hp->n_layer, hp->n_embd, hp->n_ff, hp->n_head, hp->n_head_kv, hp->head_dim,
          rt->n_experts_used, rt->n_experts, hp->n_vocab, rt->sched.vk_workgroup_x, rt->sched.vk_subgroup_size);

  if (bench_pp > 0 || bench_tg > 0) {
    int pp = bench_pp > 0 ? bench_pp : 128, tg = bench_tg > 0 ? bench_tg : 64;
    int32_t* ptoks = (int32_t*)malloc((size_t)pp * sizeof(int32_t));
    if (!ptoks) { llb_vk_free(rt); free(rt); return 1; }
    for (int i = 0; i < pp; i++) {
      ptoks[i] = (i == 0 && hp->bos_token_id >= 0 && hp->bos_token_id < hp->n_vocab)
                     ? hp->bos_token_id
                     : ((100 + (i % 1000)) % hp->n_vocab);
    }
    int32_t tok = 0;
    rt->profile_enabled = 0;
    llb_vk_reset(rt);
    if (llb_vk_prefill(rt, ptoks, 1, &tok, NULL, err, sizeof err) != 0) {
      fprintf(stderr, "warmup err: %s\n", err); free(ptoks); llb_vk_free(rt); free(rt); return 1;
    }
    llb_vk_reset(rt);
    memset(&rt->prof_prefill, 0, sizeof rt->prof_prefill);
    memset(&rt->prof_decode, 0, sizeof rt->prof_decode);
    rt->profile_enabled = (profile_out != NULL);
    double t0 = llb_vk_now_ms();
    if (llb_vk_prefill(rt, ptoks, pp, &tok, NULL, err, sizeof err) != 0) {
      fprintf(stderr, "pp err: %s\n", err); free(ptoks); llb_vk_free(rt); free(rt); return 1;
    }
    double pp_ms = llb_vk_now_ms() - t0;
    double t1 = llb_vk_now_ms();
    for (int i = 0; i < tg; i++) {
      if (llb_vk_forward_chunk(rt, &tok, 1, &tok, NULL, 1, err, sizeof err) != 0) {
        fprintf(stderr, "tg err: %s\n", err); free(ptoks); llb_vk_free(rt); free(rt); return 1;
      }
    }
    double tg_ms = llb_vk_now_ms() - t1;
    if (profile_out) llb_vk_write_profile(rt, profile_out, pp, tg, pp_ms, tg_ms);
    printf("{\"backend\":\"%s\",\"device\":\"%s\",\"model\":\"%s\",\"pp_tokens\":%d,\"pp_ms\":%.2f,\"pp_tok_s\":%.2f,\"tg_tokens\":%d,\"tg_ms\":%.2f,\"tg_tok_s\":%.2f,\"wg\":%d,\"sg\":%d}\n",
           bname, rt->device_name, spec->name, pp, pp_ms, pp_ms > 0 ? (double)pp * 1000.0 / pp_ms : 0.0,
           tg, tg_ms, tg_ms > 0 ? (double)tg * 1000.0 / tg_ms : 0.0,
           rt->sched.vk_workgroup_x, rt->sched.vk_subgroup_size);
    free(ptoks); llb_vk_free(rt); free(rt); return 0;
  }

  int32_t* pids = (int32_t*)malloc(65536 * sizeof(int32_t));
  if (!pids) { llb_vk_free(rt); free(rt); return 1; }
  int pn = 0;
  if (raw_tokens) {
    const char* s = raw_tokens;
    while (*s && pn < 65535) {
      while (*s == ',' || *s == ' ') s++;
      if (!*s) break;
      char* end = NULL; long v = strtol(s, &end, 10);
      if (end == s) break;
      pids[pn++] = (int32_t)v; s = end;
    }
  } else {
    const char* ptext = prompt ? prompt : "What is 2 + 2?";
    int enc_rc = 0;
    if (chat_mode && spec->chat_prefix && spec->chat_suffix) {
      size_t sz = strlen(spec->chat_prefix) + strlen(ptext) + strlen(spec->chat_suffix) + 16;
      char* full = (char*)malloc(sz);
      if (!full) { free(pids); llb_vk_free(rt); free(rt); return 1; }
      snprintf(full, sz, "%s%s%s", spec->chat_prefix, ptext, spec->chat_suffix);
      enc_rc = llb_cg_tok_encode(&rt->meta, full, 1, pids, 65535);
      free(full);
      if (enc_rc >= 0) pn = enc_rc;
    } else {
      if (hp->add_bos_token && hp->bos_token_id >= 0 && !raw_prompt) pids[pn++] = hp->bos_token_id;
      enc_rc = llb_cg_tok_encode(&rt->meta, ptext, 1, pids + pn, 65535 - pn);
      if (enc_rc >= 0) pn += enc_rc;
    }
    if (enc_rc == -2) {
      fprintf(stderr, "[ee-%s-%s] error: SentencePiece --prompt unsupported; pass --raw-tokens\n", spec->name, bname);
      free(pids); llb_vk_free(rt); free(rt); return 1;
    }
    if (enc_rc < 0) {
      fprintf(stderr, "[ee-%s-%s] error: prompt exceeds max token buffer\n", spec->name, bname);
      free(pids); llb_vk_free(rt); free(rt); return 1;
    }
  }
  if (pn <= 0) {
    fprintf(stderr, "[ee-%s-%s] error: empty prompt (0 tokens)\n", spec->name, bname);
    free(pids); llb_vk_free(rt); free(rt); return 1;
  }

  rt->profile_enabled = (profile_out != NULL);
  float* h_lg = logits_out ? (float*)malloc((size_t)hp->n_vocab * sizeof(float)) : NULL;
  float* h_dec_lg = decode_logits_out ? (float*)malloc((size_t)hp->n_vocab * sizeof(float)) : NULL;
  int32_t next_tok = 0;
  double t0 = llb_vk_now_ms();
  if (llb_vk_prefill(rt, pids, pn, &next_tok, h_lg, err, sizeof err) != 0) {
    fprintf(stderr, "[ee-%s-%s] prefill error: %s\n", spec->name, bname, err);
    free(h_dec_lg); free(h_lg); free(pids); llb_vk_free(rt); free(rt); return 1;
  }
  double pp_ms = llb_vk_now_ms() - t0;
  if (logits_out && h_lg) {
    FILE* lf = fopen(logits_out, "wb");
    if (lf) { fwrite(h_lg, sizeof(float), (size_t)hp->n_vocab, lf); fclose(lf); }
  }

  int32_t* gen = (int32_t*)malloc((size_t)(max_tokens + 4) * sizeof(int32_t));
  int gn = 0, dec_steps = 0, wrote_dec_lg = 0;
  double t_dec = llb_vk_now_ms();
  for (int step = 0; step < max_tokens; step++) {
    gen[gn++] = next_tok;
    if (rt->meta.tok.loaded) {
      if (llb_cg_tok_is_eog(&rt->meta.tok, next_tok)) break;
      char piece[512] = {0};
      int pl = llb_cg_tok_piece(&rt->meta.tok, next_tok, piece, sizeof piece);
      if (pl > 0) { fwrite(piece, 1, (size_t)pl, stdout); fflush(stdout); }
    }
    if ((step + 1 >= max_tokens && (!decode_logits_out || wrote_dec_lg)) || rt->pos >= rt->ctx_cap) break;
    int32_t nxt = 0;
    float* want_lg = (step == 0 && decode_logits_out && !wrote_dec_lg) ? h_dec_lg : NULL;
    if (llb_vk_forward_chunk(rt, &next_tok, 1, &nxt, want_lg, 1, err, sizeof err) != 0) {
      fprintf(stderr, "\ndecode err: %s\n", err); break;
    }
    dec_steps++;
    if (want_lg) {
      FILE* df = fopen(decode_logits_out, "wb");
      if (df) { fwrite(h_dec_lg, sizeof(float), (size_t)hp->n_vocab, df); fclose(df); }
      wrote_dec_lg = 1;
    }
    next_tok = nxt;
    if (step + 1 >= max_tokens) break;
  }
  if (decode_logits_out && !wrote_dec_lg && h_dec_lg && rt->pos < rt->ctx_cap) {
    int32_t nxt = 0;
    if (llb_vk_forward_chunk(rt, &next_tok, 1, &nxt, h_dec_lg, 1, err, sizeof err) == 0) {
      dec_steps++;
      FILE* df = fopen(decode_logits_out, "wb");
      if (df) { fwrite(h_dec_lg, sizeof(float), (size_t)hp->n_vocab, df); fclose(df); }
      wrote_dec_lg = 1;
    }
  }
  double dec_ms = llb_vk_now_ms() - t_dec;
  if (profile_out) llb_vk_write_profile(rt, profile_out, pn, dec_steps, pp_ms, dec_ms);
  fputc('\n', stdout);
  fprintf(stderr, "[ee-%s-%s] gen_ids(%d):", spec->name, bname, gn);
  for (int i = 0; i < gn && i < 32; i++) fprintf(stderr, " %d", gen[i]);
  fprintf(stderr, "\n[ee-%s-%s] timing: prefill=%d tok in %.1f ms (%.1f tok/s), decode=%d tok in %.1f ms (%.1f tok/s)\n",
          spec->name, bname, pn, pp_ms, pp_ms > 0 ? (double)pn * 1000.0 / pp_ms : 0.0,
          dec_steps, dec_ms, (dec_steps > 0 && dec_ms > 0) ? (double)dec_steps * 1000.0 / dec_ms : 0.0);

  free(gen); free(h_dec_lg); free(h_lg); free(pids);
  llb_vk_free(rt); free(rt);
  return 0;
}

static inline int llb_vk_run_cli_ex(int argc, char** argv, const LlbVkArchSpec* spec,
                                    const LlbScheduleSpec* sched) {
  return llb_vk_run_cli_r5(argc, argv, spec, sched, NULL);
}

static inline int llb_vk_run_cli(int argc, char** argv, const LlbVkArchSpec* spec) {
  return llb_vk_run_cli_r5(argc, argv, spec, NULL, NULL);
}

#endif // LLB_COMMON_VK_H
