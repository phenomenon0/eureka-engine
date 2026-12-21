// backends/vulkan/llb_gemma4_vulkan.c — Native Cross-Vendor Vulkan 1.3 (BDA + DP4A + CoopMat)
// Gemma-4-26B-A4B (`gemma4`) Runtime inside Eureka's unified `engine_vulkan` binary.
// Features:
//  - Zero descriptor sets: 100% Vulkan 1.2/1.3 Buffer Device Address (64-bit GPU pointers in <=96B push constants)
//  - Subgroup-size-agnostic SPIR-V 1.6 shaders (NVIDIA RTX wave32, AMD RDNA, Intel Xe, Mesa Lavapipe wave8)
//  - Hardware DP4A (`dotPacked4x8EXT`) for Q5_K, Q6K_SPLIT, Q8_SPLIT, Q5_1 + optional VK_KHR_cooperative_matrix
//    FP16->FP32 TensorCore prefill GEMM + full `--exact` FP32 mode
//  - Exact Gemma-4 5:1 Hybrid Attention (SWA hd=256 ring=1024 + Full hd=512 V=K, proportional rope_freqs, scale=1.0)
//  - Pure-FP32 MoE Top-8 router (`ffn_gate_inp.scale` + `ffn_down_exps.scale`) + Shared GeGLU MLP + Routed 128E MoE
//  - Bounded <=32 MiB streaming GGUF loader (`posix_fadvise DONTNEED`, zero host OOM on 18 GiB models)
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <vulkan/vulkan.h>
#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "llb_gemma4_vulkan.h"
#include "generated/llb_gemma4_vk_spv.h"
#include "../../host/llb_gemma4_fmt.h"
#include "../../host/llb_ee_dispatch_v2.h"
#include "../../tools/clef3/json.h"

#define G4_VK_MAX_SLABS   192
#define G4_VK_SLAB_BYTES  (256ull << 20)
#define G4_VK_STAGE_BYTES (32ull << 20)
#define G4_VK_M_MAX       64
#define G4_VK_MAX_SPLIT_K 16

enum {
  G4P_EMBED_SCALE = 0,
  G4P_QUANT_Q8_1,
  G4P_RMSNORM_Q8,
  G4P_POST_ATTN_PREP,
  G4P_POST_FFN_COMB,
  G4P_QKV_NORM_ROPE,
  G4P_GEGLU_MUL,
  G4P_SOFTCAP_F32,
  G4P_ARGMAX_PART,
  G4P_ARGMAX_MERGE,
  G4P_INC_POS,
  G4P_LIN_Q8_GEN,
  G4P_LIN_Q8_Q5_1,
  G4P_LIN_Q8_Q8_0,
  G4P_LIN_Q8_Q5_K,
  G4P_LIN_Q8_Q6_K,
  G4P_LIN_Q8_Q8_SPLIT,
  G4P_LIN_Q8_Q6K_SPLIT,
  G4P_QKV_PROJ_M1,
  G4P_LM_Q6KS_ARGMAX_M1,
  G4P_LIN_F32,
  G4P_FLASH_DECODE,
  G4P_FLASH_REDUCE_Q8,
  G4P_FLASH_PREFILL,
  G4P_ROUTER_F32,
  G4P_ROUTER_TOPK8,
  G4P_SHEXP_GU_Q8,
  G4P_MOE_GU_Q8,
  G4P_MOE_DN_Q8,
  G4P_MOE_GU_F32,
  G4P_MOE_DN_F32,
  G4P_CORE_COUNT,
  G4P_CM_Q5_1 = G4P_CORE_COUNT,
  G4P_CM_Q5_K,
  G4P_CM_Q6_K,
  G4P_CM_Q8_SPLIT,
  G4P_CM_Q6K_SPLIT,
  G4P_COUNT
};

typedef struct {
  VkBuffer        buf;
  VkDeviceMemory  mem;
  VkDeviceAddress bda;
  uint64_t        cap;
  uint64_t        used;
} G4VkSlab;

typedef struct {
  VkDeviceAddress bda;
  VkBuffer        buf;
  uint64_t        off;
  uint64_t        bytes;
} G4VkAlloc;

typedef struct {
  G4VkAlloc alloc;
  uint32_t  ty;
  uint64_t  ne[4];
  uint64_t  stride0; // per-expert byte stride for 3D MoE tensors
} G4VkTensor;

typedef struct {
  int        is_swa;
  int        n_kv;
  int        head_dim;
  int        kv_cap;
  int        kv_cap_mask;
  G4VkTensor attn_norm;
  G4VkTensor wq, wk, wv, wo;
  G4VkTensor attn_q_norm, attn_k_norm;
  G4VkTensor post_attn_norm;
  G4VkTensor ffn_norm;
  G4VkTensor ffn_gate, ffn_up, ffn_down;
  G4VkTensor post_ffw_norm_1;
  G4VkTensor pre_ffw_norm_2;
  G4VkTensor ffn_gate_inp, ffn_gate_inp_scale;
  G4VkTensor ffn_gate_up_exps, ffn_down_exps, ffn_down_exps_scale;
  G4VkTensor post_ffw_norm_2;
  G4VkTensor post_ffw_norm;
  G4VkTensor layer_out_scale;
  G4VkAlloc  kv_k, kv_v;
  G4VkAlloc  prep_ptrs_fast;  // u64[8] for post_attn_prep_ffn (Q8 only)
  G4VkAlloc  prep_ptrs_both;  // u64[8] for post_attn_prep_ffn (F32 + Q8 for CoopMat prefill)
  G4VkAlloc  prep_ptrs_exact; // u64[8] for post_attn_prep_ffn (F32 only)
} G4VkLayer;

typedef struct {
  VkInstance       inst;
  VkPhysicalDevice phys;
  VkDevice         dev;
  uint32_t         qfam;
  VkQueue          queue;
  VkCommandPool    cmd_pool;
  VkCommandBuffer  cmd;
  VkFence          fence;
  VkPipelineLayout layout;
  VkPipelineCache  pcache;
  VkPipeline       pipes[G4P_COUNT];

  char             dev_name[256];
  uint32_t         api_ver;
  uint32_t         subgroup_size;
  uint64_t         vram_total;
  VkPhysicalDeviceMemoryProperties mem_props;
  int              has_dp4a;
  int              has_coopmat;
  int              cmd_open;

  G4VkSlab         slabs[G4_VK_MAX_SLABS];
  int              n_slabs;

  VkBuffer         stage_buf;
  VkDeviceMemory   stage_mem;
  void*            stage_ptr;
  uint64_t         stage_cap;
} G4VkCtx;

typedef struct {
  G4ModelMeta meta;
  G4VkCtx     vk;
  G4VkTensor  tok_embd;
  G4VkTensor  output_norm;
  G4VkLayer   layers[G4_MAX_LAYERS];
  G4VkAlloc   d_rope_inv_swa;
  G4VkAlloc   d_rope_inv_full;

  // Scratch buffers
  G4VkAlloc   d_ids, d_pos;
  G4VkAlloc   d_x, d_x_norm, d_x_q8;
  G4VkAlloc   d_q, d_k, d_v, d_attn_out;
  G4VkAlloc   d_part_o, d_part_ml;
  G4VkAlloc   d_o_proj, d_res_attn;
  G4VkAlloc   d_mlp_f32, d_mlp_q8, d_moe_f32, d_moe_q8;
  G4VkAlloc   d_router_in, d_router_log, d_top_ids, d_top_w;
  G4VkAlloc   d_sh_gate, d_sh_up, d_sh_act_q8, d_mlp_out;
  G4VkAlloc   d_moe_act_f32, d_moe_act_q8, d_moe_out;
  G4VkAlloc   d_logits, d_part_v, d_part_i, d_argmax_id, d_argmax_val;

  int         ctx_cap;
  int         m_max;
  int         pos;
  int         exact_mode;
  int         use_coopmat;
} G4VkRuntime;

// ---- Push Constant Structs (all <= 96 bytes <= 128B Vulkan min!) ------------
typedef struct {
  uint64_t p0, p1, p2, p3, p4, p5, p6, p7;
  uint32_t u0, u1, u2, u3, u4, u5;
  float    f0, f1;
} G4PcOps;

typedef struct {
  uint64_t w_ptr, xq_ptr, y_ptr;
  uint32_t ty, M, N, K, bm;
} G4PcLinQ8;

typedef struct {
  uint64_t wq_ptr, wk_ptr, wv_ptr, xq_ptr, q_ptr, k_ptr, v_ptr;
  uint32_t ty_q, ty_k, ty_v, n_q, n_k, n_v, K;
} G4PcQkvM1;

typedef struct {
  uint64_t w_ptr, xq_ptr, part_v, part_i;
  uint32_t V, K;
} G4PcLmArgmax;

typedef struct {
  uint64_t w_ptr, x_ptr, y_ptr;
  uint32_t ty, M, N, K;
} G4PcLinF32;

typedef struct {
  uint64_t w_ptr, x_ptr, y_ptr;
  uint32_t M, N, K;
} G4PcCoopMat;

typedef struct {
  uint64_t p0, p1, p2, p3, p4;
  uint32_t u0, u1, u2, u3, u4, u5, u6;
} G4PcAttn;

typedef struct {
  uint64_t p0, p1, p2, p3, p4, p5;
  uint32_t u0, u1, u2, u3, u4, u5;
} G4PcMoe;

static volatile sig_atomic_t g_g4_vk_cancel = 0;
static void g4_vk_on_sigusr1(int sig) { (void)sig; g_g4_vk_cancel = 1; }

static double g4_vk_now_ms(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec * 1000.0 + (double)t.tv_nsec * 1e-6;
}

static int g4_vk_strcasestr_has(const char* hay, const char* needle) {
  if (!hay || !needle || !*needle) return 0;
  size_t nl = strlen(needle);
  for (const char* p = hay; *p; p++) {
    size_t k = 0;
    while (k < nl && p[k] && tolower((unsigned char)p[k]) == tolower((unsigned char)needle[k])) k++;
    if (k == nl) return 1;
  }
  return 0;
}

static uint32_t g4_vk_find_mem(const G4VkCtx* vk, uint32_t bits, VkMemoryPropertyFlags req, VkMemoryPropertyFlags pref) {
  for (uint32_t i = 0; i < vk->mem_props.memoryTypeCount; i++) {
    if ((bits & (1u << i)) && ((vk->mem_props.memoryTypes[i].propertyFlags & (req | pref)) == (req | pref))) return i;
  }
  for (uint32_t i = 0; i < vk->mem_props.memoryTypeCount; i++) {
    if ((bits & (1u << i)) && ((vk->mem_props.memoryTypes[i].propertyFlags & req) == req)) return i;
  }
  return UINT32_MAX;
}

static int g4_vk_create_buf(G4VkCtx* vk, uint64_t size, VkBufferUsageFlags usage,
                            VkMemoryPropertyFlags req, VkMemoryPropertyFlags pref,
                            VkBuffer* out_buf, VkDeviceMemory* out_mem, VkDeviceAddress* out_bda) {
  if (size < 64) size = 64;
  VkBufferCreateInfo bci = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
  bci.size = size;
  bci.usage = usage;
  bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  if (vkCreateBuffer(vk->dev, &bci, NULL, out_buf) != VK_SUCCESS) return -1;

  VkMemoryRequirements mr;
  vkGetBufferMemoryRequirements(vk->dev, *out_buf, &mr);
  uint32_t mt = g4_vk_find_mem(vk, mr.memoryTypeBits, req, pref);
  if (mt == UINT32_MAX) { vkDestroyBuffer(vk->dev, *out_buf, NULL); *out_buf = VK_NULL_HANDLE; return -1; }

  VkMemoryAllocateFlagsInfo afi = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO };
  afi.flags = (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) ? VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT : 0;
  VkMemoryAllocateInfo mai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
  mai.pNext = afi.flags ? &afi : NULL;
  mai.allocationSize = mr.size;
  mai.memoryTypeIndex = mt;
  if (vkAllocateMemory(vk->dev, &mai, NULL, out_mem) != VK_SUCCESS) {
    vkDestroyBuffer(vk->dev, *out_buf, NULL); *out_buf = VK_NULL_HANDLE; return -1;
  }
  if (vkBindBufferMemory(vk->dev, *out_buf, *out_mem, 0) != VK_SUCCESS) {
    vkFreeMemory(vk->dev, *out_mem, NULL); vkDestroyBuffer(vk->dev, *out_buf, NULL);
    *out_buf = VK_NULL_HANDLE; *out_mem = VK_NULL_HANDLE; return -1;
  }
  if (out_bda) {
    VkBufferDeviceAddressInfo bdi = { .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO };
    bdi.buffer = *out_buf;
    *out_bda = vkGetBufferDeviceAddress(vk->dev, &bdi);
  }
  return 0;
}

static int g4_vk_alloc_dev(G4VkCtx* vk, uint64_t bytes, G4VkAlloc* out) {
  memset(out, 0, sizeof *out);
  if (bytes < 16) bytes = 16;
  uint64_t aligned = (bytes + 255ull) & ~255ull;
  if (aligned < (64ull << 20)) {
    for (int i = 0; i < vk->n_slabs; i++) {
      if (vk->slabs[i].used + aligned <= vk->slabs[i].cap) {
        out->buf = vk->slabs[i].buf;
        out->off = vk->slabs[i].used;
        out->bda = vk->slabs[i].bda + out->off;
        out->bytes = bytes;
        vk->slabs[i].used += aligned;
        return 0;
      }
    }
  }
  if (vk->n_slabs >= G4_VK_MAX_SLABS) return -1;
  uint64_t slab_sz = (aligned >= (64ull << 20)) ? aligned : G4_VK_SLAB_BYTES;
  G4VkSlab* s = &vk->slabs[vk->n_slabs];
  VkBufferUsageFlags u = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                         VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
  if (g4_vk_create_buf(vk, slab_sz, u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &s->buf, &s->mem, &s->bda) != 0) {
    if (slab_sz > aligned && g4_vk_create_buf(vk, aligned, u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &s->buf, &s->mem, &s->bda) == 0) {
      slab_sz = aligned;
    } else {
      return -1;
    }
  }
  s->cap = slab_sz;
  s->used = aligned;
  vk->n_slabs++;
  out->buf = s->buf;
  out->off = 0;
  out->bda = s->bda;
  out->bytes = bytes;
  return 0;
}

static void g4_vk_cmd_begin(G4VkCtx* vk) {
  if (vk->cmd_open) return;
  vkResetCommandBuffer(vk->cmd, 0);
  VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  vkBeginCommandBuffer(vk->cmd, &bi);
  vk->cmd_open = 1;
}

static void g4_vk_barrier(G4VkCtx* vk) {
  VkMemoryBarrier mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER };
  mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                     VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  vkCmdPipelineBarrier(vk->cmd,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
      0, 1, &mb, 0, NULL, 0, NULL);
}

static int g4_vk_submit_wait(G4VkCtx* vk) {
  if (!vk->cmd_open) return 0;
  if (vkEndCommandBuffer(vk->cmd) != VK_SUCCESS) return -1;
  vk->cmd_open = 0;
  vkResetFences(vk->dev, 1, &vk->fence);
  VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO };
  si.commandBufferCount = 1;
  si.pCommandBuffers = &vk->cmd;
  if (vkQueueSubmit(vk->queue, 1, &si, vk->fence) != VK_SUCCESS) return -1;
  if (vkWaitForFences(vk->dev, 1, &vk->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return -1;
  return 0;
}

static int g4_vk_upload_sync(G4VkCtx* vk, const G4VkAlloc* dst, uint64_t dst_extra, const void* src, uint64_t nbytes) {
  const uint8_t* p = (const uint8_t*)src;
  uint64_t done = 0;
  while (done < nbytes) {
    uint64_t ch = nbytes - done;
    if (ch > vk->stage_cap) ch = vk->stage_cap;
    memcpy(vk->stage_ptr, p + done, (size_t)ch);
    g4_vk_cmd_begin(vk);
    VkBufferCopy cp = { 0, dst->off + dst_extra + done, ch };
    vkCmdCopyBuffer(vk->cmd, vk->stage_buf, dst->buf, 1, &cp);
    if (g4_vk_submit_wait(vk) != 0) return -1;
    done += ch;
  }
  return 0;
}

static int g4_vk_download_sync(G4VkCtx* vk, void* dst, const G4VkAlloc* src, uint64_t src_extra, uint64_t nbytes) {
  uint8_t* p = (uint8_t*)dst;
  uint64_t done = 0;
  while (done < nbytes) {
    uint64_t ch = nbytes - done;
    if (ch > vk->stage_cap) ch = vk->stage_cap;
    g4_vk_cmd_begin(vk);
    VkBufferCopy cp = { src->off + src_extra + done, 0, ch };
    vkCmdCopyBuffer(vk->cmd, src->buf, vk->stage_buf, 1, &cp);
    if (g4_vk_submit_wait(vk) != 0) return -1;
    memcpy(p + done, vk->stage_ptr, (size_t)ch);
    done += ch;
  }
  return 0;
}

static void g4_vk_dispatch(G4VkCtx* vk, int pipe_idx, const void* pc, uint32_t pc_sz,
                           uint32_t gx, uint32_t gy, uint32_t gz) {
  if (gx == 0 || gy == 0 || gz == 0) return;
  vkCmdBindPipeline(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk->pipes[pipe_idx]);
  vkCmdPushConstants(vk->cmd, vk->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_sz, pc);
  vkCmdDispatch(vk->cmd, gx, gy, gz);
  g4_vk_barrier(vk);
}

static void g4_vk_free(G4VkCtx* vk) {
  if (!vk) return;
  if (vk->dev) vkDeviceWaitIdle(vk->dev);
  if (vk->stage_ptr && vk->stage_mem) { vkUnmapMemory(vk->dev, vk->stage_mem); vk->stage_ptr = NULL; }
  if (vk->stage_buf) { vkDestroyBuffer(vk->dev, vk->stage_buf, NULL); vk->stage_buf = VK_NULL_HANDLE; }
  if (vk->stage_mem) { vkFreeMemory(vk->dev, vk->stage_mem, NULL); vk->stage_mem = VK_NULL_HANDLE; }
  for (int i = 0; i < vk->n_slabs; i++) {
    if (vk->slabs[i].buf) vkDestroyBuffer(vk->dev, vk->slabs[i].buf, NULL);
    if (vk->slabs[i].mem) vkFreeMemory(vk->dev, vk->slabs[i].mem, NULL);
  }
  vk->n_slabs = 0;
  for (int i = 0; i < G4P_COUNT; i++) {
    if (vk->pipes[i]) { vkDestroyPipeline(vk->dev, vk->pipes[i], NULL); vk->pipes[i] = VK_NULL_HANDLE; }
  }
  if (vk->pcache)   { vkDestroyPipelineCache(vk->dev, vk->pcache, NULL); vk->pcache = VK_NULL_HANDLE; }
  if (vk->layout)   { vkDestroyPipelineLayout(vk->dev, vk->layout, NULL); vk->layout = VK_NULL_HANDLE; }
  if (vk->fence)    { vkDestroyFence(vk->dev, vk->fence, NULL); vk->fence = VK_NULL_HANDLE; }
  if (vk->cmd_pool) { vkDestroyCommandPool(vk->dev, vk->cmd_pool, NULL); vk->cmd_pool = VK_NULL_HANDLE; }
  if (vk->dev)      { vkDestroyDevice(vk->dev, NULL); vk->dev = VK_NULL_HANDLE; }
  if (vk->inst)     { vkDestroyInstance(vk->inst, NULL); vk->inst = VK_NULL_HANDLE; }
}

static int g4_vk_init(G4VkCtx* vk, int allow_coopmat, char* err, size_t err_cap) {
  memset(vk, 0, sizeof *vk);
  VkApplicationInfo ai = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO };
  ai.pApplicationName = "eureka-gemma4-vulkan";
  ai.apiVersion = VK_API_VERSION_1_3;
  VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
  ici.pApplicationInfo = &ai;
  if (vkCreateInstance(&ici, NULL, &vk->inst) != VK_SUCCESS) {
    snprintf(err, err_cap, "vkCreateInstance(1.3) failed");
    return -1;
  }

  uint32_t ndev = 0;
  vkEnumeratePhysicalDevices(vk->inst, &ndev, NULL);
  if (ndev == 0) { snprintf(err, err_cap, "no Vulkan physical devices found"); g4_vk_free(vk); return -1; }
  VkPhysicalDevice devs[16];
  if (ndev > 16) ndev = 16;
  vkEnumeratePhysicalDevices(vk->inst, &ndev, devs);

  const char* want = getenv("LLB_VULKAN_DEVICE");
  if (!want || !*want) want = getenv("EC_VULKAN_DEVICE");
  int best = -1, best_score = -1;
  for (uint32_t i = 0; i < ndev; i++) {
    VkPhysicalDeviceProperties p;
    vkGetPhysicalDeviceProperties(devs[i], &p);
    if (want && *want && !g4_vk_strcasestr_has(p.deviceName, want)) continue;
    int sc = (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) ? 300 :
             (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) ? 200 : 100;
    if (p.apiVersion >= VK_API_VERSION_1_3) sc += 50;
    if (sc > best_score) { best_score = sc; best = (int)i; }
  }
  if (best < 0) { snprintf(err, err_cap, "no matching Vulkan device"); g4_vk_free(vk); return -1; }
  vk->phys = devs[best];

  VkPhysicalDeviceSubgroupProperties sgp = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES };
  VkPhysicalDeviceProperties2 p2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &sgp };
  vkGetPhysicalDeviceProperties2(vk->phys, &p2);
  snprintf(vk->dev_name, sizeof vk->dev_name, "%s", p2.properties.deviceName);
  vk->api_ver = p2.properties.apiVersion;
  vk->subgroup_size = sgp.subgroupSize ? sgp.subgroupSize : 32;
  vkGetPhysicalDeviceMemoryProperties(vk->phys, &vk->mem_props);
  for (uint32_t i = 0; i < vk->mem_props.memoryHeapCount; i++) {
    if (vk->mem_props.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
      vk->vram_total += vk->mem_props.memoryHeaps[i].size;
    }
  }

  int has_cm_ext = 0;
  uint32_t next = 0;
  vkEnumerateDeviceExtensionProperties(vk->phys, NULL, &next, NULL);
  VkExtensionProperties* exts = next ? (VkExtensionProperties*)malloc(next * sizeof(VkExtensionProperties)) : NULL;
  if (exts) {
    vkEnumerateDeviceExtensionProperties(vk->phys, NULL, &next, exts);
    for (uint32_t i = 0; i < next; i++) {
#ifdef VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME
      if (!strcmp(exts[i].extensionName, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME)) has_cm_ext = 1;
#endif
    }
    free(exts);
  }

#ifdef VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmf_q = {
    .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR
  };
#endif
  VkPhysicalDeviceVulkan13Features f13_q = {
    .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
#ifdef VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME
    .pNext = has_cm_ext ? &cmf_q : NULL
#endif
  };
  VkPhysicalDeviceVulkan12Features f12_q = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &f13_q };
  VkPhysicalDeviceFeatures2 f2_q = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f12_q };
  vkGetPhysicalDeviceFeatures2(vk->phys, &f2_q);
  if (!f12_q.bufferDeviceAddress || !f2_q.features.shaderInt64) {
    snprintf(err, err_cap, "Vulkan device '%.120s' lacks bufferDeviceAddress/shaderInt64", vk->dev_name);
    g4_vk_free(vk);
    return -1;
  }
  vk->has_dp4a = f13_q.shaderIntegerDotProduct ? 1 : 0;

#ifdef VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME
  if (allow_coopmat && has_cm_ext && cmf_q.cooperativeMatrix && vk->subgroup_size == 32u &&
      !(getenv("LLB_VK_NO_COOPMAT") && atoi(getenv("LLB_VK_NO_COOPMAT")) != 0)) {
    VkPhysicalDeviceCooperativeMatrixPropertiesKHR cmp = {
      .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR
    };
    VkPhysicalDeviceProperties2 cm_p2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &cmp };
    vkGetPhysicalDeviceProperties2(vk->phys, &cm_p2);
    PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR fn_cm =
      (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)vkGetInstanceProcAddr(
        vk->inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
    if (fn_cm && (cmp.cooperativeMatrixSupportedStages & VK_SHADER_STAGE_COMPUTE_BIT)) {
      uint32_t cnt = 0;
      if (fn_cm(vk->phys, &cnt, NULL) == VK_SUCCESS && cnt > 0) {
        VkCooperativeMatrixPropertiesKHR* props = (VkCooperativeMatrixPropertiesKHR*)calloc(cnt, sizeof(*props));
        if (props) {
          for (uint32_t j = 0; j < cnt; j++) props[j].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
          if (fn_cm(vk->phys, &cnt, props) == VK_SUCCESS) {
            for (uint32_t j = 0; j < cnt; j++) {
              if (props[j].MSize == 16u && props[j].NSize == 16u && props[j].KSize == 16u &&
                  props[j].AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                  props[j].BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                  props[j].CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                  props[j].ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                  props[j].scope == VK_SCOPE_SUBGROUP_KHR) {
                vk->has_coopmat = 1;
                break;
              }
            }
          }
          free(props);
        }
      }
    }
  }
#else
  (void)allow_coopmat;
#endif

  uint32_t nqf = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(vk->phys, &nqf, NULL);
  VkQueueFamilyProperties qfp[16];
  if (nqf > 16) nqf = 16;
  vkGetPhysicalDeviceQueueFamilyProperties(vk->phys, &nqf, qfp);
  vk->qfam = UINT32_MAX;
  for (uint32_t i = 0; i < nqf; i++) {
    if (qfp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { vk->qfam = i; break; }
  }
  if (vk->qfam == UINT32_MAX) { snprintf(err, err_cap, "no compute queue family"); g4_vk_free(vk); return -1; }

  float prio = 1.0f;
  VkDeviceQueueCreateInfo qci = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
  qci.queueFamilyIndex = vk->qfam;
  qci.queueCount = 1;
  qci.pQueuePriorities = &prio;

#ifdef VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmf = {
    .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
    .cooperativeMatrix = VK_TRUE
  };
#endif
  VkPhysicalDeviceVulkan13Features f13 = {
    .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES,
#ifdef VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME
    .pNext = vk->has_coopmat ? &cmf : NULL
#endif
  };
  f13.shaderIntegerDotProduct = f13_q.shaderIntegerDotProduct;
  VkPhysicalDeviceVulkan12Features f12 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &f13 };
  f12.bufferDeviceAddress = VK_TRUE;
  f12.shaderInt8 = f12_q.shaderInt8;
  f12.shaderFloat16 = f12_q.shaderFloat16;
  f12.storageBuffer8BitAccess = f12_q.storageBuffer8BitAccess;
  f12.vulkanMemoryModel = f12_q.vulkanMemoryModel;
  f12.vulkanMemoryModelDeviceScope = f12_q.vulkanMemoryModelDeviceScope;
  VkPhysicalDevice16BitStorageFeatures f16s = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES, .pNext = &f12 };
  f16s.storageBuffer16BitAccess = VK_TRUE;
  VkPhysicalDeviceFeatures2 f2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f16s };
  f2.features.shaderInt64 = VK_TRUE;
  f2.features.shaderInt16 = f2_q.features.shaderInt16;

  const char* dev_exts[2];
  uint32_t n_dev_exts = 0;
#ifdef VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME
  if (vk->has_coopmat) dev_exts[n_dev_exts++] = VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME;
#endif
  VkDeviceCreateInfo dci = { .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
  dci.pNext = &f2;
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &qci;
  dci.enabledExtensionCount = n_dev_exts;
  dci.ppEnabledExtensionNames = n_dev_exts ? dev_exts : NULL;
  if (vkCreateDevice(vk->phys, &dci, NULL, &vk->dev) != VK_SUCCESS) {
    snprintf(err, err_cap, "vkCreateDevice failed on '%.120s'", vk->dev_name);
    g4_vk_free(vk);
    return -1;
  }
  vkGetDeviceQueue(vk->dev, vk->qfam, 0, &vk->queue);

  VkCommandPoolCreateInfo cpci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
  cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  cpci.queueFamilyIndex = vk->qfam;
  if (vkCreateCommandPool(vk->dev, &cpci, NULL, &vk->cmd_pool) != VK_SUCCESS) {
    snprintf(err, err_cap, "vkCreateCommandPool failed"); g4_vk_free(vk); return -1;
  }
  VkCommandBufferAllocateInfo cbai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
  cbai.commandPool = vk->cmd_pool;
  cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cbai.commandBufferCount = 1;
  if (vkAllocateCommandBuffers(vk->dev, &cbai, &vk->cmd) != VK_SUCCESS) {
    snprintf(err, err_cap, "vkAllocateCommandBuffers failed"); g4_vk_free(vk); return -1;
  }
  VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
  if (vkCreateFence(vk->dev, &fci, NULL, &vk->fence) != VK_SUCCESS) {
    snprintf(err, err_cap, "vkCreateFence failed"); g4_vk_free(vk); return -1;
  }

  VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 128 };
  VkPipelineLayoutCreateInfo plci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
  plci.pushConstantRangeCount = 1;
  plci.pPushConstantRanges = &pcr;
  if (vkCreatePipelineLayout(vk->dev, &plci, NULL, &vk->layout) != VK_SUCCESS) {
    snprintf(err, err_cap, "vkCreatePipelineLayout failed"); g4_vk_free(vk); return -1;
  }

  VkPipelineCacheCreateInfo pcci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO };
  vkCreatePipelineCache(vk->dev, &pcci, NULL, &vk->pcache);

  static const struct { const uint32_t* spv; size_t bytes; const char* name; } spvs[G4P_COUNT] = {
    { g4_vk_spv_embed_scale,            sizeof g4_vk_spv_embed_scale,            "embed_scale" },
    { g4_vk_spv_quantize_q8_1,          sizeof g4_vk_spv_quantize_q8_1,          "quantize_q8_1" },
    { g4_vk_spv_rmsnorm_q8,             sizeof g4_vk_spv_rmsnorm_q8,             "rmsnorm_q8" },
    { g4_vk_spv_post_attn_prep_ffn,     sizeof g4_vk_spv_post_attn_prep_ffn,     "post_attn_prep_ffn" },
    { g4_vk_spv_post_ffn_combine_scale, sizeof g4_vk_spv_post_ffn_combine_scale, "post_ffn_combine_scale" },
    { g4_vk_spv_qkv_norm_rope_kv,       sizeof g4_vk_spv_qkv_norm_rope_kv,       "qkv_norm_rope_kv" },
    { g4_vk_spv_geglu_mul,              sizeof g4_vk_spv_geglu_mul,              "geglu_mul" },
    { g4_vk_spv_softcap_f32,            sizeof g4_vk_spv_softcap_f32,            "softcap_f32" },
    { g4_vk_spv_argmax_part,            sizeof g4_vk_spv_argmax_part,            "argmax_part" },
    { g4_vk_spv_argmax_merge,           sizeof g4_vk_spv_argmax_merge,           "argmax_merge" },
    { g4_vk_spv_inc_pos,                sizeof g4_vk_spv_inc_pos,                "inc_pos" },
    { g4_vk_spv_lin_q8_gen,             sizeof g4_vk_spv_lin_q8_gen,             "lin_q8_gen" },
    { g4_vk_spv_lin_q8_q5_1,            sizeof g4_vk_spv_lin_q8_q5_1,            "lin_q8_q5_1" },
    { g4_vk_spv_lin_q8_q8_0,            sizeof g4_vk_spv_lin_q8_q8_0,            "lin_q8_q8_0" },
    { g4_vk_spv_lin_q8_q5_k,            sizeof g4_vk_spv_lin_q8_q5_k,            "lin_q8_q5_k" },
    { g4_vk_spv_lin_q8_q6_k,            sizeof g4_vk_spv_lin_q8_q6_k,            "lin_q8_q6_k" },
    { g4_vk_spv_lin_q8_q8_split,        sizeof g4_vk_spv_lin_q8_q8_split,        "lin_q8_q8_split" },
    { g4_vk_spv_lin_q8_q6k_split,       sizeof g4_vk_spv_lin_q8_q6k_split,       "lin_q8_q6k_split" },
    { g4_vk_spv_qkv_proj_m1,            sizeof g4_vk_spv_qkv_proj_m1,            "qkv_proj_m1" },
    { g4_vk_spv_lm_q6ks_argmax_m1,      sizeof g4_vk_spv_lm_q6ks_argmax_m1,      "lm_q6ks_argmax_m1" },
    { g4_vk_spv_lin_f32,                sizeof g4_vk_spv_lin_f32,                "lin_f32" },
    { g4_vk_spv_flash_decode,           sizeof g4_vk_spv_flash_decode,           "flash_decode" },
    { g4_vk_spv_flash_reduce_q8,        sizeof g4_vk_spv_flash_reduce_q8,        "flash_reduce_q8" },
    { g4_vk_spv_flash_prefill,          sizeof g4_vk_spv_flash_prefill,          "flash_prefill" },
    { g4_vk_spv_router_f32,             sizeof g4_vk_spv_router_f32,             "router_f32" },
    { g4_vk_spv_router_topk8,           sizeof g4_vk_spv_router_topk8,           "router_topk8" },
    { g4_vk_spv_shexp_gu_geglu_q8,      sizeof g4_vk_spv_shexp_gu_geglu_q8,      "shexp_gu_geglu_q8" },
    { g4_vk_spv_moe_gu_geglu_q8,        sizeof g4_vk_spv_moe_gu_geglu_q8,        "moe_gu_geglu_q8" },
    { g4_vk_spv_moe_dn_reduce_q8,       sizeof g4_vk_spv_moe_dn_reduce_q8,       "moe_dn_reduce_q8" },
    { g4_vk_spv_moe_gu_geglu_f32,       sizeof g4_vk_spv_moe_gu_geglu_f32,       "moe_gu_geglu_f32" },
    { g4_vk_spv_moe_dn_reduce_f32,      sizeof g4_vk_spv_moe_dn_reduce_f32,      "moe_dn_reduce_f32" },
    { g4_vk_spv_cm_q5_1,                sizeof g4_vk_spv_cm_q5_1,                "cm_q5_1" },
    { g4_vk_spv_cm_q5_k,                sizeof g4_vk_spv_cm_q5_k,                "cm_q5_k" },
    { g4_vk_spv_cm_q6_k,                sizeof g4_vk_spv_cm_q6_k,                "cm_q6_k" },
    { g4_vk_spv_cm_q8_split,            sizeof g4_vk_spv_cm_q8_split,            "cm_q8_split" },
    { g4_vk_spv_cm_q6k_split,           sizeof g4_vk_spv_cm_q6k_split,           "cm_q6k_split" },
  };

  int n_pipes = vk->has_coopmat ? G4P_COUNT : G4P_CORE_COUNT;
  LlbEeDispatchV2 ee_d2;
  int ee_d2_active = 0;
  {
    const char* ee_dt = getenv(LLB_EE_D2_ENV_VAR);
    if (ee_dt && *ee_dt) {
      ee_d2_active = (llb_ee_d2_load(&ee_d2, ee_dt) == EE_D2_OK);
    }
  }
  for (int i = 0; i < n_pipes; i++) {
    if (ee_d2_active) {
      char slot_key[128];
      uint32_t* ov_words = NULL;
      size_t ov_nwords = 0u;
      snprintf(slot_key, sizeof slot_key, "gemma4_vulkan_spv:%s", spvs[i].name);
      if (llb_ee_d2_load_spv(&ee_d2, slot_key, &ov_words, &ov_nwords)) {
        VkShaderModuleCreateInfo ov_smci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
        ov_smci.codeSize = ov_nwords * sizeof(uint32_t);
        ov_smci.pCode = ov_words;
        VkShaderModule ov_sm = VK_NULL_HANDLE;
        VkPipeline ov_pipe = VK_NULL_HANDLE;
        if (vkCreateShaderModule(vk->dev, &ov_smci, NULL, &ov_sm) == VK_SUCCESS) {
          const char* ep = llb_ee_d2_slot_entry_point(&ee_d2, slot_key);
          VkComputePipelineCreateInfo ov_pci = { .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
          ov_pci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
          ov_pci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
          ov_pci.stage.module = ov_sm;
          ov_pci.stage.pName = (ep && *ep) ? ep : "main";
          ov_pci.layout = vk->layout;
          if (vkCreateComputePipelines(vk->dev, vk->pcache, 1, &ov_pci, NULL, &ov_pipe) != VK_SUCCESS) {
            ov_pipe = VK_NULL_HANDLE;
          }
          vkDestroyShaderModule(vk->dev, ov_sm, NULL);
        }
        free(ov_words);
        if (ov_pipe != VK_NULL_HANDLE) {
          vk->pipes[i] = ov_pipe;
          continue;
        }
      }
    }
    VkShaderModuleCreateInfo smci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    smci.codeSize = spvs[i].bytes;
    smci.pCode = spvs[i].spv;
    VkShaderModule sm = VK_NULL_HANDLE;
    if (vkCreateShaderModule(vk->dev, &smci, NULL, &sm) != VK_SUCCESS) {
      if (ee_d2_active) llb_ee_d2_destroy(&ee_d2);
      snprintf(err, err_cap, "vkCreateShaderModule(%s) failed", spvs[i].name);
      g4_vk_free(vk);
      return -1;
    }
    VkComputePipelineCreateInfo pci = { .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    pci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pci.stage.module = sm;
    pci.stage.pName = "main";
    pci.layout = vk->layout;
    VkResult pr = vkCreateComputePipelines(vk->dev, vk->pcache, 1, &pci, NULL, &vk->pipes[i]);
    vkDestroyShaderModule(vk->dev, sm, NULL);
    if (pr != VK_SUCCESS) {
      if (i >= G4P_CORE_COUNT) {
        vk->has_coopmat = 0;
        break;
      }
      if (ee_d2_active) llb_ee_d2_destroy(&ee_d2);
      snprintf(err, err_cap, "vkCreateComputePipelines(%s) failed (%d)", spvs[i].name, (int)pr);
      g4_vk_free(vk);
      return -1;
    }
  }
  if (ee_d2_active) llb_ee_d2_destroy(&ee_d2);

  vk->stage_cap = G4_VK_STAGE_BYTES;
  if (g4_vk_create_buf(vk, vk->stage_cap,
                       VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                       0, &vk->stage_buf, &vk->stage_mem, NULL) != 0) {
    snprintf(err, err_cap, "failed creating 32 MiB host staging buffer");
    g4_vk_free(vk);
    return -1;
  }
  if (vkMapMemory(vk->dev, vk->stage_mem, 0, vk->stage_cap, 0, &vk->stage_ptr) != VK_SUCCESS) {
    snprintf(err, err_cap, "vkMapMemory(stage) failed");
    g4_vk_free(vk);
    return -1;
  }
  return 0;
}

// ---- Streaming Host Repackers (16B-aligned Split Planes, Zero OOM!) ---------
static void g4_vk_repack_q8_split(const uint8_t* src, uint8_t* dst, uint64_t n_rows, uint64_t ne0) {
  uint64_t nb = ne0 >> 5;
  uint64_t src_rb = nb * 34ull;
  uint64_t dst_rb = ne0 + ((nb * 2ull + 15ull) & ~15ull);
  uint64_t pad = dst_rb - ne0 - nb * 2ull;
  for (uint64_t r = 0; r < n_rows; r++) {
    const uint8_t* s = src + r * src_rb;
    uint8_t* dq = dst + r * dst_rb;
    uint8_t* ds = dq + ne0;
    for (uint64_t b = 0; b < nb; b++) {
      const uint8_t* blk = s + b * 34ull;
      ds[b * 2 + 0] = blk[0];
      ds[b * 2 + 1] = blk[1];
      memcpy(dq + b * 32ull, blk + 2, 32);
    }
    if (pad > 0) memset(ds + nb * 2ull, 0, (size_t)pad);
  }
}

static void g4_vk_repack_q6k_split(const uint8_t* src, uint8_t* dst, uint64_t n_rows, uint64_t ne0) {
  uint64_t nsb = ne0 >> 8;
  uint64_t src_rb = nsb * 210ull;
  uint64_t dst_rb = nsb * 208ull + ((nsb * 2ull + 15ull) & ~15ull);
  uint64_t pad = dst_rb - nsb * 210ull;
  for (uint64_t r = 0; r < n_rows; r++) {
    const uint8_t* s = src + r * src_rb;
    uint8_t* d_ql = dst + r * dst_rb;
    uint8_t* d_qh = d_ql + nsb * 128ull;
    uint8_t* d_sc = d_qh + nsb * 64ull;
    uint8_t* d_d  = d_sc + nsb * 16ull;
    for (uint64_t sb = 0; sb < nsb; sb++) {
      const uint8_t* B = s + sb * 210ull;
      memcpy(d_ql + sb * 128ull, B +   0, 128);
      memcpy(d_qh + sb *  64ull, B + 128,  64);
      memcpy(d_sc + sb *  16ull, B + 192,  16);
      d_d[sb * 2 + 0] = B[208];
      d_d[sb * 2 + 1] = B[209];
    }
    if (pad > 0) memset(d_d + nsb * 2ull, 0, (size_t)pad);
  }
}

typedef struct {
  const G4GgufTensor* src;
  G4VkTensor*         dst;
  int                 allow_split;
} G4VkUploadJob;

static int g4_vk_cmp_job(const void* a, const void* b) {
  const G4VkUploadJob* x = (const G4VkUploadJob*)a;
  const G4VkUploadJob* y = (const G4VkUploadJob*)b;
  if (x->src->file_idx != y->src->file_idx) return (x->src->file_idx < y->src->file_idx) ? -1 : 1;
  if (x->src->abs_off != y->src->abs_off) return (x->src->abs_off < y->src->abs_off) ? -1 : 1;
  return 0;
}

static int g4_vk_upload_tensor(G4VkCtx* vk, const G4ModelMeta* meta, const G4GgufTensor* gt,
                               G4VkTensor* dst, int allow_split,
                               uint8_t* h_in, uint8_t* h_out, size_t h_cap) {
  memset(dst, 0, sizeof *dst);
  for (int i = 0; i < 4; i++) dst->ne[i] = gt->ne[i];
  uint32_t out_ty = gt->ty;
  if (allow_split && gt->nd >= 2) {
    if (gt->ty == G4_TY_Q8_0 && (gt->ne[0] & 31ull) == 0ull) out_ty = G4_TY_Q8_SPLIT;
    else if (gt->ty == G4_TY_Q6_K && (gt->ne[0] & 255ull) == 0ull) out_ty = G4_TY_Q6K_SPLIT;
  }
  dst->ty = out_ty;

  uint64_t ne0 = gt->ne[0];
  uint64_t n_rows = (gt->nd >= 2) ? gt->ne[1] : 1ull;
  uint64_t n_exp  = (gt->nd >= 3) ? gt->ne[2] : 1ull;
  uint64_t tot_rows = n_rows * n_exp;
  uint64_t src_rb = g4_row_bytes(gt->ty, ne0);
  uint64_t dst_rb = g4_row_bytes(out_ty, ne0);
  if (src_rb == 0 || dst_rb == 0) return -1;
  uint64_t tot_dst_bytes = (gt->nd >= 2) ? (tot_rows * dst_rb) : gt->bytes;
  dst->stride0 = n_rows * dst_rb;

  if (g4_vk_alloc_dev(vk, tot_dst_bytes, &dst->alloc) != 0) return -1;
  int fd = meta->fds[gt->file_idx];

  if (out_ty == gt->ty) {
    uint64_t off = 0;
    while (off < gt->bytes) {
      uint64_t ch = gt->bytes - off;
      if (ch > h_cap) ch = h_cap;
      if (g4_pread_exact(fd, h_in, (size_t)ch, gt->abs_off + off) != 0) return -1;
      if (g4_vk_upload_sync(vk, &dst->alloc, off, h_in, ch) != 0) return -1;
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
      (void)posix_fadvise(fd, (off_t)(gt->abs_off + off), (off_t)ch, POSIX_FADV_DONTNEED);
#endif
      off += ch;
    }
    return 0;
  }

  uint64_t max_rb = (src_rb > dst_rb) ? src_rb : dst_rb;
  if (max_rb == 0 || max_rb > h_cap) return -1;
  uint64_t batch_rows = h_cap / max_rb;
  uint64_t row_done = 0;
  while (row_done < tot_rows) {
    uint64_t take = tot_rows - row_done;
    if (take > batch_rows) take = batch_rows;
    uint64_t src_off = gt->abs_off + row_done * src_rb;
    uint64_t src_len = take * src_rb;
    uint64_t dst_off = row_done * dst_rb;
    uint64_t dst_len = take * dst_rb;
    if (g4_pread_exact(fd, h_in, (size_t)src_len, src_off) != 0) return -1;
    if (out_ty == G4_TY_Q8_SPLIT) g4_vk_repack_q8_split(h_in, h_out, take, ne0);
    else g4_vk_repack_q6k_split(h_in, h_out, take, ne0);
    if (g4_vk_upload_sync(vk, &dst->alloc, dst_off, h_out, dst_len) != 0) return -1;
#if defined(__linux__) && defined(POSIX_FADV_DONTNEED)
    (void)posix_fadvise(fd, (off_t)src_off, (off_t)src_len, POSIX_FADV_DONTNEED);
#endif
    row_done += take;
  }
  return 0;
}

static void g4_vk_rt_free(G4VkRuntime* rt) {
  if (!rt) return;
  g4_vk_free(&rt->vk);
  g4_model_close(&rt->meta);
  memset(rt, 0, sizeof *rt);
}

static int g4_vk_rt_init(G4VkRuntime* rt, const char* gguf_path, int ctx_cap,
                         int exact_mode, int allow_coopmat, char* err, size_t err_cap) {
  memset(rt, 0, sizeof *rt);
  rt->exact_mode = exact_mode;
  rt->m_max = G4_VK_M_MAX;
  double t0 = g4_vk_now_ms();

  if (g4_model_open(&rt->meta, gguf_path, err, err_cap) != 0) return -1;
  const G4HParams* hp = &rt->meta.hp;
  if (ctx_cap < 16) ctx_cap = 16;
  if (ctx_cap > hp->n_ctx) ctx_cap = hp->n_ctx;
  rt->ctx_cap = ctx_cap;
  if (rt->m_max > ctx_cap) rt->m_max = ctx_cap;

  if (g4_vk_init(&rt->vk, allow_coopmat, err, err_cap) != 0) {
    g4_vk_rt_free(rt);
    return -1;
  }
  rt->use_coopmat = (allow_coopmat && rt->vk.has_coopmat && !exact_mode) ? 1 : 0;

  enum { G4_MAX_JOBS = G4_MAX_LAYERS * 24 + 8 };
  G4VkUploadJob* jobs = (G4VkUploadJob*)calloc(G4_MAX_JOBS, sizeof(G4VkUploadJob));
  if (!jobs) { snprintf(err, err_cap, "oom job list"); g4_vk_rt_free(rt); return -1; }
  int n_jobs = 0;

  #define G4VK_ADD_REQ(TNAME, DST_PTR, ALLOW_SP) do { \
    const G4GgufTensor* _gt = g4_find_tensor(&rt->meta, (TNAME)); \
    if (!_gt) { free(jobs); snprintf(err, err_cap, "missing tensor: %s", (TNAME)); g4_vk_rt_free(rt); return -1; } \
    jobs[n_jobs].src = _gt; jobs[n_jobs].dst = (DST_PTR); jobs[n_jobs].allow_split = (ALLOW_SP); n_jobs++; \
  } while (0)
  #define G4VK_ADD_OPT(TNAME, DST_PTR, ALLOW_SP) do { \
    const G4GgufTensor* _gt = g4_find_tensor(&rt->meta, (TNAME)); \
    if (_gt) { jobs[n_jobs].src = _gt; jobs[n_jobs].dst = (DST_PTR); jobs[n_jobs].allow_split = (ALLOW_SP); n_jobs++; } \
  } while (0)

  G4VK_ADD_REQ("token_embd.weight", &rt->tok_embd, 1);
  G4VK_ADD_REQ("output_norm.weight", &rt->output_norm, 0);

  for (int i = 0; i < hp->n_layer; i++) {
    G4VkLayer* L = &rt->layers[i];
    L->is_swa   = hp->is_swa[i] ? 1 : 0;
    L->n_kv     = hp->n_head_kv[i];
    L->head_dim = L->is_swa ? hp->head_dim_swa : hp->head_dim_full;
    char nm[96];
    snprintf(nm, sizeof nm, "blk.%d.attn_norm.weight", i);          G4VK_ADD_REQ(nm, &L->attn_norm, 0);
    snprintf(nm, sizeof nm, "blk.%d.attn_q.weight", i);             G4VK_ADD_REQ(nm, &L->wq, 1);
    snprintf(nm, sizeof nm, "blk.%d.attn_k.weight", i);             G4VK_ADD_REQ(nm, &L->wk, 1);
    snprintf(nm, sizeof nm, "blk.%d.attn_v.weight", i);             G4VK_ADD_OPT(nm, &L->wv, 1);
    snprintf(nm, sizeof nm, "blk.%d.attn_output.weight", i);        G4VK_ADD_REQ(nm, &L->wo, 1);
    snprintf(nm, sizeof nm, "blk.%d.attn_q_norm.weight", i);        G4VK_ADD_REQ(nm, &L->attn_q_norm, 0);
    snprintf(nm, sizeof nm, "blk.%d.attn_k_norm.weight", i);        G4VK_ADD_REQ(nm, &L->attn_k_norm, 0);
    snprintf(nm, sizeof nm, "blk.%d.post_attention_norm.weight", i);G4VK_ADD_REQ(nm, &L->post_attn_norm, 0);
    snprintf(nm, sizeof nm, "blk.%d.ffn_norm.weight", i);           G4VK_ADD_REQ(nm, &L->ffn_norm, 0);
    snprintf(nm, sizeof nm, "blk.%d.ffn_gate.weight", i);           G4VK_ADD_REQ(nm, &L->ffn_gate, 1);
    snprintf(nm, sizeof nm, "blk.%d.ffn_up.weight", i);             G4VK_ADD_REQ(nm, &L->ffn_up, 1);
    snprintf(nm, sizeof nm, "blk.%d.ffn_down.weight", i);           G4VK_ADD_REQ(nm, &L->ffn_down, 1);
    snprintf(nm, sizeof nm, "blk.%d.post_ffw_norm_1.weight", i);    G4VK_ADD_REQ(nm, &L->post_ffw_norm_1, 0);
    snprintf(nm, sizeof nm, "blk.%d.pre_ffw_norm_2.weight", i);     G4VK_ADD_REQ(nm, &L->pre_ffw_norm_2, 0);
    snprintf(nm, sizeof nm, "blk.%d.ffn_gate_inp.weight", i);       G4VK_ADD_REQ(nm, &L->ffn_gate_inp, 0);
    snprintf(nm, sizeof nm, "blk.%d.ffn_gate_inp.scale", i);        G4VK_ADD_REQ(nm, &L->ffn_gate_inp_scale, 0);
    snprintf(nm, sizeof nm, "blk.%d.ffn_gate_up_exps.weight", i);   G4VK_ADD_REQ(nm, &L->ffn_gate_up_exps, 1);
    snprintf(nm, sizeof nm, "blk.%d.ffn_down_exps.weight", i);      G4VK_ADD_REQ(nm, &L->ffn_down_exps, 1);
    snprintf(nm, sizeof nm, "blk.%d.ffn_down_exps.scale", i);       G4VK_ADD_REQ(nm, &L->ffn_down_exps_scale, 0);
    snprintf(nm, sizeof nm, "blk.%d.post_ffw_norm_2.weight", i);    G4VK_ADD_REQ(nm, &L->post_ffw_norm_2, 0);
    snprintf(nm, sizeof nm, "blk.%d.post_ffw_norm.weight", i);      G4VK_ADD_REQ(nm, &L->post_ffw_norm, 0);
    snprintf(nm, sizeof nm, "blk.%d.layer_output_scale.weight", i); G4VK_ADD_OPT(nm, &L->layer_out_scale, 0);
  }
  #undef G4VK_ADD_REQ
  #undef G4VK_ADD_OPT

  qsort(jobs, (size_t)n_jobs, sizeof(G4VkUploadJob), g4_vk_cmp_job);

  // Precompute exact FP64 RoPE inverse frequencies (incorporating rope_freqs.weight!)
  {
    int rh_swa = hp->head_dim_swa / 2;
    int rh_ful = hp->head_dim_full / 2;
    float* h_swa = (float*)calloc((size_t)rh_swa, sizeof(float));
    float* h_ful = (float*)calloc((size_t)rh_ful, sizeof(float));
    float* rf_w  = (float*)malloc((size_t)rh_ful * sizeof(float));
    if (!h_swa || !h_ful || !rf_w) {
      free(jobs); free(h_swa); free(h_ful); free(rf_w);
      snprintf(err, err_cap, "oom rope tables"); g4_vk_rt_free(rt); return -1;
    }
    for (int p = 0; p < rh_ful; p++) rf_w[p] = 1.0f;
    const G4GgufTensor* rft = g4_find_tensor(&rt->meta, "rope_freqs.weight");
    if (rft && rft->ty == G4_TY_F32 && rft->bytes >= (uint64_t)rh_ful * 4ull) {
      if (g4_pread_exact(rt->meta.fds[rft->file_idx], rf_w, (size_t)rh_ful * 4, rft->abs_off) != 0) {
        free(jobs); free(h_swa); free(h_ful); free(rf_w);
        snprintf(err, err_cap, "failed reading rope_freqs.weight"); g4_vk_rt_free(rt); return -1;
      }
    }
    for (int p = 0; p < rh_swa; p++) {
      h_swa[p] = (float)pow((double)hp->rope_base_swa, -2.0 * (double)p / (double)hp->rope_dim_swa);
    }
    for (int p = 0; p < rh_ful; p++) {
      if (rf_w[p] >= 1.0e20f) h_ful[p] = 0.0f;
      else h_ful[p] = (float)(pow((double)hp->rope_base_full, -2.0 * (double)p / (double)hp->rope_dim_full) / (double)rf_w[p]);
    }
    int ok = (g4_vk_alloc_dev(&rt->vk, (uint64_t)rh_swa * 4ull, &rt->d_rope_inv_swa) == 0 &&
              g4_vk_alloc_dev(&rt->vk, (uint64_t)rh_ful * 4ull, &rt->d_rope_inv_full) == 0 &&
              g4_vk_upload_sync(&rt->vk, &rt->d_rope_inv_swa, 0, h_swa, (uint64_t)rh_swa * 4ull) == 0 &&
              g4_vk_upload_sync(&rt->vk, &rt->d_rope_inv_full, 0, h_ful, (uint64_t)rh_ful * 4ull) == 0);
    free(h_swa); free(h_ful); free(rf_w);
    if (!ok) { free(jobs); snprintf(err, err_cap, "failed uploading rope freqs"); g4_vk_rt_free(rt); return -1; }
  }

  // Bounded <= 16 MiB host repack buffers (Zero OOM on tight host RAM!)
  const size_t k_hcap = 16u << 20;
  uint8_t* h_in  = (uint8_t*)malloc(k_hcap);
  uint8_t* h_out = (uint8_t*)malloc(k_hcap);
  if (!h_in || !h_out) {
    free(jobs); free(h_in); free(h_out);
    snprintf(err, err_cap, "oom host staging"); g4_vk_rt_free(rt); return -1;
  }

  uint64_t tot_w = 0;
  for (int i = 0; i < n_jobs; i++) {
    if (g4_vk_upload_tensor(&rt->vk, &rt->meta, jobs[i].src, jobs[i].dst, jobs[i].allow_split,
                            h_in, h_out, k_hcap) != 0) {
      const char* bn = jobs[i].src->name;
      free(h_in); free(h_out); free(jobs);
      snprintf(err, err_cap, "failed uploading tensor %s to Vulkan VRAM", bn);
      g4_vk_rt_free(rt);
      return -1;
    }
    tot_w += jobs[i].dst->alloc.bytes;
  }
  free(h_in);
  free(h_out);
  free(jobs);

  // Allocate Hybrid FP16 KV Cache (SWA ring=1024, Full linear=ctx_cap)
  uint64_t tot_kv = 0;
  for (int i = 0; i < hp->n_layer; i++) {
    G4VkLayer* L = &rt->layers[i];
    if (L->is_swa) {
      int cap = 1;
      int want = (hp->sliding_window > 0 && hp->sliding_window < ctx_cap) ? hp->sliding_window : ctx_cap;
      while (cap < want) cap <<= 1;
      L->kv_cap = cap;
      L->kv_cap_mask = cap - 1;
    } else {
      L->kv_cap = ctx_cap;
      L->kv_cap_mask = 0;
    }
    uint64_t kv_bytes = (uint64_t)L->kv_cap * (uint64_t)L->n_kv * (uint64_t)L->head_dim * 2ull;
    if (g4_vk_alloc_dev(&rt->vk, kv_bytes, &L->kv_k) != 0 ||
        g4_vk_alloc_dev(&rt->vk, kv_bytes, &L->kv_v) != 0) {
      snprintf(err, err_cap, "Vulkan OOM allocating KV cache layer %d", i);
      g4_vk_rt_free(rt);
      return -1;
    }
    tot_kv += 2ull * kv_bytes;
  }

  // Scratch allocations
  uint64_t M = (uint64_t)rt->m_max;
  uint64_t H = (uint64_t)hp->n_embd;
  uint64_t V = (uint64_t)hp->n_vocab;
  uint64_t E = (uint64_t)hp->n_expert;
  uint64_t K_used = (uint64_t)hp->n_expert_used;
  uint64_t FF = (uint64_t)hp->n_ff;
  uint64_t FF_exp = (uint64_t)hp->n_ff_exp;
  uint64_t max_hd = (uint64_t)(hp->head_dim_full > hp->head_dim_swa ? hp->head_dim_full : hp->head_dim_swa);
  uint64_t max_q_dim = (uint64_t)hp->n_head * max_hd;
  uint64_t max_kv_dim = 0;
  for (int i = 0; i < hp->n_layer; i++) {
    uint64_t kd = (uint64_t)rt->layers[i].n_kv * (uint64_t)rt->layers[i].head_dim;
    if (kd > max_kv_dim) max_kv_dim = kd;
  }
  uint64_t max_k_q8 = (max_q_dim > H) ? max_q_dim : H;

  int ok = 1;
  ok &= (g4_vk_alloc_dev(&rt->vk, M * 4ull, &rt->d_ids) == 0);
  ok &= (g4_vk_alloc_dev(&rt->vk, 16ull, &rt->d_pos) == 0);
  ok &= (g4_vk_alloc_dev(&rt->vk, M * H * 4ull, &rt->d_x) == 0);
  ok &= (g4_vk_alloc_dev(&rt->vk, M * H * 4ull, &rt->d_x_norm) == 0);
  ok &= (g4_vk_alloc_dev(&rt->vk, M * (max_k_q8 >> 5) * 40ull, &rt->d_x_q8) == 0);
  ok &= (g4_vk_alloc_dev(&rt->vk, M * max_q_dim * 4ull, &rt->d_q) == 0);
  ok &= (g4_vk_alloc_dev(&rt->vk, M * max_kv_dim * 4ull, &rt->d_k) == 0);
  ok &= (g4_vk_alloc_dev(&rt->vk, M * max_kv_dim * 4ull, &rt->d_v) == 0);
  ok &= (g4_vk_alloc_dev(&rt->vk, M * max_q_dim * 4ull, &rt->d_attn_out) == 0);
  ok &= (g4_vk_alloc_dev(&rt->vk, (uint64_t)hp->n_head * G4_VK_MAX_SPLIT_K * max_hd * 4ull, &rt->d_part_o) == 0);
  ok &= (g4_vk_alloc_dev(&rt->vk, (uint64_t)hp->n_head * G4_VK_MAX_SPLIT_K * 8ull, &rt->d_part_ml) == 0);
  ok &= (g4_vk_alloc_dev(&rt->vk, M * H * 4ull, &rt->d_o_proj) == 0);
  ok &= (g4_vk_alloc_dev(&rt->vk, M * H * 4ull, &rt->d_res_attn) == 0);
  ok &= (g4_vk_alloc_dev(&rt->vk, M * H * 4ull, &rt->d_mlp_f32) == 0);
  ok &= (g4_vk_alloc_dev(&rt->vk, M * (H >> 5) * 40ull, &rt->d_mlp_q8) == 0);
  ok &= (g4_vk_alloc_dev(&rt->vk, M * H * 4ull, &rt->d_moe_f32) == 0);
  ok &= (g4_vk_alloc_dev(&rt->vk, M * (H >> 5) * 40ull, &rt->d_moe_q8) == 0);
  ok &= (g4_vk_alloc_dev(&rt->vk, M * H * 4ull, &rt->d_router_in) == 0);
  ok &= (g4_vk_alloc_dev(&rt->vk, M * E * 4ull, &rt->d_router_log) == 0);
  ok &= (g4_vk_alloc_dev(&rt->vk, M * K_used * 4ull, &rt->d_top_ids) == 0);
  ok &= (g4_vk_alloc_dev(&rt->vk, M * K_used * 4ull, &rt->d_top_w) == 0);
  ok &= (g4_vk_alloc_dev(&rt->vk, M * FF * 4ull, &rt->d_sh_gate) == 0);
  ok &= (g4_vk_alloc_dev(&rt->vk, M * FF * 4ull, &rt->d_sh_up) == 0);
  ok &= (g4_vk_alloc_dev(&rt->vk, M * (FF >> 5) * 40ull, &rt->d_sh_act_q8) == 0);
  ok &= (g4_vk_alloc_dev(&rt->vk, M * H * 4ull, &rt->d_mlp_out) == 0);
  ok &= (g4_vk_alloc_dev(&rt->vk, M * K_used * FF_exp * 4ull, &rt->d_moe_act_f32) == 0);
  ok &= (g4_vk_alloc_dev(&rt->vk, M * K_used * (FF_exp >> 5) * 40ull, &rt->d_moe_act_q8) == 0);
  ok &= (g4_vk_alloc_dev(&rt->vk, M * H * 4ull, &rt->d_moe_out) == 0);
  ok &= (g4_vk_alloc_dev(&rt->vk, V * 4ull, &rt->d_logits) == 0);
  ok &= (g4_vk_alloc_dev(&rt->vk, 2048ull * 4ull, &rt->d_part_v) == 0);
  ok &= (g4_vk_alloc_dev(&rt->vk, 2048ull * 4ull, &rt->d_part_i) == 0);
  ok &= (g4_vk_alloc_dev(&rt->vk, 16ull, &rt->d_argmax_id) == 0);
  ok &= (g4_vk_alloc_dev(&rt->vk, 16ull, &rt->d_argmax_val) == 0);
  if (!ok) {
    snprintf(err, err_cap, "Vulkan OOM allocating scratch buffers");
    g4_vk_rt_free(rt);
    return -1;
  }

  // Upload per-layer 64-byte pointer tables for Mega-Fusion A (`post_attn_prep_ffn`)
  for (int i = 0; i < hp->n_layer; i++) {
    G4VkLayer* L = &rt->layers[i];
    uint64_t tbl_fast[8] = {
      L->post_attn_norm.alloc.bda, L->ffn_norm.alloc.bda, L->pre_ffw_norm_2.alloc.bda,
      L->ffn_gate_inp_scale.alloc.bda, 0ull, rt->d_mlp_q8.bda, 0ull, rt->d_moe_q8.bda
    };
    uint64_t tbl_both[8] = {
      L->post_attn_norm.alloc.bda, L->ffn_norm.alloc.bda, L->pre_ffw_norm_2.alloc.bda,
      L->ffn_gate_inp_scale.alloc.bda, rt->d_mlp_f32.bda, rt->d_mlp_q8.bda,
      rt->d_moe_f32.bda, rt->d_moe_q8.bda
    };
    uint64_t tbl_exact[8] = {
      L->post_attn_norm.alloc.bda, L->ffn_norm.alloc.bda, L->pre_ffw_norm_2.alloc.bda,
      L->ffn_gate_inp_scale.alloc.bda, rt->d_mlp_f32.bda, 0ull, rt->d_moe_f32.bda, 0ull
    };
    if (g4_vk_alloc_dev(&rt->vk, 64, &L->prep_ptrs_fast) != 0 ||
        g4_vk_alloc_dev(&rt->vk, 64, &L->prep_ptrs_both) != 0 ||
        g4_vk_alloc_dev(&rt->vk, 64, &L->prep_ptrs_exact) != 0 ||
        g4_vk_upload_sync(&rt->vk, &L->prep_ptrs_fast, 0, tbl_fast, 64) != 0 ||
        g4_vk_upload_sync(&rt->vk, &L->prep_ptrs_both, 0, tbl_both, 64) != 0 ||
        g4_vk_upload_sync(&rt->vk, &L->prep_ptrs_exact, 0, tbl_exact, 64) != 0) {
      snprintf(err, err_cap, "failed uploading layer prep tables");
      g4_vk_rt_free(rt);
      return -1;
    }
  }

  fprintf(stderr, "engine_vulkan --gemma4: device='%s' (sg=%u dp4a=%d coopmat=%d) | shape d_model %d kv_cap %d kv=fp16 layers=%d vocab=%d experts=%d topk=%d | weights=%.2f GiB kv=%.1f MiB in %.1f ms\n",
          rt->vk.dev_name, rt->vk.subgroup_size, rt->vk.has_dp4a, rt->use_coopmat,
          hp->n_embd, rt->ctx_cap, hp->n_layer, hp->n_vocab, hp->n_expert, hp->n_expert_used,
          (double)tot_w / 1073741824.0, (double)tot_kv / 1048576.0, g4_vk_now_ms() - t0);
  return 0;
}

static int g4_vk_lin_q8_pipe(uint32_t ty) {
  switch (ty) {
    case G4_TY_Q5_1:      return G4P_LIN_Q8_Q5_1;
    case G4_TY_Q8_0:      return G4P_LIN_Q8_Q8_0;
    case G4_TY_Q5_K:      return G4P_LIN_Q8_Q5_K;
    case G4_TY_Q6_K:      return G4P_LIN_Q8_Q6_K;
    case G4_TY_Q8_SPLIT:  return G4P_LIN_Q8_Q8_SPLIT;
    case G4_TY_Q6K_SPLIT: return G4P_LIN_Q8_Q6K_SPLIT;
    default:              return G4P_LIN_Q8_GEN;
  }
}

static int g4_vk_cm_pipe(uint32_t ty, uint32_t K) {
  if (ty == G4_TY_Q8_SPLIT && (K & 31u) == 0u) return G4P_CM_Q8_SPLIT;
  if (ty == G4_TY_Q5_1 && (K & 31u) == 0u) return G4P_CM_Q5_1;
  if (ty == G4_TY_Q5_K && (K & 255u) == 0u) return G4P_CM_Q5_K;
  if (ty == G4_TY_Q6_K && (K & 255u) == 0u) return G4P_CM_Q6_K;
  if (ty == G4_TY_Q6K_SPLIT && (K & 255u) == 0u) return G4P_CM_Q6K_SPLIT;
  return -1;
}

static void g4_vk_dispatch_linear(G4VkRuntime* rt, const G4VkTensor* W,
                                  uint64_t x_f32, uint64_t x_q8, uint64_t y_f32,
                                  uint32_t M, uint32_t N, uint32_t K) {
  if (rt->exact_mode || !rt->vk.has_dp4a) {
    G4PcLinF32 pc = { W->alloc.bda, x_f32, y_f32, W->ty, M, N, K };
    g4_vk_dispatch(&rt->vk, G4P_LIN_F32, &pc, sizeof pc, (N + 3u) / 4u, M, 1);
    return;
  }
  if (M >= 16u && rt->use_coopmat && x_f32 != 0ull) {
    int cmp = g4_vk_cm_pipe(W->ty, K);
    if (cmp >= 0) {
      G4PcCoopMat pc = { W->alloc.bda, x_f32, y_f32, M, N, K };
      g4_vk_dispatch(&rt->vk, cmp, &pc, sizeof pc, (N + 63u) / 64u, (M + 31u) / 32u, 1);
      return;
    }
  }
  uint32_t bm = (M >= 4u) ? 4u : 1u;
  G4PcLinQ8 pc = { W->alloc.bda, x_q8, y_f32, W->ty, M, N, K, bm };
  g4_vk_dispatch(&rt->vk, g4_vk_lin_q8_pipe(W->ty), &pc, sizeof pc,
                 (N + 3u) / 4u, (M + bm - 1u) / bm, 1);
}

static int g4_vk_forward_chunk(G4VkRuntime* rt, const int32_t* ids, int M_i,
                               int32_t* out_argmax, float* out_logits) {
  const G4HParams* hp = &rt->meta.hp;
  int pos0 = rt->pos;
  if (M_i <= 0 || M_i > rt->m_max || pos0 < 0 || pos0 + M_i > rt->ctx_cap) return -1;
  for (int i = 0; i < M_i; i++) {
    if (ids[i] < 0 || ids[i] >= hp->n_vocab) return -1;
  }

  uint32_t M = (uint32_t)M_i;
  uint32_t H = (uint32_t)hp->n_embd;
  uint32_t V = (uint32_t)hp->n_vocab;
  uint32_t E = (uint32_t)hp->n_expert;
  uint32_t K_used = (uint32_t)hp->n_expert_used;
  uint32_t FF = (uint32_t)hp->n_ff;
  uint32_t FF_exp = (uint32_t)hp->n_ff_exp;
  uint32_t n_head = (uint32_t)hp->n_head;
  float eps = hp->rms_eps;
  int exact = (rt->exact_mode || !rt->vk.has_dp4a);
  int need_f32_cm = (!exact && rt->use_coopmat && M >= 16u);

  if (g4_vk_upload_sync(&rt->vk, &rt->d_ids, 0, ids, (uint64_t)M * 4ull) != 0) return -1;

  g4_vk_cmd_begin(&rt->vk);

  // 1. Embedding lookup * sqrt(H)
  {
    G4PcOps pc = {0};
    pc.p0 = rt->tok_embd.alloc.bda;
    pc.p1 = rt->d_ids.bda;
    pc.p2 = rt->d_x.bda;
    pc.u0 = rt->tok_embd.ty;
    pc.u1 = M;
    pc.u2 = H;
    pc.f0 = sqrtf((float)H);
    g4_vk_dispatch(&rt->vk, G4P_EMBED_SCALE, &pc, sizeof pc, M, 1, 1);
  }

  // 2. 30 Transformer Layers
  for (int il = 0; il < hp->n_layer; il++) {
    const G4VkLayer* L = &rt->layers[il];
    uint32_t n_kv = (uint32_t)L->n_kv;
    uint32_t hd = (uint32_t)L->head_dim;
    uint32_t q_dim = n_head * hd;
    uint32_t kv_dim = n_kv * hd;
    int has_v = (L->wv.alloc.bda != 0ull);
    uint64_t rope_inv = L->is_swa ? rt->d_rope_inv_swa.bda : rt->d_rope_inv_full.bda;

    // 2a. Pre-attention RMSNorm (+ inline Q8_1 when !exact)
    {
      G4PcOps pc = {0};
      pc.p0 = rt->d_x.bda;
      pc.p1 = L->attn_norm.alloc.bda;
      pc.p2 = (exact || need_f32_cm) ? rt->d_x_norm.bda : 0ull;
      pc.p3 = exact ? 0ull : rt->d_x_q8.bda;
      pc.u0 = M;
      pc.u1 = H;
      pc.f0 = eps;
      g4_vk_dispatch(&rt->vk, G4P_RMSNORM_Q8, &pc, sizeof pc, M, 1, 1);
    }

    // 2b. Q, K, (optional V) projections
    if (M == 1u && !exact) {
      uint32_t nv = has_v ? kv_dim : 0u;
      uint32_t tot = q_dim + kv_dim + nv;
      G4PcQkvM1 pc = {
        L->wq.alloc.bda, L->wk.alloc.bda, L->wv.alloc.bda,
        rt->d_x_q8.bda, rt->d_q.bda, rt->d_k.bda, rt->d_v.bda,
        L->wq.ty, L->wk.ty, L->wv.ty, q_dim, kv_dim, nv, H
      };
      g4_vk_dispatch(&rt->vk, G4P_QKV_PROJ_M1, &pc, sizeof pc, (tot + 3u) / 4u, 1, 1);
    } else {
      g4_vk_dispatch_linear(rt, &L->wq, rt->d_x_norm.bda, rt->d_x_q8.bda, rt->d_q.bda, M, q_dim, H);
      g4_vk_dispatch_linear(rt, &L->wk, rt->d_x_norm.bda, rt->d_x_q8.bda, rt->d_k.bda, M, kv_dim, H);
      if (has_v) {
        g4_vk_dispatch_linear(rt, &L->wv, rt->d_x_norm.bda, rt->d_x_q8.bda, rt->d_v.bda, M, kv_dim, H);
      }
    }

    // 2c. Q-norm+RoPE, K-norm+RoPE -> FP16 kv_k, V unweighted norm (V=K if !has_v) -> FP16 kv_v
    {
      G4PcOps pc = {0};
      pc.p0 = rt->d_q.bda;
      pc.p1 = rt->d_k.bda;
      pc.p2 = has_v ? rt->d_v.bda : 0ull;
      pc.p3 = L->attn_q_norm.alloc.bda;
      pc.p4 = L->attn_k_norm.alloc.bda;
      pc.p5 = rope_inv;
      pc.p6 = L->kv_k.bda;
      pc.p7 = L->kv_v.bda;
      pc.u0 = (uint32_t)pos0;
      pc.u1 = M;
      pc.u2 = n_head;
      pc.u3 = n_kv;
      pc.u4 = hd;
      pc.u5 = (uint32_t)L->kv_cap_mask;
      pc.f0 = eps;
      g4_vk_dispatch(&rt->vk, G4P_QKV_NORM_ROPE, &pc, sizeof pc, n_head + n_kv, M, 1);
    }

    // 2d. Hybrid Attention (B=1 Split-K FlashDecoding or Batched FlashPrefill, scale = 1.0!)
    {
      uint32_t swa_win = L->is_swa ? (uint32_t)hp->sliding_window : 0u;
      if (M == 1u) {
        uint32_t n_vis = (uint32_t)pos0 + 1u;
        if (swa_win > 0u && n_vis > swa_win) n_vis = swa_win;
        uint32_t sk = (n_vis < 64u) ? 1u : (n_vis < 256u) ? 4u : 8u;
        G4PcAttn pc = {
          rt->d_q.bda, L->kv_k.bda, L->kv_v.bda, rt->d_part_o.bda, rt->d_part_ml.bda,
          (uint32_t)pos0, n_head, n_kv, hd, swa_win, (uint32_t)L->kv_cap_mask, sk
        };
        g4_vk_dispatch(&rt->vk, G4P_FLASH_DECODE, &pc, sizeof pc, n_head, sk, 1);
        G4PcAttn rpc = {
          rt->d_part_o.bda, rt->d_part_ml.bda,
          exact ? rt->d_attn_out.bda : 0ull,
          exact ? 0ull : rt->d_x_q8.bda, 0ull,
          n_head, hd, sk, 0, 0, 0, 0
        };
        g4_vk_dispatch(&rt->vk, G4P_FLASH_REDUCE_Q8, &rpc, sizeof rpc, n_head, 1, 1);
      } else {
        G4PcAttn pc = {
          rt->d_q.bda, L->kv_k.bda, L->kv_v.bda, rt->d_attn_out.bda, 0ull,
          (uint32_t)pos0, M, n_head, n_kv, hd, swa_win, (uint32_t)L->kv_cap_mask
        };
        g4_vk_dispatch(&rt->vk, G4P_FLASH_PREFILL, &pc, sizeof pc, n_head, M, 1);
        if (!exact && !need_f32_cm) {
          uint32_t nb = q_dim >> 5u;
          G4PcOps qpc = {0};
          qpc.p0 = rt->d_attn_out.bda;
          qpc.p1 = rt->d_x_q8.bda;
          qpc.u0 = M;
          qpc.u1 = q_dim;
          g4_vk_dispatch(&rt->vk, G4P_QUANT_Q8_1, &qpc, sizeof qpc, (nb + 7u) / 8u, M, 1);
        }
      }
    }

    // 2e. Attention output projection `wo`
    g4_vk_dispatch_linear(rt, &L->wo, rt->d_attn_out.bda, rt->d_x_q8.bda, rt->d_o_proj.bda, M, H, q_dim);

    // 2f. Mega-Fusion A: Post-Attn Norm + Residual + Shared-MLP / MoE Pre-Norms + Router Scaled Norm
    {
      G4PcOps pc = {0};
      pc.p0 = rt->d_o_proj.bda;
      pc.p1 = rt->d_x.bda;
      pc.p2 = exact ? L->prep_ptrs_exact.bda : (need_f32_cm ? L->prep_ptrs_both.bda : L->prep_ptrs_fast.bda);
      pc.p3 = rt->d_res_attn.bda;
      pc.p4 = rt->d_router_in.bda;
      pc.u0 = M;
      pc.u1 = H;
      pc.f0 = eps;
      g4_vk_dispatch(&rt->vk, G4P_POST_ATTN_PREP, &pc, sizeof pc, M, 1, 1);
    }

    // 2g. MoE Router (100% Pure FP32) + Top-8 Softmax/Renorm/Down-Scale
    {
      G4PcMoe rpc = { L->ffn_gate_inp.alloc.bda, rt->d_router_in.bda, rt->d_router_log.bda, 0, 0, 0, M, E, H, 0, 0, 0 };
      g4_vk_dispatch(&rt->vk, G4P_ROUTER_F32, &rpc, sizeof rpc, (E + 3u) / 4u, M, 1);
      G4PcMoe tpc = { rt->d_router_log.bda, L->ffn_down_exps_scale.alloc.bda, rt->d_top_ids.bda, rt->d_top_w.bda, 0, 0,
                      M, E, K_used, 0, 0, 0 };
      g4_vk_dispatch(&rt->vk, G4P_ROUTER_TOPK8, &tpc, sizeof tpc, M, 1, 1);
    }

    // 2h. Shared Dense MLP (`ffn_gate`, `ffn_up`, GeGLU, `ffn_down`)
    if (M == 1u && !exact && L->ffn_gate.ty == L->ffn_up.ty) {
      G4PcMoe gpc = { L->ffn_gate.alloc.bda, L->ffn_up.alloc.bda, rt->d_mlp_q8.bda, rt->d_sh_gate.bda, 0, 0,
                      L->ffn_gate.ty, H, FF, 0, 0, 0 };
      g4_vk_dispatch(&rt->vk, G4P_SHEXP_GU_Q8, &gpc, sizeof gpc, (FF + 3u) / 4u, 1, 1);
      uint32_t nb = FF >> 5u;
      G4PcOps qpc = {0};
      qpc.p0 = rt->d_sh_gate.bda; qpc.p1 = rt->d_sh_act_q8.bda; qpc.u0 = 1u; qpc.u1 = FF;
      g4_vk_dispatch(&rt->vk, G4P_QUANT_Q8_1, &qpc, sizeof qpc, (nb + 7u) / 8u, 1, 1);
      g4_vk_dispatch_linear(rt, &L->ffn_down, 0ull, rt->d_sh_act_q8.bda, rt->d_mlp_out.bda, 1u, H, FF);
    } else {
      g4_vk_dispatch_linear(rt, &L->ffn_gate, rt->d_mlp_f32.bda, rt->d_mlp_q8.bda, rt->d_sh_gate.bda, M, FF, H);
      g4_vk_dispatch_linear(rt, &L->ffn_up,   rt->d_mlp_f32.bda, rt->d_mlp_q8.bda, rt->d_sh_up.bda,   M, FF, H);
      uint32_t tot_ff = M * FF;
      G4PcOps apc = {0};
      apc.p0 = rt->d_sh_gate.bda; apc.p1 = rt->d_sh_up.bda; apc.p2 = rt->d_sh_gate.bda; apc.u0 = tot_ff;
      g4_vk_dispatch(&rt->vk, G4P_GEGLU_MUL, &apc, sizeof apc, (tot_ff + 255u) / 256u, 1, 1);
      if (!exact && !need_f32_cm) {
        uint32_t nb = FF >> 5u;
        G4PcOps qpc = {0};
        qpc.p0 = rt->d_sh_gate.bda; qpc.p1 = rt->d_sh_act_q8.bda; qpc.u0 = M; qpc.u1 = FF;
        g4_vk_dispatch(&rt->vk, G4P_QUANT_Q8_1, &qpc, sizeof qpc, (nb + 7u) / 8u, M, 1);
      }
      g4_vk_dispatch_linear(rt, &L->ffn_down, rt->d_sh_gate.bda, rt->d_sh_act_q8.bda, rt->d_mlp_out.bda, M, H, FF);
    }

    // 2i. Routed MoE (`ffn_gate_up_exps`, GeGLU, `ffn_down_exps`, weighted sum)
    if (exact) {
      G4PcMoe gpc = { L->ffn_gate_up_exps.alloc.bda, rt->d_top_ids.bda, rt->d_moe_f32.bda, rt->d_moe_act_f32.bda,
                      0, L->ffn_gate_up_exps.stride0, L->ffn_gate_up_exps.ty, M, H, FF_exp, K_used, 0 };
      g4_vk_dispatch(&rt->vk, G4P_MOE_GU_F32, &gpc, sizeof gpc, (FF_exp + 3u) / 4u, M * K_used, 1);
      G4PcMoe dpc = { L->ffn_down_exps.alloc.bda, rt->d_top_ids.bda, rt->d_top_w.bda, rt->d_moe_act_f32.bda,
                      rt->d_moe_out.bda, L->ffn_down_exps.stride0, L->ffn_down_exps.ty, M, H, FF_exp, K_used, 0 };
      g4_vk_dispatch(&rt->vk, G4P_MOE_DN_F32, &dpc, sizeof dpc, (H + 3u) / 4u, M, 1);
    } else {
      uint32_t m_slots = M * K_used;
      G4PcMoe gpc = { L->ffn_gate_up_exps.alloc.bda, rt->d_top_ids.bda, rt->d_moe_q8.bda, rt->d_moe_act_f32.bda,
                      0, L->ffn_gate_up_exps.stride0, L->ffn_gate_up_exps.ty, M, H, FF_exp, K_used, 0 };
      g4_vk_dispatch(&rt->vk, G4P_MOE_GU_Q8, &gpc, sizeof gpc, (FF_exp + 3u) / 4u, m_slots, 1);
      uint32_t nb = FF_exp >> 5u;
      G4PcOps qpc = {0};
      qpc.p0 = rt->d_moe_act_f32.bda; qpc.p1 = rt->d_moe_act_q8.bda; qpc.u0 = m_slots; qpc.u1 = FF_exp;
      g4_vk_dispatch(&rt->vk, G4P_QUANT_Q8_1, &qpc, sizeof qpc, (nb + 7u) / 8u, m_slots, 1);
      G4PcMoe dpc = { L->ffn_down_exps.alloc.bda, rt->d_top_ids.bda, rt->d_top_w.bda, rt->d_moe_act_q8.bda,
                      rt->d_moe_out.bda, L->ffn_down_exps.stride0, L->ffn_down_exps.ty, M, H, FF_exp, K_used, 0 };
      g4_vk_dispatch(&rt->vk, G4P_MOE_DN_Q8, &dpc, sizeof dpc, (H + 3u) / 4u, M, 1);
    }

    // 2j. Mega-Fusion B: Dual Post-FFW Norms + Sum + Post-FFW Norm + Residual + Layer Output Scale
    {
      G4PcOps pc = {0};
      pc.p0 = rt->d_mlp_out.bda;
      pc.p1 = rt->d_moe_out.bda;
      pc.p2 = rt->d_res_attn.bda;
      pc.p3 = rt->d_x.bda;
      pc.p4 = L->post_ffw_norm_1.alloc.bda;
      pc.p5 = L->post_ffw_norm_2.alloc.bda;
      pc.p6 = L->post_ffw_norm.alloc.bda;
      pc.p7 = L->layer_out_scale.alloc.bda;
      pc.u0 = M;
      pc.u1 = H;
      pc.f0 = eps;
      g4_vk_dispatch(&rt->vk, G4P_POST_FFN_COMB, &pc, sizeof pc, M, 1, 1);
    }
  }

  // 3. Final Output Norm + Tied LM Head (last token m = M - 1 only!)
  uint64_t last_x = rt->d_x.bda + (uint64_t)(M - 1u) * (uint64_t)H * 4ull;
  {
    G4PcOps pc = {0};
    pc.p0 = last_x;
    pc.p1 = rt->output_norm.alloc.bda;
    pc.p2 = (exact || out_logits != NULL) ? rt->d_x_norm.bda : 0ull;
    pc.p3 = exact ? 0ull : rt->d_x_q8.bda;
    pc.u0 = 1u;
    pc.u1 = H;
    pc.f0 = eps;
    g4_vk_dispatch(&rt->vk, G4P_RMSNORM_Q8, &pc, sizeof pc, 1, 1, 1);
  }

  if (!exact && out_logits == NULL && rt->tok_embd.ty == G4_TY_Q6K_SPLIT) {
    uint32_t n_parts = 512u;
    G4PcLmArgmax lpc = { rt->tok_embd.alloc.bda, rt->d_x_q8.bda, rt->d_part_v.bda, rt->d_part_i.bda, V, H };
    g4_vk_dispatch(&rt->vk, G4P_LM_Q6KS_ARGMAX_M1, &lpc, sizeof lpc, n_parts, 1, 1);
    G4PcOps mpc = {0};
    mpc.p0 = rt->d_part_v.bda; mpc.p1 = rt->d_part_i.bda;
    mpc.p2 = rt->d_argmax_id.bda; mpc.p3 = rt->d_argmax_val.bda; mpc.u0 = n_parts;
    g4_vk_dispatch(&rt->vk, G4P_ARGMAX_MERGE, &mpc, sizeof mpc, 1, 1, 1);
  } else {
    g4_vk_dispatch_linear(rt, &rt->tok_embd, rt->d_x_norm.bda, rt->d_x_q8.bda, rt->d_logits.bda, 1u, V, H);
    if (out_logits != NULL && hp->final_logit_softcapping > 0.0f) {
      G4PcOps cpc = {0};
      cpc.p0 = rt->d_logits.bda; cpc.u0 = V; cpc.f0 = hp->final_logit_softcapping;
      g4_vk_dispatch(&rt->vk, G4P_SOFTCAP_F32, &cpc, sizeof cpc, (V + 255u) / 256u, 1, 1);
    }
    uint32_t n_parts = 256u;
    G4PcOps ppc = {0};
    ppc.p0 = rt->d_logits.bda; ppc.p1 = rt->d_part_v.bda; ppc.p2 = rt->d_part_i.bda; ppc.u0 = V;
    g4_vk_dispatch(&rt->vk, G4P_ARGMAX_PART, &ppc, sizeof ppc, n_parts, 1, 1);
    G4PcOps mpc = {0};
    mpc.p0 = rt->d_part_v.bda; mpc.p1 = rt->d_part_i.bda;
    mpc.p2 = rt->d_argmax_id.bda; mpc.p3 = rt->d_argmax_val.bda; mpc.u0 = n_parts;
    g4_vk_dispatch(&rt->vk, G4P_ARGMAX_MERGE, &mpc, sizeof mpc, 1, 1, 1);
  }

  if (g4_vk_submit_wait(&rt->vk) != 0) return -1;
  if (out_argmax) {
    if (g4_vk_download_sync(&rt->vk, out_argmax, &rt->d_argmax_id, 0, 4) != 0) return -1;
  }
  if (out_logits) {
    if (g4_vk_download_sync(&rt->vk, out_logits, &rt->d_logits, 0, (uint64_t)V * 4ull) != 0) return -1;
  }
  rt->pos = pos0 + M_i;
  return 0;
}

static int g4_vk_prefill_ids(G4VkRuntime* rt, const int32_t* ids, int n, int32_t* out_tok, float* out_logits) {
  if (n <= 0 || rt->pos + n > rt->ctx_cap) return -1;
  int done = 0;
  while (done < n) {
    int take = n - done;
    if (take > rt->m_max) take = rt->m_max;
    int is_last = (done + take == n);
    if (g4_vk_forward_chunk(rt, ids + done, take, is_last ? out_tok : NULL,
                            is_last ? out_logits : NULL) != 0) return -1;
    done += take;
  }
  return 0;
}

// ---- Synthetic GPU Self-Check (Runs on RTX 3090 AND Mesa Lavapipe ASan+UBSan!) ----
static uint16_t g4_vk_f2h_host(float f) {
  uint32_t u = 0; memcpy(&u, &f, 4);
  uint32_t s = (u >> 16) & 0x8000u;
  int32_t  e = (int32_t)((u >> 23) & 0xffu) - 127 + 15;
  uint32_t m = u & 0x7fffffu;
  if (e <= 0) return (uint16_t)s;
  if (e >= 31) return (uint16_t)(s | 0x7c00u);
  return (uint16_t)(s | ((uint32_t)e << 10) | (m >> 13));
}

static float g4_vk_h2f_host(uint16_t h) {
  uint32_t s = ((uint32_t)h & 0x8000u) << 16;
  uint32_t e = (h >> 10) & 31u;
  uint32_t m = h & 1023u;
  uint32_t u = 0;
  if (e == 0) {
    if (m == 0) u = s;
    else { float v = ldexpf((float)m, -24); return (s ? -v : v); }
  } else if (e == 31) {
    u = s | 0x7f800000u | (m << 13);
  } else {
    u = s | ((e + 112u) << 23) | (m << 13);
  }
  float f = 0.0f; memcpy(&f, &u, 4); return f;
}

static float g4_vk_gelu_host(float x) {
  return 0.5f * x * (1.0f + tanhf(0.79788456080286535587989211986876f * x * (1.0f + 0.044715f * x * x)));
}

static int g4_vk_run_selfcheck(int allow_coopmat) {
  G4VkCtx vk;
  char err[256] = {0};
  if (g4_vk_init(&vk, allow_coopmat, err, sizeof err) != 0) {
    fprintf(stderr, "engine_vulkan --gemma4 --selfcheck: FAIL init: %s\n", err);
    return 1;
  }
  int fails = 0;

  // Test 1: Q5_1 + Q8_SPLIT + Q6K_SPLIT Linear (FP32 exact + DP4A + CoopMat if available)
  {
    const uint32_t M = 32, N = 64, K = 256;
    const uint32_t nb = K >> 5;
    float* hX = (float*)calloc((size_t)M * K, sizeof(float));
    uint8_t* hW_q51 = (uint8_t*)calloc((size_t)N * nb * 24u, 1);
    uint8_t* hW_q8  = (uint8_t*)calloc((size_t)N * nb * 34u, 1);
    uint8_t* hW_q8s = (uint8_t*)calloc((size_t)N * g4_row_bytes(G4_TY_Q8_SPLIT, K), 1);
    float* hRef51 = (float*)calloc((size_t)M * N, sizeof(float));
    float* hRef8  = (float*)calloc((size_t)M * N, sizeof(float));
    float* hGot   = (float*)calloc((size_t)M * N, sizeof(float));
    if (!hX || !hW_q51 || !hW_q8 || !hW_q8s || !hRef51 || !hRef8 || !hGot) {
      free(hX); free(hW_q51); free(hW_q8); free(hW_q8s); free(hRef51); free(hRef8); free(hGot);
      g4_vk_free(&vk); return 1;
    }
    uint32_t st = 0x13572468u;
    for (uint32_t i = 0; i < M * K; i++) {
      st = st * 1664525u + 1013904223u;
      hX[i] = ((float)((int)(st >> 16) - 32768) / 32768.0f) * 0.5f;
    }
    for (uint32_t r = 0; r < N; r++) {
      for (uint32_t b = 0; b < nb; b++) {
        uint8_t* B5 = hW_q51 + ((size_t)r * nb + b) * 24u;
        uint16_t d5 = g4_vk_f2h_host(0.02f + 0.001f * (float)(r & 7u));
        uint16_t m5 = g4_vk_f2h_host(-0.30f);
        memcpy(B5 + 0, &d5, 2); memcpy(B5 + 2, &m5, 2);
        uint32_t qh = (r * 2654435761u) ^ (b * 40503u);
        memcpy(B5 + 4, &qh, 4);
        for (uint32_t j = 0; j < 16; j++) B5[8 + j] = (uint8_t)(((r + b + j) * 37u) & 0xffu);

        uint8_t* B8 = hW_q8 + ((size_t)r * nb + b) * 34u;
        uint16_t d8 = g4_vk_f2h_host(0.015f);
        memcpy(B8, &d8, 2);
        for (uint32_t j = 0; j < 32; j++) B8[2 + j] = (uint8_t)(int8_t)((int)((r * 13u + b * 7u + j * 5u) % 61u) - 30);
      }
    }
    g4_vk_repack_q8_split(hW_q8, hW_q8s, N, K);

    for (uint32_t m = 0; m < M; m++) {
      for (uint32_t r = 0; r < N; r++) {
        float s5 = 0.0f, s8 = 0.0f;
        for (uint32_t b = 0; b < nb; b++) {
          const uint8_t* B5 = hW_q51 + ((size_t)r * nb + b) * 24u;
          uint16_t d5h, m5h; uint32_t qh;
          memcpy(&d5h, B5, 2); memcpy(&m5h, B5 + 2, 2); memcpy(&qh, B5 + 4, 4);
          float d5 = g4_vk_h2f_host(d5h), m5 = g4_vk_h2f_host(m5h);
          const uint8_t* B8 = hW_q8 + ((size_t)r * nb + b) * 34u;
          uint16_t d8h; memcpy(&d8h, B8, 2); float d8 = g4_vk_h2f_host(d8h);
          for (uint32_t i = 0; i < 32; i++) {
            float xv = hX[m * K + b * 32 + i];
            uint8_t byte = B5[8 + (i & 15u)];
            uint32_t q5 = ((i < 16u) ? (byte & 15u) : (byte >> 4u)) | (((qh >> i) & 1u) << 4u);
            s5 += (d5 * (float)q5 + m5) * xv;
            s8 += (d8 * (float)(int8_t)B8[2 + i]) * xv;
          }
        }
        hRef51[m * N + r] = s5;
        hRef8[m * N + r]  = s8;
      }
    }

    G4VkAlloc dX, dXq, dW51, dW8s, dY;
    g4_vk_alloc_dev(&vk, (uint64_t)M * K * 4ull, &dX);
    g4_vk_alloc_dev(&vk, (uint64_t)M * nb * 40ull, &dXq);
    g4_vk_alloc_dev(&vk, (uint64_t)N * nb * 24ull, &dW51);
    g4_vk_alloc_dev(&vk, (uint64_t)N * g4_row_bytes(G4_TY_Q8_SPLIT, K), &dW8s);
    g4_vk_alloc_dev(&vk, (uint64_t)M * N * 4ull, &dY);
    g4_vk_upload_sync(&vk, &dX, 0, hX, (uint64_t)M * K * 4ull);
    g4_vk_upload_sync(&vk, &dW51, 0, hW_q51, (uint64_t)N * nb * 24ull);
    g4_vk_upload_sync(&vk, &dW8s, 0, hW_q8s, (uint64_t)N * g4_row_bytes(G4_TY_Q8_SPLIT, K));

    // Exact FP32 Q5_1
    g4_vk_cmd_begin(&vk);
    { G4PcLinF32 pc = { dW51.bda, dX.bda, dY.bda, G4_TY_Q5_1, M, N, K };
      g4_vk_dispatch(&vk, G4P_LIN_F32, &pc, sizeof pc, (N + 3u) / 4u, M, 1); }
    g4_vk_submit_wait(&vk);
    g4_vk_download_sync(&vk, hGot, &dY, 0, (uint64_t)M * N * 4ull);
    float err_f32 = 0.0f;
    for (uint32_t i = 0; i < M * N; i++) { float e = fabsf(hGot[i] - hRef51[i]); if (e > err_f32) err_f32 = e; }
    if (err_f32 > 1e-4f) fails++;

    // DP4A Q5_1 & Q8_SPLIT
    float err_dp51 = 0.0f, err_dp8 = 0.0f, err_cm51 = 0.0f, err_cm8 = 0.0f;
    if (vk.has_dp4a) {
      g4_vk_cmd_begin(&vk);
      { G4PcOps qpc = {0}; qpc.p0 = dX.bda; qpc.p1 = dXq.bda; qpc.u0 = M; qpc.u1 = K;
        g4_vk_dispatch(&vk, G4P_QUANT_Q8_1, &qpc, sizeof qpc, (nb + 7u) / 8u, M, 1); }
      { G4PcLinQ8 pc = { dW51.bda, dXq.bda, dY.bda, G4_TY_Q5_1, M, N, K, 4u };
        g4_vk_dispatch(&vk, G4P_LIN_Q8_Q5_1, &pc, sizeof pc, (N + 3u) / 4u, (M + 3u) / 4u, 1); }
      g4_vk_submit_wait(&vk);
      g4_vk_download_sync(&vk, hGot, &dY, 0, (uint64_t)M * N * 4ull);
      for (uint32_t i = 0; i < M * N; i++) { float e = fabsf(hGot[i] - hRef51[i]); if (e > err_dp51) err_dp51 = e; }
      if (err_dp51 > 0.02f) fails++;

      g4_vk_cmd_begin(&vk);
      { G4PcLinQ8 pc = { dW8s.bda, dXq.bda, dY.bda, G4_TY_Q8_SPLIT, M, N, K, 4u };
        g4_vk_dispatch(&vk, G4P_LIN_Q8_Q8_SPLIT, &pc, sizeof pc, (N + 3u) / 4u, (M + 3u) / 4u, 1); }
      g4_vk_submit_wait(&vk);
      g4_vk_download_sync(&vk, hGot, &dY, 0, (uint64_t)M * N * 4ull);
      for (uint32_t i = 0; i < M * N; i++) { float e = fabsf(hGot[i] - hRef8[i]); if (e > err_dp8) err_dp8 = e; }
      if (err_dp8 > 0.02f) fails++;
    }
    if (vk.has_coopmat) {
      g4_vk_cmd_begin(&vk);
      { G4PcCoopMat pc = { dW51.bda, dX.bda, dY.bda, M, N, K };
        g4_vk_dispatch(&vk, G4P_CM_Q5_1, &pc, sizeof pc, (N + 63u) / 64u, (M + 31u) / 32u, 1); }
      g4_vk_submit_wait(&vk);
      g4_vk_download_sync(&vk, hGot, &dY, 0, (uint64_t)M * N * 4ull);
      for (uint32_t i = 0; i < M * N; i++) { float e = fabsf(hGot[i] - hRef51[i]); if (e > err_cm51) err_cm51 = e; }
      if (err_cm51 > 0.01f) fails++;

      g4_vk_cmd_begin(&vk);
      { G4PcCoopMat pc = { dW8s.bda, dX.bda, dY.bda, M, N, K };
        g4_vk_dispatch(&vk, G4P_CM_Q8_SPLIT, &pc, sizeof pc, (N + 63u) / 64u, (M + 31u) / 32u, 1); }
      g4_vk_submit_wait(&vk);
      g4_vk_download_sync(&vk, hGot, &dY, 0, (uint64_t)M * N * 4ull);
      for (uint32_t i = 0; i < M * N; i++) { float e = fabsf(hGot[i] - hRef8[i]); if (e > err_cm8) err_cm8 = e; }
      if (err_cm8 > 0.01f) fails++;
    }
    fprintf(stderr, "  [selfcheck 1] Q5_1/Q8_SPLIT linear: f32=%.2e dp51=%.2e dp8=%.2e cm51=%.2e cm8=%.2e (coopmat=%d)\n",
            err_f32, err_dp51, err_dp8, err_cm51, err_cm8, vk.has_coopmat);
    free(hX); free(hW_q51); free(hW_q8); free(hW_q8s); free(hRef51); free(hRef8); free(hGot);
  }

  // Test 2: Router Top-8 + down_scale + GeGLU + Softcap(30.0) + Post-FFN Combine + LayerScale
  {
    const uint32_t E = 128, K_used = 8, H = 256;
    float hLog[128], hDs[128], hTw[8];
    int32_t hIds[8];
    for (uint32_t e = 0; e < E; e++) {
      hLog[e] = sinf((float)e * 0.37f) * 3.0f;
      hDs[e]  = 0.5f + 0.01f * (float)(e & 15u);
    }
    G4VkAlloc dLog, dDs, dIds, dTw;
    g4_vk_alloc_dev(&vk, sizeof hLog, &dLog);
    g4_vk_alloc_dev(&vk, sizeof hDs, &dDs);
    g4_vk_alloc_dev(&vk, sizeof hIds, &dIds);
    g4_vk_alloc_dev(&vk, sizeof hTw, &dTw);
    g4_vk_upload_sync(&vk, &dLog, 0, hLog, sizeof hLog);
    g4_vk_upload_sync(&vk, &dDs, 0, hDs, sizeof hDs);
    g4_vk_cmd_begin(&vk);
    { G4PcMoe pc = { dLog.bda, dDs.bda, dIds.bda, dTw.bda, 0, 0, 1u, E, K_used, 0, 0, 0 };
      g4_vk_dispatch(&vk, G4P_ROUTER_TOPK8, &pc, sizeof pc, 1, 1, 1); }
    g4_vk_submit_wait(&vk);
    g4_vk_download_sync(&vk, hIds, &dIds, 0, sizeof hIds);
    g4_vk_download_sync(&vk, hTw, &dTw, 0, sizeof hTw);

    // CPU reference
    float mx = -1e30f; for (uint32_t e = 0; e < E; e++) if (hLog[e] > mx) mx = hLog[e];
    float pr[128], sm = 0.0f;
    for (uint32_t e = 0; e < E; e++) { pr[e] = expf(hLog[e] - mx); sm += pr[e]; }
    for (uint32_t e = 0; e < E; e++) pr[e] /= sm;
    int32_t rIds[8]; float rW[8], tsum = 0.0f;
    for (uint32_t k = 0; k < K_used; k++) {
      int bi = 0; float bv = -1.0f;
      for (uint32_t e = 0; e < E; e++) if (pr[e] > bv) { bv = pr[e]; bi = (int)e; }
      rIds[k] = bi; rW[k] = bv; tsum += bv; pr[bi] = -2.0f;
    }
    float rerr = 0.0f;
    for (uint32_t k = 0; k < K_used; k++) {
      float exp_w = (rW[k] / fmaxf(tsum, 6.103515625e-5f)) * hDs[rIds[k]];
      if (hIds[k] != rIds[k]) fails++;
      float e = fabsf(hTw[k] - exp_w);
      if (e > rerr) rerr = e;
    }
    if (rerr > 1e-5f) fails++;

    // Softcap + GeGLU
    float hG[256], hU[256], hO[256];
    for (uint32_t i = 0; i < H; i++) { hG[i] = ((float)i - 128.0f) * 0.25f; hU[i] = cosf((float)i * 0.1f); }
    G4VkAlloc dG, dU, dO;
    g4_vk_alloc_dev(&vk, sizeof hG, &dG);
    g4_vk_alloc_dev(&vk, sizeof hU, &dU);
    g4_vk_alloc_dev(&vk, sizeof hO, &dO);
    g4_vk_upload_sync(&vk, &dG, 0, hG, sizeof hG);
    g4_vk_upload_sync(&vk, &dU, 0, hU, sizeof hU);
    g4_vk_cmd_begin(&vk);
    { G4PcOps pc = {0}; pc.p0 = dG.bda; pc.p1 = dU.bda; pc.p2 = dO.bda; pc.u0 = H;
      g4_vk_dispatch(&vk, G4P_GEGLU_MUL, &pc, sizeof pc, 1, 1, 1); }
    { G4PcOps pc = {0}; pc.p0 = dO.bda; pc.u0 = H; pc.f0 = 30.0f;
      g4_vk_dispatch(&vk, G4P_SOFTCAP_F32, &pc, sizeof pc, 1, 1, 1); }
    g4_vk_submit_wait(&vk);
    g4_vk_download_sync(&vk, hO, &dO, 0, sizeof hO);
    float serr = 0.0f;
    for (uint32_t i = 0; i < H; i++) {
      float ref = 30.0f * tanhf((g4_vk_gelu_host(hG[i]) * hU[i]) / 30.0f);
      float e = fabsf(hO[i] - ref);
      if (e > serr) serr = e;
    }
    if (serr > 1e-4f) fails++;
    fprintf(stderr, "  [selfcheck 2] Router Top-8 + GeGLU + Softcap(30): router_err=%.2e geglu_cap_err=%.2e\n", rerr, serr);
  }

  // Test 3: Hybrid Full-Attn (hd=512, V=K) QKV-Norm+RoPE + FlashDecode vs FlashPrefill parity
  {
    const uint32_t M = 4, n_head = 4, n_kv = 2, hd = 512;
    float* hQ = (float*)calloc((size_t)M * n_head * hd, sizeof(float));
    float* hK = (float*)calloc((size_t)M * n_kv * hd, sizeof(float));
    float* hQn = (float*)calloc(hd, sizeof(float));
    float* hKn = (float*)calloc(hd, sizeof(float));
    float* hRf = (float*)calloc(hd / 2, sizeof(float));
    float* hPref = (float*)calloc((size_t)M * n_head * hd, sizeof(float));
    float* hDec  = (float*)calloc((size_t)n_head * hd, sizeof(float));
    if (!hQ || !hK || !hQn || !hKn || !hRf || !hPref || !hDec) {
      free(hQ); free(hK); free(hQn); free(hKn); free(hRf); free(hPref); free(hDec);
      g4_vk_free(&vk);
      return 1;
    }
    for (uint32_t i = 0; i < M * n_head * hd; i++) hQ[i] = sinf((float)i * 0.013f);
    for (uint32_t i = 0; i < M * n_kv * hd; i++)   hK[i] = cosf((float)i * 0.017f);
    for (uint32_t i = 0; i < hd; i++) { hQn[i] = 1.0f + 0.01f * (float)(i & 7u); hKn[i] = 1.0f; }
    for (uint32_t p = 0; p < hd / 2; p++) hRf[p] = (p < hd / 4) ? powf(1000000.0f, -2.0f * (float)p / (float)hd) : 0.0f;

    G4VkAlloc dQ, dK, dQn, dKn, dRf, dKvK, dKvV, dOutP, dPartO, dPartML, dOutD;
    g4_vk_alloc_dev(&vk, (uint64_t)M * n_head * hd * 4ull, &dQ);
    g4_vk_alloc_dev(&vk, (uint64_t)M * n_kv * hd * 4ull, &dK);
    g4_vk_alloc_dev(&vk, (uint64_t)hd * 4ull, &dQn);
    g4_vk_alloc_dev(&vk, (uint64_t)hd * 4ull, &dKn);
    g4_vk_alloc_dev(&vk, (uint64_t)(hd / 2) * 4ull, &dRf);
    g4_vk_alloc_dev(&vk, (uint64_t)M * n_kv * hd * 2ull, &dKvK);
    g4_vk_alloc_dev(&vk, (uint64_t)M * n_kv * hd * 2ull, &dKvV);
    g4_vk_alloc_dev(&vk, (uint64_t)M * n_head * hd * 4ull, &dOutP);
    g4_vk_alloc_dev(&vk, (uint64_t)n_head * 4ull * hd * 4ull, &dPartO);
    g4_vk_alloc_dev(&vk, (uint64_t)n_head * 4ull * 8ull, &dPartML);
    g4_vk_alloc_dev(&vk, (uint64_t)n_head * hd * 4ull, &dOutD);
    g4_vk_upload_sync(&vk, &dQ, 0, hQ, (uint64_t)M * n_head * hd * 4ull);
    g4_vk_upload_sync(&vk, &dK, 0, hK, (uint64_t)M * n_kv * hd * 4ull);
    g4_vk_upload_sync(&vk, &dQn, 0, hQn, (uint64_t)hd * 4ull);
    g4_vk_upload_sync(&vk, &dKn, 0, hKn, (uint64_t)hd * 4ull);
    g4_vk_upload_sync(&vk, &dRf, 0, hRf, (uint64_t)(hd / 2) * 4ull);

    g4_vk_cmd_begin(&vk);
    { G4PcOps pc = {0};
      pc.p0 = dQ.bda; pc.p1 = dK.bda; pc.p2 = 0ull; pc.p3 = dQn.bda; pc.p4 = dKn.bda;
      pc.p5 = dRf.bda; pc.p6 = dKvK.bda; pc.p7 = dKvV.bda;
      pc.u0 = 0; pc.u1 = M; pc.u2 = n_head; pc.u3 = n_kv; pc.u4 = hd; pc.u5 = 0; pc.f0 = 1e-6f;
      g4_vk_dispatch(&vk, G4P_QKV_NORM_ROPE, &pc, sizeof pc, n_head + n_kv, M, 1); }
    { G4PcAttn pc = { dQ.bda, dKvK.bda, dKvV.bda, dOutP.bda, 0ull, 0, M, n_head, n_kv, hd, 0, 0 };
      g4_vk_dispatch(&vk, G4P_FLASH_PREFILL, &pc, sizeof pc, n_head, M, 1); }
    // Decode at pos = M-1 with split_k=2 using the last token's Q!
    { G4PcAttn pc = { dQ.bda + (uint64_t)(M - 1u) * n_head * hd * 4ull, dKvK.bda, dKvV.bda, dPartO.bda, dPartML.bda,
                      M - 1u, n_head, n_kv, hd, 0, 0, 2u };
      g4_vk_dispatch(&vk, G4P_FLASH_DECODE, &pc, sizeof pc, n_head, 2u, 1); }
    { G4PcAttn pc = { dPartO.bda, dPartML.bda, dOutD.bda, 0ull, 0ull, n_head, hd, 2u, 0, 0, 0, 0 };
      g4_vk_dispatch(&vk, G4P_FLASH_REDUCE_Q8, &pc, sizeof pc, n_head, 1, 1); }
    g4_vk_submit_wait(&vk);
    g4_vk_download_sync(&vk, hPref, &dOutP, 0, (uint64_t)M * n_head * hd * 4ull);
    g4_vk_download_sync(&vk, hDec, &dOutD, 0, (uint64_t)n_head * hd * 4ull);

    float aerr = 0.0f;
    const float* last_pref = hPref + (size_t)(M - 1u) * n_head * hd;
    for (uint32_t i = 0; i < n_head * hd; i++) {
      float e = fabsf(hDec[i] - last_pref[i]);
      if (e > aerr) aerr = e;
    }
    if (aerr > 1e-5f) fails++;
    fprintf(stderr, "  [selfcheck 3] Full-Attn hd=512 V=K proportional-RoPE Prefill vs Split-K Decode: max_err=%.2e\n", aerr);
    free(hQ); free(hK); free(hQn); free(hKn); free(hRf); free(hPref); free(hDec);
  }

  fprintf(stderr, "engine_vulkan --gemma4 --selfcheck: device='%s' (sg=%u dp4a=%d coopmat=%d) -> %s\n",
          vk.dev_name, vk.subgroup_size, vk.has_dp4a, vk.has_coopmat, fails == 0 ? "PASS (3/3)" : "FAIL");
  g4_vk_free(&vk);
  return fails == 0 ? 0 : 1;
}

int llb_gemma4_vk_is_gemma4(const char* gguf_path) {
  return g4_gguf_is_gemma4(gguf_path);
}

static ssize_t g4_vk_readline(char** line, size_t* cap, FILE* f) {
  if (!*line || *cap == 0) {
    *cap = 4096;
    *line = (char*)malloc(*cap);
    if (!*line) return -1;
  }
  size_t len = 0;
  for (;;) {
    int c = fgetc(f);
    if (c == EOF) {
      if (len == 0) return -1;
      break;
    }
    if (len + 2 >= *cap) {
      size_t ncap = (*cap) * 2u;
      if (ncap > (64u << 20)) return -1;
      char* nl = (char*)realloc(*line, ncap);
      if (!nl) return -1;
      *line = nl;
      *cap = ncap;
    }
    (*line)[len++] = (char)c;
    if (c == '\n') break;
  }
  (*line)[len] = 0;
  return (ssize_t)len;
}

int llb_gemma4_vulkan_main(int argc, char** argv) {
  const char* model_path = getenv("LLB_GGUF");
  const char* prompt = NULL;
  const char* ids_str = NULL;
  int ctx_cap = 4096;
  int max_tok = 64;
  int exact_mode = 0;
  int allow_coopmat = 1;
  int do_selfcheck = 0;
  int do_info = 0;
  int do_bench = 0;
  int do_serve = 0;
  int do_chat = 0;
  int dump_ids = 0;
  int bench_pp = 128;
  int bench_tg = 64;

  for (int i = 1; i < argc; i++) {
    const char* a = argv[i];
    if (!strcmp(a, "--gemma4")) continue;
    else if (!strcmp(a, "--selfcheck")) do_selfcheck = 1;
    else if (!strcmp(a, "--info")) do_info = 1;
    else if (!strcmp(a, "--bench")) do_bench = 1;
    else if (!strcmp(a, "--serve") || !strcmp(a, "--serve-stdio")) do_serve = 1;
    else if (!strcmp(a, "--exact")) exact_mode = 1;
    else if (!strcmp(a, "--no-coopmat")) allow_coopmat = 0;
    else if (!strcmp(a, "--chat")) do_chat = 1;
    else if (!strcmp(a, "--dump-ids")) dump_ids = 1;
    else if ((!strcmp(a, "--model") || !strcmp(a, "-m")) && i + 1 < argc) model_path = argv[++i];
    else if ((!strcmp(a, "--prompt") || !strcmp(a, "-p")) && i + 1 < argc) prompt = argv[++i];
    else if (!strcmp(a, "--ids") && i + 1 < argc) ids_str = argv[++i];
    else if ((!strcmp(a, "-n") || !strcmp(a, "--max-tokens")) && i + 1 < argc) max_tok = atoi(argv[++i]);
    else if (!strcmp(a, "--ctx") && i + 1 < argc) ctx_cap = atoi(argv[++i]);
    else if (!strcmp(a, "--pp") && i + 1 < argc) bench_pp = atoi(argv[++i]);
    else if (!strcmp(a, "--tg") && i + 1 < argc) bench_tg = atoi(argv[++i]);
    else if (a[0] != '-' && !model_path) model_path = a;
  }

  if (do_selfcheck) return g4_vk_run_selfcheck(allow_coopmat);
  if (!model_path || !*model_path) {
    fprintf(stderr, "usage: engine_vulkan --gemma4 [--selfcheck | MODEL.gguf [--prompt TEXT | --ids CSV] [-n N] [--ctx N] [--exact] [--bench --pp N --tg N]]\n");
    return 1;
  }

  if (do_info) {
    G4ModelMeta meta;
    char err[256] = {0};
    if (g4_model_open(&meta, model_path, err, sizeof err) != 0) {
      fprintf(stderr, "engine_vulkan --gemma4 --info: %s\n", err);
      return 1;
    }
    printf("arch=%s name=%s layers=%d embd=%d vocab=%d experts=%d topk=%d head_swa=%d head_full=%d swa_win=%d softcap=%.1f tensors=%zu\n",
           meta.hp.arch, meta.hp.name, meta.hp.n_layer, meta.hp.n_embd, meta.hp.n_vocab,
           meta.hp.n_expert, meta.hp.n_expert_used, meta.hp.head_dim_swa, meta.hp.head_dim_full,
           meta.hp.sliding_window, meta.hp.final_logit_softcapping, meta.n_tensors);
    g4_model_close(&meta);
    return 0;
  }

  struct sigaction sa;
  memset(&sa, 0, sizeof sa);
  sa.sa_handler = g4_vk_on_sigusr1;
  sigaction(SIGUSR1, &sa, NULL);

  G4VkRuntime rt;
  char err[256] = {0};
  if (g4_vk_rt_init(&rt, model_path, ctx_cap, exact_mode, allow_coopmat, err, sizeof err) != 0) {
    fprintf(stderr, "engine_vulkan --gemma4: %s\n", err);
    return 1;
  }

  if (do_serve) {
    char* line = NULL;
    size_t lcap = 0;
    int32_t* pids = (int32_t*)malloc((size_t)rt.ctx_cap * sizeof(int32_t));
    int32_t* gids = (int32_t*)malloc(65536u * sizeof(int32_t));
    if (!pids || !gids) { free(pids); free(gids); g4_vk_rt_free(&rt); return 1; }
    while (g4_vk_readline(&line, &lcap, stdin) > 0) {
      g_g4_vk_cancel = 0;
      const char* jerr = NULL;
      jv* req = json_parse(line, &jerr);
      if (!req || req->type != J_OBJ) { json_free(req); continue; }
      int saved_exact = rt.exact_mode;
      const jv* tier_j = json_get(req, "tier");
      if (tier_j && tier_j->type == J_STR && !strcmp(tier_j->str, "exact")) rt.exact_mode = 1;
      const jv* bench_j = json_get(req, "bench");
      if (bench_j && bench_j->type == J_BOOL && bench_j->b) {
        const jv* pp_j = json_get(req, "pp");
        const jv* tg_j = json_get(req, "tg");
        int pp = (pp_j && pp_j->type == J_NUM && pp_j->num >= 1.0 && pp_j->num <= (double)rt.ctx_cap) ? (int)pp_j->num : 128;
        int tg = (tg_j && tg_j->type == J_NUM && tg_j->num >= 1.0 && tg_j->num <= 4096.0) ? (int)tg_j->num : 64;
        if (pp + tg > rt.ctx_cap) {
          fputs("{\"error\":\"pp+tg exceeds ctx\"}\n", stdout); fflush(stdout);
        } else {
          pids[0] = rt.meta.hp.bos_token_id;
          for (int i = 1; i < pp; i++) pids[i] = 500 + (i % 1000);
          int32_t tok = 0;
          rt.pos = 0;
          double tp0 = g4_vk_now_ms();
          int okp = (g4_vk_prefill_ids(&rt, pids, pp, &tok, NULL) == 0);
          double tp1 = g4_vk_now_ms();
          double tt0 = g4_vk_now_ms();
          for (int s = 0; okp && s < tg; s++) {
            if (g4_vk_forward_chunk(&rt, &tok, 1, &tok, NULL) != 0) okp = 0;
          }
          double tt1 = g4_vk_now_ms();
          double pp_ms = tp1 - tp0, tg_ms = tt1 - tt0;
          printf("{\"ok\":%s,\"pp\":%d,\"pp_ms\":%.3f,\"pp_tok_s\":%.2f,\"tg\":%d,\"tg_ms\":%.3f,\"tg_tok_s\":%.2f,\"coopmat\":%d,\"exact\":%d}\n",
                 okp ? "true" : "false", pp, pp_ms, (double)pp * 1000.0 / (pp_ms > 1e-6 ? pp_ms : 1e-6),
                 tg, tg_ms, (double)tg * 1000.0 / (tg_ms > 1e-6 ? tg_ms : 1e-6), rt.use_coopmat, rt.exact_mode);
          fflush(stdout);
        }
        rt.exact_mode = saved_exact;
        json_free(req);
        continue;
      }
      const jv* ids_j = json_get(req, "ids");
      const jv* pr_j  = json_get(req, "prompt");
      const jv* n_j   = json_get(req, "n");
      int req_n = (n_j && n_j->type == J_NUM && n_j->num >= 1.0) ? (n_j->num > 65535.0 ? 65535 : (int)n_j->num) : 64;
      int pn = 0, bad = 0;
      if (ids_j && ids_j->type == J_ARR) {
        if (ids_j->n > (size_t)rt.ctx_cap) { bad = 1; }
        else {
          for (size_t i = 0; i < ids_j->n; i++) {
            if (!ids_j->items[i] || ids_j->items[i]->type != J_NUM) { bad = 1; break; }
            double v = ids_j->items[i]->num;
            if (v < 0.0 || v >= (double)rt.meta.hp.n_vocab || floor(v) != v) { bad = 1; break; }
            pids[pn++] = (int32_t)v;
          }
        }
      } else if (pr_j && pr_j->type == J_STR) {
        pn = g4_tok_encode(&rt.meta.tok, pr_j->str, 1, pids, rt.ctx_cap);
      }
      if (bad || pn <= 0 || pn > rt.ctx_cap) {
        fputs("{\"error\":\"invalid prompt or ids\"}\n", stdout); fflush(stdout);
        rt.exact_mode = saved_exact; json_free(req); continue;
      }
      rt.pos = 0;
      int32_t tok = 0;
      double tp0 = g4_vk_now_ms();
      int okp = (g4_vk_prefill_ids(&rt, pids, pn, &tok, NULL) == 0);
      double tp1 = g4_vk_now_ms();
      int ng = 0;
      double tt0 = g4_vk_now_ms();
      for (int s = 0; okp && s < req_n && !g_g4_vk_cancel; s++) {
        gids[ng++] = tok;
        if (tok == rt.meta.hp.eos_token_id || tok == rt.meta.hp.eot_token_id) break;
        if (s + 1 >= req_n || rt.pos >= rt.ctx_cap) break;
        if (g4_vk_forward_chunk(&rt, &tok, 1, &tok, NULL) != 0) { okp = 0; break; }
      }
      double tt1 = g4_vk_now_ms();
      double pp_ms = tp1 - tp0, tg_ms = tt1 - tt0;
      printf("{\"ok\":%s,\"prompt_n\":%d,\"pp_ms\":%.3f,\"gen_n\":%d,\"tg_ms\":%.3f,\"tg_tok_s\":%.2f,\"exact\":%d,\"gen_ids\":[",
             okp ? "true" : "false", pn, pp_ms, ng, tg_ms,
             ng > 1 ? (double)(ng - 1) * 1000.0 / (tg_ms > 1e-6 ? tg_ms : 1e-6) : 0.0, rt.exact_mode);
      for (int i = 0; i < ng; i++) printf("%s%d", i ? "," : "", gids[i]);
      printf("]}\n");
      fflush(stdout);
      rt.exact_mode = saved_exact;
      json_free(req);
    }
    free(line); free(gids); free(pids);
    g4_vk_rt_free(&rt);
    return 0;
  }

  if (do_bench) {
    if (bench_pp < 1) bench_pp = 1;
    if (bench_tg < 1) bench_tg = 1;
    if (bench_pp + bench_tg > rt.ctx_cap) {
      fprintf(stderr, "engine_vulkan --gemma4 --bench: pp+tg exceeds ctx %d\n", rt.ctx_cap);
      g4_vk_rt_free(&rt);
      return 1;
    }
    int32_t* pids = (int32_t*)malloc((size_t)bench_pp * sizeof(int32_t));
    if (!pids) { g4_vk_rt_free(&rt); return 1; }
    pids[0] = rt.meta.hp.bos_token_id;
    for (int i = 1; i < bench_pp; i++) pids[i] = 500 + (i % 1000);
    // Warmup 1 token
    int32_t tok = 0;
    rt.pos = 0;
    if (g4_vk_forward_chunk(&rt, pids, 1, &tok, NULL) != 0) { free(pids); g4_vk_rt_free(&rt); return 1; }
    rt.pos = 0;
    double tp0 = g4_vk_now_ms();
    if (g4_vk_prefill_ids(&rt, pids, bench_pp, &tok, NULL) != 0) { free(pids); g4_vk_rt_free(&rt); return 1; }
    double tp1 = g4_vk_now_ms();
    double tt0 = g4_vk_now_ms();
    for (int s = 0; s < bench_tg; s++) {
      if (g4_vk_forward_chunk(&rt, &tok, 1, &tok, NULL) != 0) { free(pids); g4_vk_rt_free(&rt); return 1; }
    }
    double tt1 = g4_vk_now_ms();
    double pp_ms = tp1 - tp0, tg_ms = tt1 - tt0;
    printf("{\"backend\":\"vulkan\",\"device\":\"%s\",\"coopmat\":%d,\"exact\":%d,\"pp\":%d,\"pp_ms\":%.3f,\"pp_tok_s\":%.2f,\"tg\":%d,\"tg_ms\":%.3f,\"tg_tok_s\":%.2f}\n",
           rt.vk.dev_name, rt.use_coopmat, rt.exact_mode, bench_pp, pp_ms,
           (double)bench_pp * 1000.0 / (pp_ms > 1e-6 ? pp_ms : 1e-6),
           bench_tg, tg_ms, (double)bench_tg * 1000.0 / (tg_ms > 1e-6 ? tg_ms : 1e-6));
    free(pids);
    g4_vk_rt_free(&rt);
    return 0;
  }

  // Parse prompt or raw IDs
  int32_t* p_ids = (int32_t*)malloc((size_t)rt.ctx_cap * sizeof(int32_t));
  if (!p_ids) { g4_vk_rt_free(&rt); return 1; }
  int pn = 0;
  if (ids_str && *ids_str) {
    const char* p = ids_str;
    while (*p && pn < rt.ctx_cap) {
      while (*p && (*p == ',' || *p == ' ' || *p == '[' || *p == ']')) p++;
      if (!*p) break;
      char* end = NULL;
      long v = strtol(p, &end, 10);
      if (end == p) break;
      p_ids[pn++] = (int32_t)v;
      p = end;
    }
  } else {
    const char* txt = prompt ? prompt : "Explain in two sentences why quicksort has O(n log n) average time complexity.";
    if (do_chat) {
      size_t cap = strlen(txt) + 256;
      char* wrapped = (char*)malloc(cap);
      if (!wrapped) { free(p_ids); g4_vk_rt_free(&rt); return 1; }
      snprintf(wrapped, cap, "<|turn>user\n%s<turn|>\n<|turn>model\n<|channel>thought\n<channel|>", txt);
      pn = g4_tok_encode(&rt.meta.tok, wrapped, 1, p_ids, rt.ctx_cap);
      free(wrapped);
    } else {
      pn = g4_tok_encode(&rt.meta.tok, txt, 1, p_ids, rt.ctx_cap);
    }
  }
  if (pn <= 0) {
    fprintf(stderr, "engine_vulkan --gemma4: empty prompt\n");
    free(p_ids); g4_vk_rt_free(&rt); return 1;
  }

  int32_t* gen_ids = (int32_t*)malloc((size_t)(max_tok > 0 ? max_tok : 1) * sizeof(int32_t));
  if (!gen_ids) { free(p_ids); g4_vk_rt_free(&rt); return 1; }

  int32_t tok = 0;
  double tp0 = g4_vk_now_ms();
  if (g4_vk_prefill_ids(&rt, p_ids, pn, &tok, NULL) != 0) {
    fprintf(stderr, "engine_vulkan --gemma4: prefill failed\n");
    free(gen_ids); free(p_ids); g4_vk_rt_free(&rt); return 1;
  }
  double tp1 = g4_vk_now_ms();
  int n_gen = 0;
  double tt0 = g4_vk_now_ms();
  for (int s = 0; s < max_tok && !g_g4_vk_cancel; s++) {
    gen_ids[n_gen++] = tok;
    if (!dump_ids) {
      char piece[256];
      int pl = g4_tok_piece(&rt.meta.tok, tok, piece, sizeof piece, 1);
      if (pl > 0) fwrite(piece, 1, (size_t)pl, stdout);
      fflush(stdout);
    }
    if (tok == rt.meta.hp.eos_token_id || tok == rt.meta.hp.eot_token_id) break;
    if (s + 1 >= max_tok || rt.pos >= rt.ctx_cap) break;
    if (g4_vk_forward_chunk(&rt, &tok, 1, &tok, NULL) != 0) break;
  }
  double tt1 = g4_vk_now_ms();
  double pp_ms = tp1 - tp0, tg_ms = tt1 - tt0;

  if (dump_ids) {
    printf("{\"backend\":\"vulkan\",\"device\":\"%s\",\"coopmat\":%d,\"exact\":%d,\"prompt_n\":%d,\"pp_ms\":%.3f,\"pp_tok_s\":%.2f,\"gen_n\":%d,\"tg_ms\":%.3f,\"tg_tok_s\":%.2f,\"gen_ids\":[",
           rt.vk.dev_name, rt.use_coopmat, rt.exact_mode, pn, pp_ms,
           (double)pn * 1000.0 / (pp_ms > 1e-6 ? pp_ms : 1e-6),
           n_gen, tg_ms, n_gen > 1 ? (double)(n_gen - 1) * 1000.0 / (tg_ms > 1e-6 ? tg_ms : 1e-6) : 0.0);
    for (int i = 0; i < n_gen; i++) printf("%s%d", i ? "," : "", gen_ids[i]);
    printf("]}\n");
  } else {
    fprintf(stderr, "\n[vulkan-gemma4] pp=%d in %.2f ms (%.1f tok/s), tg=%d in %.2f ms (%.2f tok/s)\n",
            pn, pp_ms, (double)pn * 1000.0 / (pp_ms > 1e-6 ? pp_ms : 1e-6),
            n_gen, tg_ms, n_gen > 1 ? (double)(n_gen - 1) * 1000.0 / (tg_ms > 1e-6 ? tg_ms : 1e-6) : 0.0);
  }

  free(gen_ids);
  free(p_ids);
  g4_vk_rt_free(&rt);
  return 0;
}
