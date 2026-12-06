// quant/euq_vk.h — Native Cross-Vendor Vulkan 1.3 (BDA + DP4A) Runtime for `.eukc` v1 Quantization
// Implements GPU compute execution for:
//   - EUQ-H4   : Block-64/128 Hadamard FWHT + W4A8 & W4A4 DP4A linear (`euq_vk_run_h4`)
//   - EUQ-MM4  : Outlier-Channel-Split ViT (FP16 hot lane + FWHT-64 INT4 DP4A bulk) (`euq_vk_run_mm4`)
//   - EUQ-SVD4 : SmoothQuant + Low-Rank FP16 (U@V) + 128B swizzled W4A4 / StepMix W6A8 (`euq_vk_run_svd4`)
// Zero descriptor sets (100% Buffer Device Address + 96B push constants); works on RTX 3090, AMD, Intel & Mesa Lavapipe.
#ifndef EUREKA_EUQ_VK_H
#define EUREKA_EUQ_VK_H

#include <vulkan/vulkan.h>
#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "euq_vk_spv.h"
#include "euq_llm.h"
#include "euq_mm.h"
#include "euq_dit.h"

#ifdef __cplusplus
extern "C" {
#endif

enum {
  EUQ_VKP_H4_FWHT_QUANT = 0,
  EUQ_VKP_H4_GEMV,
  EUQ_VKP_MM4_PREP,
  EUQ_VKP_MM4_GEMM,
  EUQ_VKP_SVD4_PREP,
  EUQ_VKP_SVD4_GEMM,
  EUQ_VKP_COUNT
};

typedef struct {
  VkBuffer        buf;
  VkDeviceMemory  mem;
  VkDeviceAddress bda;
  uint64_t        bytes;
} EuqVkBuf;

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
  VkPipeline       pipes[EUQ_VKP_COUNT];
  VkPhysicalDeviceMemoryProperties mem_props;
  char             dev_name[256];
  uint32_t         subgroup_size;
  int              has_dp4a;
} EuqVkCtx;

typedef struct {
  uint64_t p0, p1, p2, p3, p4, p5, p6, p7;
  uint32_t u0, u1, u2, u3, u4, u5, u6, u7;
} EuqVkPc;

static inline int euq_vk_strcasestr(const char* hay, const char* needle) {
  if (!hay || !needle || !*needle) return 0;
  size_t nl = strlen(needle);
  for (const char* p = hay; *p; p++) {
    size_t k = 0;
    while (k < nl && p[k] && tolower((unsigned char)p[k]) == tolower((unsigned char)needle[k])) k++;
    if (k == nl) return 1;
  }
  return 0;
}

static inline uint32_t euq_vk_find_mem(const EuqVkCtx* vk, uint32_t bits,
                                       VkMemoryPropertyFlags req, VkMemoryPropertyFlags pref) {
  for (uint32_t i = 0; i < vk->mem_props.memoryTypeCount; i++) {
    if ((bits & (1u << i)) && ((vk->mem_props.memoryTypes[i].propertyFlags & (req | pref)) == (req | pref))) return i;
  }
  for (uint32_t i = 0; i < vk->mem_props.memoryTypeCount; i++) {
    if ((bits & (1u << i)) && ((vk->mem_props.memoryTypes[i].propertyFlags & req) == req)) return i;
  }
  return UINT32_MAX;
}

static inline void euq_vk_buf_free(EuqVkCtx* vk, EuqVkBuf* b) {
  if (!vk || !vk->dev || !b) return;
  if (b->buf) vkDestroyBuffer(vk->dev, b->buf, NULL);
  if (b->mem) vkFreeMemory(vk->dev, b->mem, NULL);
  memset(b, 0, sizeof *b);
}

static inline int euq_vk_buf_alloc(EuqVkCtx* vk, uint64_t bytes, EuqVkBuf* out) {
  memset(out, 0, sizeof *out);
  uint64_t sz = (bytes < 64ull) ? 64ull : ((bytes + 15ull) & ~15ull);
  VkBufferCreateInfo bci = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO };
  bci.size = sz;
  bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
              VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
  bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  if (vkCreateBuffer(vk->dev, &bci, NULL, &out->buf) != VK_SUCCESS) return -1;

  VkMemoryRequirements mr;
  vkGetBufferMemoryRequirements(vk->dev, out->buf, &mr);
  uint32_t mt = euq_vk_find_mem(vk, mr.memoryTypeBits,
      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
      VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
  if (mt == UINT32_MAX) { euq_vk_buf_free(vk, out); return -1; }

  VkMemoryAllocateFlagsInfo afi = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO };
  afi.flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT;
  VkMemoryAllocateInfo mai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO };
  mai.pNext = &afi;
  mai.allocationSize = mr.size;
  mai.memoryTypeIndex = mt;
  if (vkAllocateMemory(vk->dev, &mai, NULL, &out->mem) != VK_SUCCESS ||
      vkBindBufferMemory(vk->dev, out->buf, out->mem, 0) != VK_SUCCESS) {
    euq_vk_buf_free(vk, out);
    return -1;
  }
  VkBufferDeviceAddressInfo bdi = { .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO };
  bdi.buffer = out->buf;
  out->bda = vkGetBufferDeviceAddress(vk->dev, &bdi);
  out->bytes = bytes;
  return 0;
}

static inline int euq_vk_buf_upload(EuqVkCtx* vk, const EuqVkBuf* dst, const void* src, uint64_t bytes) {
  if (bytes == 0) return 0;
  void* p = NULL;
  if (vkMapMemory(vk->dev, dst->mem, 0, bytes, 0, &p) != VK_SUCCESS) return -1;
  memcpy(p, src, (size_t)bytes);
  vkUnmapMemory(vk->dev, dst->mem);
  return 0;
}

static inline int euq_vk_buf_download(EuqVkCtx* vk, void* dst, const EuqVkBuf* src, uint64_t bytes) {
  if (bytes == 0) return 0;
  void* p = NULL;
  if (vkMapMemory(vk->dev, src->mem, 0, bytes, 0, &p) != VK_SUCCESS) return -1;
  memcpy(dst, p, (size_t)bytes);
  vkUnmapMemory(vk->dev, src->mem);
  return 0;
}

static inline void euq_vk_free(EuqVkCtx* vk) {
  if (!vk) return;
  if (vk->dev) vkDeviceWaitIdle(vk->dev);
  for (int i = 0; i < EUQ_VKP_COUNT; i++) {
    if (vk->pipes[i]) { vkDestroyPipeline(vk->dev, vk->pipes[i], NULL); vk->pipes[i] = VK_NULL_HANDLE; }
  }
  if (vk->layout)   { vkDestroyPipelineLayout(vk->dev, vk->layout, NULL); vk->layout = VK_NULL_HANDLE; }
  if (vk->fence)    { vkDestroyFence(vk->dev, vk->fence, NULL); vk->fence = VK_NULL_HANDLE; }
  if (vk->cmd_pool) { vkDestroyCommandPool(vk->dev, vk->cmd_pool, NULL); vk->cmd_pool = VK_NULL_HANDLE; }
  if (vk->dev)      { vkDestroyDevice(vk->dev, NULL); vk->dev = VK_NULL_HANDLE; }
  if (vk->inst)     { vkDestroyInstance(vk->inst, NULL); vk->inst = VK_NULL_HANDLE; }
}

static inline int euq_vk_init(EuqVkCtx* vk, char* err, size_t err_cap) {
  memset(vk, 0, sizeof *vk);
  VkApplicationInfo ai = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO };
  ai.pApplicationName = "eureka-euq-vulkan";
  ai.apiVersion = VK_API_VERSION_1_3;
  VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
  ici.pApplicationInfo = &ai;
  if (vkCreateInstance(&ici, NULL, &vk->inst) != VK_SUCCESS) {
    if (err && err_cap) snprintf(err, err_cap, "vkCreateInstance(1.3) failed");
    return -1;
  }

  uint32_t ndev = 0;
  vkEnumeratePhysicalDevices(vk->inst, &ndev, NULL);
  if (ndev == 0) {
    if (err && err_cap) snprintf(err, err_cap, "no Vulkan devices");
    euq_vk_free(vk); return -1;
  }
  VkPhysicalDevice devs[16];
  if (ndev > 16) ndev = 16;
  vkEnumeratePhysicalDevices(vk->inst, &ndev, devs);

  const char* want = getenv("LLB_VULKAN_DEVICE");
  if (!want || !*want) want = getenv("EC_VULKAN_DEVICE");
  int best = -1, best_sc = -1;
  for (uint32_t i = 0; i < ndev; i++) {
    VkPhysicalDeviceProperties p;
    vkGetPhysicalDeviceProperties(devs[i], &p);
    if (want && *want && !euq_vk_strcasestr(p.deviceName, want)) continue;
    int sc = (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) ? 300 :
             (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) ? 200 : 100;
    if (p.apiVersion >= VK_API_VERSION_1_3) sc += 50;
    if (sc > best_sc) { best_sc = sc; best = (int)i; }
  }
  if (best < 0) {
    if (err && err_cap) snprintf(err, err_cap, "no matching Vulkan device");
    euq_vk_free(vk); return -1;
  }
  vk->phys = devs[best];

  VkPhysicalDeviceSubgroupProperties sgp = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES };
  VkPhysicalDeviceProperties2 p2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &sgp };
  vkGetPhysicalDeviceProperties2(vk->phys, &p2);
  snprintf(vk->dev_name, sizeof vk->dev_name, "%s", p2.properties.deviceName);
  vk->subgroup_size = sgp.subgroupSize ? sgp.subgroupSize : 32;
  vkGetPhysicalDeviceMemoryProperties(vk->phys, &vk->mem_props);

  VkPhysicalDeviceVulkan13Features f13_q = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES };
  VkPhysicalDeviceVulkan12Features f12_q = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &f13_q };
  VkPhysicalDeviceFeatures2 f2_q = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f12_q };
  vkGetPhysicalDeviceFeatures2(vk->phys, &f2_q);
  if (!f12_q.bufferDeviceAddress || !f2_q.features.shaderInt64) {
    if (err && err_cap) snprintf(err, err_cap, "Vulkan device lacks BDA/int64");
    euq_vk_free(vk); return -1;
  }
  vk->has_dp4a = f13_q.shaderIntegerDotProduct ? 1 : 0;

  uint32_t nqf = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(vk->phys, &nqf, NULL);
  VkQueueFamilyProperties qfp[16];
  if (nqf > 16) nqf = 16;
  vkGetPhysicalDeviceQueueFamilyProperties(vk->phys, &nqf, qfp);
  vk->qfam = UINT32_MAX;
  for (uint32_t i = 0; i < nqf; i++) {
    if (qfp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { vk->qfam = i; break; }
  }
  if (vk->qfam == UINT32_MAX) { euq_vk_free(vk); return -1; }

  float prio = 1.0f;
  VkDeviceQueueCreateInfo qci = { .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO };
  qci.queueFamilyIndex = vk->qfam;
  qci.queueCount = 1;
  qci.pQueuePriorities = &prio;

  VkPhysicalDeviceVulkan13Features f13 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES };
  f13.shaderIntegerDotProduct = f13_q.shaderIntegerDotProduct;
  VkPhysicalDeviceVulkan12Features f12 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, .pNext = &f13 };
  f12.bufferDeviceAddress = VK_TRUE;
  f12.shaderInt8 = f12_q.shaderInt8;
  f12.storageBuffer8BitAccess = f12_q.storageBuffer8BitAccess;
  VkPhysicalDevice16BitStorageFeatures f16s = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES, .pNext = &f12 };
  f16s.storageBuffer16BitAccess = VK_TRUE;
  VkPhysicalDeviceFeatures2 f2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f16s };
  f2.features.shaderInt64 = VK_TRUE;
  f2.features.shaderInt16 = f2_q.features.shaderInt16;

  VkDeviceCreateInfo dci = { .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
  dci.pNext = &f2;
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &qci;
  if (vkCreateDevice(vk->phys, &dci, NULL, &vk->dev) != VK_SUCCESS) {
    if (err && err_cap) snprintf(err, err_cap, "vkCreateDevice failed");
    euq_vk_free(vk); return -1;
  }
  vkGetDeviceQueue(vk->dev, vk->qfam, 0, &vk->queue);

  VkCommandPoolCreateInfo cpci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
  cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  cpci.queueFamilyIndex = vk->qfam;
  VkCommandBufferAllocateInfo cbai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
  cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cbai.commandBufferCount = 1;
  VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
  VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(EuqVkPc) };
  VkPipelineLayoutCreateInfo plci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
  plci.pushConstantRangeCount = 1;
  plci.pPushConstantRanges = &pcr;

  if (vkCreateCommandPool(vk->dev, &cpci, NULL, &vk->cmd_pool) != VK_SUCCESS) { euq_vk_free(vk); return -1; }
  cbai.commandPool = vk->cmd_pool;
  if (vkAllocateCommandBuffers(vk->dev, &cbai, &vk->cmd) != VK_SUCCESS ||
      vkCreateFence(vk->dev, &fci, NULL, &vk->fence) != VK_SUCCESS ||
      vkCreatePipelineLayout(vk->dev, &plci, NULL, &vk->layout) != VK_SUCCESS) {
    euq_vk_free(vk); return -1;
  }

  static const struct { const uint32_t* spv; size_t bytes; const char* name; } spvs[EUQ_VKP_COUNT] = {
    { euq_vk_spv_h4_fwht_quant, sizeof euq_vk_spv_h4_fwht_quant, "h4_fwht_quant" },
    { euq_vk_spv_h4_gemv,       sizeof euq_vk_spv_h4_gemv,       "h4_gemv" },
    { euq_vk_spv_mm4_prep,      sizeof euq_vk_spv_mm4_prep,      "mm4_prep" },
    { euq_vk_spv_mm4_gemm,      sizeof euq_vk_spv_mm4_gemm,      "mm4_gemm" },
    { euq_vk_spv_svd4_prep,     sizeof euq_vk_spv_svd4_prep,     "svd4_prep" },
    { euq_vk_spv_svd4_gemm,     sizeof euq_vk_spv_svd4_gemm,     "svd4_gemm" },
  };
  for (int i = 0; i < EUQ_VKP_COUNT; i++) {
    VkShaderModuleCreateInfo smci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
    smci.codeSize = spvs[i].bytes;
    smci.pCode = spvs[i].spv;
    VkShaderModule sm = VK_NULL_HANDLE;
    if (vkCreateShaderModule(vk->dev, &smci, NULL, &sm) != VK_SUCCESS) {
      if (err && err_cap) snprintf(err, err_cap, "vkCreateShaderModule(%s) failed", spvs[i].name);
      euq_vk_free(vk); return -1;
    }
    VkComputePipelineCreateInfo pci = { .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    pci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pci.stage.module = sm;
    pci.stage.pName = "main";
    pci.layout = vk->layout;
    VkResult pr = vkCreateComputePipelines(vk->dev, VK_NULL_HANDLE, 1, &pci, NULL, &vk->pipes[i]);
    vkDestroyShaderModule(vk->dev, sm, NULL);
    if (pr != VK_SUCCESS) {
      if (err && err_cap) snprintf(err, err_cap, "vkCreateComputePipelines(%s) failed", spvs[i].name);
      euq_vk_free(vk); return -1;
    }
  }
  return 0;
}

static inline int euq_vk_exec_2stage(EuqVkCtx* vk,
                                     int pipe0, const EuqVkPc* pc0, uint32_t g0x, uint32_t g0y,
                                     int pipe1, const EuqVkPc* pc1, uint32_t g1x, uint32_t g1y) {
  vkResetCommandBuffer(vk->cmd, 0);
  VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  if (vkBeginCommandBuffer(vk->cmd, &bi) != VK_SUCCESS) return -1;

  vkCmdBindPipeline(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk->pipes[pipe0]);
  vkCmdPushConstants(vk->cmd, vk->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(EuqVkPc), pc0);
  vkCmdDispatch(vk->cmd, g0x, g0y, 1);

  VkMemoryBarrier mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER };
  mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  vkCmdPipelineBarrier(vk->cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);

  vkCmdBindPipeline(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk->pipes[pipe1]);
  vkCmdPushConstants(vk->cmd, vk->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(EuqVkPc), pc1);
  vkCmdDispatch(vk->cmd, g1x, g1y, 1);

  if (vkEndCommandBuffer(vk->cmd) != VK_SUCCESS) return -1;
  vkResetFences(vk->dev, 1, &vk->fence);
  VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO };
  si.commandBufferCount = 1;
  si.pCommandBuffers = &vk->cmd;
  if (vkQueueSubmit(vk->queue, 1, &si, vk->fence) != VK_SUCCESS) return -1;
  if (vkWaitForFences(vk->dev, 1, &vk->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return -1;
  return 0;
}

// ---- EUQ-H4 Vulkan Execution (W4A8 when act_bits==8, W4A4 when act_bits==4) ----
static inline int euq_vk_run_h4(EuqVkCtx* vk, const uint8_t* W_euq, size_t W_bytes,
                                uint32_t M, uint32_t N, uint32_t K,
                                const EuqLlmSpec* spec, const float* X_f32,
                                uint32_t act_bits, float* Y_out) {
  EuqLlmLayout L;
  if (!vk || !W_euq || !spec || !X_f32 || !Y_out) return -1;
  if (euq_llm_mat_layout(spec, N, K, &L) != 0 || W_bytes < L.total_bytes) return -1;

  EuqVkBuf dW, dX, dXq, dY;
  memset(&dW, 0, sizeof dW); memset(&dX, 0, sizeof dX);
  memset(&dXq, 0, sizeof dXq); memset(&dY, 0, sizeof dY);
  int rc = -1;
  if (euq_vk_buf_alloc(vk, L.total_bytes, &dW) == 0 &&
      euq_vk_buf_alloc(vk, (uint64_t)M * K * 4ull, &dX) == 0 &&
      euq_vk_buf_alloc(vk, (uint64_t)M * (K >> 5) * 48ull, &dXq) == 0 &&
      euq_vk_buf_alloc(vk, (uint64_t)M * N * 4ull, &dY) == 0 &&
      euq_vk_buf_upload(vk, &dW, W_euq, L.total_bytes) == 0 &&
      euq_vk_buf_upload(vk, &dX, X_f32, (uint64_t)M * K * 4ull) == 0) {
    uint32_t B = spec->hadamard_blk ? spec->hadamard_blk : 64u;
    EuqVkPc pc0 = { dX.bda, dXq.bda, 0, 0, 0, 0, 0, 0,
                    M, K, spec->hadamard_blk, spec->rht_seed, act_bits, 0, 0, 0 };
    EuqVkPc pc1 = { dW.bda + L.plane_off[0], dW.bda + L.plane_off[1], dXq.bda, dY.bda, 0, 0, 0, 0,
                    M, N, K, spec->group_size, spec->flags, 0, 0, 0 };
    if (euq_vk_exec_2stage(vk, EUQ_VKP_H4_FWHT_QUANT, &pc0, K / B, M,
                               EUQ_VKP_H4_GEMV, &pc1, (N + 3u) / 4u, M) == 0 &&
        euq_vk_buf_download(vk, Y_out, &dY, (uint64_t)M * N * 4ull) == 0) {
      rc = 0;
    }
  }
  euq_vk_buf_free(vk, &dY); euq_vk_buf_free(vk, &dXq);
  euq_vk_buf_free(vk, &dX); euq_vk_buf_free(vk, &dW);
  return rc;
}

// ---- EUQ-MM4 Vulkan Execution (Outlier-Split FP16 Hot + FWHT-64 INT4 Bulk) ----
static inline int euq_vk_run_mm4(EuqVkCtx* vk, const euq_mm_packed_t* p,
                                 const float* X_f32, const float* bias,
                                 uint32_t M, uint32_t act_bits, float* Y_out) {
  if (!vk || !p || !X_f32 || !Y_out || p->fmt != EUQ_FMT_MM4_OUTLIER) return -1;
  uint32_t N = (uint32_t)p->N, K = (uint32_t)p->K;
  uint32_t K_hot = (uint32_t)p->K_hot, K_bulk = (uint32_t)p->K_bulk, Kbp = (uint32_t)p->K_bulk_pad;

  EuqVkBuf dX, dXq, dXsc, dBq, dBsc, dHot, dMap, dY;
  memset(&dX, 0, sizeof dX); memset(&dXq, 0, sizeof dXq); memset(&dXsc, 0, sizeof dXsc);
  memset(&dBq, 0, sizeof dBq); memset(&dBsc, 0, sizeof dBsc); memset(&dHot, 0, sizeof dHot);
  memset(&dMap, 0, sizeof dMap); memset(&dY, 0, sizeof dY);
  int rc = -1;
  if (euq_vk_buf_alloc(vk, (uint64_t)M * K * 4ull, &dX) == 0 &&
      euq_vk_buf_alloc(vk, (uint64_t)M * Kbp, &dXq) == 0 &&
      euq_vk_buf_alloc(vk, (uint64_t)M * 4ull, &dXsc) == 0 &&
      euq_vk_buf_alloc(vk, p->bulk_q_bytes, &dBq) == 0 &&
      euq_vk_buf_alloc(vk, p->bulk_scales_bytes, &dBsc) == 0 &&
      euq_vk_buf_alloc(vk, p->hot_w_bytes ? p->hot_w_bytes : 64ull, &dHot) == 0 &&
      euq_vk_buf_alloc(vk, p->chan_map_bytes, &dMap) == 0 &&
      euq_vk_buf_alloc(vk, (uint64_t)M * N * 4ull, &dY) == 0 &&
      euq_vk_buf_upload(vk, &dX, X_f32, (uint64_t)M * K * 4ull) == 0 &&
      euq_vk_buf_upload(vk, &dBq, p->bulk_q, p->bulk_q_bytes) == 0 &&
      euq_vk_buf_upload(vk, &dBsc, p->bulk_scales, p->bulk_scales_bytes) == 0 &&
      (p->hot_w_bytes == 0 || euq_vk_buf_upload(vk, &dHot, p->hot_w_f16, p->hot_w_bytes) == 0) &&
      euq_vk_buf_upload(vk, &dMap, p->chan_map, p->chan_map_bytes) == 0) {
    EuqVkPc pc0 = { dX.bda, dMap.bda, dXq.bda, dXsc.bda, 0, 0, 0, 0,
                    M, K, K_hot, K_bulk, Kbp, (uint32_t)p->hadamard_blk, p->rht_seed, act_bits };
    EuqVkPc pc1 = { dX.bda, dXq.bda, dXsc.bda, dBq.bda, dBsc.bda,
                    p->hot_w_bytes ? dHot.bda : 0ull, dMap.bda, dY.bda,
                    M, N, K, K_hot, Kbp, (uint32_t)p->group_size, 0, 0 };
    if (euq_vk_exec_2stage(vk, EUQ_VKP_MM4_PREP, &pc0, M, 1,
                               EUQ_VKP_MM4_GEMM, &pc1, (N + 3u) / 4u, M) == 0 &&
        euq_vk_buf_download(vk, Y_out, &dY, (uint64_t)M * N * 4ull) == 0) {
      if (bias) {
        for (uint32_t m = 0; m < M; m++) {
          for (uint32_t n = 0; n < N; n++) Y_out[(size_t)m * N + n] += bias[n];
        }
      }
      rc = 0;
    }
  }
  euq_vk_buf_free(vk, &dY); euq_vk_buf_free(vk, &dMap); euq_vk_buf_free(vk, &dHot);
  euq_vk_buf_free(vk, &dBsc); euq_vk_buf_free(vk, &dBq); euq_vk_buf_free(vk, &dXsc);
  euq_vk_buf_free(vk, &dXq); euq_vk_buf_free(vk, &dX);
  return rc;
}

// ---- EUQ-SVD4 / StepMix Vulkan Execution (W4A4 or W6A8 + Low-Rank FP16 U@V) ----
static inline int euq_vk_run_svd4(EuqVkCtx* vk, const EuqSvd4Tensor* t,
                                  const float* X_f32, uint32_t M, int use_w6a8, float* Y_out) {
  if (!vk || !t || !X_f32 || !Y_out) return -1;
  uint32_t N = (uint32_t)t->N, K = (uint32_t)t->K;
  uint32_t Np = (uint32_t)t->N_pad, Kp = (uint32_t)t->K_pad, R = (uint32_t)t->rank;
  uint32_t gs = (uint32_t)t->group_size;
  uint32_t n_nt = Np / 16u, n_kt = Kp / 128u;
  uint64_t q4_sz = (uint64_t)n_nt * n_kt * 1024ull;
  uint64_t sc_sz = (gs == 128u) ? ((uint64_t)n_kt * Np * 2ull) : ((uint64_t)Np * 4ull);
  uint64_t r2_sz = (use_w6a8 && t->step_r2_tiles) ? ((uint64_t)n_nt * n_kt * 512ull) : 0ull;
  uint64_t u_sz  = (R > 0u) ? ((uint64_t)Np * R * 2ull) : 0ull;
  uint64_t v_sz  = (R > 0u) ? ((uint64_t)R * Kp * 2ull) : 0ull;
  uint64_t xsc_sz = (uint64_t)M * (gs == 128u ? n_kt : 1u) * 4ull;

  EuqVkBuf dX, dSm, dV, dU, dH, dXq, dXsc, dQ4, dSc, dR2, dY;
  memset(&dX, 0, sizeof dX); memset(&dSm, 0, sizeof dSm); memset(&dV, 0, sizeof dV);
  memset(&dU, 0, sizeof dU); memset(&dH, 0, sizeof dH); memset(&dXq, 0, sizeof dXq);
  memset(&dXsc, 0, sizeof dXsc); memset(&dQ4, 0, sizeof dQ4); memset(&dSc, 0, sizeof dSc);
  memset(&dR2, 0, sizeof dR2); memset(&dY, 0, sizeof dY);
  int rc = -1;
  if (euq_vk_buf_alloc(vk, (uint64_t)M * K * 4ull, &dX) == 0 &&
      euq_vk_buf_alloc(vk, (uint64_t)Kp * 4ull, &dSm) == 0 &&
      euq_vk_buf_alloc(vk, v_sz ? v_sz : 64ull, &dV) == 0 &&
      euq_vk_buf_alloc(vk, u_sz ? u_sz : 64ull, &dU) == 0 &&
      euq_vk_buf_alloc(vk, R ? ((uint64_t)M * R * 4ull) : 64ull, &dH) == 0 &&
      euq_vk_buf_alloc(vk, (uint64_t)M * Kp, &dXq) == 0 &&
      euq_vk_buf_alloc(vk, xsc_sz, &dXsc) == 0 &&
      euq_vk_buf_alloc(vk, q4_sz, &dQ4) == 0 &&
      euq_vk_buf_alloc(vk, sc_sz, &dSc) == 0 &&
      euq_vk_buf_alloc(vk, r2_sz ? r2_sz : 64ull, &dR2) == 0 &&
      euq_vk_buf_alloc(vk, (uint64_t)M * N * 4ull, &dY) == 0 &&
      euq_vk_buf_upload(vk, &dX, X_f32, (uint64_t)M * K * 4ull) == 0 &&
      euq_vk_buf_upload(vk, &dSm, t->smooth_s_inv, (uint64_t)Kp * 4ull) == 0 &&
      (v_sz == 0 || euq_vk_buf_upload(vk, &dV, t->svd_v_f16, v_sz) == 0) &&
      (u_sz == 0 || euq_vk_buf_upload(vk, &dU, t->svd_u_f16, u_sz) == 0) &&
      euq_vk_buf_upload(vk, &dQ4, t->q4_tiles, q4_sz) == 0 &&
      euq_vk_buf_upload(vk, &dSc, (gs == 128u) ? (const void*)t->w_scales_f16 : (const void*)t->w_scales_f32, sc_sz) == 0 &&
      (r2_sz == 0 || euq_vk_buf_upload(vk, &dR2, t->step_r2_tiles, r2_sz) == 0)) {
    EuqVkPc pc0 = { dX.bda, dSm.bda, v_sz ? dV.bda : 0ull, dH.bda, dXq.bda, dXsc.bda, 0, 0,
                    M, K, Kp, R, gs, t->flags, t->rht_seed, (uint32_t)(use_w6a8 ? 1 : 0) };
    EuqVkPc pc1 = { dQ4.bda, dSc.bda, r2_sz ? dR2.bda : 0ull, u_sz ? dU.bda : 0ull,
                    dH.bda, dXq.bda, dXsc.bda, dY.bda,
                    M, N, Np, Kp, R, gs, (uint32_t)(use_w6a8 ? 1 : 0), 0 };
    if (euq_vk_exec_2stage(vk, EUQ_VKP_SVD4_PREP, &pc0, M, 1,
                               EUQ_VKP_SVD4_GEMM, &pc1, (N + 3u) / 4u, M) == 0 &&
        euq_vk_buf_download(vk, Y_out, &dY, (uint64_t)M * N * 4ull) == 0) {
      rc = 0;
    }
  }
  euq_vk_buf_free(vk, &dY); euq_vk_buf_free(vk, &dR2); euq_vk_buf_free(vk, &dSc);
  euq_vk_buf_free(vk, &dQ4); euq_vk_buf_free(vk, &dXsc); euq_vk_buf_free(vk, &dXq);
  euq_vk_buf_free(vk, &dH); euq_vk_buf_free(vk, &dU); euq_vk_buf_free(vk, &dV);
  euq_vk_buf_free(vk, &dSm); euq_vk_buf_free(vk, &dX);
  return rc;
}

#ifdef __cplusplus
}
#endif

#endif // EUREKA_EUQ_VK_H
