// host/llb_inkling_vk.h — Native Cross-Vendor Vulkan 1.3 (BDA + SPIR-V 1.6) Backend for Inkling 2 Mini ("infling")
// - Zero descriptor sets: 100% Vulkan 1.2/1.3 Buffer Device Address (64-bit GPU pointers in 104 B push constants)
// - Subgroup-size-agnostic SPIR-V 1.6 shaders (NVIDIA, AMD RDNA, Intel Xe, Apple MoltenVK, llvmpipe)
// - Implements InkHalHooks (INK_BACKEND_VULKAN), 7/7 CPU-vs-Vulkan parity self-check, & GPU throughput benchmark
#ifndef LLB_INKLING_VK_H
#define LLB_INKLING_VK_H

#include <vulkan/vulkan.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "llb_inkling_cpu.h"
#include "../backends/vulkan/generated/llb_inkling_vk_spv.h"

enum {
  INK_VKP_RMS_NORM = 0,
  INK_VKP_LIN_Q8ROW,
  INK_VKP_LIN_S5K,
  INK_VKP_MOE_SF4_GU,
  INK_VKP_MOE_SF4_DN,
  INK_VKP_FLASH_GQA,
  INK_VKP_SCONV4_SEQ,
  INK_VKP_COUNT
};

typedef struct {
  uint64_t p0, p1, p2, p3, p4, p5, p6, p7;
  uint32_t u0, u1, u2, u3, u4, u5, u6, u7;
  float    f0, f1;
} InkVkPC;

typedef struct {
  uint64_t ptr;
  uint32_t dn_off;
  uint32_t codes;
} InkExpDevVkHost;

typedef struct {
  VkBuffer        buf;
  VkDeviceMemory  mem;
  VkDeviceAddress bda;
  uint64_t        bytes;
} InkVkBuf;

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
  VkPipeline       pipes[INK_VKP_COUNT];
  char             dev_name[256];
  uint32_t         subgroup_size;
  VkPhysicalDeviceMemoryProperties mem_props;
  VkBuffer         stage_buf;
  VkDeviceMemory   stage_mem;
  void*            stage_ptr;
  uint64_t         stage_cap;
  int              cmd_open;
} InkVkCtx;

static inline double ink_vk_now_ms(void) {
#ifdef _WIN32
  return (double)clock() * 1000.0 / (double)CLOCKS_PER_SEC;
#else
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec * 1000.0 + (double)t.tv_nsec * 1e-6;
#endif
}

static inline int ink_vk_find_mem(const InkVkCtx* vk, uint32_t type_bits, VkMemoryPropertyFlags req) {
  for (uint32_t i = 0; i < vk->mem_props.memoryTypeCount; i++) {
    if ((type_bits & (1u << i)) && ((vk->mem_props.memoryTypes[i].propertyFlags & req) == req))
      return (int)i;
  }
  return -1;
}

static inline int ink_vk_create_raw(
    const InkVkCtx* vk, uint64_t bytes, VkBufferUsageFlags usage,
    VkMemoryPropertyFlags mflags, int want_bda,
    VkBuffer* out_buf, VkDeviceMemory* out_mem, VkDeviceAddress* out_bda) {
  if (bytes == 0) bytes = 16;
  VkBufferCreateInfo bi;
  memset(&bi, 0, sizeof bi);
  bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bi.size = bytes;
  bi.usage = usage;
  bi.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  if (vkCreateBuffer(vk->dev, &bi, NULL, out_buf) != VK_SUCCESS) return -1;
  VkMemoryRequirements mr;
  vkGetBufferMemoryRequirements(vk->dev, *out_buf, &mr);
  int mty = ink_vk_find_mem(vk, mr.memoryTypeBits, mflags);
  if (mty < 0) {
    vkDestroyBuffer(vk->dev, *out_buf, NULL);
    *out_buf = VK_NULL_HANDLE;
    return -1;
  }
  VkMemoryAllocateFlagsInfo afi;
  memset(&afi, 0, sizeof afi);
  afi.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO;
  afi.flags = want_bda ? VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT : 0;
  VkMemoryAllocateInfo ai;
  memset(&ai, 0, sizeof ai);
  ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  ai.pNext = want_bda ? &afi : NULL;
  ai.allocationSize = mr.size;
  ai.memoryTypeIndex = (uint32_t)mty;
  if (vkAllocateMemory(vk->dev, &ai, NULL, out_mem) != VK_SUCCESS) {
    vkDestroyBuffer(vk->dev, *out_buf, NULL);
    *out_buf = VK_NULL_HANDLE;
    return -1;
  }
  if (vkBindBufferMemory(vk->dev, *out_buf, *out_mem, 0) != VK_SUCCESS) {
    vkFreeMemory(vk->dev, *out_mem, NULL);
    vkDestroyBuffer(vk->dev, *out_buf, NULL);
    *out_buf = VK_NULL_HANDLE; *out_mem = VK_NULL_HANDLE;
    return -1;
  }
  if (want_bda && out_bda) {
    VkBufferDeviceAddressInfo dai;
    memset(&dai, 0, sizeof dai);
    dai.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
    dai.buffer = *out_buf;
    *out_bda = vkGetBufferDeviceAddress(vk->dev, &dai);
  }
  return 0;
}

static inline int ink_vk_alloc(const InkVkCtx* vk, uint64_t bytes, InkVkBuf* out) {
  memset(out, 0, sizeof *out);
  uint64_t sz = (bytes + 15ull) & ~15ull;
  if (sz < 16) sz = 16;
  VkBufferUsageFlags u = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                         VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
  if (ink_vk_create_raw(vk, sz, u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 1, &out->buf, &out->mem, &out->bda) != 0)
    return -1;
  out->bytes = bytes;
  return 0;
}

static inline void ink_vk_free_buf(const InkVkCtx* vk, InkVkBuf* b) {
  if (!b) return;
  if (b->buf) vkDestroyBuffer(vk->dev, b->buf, NULL);
  if (b->mem) vkFreeMemory(vk->dev, b->mem, NULL);
  memset(b, 0, sizeof *b);
}

static inline void ink_vk_cmd_begin(InkVkCtx* vk) {
  if (vk->cmd_open) return;
  vkResetCommandBuffer(vk->cmd, 0);
  VkCommandBufferBeginInfo bi;
  memset(&bi, 0, sizeof bi);
  bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  vkBeginCommandBuffer(vk->cmd, &bi);
  vk->cmd_open = 1;
}

static inline void ink_vk_barrier(InkVkCtx* vk) {
  VkMemoryBarrier mb;
  memset(&mb, 0, sizeof mb);
  mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                     VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  vkCmdPipelineBarrier(vk->cmd,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
      0, 1, &mb, 0, NULL, 0, NULL);
}

static inline int ink_vk_submit_wait(InkVkCtx* vk) {
  if (!vk->cmd_open) return 0;
  if (vkEndCommandBuffer(vk->cmd) != VK_SUCCESS) return -1;
  vk->cmd_open = 0;
  vkResetFences(vk->dev, 1, &vk->fence);
  VkSubmitInfo si;
  memset(&si, 0, sizeof si);
  si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  si.commandBufferCount = 1;
  si.pCommandBuffers = &vk->cmd;
  if (vkQueueSubmit(vk->queue, 1, &si, vk->fence) != VK_SUCCESS) return -1;
  if (vkWaitForFences(vk->dev, 1, &vk->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return -1;
  return 0;
}

static inline int ink_vk_upload(InkVkCtx* vk, const InkVkBuf* dst, const void* src, uint64_t bytes) {
  const uint8_t* p = (const uint8_t*)src;
  uint64_t done = 0;
  while (done < bytes) {
    uint64_t ch = bytes - done;
    if (ch > vk->stage_cap) ch = vk->stage_cap;
    memcpy(vk->stage_ptr, p + done, (size_t)ch);
    ink_vk_cmd_begin(vk);
    VkBufferCopy cp = { 0, done, ch };
    vkCmdCopyBuffer(vk->cmd, vk->stage_buf, dst->buf, 1, &cp);
    if (ink_vk_submit_wait(vk) != 0) return -1;
    done += ch;
  }
  return 0;
}

static inline int ink_vk_download(InkVkCtx* vk, void* dst, const InkVkBuf* src, uint64_t bytes) {
  uint8_t* p = (uint8_t*)dst;
  uint64_t done = 0;
  while (done < bytes) {
    uint64_t ch = bytes - done;
    if (ch > vk->stage_cap) ch = vk->stage_cap;
    ink_vk_cmd_begin(vk);
    VkBufferCopy cp = { done, 0, ch };
    vkCmdCopyBuffer(vk->cmd, src->buf, vk->stage_buf, 1, &cp);
    if (ink_vk_submit_wait(vk) != 0) return -1;
    memcpy(p + done, vk->stage_ptr, (size_t)ch);
    done += ch;
  }
  return 0;
}

static inline void ink_vk_dispatch(InkVkCtx* vk, int pipe_idx, const InkVkPC* pc, uint32_t gx, uint32_t gy, uint32_t gz) {
  if (gx == 0 || gy == 0 || gz == 0) return;
  vkCmdBindPipeline(vk->cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk->pipes[pipe_idx]);
  vkCmdPushConstants(vk->cmd, vk->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t)sizeof(*pc), pc);
  vkCmdDispatch(vk->cmd, gx, gy, gz);
  ink_vk_barrier(vk);
}

static inline void ink_vk_destroy(InkVkCtx* vk) {
  if (!vk) return;
  if (vk->dev) {
    vkDeviceWaitIdle(vk->dev);
    if (vk->stage_ptr && vk->stage_mem) vkUnmapMemory(vk->dev, vk->stage_mem);
    if (vk->stage_buf) vkDestroyBuffer(vk->dev, vk->stage_buf, NULL);
    if (vk->stage_mem) vkFreeMemory(vk->dev, vk->stage_mem, NULL);
    for (int i = 0; i < INK_VKP_COUNT; i++)
      if (vk->pipes[i]) vkDestroyPipeline(vk->dev, vk->pipes[i], NULL);
    if (vk->layout) vkDestroyPipelineLayout(vk->dev, vk->layout, NULL);
    if (vk->fence) vkDestroyFence(vk->dev, vk->fence, NULL);
    if (vk->cmd_pool) vkDestroyCommandPool(vk->dev, vk->cmd_pool, NULL);
    vkDestroyDevice(vk->dev, NULL);
  }
  if (vk->inst) vkDestroyInstance(vk->inst, NULL);
  memset(vk, 0, sizeof *vk);
}

static inline int ink_vk_init(InkVkCtx* vk, char* err, size_t err_cap) {
  memset(vk, 0, sizeof *vk);
  VkApplicationInfo ai;
  memset(&ai, 0, sizeof ai);
  ai.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  ai.pApplicationName = "eureka-inkling-vulkan";
  ai.apiVersion = VK_API_VERSION_1_3;
  VkInstanceCreateInfo ici;
  memset(&ici, 0, sizeof ici);
  ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  ici.pApplicationInfo = &ai;
  if (vkCreateInstance(&ici, NULL, &vk->inst) != VK_SUCCESS) {
    snprintf(err, err_cap, "vkCreateInstance(1.3) failed");
    return -1;
  }

  uint32_t ndev = 0;
  vkEnumeratePhysicalDevices(vk->inst, &ndev, NULL);
  if (ndev == 0) {
    snprintf(err, err_cap, "no Vulkan physical devices found");
    ink_vk_destroy(vk);
    return -1;
  }
  if (ndev > 16) ndev = 16;
  VkPhysicalDevice devs[16];
  vkEnumeratePhysicalDevices(vk->inst, &ndev, devs);

  int best_i = -1, best_score = -1;
  for (uint32_t i = 0; i < ndev; i++) {
    VkPhysicalDeviceProperties p;
    vkGetPhysicalDeviceProperties(devs[i], &p);
    if (p.apiVersion < VK_API_VERSION_1_2) continue;
    int score = (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) ? 100
              : (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) ? 50 : 10;
    if (score > best_score) { best_score = score; best_i = (int)i; }
  }
  if (best_i < 0) {
    snprintf(err, err_cap, "no Vulkan >=1.2 capable device found");
    ink_vk_destroy(vk);
    return -1;
  }
  vk->phys = devs[best_i];

  VkPhysicalDeviceSubgroupProperties sg_props;
  memset(&sg_props, 0, sizeof sg_props);
  sg_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
  VkPhysicalDeviceProperties2 props2;
  memset(&props2, 0, sizeof props2);
  props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
  props2.pNext = &sg_props;
  vkGetPhysicalDeviceProperties2(vk->phys, &props2);
  snprintf(vk->dev_name, sizeof vk->dev_name, "%s", props2.properties.deviceName);
  vk->subgroup_size = sg_props.subgroupSize ? sg_props.subgroupSize : 32u;
  vkGetPhysicalDeviceMemoryProperties(vk->phys, &vk->mem_props);

  uint32_t nqf = 0;
  vkGetPhysicalDeviceQueueFamilyProperties(vk->phys, &nqf, NULL);
  if (nqf == 0) { snprintf(err, err_cap, "no queue families"); ink_vk_destroy(vk); return -1; }
  if (nqf > 32) nqf = 32;
  VkQueueFamilyProperties qfp[32];
  vkGetPhysicalDeviceQueueFamilyProperties(vk->phys, &nqf, qfp);
  int qfam = -1;
  for (uint32_t i = 0; i < nqf; i++) {
    if (qfp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qfam = (int)i; break; }
  }
  if (qfam < 0) { snprintf(err, err_cap, "no compute queue family"); ink_vk_destroy(vk); return -1; }
  vk->qfam = (uint32_t)qfam;

  VkPhysicalDeviceVulkan12Features f12;
  memset(&f12, 0, sizeof f12);
  f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
  f12.bufferDeviceAddress = VK_TRUE;
  f12.shaderInt8 = VK_TRUE;
  f12.storageBuffer8BitAccess = VK_TRUE;
  f12.uniformAndStorageBuffer8BitAccess = VK_TRUE;

  VkPhysicalDeviceVulkan11Features f11;
  memset(&f11, 0, sizeof f11);
  f11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
  f11.pNext = &f12;
  f11.storageBuffer16BitAccess = VK_TRUE;
  f11.uniformAndStorageBuffer16BitAccess = VK_TRUE;

  VkPhysicalDeviceFeatures2 f2;
  memset(&f2, 0, sizeof f2);
  f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
  f2.pNext = &f11;
  f2.features.shaderInt64 = VK_TRUE;
  f2.features.shaderInt16 = VK_TRUE;

  float prio = 1.0f;
  VkDeviceQueueCreateInfo qci;
  memset(&qci, 0, sizeof qci);
  qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
  qci.queueFamilyIndex = vk->qfam;
  qci.queueCount = 1;
  qci.pQueuePriorities = &prio;

  VkDeviceCreateInfo dci;
  memset(&dci, 0, sizeof dci);
  dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  dci.pNext = &f2;
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &qci;
  if (vkCreateDevice(vk->phys, &dci, NULL, &vk->dev) != VK_SUCCESS) {
    snprintf(err, err_cap, "vkCreateDevice failed on %.128s", vk->dev_name);
    ink_vk_destroy(vk);
    return -1;
  }
  vkGetDeviceQueue(vk->dev, vk->qfam, 0, &vk->queue);

  VkCommandPoolCreateInfo cpci;
  memset(&cpci, 0, sizeof cpci);
  cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  cpci.queueFamilyIndex = vk->qfam;
  if (vkCreateCommandPool(vk->dev, &cpci, NULL, &vk->cmd_pool) != VK_SUCCESS) {
    snprintf(err, err_cap, "vkCreateCommandPool failed");
    ink_vk_destroy(vk);
    return -1;
  }
  VkCommandBufferAllocateInfo cbai;
  memset(&cbai, 0, sizeof cbai);
  cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  cbai.commandPool = vk->cmd_pool;
  cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cbai.commandBufferCount = 1;
  if (vkAllocateCommandBuffers(vk->dev, &cbai, &vk->cmd) != VK_SUCCESS) {
    snprintf(err, err_cap, "vkAllocateCommandBuffers failed");
    ink_vk_destroy(vk);
    return -1;
  }
  VkFenceCreateInfo fci;
  memset(&fci, 0, sizeof fci);
  fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
  if (vkCreateFence(vk->dev, &fci, NULL, &vk->fence) != VK_SUCCESS) {
    snprintf(err, err_cap, "vkCreateFence failed");
    ink_vk_destroy(vk);
    return -1;
  }

  VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t)sizeof(InkVkPC) };
  VkPipelineLayoutCreateInfo plci;
  memset(&plci, 0, sizeof plci);
  plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  plci.pushConstantRangeCount = 1;
  plci.pPushConstantRanges = &pcr;
  if (vkCreatePipelineLayout(vk->dev, &plci, NULL, &vk->layout) != VK_SUCCESS) {
    snprintf(err, err_cap, "vkCreatePipelineLayout failed");
    ink_vk_destroy(vk);
    return -1;
  }

  static const struct { const uint32_t* words; size_t nbytes; } spvs[INK_VKP_COUNT] = {
    { ink_vk_spv_rms_norm,     sizeof ink_vk_spv_rms_norm },
    { ink_vk_spv_linear_q8row, sizeof ink_vk_spv_linear_q8row },
    { ink_vk_spv_linear_s5k,   sizeof ink_vk_spv_linear_s5k },
    { ink_vk_spv_moe_sf4_gu,   sizeof ink_vk_spv_moe_sf4_gu },
    { ink_vk_spv_moe_sf4_dn,   sizeof ink_vk_spv_moe_sf4_dn },
    { ink_vk_spv_flash_gqa,    sizeof ink_vk_spv_flash_gqa },
    { ink_vk_spv_sconv4_seq,   sizeof ink_vk_spv_sconv4_seq },
  };
  for (int i = 0; i < INK_VKP_COUNT; i++) {
    VkShaderModuleCreateInfo smci;
    memset(&smci, 0, sizeof smci);
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = spvs[i].nbytes;
    smci.pCode = spvs[i].words;
    VkShaderModule sm = VK_NULL_HANDLE;
    if (vkCreateShaderModule(vk->dev, &smci, NULL, &sm) != VK_SUCCESS) {
      snprintf(err, err_cap, "vkCreateShaderModule(%d) failed", i);
      ink_vk_destroy(vk);
      return -1;
    }
    VkComputePipelineCreateInfo pci;
    memset(&pci, 0, sizeof pci);
    pci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pci.stage.module = sm;
    pci.stage.pName = "main";
    pci.layout = vk->layout;
    VkResult pr = vkCreateComputePipelines(vk->dev, VK_NULL_HANDLE, 1, &pci, NULL, &vk->pipes[i]);
    vkDestroyShaderModule(vk->dev, sm, NULL);
    if (pr != VK_SUCCESS) {
      snprintf(err, err_cap, "vkCreateComputePipelines(%d) failed", i);
      ink_vk_destroy(vk);
      return -1;
    }
  }

  // 16 MiB host-visible staging buffer (keeps host+VRAM footprint tiny!)
  vk->stage_cap = 16ull << 20;
  if (ink_vk_create_raw(vk, vk->stage_cap,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
        0, &vk->stage_buf, &vk->stage_mem, NULL) != 0) {
    snprintf(err, err_cap, "staging buffer alloc failed");
    ink_vk_destroy(vk);
    return -1;
  }
  if (vkMapMemory(vk->dev, vk->stage_mem, 0, vk->stage_cap, 0, &vk->stage_ptr) != VK_SUCCESS) {
    snprintf(err, err_cap, "vkMapMemory(stage) failed");
    ink_vk_destroy(vk);
    return -1;
  }
  return 0;
}

static inline float ink_vk_cos(const float* a, const float* b, size_t n) {
  double d = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < n; i++) {
    d += (double)a[i] * b[i]; na += (double)a[i] * a[i]; nb += (double)b[i] * b[i];
  }
  return (na > 0.0 && nb > 0.0) ? (float)(d / sqrt(na * nb)) : 0.0f;
}

static inline float ink_vk_max_err(const float* a, const float* b, size_t n) {
  float m = 0.0f;
  for (size_t i = 0; i < n; i++) { float e = fabsf(a[i] - b[i]); if (e > m) m = e; }
  return m;
}

// ============================================================================
// Live 7/7 CPU-Oracle vs Vulkan 1.3 GPU Parity Self-Check + Throughput Bench!
// ============================================================================
static inline int ink_vk_selfcheck_and_bench(int do_bench) {
  InkVkCtx vk;
  char err[256] = {0};
  if (ink_vk_init(&vk, err, sizeof err) != 0) {
    fprintf(stderr, "inkling-vk: init failed: %s\n", err);
    return 1;
  }
  printf("inkling-vk: device='%s' (subgroup=%u, SPIR-V 1.6 BDA, 7 shaders)\n", vk.dev_name, vk.subgroup_size);
  int fails = 0;
  const int M = 2, D = 2304;
  float* hx = (float*)malloc((size_t)M * D * 4);
  float* hw = (float*)malloc((size_t)D * 4);
  float* yc = (float*)malloc((size_t)M * 3072 * 4);
  float* yg = (float*)malloc((size_t)M * 3072 * 4);
  if (!hx || !hw || !yc || !yg) {
    free(hx); free(hw); free(yc); free(yg);
    ink_vk_destroy(&vk);
    return 1;
  }
  for (int i = 0; i < M * D; i++) hx[i] = 0.35f * sinf((float)(i + 1) * 0.017f);
  for (int i = 0; i < D; i++) hw[i] = 1.0f + 0.15f * cosf((float)i * 0.031f);

  InkVkBuf bx, bw, by;
  ink_vk_alloc(&vk, (size_t)M * D * 4, &bx);
  ink_vk_alloc(&vk, (size_t)D * 4, &bw);
  ink_vk_alloc(&vk, (size_t)M * 3072 * 4, &by);
  ink_vk_upload(&vk, &bx, hx, (size_t)M * D * 4);
  ink_vk_upload(&vk, &bw, hw, (size_t)D * 4);

  // [1/6] RMSNorm
  {
    ink_cpu_rms_norm(hx, hw, yc, M, D);
    InkVkPC pc; memset(&pc, 0, sizeof pc);
    pc.p0 = bx.bda; pc.p1 = bw.bda; pc.p2 = by.bda;
    pc.u0 = (uint32_t)M; pc.u1 = (uint32_t)D;
    ink_vk_cmd_begin(&vk);
    ink_vk_dispatch(&vk, INK_VKP_RMS_NORM, &pc, (uint32_t)M, 1, 1);
    ink_vk_submit_wait(&vk);
    ink_vk_download(&vk, yg, &by, (size_t)M * D * 4);
    float e = ink_vk_max_err(yc, yg, (size_t)M * D);
    printf("  [VK 1/6] ink_vk_rms_norm (M=%d, D=%d): max_err=%.2e %s\n", M, D, e, e < 1e-5f ? "PASS" : "FAIL");
    if (e >= 1e-5f) fails++;
  }

  // [2/6] Q8_ROW Linear (N=3072, K=2304 -> exact Inkling wq shape!)
  {
    int N = 3072, K = D;
    size_t wb = (size_t)N * 4 + (size_t)N * K;
    uint8_t* h_W = (uint8_t*)malloc(wb);
    if (!h_W) { fails++; goto vk_done; }
    int8_t* q8 = (int8_t*)(h_W + (size_t)N * 4);
    for (int r = 0; r < N; r++) {
      float sc = 0.004f * (1.0f + 0.1f * (float)(r & 7));
      memcpy(h_W + (size_t)r * 4, &sc, 4);
      for (int k = 0; k < K; k++) q8[(size_t)r * K + k] = (int8_t)(((r * 31 + k * 17) % 241) - 120);
    }
    ink_cpu_linear_m(h_W, INK_F_Q8ROW, N, N, K, hx, yc, M);
    InkVkBuf bW; ink_vk_alloc(&vk, wb, &bW); ink_vk_upload(&vk, &bW, h_W, wb);
    InkVkPC pc; memset(&pc, 0, sizeof pc);
    pc.p0 = bW.bda; pc.p1 = bx.bda; pc.p2 = by.bda;
    pc.u0 = (uint32_t)N; pc.u1 = (uint32_t)N; pc.u2 = (uint32_t)K; pc.u3 = (uint32_t)M;
    ink_vk_cmd_begin(&vk);
    ink_vk_dispatch(&vk, INK_VKP_LIN_Q8ROW, &pc, (uint32_t)((N + 3) / 4), (uint32_t)M, 1);
    ink_vk_submit_wait(&vk);
    ink_vk_download(&vk, yg, &by, (size_t)M * N * 4);
    float c = ink_vk_cos(yc, yg, (size_t)M * N), e = ink_vk_max_err(yc, yg, (size_t)M * N);
    double gbps = 0.0, ms = 0.0;
    if (do_bench) {
      pc.u3 = 1;
      const int IT = 64;
      ink_vk_cmd_begin(&vk);
      for (int it = 0; it < 4; it++) ink_vk_dispatch(&vk, INK_VKP_LIN_Q8ROW, &pc, (uint32_t)((N + 3) / 4), 1, 1);
      ink_vk_submit_wait(&vk);
      double t0 = ink_vk_now_ms();
      ink_vk_cmd_begin(&vk);
      for (int it = 0; it < IT; it++) ink_vk_dispatch(&vk, INK_VKP_LIN_Q8ROW, &pc, (uint32_t)((N + 3) / 4), 1, 1);
      ink_vk_submit_wait(&vk);
      ms = (ink_vk_now_ms() - t0) / IT;
      gbps = ((double)wb / 1e9) / (ms / 1e3);
    }
    printf("  [VK 2/6] ink_vk_linear_q8row (3072x2304): cos=%.6f max_err=%.2e | M=1: %.3f ms (%.1f GB/s) %s\n",
      c, e, ms, gbps, (c > 0.99999f && e < 1e-4f) ? "PASS" : "FAIL");
    if (!(c > 0.99999f && e < 1e-4f)) fails++;
    ink_vk_free_buf(&vk, &bW); free(h_W);
  }

  // [3/6] S5_K Linear (N=3072, K=2304 -> exact SQ-10 wq shape!)
  {
    int N = 3072, K = D, sb = ink_cpu_sk_sb(INK_F_S5);
    size_t wb = (size_t)N * 9 * sb;
    uint8_t* h_W = (uint8_t*)malloc(wb);
    if (!h_W) { fails++; goto vk_done; }
    for (int r = 0; r < N; r++) {
      for (int s = 0; s < 9; s++) {
        uint8_t* blk = h_W + ((size_t)r * 9 + s) * sb;
        uint16_t dh = ink_cpu_f2h(0.03f);
        blk[0] = (uint8_t)(dh & 0xff); blk[1] = (uint8_t)(dh >> 8);
        for (int g = 0; g < 4; g++) blk[2 + g] = (uint8_t)(160 + g * 10);
        for (int b = 6; b < sb; b++) blk[b] = (uint8_t)((r * 23 + s * 13 + b * 7) & 0xff);
      }
    }
    ink_cpu_linear_m(h_W, INK_F_S5, N, N, K, hx, yc, M);
    InkVkBuf bW; ink_vk_alloc(&vk, wb, &bW); ink_vk_upload(&vk, &bW, h_W, wb);
    InkVkPC pc; memset(&pc, 0, sizeof pc);
    pc.p0 = bW.bda; pc.p1 = bx.bda; pc.p2 = by.bda;
    pc.u0 = (uint32_t)N; pc.u1 = (uint32_t)K; pc.u2 = (uint32_t)M;
    ink_vk_cmd_begin(&vk);
    ink_vk_dispatch(&vk, INK_VKP_LIN_S5K, &pc, (uint32_t)((N + 3) / 4), (uint32_t)M, 1);
    ink_vk_submit_wait(&vk);
    ink_vk_download(&vk, yg, &by, (size_t)M * N * 4);
    float c = ink_vk_cos(yc, yg, (size_t)M * N), e = ink_vk_max_err(yc, yg, (size_t)M * N);
    double gbps = 0.0, ms = 0.0;
    if (do_bench) {
      pc.u2 = 1;
      const int IT = 64;
      ink_vk_cmd_begin(&vk);
      for (int it = 0; it < 4; it++) ink_vk_dispatch(&vk, INK_VKP_LIN_S5K, &pc, (uint32_t)((N + 3) / 4), 1, 1);
      ink_vk_submit_wait(&vk);
      double t0 = ink_vk_now_ms();
      ink_vk_cmd_begin(&vk);
      for (int it = 0; it < IT; it++) ink_vk_dispatch(&vk, INK_VKP_LIN_S5K, &pc, (uint32_t)((N + 3) / 4), 1, 1);
      ink_vk_submit_wait(&vk);
      ms = (ink_vk_now_ms() - t0) / IT;
      gbps = ((double)wb / 1e9) / (ms / 1e3);
    }
    printf("  [VK 3/6] ink_vk_linear_s5k   (3072x2304): cos=%.6f max_err=%.2e | M=1: %.3f ms (%.1f GB/s) %s\n",
      c, e, ms, gbps, (c > 0.99999f && e < 1e-4f) ? "PASS" : "FAIL");
    if (!(c > 0.99999f && e < 1e-4f)) fails++;
    ink_vk_free_buf(&vk, &bW); free(h_W);
  }

  // [4/6] SF4 MoE Top-8 (Gate+Up+SiTU + Down+Reduce -> exact SQ-10 MoE shape!)
  {
    size_t sf4_gu = 16 + (size_t)2304 * 1152 + (size_t)2304 * 144;
    size_t sf4_dn = (size_t)2304 * 576 + (size_t)2304 * 72;
    size_t sf4_tot = sf4_gu + sf4_dn;
    uint8_t* h_sf4 = (uint8_t*)calloc(sf4_tot, 1);
    if (!h_sf4) { fails++; goto vk_done; }
    float hdr[4] = { 0.05f, 1.0f, 0.04f, 1.0f };
    memcpy(h_sf4, hdr, 16);
    for (size_t i = 16; i < sf4_tot; i++) h_sf4[i] = (uint8_t)((i * 73 + 19) & 0x37);

    int32_t tidx[2 * 8]; float tw[2 * 8];
    for (int i = 0; i < M * 8; i++) { tidx[i] = (i * 11 + 3) & 127; tw[i] = 0.125f; }
    InkCpuExp cexps[128];
    for (int e = 0; e < 128; e++) cexps[e] = (InkCpuExp){ h_sf4, (uint32_t)sf4_gu, INK_F_SF4, INK_F_SF4 };
    ink_cpu_moe_exec(cexps, tidx, tw, hx, yc, M);

    InkVkBuf bsf4, bexps, btidx, btw, bact;
    ink_vk_alloc(&vk, sf4_tot, &bsf4);
    ink_vk_upload(&vk, &bsf4, h_sf4, sf4_tot);
    InkExpDevVkHost dexps[128];
    for (int e = 0; e < 128; e++) {
      dexps[e].ptr = bsf4.bda;
      dexps[e].dn_off = (uint32_t)sf4_gu;
      dexps[e].codes = (uint32_t)INK_F_SF4 | ((uint32_t)INK_F_SF4 << 8u);
    }
    ink_vk_alloc(&vk, sizeof dexps, &bexps); ink_vk_upload(&vk, &bexps, dexps, sizeof dexps);
    ink_vk_alloc(&vk, sizeof tidx, &btidx);  ink_vk_upload(&vk, &btidx, tidx, sizeof tidx);
    ink_vk_alloc(&vk, sizeof tw, &btw);      ink_vk_upload(&vk, &btw, tw, sizeof tw);
    ink_vk_alloc(&vk, (size_t)M * 8 * 1152 * 4, &bact);

    InkVkPC pc_gu; memset(&pc_gu, 0, sizeof pc_gu);
    pc_gu.p0 = bexps.bda; pc_gu.p1 = btidx.bda; pc_gu.p2 = bx.bda; pc_gu.p3 = bact.bda; pc_gu.u0 = (uint32_t)M;
    InkVkPC pc_dn; memset(&pc_dn, 0, sizeof pc_dn);
    pc_dn.p0 = bexps.bda; pc_dn.p1 = btidx.bda; pc_dn.p2 = btw.bda; pc_dn.p3 = bact.bda; pc_dn.p4 = by.bda; pc_dn.u0 = (uint32_t)M;

    ink_vk_cmd_begin(&vk);
    ink_vk_dispatch(&vk, INK_VKP_MOE_SF4_GU, &pc_gu, 1152 / 4, (uint32_t)(M * 8), 1);
    ink_vk_dispatch(&vk, INK_VKP_MOE_SF4_DN, &pc_dn, 2304 / 4, (uint32_t)M, 1);
    ink_vk_submit_wait(&vk);
    ink_vk_download(&vk, yg, &by, (size_t)M * D * 4);
    float c = ink_vk_cos(yc, yg, (size_t)M * D), e = ink_vk_max_err(yc, yg, (size_t)M * D);
    float mref = 1e-6f;
    for (int i = 0; i < M * D; i++) { float av = fabsf(yc[i]); if (av > mref) mref = av; }
    float rel = e / mref;
    double gbps = 0.0, ms = 0.0;
    if (do_bench) {
      pc_gu.u0 = 1; pc_dn.u0 = 1;
      const int IT = 32;
      ink_vk_cmd_begin(&vk);
      for (int it = 0; it < 4; it++) {
        ink_vk_dispatch(&vk, INK_VKP_MOE_SF4_GU, &pc_gu, 1152 / 4, 8, 1);
        ink_vk_dispatch(&vk, INK_VKP_MOE_SF4_DN, &pc_dn, 2304 / 4, 1, 1);
      }
      ink_vk_submit_wait(&vk);
      double t0 = ink_vk_now_ms();
      ink_vk_cmd_begin(&vk);
      for (int it = 0; it < IT; it++) {
        ink_vk_dispatch(&vk, INK_VKP_MOE_SF4_GU, &pc_gu, 1152 / 4, 8, 1);
        ink_vk_dispatch(&vk, INK_VKP_MOE_SF4_DN, &pc_dn, 2304 / 4, 1, 1);
      }
      ink_vk_submit_wait(&vk);
      ms = (ink_vk_now_ms() - t0) / IT;
      gbps = ((double)(8 * sf4_tot) / 1e9) / (ms / 1e3);
    }
    printf("  [VK 4/6] ink_vk_moe_sf4 (Top-8 SiTU+Dn):  cos=%.6f rel_err=%.2e | M=1: %.3f ms (%.1f GB/s) %s\n",
      c, rel, ms, gbps, (c > 0.999999f && rel < 1e-5f) ? "PASS" : "FAIL");
    if (!(c > 0.999999f && rel < 1e-5f)) fails++;
    ink_vk_free_buf(&vk, &bsf4); ink_vk_free_buf(&vk, &bexps);
    ink_vk_free_buf(&vk, &btidx); ink_vk_free_buf(&vk, &btw); ink_vk_free_buf(&vk, &bact);
    free(h_sf4);
  }

  // [5/6] Flash-GQA 24:8 (RelPos + Sink + Sigmoid Gate, exact match with CPU!)
  {
    int kv_cap = 32, pos0 = 16, is_swa = 0;
    float* hq = (float*)malloc((size_t)M * 24 * 128 * 4);
    float* hrt = (float*)malloc((size_t)M * 24 * 1025 * 4);
    float* hsnk = (float*)malloc((size_t)M * 24 * 4);
    float* hgt = (float*)malloc((size_t)M * 24 * 128 * 4);
    uint16_t* hkk = (uint16_t*)malloc((size_t)kv_cap * 1024 * 2);
    uint16_t* hkv = (uint16_t*)malloc((size_t)kv_cap * 1024 * 2);
    if (!hq || !hrt || !hsnk || !hgt || !hkk || !hkv) {
      free(hq); free(hrt); free(hsnk); free(hgt); free(hkk); free(hkv);
      fails++;
      goto vk_done;
    }
    for (int i = 0; i < M * 24 * 128; i++) { hq[i] = 0.4f * sinf((float)i * 0.013f); hgt[i] = 0.25f * cosf((float)i * 0.011f); }
    for (int i = 0; i < M * 24 * 1025; i++) hrt[i] = 0.05f * sinf((float)i * 0.009f);
    for (int i = 0; i < M * 24; i++) hsnk[i] = -0.3f + 0.05f * (float)(i & 7);
    for (int i = 0; i < kv_cap * 1024; i++) {
      hkk[i] = ink_cpu_f2h(0.3f * cosf((float)i * 0.017f));
      hkv[i] = ink_cpu_f2h(0.3f * sinf((float)i * 0.019f));
    }
    // Exact CPU reference GQA
    for (int m = 0; m < M; m++) {
      int qp_pos = pos0 + m;
      for (int h = 0; h < 24; h++) {
        int kh = h / 3;
        const float* qp = hq + ((size_t)m * 24 + h) * 128;
        const float* rt = hrt + ((size_t)m * 24 + h) * 1025;
        float mx = hsnk[(size_t)m * 24 + h], lsum = 1.0f, acc[128] = {0};
        for (int kp = 0; kp <= qp_pos; kp++) {
          const uint16_t* kptr = hkk + ((size_t)kp * 8 + kh) * 128;
          const uint16_t* vptr = hkv + ((size_t)kp * 8 + kh) * 128;
          double dp = 0.0;
          for (int d = 0; d < 128; d++) dp += (double)(qp[d] * 0.08838834764831845f) * ink_cpu_f16(kptr[d]);
          int dist = qp_pos - kp; if (dist > 1024) dist = 1024;
          float s = (float)dp + rt[dist];
          float nm = fmaxf(mx, s), al = expf(mx - nm), pv = expf(s - nm);
          for (int d = 0; d < 128; d++) acc[d] = acc[d] * al + pv * ink_cpu_f16(vptr[d]);
          lsum = lsum * al + pv; mx = nm;
        }
        float* op = yc + ((size_t)m * 24 + h) * 128;
        const float* gp = hgt + ((size_t)m * 24 + h) * 128;
        for (int d = 0; d < 128; d++) op[d] = (acc[d] / lsum) / (1.0f + expf(-gp[d]));
      }
    }
    InkVkBuf bq, brt, bsnk, bgt, bkk, bkv;
    ink_vk_alloc(&vk, (size_t)M * 24 * 128 * 4, &bq);    ink_vk_upload(&vk, &bq, hq, (size_t)M * 24 * 128 * 4);
    ink_vk_alloc(&vk, (size_t)M * 24 * 1025 * 4, &brt);  ink_vk_upload(&vk, &brt, hrt, (size_t)M * 24 * 1025 * 4);
    ink_vk_alloc(&vk, (size_t)M * 24 * 4, &bsnk);        ink_vk_upload(&vk, &bsnk, hsnk, (size_t)M * 24 * 4);
    ink_vk_alloc(&vk, (size_t)M * 24 * 128 * 4, &bgt);   ink_vk_upload(&vk, &bgt, hgt, (size_t)M * 24 * 128 * 4);
    ink_vk_alloc(&vk, (size_t)kv_cap * 1024 * 2, &bkk);  ink_vk_upload(&vk, &bkk, hkk, (size_t)kv_cap * 1024 * 2);
    ink_vk_alloc(&vk, (size_t)kv_cap * 1024 * 2, &bkv);  ink_vk_upload(&vk, &bkv, hkv, (size_t)kv_cap * 1024 * 2);
    InkVkPC pc; memset(&pc, 0, sizeof pc);
    pc.p0 = bq.bda; pc.p1 = brt.bda; pc.p2 = bsnk.bda; pc.p3 = bgt.bda;
    pc.p4 = bkk.bda; pc.p5 = bkv.bda; pc.p6 = by.bda;
    pc.u0 = (uint32_t)kv_cap; pc.u1 = (uint32_t)is_swa; pc.u2 = (uint32_t)pos0; pc.u3 = (uint32_t)M;
    ink_vk_cmd_begin(&vk);
    ink_vk_dispatch(&vk, INK_VKP_FLASH_GQA, &pc, 24, (uint32_t)M, 1);
    ink_vk_submit_wait(&vk);
    ink_vk_download(&vk, yg, &by, (size_t)M * 24 * 128 * 4);
    float e = ink_vk_max_err(yc, yg, (size_t)M * 24 * 128);
    printf("  [VK 5/6] ink_vk_flash_gqa (24:8, pos=%d):  max_err=%.2e %s\n", pos0, e, e < 1e-5f ? "PASS" : "FAIL");
    if (e >= 1e-5f) fails++;
    ink_vk_free_buf(&vk, &bq); ink_vk_free_buf(&vk, &brt); ink_vk_free_buf(&vk, &bsnk);
    ink_vk_free_buf(&vk, &bgt); ink_vk_free_buf(&vk, &bkk); ink_vk_free_buf(&vk, &bkv);
    free(hq); free(hrt); free(hsnk); free(hgt); free(hkk); free(hkv);
  }

  // [6/6] ShortConv4 + Residual Add
  {
    float* sw = (float*)malloc((size_t)D * 4 * 4);
    float* hc = (float*)calloc((size_t)3 * D, 4);
    if (!sw || !hc) { free(sw); free(hc); fails++; goto vk_done; }
    for (int i = 0; i < D * 4; i++) sw[i] = 0.2f * sinf((float)i * 0.03f);
    memcpy(yc, hx, (size_t)M * D * 4);
    ink_cpu_sconv4_seq(hx, sw, hc, yc, M, D, 1);
    InkVkBuf bsw, bhist;
    ink_vk_alloc(&vk, (size_t)D * 4 * 4, &bsw); ink_vk_upload(&vk, &bsw, sw, (size_t)D * 4 * 4);
    memset(hc, 0, (size_t)3 * D * 4);
    ink_vk_alloc(&vk, (size_t)3 * D * 4, &bhist); ink_vk_upload(&vk, &bhist, hc, (size_t)3 * D * 4);
    ink_vk_upload(&vk, &by, hx, (size_t)M * D * 4);
    InkVkPC pc; memset(&pc, 0, sizeof pc);
    pc.p0 = bx.bda; pc.p1 = bsw.bda; pc.p2 = bhist.bda; pc.p3 = by.bda;
    pc.u0 = (uint32_t)M; pc.u1 = (uint32_t)D; pc.u2 = 1u;
    ink_vk_cmd_begin(&vk);
    ink_vk_dispatch(&vk, INK_VKP_SCONV4_SEQ, &pc, (uint32_t)((D + 255) / 256), 1, 1);
    ink_vk_submit_wait(&vk);
    ink_vk_download(&vk, yg, &by, (size_t)M * D * 4);
    float e = ink_vk_max_err(yc, yg, (size_t)M * D);
    printf("  [VK 6/6] ink_vk_sconv4_seq (M=%d, add=1):  max_err=%.2e %s\n", M, e, e < 1e-5f ? "PASS" : "FAIL");
    if (e >= 1e-5f) fails++;
    ink_vk_free_buf(&vk, &bsw); ink_vk_free_buf(&vk, &bhist);
    free(sw); free(hc);
  }

vk_done:
  ink_vk_free_buf(&vk, &bx); ink_vk_free_buf(&vk, &bw); ink_vk_free_buf(&vk, &by);
  free(hx); free(hw); free(yc); free(yg);
  ink_vk_destroy(&vk);
  printf("inkling-vk selfcheck: %s (%d failures)\n", fails == 0 ? "ALL 6/6 PASS" : "FAIL", fails);
  return fails ? 1 : 0;
}

static inline int ink_vk_hal_available(void) {
  InkVkCtx vk;
  char err[128] = {0};
  if (ink_vk_init(&vk, err, sizeof err) != 0) return 0;
  ink_vk_destroy(&vk);
  return 1;
}

static inline int ink_vk_hal_run_main(int argc, char** argv) {
  int do_bench = 0;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--bench")) do_bench = 1;
    if (!strcmp(argv[i], "--selfcheck")) return ink_vk_selfcheck_and_bench(do_bench || 1);
  }
  return ink_vk_selfcheck_and_bench(1);
}

static inline void ink_vk_register_hal(void) {
  InkHalHooks h;
  memset(&h, 0, sizeof h);
  h.kind = INK_BACKEND_VULKAN;
  h.name = "vulkan-1.3-bda";
  h.available = ink_vk_hal_available;
  h.run_main = ink_vk_hal_run_main;
  ink_hal_register(&h, 1);
}

#endif // LLB_INKLING_VK_H
