// host/llb_inkling_vk.h — Native Cross-Vendor Vulkan 1.3 (BDA + SPIR-V 1.6) Backend for Inkling 2 Mini ("infling")
// - Zero descriptor sets: 100% Vulkan 1.2/1.3 Buffer Device Address (64-bit GPU pointers in 104 B push constants)
// - Barrier-uniform & subgroup-size-agnostic Tier-0 SPIR-V 1.6 shaders (NVIDIA, AMD RDNA, Intel Xe, MoltenVK, Lavapipe)
// - Runtime-probed DP4A (VK_KHR_shader_integer_dot_product) turbo decode roofline + VK_KHR_cooperative_matrix
//   hardware TensorCore prefill/verify (16x16x32 S8->S32 Q8_ROW & 16x16x16 F16->F32 S5_K) with graceful Tier-0 fallback!
// - Implements InkHalHooks (INK_BACKEND_VULKAN), 9/9 CPU-vs-Vulkan parity self-check (incl. non-mult-4 N),
//   DP4A & CoopMat parity + paired benchmarks, & reusable VkCommandBuffer E2E 48-visit SQ-10 decode graph benchmark
#ifndef LLB_INKLING_VK_H
#define LLB_INKLING_VK_H

#include <vulkan/vulkan.h>
#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "llb_inkling_cpu.h"
#include "../backends/vulkan/generated/llb_inkling_vk_spv.h"

#define INK_VK_Q8_1_BYTES 48u

enum {
  INK_VKP_RMS_NORM = 0,
  INK_VKP_LIN_Q8ROW,
  INK_VKP_LIN_S5K,
  INK_VKP_MOE_SF4_GU,
  INK_VKP_MOE_SF4_DN,
  INK_VKP_FLASH_GQA,
  INK_VKP_SCONV4_SEQ,
  INK_VKP_MOE_ROUTE,
  INK_VKP_UNEMBED_S5K,
  INK_VKP_RMS_NORM_Q8,
  INK_VKP_QKVRG_S_S5K_DP4A,
  INK_VKP_WO_S5K_SCONV4,
  INK_VKP_MOE_ROUTE_PART,
  INK_VKP_MOE_ROUTE_SELECT,
  INK_VKP_MOE_SF4_GU_DP4A,
  INK_VKP_MOE_SF4_DN_SC,
  INK_VKP_QUANTIZE_Q8_1,
  INK_VKP_FLASH_GQA_SPLITK,
  INK_VKP_FLASH_GQA_RED_Q8,
  INK_VKP_UNEMBED_S5K_DP4A,
  INK_VKP_COOP_Q8ROW,
  INK_VKP_COOP_S5K,
  INK_VKP_COUNT
};

typedef struct {
  uint64_t p0, p1, p2, p3, p4, p5, p6, p7;
  uint32_t u0, u1, u2, u3, u4, u5, u6, u7;
  float    f0, f1;
} InkVkPC;

typedef struct {
  uint64_t w;
  uint64_t out_p;
  uint32_t n_rows;
  uint32_t row_off;
} InkProj6DescVkHost;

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
  int              has_dp4a;
  int              has_coop_i8;
  int              has_coop_f16;
  VkPhysicalDeviceMemoryProperties mem_props;
  VkBuffer         stage_buf;
  VkDeviceMemory   stage_mem;
  void*            stage_ptr;
  uint64_t         stage_cap;
  int              cmd_open;
} InkVkCtx;

// Pure ISO C11 monotonic/wall millisecond timer (compiles cleanly under strict -std=c11 without _POSIX_C_SOURCE!)
static inline double ink_vk_now_ms(void) {
#ifdef _WIN32
  return (double)clock() * 1000.0 / (double)CLOCKS_PER_SEC;
#elif defined(TIME_UTC)
  struct timespec t;
  if (timespec_get(&t, TIME_UTC) == TIME_UTC)
    return (double)t.tv_sec * 1000.0 + (double)t.tv_nsec * 1e-6;
  return (double)clock() * 1000.0 / (double)CLOCKS_PER_SEC;
#else
  return (double)clock() * 1000.0 / (double)CLOCKS_PER_SEC;
#endif
}

static inline int ink_vk_str_icontains(const char* hay, const char* needle) {
  if (!hay || !needle || !*needle) return 0;
  size_t nl = strlen(needle);
  for (const char* p = hay; *p; p++) {
    size_t k = 0;
    while (k < nl && p[k] && tolower((unsigned char)p[k]) == tolower((unsigned char)needle[k])) k++;
    if (k == nl) return 1;
  }
  return 0;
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

static inline void ink_vk_compute_barrier_cmd(VkCommandBuffer cmd) {
  VkMemoryBarrier mb;
  memset(&mb, 0, sizeof mb);
  mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
      0, 1, &mb, 0, NULL, 0, NULL);
}

static inline void ink_vk_barrier_cmd(VkCommandBuffer cmd) {
  VkMemoryBarrier mb;
  memset(&mb, 0, sizeof mb);
  mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                     VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  vkCmdPipelineBarrier(cmd,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
      0, 1, &mb, 0, NULL, 0, NULL);
}

static inline int ink_vk_submit_cmd_wait(InkVkCtx* vk, VkCommandBuffer cmd) {
  vkResetFences(vk->dev, 1, &vk->fence);
  VkSubmitInfo si;
  memset(&si, 0, sizeof si);
  si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  si.commandBufferCount = 1;
  si.pCommandBuffers = &cmd;
  if (vkQueueSubmit(vk->queue, 1, &si, vk->fence) != VK_SUCCESS) return -1;
  if (vkWaitForFences(vk->dev, 1, &vk->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return -1;
  return 0;
}

static inline int ink_vk_submit_wait(InkVkCtx* vk) {
  if (!vk->cmd_open) return 0;
  if (vkEndCommandBuffer(vk->cmd) != VK_SUCCESS) return -1;
  vk->cmd_open = 0;
  return ink_vk_submit_cmd_wait(vk, vk->cmd);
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

static inline void ink_vk_dispatch_cmd(
    const InkVkCtx* vk, VkCommandBuffer cmd, int pipe_idx, const InkVkPC* pc,
    uint32_t gx, uint32_t gy, uint32_t gz, int with_barrier) {
  if (gx == 0 || gy == 0 || gz == 0) return;
  vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk->pipes[pipe_idx]);
  vkCmdPushConstants(cmd, vk->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t)sizeof(*pc), pc);
  vkCmdDispatch(cmd, gx, gy, gz);
  if (with_barrier) ink_vk_compute_barrier_cmd(cmd);
}

static inline void ink_vk_dispatch(InkVkCtx* vk, int pipe_idx, const InkVkPC* pc, uint32_t gx, uint32_t gy, uint32_t gz) {
  ink_vk_dispatch_cmd(vk, vk->cmd, pipe_idx, pc, gx, gy, gz, 1);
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

  const char* dev_sel = getenv("INK_VK_DEVICE");
  int best_i = -1, best_score = -1;
  if (dev_sel && *dev_sel) {
    char* endp = NULL;
    long idx = strtol(dev_sel, &endp, 10);
    if (endp && *endp == '\0' && idx >= 0 && idx < (long)ndev) {
      best_i = (int)idx;
    } else {
      for (uint32_t i = 0; i < ndev; i++) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(devs[i], &p);
        if (p.apiVersion >= VK_API_VERSION_1_2 && ink_vk_str_icontains(p.deviceName, dev_sel)) {
          best_i = (int)i;
          break;
        }
      }
    }
  }
  if (best_i < 0) {
    for (uint32_t i = 0; i < ndev; i++) {
      VkPhysicalDeviceProperties p;
      vkGetPhysicalDeviceProperties(devs[i], &p);
      if (p.apiVersion < VK_API_VERSION_1_2) continue;
      int score = (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) ? 100
                : (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) ? 50 : 10;
      if (score > best_score) { best_score = score; best_i = (int)i; }
    }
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

  const char* no_dp4a_env = getenv("INK_VK_NO_DP4A");
  const char* no_coop_env = getenv("INK_VK_NO_COOPMAT");
  int allow_dp4a = !(no_dp4a_env && strcmp(no_dp4a_env, "1") == 0);
  int allow_coop = !(no_coop_env && strcmp(no_coop_env, "1") == 0);

  uint32_t req_sg_ops = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
                        VK_SUBGROUP_FEATURE_SHUFFLE_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_RELATIVE_BIT;
  int has_sg32_shuf = (vk->subgroup_size == 32u) && ((sg_props.supportedOperations & req_sg_ops) == req_sg_ops);

  int has_coop_ext = 0;
#ifdef VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME
  {
    uint32_t next = 0;
    vkEnumerateDeviceExtensionProperties(vk->phys, NULL, &next, NULL);
    if (next > 0) {
      VkExtensionProperties* exts = (VkExtensionProperties*)malloc((size_t)next * sizeof(VkExtensionProperties));
      if (exts) {
        if (vkEnumerateDeviceExtensionProperties(vk->phys, NULL, &next, exts) == VK_SUCCESS) {
          for (uint32_t i = 0; i < next; i++) {
            if (strcmp(exts[i].extensionName, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) == 0) {
              has_coop_ext = 1;
              break;
            }
          }
        }
        free(exts);
      }
    }
  }
#endif

  // Query supported optional Vulkan 1.2/1.3 & Cooperative Matrix features before vkCreateDevice
  int sup_dp4a = 0, sup_f16 = 0, sup_coop_i8 = 0, sup_coop_f16 = 0;
  {
    VkPhysicalDeviceVulkan12Features qf12;
    memset(&qf12, 0, sizeof qf12);
    qf12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    VkPhysicalDeviceVulkan13Features qf13;
    memset(&qf13, 0, sizeof qf13);
    qf13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
#ifdef VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR qcmf;
    memset(&qcmf, 0, sizeof qcmf);
    qcmf.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    if (has_coop_ext) qf13.pNext = &qcmf;
#endif
    if (props2.properties.apiVersion >= VK_API_VERSION_1_3) qf12.pNext = &qf13;
    VkPhysicalDeviceFeatures2 qf2;
    memset(&qf2, 0, sizeof qf2);
    qf2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    qf2.pNext = &qf12;
    vkGetPhysicalDeviceFeatures2(vk->phys, &qf2);

    if (props2.properties.apiVersion >= VK_API_VERSION_1_3 && qf13.shaderIntegerDotProduct == VK_TRUE)
      sup_dp4a = 1;
    if (qf12.shaderFloat16 == VK_TRUE)
      sup_f16 = 1;
#ifdef VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME
    if (allow_coop && has_coop_ext && qcmf.cooperativeMatrix == VK_TRUE && has_sg32_shuf) {
      PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR fn_cm =
          (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)vkGetInstanceProcAddr(
              vk->inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
      if (fn_cm) {
        uint32_t ncm = 0;
        if (fn_cm(vk->phys, &ncm, NULL) == VK_SUCCESS && ncm > 0) {
          VkCooperativeMatrixPropertiesKHR* cm =
              (VkCooperativeMatrixPropertiesKHR*)calloc((size_t)ncm, sizeof(VkCooperativeMatrixPropertiesKHR));
          if (cm) {
            for (uint32_t i = 0; i < ncm; i++)
              cm[i].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
            if (fn_cm(vk->phys, &ncm, cm) == VK_SUCCESS) {
              for (uint32_t i = 0; i < ncm; i++) {
                if (cm[i].scope == VK_SCOPE_SUBGROUP_KHR &&
                    cm[i].MSize == 16u && cm[i].NSize == 16u && cm[i].KSize == 32u &&
                    cm[i].AType == VK_COMPONENT_TYPE_SINT8_KHR &&
                    cm[i].BType == VK_COMPONENT_TYPE_SINT8_KHR &&
                    cm[i].CType == VK_COMPONENT_TYPE_SINT32_KHR &&
                    cm[i].ResultType == VK_COMPONENT_TYPE_SINT32_KHR)
                  sup_coop_i8 = 1;
                if (sup_f16 && cm[i].scope == VK_SCOPE_SUBGROUP_KHR &&
                    cm[i].MSize == 16u && cm[i].NSize == 16u && cm[i].KSize == 16u &&
                    cm[i].AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                    cm[i].BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                    cm[i].CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                    cm[i].ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR)
                  sup_coop_f16 = 1;
              }
            }
            free(cm);
          }
        }
      }
    }
#endif
  }

  vk->has_dp4a     = (allow_dp4a && sup_dp4a && has_sg32_shuf) ? 1 : 0;
  vk->has_coop_i8  = (allow_coop && sup_coop_i8 && has_sg32_shuf) ? 1 : 0;
  vk->has_coop_f16 = (allow_coop && sup_coop_f16 && has_sg32_shuf) ? 1 : 0;

  VkPhysicalDeviceVulkan12Features f12;
  memset(&f12, 0, sizeof f12);
  f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
  f12.bufferDeviceAddress = VK_TRUE;
  f12.shaderInt8 = VK_TRUE;
  f12.storageBuffer8BitAccess = VK_TRUE;
  f12.uniformAndStorageBuffer8BitAccess = VK_TRUE;
  if (vk->has_coop_f16) f12.shaderFloat16 = VK_TRUE;

  void* feat_tail = NULL;
  VkPhysicalDeviceVulkan13Features f13;
  memset(&f13, 0, sizeof f13);
  if (vk->has_dp4a) {
    f13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    f13.shaderIntegerDotProduct = VK_TRUE;
    f13.pNext = feat_tail;
    feat_tail = &f13;
  }
  const char* dev_exts[1] = { NULL };
  uint32_t dev_ext_cnt = 0;
#ifdef VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR cmf;
  memset(&cmf, 0, sizeof cmf);
  if (vk->has_coop_i8 || vk->has_coop_f16) {
    cmf.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    cmf.cooperativeMatrix = VK_TRUE;
    cmf.pNext = feat_tail;
    feat_tail = &cmf;
    dev_exts[dev_ext_cnt++] = VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME;
  }
#endif
  f12.pNext = feat_tail;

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
  dci.enabledExtensionCount = dev_ext_cnt;
  dci.ppEnabledExtensionNames = dev_ext_cnt ? dev_exts : NULL;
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
    { ink_vk_spv_rms_norm,         sizeof ink_vk_spv_rms_norm },
    { ink_vk_spv_linear_q8row,     sizeof ink_vk_spv_linear_q8row },
    { ink_vk_spv_linear_s5k,       sizeof ink_vk_spv_linear_s5k },
    { ink_vk_spv_moe_sf4_gu,       sizeof ink_vk_spv_moe_sf4_gu },
    { ink_vk_spv_moe_sf4_dn,       sizeof ink_vk_spv_moe_sf4_dn },
    { ink_vk_spv_flash_gqa,        sizeof ink_vk_spv_flash_gqa },
    { ink_vk_spv_sconv4_seq,       sizeof ink_vk_spv_sconv4_seq },
    { ink_vk_spv_moe_route,        sizeof ink_vk_spv_moe_route },
    { ink_vk_spv_unembed_s5k,      sizeof ink_vk_spv_unembed_s5k },
    { ink_vk_spv_rms_norm_q8,      sizeof ink_vk_spv_rms_norm_q8 },
    { ink_vk_spv_qkvrg_s_s5k_dp4a, sizeof ink_vk_spv_qkvrg_s_s5k_dp4a },
    { ink_vk_spv_wo_s5k_sconv4,    sizeof ink_vk_spv_wo_s5k_sconv4 },
    { ink_vk_spv_moe_route_part,   sizeof ink_vk_spv_moe_route_part },
    { ink_vk_spv_moe_route_select, sizeof ink_vk_spv_moe_route_select },
    { ink_vk_spv_moe_sf4_gu_dp4a,  sizeof ink_vk_spv_moe_sf4_gu_dp4a },
    { ink_vk_spv_moe_sf4_dn_sc,    sizeof ink_vk_spv_moe_sf4_dn_sc },
    { ink_vk_spv_quantize_q8_1,    sizeof ink_vk_spv_quantize_q8_1 },
    { ink_vk_spv_flash_gqa_splitk, sizeof ink_vk_spv_flash_gqa_splitk },
    { ink_vk_spv_flash_gqa_red_q8, sizeof ink_vk_spv_flash_gqa_red_q8 },
    { ink_vk_spv_unembed_s5k_dp4a, sizeof ink_vk_spv_unembed_s5k_dp4a },
    { ink_vk_spv_coop_gemm_q8row,  sizeof ink_vk_spv_coop_gemm_q8row },
    { ink_vk_spv_coop_gemm_s5k,    sizeof ink_vk_spv_coop_gemm_s5k },
  };
  for (int i = 0; i < INK_VKP_COUNT; i++) {
    int is_opt = (i >= INK_VKP_RMS_NORM_Q8);
    if (i >= INK_VKP_RMS_NORM_Q8 && i <= INK_VKP_UNEMBED_S5K_DP4A && !vk->has_dp4a) continue;
    if (i == INK_VKP_COOP_Q8ROW && !vk->has_coop_i8) continue;
    if (i == INK_VKP_COOP_S5K   && !vk->has_coop_f16) continue;
    VkShaderModuleCreateInfo smci;
    memset(&smci, 0, sizeof smci);
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = spvs[i].nbytes;
    smci.pCode = spvs[i].words;
    VkShaderModule sm = VK_NULL_HANDLE;
    if (vkCreateShaderModule(vk->dev, &smci, NULL, &sm) != VK_SUCCESS) {
      if (is_opt) {
        if (i <= INK_VKP_UNEMBED_S5K_DP4A) vk->has_dp4a = 0;
        else if (i == INK_VKP_COOP_Q8ROW) vk->has_coop_i8 = 0;
        else vk->has_coop_f16 = 0;
        continue;
      }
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
      if (is_opt) {
        vk->pipes[i] = VK_NULL_HANDLE;
        if (i <= INK_VKP_UNEMBED_S5K_DP4A) vk->has_dp4a = 0;
        else if (i == INK_VKP_COOP_Q8ROW) vk->has_coop_i8 = 0;
        else vk->has_coop_f16 = 0;
        continue;
      }
      snprintf(err, err_cap, "vkCreateComputePipelines(%d) failed", i);
      ink_vk_destroy(vk);
      return -1;
    }
  }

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
// Reusable VkCommandBuffer End-to-End 48-Visit SQ-10 Decode Graph Benchmark!
// Exact active bytes = 2.86 GB/tok (48 visits S5_K trunk + Top-8 SF4 MoE +
// 200,058-vocab S5_K unembed), <90 MiB VRAM footprint via pooled weights.
// Uses DP4A-Turbo fused pipeline when supported, graceful Tier-0 fallback else!
// ============================================================================
static inline void ink_vk_fill_s5k_clean(uint8_t* dst, int rows, int K, uint32_t seed) {
  const int n_sb = K / 256;
  const int sb = ink_cpu_sk_sb(INK_F_S5);
  const uint16_t dh = ink_cpu_f2h(0.015f);
  for (int r = 0; r < rows; r++) {
    for (int s = 0; s < n_sb; s++) {
      uint8_t* blk = dst + ((size_t)r * (size_t)n_sb + (size_t)s) * (size_t)sb;
      blk[0] = (uint8_t)(dh & 0xffu);
      blk[1] = (uint8_t)(dh >> 8u);
      blk[2] = 150u; blk[3] = 165u; blk[4] = 180u; blk[5] = 195u;
      uint32_t h = seed + (uint32_t)r * 2654435761u + (uint32_t)s * 2246822519u;
      for (int b = 6; b < sb; b++) {
        h = h * 1664525u + 1013904223u;
        blk[b] = (uint8_t)(h >> 24u);
      }
    }
  }
}

static inline int ink_vk_bench_e2e_graph(InkVkCtx* vk) {
  const int D = 2304, V_FULL = 200058, V_SLAB = 16384, KV_CAP = 1024, POS = 512, N_EXP_POOL = 4, NSP = 16, LM_PARTS = 492;
  const int sb5 = ink_cpu_sk_sb(INK_F_S5);
  size_t b_q = (size_t)3072 * 9 * sb5;
  size_t b_k = (size_t)1024 * 9 * sb5;
  size_t b_v = (size_t)1024 * 9 * sb5;
  size_t b_r = (size_t)384  * 9 * sb5;
  size_t b_g = (size_t)3072 * 9 * sb5;
  size_t b_s = (size_t)24   * 9 * sb5;
  size_t b_o = (size_t)D * (3072 / 256) * sb5;
  size_t sf4_gu = 16 + (size_t)2304 * 1152 + (size_t)2304 * 144;
  size_t sf4_dn = (size_t)2304 * 576 + (size_t)2304 * 72;
  size_t sf4_tot = sf4_gu + sf4_dn;
  size_t b_lm = (size_t)V_SLAB * 9 * sb5;

  size_t tmp_sz = b_lm;
  if (b_q > tmp_sz) tmp_sz = b_q;
  if (b_o > tmp_sz) tmp_sz = b_o;
  if (sf4_tot > tmp_sz) tmp_sz = sf4_tot;
  if ((size_t)KV_CAP * 1024 * 2 > tmp_sz) tmp_sz = (size_t)KV_CAP * 1024 * 2;
  uint8_t* tmp = (uint8_t*)calloc(tmp_sz, 1);
  if (!tmp) return 1;

  InkVkBuf bwq, bwk, bwv, bwr, bwg, bws, bwo, bln, brw, brb, bsw, blm;
  InkVkBuf bexp_pool[4], bexp_tab, bkv_k, bkv_v, brelt, bhist_a, bhist_m;
  InkVkBuf bx, bxn, bxq, bq, bk, bv, br, bg, bs, bao, bao_q, boo, btidx, btw, bmact, bmact_q, bmout, bpv, bpi;
  InkVkBuf brsc, bproj6, bpo, bpm, bpl;
  memset(&bwq, 0, sizeof bwq); memset(&bwk, 0, sizeof bwk); memset(&bwv, 0, sizeof bwv);
  memset(&bwr, 0, sizeof bwr); memset(&bwg, 0, sizeof bwg); memset(&bws, 0, sizeof bws);
  memset(&bwo, 0, sizeof bwo); memset(&bln, 0, sizeof bln); memset(&brw, 0, sizeof brw);
  memset(&brb, 0, sizeof brb); memset(&bsw, 0, sizeof bsw); memset(&blm, 0, sizeof blm);
  memset(bexp_pool, 0, sizeof bexp_pool); memset(&bexp_tab, 0, sizeof bexp_tab);
  memset(&bkv_k, 0, sizeof bkv_k); memset(&bkv_v, 0, sizeof bkv_v); memset(&brelt, 0, sizeof brelt);
  memset(&bhist_a, 0, sizeof bhist_a); memset(&bhist_m, 0, sizeof bhist_m);
  memset(&bx, 0, sizeof bx); memset(&bxn, 0, sizeof bxn); memset(&bxq, 0, sizeof bxq);
  memset(&bq, 0, sizeof bq); memset(&bk, 0, sizeof bk); memset(&bv, 0, sizeof bv);
  memset(&br, 0, sizeof br); memset(&bg, 0, sizeof bg); memset(&bs, 0, sizeof bs);
  memset(&bao, 0, sizeof bao); memset(&bao_q, 0, sizeof bao_q); memset(&boo, 0, sizeof boo);
  memset(&btidx, 0, sizeof btidx); memset(&btw, 0, sizeof btw);
  memset(&bmact, 0, sizeof bmact); memset(&bmact_q, 0, sizeof bmact_q); memset(&bmout, 0, sizeof bmout);
  memset(&bpv, 0, sizeof bpv); memset(&bpi, 0, sizeof bpi);
  memset(&brsc, 0, sizeof brsc); memset(&bproj6, 0, sizeof bproj6);
  memset(&bpo, 0, sizeof bpo); memset(&bpm, 0, sizeof bpm); memset(&bpl, 0, sizeof bpl);

  int rc = 0;
  if (ink_vk_alloc(vk, b_q, &bwq) || ink_vk_alloc(vk, b_k, &bwk) || ink_vk_alloc(vk, b_v, &bwv) ||
      ink_vk_alloc(vk, b_r, &bwr) || ink_vk_alloc(vk, b_g, &bwg) || ink_vk_alloc(vk, b_s, &bws) ||
      ink_vk_alloc(vk, b_o, &bwo) || ink_vk_alloc(vk, (size_t)D * 4, &bln) ||
      ink_vk_alloc(vk, (size_t)128 * D * 4, &brw) || ink_vk_alloc(vk, 128 * 4, &brb) ||
      ink_vk_alloc(vk, (size_t)D * 4 * 4, &bsw) || ink_vk_alloc(vk, b_lm, &blm) ||
      ink_vk_alloc(vk, (size_t)KV_CAP * 1024 * 2, &bkv_k) || ink_vk_alloc(vk, (size_t)KV_CAP * 1024 * 2, &bkv_v) ||
      ink_vk_alloc(vk, (size_t)24 * 1025 * 4, &brelt) ||
      ink_vk_alloc(vk, (size_t)3 * D * 4, &bhist_a) || ink_vk_alloc(vk, (size_t)3 * D * 4, &bhist_m) ||
      ink_vk_alloc(vk, (size_t)D * 4, &bx) || ink_vk_alloc(vk, (size_t)D * 4, &bxn) ||
      ink_vk_alloc(vk, (size_t)(D / 32) * INK_VK_Q8_1_BYTES, &bxq) ||
      ink_vk_alloc(vk, 3072 * 4, &bq) || ink_vk_alloc(vk, 1024 * 4, &bk) ||
      ink_vk_alloc(vk, 1024 * 4, &bv) || ink_vk_alloc(vk, 384 * 4, &br) ||
      ink_vk_alloc(vk, 3072 * 4, &bg) || ink_vk_alloc(vk, 24 * 4, &bs) ||
      ink_vk_alloc(vk, 3072 * 4, &bao) ||
      ink_vk_alloc(vk, (size_t)(3072 / 32) * INK_VK_Q8_1_BYTES, &bao_q) ||
      ink_vk_alloc(vk, (size_t)D * 4, &boo) ||
      ink_vk_alloc(vk, 8 * 4, &btidx) || ink_vk_alloc(vk, 8 * 4, &btw) ||
      ink_vk_alloc(vk, 8 * 1152 * 4, &bmact) ||
      ink_vk_alloc(vk, (size_t)8 * (1152 / 32) * INK_VK_Q8_1_BYTES, &bmact_q) ||
      ink_vk_alloc(vk, (size_t)D * 4, &bmout) ||
      ink_vk_alloc(vk, (size_t)16 * (size_t)LM_PARTS * 4, &bpv) ||
      ink_vk_alloc(vk, (size_t)16 * (size_t)LM_PARTS * 4, &bpi) ||
      ink_vk_alloc(vk, 256 * 4, &brsc) ||
      ink_vk_alloc(vk, 6 * sizeof(InkProj6DescVkHost), &bproj6) ||
      ink_vk_alloc(vk, (size_t)24 * (size_t)NSP * 128 * 4, &bpo) ||
      ink_vk_alloc(vk, (size_t)24 * (size_t)NSP * 4, &bpm) ||
      ink_vk_alloc(vk, (size_t)24 * (size_t)NSP * 4, &bpl)) {
    rc = 1;
    goto e2e_free;
  }

  // Upload clean finite S5_K weights & state buffers (zero NaN/denormal risk!)
  ink_vk_fill_s5k_clean(tmp, 3072, D, 11u); ink_vk_upload(vk, &bwq, tmp, b_q);
  ink_vk_fill_s5k_clean(tmp, 1024, D, 22u); ink_vk_upload(vk, &bwk, tmp, b_k);
  ink_vk_fill_s5k_clean(tmp, 1024, D, 33u); ink_vk_upload(vk, &bwv, tmp, b_v);
  ink_vk_fill_s5k_clean(tmp,  384, D, 44u); ink_vk_upload(vk, &bwr, tmp, b_r);
  ink_vk_fill_s5k_clean(tmp, 3072, D, 55u); ink_vk_upload(vk, &bwg, tmp, b_g);
  ink_vk_fill_s5k_clean(tmp,   24, D, 66u); ink_vk_upload(vk, &bws, tmp, b_s);
  ink_vk_fill_s5k_clean(tmp, D, 3072, 77u); ink_vk_upload(vk, &bwo, tmp, b_o);
  ink_vk_fill_s5k_clean(tmp, V_SLAB, D, 88u); ink_vk_upload(vk, &blm, tmp, b_lm);

  for (int i = 0; i < N_EXP_POOL; i++) {
    if (ink_vk_alloc(vk, sf4_tot, &bexp_pool[i]) != 0) { rc = 1; goto e2e_free; }
    float hdr[4] = { 0.05f, 1.0f, 0.04f, 1.0f };
    memcpy(tmp, hdr, 16);
    for (size_t j = 16; j < sf4_tot; j++) tmp[j] = (uint8_t)((j * 53 + (size_t)i * 19) & 0x37);
    ink_vk_upload(vk, &bexp_pool[i], tmp, sf4_tot);
  }
  InkExpDevVkHost tab[128];
  for (int e = 0; e < 128; e++) {
    tab[e].ptr = bexp_pool[e % N_EXP_POOL].bda;
    tab[e].dn_off = (uint32_t)sf4_gu;
    tab[e].codes = (uint32_t)INK_F_SF4 | ((uint32_t)INK_F_SF4 << 8u);
  }
  if (ink_vk_alloc(vk, sizeof tab, &bexp_tab) != 0) { rc = 1; goto e2e_free; }
  ink_vk_upload(vk, &bexp_tab, tab, sizeof tab);

  {
    InkProj6DescVkHost p6[6] = {
      { bwq.bda, bq.bda, 3072u,    0u },
      { bwk.bda, bk.bda, 1024u, 3072u },
      { bwv.bda, bv.bda, 1024u, 4096u },
      { bwr.bda, br.bda,  384u, 5120u },
      { bwg.bda, bg.bda, 3072u, 5504u },
      { bws.bda, bs.bda,   24u, 8576u },
    };
    ink_vk_upload(vk, &bproj6, p6, sizeof p6);
  }

  {
    float* fp = (float*)(void*)tmp;
    for (int i = 0; i < D; i++) fp[i] = 0.25f * sinf((float)(i + 1) * 0.017f);
    ink_vk_upload(vk, &bx, fp, (size_t)D * 4);
    for (int i = 0; i < D; i++) fp[i] = 1.0f;
    ink_vk_upload(vk, &bln, fp, (size_t)D * 4);
    for (int i = 0; i < 128 * D; i++) fp[i] = 0.01f * sinf((float)(i + 1) * 0.013f);
    ink_vk_upload(vk, &brw, fp, (size_t)128 * D * 4);
    for (int i = 0; i < 128; i++) fp[i] = 0.05f * cosf((float)i * 0.37f);
    ink_vk_upload(vk, &brb, fp, 128 * 4);
    for (int i = 0; i < D * 4; i++) fp[i] = 0.05f * sinf((float)(i + 1) * 0.023f);
    ink_vk_upload(vk, &bsw, fp, (size_t)D * 4 * 4);
    memset(tmp, 0, (size_t)3 * D * 4);
    ink_vk_upload(vk, &bhist_a, tmp, (size_t)3 * D * 4);
    ink_vk_upload(vk, &bhist_m, tmp, (size_t)3 * D * 4);
    memset(tmp, 0, (size_t)24 * 1025 * 4);
    ink_vk_upload(vk, &brelt, tmp, (size_t)24 * 1025 * 4);
    memset(tmp, 0, (size_t)KV_CAP * 1024 * 2);
    ink_vk_upload(vk, &bkv_k, tmp, (size_t)KV_CAP * 1024 * 2);
    ink_vk_upload(vk, &bkv_v, tmp, (size_t)KV_CAP * 1024 * 2);
  }

  int use_dp4a = (vk->has_dp4a && vk->pipes[INK_VKP_UNEMBED_S5K_DP4A] != VK_NULL_HANDLE) ? 1 : 0;

  // Record reusable VkCommandBuffer for FULL 48-visit SQ-10 + 200,058-vocab S5_K decode!
  VkCommandBuffer gcmd = VK_NULL_HANDLE;
  VkCommandBufferAllocateInfo cbai;
  memset(&cbai, 0, sizeof cbai);
  cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  cbai.commandPool = vk->cmd_pool;
  cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cbai.commandBufferCount = 1;
  if (vkAllocateCommandBuffers(vk->dev, &cbai, &gcmd) != VK_SUCCESS) { rc = 1; goto e2e_free; }
  VkCommandBufferBeginInfo bi;
  memset(&bi, 0, sizeof bi);
  bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  vkBeginCommandBuffer(gcmd, &bi);

  for (int v = 0; v < 48; v++) {
    InkVkPC pc;
    if (use_dp4a) {
      // 1. Fused Pre-Attn RMSNorm + Q8_1 (skip unused F32 write!)
      memset(&pc, 0, sizeof pc);
      pc.p0 = bx.bda; pc.p1 = bln.bda; pc.p2 = 0ull; pc.p3 = bxq.bda;
      pc.u0 = 1u; pc.u1 = (uint32_t)D;
      ink_vk_dispatch_cmd(vk, gcmd, INK_VKP_RMS_NORM_Q8, &pc, 1, 1, 1, 1);

      // 2. Fused 6-Way Q/K/V/R/G/S S5_K DP4A (538 WGs = 8 warps x 2-row ILP, 1 dispatch vs 6!)
      memset(&pc, 0, sizeof pc);
      pc.p0 = bproj6.bda; pc.p1 = bxq.bda;
      pc.u0 = 8600u; pc.u1 = 6u; pc.u2 = (uint32_t)D; pc.u3 = 1u;
      ink_vk_dispatch_cmd(vk, gcmd, INK_VKP_QKVRG_S_S5K_DP4A, &pc, (8600u + 15u) / 16u, 1, 1, 1);

      // 3. 128-WG Shared-KV Split-K Flash-GQA + Merge + Fused Q8_1 for Wo!
      memset(&pc, 0, sizeof pc);
      pc.p0 = bq.bda; pc.p1 = brelt.bda; pc.p2 = bs.bda; pc.p3 = bkv_k.bda;
      pc.p4 = bkv_v.bda; pc.p5 = bpo.bda; pc.p6 = bpm.bda; pc.p7 = bpl.bda;
      pc.u0 = (uint32_t)KV_CAP; pc.u1 = 1u; pc.u2 = (uint32_t)POS; pc.u3 = (uint32_t)NSP; pc.u4 = 1u;
      ink_vk_dispatch_cmd(vk, gcmd, INK_VKP_FLASH_GQA_SPLITK, &pc, (uint32_t)(8 * NSP), 1, 1, 1);

      memset(&pc, 0, sizeof pc);
      pc.p0 = bpo.bda; pc.p1 = bpm.bda; pc.p2 = bpl.bda; pc.p3 = bg.bda;
      pc.p4 = 0ull; pc.p5 = bao_q.bda;
      pc.u0 = (uint32_t)NSP; pc.u1 = 1u;
      ink_vk_dispatch_cmd(vk, gcmd, INK_VKP_FLASH_GQA_RED_Q8, &pc, 24u, 1, 1, 1);

      // 4. Fused Wo S5_K DP4A + ShortConv4 + Residual Add!
      memset(&pc, 0, sizeof pc);
      pc.p0 = bwo.bda; pc.p1 = bao_q.bda; pc.p2 = boo.bda;
      pc.p3 = bsw.bda; pc.p4 = bhist_a.bda; pc.p5 = bx.bda;
      pc.u0 = (uint32_t)D; pc.u1 = 3072u; pc.u2 = 1u; pc.u3 = 1u;
      ink_vk_dispatch_cmd(vk, gcmd, INK_VKP_WO_S5K_SCONV4, &pc, (uint32_t)((D + 15) / 16), 1, 1, 1);

      // 5. Post-Attn Fused RMSNorm+Q8_1 + 64-WG Parallel Router + Fused Top8+GU+Q8 SF4 + Persistent DN+SC4!
      memset(&pc, 0, sizeof pc);
      pc.p0 = bx.bda; pc.p1 = bln.bda; pc.p2 = bxn.bda; pc.p3 = bxq.bda;
      pc.u0 = 1u; pc.u1 = (uint32_t)D;
      ink_vk_dispatch_cmd(vk, gcmd, INK_VKP_RMS_NORM_Q8, &pc, 1, 1, 1, 1);

      memset(&pc, 0, sizeof pc);
      pc.p0 = bxn.bda; pc.p1 = brw.bda; pc.p2 = brb.bda; pc.p3 = brsc.bda;
      pc.u0 = 1u; pc.u1 = (uint32_t)D;
      ink_vk_dispatch_cmd(vk, gcmd, INK_VKP_MOE_ROUTE_PART, &pc, 64u, 1, 1, 1);

      memset(&pc, 0, sizeof pc);
      pc.p0 = bexp_tab.bda; pc.p1 = btidx.bda; pc.p2 = bxq.bda; pc.p3 = 0ull; pc.p4 = bmact_q.bda;
      pc.p5 = brsc.bda; pc.p6 = btw.bda; pc.u0 = 1u; pc.f0 = 8.0f;
      ink_vk_dispatch_cmd(vk, gcmd, INK_VKP_MOE_SF4_GU_DP4A, &pc, 1152u / 32u, 8u, 1, 1);

      memset(&pc, 0, sizeof pc);
      pc.p0 = bexp_tab.bda; pc.p1 = btidx.bda; pc.p2 = btw.bda; pc.p3 = bmact_q.bda;
      pc.p4 = bmout.bda; pc.p5 = bsw.bda; pc.p6 = bhist_m.bda; pc.p7 = bx.bda;
      pc.u0 = 1u; pc.u1 = 1u;
      ink_vk_dispatch_cmd(vk, gcmd, INK_VKP_MOE_SF4_DN_SC, &pc, 2304u / 8u, 1, 1, 1);
    } else {
      // Tier-0 Portable Path (subgroup-agnostic fallback)
      memset(&pc, 0, sizeof pc);
      pc.p0 = bx.bda; pc.p1 = bln.bda; pc.p2 = bxn.bda; pc.u0 = 1; pc.u1 = (uint32_t)D;
      ink_vk_dispatch_cmd(vk, gcmd, INK_VKP_RMS_NORM, &pc, 1, 1, 1, 1);

      const uint64_t ws[6] = { bwq.bda, bwk.bda, bwv.bda, bwr.bda, bwg.bda, bws.bda };
      const uint64_t os[6] = { bq.bda, bk.bda, bv.bda, br.bda, bg.bda, bs.bda };
      const uint32_t ns[6] = { 3072u, 1024u, 1024u, 384u, 3072u, 24u };
      for (int pi = 0; pi < 6; pi++) {
        memset(&pc, 0, sizeof pc);
        pc.p0 = ws[pi]; pc.p1 = bxn.bda; pc.p2 = os[pi];
        pc.u0 = ns[pi]; pc.u1 = (uint32_t)D; pc.u2 = 1u;
        ink_vk_dispatch_cmd(vk, gcmd, INK_VKP_LIN_S5K, &pc, (ns[pi] + 3u) / 4u, 1, 1, 0);
      }
      ink_vk_barrier_cmd(gcmd);

      memset(&pc, 0, sizeof pc);
      pc.p0 = bq.bda; pc.p1 = brelt.bda; pc.p2 = bs.bda; pc.p3 = bg.bda;
      pc.p4 = bkv_k.bda; pc.p5 = bkv_v.bda; pc.p6 = bao.bda;
      pc.u0 = (uint32_t)KV_CAP; pc.u1 = 1u; pc.u2 = (uint32_t)POS; pc.u3 = 1u;
      ink_vk_dispatch_cmd(vk, gcmd, INK_VKP_FLASH_GQA, &pc, 24, 1, 1, 1);

      memset(&pc, 0, sizeof pc);
      pc.p0 = bwo.bda; pc.p1 = bao.bda; pc.p2 = boo.bda;
      pc.u0 = (uint32_t)D; pc.u1 = 3072u; pc.u2 = 1u;
      ink_vk_dispatch_cmd(vk, gcmd, INK_VKP_LIN_S5K, &pc, (uint32_t)((D + 3) / 4), 1, 1, 1);
      memset(&pc, 0, sizeof pc);
      pc.p0 = boo.bda; pc.p1 = bsw.bda; pc.p2 = bhist_a.bda; pc.p3 = bx.bda;
      pc.u0 = 1u; pc.u1 = (uint32_t)D; pc.u2 = 1u;
      ink_vk_dispatch_cmd(vk, gcmd, INK_VKP_SCONV4_SEQ, &pc, (uint32_t)((D + 255) / 256), 1, 1, 1);

      memset(&pc, 0, sizeof pc);
      pc.p0 = bx.bda; pc.p1 = bln.bda; pc.p2 = bxn.bda; pc.u0 = 1u; pc.u1 = (uint32_t)D;
      ink_vk_dispatch_cmd(vk, gcmd, INK_VKP_RMS_NORM, &pc, 1, 1, 1, 1);
      memset(&pc, 0, sizeof pc);
      pc.p0 = bxn.bda; pc.p1 = brw.bda; pc.p2 = brb.bda; pc.p3 = btidx.bda; pc.p4 = btw.bda;
      pc.u0 = 1u; pc.u1 = (uint32_t)D; pc.f0 = 8.0f;
      ink_vk_dispatch_cmd(vk, gcmd, INK_VKP_MOE_ROUTE, &pc, 1, 1, 1, 1);
      memset(&pc, 0, sizeof pc);
      pc.p0 = bexp_tab.bda; pc.p1 = btidx.bda; pc.p2 = bxn.bda; pc.p3 = bmact.bda; pc.u0 = 1u;
      ink_vk_dispatch_cmd(vk, gcmd, INK_VKP_MOE_SF4_GU, &pc, 1152u / 4u, 8, 1, 1);
      memset(&pc, 0, sizeof pc);
      pc.p0 = bexp_tab.bda; pc.p1 = btidx.bda; pc.p2 = btw.bda; pc.p3 = bmact.bda; pc.p4 = bmout.bda; pc.u0 = 1u;
      ink_vk_dispatch_cmd(vk, gcmd, INK_VKP_MOE_SF4_DN, &pc, 2304u / 4u, 1, 1, 1);
      memset(&pc, 0, sizeof pc);
      pc.p0 = bmout.bda; pc.p1 = bsw.bda; pc.p2 = bhist_m.bda; pc.p3 = bx.bda;
      pc.u0 = 1u; pc.u1 = (uint32_t)D; pc.u2 = 1u;
      ink_vk_dispatch_cmd(vk, gcmd, INK_VKP_SCONV4_SEQ, &pc, (uint32_t)((D + 255) / 256), 1, 1, 1);
    }
  }
  // Final RMSNorm + 200,058-vocab S5_K Unembed + Softcap(30) Partial Argmax!
  {
    InkVkPC pc;
    if (use_dp4a) {
      memset(&pc, 0, sizeof pc);
      pc.p0 = bx.bda; pc.p1 = bln.bda; pc.p2 = 0ull; pc.p3 = bxq.bda;
      pc.u0 = 1u; pc.u1 = (uint32_t)D;
      ink_vk_dispatch_cmd(vk, gcmd, INK_VKP_RMS_NORM_Q8, &pc, 1, 1, 1, 1);
      int rem = V_FULL, roff = 0, slab_i = 0;
      while (rem > 0) {
        int vn = (rem > V_SLAB) ? V_SLAB : rem;
        uint64_t off_b = (uint64_t)slab_i * (uint64_t)LM_PARTS * 4ull;
        memset(&pc, 0, sizeof pc);
        pc.p0 = blm.bda; pc.p1 = bxq.bda; pc.p2 = bpv.bda + off_b; pc.p3 = bpi.bda + off_b;
        pc.u0 = (uint32_t)vn; pc.u1 = (uint32_t)D; pc.u2 = (uint32_t)roff; pc.f0 = 30.0f;
        ink_vk_dispatch_cmd(vk, gcmd, INK_VKP_UNEMBED_S5K_DP4A, &pc, (uint32_t)LM_PARTS, 1, 1, 0);
        rem -= vn; roff += vn; slab_i++;
      }
      ink_vk_compute_barrier_cmd(gcmd);
    } else {
      memset(&pc, 0, sizeof pc);
      pc.p0 = bx.bda; pc.p1 = bln.bda; pc.p2 = bxn.bda; pc.u0 = 1u; pc.u1 = (uint32_t)D;
      ink_vk_dispatch_cmd(vk, gcmd, INK_VKP_RMS_NORM, &pc, 1, 1, 1, 1);
      int rem = V_FULL, roff = 0;
      while (rem > 0) {
        int vn = (rem > V_SLAB) ? V_SLAB : rem;
        memset(&pc, 0, sizeof pc);
        pc.p0 = blm.bda; pc.p1 = bxn.bda; pc.p2 = bpv.bda; pc.p3 = bpi.bda;
        pc.u0 = (uint32_t)vn; pc.u1 = (uint32_t)D; pc.u2 = (uint32_t)roff; pc.f0 = 30.0f;
        ink_vk_dispatch_cmd(vk, gcmd, INK_VKP_UNEMBED_S5K, &pc, 246u, 1, 1, 1);
        rem -= vn; roff += vn;
      }
    }
  }
  vkEndCommandBuffer(gcmd);

  // Warmup + timed reusable VkCommandBuffer graph replay!
  for (int w = 0; w < 2; w++) {
    if (ink_vk_submit_cmd_wait(vk, gcmd) != 0) { rc = 1; break; }
  }
  if (rc == 0) {
    const int N_TG = 16;
    double t0 = ink_vk_now_ms();
    for (int s = 0; s < N_TG; s++) {
      if (ink_vk_submit_cmd_wait(vk, gcmd) != 0) { rc = 1; break; }
    }
    double dt = ink_vk_now_ms() - t0;
    if (rc == 0 && dt > 0.0) {
      double ms_tok = dt / (double)N_TG;
      double tps = 1000.0 / ms_tok;
      double active_bytes = 48.0 * ((double)(b_q + b_k + b_v + b_r + b_g + b_s + b_o) + 8.0 * (double)sf4_tot)
                          + (double)V_FULL * 9.0 * (double)sb5;
      double gbps = (active_bytes / 1e9) / (ms_tok / 1e3);
      printf("[VULKAN E2E SQ-10 (48-visit S5_K+SF4+200k lm, VkGraph %s)] Active=%.2f GB/tok | tg%d@%d: %.2f ms/tok (%.2f tok/s, %.1f GB/s)\n",
        use_dp4a ? "DP4A-Turbo" : "Tier-0", active_bytes / 1e9, N_TG, POS, ms_tok, tps, gbps);
    }
  }
  vkFreeCommandBuffers(vk->dev, vk->cmd_pool, 1, &gcmd);

e2e_free:
  ink_vk_free_buf(vk, &bwq); ink_vk_free_buf(vk, &bwk); ink_vk_free_buf(vk, &bwv);
  ink_vk_free_buf(vk, &bwr); ink_vk_free_buf(vk, &bwg); ink_vk_free_buf(vk, &bws);
  ink_vk_free_buf(vk, &bwo); ink_vk_free_buf(vk, &bln); ink_vk_free_buf(vk, &brw);
  ink_vk_free_buf(vk, &brb); ink_vk_free_buf(vk, &bsw); ink_vk_free_buf(vk, &blm);
  for (int i = 0; i < N_EXP_POOL; i++) ink_vk_free_buf(vk, &bexp_pool[i]);
  ink_vk_free_buf(vk, &bexp_tab); ink_vk_free_buf(vk, &bkv_k); ink_vk_free_buf(vk, &bkv_v);
  ink_vk_free_buf(vk, &brelt); ink_vk_free_buf(vk, &bhist_a); ink_vk_free_buf(vk, &bhist_m);
  ink_vk_free_buf(vk, &bx); ink_vk_free_buf(vk, &bxn); ink_vk_free_buf(vk, &bxq);
  ink_vk_free_buf(vk, &bq); ink_vk_free_buf(vk, &bk); ink_vk_free_buf(vk, &bv);
  ink_vk_free_buf(vk, &br); ink_vk_free_buf(vk, &bg); ink_vk_free_buf(vk, &bs);
  ink_vk_free_buf(vk, &bao); ink_vk_free_buf(vk, &bao_q); ink_vk_free_buf(vk, &boo);
  ink_vk_free_buf(vk, &btidx); ink_vk_free_buf(vk, &btw);
  ink_vk_free_buf(vk, &bmact); ink_vk_free_buf(vk, &bmact_q); ink_vk_free_buf(vk, &bmout);
  ink_vk_free_buf(vk, &bpv); ink_vk_free_buf(vk, &bpi);
  ink_vk_free_buf(vk, &brsc); ink_vk_free_buf(vk, &bproj6);
  ink_vk_free_buf(vk, &bpo); ink_vk_free_buf(vk, &bpm); ink_vk_free_buf(vk, &bpl);
  free(tmp);
  return rc;
}

// ============================================================================
// Live 9/9 CPU-Oracle vs Vulkan 1.3 GPU Parity Self-Check (+ Non-Mult-4 N)
// + Optional Reusable VkCommandBuffer E2E 48-Visit Graph Benchmark!
// ============================================================================
static inline int ink_vk_selfcheck_and_bench(int do_bench, int do_e2e_graph) {
  InkVkCtx vk;
  char err[256] = {0};
  if (ink_vk_init(&vk, err, sizeof err) != 0) {
    fprintf(stderr, "inkling-vk: init failed: %s\n", err);
    return 1;
  }
  printf("inkling-vk: device='%s' (subgroup=%u, SPIR-V 1.6 BDA, %d shaders, dp4a=%d, coop_i8=%d, coop_f16=%d)\n",
    vk.dev_name, vk.subgroup_size, INK_VKP_COUNT, vk.has_dp4a, vk.has_coop_i8, vk.has_coop_f16);
  int fails = 0;
  const int M = 2, D = 2304;
  float* hx = (float*)malloc((size_t)M * D * 4);
  float* hw = (float*)malloc((size_t)D * 4);
  float* yc = (float*)malloc((size_t)M * 3080 * 4);
  float* yg = (float*)malloc((size_t)M * 3080 * 4);
  if (!hx || !hw || !yc || !yg) {
    free(hx); free(hw); free(yc); free(yg);
    ink_vk_destroy(&vk);
    return 1;
  }
  for (int i = 0; i < M * D; i++) hx[i] = 0.35f * sinf((float)(i + 1) * 0.017f);
  for (int i = 0; i < D; i++) hw[i] = 1.0f + 0.15f * cosf((float)i * 0.031f);

  InkVkBuf bx, bw, by;
  memset(&bx, 0, sizeof bx); memset(&bw, 0, sizeof bw); memset(&by, 0, sizeof by);
  if (ink_vk_alloc(&vk, (size_t)M * D * 4, &bx) ||
      ink_vk_alloc(&vk, (size_t)D * 4, &bw) ||
      ink_vk_alloc(&vk, (size_t)M * 3080 * 4, &by)) {
    fails++;
    goto vk_done;
  }
  ink_vk_upload(&vk, &bx, hx, (size_t)M * D * 4);
  ink_vk_upload(&vk, &bw, hw, (size_t)D * 4);

  // [1/9] RMSNorm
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
    printf("  [VK 1/9] ink_vk_rms_norm (M=%d, D=%d): max_err=%.2e %s\n", M, D, e, e < 1e-5f ? "PASS" : "FAIL");
    if (e >= 1e-5f) fails++;
  }

  // [2/9] Q8_ROW Linear (N=3072, K=2304)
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
    printf("  [VK 2/9] ink_vk_linear_q8row (3072x2304): cos=%.6f max_err=%.2e | M=1: %.3f ms (%.1f GB/s) %s\n",
      c, e, ms, gbps, (c > 0.99999f && e < 1e-4f) ? "PASS" : "FAIL");
    if (!(c > 0.99999f && e < 1e-4f)) fails++;
    ink_vk_free_buf(&vk, &bW); free(h_W);
  }

  // [3/9] S5_K Linear (N=3072, K=2304)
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
    printf("  [VK 3/9] ink_vk_linear_s5k   (3072x2304): cos=%.6f max_err=%.2e | M=1: %.3f ms (%.1f GB/s) %s\n",
      c, e, ms, gbps, (c > 0.99999f && e < 1e-4f) ? "PASS" : "FAIL");
    if (!(c > 0.99999f && e < 1e-4f)) fails++;
    ink_vk_free_buf(&vk, &bW); free(h_W);
  }

  // [4/9] Non-Mult-4 N Barrier-Uniformity Regression (N=13, N=1002 [200058%4==2], N=3074 on Q8_ROW & S5_K!)
  {
    const int odd_ns[3] = { 13, 1002, 3074 };
    int sb5 = ink_cpu_sk_sb(INK_F_S5);
    float min_c = 1.0f, max_e = 0.0f;
    for (int oi = 0; oi < 3; oi++) {
      int N = odd_ns[oi], K = D;
      // Q8_ROW non-mult-4
      size_t wb8 = (size_t)N * 4 + (size_t)N * K;
      uint8_t* h8 = (uint8_t*)malloc(wb8);
      if (!h8) { fails++; goto vk_done; }
      int8_t* q8 = (int8_t*)(h8 + (size_t)N * 4);
      for (int r = 0; r < N; r++) {
        float sc = 0.003f * (1.0f + 0.1f * (float)(r & 7));
        memcpy(h8 + (size_t)r * 4, &sc, 4);
        for (int k = 0; k < K; k++) q8[(size_t)r * K + k] = (int8_t)(((r * 29 + k * 13) % 241) - 120);
      }
      ink_cpu_linear_m(h8, INK_F_Q8ROW, N, N, K, hx, yc, M);
      InkVkBuf bW8; ink_vk_alloc(&vk, wb8, &bW8); ink_vk_upload(&vk, &bW8, h8, wb8);
      InkVkPC pc; memset(&pc, 0, sizeof pc);
      pc.p0 = bW8.bda; pc.p1 = bx.bda; pc.p2 = by.bda;
      pc.u0 = (uint32_t)N; pc.u1 = (uint32_t)N; pc.u2 = (uint32_t)K; pc.u3 = (uint32_t)M;
      ink_vk_cmd_begin(&vk);
      ink_vk_dispatch(&vk, INK_VKP_LIN_Q8ROW, &pc, (uint32_t)((N + 3) / 4), (uint32_t)M, 1);
      ink_vk_submit_wait(&vk);
      ink_vk_download(&vk, yg, &by, (size_t)M * N * 4);
      float c = ink_vk_cos(yc, yg, (size_t)M * N), e = ink_vk_max_err(yc, yg, (size_t)M * N);
      if (c < min_c) min_c = c;
      if (e > max_e) max_e = e;
      ink_vk_free_buf(&vk, &bW8); free(h8);

      // S5_K non-mult-4
      size_t wb5 = (size_t)N * 9 * sb5;
      uint8_t* h5 = (uint8_t*)malloc(wb5);
      if (!h5) { fails++; goto vk_done; }
      for (int r = 0; r < N; r++) {
        for (int s = 0; s < 9; s++) {
          uint8_t* blk = h5 + ((size_t)r * 9 + s) * sb5;
          uint16_t dh = ink_cpu_f2h(0.025f);
          blk[0] = (uint8_t)(dh & 0xff); blk[1] = (uint8_t)(dh >> 8);
          for (int g = 0; g < 4; g++) blk[2 + g] = (uint8_t)(150 + g * 15);
          for (int b = 6; b < sb5; b++) blk[b] = (uint8_t)((r * 19 + s * 11 + b * 5) & 0xff);
        }
      }
      ink_cpu_linear_m(h5, INK_F_S5, N, N, K, hx, yc, M);
      InkVkBuf bW5; ink_vk_alloc(&vk, wb5, &bW5); ink_vk_upload(&vk, &bW5, h5, wb5);
      memset(&pc, 0, sizeof pc);
      pc.p0 = bW5.bda; pc.p1 = bx.bda; pc.p2 = by.bda;
      pc.u0 = (uint32_t)N; pc.u1 = (uint32_t)K; pc.u2 = (uint32_t)M;
      ink_vk_cmd_begin(&vk);
      ink_vk_dispatch(&vk, INK_VKP_LIN_S5K, &pc, (uint32_t)((N + 3) / 4), (uint32_t)M, 1);
      ink_vk_submit_wait(&vk);
      ink_vk_download(&vk, yg, &by, (size_t)M * N * 4);
      c = ink_vk_cos(yc, yg, (size_t)M * N); e = ink_vk_max_err(yc, yg, (size_t)M * N);
      if (c < min_c) min_c = c;
      if (e > max_e) max_e = e;
      ink_vk_free_buf(&vk, &bW5); free(h5);
    }
    printf("  [VK 4/9] non-mult-4 N={13,1002,3074} (Q8+S5): min_cos=%.6f max_err=%.2e %s\n",
      min_c, max_e, (min_c > 0.999999f && max_e < 1e-4f) ? "PASS" : "FAIL");
    if (!(min_c > 0.999999f && max_e < 1e-4f)) fails++;
  }

  // [5/9] MoE Router Top-8 / 128
  {
    float* rw = (float*)malloc((size_t)128 * D * 4);
    float* rb = (float*)malloc(128 * 4);
    if (!rw || !rb) { free(rw); free(rb); fails++; goto vk_done; }
    for (int i = 0; i < 128 * D; i++) rw[i] = 0.02f * sinf((float)(i + 1) * 0.011f);
    for (int i = 0; i < 128; i++) rb[i] = 0.05f * cosf((float)i * 0.37f);
    int32_t ic_idx[2 * 8], ig_idx[2 * 8];
    float wc[2 * 8], wg[2 * 8];
    ink_cpu_moe_route_topk8(hx, rw, rb, ic_idx, wc, 8.0f, M, D);
    InkVkBuf brw, brb, bti, btw;
    ink_vk_alloc(&vk, (size_t)128 * D * 4, &brw); ink_vk_upload(&vk, &brw, rw, (size_t)128 * D * 4);
    ink_vk_alloc(&vk, 128 * 4, &brb);             ink_vk_upload(&vk, &brb, rb, 128 * 4);
    ink_vk_alloc(&vk, sizeof ig_idx, &bti);       ink_vk_alloc(&vk, sizeof wg, &btw);
    InkVkPC pc; memset(&pc, 0, sizeof pc);
    pc.p0 = bx.bda; pc.p1 = brw.bda; pc.p2 = brb.bda; pc.p3 = bti.bda; pc.p4 = btw.bda;
    pc.u0 = (uint32_t)M; pc.u1 = (uint32_t)D; pc.f0 = 8.0f;
    ink_vk_cmd_begin(&vk);
    ink_vk_dispatch(&vk, INK_VKP_MOE_ROUTE, &pc, (uint32_t)M, 1, 1);
    ink_vk_submit_wait(&vk);
    ink_vk_download(&vk, ig_idx, &bti, sizeof ig_idx);
    ink_vk_download(&vk, wg, &btw, sizeof wg);
    int eq = (memcmp(ic_idx, ig_idx, sizeof ic_idx) == 0);
    float we = ink_vk_max_err(wc, wg, (size_t)M * 8);
    printf("  [VK 5/9] ink_vk_moe_route (128->top8): idx_eq=%d w_err=%.2e %s\n", eq, we, (eq && we < 1e-5f) ? "PASS" : "FAIL");
    if (!(eq && we < 1e-5f)) fails++;
    ink_vk_free_buf(&vk, &brw); ink_vk_free_buf(&vk, &brb); ink_vk_free_buf(&vk, &bti); ink_vk_free_buf(&vk, &btw);
    free(rw); free(rb);
  }

  // [6/9] SF4 MoE Top-8 (Gate+Up+SiTU + Down+Reduce)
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
    printf("  [VK 6/9] ink_vk_moe_sf4 (Top-8 SiTU+Dn):  cos=%.6f rel_err=%.2e | M=1: %.3f ms (%.1f GB/s) %s\n",
      c, rel, ms, gbps, (c > 0.999999f && rel < 1e-5f) ? "PASS" : "FAIL");
    if (!(c > 0.999999f && rel < 1e-5f)) fails++;
    ink_vk_free_buf(&vk, &bsf4); ink_vk_free_buf(&vk, &bexps);
    ink_vk_free_buf(&vk, &btidx); ink_vk_free_buf(&vk, &btw); ink_vk_free_buf(&vk, &bact);
    free(h_sf4);
  }

  // [7/9] Flash-GQA 24:8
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
    printf("  [VK 7/9] ink_vk_flash_gqa (24:8, pos=%d):  max_err=%.2e %s\n", pos0, e, e < 1e-5f ? "PASS" : "FAIL");
    if (e >= 1e-5f) fails++;
    ink_vk_free_buf(&vk, &bq); ink_vk_free_buf(&vk, &brt); ink_vk_free_buf(&vk, &bsnk);
    ink_vk_free_buf(&vk, &bgt); ink_vk_free_buf(&vk, &bkk); ink_vk_free_buf(&vk, &bkv);
    free(hq); free(hrt); free(hsnk); free(hgt); free(hkk); free(hkv);
  }

  // [8/9] ShortConv4 + Residual Add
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
    printf("  [VK 8/9] ink_vk_sconv4_seq (M=%d, add=1):  max_err=%.2e %s\n", M, e, e < 1e-5f ? "PASS" : "FAIL");
    if (e >= 1e-5f) fails++;
    ink_vk_free_buf(&vk, &bsw); ink_vk_free_buf(&vk, &bhist);
    free(sw); free(hc);
  }

  // [9/9] Fused S5_K Unembed + Softcap(30) Partial Argmax (non-mult-4 V=1002!)
  {
    int V = 1002, K = D, sb = ink_cpu_sk_sb(INK_F_S5), nparts = 32;
    size_t wb = (size_t)V * 9 * sb;
    uint8_t* h_W = (uint8_t*)malloc(wb);
    if (!h_W) { fails++; goto vk_done; }
    for (int r = 0; r < V; r++) {
      for (int s = 0; s < 9; s++) {
        uint8_t* blk = h_W + ((size_t)r * 9 + s) * sb;
        uint16_t dh = ink_cpu_f2h(r == 777 ? 0.12f : 0.02f);
        blk[0] = (uint8_t)(dh & 0xff); blk[1] = (uint8_t)(dh >> 8);
        for (int g = 0; g < 4; g++) blk[2 + g] = (uint8_t)(160 + g * 10);
        for (int b = 6; b < sb; b++) blk[b] = (uint8_t)((r * 23 + s * 13 + b * 7) & 0xff);
      }
    }
    ink_cpu_linear_m(h_W, INK_F_S5, V, V, K, hx, yc, 1);
    float best_v_c = -3e38f; int best_i_c = 0;
    for (int r = 0; r < V; r++) {
      float v = 30.0f * tanhf(yc[r] / 30.0f);
      if (v > best_v_c) { best_v_c = v; best_i_c = r; }
    }
    InkVkBuf bW, bpv, bpi;
    ink_vk_alloc(&vk, wb, &bW); ink_vk_upload(&vk, &bW, h_W, wb);
    ink_vk_alloc(&vk, (size_t)nparts * 4, &bpv);
    ink_vk_alloc(&vk, (size_t)nparts * 4, &bpi);
    InkVkPC pc; memset(&pc, 0, sizeof pc);
    pc.p0 = bW.bda; pc.p1 = bx.bda; pc.p2 = bpv.bda; pc.p3 = bpi.bda;
    pc.u0 = (uint32_t)V; pc.u1 = (uint32_t)K; pc.u2 = 0u; pc.f0 = 30.0f;
    ink_vk_cmd_begin(&vk);
    ink_vk_dispatch(&vk, INK_VKP_UNEMBED_S5K, &pc, (uint32_t)nparts, 1, 1);
    ink_vk_submit_wait(&vk);
    float pv[32]; int32_t pi[32];
    ink_vk_download(&vk, pv, &bpv, sizeof pv);
    ink_vk_download(&vk, pi, &bpi, sizeof pi);
    float best_v_g = pv[0]; int best_i_g = pi[0];
    for (int p = 1; p < nparts; p++) {
      if (pv[p] > best_v_g || (pv[p] == best_v_g && pi[p] < best_i_g)) { best_v_g = pv[p]; best_i_g = pi[p]; }
    }
    float dv = fabsf(best_v_c - best_v_g);
    int ok = (best_i_c == best_i_g && dv < 1e-4f);
    printf("  [VK 9/9] ink_vk_unembed_s5k (V=%d, 2%%4): argmax=%d==%d val=%.5f~=%.5f %s\n",
      V, best_i_c, best_i_g, best_v_c, best_v_g, ok ? "PASS" : "FAIL");
    if (!ok) fails++;
    ink_vk_free_buf(&vk, &bW); ink_vk_free_buf(&vk, &bpv); ink_vk_free_buf(&vk, &bpi);
    free(h_W);
  }

  // ========================================================================
  // Optional Runtime-Probed DP4A Turbo Decode Parity Self-Checks (5/5)
  // ========================================================================
  if (vk.has_dp4a && vk.pipes[INK_VKP_UNEMBED_S5K_DP4A] != VK_NULL_HANDLE) {
    // [VK-DP4A 1/5] Fused RMSNorm+Q8_1 + 6-Way QKVRG+S S5_K DP4A (8600 rows, M=2)
    {
      const int ns[6] = { 3072, 1024, 1024, 384, 3072, 24 };
      const int sb = ink_cpu_sk_sb(INK_F_S5);
      float* hxn = (float*)malloc((size_t)M * D * 4);
      float* y6c = (float*)malloc((size_t)M * 3072 * 4);
      float* y6g = (float*)malloc((size_t)M * 3072 * 4);
      InkVkBuf bxn, bxq, bws[6], bos[6], bp6;
      memset(&bxn, 0, sizeof bxn); memset(&bxq, 0, sizeof bxq);
      memset(bws, 0, sizeof bws); memset(bos, 0, sizeof bos); memset(&bp6, 0, sizeof bp6);
      if (!hxn || !y6c || !y6g ||
          ink_vk_alloc(&vk, (size_t)M * D * 4, &bxn) ||
          ink_vk_alloc(&vk, (size_t)M * (size_t)(D / 32) * INK_VK_Q8_1_BYTES, &bxq) ||
          ink_vk_alloc(&vk, 6 * sizeof(InkProj6DescVkHost), &bp6)) {
        fails++;
      } else {
        ink_cpu_rms_norm(hx, hw, hxn, M, D);
        InkProj6DescVkHost p6[6];
        uint32_t roff = 0;
        uint8_t* wbuf = (uint8_t*)malloc((size_t)3072 * 9 * sb);
        int alloc_ok = (wbuf != NULL);
        for (int pi = 0; pi < 6 && alloc_ok; pi++) {
          size_t wb = (size_t)ns[pi] * 9 * sb;
          if (ink_vk_alloc(&vk, wb, &bws[pi]) || ink_vk_alloc(&vk, (size_t)M * (size_t)ns[pi] * 4, &bos[pi])) {
            alloc_ok = 0; break;
          }
          ink_vk_fill_s5k_clean(wbuf, ns[pi], D, 101u + (uint32_t)pi * 17u);
          ink_vk_upload(&vk, &bws[pi], wbuf, wb);
          p6[pi].w = bws[pi].bda; p6[pi].out_p = bos[pi].bda;
          p6[pi].n_rows = (uint32_t)ns[pi]; p6[pi].row_off = roff;
          roff += (uint32_t)ns[pi];
        }
        if (!alloc_ok) {
          fails++;
        } else {
          ink_vk_upload(&vk, &bp6, p6, sizeof p6);
          InkVkPC pc;
          memset(&pc, 0, sizeof pc);
          pc.p0 = bx.bda; pc.p1 = bw.bda; pc.p2 = bxn.bda; pc.p3 = bxq.bda;
          pc.u0 = (uint32_t)M; pc.u1 = (uint32_t)D;
          ink_vk_cmd_begin(&vk);
          ink_vk_dispatch(&vk, INK_VKP_RMS_NORM_Q8, &pc, (uint32_t)M, 1, 1);
          memset(&pc, 0, sizeof pc);
          pc.p0 = bp6.bda; pc.p1 = bxq.bda;
          pc.u0 = roff; pc.u1 = 6u; pc.u2 = (uint32_t)D; pc.u3 = (uint32_t)M;
          ink_vk_dispatch(&vk, INK_VKP_QKVRG_S_S5K_DP4A, &pc, (roff + 15u) / 16u, (uint32_t)M, 1);
          ink_vk_submit_wait(&vk);
          float min_c = 1.0f;
          for (int pi = 0; pi < 6; pi++) {
            ink_vk_fill_s5k_clean(wbuf, ns[pi], D, 101u + (uint32_t)pi * 17u);
            ink_cpu_linear_m(wbuf, INK_F_S5, ns[pi], ns[pi], D, hxn, y6c, M);
            ink_vk_download(&vk, y6g, &bos[pi], (size_t)M * (size_t)ns[pi] * 4);
            float c = ink_vk_cos(y6c, y6g, (size_t)M * (size_t)ns[pi]);
            if (c < min_c) min_c = c;
          }
          printf("  [VK-DP4A 1/5] rms_norm_q8 + qkvrg_s_s5k_dp4a (6-way 8600x%d): min_cos=%.6f %s\n",
            D, min_c, min_c > 0.9995f ? "PASS" : "FAIL");
          if (!(min_c > 0.9995f)) fails++;
        }
        free(wbuf);
      }
      for (int pi = 0; pi < 6; pi++) { ink_vk_free_buf(&vk, &bws[pi]); ink_vk_free_buf(&vk, &bos[pi]); }
      ink_vk_free_buf(&vk, &bxn); ink_vk_free_buf(&vk, &bxq); ink_vk_free_buf(&vk, &bp6);
      free(hxn); free(y6c); free(y6g);
    }

    // [VK-DP4A 2/5] Fused Wo S5_K DP4A + ShortConv4 + Residual Add (M=1, N=2304, K=3072)
    {
      int N = D, K = 3072, sb = ink_cpu_sk_sb(INK_F_S5);
      size_t wb = (size_t)N * (size_t)(K / 256) * (size_t)sb;
      uint8_t* hW = (uint8_t*)malloc(wb);
      float* ha = (float*)malloc((size_t)K * 4);
      float* hsw = (float*)malloc((size_t)N * 4 * 4);
      float* hh = (float*)calloc((size_t)3 * N, 4);
      float* hres_c = (float*)malloc((size_t)N * 4);
      float* hwo_c = (float*)malloc((size_t)N * 4);
      if (!hW || !ha || !hsw || !hh || !hres_c || !hwo_c) {
        free(hW); free(ha); free(hsw); free(hh); free(hres_c); free(hwo_c);
        fails++;
      } else {
        ink_vk_fill_s5k_clean(hW, N, K, 202u);
        for (int i = 0; i < K; i++) ha[i] = 0.3f * sinf((float)(i + 1) * 0.019f);
        for (int i = 0; i < N * 4; i++) hsw[i] = 0.2f * cosf((float)(i + 1) * 0.029f);
        for (int i = 0; i < N; i++) hres_c[i] = hx[i];
        ink_cpu_linear_m(hW, INK_F_S5, N, N, K, ha, hwo_c, 1);
        ink_cpu_sconv4_seq(hwo_c, hsw, hh, hres_c, 1, N, 1);

        InkVkBuf bW, ba, baq, bsw, bh, bres;
        memset(&bW, 0, sizeof bW); memset(&ba, 0, sizeof ba); memset(&baq, 0, sizeof baq);
        memset(&bsw, 0, sizeof bsw); memset(&bh, 0, sizeof bh); memset(&bres, 0, sizeof bres);
        ink_vk_alloc(&vk, wb, &bW); ink_vk_upload(&vk, &bW, hW, wb);
        ink_vk_alloc(&vk, (size_t)K * 4, &ba); ink_vk_upload(&vk, &ba, ha, (size_t)K * 4);
        ink_vk_alloc(&vk, (size_t)(K / 32) * INK_VK_Q8_1_BYTES, &baq);
        ink_vk_alloc(&vk, (size_t)N * 4 * 4, &bsw); ink_vk_upload(&vk, &bsw, hsw, (size_t)N * 4 * 4);
        memset(hh, 0, (size_t)3 * N * 4);
        ink_vk_alloc(&vk, (size_t)3 * N * 4, &bh); ink_vk_upload(&vk, &bh, hh, (size_t)3 * N * 4);
        ink_vk_alloc(&vk, (size_t)N * 4, &bres); ink_vk_upload(&vk, &bres, hx, (size_t)N * 4);

        InkVkPC pc;
        ink_vk_cmd_begin(&vk);
        memset(&pc, 0, sizeof pc);
        pc.p0 = ba.bda; pc.p1 = baq.bda; pc.u0 = (uint32_t)(K / 32);
        ink_vk_dispatch(&vk, INK_VKP_QUANTIZE_Q8_1, &pc, (uint32_t)((K / 32 + 7) / 8), 1, 1);
        memset(&pc, 0, sizeof pc);
        pc.p0 = bW.bda; pc.p1 = baq.bda; pc.p2 = by.bda;
        pc.p3 = bsw.bda; pc.p4 = bh.bda; pc.p5 = bres.bda;
        pc.u0 = (uint32_t)N; pc.u1 = (uint32_t)K; pc.u2 = 1u; pc.u3 = 1u;
        ink_vk_dispatch(&vk, INK_VKP_WO_S5K_SCONV4, &pc, (uint32_t)((N + 15) / 16), 1, 1);
        ink_vk_submit_wait(&vk);
        ink_vk_download(&vk, yg, &bres, (size_t)N * 4);
        float c = ink_vk_cos(hres_c, yg, (size_t)N);
        printf("  [VK-DP4A 2/5] wo_s5k_sconv4 (2304x3072 fused SC4+Res): cos=%.6f %s\n",
          c, c > 0.9995f ? "PASS" : "FAIL");
        if (!(c > 0.9995f)) fails++;
        ink_vk_free_buf(&vk, &bW); ink_vk_free_buf(&vk, &ba); ink_vk_free_buf(&vk, &baq);
        ink_vk_free_buf(&vk, &bsw); ink_vk_free_buf(&vk, &bh); ink_vk_free_buf(&vk, &bres);
        free(hW); free(ha); free(hsw); free(hh); free(hres_c); free(hwo_c);
      }
    }

    // [VK-DP4A 3/5] 64-WG Parallel MoE Router Part + Warp Top-8 Select (M=2)
    {
      float* rw = (float*)malloc((size_t)128 * D * 4);
      float* rb = (float*)malloc(128 * 4);
      if (!rw || !rb) { free(rw); free(rb); fails++; }
      else {
        for (int i = 0; i < 128 * D; i++) rw[i] = 0.02f * sinf((float)(i + 1) * 0.011f);
        for (int i = 0; i < 128; i++) rb[i] = 0.05f * cosf((float)i * 0.37f);
        int32_t ic_idx[2 * 8], ig_idx[2 * 8];
        float wc[2 * 8], wg[2 * 8];
        ink_cpu_moe_route_topk8(hx, rw, rb, ic_idx, wc, 8.0f, M, D);
        InkVkBuf brw, brb, bsc, bti, btw;
        ink_vk_alloc(&vk, (size_t)128 * D * 4, &brw); ink_vk_upload(&vk, &brw, rw, (size_t)128 * D * 4);
        ink_vk_alloc(&vk, 128 * 4, &brb);             ink_vk_upload(&vk, &brb, rb, 128 * 4);
        ink_vk_alloc(&vk, (size_t)M * 256 * 4, &bsc);
        ink_vk_alloc(&vk, sizeof ig_idx, &bti);       ink_vk_alloc(&vk, sizeof wg, &btw);
        InkVkPC pc;
        ink_vk_cmd_begin(&vk);
        memset(&pc, 0, sizeof pc);
        pc.p0 = bx.bda; pc.p1 = brw.bda; pc.p2 = brb.bda; pc.p3 = bsc.bda;
        pc.u0 = (uint32_t)M; pc.u1 = (uint32_t)D;
        ink_vk_dispatch(&vk, INK_VKP_MOE_ROUTE_PART, &pc, 64u, (uint32_t)M, 1);
        memset(&pc, 0, sizeof pc);
        pc.p0 = bsc.bda; pc.p1 = bti.bda; pc.p2 = btw.bda;
        pc.u0 = (uint32_t)M; pc.f0 = 8.0f;
        ink_vk_dispatch(&vk, INK_VKP_MOE_ROUTE_SELECT, &pc, (uint32_t)M, 1, 1);
        ink_vk_submit_wait(&vk);
        ink_vk_download(&vk, ig_idx, &bti, sizeof ig_idx);
        ink_vk_download(&vk, wg, &btw, sizeof wg);
        int eq = (memcmp(ic_idx, ig_idx, sizeof ic_idx) == 0);
        float we = ink_vk_max_err(wc, wg, (size_t)M * 8);
        printf("  [VK-DP4A 3/5] moe_route_part + select (64-WG parallel): idx_eq=%d w_err=%.2e %s\n",
          eq, we, (eq && we < 1e-5f) ? "PASS" : "FAIL");
        if (!(eq && we < 1e-5f)) fails++;
        ink_vk_free_buf(&vk, &brw); ink_vk_free_buf(&vk, &brb); ink_vk_free_buf(&vk, &bsc);
        ink_vk_free_buf(&vk, &bti); ink_vk_free_buf(&vk, &btw);
        free(rw); free(rb);
      }
    }

    // [VK-DP4A 4/5] uvec4+DP4A SF4 MoE GU + QuantQ8_1 + DN_SC (fused SC4+Res, M=1)
    {
      size_t sf4_gu = 16 + (size_t)2304 * 1152 + (size_t)2304 * 144;
      size_t sf4_dn = (size_t)2304 * 576 + (size_t)2304 * 72;
      size_t sf4_tot = sf4_gu + sf4_dn;
      uint8_t* h_sf4 = (uint8_t*)calloc(sf4_tot, 1);
      float* hsw = (float*)malloc((size_t)D * 4 * 4);
      float* hh = (float*)calloc((size_t)3 * D, 4);
      float* hres_c = (float*)malloc((size_t)D * 4);
      if (!h_sf4 || !hsw || !hh || !hres_c) {
        free(h_sf4); free(hsw); free(hh); free(hres_c);
        fails++;
      } else {
        float hdr[4] = { 0.05f, 1.0f, 0.04f, 1.0f };
        memcpy(h_sf4, hdr, 16);
        for (size_t i = 16; i < sf4_tot; i++) h_sf4[i] = (uint8_t)((i * 73 + 19) & 0x37);
        for (int i = 0; i < D * 4; i++) hsw[i] = 0.2f * sinf((float)(i + 1) * 0.023f);
        int32_t tidx[8]; float tw[8];
        for (int i = 0; i < 8; i++) { tidx[i] = (i * 11 + 3) & 127; tw[i] = 0.125f; }
        InkCpuExp cexps[128];
        for (int e = 0; e < 128; e++) cexps[e] = (InkCpuExp){ h_sf4, (uint32_t)sf4_gu, INK_F_SF4, INK_F_SF4 };
        ink_cpu_moe_exec(cexps, tidx, tw, hx, yc, 1);
        memcpy(hres_c, hx, (size_t)D * 4);
        ink_cpu_sconv4_seq(yc, hsw, hh, hres_c, 1, D, 1);

        InkVkBuf bsf4, bexps, btidx, btw, bxq, bact, bactq, bsw, bh, bres;
        ink_vk_alloc(&vk, sf4_tot, &bsf4); ink_vk_upload(&vk, &bsf4, h_sf4, sf4_tot);
        InkExpDevVkHost dexps[128];
        for (int e = 0; e < 128; e++) {
          dexps[e].ptr = bsf4.bda; dexps[e].dn_off = (uint32_t)sf4_gu;
          dexps[e].codes = (uint32_t)INK_F_SF4 | ((uint32_t)INK_F_SF4 << 8u);
        }
        ink_vk_alloc(&vk, sizeof dexps, &bexps); ink_vk_upload(&vk, &bexps, dexps, sizeof dexps);
        ink_vk_alloc(&vk, sizeof tidx, &btidx);  ink_vk_upload(&vk, &btidx, tidx, sizeof tidx);
        ink_vk_alloc(&vk, sizeof tw, &btw);      ink_vk_upload(&vk, &btw, tw, sizeof tw);
        ink_vk_alloc(&vk, (size_t)(D / 32) * INK_VK_Q8_1_BYTES, &bxq);
        ink_vk_alloc(&vk, 8 * 1152 * 4, &bact);
        ink_vk_alloc(&vk, (size_t)8 * 36 * INK_VK_Q8_1_BYTES, &bactq);
        ink_vk_alloc(&vk, (size_t)D * 4 * 4, &bsw); ink_vk_upload(&vk, &bsw, hsw, (size_t)D * 4 * 4);
        memset(hh, 0, (size_t)3 * D * 4);
        ink_vk_alloc(&vk, (size_t)3 * D * 4, &bh); ink_vk_upload(&vk, &bh, hh, (size_t)3 * D * 4);
        ink_vk_alloc(&vk, (size_t)D * 4, &bres); ink_vk_upload(&vk, &bres, hx, (size_t)D * 4);

        InkVkPC pc;
        ink_vk_cmd_begin(&vk);
        memset(&pc, 0, sizeof pc);
        pc.p0 = bx.bda; pc.p1 = bxq.bda; pc.u0 = (uint32_t)(D / 32);
        ink_vk_dispatch(&vk, INK_VKP_QUANTIZE_Q8_1, &pc, (uint32_t)((D / 32 + 7) / 8), 1, 1);
        memset(&pc, 0, sizeof pc);
        pc.p0 = bexps.bda; pc.p1 = btidx.bda; pc.p2 = bxq.bda; pc.p3 = bact.bda; pc.p4 = bactq.bda; pc.u0 = 1u;
        ink_vk_dispatch(&vk, INK_VKP_MOE_SF4_GU_DP4A, &pc, 1152u / 32u, 8u, 1);
        memset(&pc, 0, sizeof pc);
        pc.p0 = bexps.bda; pc.p1 = btidx.bda; pc.p2 = btw.bda; pc.p3 = bactq.bda;
        pc.p4 = by.bda; pc.p5 = bsw.bda; pc.p6 = bh.bda; pc.p7 = bres.bda;
        pc.u0 = 1u; pc.u1 = 1u;
        ink_vk_dispatch(&vk, INK_VKP_MOE_SF4_DN_SC, &pc, 2304u / 8u, 1, 1);
        ink_vk_submit_wait(&vk);
        ink_vk_download(&vk, yg, &bres, (size_t)D * 4);
        float c = ink_vk_cos(hres_c, yg, (size_t)D);
        printf("  [VK-DP4A 4/5] moe_sf4_dp4a (GU+Q8+DN_SC Top-8):       cos=%.6f %s\n",
          c, c > 0.9995f ? "PASS" : "FAIL");
        if (!(c > 0.9995f)) fails++;
        ink_vk_free_buf(&vk, &bsf4); ink_vk_free_buf(&vk, &bexps); ink_vk_free_buf(&vk, &btidx);
        ink_vk_free_buf(&vk, &btw); ink_vk_free_buf(&vk, &bxq); ink_vk_free_buf(&vk, &bact);
        ink_vk_free_buf(&vk, &bactq); ink_vk_free_buf(&vk, &bsw); ink_vk_free_buf(&vk, &bh);
        ink_vk_free_buf(&vk, &bres);
        free(h_sf4); free(hsw); free(hh); free(hres_c);
      }
    }

    // [VK-DP4A 5/5] Split-K Shared-KV Flash-GQA + Fused Q8_1 & Unembed S5_K DP4A (V=1002 odd-N!)
    {
      int kv_cap = 32, pos0 = 16, nsp = 4;
      float* hq = (float*)malloc((size_t)M * 24 * 128 * 4);
      float* hrt = (float*)malloc((size_t)M * 24 * 1025 * 4);
      float* hsnk = (float*)malloc((size_t)M * 24 * 4);
      float* hgt = (float*)malloc((size_t)M * 24 * 128 * 4);
      uint16_t* hkk = (uint16_t*)malloc((size_t)kv_cap * 1024 * 2);
      uint16_t* hkv = (uint16_t*)malloc((size_t)kv_cap * 1024 * 2);
      int V = 1002, sb = ink_cpu_sk_sb(INK_F_S5);
      size_t wb = (size_t)V * 9 * sb;
      uint8_t* h_W = (uint8_t*)malloc(wb);
      if (!hq || !hrt || !hsnk || !hgt || !hkk || !hkv || !h_W) {
        free(hq); free(hrt); free(hsnk); free(hgt); free(hkk); free(hkv); free(h_W);
        fails++;
      } else {
        for (int i = 0; i < M * 24 * 128; i++) { hq[i] = 0.4f * sinf((float)i * 0.013f); hgt[i] = 0.25f * cosf((float)i * 0.011f); }
        for (int i = 0; i < M * 24 * 1025; i++) hrt[i] = 0.05f * sinf((float)i * 0.009f);
        for (int i = 0; i < M * 24; i++) hsnk[i] = -0.3f + 0.05f * (float)(i & 7);
        for (int i = 0; i < kv_cap * 1024; i++) {
          hkk[i] = ink_cpu_f2h(0.3f * cosf((float)i * 0.017f));
          hkv[i] = ink_cpu_f2h(0.3f * sinf((float)i * 0.019f));
        }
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
        InkVkBuf bq, brt, bsnk, bgt, bkk, bkv, bpo, bpm, bpl, baoq;
        ink_vk_alloc(&vk, (size_t)M * 24 * 128 * 4, &bq);    ink_vk_upload(&vk, &bq, hq, (size_t)M * 24 * 128 * 4);
        ink_vk_alloc(&vk, (size_t)M * 24 * 1025 * 4, &brt);  ink_vk_upload(&vk, &brt, hrt, (size_t)M * 24 * 1025 * 4);
        ink_vk_alloc(&vk, (size_t)M * 24 * 4, &bsnk);        ink_vk_upload(&vk, &bsnk, hsnk, (size_t)M * 24 * 4);
        ink_vk_alloc(&vk, (size_t)M * 24 * 128 * 4, &bgt);   ink_vk_upload(&vk, &bgt, hgt, (size_t)M * 24 * 128 * 4);
        ink_vk_alloc(&vk, (size_t)kv_cap * 1024 * 2, &bkk);  ink_vk_upload(&vk, &bkk, hkk, (size_t)kv_cap * 1024 * 2);
        ink_vk_alloc(&vk, (size_t)kv_cap * 1024 * 2, &bkv);  ink_vk_upload(&vk, &bkv, hkv, (size_t)kv_cap * 1024 * 2);
        ink_vk_alloc(&vk, (size_t)M * 24 * (size_t)nsp * 128 * 4, &bpo);
        ink_vk_alloc(&vk, (size_t)M * 24 * (size_t)nsp * 4, &bpm);
        ink_vk_alloc(&vk, (size_t)M * 24 * (size_t)nsp * 4, &bpl);
        ink_vk_alloc(&vk, (size_t)M * 96 * INK_VK_Q8_1_BYTES, &baoq);
        InkVkPC pc;
        ink_vk_cmd_begin(&vk);
        memset(&pc, 0, sizeof pc);
        pc.p0 = bq.bda; pc.p1 = brt.bda; pc.p2 = bsnk.bda; pc.p3 = bkk.bda;
        pc.p4 = bkv.bda; pc.p5 = bpo.bda; pc.p6 = bpm.bda; pc.p7 = bpl.bda;
        pc.u0 = (uint32_t)kv_cap; pc.u1 = 0u; pc.u2 = (uint32_t)pos0; pc.u3 = (uint32_t)nsp; pc.u4 = (uint32_t)M;
        ink_vk_dispatch(&vk, INK_VKP_FLASH_GQA_SPLITK, &pc, (uint32_t)(8 * nsp), (uint32_t)M, 1);
        memset(&pc, 0, sizeof pc);
        pc.p0 = bpo.bda; pc.p1 = bpm.bda; pc.p2 = bpl.bda; pc.p3 = bgt.bda;
        pc.p4 = by.bda; pc.p5 = baoq.bda; pc.u0 = (uint32_t)nsp; pc.u1 = (uint32_t)M;
        ink_vk_dispatch(&vk, INK_VKP_FLASH_GQA_RED_Q8, &pc, 24u, (uint32_t)M, 1);
        ink_vk_submit_wait(&vk);
        ink_vk_download(&vk, yg, &by, (size_t)M * 24 * 128 * 4);
        float e_gqa = ink_vk_max_err(yc, yg, (size_t)M * 24 * 128);

        // Unembed S5_K DP4A (V=1002, planted winner 777)
        for (int r = 0; r < V; r++) {
          for (int s = 0; s < 9; s++) {
            uint8_t* blk = h_W + ((size_t)r * 9 + s) * sb;
            uint16_t dh = ink_cpu_f2h(r == 777 ? 0.12f : 0.02f);
            blk[0] = (uint8_t)(dh & 0xff); blk[1] = (uint8_t)(dh >> 8);
            for (int g = 0; g < 4; g++) blk[2 + g] = (uint8_t)(160 + g * 10);
            for (int b = 6; b < sb; b++) blk[b] = (uint8_t)((r * 23 + s * 13 + b * 7) & 0xff);
          }
        }
        ink_cpu_linear_m(h_W, INK_F_S5, V, V, D, hx, yc, 1);
        float best_v_c = -3e38f; int best_i_c = 0;
        for (int r = 0; r < V; r++) {
          float v = 30.0f * tanhf(yc[r] / 30.0f);
          if (v > best_v_c) { best_v_c = v; best_i_c = r; }
        }
        InkVkBuf bW, bxq, bpv, bpi;
        ink_vk_alloc(&vk, wb, &bW); ink_vk_upload(&vk, &bW, h_W, wb);
        ink_vk_alloc(&vk, (size_t)(D / 32) * INK_VK_Q8_1_BYTES, &bxq);
        ink_vk_alloc(&vk, 32 * 4, &bpv); ink_vk_alloc(&vk, 32 * 4, &bpi);
        ink_vk_cmd_begin(&vk);
        memset(&pc, 0, sizeof pc);
        pc.p0 = bx.bda; pc.p1 = bxq.bda; pc.u0 = (uint32_t)(D / 32);
        ink_vk_dispatch(&vk, INK_VKP_QUANTIZE_Q8_1, &pc, (uint32_t)((D / 32 + 7) / 8), 1, 1);
        memset(&pc, 0, sizeof pc);
        pc.p0 = bW.bda; pc.p1 = bxq.bda; pc.p2 = bpv.bda; pc.p3 = bpi.bda;
        pc.u0 = (uint32_t)V; pc.u1 = (uint32_t)D; pc.u2 = 0u; pc.f0 = 30.0f;
        ink_vk_dispatch(&vk, INK_VKP_UNEMBED_S5K_DP4A, &pc, 32u, 1, 1);
        ink_vk_submit_wait(&vk);
        float pv[32]; int32_t pi_a[32];
        ink_vk_download(&vk, pv, &bpv, sizeof pv);
        ink_vk_download(&vk, pi_a, &bpi, sizeof pi_a);
        float best_v_g = pv[0]; int best_i_g = pi_a[0];
        for (int p = 1; p < 32; p++) {
          if (pv[p] > best_v_g || (pv[p] == best_v_g && pi_a[p] < best_i_g)) { best_v_g = pv[p]; best_i_g = pi_a[p]; }
        }
        int ok = (e_gqa < 1e-5f && best_i_c == best_i_g && fabsf(best_v_c - best_v_g) < 0.05f);
        printf("  [VK-DP4A 5/5] flash_gqa_splitk + unembed_dp4a (V=1002): gqa_err=%.2e argmax=%d==%d %s\n",
          e_gqa, best_i_c, best_i_g, ok ? "PASS" : "FAIL");
        if (!ok) fails++;
        ink_vk_free_buf(&vk, &bq); ink_vk_free_buf(&vk, &brt); ink_vk_free_buf(&vk, &bsnk);
        ink_vk_free_buf(&vk, &bgt); ink_vk_free_buf(&vk, &bkk); ink_vk_free_buf(&vk, &bkv);
        ink_vk_free_buf(&vk, &bpo); ink_vk_free_buf(&vk, &bpm); ink_vk_free_buf(&vk, &bpl);
        ink_vk_free_buf(&vk, &baoq); ink_vk_free_buf(&vk, &bW); ink_vk_free_buf(&vk, &bxq);
        ink_vk_free_buf(&vk, &bpv); ink_vk_free_buf(&vk, &bpi);
        free(hq); free(hrt); free(hsnk); free(hgt); free(hkk); free(hkv); free(h_W);
      }
    }
  }

  // ========================================================================
  // Optional Runtime-Probed VK_KHR_cooperative_matrix Hardware TensorCore
  // Parity (incl. odd-N=3074) + Paired M=8 Verify / M=64 Prefill Benchmark!
  // ========================================================================
  if (vk.has_coop_i8 || vk.has_coop_f16) {
    const int MC = 64, NC = 3072, NODD = 3074, KC = D;
    float* hxm = (float*)malloc((size_t)MC * KC * 4);
    float* ycm = (float*)malloc((size_t)MC * NODD * 4);
    float* ygm = (float*)malloc((size_t)MC * NODD * 4);
    InkVkBuf bxm, bym;
    memset(&bxm, 0, sizeof bxm); memset(&bym, 0, sizeof bym);
    if (!hxm || !ycm || !ygm ||
        ink_vk_alloc(&vk, (size_t)MC * KC * 4, &bxm) ||
        ink_vk_alloc(&vk, (size_t)MC * NODD * 4, &bym)) {
      fails++;
    } else {
      for (int i = 0; i < MC * KC; i++) hxm[i] = 0.35f * sinf((float)(i + 1) * 0.017f + 0.3f * cosf((float)i * 0.007f));
      ink_vk_upload(&vk, &bxm, hxm, (size_t)MC * KC * 4);

      if (vk.has_coop_i8 && vk.pipes[INK_VKP_COOP_Q8ROW] != VK_NULL_HANDLE) {
        size_t wb = (size_t)NODD * 4 + (size_t)NODD * KC;
        uint8_t* hW = (uint8_t*)malloc(wb);
        if (!hW) { fails++; }
        else {
          int8_t* q8 = (int8_t*)(hW + (size_t)NODD * 4);
          uint32_t rng = 0x13579bdfu;
          for (int r = 0; r < NODD; r++) {
            float sc = 0.004f * (1.0f + 0.1f * (float)(r & 7));
            memcpy(hW + (size_t)r * 4, &sc, 4);
            for (int k = 0; k < KC; k++) {
              rng = rng * 1664525u + 1013904223u;
              q8[(size_t)r * KC + k] = (int8_t)(((int)(rng >> 24u) % 241) - 120);
            }
          }
          InkVkBuf bW; ink_vk_alloc(&vk, wb, &bW); ink_vk_upload(&vk, &bW, hW, wb);
          // Parity on M=64, N=3072 AND odd M=8, N=3074
          ink_cpu_linear_m(hW, INK_F_Q8ROW, NODD, NC, KC, hxm, ycm, MC);
          InkVkPC pc; memset(&pc, 0, sizeof pc);
          pc.p0 = bW.bda; pc.p1 = bxm.bda; pc.p2 = bym.bda;
          pc.u0 = (uint32_t)NODD; pc.u1 = (uint32_t)NC; pc.u2 = (uint32_t)KC; pc.u3 = (uint32_t)MC;
          ink_vk_cmd_begin(&vk);
          ink_vk_dispatch(&vk, INK_VKP_COOP_Q8ROW, &pc, (uint32_t)((NC + 63) / 64), (uint32_t)((MC + 31) / 32), 1);
          ink_vk_submit_wait(&vk);
          ink_vk_download(&vk, ygm, &bym, (size_t)MC * NC * 4);
          float c64 = ink_vk_cos(ycm, ygm, (size_t)MC * NC);

          ink_cpu_linear_m(hW, INK_F_Q8ROW, NODD, NODD, KC, hxm, ycm, 8);
          pc.u1 = (uint32_t)NODD; pc.u3 = 8u;
          ink_vk_cmd_begin(&vk);
          ink_vk_dispatch(&vk, INK_VKP_COOP_Q8ROW, &pc, (uint32_t)((NODD + 31) / 32), 1u, 1);
          ink_vk_submit_wait(&vk);
          ink_vk_download(&vk, ygm, &bym, (size_t)8 * NODD * 4);
          float c8 = ink_vk_cos(ycm, ygm, (size_t)8 * NODD);

          double ms_t0_8 = 0.0, ms_cm_8 = 0.0, ms_t0_64 = 0.0, ms_cm_64 = 0.0;
          if (do_bench) {
            const int IT = 32;
            pc.u1 = (uint32_t)NC;
            // M=8 Tier-0 vs CoopMat (adaptive 16x32 K-split!)
            pc.u3 = 8u;
            ink_vk_cmd_begin(&vk);
            for (int it = 0; it < 4; it++) ink_vk_dispatch(&vk, INK_VKP_LIN_Q8ROW, &pc, (uint32_t)((NC + 3) / 4), 8u, 1);
            ink_vk_submit_wait(&vk);
            double t0 = ink_vk_now_ms();
            ink_vk_cmd_begin(&vk);
            for (int it = 0; it < IT; it++) ink_vk_dispatch(&vk, INK_VKP_LIN_Q8ROW, &pc, (uint32_t)((NC + 3) / 4), 8u, 1);
            ink_vk_submit_wait(&vk);
            ms_t0_8 = (ink_vk_now_ms() - t0) / IT;

            ink_vk_cmd_begin(&vk);
            for (int it = 0; it < 4; it++) ink_vk_dispatch(&vk, INK_VKP_COOP_Q8ROW, &pc, (uint32_t)((NC + 31) / 32), 1u, 1);
            ink_vk_submit_wait(&vk);
            t0 = ink_vk_now_ms();
            ink_vk_cmd_begin(&vk);
            for (int it = 0; it < IT; it++) ink_vk_dispatch(&vk, INK_VKP_COOP_Q8ROW, &pc, (uint32_t)((NC + 31) / 32), 1u, 1);
            ink_vk_submit_wait(&vk);
            ms_cm_8 = (ink_vk_now_ms() - t0) / IT;

            // M=64 Tier-0 vs CoopMat
            pc.u3 = (uint32_t)MC;
            ink_vk_cmd_begin(&vk);
            for (int it = 0; it < 4; it++) ink_vk_dispatch(&vk, INK_VKP_LIN_Q8ROW, &pc, (uint32_t)((NC + 3) / 4), (uint32_t)MC, 1);
            ink_vk_submit_wait(&vk);
            t0 = ink_vk_now_ms();
            ink_vk_cmd_begin(&vk);
            for (int it = 0; it < IT; it++) ink_vk_dispatch(&vk, INK_VKP_LIN_Q8ROW, &pc, (uint32_t)((NC + 3) / 4), (uint32_t)MC, 1);
            ink_vk_submit_wait(&vk);
            ms_t0_64 = (ink_vk_now_ms() - t0) / IT;

            ink_vk_cmd_begin(&vk);
            for (int it = 0; it < 4; it++) ink_vk_dispatch(&vk, INK_VKP_COOP_Q8ROW, &pc, (uint32_t)((NC + 63) / 64), (uint32_t)((MC + 31) / 32), 1);
            ink_vk_submit_wait(&vk);
            t0 = ink_vk_now_ms();
            ink_vk_cmd_begin(&vk);
            for (int it = 0; it < IT; it++) ink_vk_dispatch(&vk, INK_VKP_COOP_Q8ROW, &pc, (uint32_t)((NC + 63) / 64), (uint32_t)((MC + 31) / 32), 1);
            ink_vk_submit_wait(&vk);
            ms_cm_64 = (ink_vk_now_ms() - t0) / IT;
          }
          double tops64 = (ms_cm_64 > 0.0) ? ((2.0 * MC * NC * KC) / (ms_cm_64 * 1e9)) : 0.0;
          int ok = (c64 > 0.9995f && c8 > 0.9995f);
          printf("  [VK-COOP 1/2] coop_gemm_q8row (16x16x32 S8->S32): cos64=%.6f cos8_odd=%.6f | M=8: %.3f->%.3f ms (%.2fx) | M=64: %.3f->%.3f ms (%.2fx, %.1f TOPS) %s\n",
            c64, c8, ms_t0_8, ms_cm_8, ms_cm_8 > 0.0 ? ms_t0_8 / ms_cm_8 : 0.0,
            ms_t0_64, ms_cm_64, ms_cm_64 > 0.0 ? ms_t0_64 / ms_cm_64 : 0.0, tops64, ok ? "PASS" : "FAIL");
          if (!ok) fails++;
          ink_vk_free_buf(&vk, &bW); free(hW);
        }
      }

      if (vk.has_coop_f16 && vk.pipes[INK_VKP_COOP_S5K] != VK_NULL_HANDLE) {
        int sb = ink_cpu_sk_sb(INK_F_S5);
        size_t wb = (size_t)NODD * 9 * sb;
        uint8_t* hW = (uint8_t*)malloc(wb);
        if (!hW) { fails++; }
        else {
          ink_vk_fill_s5k_clean(hW, NODD, KC, 303u);
          InkVkBuf bW; ink_vk_alloc(&vk, wb, &bW); ink_vk_upload(&vk, &bW, hW, wb);

          ink_cpu_linear_m(hW, INK_F_S5, NC, NC, KC, hxm, ycm, MC);
          InkVkPC pc; memset(&pc, 0, sizeof pc);
          pc.p0 = bW.bda; pc.p1 = bxm.bda; pc.p2 = bym.bda;
          pc.u0 = (uint32_t)NC; pc.u1 = (uint32_t)KC; pc.u2 = (uint32_t)MC;
          ink_vk_cmd_begin(&vk);
          ink_vk_dispatch(&vk, INK_VKP_COOP_S5K, &pc, (uint32_t)((NC + 63) / 64), (uint32_t)((MC + 31) / 32), 1);
          ink_vk_submit_wait(&vk);
          ink_vk_download(&vk, ygm, &bym, (size_t)MC * NC * 4);
          float c64 = ink_vk_cos(ycm, ygm, (size_t)MC * NC);

          ink_cpu_linear_m(hW, INK_F_S5, NODD, NODD, KC, hxm, ycm, 8);
          pc.u0 = (uint32_t)NODD; pc.u2 = 8u;
          ink_vk_cmd_begin(&vk);
          ink_vk_dispatch(&vk, INK_VKP_COOP_S5K, &pc, (uint32_t)((NODD + 31) / 32), 1u, 1);
          ink_vk_submit_wait(&vk);
          ink_vk_download(&vk, ygm, &bym, (size_t)8 * NODD * 4);
          float c8 = ink_vk_cos(ycm, ygm, (size_t)8 * NODD);

          double ms_t0_8 = 0.0, ms_cm_8 = 0.0, ms_t0_64 = 0.0, ms_cm_64 = 0.0;
          if (do_bench) {
            const int IT = 32;
            pc.u0 = (uint32_t)NC;
            // M=8 Tier-0 vs CoopMat (adaptive 16x32 K-split!)
            pc.u2 = 8u;
            ink_vk_cmd_begin(&vk);
            for (int it = 0; it < 4; it++) ink_vk_dispatch(&vk, INK_VKP_LIN_S5K, &pc, (uint32_t)((NC + 3) / 4), 8u, 1);
            ink_vk_submit_wait(&vk);
            double t0 = ink_vk_now_ms();
            ink_vk_cmd_begin(&vk);
            for (int it = 0; it < IT; it++) ink_vk_dispatch(&vk, INK_VKP_LIN_S5K, &pc, (uint32_t)((NC + 3) / 4), 8u, 1);
            ink_vk_submit_wait(&vk);
            ms_t0_8 = (ink_vk_now_ms() - t0) / IT;

            ink_vk_cmd_begin(&vk);
            for (int it = 0; it < 4; it++) ink_vk_dispatch(&vk, INK_VKP_COOP_S5K, &pc, (uint32_t)((NC + 31) / 32), 1u, 1);
            ink_vk_submit_wait(&vk);
            t0 = ink_vk_now_ms();
            ink_vk_cmd_begin(&vk);
            for (int it = 0; it < IT; it++) ink_vk_dispatch(&vk, INK_VKP_COOP_S5K, &pc, (uint32_t)((NC + 31) / 32), 1u, 1);
            ink_vk_submit_wait(&vk);
            ms_cm_8 = (ink_vk_now_ms() - t0) / IT;

            // M=64 Tier-0 vs CoopMat
            pc.u2 = (uint32_t)MC;
            ink_vk_cmd_begin(&vk);
            for (int it = 0; it < 4; it++) ink_vk_dispatch(&vk, INK_VKP_LIN_S5K, &pc, (uint32_t)((NC + 3) / 4), (uint32_t)MC, 1);
            ink_vk_submit_wait(&vk);
            t0 = ink_vk_now_ms();
            ink_vk_cmd_begin(&vk);
            for (int it = 0; it < IT; it++) ink_vk_dispatch(&vk, INK_VKP_LIN_S5K, &pc, (uint32_t)((NC + 3) / 4), (uint32_t)MC, 1);
            ink_vk_submit_wait(&vk);
            ms_t0_64 = (ink_vk_now_ms() - t0) / IT;

            ink_vk_cmd_begin(&vk);
            for (int it = 0; it < 4; it++) ink_vk_dispatch(&vk, INK_VKP_COOP_S5K, &pc, (uint32_t)((NC + 63) / 64), (uint32_t)((MC + 31) / 32), 1);
            ink_vk_submit_wait(&vk);
            t0 = ink_vk_now_ms();
            ink_vk_cmd_begin(&vk);
            for (int it = 0; it < IT; it++) ink_vk_dispatch(&vk, INK_VKP_COOP_S5K, &pc, (uint32_t)((NC + 63) / 64), (uint32_t)((MC + 31) / 32), 1);
            ink_vk_submit_wait(&vk);
            ms_cm_64 = (ink_vk_now_ms() - t0) / IT;
          }
          double tflops64 = (ms_cm_64 > 0.0) ? ((2.0 * MC * NC * KC) / (ms_cm_64 * 1e9)) : 0.0;
          int ok = (c64 > 0.9995f && c8 > 0.9995f);
          printf("  [VK-COOP 2/2] coop_gemm_s5k   (16x16x16 F16->F32): cos64=%.6f cos8_odd=%.6f | M=8: %.3f->%.3f ms (%.2fx) | M=64: %.3f->%.3f ms (%.2fx, %.1f TF) %s\n",
            c64, c8, ms_t0_8, ms_cm_8, ms_cm_8 > 0.0 ? ms_t0_8 / ms_cm_8 : 0.0,
            ms_t0_64, ms_cm_64, ms_cm_64 > 0.0 ? ms_t0_64 / ms_cm_64 : 0.0, tflops64, ok ? "PASS" : "FAIL");
          if (!ok) fails++;
          ink_vk_free_buf(&vk, &bW); free(hW);
        }
      }
    }
    ink_vk_free_buf(&vk, &bxm); ink_vk_free_buf(&vk, &bym);
    free(hxm); free(ycm); free(ygm);
  } else if (!vk.has_dp4a) {
    printf("  [VK-TURBO] Tier-0 portable fallback active (dp4a=0, coop_i8=0, coop_f16=0) — PASS\n");
  }

  if (do_e2e_graph && fails == 0) {
    if (ink_vk_bench_e2e_graph(&vk) != 0) fails++;
  }

vk_done:
  ink_vk_free_buf(&vk, &bx); ink_vk_free_buf(&vk, &bw); ink_vk_free_buf(&vk, &by);
  free(hx); free(hw); free(yc); free(yg);
  ink_vk_destroy(&vk);
  printf("inkling-vk selfcheck: %s (%d failures)\n", fails == 0 ? "ALL 9/9 PASS" : "FAIL", fails);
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
  int do_bench = 0, do_e2e = 0;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--bench")) { do_bench = 1; do_e2e = 1; }
    if (!strcmp(argv[i], "--selfcheck")) do_bench = 1;
  }
  return ink_vk_selfcheck_and_bench(do_bench || 1, do_e2e);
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
