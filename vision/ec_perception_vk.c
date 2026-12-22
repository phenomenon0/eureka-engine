// ec_perception_vk.c — Zero-Dependency Vulkan 1.2/1.3 Compute Backend for Eureka Perception
// Accelerates SAM 3, Video Tracking, RT-DETR, RF-DETR, D-FINE, Grounding-DINO, OWL-v2,
// YOLOv11/12, and Depth Anything V2/V3 on NVIDIA, AMD RADV, Intel Arc, Qualcomm & Lavapipe.
// Pure C11, dynamically loads libvulkan.so.1 / vulkan-1.dll (zero link-time Vulkan SDK needed).

#if !defined(_WIN32)
#  ifndef _XOPEN_SOURCE
#    define _XOPEN_SOURCE 700
#  endif
#  ifndef _POSIX_C_SOURCE
#    define _POSIX_C_SOURCE 200809L
#  endif
#endif
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include "ec_perception_vk.h"
#include "ec_perception_vk_spv.h"
#include "../host/llb_ee_dispatch_v2.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#  include <windows.h>
typedef HMODULE ec_vk_lib_t;
static ec_vk_lib_t ec_vk_dlopen(void) { return LoadLibraryA("vulkan-1.dll"); }
static void       *ec_vk_dlsym(ec_vk_lib_t h, const char *s) { return (void *)GetProcAddress(h, s); }
static void        ec_vk_dlclose(ec_vk_lib_t h) { if (h) FreeLibrary(h); }
#else
#  include <dlfcn.h>
typedef void *ec_vk_lib_t;
static ec_vk_lib_t ec_vk_dlopen(void) {
  void *h = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
  if (!h) h = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
  return h;
}
static void *ec_vk_dlsym(ec_vk_lib_t h, const char *s) { return dlsym(h, s); }
static void  ec_vk_dlclose(ec_vk_lib_t h) { if (h) dlclose(h); }
#endif

// ---------------------------------------------------------------------------
// 1. Dynamic Function Table, Allocation Table & Batched Command State
// ---------------------------------------------------------------------------

typedef enum {
  PVK_PIPE_LINEAR_64 = 0,
  PVK_PIPE_CONV2D,
  PVK_PIPE_CONV_TRANSPOSE2D,
  PVK_PIPE_LAYERNORM,
  PVK_PIPE_RMSNORM,
  PVK_PIPE_GROUPNORM,
  PVK_PIPE_ELEMWISE,
  PVK_PIPE_SPATIAL,
  PVK_PIPE_ROPE_QKV,
  PVK_PIPE_FA2,
  PVK_PIPE_DEFORM_DFL,
  PVK_PIPE_CAST_X_F16,
  PVK_PIPE_CAST_X_BF16,
  PVK_PIPE_QUANT_X_I8,
  PVK_PIPE_COOP_GEMM_F16,
  PVK_PIPE_COOP_GEMM_BF16,
  PVK_PIPE_COOP_GEMM_I8,
  PVK_PIPE_COOP_GEMM_W4A8,
  PVK_PIPE_COOP_CONV2D_F16,
  PVK_PIPE_COOP_FA2_F16,
  PVK_PIPE_COUNT
} pvk_pipe_id_t;

typedef struct {
  uint32_t p0, p1, p2, p3;
  uint32_t p4, p5, p6, p7;
  uint32_t p8, p9, p10, p11;
  uint32_t o0, o1, o2, o3;
  uint32_t o4, o5, o6, o7;
  float    f0, f1, f2, f3;
} pvk_pc_t;

#define PVK_MAX_ALLOCS     2048
#define PVK_RING_SIZE      2048
#define PVK_GRAPH_DS_MAX   4096
#define PVK_STAGE_BYTES   (16u * 1024u * 1024u)
#define PVK_COOP_SCRATCH  (16u * 1024u * 1024u)

typedef struct {
  uintptr_t      vaddr;
  size_t         size;
  VkBuffer       buf;
  VkDeviceMemory mem;
} pvk_alloc_t;

typedef struct {
  VkCommandBuffer  cmd;
  VkDescriptorPool dpool;
  VkDescriptorSet *dsets;
  uint32_t         dset_used;
  uint32_t         dset_cap;
  struct ec_p_vk_state *owner;
} pvk_graph_t;

typedef struct ec_p_vk_state {
  ec_vk_lib_t lib;
  PFN_vkGetInstanceProcAddr             p_GetInstanceProcAddr;
  PFN_vkCreateInstance                  p_CreateInstance;
  PFN_vkDestroyInstance                 p_DestroyInstance;
  PFN_vkEnumeratePhysicalDevices        p_EnumeratePhysicalDevices;
  PFN_vkGetPhysicalDeviceProperties     p_GetPhysicalDeviceProperties;
  PFN_vkGetPhysicalDeviceMemoryProperties p_GetPhysicalDeviceMemoryProperties;
  PFN_vkGetPhysicalDeviceQueueFamilyProperties p_GetPhysicalDeviceQueueFamilyProperties;
  PFN_vkEnumerateDeviceExtensionProperties p_EnumerateDeviceExtensionProperties;
  PFN_vkGetPhysicalDeviceProperties2    p_GetPhysicalDeviceProperties2;
  PFN_vkGetPhysicalDeviceFeatures2      p_GetPhysicalDeviceFeatures2;
  PFN_vkCreateDevice                    p_CreateDevice;
  PFN_vkDestroyDevice                   p_DestroyDevice;
  PFN_vkGetDeviceProcAddr               p_GetDeviceProcAddr;
  PFN_vkGetDeviceQueue                  p_GetDeviceQueue;
  PFN_vkQueueSubmit                     p_QueueSubmit;
  PFN_vkQueueWaitIdle                   p_QueueWaitIdle;
  PFN_vkCreateCommandPool               p_CreateCommandPool;
  PFN_vkDestroyCommandPool              p_DestroyCommandPool;
  PFN_vkAllocateCommandBuffers          p_AllocateCommandBuffers;
  PFN_vkFreeCommandBuffers              p_FreeCommandBuffers;
  PFN_vkBeginCommandBuffer              p_BeginCommandBuffer;
  PFN_vkEndCommandBuffer                p_EndCommandBuffer;
  PFN_vkResetCommandBuffer              p_ResetCommandBuffer;
  PFN_vkCreateFence                     p_CreateFence;
  PFN_vkDestroyFence                    p_DestroyFence;
  PFN_vkWaitForFences                   p_WaitForFences;
  PFN_vkResetFences                     p_ResetFences;
  PFN_vkCreateBuffer                    p_CreateBuffer;
  PFN_vkDestroyBuffer                   p_DestroyBuffer;
  PFN_vkGetBufferMemoryRequirements     p_GetBufferMemoryRequirements;
  PFN_vkAllocateMemory                  p_AllocateMemory;
  PFN_vkFreeMemory                      p_FreeMemory;
  PFN_vkBindBufferMemory                p_BindBufferMemory;
  PFN_vkMapMemory                       p_MapMemory;
  PFN_vkUnmapMemory                     p_UnmapMemory;
  PFN_vkCreateShaderModule              p_CreateShaderModule;
  PFN_vkDestroyShaderModule             p_DestroyShaderModule;
  PFN_vkCreateDescriptorSetLayout       p_CreateDescriptorSetLayout;
  PFN_vkDestroyDescriptorSetLayout      p_DestroyDescriptorSetLayout;
  PFN_vkCreatePipelineLayout            p_CreatePipelineLayout;
  PFN_vkDestroyPipelineLayout           p_DestroyPipelineLayout;
  PFN_vkCreateComputePipelines          p_CreateComputePipelines;
  PFN_vkDestroyPipeline                 p_DestroyPipeline;
  PFN_vkCreateDescriptorPool            p_CreateDescriptorPool;
  PFN_vkDestroyDescriptorPool           p_DestroyDescriptorPool;
  PFN_vkAllocateDescriptorSets          p_AllocateDescriptorSets;
  PFN_vkUpdateDescriptorSets            p_UpdateDescriptorSets;
  PFN_vkCmdBindPipeline                 p_CmdBindPipeline;
  PFN_vkCmdBindDescriptorSets           p_CmdBindDescriptorSets;
  PFN_vkCmdPushConstants                p_CmdPushConstants;
  PFN_vkCmdDispatch                     p_CmdDispatch;
  PFN_vkCmdPipelineBarrier              p_CmdPipelineBarrier;
  PFN_vkCmdCopyBuffer                   p_CmdCopyBuffer;
  PFN_vkCmdFillBuffer                   p_CmdFillBuffer;

  VkInstance                       inst;
  VkPhysicalDevice                 phys;
  VkDevice                         dev;
  VkQueue                          queue;
  uint32_t                         qfam;
  VkPhysicalDeviceProperties       props;
  VkPhysicalDeviceMemoryProperties mem_props;
  char                             gpu_name[256];

  VkCommandPool                    cmd_pool;
  VkCommandBuffer                  cmd;
  VkFence                          fence;
  int                              cmd_open;
  int                              cmd_ops;
  int                              queue_dirty;

  VkDescriptorSetLayout            dsl;
  VkPipelineLayout                 pipe_layout;
  VkDescriptorPool                 desc_pool;
  VkDescriptorSet                  desc_ring[PVK_RING_SIZE];
  uint32_t                         ring_pos;

  VkShaderModule                   shaders[PVK_PIPE_COUNT];
  VkPipeline                       pipes[PVK_PIPE_COUNT];

  VkBuffer                         dummy_buf;
  VkDeviceMemory                   dummy_mem;
  VkBuffer                         stage_buf;
  VkDeviceMemory                   stage_mem;
  void                            *stage_mapped;
  size_t                           stage_size;

  pvk_alloc_t                      allocs[PVK_MAX_ALLOCS];
  int                              n_allocs;
  uintptr_t                        next_vaddr;

  pvk_graph_t                     *capturing_graph;

  // Vulkan 1.3 + VK_KHR_cooperative_matrix runtime state
  int                              has_vk13;
  int                              has_sub_ctrl;
  int                              has_sub_shuffle;
  int                              has_coop_f16;
  int                              has_coop_bf16;
  int                              has_coop_i8;
  int                              has_coop_w4a8;
  int                              has_coop_conv;
  int                              has_coop_fa2;
  int                              ee_override_count;
  void                            *coop_scratch;
  size_t                           coop_scratch_bytes;
} ec_p_vk_state_t;

#define LOAD_INST(vk, fn) do { \
  (vk)->p_##fn = (PFN_vk##fn)(vk)->p_GetInstanceProcAddr((vk)->inst, "vk" #fn); \
  if (!(vk)->p_##fn) return -1; \
} while (0)

#define LOAD_DEV(vk, fn) do { \
  (vk)->p_##fn = (PFN_vk##fn)(vk)->p_GetDeviceProcAddr((vk)->dev, "vk" #fn); \
  if (!(vk)->p_##fn) return -1; \
} while (0)

static int pvk_find_mem_type(const ec_p_vk_state_t *vk, uint32_t bits, VkMemoryPropertyFlags want) {
  for (uint32_t i = 0; i < vk->mem_props.memoryTypeCount; i++) {
    if ((bits & (1u << i)) && (vk->mem_props.memoryTypes[i].propertyFlags & want) == want) {
      return (int)i;
    }
  }
  return -1;
}

static int pvk_create_buf(
    ec_p_vk_state_t *vk, size_t size, VkBufferUsageFlags usage,
    VkMemoryPropertyFlags props, VkBuffer *out_buf, VkDeviceMemory *out_mem) {
  VkBufferCreateInfo bci = {0};
  bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
  bci.size = (VkDeviceSize)size;
  bci.usage = usage;
  bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  if (vk->p_CreateBuffer(vk->dev, &bci, NULL, out_buf) != VK_SUCCESS) return -1;

  VkMemoryRequirements req = {0};
  vk->p_GetBufferMemoryRequirements(vk->dev, *out_buf, &req);
  int mtype = pvk_find_mem_type(vk, req.memoryTypeBits, props);
  if (mtype < 0 && (props & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
    mtype = pvk_find_mem_type(vk, req.memoryTypeBits,
                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
  }
  if (mtype < 0) {
    vk->p_DestroyBuffer(vk->dev, *out_buf, NULL);
    *out_buf = VK_NULL_HANDLE;
    return -1;
  }
  VkMemoryAllocateInfo mai = {0};
  mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
  mai.allocationSize = req.size;
  mai.memoryTypeIndex = (uint32_t)mtype;
  if (vk->p_AllocateMemory(vk->dev, &mai, NULL, out_mem) != VK_SUCCESS) {
    vk->p_DestroyBuffer(vk->dev, *out_buf, NULL);
    *out_buf = VK_NULL_HANDLE;
    return -1;
  }
  if (vk->p_BindBufferMemory(vk->dev, *out_buf, *out_mem, 0) != VK_SUCCESS) {
    vk->p_FreeMemory(vk->dev, *out_mem, NULL);
    vk->p_DestroyBuffer(vk->dev, *out_buf, NULL);
    *out_buf = VK_NULL_HANDLE;
    *out_mem = VK_NULL_HANDLE;
    return -1;
  }
  return 0;
}

static int pvk_flush(ec_p_vk_state_t *vk) {
  if (!vk) return 0;
  if (!vk->cmd_open) {
    if (vk->queue_dirty) {
      if (vk->p_QueueWaitIdle(vk->queue) != VK_SUCCESS) return -1;
      vk->queue_dirty = 0;
    }
    return 0;
  }
  if (vk->p_EndCommandBuffer(vk->cmd) != VK_SUCCESS) return -1;
  vk->cmd_open = 0;
  VkSubmitInfo si = {0};
  si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  si.commandBufferCount = 1;
  si.pCommandBuffers = &vk->cmd;
  if (vk->p_QueueSubmit(vk->queue, 1, &si, vk->fence) != VK_SUCCESS) return -1;
  if (vk->p_WaitForFences(vk->dev, 1, &vk->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return -1;
  vk->p_ResetFences(vk->dev, 1, &vk->fence);
  vk->p_ResetCommandBuffer(vk->cmd, 0);
  vk->cmd_ops = 0;
  vk->ring_pos = 0;
  if (vk->queue_dirty) {
    if (vk->p_QueueWaitIdle(vk->queue) != VK_SUCCESS) return -1;
    vk->queue_dirty = 0;
  }
  return 0;
}

static VkCommandBuffer pvk_get_cmd(ec_p_vk_state_t *vk) {
  if (vk->capturing_graph) return vk->capturing_graph->cmd;
  if (!vk->cmd_open) {
    VkCommandBufferBeginInfo bi = {0};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (vk->p_BeginCommandBuffer(vk->cmd, &bi) != VK_SUCCESS) return VK_NULL_HANDLE;
    vk->cmd_open = 1;
  }
  return vk->cmd;
}

static void pvk_barrier(ec_p_vk_state_t *vk, VkCommandBuffer cmd,
                        VkPipelineStageFlags src_st, VkPipelineStageFlags dst_st,
                        VkAccessFlags src_ac, VkAccessFlags dst_ac) {
  VkMemoryBarrier mb = {0};
  mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
  mb.srcAccessMask = src_ac;
  mb.dstAccessMask = dst_ac;
  vk->p_CmdPipelineBarrier(cmd, src_st, dst_st, 0, 1, &mb, 0, NULL, 0, NULL);
}

static int pvk_resolve(const ec_p_vk_state_t *vk, const void *ptr, VkBuffer *out_buf, uint32_t *out_off_u32) {
  if (!ptr) {
    *out_buf = vk->dummy_buf;
    *out_off_u32 = 0;
    return 0;
  }
  uintptr_t a = (uintptr_t)ptr;
  for (int i = vk->n_allocs - 1; i >= 0; i--) {
    uintptr_t b = vk->allocs[i].vaddr;
    if (a >= b && a < b + vk->allocs[i].size) {
      *out_buf = vk->allocs[i].buf;
      *out_off_u32 = (uint32_t)((a - b) >> 2);
      return 0;
    }
  }
  return -1;
}

static int pvk_resolve_bytes(const ec_p_vk_state_t *vk, const void *ptr, VkBuffer *out_buf, size_t *out_byte_off) {
  if (!ptr) return -1;
  uintptr_t a = (uintptr_t)ptr;
  for (int i = vk->n_allocs - 1; i >= 0; i--) {
    uintptr_t b = vk->allocs[i].vaddr;
    if (a >= b && a < b + vk->allocs[i].size) {
      *out_buf = vk->allocs[i].buf;
      *out_byte_off = (size_t)(a - b);
      return 0;
    }
  }
  return -1;
}

static int pvk_dispatch(
    ec_p_vk_state_t *vk, pvk_pipe_id_t pid,
    const void *ptrs[8], pvk_pc_t *pc,
    uint32_t gx, uint32_t gy, uint32_t gz) {
  if (!vk || gx == 0 || gy == 0 || gz == 0) return 0;

  VkBuffer bufs[8];
  uint32_t offs[8];
  for (int i = 0; i < 8; i++) {
    if (pvk_resolve(vk, ptrs[i], &bufs[i], &offs[i]) != 0) return -1;
  }
  pc->o0 = offs[0]; pc->o1 = offs[1]; pc->o2 = offs[2]; pc->o3 = offs[3];
  pc->o4 = offs[4]; pc->o5 = offs[5]; pc->o6 = offs[6]; pc->o7 = offs[7];

  VkDescriptorSet dset = VK_NULL_HANDLE;
  if (vk->capturing_graph) {
    pvk_graph_t *g = vk->capturing_graph;
    if (g->dset_used >= g->dset_cap) return -1;
    dset = g->dsets[g->dset_used++];
  } else {
    if (vk->ring_pos >= PVK_RING_SIZE) {
      if (pvk_flush(vk) != 0) return -1;
    }
    dset = vk->desc_ring[vk->ring_pos++];
  }

  VkDescriptorBufferInfo dbis[8];
  VkWriteDescriptorSet writes[8];
  for (int i = 0; i < 8; i++) {
    dbis[i].buffer = bufs[i];
    dbis[i].offset = 0;
    dbis[i].range  = VK_WHOLE_SIZE;
    memset(&writes[i], 0, sizeof writes[i]);
    writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[i].dstSet = dset;
    writes[i].dstBinding = (uint32_t)i;
    writes[i].descriptorCount = 1;
    writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    writes[i].pBufferInfo = &dbis[i];
  }
  vk->p_UpdateDescriptorSets(vk->dev, 8, writes, 0, NULL);

  VkCommandBuffer cmd = pvk_get_cmd(vk);
  if (cmd == VK_NULL_HANDLE) return -1;

  vk->p_CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk->pipes[pid]);
  vk->p_CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk->pipe_layout, 0, 1, &dset, 0, NULL);
  vk->p_CmdPushConstants(cmd, vk->pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, (uint32_t)sizeof(*pc), pc);
  vk->p_CmdDispatch(cmd, gx, gy, gz);
  pvk_barrier(vk, cmd,
              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
              VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
  if (!vk->capturing_graph) vk->cmd_ops++;
  return 0;
}

static int pvk_load_instance_fns(ec_p_vk_state_t *vk) {
  LOAD_INST(vk, DestroyInstance);
  LOAD_INST(vk, EnumeratePhysicalDevices);
  LOAD_INST(vk, GetPhysicalDeviceProperties);
  LOAD_INST(vk, GetPhysicalDeviceMemoryProperties);
  LOAD_INST(vk, GetPhysicalDeviceQueueFamilyProperties);
  LOAD_INST(vk, CreateDevice);
  LOAD_INST(vk, GetDeviceProcAddr);
  // Optional Vulkan 1.1+ / 1.3 probing functions (NULL-checked before use)
  vk->p_EnumerateDeviceExtensionProperties =
      (PFN_vkEnumerateDeviceExtensionProperties)vk->p_GetInstanceProcAddr(vk->inst, "vkEnumerateDeviceExtensionProperties");
  vk->p_GetPhysicalDeviceProperties2 =
      (PFN_vkGetPhysicalDeviceProperties2)vk->p_GetInstanceProcAddr(vk->inst, "vkGetPhysicalDeviceProperties2");
  vk->p_GetPhysicalDeviceFeatures2 =
      (PFN_vkGetPhysicalDeviceFeatures2)vk->p_GetInstanceProcAddr(vk->inst, "vkGetPhysicalDeviceFeatures2");
  return 0;
}

static int pvk_dev_has_ext(const ec_p_vk_state_t *vk, VkPhysicalDevice phys, const char *name) {
  if (!vk->p_EnumerateDeviceExtensionProperties) return 0;
  uint32_t cnt = 0;
  if (vk->p_EnumerateDeviceExtensionProperties(phys, NULL, &cnt, NULL) != VK_SUCCESS || cnt == 0) return 0;
  VkExtensionProperties *ex = (VkExtensionProperties *)calloc(cnt, sizeof *ex);
  if (!ex) return 0;
  int found = 0;
  if (vk->p_EnumerateDeviceExtensionProperties(phys, NULL, &cnt, ex) == VK_SUCCESS) {
    for (uint32_t i = 0; i < cnt; i++) {
      if (strcmp(ex[i].extensionName, name) == 0) { found = 1; break; }
    }
  }
  free(ex);
  return found;
}

static int pvk_load_device_fns(ec_p_vk_state_t *vk) {
  LOAD_DEV(vk, DestroyDevice);
  LOAD_DEV(vk, GetDeviceQueue);
  LOAD_DEV(vk, QueueSubmit);
  LOAD_DEV(vk, QueueWaitIdle);
  LOAD_DEV(vk, CreateCommandPool);
  LOAD_DEV(vk, DestroyCommandPool);
  LOAD_DEV(vk, AllocateCommandBuffers);
  LOAD_DEV(vk, FreeCommandBuffers);
  LOAD_DEV(vk, BeginCommandBuffer);
  LOAD_DEV(vk, EndCommandBuffer);
  LOAD_DEV(vk, ResetCommandBuffer);
  LOAD_DEV(vk, CreateFence);
  LOAD_DEV(vk, DestroyFence);
  LOAD_DEV(vk, WaitForFences);
  LOAD_DEV(vk, ResetFences);
  LOAD_DEV(vk, CreateBuffer);
  LOAD_DEV(vk, DestroyBuffer);
  LOAD_DEV(vk, GetBufferMemoryRequirements);
  LOAD_DEV(vk, AllocateMemory);
  LOAD_DEV(vk, FreeMemory);
  LOAD_DEV(vk, BindBufferMemory);
  LOAD_DEV(vk, MapMemory);
  LOAD_DEV(vk, UnmapMemory);
  LOAD_DEV(vk, CreateShaderModule);
  LOAD_DEV(vk, DestroyShaderModule);
  LOAD_DEV(vk, CreateDescriptorSetLayout);
  LOAD_DEV(vk, DestroyDescriptorSetLayout);
  LOAD_DEV(vk, CreatePipelineLayout);
  LOAD_DEV(vk, DestroyPipelineLayout);
  LOAD_DEV(vk, CreateComputePipelines);
  LOAD_DEV(vk, DestroyPipeline);
  LOAD_DEV(vk, CreateDescriptorPool);
  LOAD_DEV(vk, DestroyDescriptorPool);
  LOAD_DEV(vk, AllocateDescriptorSets);
  LOAD_DEV(vk, UpdateDescriptorSets);
  LOAD_DEV(vk, CmdBindPipeline);
  LOAD_DEV(vk, CmdBindDescriptorSets);
  LOAD_DEV(vk, CmdPushConstants);
  LOAD_DEV(vk, CmdDispatch);
  LOAD_DEV(vk, CmdPipelineBarrier);
  LOAD_DEV(vk, CmdCopyBuffer);
  LOAD_DEV(vk, CmdFillBuffer);
  return 0;
}

static const char *pvk_pipe_vision_slot(pvk_pipe_id_t pid) {
  switch (pid) {
    case PVK_PIPE_CONV2D:
    case PVK_PIPE_COOP_CONV2D_F16:
      return LLB_EE_D2_VISION_SLOT_CONV2D_TC;
    case PVK_PIPE_FA2:
    case PVK_PIPE_COOP_FA2_F16:
      return LLB_EE_D2_VISION_SLOT_FA2;
    case PVK_PIPE_LINEAR_64:
    case PVK_PIPE_COOP_GEMM_W4A8:
      return LLB_EE_D2_VISION_SLOT_GEMM_W4A8;
    case PVK_PIPE_SPATIAL:
      return LLB_EE_D2_VISION_SLOT_SAM3_ROI;
    default:
      return NULL;
  }
}

static int pvk_spv_has_compute_entry(const uint32_t *words, size_t nwords, const char *want_entry) {
  if (!words || nwords < 5u) return 0;
  uint32_t bound = words[3];
  if (words[0] != LLB_EE_D2_SPV_MAGIC || bound == 0u || words[4] != 0u) return 0;
  const char *ep = (want_entry && want_entry[0]) ? want_entry : "main";
  size_t ep_len = strlen(ep);
  uint32_t entry_id = 0u;
  int found_entry = 0;
  int in_entry_fn = 0;
  int has_entry_label = 0;
  int has_entry_fn_end = 0;
  size_t pos = 5u;
  while (pos < nwords) {
    uint32_t inst = words[pos];
    uint32_t wc = inst >> 16;
    uint32_t op = inst & 0xffffu;
    if (wc == 0u || wc > nwords - pos) return 0;
    if (op == 15u && wc >= 4u && words[pos + 1u] == 5u) { /* OpEntryPoint GLCompute */
      uint32_t fid = words[pos + 2u];
      size_t max_bytes = (size_t)(wc - 3u) * 4u;
      if (fid != 0u && fid < bound && ep_len < max_bytes) {
        int match = 1;
        for (size_t j = 0u; j <= ep_len; j++) {
          uint32_t w = words[pos + 3u + (j >> 2)];
          unsigned char ch = (unsigned char)((w >> ((j & 3u) * 8u)) & 0xffu);
          if (ch != (unsigned char)ep[j]) {
            match = 0;
            break;
          }
        }
        if (match) {
          found_entry = 1;
          entry_id = fid;
        }
      }
    } else if (op == 54u && wc == 5u && found_entry && words[pos + 2u] == entry_id) {
      /* OpFunction matching entry_id */
      in_entry_fn = 1;
    } else if (op == 248u && wc == 2u && in_entry_fn) {
      /* OpLabel inside entry function */
      has_entry_label = 1;
    } else if (op == 56u && wc == 1u && in_entry_fn) {
      /* OpFunctionEnd closing entry function */
      has_entry_fn_end = 1;
      in_entry_fn = 0;
    }
    pos += wc;
  }
  return (pos == nwords && found_entry && has_entry_label && has_entry_fn_end) ? 1 : 0;
}

static int pvk_create_pipe_from_spv(
    ec_p_vk_state_t *vk,
    const uint32_t *code,
    size_t code_bytes,
    const char *entry,
    int is_coop,
    VkShaderModule *out_mod,
    VkPipeline *out_pipe) {
  *out_mod = VK_NULL_HANDLE;
  *out_pipe = VK_NULL_HANDLE;

  VkShaderModuleCreateInfo smci = {0};
  smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
  smci.codeSize = code_bytes;
  smci.pCode = code;
  VkShaderModule mod = VK_NULL_HANDLE;
  if (vk->p_CreateShaderModule(vk->dev, &smci, NULL, &mod) != VK_SUCCESS) {
    return -1;
  }

  VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sub_req = {0};
  sub_req.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
  sub_req.requiredSubgroupSize = 32u;

  VkComputePipelineCreateInfo cpci = {0};
  cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
  cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
  cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
  cpci.stage.module = mod;
  cpci.stage.pName = (entry && entry[0]) ? entry : "main";
  if (is_coop && vk->has_sub_ctrl) {
    cpci.stage.flags = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
    cpci.stage.pNext = &sub_req;
  }
  cpci.layout = vk->pipe_layout;

  VkPipeline pipe = VK_NULL_HANDLE;
  if (vk->p_CreateComputePipelines(vk->dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe) != VK_SUCCESS) {
    vk->p_DestroyShaderModule(vk->dev, mod, NULL);
    return -1;
  }

  *out_mod = mod;
  *out_pipe = pipe;
  return 0;
}

static int pvk_build_pipelines(ec_p_vk_state_t *vk) {
  VkDescriptorSetLayoutBinding bindings[8];
  for (uint32_t i = 0; i < 8; i++) {
    memset(&bindings[i], 0, sizeof bindings[i]);
    bindings[i].binding = i;
    bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[i].descriptorCount = 1;
    bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  }
  VkDescriptorSetLayoutCreateInfo dslci = {0};
  dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  dslci.bindingCount = 8;
  dslci.pBindings = bindings;
  if (vk->p_CreateDescriptorSetLayout(vk->dev, &dslci, NULL, &vk->dsl) != VK_SUCCESS) return -1;

  VkPushConstantRange pcr = {0};
  pcr.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
  pcr.offset = 0;
  pcr.size = (uint32_t)sizeof(pvk_pc_t);
  VkPipelineLayoutCreateInfo plci = {0};
  plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  plci.setLayoutCount = 1;
  plci.pSetLayouts = &vk->dsl;
  plci.pushConstantRangeCount = 1;
  plci.pPushConstantRanges = &pcr;
  if (vk->p_CreatePipelineLayout(vk->dev, &plci, NULL, &vk->pipe_layout) != VK_SUCCESS) return -1;

  VkDescriptorPoolSize dps = {0};
  dps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
  dps.descriptorCount = PVK_RING_SIZE * 8u;
  VkDescriptorPoolCreateInfo dpci = {0};
  dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  dpci.maxSets = PVK_RING_SIZE;
  dpci.poolSizeCount = 1;
  dpci.pPoolSizes = &dps;
  if (vk->p_CreateDescriptorPool(vk->dev, &dpci, NULL, &vk->desc_pool) != VK_SUCCESS) return -1;

  VkDescriptorSetLayout layouts[PVK_RING_SIZE];
  for (uint32_t i = 0; i < PVK_RING_SIZE; i++) layouts[i] = vk->dsl;
  VkDescriptorSetAllocateInfo dsai = {0};
  dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  dsai.descriptorPool = vk->desc_pool;
  dsai.descriptorSetCount = PVK_RING_SIZE;
  dsai.pSetLayouts = layouts;
  if (vk->p_AllocateDescriptorSets(vk->dev, &dsai, vk->desc_ring) != VK_SUCCESS) return -1;

  const uint32_t *spv_code[PVK_PIPE_COUNT] = {
    ec_p_vk_spv_op_linear_64,
    ec_p_vk_spv_op_conv2d,
    ec_p_vk_spv_op_conv_transpose2d,
    ec_p_vk_spv_op_layernorm,
    ec_p_vk_spv_op_rmsnorm,
    ec_p_vk_spv_op_groupnorm,
    ec_p_vk_spv_op_elemwise,
    ec_p_vk_spv_op_spatial,
    ec_p_vk_spv_op_rope_qkv,
    ec_p_vk_spv_op_fa2,
    ec_p_vk_spv_op_deform_dfl,
    ec_p_vk_spv_op_cast_x_f16,
    ec_p_vk_spv_op_cast_x_bf16,
    ec_p_vk_spv_op_quant_x_i8,
    ec_p_vk_spv_op_coop_gemm_f16,
    ec_p_vk_spv_op_coop_gemm_bf16,
    ec_p_vk_spv_op_coop_gemm_i8,
    ec_p_vk_spv_op_coop_gemm_w4a8,
    ec_p_vk_spv_op_coop_conv2d_f16,
    ec_p_vk_spv_op_coop_fa2_f16,
  };
  const size_t spv_bytes[PVK_PIPE_COUNT] = {
    sizeof(ec_p_vk_spv_op_linear_64),
    sizeof(ec_p_vk_spv_op_conv2d),
    sizeof(ec_p_vk_spv_op_conv_transpose2d),
    sizeof(ec_p_vk_spv_op_layernorm),
    sizeof(ec_p_vk_spv_op_rmsnorm),
    sizeof(ec_p_vk_spv_op_groupnorm),
    sizeof(ec_p_vk_spv_op_elemwise),
    sizeof(ec_p_vk_spv_op_spatial),
    sizeof(ec_p_vk_spv_op_rope_qkv),
    sizeof(ec_p_vk_spv_op_fa2),
    sizeof(ec_p_vk_spv_op_deform_dfl),
    sizeof(ec_p_vk_spv_op_cast_x_f16),
    sizeof(ec_p_vk_spv_op_cast_x_bf16),
    sizeof(ec_p_vk_spv_op_quant_x_i8),
    sizeof(ec_p_vk_spv_op_coop_gemm_f16),
    sizeof(ec_p_vk_spv_op_coop_gemm_bf16),
    sizeof(ec_p_vk_spv_op_coop_gemm_i8),
    sizeof(ec_p_vk_spv_op_coop_gemm_w4a8),
    sizeof(ec_p_vk_spv_op_coop_conv2d_f16),
    sizeof(ec_p_vk_spv_op_coop_fa2_f16),
  };

  vk->ee_override_count = 0;

  const char *ee_verb_env = getenv("EC_PERCEPTION_EE_VERBOSE");
  int ee_verbose = (ee_verb_env && ee_verb_env[0] == '1') ? 1 : 0;
  LlbEeDispatchV2 ee_d2;
  llb_ee_d2_init(&ee_d2);
  int ee_active = 0;
  {
    const char *ee_env = getenv(LLB_EE_D2_ENV_VAR);
    if (ee_env && ee_env[0]) {
      int drc = llb_ee_d2_load(&ee_d2, ee_env);
      if (drc == EE_D2_OK && ee_d2.active_is_candidate) {
        const char *exp_lean = getenv("EC_EE_EXPECTED_LEAN_HASH");
        if (exp_lean && exp_lean[0] &&
            (!llb_ee_is_lower_hex64(exp_lean) || !llb_ee_ct_eq_hex64(ee_d2.lean_proof_hash, exp_lean))) {
          if (ee_verbose) {
            fprintf(stderr, "[ec_perception_vk] EE table '%s' lean_proof_hash_mismatch -> stock SPIR-V fallback\n",
                    ee_env);
          }
          llb_ee_d2_destroy(&ee_d2);
        } else {
          ee_active = 1;
          if (ee_verbose) {
            fprintf(stderr, "[ec_perception_vk] loaded verified %s (%zu entries, lean=%.16s)\n",
                    LLB_EE_D2_SCHEMA_VERSION, ee_d2.entry_count, ee_d2.lean_proof_hash);
          }
        }
      } else {
        if (ee_verbose) {
          fprintf(stderr, "[ec_perception_vk] EE table '%s' %s (rc=%d) -> stock SPIR-V fallback\n",
                  ee_env, ee_d2.last_reason[0] ? ee_d2.last_reason : "rejected", drc);
        }
        llb_ee_d2_destroy(&ee_d2);
      }
    }
  }

  int rc = 0;
  for (int i = 0; i < PVK_PIPE_COUNT; i++) {
    int is_coop = (i >= PVK_PIPE_COOP_GEMM_F16);
    if (i == PVK_PIPE_COOP_GEMM_F16   && !vk->has_coop_f16)  continue;
    if (i == PVK_PIPE_COOP_GEMM_BF16  && !vk->has_coop_bf16) continue;
    if (i == PVK_PIPE_COOP_GEMM_I8    && !vk->has_coop_i8)   continue;
    if (i == PVK_PIPE_COOP_GEMM_W4A8  && !vk->has_coop_w4a8) continue;
    if (i == PVK_PIPE_COOP_CONV2D_F16 && !vk->has_coop_conv) continue;
    if (i == PVK_PIPE_COOP_FA2_F16    && !vk->has_coop_fa2)  continue;

    int loaded_override = 0;
    if (ee_active) {
      const char *slot = pvk_pipe_vision_slot((pvk_pipe_id_t)i);
      if (slot && llb_ee_d2_is_vision_slot(slot)) {
        uint32_t *ee_words = NULL;
        size_t ee_nwords = 0u;
        if (llb_ee_d2_load_spv(&ee_d2, slot, &ee_words, &ee_nwords)) {
          uint32_t spv_ver = (ee_nwords >= 2u) ? ee_words[1] : 0u;
          int tier_match = (i == PVK_PIPE_SPATIAL)
                             ? (spv_ver < 0x00010600u || vk->has_vk13)
                             : (is_coop ? (spv_ver >= 0x00010600u) : (spv_ver < 0x00010600u));
          if (tier_match) {
            const char *ep = llb_ee_d2_slot_entry_point(&ee_d2, slot);
            if (pvk_spv_has_compute_entry(ee_words, ee_nwords, ep)) {
              if (pvk_create_pipe_from_spv(vk, ee_words, ee_nwords * sizeof(uint32_t),
                                           ep, is_coop, &vk->shaders[i], &vk->pipes[i]) == 0) {
                vk->ee_override_count++;
                loaded_override = 1;
                if (ee_verbose) {
                  fprintf(stderr, "[ec_perception_vk] active verified EE SPIR-V slot '%s' -> pipe %d (%zu B)\n",
                          slot, i, ee_nwords * sizeof(uint32_t));
                }
              } else if (ee_verbose) {
                fprintf(stderr, "[ec_perception_vk] Vulkan rejected EE SPIR-V slot '%s' (pipe %d) -> stock fallback\n",
                        slot, i);
              }
            } else if (ee_verbose) {
              fprintf(stderr, "[ec_perception_vk] invalid SPIR-V/entry for EE slot '%s' (pipe %d) -> stock fallback\n",
                      slot, i);
            }
          }
          free(ee_words);
        } else if (ee_verbose && llb_ee_d2_find_entry_const(&ee_d2, slot) != NULL) {
          fprintf(stderr, "[ec_perception_vk] EE SPIR-V slot '%s' failed magic/SHA-256 -> stock fallback\n", slot);
        }
      }
    }

    if (loaded_override) continue;

    if (pvk_create_pipe_from_spv(vk, spv_code[i], spv_bytes[i], "main",
                                 is_coop, &vk->shaders[i], &vk->pipes[i]) != 0) {
      if (is_coop) {
        if (i == PVK_PIPE_COOP_GEMM_F16)   vk->has_coop_f16 = 0;
        if (i == PVK_PIPE_COOP_GEMM_BF16)  vk->has_coop_bf16 = 0;
        if (i == PVK_PIPE_COOP_GEMM_I8)    vk->has_coop_i8 = 0;
        if (i == PVK_PIPE_COOP_GEMM_W4A8)  vk->has_coop_w4a8 = 0;
        if (i == PVK_PIPE_COOP_CONV2D_F16) vk->has_coop_conv = 0;
        if (i == PVK_PIPE_COOP_FA2_F16)    vk->has_coop_fa2 = 0;
        continue;
      }
      rc = -1;
      break;
    }
  }

  if (ee_active) llb_ee_d2_destroy(&ee_d2);
  return rc;
}

// ---------------------------------------------------------------------------
// 2. Context, Memory & Command-Buffer Graph Lifecycle (C ABI)
// ---------------------------------------------------------------------------

int ec_p_vk_init_ctx(ec_p_ctx_t *ctx) {
  if (!ctx) return -1;
  ec_p_vk_state_t *vk = (ec_p_vk_state_t *)calloc(1, sizeof *vk);
  if (!vk) return -1;
  vk->next_vaddr = (uintptr_t)0x400000000000ULL;

  vk->lib = ec_vk_dlopen();
  if (!vk->lib) { free(vk); return -1; }
  vk->p_GetInstanceProcAddr = (PFN_vkGetInstanceProcAddr)ec_vk_dlsym(vk->lib, "vkGetInstanceProcAddr");
  if (!vk->p_GetInstanceProcAddr) goto fail;
  vk->p_CreateInstance = (PFN_vkCreateInstance)vk->p_GetInstanceProcAddr(VK_NULL_HANDLE, "vkCreateInstance");
  if (!vk->p_CreateInstance) goto fail;

  uint32_t inst_ver = VK_API_VERSION_1_2;
  PFN_vkEnumerateInstanceVersion p_enum_ver =
      (PFN_vkEnumerateInstanceVersion)vk->p_GetInstanceProcAddr(VK_NULL_HANDLE, "vkEnumerateInstanceVersion");
  if (p_enum_ver) {
    uint32_t v = 0;
    if (p_enum_ver(&v) == VK_SUCCESS && v >= VK_API_VERSION_1_3) inst_ver = VK_API_VERSION_1_3;
  }

  VkApplicationInfo app = {0};
  app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
  app.pApplicationName = "eureka-perception";
  app.apiVersion = inst_ver;
  VkInstanceCreateInfo ici = {0};
  ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
  ici.pApplicationInfo = &app;
  if (vk->p_CreateInstance(&ici, NULL, &vk->inst) != VK_SUCCESS) goto fail;
  if (pvk_load_instance_fns(vk) != 0) goto fail;

  uint32_t ndev = 0;
  if (vk->p_EnumeratePhysicalDevices(vk->inst, &ndev, NULL) != VK_SUCCESS || ndev == 0) goto fail;
  if (ndev > 16) ndev = 16;
  VkPhysicalDevice pdevs[16];
  if (vk->p_EnumeratePhysicalDevices(vk->inst, &ndev, pdevs) != VK_SUCCESS) goto fail;

  const char *env_dev = getenv("EC_VK_DEVICE");
  int forced = (env_dev && env_dev[0]) ? atoi(env_dev) : -1;
  int best_score = -1;
  for (uint32_t i = 0; i < ndev; i++) {
    if (forced >= 0 && (int)i != forced) continue;
    VkPhysicalDeviceProperties pr = {0};
    vk->p_GetPhysicalDeviceProperties(pdevs[i], &pr);
    uint32_t nqf = 0;
    vk->p_GetPhysicalDeviceQueueFamilyProperties(pdevs[i], &nqf, NULL);
    if (nqf == 0) continue;
    if (nqf > 32) nqf = 32;
    VkQueueFamilyProperties qfs[32];
    vk->p_GetPhysicalDeviceQueueFamilyProperties(pdevs[i], &nqf, qfs);
    int found_qf = -1;
    for (uint32_t q = 0; q < nqf; q++) {
      if (qfs[q].queueFlags & VK_QUEUE_COMPUTE_BIT) { found_qf = (int)q; break; }
    }
    if (found_qf < 0) continue;
    int score = (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) ? 40 :
                (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) ? 30 :
                (pr.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU) ? 20 : 10;
    if (score > best_score) {
      best_score = score;
      vk->phys = pdevs[i];
      vk->qfam = (uint32_t)found_qf;
      vk->props = pr;
    }
  }
  if (vk->phys == VK_NULL_HANDLE) goto fail;
  vk->p_GetPhysicalDeviceMemoryProperties(vk->phys, &vk->mem_props);

  // Runtime-probe Vulkan 1.3 + VK_KHR_cooperative_matrix (F16/BF16/I8 TensorCores)
  vk->has_vk13 = (inst_ver >= VK_API_VERSION_1_3 && vk->props.apiVersion >= VK_API_VERSION_1_3 &&
                  vk->p_GetPhysicalDeviceProperties2 && vk->p_GetPhysicalDeviceFeatures2) ? 1 : 0;
  const char *no_cm = getenv("EC_VULKAN_NO_COOPMAT");
  int allow_cm = !(no_cm && no_cm[0] == '1') && vk->has_vk13;

  uint32_t sub_size = 0;
  int ext_coop = 0, ext_bf16 = 0;
  (void)ext_coop;
  (void)ext_bf16;
  VkPhysicalDeviceVulkan11Features f11 = {0};
  VkPhysicalDeviceVulkan12Features f12 = {0};
  VkPhysicalDeviceVulkan13Features f13 = {0};
  f11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
  f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
  f12.pNext = &f11;
  f13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
  f13.pNext = &f12;
  void *feat_chain = vk->has_vk13 ? (void *)&f13 : NULL;

#ifdef VK_KHR_cooperative_matrix
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR f_cm = {0};
  f_cm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
  if (allow_cm && pvk_dev_has_ext(vk, vk->phys, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME)) {
    ext_coop = 1;
    f_cm.pNext = feat_chain;
    feat_chain = &f_cm;
  }
#endif
#ifdef VK_KHR_shader_bfloat16
  VkPhysicalDeviceShaderBfloat16FeaturesKHR f_bf16 = {0};
  f_bf16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR;
  if (ext_coop && pvk_dev_has_ext(vk, vk->phys, VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME)) {
    ext_bf16 = 1;
    f_bf16.pNext = feat_chain;
    feat_chain = &f_bf16;
  }
#endif

  if (vk->has_vk13) {
    VkPhysicalDeviceSubgroupSizeControlProperties sub_ctrl_props = {0};
    sub_ctrl_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES;
    VkPhysicalDeviceSubgroupProperties sub_props = {0};
    sub_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
    sub_props.pNext = &sub_ctrl_props;
    VkPhysicalDeviceProperties2 props2 = {0};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &sub_props;
    vk->p_GetPhysicalDeviceProperties2(vk->phys, &props2);
    sub_size = sub_props.subgroupSize;
    vk->has_sub_shuffle = ((sub_props.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
                           (sub_props.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT)) ? 1 : 0;

    VkPhysicalDeviceFeatures2 f2 = {0};
    f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    f2.pNext = feat_chain;
    vk->p_GetPhysicalDeviceFeatures2(vk->phys, &f2);
    vk->has_sub_ctrl = (f13.subgroupSizeControl &&
                        (sub_ctrl_props.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
                        sub_ctrl_props.minSubgroupSize <= 32u && sub_ctrl_props.maxSubgroupSize >= 32u) ? 1 : 0;
  }

  int can_wave32 = (vk->has_sub_ctrl || sub_size == 32u);
  int base_coop_ok = (ext_coop && can_wave32 &&
                      f11.storageBuffer16BitAccess && f12.storageBuffer8BitAccess &&
                      f12.shaderFloat16 && f12.shaderInt8 &&
                      vk->props.limits.maxComputeSharedMemorySize >= 16384u);

#ifdef VK_KHR_cooperative_matrix
  if (base_coop_ok && f_cm.cooperativeMatrix) {
    PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR fn_cm =
        (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)
            vk->p_GetInstanceProcAddr(vk->inst, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
    if (fn_cm) {
      uint32_t cnt = 0;
      fn_cm(vk->phys, &cnt, NULL);
      if (cnt > 0 && cnt < 256) {
        VkCooperativeMatrixPropertiesKHR *cmps = (VkCooperativeMatrixPropertiesKHR *)calloc(cnt, sizeof *cmps);
        if (cmps) {
          for (uint32_t k = 0; k < cnt; k++) cmps[k].sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
          fn_cm(vk->phys, &cnt, cmps);
          for (uint32_t k = 0; k < cnt; k++) {
            if (cmps[k].scope != VK_SCOPE_SUBGROUP_KHR || cmps[k].saturatingAccumulation) continue;
            if (cmps[k].MSize == 16 && cmps[k].NSize == 16 && cmps[k].KSize == 16 &&
                cmps[k].AType == VK_COMPONENT_TYPE_FLOAT16_KHR && cmps[k].BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                cmps[k].CType == VK_COMPONENT_TYPE_FLOAT32_KHR && cmps[k].ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR) {
              vk->has_coop_f16 = 1;
            }
            if (cmps[k].MSize == 16 && cmps[k].NSize == 16 && cmps[k].KSize == 32 &&
                cmps[k].AType == VK_COMPONENT_TYPE_SINT8_KHR && cmps[k].BType == VK_COMPONENT_TYPE_SINT8_KHR &&
                cmps[k].CType == VK_COMPONENT_TYPE_SINT32_KHR && cmps[k].ResultType == VK_COMPONENT_TYPE_SINT32_KHR) {
              vk->has_coop_i8 = 1;
            }
#ifdef VK_KHR_shader_bfloat16
            if (ext_bf16 && f_bf16.shaderBFloat16Type && f_bf16.shaderBFloat16CooperativeMatrix &&
                cmps[k].MSize == 16 && cmps[k].NSize == 16 && cmps[k].KSize == 16 &&
                cmps[k].AType == VK_COMPONENT_TYPE_BFLOAT16_KHR && cmps[k].BType == VK_COMPONENT_TYPE_BFLOAT16_KHR &&
                cmps[k].CType == VK_COMPONENT_TYPE_FLOAT32_KHR && cmps[k].ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR) {
              vk->has_coop_bf16 = 1;
            }
#endif
          }
          free(cmps);
        }
      }
    }
  }
#endif
  if (vk->props.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU && !vk->has_coop_bf16 && !vk->has_coop_i8) {
    vk->has_coop_f16 = 0;
  }
  vk->has_coop_w4a8 = vk->has_coop_i8;
  vk->has_coop_conv = vk->has_coop_f16;
  vk->has_coop_fa2  = (vk->has_coop_f16 && vk->has_sub_shuffle &&
                       vk->props.limits.maxComputeSharedMemorySize >= 24576u) ? 1 : 0;

  float qprio = 1.0f;
  VkDeviceQueueCreateInfo dqci = {0};
  dqci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
  dqci.queueFamilyIndex = vk->qfam;
  dqci.queueCount = 1;
  dqci.pQueuePriorities = &qprio;

  const char *en_exts[4];
  uint32_t n_en_exts = 0;
  VkPhysicalDeviceVulkan11Features en_f11 = {0};
  VkPhysicalDeviceVulkan12Features en_f12 = {0};
  VkPhysicalDeviceVulkan13Features en_f13 = {0};
  en_f11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
  en_f12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
  en_f12.pNext = &en_f11;
  en_f13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
  en_f13.pNext = &en_f12;
  void *en_pnext = NULL;

  int any_coop = (vk->has_coop_f16 || vk->has_coop_bf16 || vk->has_coop_i8);
  if (vk->has_vk13 && any_coop) {
    en_f11.storageBuffer16BitAccess = VK_TRUE;
    en_f12.storageBuffer8BitAccess = VK_TRUE;
    en_f12.shaderFloat16 = VK_TRUE;
    en_f12.shaderInt8 = VK_TRUE;
    en_f12.vulkanMemoryModel = f12.vulkanMemoryModel;
    en_f12.vulkanMemoryModelDeviceScope = f12.vulkanMemoryModelDeviceScope;
    en_f13.subgroupSizeControl = vk->has_sub_ctrl ? VK_TRUE : VK_FALSE;
    en_pnext = &en_f13;
  }
#ifdef VK_KHR_cooperative_matrix
  VkPhysicalDeviceCooperativeMatrixFeaturesKHR en_cm = {0};
  en_cm.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
  en_cm.cooperativeMatrix = VK_TRUE;
  if (any_coop) {
    en_exts[n_en_exts++] = VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME;
    en_cm.pNext = en_pnext;
    en_pnext = &en_cm;
  }
#endif
#ifdef VK_KHR_shader_bfloat16
  VkPhysicalDeviceShaderBfloat16FeaturesKHR en_bf16 = {0};
  en_bf16.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR;
  en_bf16.shaderBFloat16Type = VK_TRUE;
  en_bf16.shaderBFloat16CooperativeMatrix = VK_TRUE;
  if (vk->has_coop_bf16) {
    en_exts[n_en_exts++] = VK_KHR_SHADER_BFLOAT16_EXTENSION_NAME;
    en_bf16.pNext = en_pnext;
    en_pnext = &en_bf16;
  }
#endif

  VkDeviceCreateInfo dci = {0};
  dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
  dci.pNext = en_pnext;
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &dqci;
  dci.enabledExtensionCount = n_en_exts;
  dci.ppEnabledExtensionNames = n_en_exts ? en_exts : NULL;
  if (vk->p_CreateDevice(vk->phys, &dci, NULL, &vk->dev) != VK_SUCCESS) goto fail;
  if (pvk_load_device_fns(vk) != 0) goto fail;
  vk->p_GetDeviceQueue(vk->dev, vk->qfam, 0, &vk->queue);

  VkCommandPoolCreateInfo cpci = {0};
  cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  cpci.queueFamilyIndex = vk->qfam;
  if (vk->p_CreateCommandPool(vk->dev, &cpci, NULL, &vk->cmd_pool) != VK_SUCCESS) goto fail;

  VkCommandBufferAllocateInfo cbai = {0};
  cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  cbai.commandPool = vk->cmd_pool;
  cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cbai.commandBufferCount = 1;
  if (vk->p_AllocateCommandBuffers(vk->dev, &cbai, &vk->cmd) != VK_SUCCESS) goto fail;

  VkFenceCreateInfo fci = {0};
  fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
  if (vk->p_CreateFence(vk->dev, &fci, NULL, &vk->fence) != VK_SUCCESS) goto fail;

  if (pvk_create_buf(vk, 256u,
                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                     &vk->dummy_buf, &vk->dummy_mem) != 0) goto fail;

  vk->stage_size = PVK_STAGE_BYTES;
  if (pvk_create_buf(vk, vk->stage_size,
                     VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                     &vk->stage_buf, &vk->stage_mem) != 0) goto fail;
  if (vk->p_MapMemory(vk->dev, vk->stage_mem, 0, vk->stage_size, 0, &vk->stage_mapped) != VK_SUCCESS) goto fail;

  if (pvk_build_pipelines(vk) != 0) goto fail;

  ctx->dev = EC_P_DEV_VULKAN;
  ctx->hal_ctx = vk;
  if (vk->has_coop_f16 || vk->has_coop_bf16 || vk->has_coop_i8) {
    if (ec_p_vk_malloc(ctx, &vk->coop_scratch, PVK_COOP_SCRATCH) == 0) {
      vk->coop_scratch_bytes = PVK_COOP_SCRATCH;
    } else {
      vk->has_coop_f16 = vk->has_coop_bf16 = vk->has_coop_i8 = 0;
    }
  }
  snprintf(vk->gpu_name, sizeof vk->gpu_name, "%.245s%s", vk->props.deviceName,
           (vk->has_coop_f16 || vk->has_coop_bf16 || vk->has_coop_i8) ? " [CoopMat]" : "");
  return 0;

fail:
  ctx->hal_ctx = vk;
  ec_p_vk_free_ctx(ctx);
  return -1;
}

void ec_p_vk_free_ctx(ec_p_ctx_t *ctx) {
  if (!ctx || !ctx->hal_ctx) return;
  ec_p_vk_state_t *vk = (ec_p_vk_state_t *)ctx->hal_ctx;
  if (vk->dev && vk->p_QueueWaitIdle) {
    (void)pvk_flush(vk);
    vk->p_QueueWaitIdle(vk->queue);
  }
  if (vk->dev) {
    for (int i = 0; i < vk->n_allocs; i++) {
      if (vk->allocs[i].buf) vk->p_DestroyBuffer(vk->dev, vk->allocs[i].buf, NULL);
      if (vk->allocs[i].mem) vk->p_FreeMemory(vk->dev, vk->allocs[i].mem, NULL);
    }
    if (vk->stage_mapped) vk->p_UnmapMemory(vk->dev, vk->stage_mem);
    if (vk->stage_buf) vk->p_DestroyBuffer(vk->dev, vk->stage_buf, NULL);
    if (vk->stage_mem) vk->p_FreeMemory(vk->dev, vk->stage_mem, NULL);
    if (vk->dummy_buf) vk->p_DestroyBuffer(vk->dev, vk->dummy_buf, NULL);
    if (vk->dummy_mem) vk->p_FreeMemory(vk->dev, vk->dummy_mem, NULL);
    for (int i = 0; i < PVK_PIPE_COUNT; i++) {
      if (vk->pipes[i])   vk->p_DestroyPipeline(vk->dev, vk->pipes[i], NULL);
      if (vk->shaders[i]) vk->p_DestroyShaderModule(vk->dev, vk->shaders[i], NULL);
    }
    if (vk->desc_pool)   vk->p_DestroyDescriptorPool(vk->dev, vk->desc_pool, NULL);
    if (vk->pipe_layout) vk->p_DestroyPipelineLayout(vk->dev, vk->pipe_layout, NULL);
    if (vk->dsl)         vk->p_DestroyDescriptorSetLayout(vk->dev, vk->dsl, NULL);
    if (vk->fence)       vk->p_DestroyFence(vk->dev, vk->fence, NULL);
    if (vk->cmd_pool)    vk->p_DestroyCommandPool(vk->dev, vk->cmd_pool, NULL);
    if (vk->p_DestroyDevice) vk->p_DestroyDevice(vk->dev, NULL);
  }
  if (vk->inst && vk->p_DestroyInstance) vk->p_DestroyInstance(vk->inst, NULL);
  if (vk->lib) ec_vk_dlclose(vk->lib);
  free(vk);
  ctx->hal_ctx = NULL;
}

void ec_p_vk_sync(ec_p_ctx_t *ctx) {
  if (!ctx || !ctx->hal_ctx) return;
  ec_p_vk_state_t *vk = (ec_p_vk_state_t *)ctx->hal_ctx;
  (void)pvk_flush(vk);
  if (vk->queue) vk->p_QueueWaitIdle(vk->queue);
}

const char *ec_p_vk_device_name(const ec_p_ctx_t *ctx) {
  if (!ctx || ctx->dev != EC_P_DEV_VULKAN || !ctx->hal_ctx) return "none";
  const ec_p_vk_state_t *vk = (const ec_p_vk_state_t *)ctx->hal_ctx;
  return vk->gpu_name[0] ? vk->gpu_name : "vulkan";
}

int ec_p_vk_ee_override_count(const ec_p_ctx_t *ctx) {
  if (!ctx || ctx->dev != EC_P_DEV_VULKAN || !ctx->hal_ctx) return 0;
  const ec_p_vk_state_t *vk = (const ec_p_vk_state_t *)ctx->hal_ctx;
  return vk->ee_override_count;
}

int ec_p_vk_malloc(ec_p_ctx_t *ctx, void **ptr, size_t nbytes) {
  if (!ctx || !ctx->hal_ctx || !ptr) return -1;
  ec_p_vk_state_t *vk = (ec_p_vk_state_t *)ctx->hal_ctx;
  if (vk->n_allocs >= PVK_MAX_ALLOCS) return -1;
  size_t abytes = ((nbytes + 15u) & ~(size_t)15u);
  if (abytes < 64u) abytes = 64u;
  VkBuffer buf = VK_NULL_HANDLE;
  VkDeviceMemory mem = VK_NULL_HANDLE;
  if (pvk_create_buf(vk, abytes,
                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                     VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                     VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                     VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &buf, &mem) != 0) {
    return -1;
  }
  uintptr_t vaddr = vk->next_vaddr;
  size_t stride = (abytes + 4095u) & ~(size_t)4095u;
  vk->next_vaddr += stride;
  vk->allocs[vk->n_allocs].vaddr = vaddr;
  vk->allocs[vk->n_allocs].size  = abytes;
  vk->allocs[vk->n_allocs].buf   = buf;
  vk->allocs[vk->n_allocs].mem   = mem;
  vk->n_allocs++;
  *ptr = (void *)vaddr;
  return 0;
}

void ec_p_vk_free(ec_p_ctx_t *ctx, void *ptr) {
  if (!ctx || !ctx->hal_ctx || !ptr) return;
  ec_p_vk_state_t *vk = (ec_p_vk_state_t *)ctx->hal_ctx;
  (void)pvk_flush(vk);
  uintptr_t a = (uintptr_t)ptr;
  for (int i = vk->n_allocs - 1; i >= 0; i--) {
    if (vk->allocs[i].vaddr == a) {
      vk->p_DestroyBuffer(vk->dev, vk->allocs[i].buf, NULL);
      vk->p_FreeMemory(vk->dev, vk->allocs[i].mem, NULL);
      vk->allocs[i] = vk->allocs[--vk->n_allocs];
      return;
    }
  }
}

int ec_p_vk_memset(ec_p_ctx_t *ctx, void *ptr, int val, size_t nbytes) {
  if (!ctx || !ctx->hal_ctx || !ptr) return -1;
  if (nbytes == 0) return 0;
  ec_p_vk_state_t *vk = (ec_p_vk_state_t *)ctx->hal_ctx;
  VkBuffer buf = VK_NULL_HANDLE;
  size_t off = 0;
  if (pvk_resolve_bytes(vk, ptr, &buf, &off) != 0) return -1;
  VkCommandBuffer cmd = pvk_get_cmd(vk);
  if (cmd == VK_NULL_HANDLE) return -1;
  uint32_t b = (uint32_t)(val & 0xff);
  uint32_t fill = b | (b << 8) | (b << 16) | (b << 24);
  size_t aligned = (nbytes + 3u) & ~(size_t)3u;
  pvk_barrier(vk, cmd,
              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
              VK_PIPELINE_STAGE_TRANSFER_BIT,
              VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
              VK_ACCESS_TRANSFER_WRITE_BIT);
  vk->p_CmdFillBuffer(cmd, buf, (VkDeviceSize)off, (VkDeviceSize)aligned, fill);
  pvk_barrier(vk, cmd,
              VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
              VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
  return 0;
}

int ec_p_vk_memcpy_h2d(ec_p_ctx_t *ctx, void *dst, const void *src, size_t nbytes) {
  if (!ctx || !ctx->hal_ctx || !dst || !src) return -1;
  if (nbytes == 0) return 0;
  ec_p_vk_state_t *vk = (ec_p_vk_state_t *)ctx->hal_ctx;
  VkBuffer dbuf = VK_NULL_HANDLE;
  size_t doff = 0;
  if (pvk_resolve_bytes(vk, dst, &dbuf, &doff) != 0) return -1;
  if (pvk_flush(vk) != 0) return -1;

  size_t done = 0;
  while (done < nbytes) {
    size_t chunk = nbytes - done;
    if (chunk > vk->stage_size) chunk = vk->stage_size;
    memcpy(vk->stage_mapped, (const uint8_t *)src + done, chunk);
    VkCommandBuffer cmd = pvk_get_cmd(vk);
    if (cmd == VK_NULL_HANDLE) return -1;
    VkBufferCopy reg = { 0, (VkDeviceSize)(doff + done), (VkDeviceSize)chunk };
    vk->p_CmdCopyBuffer(cmd, vk->stage_buf, dbuf, 1, &reg);
    pvk_barrier(vk, cmd,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    if (pvk_flush(vk) != 0) return -1;
    done += chunk;
  }
  return 0;
}

int ec_p_vk_memcpy_d2h(ec_p_ctx_t *ctx, void *dst, const void *src, size_t nbytes) {
  if (!ctx || !ctx->hal_ctx || !dst || !src) return -1;
  if (nbytes == 0) return 0;
  ec_p_vk_state_t *vk = (ec_p_vk_state_t *)ctx->hal_ctx;
  VkBuffer sbuf = VK_NULL_HANDLE;
  size_t soff = 0;
  if (pvk_resolve_bytes(vk, src, &sbuf, &soff) != 0) return -1;
  if (pvk_flush(vk) != 0) return -1;

  size_t done = 0;
  while (done < nbytes) {
    size_t chunk = nbytes - done;
    if (chunk > vk->stage_size) chunk = vk->stage_size;
    VkCommandBuffer cmd = pvk_get_cmd(vk);
    if (cmd == VK_NULL_HANDLE) return -1;
    pvk_barrier(vk, cmd,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_TRANSFER_READ_BIT);
    VkBufferCopy reg = { (VkDeviceSize)(soff + done), 0, (VkDeviceSize)chunk };
    vk->p_CmdCopyBuffer(cmd, sbuf, vk->stage_buf, 1, &reg);
    pvk_barrier(vk, cmd,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT);
    if (pvk_flush(vk) != 0) return -1;
    memcpy((uint8_t *)dst + done, vk->stage_mapped, chunk);
    done += chunk;
  }
  return 0;
}

int ec_p_vk_memcpy_d2d(ec_p_ctx_t *ctx, void *dst, const void *src, size_t nbytes) {
  if (!ctx || !ctx->hal_ctx || !dst || !src) return -1;
  if (nbytes == 0) return 0;
  ec_p_vk_state_t *vk = (ec_p_vk_state_t *)ctx->hal_ctx;
  VkBuffer dbuf = VK_NULL_HANDLE, sbuf = VK_NULL_HANDLE;
  size_t doff = 0, soff = 0;
  if (pvk_resolve_bytes(vk, dst, &dbuf, &doff) != 0 ||
      pvk_resolve_bytes(vk, src, &sbuf, &soff) != 0) return -1;
  VkCommandBuffer cmd = pvk_get_cmd(vk);
  if (cmd == VK_NULL_HANDLE) return -1;
  pvk_barrier(vk, cmd,
              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
              VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
  VkBufferCopy reg = { (VkDeviceSize)soff, (VkDeviceSize)doff, (VkDeviceSize)nbytes };
  vk->p_CmdCopyBuffer(cmd, sbuf, dbuf, 1, &reg);
  pvk_barrier(vk, cmd,
              VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
              VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
  return 0;
}

// Reusable pre-recorded Vulkan Command Buffer Graph (zero recording / descriptor overhead on replay!)
int ec_p_vk_graph_begin(ec_p_ctx_t *ctx) {
  if (!ctx || !ctx->hal_ctx) return -1;
  ec_p_vk_state_t *vk = (ec_p_vk_state_t *)ctx->hal_ctx;
  if (vk->capturing_graph) return -1;
  if (pvk_flush(vk) != 0) return -1;

  pvk_graph_t *g = (pvk_graph_t *)calloc(1, sizeof *g);
  if (!g) return -1;
  g->owner = vk;
  g->dset_cap = PVK_GRAPH_DS_MAX;
  g->dsets = (VkDescriptorSet *)calloc(g->dset_cap, sizeof(VkDescriptorSet));
  if (!g->dsets) { free(g); return -1; }

  VkDescriptorPoolSize dps = { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, g->dset_cap * 8u };
  VkDescriptorPoolCreateInfo dpci = {0};
  dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  dpci.maxSets = g->dset_cap;
  dpci.poolSizeCount = 1;
  dpci.pPoolSizes = &dps;
  if (vk->p_CreateDescriptorPool(vk->dev, &dpci, NULL, &g->dpool) != VK_SUCCESS) {
    free(g->dsets); free(g); return -1;
  }
  VkDescriptorSetLayout *layouts = (VkDescriptorSetLayout *)malloc(g->dset_cap * sizeof(VkDescriptorSetLayout));
  if (!layouts) {
    vk->p_DestroyDescriptorPool(vk->dev, g->dpool, NULL);
    free(g->dsets); free(g); return -1;
  }
  for (uint32_t i = 0; i < g->dset_cap; i++) layouts[i] = vk->dsl;
  VkDescriptorSetAllocateInfo dsai = {0};
  dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  dsai.descriptorPool = g->dpool;
  dsai.descriptorSetCount = g->dset_cap;
  dsai.pSetLayouts = layouts;
  VkResult ds_rc = vk->p_AllocateDescriptorSets(vk->dev, &dsai, g->dsets);
  free(layouts);
  if (ds_rc != VK_SUCCESS) {
    vk->p_DestroyDescriptorPool(vk->dev, g->dpool, NULL);
    free(g->dsets); free(g); return -1;
  }
  VkCommandBufferAllocateInfo cbai = {0};
  cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  cbai.commandPool = vk->cmd_pool;
  cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cbai.commandBufferCount = 1;
  if (vk->p_AllocateCommandBuffers(vk->dev, &cbai, &g->cmd) != VK_SUCCESS) {
    vk->p_DestroyDescriptorPool(vk->dev, g->dpool, NULL);
    free(g->dsets); free(g); return -1;
  }
  VkCommandBufferBeginInfo bi = {0};
  bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  // Reusable command buffer (omits ONE_TIME_SUBMIT_BIT)
  if (vk->p_BeginCommandBuffer(g->cmd, &bi) != VK_SUCCESS) {
    vk->p_FreeCommandBuffers(vk->dev, vk->cmd_pool, 1, &g->cmd);
    vk->p_DestroyDescriptorPool(vk->dev, g->dpool, NULL);
    free(g->dsets); free(g); return -1;
  }
  vk->capturing_graph = g;
  return 0;
}

int ec_p_vk_graph_end(ec_p_ctx_t *ctx, ec_p_graph_t *out_graph) {
  if (!ctx || !ctx->hal_ctx || !out_graph) return -1;
  ec_p_vk_state_t *vk = (ec_p_vk_state_t *)ctx->hal_ctx;
  pvk_graph_t *g = vk->capturing_graph;
  vk->capturing_graph = NULL;
  if (!g) return -1;
  if (vk->p_EndCommandBuffer(g->cmd) != VK_SUCCESS) {
    vk->p_FreeCommandBuffers(vk->dev, vk->cmd_pool, 1, &g->cmd);
    vk->p_DestroyDescriptorPool(vk->dev, g->dpool, NULL);
    free(g->dsets); free(g);
    return -1;
  }
  out_graph->graph = g;
  out_graph->exec  = NULL;
  out_graph->valid = 1;
  return 0;
}

int ec_p_vk_graph_replay(ec_p_ctx_t *ctx, const ec_p_graph_t *g_handle) {
  if (!ctx || !ctx->hal_ctx || !g_handle || !g_handle->valid || !g_handle->graph) return -1;
  ec_p_vk_state_t *vk = (ec_p_vk_state_t *)ctx->hal_ctx;
  const pvk_graph_t *g = (const pvk_graph_t *)g_handle->graph;
  if (pvk_flush(vk) != 0) return -1;
  VkSubmitInfo si = {0};
  si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  si.commandBufferCount = 1;
  si.pCommandBuffers = &g->cmd;
  if (vk->p_QueueSubmit(vk->queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS) return -1;
  vk->queue_dirty = 1;
  return 0;
}

void ec_p_vk_graph_free(ec_p_graph_t *g_handle) {
  if (!g_handle || !g_handle->graph) return;
  pvk_graph_t *g = (pvk_graph_t *)g_handle->graph;
  ec_p_vk_state_t *vk = g->owner;
  if (vk && vk->dev) {
    vk->p_QueueWaitIdle(vk->queue);
    if (g->cmd) vk->p_FreeCommandBuffers(vk->dev, vk->cmd_pool, 1, &g->cmd);
    if (g->dpool) vk->p_DestroyDescriptorPool(vk->dev, g->dpool, NULL);
  }
  free(g->dsets);
  free(g);
  g_handle->graph = NULL;
  g_handle->exec  = NULL;
  g_handle->valid = 0;
}

// ---------------------------------------------------------------------------
// 3. Perception Operator Dispatch Wrappers
// ---------------------------------------------------------------------------

int ec_p_vk_linear(
    ec_p_ctx_t *ctx,
    const float *X, const ec_p_weight_t *W, const ec_p_weight_t *bias, const float *res,
    float *Y, int M, int N, int K, ec_p_act_t act) {
  if (!ctx || !ctx->hal_ctx || !W || !W->dev_ptr) return -1;
  ec_p_vk_state_t *vk = (ec_p_vk_state_t *)ctx->hal_ctx;
  pvk_pc_t pc = {0};
  pc.p0 = (uint32_t)M;
  pc.p1 = (uint32_t)N;
  pc.p2 = (uint32_t)K;
  pc.p3 = (uint32_t)act;
  pc.p4 = (uint32_t)W->dtype;
  pc.p5 = (uint32_t)(W->dev_scale ? W->n_scale : 0u);
  pc.p6 = (bias && bias->dev_ptr) ? 1u : 0u;
  pc.p7 = (bias && bias->dev_ptr) ? (uint32_t)bias->dtype : 0u;
  pc.p8 = res ? 1u : 0u;
  pc.f0 = W->scalar_scale;

  // Tier-1 Hardware TensorCore VK_KHR_cooperative_matrix fast path (F16 / BF16 / INT8)
  if (ctx->tier == EC_P_TIER_FAST && M >= 16 && N >= 16 && vk->coop_scratch) {
    VkBuffer wb = VK_NULL_HANDLE;
    size_t wbo = 0;
    if (pvk_resolve_bytes(vk, W->dev_ptr, &wb, &wbo) == 0 && (wbo & 15u) == 0u) {
      uint32_t gx = (uint32_t)((N + 63) / 64);
      uint32_t gy = (uint32_t)((M + 63) / 64);
      if (W->dtype == EC_DTYPE_F16 && vk->has_coop_f16 && (K & 7) == 0 &&
          (size_t)M * (size_t)K * 2u <= vk->coop_scratch_bytes) {
        uint32_t npairs = (uint32_t)(((size_t)M * (size_t)K) >> 1);
        const void *cp[8] = { X, NULL, NULL, NULL, NULL, NULL, NULL, vk->coop_scratch };
        pvk_pc_t cpc = {0};
        cpc.p0 = npairs;
        if (pvk_dispatch(vk, PVK_PIPE_CAST_X_F16, cp, &cpc, (npairs + 255u) / 256u, 1u, 1u) != 0) return -1;
        const void *gp[8] = {
          vk->coop_scratch, W->dev_ptr, W->dev_scale,
          (bias && bias->dev_ptr) ? bias->dev_ptr : NULL, res, NULL, NULL, Y
        };
        return pvk_dispatch(vk, PVK_PIPE_COOP_GEMM_F16, gp, &pc, gx, gy, 1u);
      }
      if (W->dtype == EC_DTYPE_BF16 && vk->has_coop_bf16 && (K & 7) == 0 &&
          (size_t)M * (size_t)K * 2u <= vk->coop_scratch_bytes) {
        uint32_t npairs = (uint32_t)(((size_t)M * (size_t)K) >> 1);
        const void *cp[8] = { X, NULL, NULL, NULL, NULL, NULL, NULL, vk->coop_scratch };
        pvk_pc_t cpc = {0};
        cpc.p0 = npairs;
        if (pvk_dispatch(vk, PVK_PIPE_CAST_X_BF16, cp, &cpc, (npairs + 255u) / 256u, 1u, 1u) != 0) return -1;
        const void *gp[8] = {
          vk->coop_scratch, W->dev_ptr, W->dev_scale,
          (bias && bias->dev_ptr) ? bias->dev_ptr : NULL, res, NULL, NULL, Y
        };
        return pvk_dispatch(vk, PVK_PIPE_COOP_GEMM_BF16, gp, &pc, gx, gy, 1u);
      }
      if (W->dtype == EC_DTYPE_I8 && vk->has_coop_i8 && (K & 15) == 0) {
        size_t xi8_bytes = ((size_t)M * (size_t)K + 255u) & ~(size_t)255u;
        size_t need = xi8_bytes + (size_t)M * sizeof(float);
        if (need <= vk->coop_scratch_bytes) {
          void *x_i8 = vk->coop_scratch;
          void *x_sc = (uint8_t *)vk->coop_scratch + xi8_bytes;
          const void *qp[8] = { X, NULL, NULL, NULL, NULL, NULL, x_sc, x_i8 };
          pvk_pc_t qpc = {0};
          qpc.p0 = (uint32_t)M;
          qpc.p1 = (uint32_t)K;
          if (pvk_dispatch(vk, PVK_PIPE_QUANT_X_I8, qp, &qpc, (uint32_t)M, 1u, 1u) != 0) return -1;
          const void *gp[8] = {
            x_i8, W->dev_ptr, W->dev_scale,
            (bias && bias->dev_ptr) ? bias->dev_ptr : NULL, res, x_sc, NULL, Y
          };
          return pvk_dispatch(vk, PVK_PIPE_COOP_GEMM_I8, gp, &pc, gx, gy, 1u);
        }
      }
      if (W->dtype == EC_DTYPE_Q4_K && vk->has_coop_w4a8 && (K & 15) == 0) {
        size_t xi8_bytes = ((size_t)M * (size_t)K + 255u) & ~(size_t)255u;
        size_t need = xi8_bytes + (size_t)M * sizeof(float);
        if (need <= vk->coop_scratch_bytes) {
          void *x_i8 = vk->coop_scratch;
          void *x_sc = (uint8_t *)vk->coop_scratch + xi8_bytes;
          const void *qp[8] = { X, NULL, NULL, NULL, NULL, NULL, x_sc, x_i8 };
          pvk_pc_t qpc = {0};
          qpc.p0 = (uint32_t)M;
          qpc.p1 = (uint32_t)K;
          if (pvk_dispatch(vk, PVK_PIPE_QUANT_X_I8, qp, &qpc, (uint32_t)M, 1u, 1u) != 0) return -1;
          const void *gp[8] = {
            x_i8, W->dev_ptr, W->dev_scale,
            (bias && bias->dev_ptr) ? bias->dev_ptr : NULL, res, x_sc, NULL, Y
          };
          return pvk_dispatch(vk, PVK_PIPE_COOP_GEMM_W4A8, gp, &pc, gx, gy, 1u);
        }
      }
    }
  }

  const void *ptrs[8] = {
    X, W->dev_ptr, W->dev_scale,
    (bias && bias->dev_ptr) ? bias->dev_ptr : NULL,
    res, NULL, NULL, Y
  };
  return pvk_dispatch(vk, PVK_PIPE_LINEAR_64, ptrs, &pc,
                      (uint32_t)((N + 63) / 64), (uint32_t)((M + 63) / 64), 1u);
}

int ec_p_vk_conv2d(
    ec_p_ctx_t *ctx,
    const float *X, const ec_p_weight_t *W, const ec_p_weight_t *bias, const float *res,
    float *Y, int C_in, int H_in, int W_in,
    int C_out, int kH, int kW, int stride_h, int stride_w,
    int pad_h, int pad_w, int dil_h, int dil_w, int groups, ec_p_act_t act) {
  if (!ctx || !ctx->hal_ctx || !W || !W->dev_ptr) return -1;
  ec_p_vk_state_t *vk = (ec_p_vk_state_t *)ctx->hal_ctx;
  int H_out = (H_in + 2 * pad_h - dil_h * (kH - 1) - 1) / stride_h + 1;
  int W_out = (W_in + 2 * pad_w - dil_w * (kW - 1) - 1) / stride_w + 1;
  const void *ptrs[8] = {
    X, W->dev_ptr, W->dev_scale,
    (bias && bias->dev_ptr) ? bias->dev_ptr : NULL,
    res, NULL, NULL, Y
  };
  pvk_pc_t pc = {0};
  pc.p0 = (uint32_t)C_in;  pc.p1 = (uint32_t)H_in;  pc.p2 = (uint32_t)W_in;
  pc.p3 = (uint32_t)C_out; pc.p4 = (uint32_t)H_out; pc.p5 = (uint32_t)W_out;
  pc.p6 = ((uint32_t)kH & 0xffu) | (((uint32_t)kW & 0xffu) << 8) |
          (((uint32_t)stride_h & 0xffu) << 16) | (((uint32_t)stride_w & 0xffu) << 24);
  pc.p7 = ((uint32_t)pad_h & 0xffu) | (((uint32_t)pad_w & 0xffu) << 8) |
          (((uint32_t)dil_h & 0xffu) << 16) | (((uint32_t)dil_w & 0xffu) << 24);
  pc.p8 = (uint32_t)groups;
  uint32_t has_b   = (bias && bias->dev_ptr) ? 1u : 0u;
  uint32_t has_res = res ? 1u : 0u;
  uint32_t b_dt    = has_b ? (uint32_t)bias->dtype : 0u;
  pc.p9 = ((uint32_t)act & 0xfu) | (((uint32_t)W->dtype & 0xfu) << 4) |
          ((b_dt & 0xfu) << 8) | (has_b << 12) | (has_res << 13);
  pc.p10 = (uint32_t)(W->dev_scale ? W->n_scale : 0u);
  pc.f0  = W->scalar_scale;

  int64_t ops = (int64_t)C_out * (int64_t)H_out * (int64_t)W_out *
                (int64_t)(C_in / groups) * (int64_t)kH * (int64_t)kW;
  if (ctx->tier == EC_P_TIER_FAST && vk->has_coop_conv && groups == 1 && ops >= 65536LL) {
    uint32_t M_sp = (uint32_t)((size_t)H_out * (size_t)W_out);
    return pvk_dispatch(vk, PVK_PIPE_COOP_CONV2D_F16, ptrs, &pc,
                        (uint32_t)((C_out + 63) / 64), (M_sp + 63u) / 64u, 1u);
  }
  size_t tot = (size_t)C_out * (size_t)H_out * (size_t)W_out;
  return pvk_dispatch(vk, PVK_PIPE_CONV2D, ptrs, &pc, (uint32_t)((tot + 255u) / 256u), 1u, 1u);
}

int ec_p_vk_conv_transpose2d(
    ec_p_ctx_t *ctx,
    const float *X, const ec_p_weight_t *W, const ec_p_weight_t *bias,
    float *Y, int C_in, int H_in, int W_in,
    int C_out, int kH, int kW, int stride_h, int stride_w,
    int pad_h, int pad_w, ec_p_act_t act) {
  if (!ctx || !ctx->hal_ctx || !W || !W->dev_ptr) return -1;
  ec_p_vk_state_t *vk = (ec_p_vk_state_t *)ctx->hal_ctx;
  int H_out = (H_in - 1) * stride_h - 2 * pad_h + kH;
  int W_out = (W_in - 1) * stride_w - 2 * pad_w + kW;
  const void *ptrs[8] = {
    X, W->dev_ptr, W->dev_scale,
    (bias && bias->dev_ptr) ? bias->dev_ptr : NULL,
    NULL, NULL, NULL, Y
  };
  pvk_pc_t pc = {0};
  pc.p0 = (uint32_t)C_in;  pc.p1 = (uint32_t)H_in;  pc.p2 = (uint32_t)W_in;
  pc.p3 = (uint32_t)C_out; pc.p4 = (uint32_t)H_out; pc.p5 = (uint32_t)W_out;
  pc.p6 = ((uint32_t)kH & 0xffu) | (((uint32_t)kW & 0xffu) << 8) |
          (((uint32_t)stride_h & 0xffu) << 16) | (((uint32_t)stride_w & 0xffu) << 24);
  pc.p7 = ((uint32_t)pad_h & 0xffu) | (((uint32_t)pad_w & 0xffu) << 8);
  uint32_t has_b = (bias && bias->dev_ptr) ? 1u : 0u;
  uint32_t b_dt  = has_b ? (uint32_t)bias->dtype : 0u;
  pc.p9 = ((uint32_t)act & 0xfu) | (((uint32_t)W->dtype & 0xfu) << 4) |
          ((b_dt & 0xfu) << 8) | (has_b << 12);
  pc.p10 = (uint32_t)(W->dev_scale ? W->n_scale : 0u);
  pc.f0  = W->scalar_scale;
  size_t tot = (size_t)C_out * (size_t)H_out * (size_t)W_out;
  return pvk_dispatch(vk, PVK_PIPE_CONV_TRANSPOSE2D, ptrs, &pc, (uint32_t)((tot + 255u) / 256u), 1u, 1u);
}

int ec_p_vk_layernorm(
    ec_p_ctx_t *ctx,
    const float *X, const ec_p_weight_t *gamma, const ec_p_weight_t *beta,
    float *Y, int M, int C, float eps) {
  if (!ctx || !ctx->hal_ctx) return -1;
  ec_p_vk_state_t *vk = (ec_p_vk_state_t *)ctx->hal_ctx;
  const void *ptrs[8] = {
    X,
    (gamma && gamma->dev_ptr) ? gamma->dev_ptr : NULL,
    (beta  && beta->dev_ptr)  ? beta->dev_ptr  : NULL,
    NULL, NULL, NULL, NULL, Y
  };
  pvk_pc_t pc = {0};
  pc.p0 = (uint32_t)M;
  pc.p1 = (uint32_t)C;
  pc.p2 = (gamma && gamma->dev_ptr) ? 1u : 0u;
  pc.p3 = (gamma && gamma->dev_ptr) ? (uint32_t)gamma->dtype : 0u;
  pc.p4 = (beta  && beta->dev_ptr)  ? 1u : 0u;
  pc.p5 = (beta  && beta->dev_ptr)  ? (uint32_t)beta->dtype : 0u;
  pc.f0 = eps;
  return pvk_dispatch(vk, PVK_PIPE_LAYERNORM, ptrs, &pc, (uint32_t)M, 1u, 1u);
}

int ec_p_vk_rmsnorm(
    ec_p_ctx_t *ctx, const float *X, const ec_p_weight_t *gamma, float *Y, int M, int C, float eps) {
  if (!ctx || !ctx->hal_ctx) return -1;
  ec_p_vk_state_t *vk = (ec_p_vk_state_t *)ctx->hal_ctx;
  const void *ptrs[8] = {
    X, (gamma && gamma->dev_ptr) ? gamma->dev_ptr : NULL,
    NULL, NULL, NULL, NULL, NULL, Y
  };
  pvk_pc_t pc = {0};
  pc.p0 = (uint32_t)M; pc.p1 = (uint32_t)C;
  pc.p2 = (gamma && gamma->dev_ptr) ? 1u : 0u;
  pc.p3 = (gamma && gamma->dev_ptr) ? (uint32_t)gamma->dtype : 0u;
  pc.f0 = eps;
  return pvk_dispatch(vk, PVK_PIPE_RMSNORM, ptrs, &pc, (uint32_t)M, 1u, 1u);
}

int ec_p_vk_groupnorm(
    ec_p_ctx_t *ctx,
    const float *X, const ec_p_weight_t *gamma, const ec_p_weight_t *beta,
    float *Y, int C, int H, int W, int num_groups, float eps, ec_p_act_t act) {
  if (!ctx || !ctx->hal_ctx) return -1;
  ec_p_vk_state_t *vk = (ec_p_vk_state_t *)ctx->hal_ctx;
  const void *ptrs[8] = {
    X,
    (gamma && gamma->dev_ptr) ? gamma->dev_ptr : NULL,
    (beta  && beta->dev_ptr)  ? beta->dev_ptr  : NULL,
    NULL, NULL, NULL, NULL, Y
  };
  pvk_pc_t pc = {0};
  pc.p0 = (uint32_t)C; pc.p1 = (uint32_t)H; pc.p2 = (uint32_t)W; pc.p3 = (uint32_t)num_groups;
  pc.p4 = (gamma && gamma->dev_ptr) ? 1u : 0u;
  pc.p5 = (gamma && gamma->dev_ptr) ? (uint32_t)gamma->dtype : 0u;
  pc.p6 = (beta  && beta->dev_ptr)  ? 1u : 0u;
  pc.p7 = (beta  && beta->dev_ptr)  ? (uint32_t)beta->dtype : 0u;
  pc.p8 = (uint32_t)act;
  pc.f0 = eps;
  return pvk_dispatch(vk, PVK_PIPE_GROUPNORM, ptrs, &pc, (uint32_t)num_groups, 1u, 1u);
}

int ec_p_vk_add(ec_p_ctx_t *ctx, const float *A, const float *B, float *Y, size_t n) {
  ec_p_vk_state_t *vk = (ec_p_vk_state_t *)ctx->hal_ctx;
  const void *ptrs[8] = { A, B, NULL, NULL, NULL, NULL, NULL, Y };
  pvk_pc_t pc = {0};
  pc.p0 = 0u; pc.p1 = (uint32_t)n;
  return pvk_dispatch(vk, PVK_PIPE_ELEMWISE, ptrs, &pc, (uint32_t)((n + 255u) / 256u), 1u, 1u);
}

int ec_p_vk_add_scaled(ec_p_ctx_t *ctx, const float *A, float alpha, const float *B, float beta, float *Y, size_t n) {
  ec_p_vk_state_t *vk = (ec_p_vk_state_t *)ctx->hal_ctx;
  const void *ptrs[8] = { A, B, NULL, NULL, NULL, NULL, NULL, Y };
  pvk_pc_t pc = {0};
  pc.p0 = 1u; pc.p1 = (uint32_t)n; pc.f0 = alpha; pc.f1 = beta;
  return pvk_dispatch(vk, PVK_PIPE_ELEMWISE, ptrs, &pc, (uint32_t)((n + 255u) / 256u), 1u, 1u);
}

int ec_p_vk_act_inplace(ec_p_ctx_t *ctx, float *X, size_t n, ec_p_act_t act) {
  ec_p_vk_state_t *vk = (ec_p_vk_state_t *)ctx->hal_ctx;
  const void *ptrs[8] = { NULL, NULL, NULL, NULL, NULL, NULL, NULL, X };
  pvk_pc_t pc = {0};
  pc.p0 = 2u; pc.p1 = (uint32_t)n; pc.p2 = (uint32_t)act;
  return pvk_dispatch(vk, PVK_PIPE_ELEMWISE, ptrs, &pc, (uint32_t)((n + 255u) / 256u), 1u, 1u);
}

int ec_p_vk_chw_to_hwc(ec_p_ctx_t *ctx, const float *X, float *Y, int C, int H, int W) {
  ec_p_vk_state_t *vk = (ec_p_vk_state_t *)ctx->hal_ctx;
  size_t hw = (size_t)H * (size_t)W, tot = (size_t)C * hw;
  const void *ptrs[8] = { X, NULL, NULL, NULL, NULL, NULL, NULL, Y };
  pvk_pc_t pc = {0};
  pc.p0 = 3u; pc.p1 = (uint32_t)tot; pc.p2 = (uint32_t)C; pc.p3 = (uint32_t)hw;
  return pvk_dispatch(vk, PVK_PIPE_ELEMWISE, ptrs, &pc, (uint32_t)((tot + 255u) / 256u), 1u, 1u);
}

int ec_p_vk_hwc_to_chw(ec_p_ctx_t *ctx, const float *X, float *Y, int C, int H, int W) {
  ec_p_vk_state_t *vk = (ec_p_vk_state_t *)ctx->hal_ctx;
  size_t hw = (size_t)H * (size_t)W, tot = (size_t)C * hw;
  const void *ptrs[8] = { X, NULL, NULL, NULL, NULL, NULL, NULL, Y };
  pvk_pc_t pc = {0};
  pc.p0 = 4u; pc.p1 = (uint32_t)tot; pc.p2 = (uint32_t)C; pc.p3 = (uint32_t)hw;
  return pvk_dispatch(vk, PVK_PIPE_ELEMWISE, ptrs, &pc, (uint32_t)((tot + 255u) / 256u), 1u, 1u);
}

int ec_p_vk_concat_c(ec_p_ctx_t *ctx, const float *A, int Ca, const float *B, int Cb, float *Y, int H, int W) {
  ec_p_vk_state_t *vk = (ec_p_vk_state_t *)ctx->hal_ctx;
  size_t hw = (size_t)H * (size_t)W;
  size_t na = (size_t)Ca * hw, tot = (size_t)(Ca + Cb) * hw;
  const void *ptrs[8] = { A, B, NULL, NULL, NULL, NULL, NULL, Y };
  pvk_pc_t pc = {0};
  pc.p0 = 5u; pc.p1 = (uint32_t)tot; pc.p2 = (uint32_t)na;
  return pvk_dispatch(vk, PVK_PIPE_ELEMWISE, ptrs, &pc, (uint32_t)((tot + 255u) / 256u), 1u, 1u);
}

int ec_p_vk_bilinear_resize(
    ec_p_ctx_t *ctx, const float *X, float *Y,
    int C, int H_in, int W_in, int H_out, int W_out, int align_corners) {
  ec_p_vk_state_t *vk = (ec_p_vk_state_t *)ctx->hal_ctx;
  size_t tot = (size_t)C * (size_t)H_out * (size_t)W_out;
  const void *ptrs[8] = { X, NULL, NULL, NULL, NULL, NULL, NULL, Y };
  pvk_pc_t pc = {0};
  pc.p0 = 0u; pc.p1 = (uint32_t)C; pc.p2 = (uint32_t)H_in; pc.p3 = (uint32_t)W_in;
  pc.p4 = (uint32_t)H_out; pc.p5 = (uint32_t)W_out; pc.p6 = (uint32_t)(align_corners ? 1u : 0u);
  return pvk_dispatch(vk, PVK_PIPE_SPATIAL, ptrs, &pc, (uint32_t)((tot + 255u) / 256u), 1u, 1u);
}

int ec_p_vk_maxpool2d(
    ec_p_ctx_t *ctx, const float *X, float *Y, int C, int H, int W, int k, int stride, int pad) {
  ec_p_vk_state_t *vk = (ec_p_vk_state_t *)ctx->hal_ctx;
  int H_out = (H + 2 * pad - k) / stride + 1;
  int W_out = (W + 2 * pad - k) / stride + 1;
  size_t tot = (size_t)C * (size_t)H_out * (size_t)W_out;
  const void *ptrs[8] = { X, NULL, NULL, NULL, NULL, NULL, NULL, Y };
  pvk_pc_t pc = {0};
  pc.p0 = 1u; pc.p1 = (uint32_t)C; pc.p2 = (uint32_t)H; pc.p3 = (uint32_t)W;
  pc.p4 = (uint32_t)H_out; pc.p5 = (uint32_t)W_out; pc.p6 = (uint32_t)k;
  pc.p7 = (uint32_t)stride; pc.p8 = (uint32_t)pad;
  return pvk_dispatch(vk, PVK_PIPE_SPATIAL, ptrs, &pc, (uint32_t)((tot + 255u) / 256u), 1u, 1u);
}

int ec_p_vk_window_partition(
    ec_p_ctx_t *ctx, const float *X, float *W_out, int H, int W, int Hp, int Wp, int C, int win) {
  ec_p_vk_state_t *vk = (ec_p_vk_state_t *)ctx->hal_ctx;
  size_t tot = (size_t)Hp * (size_t)Wp * (size_t)C;
  const void *ptrs[8] = { X, NULL, NULL, NULL, NULL, NULL, NULL, W_out };
  pvk_pc_t pc = {0};
  pc.p0 = 2u; pc.p1 = (uint32_t)H; pc.p2 = (uint32_t)W; pc.p3 = (uint32_t)Hp;
  pc.p4 = (uint32_t)Wp; pc.p5 = (uint32_t)C; pc.p6 = (uint32_t)win;
  return pvk_dispatch(vk, PVK_PIPE_SPATIAL, ptrs, &pc, (uint32_t)((tot + 255u) / 256u), 1u, 1u);
}

int ec_p_vk_window_unpartition(
    ec_p_ctx_t *ctx, const float *W_in, float *Y, int H, int W, int Hp, int Wp, int C, int win) {
  ec_p_vk_state_t *vk = (ec_p_vk_state_t *)ctx->hal_ctx;
  size_t tot = (size_t)H * (size_t)W * (size_t)C;
  const void *ptrs[8] = { W_in, NULL, NULL, NULL, NULL, NULL, NULL, Y };
  pvk_pc_t pc = {0};
  pc.p0 = 3u; pc.p1 = (uint32_t)H; pc.p2 = (uint32_t)W; pc.p3 = (uint32_t)Hp;
  pc.p4 = (uint32_t)Wp; pc.p5 = (uint32_t)C; pc.p6 = (uint32_t)win;
  return pvk_dispatch(vk, PVK_PIPE_SPATIAL, ptrs, &pc, (uint32_t)((tot + 255u) / 256u), 1u, 1u);
}

int ec_p_vk_rope_2d(
    ec_p_ctx_t *ctx, float *Q, float *K,
    int batch, int H_grid, int W_grid, int n_heads, int head_dim, float theta_base) {
  ec_p_vk_state_t *vk = (ec_p_vk_state_t *)ctx->hal_ctx;
  size_t tot = (size_t)batch * (size_t)(H_grid * W_grid) * (size_t)n_heads * (size_t)(head_dim / 4);
  const void *ptrs[8] = { NULL, NULL, NULL, NULL, NULL, Q, K, NULL };
  pvk_pc_t pc = {0};
  pc.p0 = 0u; pc.p1 = (uint32_t)batch; pc.p2 = (uint32_t)H_grid; pc.p3 = (uint32_t)W_grid;
  pc.p4 = (uint32_t)n_heads; pc.p5 = (uint32_t)head_dim; pc.p6 = K ? 1u : 0u; pc.f0 = theta_base;
  return pvk_dispatch(vk, PVK_PIPE_ROPE_QKV, ptrs, &pc, (uint32_t)((tot + 255u) / 256u), 1u, 1u);
}

int ec_p_vk_split_qkv_rope_2d(
    ec_p_ctx_t *ctx, const float *QKV, float *Q, float *K, float *V,
    int batch, int H_grid, int W_grid, int n_heads, int head_dim,
    int apply_rope, float theta_base) {
  ec_p_vk_state_t *vk = (ec_p_vk_state_t *)ctx->hal_ctx;
  const void *ptrs[8] = { QKV, NULL, NULL, NULL, NULL, Q, K, V };
  pvk_pc_t pc = {0};
  pc.p0 = apply_rope ? 2u : 1u;
  pc.p1 = (uint32_t)batch; pc.p2 = (uint32_t)H_grid; pc.p3 = (uint32_t)W_grid;
  pc.p4 = (uint32_t)n_heads; pc.p5 = (uint32_t)head_dim; pc.p6 = 1u; pc.f0 = theta_base;
  size_t tot = apply_rope
      ? ((size_t)batch * (size_t)(H_grid * W_grid) * (size_t)n_heads * (size_t)(head_dim / 4))
      : ((size_t)batch * (size_t)(H_grid * W_grid) * (size_t)(n_heads * head_dim));
  return pvk_dispatch(vk, PVK_PIPE_ROPE_QKV, ptrs, &pc, (uint32_t)((tot + 255u) / 256u), 1u, 1u);
}

int ec_p_vk_mha(
    ec_p_ctx_t *ctx, const float *Q, const float *K, const float *V, float *O,
    int batch, int n_q, int n_kv, int n_heads, int head_dim, float scale, int is_causal) {
  if (head_dim > 128) return -1;
  ec_p_vk_state_t *vk = (ec_p_vk_state_t *)ctx->hal_ctx;
  const void *ptrs[8] = { Q, K, V, NULL, NULL, NULL, NULL, O };
  pvk_pc_t pc = {0};
  pc.p0 = (uint32_t)batch; pc.p1 = (uint32_t)n_q; pc.p2 = (uint32_t)n_kv;
  pc.p3 = (uint32_t)n_heads; pc.p4 = (uint32_t)head_dim; pc.p5 = is_causal ? 1u : 0u;
  pc.f0 = scale;
  if (ctx->tier == EC_P_TIER_FAST && vk->has_coop_fa2 && head_dim <= 64 && n_q >= 16 && n_kv >= 16) {
    return pvk_dispatch(vk, PVK_PIPE_COOP_FA2_F16, ptrs, &pc,
                        (uint32_t)((n_q + 63) / 64), (uint32_t)(batch * n_heads), 1u);
  }
  return pvk_dispatch(vk, PVK_PIPE_FA2, ptrs, &pc,
                      (uint32_t)((n_q + 3) / 4), (uint32_t)(batch * n_heads), 1u);
}

int ec_p_vk_ms_deform_sample(
    ec_p_ctx_t *ctx,
    const float *ref_pts, const float *offsets, const float *attn_w,
    const float *const *val_levels, const int *H_levels, const int *W_levels,
    float *out, int N_q, int dim, int n_heads, int n_levels, int n_pts) {
  ec_p_vk_state_t *vk = (ec_p_vk_state_t *)ctx->hal_ctx;
  const void *ptrs[8] = {
    ref_pts, offsets, attn_w,
    (n_levels > 0) ? val_levels[0] : NULL,
    (n_levels > 1) ? val_levels[1] : NULL,
    (n_levels > 2) ? val_levels[2] : NULL,
    (n_levels > 3) ? val_levels[3] : NULL,
    out
  };
  pvk_pc_t pc = {0};
  pc.p0 = 0u; pc.p1 = (uint32_t)N_q; pc.p2 = (uint32_t)dim;
  pc.p3 = (uint32_t)n_heads; pc.p4 = (uint32_t)n_levels; pc.p5 = (uint32_t)n_pts;
  if (n_levels > 0) pc.p6 = ((uint32_t)H_levels[0] & 0xffffu) | (((uint32_t)W_levels[0] & 0xffffu) << 16);
  if (n_levels > 1) pc.p7 = ((uint32_t)H_levels[1] & 0xffffu) | (((uint32_t)W_levels[1] & 0xffffu) << 16);
  if (n_levels > 2) pc.p8 = ((uint32_t)H_levels[2] & 0xffffu) | (((uint32_t)W_levels[2] & 0xffffu) << 16);
  if (n_levels > 3) pc.p9 = ((uint32_t)H_levels[3] & 0xffffu) | (((uint32_t)W_levels[3] & 0xffffu) << 16);
  size_t tot = (size_t)N_q * (size_t)dim;
  return pvk_dispatch(vk, PVK_PIPE_DEFORM_DFL, ptrs, &pc, (uint32_t)((tot + 255u) / 256u), 1u, 1u);
}

int ec_p_vk_dfl_decode(ec_p_ctx_t *ctx, const float *dfl_logits, float *out_ltrb, int N, int reg_max) {
  ec_p_vk_state_t *vk = (ec_p_vk_state_t *)ctx->hal_ctx;
  const void *ptrs[8] = { dfl_logits, NULL, NULL, NULL, NULL, NULL, NULL, out_ltrb };
  pvk_pc_t pc = {0};
  pc.p0 = 1u; pc.p1 = (uint32_t)N; pc.p2 = (uint32_t)reg_max;
  size_t tot = (size_t)N * 4u;
  return pvk_dispatch(vk, PVK_PIPE_DEFORM_DFL, ptrs, &pc, (uint32_t)((tot + 255u) / 256u), 1u, 1u);
}

int ec_p_vk_detr_topk_select(
    ec_p_ctx_t *ctx,
    const float *enc_tok, const float *enc_cls, const float *enc_box,
    float *out_q, float *out_ref,
    int n_enc, int NC, int D, int K, float *scores_scratch) {
  if (!ctx || !ctx->hal_ctx || !scores_scratch) return -1;
  ec_p_vk_state_t *vk = (ec_p_vk_state_t *)ctx->hal_ctx;
  const void *p_max[8] = { enc_cls, NULL, NULL, NULL, NULL, NULL, NULL, scores_scratch };
  pvk_pc_t pc = {0};
  pc.p0 = 2u; pc.p1 = (uint32_t)n_enc; pc.p2 = (uint32_t)NC;
  if (pvk_dispatch(vk, PVK_PIPE_DEFORM_DFL, p_max, &pc, (uint32_t)((n_enc + 255) / 256), 1u, 1u) != 0) return -1;
  const void *p_tk[8] = { enc_tok, enc_box, NULL, NULL, NULL, scores_scratch, out_ref, out_q };
  memset(&pc, 0, sizeof pc);
  pc.p0 = 3u; pc.p1 = (uint32_t)n_enc; pc.p2 = (uint32_t)D; pc.p3 = (uint32_t)K;
  return pvk_dispatch(vk, PVK_PIPE_DEFORM_DFL, p_tk, &pc, 1u, 1u, 1u);
}
