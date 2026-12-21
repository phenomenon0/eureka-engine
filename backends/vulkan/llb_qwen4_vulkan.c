// backends/vulkan/llb_qwen4_vulkan.c — Native Cross-Vendor Vulkan 1.3 (BDA + DP4A) Qwen4-35B-A3B (`qwen4exp`) Engine
// Features:
//  - Zero descriptor sets: 100% Vulkan 1.2/1.3 Buffer Device Address (64-bit GPU pointers in <=128B push constants)
//  - Subgroup-size-agnostic SPIR-V 1.6 shaders (NVIDIA wave32, AMD RDNA wave64/32, Intel Xe, llvmpipe wave8)
//  - Hardware DP4A (`dotPacked4x8EXT`) + BM=4 weight-broadcast prefill + full `--exact` FP32 mode
//  - <=1 GiB DEVICE_LOCAL slab allocator (breaks 4 GiB storage-buffer limits cleanly across 24+ GB models)
//  - Full-VRAM single-submit VkCommandBuffer per decode token + Hybrid LFU_Decay GPU LRU Cache for <=16 GB / iGPU cards
//  - Zero-VRAM Layer-1 PLE/Engram NVMe loader shared 100% with CUDA/Metal via `host/llb_qwen4_fmt.h`
//  - Disk-backed VkPipelineCache + SYS1 `--serve` JSON-line protocol
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <vulkan/vulkan.h>
#include <ctype.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "llb_qwen4_vulkan.h"
#include "generated/llb_qwen4_vk_spv.h"
#include "../../host/llb_qwen4_fmt.h"
#include "../../host/llb_ee_dispatch_v2.h"
#include "../../tools/clef3/json.h"

// ---- Shared IQ LUTs uploaded once to GPU (11 KiB total) ---------------------
static const uint32_t kVkIQ3XXSGrid[256] = {
  0x04040404u,0x04040414u,0x04040424u,0x04040c0cu,0x04040c1cu,0x04040c3eu,0x04041404u,0x04041414u,
  0x04041c0cu,0x04042414u,0x04043e1cu,0x04043e2cu,0x040c040cu,0x040c041cu,0x040c0c04u,0x040c0c14u,
  0x040c140cu,0x040c142cu,0x040c1c04u,0x040c1c14u,0x040c240cu,0x040c2c24u,0x040c3e04u,0x04140404u,
  0x04140414u,0x04140424u,0x04140c0cu,0x04141404u,0x04141414u,0x04141c0cu,0x04141c1cu,0x04141c3eu,
  0x04142c0cu,0x04142c3eu,0x04143e2cu,0x041c040cu,0x041c043eu,0x041c0c04u,0x041c0c14u,0x041c142cu,
  0x041c3e04u,0x04240c1cu,0x04241c3eu,0x04242424u,0x04242c3eu,0x04243e1cu,0x04243e2cu,0x042c040cu,
  0x042c043eu,0x042c1c14u,0x042c2c14u,0x04341c2cu,0x04343424u,0x043e0c04u,0x043e0c24u,0x043e0c34u,
  0x043e241cu,0x043e340cu,0x0c04040cu,0x0c04041cu,0x0c040c04u,0x0c040c14u,0x0c04140cu,0x0c04141cu,
  0x0c041c04u,0x0c041c14u,0x0c041c24u,0x0c04243eu,0x0c042c04u,0x0c0c0404u,0x0c0c0414u,0x0c0c0c0cu,
  0x0c0c1404u,0x0c0c1414u,0x0c14040cu,0x0c14041cu,0x0c140c04u,0x0c140c14u,0x0c14140cu,0x0c141c04u,
  0x0c143e14u,0x0c1c0404u,0x0c1c0414u,0x0c1c1404u,0x0c1c1c0cu,0x0c1c2434u,0x0c1c3434u,0x0c24040cu,
  0x0c24042cu,0x0c242c04u,0x0c2c1404u,0x0c2c1424u,0x0c2c2434u,0x0c2c3e0cu,0x0c34042cu,0x0c3e1414u,
  0x0c3e2404u,0x14040404u,0x14040414u,0x14040c0cu,0x14040c1cu,0x14041404u,0x14041414u,0x14041434u,
  0x14041c0cu,0x14042414u,0x140c040cu,0x140c041cu,0x140c042cu,0x140c0c04u,0x140c0c14u,0x140c140cu,
  0x140c1c04u,0x140c341cu,0x140c343eu,0x140c3e04u,0x14140404u,0x14140414u,0x14140c0cu,0x14140c3eu,
  0x14141404u,0x14141414u,0x14141c3eu,0x14142404u,0x14142c2cu,0x141c040cu,0x141c0c04u,0x141c0c24u,
  0x141c3e04u,0x141c3e24u,0x14241c2cu,0x14242c1cu,0x142c041cu,0x142c143eu,0x142c240cu,0x142c3e24u,
  0x143e040cu,0x143e041cu,0x143e0c34u,0x143e242cu,0x1c04040cu,0x1c040c04u,0x1c040c14u,0x1c04140cu,
  0x1c04141cu,0x1c042c04u,0x1c04342cu,0x1c043e14u,0x1c0c0404u,0x1c0c0414u,0x1c0c1404u,0x1c0c1c0cu,
  0x1c0c2424u,0x1c0c2434u,0x1c14040cu,0x1c14041cu,0x1c140c04u,0x1c14142cu,0x1c142c14u,0x1c143e14u,
  0x1c1c0c0cu,0x1c1c1c1cu,0x1c241c04u,0x1c24243eu,0x1c243e14u,0x1c2c0404u,0x1c2c0434u,0x1c2c1414u,
  0x1c2c2c2cu,0x1c340c24u,0x1c341c34u,0x1c34341cu,0x1c3e1c1cu,0x1c3e3404u,0x24040424u,0x24040c3eu,
  0x24041c2cu,0x24041c3eu,0x24042c1cu,0x24042c3eu,0x240c3e24u,0x24141404u,0x24141c3eu,0x24142404u,
  0x24143404u,0x24143434u,0x241c043eu,0x241c242cu,0x24240424u,0x24242c0cu,0x24243424u,0x242c142cu,
  0x242c241cu,0x242c3e04u,0x243e042cu,0x243e0c04u,0x243e0c14u,0x243e1c04u,0x2c040c14u,0x2c04240cu,
  0x2c043e04u,0x2c0c0404u,0x2c0c0434u,0x2c0c1434u,0x2c0c2c2cu,0x2c140c24u,0x2c141c14u,0x2c143e14u,
  0x2c1c0414u,0x2c1c2c1cu,0x2c240c04u,0x2c24141cu,0x2c24143eu,0x2c243e14u,0x2c2c0414u,0x2c2c1c0cu,
  0x2c342c04u,0x2c3e1424u,0x2c3e2414u,0x34041424u,0x34042424u,0x34042434u,0x34043424u,0x340c140cu,
  0x340c340cu,0x34140c3eu,0x34143424u,0x341c1c04u,0x341c1c34u,0x34242424u,0x342c042cu,0x342c2c14u,
  0x34341c1cu,0x343e041cu,0x343e140cu,0x3e04041cu,0x3e04042cu,0x3e04043eu,0x3e040c04u,0x3e041c14u,
  0x3e042c14u,0x3e0c1434u,0x3e0c2404u,0x3e140c14u,0x3e14242cu,0x3e142c14u,0x3e1c0404u,0x3e1c0c2cu,
  0x3e1c1c1cu,0x3e1c3404u,0x3e24140cu,0x3e24240cu,0x3e2c0404u,0x3e2c0414u,0x3e2c1424u,0x3e341c04u,
};

static const uint32_t kVkIQ3SGrid[512] = {
  0x01010101u,0x01010103u,0x01010105u,0x0101010bu,0x0101010fu,0x01010301u,0x01010303u,0x01010305u,
  0x01010309u,0x0101030du,0x01010501u,0x01010503u,0x0101050bu,0x01010707u,0x01010901u,0x01010905u,
  0x0101090bu,0x0101090fu,0x01010b03u,0x01010b07u,0x01010d01u,0x01010d05u,0x01010f03u,0x01010f09u,
  0x01010f0fu,0x01030101u,0x01030103u,0x01030105u,0x01030109u,0x01030301u,0x01030303u,0x0103030bu,
  0x01030501u,0x01030507u,0x0103050fu,0x01030703u,0x0103070bu,0x01030909u,0x01030d03u,0x01030d0bu,
  0x01030f05u,0x01050101u,0x01050103u,0x0105010bu,0x0105010fu,0x01050301u,0x01050307u,0x0105030du,
  0x01050503u,0x0105050bu,0x01050701u,0x01050709u,0x01050905u,0x0105090bu,0x0105090fu,0x01050b03u,
  0x01050b07u,0x01050f01u,0x01050f07u,0x01070107u,0x01070303u,0x0107030bu,0x01070501u,0x01070505u,
  0x01070703u,0x01070707u,0x0107070du,0x01070909u,0x01070b01u,0x01070b05u,0x01070d0fu,0x01070f03u,
  0x01070f0bu,0x01090101u,0x01090307u,0x0109030fu,0x01090503u,0x01090509u,0x01090705u,0x01090901u,
  0x01090907u,0x01090b03u,0x01090f01u,0x010b0105u,0x010b0109u,0x010b0501u,0x010b0505u,0x010b050du,
  0x010b0707u,0x010b0903u,0x010b090bu,0x010b090fu,0x010b0d0du,0x010b0f07u,0x010d010du,0x010d0303u,
  0x010d0307u,0x010d0703u,0x010d0b05u,0x010d0f03u,0x010f0101u,0x010f0105u,0x010f0109u,0x010f0501u,
  0x010f0505u,0x010f050du,0x010f0707u,0x010f0b01u,0x010f0b09u,0x03010101u,0x03010103u,0x03010105u,
  0x03010109u,0x03010301u,0x03010303u,0x03010307u,0x0301030bu,0x0301030fu,0x03010501u,0x03010505u,
  0x03010703u,0x03010709u,0x0301070du,0x03010b09u,0x03010b0du,0x03010d03u,0x03010f05u,0x03030101u,
  0x03030103u,0x03030107u,0x0303010du,0x03030301u,0x03030309u,0x03030503u,0x03030701u,0x03030707u,
  0x03030903u,0x03030b01u,0x03030b05u,0x03030f01u,0x03030f0du,0x03050101u,0x03050305u,0x0305030bu,
  0x0305030fu,0x03050501u,0x03050509u,0x03050705u,0x03050901u,0x03050907u,0x03050b0bu,0x03050d01u,
  0x03050f05u,0x03070103u,0x03070109u,0x0307010fu,0x03070301u,0x03070307u,0x03070503u,0x0307050fu,
  0x03070701u,0x03070709u,0x03070903u,0x03070d05u,0x03070f01u,0x03090107u,0x0309010bu,0x03090305u,
  0x03090309u,0x03090703u,0x03090707u,0x03090905u,0x0309090du,0x03090b01u,0x03090b09u,0x030b0103u,
  0x030b0301u,0x030b0307u,0x030b0503u,0x030b0701u,0x030b0705u,0x030b0b03u,0x030d0501u,0x030d0509u,
  0x030d050fu,0x030d0909u,0x030d090du,0x030f0103u,0x030f0107u,0x030f0301u,0x030f0305u,0x030f0503u,
  0x030f070bu,0x030f0903u,0x030f0d05u,0x030f0f01u,0x05010101u,0x05010103u,0x05010107u,0x0501010bu,
  0x0501010fu,0x05010301u,0x05010305u,0x05010309u,0x0501030du,0x05010503u,0x05010507u,0x0501050fu,
  0x05010701u,0x05010705u,0x05010903u,0x05010907u,0x0501090bu,0x05010b01u,0x05010b05u,0x05010d0fu,
  0x05010f01u,0x05010f07u,0x05010f0bu,0x05030101u,0x05030105u,0x05030301u,0x05030307u,0x0503030fu,
  0x05030505u,0x0503050bu,0x05030703u,0x05030709u,0x05030905u,0x05030b03u,0x05050103u,0x05050109u,
  0x0505010fu,0x05050503u,0x05050507u,0x05050701u,0x0505070fu,0x05050903u,0x05050b07u,0x05050b0fu,
  0x05050f03u,0x05050f09u,0x05070101u,0x05070105u,0x0507010bu,0x05070303u,0x05070505u,0x05070509u,
  0x05070703u,0x05070707u,0x05070905u,0x05070b01u,0x05070d0du,0x05090103u,0x0509010fu,0x05090501u,
  0x05090507u,0x05090705u,0x0509070bu,0x05090903u,0x05090f05u,0x05090f0bu,0x050b0109u,0x050b0303u,
  0x050b0505u,0x050b070fu,0x050b0901u,0x050b0b07u,0x050b0f01u,0x050d0101u,0x050d0105u,0x050d010fu,
  0x050d0503u,0x050d0b0bu,0x050d0d03u,0x050f010bu,0x050f0303u,0x050f050du,0x050f0701u,0x050f0907u,
  0x050f0b01u,0x07010105u,0x07010303u,0x07010307u,0x0701030bu,0x0701030fu,0x07010505u,0x07010703u,
  0x07010707u,0x0701070bu,0x07010905u,0x07010909u,0x0701090fu,0x07010b03u,0x07010d07u,0x07010f03u,
  0x07030103u,0x07030107u,0x0703010bu,0x07030309u,0x07030503u,0x07030507u,0x07030901u,0x07030d01u,
  0x07030f05u,0x07030f0du,0x07050101u,0x07050305u,0x07050501u,0x07050705u,0x07050709u,0x07050b01u,
  0x07070103u,0x07070301u,0x07070309u,0x07070503u,0x07070507u,0x0707050fu,0x07070701u,0x07070903u,
  0x07070907u,0x0707090fu,0x07070b0bu,0x07070f07u,0x07090107u,0x07090303u,0x0709030du,0x07090505u,
  0x07090703u,0x07090b05u,0x07090d01u,0x07090d09u,0x070b0103u,0x070b0301u,0x070b0305u,0x070b050bu,
  0x070b0705u,0x070b0909u,0x070b0b0du,0x070b0f07u,0x070d030du,0x070d0903u,0x070f0103u,0x070f0107u,
  0x070f0501u,0x070f0505u,0x070f070bu,0x09010101u,0x09010109u,0x09010305u,0x09010501u,0x09010509u,
  0x0901050fu,0x09010705u,0x09010903u,0x09010b01u,0x09010f01u,0x09030105u,0x0903010fu,0x09030303u,
  0x09030307u,0x09030505u,0x09030701u,0x0903070bu,0x09030907u,0x09030b03u,0x09030b0bu,0x09050103u,
  0x09050107u,0x09050301u,0x0905030bu,0x09050503u,0x09050707u,0x09050901u,0x09050b0fu,0x09050d05u,
  0x09050f01u,0x09070109u,0x09070303u,0x09070307u,0x09070501u,0x09070505u,0x09070703u,0x0907070bu,
  0x09090101u,0x09090105u,0x09090509u,0x0909070fu,0x09090901u,0x09090f03u,0x090b010bu,0x090b010fu,
  0x090b0503u,0x090b0d05u,0x090d0307u,0x090d0709u,0x090d0d01u,0x090f0301u,0x090f030bu,0x090f0701u,
  0x090f0907u,0x090f0b03u,0x0b010105u,0x0b010301u,0x0b010309u,0x0b010505u,0x0b010901u,0x0b010909u,
  0x0b01090fu,0x0b010b05u,0x0b010d0du,0x0b010f09u,0x0b030103u,0x0b030107u,0x0b03010bu,0x0b030305u,
  0x0b030503u,0x0b030705u,0x0b030f05u,0x0b050101u,0x0b050303u,0x0b050507u,0x0b050701u,0x0b05070du,
  0x0b050b07u,0x0b070105u,0x0b07010fu,0x0b070301u,0x0b07050fu,0x0b070909u,0x0b070b03u,0x0b070d0bu,
  0x0b070f07u,0x0b090103u,0x0b090109u,0x0b090501u,0x0b090705u,0x0b09090du,0x0b0b0305u,0x0b0b050du,
  0x0b0b0b03u,0x0b0b0b07u,0x0b0d0905u,0x0b0f0105u,0x0b0f0109u,0x0b0f0505u,0x0d010303u,0x0d010307u,
  0x0d01030bu,0x0d010703u,0x0d010707u,0x0d010d01u,0x0d030101u,0x0d030501u,0x0d03050fu,0x0d030d09u,
  0x0d050305u,0x0d050709u,0x0d050905u,0x0d050b0bu,0x0d050d05u,0x0d050f01u,0x0d070101u,0x0d070309u,
  0x0d070503u,0x0d070901u,0x0d09050bu,0x0d090907u,0x0d090d05u,0x0d0b0101u,0x0d0b0107u,0x0d0b0709u,
  0x0d0b0d01u,0x0d0d010bu,0x0d0d0901u,0x0d0f0303u,0x0d0f0307u,0x0f010101u,0x0f010109u,0x0f01010fu,
  0x0f010501u,0x0f010505u,0x0f01070du,0x0f010901u,0x0f010b09u,0x0f010d05u,0x0f030105u,0x0f030303u,
  0x0f030509u,0x0f030907u,0x0f03090bu,0x0f050103u,0x0f050109u,0x0f050301u,0x0f05030du,0x0f050503u,
  0x0f050701u,0x0f050b03u,0x0f070105u,0x0f070705u,0x0f07070bu,0x0f070b07u,0x0f090103u,0x0f09010bu,
  0x0f090307u,0x0f090501u,0x0f090b01u,0x0f0b0505u,0x0f0b0905u,0x0f0d0105u,0x0f0d0703u,0x0f0f0101u,
};

// Generated deterministically at init from IQ2_S canonical 1024-entry table (matching host/llb_qwen4.cuh!)
// Wait: include exact 1024-entry kVkIQ2SGrid from host/llb_qwen4.cuh so IQ2_S is 100% bit-identical!
static const uint64_t kVkIQ2SGrid[1024] = {
#include "q4_iq2s_grid.inc"
};

#define Q4_VK_MAX_SLABS 128
#define Q4_VK_SLAB_BYTES (512ull << 20) // 512 MiB slabs for small/medium tensors; >=64 MiB gets exact-size buffer (0B waste!)
#define Q4_VK_STAGE_BYTES (64ull << 20) // 64 MiB host-visible staging buffer
#define Q4_VK_M_MAX 128                 // Prefill chunk size (keeps Vulkan scratch <180 MiB even on iGPU!)

enum {
  Q4P_QUANT_Q8_1 = 0,
  Q4P_REPACK,
  Q4P_LM_BP3,
  Q4P_LIN_Q8_GEN, Q4P_LIN_Q8_Q8_0, Q4P_LIN_Q8_Q8_SPLIT, Q4P_LIN_Q8_Q4_K, Q4P_LIN_Q8_Q5_K,
  Q4P_LIN_Q8_Q6_K, Q4P_LIN_Q8_Q6_K_SP, Q4P_LIN_Q8_IQ4_NL, Q4P_LIN_Q8_IQ2_S, Q4P_LIN_Q8_IQ4_XS, Q4P_LIN_Q8_IQ4_XS_SP,
  Q4P_LIN_F32,
  Q4P_MOE_GU_GEN, Q4P_MOE_GU_IQ4_XS, Q4P_MOE_GU_IQ4_XS_SP, Q4P_MOE_GU_Q4_K, Q4P_MOE_GU_IQ2_S,
  Q4P_MOE_DN_GEN, Q4P_MOE_DN_IQ4_XS, Q4P_MOE_DN_IQ4_XS_SP, Q4P_MOE_DN_Q4_K, Q4P_MOE_DN_Q5_K, Q4P_MOE_DN_Q6_K, Q4P_MOE_DN_IQ2_S,
  Q4P_HC_OPS, Q4P_GDN_OPS, Q4P_QSA_OPS, Q4P_RTR_ARGMAX,
  Q4P_CORE_COUNT,
  // Optional VK_KHR_cooperative_matrix FP16->FP32 16x16x16 prefill pipelines (only built when GPU supports it!)
  Q4P_CM_Q8_SPLIT = Q4P_CORE_COUNT, Q4P_CM_IQ4_XS_SP, Q4P_CM_Q4_K, Q4P_CM_Q5_K, Q4P_CM_Q6_K, Q4P_CM_Q6_K_SP,
  Q4P_COUNT
};

typedef struct {
  VkBuffer       buf;
  VkDeviceMemory mem;
  VkDeviceAddress bda;
  uint64_t       cap;
  uint64_t       used;
} Q4VkSlab;

typedef struct {
  VkBuffer       buf;
  VkDeviceMemory mem;
  VkDeviceAddress bda;
  uint64_t       bytes;
  uint32_t       ty;
  uint32_t       N, K;
} Q4VkMat;

typedef struct {
  VkDeviceAddress bda;
  VkBuffer        buf; // owning slab buffer
  uint64_t        off; // byte offset in owning slab buffer
  uint64_t        bytes;
} Q4VkAlloc;

typedef struct {
  uint64_t gate_ptr;
  uint64_t up_ptr;
  uint64_t down_ptr;
} Q4VkExpPtr;

typedef struct {
  int32_t  key;       // (layer << 16) | eid, -1 if empty
  uint32_t pin_epoch;
  uint32_t last_use;
  uint64_t up_off;
  uint64_t dn_off;
} Q4VkLruSlot;

typedef struct {
  Q4VkAlloc    pool;
  uint64_t     slot_bytes;
  int          n_slots;
  Q4VkLruSlot* meta;
  int32_t*     layer_slot; // [Q4_MAX_LAYERS * 256] -> slot or -1
  float*       score;      // LFU_Decay score
  float        decay_inv;
  uint32_t     epoch;
  uint64_t     hits, misses;
  uint64_t     pcie_bytes;
} Q4VkExpLru;

typedef struct {
  int is_recr;
  int is_ple;

  Q4VkAlloc hc_attn_norm, hc_ffn_norm;
  Q4VkMat   hc_attn_di, hc_attn_down, hc_attn_inject, hc_attn_up;
  Q4VkMat   hc_ffn_di,  hc_ffn_down,  hc_ffn_inject,  hc_ffn_up;

  Q4VkMat   ple_key, ple_value;
  Q4VkAlloc ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv1d;
  Q4VkAlloc ple_conv_hist;

  Q4VkMat   wqkv_z, wqkv, wgate, ssm_ba, ssm_beta, ssm_alpha, ssm_out;
  Q4VkAlloc ssm_conv1d, ssm_dt, ssm_a, ssm_norm;
  Q4VkAlloc gdn_S, gdn_conv_hist;

  Q4VkMat   wq, wk, wv, wo, idx_q_proj, idx_k_proj;
  Q4VkAlloc attn_q_norm, attn_k_norm, idx_q_norm, idx_k_norm;
  Q4VkAlloc kv_k, kv_v, idx_raw_cache, idx_pool_cache;

  Q4VkAlloc router_w, shexp_gate_inp;
  Q4VkMat   shexp_gate, shexp_up, shexp_down;

  // Routed experts: resident OR overflow (backed by pread + Q4VkExpLru)
  int       exps_resident;
  uint32_t  gate_ty, up_ty, down_ty;
  uint64_t  exp_gate_bytes, exp_up_bytes, exp_down_bytes;
  int       gate_fd, up_fd, down_fd;
  uint64_t  gate_off, up_off, down_off;
  Q4VkAlloc d_exp_tab; // resident Q4VkExpPtr[256]
} Q4VkLayer;

typedef struct {
  VkInstance       inst;
  VkPhysicalDevice phys;
  VkDevice         dev;
  uint32_t         qfam;
  VkQueue          queue;
  VkCommandPool    cmd_pool;
  VkCommandBuffer  cmd;
  VkCommandBuffer  cmd_m1_dense;
  VkCommandBuffer  cmd_m1_sparse;
  VkCommandBuffer  cur_cmd;
  int              cmd_m1_dense_ready;
  int              cmd_m1_sparse_ready;
  VkQueryPool      qpool;
  float            ts_period_ns;
  int              prof_enable;
  int              prof_n;
  const char*      prof_tags[1024];
  VkFence          fence;
  VkPipelineLayout layout;
  VkPipelineCache  pcache;
  VkPipeline       pipes[Q4P_COUNT];

  char             dev_name[256];
  uint32_t         api_ver;
  uint32_t         subgroup_size;
  uint64_t         vram_total;
  uint64_t         vram_budget;
  VkPhysicalDeviceMemoryProperties mem_props;
  int              has_mem_budget;
  int              has_dp4a;
  int              has_coopmat_i8;

  Q4VkSlab         slabs[Q4_VK_MAX_SLABS];
  int              n_slabs;

  // Reusable 64 MiB host-visible staging buffer (with BDA for zero-extra-VRAM GPU repacking!)
  VkBuffer         stage_buf;
  VkDeviceMemory   stage_mem;
  VkDeviceAddress  stage_bda;
  void*            stage_ptr;
  uint64_t         stage_cap;

  // Persistent small host-visible I/O buffer (mapped!)
  VkBuffer         io_buf;
  VkDeviceMemory   io_mem;
  VkDeviceAddress  io_bda;
  uint8_t*         io_ptr;
  uint64_t         io_cap;

  // LUT buffer (11 KiB)
  Q4VkAlloc        lut;

  int              cmd_open;
} Q4VkCtx;

typedef struct {
  Q4ModelMeta meta;
  Q4VkCtx     vk;
  Q4VkMat     tok_embd, output_w, out_hc_down, out_hc_up;
  Q4VkAlloc   out_hc_norm;
  Q4VkLayer   layers[Q4_MAX_LAYERS];
  Q4VkExpLru  lru;

  // Scratch allocations on GPU
  Q4VkAlloc d_ids, d_pos, d_res_hc, d_xn, d_hc_lo_inj, d_hc_lo_silu, d_hc_inj, d_hc_gate;
  Q4VkAlloc d_cur, d_x_q8, d_ple_emb, d_ple_key, d_ple_val, d_ple_gated, d_ple_normed;
  Q4VkAlloc d_qkvz, d_gdn_ba, d_gdn_beta, d_gdn_decay, d_gdn_conv, d_gdn_out, d_gdn_normed;
  Q4VkAlloc d_qsa_k, d_qsa_v, d_idx_k_raw, d_idx_q, d_idx_scores, d_idx_top_blocks;
  Q4VkAlloc d_block_out, d_router_logits, d_sh_gate, d_top_ids, d_top_w, d_moe_act, d_moe_act_q8;
  Q4VkAlloc d_sh_g, d_sh_u, d_sh_act, d_sh_act_q8, d_sh_out, d_active_exp;
  Q4VkAlloc d_logits, d_argmax_pv, d_argmax_pi, d_argmax_id, d_argmax_val;
  // Exact 3+3-bit split bit-plane Q6_K_BP3 248K LM Head auxiliary buffers (Plane H lives in output_w.bda!)
  Q4VkAlloc d_lm_bp3_lo, d_lm_bp3_erow, d_lm_tau, d_lm_tau_val, d_lm_tau_id;

  // Sub-offsets inside io_buf
  uint64_t io_off_ids;
  uint64_t io_off_pos;
  uint64_t io_off_ple;
  uint64_t io_off_top_ids;
  uint64_t io_off_active_exp;
  uint64_t io_off_argmax;

  int      pos;
  int      ctx_cap;
  int      kv_ty;
  int      exact_mode;
  int      use_dp4a;
  int      use_graph;
  int      n_resident_layers;
  int      n_overflow_layers;
  int      m_max;
  int      dump_trace;
  int32_t  ple_prev_hist[Q4_MAX_PLE_NGRAM];
} Q4VkRuntime;

static volatile sig_atomic_t g_q4_vk_cancel = 0;
static void q4_vk_on_sigusr1(int sig) { (void)sig; g_q4_vk_cancel = 1; }

static double q4_vk_now_ms(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1000.0 + t.tv_nsec * 1e-6;
}

static int q4_vk_strcasestr_has(const char* hay, const char* needle) {
  if (!hay || !needle || !*needle) return 0;
  size_t nl = strlen(needle);
  for (const char* p = hay; *p; p++) {
    size_t k = 0;
    while (k < nl && p[k] && tolower((unsigned char)p[k]) == tolower((unsigned char)needle[k])) k++;
    if (k == nl) return 1;
  }
  return 0;
}

static void q4_vk_mkdirs(const char* dir) {
  char tmp[4096];
  size_t n = strlen(dir);
  if (n == 0 || n >= sizeof tmp) return;
  memcpy(tmp, dir, n + 1);
  for (size_t k = 1; k < n; k++) {
    if (tmp[k] == '/' || tmp[k] == '\\') {
      if (k == 2 && tmp[1] == ':') continue;
      char sep = tmp[k];
      tmp[k] = 0; mkdir(tmp, 0755); tmp[k] = sep;
    }
  }
  mkdir(tmp, 0700);
}

static uint32_t q4_vk_find_mem_type(const Q4VkCtx* vk, uint32_t bits, VkMemoryPropertyFlags req, VkMemoryPropertyFlags pref) {
  for (uint32_t i = 0; i < vk->mem_props.memoryTypeCount; i++) {
    if ((bits & (1u << i)) && ((vk->mem_props.memoryTypes[i].propertyFlags & (req | pref)) == (req | pref))) return i;
  }
  for (uint32_t i = 0; i < vk->mem_props.memoryTypeCount; i++) {
    if ((bits & (1u << i)) && ((vk->mem_props.memoryTypes[i].propertyFlags & req) == req)) return i;
  }
  return UINT32_MAX;
}

static int q4_vk_create_buf(Q4VkCtx* vk, uint64_t size, VkBufferUsageFlags usage,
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
  uint32_t mt = q4_vk_find_mem_type(vk, mr.memoryTypeBits, req, pref);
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

static int q4_vk_alloc_dev(Q4VkCtx* vk, uint64_t bytes, Q4VkAlloc* out) {
  memset(out, 0, sizeof *out);
  if (bytes < 16) bytes = 16;
  uint64_t aligned = (bytes + 255ull) & ~255ull;
  // Large allocations (>= 64 MiB, e.g. per-layer expert packs, LM head, token_embd) get exact-size buffers -> ZERO slab waste!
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
  if (vk->n_slabs >= Q4_VK_MAX_SLABS) return -1;
  uint64_t slab_sz = (aligned >= (64ull << 20)) ? aligned : Q4_VK_SLAB_BYTES;
  Q4VkSlab* s = &vk->slabs[vk->n_slabs];
  VkBufferUsageFlags u = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                         VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
  if (q4_vk_create_buf(vk, slab_sz, u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &s->buf, &s->mem, &s->bda) != 0) {
    if (slab_sz > aligned && q4_vk_create_buf(vk, aligned, u, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0, &s->buf, &s->mem, &s->bda) == 0) {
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

static void q4_vk_cmd_begin(Q4VkCtx* vk) {
  if (vk->cmd_open) return;
  vk->cur_cmd = vk->cmd;
  vkResetCommandBuffer(vk->cur_cmd, 0);
  VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
  bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  vkBeginCommandBuffer(vk->cur_cmd, &bi);
  vk->cmd_open = 1;
}

static void q4_vk_barrier(Q4VkCtx* vk) {
  VkMemoryBarrier mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER };
  mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  vkCmdPipelineBarrier(vk->cur_cmd,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
      0, 1, &mb, 0, NULL, 0, NULL);
}

static int q4_vk_submit_buf_wait(Q4VkCtx* vk, VkCommandBuffer cb) {
  vkResetFences(vk->dev, 1, &vk->fence);
  VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO };
  si.commandBufferCount = 1;
  si.pCommandBuffers = &cb;
  if (vkQueueSubmit(vk->queue, 1, &si, vk->fence) != VK_SUCCESS) return -1;
  if (vkWaitForFences(vk->dev, 1, &vk->fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return -1;
  return 0;
}

static int q4_vk_submit_wait(Q4VkCtx* vk) {
  if (!vk->cmd_open) return 0;
  if (vkEndCommandBuffer(vk->cur_cmd) != VK_SUCCESS) return -1;
  vk->cmd_open = 0;
  return q4_vk_submit_buf_wait(vk, vk->cur_cmd);
}

static int q4_vk_upload_sync(Q4VkCtx* vk, const Q4VkAlloc* dst, uint64_t dst_extra_off, const void* src, uint64_t nbytes) {
  const uint8_t* p = (const uint8_t*)src;
  uint64_t done = 0;
  while (done < nbytes) {
    uint64_t ch = nbytes - done;
    if (ch > vk->stage_cap) ch = vk->stage_cap;
    memcpy(vk->stage_ptr, p + done, (size_t)ch);
    q4_vk_cmd_begin(vk);
    VkBufferCopy cp = { 0, dst->off + dst_extra_off + done, ch };
    vkCmdCopyBuffer(vk->cur_cmd, vk->stage_buf, dst->buf, 1, &cp);
    if (q4_vk_submit_wait(vk) != 0) return -1;
    done += ch;
  }
  return 0;
}

static int q4_vk_zero_sync(Q4VkCtx* vk, const Q4VkAlloc* dst) {
  q4_vk_cmd_begin(vk);
  vkCmdFillBuffer(vk->cur_cmd, dst->buf, dst->off, (dst->bytes + 3ull) & ~3ull, 0);
  return q4_vk_submit_wait(vk);
}

static void q4_vk_dispatch_nobar(Q4VkCtx* vk, int pipe_idx, const void* pc, uint32_t pc_sz, uint32_t gx, uint32_t gy, uint32_t gz) {
  if (gx == 0 || gy == 0 || gz == 0) return;
  vkCmdBindPipeline(vk->cur_cmd, VK_PIPELINE_BIND_POINT_COMPUTE, vk->pipes[pipe_idx]);
  vkCmdPushConstants(vk->cur_cmd, vk->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_sz, pc);
  vkCmdDispatch(vk->cur_cmd, gx, gy, gz);
}

static void q4_vk_dispatch(Q4VkCtx* vk, int pipe_idx, const void* pc, uint32_t pc_sz, uint32_t gx, uint32_t gy, uint32_t gz) {
  if (gx == 0 || gy == 0 || gz == 0) return;
  q4_vk_dispatch_nobar(vk, pipe_idx, pc, pc_sz, gx, gy, gz);
  q4_vk_barrier(vk);
}

static uint64_t q4_vk_query_free_vram(Q4VkCtx* vk) {
  uint64_t used = 0;
  for (int i = 0; i < vk->n_slabs; i++) used += vk->slabs[i].cap;
  uint64_t est = (vk->vram_budget > used) ? (vk->vram_budget - used) : 0;
  if (vk->has_mem_budget) {
    VkPhysicalDeviceMemoryBudgetPropertiesEXT bud = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT };
    VkPhysicalDeviceMemoryProperties2 mp2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, .pNext = &bud };
    vkGetPhysicalDeviceMemoryProperties2(vk->phys, &mp2);
    uint64_t avail = 0;
    for (uint32_t i = 0; i < mp2.memoryProperties.memoryHeapCount; i++) {
      if (mp2.memoryProperties.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
        if (bud.heapBudget[i] > bud.heapUsage[i]) avail += (bud.heapBudget[i] - bud.heapUsage[i]);
      }
    }
    if (avail > 0) return (avail > est) ? avail : est;
  }
  return est;
}

static void q4_vk_cache_path(const Q4VkCtx* vk, char* out, size_t cap) {
  char dir[3500] = {0};
  const char* ex = getenv("BEND_GPU_CACHE_DIR");
  const char* xdg = getenv("XDG_CACHE_HOME");
  const char* home = getenv("HOME");
  const char* la = getenv("LOCALAPPDATA");
  const char* td = getenv("TEMP");
  if (!td || !*td) td = getenv("TMP");
  if (ex && *ex) snprintf(dir, sizeof dir, "%s", ex);
  else if (xdg && xdg[0] == '/') snprintf(dir, sizeof dir, "%s/eureka/vulkan", xdg);
  else if (home && home[0] == '/') snprintf(dir, sizeof dir, "%s/.cache/eureka/vulkan", home);
  else if (la && *la) snprintf(dir, sizeof dir, "%s/Eureka/vulkan", la);
  else if (td && *td) snprintf(dir, sizeof dir, "%s/eureka-vulkan-cache", td);
  if (!dir[0]) { out[0] = 0; return; }
  q4_vk_mkdirs(dir);
  uint64_t h = 14695981039346656037ull;
  for (const char* p = vk->dev_name; *p; p++) h = (h ^ (uint8_t)*p) * 1099511628211ull;
  snprintf(out, cap, "%s/qwen4-vk-v4-%016llx.pcache", dir, (unsigned long long)h);
}

static int q4_vk_init(Q4VkCtx* vk, char* err, size_t err_cap) {
  memset(vk, 0, sizeof *vk);
  VkApplicationInfo ai = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO };
  ai.pApplicationName = "eureka-qwen4-vulkan";
  ai.apiVersion = VK_API_VERSION_1_3;
  VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO };
  ici.pApplicationInfo = &ai;
  if (vkCreateInstance(&ici, NULL, &vk->inst) != VK_SUCCESS) {
    snprintf(err, err_cap, "vkCreateInstance(1.3) failed"); return -1;
  }

  uint32_t ndev = 0;
  vkEnumeratePhysicalDevices(vk->inst, &ndev, NULL);
  if (ndev == 0) { snprintf(err, err_cap, "no Vulkan physical devices found"); return -1; }
  VkPhysicalDevice devs[16];
  if (ndev > 16) ndev = 16;
  vkEnumeratePhysicalDevices(vk->inst, &ndev, devs);

  const char* want = getenv("LLB_VULKAN_DEVICE");
  if (!want || !*want) want = getenv("EC_VULKAN_DEVICE");
  int best = -1, best_score = -1;
  for (uint32_t i = 0; i < ndev; i++) {
    VkPhysicalDeviceProperties p;
    vkGetPhysicalDeviceProperties(devs[i], &p);
    if (want && *want && !q4_vk_strcasestr_has(p.deviceName, want)) continue;
    int sc = (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) ? 300 :
             (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) ? 200 : 100;
    if (p.apiVersion >= VK_API_VERSION_1_3) sc += 50;
    if (sc > best_score) { best_score = sc; best = (int)i; }
  }
  if (best < 0) { snprintf(err, err_cap, "no matching Vulkan device (filter='%s')", want ? want : ""); return -1; }
  vk->phys = devs[best];

  VkPhysicalDeviceSubgroupProperties sgp = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES };
  VkPhysicalDeviceProperties2 p2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &sgp };
  vkGetPhysicalDeviceProperties2(vk->phys, &p2);
  snprintf(vk->dev_name, sizeof vk->dev_name, "%s", p2.properties.deviceName);
  vk->api_ver = p2.properties.apiVersion;
  vk->subgroup_size = sgp.subgroupSize ? sgp.subgroupSize : 32;
  vk->ts_period_ns = p2.properties.limits.timestampPeriod;
  vk->prof_enable = (getenv("LLB_VK_PROF") && atoi(getenv("LLB_VK_PROF")) != 0);
  vkGetPhysicalDeviceMemoryProperties(vk->phys, &vk->mem_props);

  for (uint32_t i = 0; i < vk->mem_props.memoryHeapCount; i++) {
    if (vk->mem_props.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
      vk->vram_total += vk->mem_props.memoryHeaps[i].size;
    }
  }
  vk->vram_budget = (vk->vram_total * 93ull) / 100ull;

  // Check optional VK_EXT_memory_budget & VK_KHR_cooperative_matrix
  int has_cm_ext = 0;
  uint32_t next = 0;
  vkEnumerateDeviceExtensionProperties(vk->phys, NULL, &next, NULL);
  VkExtensionProperties* exts = next ? (VkExtensionProperties*)malloc(next * sizeof(VkExtensionProperties)) : NULL;
  if (exts) {
    vkEnumerateDeviceExtensionProperties(vk->phys, NULL, &next, exts);
    for (uint32_t i = 0; i < next; i++) {
      if (!strcmp(exts[i].extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME)) vk->has_mem_budget = 1;
#ifdef VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME
      if (!strcmp(exts[i].extensionName, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME)) has_cm_ext = 1;
#endif
    }
    free(exts);
  }

  // Probe required Vulkan 1.2 + 1.3 features (+ optional VK_KHR_cooperative_matrix)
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
    snprintf(err, err_cap, "Vulkan device '%s' lacks bufferDeviceAddress/shaderInt64", vk->dev_name); return -1;
  }
  vk->has_dp4a = f13_q.shaderIntegerDotProduct ? 1 : 0;

#ifdef VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME
  if (has_cm_ext && cmf_q.cooperativeMatrix && vk->subgroup_size == 32u &&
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
                vk->has_coopmat_i8 = 1;
                break;
              }
            }
          }
          free(props);
        }
      }
    }
  }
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
  if (vk->qfam == UINT32_MAX) { snprintf(err, err_cap, "no compute queue family"); return -1; }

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
    .pNext = vk->has_coopmat_i8 ? &cmf : NULL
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
  if (vk->has_coopmat_i8) dev_exts[n_dev_exts++] = VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME;
#endif

  VkDeviceCreateInfo dci = { .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO };
  dci.pNext = &f2;
  dci.queueCreateInfoCount = 1;
  dci.pQueueCreateInfos = &qci;
  dci.enabledExtensionCount = n_dev_exts;
  dci.ppEnabledExtensionNames = n_dev_exts ? dev_exts : NULL;
  if (vkCreateDevice(vk->phys, &dci, NULL, &vk->dev) != VK_SUCCESS) {
    snprintf(err, err_cap, "vkCreateDevice failed on '%s'", vk->dev_name); return -1;
  }
  vkGetDeviceQueue(vk->dev, vk->qfam, 0, &vk->queue);

  VkCommandPoolCreateInfo cpci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO };
  cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
  cpci.queueFamilyIndex = vk->qfam;
  vkCreateCommandPool(vk->dev, &cpci, NULL, &vk->cmd_pool);
  VkCommandBuffer cbs[3];
  VkCommandBufferAllocateInfo cbai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO };
  cbai.commandPool = vk->cmd_pool;
  cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  cbai.commandBufferCount = 3;
  vkAllocateCommandBuffers(vk->dev, &cbai, cbs);
  vk->cmd = cbs[0];
  vk->cmd_m1_dense = cbs[1];
  vk->cmd_m1_sparse = cbs[2];
  vk->cur_cmd = vk->cmd;
  VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
  vkCreateFence(vk->dev, &fci, NULL, &vk->fence);
  if (vk->prof_enable) {
    VkQueryPoolCreateInfo qpci = { .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO };
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = 1024;
    vkCreateQueryPool(vk->dev, &qpci, NULL, &vk->qpool);
  }

  // One shared empty pipeline layout with 128-byte push constants!
  VkPushConstantRange pcr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, 128 };
  VkPipelineLayoutCreateInfo plci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO };
  plci.pushConstantRangeCount = 1;
  plci.pPushConstantRanges = &pcr;
  vkCreatePipelineLayout(vk->dev, &plci, NULL, &vk->layout);

  // Disk-backed VkPipelineCache
  char cpath[4096] = {0};
  q4_vk_cache_path(vk, cpath, sizeof cpath);
  void* cdata = NULL;
  size_t csz = 0;
  if (cpath[0]) {
    FILE* cf = fopen(cpath, "rb");
    if (cf) {
      fseek(cf, 0, SEEK_END); long l = ftell(cf); fseek(cf, 0, SEEK_SET);
      if (l > 0 && l < (64 << 20)) {
        cdata = malloc((size_t)l);
        if (cdata && fread(cdata, 1, (size_t)l, cf) == (size_t)l) csz = (size_t)l;
        else { free(cdata); cdata = NULL; }
      }
      fclose(cf);
    }
  }
  VkPipelineCacheCreateInfo pcci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO };
  pcci.initialDataSize = csz;
  pcci.pInitialData = cdata;
  vkCreatePipelineCache(vk->dev, &pcci, NULL, &vk->pcache);
  free(cdata);

  // Build all core compute pipelines (+ optional cooperative matrix pipelines when supported!)
  static const struct { const uint32_t* spv; size_t bytes; const char* name; } spvs[Q4P_COUNT] = {
    { q4_vk_spv_quant_q8_1,       sizeof q4_vk_spv_quant_q8_1,       "quant_q8_1" },
    { q4_vk_spv_repack,           sizeof q4_vk_spv_repack,           "repack" },
    { q4_vk_spv_lm_bp3,           sizeof q4_vk_spv_lm_bp3,           "lm_bp3" },
    { q4_vk_spv_lin_q8_gen,       sizeof q4_vk_spv_lin_q8_gen,       "lin_q8_gen" },
    { q4_vk_spv_lin_q8_q8_0,      sizeof q4_vk_spv_lin_q8_q8_0,      "lin_q8_q8_0" },
    { q4_vk_spv_lin_q8_q8_split,  sizeof q4_vk_spv_lin_q8_q8_split,  "lin_q8_q8_split" },
    { q4_vk_spv_lin_q8_q4_k,      sizeof q4_vk_spv_lin_q8_q4_k,      "lin_q8_q4_k" },
    { q4_vk_spv_lin_q8_q5_k,      sizeof q4_vk_spv_lin_q8_q5_k,      "lin_q8_q5_k" },
    { q4_vk_spv_lin_q8_q6_k,      sizeof q4_vk_spv_lin_q8_q6_k,      "lin_q8_q6_k" },
    { q4_vk_spv_lin_q8_q6_k_sp,   sizeof q4_vk_spv_lin_q8_q6_k_sp,   "lin_q8_q6_k_sp" },
    { q4_vk_spv_lin_q8_iq4_nl,    sizeof q4_vk_spv_lin_q8_iq4_nl,    "lin_q8_iq4_nl" },
    { q4_vk_spv_lin_q8_iq2_s,     sizeof q4_vk_spv_lin_q8_iq2_s,     "lin_q8_iq2_s" },
    { q4_vk_spv_lin_q8_iq4_xs,    sizeof q4_vk_spv_lin_q8_iq4_xs,    "lin_q8_iq4_xs" },
    { q4_vk_spv_lin_q8_iq4_xs_sp, sizeof q4_vk_spv_lin_q8_iq4_xs_sp, "lin_q8_iq4_xs_sp" },
    { q4_vk_spv_lin_f32,          sizeof q4_vk_spv_lin_f32,          "lin_f32" },
    { q4_vk_spv_moe_gu_gen,       sizeof q4_vk_spv_moe_gu_gen,       "moe_gu_gen" },
    { q4_vk_spv_moe_gu_iq4_xs,    sizeof q4_vk_spv_moe_gu_iq4_xs,    "moe_gu_iq4_xs" },
    { q4_vk_spv_moe_gu_iq4_xs_sp, sizeof q4_vk_spv_moe_gu_iq4_xs_sp, "moe_gu_iq4_xs_sp" },
    { q4_vk_spv_moe_gu_q4_k,      sizeof q4_vk_spv_moe_gu_q4_k,      "moe_gu_q4_k" },
    { q4_vk_spv_moe_gu_iq2_s,     sizeof q4_vk_spv_moe_gu_iq2_s,     "moe_gu_iq2_s" },
    { q4_vk_spv_moe_dn_gen,       sizeof q4_vk_spv_moe_dn_gen,       "moe_dn_gen" },
    { q4_vk_spv_moe_dn_iq4_xs,    sizeof q4_vk_spv_moe_dn_iq4_xs,    "moe_dn_iq4_xs" },
    { q4_vk_spv_moe_dn_iq4_xs_sp, sizeof q4_vk_spv_moe_dn_iq4_xs_sp, "moe_dn_iq4_xs_sp" },
    { q4_vk_spv_moe_dn_q4_k,      sizeof q4_vk_spv_moe_dn_q4_k,      "moe_dn_q4_k" },
    { q4_vk_spv_moe_dn_q5_k,      sizeof q4_vk_spv_moe_dn_q5_k,      "moe_dn_q5_k" },
    { q4_vk_spv_moe_dn_q6_k,      sizeof q4_vk_spv_moe_dn_q6_k,      "moe_dn_q6_k" },
    { q4_vk_spv_moe_dn_iq2_s,     sizeof q4_vk_spv_moe_dn_iq2_s,     "moe_dn_iq2_s" },
    { q4_vk_spv_hc_ops,           sizeof q4_vk_spv_hc_ops,           "hc_ops" },
    { q4_vk_spv_gdn_ops,          sizeof q4_vk_spv_gdn_ops,          "gdn_ops" },
    { q4_vk_spv_qsa_ops,          sizeof q4_vk_spv_qsa_ops,          "qsa_ops" },
    { q4_vk_spv_router_argmax,    sizeof q4_vk_spv_router_argmax,    "router_argmax" },
    { q4_vk_spv_cm_q8_split,      sizeof q4_vk_spv_cm_q8_split,      "cm_q8_split" },
    { q4_vk_spv_cm_iq4_xs_sp,     sizeof q4_vk_spv_cm_iq4_xs_sp,     "cm_iq4_xs_sp" },
    { q4_vk_spv_cm_q4_k,          sizeof q4_vk_spv_cm_q4_k,          "cm_q4_k" },
    { q4_vk_spv_cm_q5_k,          sizeof q4_vk_spv_cm_q5_k,          "cm_q5_k" },
    { q4_vk_spv_cm_q6_k,          sizeof q4_vk_spv_cm_q6_k,          "cm_q6_k" },
    { q4_vk_spv_cm_q6_k_sp,       sizeof q4_vk_spv_cm_q6_k_sp,       "cm_q6_k_sp" },
  };
  int n_pipes = vk->has_coopmat_i8 ? Q4P_COUNT : Q4P_CORE_COUNT;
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
      snprintf(slot_key, sizeof slot_key, "qwen4_vulkan_spv:%s", spvs[i].name);
      if (llb_ee_d2_load_spv(&ee_d2, slot_key, &ov_words, &ov_nwords)) {
        VkShaderModuleCreateInfo ov_smci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO };
        ov_smci.codeSize = ov_nwords * sizeof(uint32_t);
        ov_smci.pCode = ov_words;
        VkShaderModule ov_sm = VK_NULL_HANDLE;
        VkPipeline ov_pipe = VK_NULL_HANDLE;
        if (vkCreateShaderModule(vk->dev, &ov_smci, NULL, &ov_sm) == VK_SUCCESS) {
          const char* ep = llb_ee_d2_slot_entry_point(&ee_d2, slot_key);
          VkComputePipelineCreateInfo ov_cp = { .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
          ov_cp.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
          ov_cp.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
          ov_cp.stage.module = ov_sm;
          ov_cp.stage.pName = (ep && *ep) ? ep : "main";
          ov_cp.layout = vk->layout;
          if (vkCreateComputePipelines(vk->dev, vk->pcache, 1, &ov_cp, NULL, &ov_pipe) != VK_SUCCESS) {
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
      if (i >= Q4P_CORE_COUNT) { vk->has_coopmat_i8 = 0; break; }
      if (ee_d2_active) llb_ee_d2_destroy(&ee_d2);
      snprintf(err, err_cap, "vkCreateShaderModule(%s) failed", spvs[i].name); return -1;
    }
    VkComputePipelineCreateInfo cp = { .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO };
    cp.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cp.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cp.stage.module = sm;
    cp.stage.pName = "main";
    cp.layout = vk->layout;
    VkResult pr = vkCreateComputePipelines(vk->dev, vk->pcache, 1, &cp, NULL, &vk->pipes[i]);
    vkDestroyShaderModule(vk->dev, sm, NULL);
    if (pr != VK_SUCCESS) {
      if (i >= Q4P_CORE_COUNT) { vk->has_coopmat_i8 = 0; break; }
      if (ee_d2_active) llb_ee_d2_destroy(&ee_d2);
      snprintf(err, err_cap, "vkCreateComputePipelines(%s) failed (rc=%d)", spvs[i].name, (int)pr); return -1;
    }
  }
  if (ee_d2_active) llb_ee_d2_destroy(&ee_d2);
  if (cpath[0] && !csz) {
    size_t sz = 0;
    if (vkGetPipelineCacheData(vk->dev, vk->pcache, &sz, NULL) == VK_SUCCESS && sz > 0) {
      void* d = malloc(sz);
      if (d && vkGetPipelineCacheData(vk->dev, vk->pcache, &sz, d) == VK_SUCCESS) {
        FILE* cf = fopen(cpath, "wb");
        if (cf) { fwrite(d, 1, sz, cf); fclose(cf); }
      }
      free(d);
    }
  }

  // Staging (with BDA for zero-extra-VRAM GPU repacking!) + persistent I/O buffers
  vk->stage_cap = Q4_VK_STAGE_BYTES;
  if (q4_vk_create_buf(vk, vk->stage_cap,
                       VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0,
                       &vk->stage_buf, &vk->stage_mem, &vk->stage_bda) != 0) {
    snprintf(err, err_cap, "failed to allocate 64 MiB Vulkan staging buffer"); return -1;
  }
  vkMapMemory(vk->dev, vk->stage_mem, 0, vk->stage_cap, 0, &vk->stage_ptr);

  vk->io_cap = 8ull << 20;
  if (q4_vk_create_buf(vk, vk->io_cap,
                       VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0,
                       &vk->io_buf, &vk->io_mem, &vk->io_bda) != 0) {
    snprintf(err, err_cap, "failed to allocate 8 MiB Vulkan I/O buffer"); return -1;
  }
  vkMapMemory(vk->dev, vk->io_mem, 0, vk->io_cap, 0, (void**)&vk->io_ptr);

  // Upload 11 KiB IQ LUT buffer
  uint8_t lut_host[11264];
  memcpy(lut_host,        kVkIQ3XXSGrid, 1024);
  memcpy(lut_host + 1024, kVkIQ3SGrid,   2048);
  memcpy(lut_host + 3072, kVkIQ2SGrid,   8192);
  if (q4_vk_alloc_dev(vk, sizeof lut_host, &vk->lut) != 0 ||
      q4_vk_upload_sync(vk, &vk->lut, 0, lut_host, sizeof lut_host) != 0) {
    snprintf(err, err_cap, "failed to upload IQ LUT buffer"); return -1;
  }
  return 0;
}

static int q4_vk_stream_repack_rows(Q4VkRuntime* rt, int fd, uint64_t file_off,
                                    uint64_t raw_rb, uint32_t N, uint32_t K, uint32_t op,
                                    VkDeviceAddress dst0, VkDeviceAddress dst1, VkDeviceAddress dst2,
                                    const char* label, char* err, size_t err_cap) {
  uint32_t max_rows = (uint32_t)(rt->vk.stage_cap / raw_rb);
  if (max_rows == 0) { snprintf(err, err_cap, "stage_cap too small for %s", label); return -1; }
  uint32_t r = 0;
  while (r < N) {
    uint32_t ch_rows = N - r;
    if (ch_rows > max_rows) ch_rows = max_rows;
    uint64_t ch_bytes = (uint64_t)ch_rows * raw_rb;
    if (q4_pread_exact(fd, rt->vk.stage_ptr, (size_t)ch_bytes, file_off + (uint64_t)r * raw_rb) != 0) {
      snprintf(err, err_cap, "pread failed for %s", label); return -1;
    }
    q4_vk_cmd_begin(&rt->vk);
    struct {
      uint64_t src, d0, d1, d2;
      uint32_t op, N, K, dst_row_off;
    } pc = { rt->vk.stage_bda, dst0, dst1, dst2, op, ch_rows, K, r };
    q4_vk_dispatch(&rt->vk, Q4P_REPACK, &pc, sizeof pc, (ch_rows + 3u) / 4u, 1u, 1u);
    if (q4_vk_submit_wait(&rt->vk) != 0) { snprintf(err, err_cap, "repack failed for %s", label); return -1; }
    r += ch_rows;
  }
  return 0;
}

static int q4_vk_upload_mat_ex(Q4VkRuntime* rt, const char* name, Q4VkMat* out, int required, int allow_repack,
                               char* err, size_t err_cap) {
  memset(out, 0, sizeof *out);
  const Q4GgufTensor* t = q4_find_tensor(&rt->meta, name);
  if (!t) {
    if (required) { snprintf(err, err_cap, "missing tensor %s", name); return -1; }
    return 0;
  }
  uint32_t K = (uint32_t)t->ne[0];
  uint32_t N = (uint32_t)((t->nd >= 2 ? t->ne[1] : 1) * (t->nd >= 3 ? t->ne[2] : 1));
  uint32_t out_ty = t->ty;
  uint64_t alloc_bytes = t->bytes;
  int do_q6_split = (allow_repack && rt->use_dp4a && !rt->exact_mode && t->ty == Q4_TY_Q6_K && (K & 255u) == 0u && N < 32768u);
  if (do_q6_split) alloc_bytes = (uint64_t)N * (uint64_t)(K >> 8u) * 224ull;
  Q4VkAlloc a;
  if (q4_vk_alloc_dev(&rt->vk, alloc_bytes, &a) != 0) {
    snprintf(err, err_cap, "OOM VRAM allocating %s (%.1f MiB)", name, alloc_bytes / 1048576.0); return -1;
  }
  if (do_q6_split) {
    uint64_t raw_rb = q4_row_bytes(Q4_TY_Q6_K, K);
    if (q4_vk_stream_repack_rows(rt, rt->meta.fds[t->file_idx], t->abs_off, raw_rb, N, K, 3u,
                                 a.bda, 0, 0, name, err, err_cap) != 0) return -1;
    out_ty = Q4_TY_Q6_K_SPLIT;
  } else if (allow_repack && rt->use_dp4a && !rt->exact_mode && t->ty == Q4_TY_Q8_0 && (K & 255u) == 0u) {
    uint64_t raw_rb = q4_row_bytes(Q4_TY_Q8_0, K);
    if (q4_vk_stream_repack_rows(rt, rt->meta.fds[t->file_idx], t->abs_off, raw_rb, N, K, 0u,
                                 a.bda, 0, 0, name, err, err_cap) != 0) return -1;
    out_ty = Q4_TY_Q8_SPLIT;
  } else if (allow_repack && rt->use_dp4a && !rt->exact_mode && t->ty == Q4_TY_IQ4_XS && (K & 511u) == 0u) {
    uint64_t raw_rb = q4_row_bytes(Q4_TY_IQ4_XS, K);
    if (q4_vk_stream_repack_rows(rt, rt->meta.fds[t->file_idx], t->abs_off, raw_rb, N, K, 1u,
                                 a.bda, 0, 0, name, err, err_cap) != 0) return -1;
    out_ty = Q4_TY_IQ4_XS_SPLIT;
  } else {
    uint64_t done = 0;
    while (done < t->bytes) {
      uint64_t ch = t->bytes - done;
      if (ch > rt->vk.stage_cap) ch = rt->vk.stage_cap;
      if (q4_pread_exact(rt->meta.fds[t->file_idx], rt->vk.stage_ptr, (size_t)ch, t->abs_off + done) != 0) {
        snprintf(err, err_cap, "pread failed for %s", name); return -1;
      }
      q4_vk_cmd_begin(&rt->vk);
      VkBufferCopy cp = { 0, a.off + done, ch };
      vkCmdCopyBuffer(rt->vk.cur_cmd, rt->vk.stage_buf, a.buf, 1, &cp);
      if (q4_vk_submit_wait(&rt->vk) != 0) { snprintf(err, err_cap, "upload failed for %s", name); return -1; }
      done += ch;
    }
  }
  out->buf = a.buf;
  out->bda = a.bda;
  out->bytes = alloc_bytes;
  out->ty = out_ty;
  out->K = K;
  out->N = N;
  return 0;
}

static int q4_vk_upload_mat(Q4VkRuntime* rt, const char* name, Q4VkMat* out, int required, char* err, size_t err_cap) {
  return q4_vk_upload_mat_ex(rt, name, out, required, 1, err, err_cap);
}

static int q4_vk_upload_lm_bp3(Q4VkRuntime* rt, const Q4GgufTensor* t, char* err, size_t err_cap) {
  uint32_t K = (uint32_t)t->ne[0];
  uint32_t V = (uint32_t)((t->nd >= 2 ? t->ne[1] : 1) * (t->nd >= 3 ? t->ne[2] : 1));
  Q4VkAlloc hi, lo, er;
  if (q4_vk_alloc_dev(&rt->vk, (uint64_t)V * 912ull, &hi) != 0 ||
      q4_vk_alloc_dev(&rt->vk, (uint64_t)V * 768ull, &lo) != 0 ||
      q4_vk_alloc_dev(&rt->vk, (uint64_t)V * 4ull,   &er) != 0) {
    snprintf(err, err_cap, "OOM VRAM allocating Q6_K_BP3 output.weight"); return -1;
  }
  if (q4_vk_stream_repack_rows(rt, rt->meta.fds[t->file_idx], t->abs_off, 1680ull, V, K, 2u,
                               hi.bda, lo.bda, er.bda, "output.weight(BP3)", err, err_cap) != 0) return -1;
  rt->output_w.buf   = hi.buf;
  rt->output_w.bda   = hi.bda;
  rt->output_w.bytes = (uint64_t)V * 912ull;
  rt->output_w.ty    = Q4_TY_Q6_K_BP3;
  rt->output_w.K     = K;
  rt->output_w.N     = V;
  rt->d_lm_bp3_lo    = lo;
  rt->d_lm_bp3_erow  = er;
  return 0;
}

static int q4_vk_upload_f32_vec(Q4VkRuntime* rt, const char* name, Q4VkAlloc* out, int required, char* err, size_t err_cap) {
  memset(out, 0, sizeof *out);
  const Q4GgufTensor* t = q4_find_tensor(&rt->meta, name);
  if (!t) {
    if (required) { snprintf(err, err_cap, "missing vec %s", name); return -1; }
    return 0;
  }
  uint64_t n = 1;
  for (uint32_t d = 0; d < t->nd; d++) n *= t->ne[d];
  uint8_t* raw = (uint8_t*)malloc((size_t)t->bytes);
  float* f = (float*)malloc((size_t)n * 4);
  if (!raw || !f || q4_pread_exact(rt->meta.fds[t->file_idx], raw, (size_t)t->bytes, t->abs_off) != 0) {
    free(raw); free(f); snprintf(err, err_cap, "read vec %s failed", name); return -1;
  }
  if (t->ty == Q4_TY_F32) memcpy(f, raw, (size_t)n * 4);
  else if (t->ty == Q4_TY_F16) {
    const uint16_t* h = (const uint16_t*)raw;
    for (uint64_t i = 0; i < n; i++) f[i] = q4_fp16_to_f32(h[i]);
  } else if (t->ty == Q4_TY_BF16) {
    const uint16_t* h = (const uint16_t*)raw;
    for (uint64_t i = 0; i < n; i++) { uint32_t u = (uint32_t)h[i] << 16; memcpy(&f[i], &u, 4); }
  } else {
    free(raw); free(f); snprintf(err, err_cap, "unsupported vec type %u for %s", t->ty, name); return -1;
  }
  free(raw);
  if (q4_vk_alloc_dev(&rt->vk, n * 4, out) != 0 || q4_vk_upload_sync(&rt->vk, out, 0, f, n * 4) != 0) {
    free(f); snprintf(err, err_cap, "upload vec %s failed", name); return -1;
  }
  free(f);
  return 0;
}

static int q4_vk_rt_load(Q4VkRuntime* rt, const char* gguf_path, const char* ple_path,
                         int ctx_cap, int exact_mode, int resident_override, char* err, size_t err_cap) {
  memset(rt, 0, sizeof *rt);
  rt->ctx_cap = ctx_cap > 0 ? ctx_cap : 8192;
  rt->exact_mode = exact_mode;
  rt->kv_ty = exact_mode ? Q4_TY_F32 : Q4_TY_F16;
  rt->dump_trace = (getenv("LLB_Q4_TRACE") && atoi(getenv("LLB_Q4_TRACE")) != 0);
  double t0 = q4_vk_now_ms();

  if (q4_model_open(&rt->meta, gguf_path, ple_path, NULL, 128, err, err_cap) != 0) return -1;
  if (q4_vk_init(&rt->vk, err, err_cap) != 0) return -1;
  rt->use_dp4a = (!exact_mode && rt->vk.has_dp4a) ? 1 : 0;
  rt->use_graph = !(getenv("LLB_VK_NO_GRAPH") && atoi(getenv("LLB_VK_NO_GRAPH")) != 0);

  const Q4HParams* hp = &rt->meta.hp;
  int D = hp->n_embd, hc = hp->hc_count, hc_dim = hc * D, hc_lr = hp->hc_low_rank;
  int nL = hp->n_layer;

  // 1. Embeddings & Final Head (token_embd kept raw for q4_dequant_elem; output.weight repacked to Q6_K_BP3!)
  if (q4_vk_upload_mat_ex(rt, "token_embd.weight", &rt->tok_embd, 1, 0, err, err_cap)) return -1;
  const Q4GgufTensor* out_t = q4_find_tensor(&rt->meta, "output.weight");
  if (out_t) {
    int no_bp3 = (getenv("LLB_Q4_NO_BP3") && atoi(getenv("LLB_Q4_NO_BP3")) != 0);
    if (!no_bp3 && rt->use_dp4a && !rt->exact_mode && out_t->ty == Q4_TY_Q6_K &&
        out_t->ne[0] == 2048 && out_t->ne[1] >= 32768) {
      if (q4_vk_upload_lm_bp3(rt, out_t, err, err_cap)) return -1;
    } else {
      if (q4_vk_upload_mat(rt, "output.weight", &rt->output_w, 1, err, err_cap)) return -1;
    }
  } else {
    rt->output_w = rt->tok_embd;
  }
  if (q4_vk_upload_f32_vec(rt, "output_hc_norm.weight", &rt->out_hc_norm, 1, err, err_cap)) return -1;
  if (q4_vk_upload_mat(rt, "output_hc_down.weight", &rt->out_hc_down, 1, err, err_cap)) return -1;
  if (q4_vk_upload_mat(rt, "output_hc_up.weight", &rt->out_hc_up, 1, err, err_cap)) return -1;

  // 2. Non-expert trunk weights for all 40 layers
  for (int il = 0; il < nL; il++) {
    Q4VkLayer* L = &rt->layers[il];
    L->is_recr = hp->is_recr[il];
    L->is_ple = (il == hp->ple_layer && hp->ple_n_heads > 0);
    L->gate_fd = L->up_fd = L->down_fd = -1;
    char nm[96];

    snprintf(nm, sizeof nm, "blk.%d.hc_attn_norm.weight", il); if (q4_vk_upload_f32_vec(rt, nm, &L->hc_attn_norm, 1, err, err_cap)) return -1;
    snprintf(nm, sizeof nm, "blk.%d.hc_attn_down_inject.weight", il); q4_vk_upload_mat(rt, nm, &L->hc_attn_di, 0, err, err_cap);
    if (!L->hc_attn_di.bda) {
      snprintf(nm, sizeof nm, "blk.%d.hc_attn_down.weight", il); if (q4_vk_upload_mat(rt, nm, &L->hc_attn_down, 1, err, err_cap)) return -1;
      snprintf(nm, sizeof nm, "blk.%d.hc_attn_inject.weight", il); if (q4_vk_upload_mat(rt, nm, &L->hc_attn_inject, 1, err, err_cap)) return -1;
    }
    snprintf(nm, sizeof nm, "blk.%d.hc_attn_up.weight", il); if (q4_vk_upload_mat(rt, nm, &L->hc_attn_up, 1, err, err_cap)) return -1;

    snprintf(nm, sizeof nm, "blk.%d.hc_ffn_norm.weight", il); if (q4_vk_upload_f32_vec(rt, nm, &L->hc_ffn_norm, 1, err, err_cap)) return -1;
    snprintf(nm, sizeof nm, "blk.%d.hc_ffn_down_inject.weight", il); q4_vk_upload_mat(rt, nm, &L->hc_ffn_di, 0, err, err_cap);
    if (!L->hc_ffn_di.bda) {
      snprintf(nm, sizeof nm, "blk.%d.hc_ffn_down.weight", il); if (q4_vk_upload_mat(rt, nm, &L->hc_ffn_down, 1, err, err_cap)) return -1;
      snprintf(nm, sizeof nm, "blk.%d.hc_ffn_inject.weight", il); if (q4_vk_upload_mat(rt, nm, &L->hc_ffn_inject, 1, err, err_cap)) return -1;
    }
    snprintf(nm, sizeof nm, "blk.%d.hc_ffn_up.weight", il); if (q4_vk_upload_mat(rt, nm, &L->hc_ffn_up, 1, err, err_cap)) return -1;

    if (L->is_ple) {
      snprintf(nm, sizeof nm, "blk.%d.ple_key.weight", il);        if (q4_vk_upload_mat(rt, nm, &L->ple_key, 1, err, err_cap)) return -1;
      snprintf(nm, sizeof nm, "blk.%d.ple_value.weight", il);      if (q4_vk_upload_mat(rt, nm, &L->ple_value, 1, err, err_cap)) return -1;
      snprintf(nm, sizeof nm, "blk.%d.ple_norm_key.weight", il);   if (q4_vk_upload_f32_vec(rt, nm, &L->ple_norm_key, 1, err, err_cap)) return -1;
      snprintf(nm, sizeof nm, "blk.%d.ple_norm_query.weight", il); if (q4_vk_upload_f32_vec(rt, nm, &L->ple_norm_query, 1, err, err_cap)) return -1;
      snprintf(nm, sizeof nm, "blk.%d.ple_norm_conv.weight", il);  if (q4_vk_upload_f32_vec(rt, nm, &L->ple_norm_conv, 1, err, err_cap)) return -1;
      snprintf(nm, sizeof nm, "blk.%d.ple_conv1d.weight", il);     if (q4_vk_upload_f32_vec(rt, nm, &L->ple_conv1d, 1, err, err_cap)) return -1;
    }

    if (L->is_recr) {
      snprintf(nm, sizeof nm, "blk.%d.attn_qkv_gate.weight", il); q4_vk_upload_mat(rt, nm, &L->wqkv_z, 0, err, err_cap);
      if (!L->wqkv_z.bda) {
        snprintf(nm, sizeof nm, "blk.%d.attn_qkv.weight", il);  if (q4_vk_upload_mat(rt, nm, &L->wqkv, 1, err, err_cap)) return -1;
        snprintf(nm, sizeof nm, "blk.%d.attn_gate.weight", il); if (q4_vk_upload_mat(rt, nm, &L->wgate, 1, err, err_cap)) return -1;
      }
      snprintf(nm, sizeof nm, "blk.%d.ssm_beta_alpha.weight", il); q4_vk_upload_mat(rt, nm, &L->ssm_ba, 0, err, err_cap);
      if (!L->ssm_ba.bda) { snprintf(nm, sizeof nm, "blk.%d.ssm_ba.weight", il); q4_vk_upload_mat(rt, nm, &L->ssm_ba, 0, err, err_cap); }
      if (!L->ssm_ba.bda) {
        snprintf(nm, sizeof nm, "blk.%d.ssm_beta.weight", il);  if (q4_vk_upload_mat(rt, nm, &L->ssm_beta, 1, err, err_cap)) return -1;
        snprintf(nm, sizeof nm, "blk.%d.ssm_alpha.weight", il); if (q4_vk_upload_mat(rt, nm, &L->ssm_alpha, 1, err, err_cap)) return -1;
      }
      snprintf(nm, sizeof nm, "blk.%d.ssm_conv1d.weight", il); if (q4_vk_upload_f32_vec(rt, nm, &L->ssm_conv1d, 1, err, err_cap)) return -1;
      snprintf(nm, sizeof nm, "blk.%d.ssm_dt.bias", il);       if (q4_vk_upload_f32_vec(rt, nm, &L->ssm_dt, 1, err, err_cap)) return -1;
      snprintf(nm, sizeof nm, "blk.%d.ssm_a", il);             if (q4_vk_upload_f32_vec(rt, nm, &L->ssm_a, 1, err, err_cap)) return -1;
      snprintf(nm, sizeof nm, "blk.%d.ssm_norm.weight", il);   if (q4_vk_upload_f32_vec(rt, nm, &L->ssm_norm, 1, err, err_cap)) return -1;
      snprintf(nm, sizeof nm, "blk.%d.ssm_out.weight", il);    if (q4_vk_upload_mat(rt, nm, &L->ssm_out, 1, err, err_cap)) return -1;
    } else {
      snprintf(nm, sizeof nm, "blk.%d.attn_q.weight", il);         if (q4_vk_upload_mat(rt, nm, &L->wq, 1, err, err_cap)) return -1;
      snprintf(nm, sizeof nm, "blk.%d.attn_k.weight", il);         if (q4_vk_upload_mat(rt, nm, &L->wk, 1, err, err_cap)) return -1;
      snprintf(nm, sizeof nm, "blk.%d.attn_v.weight", il);         if (q4_vk_upload_mat(rt, nm, &L->wv, 1, err, err_cap)) return -1;
      snprintf(nm, sizeof nm, "blk.%d.attn_output.weight", il);    if (q4_vk_upload_mat(rt, nm, &L->wo, 1, err, err_cap)) return -1;
      snprintf(nm, sizeof nm, "blk.%d.attn_q_norm.weight", il);    if (q4_vk_upload_f32_vec(rt, nm, &L->attn_q_norm, 1, err, err_cap)) return -1;
      snprintf(nm, sizeof nm, "blk.%d.attn_k_norm.weight", il);    if (q4_vk_upload_f32_vec(rt, nm, &L->attn_k_norm, 1, err, err_cap)) return -1;
      snprintf(nm, sizeof nm, "blk.%d.indexer.q_proj.weight", il); if (q4_vk_upload_mat(rt, nm, &L->idx_q_proj, 0, err, err_cap)) return -1;
      snprintf(nm, sizeof nm, "blk.%d.indexer.k_proj.weight", il); if (q4_vk_upload_mat(rt, nm, &L->idx_k_proj, 0, err, err_cap)) return -1;
      snprintf(nm, sizeof nm, "blk.%d.indexer.q_norm.weight", il); if (q4_vk_upload_f32_vec(rt, nm, &L->idx_q_norm, 0, err, err_cap)) return -1;
      snprintf(nm, sizeof nm, "blk.%d.indexer.k_norm.weight", il); if (q4_vk_upload_f32_vec(rt, nm, &L->idx_k_norm, 0, err, err_cap)) return -1;
    }

    snprintf(nm, sizeof nm, "blk.%d.ffn_gate_inp.weight", il);       if (q4_vk_upload_f32_vec(rt, nm, &L->router_w, 1, err, err_cap)) return -1;
    snprintf(nm, sizeof nm, "blk.%d.ffn_gate_inp_shexp.weight", il); if (q4_vk_upload_f32_vec(rt, nm, &L->shexp_gate_inp, 1, err, err_cap)) return -1;
    snprintf(nm, sizeof nm, "blk.%d.ffn_gate_shexp.weight", il);     if (q4_vk_upload_mat(rt, nm, &L->shexp_gate, 1, err, err_cap)) return -1;
    snprintf(nm, sizeof nm, "blk.%d.ffn_up_shexp.weight", il);       if (q4_vk_upload_mat(rt, nm, &L->shexp_up, 1, err, err_cap)) return -1;
    snprintf(nm, sizeof nm, "blk.%d.ffn_down_shexp.weight", il);     if (q4_vk_upload_mat(rt, nm, &L->shexp_down, 1, err, err_cap)) return -1;
  }

  // 3. Allocate state caches + scratch BEFORE expert placement
  int MMAX = Q4_VK_M_MAX;
  rt->m_max = MMAX;
  size_t kv_row_b = (size_t)hp->n_head_kv * (size_t)q4_row_bytes((uint32_t)rt->kv_ty, (uint64_t)hp->head_dim);
  int kpool = hp->idx_kpool > 0 ? hp->idx_kpool : 4;
  int max_blks = rt->ctx_cap / kpool + 1;
  for (int il = 0; il < nL; il++) {
    Q4VkLayer* L = &rt->layers[il];
    if (L->is_recr) {
      if (q4_vk_alloc_dev(&rt->vk, (uint64_t)hp->ssm_dt_rank * hp->ssm_d_state * hp->ssm_d_state * 4, &L->gdn_S) ||
          q4_vk_alloc_dev(&rt->vk, 4ull * (hp->ssm_n_group * hp->ssm_d_state * 2 + hp->ssm_d_inner) * 4, &L->gdn_conv_hist)) {
        snprintf(err, err_cap, "OOM GDN state layer %d", il); return -1;
      }
      q4_vk_zero_sync(&rt->vk, &L->gdn_S);
      q4_vk_zero_sync(&rt->vk, &L->gdn_conv_hist);
    } else {
      if (q4_vk_alloc_dev(&rt->vk, (uint64_t)rt->ctx_cap * kv_row_b, &L->kv_k) ||
          q4_vk_alloc_dev(&rt->vk, (uint64_t)rt->ctx_cap * kv_row_b, &L->kv_v) ||
          q4_vk_alloc_dev(&rt->vk, (uint64_t)rt->ctx_cap * hp->idx_head_dim * 4, &L->idx_raw_cache) ||
          q4_vk_alloc_dev(&rt->vk, (uint64_t)max_blks * hp->idx_head_dim * 4, &L->idx_pool_cache)) {
        snprintf(err, err_cap, "OOM QSA KV cache layer %d", il); return -1;
      }
    }
    if (L->is_ple) {
      if (q4_vk_alloc_dev(&rt->vk, 16ull * hc_dim * 4, &L->ple_conv_hist)) { snprintf(err, err_cap, "OOM PLE hist"); return -1; }
      q4_vk_zero_sync(&rt->vk, &L->ple_conv_hist);
    }
  }

  // Scratch allocations
  #define VK_SCR(f, sz) if (q4_vk_alloc_dev(&rt->vk, (uint64_t)(sz), &rt->f) != 0) { snprintf(err, err_cap, "OOM scratch %s", #f); return -1; }
  VK_SCR(d_ids,            MMAX * 4);
  VK_SCR(d_pos,            16ull);
  VK_SCR(d_res_hc,         (uint64_t)MMAX * hc_dim * 4);
  VK_SCR(d_xn,             (uint64_t)MMAX * hc_dim * 4);
  VK_SCR(d_hc_lo_inj,      (uint64_t)MMAX * (hc_lr + hc) * 4);
  VK_SCR(d_hc_lo_silu,     (uint64_t)MMAX * hc_lr * 4);
  VK_SCR(d_hc_inj,         (uint64_t)MMAX * hc * 4);
  VK_SCR(d_hc_gate,        (uint64_t)MMAX * hc_dim * 4);
  VK_SCR(d_cur,            (uint64_t)MMAX * D * 4);
  VK_SCR(d_x_q8,           (uint64_t)MMAX * 2ull * (hc_dim / 32) * 40);
  VK_SCR(d_ple_emb,        (uint64_t)MMAX * D * 4);
  VK_SCR(d_ple_key,        (uint64_t)MMAX * hc_dim * 4);
  VK_SCR(d_ple_val,        (uint64_t)MMAX * D * 4);
  VK_SCR(d_ple_gated,      (uint64_t)MMAX * hc_dim * 4);
  VK_SCR(d_ple_normed,     (uint64_t)MMAX * hc_dim * 4);
  VK_SCR(d_qkvz,           (uint64_t)MMAX * 12288 * 4);
  VK_SCR(d_gdn_ba,         (uint64_t)MMAX * 64 * 4);
  VK_SCR(d_gdn_beta,       (uint64_t)MMAX * 32 * 4);
  VK_SCR(d_gdn_decay,      (uint64_t)MMAX * 32 * 4);
  VK_SCR(d_gdn_conv,       (uint64_t)MMAX * 8192 * 4);
  VK_SCR(d_gdn_out,        (uint64_t)MMAX * 4096 * 4);
  VK_SCR(d_gdn_normed,     (uint64_t)MMAX * 4096 * 4);
  VK_SCR(d_qsa_k,          (uint64_t)MMAX * hp->n_head_kv * hp->head_dim * 4);
  VK_SCR(d_qsa_v,          (uint64_t)MMAX * hp->n_head_kv * hp->head_dim * 4);
  VK_SCR(d_idx_k_raw,      (uint64_t)MMAX * hp->idx_head_dim * 4);
  VK_SCR(d_idx_q,          (uint64_t)MMAX * hp->idx_n_head * hp->idx_head_dim * 4);
  VK_SCR(d_idx_scores,     (uint64_t)MMAX * max_blks * 4);
  VK_SCR(d_idx_top_blocks, (uint64_t)MMAX * (hp->idx_top_k / kpool) * 4);
  VK_SCR(d_block_out,      (uint64_t)MMAX * D * 4);
  VK_SCR(d_router_logits,  (uint64_t)MMAX * 512ull * 4);
  VK_SCR(d_sh_gate,        (uint64_t)MMAX * 4);
  VK_SCR(d_top_ids,        (uint64_t)MMAX * hp->n_expert_used * 4);
  VK_SCR(d_top_w,          (uint64_t)MMAX * hp->n_expert_used * 4);
  VK_SCR(d_moe_act,        (uint64_t)MMAX * hp->n_expert_used * hp->n_ff_exp * 4);
  VK_SCR(d_moe_act_q8,     (uint64_t)MMAX * hp->n_expert_used * (hp->n_ff_exp / 32) * 40);
  VK_SCR(d_sh_g,           (uint64_t)MMAX * hp->n_ff_shexp * 4);
  VK_SCR(d_sh_u,           (uint64_t)MMAX * hp->n_ff_shexp * 4);
  VK_SCR(d_sh_act,         (uint64_t)MMAX * hp->n_ff_shexp * 4);
  VK_SCR(d_sh_act_q8,      (uint64_t)MMAX * (hp->n_ff_shexp / 32) * 40);
  VK_SCR(d_sh_out,         (uint64_t)MMAX * D * 4);
  VK_SCR(d_active_exp,     (uint64_t)MMAX * hp->n_expert_used * sizeof(Q4VkExpPtr));
  VK_SCR(d_logits,         (uint64_t)hp->n_vocab * 4);
  VK_SCR(d_argmax_pv,      512ull * 4);
  VK_SCR(d_argmax_pi,      512ull * 4);
  VK_SCR(d_argmax_id,      16ull);
  VK_SCR(d_argmax_val,     16ull);
  VK_SCR(d_lm_tau,         16ull);
  VK_SCR(d_lm_tau_val,     16ull);
  VK_SCR(d_lm_tau_id,      16ull);
  #undef VK_SCR

  // Partition persistent host-visible io_buf
  rt->io_off_ids        = 0;
  rt->io_off_pos        = 2048;
  rt->io_off_ple        = 4096;
  rt->io_off_top_ids    = rt->io_off_ple + (uint64_t)MMAX * D * 4;
  rt->io_off_active_exp = (rt->io_off_top_ids + (uint64_t)MMAX * 8 * 4 + 255ull) & ~255ull;
  rt->io_off_argmax     = (rt->io_off_active_exp + (uint64_t)MMAX * 8 * sizeof(Q4VkExpPtr) + 255ull) & ~255ull;

  // 4. Inspect routed experts & plan Optimal Full-VRAM OR Hybrid LFU_Decay GPU LRU Cache!
  uint64_t layer_exp_bytes[Q4_MAX_LAYERS] = {0};
  uint64_t max_exp_slot = 0, total_exp_bytes = 0;
  for (int il = 0; il < nL; il++) {
    Q4VkLayer* L = &rt->layers[il];
    char ng[96], nu[96], nd[96];
    snprintf(ng, sizeof ng, "blk.%d.ffn_gate_exps.weight", il);
    snprintf(nu, sizeof nu, "blk.%d.ffn_up_exps.weight", il);
    snprintf(nd, sizeof nd, "blk.%d.ffn_down_exps.weight", il);
    const Q4GgufTensor* tg = q4_find_tensor(&rt->meta, ng);
    const Q4GgufTensor* tu = q4_find_tensor(&rt->meta, nu);
    const Q4GgufTensor* td = q4_find_tensor(&rt->meta, nd);
    if (!tg || !tu || !td) { snprintf(err, err_cap, "missing routed expert tensors layer %d", il); return -1; }
    L->gate_ty = tg->ty; L->up_ty = tu->ty; L->down_ty = td->ty;
    L->gate_fd = rt->meta.fds[tg->file_idx]; L->gate_off = tg->abs_off;
    L->up_fd   = rt->meta.fds[tu->file_idx]; L->up_off   = tu->abs_off;
    L->down_fd = rt->meta.fds[td->file_idx]; L->down_off = td->abs_off;
    L->exp_gate_bytes = tg->bytes / (uint64_t)hp->n_expert;
    L->exp_up_bytes   = tu->bytes / (uint64_t)hp->n_expert;
    L->exp_down_bytes = td->bytes / (uint64_t)hp->n_expert;
    uint64_t eb = L->exp_gate_bytes + L->exp_up_bytes + L->exp_down_bytes;
    if (eb > max_exp_slot) max_exp_slot = eb;
    layer_exp_bytes[il] = tg->bytes + tu->bytes + td->bytes;
    total_exp_bytes += layer_exp_bytes[il];
  }

  uint64_t avail = q4_vk_query_free_vram(&rt->vk);
  // Reserve ~512 MiB safety headroom (or 1.5 GiB for LRU pool if not all layers fit!)
  int want_all = (resident_override < 0) ? (avail > total_exp_bytes + (512ull << 20)) : (resident_override >= nL);
  int order[Q4_MAX_LAYERS];
  for (int i = 0; i < nL; i++) order[i] = i;
  for (int i = 0; i < nL; i++) {
    for (int j = i + 1; j < nL; j++) {
      if (layer_exp_bytes[order[j]] > layer_exp_bytes[order[i]]) {
        int tmp = order[i]; order[i] = order[j]; order[j] = tmp;
      }
    }
  }

  uint64_t reserve = want_all ? (384ull << 20) : (1536ull << 20);
  if (reserve > avail / 2) reserve = avail / 3;
  uint64_t budget = (avail > reserve) ? (avail - reserve) : 0;
  uint64_t spent = 0;
  int max_res = (resident_override >= 0) ? resident_override : nL;
  for (int k = 0; k < nL; k++) {
    int il = order[k];
    Q4VkLayer* L = &rt->layers[il];
    if (rt->n_resident_layers < max_res && spent + layer_exp_bytes[il] <= budget) {
      // Pack gate + up + down into ONE exact-size DEVICE_LOCAL buffer per layer (40 allocs total, 0B slab waste!)
      uint64_t g_sz = (L->exp_gate_bytes * hp->n_expert + 255ull) & ~255ull;
      uint64_t u_sz = (L->exp_up_bytes   * hp->n_expert + 255ull) & ~255ull;
      uint64_t d_sz = (L->exp_down_bytes * hp->n_expert + 255ull) & ~255ull;
      Q4VkAlloc pack;
      if (q4_vk_alloc_dev(&rt->vk, g_sz + u_sz + d_sz, &pack) == 0) {
        struct { int fd; uint64_t off; uint64_t dst_off; uint64_t bytes; uint32_t* ty_p; uint32_t N_rows; uint32_t K_cols; } parts[3] = {
          { L->gate_fd, L->gate_off, 0,           L->exp_gate_bytes * hp->n_expert, &L->gate_ty, (uint32_t)(hp->n_expert * hp->n_ff_exp), (uint32_t)D },
          { L->up_fd,   L->up_off,   g_sz,        L->exp_up_bytes   * hp->n_expert, &L->up_ty,   (uint32_t)(hp->n_expert * hp->n_ff_exp), (uint32_t)D },
          { L->down_fd, L->down_off, g_sz + u_sz, L->exp_down_bytes * hp->n_expert, &L->down_ty, (uint32_t)(hp->n_expert * D),            (uint32_t)hp->n_ff_exp },
        };
        for (int p = 0; p < 3; p++) {
          if (rt->use_dp4a && !rt->exact_mode && *parts[p].ty_p == Q4_TY_IQ4_XS && (parts[p].K_cols & 511u) == 0u) {
            uint64_t raw_rb = q4_row_bytes(Q4_TY_IQ4_XS, parts[p].K_cols);
            if (q4_vk_stream_repack_rows(rt, parts[p].fd, parts[p].off, raw_rb, parts[p].N_rows, parts[p].K_cols, 1u,
                                         pack.bda + parts[p].dst_off, 0, 0, "resident_exps", err, err_cap) != 0) return -1;
            *parts[p].ty_p = Q4_TY_IQ4_XS_SPLIT;
          } else {
            uint64_t done = 0;
            while (done < parts[p].bytes) {
              uint64_t ch = parts[p].bytes - done;
              if (ch > rt->vk.stage_cap) ch = rt->vk.stage_cap;
              if (q4_pread_exact(parts[p].fd, rt->vk.stage_ptr, (size_t)ch, parts[p].off + done) != 0) {
                snprintf(err, err_cap, "pread resident experts layer %d failed", il); return -1;
              }
              q4_vk_cmd_begin(&rt->vk);
              VkBufferCopy cp = { 0, pack.off + parts[p].dst_off + done, ch };
              vkCmdCopyBuffer(rt->vk.cur_cmd, rt->vk.stage_buf, pack.buf, 1, &cp);
              if (q4_vk_submit_wait(&rt->vk) != 0) { snprintf(err, err_cap, "upload resident experts layer %d failed", il); return -1; }
              done += ch;
            }
          }
        }
        Q4VkExpPtr tab[256];
        for (int e = 0; e < hp->n_expert; e++) {
          tab[e].gate_ptr = pack.bda +               (uint64_t)e * L->exp_gate_bytes;
          tab[e].up_ptr   = pack.bda + g_sz        + (uint64_t)e * L->exp_up_bytes;
          tab[e].down_ptr = pack.bda + g_sz + u_sz + (uint64_t)e * L->exp_down_bytes;
        }
        if (q4_vk_alloc_dev(&rt->vk, sizeof tab, &L->d_exp_tab) != 0 ||
            q4_vk_upload_sync(&rt->vk, &L->d_exp_tab, 0, tab, sizeof tab) != 0) {
          snprintf(err, err_cap, "upload exp_tab layer %d failed", il); return -1;
        }
        L->exps_resident = 1;
        rt->n_resident_layers++;
        spent += layer_exp_bytes[il];
        continue;
      }
    }
    L->exps_resident = 0;
    rt->n_overflow_layers++;
  }

  // 5. Initialize Hybrid GPU LRU Expert Pool if any overflow layers exist
  if (rt->n_overflow_layers > 0) {
    uint64_t rem = q4_vk_query_free_vram(&rt->vk);
    uint64_t slot_b = (max_exp_slot + 255ull) & ~255ull;
    uint64_t pool_target = (rem > (512ull << 20)) ? (rem - (384ull << 20)) : (rem * 70ull / 100ull);
    if (pool_target > (2048ull << 20)) pool_target = (2048ull << 20);
    int n_slots = (int)(pool_target / slot_b);
    if (n_slots < MMAX * 8) n_slots = MMAX * 8;
    while (n_slots >= 32) {
      if (q4_vk_alloc_dev(&rt->vk, (uint64_t)n_slots * slot_b, &rt->lru.pool) == 0) break;
      n_slots = (n_slots * 3) / 4;
    }
    if (!rt->lru.pool.bda) { snprintf(err, err_cap, "OOM allocating Vulkan GPU LRU pool"); return -1; }
    rt->lru.slot_bytes = slot_b;
    rt->lru.n_slots = n_slots;
    rt->lru.meta = (Q4VkLruSlot*)calloc((size_t)n_slots, sizeof(Q4VkLruSlot));
    for (int i = 0; i < n_slots; i++) rt->lru.meta[i].key = -1;
    rt->lru.layer_slot = (int32_t*)malloc(Q4_MAX_LAYERS * 256 * sizeof(int32_t));
    for (int i = 0; i < Q4_MAX_LAYERS * 256; i++) rt->lru.layer_slot[i] = -1;
    rt->lru.score = (float*)calloc(Q4_MAX_LAYERS * 256, sizeof(float));
    rt->lru.decay_inv = 1.0f;
  }

  fprintf(stderr, "qwen4-vk: loaded in %.1fs | device='%s' (Vulkan %u.%u, sg=%u, dp4a=%d, coopmat=%d, graph=%d, lm=%s) | mode=%s | layers=%d (%d VRAM + %d overflow, lru=%d slots / %.2f GiB) | ple=NVMe+LRU (0 VRAM)\n",
    (q4_vk_now_ms() - t0) / 1000.0, rt->vk.dev_name,
    VK_API_VERSION_MAJOR(rt->vk.api_ver), VK_API_VERSION_MINOR(rt->vk.api_ver),
    rt->vk.subgroup_size, rt->use_dp4a, rt->vk.has_coopmat_i8, rt->use_graph,
    (rt->output_w.ty == Q4_TY_Q6_K_BP3) ? "Q6_K_BP3" : q4_ggml_type_name(rt->output_w.ty),
    rt->exact_mode ? "exact" : "fast",
    nL, rt->n_resident_layers, rt->n_overflow_layers, rt->lru.n_slots,
    (rt->lru.n_slots * (double)rt->lru.slot_bytes) / (1024.0 * 1024.0 * 1024.0));
  return 0;
}

// ---- Push-constant dispatch helpers (100% matching shader layouts!) ---------
static int q4_vk_mat_uses_q8(const Q4VkRuntime* rt, const Q4VkMat* W) {
  return (rt->use_dp4a && W && W->bda && W->ty != Q4_TY_F32 && W->ty != Q4_TY_F16 && W->ty != Q4_TY_BF16);
}

static void q4_vk_quant_q8(Q4VkRuntime* rt, VkDeviceAddress x, VkDeviceAddress xq, uint32_t M, uint32_t K) {
  struct { uint64_t x, xq; uint32_t M, K; } pc = { x, xq, M, K };
  q4_vk_dispatch(&rt->vk, Q4P_QUANT_Q8_1, &pc, sizeof pc, ((K >> 5) + 3u) / 4u, M, 1);
}

static void q4_vk_linear_ex(Q4VkRuntime* rt, const Q4VkMat* W, VkDeviceAddress x, VkDeviceAddress xq, VkDeviceAddress y, uint32_t M, int bar) {
  int use_q8 = (rt->use_dp4a && xq != 0 && W->ty != Q4_TY_F32 && W->ty != Q4_TY_F16 && W->ty != Q4_TY_BF16);
  if (!rt->exact_mode && rt->vk.has_coopmat_i8 && M >= 16u && x != 0) {
    uint32_t gx = (W->N + 63u) / 64u, gy = (M + 31u) / 32u;
    if (gx * gy >= 16u) {
      int cm_pipe = -1;
      if      (W->ty == Q4_TY_Q8_SPLIT)     cm_pipe = Q4P_CM_Q8_SPLIT;
      else if (W->ty == Q4_TY_IQ4_XS_SPLIT) cm_pipe = Q4P_CM_IQ4_XS_SP;
      else if (W->ty == Q4_TY_Q4_K)         cm_pipe = Q4P_CM_Q4_K;
      else if (W->ty == Q4_TY_Q5_K)         cm_pipe = Q4P_CM_Q5_K;
      else if (W->ty == Q4_TY_Q6_K_SPLIT)   cm_pipe = Q4P_CM_Q6_K_SP;
      else if (W->ty == Q4_TY_Q6_K)         cm_pipe = Q4P_CM_Q6_K;
      if (cm_pipe >= 0 && rt->vk.pipes[cm_pipe]) {
        struct { uint64_t w, x, y; uint32_t M, N, K; } pc = { W->bda, x, y, M, W->N, W->K };
        if (bar) q4_vk_dispatch(&rt->vk, cm_pipe, &pc, sizeof pc, gx, gy, 1);
        else     q4_vk_dispatch_nobar(&rt->vk, cm_pipe, &pc, sizeof pc, gx, gy, 1);
        return;
      }
    }
  }
  uint32_t bm = (M >= 4u) ? 4u : 1u;
  uint32_t gx = (W->N + 3u) / 4u;
  uint32_t gy = (M + bm - 1u) / bm;
  if (use_q8) {
    struct { uint64_t w, xq, y, lut; uint32_t ty, M, N, K, bm; } pc = {
      W->bda, xq, y, rt->vk.lut.bda, W->ty, M, W->N, W->K, bm
    };
    int pipe = Q4P_LIN_Q8_GEN;
    if      (W->ty == Q4_TY_Q8_SPLIT)     pipe = Q4P_LIN_Q8_Q8_SPLIT;
    else if (W->ty == Q4_TY_IQ4_XS_SPLIT) pipe = Q4P_LIN_Q8_IQ4_XS_SP;
    else if (W->ty == Q4_TY_Q8_0)         pipe = Q4P_LIN_Q8_Q8_0;
    else if (W->ty == Q4_TY_Q4_K)         pipe = Q4P_LIN_Q8_Q4_K;
    else if (W->ty == Q4_TY_Q5_K)         pipe = Q4P_LIN_Q8_Q5_K;
    else if (W->ty == Q4_TY_Q6_K_SPLIT)   pipe = Q4P_LIN_Q8_Q6_K_SP;
    else if (W->ty == Q4_TY_Q6_K)         pipe = Q4P_LIN_Q8_Q6_K;
    else if (W->ty == Q4_TY_IQ4_NL)       pipe = Q4P_LIN_Q8_IQ4_NL;
    else if (W->ty == Q4_TY_IQ2_S)        pipe = Q4P_LIN_Q8_IQ2_S;
    else if (W->ty == Q4_TY_IQ4_XS)       pipe = Q4P_LIN_Q8_IQ4_XS;
    if (bar) q4_vk_dispatch(&rt->vk, pipe, &pc, sizeof pc, gx, gy, 1);
    else     q4_vk_dispatch_nobar(&rt->vk, pipe, &pc, sizeof pc, gx, gy, 1);
  } else {
    struct { uint64_t w, x, y, lut; uint32_t ty, M, N, K, bm; } pc = {
      W->bda, x, y, rt->vk.lut.bda, W->ty, M, W->N, W->K, bm
    };
    if (bar) q4_vk_dispatch(&rt->vk, Q4P_LIN_F32, &pc, sizeof pc, gx, gy, 1);
    else     q4_vk_dispatch_nobar(&rt->vk, Q4P_LIN_F32, &pc, sizeof pc, gx, gy, 1);
  }
}

static void q4_vk_linear(Q4VkRuntime* rt, const Q4VkMat* W, VkDeviceAddress x, VkDeviceAddress xq, VkDeviceAddress y, uint32_t M) {
  q4_vk_linear_ex(rt, W, x, xq, y, M, 1);
}

static void q4_vk_hc_op_ex(Q4VkRuntime* rt, uint32_t op,
                           uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3, uint64_t p4, uint64_t p5,
                           uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t a4, float f0,
                           uint32_t gx, uint32_t gy, int bar) {
  struct { uint64_t p0, p1, p2, p3, p4, p5; uint32_t op, a0, a1, a2, a3, a4; float f0; } pc = {
    p0, p1, p2, p3, p4, p5, op, a0, a1, a2, a3, a4, f0
  };
  if (bar) q4_vk_dispatch(&rt->vk, Q4P_HC_OPS, &pc, sizeof pc, gx, gy, 1);
  else     q4_vk_dispatch_nobar(&rt->vk, Q4P_HC_OPS, &pc, sizeof pc, gx, gy, 1);
}

static void q4_vk_hc_op(Q4VkRuntime* rt, uint32_t op,
                        uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3, uint64_t p4, uint64_t p5,
                        uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t a4, float f0,
                        uint32_t gx, uint32_t gy) {
  q4_vk_hc_op_ex(rt, op, p0, p1, p2, p3, p4, p5, a0, a1, a2, a3, a4, f0, gx, gy, 1);
}

static void q4_vk_gdn_op_ex(Q4VkRuntime* rt, uint32_t op,
                            uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3, uint64_t p4, uint64_t p5,
                            uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t a4, float f0,
                            uint32_t gx, uint32_t gy, int bar) {
  struct { uint64_t p0, p1, p2, p3, p4, p5; uint32_t op, a0, a1, a2, a3, a4; float f0; } pc = {
    p0, p1, p2, p3, p4, p5, op, a0, a1, a2, a3, a4, f0
  };
  if (bar) q4_vk_dispatch(&rt->vk, Q4P_GDN_OPS, &pc, sizeof pc, gx, gy, 1);
  else     q4_vk_dispatch_nobar(&rt->vk, Q4P_GDN_OPS, &pc, sizeof pc, gx, gy, 1);
}

static void q4_vk_gdn_op(Q4VkRuntime* rt, uint32_t op,
                         uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3, uint64_t p4, uint64_t p5,
                         uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t a4, float f0,
                         uint32_t gx, uint32_t gy) {
  q4_vk_gdn_op_ex(rt, op, p0, p1, p2, p3, p4, p5, a0, a1, a2, a3, a4, f0, gx, gy, 1);
}

static void q4_vk_qsa_op_ex(Q4VkRuntime* rt, uint32_t op,
                            uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3, uint64_t p4,
                            uint64_t p5, uint64_t p6, uint64_t p7, uint64_t p8, uint64_t p9,
                            uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                            uint32_t a4, uint32_t a5, uint32_t a6, uint32_t a7,
                            float f0, float f1, uint32_t gx, uint32_t gy, int bar) {
  struct {
    uint64_t p0, p1, p2, p3, p4, p5, p6, p7, p8, p9;
    uint32_t op, a0, a1, a2, a3, a4, a5, a6, a7;
    float f0, f1;
  } pc = { p0, p1, p2, p3, p4, p5, p6, p7, p8, p9, op, a0, a1, a2, a3, a4, a5, a6, a7, f0, f1 };
  if (bar) q4_vk_dispatch(&rt->vk, Q4P_QSA_OPS, &pc, sizeof pc, gx, gy, 1);
  else     q4_vk_dispatch_nobar(&rt->vk, Q4P_QSA_OPS, &pc, sizeof pc, gx, gy, 1);
}

static void q4_vk_rtr_op_ex(Q4VkRuntime* rt, uint32_t op,
                            uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3, uint64_t p4,
                            uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, float f0,
                            uint32_t gx, uint32_t gy, int bar) {
  struct { uint64_t p0, p1, p2, p3, p4; uint32_t op, a0, a1, a2, a3; float f0; } pc = {
    p0, p1, p2, p3, p4, op, a0, a1, a2, a3, f0
  };
  if (bar) q4_vk_dispatch(&rt->vk, Q4P_RTR_ARGMAX, &pc, sizeof pc, gx, gy, 1);
  else     q4_vk_dispatch_nobar(&rt->vk, Q4P_RTR_ARGMAX, &pc, sizeof pc, gx, gy, 1);
}

static void q4_vk_lm_bp3_op(Q4VkRuntime* rt, uint32_t op,
                            uint64_t p0, uint64_t p1, uint64_t p2, uint64_t p3, uint64_t p4,
                            uint64_t p5, uint64_t p6, uint64_t p7, uint64_t p8,
                            uint32_t a0, uint32_t a1, uint32_t gx, uint32_t gy) {
  struct {
    uint64_t p0, p1, p2, p3, p4, p5, p6, p7, p8;
    uint32_t op, a0, a1;
  } pc = { p0, p1, p2, p3, p4, p5, p6, p7, p8, op, a0, a1 };
  q4_vk_dispatch(&rt->vk, Q4P_LM_BP3, &pc, sizeof pc, gx, gy, 1);
}

// ---- Hybrid GPU LRU Overflow Expert Resolver (for <=16 GB / AMD RDNA2 iGPU) -
static int q4_vk_lru_pick_victim(Q4VkExpLru* c) {
  for (int i = 0; i < c->n_slots; i++) if (c->meta[i].key < 0) return i;
  int best = -1;
  float best_sc = 1e30f;
  uint32_t best_lu = UINT32_MAX;
  for (int i = 0; i < c->n_slots; i++) {
    if (c->meta[i].pin_epoch == c->epoch) continue;
    int32_t k = c->meta[i].key;
    int fi = ((k >> 16) * 256) + (k & 0xFF);
    float sc = c->score[fi];
    if (best < 0 || sc < best_sc || (sc == best_sc && c->meta[i].last_use < best_lu)) {
      best = i; best_sc = sc; best_lu = c->meta[i].last_use;
    }
  }
  return best >= 0 ? best : 0;
}

static void q4_vk_resolve_overflow(Q4VkRuntime* rt, int il, int M) {
  Q4VkLayer* L = &rt->layers[il];
  Q4VkExpLru* c = &rt->lru;
  int ku = rt->meta.hp.n_expert_used;
  int total = M * ku;
  const int32_t* h_ids = (const int32_t*)(rt->vk.io_ptr + rt->io_off_top_ids);
  Q4VkExpPtr* h_act = (Q4VkExpPtr*)(rt->vk.io_ptr + rt->io_off_active_exp);

  c->epoch++;
  if (c->epoch == 0) { for (int i = 0; i < c->n_slots; i++) c->meta[i].pin_epoch = 0; c->epoch = 1; }
  for (int m_i = 0; m_i < M; m_i++) c->decay_inv *= 1.0050251256f;
  if (c->decay_inv > 1e12f) {
    float inv = 1.0f / c->decay_inv;
    for (int f = 0; f < Q4_MAX_LAYERS * 256; f++) c->score[f] *= inv;
    c->decay_inv = 1.0f;
  }

  int32_t miss_eids[Q4_VK_M_MAX * 8];
  int n_miss = 0;
  for (int i = 0; i < total; i++) {
    int32_t eid = h_ids[i] & 0xFF;
    int fi = il * 256 + eid;
    c->score[fi] += c->decay_inv;
    int32_t s = c->layer_slot[fi];
    if (s >= 0) {
      c->meta[s].pin_epoch = c->epoch;
      c->meta[s].last_use = c->epoch;
      c->hits++;
    } else {
      int seen = 0;
      for (int j = 0; j < n_miss; j++) if (miss_eids[j] == eid) { seen = 1; break; }
      if (!seen) miss_eids[n_miss++] = eid;
    }
  }

  size_t gb = (size_t)L->exp_gate_bytes, ub = (size_t)L->exp_up_bytes, db = (size_t)L->exp_down_bytes;
  size_t tot_b = gb + ub + db;
  for (int u = 0; u < n_miss; u++) {
    int32_t eid = miss_eids[u];
    int v = q4_vk_lru_pick_victim(c);
    int32_t old_k = c->meta[v].key;
    if (old_k >= 0) c->layer_slot[((old_k >> 16) * 256) + (old_k & 0xFF)] = -1;
    c->meta[v].key = (il << 16) | eid;
    c->meta[v].pin_epoch = c->epoch;
    c->meta[v].last_use = c->epoch;
    c->meta[v].up_off = gb;
    c->meta[v].dn_off = gb + ub;
    c->layer_slot[il * 256 + eid] = v;
    c->misses++;

    uint8_t* stg = (uint8_t*)rt->vk.stage_ptr;
    q4_pread_exact(L->gate_fd, stg,           gb, L->gate_off + (uint64_t)eid * gb);
    q4_pread_exact(L->up_fd,   stg + gb,      ub, L->up_off   + (uint64_t)eid * ub);
    q4_pread_exact(L->down_fd, stg + gb + ub, db, L->down_off + (uint64_t)eid * db);
    q4_vk_cmd_begin(&rt->vk);
    VkBufferCopy cp = { 0, c->pool.off + (uint64_t)v * c->slot_bytes, tot_b };
    vkCmdCopyBuffer(rt->vk.cur_cmd, rt->vk.stage_buf, c->pool.buf, 1, &cp);
    q4_vk_submit_wait(&rt->vk);
    c->pcie_bytes += tot_b;
  }

  for (int i = 0; i < total; i++) {
    int32_t eid = h_ids[i] & 0xFF;
    int32_t s = c->layer_slot[il * 256 + eid];
    VkDeviceAddress base = c->pool.bda + (uint64_t)s * c->slot_bytes;
    h_act[i].gate_ptr = base;
    h_act[i].up_ptr   = base + c->meta[s].up_off;
    h_act[i].down_ptr = base + c->meta[s].dn_off;
  }
  q4_vk_cmd_begin(&rt->vk);
  VkBufferCopy cp = { rt->io_off_active_exp, rt->d_active_exp.off, (uint64_t)total * sizeof(Q4VkExpPtr) };
  vkCmdCopyBuffer(rt->vk.cur_cmd, rt->vk.io_buf, rt->d_active_exp.buf, 1, &cp);
  q4_vk_barrier(&rt->vk);
}

static void q4_vk_run_hc_mix(Q4VkRuntime* rt, VkDeviceAddress res_hc, VkDeviceAddress norm_w,
                             const Q4VkMat* di, const Q4VkMat* dn, const Q4VkMat* inj, const Q4VkMat* up,
                             VkDeviceAddress mixed_out, VkDeviceAddress mixed_q8_out, VkDeviceAddress inj_out,
                             int M, int norm_done, int xn_q8_done) {
  const Q4HParams* hp = &rt->meta.hp;
  int D = hp->n_embd, hc = hp->hc_count, hc_dim = hc * D, hc_lr = hp->hc_low_rank;
  int need_xn_q8 = q4_vk_mat_uses_q8(rt, di) || q4_vk_mat_uses_q8(rt, dn);
  if (!norm_done) {
    VkDeviceAddress inline_q8 = (need_xn_q8 && (D & 255) == 0) ? rt->d_x_q8.bda : 0;
    q4_vk_hc_op(rt, 1u, res_hc, norm_w, rt->d_xn.bda, inline_q8, 0, 0,
                (uint32_t)M, (uint32_t)hc, (uint32_t)D, 0, 0, hp->rms_eps, (uint32_t)(M * hc), 1u);
    if (inline_q8) xn_q8_done = 1;
  }
  VkDeviceAddress xn_q8 = 0;
  if (need_xn_q8) {
    if (!xn_q8_done) q4_vk_quant_q8(rt, rt->d_xn.bda, rt->d_x_q8.bda, (uint32_t)M, (uint32_t)hc_dim);
    xn_q8 = rt->d_x_q8.bda;
  }
  int up_needs_q8 = q4_vk_mat_uses_q8(rt, up);
  VkDeviceAddress inline_lo_q8 = (up_needs_q8 && hc_lr <= 256 && (hc_lr & 31) == 0) ? rt->d_x_q8.bda : 0ull;
  if (di && di->bda) {
    q4_vk_linear(rt, di, rt->d_xn.bda, xn_q8, rt->d_hc_lo_inj.bda, (uint32_t)M);
    uint32_t stride = (uint32_t)(hc_lr + hc);
    q4_vk_hc_op(rt, 2u, rt->d_hc_lo_inj.bda, rt->d_hc_lo_silu.bda,
                inj_out ? (rt->d_hc_lo_inj.bda + (uint64_t)hc_lr * 4ull) : 0, inj_out, inline_lo_q8, 0,
                (uint32_t)M, (uint32_t)hc_lr, (uint32_t)hc, stride, stride, 0.0f, (uint32_t)M, 1u);
  } else {
    int has_inj = (inj && inj->bda && inj_out);
    q4_vk_linear_ex(rt, dn, rt->d_xn.bda, xn_q8, rt->d_hc_lo_inj.bda, (uint32_t)M, has_inj ? 0 : 1);
    if (has_inj) q4_vk_linear(rt, inj, rt->d_xn.bda, xn_q8, rt->d_hc_inj.bda, (uint32_t)M);
    q4_vk_hc_op(rt, 2u, rt->d_hc_lo_inj.bda, rt->d_hc_lo_silu.bda,
                has_inj ? rt->d_hc_inj.bda : 0, inj_out, inline_lo_q8, 0,
                (uint32_t)M, (uint32_t)hc_lr, (uint32_t)hc, (uint32_t)hc_lr, (uint32_t)hc, 0.0f, (uint32_t)M, 1u);
  }
  VkDeviceAddress lo_q8 = inline_lo_q8;
  if (up_needs_q8 && !lo_q8) {
    q4_vk_quant_q8(rt, rt->d_hc_lo_silu.bda, rt->d_x_q8.bda, (uint32_t)M, (uint32_t)hc_lr);
    lo_q8 = rt->d_x_q8.bda;
  }
  q4_vk_linear(rt, up, rt->d_hc_lo_silu.bda, lo_q8, rt->d_hc_gate.bda, (uint32_t)M);
  // Fused hc_pre_mix + inline Q8_1 quantization directly into mixed_q8_out (eliminates 81 q4_quant_q8_1 dispatches!)
  q4_vk_hc_op(rt, 3u, rt->d_xn.bda, rt->d_hc_gate.bda, mixed_out, mixed_q8_out, 0, 0,
              (uint32_t)M, (uint32_t)hc, (uint32_t)D, 0, 0, 0.0f, (uint32_t)((D + 255) / 256), (uint32_t)M);
}

static void q4_vk_prof_mark(Q4VkCtx* vk, const char* tag) {
  if (!vk->prof_enable || !vk->qpool || vk->prof_n >= 1024) return;
  vkCmdWriteTimestamp(vk->cur_cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk->qpool, (uint32_t)vk->prof_n);
  vk->prof_tags[vk->prof_n++] = tag;
}

static void q4_vk_prof_dump(Q4VkCtx* vk, const char* hdr) {
  if (!vk->prof_enable || !vk->qpool || vk->prof_n < 2) return;
  uint64_t ts[1024];
  if (vkGetQueryPoolResults(vk->dev, vk->qpool, 0, (uint32_t)vk->prof_n,
                            sizeof(ts), ts, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) != VK_SUCCESS) return;
  struct { const char* name; double ms; int cnt; } acc[64];
  int na = 0;
  double tot = 0.0;
  for (int i = 1; i < vk->prof_n; i++) {
    double dt = (double)(ts[i] - ts[i - 1]) * (double)vk->ts_period_ns * 1e-6;
    tot += dt;
    const char* nm = vk->prof_tags[i];
    int k = -1;
    for (int j = 0; j < na; j++) if (!strcmp(acc[j].name, nm)) { k = j; break; }
    if (k < 0 && na < 64) { k = na++; acc[k].name = nm; acc[k].ms = 0.0; acc[k].cnt = 0; }
    if (k >= 0) { acc[k].ms += dt; acc[k].cnt++; }
  }
  fprintf(stderr, "=== VK GPU PROF [%s] total=%.3f ms ===\n", hdr, tot);
  for (int j = 0; j < na; j++) {
    fprintf(stderr, "  %-20s : %7.3f ms (%4.1f%%, n=%2d, avg=%6.3f ms)\n",
            acc[j].name, acc[j].ms, tot > 0 ? 100.0 * acc[j].ms / tot : 0.0, acc[j].cnt, acc[j].ms / acc[j].cnt);
  }
}

static int q4_vk_record_forward(Q4VkRuntime* rt, int M, int pos0, int use_dpos, int graph_sparse, int want_argmax) {
  const Q4HParams* hp = &rt->meta.hp;
  int D = hp->n_embd, hc = hp->hc_count, hc_dim = hc * D, V = hp->n_vocab;
  int has_ple = (hp->ple_layer >= 0 && hp->ple_n_heads > 0);
  VkDeviceAddress d_pos_bda = rt->d_pos.bda;

  if (rt->vk.prof_enable && rt->vk.qpool) {
    vkCmdResetQueryPool(rt->vk.cur_cmd, rt->vk.qpool, 0, 1024);
    rt->vk.prof_n = 0;
    q4_vk_prof_mark(&rt->vk, "start");
  }

  {
    VkBufferCopy cp_ids = { rt->io_off_ids, rt->d_ids.off, (uint64_t)M * 4 };
    vkCmdCopyBuffer(rt->vk.cur_cmd, rt->vk.io_buf, rt->d_ids.buf, 1, &cp_ids);
    {
      VkBufferCopy cp_pos = { rt->io_off_pos, rt->d_pos.off, 4 };
      vkCmdCopyBuffer(rt->vk.cur_cmd, rt->vk.io_buf, rt->d_pos.buf, 1, &cp_pos);
    }
    if (has_ple) {
      VkBufferCopy cp_ple = { rt->io_off_ple, rt->d_ple_emb.off, (uint64_t)M * D * 4 };
      vkCmdCopyBuffer(rt->vk.cur_cmd, rt->vk.io_buf, rt->d_ple_emb.buf, 1, &cp_ple);
    }
    q4_vk_barrier(&rt->vk);
  }

  // 1. Embed + HC init
  q4_vk_hc_op(rt, 0u, rt->tok_embd.bda, rt->d_ids.bda, rt->d_res_hc.bda, rt->vk.lut.bda, 0, 0,
              rt->tok_embd.ty, (uint32_t)M, (uint32_t)D, (uint32_t)hc, 0, 0.0f, (uint32_t)M, 1u);
  q4_vk_prof_mark(&rt->vk, "embed");

  // 2. 40 Trunk Layers
  int next_norm_done = 0;
  int next_xn_q8_done = 0;
  for (int il = 0; il < hp->n_layer; il++) {
    Q4VkLayer* L = &rt->layers[il];

    // Layer-1 PLE / Engram
    if (L->is_ple) {
      VkDeviceAddress pe_q8 = 0;
      if (rt->use_dp4a) { q4_vk_quant_q8(rt, rt->d_ple_emb.bda, rt->d_x_q8.bda, (uint32_t)M, (uint32_t)D); pe_q8 = rt->d_x_q8.bda; }
      q4_vk_linear_ex(rt, &L->ple_key,   rt->d_ple_emb.bda, pe_q8, rt->d_ple_key.bda, (uint32_t)M, 0);
      q4_vk_linear(rt, &L->ple_value, rt->d_ple_emb.bda, pe_q8, rt->d_ple_val.bda, (uint32_t)M);
      q4_vk_hc_op(rt, 5u, rt->d_ple_key.bda, rt->d_res_hc.bda, rt->d_ple_val.bda,
                  L->ple_norm_key.bda, L->ple_norm_query.bda, rt->d_ple_gated.bda,
                  (uint32_t)M, (uint32_t)hc, (uint32_t)D, 0, 0, hp->rms_eps, (uint32_t)(M * hc), 1u);
      q4_vk_hc_op(rt, 1u, rt->d_ple_gated.bda, L->ple_norm_conv.bda, rt->d_ple_normed.bda, 0, 0, 0,
                  (uint32_t)M, (uint32_t)hc, (uint32_t)D, 0, 0, hp->rms_eps, (uint32_t)(M * hc), 1u);
      q4_vk_hc_op(rt, 6u, rt->d_res_hc.bda, rt->d_ple_gated.bda, rt->d_ple_normed.bda,
                  L->ple_conv1d.bda, L->ple_conv_hist.bda, d_pos_bda,
                  (uint32_t)pos0, (uint32_t)M, (uint32_t)hc_dim, (uint32_t)hp->ple_conv_kernel, (uint32_t)hp->ple_ngram_size,
                  0.0f, (uint32_t)((hc_dim + 255) / 256), 1u);
      q4_vk_prof_mark(&rt->vk, "ple");
    }

    // Pre-Attn HC Mix (quantizes d_cur -> d_x_q8 inline!)
    VkDeviceAddress cur_q8 = rt->use_dp4a ? rt->d_x_q8.bda : 0ull;
    q4_vk_run_hc_mix(rt, rt->d_res_hc.bda, L->hc_attn_norm.bda,
                     &L->hc_attn_di, &L->hc_attn_down, &L->hc_attn_inject, &L->hc_attn_up,
                     rt->d_cur.bda, cur_q8, rt->d_hc_inj.bda, M, next_norm_done, next_xn_q8_done);
    next_norm_done = 0;
    next_xn_q8_done = 0;
    q4_vk_prof_mark(&rt->vk, "hc_attn");

    // Token Mixer: GDN or QSA
    if (L->is_recr) {
      int conv_dim = hp->ssm_n_group * hp->ssm_d_state * 2 + hp->ssm_d_inner;
      int nkh = hp->ssm_n_group, nvh = hp->ssm_dt_rank, hd = hp->ssm_d_state;
      int qkv_stride = 0, z_stride = 0, ba_stride = 0;
      VkDeviceAddress z_ptr = 0, alpha_sep = 0;
      if (L->wqkv_z.bda) {
        q4_vk_linear_ex(rt, &L->wqkv_z, rt->d_cur.bda, cur_q8, rt->d_qkvz.bda, (uint32_t)M, 0);
        qkv_stride = conv_dim + hp->ssm_d_inner; z_stride = qkv_stride;
        z_ptr = rt->d_qkvz.bda + (uint64_t)conv_dim * 4ull;
      } else {
        q4_vk_linear_ex(rt, &L->wqkv,  rt->d_cur.bda, cur_q8, rt->d_qkvz.bda, (uint32_t)M, 0);
        q4_vk_linear_ex(rt, &L->wgate, rt->d_cur.bda, cur_q8, rt->d_qkvz.bda + (uint64_t)M * conv_dim * 4ull, (uint32_t)M, 0);
        qkv_stride = conv_dim; z_stride = hp->ssm_d_inner;
        z_ptr = rt->d_qkvz.bda + (uint64_t)M * conv_dim * 4ull;
      }
      if (L->ssm_ba.bda) {
        q4_vk_linear(rt, &L->ssm_ba, rt->d_cur.bda, cur_q8, rt->d_gdn_ba.bda, (uint32_t)M);
        ba_stride = 2 * nvh;
      } else {
        q4_vk_linear_ex(rt, &L->ssm_beta,  rt->d_cur.bda, cur_q8, rt->d_gdn_ba.bda, (uint32_t)M, 0);
        q4_vk_linear(rt, &L->ssm_alpha, rt->d_cur.bda, cur_q8, rt->d_gdn_ba.bda + (uint64_t)M * nvh * 4ull, (uint32_t)M);
        ba_stride = nvh; alpha_sep = rt->d_gdn_ba.bda + (uint64_t)M * nvh * 4ull;
      }
      // Run conv_silu + prep_beta_decay in parallel (single barrier!)
      q4_vk_gdn_op_ex(rt, 0u, rt->d_qkvz.bda, L->ssm_conv1d.bda, L->gdn_conv_hist.bda, rt->d_gdn_conv.bda, d_pos_bda, 0,
                      (uint32_t)qkv_stride, (uint32_t)pos0, (uint32_t)M, (uint32_t)conv_dim, 0, 0.0f,
                      (uint32_t)((conv_dim + 127) / 128), 1u, 0);
      q4_vk_gdn_op_ex(rt, 1u, rt->d_gdn_ba.bda, alpha_sep ? alpha_sep : rt->d_gdn_ba.bda, L->ssm_dt.bda, L->ssm_a.bda,
                      rt->d_gdn_beta.bda, rt->d_gdn_decay.bda,
                      (uint32_t)ba_stride, (uint32_t)M, (uint32_t)nvh, alpha_sep ? 1u : 0u, 0, 0.0f, (uint32_t)M, 1u, 1);
      q4_vk_gdn_op(rt, 2u, rt->d_gdn_conv.bda, 0, 0, 0, 0, 0,
                   (uint32_t)conv_dim, (uint32_t)nkh, (uint32_t)hd, (uint32_t)M, 0, hp->rms_eps,
                   (uint32_t)(2 * nkh), (uint32_t)M);
      // Zero-barrier vec4 4-j-rows/WG recurrence!
      q4_vk_gdn_op(rt, 3u, L->gdn_S.bda, rt->d_gdn_conv.bda, rt->d_gdn_decay.bda, rt->d_gdn_beta.bda, rt->d_gdn_out.bda, 0,
                   (uint32_t)conv_dim, (uint32_t)M, (uint32_t)nkh, (uint32_t)nvh, (uint32_t)hd, 0.0f,
                   (uint32_t)nvh, (uint32_t)((hd + 3) / 4));
      // Fused gdn_gated_rmsnorm + inline Q8_1 quantization directly into d_x_q8!
      VkDeviceAddress n_q8 = (rt->use_dp4a && hd == 128) ? rt->d_x_q8.bda : 0ull;
      q4_vk_gdn_op(rt, 4u, rt->d_gdn_out.bda, L->ssm_norm.bda, z_ptr, rt->d_gdn_normed.bda, n_q8, 0,
                   (uint32_t)z_stride, (uint32_t)M, (uint32_t)nvh, (uint32_t)hd, 0, hp->rms_eps,
                   (uint32_t)nvh, (uint32_t)M);
      if (rt->use_dp4a && !n_q8) { q4_vk_quant_q8(rt, rt->d_gdn_normed.bda, rt->d_x_q8.bda, (uint32_t)M, (uint32_t)hp->ssm_d_inner); n_q8 = rt->d_x_q8.bda; }
      q4_vk_prof_mark(&rt->vk, "gdn_body");
      q4_vk_linear(rt, &L->ssm_out, rt->d_gdn_normed.bda, n_q8, rt->d_block_out.bda, (uint32_t)M);
      q4_vk_prof_mark(&rt->vk, "gdn_out");
    } else {
      // QSA Attention + Indexer (parallel sibling projections, single barrier!)
      q4_vk_linear_ex(rt, &L->wq, rt->d_cur.bda, cur_q8, rt->d_qkvz.bda, (uint32_t)M, 0);
      q4_vk_linear_ex(rt, &L->wk, rt->d_cur.bda, cur_q8, rt->d_qsa_k.bda, (uint32_t)M, 0);
      q4_vk_linear_ex(rt, &L->wv, rt->d_cur.bda, cur_q8, rt->d_qsa_v.bda, (uint32_t)M, L->idx_k_proj.bda ? 0 : 1);
      if (L->idx_k_proj.bda) q4_vk_linear(rt, &L->idx_k_proj, rt->d_cur.bda, 0, rt->d_idx_k_raw.bda, (uint32_t)M);

      VkDeviceAddress d_q = rt->d_gdn_conv.bda;
      VkDeviceAddress d_gate = rt->d_gdn_conv.bda + (uint64_t)M * hp->n_head * hp->head_dim * 4ull;
      int kpool = hp->idx_kpool > 0 ? hp->idx_kpool : 4;
      int top_k_blocks = hp->idx_top_k / kpool;
      int has_idx = (L->idx_k_proj.bda && hp->compress_ratios[il] > 0);
      int use_sparse = 0;

      // Run qsa_qkg_norm_rope_kv + idx_store_raw in parallel (single barrier!)
      q4_vk_qsa_op_ex(rt, 0u, rt->d_qkvz.bda, rt->d_qsa_k.bda, rt->d_qsa_v.bda,
                      L->attn_q_norm.bda, L->attn_k_norm.bda, d_q, d_gate, L->kv_k.bda, L->kv_v.bda, d_pos_bda,
                      (uint32_t)rt->kv_ty, (uint32_t)pos0, (uint32_t)M, (uint32_t)hp->n_head, (uint32_t)hp->n_head_kv,
                      (uint32_t)hp->head_dim, (uint32_t)hp->n_rot, 0, hp->rope_theta, hp->rms_eps,
                      (uint32_t)(hp->n_head + hp->n_head_kv), (uint32_t)M, has_idx ? 0 : 1);

      if (has_idx) {
        q4_vk_qsa_op_ex(rt, 1u, rt->d_idx_k_raw.bda, L->idx_raw_cache.bda, 0, 0, 0, 0, 0, 0, 0, d_pos_bda,
                        (uint32_t)pos0, (uint32_t)M, (uint32_t)hp->idx_head_dim, 0, 0, 0, 0, 0, 0.0f, 0.0f,
                        (uint32_t)M, 1u, 1);
        if (use_dpos) {
          use_sparse = graph_sparse;
          q4_vk_qsa_op_ex(rt, 2u, L->idx_raw_cache.bda, L->idx_pool_cache.bda, L->idx_k_norm.bda, 0, 0, 0, 0, 0, 0, d_pos_bda,
                          0u, 1u, (uint32_t)hp->idx_head_dim, (uint32_t)hp->n_rot, (uint32_t)kpool,
                          1u, 0, 0, hp->rope_theta, hp->rms_eps, 1u, 1u, use_sparse ? 0 : 1);
        } else {
          int b_first = pos0 / kpool, b_last = (pos0 + M) / kpool, n_new = b_last - b_first;
          use_sparse = (b_last > top_k_blocks);
          if (n_new > 0) {
            q4_vk_qsa_op_ex(rt, 2u, L->idx_raw_cache.bda, L->idx_pool_cache.bda, L->idx_k_norm.bda, 0, 0, 0, 0, 0, 0, d_pos_bda,
                            (uint32_t)b_first, (uint32_t)n_new, (uint32_t)hp->idx_head_dim, (uint32_t)hp->n_rot, (uint32_t)kpool,
                            0u, 0, 0, hp->rope_theta, hp->rms_eps, (uint32_t)n_new, 1u, use_sparse ? 0 : 1);
          }
        }
        if (use_sparse) {
          q4_vk_linear(rt, &L->idx_q_proj, rt->d_cur.bda, 0, rt->d_idx_q.bda, (uint32_t)M);
          q4_vk_qsa_op_ex(rt, 3u, rt->d_idx_q.bda, L->idx_q_norm.bda, 0, 0, 0, 0, 0, 0, 0, d_pos_bda,
                          (uint32_t)pos0, (uint32_t)M, (uint32_t)hp->idx_n_head, (uint32_t)hp->idx_head_dim, (uint32_t)hp->n_rot,
                          0, 0, 0, hp->rope_theta, hp->rms_eps, (uint32_t)hp->idx_n_head, (uint32_t)M, 1);
          int max_blks = rt->ctx_cap / kpool + 1;
          q4_vk_qsa_op_ex(rt, 4u, rt->d_idx_q.bda, L->idx_pool_cache.bda, rt->d_idx_scores.bda, rt->d_idx_top_blocks.bda,
                          0, 0, 0, 0, 0, d_pos_bda,
                          (uint32_t)pos0, (uint32_t)M, (uint32_t)hp->idx_n_head, (uint32_t)hp->idx_head_dim,
                          (uint32_t)kpool, (uint32_t)top_k_blocks, (uint32_t)max_blks, 0, 0.0f, 0.0f, (uint32_t)M, 1u, 1);
        }
      }
      float kq_scale = 1.0f / sqrtf((float)hp->head_dim);
      VkDeviceAddress o_q8 = (rt->use_dp4a && hp->head_dim == 256) ? rt->d_x_q8.bda : 0ull;
      q4_vk_qsa_op_ex(rt, 5u, d_q, d_gate, L->kv_k.bda, L->kv_v.bda, use_sparse ? rt->d_idx_top_blocks.bda : 0,
                      rt->d_gdn_out.bda, o_q8, 0, 0, d_pos_bda,
                      (uint32_t)rt->kv_ty, (uint32_t)top_k_blocks, (uint32_t)kpool, (uint32_t)pos0,
                      (uint32_t)M, (uint32_t)hp->n_head, (uint32_t)hp->n_head_kv, (uint32_t)hp->head_dim,
                      kq_scale, 0.0f, (uint32_t)hp->n_head, (uint32_t)M, 1);
      if (rt->use_dp4a && !o_q8) { q4_vk_quant_q8(rt, rt->d_gdn_out.bda, rt->d_x_q8.bda, (uint32_t)M, (uint32_t)(hp->n_head * hp->head_dim)); o_q8 = rt->d_x_q8.bda; }
      q4_vk_linear(rt, &L->wo, rt->d_gdn_out.bda, o_q8, rt->d_block_out.bda, (uint32_t)M);
      q4_vk_prof_mark(&rt->vk, "qsa_all");
    }

    // Fused Post-Attn HC Combine + Pre-FFN RMSNorm (+ optional inline Q8_1!) -> Pre-FFN HC Mix
    int ffn_need_q8 = (q4_vk_mat_uses_q8(rt, &L->hc_ffn_di) || q4_vk_mat_uses_q8(rt, &L->hc_ffn_down)) && ((D & 255) == 0);
    q4_vk_hc_op(rt, 9u, rt->d_res_hc.bda, rt->d_block_out.bda, rt->d_hc_inj.bda, L->hc_ffn_norm.bda,
                rt->d_xn.bda, ffn_need_q8 ? rt->d_x_q8.bda : 0ull,
                (uint32_t)M, (uint32_t)hc, (uint32_t)D, 0, 0, hp->rms_eps, (uint32_t)(M * hc), 1u);
    VkDeviceAddress m_q8 = rt->use_dp4a ? rt->d_x_q8.bda : 0ull;
    q4_vk_run_hc_mix(rt, rt->d_res_hc.bda, L->hc_ffn_norm.bda,
                     &L->hc_ffn_di, &L->hc_ffn_down, &L->hc_ffn_inject, &L->hc_ffn_up,
                     rt->d_cur.bda, m_q8, rt->d_hc_inj.bda, M, 1, ffn_need_q8);
    q4_vk_prof_mark(&rt->vk, "hc_ffn");

    // MoE FFN (4-barrier parallel pipeline!)
    {
      int ku = hp->n_expert_used, ff = hp->n_ff_exp, sff = hp->n_ff_shexp;

      // Parallel Stage 1: 257-WG router_dot_vec4 (+ shexp gate scalar) + shexp_gate + shexp_up -> 1 barrier!
      q4_vk_rtr_op_ex(rt, 3u, rt->d_cur.bda, L->router_w.bda, rt->d_router_logits.bda,
                      L->shexp_gate_inp.bda, rt->d_sh_gate.bda,
                      (uint32_t)M, (uint32_t)D, (uint32_t)hp->n_expert, 0u, 0.0f,
                      (uint32_t)(hp->n_expert + 1), (uint32_t)M, 0);
      q4_vk_linear_ex(rt, &L->shexp_gate, rt->d_cur.bda, m_q8, rt->d_sh_g.bda, (uint32_t)M, 0);
      q4_vk_linear_ex(rt, &L->shexp_up,   rt->d_cur.bda, m_q8, rt->d_sh_u.bda, (uint32_t)M, 1);

      // Parallel Stage 2: L2-hot router_softmax_topk8 + shexp silu_mul (with inline Q8_1!) -> 1 barrier!
      VkDeviceAddress sh_q8 = rt->use_dp4a ? rt->d_sh_act_q8.bda : 0ull;
      q4_vk_rtr_op_ex(rt, 4u, rt->d_router_logits.bda, 0, rt->d_top_ids.bda, rt->d_top_w.bda, 0,
                      (uint32_t)M, (uint32_t)D, (uint32_t)hp->n_expert, (uint32_t)ku, hp->expert_weights_scale,
                      (uint32_t)M, 1u, 0);
      q4_vk_hc_op_ex(rt, 7u, rt->d_sh_g.bda, rt->d_sh_u.bda, rt->d_sh_act.bda, sh_q8, 0, 0,
                     (uint32_t)(M * sff), 0, 0, 0, 0, 0.0f, (uint32_t)((M * sff + 255) / 256), 1u, 1);
      q4_vk_prof_mark(&rt->vk, "rtr_shexp");

      VkDeviceAddress exp_tab = L->d_exp_tab.bda;
      uint32_t direct_active = 0;
      if (!L->exps_resident) {
        q4_vk_linear(rt, &L->shexp_down, rt->d_sh_act.bda, sh_q8, rt->d_sh_out.bda, (uint32_t)M);
        VkBufferCopy cp_tid = { rt->d_top_ids.off, rt->io_off_top_ids, (uint64_t)M * ku * 4 };
        vkCmdCopyBuffer(rt->vk.cur_cmd, rt->d_top_ids.buf, rt->vk.io_buf, 1, &cp_tid);
        if (q4_vk_submit_wait(&rt->vk) != 0) return -1;
        q4_vk_resolve_overflow(rt, il, M);
        exp_tab = rt->d_active_exp.bda;
        direct_active = 1;
      } else {
        // Run shexp_down in parallel with moe_gu_silu (disjoint outputs -> single barrier!)
        q4_vk_linear_ex(rt, &L->shexp_down, rt->d_sh_act.bda, sh_q8, rt->d_sh_out.bda, (uint32_t)M, 0);
      }

      // Parallel Stage 3: Routed MoE Gate+Up+SiLU + inline Q8_1 quantization (32 rows/WG!)
      VkDeviceAddress act_q8 = rt->use_dp4a ? rt->d_moe_act_q8.bda : 0ull;
      {
        struct {
          uint64_t exp_tab, top_ids, x, xq, out, out_q8, lut;
          uint32_t direct_active, gate_ty, up_ty, M, D, ff, ku;
        } pc = {
          exp_tab, rt->d_top_ids.bda, rt->d_cur.bda, m_q8, rt->d_moe_act.bda, act_q8, rt->vk.lut.bda,
          direct_active, L->gate_ty, L->up_ty, (uint32_t)M, (uint32_t)D, (uint32_t)ff, (uint32_t)ku
        };
        int gu_pipe = Q4P_MOE_GU_GEN;
        if (m_q8 && L->gate_ty == L->up_ty) {
          if      (L->gate_ty == Q4_TY_IQ4_XS_SPLIT) gu_pipe = Q4P_MOE_GU_IQ4_XS_SP;
          else if (L->gate_ty == Q4_TY_IQ4_XS)       gu_pipe = Q4P_MOE_GU_IQ4_XS;
          else if (L->gate_ty == Q4_TY_Q4_K)         gu_pipe = Q4P_MOE_GU_Q4_K;
          else if (L->gate_ty == Q4_TY_IQ2_S)        gu_pipe = Q4P_MOE_GU_IQ2_S;
        }
        q4_vk_dispatch(&rt->vk, gu_pipe, &pc, sizeof pc, (uint32_t)((ff + 31) / 32), (uint32_t)(M * ku), 1);
        q4_vk_prof_mark(&rt->vk, "moe_gu");
      }

      // Stage 4: Routed MoE Down + Top-K Reduce + fused shexp_gate_add (4 rows/WG!)
      {
        struct {
          uint64_t exp_tab, top_ids, top_w, act, act_q8, out, lut, sh_out, sh_gate;
          uint32_t direct_active, down_ty, M, D, ff, ku;
        } pc = {
          exp_tab, rt->d_top_ids.bda, rt->d_top_w.bda, rt->d_moe_act.bda, act_q8, rt->d_block_out.bda,
          rt->vk.lut.bda, rt->d_sh_out.bda, rt->d_sh_gate.bda,
          direct_active, L->down_ty, (uint32_t)M, (uint32_t)D, (uint32_t)ff, (uint32_t)ku
        };
        int dn_pipe = Q4P_MOE_DN_GEN;
        if (act_q8) {
          if      (L->down_ty == Q4_TY_IQ4_XS_SPLIT) dn_pipe = Q4P_MOE_DN_IQ4_XS_SP;
          else if (L->down_ty == Q4_TY_IQ4_XS)       dn_pipe = Q4P_MOE_DN_IQ4_XS;
          else if (L->down_ty == Q4_TY_Q4_K)         dn_pipe = Q4P_MOE_DN_Q4_K;
          else if (L->down_ty == Q4_TY_Q5_K)         dn_pipe = Q4P_MOE_DN_Q5_K;
          else if (L->down_ty == Q4_TY_Q6_K)         dn_pipe = Q4P_MOE_DN_Q6_K;
          else if (L->down_ty == Q4_TY_IQ2_S)        dn_pipe = Q4P_MOE_DN_IQ2_S;
        }
        q4_vk_dispatch(&rt->vk, dn_pipe, &pc, sizeof pc, (uint32_t)((D + 3) / 4), (uint32_t)M, 1);
        q4_vk_prof_mark(&rt->vk, "moe_dn");
      }
    }

    // Post-FFN HC Combine (+ fuse next layer's pre-attn RMSNorm + optional inline Q8_1 when not PLE!)
    if (il + 1 < hp->n_layer && !rt->layers[il + 1].is_ple) {
      Q4VkLayer* NL = &rt->layers[il + 1];
      int nxt_q8 = (q4_vk_mat_uses_q8(rt, &NL->hc_attn_di) || q4_vk_mat_uses_q8(rt, &NL->hc_attn_down)) && ((D & 255) == 0);
      q4_vk_hc_op(rt, 9u, rt->d_res_hc.bda, rt->d_block_out.bda, rt->d_hc_inj.bda,
                  NL->hc_attn_norm.bda, rt->d_xn.bda, nxt_q8 ? rt->d_x_q8.bda : 0ull,
                  (uint32_t)M, (uint32_t)hc, (uint32_t)D, 0, 0, hp->rms_eps, (uint32_t)(M * hc), 1u);
      next_norm_done = 1;
      next_xn_q8_done = nxt_q8;
    } else {
      q4_vk_hc_op(rt, 4u, rt->d_res_hc.bda, rt->d_block_out.bda, rt->d_hc_inj.bda, 0, 0, 0,
                  (uint32_t)M, (uint32_t)hc, (uint32_t)D, 0, 0, 0.0f, (uint32_t)((D + 255) / 256), (uint32_t)(M * hc));
    }
  }

  // 3. Final Head HC Mix + LM Head + Argmax (skip on intermediate prefill chunks when !want_argmax!)
  if (want_argmax) {
    VkDeviceAddress res_last = rt->d_res_hc.bda + (uint64_t)(M - 1) * (uint64_t)hc_dim * 4ull;
    VkDeviceAddress head_q8 = rt->use_dp4a ? rt->d_x_q8.bda : 0ull;
    q4_vk_run_hc_mix(rt, res_last, rt->out_hc_norm.bda, NULL, &rt->out_hc_down, NULL, &rt->out_hc_up,
                     rt->d_cur.bda, head_q8, 0, 1, 0, 0);

    if (rt->output_w.ty == Q4_TY_Q6_K_BP3 && rt->d_lm_bp3_lo.bda && rt->d_lm_bp3_erow.bda && head_q8) {
      // Exact 3+3-bit Split Bit-Plane Screened LM Head (reads Plane H=227MB -> ~0.35ms, 100% bit-exact argmax!)
      q4_vk_lm_bp3_op(rt, 0u, rt->output_w.bda, rt->d_lm_bp3_erow.bda, head_q8, rt->d_logits.bda,
                      rt->d_argmax_pv.bda, rt->d_argmax_pi.bda, 0, 0, 0, (uint32_t)V, 1u, 512u, 1u);
      q4_vk_lm_bp3_op(rt, 1u, rt->output_w.bda, rt->d_lm_bp3_lo.bda, head_q8,
                      rt->d_argmax_pv.bda, rt->d_argmax_pi.bda,
                      rt->d_lm_tau.bda, rt->d_lm_tau_val.bda, rt->d_lm_tau_id.bda, 0, 512u, 1u, 1u, 1u);
      q4_vk_lm_bp3_op(rt, 2u, rt->output_w.bda, rt->d_lm_bp3_lo.bda, head_q8, rt->d_logits.bda,
                      rt->d_lm_tau.bda, rt->d_lm_tau_val.bda, rt->d_lm_tau_id.bda,
                      rt->d_argmax_pv.bda, rt->d_argmax_pi.bda, (uint32_t)V, 1u, 256u, 1u);
      q4_vk_lm_bp3_op(rt, 3u, rt->d_argmax_pv.bda, rt->d_argmax_pi.bda, rt->d_argmax_id.bda, rt->d_argmax_val.bda,
                      0, 0, 0, 0, 0, 256u, 1u, 1u, 1u);
      q4_vk_prof_mark(&rt->vk, "lm_bp3");
    } else {
      q4_vk_linear(rt, &rt->output_w, rt->d_cur.bda, head_q8, rt->d_logits.bda, 1u);
      q4_vk_rtr_op_ex(rt, 1u, rt->d_logits.bda, rt->d_argmax_pv.bda, rt->d_argmax_pi.bda, 0, 0, 1u, (uint32_t)V, 0, 0, 0.0f, 64u, 1u, 1);
      q4_vk_rtr_op_ex(rt, 2u, rt->d_argmax_pv.bda, rt->d_argmax_pi.bda, rt->d_argmax_id.bda, rt->d_argmax_val.bda, 0, 1u, 0, 0, 0, 0.0f, 1u, 1u, 1);
      q4_vk_prof_mark(&rt->vk, "lm_dense");
    }
    VkBufferCopy cp_arg = { rt->d_argmax_id.off, rt->io_off_argmax, 4 };
    vkCmdCopyBuffer(rt->vk.cur_cmd, rt->d_argmax_id.buf, rt->vk.io_buf, 1, &cp_arg);
  }
  return 0;
}

static int q4_vk_forward_chunk(Q4VkRuntime* rt, const int32_t* ids, int M, int32_t* out_argmax) {
  const Q4HParams* hp = &rt->meta.hp;
  int pos0 = rt->pos;
  if (M <= 0 || M > rt->m_max || pos0 < 0 || pos0 + M > rt->ctx_cap) return -1;

  // Gather PLE embeddings upfront into persistent host-visible io_buf (0 VRAM!)
  int has_ple = (hp->ple_layer >= 0 && hp->ple_n_heads > 0);
  if (has_ple) {
    void* h_ple_raw = rt->vk.io_ptr + rt->io_off_ple;
    if (q4_ple_gather_batch(&rt->meta.ple, hp, ids, M, rt->ple_prev_hist, (float*)h_ple_raw) != 0) return -1;
  }
  memcpy(rt->vk.io_ptr + rt->io_off_ids, ids, (size_t)M * 4);
  uint32_t pos_u = (uint32_t)pos0;
  memcpy(rt->vk.io_ptr + rt->io_off_pos, &pos_u, 4);

  // Reusable VkCommandBuffer Graph Replay for full-VRAM M=1 decode (ZERO CPU command recording per token!)
  if (M == 1 && out_argmax && rt->use_graph && rt->n_overflow_layers == 0) {
    int kpool = hp->idx_kpool > 0 ? hp->idx_kpool : 4;
    int top_k_blocks = hp->idx_top_k / kpool;
    int is_sparse = ((pos0 + 1) / kpool > top_k_blocks) ? 1 : 0;
    VkCommandBuffer cb = is_sparse ? rt->vk.cmd_m1_sparse : rt->vk.cmd_m1_dense;
    int* ready = is_sparse ? &rt->vk.cmd_m1_sparse_ready : &rt->vk.cmd_m1_dense_ready;
    if (!*ready) {
      rt->vk.cur_cmd = cb;
      vkResetCommandBuffer(cb, 0);
      VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
      bi.flags = 0; // Reusable across unlimited vkQueueSubmit calls!
      if (vkBeginCommandBuffer(cb, &bi) != VK_SUCCESS) { rt->vk.cur_cmd = rt->vk.cmd; return -1; }
      rt->vk.cmd_open = 1;
      int rc = q4_vk_record_forward(rt, 1, pos0, 1, is_sparse, 1);
      if (rc != 0 || vkEndCommandBuffer(cb) != VK_SUCCESS) {
        rt->vk.cmd_open = 0; rt->vk.cur_cmd = rt->vk.cmd; return -1;
      }
      rt->vk.cmd_open = 0;
      rt->vk.cur_cmd = rt->vk.cmd;
      *ready = 1;
    }
    if (q4_vk_submit_buf_wait(&rt->vk, cb) != 0) return -1;
    if (rt->vk.prof_enable && pos0 == 17) q4_vk_prof_dump(&rt->vk, "M=1 graph");
    memcpy(out_argmax, rt->vk.io_ptr + rt->io_off_argmax, 4);
    rt->pos = pos0 + 1;
    return 0;
  }

  // Dynamic single-submit command buffer (prefill M>1, overflow LRU, or LLB_VK_NO_GRAPH=1)
  q4_vk_cmd_begin(&rt->vk);
  if (q4_vk_record_forward(rt, M, pos0, 0, 0, out_argmax != NULL) != 0) {
    if (rt->vk.cmd_open) { vkEndCommandBuffer(rt->vk.cur_cmd); rt->vk.cmd_open = 0; }
    return -1;
  }
  if (q4_vk_submit_wait(&rt->vk) != 0) return -1;
  if (rt->vk.prof_enable && M >= 16) q4_vk_prof_dump(&rt->vk, "prefill");
  if (out_argmax) memcpy(out_argmax, rt->vk.io_ptr + rt->io_off_argmax, 4);
  rt->pos = pos0 + M;
  return 0;
}

static void q4_vk_reset(Q4VkRuntime* rt) {
  rt->pos = 0;
  memset(rt->ple_prev_hist, 0, sizeof rt->ple_prev_hist);
  for (int il = 0; il < rt->meta.hp.n_layer; il++) {
    Q4VkLayer* L = &rt->layers[il];
    if (L->is_recr) {
      q4_vk_zero_sync(&rt->vk, &L->gdn_S);
      q4_vk_zero_sync(&rt->vk, &L->gdn_conv_hist);
    }
    if (L->is_ple) q4_vk_zero_sync(&rt->vk, &L->ple_conv_hist);
  }
}

static int q4_vk_prefill(Q4VkRuntime* rt, const int32_t* ids, int n_ids, int32_t* out_last) {
  int32_t tok = 0;
  for (int p = 0; p < n_ids; p += rt->m_max) {
    int ch = n_ids - p;
    if (ch > rt->m_max) ch = rt->m_max;
    int is_last = (p + ch == n_ids);
    if (q4_vk_forward_chunk(rt, ids + p, ch, is_last ? &tok : NULL) != 0) return -1;
  }
  if (out_last) *out_last = tok;
  return 0;
}

static void q4_vk_free(Q4VkRuntime* rt) {
  Q4VkCtx* vk = &rt->vk;
  if (vk->dev) {
    vkDeviceWaitIdle(vk->dev);
    for (int i = 0; i < Q4P_COUNT; i++) if (vk->pipes[i]) vkDestroyPipeline(vk->dev, vk->pipes[i], NULL);
    if (vk->pcache) vkDestroyPipelineCache(vk->dev, vk->pcache, NULL);
    if (vk->layout) vkDestroyPipelineLayout(vk->dev, vk->layout, NULL);
    if (vk->fence) vkDestroyFence(vk->dev, vk->fence, NULL);
    if (vk->qpool) vkDestroyQueryPool(vk->dev, vk->qpool, NULL);
    if (vk->cmd_pool) vkDestroyCommandPool(vk->dev, vk->cmd_pool, NULL);
    if (vk->stage_buf) vkDestroyBuffer(vk->dev, vk->stage_buf, NULL);
    if (vk->stage_mem) vkFreeMemory(vk->dev, vk->stage_mem, NULL);
    if (vk->io_buf) vkDestroyBuffer(vk->dev, vk->io_buf, NULL);
    if (vk->io_mem) vkFreeMemory(vk->dev, vk->io_mem, NULL);
    for (int i = 0; i < vk->n_slabs; i++) {
      if (vk->slabs[i].buf) vkDestroyBuffer(vk->dev, vk->slabs[i].buf, NULL);
      if (vk->slabs[i].mem) vkFreeMemory(vk->dev, vk->slabs[i].mem, NULL);
    }
    vkDestroyDevice(vk->dev, NULL);
  }
  if (vk->inst) vkDestroyInstance(vk->inst, NULL);
  free(rt->lru.meta); free(rt->lru.layer_slot); free(rt->lru.score);
  q4_model_close(&rt->meta);
}

int llb_qwen4_vk_is_qwen4exp(const char* gguf_path) {
  return q4_gguf_is_qwen4exp(gguf_path);
}

int llb_qwen4_vulkan_main(int argc, char** argv) {
  const char* model = getenv("LLB_GGUF");
  const char* ple_path = getenv("LLB_Q4_PLE");
  const char* prompt = NULL;
  int max_tokens = 64, ctx_cap = 8192, exact_mode = 0, resident_ov = -1;
  int do_info = 0, do_bench = 0, do_serve = 0;
  int bench_pp = 128, bench_tg = 64, bench_reps = 2;

  if (getenv("LLB_EXACT") && atoi(getenv("LLB_EXACT")) != 0) exact_mode = 1;
  for (int i = 1; i < argc; i++) {
    const char* a = argv[i];
    if (!strcmp(a, "--qwen4")) {
      if (i + 1 < argc && argv[i + 1][0] != '-') model = argv[++i];
    } else if ((!strcmp(a, "--model") || !strcmp(a, "-m")) && i + 1 < argc) model = argv[++i];
    else if (!strcmp(a, "--ple") && i + 1 < argc) ple_path = argv[++i];
    else if ((!strcmp(a, "--prompt") || !strcmp(a, "-p")) && i + 1 < argc) prompt = argv[++i];
    else if ((!strcmp(a, "--max-tokens") || !strcmp(a, "-n")) && i + 1 < argc) max_tokens = atoi(argv[++i]);
    else if (!strcmp(a, "--ctx") && i + 1 < argc) ctx_cap = atoi(argv[++i]);
    else if (!strcmp(a, "--resident-layers") && i + 1 < argc) resident_ov = atoi(argv[++i]);
    else if (!strcmp(a, "--exact")) exact_mode = 1;
    else if (!strcmp(a, "--fast")) exact_mode = 0;
    else if (!strcmp(a, "--info")) do_info = 1;
    else if (!strcmp(a, "--bench")) do_bench = 1;
    else if (!strcmp(a, "--pp") && i + 1 < argc) bench_pp = atoi(argv[++i]);
    else if (!strcmp(a, "--tg") && i + 1 < argc) bench_tg = atoi(argv[++i]);
    else if ((!strcmp(a, "--reps") || !strcmp(a, "--runs")) && i + 1 < argc) bench_reps = atoi(argv[++i]);
    else if (!strcmp(a, "--serve")) do_serve = 1;
  }
  if (!model || !*model) {
    fprintf(stderr, "usage: engine_vulkan --qwen4 <model.gguf> [--prompt STR] [--max-tokens N] [--bench --pp P --tg G --reps R] [--exact] [--info] [--serve]\n");
    return 1;
  }

  char err[512] = {0};
  if (do_info) {
    Q4ModelMeta m;
    if (q4_model_open(&m, model, ple_path, NULL, 16, err, sizeof err) != 0) {
      fprintf(stderr, "qwen4-vk error: %s\n", err); return 1;
    }
    const Q4HParams* hp = &m.hp;
    printf("Qwen4-35B-A3B (`qwen4exp`, Eureka Native Cross-Vendor Vulkan 1.3)\n");
    printf("  layers=%d | embd=%d | vocab=%d | hc=%d (lr=%d) | moe=%d (top-%d, ff=%d, sh=%d)\n",
           hp->n_layer, hp->n_embd, hp->n_vocab, hp->hc_count, hp->hc_low_rank,
           hp->n_expert, hp->n_expert_used, hp->n_ff_exp, hp->n_ff_shexp);
    printf("  qsa: heads=%d/%d hd=%d rot=%d idx=%dx%d kpool=%d top_k=%d | gdn: k=%d v=%d d=%d conv=%d\n",
           hp->n_head, hp->n_head_kv, hp->head_dim, hp->n_rot,
           hp->idx_n_head, hp->idx_head_dim, hp->idx_kpool, hp->idx_top_k,
           hp->ssm_n_group, hp->ssm_dt_rank, hp->ssm_d_state, hp->ssm_d_conv);
    q4_model_close(&m);
    return 0;
  }

  Q4VkRuntime* rt = (Q4VkRuntime*)calloc(1, sizeof(Q4VkRuntime));
  if (!rt) { fprintf(stderr, "qwen4-vk FATAL: OOM runtime\n"); return 1; }
  if (q4_vk_rt_load(rt, model, ple_path, ctx_cap, exact_mode, resident_ov, err, sizeof err) != 0) {
    fprintf(stderr, "qwen4-vk FATAL: %s\n", err);
    q4_vk_free(rt); free(rt); return 1;
  }

  if (do_bench) {
    int32_t* pids = (int32_t*)malloc((size_t)bench_pp * 4);
    if (!pids) { fprintf(stderr, "qwen4-vk FATAL: OOM bench pids\n"); q4_vk_free(rt); free(rt); return 1; }
    for (int i = 0; i < bench_pp; i++) pids[i] = 100 + ((i * 37) % 10000);
    for (int r = 0; r < bench_reps; r++) {
      q4_vk_reset(rt);
      double ple0 = rt->meta.ple.nvme_read_ms;
      double t0 = q4_vk_now_ms();
      int32_t next_id = 0;
      if (q4_vk_prefill(rt, pids, bench_pp, &next_id) != 0) { fprintf(stderr, "bench prefill failed\n"); break; }
      double t_pp = q4_vk_now_ms() - t0;
      double ple_pp = rt->meta.ple.nvme_read_ms - ple0;
      double t1 = q4_vk_now_ms();
      int32_t cur = next_id;
      for (int g = 0; g < bench_tg; g++) {
        if (q4_vk_forward_chunk(rt, &cur, 1, &next_id) != 0) { fprintf(stderr, "bench decode failed\n"); break; }
        cur = next_id;
      }
      double t_tg = q4_vk_now_ms() - t1;
      printf("qwen4-vk bench [%s]: pp%d=%.2f tok/s (%.1f ms, ple_io=%.1f ms) | tg%d=%.2f tok/s (%.1f ms, %.2f ms/tok)\n",
             r == 0 ? "cold" : "warm",
             bench_pp, bench_pp * 1000.0 / (t_pp > 1e-6 ? t_pp : 1e-6), t_pp, ple_pp,
             bench_tg, bench_tg * 1000.0 / (t_tg > 1e-6 ? t_tg : 1e-6), t_tg, t_tg / (bench_tg > 0 ? bench_tg : 1));
      fflush(stdout);
    }
    free(pids);
    q4_vk_free(rt); free(rt);
    return 0;
  }

  if (do_serve || (getenv("LLB_SYS1") && atoi(getenv("LLB_SYS1")) != 0)) {
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = q4_vk_on_sigusr1;
    sa.sa_flags = SA_RESTART;
    sigaction(SIGUSR1, &sa, NULL);
    fprintf(stderr, "tokenizer ready\n");
    fflush(stderr);
    char* line = NULL;
    size_t cap = 0;
    int32_t* pids = (int32_t*)malloc(131072 * sizeof(int32_t));
    int32_t* gids = (int32_t*)malloc(65536 * sizeof(int32_t));
    while (getline(&line, &cap, stdin) > 0) {
      g_q4_vk_cancel = 0;
      const char* je = NULL;
      jv* req = json_parse(line, &je);
      if (!req || req->type != J_OBJ) { if (req) json_free(req); continue; }
      const jv* pr = json_get(req, "prompt");
      const jv* nv = json_get(req, "n");
      if (!nv) nv = json_get(req, "max_tokens");
      int max_n = (nv && nv->type == J_NUM && nv->num > 0) ? (int)nv->num : 256;
      if (max_n > 65535) max_n = 65535;
      int pn = (pr && pr->type == J_STR) ? q4_tok_encode(&rt->meta.tok, pr->str, 1, pids, 131071) : 0;
      if (pn <= 0) { fputs("{\"error\":\"empty prompt\"}\n", stdout); fflush(stdout); json_free(req); continue; }
      q4_vk_reset(rt);
      int32_t next_tok = 0;
      if (q4_vk_prefill(rt, pids, pn, &next_tok) != 0) { fputs("{\"error\":\"prefill failed\"}\n", stdout); fflush(stdout); json_free(req); continue; }
      int gn = 0;
      const char* finish = "length";
      sb full = {0};
      while (gn < max_n) {
        if (g_q4_vk_cancel) { finish = "stop"; break; }
        gids[gn++] = next_tok;
        char piece[256];
        int pl = q4_tok_piece(&rt->meta.tok, next_tok, piece, sizeof piece);
        if (pl < 0) pl = 0;
        piece[pl] = 0;
        if (next_tok == rt->meta.hp.eos_token_id || next_tok == rt->meta.hp.pad_token_id) {
          fprintf(stdout, "{\"token\":%d,\"text\":\"\"}\n", next_tok); fflush(stdout);
          finish = "stop"; break;
        }
        sb_addn(&full, piece, (size_t)pl);
        sb line_out = {0};
        sb_fmt(&line_out, "{\"token\":%d,\"text\":", next_tok);
        json_quote(&line_out, piece);
        sb_add(&line_out, "}\n");
        fwrite(line_out.p, 1, line_out.n, stdout); fflush(stdout);
        free(line_out.p);
        if (gn >= max_n || rt->pos >= rt->ctx_cap) break;
        if (q4_vk_forward_chunk(rt, &next_tok, 1, &next_tok) != 0) break;
      }
      sb end_out = {0};
      sb_add(&end_out, "{\"prompt_ids\":[");
      for (int i = 0; i < pn; i++) sb_fmt(&end_out, i ? ",%d" : "%d", pids[i]);
      sb_add(&end_out, "],\"ids\":[");
      for (int i = 0; i < gn; i++) sb_fmt(&end_out, i ? ",%d" : "%d", gids[i]);
      sb_add(&end_out, "],\"text\":");
      json_quote(&end_out, full.p ? full.p : "");
      sb_fmt(&end_out, ",\"finish\":\"%s\"}\n", finish);
      fwrite(end_out.p, 1, end_out.n, stdout); fflush(stdout);
      free(end_out.p); free(full.p);
      json_free(req);
    }
    free(pids); free(gids); free(line);
    q4_vk_free(rt); free(rt);
    return 0;
  }

  // Prompt generation mode
  if (!prompt) prompt = "The capital of France is";
  int32_t ids[4096];
  int n_in = q4_tok_encode(&rt->meta.tok, prompt, 1, ids, 4096);
  if (n_in <= 0) { fprintf(stderr, "qwen4-vk: empty prompt\n"); q4_vk_free(rt); free(rt); return 1; }
  double t0 = q4_vk_now_ms();
  int32_t tok = 0;
  if (q4_vk_prefill(rt, ids, n_in, &tok) != 0) { fprintf(stderr, "qwen4-vk: prefill failed\n"); q4_vk_free(rt); free(rt); return 1; }
  double t_pp = q4_vk_now_ms() - t0;

  double t1 = q4_vk_now_ms();
  int n_gen = 0;
  for (int g = 0; g < max_tokens; g++) {
    char pbuf[256];
    int pl = q4_tok_piece(&rt->meta.tok, tok, pbuf, sizeof pbuf);
    if (pl > 0) fwrite(pbuf, 1, (size_t)pl, stdout);
    fflush(stdout);
    n_gen++;
    if (tok == rt->meta.hp.eos_token_id || tok == rt->meta.hp.pad_token_id) break;
    if (g + 1 < max_tokens && rt->pos < rt->ctx_cap) {
      int32_t nxt = 0;
      if (q4_vk_forward_chunk(rt, &tok, 1, &nxt) != 0) break;
      tok = nxt;
    } else if (rt->pos >= rt->ctx_cap) {
      break;
    }
  }
  double t_tg = q4_vk_now_ms() - t1;
  printf("\n\nqwen4-vk: device='%s' | prompt=%d (%.1f ms, %.1f tok/s) | gen=%d (%.1f ms, %.2f tok/s)\n",
         rt->vk.dev_name, n_in, t_pp, n_in * 1000.0 / (t_pp > 1e-6 ? t_pp : 1e-6),
         n_gen, t_tg, n_gen * 1000.0 / (t_tg > 1e-6 ? t_tg : 1e-6));
  q4_vk_free(rt); free(rt);
  return 0;
}
