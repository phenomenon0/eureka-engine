// backends/metal/llb_inkling_metal.h — Metal 3.2 / Metal 4 HAL Bridge & ABI for Inkling 2 Mini ("infling")
// - Pairs 1:1 with backends/metal/llb_inkling_metal.metal (10 Apple Silicon SIMD kernels)
// - Wires InkHalHooks (INK_BACKEND_METAL) cleanly on macOS / Apple Silicon and compiles cleanly everywhere
#ifndef LLB_INKLING_METAL_H
#define LLB_INKLING_METAL_H

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "../../host/llb_inkling_fmt.h"

// Exact C ABI mirror of InkMtlParams / InkMtlExpDev in backends/metal/llb_inkling_metal.metal
typedef struct {
  uint32_t u0, u1, u2, u3, u4, u5;
  float    f0, f1;
} InkMtlParamsHost;

typedef struct {
  uint64_t byte_off;
  uint32_t dn_off;
  uint32_t codes;
} InkMtlExpDevHost;

#define INK_MTL_SHADER_COUNT 10
static inline const char* ink_mtl_kernel_name(int idx) {
  static const char* const kNames[INK_MTL_SHADER_COUNT] = {
    "ink_mtl_rms_norm",
    "ink_mtl_linear_q8row",
    "ink_mtl_linear_s5k",
    "ink_mtl_linear_bf16",
    "ink_mtl_moe_route_topk8",
    "ink_mtl_moe_sf4_gu_situ",
    "ink_mtl_moe_sf4_dn",
    "ink_mtl_flash_gqa",
    "ink_mtl_sconv4_seq",
    "ink_mtl_loop_ctrl_apply",
  };
  return (idx >= 0 && idx < INK_MTL_SHADER_COUNT) ? kNames[idx] : NULL;
}

#ifdef __APPLE__
extern int ink_mtl_apple_available(void);
extern int ink_mtl_apple_run_main(int argc, char** argv);
#endif

static inline int ink_mtl_hal_available(void) {
#ifdef __APPLE__
  return ink_mtl_apple_available();
#else
  return 0;
#endif
}

static inline int ink_mtl_hal_run_main(int argc, char** argv) {
#ifdef __APPLE__
  return ink_mtl_apple_run_main(argc, argv);
#else
  (void)argc; (void)argv;
  fprintf(stderr, "inkling-metal: Metal backend requires macOS / Apple Silicon (compiled shader ABI ready: %d kernels)\n",
    INK_MTL_SHADER_COUNT);
  return 1;
#endif
}

static inline void ink_metal_register_hal(void) {
  InkHalHooks h;
  memset(&h, 0, sizeof h);
  h.kind = INK_BACKEND_METAL;
  h.name = "metal-4-msl";
  h.available = ink_mtl_hal_available;
  h.run_main = ink_mtl_hal_run_main;
  ink_hal_register(&h, 1);
}

#endif // LLB_INKLING_METAL_H
