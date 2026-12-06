// backends/metal/llb_gemma4_metal.h — Native Apple Silicon Metal 4 HAL Bridge & Runtime ABI
// for Gemma-4-26B-A4B (`gemma4`):
//   - Pairs 1:1 with backends/metal/llb_gemma4_metal.metal (14 Apple Silicon SIMDGroup kernels)
//   - Shares host/llb_gemma4_fmt.h (658-tensor GGUF v2/v3 parser, g4_gguf_is_gemma4, SPM-BPE tokenizer)
//   - Covers Q5_K/Q6_K/Q6K_SPLIT/Q8_0/Q8_SPLIT/Q5_1 GEMV + simdgroup_multiply_accumulate TC prefill,
//     5:1 hybrid SWA (hd=256, ring=1024) + Full (hd=512, V=K) GQA, zero-centered RMSNorm,
//     proportional rope_freqs, layer_output_scale, softcap(30.0), and 128E Top-8 MoE + shared MLP!
#ifndef LLB_GEMMA4_METAL_H
#define LLB_GEMMA4_METAL_H

#if !defined(_POSIX_C_SOURCE) && !defined(__APPLE__) && !defined(_WIN32)
#define _POSIX_C_SOURCE 200809L
#endif

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "../../host/llb_gemma4_fmt.h"

#ifdef __cplusplus
extern "C" {
#endif

// Exact C ABI mirror of G4MtlParams in backends/metal/llb_gemma4_metal.metal
typedef struct {
  uint32_t u0, u1, u2, u3, u4, u5, u6, u7;
  uint64_t s0, s1;
  float    f0, f1;
} G4MtlParamsHost;

typedef struct {
  float  d;
  float  s;
  int8_t qs[32];
} G4MtlBlockQ8_1Host;

#define G4_MTL_KERNEL_COUNT 14
static inline const char* g4_mtl_kernel_name(int idx) {
  static const char* const kNames[G4_MTL_KERNEL_COUNT] = {
    "g4_mtl_embed_scale",
    "g4_mtl_rmsnorm_q8",
    "g4_mtl_post_attn_prep_ffn",
    "g4_mtl_post_ffn_combine_scale",
    "g4_mtl_linear_q5k",
    "g4_mtl_linear_q6k",
    "g4_mtl_linear_q8_0",
    "g4_mtl_linear_q5_1",
    "g4_mtl_tc_gemm_f16",
    "g4_mtl_qkv_norm_rope_kv",
    "g4_mtl_flash_gqa",
    "g4_mtl_moe_router_topk8",
    "g4_mtl_moe_gu_geglu",
    "g4_mtl_moe_dn_reduce",
  };
  return (idx >= 0 && idx < G4_MTL_KERNEL_COUNT) ? kNames[idx] : NULL;
}

static inline int g4_mtl_is_gemma4(const char* gguf_path) {
  return g4_gguf_is_gemma4(gguf_path);
}

#ifdef __APPLE__
extern int g4_mtl_apple_available(void);
extern int g4_mtl_apple_run_main(int argc, char** argv);
#endif

static inline int g4_mtl_available(void) {
#ifdef __APPLE__
  return g4_mtl_apple_available();
#else
  return 0;
#endif
}

static inline int llb_gemma4_metal_main(int argc, char** argv) {
#ifdef __APPLE__
  return g4_mtl_apple_run_main(argc, argv);
#else
  (void)argc; (void)argv;
  fprintf(stderr, "gemma4-metal: Metal 4 backend requires macOS / Apple Silicon (ABI ready: %d SIMDGroup kernels)\n",
          G4_MTL_KERNEL_COUNT);
  return 1;
#endif
}

#ifdef __cplusplus
}
#endif

#endif // LLB_GEMMA4_METAL_H
