// ec_av_backend.h — Cross-Platform GPU A/V Compute Hooks (CUDA / Vulkan SPIR-V 1.3 / Metal MSL)
// Declared once here and implemented by:
//   - CUDA:   creative/ec_dit.cu (delegates to shared CUDA kernels)
//   - Vulkan: creative/backends/ec_backend_vulkan.c (SPIR-V 1.3 ec_av_ops.comp)
//   - Metal:  creative/backends/ec_backend_metal.mm (MSL ec_creative.metal)

#pragma once

#include "../ec_hal.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// 1. Sana O(N * D^2) ReLU Linear Attention (100% GPU-resident across CUDA, Vulkan, and Metal)
int ec_backend_sana_linear_attn_f16(
    const __half *Q_h, const __half *K_h, const __half *V_h,
    float *kv_scratch, float *z_scratch,
    float *O_f32, __half *O_f16,
    int N, int N_pad, int H, int D, cudaStream_t stream);

// 2. Sana Mix-FFN 3x3 Depthwise Spatial Conv + SiLU (100% GPU-resident across CUDA, Vulkan, Metal)
int ec_backend_dwconv3x3_silu_f16(
    const float *x, const float *dw_w,
    float *y_f32, __half *y_f16,
    int H_sp, int W_sp, int C, cudaStream_t stream);

// 3. Bidirectional Dual-Stream Audio<->Video Cross-Attention (Video<-Audio AND optional Audio<-Video)
int ec_backend_av_cross_attn_f16(
    const __half *Qv_h, const __half *Kv_h, const __half *Vv_h,
    const __half *Qa_h, const __half *Ka_h, const __half *Va_h,
    float *Ov_f32, __half *Ov_f16,
    float *Oa_f32, __half *Oa_f16,
    int Lv, int La, int Lv_pad, int La_pad,
    int H, int D, float scale, cudaStream_t stream);

// 4. Fused Per-Row Dynamic INT8 Quantization (+ optional in-flight GELU before quant)
//    Exactly 1 of (src_f32, src_f16) is non-NULL. cols must be divisible by 4.
int ec_backend_quant_row_i8(
    const float *src_f32, const __half *src_f16,
    int8_t *dst_i8, float *dst_sc,
    int rows, int cols, int apply_gelu, cudaStream_t stream);

#ifdef __cplusplus
}
#endif
