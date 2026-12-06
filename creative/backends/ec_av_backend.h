// ec_av_backend.h — Cross-Platform GPU A/V Compute Hooks (CUDA / Vulkan SPIR-V 1.3 / Metal MSL / WebGPU WGSL)
// Declared once here and implemented by:
//   - CUDA:   creative/ec_dit.cu (delegates to shared CUDA kernels)
//   - Vulkan: creative/backends/ec_backend_vulkan.c (SPIR-V 1.3 ec_av_ops.comp)
//   - Metal:  creative/backends/ec_backend_metal.mm (MSL ec_creative.metal)
//   - WebGPU: creative/backends/shaders/ec_av_ops.wgsl (WGSL 1.0 parity module)

#pragma once

#include "../ec_hal.h"
#include "../ec_flow.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// 1. Sana O(N * D^2) ReLU Linear Attention (100% GPU-resident across all 4 backends)
int ec_backend_sana_linear_attn_f16(
    const __half *Q_h, const __half *K_h, const __half *V_h,
    float *kv_scratch, float *z_scratch,
    float *O_f32, __half *O_f16,
    int N, int N_pad, int H, int D, cudaStream_t stream);

// 2. Sana Mix-FFN 3x3 Depthwise Spatial Conv + SiLU (100% GPU-resident across all 4 backends)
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

// 5. Wave 3: Fused GPU 1D Causal/Dilated Conv1D + Snake Activation (Oobleck / BigVGAN / Stable Audio)
//    x[Cin, T], w[Cout, Cin, K], optional bias[Cout], optional snake_alpha[Cout] -> y[Cout, T]
int ec_backend_causal_conv1d_snake_f32(
    const float *x, const float *w, const float *bias, const float *snake_alpha,
    float *y, int Cin, int Cout, int T, int K, int dilation, cudaStream_t stream);

// 6. Wave 3: Zero-Atomic Gather GPU iSTFT + Windowed Overlap-Add Synthesis (Vocos / ACE-Step / LTX-2.3)
//    spec_re[n_frames, n_fft/2 + 1], spec_im[n_frames, n_fft/2 + 1], window[n_fft]
//    -> wav[(n_frames - 1) * hop + n_fft]
int ec_backend_istft_overlap_add_f32(
    const float *spec_re, const float *spec_im, const float *window,
    float *wav_out, int n_frames, int n_fft, int hop, cudaStream_t stream);

// 7. Wave 3: GPU-Resident Tiled 3D Causal Video VAE Conv (Kt x 3 x 3 + optional bias + optional SiLU)
//    x[Cin, T, H, W], w[Cout, Cin, Kt, 3, 3], optional bias[Cout] -> y[Cout, T, H, W]
int ec_backend_causal_conv3d_tiled_f32(
    const float *x, const float *w, const float *bias,
    float *y, int Cin, int Cout, int T, int H, int W, int Kt,
    int apply_silu, cudaStream_t stream);

// 8. Wave 4: GPU-Resident Velocity Residual Blend: v[i] = (x[i] - h[i]) * scale
int ec_backend_vel_blend_f32(
    const float *x, const float *h, float *v, float scale,
    size_t n_elems, cudaStream_t stream);

// 9. Wave 4: Zero-Atomic GPU L1 Relative Delta Stats: stats2[0] = sum(|a-b|), stats2[1] = sum(|b|)
int ec_backend_l1_rel_delta_f32(
    const float *a, const float *b, float *stats2,
    size_t n_elems, cudaStream_t stream);

// 10. Wave 4: GPU-Resident Rectified-Flow ODE Sampler Step (Euler / DPM++ 2M / 3rd-Order UniPC)
int ec_backend_rf_sampler_step_f32(
    float *x, const float *v, float *prev_x, float *prev_h0, float *prev_h1,
    size_t n_elems, const ec_rf_step_coeffs_t *c, cudaStream_t stream);

#ifdef __cplusplus
}
#endif
