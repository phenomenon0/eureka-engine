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

// 11. Wave 5: W4A8 Packed INT4 Weight Quantization (per-group-64 scales, half VRAM/BW of W8A8!)
//     Pack layout: for each 32-weight sub-block k=32*b..32*b+31, 16 bytes j=0..15 store:
//       low nibble [3:0]  = 4-bit two's complement of q[32*b + j]      in [-7..+7]
//       high nibble [7:4] = 4-bit two's complement of q[32*b + 16 + j] in [-7..+7]
//     dst_i4: [rows, cols/2] uint8_t, dst_sc: [cols/64, rows] float (group-major coalesced!).
int ec_backend_quant_w4_g64(
    const __half *src_f16, uint8_t *dst_i4, float *dst_sc,
    int rows, int cols, cudaStream_t stream);

// 12. Wave 5: W4A8 Packed INT4-Weight x INT8-Act TensorCore GEMM + Fused Epilogue
//     X_i8[M, K], x_sc[M], W_i4[N, K/2], w_sc[K/64, N], optional bias[N], optional res[M, N]
//     epilogue: 0=none, 1=bias, 2=bias+SiLU, 3=bias+GELU, 4=bias+residual(res)
int ec_backend_gemm_w4a8(
    const int8_t *X_i8, const float *x_sc,
    const uint8_t *W_i4, const float *w_sc,
    const float *bias, const float *res,
    float *Y_f32, __half *Y_f16,
    int M, int N, int K, int epilogue, cudaStream_t stream);

// 13. Wave 5: TaylorSeer 2nd-Order Polynomial Feature Forecast
//     out[i] = w0 * f0[i] + w1 * f1[i] + w2 * f2[i]  (zero host sync!)
int ec_backend_taylorseer_predict_f32(
    const float *f0, const float *f1, const float *f2, float *out,
    float w0, float w1, float w2, size_t n_elems, cudaStream_t stream);

// 14. Wave 5: SpargeAttn 16x16 Pooled Block-Importance Mask Generator
//     Emits mask_out[H * n_qb * n_kb] (uint8_t: 1=active, 0=skip) where
//     n_qb = (n_q + 15) / 16, n_kb = (n_kv + 15) / 16.
int ec_backend_sparge_mask_f16(
    const __half *Q_h, const __half *K_h, uint8_t *mask_out,
    int n_q, int n_kv, int n_q_pad, int n_kv_pad,
    int H, int D, float scale, float keep_ratio, int block_causal_size,
    cudaStream_t stream);

// 15. Wave 5: SageAttention-2 (Smooth-Q/K + INT8 IMMA Q*K^T + FP16 HMMA P*V) + Optional SpargeAttn
//     100% CUDA-Graph capture safe via caller scratch buffers (q_i8, k_i8, q_sc, k_sc, k_mean_buf).
//     k_mean_buf size: >= H * (2 * D + n_kv_pad) floats (holds k_mean[H,D], q_mean[H,D], k_bias[H,n_kv_pad]).
int ec_backend_sage_sparge_attn_f16(
    const __half *Q_h, const __half *K_h, const __half *V_h,
    int8_t *q_i8, int8_t *k_i8, float *q_sc, float *k_sc, float *k_mean_buf,
    const uint8_t *sparge_mask16,
    float *O_f32, __half *O_f16,
    int n_q, int n_kv, int n_q_pad, int n_kv_pad,
    int H, int D, float scale, int block_causal_size, cudaStream_t stream);

// 16. Wave 5: GPU-Resident CausVid Rolling KV-Cache Ring Append ([H, chunk_pad, D] -> [H, cap, D])
int ec_backend_causvid_kv_append_f16(
    __half *k_ring, __half *v_ring,
    const __half *chunk_k, const __half *chunk_v,
    int H, int cap_tokens, int chunk_tokens, int chunk_pad, int D, int write_pos,
    cudaStream_t stream);

// 17. Wave 5: TC-Accelerated 3D Causal Video VAE Conv (FP16 HMMA Implicit-GEMM on CUDA)
//     x_f16[T*H*W, Cin], w_f16[Cout, Kt*9*Cin], optional bias[Cout] -> y_f32[T*H*W, Cout] (+ opt y_f16)
int ec_backend_conv3d_causal_tc_f16(
    const __half *x_f16, const __half *w_f16, const float *bias,
    float *y_f32, __half *y_f16,
    int Cin, int Cout, int T, int H, int W, int Kt, int apply_silu,
    cudaStream_t stream);

// 18. Wave 5: Fast Realtime Latent Preview (TAEF1 2D & TAEHV 3D Tiny-AE -> RGB8)
//     latent_f32[T, C_lat, H_lat, W_lat] -> rgb8_out[T, H_lat*up_scale, W_lat*up_scale, 3]
//     w_enc_f16[32, C_lat * 9] (3x3 spatial latent encoder), w_dec_f16[3, 32] (RGB projection + upsample)
int ec_backend_tae_preview_rgb8(
    const float *latent_f32, const __half *w_enc_f16, const __half *w_dec_f16,
    float *mid_scratch, uint8_t *rgb8_out,
    int T, int C_lat, int H_lat, int W_lat, int up_scale, int is_video_3d,
    cudaStream_t stream);

#ifdef __cplusplus
}
#endif
