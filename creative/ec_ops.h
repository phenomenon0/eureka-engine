// ec_ops.h — Unified High-Throughput Native PTX Ampere+ Operator Core
// Shared across FLUX.2-klein-4B, ACE-Step 1.5, TRELLIS.2, and Wan 2.2.
// 100% pure C11/CUDA PTX (m16n8k16 BF16 Tensor Cores + cp.async double buffering).
// Zero cuBLAS, zero ggml, zero external ML libraries.

#pragma once

#include "ec_hal.h"
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// 1. Unified High-Throughput BF16 TensorCore GEMM:
//    Y[M, N] = X_bf16[M, K] @ W_bf16[N, K]^T + optional bias[N]
//    Auto-dispatches:
//      - Vectorized warp-reduced BF16 GEMV for M <= 4 (timestep/modulation MLPs)
//      - Double-buffered cp.async BM=128xBN=128xBK=32 (8-warp, L2-swizzled) for M>=64, N>=64
//      - Bank-conflict-free BM=64xBN=64xBK=32 fallback for small/unaligned/odd-K shapes
int ec_ops_gemm_bf16(
    const uint16_t *X, const uint16_t *W, const float *bias,
    float *Y_f32, uint16_t *Y_bf16,
    int M, int N, int K, cudaStream_t stream);

// 2. Unified Native BF16 TensorCore FlashAttention-2 (D = 64 or 128, full / GQA / sliding-window):
//    Q: [Hq, Lq_pad, D] BF16, K/V: [Hkv, Lkv_pad, D] BF16
//    -> O_f32: optional [Lq, Hq*D] F32, O_bf16: optional [Lq, Hq*D] BF16
//    Supports arbitrary Lq != Lkv (self- and cross-attention), GQA (Hq % Hkv == 0),
//    and optional symmetric sliding window (window > 0: |k - q| <= window; window <= 0: full).
int ec_ops_fa2_bf16(
    const uint16_t *Q, const uint16_t *K, const uint16_t *V,
    float *O_f32, uint16_t *O_bf16,
    int Lq, int Lkv, int Lq_pad, int Lkv_pad,
    int Hq, int Hkv, int D, float scale, int window,
    cudaStream_t stream);

// 3. GPU-Resident Activation & Flow-Matching CFG/Euler Kernels (Zero Host Roundtrips!)
int ec_ops_silu_f32_to_bf16(const float *src, uint16_t *dst, long n, cudaStream_t stream);

// Wan 2.2 GPU-resident CFG + Euler + FasterCache delta reuse:
//   mode=0 (no CFG):          xt -= dt * vp
//   mode=1 (full CFG + save): d = vp - vn; delta_cache = d; xt -= dt * (vn + cfg * d)
//   mode=2 (FasterCache):     xt -= dt * (vp + (cfg - 1) * delta_cache)
int ec_ops_wan_cfg_euler(
    float *xt, const float *vp, const float *vn, float *delta_cache,
    long n, float dt, float cfg_scale, int mode, cudaStream_t stream);

// TRELLIS.2 GPU-resident CFG + x0-space variance rescale (guidance_rescale=0.7) + Euler step:
//   use_cfg=0: xt -= dt * vp
//   use_cfg=1: single-CTA exact double-precision variance rescale + Euler in-place on GPU
int ec_ops_trellis_cfg_euler(
    float *xt, const float *vp, const float *vn,
    int n, float dt, float t_cur, float cfg_scale,
    float guidance_rescale, float sigma_min, int use_cfg,
    cudaStream_t stream);

// 4. v15 "Comfy-Crusher" Group-Scaled Q8_G64 (m16n8k32 INT8 TensorCore, 130+ TOPS) & Implicit-GEMM NHWC 2D Conv:
//    Quantizes BF16 [rows, cols] (cols % 64 == 0) into symmetric per-64-group int8_t [rows, cols] + float scales [rows, cols/64].
int ec_ops_quantize_bf16_q8g64(
    const uint16_t *src_bf16, int8_t *dst_q8, float *dst_sc,
    int rows, int cols, cudaStream_t stream);

int ec_ops_dequant_q8g64_bf16(
    const int8_t *src_q8, const float *src_sc, uint16_t *dst_bf16,
    int rows, int cols, cudaStream_t stream);

int ec_ops_gemm_q8g64(
    const int8_t *X_q8, const float *x_sc,
    const int8_t *W_q8, const float *w_sc,
    const float *bias, float *Y_f32, uint16_t *Y_bf16,
    int M, int N, int K, cudaStream_t stream);

//    Implicit-GEMM NHWC 3x3 (pad=1, stride=1) BF16 TensorCore Conv2D (zero im2col, zero transpose, fused bias + residual!):
//    X_nhwc: [H*W, Cin] BF16 (Cin % 32 == 0), W_ohwi: [Cout, 9*Cin] BF16 (Cout % 64 == 0).
int ec_ops_conv2d_3x3_nhwc_bf16(
    const uint16_t *X_nhwc, const uint16_t *W_ohwi,
    const float *bias, const float *res_f32,
    float *Y_f32, uint16_t *Y_bf16,
    int H, int W, int Cin, int Cout, cudaStream_t stream);

// 5. Shared GPU RMSNorm & LayerNorm (+ optional affine weight/bias + optional AdaLN scale/shift -> F32 and/or BF16):
int ec_ops_rmsnorm_adaln(
    const float *x, const float *w,
    const float *scale, const float *shift,
    float *y_f32, uint16_t *y_bf16,
    int rows, int dim, float eps, cudaStream_t stream);

int ec_ops_layernorm_adaln(
    const float *x, const float *w, const float *b,
    const float *scale, const float *shift,
    float *y_f32, uint16_t *y_bf16,
    int rows, int dim, float eps, cudaStream_t stream);

// 6. v16 "Taste & Mastery" Native Operators:
//    - Pure IEEE FP32 SGEMM for AutoencoderOobleck 1D Stereo Audio VAE (zero BF16 stereo phase smear!)
//    - CFG-Zero* optimal scalar projection (Fan et al. arXiv:2503.18886 — kills high-CFG oversaturation!)
//    - Exact Exponential Integrator RES-Multistep (phi_1/phi_2 in log-sigma space, 0 extra NFEs!)
int ec_ops_gemm_f32(
    const float *X, const float *W, const float *bias,
    float *Y_f32, int M, int N, int K, cudaStream_t stream);

int ec_ops_cfg_zerostar_vel(
    const float *vp, const float *vn, float *v_out,
    long n, float cfg_scale, int zero_init_step, cudaStream_t stream);

int ec_ops_res_multistep_step(
    float *xt, const float *v_cur, float *old_x0,
    long n, float sigma_cur, float sigma_next, float h_prev, int has_prev,
    cudaStream_t stream);

// 7. v19 Turbo Fused Q8_G64 Quantizers, Native BF16 SageAttention-I8 & Shared Split-D VAE Mid-Attention
int ec_ops_f32_to_q8g64(
    const float *src_f32, int8_t *dst_q8, float *dst_sc,
    int rows, int cols, cudaStream_t stream);

int ec_ops_rmsnorm_adaln_q8g64(
    const float *x, const float *w, const float *scale, const float *shift,
    int8_t *dst_q8, float *dst_sc,
    int rows, int dim, float eps, cudaStream_t stream);

int ec_ops_layernorm_adaln_q8g64(
    const float *x, const float *w, const float *b,
    const float *scale, const float *shift,
    int8_t *dst_q8, float *dst_sc,
    int rows, int dim, float eps, cudaStream_t stream);

// interleaved_2h=1: gate is [rows, 2*cols] (first cols = gate, second cols = up; up ignored)
// interleaved_2h=0: gate is [rows, cols], up is [rows, cols]
int ec_ops_swiglu_q8g64(
    const float *gate, const float *up,
    int8_t *dst_q8, float *dst_sc,
    int rows, int cols, int interleaved_2h, cudaStream_t stream);

// Native BF16-input SageAttention-I8 (zero FP16 clamping overflow, GQA + optional sliding window).
// Optional caller scratch buffers make this 100% CUDA-Graph-capture safe; if NULL, uses reusable internal scratch.
int ec_ops_sage_attn_bf16(
    const uint16_t *Q, const uint16_t *K, const uint16_t *V,
    int8_t *q_i8_opt, int8_t *k_i8_opt, float *q_sc_opt, float *k_sc_opt, float *k_mean_opt,
    float *O_f32, uint16_t *O_bf16,
    int Lq, int Lkv, int Lq_pad, int Lkv_pad,
    int Hq, int Hkv, int D, float scale, int window,
    cudaStream_t stream);

// Shared Split-D BF16 TensorCore FlashAttention-2 for VAE mid_block (D=512 single-head spatial self-attention)
int ec_ops_split_d_attn_bf16(
    const uint16_t *Q_bf, const uint16_t *K_bf, const uint16_t *V_bf,
    uint16_t *O_bf, int S, int D, float scale, cudaStream_t stream);

// 8. v19 Per-Row/Per-Channel W8A8 INT8 TensorCore GEMM (3-stage cp.async, 225+ TOPS on sm_86!)
int ec_ops_quantize_bf16_i8_row(
    const uint16_t *src_bf16, int8_t *dst_i8, float *dst_sc,
    int rows, int cols, cudaStream_t stream);

int ec_ops_f32_to_i8_row(
    const float *src_f32, int8_t *dst_i8, float *dst_sc,
    int rows, int cols, cudaStream_t stream);

int ec_ops_rmsnorm_adaln_i8_row(
    const float *x, const float *w, const float *scale, const float *shift,
    int8_t *dst_i8, float *dst_sc,
    int rows, int dim, float eps, cudaStream_t stream);

int ec_ops_layernorm_adaln_i8_row(
    const float *x, const float *w, const float *b,
    const float *scale, const float *shift,
    int8_t *dst_i8, float *dst_sc,
    int rows, int dim, float eps, cudaStream_t stream);

int ec_ops_gemm_w8a8(
    const int8_t *X_i8, const float *x_sc,
    const int8_t *W_i8, const float *w_sc,
    const float *bias, float *Y_f32, uint16_t *Y_bf16,
    int M, int N, int K, cudaStream_t stream);

// 9. Shared NHWC AutoencoderKL VAE & RF-SDE Primitives (deduplicated across FLUX.2 & Z-Image)
int ec_ops_nhwc_gn_silu_bf16(
    const float *x_nhwc, float *stats64_d, const float *gamma, const float *beta,
    uint16_t *y_bf16, int M, int C, float eps, int apply_silu, cudaStream_t stream);

int ec_ops_upsample2x_nhwc_bf16(
    const float *x_nhwc, uint16_t *y_bf16, int H, int W, int C, cudaStream_t stream);

int ec_ops_vae_conv_out_rgb8_nhwc(
    const uint16_t *X_nhwc, const uint16_t *W_ohwi, const float *bias,
    uint8_t *out_rgb, int H, int W, cudaStream_t stream);

int ec_ops_rf_sde_step(
    float *xt, const float *vt, long n,
    float sigma, float sigma_next, float c_keep, float gamma, uint32_t eta_seed,
    cudaStream_t stream);

// 10. Shared Elementwise Tensor, Activation, LayerNorm-SiLU & DINOv3 2D RoPE Primitives
//     (Deduplicated across TRELLIS.2, Idol, FLUX.2, Wan 2.2, LTX-2, ACE-Step, Z-Image & Vision)
int ec_ops_f32_to_bf16(const float *src, uint16_t *dst, long n, cudaStream_t stream);
int ec_ops_bf16_to_f32(const uint16_t *src, float *dst, long n, cudaStream_t stream);
int ec_ops_add_inplace(float *dst, const float *src, long n, cudaStream_t stream);
int ec_ops_add_scaled_vec(float *dst, const float *src, const float *scale, int rows, int dim, cudaStream_t stream);
int ec_ops_add_vec(const float *a, const float *b, float *out, int n, cudaStream_t stream);
int ec_ops_silu_mul_bf16(const float *gate, const float *up, uint16_t *out, long n, cudaStream_t stream);
int ec_ops_gelu_tanh_bf16(const float *src, uint16_t *dst, long n, cudaStream_t stream);
int ec_ops_gelu_erf_bf16(const float *src, uint16_t *dst, long n, cudaStream_t stream);
int ec_ops_layernorm_adaln_ex(
    const float *x, const float *w, const float *b,
    const float *scale, const float *shift,
    float *y_f32, uint16_t *y_bf16,
    int rows, int dim, float eps, int apply_silu, cudaStream_t stream);
// DINOv3 2D RoPE (D=64): interleaved=1 expects q_in=[N, 3, H, 64] (k_in/v_in ignored);
// interleaved=0 expects split q_in/k_in/v_in=[N, H, 64]. Writes [H, N_pad, 64] BF16.
int ec_ops_dino_qkv_rope_bf16(
    const float *q_in, const float *k_in, const float *v_in, int interleaved,
    uint16_t *Q, uint16_t *K, uint16_t *V,
    int N, int N_pad, int H, int n_prefix, int grid_hw, cudaStream_t stream);

#ifdef __cplusplus
}
#endif
