// ec_dit_blocks.cuh — Shared DiT / ViT / Transformer Block Helpers (CUDA + Vulkan + Metal HAL)
// Built on creative/ec_dit_common.cuh + creative/ec_ops.h so Creative (FLUX/SD3.5/Sana/Hunyuan/
// CogVideoX/TRELLIS.2/Idol) and Vision (SAM 3 / DETR / DINOv3 / Depth Anything) engines compose
// standard Transformer/DiT blocks with ZERO per-model kernel or boilerplate copy-paste.
#pragma once

#include "ec_dit_common.cuh"
#include "ec_ops.h"

#ifdef __cplusplus
extern "C" {
#endif

// Standard Pre-Norm GELU MLP block (optionally AdaLN-modulated, optionally scaled/gated residual):
//   xn   = LayerNorm(x, ln_w, ln_b, adaln_scale, adaln_shift, eps) -> BF16
//   h    = act(xn @ fc1_w^T + fc1_b) -> BF16    (use_erf ? GELU-erf : GELU-tanh)
//   out  = h @ fc2_w^T + fc2_b -> F32
//   if gate: x += out * gate; else: x += out
static inline void ec_dit_mlp_gelu_bf16(
    float *x_f32,
    const float *ln_w, const float *ln_b,
    const float *adaln_scale, const float *adaln_shift, const float *gate_vec,
    const uint16_t *fc1_w, const float *fc1_b,
    const uint16_t *fc2_w, const float *fc2_b,
    uint16_t *xn_bf16, float *fc1_f32, uint16_t *mlp_bf16, float *tmp_f32,
    int N, int dim, int ffn_dim, float eps, int use_erf, cudaStream_t stream) {
  ec_ops_layernorm_adaln(x_f32, ln_w, ln_b, adaln_scale, adaln_shift, NULL, xn_bf16, N, dim, eps, stream);
  ec_ops_gemm_bf16(xn_bf16, fc1_w, fc1_b, fc1_f32, NULL, N, ffn_dim, dim, stream);
  if (use_erf) ec_ops_gelu_erf_bf16(fc1_f32, mlp_bf16, (long)N * ffn_dim, stream);
  else         ec_ops_gelu_tanh_bf16(fc1_f32, mlp_bf16, (long)N * ffn_dim, stream);
  ec_ops_gemm_bf16(mlp_bf16, fc2_w, fc2_b, tmp_f32, NULL, N, dim, ffn_dim, stream);
  if (gate_vec) ec_ops_add_scaled_vec(x_f32, tmp_f32, gate_vec, N, dim, stream);
  else          ec_ops_add_inplace(x_f32, tmp_f32, (long)N * dim, stream);
}

// Standard Pre-Norm SwiGLU MLP block (optionally RMSNorm or LayerNorm + AdaLN + gated residual):
//   xn   = Norm(x) -> BF16
//   g    = xn @ w_gate^T (+ b_gate), u = xn @ w_up^T (+ b_up)
//   h    = SiLU(g) * u -> BF16
//   out  = h @ w_down^T (+ b_down) -> F32
//   if gate_vec: x += out * gate_vec; else: x += out
static inline void ec_dit_mlp_swiglu_bf16(
    float *x_f32,
    const float *norm_w, const float *norm_b, int use_rmsnorm,
    const float *adaln_scale, const float *adaln_shift, const float *gate_vec,
    const uint16_t *w_gate, const float *b_gate,
    const uint16_t *w_up,   const float *b_up,
    const uint16_t *w_down, const float *b_down,
    uint16_t *xn_bf16, float *g_f32, float *u_f32, uint16_t *mlp_bf16, float *tmp_f32,
    int N, int dim, int ffn_dim, float eps, cudaStream_t stream) {
  if (use_rmsnorm) {
    ec_ops_rmsnorm_adaln(x_f32, norm_w, adaln_scale, adaln_shift, NULL, xn_bf16, N, dim, eps, stream);
  } else {
    ec_ops_layernorm_adaln(x_f32, norm_w, norm_b, adaln_scale, adaln_shift, NULL, xn_bf16, N, dim, eps, stream);
  }
  ec_ops_gemm_bf16(xn_bf16, w_gate, b_gate, g_f32, NULL, N, ffn_dim, dim, stream);
  ec_ops_gemm_bf16(xn_bf16, w_up,   b_up,   u_f32, NULL, N, ffn_dim, dim, stream);
  ec_ops_silu_mul_bf16(g_f32, u_f32, mlp_bf16, (long)N * ffn_dim, stream);
  ec_ops_gemm_bf16(mlp_bf16, w_down, b_down, tmp_f32, NULL, N, dim, ffn_dim, stream);
  if (gate_vec) ec_ops_add_scaled_vec(x_f32, tmp_f32, gate_vec, N, dim, stream);
  else          ec_ops_add_inplace(x_f32, tmp_f32, (long)N * dim, stream);
}

// DINOv3-ViT Self-Attention Block (LayerNorm -> QKV (fused or split) -> 2D RoPE -> FA2 -> Proj -> LayerScale):
// Supports both fused qkv_w [3*dim, dim] (DINOv3-ViT-L/16) and split q/k/v_w [dim, dim] (DINOv3-ViT-H+/16).
static inline void ec_dit_dino_attn_block_bf16(
    float *x_f32,
    const float *n1_w, const float *n1_b,
    const uint16_t *qkv_w, const float *qkv_b,
    const uint16_t *q_w, const float *q_b,
    const uint16_t *k_w, const float *k_b,
    const uint16_t *v_w, const float *v_b,
    const uint16_t *proj_w, const float *proj_b, const float *gamma1,
    uint16_t *xn_bf16, float *qkv_or_q, float *k_buf, float *v_buf,
    uint16_t *Q_bf, uint16_t *K_bf, uint16_t *V_bf,
    uint16_t *ao_bf16, float *tmp_f32,
    int N, int N_pad, int H, int dim, int n_prefix, int grid_hw, float eps, cudaStream_t stream) {
  const int D = dim / H;
  ec_ops_layernorm_adaln(x_f32, n1_w, n1_b, NULL, NULL, NULL, xn_bf16, N, dim, eps, stream);
  if (qkv_w) {
    ec_ops_gemm_bf16(xn_bf16, qkv_w, qkv_b, qkv_or_q, NULL, N, 3 * dim, dim, stream);
    ec_ops_dino_qkv_rope_bf16(qkv_or_q, NULL, NULL, 1, Q_bf, K_bf, V_bf, N, N_pad, H, n_prefix, grid_hw, stream);
  } else {
    ec_ops_gemm_bf16(xn_bf16, q_w, q_b, qkv_or_q, NULL, N, dim, dim, stream);
    ec_ops_gemm_bf16(xn_bf16, k_w, k_b, k_buf,    NULL, N, dim, dim, stream);
    ec_ops_gemm_bf16(xn_bf16, v_w, v_b, v_buf,    NULL, N, dim, dim, stream);
    ec_ops_dino_qkv_rope_bf16(qkv_or_q, k_buf, v_buf, 0, Q_bf, K_bf, V_bf, N, N_pad, H, n_prefix, grid_hw, stream);
  }
  ec_ops_fa2_bf16(Q_bf, K_bf, V_bf, NULL, ao_bf16, N, N, N_pad, N_pad, H, H, D, 1.0f / sqrtf((float)D), 0, stream);
  ec_ops_gemm_bf16(ao_bf16, proj_w, proj_b, tmp_f32, NULL, N, dim, dim, stream);
  if (gamma1) ec_ops_add_scaled_vec(x_f32, tmp_f32, gamma1, N, dim, stream);
  else        ec_ops_add_inplace(x_f32, tmp_f32, (long)N * dim, stream);
}

#ifdef __cplusplus
}
#endif
