// ec_dit.h — Unified 100% Native Eureka Multi-Modal Flow-Matching DiT Engine
// One engine core runs Image (2D), Video (3D), Realtime Video (Block-Causal / KV-Ring),
// 3D Sparse O-Voxel (3D), and Music (1D) DiT blocks with CUDA Graph replay & MagCache.

#pragma once

#include "ec_hal.h"
#include "ec_kernels.cuh"
#include "ec_types.h"
#include "ec_flow.h"
#include "backends/ec_av_backend.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
  EC_DIT_ATTN_STANDARD    = 0, // Exact FA2 (FP16) or Fast SageAttn-I8
  EC_DIT_ATTN_LINEAR_RELU = 1, // Sana O(N * D^2) ReLU Linear Attention
} ec_dit_attn_mode_t;

typedef enum {
  EC_DIT_FFN_GELU      = 0, // Standard Bias+GELU MLP
  EC_DIT_FFN_MIX_DW3X3 = 1, // Sana Mix-FFN (Up -> 3x3 Depthwise Conv + SiLU -> Down)
} ec_dit_ffn_mode_t;

typedef enum {
  EC_DIT_QUANT_F16      = 0, // Standard FP16 TensorCore / CoopMat GEMM
  EC_DIT_QUANT_W8A8     = 1, // Dynamic per-row INT8 activations x per-row INT8 weights
  EC_DIT_QUANT_FP8_W8A8 = 2, // FP8_E4M3 checkpoint resident in W8A8 INT8 linear path
} ec_dit_quant_mode_t;

typedef struct {
  int32_t       dim;            // hidden size E = n_heads * head_dim
  int32_t       n_heads;
  int32_t       head_dim;       // 64 or 128
  int32_t       ffn_dim;        // e.g. 4 * dim
  int32_t       ndims;          // 1 (Music), 2 (Image), 3 (Video / 3D O-Voxel / MSRoPE)
  int32_t       axis_dims[3];   // RoPE dims per axis
  float         rope_theta;
  float         eps;
  int32_t       norm_mode;      // 0=LN, 1=RMSNorm, 2=RMSNorm*w
  int32_t       block_causal;   // 0=bidirectional, >0=chunk size (Self-Forcing realtime video)
  ec_modality_t modality;
  int32_t       attn_mode;      // ec_dit_attn_mode_t (0=FA2/Sage, 1=Sana Linear ReLU)
  int32_t       ffn_mode;       // ec_dit_ffn_mode_t  (0=GELU, 1=Mix-FFN 3x3 DWConv+SiLU)
  int32_t       grid_h;         // optional 2D spatial height for Mix-FFN (0 -> auto sqrt)
  int32_t       grid_w;         // optional 2D spatial width  for Mix-FFN (0 -> auto N/grid_h)
  int32_t       quant_mode;     // ec_dit_quant_mode_t (0=F16, 1=W8A8, 2=FP8_W8A8)
} ec_dit_cfg_t;

// Device weight pointers for a single DiT transformer block (F16 matrices, F32 norms/modulations)
typedef struct {
  __half *w_qkv;    // [3 * E, E]
  float  *b_qkv;    // [3 * E] (optional)
  __half *w_proj;   // [E, E]
  float  *b_proj;   // [E] (optional)
  __half *w_fc1;    // [ffn_dim, E]
  float  *b_fc1;    // [ffn_dim] (optional)
  __half *w_fc2;    // [E, ffn_dim]
  float  *b_fc2;    // [E] (optional)
  float  *qk_norm_q;// [head_dim] (optional)
  float  *qk_norm_k;// [head_dim] (optional)
  float  *dw_conv3x3; // [ffn_dim * 9] optional Sana Mix-FFN depthwise 3x3 kernel
  // adaLN-Zero conditioning vectors [E] for current timestep
  float  *shift_msa;
  float  *scale_msa;
  float  *gate_msa;
  float  *shift_mlp;
  float  *scale_mlp;
  float  *gate_mlp;
  ec_lora_t *lora_qkv; // optional hot-fused LoRA (NULL if none)
  // Optional W8A8 per-row INT8 quantized weights + scales (NULL -> fallback to FP16)
  int8_t *w_qkv_i8;    // [3 * E, E]
  float  *s_qkv_w;     // [3 * E]
  int8_t *w_proj_i8;   // [E, E]
  float  *s_proj_w;    // [E]
  int8_t *w_fc1_i8;    // [ffn_dim, E]
  float  *s_fc1_w;     // [ffn_dim]
  int8_t *w_fc2_i8;    // [E, ffn_dim]
  float  *s_fc2_w;     // [E]
} ec_dit_block_w_t;

// Reusable device workspace for zero-malloc step execution & CUDA Graph capture
typedef struct {
  int32_t n_tokens;
  int32_t n_pad;
  int32_t dim;
  int32_t ffn_dim;
  int32_t max_lora_rank;

  float  *norm_f32;   // [N, E]
  __half *norm_f16;   // [N, E]
  float  *qkv_f32;    // [N, 3*E]
  __half *q_h;        // [H, n_pad, D]
  __half *k_h;        // [H, n_pad, D]
  __half *v_h;        // [H, n_pad, D]
  int8_t *q_i8;       // [H, n_pad, D] (SageAttention fast tier)
  int8_t *k_i8;       // [H, n_pad, D]
  float  *q_sc;       // [H, n_pad]
  float  *k_sc;       // [H, n_pad]
  float  *attn_f32;   // [N, E]
  __half *attn_f16;   // [N, E]
  float  *proj_f32;   // [N, E]
  float  *ffn_f32;    // [N, ffn_dim]
  __half *ffn_f16;    // [N, ffn_dim]
  float  *lora_f32;   // [N, max_lora_rank]
  __half *lora_f16;   // [N, max_lora_rank]
  float  *mag_stats;  // [2] GPU L1 stats
  float  *lin_kv_d;   // [H, D, D] Sana O(N*D^2) linear attention KV accumulator
  float  *lin_z_d;    // [H, D]    Sana linear attention normalizer
  int8_t *act_i8;     // [N, max(E, ffn_dim)] dynamic per-row W8A8 activations
  float  *act_sc;     // [N] per-row W8A8 activation scales

  // Captured CUDA Graph for replay (plus portable replay bindings when stream capture is unsupported)
  cudaGraph_t        graph;
  cudaGraphExec_t    graph_exec;
  int                graph_valid;
  ec_dit_cfg_t       cap_cfg;
  ec_dit_block_w_t  *cap_blocks;
  int32_t            cap_n_blocks;
  float             *cap_x_d;
  const int32_t     *cap_coords_d;
  ec_tier_t          cap_tier;
} ec_dit_ws_t;

int  ec_dit_ws_alloc(ec_dit_ws_t *ws, const ec_dit_cfg_t *cfg, int32_t n_tokens, int32_t max_lora_rank);
void ec_dit_ws_free(ec_dit_ws_t *ws);

// Execute one DiT block in-place on x_d [N, E] (F32)
int ec_dit_block_forward(
    const ec_dit_cfg_t *cfg, const ec_dit_block_w_t *w, ec_dit_ws_t *ws,
    float *x_d, const int32_t *coords_d, ec_tier_t tier, cudaStream_t stream);

// Capture multi-block forward pass into a CUDA Graph and replay it with minimal host overhead
int ec_dit_capture_graph(
    const ec_dit_cfg_t *cfg, const ec_dit_block_w_t *blocks, int32_t n_blocks,
    ec_dit_ws_t *ws, float *x_d, const int32_t *coords_d, ec_tier_t tier, cudaStream_t stream);

int ec_dit_replay_graph(ec_dit_ws_t *ws, cudaStream_t stream);

// MagCache decision helper: returns 1 if step should skip DiT eval and reuse cached_res_d
int ec_magcache_should_skip(ec_magcache_t *mc, int32_t step, float rel_delta);

// Wave 2: W8A8 / FP8 DiT Quantization helpers (100% GPU-resident across CUDA, Vulkan, Metal)
int  ec_dit_quantize_matrix_f16_to_i8(
    const __half *src_f16, int8_t *dst_i8, float *dst_sc, int rows, int cols, cudaStream_t stream);
int  ec_dit_quantize_block_w8a8(const ec_dit_cfg_t *cfg, ec_dit_block_w_t *w, cudaStream_t stream);
void ec_dit_free_block_w8a8(ec_dit_block_w_t *w);

// Wave 2: GPU-resident Rectified-Flow Sampler Step (Euler / DPM-Solver++ 2M / UniPC)
int ec_dit_sampler_step_gpu(
    ec_rf_sampler_t *s, float *x_d, const float *v_d,
    float sigma_cur, float sigma_next, cudaStream_t stream);

// Wave 3: Shared Multi-Step Video DiT Denoising Loop with Adaptive TeaCache/MagCache Residual Reuse
typedef struct {
  int32_t              n_steps;
  ec_rf_sampler_kind_t sampler;
  ec_rf_sched_kind_t   schedule;
  float                shift_or_mu;
  float                logit_std;
  int32_t              enable_teacache;
  int32_t              warmup_steps;
  int32_t              cooldown_steps;
  int32_t              max_consec_skip;
  float                rel_thresh;
  ec_tier_t            tier;
} ec_dit_video_loop_cfg_t;

typedef struct {
  int32_t steps_total;
  int32_t steps_computed;
  int32_t steps_skipped;
  double  total_ms;
} ec_dit_video_loop_stats_t;

int ec_dit_sample_video_loop(
    const ec_dit_cfg_t *cfg, const ec_dit_block_w_t *blocks, int32_t n_blocks,
    ec_dit_ws_t *ws, float *x_d, const int32_t *coords_d,
    const ec_dit_video_loop_cfg_t *lcfg, ec_dit_video_loop_stats_t *out_stats,
    cudaStream_t stream);

#ifdef __cplusplus
}
#endif
