// ec_dit.cu — Unified Multi-Modal Flow-Matching DiT Runner + CUDA Graph Capture + MagCache
// 100% Native Eureka CUDA. Zero external ML frameworks.

#include "ec_dit.h"
#include "ec_av_turbo.cuh"
#include <math.h>
#include <stdio.h>
#include <string.h>

#define EC_CK(call) do { if ((call) != cudaSuccess) return -1; } while (0)

#ifdef __CUDACC__
// ===========================================================================
// Wave 2 CUDA Implementations of Cross-Platform A/V & W8A8 / Sampler Kernels
// ===========================================================================
__device__ __forceinline__ float ec_dit_gelu_f(float x) {
  float c = 0.7978845608f * (x + 0.044715f * x * x * x);
  c = fminf(fmaxf(c, -12.0f), 12.0f);
  return 0.5f * x * (1.0f + tanhf(c));
}

__global__ void k_dit_quant_row_i8(
    const float *__restrict__ src_f32, const __half *__restrict__ src_f16,
    int8_t *__restrict__ dst_i8, float *__restrict__ dst_sc,
    int rows, int cols, int apply_gelu) {
  const int row = blockIdx.x;
  if (row >= rows) return;
  const int tid = threadIdx.x;
  const long base = (long)row * cols;

  float mx = 0.0f;
  for (int c = tid; c < cols; c += 128) {
    float v = src_f32 ? src_f32[base + c] : __half2float(src_f16[base + c]);
    if (apply_gelu) v = ec_dit_gelu_f(v);
    mx = fmaxf(mx, fabsf(v));
  }
  for (int off = 16; off > 0; off >>= 1) {
    mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
  }
  __shared__ float s_wmax[4];
  if ((tid & 31) == 0) s_wmax[tid >> 5] = mx;
  __syncthreads();
  float amax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
  float sc = (amax > 1e-30f) ? (amax / 127.0f) : 1e-30f;
  float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
  if (tid == 0) dst_sc[row] = sc;

  for (int c = tid; c < cols; c += 128) {
    float v = src_f32 ? src_f32[base + c] : __half2float(src_f16[base + c]);
    if (apply_gelu) v = ec_dit_gelu_f(v);
    int q = __float2int_rn(v * inv);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    dst_i8[base + c] = (int8_t)q;
  }
}

__global__ void k_dit_rf_sampler_step(
    float *__restrict__ x_d, const float *__restrict__ v_d,
    float *__restrict__ prev_x, float *__restrict__ prev_h0, float *__restrict__ prev_h1,
    size_t n_elems, ec_rf_step_coeffs_t c) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n_elems) return;

  if (c.mode == 1) {
    x_d[i] = fmaf(c.b_0, v_d[i], x_d[i]);
  } else if (c.mode == 0) {
    float xi = x_d[i];
    float x0 = fmaf(-c.sigma_cur, v_d[i], xi);
    float h0 = prev_h0[i];
    x_d[i] = fmaf(c.a_x, xi, fmaf(c.b_0, x0, c.b_1 * h0));
    prev_h0[i] = x0;
  } else if (c.mode == 2) {
    float xi = x_d[i];
    float x0 = fmaf(-c.sigma_cur, v_d[i], xi);
    float h0 = prev_h0[i];
    float h1 = prev_h1[i];
    float x_corr = c.has_corr
                       ? (c.a_xc * prev_x[i] + c.c_0 * x0 + c.c_1 * h0 + c.c_2 * h1)
                       : xi;
    x_d[i] = c.a_x * x_corr + c.b_0 * x0 + c.b_1 * h0 + c.b_2 * h1;
    prev_x[i]  = x_corr;
    prev_h1[i] = h0;
    prev_h0[i] = x0;
  }
}

extern "C" int ec_backend_sana_linear_attn_f16(
    const __half *Q_h, const __half *K_h, const __half *V_h,
    float *kv_scratch, float *z_scratch,
    float *O_f32, __half *O_f16,
    int N, int N_pad, int H, int D, cudaStream_t stream) {
  return ec_av_linear_attn_relu_f16(Q_h, K_h, V_h, kv_scratch, z_scratch,
                                    O_f32, O_f16, N, N_pad, H, D, stream);
}

extern "C" int ec_backend_dwconv3x3_silu_f16(
    const float *x, const float *dw_w,
    float *y_f32, __half *y_f16,
    int H_sp, int W_sp, int C, cudaStream_t stream) {
  if (!x || (!y_f32 && !y_f16) || H_sp <= 0 || W_sp <= 0 || C <= 0) return -1;
  ec_av_launch_depthwise_conv3x3_silu_f16(x, dw_w, y_f32, y_f16, H_sp, W_sp, C, stream);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int ec_backend_av_cross_attn_f16(
    const __half *Qv_h, const __half *Kv_h, const __half *Vv_h,
    const __half *Qa_h, const __half *Ka_h, const __half *Va_h,
    float *Ov_f32, __half *Ov_f16,
    float *Oa_f32, __half *Oa_f16,
    int Lv, int La, int Lv_pad, int La_pad,
    int H, int D, float scale, cudaStream_t stream) {
  if (!Qv_h || !Ka_h || !Va_h || Lv <= 0 || La <= 0 || H <= 0 || (D != 64 && D != 128)) return -1;
  if (Ov_f32 || Ov_f16) {
    if (ec_launch_fa2_f16(Qv_h, Ka_h, Va_h, Ov_f32, Ov_f16,
                          Lv, La, Lv_pad, La_pad, H, D, scale, 0, stream) != 0)
      return -1;
  }
  if (Qa_h && Kv_h && Vv_h && (Oa_f32 || Oa_f16)) {
    if (ec_launch_fa2_f16(Qa_h, Kv_h, Vv_h, Oa_f32, Oa_f16,
                          La, Lv, La_pad, Lv_pad, H, D, scale, 0, stream) != 0)
      return -1;
  }
  return 0;
}

extern "C" int ec_backend_quant_row_i8(
    const float *src_f32, const __half *src_f16,
    int8_t *dst_i8, float *dst_sc,
    int rows, int cols, int apply_gelu, cudaStream_t stream) {
  if ((!src_f32 && !src_f16) || !dst_i8 || !dst_sc || rows <= 0 || cols <= 0 || (cols & 3)) return -1;
  k_dit_quant_row_i8<<<rows, 128, 0, stream>>>(src_f32, src_f16, dst_i8, dst_sc, rows, cols, apply_gelu);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
#endif // __CUDACC__

int ec_dit_ws_alloc(ec_dit_ws_t *ws, const ec_dit_cfg_t *cfg, int32_t n_tokens, int32_t max_lora_rank) {
  memset(ws, 0, sizeof *ws);
  ws->n_tokens = n_tokens;
  ws->n_pad = (n_tokens + 63) / 64 * 64;
  ws->dim = cfg->dim;
  ws->ffn_dim = cfg->ffn_dim;
  ws->max_lora_rank = max_lora_rank > 0 ? max_lora_rank : 16;

  const size_t N = (size_t)n_tokens;
  const size_t NP = (size_t)ws->n_pad;
  const size_t E = (size_t)cfg->dim;
  const size_t F = (size_t)cfg->ffn_dim;
  const size_t H = (size_t)cfg->n_heads;
  const size_t D = (size_t)cfg->head_dim;

  EC_CK(cudaMalloc(&ws->norm_f32, N * E * sizeof(float)));
  EC_CK(cudaMalloc(&ws->norm_f16, N * E * sizeof(__half)));
  EC_CK(cudaMalloc(&ws->qkv_f32,  N * 3 * E * sizeof(float)));
  EC_CK(cudaMalloc(&ws->q_h,      H * NP * D * sizeof(__half)));
  EC_CK(cudaMalloc(&ws->k_h,      H * NP * D * sizeof(__half)));
  EC_CK(cudaMalloc(&ws->v_h,      H * NP * D * sizeof(__half)));
  EC_CK(cudaMalloc(&ws->q_i8,     H * NP * D * sizeof(int8_t)));
  EC_CK(cudaMalloc(&ws->k_i8,     H * NP * D * sizeof(int8_t)));
  EC_CK(cudaMalloc(&ws->q_sc,     H * NP * sizeof(float)));
  EC_CK(cudaMalloc(&ws->k_sc,     H * NP * sizeof(float)));
  EC_CK(cudaMalloc(&ws->attn_f32, N * E * sizeof(float)));
  EC_CK(cudaMalloc(&ws->attn_f16, N * E * sizeof(__half)));
  EC_CK(cudaMalloc(&ws->proj_f32, N * E * sizeof(float)));
  EC_CK(cudaMalloc(&ws->ffn_f32,  N * F * sizeof(float)));
  EC_CK(cudaMalloc(&ws->ffn_f16,  N * F * sizeof(__half)));
  EC_CK(cudaMalloc(&ws->lora_f32, N * (size_t)ws->max_lora_rank * sizeof(float)));
  EC_CK(cudaMalloc(&ws->lora_f16, N * (size_t)ws->max_lora_rank * sizeof(__half)));
  EC_CK(cudaMalloc(&ws->mag_stats, 2 * sizeof(float)));
  EC_CK(cudaMalloc(&ws->lin_kv_d, H * D * D * sizeof(float)));
  EC_CK(cudaMalloc(&ws->lin_z_d,  H * D * sizeof(float)));
  const size_t act_cols = (F > E) ? F : E;
  EC_CK(cudaMalloc(&ws->act_i8,   N * act_cols * sizeof(int8_t)));
  EC_CK(cudaMalloc(&ws->act_sc,   N * sizeof(float)));

  // Zero padded tail of Q/K/V planes once so pad rows never contain NaNs
  EC_CK(cudaMemset(ws->q_h, 0, H * NP * D * sizeof(__half)));
  EC_CK(cudaMemset(ws->k_h, 0, H * NP * D * sizeof(__half)));
  EC_CK(cudaMemset(ws->v_h, 0, H * NP * D * sizeof(__half)));
  return 0;
}

void ec_dit_ws_free(ec_dit_ws_t *ws) {
  if (!ws) return;
  if (ws->graph_exec) cudaGraphExecDestroy(ws->graph_exec);
  if (ws->graph) cudaGraphDestroy(ws->graph);
  free(ws->cap_blocks);
  void *ptrs[] = {
    ws->norm_f32, ws->norm_f16, ws->qkv_f32, ws->q_h, ws->k_h, ws->v_h,
    ws->q_i8, ws->k_i8, ws->q_sc, ws->k_sc, ws->attn_f32, ws->attn_f16,
    ws->proj_f32, ws->ffn_f32, ws->ffn_f16, ws->lora_f32, ws->lora_f16, ws->mag_stats,
    ws->lin_kv_d, ws->lin_z_d, ws->act_i8, ws->act_sc
  };
  for (size_t i = 0; i < sizeof(ptrs) / sizeof(ptrs[0]); i++) cudaFree(ptrs[i]);
  memset(ws, 0, sizeof *ws);
}

// Helper to split interleaved [N, 3*E] QKV output into [N, E] Q, K, V pointers:
// Note: ec_launch_rope_nd expects contiguous Q[N,E], K[N,E], V[N,E].
// So we run a lightweight strided split OR layout w_qkv as 3 stacked blocks [E,E],[E,E],[E,E]
// and compute Q, K, V directly into qkv_f32 + {0, N*E, 2*N*E}! Zero extra transpose kernel!
int ec_dit_block_forward(
    const ec_dit_cfg_t *cfg, const ec_dit_block_w_t *w, ec_dit_ws_t *ws,
    float *x_d, const int32_t *coords_d, ec_tier_t tier, cudaStream_t stream) {
  const int N = ws->n_tokens;
  const int E = cfg->dim;
  const int F = cfg->ffn_dim;
  const float attn_scale = 1.0f / sqrtf((float)cfg->head_dim);
  const int use_w8a8 = (cfg->quant_mode != EC_DIT_QUANT_F16 &&
                        w->w_qkv_i8 && w->s_qkv_w && w->w_proj_i8 && w->s_proj_w &&
                        w->w_fc1_i8 && w->s_fc1_w && w->w_fc2_i8 && w->s_fc2_w &&
                        ws->act_i8 && ws->act_sc);

  // 1. Pre-Attention Fused adaLN-Zero -> norm_f32 + norm_f16 [N, E]
  if (ec_launch_adaln_zero(x_d, nullptr, w->shift_msa, w->scale_msa,
                           ws->norm_f32, ws->norm_f16, N, E, cfg->eps, cfg->norm_mode, stream))
    return -1;

  // 2. Q, K, V Projections into contiguous planes Q=[0..N*E), K=[N*E..2*N*E), V=[2*N*E..3*N*E)
  float *q_buf = ws->qkv_f32;
  float *k_buf = ws->qkv_f32 + (size_t)N * E;
  float *v_buf = ws->qkv_f32 + (size_t)2 * N * E;
  const float *bq = w->b_qkv ? w->b_qkv : nullptr;
  const float *bk = w->b_qkv ? (w->b_qkv + E) : nullptr;
  const float *bv = w->b_qkv ? (w->b_qkv + 2 * E) : nullptr;

  if (use_w8a8) {
    if (ec_backend_quant_row_i8(ws->norm_f32, nullptr, ws->act_i8, ws->act_sc, N, E, 0, stream)) return -1;
    if (ec_launch_gemm_i8(ws->act_i8, ws->act_sc, w->w_qkv_i8,                    w->s_qkv_w,         bq, q_buf, N, E, E, stream)) return -1;
    if (ec_launch_gemm_i8(ws->act_i8, ws->act_sc, w->w_qkv_i8 + (size_t)E * E,    w->s_qkv_w + E,     bk, k_buf, N, E, E, stream)) return -1;
    if (ec_launch_gemm_i8(ws->act_i8, ws->act_sc, w->w_qkv_i8 + (size_t)2 * E * E,w->s_qkv_w + 2 * E, bv, v_buf, N, E, E, stream)) return -1;
  } else {
    const __half *wq = w->w_qkv;
    const __half *wk = w->w_qkv + (size_t)E * E;
    const __half *wv = w->w_qkv + (size_t)2 * E * E;
    if (ec_launch_gemm_f16(ws->norm_f16, wq, bq, nullptr, q_buf, nullptr, N, E, E, bq ? 1 : 0, stream)) return -1;
    if (ec_launch_gemm_f16(ws->norm_f16, wk, bk, nullptr, k_buf, nullptr, N, E, E, bk ? 1 : 0, stream)) return -1;
    if (ec_launch_gemm_f16(ws->norm_f16, wv, bv, nullptr, v_buf, nullptr, N, E, E, bv ? 1 : 0, stream)) return -1;
  }

  // Optional Hot-Fused LoRA on Q projection (zero base-weight reload)
  if (w->lora_qkv && w->lora_qkv->rank > 0) {
    if (ec_launch_lora_add(ws->norm_f16, w->lora_qkv, ws->lora_f32, ws->lora_f16, q_buf, N, E, E, stream))
      return -1;
  }

  // 3. N-D RoPE (1D Audio / 2D Image / 3D Video & O-Voxel) + Optional QK-RMSNorm -> [H, n_pad, D] F16
  if (ec_launch_rope_nd(q_buf, k_buf, v_buf, coords_d, w->qk_norm_q, w->qk_norm_k,
                        ws->q_h, ws->k_h, ws->v_h, N, ws->n_pad, cfg->n_heads, cfg->head_dim,
                        cfg->ndims, cfg->axis_dims, cfg->rope_theta, cfg->eps, stream))
    return -1;

  // 4. Multi-Mode Attention: Sana O(N*D^2) ReLU Linear Attention vs SageAttn-I8 vs Exact FA2
  //    (100% GPU-resident across CUDA, Vulkan SPIR-V 1.3, and Metal MSL!)
  if (cfg->attn_mode == EC_DIT_ATTN_LINEAR_RELU) {
    if (ec_backend_sana_linear_attn_f16(ws->q_h, ws->k_h, ws->v_h,
                                        ws->lin_kv_d, ws->lin_z_d,
                                        ws->attn_f32, ws->attn_f16,
                                        N, ws->n_pad, cfg->n_heads, cfg->head_dim, stream))
      return -1;
  } else if (tier == EC_TIER_FAST) {
    if (ec_launch_sage_attn_i8(ws->q_h, ws->k_h, ws->v_h,
                               ws->q_i8, ws->k_i8, ws->q_sc, ws->k_sc,
                               ws->attn_f32, ws->attn_f16,
                               N, N, ws->n_pad, ws->n_pad, cfg->n_heads, cfg->head_dim,
                               attn_scale, cfg->block_causal, stream))
      return -1;
  } else {
    if (ec_launch_fa2_f16(ws->q_h, ws->k_h, ws->v_h,
                          ws->attn_f32, ws->attn_f16,
                          N, N, ws->n_pad, ws->n_pad, cfg->n_heads, cfg->head_dim,
                          attn_scale, cfg->block_causal, stream))
      return -1;
  }

  // 5. Attention Output Projection + Gated Residual
  if (use_w8a8) {
    if (ec_backend_quant_row_i8(ws->attn_f32, nullptr, ws->act_i8, ws->act_sc, N, E, 0, stream)) return -1;
    if (ec_launch_gemm_i8(ws->act_i8, ws->act_sc, w->w_proj_i8, w->s_proj_w,
                          w->b_proj, ws->proj_f32, N, E, E, stream))
      return -1;
  } else {
    if (ec_launch_gemm_f16(ws->attn_f16, w->w_proj, w->b_proj, nullptr,
                           ws->proj_f32, nullptr, N, E, E, w->b_proj ? 1 : 0, stream))
      return -1;
  }
  if (ec_launch_gated_res(x_d, ws->proj_f32, w->gate_msa, N, E, stream)) return -1;

  // 6. Pre-MLP Fused adaLN-Zero -> norm_f32 + norm_f16 [N, E]
  if (ec_launch_adaln_zero(x_d, nullptr, w->shift_mlp, w->scale_mlp,
                           ws->norm_f32, ws->norm_f16, N, E, cfg->eps, cfg->norm_mode, stream))
    return -1;

  // 7. FFN Up -> Optional Mix-FFN 3x3 Depthwise Spatial Conv (Sana) -> FFN Down -> Gated Residual
  if (use_w8a8) {
    if (ec_backend_quant_row_i8(ws->norm_f32, nullptr, ws->act_i8, ws->act_sc, N, E, 0, stream)) return -1;
    if (ec_launch_gemm_i8(ws->act_i8, ws->act_sc, w->w_fc1_i8, w->s_fc1_w,
                          w->b_fc1, ws->ffn_f32, N, F, E, stream))
      return -1;
    if (cfg->ffn_mode == EC_DIT_FFN_MIX_DW3X3) {
      int gh = cfg->grid_h > 0 ? cfg->grid_h : (int)sqrtf((float)N);
      if (gh < 1) gh = 1;
      while (gh > 1 && (N % gh) != 0) gh--;
      int gw = (cfg->grid_w > 0 && cfg->grid_h > 0 && cfg->grid_h * cfg->grid_w == N) ? cfg->grid_w : (N / gh);
      if (ec_backend_dwconv3x3_silu_f16(ws->ffn_f32, w->dw_conv3x3, nullptr, ws->ffn_f16, gh, gw, F, stream))
        return -1;
      if (ec_backend_quant_row_i8(nullptr, ws->ffn_f16, ws->act_i8, ws->act_sc, N, F, 0, stream)) return -1;
    } else {
      // Single fused GPU pass: in-flight GELU + dynamic per-row INT8 activation quant!
      if (ec_backend_quant_row_i8(ws->ffn_f32, nullptr, ws->act_i8, ws->act_sc, N, F, 1, stream)) return -1;
    }
    if (ec_launch_gemm_i8(ws->act_i8, ws->act_sc, w->w_fc2_i8, w->s_fc2_w,
                          w->b_fc2, ws->proj_f32, N, E, F, stream))
      return -1;
  } else {
    if (cfg->ffn_mode == EC_DIT_FFN_MIX_DW3X3) {
      if (ec_launch_gemm_f16(ws->norm_f16, w->w_fc1, w->b_fc1, nullptr,
                             ws->ffn_f32, nullptr, N, F, E, w->b_fc1 ? 1 : 0, stream))
        return -1;
      int gh = cfg->grid_h > 0 ? cfg->grid_h : (int)sqrtf((float)N);
      if (gh < 1) gh = 1;
      while (gh > 1 && (N % gh) != 0) gh--;
      int gw = (cfg->grid_w > 0 && cfg->grid_h > 0 && cfg->grid_h * cfg->grid_w == N) ? cfg->grid_w : (N / gh);
      if (ec_backend_dwconv3x3_silu_f16(ws->ffn_f32, w->dw_conv3x3, nullptr, ws->ffn_f16, gh, gw, F, stream))
        return -1;
    } else {
      if (ec_launch_gemm_f16(ws->norm_f16, w->w_fc1, w->b_fc1, nullptr,
                             ws->ffn_f32, ws->ffn_f16, N, F, E, 3, stream))
        return -1;
    }
    if (ec_launch_gemm_f16(ws->ffn_f16, w->w_fc2, w->b_fc2, nullptr,
                           ws->proj_f32, nullptr, N, E, F, w->b_fc2 ? 1 : 0, stream))
      return -1;
  }
  if (ec_launch_gated_res(x_d, ws->proj_f32, w->gate_mlp, N, E, stream)) return -1;

  return 0;
}

int ec_dit_capture_graph(
    const ec_dit_cfg_t *cfg, const ec_dit_block_w_t *blocks, int32_t n_blocks,
    ec_dit_ws_t *ws, float *x_d, const int32_t *coords_d, ec_tier_t tier, cudaStream_t stream) {
  if (ws->graph_exec) { cudaGraphExecDestroy(ws->graph_exec); ws->graph_exec = nullptr; }
  if (ws->graph)      { cudaGraphDestroy(ws->graph);          ws->graph = nullptr; }
  free(ws->cap_blocks); ws->cap_blocks = nullptr;
  ws->graph_valid = 0;

  cudaError_t cap_err = cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
  if (cap_err == cudaErrorNotSupported) {
    ws->cap_cfg = *cfg;
    ws->cap_n_blocks = n_blocks;
    ws->cap_blocks = (ec_dit_block_w_t *)malloc((size_t)n_blocks * sizeof(ec_dit_block_w_t));
    if (!ws->cap_blocks) return -1;
    memcpy(ws->cap_blocks, blocks, (size_t)n_blocks * sizeof(ec_dit_block_w_t));
    ws->cap_x_d = x_d;
    ws->cap_coords_d = coords_d;
    ws->cap_tier = tier;
    ws->graph_valid = 2;
    return 0;
  }
  if (cap_err != cudaSuccess) return -1;

  for (int32_t b = 0; b < n_blocks; b++) {
    if (ec_dit_block_forward(cfg, &blocks[b], ws, x_d, coords_d, tier, stream) != 0) {
      cudaGraph_t tmp = nullptr;
      cudaStreamEndCapture(stream, &tmp);
      if (tmp) cudaGraphDestroy(tmp);
      return -1;
    }
  }
  EC_CK(cudaStreamEndCapture(stream, &ws->graph));
  EC_CK(cudaGraphInstantiate(&ws->graph_exec, ws->graph, nullptr, nullptr, 0));
  ws->graph_valid = 1;
  return 0;
}

int ec_dit_replay_graph(ec_dit_ws_t *ws, cudaStream_t stream) {
  if (!ws || !ws->graph_valid) return -1;
  if (ws->graph_valid == 2) {
    for (int32_t b = 0; b < ws->cap_n_blocks; b++) {
      if (ec_dit_block_forward(&ws->cap_cfg, &ws->cap_blocks[b], ws,
                               ws->cap_x_d, ws->cap_coords_d, ws->cap_tier, stream) != 0)
        return -1;
    }
    return 0;
  }
  if (!ws->graph_exec) return -1;
  return cudaGraphLaunch(ws->graph_exec, stream) == cudaSuccess ? 0 : -1;
}

int ec_magcache_should_skip(ec_magcache_t *mc, int32_t step, float rel_delta) {
  if (!mc) return 0;
  // Always compute warmup & final cooldown steps exactly for sharp high-freq details
  if (step < mc->warmup_steps || step >= mc->n_steps - mc->cooldown_steps) {
    mc->accum_err = 0.0f;
    mc->consec_skips = 0;
    return 0;
  }
  float step_err = rel_delta;
  if (mc->mag_ratios && step < mc->n_steps) {
    step_err = fabsf(1.0f - mc->mag_ratios[step]);
  }
  if (mc->consec_skips < mc->max_consec_skip && (mc->accum_err + step_err) <= mc->err_thresh) {
    mc->accum_err += step_err;
    mc->consec_skips++;
    mc->skipped_count++;
    return 1;
  }
  mc->accum_err = 0.0f;
  mc->consec_skips = 0;
  return 0;
}

// ===========================================================================
// Wave 2: W8A8 / FP8 Block Quantization & GPU Rectified-Flow Sampler Step
// ===========================================================================
extern "C" int ec_dit_quantize_matrix_f16_to_i8(
    const __half *src_f16, int8_t *dst_i8, float *dst_sc, int rows, int cols, cudaStream_t stream) {
  return ec_backend_quant_row_i8(nullptr, src_f16, dst_i8, dst_sc, rows, cols, 0, stream);
}

extern "C" void ec_dit_free_block_w8a8(ec_dit_block_w_t *w) {
  if (!w) return;
  cudaFree(w->w_qkv_i8);  cudaFree(w->s_qkv_w);
  cudaFree(w->w_proj_i8); cudaFree(w->s_proj_w);
  cudaFree(w->w_fc1_i8);  cudaFree(w->s_fc1_w);
  cudaFree(w->w_fc2_i8);  cudaFree(w->s_fc2_w);
  w->w_qkv_i8 = nullptr;  w->s_qkv_w = nullptr;
  w->w_proj_i8 = nullptr; w->s_proj_w = nullptr;
  w->w_fc1_i8 = nullptr;  w->s_fc1_w = nullptr;
  w->w_fc2_i8 = nullptr;  w->s_fc2_w = nullptr;
}

extern "C" int ec_dit_quantize_block_w8a8(const ec_dit_cfg_t *cfg, ec_dit_block_w_t *w, cudaStream_t stream) {
  if (!cfg || !w || !w->w_qkv || !w->w_proj || !w->w_fc1 || !w->w_fc2) return -1;
  ec_dit_free_block_w8a8(w);
  const size_t E = (size_t)cfg->dim;
  const size_t F = (size_t)cfg->ffn_dim;
  if (cudaMalloc(&w->w_qkv_i8,  3 * E * E * sizeof(int8_t)) != cudaSuccess ||
      cudaMalloc(&w->s_qkv_w,   3 * E     * sizeof(float))  != cudaSuccess ||
      cudaMalloc(&w->w_proj_i8, E * E     * sizeof(int8_t)) != cudaSuccess ||
      cudaMalloc(&w->s_proj_w,  E         * sizeof(float))  != cudaSuccess ||
      cudaMalloc(&w->w_fc1_i8,  F * E     * sizeof(int8_t)) != cudaSuccess ||
      cudaMalloc(&w->s_fc1_w,   F         * sizeof(float))  != cudaSuccess ||
      cudaMalloc(&w->w_fc2_i8,  E * F     * sizeof(int8_t)) != cudaSuccess ||
      cudaMalloc(&w->s_fc2_w,   E         * sizeof(float))  != cudaSuccess) {
    ec_dit_free_block_w8a8(w);
    return -1;
  }
  if (ec_dit_quantize_matrix_f16_to_i8(w->w_qkv,  w->w_qkv_i8,  w->s_qkv_w,  3 * cfg->dim, cfg->dim,     stream) != 0 ||
      ec_dit_quantize_matrix_f16_to_i8(w->w_proj, w->w_proj_i8, w->s_proj_w, cfg->dim,     cfg->dim,     stream) != 0 ||
      ec_dit_quantize_matrix_f16_to_i8(w->w_fc1,  w->w_fc1_i8,  w->s_fc1_w,  cfg->ffn_dim, cfg->dim,     stream) != 0 ||
      ec_dit_quantize_matrix_f16_to_i8(w->w_fc2,  w->w_fc2_i8,  w->s_fc2_w,  cfg->dim,     cfg->ffn_dim, stream) != 0) {
    ec_dit_free_block_w8a8(w);
    return -1;
  }
  return 0;
}

extern "C" int ec_dit_sampler_step_gpu(
    ec_rf_sampler_t *s, float *x_d, const float *v_d,
    float sigma_cur, float sigma_next, cudaStream_t stream) {
  if (!s || !x_d || !v_d || s->n_elems == 0) return -1;
  ec_rf_step_coeffs_t c;
  if (ec_rf_plan_step(s, sigma_cur, sigma_next, &c) != 0) return -1;
  if (c.mode == 0 && !s->prev_h0) return -1;
  if (c.mode == 2 && (!s->prev_x || !s->prev_h0 || !s->prev_h1)) return -1;

#ifdef __CUDACC__
  const int blk = 256;
  const int grd = (int)((s->n_elems + (size_t)blk - 1) / (size_t)blk);
  k_dit_rf_sampler_step<<<grd, blk, 0, stream>>>(
      x_d, v_d, s->prev_x, s->prev_h0, s->prev_h1, s->n_elems, c);
  if (cudaGetLastError() != cudaSuccess) return -1;
  ec_rf_sampler_advance(s, sigma_cur);
  return 0;
#else
  ec_hal_sync_all_for_cpu(stream);
  int rc = ec_rf_sampler_step_cpu(s, x_d, v_d, sigma_cur, sigma_next);
  if (rc == 0) {
    ec_hal_mark_host_dirty(x_d);
    if (s->prev_x)  ec_hal_mark_host_dirty(s->prev_x);
    if (s->prev_h0) ec_hal_mark_host_dirty(s->prev_h0);
    if (s->prev_h1) ec_hal_mark_host_dirty(s->prev_h1);
  }
  return rc;
#endif
}
