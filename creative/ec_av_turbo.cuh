// ec_av_turbo.cuh — Shared Zero-Bloat Video/Audio & Multi-Arch DiT Turbo Declarations
// Implementations & CUDA kernels live in a single compiled TU (creative/ec_av_turbo.cu)
// to eliminate multi-TU fatbin duplication while preserving CUDA/Vulkan/Metal portability.

#pragma once

#include "ec_dit_common.cuh"
#include "ec_hal.h"
#include "ec_lora.h"
#include "ec_safetensors.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ===========================================================================
// 1. Precomputed Axial RoPE Tables
// ===========================================================================
int ec_av_build_wan_rope3d_table(
    int F, int Hp, int Wp, float **out_cos_d, float **out_sin_d, cudaStream_t stream);

int ec_av_build_rope1d_table(
    int L, int D, double theta, float **out_cos_d, float **out_sin_d, cudaStream_t stream);

// ===========================================================================
// 2. Fused QKV RMSNorm + Axial RoPE + BF16 Pack Launchers
// ===========================================================================
void ec_av_launch_ltx_qkv_norm_rope_pack(
    const float *q_f, const float *k_f, const float *v_f,
    const float *qn_w, const float *kn_w,
    const float *q_cos, const float *q_sin,
    const float *k_cos, const float *k_sin,
    uint16_t *qp_b, uint16_t *kp_b, uint16_t *vp_b,
    int Lq, int Lq_pad, int Lkv, int Lkv_pad, int H, int D, float eps, cudaStream_t stream);

void ec_av_launch_wan_sa_qkv_rope(
    const float *qkv, const float *nq_w, const float *nk_w,
    const float *rope_cos, const float *rope_sin,
    uint16_t *qr_b, uint16_t *kr_b, uint16_t *vr_b, int N, cudaStream_t stream);

void ec_av_launch_wan_ca_q_norm_pack(
    const float *q_in, const float *nq_w, uint16_t *qr_b,
    int N, int H, int D, float eps, cudaStream_t stream);

void ec_av_launch_as_qk_norm_rope(
    const float *q_in, const float *k_in, const float *v_in,
    const float *q_norm_w, const float *k_norm_w,
    const float *rope_cos, const float *rope_sin,
    uint16_t *q_out, uint16_t *k_out, uint16_t *v_out,
    int Lq, int Lkv, int Hq, int Hkv, int D, float eps, int apply_rope, cudaStream_t stream);

// ===========================================================================
// 3. Sana O(N * D^2) ReLU Linear Attention & Mix-FFN 3x3 Depthwise Conv
// ===========================================================================
int ec_av_linear_attn_relu_f16(
    const __half *Q_h, const __half *K_h, const __half *V_h,
    float *kv_scratch, float *z_scratch,
    float *O_f32, __half *O_f16,
    int N, int N_pad, int H, int D, cudaStream_t stream);

void ec_av_launch_depthwise_conv3x3_silu_f16(
    const float *x, const float *dw_w, float *y_f32, __half *y_f16,
    int H_sp, int W_sp, int C, cudaStream_t stream);

// ===========================================================================
// 4. Shared Qwen3/DiT Attention, Norm-SiLU, Activation, Flow & Host Utilities
// ===========================================================================
void ec_av_qwen_qk_rope_f32(
    const float *q_in, const float *k_in, const float *v_in,
    const float *q_norm_w, const float *k_norm_w,
    float *q_out, float *k_out, float *v_out,
    int Lq, int Lkv, int Hq, int Hkv, int D, float theta, float eps, int apply_rope,
    cudaStream_t stream);

// mode: 0=causal (k<=q), 1=bidir full, 2=bidir sliding window (|q-k|<=window); mask optional
void ec_av_qwen_gqa_attn_bf16(
    const float *Q, const float *K, const float *V, const uint8_t *mask,
    uint16_t *O_bf16, int Lq, int Lkv, int Hq, int Hkv, int D,
    float scale, int mode, int window, cudaStream_t stream);

void ec_av_rmsnorm_silu(
    const float *x, const float *w, float *y_f32, uint16_t *y_bf16,
    int rows, int dim, float eps, int apply_silu, cudaStream_t stream);

void ec_av_geglu_pair_bf16(
    const float *gate, const float *up, uint16_t *out, size_t n, cudaStream_t stream);

void ec_av_euler_step(
    float *dst, const float *src, float scale, size_t n, cudaStream_t stream);

void ec_av_add_mod2(
    const float *mod2, const float *e, float *out2, int dim, cudaStream_t stream);

void ec_av_build_lora_sig(
    const ec_lora_spec_t *loras, int n_loras, const char *prefix, char *out, size_t cap);

void ec_av_fill_gaussian(float *dst, size_t n, uint64_t init_state);

void ec_av_build_fp8_lut(float out_lut[256]);
void ec_av_fp8_to_bf16_scaled(
    const uint8_t *src_fp8_d, float scale, uint16_t *dst_bf16_d, size_t n, cudaStream_t stream);

int ec_av_stream_bf16_into(
    const ec_safetensors_t *st, const char *name, uint16_t *dst_d,
    size_t expected_n, cudaStream_t stream);

int ec_av_stream_f32_into(
    const ec_safetensors_t *st, const char *name, float *dst_d,
    uint16_t *tmp_bf16_d, size_t expected_n, cudaStream_t stream);

// Shared Quantized/BF16 Resident Linear Matrix (W8A8 / Q8_G64 / BF16) + NHWC VAE Weight Cache
typedef struct {
  int8_t   *q8;
  float    *sc;
  uint16_t *bf16;
  int       is_row_sc; // 1 = W8A8 225-TOPS, 0 = Q8_G64 135-TOPS
} ec_av_qmat_t;

void ec_av_free_qmat(ec_av_qmat_t *m);

int ec_av_load_qmat(
    const ec_safetensors_t *st, const char *name, ec_av_qmat_t *m,
    int out_d, int in_d,
    const ec_lora_spec_t *loras, int n_loras, ec_lora_apply_stats_t *lstats,
    uint16_t *stage_bf16, int exact_mode, int want_row_sc, cudaStream_t stream);

#define EC_AV_VAE_MAX_TENSORS 384
typedef struct {
  char  name[112];
  void *ptr;
  int   kind; // 0 = bf16, 1 = f32, 2 = 3x3 OHWI bf16, 3 = 3x3 OHWI padded bf16
} ec_av_vae_tensor_t;

typedef struct {
  ec_av_vae_tensor_t tensors[EC_AV_VAE_MAX_TENSORS];
  int                n_tensors;
  uint8_t           *dec_arena;
  size_t             dec_arena_cap;
} ec_av_vae_cache_t;

void ec_av_vae_cache_free(ec_av_vae_cache_t *vc);
float *ec_av_vae_get_f32(ec_av_vae_cache_t *vc, const ec_safetensors_t *st, const char *name, cudaStream_t stream);
uint16_t *ec_av_vae_get_bf16(ec_av_vae_cache_t *vc, const ec_safetensors_t *st, const char *name, int ro_hint, cudaStream_t stream);
uint16_t *ec_av_vae_get_ohwi_3x3_bf16(
    ec_av_vae_cache_t *vc, const ec_safetensors_t *st, const char *name,
    int Cout, int Cin, int pad_cin_to, cudaStream_t stream);

// Shared 2D NHWC AutoencoderKL VAE Building Blocks (FLUX.2 + Z-Image)
int ec_av_vae_gn_silu_nhwc(
    ec_av_vae_cache_t *vc, const ec_safetensors_t *st, const char *prefix,
    const float *x_nhwc, uint16_t *y_bf16, float *stats64_d,
    int M, int C, int apply_silu, cudaStream_t stream);

int ec_av_vae_conv3x3_nhwc(
    ec_av_vae_cache_t *vc, const ec_safetensors_t *st, const char *prefix,
    const uint16_t *x_bf16, const float *res_f32, float *y_f32, uint16_t *y_bf16,
    int H, int W, int Cin, int Cout, int pad_cin_to, cudaStream_t stream);

int ec_av_vae_resnet_nhwc(
    ec_av_vae_cache_t *vc, const ec_safetensors_t *st,
    const char *prefix, const char *shortcut_name,
    float *cur, float *nxt, float *h_opt, uint16_t *tmp_bf16, float *stats64_d,
    int Cin, int Cout, int H, int W, cudaStream_t stream);

int ec_av_vae_mid_attn_nhwc(
    ec_av_vae_cache_t *vc, const ec_safetensors_t *st,
    const char *prefix, int ldm_keys,
    float *x_nhwc, uint16_t *qkv_bf_scratch, float *out_f32_scratch,
    uint16_t *tmp_bf16, float *stats64_d,
    int C, int H, int W, cudaStream_t stream);

// Shared 8-Slot Host LRU Prompt Embedding Cache + Qwen3-4B Streaming Helpers (FLUX.2 + Z-Image)
#define EC_AV_PROMPT_CACHE_SLOTS 8
typedef struct {
  int       valid;
  int       L;
  uint64_t  lru_tick;
  char      key[4096];
  uint16_t *emb_bf16;
  size_t    cap_elems;
} ec_av_prompt_slot_t;

typedef struct {
  ec_av_prompt_slot_t slots[EC_AV_PROMPT_CACHE_SLOTS];
  uint64_t            clock;
} ec_av_prompt_cache_t;

ec_av_prompt_slot_t *ec_av_prompt_cache_find(ec_av_prompt_cache_t *pc, const char *key);
ec_av_prompt_slot_t *ec_av_prompt_cache_alloc(
    ec_av_prompt_cache_t *pc, const char *key, int L, size_t elems);
void ec_av_prompt_cache_free(ec_av_prompt_cache_t *pc);

int ec_av_qwen3_embed_lookup(
    const ec_safetensors_t *st, const int32_t *ids, int L, int E, float *x_d, cudaStream_t stream);

typedef struct {
  float    *x_d, *q_d, *k_d, *v_d, *qh_d, *kh_d, *vh_d, *o_d, *g_d, *u_d;
  uint16_t *h_bf, *ao_bf, *mlp_bf, *tmp_w_bf;
  int8_t   *act_q8;
  float    *act_sc;
  float    *ln1, *ln2, *qn, *kn;
  uint16_t *wq, *wk, *wv, *wo, *wg, *wu, *wd;
} ec_av_qwen3_ws_t;

int ec_av_qwen3_ws_alloc(
    ec_av_qwen3_ws_t *ws, int L, int E, int Hq, int Hkv, int D, int F,
    int alloc_stream_w, int alloc_q8);
void ec_av_qwen3_ws_free(ec_av_qwen3_ws_t *ws, int keep_x_d);
void ec_av_qwen3_stream_layer_weights(
    const ec_safetensors_t *st, int layer_idx, ec_av_qwen3_ws_t *ws,
    int E, int Hq, int Hkv, int D, int F, cudaStream_t stream);
void ec_av_qwen3_bf16_layer_fwd(
    ec_av_qwen3_ws_t *ws,
    const float *ln1, const float *ln2, const float *qn, const float *kn,
    const uint16_t *wq, const uint16_t *wk, const uint16_t *wv, const uint16_t *wo,
    const uint16_t *wg, const uint16_t *wu, const uint16_t *wd,
    const uint8_t *mask_d, int L, int E, int Hq, int Hkv, int D, int F,
    float attn_scale, cudaStream_t stream);

// ===========================================================================
// 5. Adaptive TeaCache / MagCache GPU Relative-L1 Residual Controller
// ===========================================================================
typedef struct {
  int    enabled;
  int    n_steps;
  int    warmup_steps;     // always compute first N steps exactly
  int    cooldown_steps;   // always compute final N steps exactly
  int    max_consec_skip;  // cap consecutive skips for trajectory fidelity
  float  err_thresh;       // frozen cumulative relative L1 threshold (e.g. 0.08..0.15)
  float  poly_scale;       // calibrated linear/poly mapping from input delta -> residual error
  float  accum_err;
  int    consec_skips;
  int    skipped_count;
  int    has_anchor;
  float *stats_d;          // [2] GPU scratch {diff_l1, ref_l1}
} ec_teacache_t;

void ec_teacache_init(
    ec_teacache_t *tc, int enabled, int n_steps, int warmup, int cooldown,
    int max_consec, float err_thresh, float poly_scale);

void ec_teacache_free(ec_teacache_t *tc);

int ec_teacache_should_skip_gpu(
    ec_teacache_t *tc, int step, const float *cur_d, const float *prev_d,
    size_t n, cudaStream_t stream, float *out_rel_delta);

// ===========================================================================
// 6. Reusable Zero-Overhead CUDA Graph Step-Loop Capture Slot
// ===========================================================================
typedef struct {
  cudaGraphExec_t exec;
  int             warmed;
  uint64_t        sig;
  int             replay_count;
} ec_graph_slot_t;

static inline void ec_graph_slot_reset(ec_graph_slot_t *slot) {
  if (!slot) return;
#ifdef __CUDACC__
  if (slot->exec) { cudaGraphExecDestroy(slot->exec); slot->exec = NULL; }
#else
  slot->exec = NULL;
#endif
  slot->warmed = 0;
  slot->sig = 0;
}

#ifdef __cplusplus
} // extern "C"

template <typename Fn>
static inline void ec_graph_slot_run(
    ec_graph_slot_t *slot, uint64_t sig, int enable_graph, cudaStream_t stream, Fn &&fn) {
#ifdef __CUDACC__
  if (!enable_graph || !slot) {
    fn();
    return;
  }
  if (slot->exec && slot->sig != sig) {
    cudaGraphExecDestroy(slot->exec);
    slot->exec = NULL;
    slot->warmed = 0;
  }
  if (slot->exec) {
    if (cudaGraphLaunch(slot->exec, stream) == cudaSuccess) {
      slot->replay_count++;
      return;
    }
  }
  if (slot->warmed) {
    cudaGraph_t gr = NULL;
    if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
      fn();
      if (cudaStreamEndCapture(stream, &gr) == cudaSuccess && gr) {
        if (cudaGraphInstantiate(&slot->exec, gr, NULL, NULL, 0) == cudaSuccess) {
          cudaGraphDestroy(gr);
          slot->sig = sig;
          cudaGraphLaunch(slot->exec, stream);
          slot->replay_count++;
          return;
        }
        cudaGraphDestroy(gr);
      }
    }
  }
  fn();
  slot->warmed = 1;
  slot->sig = sig;
#else
  (void)slot; (void)sig; (void)enable_graph; (void)stream;
  fn();
#endif
}

// Template compatibility shim for direct CUDA kernel callers (only instantiated in TUs that call it -> 0 bloat!)
#ifdef __CUDACC__
template <typename T_F = float>
static __global__ void k_av_fused_ltx_qkv_norm_rope_pack(
    const T_F *__restrict__ q_f, const T_F *__restrict__ k_f, const T_F *__restrict__ v_f,
    const T_F *__restrict__ qn_w, const T_F *__restrict__ kn_w,
    const T_F *__restrict__ q_cos, const T_F *__restrict__ q_sin,
    const T_F *__restrict__ k_cos, const T_F *__restrict__ k_sin,
    uint16_t *__restrict__ qp_b, uint16_t *__restrict__ kp_b, uint16_t *__restrict__ vp_b,
    int Lq, int Lq_pad, int Lkv, int Lkv_pad, int H, int D, float eps) {
  const int t = blockIdx.x;
  const int role = blockIdx.y; // 0=Q, 1=K, 2=V
  const int inner = H * D;
  const int T = (role == 0) ? Lq : Lkv;
  const int T_pad = (role == 0) ? Lq_pad : Lkv_pad;
  if (t >= T_pad) return;

  uint16_t *dst = (role == 0) ? qp_b : ((role == 1) ? kp_b : vp_b);
  if (t >= T) {
    for (int i = threadIdx.x; i < inner; i += blockDim.x) {
      int h = i / D, d = i % D;
      dst[((size_t)h * (size_t)T_pad + (size_t)t) * (size_t)D + (size_t)d] = 0;
    }
    return;
  }

  if (role == 2) {
    const float *vr = v_f + (size_t)t * (size_t)inner;
    for (int i = threadIdx.x; i < inner; i += blockDim.x) {
      int h = i / D, d = i % D;
      dst[((size_t)h * (size_t)T_pad + (size_t)t) * (size_t)D + (size_t)d] = ec_f32_to_bf16_d(vr[i]);
    }
    return;
  }

  const float *src = (role == 0) ? q_f : k_f;
  const float *nw  = (role == 0) ? qn_w : kn_w;
  const float *cpe = (role == 0) ? q_cos : k_cos;
  const float *spe = (role == 0) ? q_sin : k_sin;
  const float *xr = src + (size_t)t * (size_t)inner;

  float inv = 1.0f;
  if (nw) {
    float s = 0.0f;
    for (int i = threadIdx.x; i < inner; i += blockDim.x) {
      float v = xr[i];
      s += v * v;
    }
    __shared__ float sm[32];
    s = ec_warp_sum_d(s);
    if ((threadIdx.x & 31) == 0) sm[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
      float a = (threadIdx.x < (blockDim.x >> 5)) ? sm[threadIdx.x] : 0.0f;
      a = ec_warp_sum_d(a);
      if (threadIdx.x == 0) sm[0] = rsqrtf(a / (float)inner + eps);
    }
    __syncthreads();
    inv = sm[0];
  }

  const int half = D >> 1;
  const int n_pairs = H * half;
  for (int p = threadIdx.x; p < n_pairs; p += blockDim.x) {
    const int h = p / half;
    const int d = p % half;
    const int i0 = h * D + d;
    const int i1 = i0 + half;
    float x0 = xr[i0] * inv * (nw ? nw[i0] : 1.0f);
    float x1 = xr[i1] * inv * (nw ? nw[i1] : 1.0f);
    if (cpe && spe) {
      const size_t pe_off = ((size_t)h * (size_t)T + (size_t)t) * (size_t)half + (size_t)d;
      const float c = cpe[pe_off];
      const float s = spe[pe_off];
      const float y0 = x0 * c - x1 * s;
      const float y1 = x1 * c + x0 * s;
      x0 = y0; x1 = y1;
    }
    const size_t dst_base = ((size_t)h * (size_t)T_pad + (size_t)t) * (size_t)D;
    dst[dst_base + (size_t)d]        = ec_f32_to_bf16_d(x0);
    dst[dst_base + (size_t)d + half] = ec_f32_to_bf16_d(x1);
  }
}
#endif // __CUDACC__
#endif // __cplusplus
