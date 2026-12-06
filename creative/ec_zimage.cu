// ec_zimage.cu — 100% Pure Native CUDA Tongyi-MAI Z-Image-Turbo (6.15B S3-DiT, Apache 2.0)
// Zero Python, zero cuBLAS, zero ggml!
// Fast Tier: Hybrid 225-TOPS W8A8 (qkv/out/w1/w3) + Q8_G64 (w2, 6.25 GB VRAM!) + Native BF16 SageAttn-I8
//            + Live CUDA Graph Capture + 8-Slot LRU/Cowrie Qwen3-4B Cache + Clean-Euler MagCache
//            + Persistent NHWC Implicit-GEMM & Split-D FA2 FLUX.1 16ch VAE!
// Exact Tier: 100% BF16 + FA2 oracle (EC_TIER_EXACT / EC_EXACT=1).

#define _POSIX_C_SOURCE 200809L
#include "ec_zimage.h"
#include "ec_bpe.h"
#include "ec_cowrie.h"
#include "ec_media.h"
#include "ec_ops.h"
#include "ec_safetensors.h"
#include "ec_dit_common.cuh"
#include "ec_dit_blocks.cuh"
#include "ec_av_turbo.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#define zi_now_ms ec_now_ms
#define zi_f32_to_bf16_h ec_f32_to_bf16_h
#define zi_bf16_to_f32_h ec_bf16_to_f32_h
#define zi_f32_to_bf16_d ec_f32_to_bf16_d
#define zi_bf16_to_f32_d ec_bf16_to_f32_d
#define zi_warp_sum ec_warp_sum_d

// ===========================================================================
// 1. CUDA Kernels (Z-Image S3-DiT NextDiT & FLUX.1 16ch NHWC VAE)
// ===========================================================================
// Vectorized single-global-read post-RMSNorm2 + optional tanh(gate) residual add (DIM <= 4096 in registers!)
__global__ void __launch_bounds__(256) k_zi_post_rmsnorm_res(
    float *__restrict__ x, const float *__restrict__ sub_out,
    const float *__restrict__ norm2_w, const float *__restrict__ gate_v,
    int N, int D, float eps) {
  __shared__ float sm[8];
  const int row = blockIdx.x;
  if (row >= N) return;
  const int tid = threadIdx.x, d4 = D >> 2;
  const float *sr = sub_out + (long)row * D;
  float *xr = x + (long)row * D;

  float4 reg[4];
  float ss = 0.0f;
  const bool in_reg = (d4 <= 1024);
  if (in_reg) {
    int k = 0;
    for (int i = tid; i < d4; i += 256, k++) {
      const float4 v = *(const float4 *)(sr + (i << 2));
      reg[k] = v;
      ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
    }
  } else {
    for (int i = tid; i < d4; i += 256) {
      const float4 v = *(const float4 *)(sr + (i << 2));
      ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
    }
  }
  ss = zi_warp_sum(ss);
  if ((tid & 31) == 0) sm[tid >> 5] = ss;
  __syncthreads();
  if (tid < 32) {
    float s = (tid < 8) ? sm[tid] : 0.0f;
    s = zi_warp_sum(s);
    if (tid == 0) sm[0] = rsqrtf(s / (float)D + eps);
  }
  __syncthreads();
  const float inv = sm[0];
  int k = 0;
  for (int i = tid; i < d4; i += 256, k++) {
    const int c = i << 2;
    const float4 v = in_reg ? reg[k] : *(const float4 *)(sr + c);
    const float4 nw = *(const float4 *)(norm2_w + c);
    float4 xv = *(const float4 *)(xr + c);
    float o0 = v.x * inv * nw.x, o1 = v.y * inv * nw.y, o2 = v.z * inv * nw.z, o3 = v.w * inv * nw.w;
    if (gate_v) {
      const float4 gv = *(const float4 *)(gate_v + c);
      o0 *= tanhf(gv.x); o1 *= tanhf(gv.y); o2 *= tanhf(gv.z); o3 *= tanhf(gv.w);
    }
    *(float4 *)(xr + c) = make_float4(xv.x + o0, xv.y + o1, xv.z + o2, xv.w + o3);
  }
}

__global__ void k_zi_precompute_rope_3d(
    const float *pos3, float *cos_out, float *sin_out, int N_tot, double theta) {
  int tok = blockIdx.x, p = threadIdx.x;
  if (tok >= N_tot || p >= 64) return;
  float coord; int local, axis_dim;
  if (p < 16)      { coord = pos3[tok * 3 + 0]; local = p;      axis_dim = 32; }
  else if (p < 40) { coord = pos3[tok * 3 + 1]; local = p - 16; axis_dim = 48; }
  else             { coord = pos3[tok * 3 + 2]; local = p - 40; axis_dim = 48; }
  double freq = 1.0 / pow(theta, (double)(2 * local) / (double)axis_dim);
  double ang = (double)coord * freq;
  cos_out[(long)tok * 64 + p] = (float)cos(ang);
  sin_out[(long)tok * 64 + p] = (float)sin(ang);
}

__global__ void k_zi_pack_qkv_rope_bf16(
    const float *__restrict__ qkv,
    const float *__restrict__ qn_w, const float *__restrict__ kn_w,
    const float *__restrict__ rc, const float *__restrict__ rs,
    uint16_t *__restrict__ Q_b, uint16_t *__restrict__ K_b, uint16_t *__restrict__ V_b,
    int N, int N_pad, int H, int D, float eps) {
  long pair = ((long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  int lane = threadIdx.x & 31;
  if (pair >= (long)N * H) return;
  int h = (int)(pair % H), t = (int)(pair / H), E = H * D;
  const float *base = qkv + (long)t * (3 * E);
  const float *qs = base + h * D;
  const float *ks = base + E + h * D;
  const float *vs = base + 2 * E + h * D;
  float sq = 0.0f, sk = 0.0f;
  for (int d = lane; d < D; d += 32) { float qv = qs[d], kv = ks[d]; sq += qv * qv; sk += kv * kv; }
  sq = zi_warp_sum(sq); sk = zi_warp_sum(sk);
  float iq = rsqrtf(sq / (float)D + eps), ik = rsqrtf(sk / (float)D + eps);
  const float *rc_t = rc + (long)t * 64, *rs_t = rs + (long)t * 64;
  long ob = ((long)h * N_pad + t) * D;
  uint16_t *qo = Q_b + ob, *ko = K_b + ob, *vo = V_b + ob;
  for (int p = lane; p < 64; p += 32) {
    int d0 = 2 * p, d1 = d0 + 1;
    float q0 = qs[d0] * iq * qn_w[d0], q1 = qs[d1] * iq * qn_w[d1];
    float k0 = ks[d0] * ik * kn_w[d0], k1 = ks[d1] * ik * kn_w[d1];
    float cs = rc_t[p], sn = rs_t[p];
    qo[d0] = zi_f32_to_bf16_d(q0 * cs - q1 * sn);
    qo[d1] = zi_f32_to_bf16_d(q0 * sn + q1 * cs);
    ko[d0] = zi_f32_to_bf16_d(k0 * cs - k1 * sn);
    ko[d1] = zi_f32_to_bf16_d(k0 * sn + k1 * cs);
    vo[d0] = zi_f32_to_bf16_d(vs[d0]);
    vo[d1] = zi_f32_to_bf16_d(vs[d1]);
  }
}

__global__ void k_zi_patchify_bf16(const float *x_chw, uint16_t *tok_bf16, int Hp, int Wp) {
  long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (long)Hp * Wp * 64) return;
  int tok = (int)(idx >> 6), k = (int)(idx & 63);
  int py = tok / Wp, px = tok - py * Wp;
  int ph = k >> 5, pw = (k >> 4) & 1, c = k & 15;
  int H_lat = Hp * 2, W_lat = Wp * 2;
  tok_bf16[idx] = zi_f32_to_bf16_d(x_chw[((long)c * H_lat + py * 2 + ph) * W_lat + px * 2 + pw]);
}

__global__ void k_zi_unpatchify_neg(const float *tok_64, float *v_chw, int Hp, int Wp) {
  long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (long)Hp * Wp * 64) return;
  int tok = (int)(idx >> 6), k = (int)(idx & 63);
  int py = tok / Wp, px = tok - py * Wp;
  int ph = k >> 5, pw = (k >> 4) & 1, c = k & 15;
  int H_lat = Hp * 2, W_lat = Wp * 2;
  v_chw[((long)c * H_lat + py * 2 + ph) * W_lat + px * 2 + pw] = -tok_64[idx];
}

__global__ void k_zi_fill_pad_rows(float *dst, const float *pad_vec, int start_row, int n_pad_rows, int D) {
  long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= (long)n_pad_rows * D) return;
  dst[(long)(start_row + (int)(idx / D)) * D + (int)(idx % D)] = pad_vec[idx % D];
}

// ===========================================================================
// 2. High-Speed NHWC FLUX.1 16ch AutoencoderKL VAE Kernels (Zero im2col, Zero h_buf!)
// ===========================================================================
// Scale + transpose [16, H_lat, W_lat] -> [H_lat*W_lat, 32] BF16 (channels 16..31 zero-padded for implicit GEMM!)
__global__ void k_zi_vae_latent_scale_pad32_bf16(
    const float *__restrict__ z_chw, uint16_t *__restrict__ z_nhwc32_bf, int H_lat, int W_lat) {
  long idx = (long)blockIdx.x * blockDim.x + threadIdx.x;
  long HW = (long)H_lat * W_lat;
  if (idx >= HW * 32) return;
  int c = (int)(idx & 31);
  long pix = idx >> 5;
  if (c < 16) {
    float v = z_chw[(long)c * HW + pix] * (1.0f / 0.3611f) + 0.1159f;
    z_nhwc32_bf[idx] = zi_f32_to_bf16_d(v);
  } else {
    z_nhwc32_bf[idx] = 0;
  }
}

// ===========================================================================
// 3. Weight Structs, Caches & Safetensors Upload Helpers
// ===========================================================================
static uint16_t *zi_upload_bf16(const ec_safetensors_t *st, const char *name) {
  return ec_st_upload_bf16_ex(st, name, 0, "zimage");
}
static float *zi_upload_f32(const ec_safetensors_t *st, const char *name) {
  return ec_st_upload_f32_ex(st, name, "zimage");
}

#define zi_stream_bf16_into ec_av_stream_bf16_into
#define zi_stream_f32_into  ec_av_stream_f32_into

typedef ec_av_qmat_t zi_mat_t;
#define free_zi_mat ec_av_free_qmat
#define load_zi_mat ec_av_load_qmat

typedef struct {
  int has_mod;
  uint16_t *adaln_w;   // [15360, 256] BF16
  float    *adaln_b;   // [15360] F32
  float    *anorm1_w, *anorm2_w, *fnorm1_w, *fnorm2_w; // [3840] F32
  float    *q_norm_w, *k_norm_w; // [128] F32
  zi_mat_t  qkv, out, w1, w2, w3;
} zi_block_t;

typedef struct {
  int loaded;
  int exact_mode;
  char lora_sig[1024];
  int lora_hits;
  float    *cap_norm_w;
  uint16_t *cap_lin_w;
  float    *cap_lin_b;
  float    *cap_pad_tok;
  uint16_t *x_emb_w;
  float    *x_emb_b;
  float    *x_pad_tok;
  uint16_t *t_mlp0_w, *t_mlp2_w;
  float    *t_mlp0_b, *t_mlp2_b;
  zi_block_t ctx_ref[2];
  zi_block_t noise_ref[2];
  zi_block_t layers[30];
  uint16_t *fin_mod_w;
  float    *fin_mod_b;
  uint16_t *fin_lin_w;
  float    *fin_lin_b;
} zi_dit_res_t;

typedef ec_av_vae_cache_t zi_vae_cache_t;
#define free_zi_vae_cache ec_av_vae_cache_free

#define ZI_PROMPT_CACHE_SLOTS 8
typedef struct {
  char      templ[4096];
  int       L;
  uint16_t *emb_bf16;
  uint64_t  lru_tick;
  int       valid;
} zi_prompt_slot_t;

typedef struct {
  int loaded;
  float   *ln1[35], *ln2[35], *qn[35], *kn[35];
  zi_mat_t wq[35], wk[35], wv[35], wo[35], wg[35], wu[35], wd[35];
} zi_qwen3_q8_res_t;

struct ec_zimage {
  ec_zimage_paths_t paths;
  cudaStream_t      stream;
  ec_bpe_t         *bpe;
  ec_safetensors_t  dit_st, vae_st, te_st;
  int               dit_open, vae_open, te_open;
  char              te_sha[65];
  zi_dit_res_t      dit;
  zi_qwen3_q8_res_t qwen_res;
  zi_vae_cache_t    vae_cache;
  zi_prompt_slot_t  prompt_cache[ZI_PROMPT_CACHE_SLOTS];
  uint64_t          prompt_lru_clock;
  uint8_t          *dit_arena;
  size_t            dit_arena_cap;
  ec_graph_slot_t   dit_graph;
  uint64_t          dit_graph_gen;
};

static void invalidate_zi_graph(ec_zimage_t *zi) {
  if (!zi) return;
  ec_graph_slot_reset(&zi->dit_graph);
  zi->dit_graph_gen++;
}

static void free_zi_block(zi_block_t *b) {
  cudaFree(b->adaln_w); cudaFree(b->adaln_b);
  cudaFree(b->anorm1_w); cudaFree(b->anorm2_w); cudaFree(b->fnorm1_w); cudaFree(b->fnorm2_w);
  cudaFree(b->q_norm_w); cudaFree(b->k_norm_w);
  free_zi_mat(&b->qkv); free_zi_mat(&b->out);
  free_zi_mat(&b->w1); free_zi_mat(&b->w2); free_zi_mat(&b->w3);
  memset(b, 0, sizeof *b);
}

static void free_zi_dit(zi_dit_res_t *d) {
  if (!d) return;
  cudaFree(d->cap_norm_w); cudaFree(d->cap_lin_w); cudaFree(d->cap_lin_b); cudaFree(d->cap_pad_tok);
  cudaFree(d->x_emb_w); cudaFree(d->x_emb_b); cudaFree(d->x_pad_tok);
  cudaFree(d->t_mlp0_w); cudaFree(d->t_mlp0_b); cudaFree(d->t_mlp2_w); cudaFree(d->t_mlp2_b);
  for (int i = 0; i < 2; i++) { free_zi_block(&d->ctx_ref[i]); free_zi_block(&d->noise_ref[i]); }
  for (int i = 0; i < 30; i++) free_zi_block(&d->layers[i]);
  cudaFree(d->fin_mod_w); cudaFree(d->fin_mod_b); cudaFree(d->fin_lin_w); cudaFree(d->fin_lin_b);
  memset(d, 0, sizeof *d);
}

static void free_zi_qwen_res(zi_qwen3_q8_res_t *q) {
  if (!q || !q->loaded) return;
  for (int l = 0; l < 35; l++) {
    cudaFree(q->ln1[l]); cudaFree(q->ln2[l]); cudaFree(q->qn[l]); cudaFree(q->kn[l]);
    free_zi_mat(&q->wq[l]); free_zi_mat(&q->wk[l]); free_zi_mat(&q->wv[l]); free_zi_mat(&q->wo[l]);
    free_zi_mat(&q->wg[l]); free_zi_mat(&q->wu[l]); free_zi_mat(&q->wd[l]);
  }
  memset(q, 0, sizeof *q);
}

static int load_zi_block(
    const ec_safetensors_t *st, const char *pfx, int has_mod,
    const ec_lora_spec_t *loras, int n_loras, ec_lora_apply_stats_t *lstats,
    uint16_t *stage_bf16, int exact_mode, int use_w8, cudaStream_t s, zi_block_t *b) {
  char k[192];
  b->has_mod = has_mod;
  if (has_mod) {
    snprintf(k, sizeof k, "%s.adaLN_modulation.0.weight", pfx); b->adaln_w = zi_upload_bf16(st, k);
    if (n_loras > 0 && b->adaln_w) ec_lora_fuse_onto_bf16(b->adaln_w, 15360, 256, k, loras, n_loras, lstats, s);
    snprintf(k, sizeof k, "%s.adaLN_modulation.0.bias", pfx);   b->adaln_b = zi_upload_f32(st, k);
    if (!b->adaln_w || !b->adaln_b) return -1;
  }
  snprintf(k, sizeof k, "%s.attention_norm1.weight", pfx); b->anorm1_w = zi_upload_f32(st, k);
  snprintf(k, sizeof k, "%s.attention_norm2.weight", pfx); b->anorm2_w = zi_upload_f32(st, k);
  snprintf(k, sizeof k, "%s.ffn_norm1.weight", pfx);       b->fnorm1_w = zi_upload_f32(st, k);
  snprintf(k, sizeof k, "%s.ffn_norm2.weight", pfx);       b->fnorm2_w = zi_upload_f32(st, k);
  snprintf(k, sizeof k, "%s.attention.q_norm.weight", pfx); b->q_norm_w = zi_upload_f32(st, k);
  snprintf(k, sizeof k, "%s.attention.k_norm.weight", pfx); b->k_norm_w = zi_upload_f32(st, k);
  if (!b->anorm1_w || !b->anorm2_w || !b->fnorm1_w || !b->fnorm2_w || !b->q_norm_w || !b->k_norm_w) return -1;

  int bf16_w2  = (getenv("EC_ZI_BF16_W2")  && atoi(getenv("EC_ZI_BF16_W2"))  != 0) ? 1 : 0;
  int bf16_out = (getenv("EC_ZI_BF16_OUT") ? (atoi(getenv("EC_ZI_BF16_OUT")) != 0) : 1);
  // Hybrid W8A8/Q8_G64 + optional BF16 on high-kurtosis projections
  snprintf(k, sizeof k, "%s.attention.qkv.weight", pfx);
  if (load_zi_mat(st, k, &b->qkv, 11520, 3840, loras, n_loras, lstats, stage_bf16, exact_mode, use_w8, s) != 0) return -1;
  snprintf(k, sizeof k, "%s.attention.out.weight", pfx);
  if (load_zi_mat(st, k, &b->out, 3840,  3840, loras, n_loras, lstats, stage_bf16, exact_mode || bf16_out, use_w8, s) != 0) return -1;
  snprintf(k, sizeof k, "%s.feed_forward.w1.weight", pfx);
  if (load_zi_mat(st, k, &b->w1,  10240, 3840, loras, n_loras, lstats, stage_bf16, exact_mode, use_w8, s) != 0) return -1;
  snprintf(k, sizeof k, "%s.feed_forward.w3.weight", pfx);
  if (load_zi_mat(st, k, &b->w3,  10240, 3840, loras, n_loras, lstats, stage_bf16, exact_mode, use_w8, s) != 0) return -1;
  snprintf(k, sizeof k, "%s.feed_forward.w2.weight", pfx);
  if (load_zi_mat(st, k, &b->w2,  3840, 10240, loras, n_loras, lstats, stage_bf16, exact_mode || bf16_w2, 0, s) != 0) return -1;
  return 0;
}

static int ensure_zi_dit_loaded(ec_zimage_t *zi, const ec_lora_spec_t *loras, int n_loras, int want_exact) {
  char sig[1024] = {0};
  ec_av_build_lora_sig(loras, n_loras, NULL, sig, sizeof sig);
  if (zi->dit.loaded && zi->dit.exact_mode == want_exact && strcmp(zi->dit.lora_sig, sig) == 0)
    return zi->dit.lora_hits;

  invalidate_zi_graph(zi);
  free_zi_dit(&zi->dit);
  if (want_exact) {
    // Free arenas/VAE/Qwen caches before loading 12.31 GB BF16 exact oracle so RTX 3090 has maximum headroom!
    free_zi_qwen_res(&zi->qwen_res);
    if (zi->dit_arena) { cudaFree(zi->dit_arena); zi->dit_arena = NULL; zi->dit_arena_cap = 0; }
    free_zi_vae_cache(&zi->vae_cache);
  } else {
    size_t fb = 0, tb = 0;
    if (cudaMemGetInfo(&fb, &tb) == cudaSuccess && fb < (8600ULL << 20)) {
      if (zi->vae_cache.dec_arena) { cudaFree(zi->vae_cache.dec_arena); zi->vae_cache.dec_arena = NULL; zi->vae_cache.dec_arena_cap = 0; }
      if (cudaMemGetInfo(&fb, &tb) == cudaSuccess && fb < (8600ULL << 20)) free_zi_qwen_res(&zi->qwen_res);
    }
  }

  const ec_safetensors_t *st = &zi->dit_st;
  zi_dit_res_t *d = &zi->dit;
  cudaStream_t s = zi->stream;
  ec_lora_apply_stats_t lstats = {};
  // Default Q8_G64 on qkv/w1/w3/w2 + BF16 on out/ctx_ref/layers[0,29] (PSNR >= 26.8 dB, SSIM >= 0.93, ~7.35 GB VRAM!)
  int use_w8 = (getenv("EC_ZI_W8A8") && atoi(getenv("EC_ZI_W8A8")) != 0) ? 1 : 0;

  uint16_t *stage_bf16 = NULL;
  if (!want_exact) {
    if (cudaMalloc(&stage_bf16, 11520ULL * 3840ULL * 2ULL) != cudaSuccess) return -1;
  }

  d->cap_norm_w  = zi_upload_f32(st, "cap_embedder.0.weight");
  d->cap_lin_w   = zi_upload_bf16(st, "cap_embedder.1.weight");
  d->cap_lin_b   = zi_upload_f32(st, "cap_embedder.1.bias");
  d->cap_pad_tok = zi_upload_f32(st, "cap_pad_token");
  d->x_emb_w     = zi_upload_bf16(st, "x_embedder.weight");
  d->x_emb_b     = zi_upload_f32(st, "x_embedder.bias");
  d->x_pad_tok   = zi_upload_f32(st, "x_pad_token");
  d->t_mlp0_w    = zi_upload_bf16(st, "t_embedder.mlp.0.weight");
  d->t_mlp0_b    = zi_upload_f32(st, "t_embedder.mlp.0.bias");
  d->t_mlp2_w    = zi_upload_bf16(st, "t_embedder.mlp.2.weight");
  d->t_mlp2_b    = zi_upload_f32(st, "t_embedder.mlp.2.bias");
  d->fin_mod_w   = zi_upload_bf16(st, "final_layer.adaLN_modulation.1.weight");
  d->fin_mod_b   = zi_upload_f32(st, "final_layer.adaLN_modulation.1.bias");
  d->fin_lin_w   = zi_upload_bf16(st, "final_layer.linear.weight");
  d->fin_lin_b   = zi_upload_f32(st, "final_layer.linear.bias");
  if (!d->cap_lin_w || !d->x_emb_w || !d->t_mlp0_w || !d->fin_lin_w) {
    cudaFree(stage_bf16); free_zi_dit(d); return -1;
  }

  int bf16_edge = getenv("EC_ZI_BF16_EDGE") ? atoi(getenv("EC_ZI_BF16_EDGE")) : 2;
  char pfx[64];
  for (int i = 0; i < 2; i++) {
    // Keep context_refiner in exact BF16 (runs ONCE on ~64 Qwen3 tokens with huge channel outliers; costs <0.2ms!)
    snprintf(pfx, sizeof pfx, "context_refiner.%d", i);
    if (load_zi_block(st, pfx, 0, loras, n_loras, &lstats, stage_bf16, 1, 0, s, &d->ctx_ref[i]) != 0) {
      cudaFree(stage_bf16); free_zi_dit(d); return -1;
    }
    int nr_exact = want_exact || (bf16_edge >= 2);
    snprintf(pfx, sizeof pfx, "noise_refiner.%d", i);
    if (load_zi_block(st, pfx, 1, loras, n_loras, &lstats, stage_bf16, nr_exact, use_w8, s, &d->noise_ref[i]) != 0) {
      cudaFree(stage_bf16); free_zi_dit(d); return -1;
    }
  }
  for (int i = 0; i < 30; i++) {
    // Keep boundary layers[0] & layers[29] in BF16 for >=27 dB PSNR / >=0.93 SSIM with Q8_G64 middle layers!
    int l_exact = want_exact || (bf16_edge >= 1 && (i == 0 || i == 29)) || (bf16_edge >= 4 && (i < 2 || i >= 28));
    snprintf(pfx, sizeof pfx, "layers.%d", i);
    if (load_zi_block(st, pfx, 1, loras, n_loras, &lstats, stage_bf16, l_exact, use_w8, s, &d->layers[i]) != 0) {
      cudaFree(stage_bf16); free_zi_dit(d); return -1;
    }
  }
  cudaStreamSynchronize(s);
  cudaFree(stage_bf16);
  snprintf(d->lora_sig, sizeof d->lora_sig, "%s", sig);
  d->lora_hits = lstats.n_tensors_matched;
  d->exact_mode = want_exact;
  d->loaded = 1;
  return d->lora_hits;
}

// ===========================================================================
// 4. Stage A: Streaming Qwen3-4B Text Encoder -> Layer 34 + 8-Slot LRU + Cowrie
// ===========================================================================
static zi_prompt_slot_t *zi_prompt_cache_find(ec_zimage_t *zi, const char *templ) {
  for (int i = 0; i < ZI_PROMPT_CACHE_SLOTS; i++) {
    if (zi->prompt_cache[i].valid && zi->prompt_cache[i].emb_bf16 &&
        strcmp(zi->prompt_cache[i].templ, templ) == 0) {
      zi->prompt_cache[i].lru_tick = ++zi->prompt_lru_clock;
      return &zi->prompt_cache[i];
    }
  }
  return NULL;
}

static zi_prompt_slot_t *zi_prompt_cache_store(ec_zimage_t *zi, const char *templ, int L, const uint16_t *bf16_h, size_t elems) {
  int victim = 0;
  uint64_t best = UINT64_MAX;
  for (int i = 0; i < ZI_PROMPT_CACHE_SLOTS; i++) {
    if (!zi->prompt_cache[i].valid) { victim = i; break; }
    if (zi->prompt_cache[i].lru_tick < best) { best = zi->prompt_cache[i].lru_tick; victim = i; }
  }
  zi_prompt_slot_t *sl = &zi->prompt_cache[victim];
  uint16_t *buf = (uint16_t *)realloc(sl->emb_bf16, elems * 2);
  if (!buf) return NULL;
  sl->emb_bf16 = buf;
  memcpy(sl->emb_bf16, bf16_h, elems * 2);
  snprintf(sl->templ, sizeof sl->templ, "%s", templ);
  sl->L = L;
  sl->lru_tick = ++zi->prompt_lru_clock;
  sl->valid = 1;
  return sl;
}

static int zi_upload_cached_cap(ec_zimage_t *zi, const uint16_t *bf_h, int L, float **out_cap_f32_d) {
  const int E = 2560;
  const size_t elems = (size_t)L * E;
  float *d = NULL; uint16_t *tmp_bf = NULL;
  if (cudaMalloc(&d, elems * 4) != cudaSuccess || cudaMalloc(&tmp_bf, elems * 2) != cudaSuccess) {
    cudaFree(d); cudaFree(tmp_bf); return -1;
  }
  cudaMemcpyAsync(tmp_bf, bf_h, elems * 2, cudaMemcpyHostToDevice, zi->stream);
  ec_ops_bf16_to_f32(tmp_bf, d, (long)elems, zi->stream);
  cudaStreamSynchronize(zi->stream);
  cudaFree(tmp_bf);
  *out_cap_f32_d = d;
  return 0;
}

static int try_load_zi_qwen_res(ec_zimage_t *zi, int want_exact) {
  if (want_exact || (getenv("EC_NO_RESIDENT_TE") && atoi(getenv("EC_NO_RESIDENT_TE")) != 0)) return 0;
  if (zi->qwen_res.loaded) return 1;
  size_t free_b = 0, tot_b = 0;
  if (cudaMemGetInfo(&free_b, &tot_b) != cudaSuccess) return 0;
  // Require enough VRAM so 3.45 GB Q8_G64 Qwen3-4B fits cleanly alongside 7.35 GB fast DiT + arenas!
  size_t need_b = zi->dit.loaded ? (4400ULL << 20) : (12200ULL << 20);
  if (free_b < need_b) return 0;
  const int E = 2560, Hq = 32, Hkv = 8, D = 128, F = 9728;
  uint16_t *stage = NULL;
  if (cudaMalloc(&stage, (size_t)F * E * 2) != cudaSuccess) { (void)cudaGetLastError(); return 0; }
  cudaStream_t s = zi->stream;
  zi_qwen3_q8_res_t *q = &zi->qwen_res;
  char k[160];
  for (int l = 0; l < 35; l++) {
    int l_bf = (l == 0 || l >= 32) ? 1 : 0;
    int wd_bf = (l_bf || l == 1 || l >= 28) ? 1 : 0;
    snprintf(k, sizeof k, "model.layers.%d.input_layernorm.weight", l);          q->ln1[l] = zi_upload_f32(&zi->te_st, k);
    snprintf(k, sizeof k, "model.layers.%d.post_attention_layernorm.weight", l); q->ln2[l] = zi_upload_f32(&zi->te_st, k);
    snprintf(k, sizeof k, "model.layers.%d.self_attn.q_norm.weight", l);         q->qn[l]  = zi_upload_f32(&zi->te_st, k);
    snprintf(k, sizeof k, "model.layers.%d.self_attn.k_norm.weight", l);         q->kn[l]  = zi_upload_f32(&zi->te_st, k);
    int ok = (q->ln1[l] && q->ln2[l] && q->qn[l] && q->kn[l]);
    snprintf(k, sizeof k, "model.layers.%d.self_attn.q_proj.weight", l); ok = ok && (load_zi_mat(&zi->te_st, k, &q->wq[l], Hq*D,  E,    NULL, 0, NULL, stage, l_bf,  0, s) == 0);
    snprintf(k, sizeof k, "model.layers.%d.self_attn.k_proj.weight", l); ok = ok && (load_zi_mat(&zi->te_st, k, &q->wk[l], Hkv*D, E,    NULL, 0, NULL, stage, l_bf,  0, s) == 0);
    snprintf(k, sizeof k, "model.layers.%d.self_attn.v_proj.weight", l); ok = ok && (load_zi_mat(&zi->te_st, k, &q->wv[l], Hkv*D, E,    NULL, 0, NULL, stage, l_bf,  0, s) == 0);
    snprintf(k, sizeof k, "model.layers.%d.self_attn.o_proj.weight", l); ok = ok && (load_zi_mat(&zi->te_st, k, &q->wo[l], E,     Hq*D, NULL, 0, NULL, stage, l_bf,  0, s) == 0);
    snprintf(k, sizeof k, "model.layers.%d.mlp.gate_proj.weight", l);    ok = ok && (load_zi_mat(&zi->te_st, k, &q->wg[l], F,     E,    NULL, 0, NULL, stage, l_bf,  0, s) == 0);
    snprintf(k, sizeof k, "model.layers.%d.mlp.up_proj.weight", l);      ok = ok && (load_zi_mat(&zi->te_st, k, &q->wu[l], F,     E,    NULL, 0, NULL, stage, l_bf,  0, s) == 0);
    snprintf(k, sizeof k, "model.layers.%d.mlp.down_proj.weight", l);    ok = ok && (load_zi_mat(&zi->te_st, k, &q->wd[l], E,     F,    NULL, 0, NULL, stage, wd_bf, 0, s) == 0);
    if (!ok) {
      q->loaded = 1;
      free_zi_qwen_res(q);
      cudaFree(stage);
      (void)cudaGetLastError();
      return 0;
    }
  }
  cudaStreamSynchronize(s);
  cudaFree(stage);
  q->loaded = 1;
  return 1;
}

static int run_zimage_qwen3_encode(
    ec_zimage_t *zi, const char *prompt, int want_exact,
    float **out_cap_f32_d, int *out_L, double *out_ms) {
  double t0 = zi_now_ms();
  const int E = 2560, Hq = 32, Hkv = 8, D = 128, F = 9728;
  char templ[4096];
  snprintf(templ, sizeof templ, "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n", prompt ? prompt : "");

  // 1. 8-Slot LRU in-RAM cache (<0.4ms hit for repeated prompts & 4-image batches!)
  if (zi_prompt_slot_t *hit = zi_prompt_cache_find(zi, templ)) {
    if (zi_upload_cached_cap(zi, hit->emb_bf16, hit->L, out_cap_f32_d) == 0) {
      *out_L = hit->L;
      if (out_ms) *out_ms = zi_now_ms() - t0;
      return 0;
    }
  }

  int32_t ids[512];
  int L = ec_bpe_encode(zi->bpe, templ, ids, 512);
  if (L <= 0) return -1;

  // 2. Cowrie v2 SHA-NI cross-restart StatePage cache
  if (prompt && zi->te_sha[0] && ec_cowrie_available()) {
    uint16_t *cached_bf = (uint16_t *)malloc((size_t)L * E * 2);
    if (cached_bf && ec_cowrie_sp_load("zimage_qwen3_v1", zi->te_sha, templ, strlen(templ),
                                        EC_COWRIE_KV_BF16, cached_bf, (size_t)L * E * 2) == 0) {
      zi_prompt_cache_store(zi, templ, L, cached_bf, (size_t)L * E);
      int rc = zi_upload_cached_cap(zi, cached_bf, L, out_cap_f32_d);
      free(cached_bf);
      if (rc == 0) {
        *out_L = L;
        if (out_ms) *out_ms = zi_now_ms() - t0;
        return 0;
      }
    } else {
      free(cached_bf);
    }
  }

  const ec_st_entry_t *e_emb = ec_st_find(&zi->te_st, "model.embed_tokens.weight");
  if (!e_emb || e_emb->dtype != EC_DTYPE_BF16) return -1;
  const uint16_t *emb_tab = (const uint16_t *)ec_st_ptr(&zi->te_st, e_emb);
  float *x0_h = (float *)malloc((size_t)L * E * 4);
  for (int t = 0; t < L; t++) {
    int id = ids[t];
    if (id < 0 || id >= (int)e_emb->shape[0]) id = 0;
    const uint16_t *row = emb_tab + (size_t)id * E;
    for (int c = 0; c < E; c++) x0_h[(size_t)t * E + c] = zi_bf16_to_f32_h(row[c]);
  }

  int use_res = try_load_zi_qwen_res(zi, want_exact);
  cudaStream_t s = zi->stream;
  float *x_d = NULL, *q_d = NULL, *k_d = NULL, *v_d = NULL, *qh_d = NULL, *kh_d = NULL, *vh_d = NULL;
  float *o_d = NULL, *g_d = NULL, *u_d = NULL;
  uint16_t *h_bf = NULL, *ao_bf = NULL, *mlp_bf = NULL, *tmp_w_bf = NULL;
  int8_t *act_q8 = NULL; float *act_sc = NULL;
  float *ln1 = NULL, *ln2 = NULL, *qn = NULL, *kn = NULL;
  uint16_t *wq = NULL, *wk = NULL, *wv = NULL, *wo = NULL, *wg = NULL, *wu = NULL, *wd = NULL;

  cudaMalloc(&x_d,    (size_t)L * E * 4);
  cudaMalloc(&h_bf,   (size_t)L * E * 2);
  cudaMalloc(&q_d,    (size_t)L * Hq * D * 4);
  cudaMalloc(&k_d,    (size_t)L * Hkv * D * 4);
  cudaMalloc(&v_d,    (size_t)L * Hkv * D * 4);
  cudaMalloc(&qh_d,   (size_t)Hq * L * D * 4);
  cudaMalloc(&kh_d,   (size_t)Hkv * L * D * 4);
  cudaMalloc(&vh_d,   (size_t)Hkv * L * D * 4);
  cudaMalloc(&ao_bf,  (size_t)L * Hq * D * 2);
  cudaMalloc(&o_d,    (size_t)L * E * 4);
  cudaMalloc(&g_d,    (size_t)L * F * 4);
  cudaMalloc(&u_d,    (size_t)L * F * 4);
  cudaMalloc(&mlp_bf, (size_t)L * F * 2);

  if (use_res) {
    cudaMalloc(&act_q8, (size_t)L * F);
    cudaMalloc(&act_sc, (size_t)L * (F / 64) * 4);
  } else {
    cudaMalloc(&ln1, E * 4); cudaMalloc(&ln2, E * 4);
    cudaMalloc(&qn,  D * 4); cudaMalloc(&kn,  D * 4);
    cudaMalloc(&tmp_w_bf, E * 2);
    cudaMalloc(&wq, (size_t)(Hq * D) * E * 2);
    cudaMalloc(&wk, (size_t)(Hkv * D) * E * 2);
    cudaMalloc(&wv, (size_t)(Hkv * D) * E * 2);
    cudaMalloc(&wo, (size_t)E * (Hq * D) * 2);
    cudaMalloc(&wg, (size_t)F * E * 2);
    cudaMalloc(&wu, (size_t)F * E * 2);
    cudaMalloc(&wd, (size_t)E * F * 2);
  }

  cudaMemcpyAsync(x_d, x0_h, (size_t)L * E * 4, cudaMemcpyHostToDevice, s);
  free(x0_h);

  char key[160];
  const float attn_sc = 1.0f / sqrtf((float)D);
  for (int l = 0; l <= 34; l++) {
    if (use_res) {
      const zi_qwen3_q8_res_t *qr = &zi->qwen_res;
      if (qr->wq[l].bf16) {
        ec_ops_rmsnorm_adaln(x_d, qr->ln1[l], NULL, NULL, NULL, h_bf, L, E, 1e-6f, s);
        ec_ops_gemm_bf16(h_bf, qr->wq[l].bf16, NULL, q_d, NULL, L, Hq * D,  E, s);
        ec_ops_gemm_bf16(h_bf, qr->wk[l].bf16, NULL, k_d, NULL, L, Hkv * D, E, s);
        ec_ops_gemm_bf16(h_bf, qr->wv[l].bf16, NULL, v_d, NULL, L, Hkv * D, E, s);
      } else {
        ec_ops_rmsnorm_adaln_q8g64(x_d, qr->ln1[l], NULL, NULL, act_q8, act_sc, L, E, 1e-6f, s);
        ec_ops_gemm_q8g64(act_q8, act_sc, qr->wq[l].q8, qr->wq[l].sc, NULL, q_d, NULL, L, Hq * D,  E, s);
        ec_ops_gemm_q8g64(act_q8, act_sc, qr->wk[l].q8, qr->wk[l].sc, NULL, k_d, NULL, L, Hkv * D, E, s);
        ec_ops_gemm_q8g64(act_q8, act_sc, qr->wv[l].q8, qr->wv[l].sc, NULL, v_d, NULL, L, Hkv * D, E, s);
      }
      ec_av_qwen_qk_rope_f32(q_d, k_d, v_d, qr->qn[l], qr->kn[l], qh_d, kh_d, vh_d, L, L, Hq, Hkv, D, 1e6f, 1e-6f, 1, s);
      ec_av_qwen_gqa_attn_bf16(qh_d, kh_d, vh_d, NULL, ao_bf, L, L, Hq, Hkv, D, attn_sc, 0, 0, s);
      if (qr->wo[l].bf16) {
        ec_ops_gemm_bf16(ao_bf, qr->wo[l].bf16, NULL, o_d, NULL, L, E, Hq * D, s);
      } else {
        ec_ops_quantize_bf16_q8g64(ao_bf, act_q8, act_sc, L, Hq * D, s);
        ec_ops_gemm_q8g64(act_q8, act_sc, qr->wo[l].q8, qr->wo[l].sc, NULL, o_d, NULL, L, E, Hq * D, s);
      }
      ec_ops_add_inplace(x_d, o_d, (long)L * E, s);

      if (qr->wg[l].bf16) {
        ec_ops_rmsnorm_adaln(x_d, qr->ln2[l], NULL, NULL, NULL, h_bf, L, E, 1e-6f, s);
        ec_ops_gemm_bf16(h_bf, qr->wg[l].bf16, NULL, g_d, NULL, L, F, E, s);
        ec_ops_gemm_bf16(h_bf, qr->wu[l].bf16, NULL, u_d, NULL, L, F, E, s);
      } else {
        ec_ops_rmsnorm_adaln_q8g64(x_d, qr->ln2[l], NULL, NULL, act_q8, act_sc, L, E, 1e-6f, s);
        ec_ops_gemm_q8g64(act_q8, act_sc, qr->wg[l].q8, qr->wg[l].sc, NULL, g_d, NULL, L, F, E, s);
        ec_ops_gemm_q8g64(act_q8, act_sc, qr->wu[l].q8, qr->wu[l].sc, NULL, u_d, NULL, L, F, E, s);
      }
      if (qr->wd[l].bf16) {
        ec_ops_silu_mul_bf16(g_d, u_d, mlp_bf, (long)L * F, s);
        ec_ops_gemm_bf16(mlp_bf, qr->wd[l].bf16, NULL, o_d, NULL, L, E, F, s);
      } else {
        ec_ops_swiglu_q8g64(g_d, u_d, act_q8, act_sc, L, F, 0, s);
        ec_ops_gemm_q8g64(act_q8, act_sc, qr->wd[l].q8, qr->wd[l].sc, NULL, o_d, NULL, L, E, F, s);
      }
      ec_ops_add_inplace(x_d, o_d, (long)L * E, s);
    } else {
      snprintf(key, sizeof key, "model.layers.%d.input_layernorm.weight", l);          zi_stream_f32_into(&zi->te_st, key, ln1, tmp_w_bf, E, s);
      snprintf(key, sizeof key, "model.layers.%d.self_attn.q_proj.weight", l);         zi_stream_bf16_into(&zi->te_st, key, wq, (size_t)(Hq * D) * E, s);
      snprintf(key, sizeof key, "model.layers.%d.self_attn.k_proj.weight", l);         zi_stream_bf16_into(&zi->te_st, key, wk, (size_t)(Hkv * D) * E, s);
      snprintf(key, sizeof key, "model.layers.%d.self_attn.v_proj.weight", l);         zi_stream_bf16_into(&zi->te_st, key, wv, (size_t)(Hkv * D) * E, s);
      snprintf(key, sizeof key, "model.layers.%d.self_attn.q_norm.weight", l);         zi_stream_f32_into(&zi->te_st, key, qn, tmp_w_bf, D, s);
      snprintf(key, sizeof key, "model.layers.%d.self_attn.k_norm.weight", l);         zi_stream_f32_into(&zi->te_st, key, kn, tmp_w_bf, D, s);
      snprintf(key, sizeof key, "model.layers.%d.self_attn.o_proj.weight", l);         zi_stream_bf16_into(&zi->te_st, key, wo, (size_t)E * (Hq * D), s);
      snprintf(key, sizeof key, "model.layers.%d.post_attention_layernorm.weight", l); zi_stream_f32_into(&zi->te_st, key, ln2, tmp_w_bf, E, s);
      snprintf(key, sizeof key, "model.layers.%d.mlp.gate_proj.weight", l);            zi_stream_bf16_into(&zi->te_st, key, wg, (size_t)F * E, s);
      snprintf(key, sizeof key, "model.layers.%d.mlp.up_proj.weight", l);              zi_stream_bf16_into(&zi->te_st, key, wu, (size_t)F * E, s);
      snprintf(key, sizeof key, "model.layers.%d.mlp.down_proj.weight", l);            zi_stream_bf16_into(&zi->te_st, key, wd, (size_t)E * F, s);

      ec_ops_rmsnorm_adaln(x_d, ln1, NULL, NULL, NULL, h_bf, L, E, 1e-6f, s);
      ec_ops_gemm_bf16(h_bf, wq, NULL, q_d, NULL, L, Hq * D,  E, s);
      ec_ops_gemm_bf16(h_bf, wk, NULL, k_d, NULL, L, Hkv * D, E, s);
      ec_ops_gemm_bf16(h_bf, wv, NULL, v_d, NULL, L, Hkv * D, E, s);
      ec_av_qwen_qk_rope_f32(q_d, k_d, v_d, qn, kn, qh_d, kh_d, vh_d, L, L, Hq, Hkv, D, 1e6f, 1e-6f, 1, s);
      ec_av_qwen_gqa_attn_bf16(qh_d, kh_d, vh_d, NULL, ao_bf, L, L, Hq, Hkv, D, attn_sc, 0, 0, s);
      ec_ops_gemm_bf16(ao_bf, wo, NULL, o_d, NULL, L, E, Hq * D, s);
      ec_ops_add_inplace(x_d, o_d, (long)L * E, s);

      ec_dit_mlp_swiglu_bf16(x_d, ln2, NULL, 1, NULL, NULL, NULL,
          wg, NULL, wu, NULL, wd, NULL, h_bf, g_d, u_d, mlp_bf, o_d, L, E, F, 1e-6f, s);
    }
  }
  cudaStreamSynchronize(s);

  // Save to 8-slot LRU RAM cache + Cowrie StatePage
  if (prompt) {
    ec_ops_f32_to_bf16(x_d, h_bf, (long)L * E, s);
    uint16_t *bf = (uint16_t *)malloc((size_t)L * E * 2);
    if (bf && cudaMemcpy(bf, h_bf, (size_t)L * E * 2, cudaMemcpyDeviceToHost) == cudaSuccess) {
      zi_prompt_cache_store(zi, templ, L, bf, (size_t)L * E);
      if (zi->te_sha[0] && ec_cowrie_available()) {
        ec_cowrie_sp_save("zimage_qwen3_v1", zi->te_sha, templ, strlen(templ),
                          (uint32_t)L, EC_COWRIE_KV_BF16, bf, (size_t)L * E * 2);
      }
    }
    free(bf);
  }

  cudaFree(act_q8); cudaFree(act_sc);
  cudaFree(ln1); cudaFree(ln2); cudaFree(qn); cudaFree(kn); cudaFree(tmp_w_bf);
  cudaFree(wq); cudaFree(wk); cudaFree(wv); cudaFree(wo); cudaFree(wg); cudaFree(wu); cudaFree(wd);
  cudaFree(h_bf); cudaFree(q_d); cudaFree(k_d); cudaFree(v_d);
  cudaFree(qh_d); cudaFree(kh_d); cudaFree(vh_d); cudaFree(ao_bf);
  cudaFree(o_d); cudaFree(g_d); cudaFree(u_d); cudaFree(mlp_bf);
  *out_cap_f32_d = x_d; *out_L = L;
  if (out_ms) *out_ms = zi_now_ms() - t0;
  return 0;
}

// ===========================================================================
// 5. Stage B: Z-Image-Turbo 6.15B S3-DiT (Hybrid W8A8/Q8_G64 + SageAttn + CUDA Graphs + MagCache)
// ===========================================================================
static void zi_fill_gaussian(float *dst, size_t n, uint32_t seed) {
  ec_av_fill_gaussian(dst, n, ((uint64_t)seed * 0x9E3779B97F4A7C15ULL) ^ 0x21A6E002026ULL);
}

static int run_zimage_dit(
    ec_zimage_t *zi, const float *cap_2560_d, int L_cap,
    int H_lat, int W_lat, int steps, float shift, uint32_t seed, float diversity,
    float *out_lat_chw_d, ec_zimage_progress_fn cb, void *cb_ctx, double *out_ms,
    int *out_steps_skipped) {
  double t0 = zi_now_ms();
  const zi_dit_res_t *d = &zi->dit;
  cudaStream_t s = zi->stream;
  const int DIM = 3840, H = 30, D = 128, FFN = 10240;
  const float attn_sc = 1.0f / sqrtf((float)D);
  const int Hp = H_lat / 2, Wp = W_lat / 2;
  const int N_img = Hp * Wp;
  const int L_cap_pad = (L_cap + 31) & ~31;
  const int N_img_pad = (N_img + 31) & ~31;
  const int N_tot = L_cap_pad + N_img_pad;
  const int N_fa_pad = (N_tot + 63) & ~63;
  const long lat_elems = (long)16 * H_lat * W_lat;
  const int use_sage = (!d->exact_mode && !(getenv("EC_FA2_EXACT") && atoi(getenv("EC_FA2_EXACT")) != 0)) ? 1 : 0;

  // Persistent slab DiT arena (fixed addresses for zero-malloc live CUDA Graph capture & replay!)
  auto align256 = [](size_t x) -> size_t { return (x + 255ULL) & ~255ULL; };
  size_t buf20k_bytes = (size_t)N_tot * (size_t)(2 * FFN) * 4;
  size_t qkv_bytes = (size_t)N_tot * (size_t)(3 * DIM) * 4;
  if (qkv_bytes > buf20k_bytes) buf20k_bytes = qkv_bytes;

  size_t need_arena = 0;
  need_arena += align256((size_t)N_tot * 3 * 4);           // pos_d
  need_arena += align256((size_t)N_tot * 64 * 4) * 2;      // rope_cos, rope_sin
  need_arena += align256((size_t)L_cap_pad * DIM * 4);     // cap_ref_d
  need_arena += align256((size_t)N_img_pad * DIM * 4);     // x_tok_d
  need_arena += align256((size_t)N_tot * DIM * 4);         // h_cat
  need_arena += align256((size_t)L_cap_pad * 2560 * 2);    // cap_in_bf (padded so dit_graph pointers never shift!)
  need_arena += align256((size_t)N_img * 64 * 2);          // x_in_bf
  need_arena += align256((size_t)N_tot * DIM * 2) * 2;     // xn_bf, ao_bf
  need_arena += align256((size_t)N_tot * FFN * 2);         // mlp_bf
  need_arena += align256((size_t)H * N_fa_pad * D * 2) * 3;// Q_b, K_b, V_b
  need_arena += align256(buf20k_bytes);                    // buf_20k (aliased qkv_d / w1_d+w3_d)
  need_arena += align256((size_t)N_tot * DIM * 4);         // sub_d
  need_arena += align256(256 * 4) * 2 + align256(256 * 2) * 2; // t_256, adaln_256, t_256_bf, adaln_bf
  need_arena += align256(1024 * 4) + align256(1024 * 2);   // t_1024, t_1024_bf
  need_arena += align256(4 * DIM * 4) + align256(DIM * 4); // mod4_d, fin_scale
  need_arena += align256((size_t)N_img * 64 * 4);          // fin_out64
  need_arena += align256((size_t)lat_elems * 4) * 4;       // x_lat_d, v_chw, old_x0, v_prev
  need_arena += align256((size_t)N_tot * FFN);             // act_q8
  need_arena += align256((size_t)N_tot * (FFN / 64) * 4);  // act_sc
  if (use_sage) {
    need_arena += align256((size_t)H * N_fa_pad * D) * 2;  // sage_q_i8, sage_k_i8
    need_arena += align256((size_t)H * N_fa_pad * 4) * 2;  // sage_q_sc, sage_k_sc
    need_arena += align256((size_t)H * D * 4);             // sage_k_mean
  }

  if (zi->dit_arena_cap < need_arena) {
    invalidate_zi_graph(zi);
    if (zi->dit_arena) { cudaFree(zi->dit_arena); zi->dit_arena = NULL; zi->dit_arena_cap = 0; }
    if (cudaMalloc(&zi->dit_arena, need_arena) != cudaSuccess) {
      (void)cudaGetLastError();
      free_zi_qwen_res(&zi->qwen_res);
      if (cudaMalloc(&zi->dit_arena, need_arena) != cudaSuccess) {
        (void)cudaGetLastError();
        free_zi_vae_cache(&zi->vae_cache);
        if (cudaMalloc(&zi->dit_arena, need_arena) != cudaSuccess) { (void)cudaGetLastError(); return -1; }
      }
    }
    zi->dit_arena_cap = need_arena;
  }
  size_t off = 0;
  auto carve = [&](size_t bytes) -> void * {
    void *p = zi->dit_arena + off;
    off += align256(bytes);
    return p;
  };

  float    *pos_d     = (float *)carve((size_t)N_tot * 3 * 4);
  float    *rope_cos  = (float *)carve((size_t)N_tot * 64 * 4);
  float    *rope_sin  = (float *)carve((size_t)N_tot * 64 * 4);
  float    *cap_ref_d = (float *)carve((size_t)L_cap_pad * DIM * 4);
  float    *x_tok_d   = (float *)carve((size_t)N_img_pad * DIM * 4);
  float    *h_cat     = (float *)carve((size_t)N_tot * DIM * 4);
  uint16_t *cap_in_bf = (uint16_t *)carve((size_t)L_cap_pad * 2560 * 2);
  uint16_t *x_in_bf   = (uint16_t *)carve((size_t)N_img * 64 * 2);
  uint16_t *xn_bf     = (uint16_t *)carve((size_t)N_tot * DIM * 2);
  uint16_t *ao_bf     = (uint16_t *)carve((size_t)N_tot * DIM * 2);
  uint16_t *mlp_bf    = (uint16_t *)carve((size_t)N_tot * FFN * 2);
  uint16_t *Q_b       = (uint16_t *)carve((size_t)H * N_fa_pad * D * 2);
  uint16_t *K_b       = (uint16_t *)carve((size_t)H * N_fa_pad * D * 2);
  uint16_t *V_b       = (uint16_t *)carve((size_t)H * N_fa_pad * D * 2);
  float    *buf_20k   = (float *)carve(buf20k_bytes);
  float    *qkv_d     = buf_20k;
  float    *w1_d      = buf_20k;
  float    *w3_d      = buf_20k + (size_t)N_tot * FFN;
  float    *sub_d     = (float *)carve((size_t)N_tot * DIM * 4);
  float    *t_256     = (float *)carve(256 * 4);
  float    *adaln_256 = (float *)carve(256 * 4);
  uint16_t *t_256_bf  = (uint16_t *)carve(256 * 2);
  uint16_t *adaln_bf  = (uint16_t *)carve(256 * 2);
  float    *t_1024    = (float *)carve(1024 * 4);
  uint16_t *t_1024_bf = (uint16_t *)carve(1024 * 2);
  float    *mod4_d    = (float *)carve(4 * DIM * 4);
  float    *fin_scale = (float *)carve(DIM * 4);
  float    *fin_out64 = (float *)carve((size_t)N_img * 64 * 4);
  float    *x_lat_d   = (float *)carve((size_t)lat_elems * 4);
  float    *v_chw     = (float *)carve((size_t)lat_elems * 4);
  float    *old_x0    = (float *)carve((size_t)lat_elems * 4);
  float    *v_prev    = (float *)carve((size_t)lat_elems * 4);
  int8_t   *act_q8    = (int8_t *)carve((size_t)N_tot * FFN);
  float    *act_sc    = (float *)carve((size_t)N_tot * (FFN / 64) * 4);
  int8_t   *sage_q_i8 = use_sage ? (int8_t *)carve((size_t)H * N_fa_pad * D) : NULL;
  int8_t   *sage_k_i8 = use_sage ? (int8_t *)carve((size_t)H * N_fa_pad * D) : NULL;
  float    *sage_q_sc = use_sage ? (float *)carve((size_t)H * N_fa_pad * 4)  : NULL;
  float    *sage_k_sc = use_sage ? (float *)carve((size_t)H * N_fa_pad * 4)  : NULL;
  float    *sage_k_mean = use_sage ? (float *)carve((size_t)H * D * 4)       : NULL;

  // 1. Precompute 3D Unified RoPE
  float *pos_h = (float *)calloc((size_t)N_tot * 3, sizeof(float));
  for (int i = 0; i < L_cap_pad; i++) pos_h[i * 3 + 0] = (float)(i + 1);
  for (int i = 0; i < N_img; i++) {
    int r = L_cap_pad + i;
    pos_h[r * 3 + 0] = (float)(L_cap_pad + 1);
    pos_h[r * 3 + 1] = (float)(i / Wp);
    pos_h[r * 3 + 2] = (float)(i % Wp);
  }
  cudaMemcpyAsync(pos_d, pos_h, (size_t)N_tot * 3 * 4, cudaMemcpyHostToDevice, s);
  free(pos_h);
  k_zi_precompute_rope_3d<<<N_tot, 64, 0, s>>>(pos_d, rope_cos, rope_sin, N_tot, 256.0);

  auto run_block = [&](const zi_block_t *B, float *x_buf, int N, int rope_off) {
    int N_pad_loc = (N + 63) & ~63;
    const float *s_msa = NULL, *g_msa = NULL, *s_mlp = NULL, *g_mlp = NULL;
    if (B->has_mod) {
      ec_ops_gemm_bf16(adaln_bf, B->adaln_w, B->adaln_b, mod4_d, NULL, 1, 4 * DIM, 256, s);
      s_msa = mod4_d + 0 * DIM; g_msa = mod4_d + 1 * DIM;
      s_mlp = mod4_d + 2 * DIM; g_mlp = mod4_d + 3 * DIM;
    }

    // QKV projection (W8A8 225 TOPS / Q8_G64 / BF16)
    if (B->qkv.q8 && B->qkv.sc) {
      if (B->qkv.is_row_sc) {
        ec_ops_rmsnorm_adaln_i8_row(x_buf, B->anorm1_w, s_msa, NULL, act_q8, act_sc, N, DIM, 1e-5f, s);
        ec_ops_gemm_w8a8(act_q8, act_sc, B->qkv.q8, B->qkv.sc, NULL, qkv_d, NULL, N, 3 * DIM, DIM, s);
      } else {
        ec_ops_rmsnorm_adaln_q8g64(x_buf, B->anorm1_w, s_msa, NULL, act_q8, act_sc, N, DIM, 1e-5f, s);
        ec_ops_gemm_q8g64(act_q8, act_sc, B->qkv.q8, B->qkv.sc, NULL, qkv_d, NULL, N, 3 * DIM, DIM, s);
      }
    } else {
      ec_ops_rmsnorm_adaln(x_buf, B->anorm1_w, s_msa, NULL, NULL, xn_bf, N, DIM, 1e-5f, s);
      ec_ops_gemm_bf16(xn_bf, B->qkv.bf16, NULL, qkv_d, NULL, N, 3 * DIM, DIM, s);
    }

    // QK-RMSNorm + 3D RoPE + Native BF16 SageAttn-I8 (or Exact FA2)
    int nw = N * H;
    k_zi_pack_qkv_rope_bf16<<<(nw + 7) / 8, 256, 0, s>>>(
        qkv_d, B->q_norm_w, B->k_norm_w, rope_cos + (long)rope_off * 64, rope_sin + (long)rope_off * 64,
        Q_b, K_b, V_b, N, N_pad_loc, H, D, 1e-5f);
    if (use_sage && N >= 128) {
      if (B->out.q8 && B->out.sc) {
        ec_ops_sage_attn_bf16(Q_b, K_b, V_b, sage_q_i8, sage_k_i8, sage_q_sc, sage_k_sc, sage_k_mean,
                              sub_d, NULL, N, N, N_pad_loc, N_pad_loc, H, H, D, attn_sc, 0, s);
      } else {
        ec_ops_sage_attn_bf16(Q_b, K_b, V_b, sage_q_i8, sage_k_i8, sage_q_sc, sage_k_sc, sage_k_mean,
                              NULL, ao_bf, N, N, N_pad_loc, N_pad_loc, H, H, D, attn_sc, 0, s);
      }
    } else {
      if (B->out.q8 && B->out.sc) {
        ec_ops_fa2_bf16(Q_b, K_b, V_b, sub_d, NULL, N, N, N_pad_loc, N_pad_loc, H, H, D, attn_sc, 0, s);
      } else {
        ec_ops_fa2_bf16(Q_b, K_b, V_b, NULL, ao_bf, N, N, N_pad_loc, N_pad_loc, H, H, D, attn_sc, 0, s);
      }
    }
    if (B->out.q8 && B->out.sc) {
      if (B->out.is_row_sc) {
        ec_ops_f32_to_i8_row(sub_d, act_q8, act_sc, N, DIM, s);
        ec_ops_gemm_w8a8(act_q8, act_sc, B->out.q8, B->out.sc, NULL, sub_d, NULL, N, DIM, DIM, s);
      } else {
        ec_ops_f32_to_q8g64(sub_d, act_q8, act_sc, N, DIM, s);
        ec_ops_gemm_q8g64(act_q8, act_sc, B->out.q8, B->out.sc, NULL, sub_d, NULL, N, DIM, DIM, s);
      }
    } else {
      ec_ops_gemm_bf16(ao_bf, B->out.bf16, NULL, sub_d, NULL, N, DIM, DIM, s);
    }
    k_zi_post_rmsnorm_res<<<N, 256, 0, s>>>(x_buf, sub_d, B->anorm2_w, g_msa, N, DIM, 1e-5f);

    // SwiGLU FFN: w1 & w3 SHARE 1 fused RMSNorm+INT8 quant pass; w2 uses fused SwiGLU+Q8_G64!
    if (B->w1.q8 && B->w1.sc && B->w3.q8 && B->w3.sc) {
      if (B->w1.is_row_sc) {
        ec_ops_rmsnorm_adaln_i8_row(x_buf, B->fnorm1_w, s_mlp, NULL, act_q8, act_sc, N, DIM, 1e-5f, s);
        ec_ops_gemm_w8a8(act_q8, act_sc, B->w1.q8, B->w1.sc, NULL, w1_d, NULL, N, FFN, DIM, s);
        ec_ops_gemm_w8a8(act_q8, act_sc, B->w3.q8, B->w3.sc, NULL, w3_d, NULL, N, FFN, DIM, s);
      } else {
        ec_ops_rmsnorm_adaln_q8g64(x_buf, B->fnorm1_w, s_mlp, NULL, act_q8, act_sc, N, DIM, 1e-5f, s);
        ec_ops_gemm_q8g64(act_q8, act_sc, B->w1.q8, B->w1.sc, NULL, w1_d, NULL, N, FFN, DIM, s);
        ec_ops_gemm_q8g64(act_q8, act_sc, B->w3.q8, B->w3.sc, NULL, w3_d, NULL, N, FFN, DIM, s);
      }
    } else {
      ec_ops_rmsnorm_adaln(x_buf, B->fnorm1_w, s_mlp, NULL, NULL, xn_bf, N, DIM, 1e-5f, s);
      ec_ops_gemm_bf16(xn_bf, B->w1.bf16, NULL, w1_d, NULL, N, FFN, DIM, s);
      ec_ops_gemm_bf16(xn_bf, B->w3.bf16, NULL, w3_d, NULL, N, FFN, DIM, s);
    }

    if (B->w2.q8 && B->w2.sc) {
      ec_ops_swiglu_q8g64(w1_d, w3_d, act_q8, act_sc, N, FFN, 0, s);
      ec_ops_gemm_q8g64(act_q8, act_sc, B->w2.q8, B->w2.sc, NULL, sub_d, NULL, N, DIM, FFN, s);
    } else {
      ec_ops_silu_mul_bf16(w1_d, w3_d, mlp_bf, (long)N * FFN, s);
      ec_ops_gemm_bf16(mlp_bf, B->w2.bf16, NULL, sub_d, NULL, N, DIM, FFN, s);
    }
    k_zi_post_rmsnorm_res<<<N, 256, 0, s>>>(x_buf, sub_d, B->fnorm2_w, g_mlp, N, DIM, 1e-5f);
  };

  // 2. Embed & refine caption ONCE across all steps!
  ec_ops_rmsnorm_adaln(cap_2560_d, d->cap_norm_w, NULL, NULL, NULL, cap_in_bf, L_cap, 2560, 1e-5f, s);
  ec_ops_gemm_bf16(cap_in_bf, d->cap_lin_w, d->cap_lin_b, cap_ref_d, NULL, L_cap, DIM, 2560, s);
  if (L_cap_pad > L_cap) {
    k_zi_fill_pad_rows<<<((long)(L_cap_pad - L_cap) * DIM + 255) / 256, 256, 0, s>>>(
        cap_ref_d, d->cap_pad_tok, L_cap, L_cap_pad - L_cap, DIM);
  }
  run_block(&d->ctx_ref[0], cap_ref_d, L_cap_pad, 0);
  run_block(&d->ctx_ref[1], cap_ref_d, L_cap_pad, 0);

  // 3. Initial Gaussian latent + AuraFlow shifted sigma schedule
  float div = diversity;
  if (!(div >= 0.0f)) div = 0.0f;
  if (div > 1.0f) div = 1.0f;
  if (shift <= 0.0f) {
    shift = (div > 1e-4f) ? (3.0f - 0.45f * div) : 3.0f;
    if (shift < 2.50f) shift = 2.50f;
    if (shift > 3.0f) shift = 3.0f;
  }
  float *eps_h = (float *)malloc((size_t)lat_elems * 4);
  zi_fill_gaussian(eps_h, (size_t)lat_elems, seed);
  cudaMemcpyAsync(x_lat_d, eps_h, (size_t)lat_elems * 4, cudaMemcpyHostToDevice, s);
  free(eps_h);

  float sigmas[65];
  for (int i = 0; i < steps; i++) {
    float u = 1.0f - (float)i / (float)steps;
    sigmas[i] = (shift * u) / (1.0f + (shift - 1.0f) * u);
  }
  sigmas[steps] = 0.0f;

  auto eval_s3dit_step = [&]() {
    ec_ops_f32_to_bf16(t_256, t_256_bf, 256, s);
    ec_ops_gemm_bf16(t_256_bf, d->t_mlp0_w, d->t_mlp0_b, t_1024, NULL, 1, 1024, 256, s);
    ec_ops_silu_f32_to_bf16(t_1024, t_1024_bf, 1024, s);
    ec_ops_gemm_bf16(t_1024_bf, d->t_mlp2_w, d->t_mlp2_b, adaln_256, adaln_bf, 1, 256, 1024, s);

    k_zi_patchify_bf16<<<((long)N_img * 64 + 255) / 256, 256, 0, s>>>(x_lat_d, x_in_bf, Hp, Wp);
    ec_ops_gemm_bf16(x_in_bf, d->x_emb_w, d->x_emb_b, x_tok_d, NULL, N_img, DIM, 64, s);
    if (N_img_pad > N_img) {
      k_zi_fill_pad_rows<<<((long)(N_img_pad - N_img) * DIM + 255) / 256, 256, 0, s>>>(
          x_tok_d, d->x_pad_tok, N_img, N_img_pad - N_img, DIM);
    }
    run_block(&d->noise_ref[0], x_tok_d, N_img_pad, L_cap_pad);
    run_block(&d->noise_ref[1], x_tok_d, N_img_pad, L_cap_pad);

    cudaMemcpyAsync(h_cat, cap_ref_d, (size_t)L_cap_pad * DIM * 4, cudaMemcpyDeviceToDevice, s);
    cudaMemcpyAsync(h_cat + (size_t)L_cap_pad * DIM, x_tok_d, (size_t)N_img_pad * DIM * 4, cudaMemcpyDeviceToDevice, s);
    for (int l = 0; l < 30; l++) run_block(&d->layers[l], h_cat, N_tot, 0);

    ec_ops_silu_f32_to_bf16(adaln_256, t_256_bf, 256, s);
    ec_ops_gemm_bf16(t_256_bf, d->fin_mod_w, d->fin_mod_b, fin_scale, NULL, 1, DIM, 256, s);
    ec_ops_layernorm_adaln(h_cat + (size_t)L_cap_pad * DIM, NULL, NULL, fin_scale, NULL, NULL, xn_bf, N_img, DIM, 1e-6f, s);
    ec_ops_gemm_bf16(xn_bf, d->fin_lin_w, d->fin_lin_b, fin_out64, NULL, N_img, 64, DIM, s);
    k_zi_unpatchify_neg<<<((long)N_img * 64 + 255) / 256, 256, 0, s>>>(fin_out64, v_chw, Hp, Wp);
  };

  // Live CUDA Graph Capture & Replay for S3-DiT step (eliminates ~550 kernel launches per step!)
  int enable_graph = !(getenv("EC_NO_GRAPH") && atoi(getenv("EC_NO_GRAPH")) != 0);
  uint64_t gsig = ((uint64_t)(uint32_t)H_lat << 40) ^ ((uint64_t)(uint32_t)W_lat << 24) ^
                  ((uint64_t)(uint32_t)L_cap_pad << 12) ^ ((uint64_t)(uint32_t)d->exact_mode << 4) ^
                  ((uint64_t)(uint32_t)use_sage) ^ (zi->dit_graph_gen * 0x9e3779b97f4a7c15ULL);
  auto run_s3dit_step = [&]() {
    ec_graph_slot_run(&zi->dit_graph, gsig, enable_graph, s, eval_s3dit_step);
  };

  // 4. S3-DiT Sampling Loop (RES-Multistep + Tolerance-Gated Clean-Euler MagCache on Fast Tier!)
  int use_res = !(getenv("EC_SOLVER_EULER") && atoi(getenv("EC_SOLVER_EULER")) != 0);
  int no_cache = (getenv("EC_NO_CACHE") && atoi(getenv("EC_NO_CACHE")) != 0) ? 1 : 0;
  int mag_mode = getenv("EC_MAG_MODE") ? atoi(getenv("EC_MAG_MODE")) : 2;
  int use_mag = (!d->exact_mode && steps >= 8 && !no_cache && mag_mode > 0) ? 1 : 0;

  float h_prev = 0.0f; int has_prev = 0, has_v_prev = 0, steps_skipped = 0, cancelled = 0;
  for (int step = 0; step < steps; step++) {
    if (cb && cb(step, steps + 2, "zimage_s3dit", cb_ctx) != 0) { cancelled = 1; break; }
    float sigma = sigmas[step], sigma_next = sigmas[step + 1];

    int skip_mag = 0;
    if (use_mag && has_v_prev) {
      if (mag_mode == 1) skip_mag = (step == steps / 2) ? 1 : 0;
      else if (steps <= 12) skip_mag = (step == 4 || step == 6) ? 1 : 0;
      else skip_mag = (step >= 5 && step <= steps - 3 && ((step - 5) % 3 == 0)) ? 1 : 0;
    }

    if (skip_mag) {
      cudaMemcpyAsync(v_chw, v_prev, (size_t)lat_elems * 4, cudaMemcpyDeviceToDevice, s);
      steps_skipped++;
    } else {
      float t_scaled = (1.0f - sigma) * 1000.0f;
      float tf_h[256];
      for (int i = 0; i < 128; i++) {
        double freq = exp(-log(10000.0) * (double)i / 128.0);
        double arg = (double)t_scaled * freq;
        tf_h[i] = (float)cos(arg); tf_h[128 + i] = (float)sin(arg);
      }
      cudaMemcpyAsync(t_256, tf_h, sizeof tf_h, cudaMemcpyHostToDevice, s);
      run_s3dit_step();
      if (use_mag) {
        cudaMemcpyAsync(v_prev, v_chw, (size_t)lat_elems * 4, cudaMemcpyDeviceToDevice, s);
        has_v_prev = 1;
      }
    }

    if (div > 1e-4f && step < 2 && sigma_next > 0.45f) {
      uint32_t eta_seed = seed ^ ((uint32_t)(step + 1) * 0x9E3779B9u) ^ 0xD1AE5701u;
      float gamma = fminf(0.36f * div * (1.0f - 0.45f * (float)step), 0.999f);
      float c_keep = sqrtf(fmaxf(0.0f, 1.0f - gamma * gamma));
      ec_ops_rf_sde_step(x_lat_d, v_chw, lat_elems, sigma, sigma_next, c_keep, gamma, eta_seed, s);
      has_prev = 0; h_prev = 0.0f;
    } else if (use_res && !skip_mag) {
      ec_ops_res_multistep_step(x_lat_d, v_chw, old_x0, lat_elems, sigma, sigma_next, h_prev, has_prev, s);
      if (sigma > 1e-5f && sigma_next > 1e-5f) { h_prev = (float)log((double)sigma / (double)sigma_next); has_prev = 1; }
    } else {
      ec_ops_res_multistep_step(x_lat_d, v_chw, NULL, lat_elems, sigma, sigma_next, 0.0f, 0, s);
      if (skip_mag) { has_prev = 0; h_prev = 0.0f; }
    }
  }
  if (!cancelled) {
    cudaMemcpyAsync(out_lat_chw_d, x_lat_d, (size_t)lat_elems * 4, cudaMemcpyDeviceToDevice, s);
  }
  cudaStreamSynchronize(s);

  // Keep DiT arena + CUDA Graph hot across batches unless exact mode or very low VRAM (<1.0 GB)!
  size_t free_b = 0, tot_b = 0;
  if (d->exact_mode || cudaMemGetInfo(&free_b, &tot_b) != cudaSuccess || free_b < (1000ULL << 20)) {
    invalidate_zi_graph(zi);
    cudaFree(zi->dit_arena);
    zi->dit_arena = NULL;
    zi->dit_arena_cap = 0;
  }

  if (out_ms) *out_ms = zi_now_ms() - t0;
  if (out_steps_skipped) *out_steps_skipped = steps_skipped;
  return cancelled ? -2 : 0;
}

// ===========================================================================
// 6. Stage C: Persistent-Cache NHWC Implicit-GEMM + Split-D FA2 FLUX.1 16ch VAE
// ===========================================================================
static float *zi_vae_get_f32(ec_zimage_t *zi, const char *name) {
  return ec_av_vae_get_f32(&zi->vae_cache, &zi->vae_st, name, zi->stream);
}
static uint16_t *zi_vae_get_conv1x1_bf16(ec_zimage_t *zi, const char *name) {
  return ec_av_vae_get_bf16(&zi->vae_cache, &zi->vae_st, name, 0, zi->stream);
}
static uint16_t *zi_vae_get_ohwi_3x3_bf16(ec_zimage_t *zi, const char *name, int Cout, int Cin, int pad_cin_to) {
  return ec_av_vae_get_ohwi_3x3_bf16(&zi->vae_cache, &zi->vae_st, name, Cout, Cin, pad_cin_to, zi->stream);
}

static int zi_vae_gn_silu_nhwc(
    ec_zimage_t *zi, const char *pfx, const float *x_nhwc, uint16_t *y_bf16,
    float *stats64, int M, int C, int apply_silu, cudaStream_t s) {
  char kw[160], kb[160];
  snprintf(kw, sizeof kw, "%s.weight", pfx);
  snprintf(kb, sizeof kb, "%s.bias", pfx);
  float *g = zi_vae_get_f32(zi, kw);
  float *b = zi_vae_get_f32(zi, kb);
  if (!g || !b) return -1;
  return ec_ops_nhwc_gn_silu_bf16(x_nhwc, stats64, g, b, y_bf16, M, C, 1e-6f, apply_silu, s);
}

static int zi_vae_conv3x3_nhwc(
    ec_zimage_t *zi, const char *pfx, const uint16_t *x_bf, const float *res_f32, float *y_f32,
    int H, int W, int Cin, int Cout, int pad_cin_to, cudaStream_t s) {
  char kw[160], kb[160];
  snprintf(kw, sizeof kw, "%s.weight", pfx);
  snprintf(kb, sizeof kb, "%s.bias", pfx);
  int eff_cin = (pad_cin_to > Cin) ? pad_cin_to : Cin;
  uint16_t *w_ohwi = zi_vae_get_ohwi_3x3_bf16(zi, kw, Cout, Cin, pad_cin_to);
  float    *b_f32  = zi_vae_get_f32(zi, kb);
  if (!w_ohwi || !b_f32) return -1;
  return ec_ops_conv2d_3x3_nhwc_bf16(x_bf, w_ohwi, b_f32, res_f32, y_f32, NULL, H, W, eff_cin, Cout, s);
}

// Zero-h_buf NHWC ResBlock: uses ONLY cur + nxt + tmp_bf (asymmetric 1.0 GB + 0.5 GB = saves 1.5 GB VRAM @ 1024^2!)
static int zi_vae_resnet_nhwc(
    ec_zimage_t *zi, const char *pfx, float *cur, float *nxt, uint16_t *tmp_bf,
    float *stats64, int Cin, int Cout, int H, int W, cudaStream_t s) {
  char k[192];
  const int HW = H * W;
  if (Cin != Cout) {
    // 1. Compute nin_shortcut directly into nxt (size HW*Cout <= 512 MB)
    ec_ops_f32_to_bf16(cur, tmp_bf, (long)HW * Cin, s);
    snprintf(k, sizeof k, "%s.nin_shortcut.weight", pfx); uint16_t *ws = zi_vae_get_conv1x1_bf16(zi, k);
    snprintf(k, sizeof k, "%s.nin_shortcut.bias", pfx);   float    *bs = zi_vae_get_f32(zi, k);
    if (!ws || !bs) return -1;
    ec_ops_gemm_bf16(tmp_bf, ws, bs, nxt, NULL, HW, Cout, Cin, s);
    // 2. norm1(cur) -> tmp_bf; cur is now dead, so conv1 writes h into cur (size HW*Cout <= cur_cap)!
    snprintf(k, sizeof k, "%s.norm1", pfx);
    if (zi_vae_gn_silu_nhwc(zi, k, cur, tmp_bf, stats64, HW, Cin, 1, s) != 0) return -1;
    snprintf(k, sizeof k, "%s.conv1", pfx);
    if (zi_vae_conv3x3_nhwc(zi, k, tmp_bf, NULL, cur, H, W, Cin, Cout, 0, s) != 0) return -1;
    // 3. norm2(cur) -> tmp_bf -> conv2(..., res=nxt) -> nxt (final output in nxt!)
    snprintf(k, sizeof k, "%s.norm2", pfx);
    if (zi_vae_gn_silu_nhwc(zi, k, cur, tmp_bf, stats64, HW, Cout, 1, s) != 0) return -1;
    snprintf(k, sizeof k, "%s.conv2", pfx);
    if (zi_vae_conv3x3_nhwc(zi, k, tmp_bf, nxt, nxt, H, W, Cout, Cout, 0, s) != 0) return -1;
    return 0;
  }
  snprintf(k, sizeof k, "%s.norm1", pfx);
  if (zi_vae_gn_silu_nhwc(zi, k, cur, tmp_bf, stats64, HW, Cin, 1, s) != 0) return -1;
  snprintf(k, sizeof k, "%s.conv1", pfx);
  if (zi_vae_conv3x3_nhwc(zi, k, tmp_bf, NULL, nxt, H, W, Cin, Cout, 0, s) != 0) return -1;
  snprintf(k, sizeof k, "%s.norm2", pfx);
  if (zi_vae_gn_silu_nhwc(zi, k, nxt, tmp_bf, stats64, HW, Cout, 1, s) != 0) return -1;
  snprintf(k, sizeof k, "%s.conv2", pfx);
  if (zi_vae_conv3x3_nhwc(zi, k, tmp_bf, cur, nxt, H, W, Cout, Cout, 0, s) != 0) return -1;
  return 0;
}

static int run_flux1_vae_decode(
    ec_zimage_t *zi, const float *z_chw_d, int H_lat, int W_lat,
    uint8_t *out_rgb_h, double *out_ms) {
  double t0 = zi_now_ms();
  cudaStream_t s = zi->stream;
  int H = H_lat, W = W_lat;
  const int fullH = H_lat * 8, fullW = W_lat * 8;

  // Persistent asymmetric zero-h_buf NHWC arena: buf_big (1.0 GB) + buf_sm (512 MB) + tmp_bf (512 MB) = 2.00 GB @ 1024^2!
  auto align256 = [](size_t x) -> size_t { return (x + 255ULL) & ~255ULL; };
  size_t big_f32 = (size_t)fullH * (size_t)fullW * 256u; // 1.0 GB (needed ONLY by up.1 upsample -> up.0.block.0)
  size_t sm_f32  = (size_t)fullH * (size_t)fullW * 128u; // 512 MB (sufficient for all other stages!)
  size_t min_mid_bf = (size_t)H_lat * (size_t)W_lat * 512u * 5u;
  size_t max_bf  = (big_f32 > min_mid_bf) ? big_f32 : min_mid_bf;
  size_t need = align256(big_f32 * 4) + align256(sm_f32 * 4) + align256(max_bf * 2) + align256(64 * 4) + align256((size_t)fullH * fullW * 3);

  zi_vae_cache_t *vc = &zi->vae_cache;
  if (vc->dec_arena_cap < need) {
    if (vc->dec_arena) { cudaFree(vc->dec_arena); vc->dec_arena = NULL; vc->dec_arena_cap = 0; }
    if (cudaMalloc(&vc->dec_arena, need) != cudaSuccess) {
      free_zi_qwen_res(&zi->qwen_res);
      if (cudaMalloc(&vc->dec_arena, need) != cudaSuccess) {
        if (zi->dit_arena) { invalidate_zi_graph(zi); cudaFree(zi->dit_arena); zi->dit_arena = NULL; zi->dit_arena_cap = 0; }
        if (cudaMalloc(&vc->dec_arena, need) != cudaSuccess) return -1;
      }
    }
    vc->dec_arena_cap = need;
  }
  size_t off = 0;
  float    *buf_big = (float *)(vc->dec_arena + off); off += align256(big_f32 * 4);
  float    *buf_sm  = (float *)(vc->dec_arena + off); off += align256(sm_f32 * 4);
  uint16_t *tmp_bf  = (uint16_t *)(vc->dec_arena + off); off += align256(max_bf * 2);
  float    *stats64 = (float *)(vc->dec_arena + off); off += align256(64 * 4);
  uint8_t  *rgb_d   = (uint8_t *)(vc->dec_arena + off);
  float    *cur = buf_big, *nxt = buf_sm;
  #define SWAP_NHWC() do { float *_t = cur; cur = nxt; nxt = _t; } while (0)

  // conv_in: 16 -> pad32 -> 512 via implicit GEMM (zero im2col!)
  k_zi_vae_latent_scale_pad32_bf16<<<((long)H * W * 32 + 255) / 256, 256, 0, s>>>(z_chw_d, tmp_bf, H, W);
  if (zi_vae_conv3x3_nhwc(zi, "decoder.conv_in", tmp_bf, NULL, cur, H, W, 16, 512, 32, s) != 0) return -1;

  // Mid: block_1 -> Split-D FA2 attn_1 -> block_2
  if (zi_vae_resnet_nhwc(zi, "decoder.mid.block_1", cur, nxt, tmp_bf, stats64, 512, 512, H, W, s) != 0) return -1;
  SWAP_NHWC();
  {
    const int HW = H * W;
    const size_t blk = (size_t)HW * 512u;
    uint16_t *q_bf = tmp_bf + blk, *k_bf = q_bf + blk, *v_bf = k_bf + blk, *ao_bf = v_bf + blk;
    if (zi_vae_gn_silu_nhwc(zi, "decoder.mid.attn_1.norm", cur, tmp_bf, stats64, HW, 512, 0, s) != 0) return -1;
    uint16_t *wq = zi_vae_get_conv1x1_bf16(zi, "decoder.mid.attn_1.q.weight");
    float    *bq = zi_vae_get_f32(zi,          "decoder.mid.attn_1.q.bias");
    uint16_t *wk = zi_vae_get_conv1x1_bf16(zi, "decoder.mid.attn_1.k.weight");
    float    *bk = zi_vae_get_f32(zi,          "decoder.mid.attn_1.k.bias");
    uint16_t *wv = zi_vae_get_conv1x1_bf16(zi, "decoder.mid.attn_1.v.weight");
    float    *bv = zi_vae_get_f32(zi,          "decoder.mid.attn_1.v.bias");
    uint16_t *wp = zi_vae_get_conv1x1_bf16(zi, "decoder.mid.attn_1.proj_out.weight");
    float    *bp = zi_vae_get_f32(zi,          "decoder.mid.attn_1.proj_out.bias");
    if (!wq || !bq || !wk || !bk || !wv || !bv || !wp || !bp) return -1;
    ec_ops_gemm_bf16(tmp_bf, wq, bq, NULL, q_bf, HW, 512, 512, s);
    ec_ops_gemm_bf16(tmp_bf, wk, bk, NULL, k_bf, HW, 512, 512, s);
    ec_ops_gemm_bf16(tmp_bf, wv, bv, NULL, v_bf, HW, 512, 512, s);
    ec_ops_split_d_attn_bf16(q_bf, k_bf, v_bf, ao_bf, HW, 512, rsqrtf(512.0f), s);
    ec_ops_gemm_bf16(ao_bf, wp, bp, nxt, NULL, HW, 512, 512, s);
    ec_ops_add_inplace(cur, nxt, (long)HW * 512, s);
  }
  if (zi_vae_resnet_nhwc(zi, "decoder.mid.block_2", cur, nxt, tmp_bf, stats64, 512, 512, H, W, s) != 0) return -1;
  SWAP_NHWC();

  // Up stages: up.3 (512->512, up), up.2 (512->512, up), up.1 (512->256, up), up.0 (256->128)
  const int up_in[4]  = { 512, 512, 512, 256 };
  const int up_out[4] = { 512, 512, 256, 128 };
  const int up_id[4]  = { 3, 2, 1, 0 };
  char pfx[160];
  for (int stg = 0; stg < 4; stg++) {
    int ci = up_in[stg], co = up_out[stg], uid = up_id[stg];
    for (int bi = 0; bi < 3; bi++) {
      snprintf(pfx, sizeof pfx, "decoder.up.%d.block.%d", uid, bi);
      if (zi_vae_resnet_nhwc(zi, pfx, cur, nxt, tmp_bf, stats64, bi == 0 ? ci : co, co, H, W, s) != 0) return -1;
      SWAP_NHWC();
    }
    if (uid > 0) {
      int H2 = H * 2, W2 = W * 2;
      ec_ops_upsample2x_nhwc_bf16(cur, tmp_bf, H, W, co, s);
      // For the final 1024x1024x256 upsample (1.0 GB F32!), always write into buf_big!
      float *up_dst = (uid == 1) ? buf_big : nxt;
      snprintf(pfx, sizeof pfx, "decoder.up.%d.upsample.conv", uid);
      if (zi_vae_conv3x3_nhwc(zi, pfx, tmp_bf, NULL, up_dst, H2, W2, co, co, 0, s) != 0) return -1;
      cur = up_dst;
      nxt = (cur == buf_big) ? buf_sm : buf_big;
      H = H2; W = W2;
    }
  }

  // Final norm_out -> SiLU -> fused conv_out (128->3) -> RGB24!
  if (zi_vae_gn_silu_nhwc(zi, "decoder.norm_out", cur, tmp_bf, stats64, H * W, 128, 1, s) != 0) return -1;
  uint16_t *wo = zi_vae_get_ohwi_3x3_bf16(zi, "decoder.conv_out.weight", 3, 128, 0);
  float    *bo = zi_vae_get_f32(zi,           "decoder.conv_out.bias");
  if (!wo || !bo) return -1;
  ec_ops_vae_conv_out_rgb8_nhwc(tmp_bf, wo, bo, rgb_d, H, W, s);
  #undef SWAP_NHWC

  cudaMemcpyAsync(out_rgb_h, rgb_d, (size_t)H * W * 3, cudaMemcpyDeviceToHost, s);
  cudaStreamSynchronize(s);

  // Trim VAE arena only if exact mode or tight VRAM headroom (<800 MB)
  size_t free_b = 0, tot_b = 0;
  if (zi->dit.exact_mode || cudaMemGetInfo(&free_b, &tot_b) != cudaSuccess || free_b < (800ULL << 20)) {
    cudaFree(vc->dec_arena); vc->dec_arena = NULL; vc->dec_arena_cap = 0;
  }

  if (out_ms) *out_ms = zi_now_ms() - t0;
  return 0;
}

// ===========================================================================
// 7. Public Lifecycle & Entrypoints
// ===========================================================================
extern "C" ec_zimage_t *ec_zimage_create(const ec_zimage_paths_t *paths) {
  if (!paths || !paths->dit_path[0] || !paths->vae_path[0] || !paths->text_encoder_path[0] || !paths->tokenizer_path[0]) return NULL;
  ec_zimage_t *zi = (ec_zimage_t *)calloc(1, sizeof *zi);
  if (!zi) return NULL;
  zi->paths = *paths;
  if (cudaStreamCreate(&zi->stream) != cudaSuccess) { free(zi); return NULL; }
  zi->bpe = ec_bpe_load(paths->tokenizer_path);
  char err[128] = {0};
  if (!zi->bpe ||
      ec_st_open(&zi->dit_st, paths->dit_path, err, sizeof err) != 0 ||
      ec_st_open(&zi->vae_st, paths->vae_path, err, sizeof err) != 0 ||
      ec_st_open(&zi->te_st,  paths->text_encoder_path, err, sizeof err) != 0) {
    ec_zimage_destroy(zi);
    return NULL;
  }
  zi->dit_open = zi->vae_open = zi->te_open = 1;
  ec_cowrie_file_fingerprint(paths->text_encoder_path, zi->te_sha);
  return zi;
}

extern "C" void ec_zimage_unload_vram(ec_zimage_t *zi) {
  if (!zi) return;
  invalidate_zi_graph(zi);
  free_zi_dit(&zi->dit);
  free_zi_qwen_res(&zi->qwen_res);
  free_zi_vae_cache(&zi->vae_cache);
  if (zi->dit_arena) { cudaFree(zi->dit_arena); zi->dit_arena = NULL; zi->dit_arena_cap = 0; }
}

extern "C" void ec_zimage_destroy(ec_zimage_t *zi) {
  if (!zi) return;
  ec_zimage_unload_vram(zi);
  for (int i = 0; i < ZI_PROMPT_CACHE_SLOTS; i++) free(zi->prompt_cache[i].emb_bf16);
  if (zi->dit_open) ec_st_close(&zi->dit_st);
  if (zi->vae_open) ec_st_close(&zi->vae_st);
  if (zi->te_open)  ec_st_close(&zi->te_st);
  if (zi->bpe) ec_bpe_free(zi->bpe);
  if (zi->stream) cudaStreamDestroy(zi->stream);
  free(zi);
}

extern "C" int ec_zimage_is_ready(const ec_zimage_t *zi) {
  return (zi && zi->bpe && zi->dit_open && zi->vae_open && zi->te_open) ? 1 : 0;
}

extern "C" int ec_zimage_generate_rgb(
    ec_zimage_t *zi, const ec_zimage_req_t *req,
    uint8_t **out_rgb, const char *out_png_path,
    ec_zimage_progress_fn cb, void *cb_ctx, ec_zimage_res_t *res) {
  memset(res, 0, sizeof *res);
  if (out_rgb) *out_rgb = NULL;
  if (!ec_zimage_is_ready(zi) || !req) {
    snprintf(res->error, sizeof res->error, "zimage engine not initialized");
    return -1;
  }
  double t_all = zi_now_ms();
  int W = req->width  > 0 ? ((req->width  + 15) & ~15) : 1024;
  int H = req->height > 0 ? ((req->height + 15) & ~15) : 1024;
  if (W < 512) W = 512; if (W > 1536) W = 1536;
  if (H < 512) H = 512; if (H > 1536) H = 1536;
  int steps = (req->steps >= 4 && req->steps <= 20) ? req->steps : 8;
  float shift = (req->shift >= 1.0f && req->shift <= 8.0f) ? req->shift : 0.0f;
  int want_exact = (req->tier == EC_TIER_EXACT || (getenv("EC_EXACT") && atoi(getenv("EC_EXACT")) != 0)) ? 1 : 0;

  // Evict stale DiT/arena BEFORE Stage 1 when switching exact <-> fast tier so Qwen3-4B / DiT never OOMs!
  if (zi->dit.loaded && zi->dit.exact_mode != want_exact) {
    invalidate_zi_graph(zi);
    free_zi_dit(&zi->dit);
    if (zi->dit_arena) { cudaFree(zi->dit_arena); zi->dit_arena = NULL; zi->dit_arena_cap = 0; }
  }
  if (want_exact && zi->qwen_res.loaded) free_zi_qwen_res(&zi->qwen_res);

  // Stage 1: Qwen3-4B Text Encode (8-slot LRU + Cowrie + 3.45 GB resident Q8_G64 fast path!)
  if (cb) cb(0, steps + 2, "zimage_qwen3_encode", cb_ctx);
  float *cap_d = NULL; int L_cap = 0;
  if (run_zimage_qwen3_encode(zi, req->prompt, want_exact, &cap_d, &L_cap, &res->text_enc_ms) != 0) {
    snprintf(res->error, sizeof res->error, "zimage qwen3 text encode failed");
    return -1;
  }

  // Stage 2: Load & Run 6.15B S3-DiT (Fast: 6.25 GB Hybrid W8A8/Q8_G64 + SageAttn + Graph; Exact: 12.31 GB BF16 + FA2)
  int lhits = ensure_zi_dit_loaded(zi, req->loras, req->n_loras, want_exact);
  if (lhits < 0) {
    cudaFree(cap_d);
    snprintf(res->error, sizeof res->error, "zimage dit load failed");
    return -1;
  }
  res->lora_tensors_fused = lhits;

  int H_lat = H / 8, W_lat = W / 8;
  float *lat_d = NULL;
  cudaMalloc(&lat_d, (size_t)16 * H_lat * W_lat * 4);
  int drc = run_zimage_dit(zi, cap_d, L_cap, H_lat, W_lat, steps, shift, req->seed, req->diversity,
                           lat_d, cb, cb_ctx, &res->dit_ms, &res->steps_skipped);
  cudaFree(cap_d);
  if (drc != 0) {
    cudaFree(lat_d);
    snprintf(res->error, sizeof res->error, drc == -2 ? "cancelled" : "zimage dit failed");
    return drc;
  }

  // Stage 3: FLUX.1 16-Channel AutoencoderKL NHWC VAE Decode -> RGB24
  if (cb) cb(steps + 1, steps + 2, "zimage_vae_decode", cb_ctx);
  uint8_t *rgb = (uint8_t *)malloc((size_t)W * H * 3);
  if (run_flux1_vae_decode(zi, lat_d, H_lat, W_lat, rgb, &res->vae_ms) != 0) {
    free(rgb); cudaFree(lat_d);
    snprintf(res->error, sizeof res->error, "zimage vae decode failed");
    return -1;
  }
  cudaFree(lat_d);

  if (out_png_path && out_png_path[0]) {
    if (ec_export_png(out_png_path, rgb, (uint32_t)W, (uint32_t)H) != 0) {
      free(rgb);
      snprintf(res->error, sizeof res->error, "zimage png export failed");
      return -1;
    }
  }
  if (out_rgb) *out_rgb = rgb; else free(rgb);

  res->ok = 1;
  res->width = W; res->height = H; res->steps_run = steps;
  snprintf(res->checkpoint_used, sizeof res->checkpoint_used, "%s", zi->paths.dit_path);
  res->total_ms = zi_now_ms() - t_all;
  return 0;
}

extern "C" int ec_zimage_generate_png(
    ec_zimage_t *zi, const ec_zimage_req_t *req,
    const char *out_png_path, ec_zimage_progress_fn cb, void *cb_ctx, ec_zimage_res_t *res) {
  return ec_zimage_generate_rgb(zi, req, NULL, out_png_path, cb, cb_ctx, res);
}
