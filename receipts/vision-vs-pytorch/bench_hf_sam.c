// bench_hf_sam.c — Real-Checkpoint HuggingFace SAM-ViT-Base (93.7M) & SlimSAM-77 (9.7M)
// End-to-End Native CUDA Runner (Image Encoder + Prompt Encoder + Two-Way Mask Decoder)
// Zero Python, zero PyTorch, zero cuBLAS/cuDNN — pure Eureka C11 + CUDA HMMA/IMMA + Fused 2D Rel-Pos FA2!

#define _POSIX_C_SOURCE 200809L

#include "ec_perception.h"
#include "ec_safetensors.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

typedef enum {
  PREC_FP32 = 0,
  PREC_FP16 = 1,
  PREC_INT8 = 2,
} BenchPrec;

static const char *prec_name(BenchPrec p) {
  switch (p) {
    case PREC_FP32: return "eureka_fp32_exact";
    case PREC_FP16: return "eureka_fp16_hmma_graph";
    case PREC_INT8: return "eureka_int8_imma_graph";
    default: return "unknown";
  }
}

typedef struct {
  void *owned_data;
  float *owned_scale;
  ec_p_weight_t w;
} OwnedW;

static void owned_w_free(OwnedW *ow) {
  if (!ow) return;
  ec_p_weight_free(&ow->w);
  free(ow->owned_data);
  free(ow->owned_scale);
  memset(ow, 0, sizeof *ow);
}

static const float *must_f32(const ec_safetensors_t *st, const char *name, int64_t *out_shape, int *out_rank) {
  const ec_st_entry_t *e = ec_st_find(st, name);
  if (!e) { fprintf(stderr, "FATAL: missing tensor '%s'\n", name); exit(1); }
  if (e->dtype != EC_DTYPE_F32) { fprintf(stderr, "FATAL: '%s' dtype=%d != F32\n", name, (int)e->dtype); exit(1); }
  if (out_rank) *out_rank = e->rank;
  if (out_shape) {
    for (int i = 0; i < 5; i++) out_shape[i] = (i < e->rank) ? e->shape[i] : 0;
  }
  return (const float *)ec_st_ptr(st, e);
}

static int make_weight_f32(ec_p_ctx_t *ctx, const float *src, int rank, const int64_t shape[5],
                           BenchPrec prec, int quantize_linear, OwnedW *out) {
  memset(out, 0, sizeof *out);
  size_t ne = 1;
  for (int i = 0; i < rank; i++) ne *= (size_t)shape[i];
  int N = (int)shape[0];
  int K = (N > 0) ? (int)(ne / (size_t)N) : 0;

  if (!quantize_linear || prec == PREC_FP32) {
    if (prec == PREC_INT8 && rank == 4 && shape[0] >= 16 && shape[2] == 3 && shape[3] == 3) {
      int8_t *q = (int8_t *)malloc(ne);
      float *sc = (float *)malloc((size_t)N * sizeof(float));
      if (!q || !sc) { free(q); free(sc); return -1; }
      for (int r = 0; r < N; r++) {
        const float *row = src + (size_t)r * (size_t)K;
        float amax = 0.0f;
        for (int k = 0; k < K; k++) { float a = fabsf(row[k]); if (a > amax) amax = a; }
        float s = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
        float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
        sc[r] = s;
        int8_t *qr = q + (size_t)r * (size_t)K;
        for (int k = 0; k < K; k++) {
          int v = (int)lrintf(row[k] * inv);
          if (v < -127) v = -127;
          if (v > 127) v = 127;
          qr[k] = (int8_t)v;
        }
      }
      out->owned_data = q;
      out->owned_scale = sc;
      return ec_p_weight_from_host(ctx, q, EC_DTYPE_I8, rank, shape, sc, (size_t)N, 1.0f, &out->w);
    }
    if (prec != PREC_FP32 && rank == 4 && shape[0] >= 16) {
      uint16_t *h = (uint16_t *)malloc(ne * sizeof(uint16_t));
      if (!h) return -1;
      for (size_t i = 0; i < ne; i++) h[i] = ec_p_f32_to_f16(src[i]);
      out->owned_data = h;
      return ec_p_weight_from_host(ctx, h, EC_DTYPE_F16, rank, shape, NULL, 0, 1.0f, &out->w);
    }
    float *cp = (float *)malloc(ne * sizeof(float));
    if (!cp) return -1;
    memcpy(cp, src, ne * sizeof(float));
    out->owned_data = cp;
    return ec_p_weight_from_host(ctx, cp, EC_DTYPE_F32, rank, shape, NULL, 0, 1.0f, &out->w);
  }

  if (prec == PREC_FP16) {
    uint16_t *h = (uint16_t *)malloc(ne * sizeof(uint16_t));
    if (!h) return -1;
    for (size_t i = 0; i < ne; i++) h[i] = ec_p_f32_to_f16(src[i]);
    out->owned_data = h;
    return ec_p_weight_from_host(ctx, h, EC_DTYPE_F16, rank, shape, NULL, 0, 1.0f, &out->w);
  }

  if (prec == PREC_INT8) {
    int8_t *q = (int8_t *)malloc(ne);
    float *sc = (float *)malloc((size_t)N * sizeof(float));
    if (!q || !sc) { free(q); free(sc); return -1; }
    for (int r = 0; r < N; r++) {
      const float *row = src + (size_t)r * (size_t)K;
      float amax = 0.0f;
      for (int k = 0; k < K; k++) { float a = fabsf(row[k]); if (a > amax) amax = a; }
      float s = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
      float inv = (amax > 1e-12f) ? (127.0f / amax) : 0.0f;
      sc[r] = s;
      int8_t *qr = q + (size_t)r * (size_t)K;
      for (int k = 0; k < K; k++) {
        int v = (int)lrintf(row[k] * inv);
        if (v < -127) v = -127;
        if (v > 127) v = 127;
        qr[k] = (int8_t)v;
      }
    }
    out->owned_data = q;
    out->owned_scale = sc;
    return ec_p_weight_from_host(ctx, q, EC_DTYPE_I8, rank, shape, sc, (size_t)N, 1.0f, &out->w);
  }
  return -1;
}

static int bind_st(ec_p_ctx_t *ctx, const ec_safetensors_t *st, const char *name,
                   BenchPrec prec, int quantize_linear, OwnedW *out) {
  int64_t sh[5] = {0};
  int rk = 0;
  const float *p = must_f32(st, name, sh, &rk);
  return make_weight_f32(ctx, p, rk, sh, prec, quantize_linear, out);
}

static int cmp_double(const void *a, const void *b) {
  double da = *(const double *)a, db = *(const double *)b;
  return (da < db) ? -1 : (da > db ? 1 : 0);
}

static void compare_arrays(const float *got, const float *ref, size_t n,
                           double *out_cos, double *out_mae, double *out_max) {
  double dot = 0.0, na = 0.0, nb = 0.0, mae = 0.0, mx = 0.0;
  for (size_t i = 0; i < n; i++) {
    double a = got[i], b = ref[i];
    dot += a * b; na += a * a; nb += b * b;
    double d = fabs(a - b);
    mae += d;
    if (d > mx) mx = d;
  }
  *out_cos = (na > 0.0 && nb > 0.0) ? (dot / (sqrt(na) * sqrt(nb))) : 0.0;
  *out_mae = mae / (double)n;
  *out_max = mx;
}

static float *read_f32_file(const char *path, size_t n) {
  FILE *f = fopen(path, "rb");
  if (!f) { fprintf(stderr, "FATAL: cannot open %s\n", path); exit(1); }
  float *buf = (float *)malloc(n * sizeof(float));
  if (!buf || fread(buf, sizeof(float), n, f) != n) { fprintf(stderr, "FATAL: short read %s\n", path); exit(1); }
  fclose(f);
  return buf;
}

// ---------------------------------------------------------------------------
// SAM Vision Encoder + Prompt Encoder + Two-Way Mask Decoder Structs
// ---------------------------------------------------------------------------

typedef struct {
  ec_p_vit_block_t blk;
  OwnedW ow[14];
} SamEncLayer;

typedef struct {
  OwnedW q_w, q_b, k_w, k_b, v_w, v_b, o_w, o_b;
  int d_in, d_att, n_heads;
} SamAttn;

typedef struct {
  SamAttn sa, t2i, i2t;
  OwnedW ln1_w, ln1_b, ln2_w, ln2_b, ln3_w, ln3_b, ln4_w, ln4_b;
  OwnedW mlp1_w, mlp1_b, mlp2_w, mlp2_b;
  int skip_first_layer_pe;
} SamDecLayer;

typedef struct {
  OwnedW proj_in_w, proj_in_b, l0_w, l0_b, proj_out_w, proj_out_b;
  int d_out;
} SamMLP3;

typedef struct {
  int D, MLP, n_heads, head_dim, n_layers;
  int H_grid, W_grid; // 64, 64

  // Encoder
  OwnedW pe_w, pe_b;
  ec_p_buf_t pos_embed; // [4096, D]
  SamEncLayer enc[32];
  OwnedW neck_c1_w; // [256, D] (1x1 conv viewed as Linear!)
  OwnedW neck_ln1_w, neck_ln1_b;
  OwnedW neck_c2_w; // [256, 256, 3, 3]
  OwnedW neck_ln2_w, neck_ln2_b;

  // Decoder (fixed D_dec = 256, 2 layers)
  SamDecLayer dec[2];
  SamAttn final_t2i;
  OwnedW final_ln_w, final_ln_b;
  OwnedW up1_w, up1_b, up_ln_w, up_ln_b, up2_w, up2_b;
  SamMLP3 hyper[4];
  SamMLP3 iou_head;

  // Precomputed prompt & spatial PE device buffers
  ec_p_buf_t d_img_pe;    // [4096, 256]
  ec_p_buf_t d_no_mask;   // [4096, 256] (broadcast no_mask_embed)
  ec_p_buf_t d_point_pe;  // [7, 256] = [iou(1), mask(4), fg_pt(1), pad_pt(1)]
} SamModelC;

static int load_sam_attn(ec_p_ctx_t *ctx, const ec_safetensors_t *st, const char *pfx,
                         int d_in, int d_att, int n_heads, BenchPrec dec_prec, SamAttn *a) {
  char k[256];
  a->d_in = d_in; a->d_att = d_att; a->n_heads = n_heads;
  snprintf(k, sizeof k, "%s.q_proj.weight", pfx);   if (bind_st(ctx, st, k, dec_prec, 1, &a->q_w)) return -1;
  snprintf(k, sizeof k, "%s.q_proj.bias", pfx);     if (bind_st(ctx, st, k, PREC_FP32, 0, &a->q_b)) return -1;
  snprintf(k, sizeof k, "%s.k_proj.weight", pfx);   if (bind_st(ctx, st, k, dec_prec, 1, &a->k_w)) return -1;
  snprintf(k, sizeof k, "%s.k_proj.bias", pfx);     if (bind_st(ctx, st, k, PREC_FP32, 0, &a->k_b)) return -1;
  snprintf(k, sizeof k, "%s.v_proj.weight", pfx);   if (bind_st(ctx, st, k, dec_prec, 1, &a->v_w)) return -1;
  snprintf(k, sizeof k, "%s.v_proj.bias", pfx);     if (bind_st(ctx, st, k, PREC_FP32, 0, &a->v_b)) return -1;
  snprintf(k, sizeof k, "%s.out_proj.weight", pfx); if (bind_st(ctx, st, k, dec_prec, 1, &a->o_w)) return -1;
  snprintf(k, sizeof k, "%s.out_proj.bias", pfx);   if (bind_st(ctx, st, k, PREC_FP32, 0, &a->o_b)) return -1;
  return 0;
}

static void free_sam_attn(SamAttn *a) {
  owned_w_free(&a->q_w); owned_w_free(&a->q_b);
  owned_w_free(&a->k_w); owned_w_free(&a->k_b);
  owned_w_free(&a->v_w); owned_w_free(&a->v_b);
  owned_w_free(&a->o_w); owned_w_free(&a->o_b);
}

static int load_sam_mlp3(ec_p_ctx_t *ctx, const ec_safetensors_t *st, const char *pfx,
                         int d_out, BenchPrec dec_prec, SamMLP3 *m) {
  char k[256];
  m->d_out = d_out;
  snprintf(k, sizeof k, "%s.proj_in.weight", pfx);  if (bind_st(ctx, st, k, dec_prec, 1, &m->proj_in_w)) return -1;
  snprintf(k, sizeof k, "%s.proj_in.bias", pfx);    if (bind_st(ctx, st, k, PREC_FP32, 0, &m->proj_in_b)) return -1;
  snprintf(k, sizeof k, "%s.layers.0.weight", pfx); if (bind_st(ctx, st, k, dec_prec, 1, &m->l0_w)) return -1;
  snprintf(k, sizeof k, "%s.layers.0.bias", pfx);   if (bind_st(ctx, st, k, PREC_FP32, 0, &m->l0_b)) return -1;
  snprintf(k, sizeof k, "%s.proj_out.weight", pfx); if (bind_st(ctx, st, k, dec_prec, 1, &m->proj_out_w)) return -1;
  snprintf(k, sizeof k, "%s.proj_out.bias", pfx);   if (bind_st(ctx, st, k, PREC_FP32, 0, &m->proj_out_b)) return -1;
  return 0;
}

static void free_sam_mlp3(SamMLP3 *m) {
  owned_w_free(&m->proj_in_w); owned_w_free(&m->proj_in_b);
  owned_w_free(&m->l0_w); owned_w_free(&m->l0_b);
  owned_w_free(&m->proj_out_w); owned_w_free(&m->proj_out_b);
}

static void pe_encode_point(float x_norm, float y_norm, const float *gauss_2x128, float out_256[256]) {
  float cx = 2.0f * x_norm - 1.0f;
  float cy = 2.0f * y_norm - 1.0f;
  for (int i = 0; i < 128; i++) {
    float v = (cx * gauss_2x128[i] + cy * gauss_2x128[128 + i]) * (float)(2.0 * M_PI);
    out_256[i]       = sinf(v);
    out_256[128 + i] = cosf(v);
  }
}

static int sam_load(ec_p_ctx_t *ctx, const char *st_path, BenchPrec prec,
                    float pt_x, float pt_y, SamModelC *m) {
  memset(m, 0, sizeof *m);
  ec_safetensors_t st;
  char err[256] = {0};
  if (ec_st_open(&st, st_path, err, sizeof err) != 0) { fprintf(stderr, "FATAL: open %s: %s\n", st_path, err); return -1; }

  int64_t sh[5] = {0};
  int rk = 0;
  must_f32(&st, "vision_encoder.patch_embed.projection.weight", sh, &rk);
  m->D = (int)sh[0];
  must_f32(&st, "vision_encoder.layers.0.mlp.lin1.weight", sh, &rk);
  m->MLP = (int)sh[0];
  must_f32(&st, "vision_encoder.layers.0.attn.rel_pos_h", sh, &rk);
  m->head_dim = (int)sh[1];
  m->n_heads = m->D / m->head_dim;
  m->H_grid = 64;
  m->W_grid = 64;
  m->n_layers = 0;
  for (int l = 0; l < 32; l++) {
    char k[128];
    snprintf(k, sizeof k, "vision_encoder.layers.%d.attn.qkv.weight", l);
    if (ec_st_find(&st, k)) m->n_layers = l + 1;
    else break;
  }

  // Patch embed + pos_embed
  if (bind_st(ctx, &st, "vision_encoder.patch_embed.projection.weight", prec, 0, &m->pe_w)) return -1;
  if (bind_st(ctx, &st, "vision_encoder.patch_embed.projection.bias",   PREC_FP32, 0, &m->pe_b)) return -1;
  const float *pos = must_f32(&st, "vision_encoder.pos_embed", sh, &rk);
  if (ec_p_buf_alloc(ctx, &m->pos_embed, (size_t)(64 * 64) * (size_t)m->D) != 0) return -1;
  if (ec_p_buf_upload(ctx, &m->pos_embed, pos, (size_t)(64 * 64) * (size_t)m->D) != 0) return -1;

  // Auto-detected N ViT blocks (12L Base/SlimSAM, 24L Large, 32L Huge)
  for (int l = 0; l < m->n_layers; l++) {
    SamEncLayer *sl = &m->enc[l];
    char k[256];
    snprintf(k, sizeof k, "vision_encoder.layers.%d.attn.rel_pos_h", l);
    must_f32(&st, k, sh, &rk);
    int is_global = (sh[0] == 127);
    snprintf(k, sizeof k, "vision_encoder.layers.%d.layer_norm1.weight", l); bind_st(ctx, &st, k, PREC_FP32, 0, &sl->ow[0]);
    snprintf(k, sizeof k, "vision_encoder.layers.%d.layer_norm1.bias", l);   bind_st(ctx, &st, k, PREC_FP32, 0, &sl->ow[1]);
    snprintf(k, sizeof k, "vision_encoder.layers.%d.attn.qkv.weight", l);    bind_st(ctx, &st, k, prec, 1, &sl->ow[2]);
    snprintf(k, sizeof k, "vision_encoder.layers.%d.attn.qkv.bias", l);      bind_st(ctx, &st, k, PREC_FP32, 0, &sl->ow[3]);
    snprintf(k, sizeof k, "vision_encoder.layers.%d.attn.proj.weight", l);   bind_st(ctx, &st, k, prec, 1, &sl->ow[4]);
    snprintf(k, sizeof k, "vision_encoder.layers.%d.attn.proj.bias", l);     bind_st(ctx, &st, k, PREC_FP32, 0, &sl->ow[5]);
    snprintf(k, sizeof k, "vision_encoder.layers.%d.layer_norm2.weight", l); bind_st(ctx, &st, k, PREC_FP32, 0, &sl->ow[6]);
    snprintf(k, sizeof k, "vision_encoder.layers.%d.layer_norm2.bias", l);   bind_st(ctx, &st, k, PREC_FP32, 0, &sl->ow[7]);
    snprintf(k, sizeof k, "vision_encoder.layers.%d.mlp.lin1.weight", l);    bind_st(ctx, &st, k, prec, 1, &sl->ow[8]);
    snprintf(k, sizeof k, "vision_encoder.layers.%d.mlp.lin1.bias", l);      bind_st(ctx, &st, k, PREC_FP32, 0, &sl->ow[9]);
    snprintf(k, sizeof k, "vision_encoder.layers.%d.mlp.lin2.weight", l);    bind_st(ctx, &st, k, prec, 1, &sl->ow[10]);
    snprintf(k, sizeof k, "vision_encoder.layers.%d.mlp.lin2.bias", l);      bind_st(ctx, &st, k, PREC_FP32, 0, &sl->ow[11]);
    snprintf(k, sizeof k, "vision_encoder.layers.%d.attn.rel_pos_h", l);     bind_st(ctx, &st, k, PREC_FP32, 0, &sl->ow[12]);
    snprintf(k, sizeof k, "vision_encoder.layers.%d.attn.rel_pos_w", l);     bind_st(ctx, &st, k, PREC_FP32, 0, &sl->ow[13]);

    sl->blk.ln1_w = sl->ow[0].w;  sl->blk.ln1_b = sl->ow[1].w;
    sl->blk.qkv_w = sl->ow[2].w;  sl->blk.qkv_b = sl->ow[3].w;
    sl->blk.proj_w = sl->ow[4].w; sl->blk.proj_b = sl->ow[5].w;
    sl->blk.ln2_w = sl->ow[6].w;  sl->blk.ln2_b = sl->ow[7].w;
    sl->blk.fc1_w = sl->ow[8].w;  sl->blk.fc1_b = sl->ow[9].w;
    sl->blk.fc2_w = sl->ow[10].w; sl->blk.fc2_b = sl->ow[11].w;
    sl->blk.rel_pos_h = sl->ow[12].w;
    sl->blk.rel_pos_w = sl->ow[13].w;
    sl->blk.dim = m->D;
    sl->blk.mlp_dim = m->MLP;
    sl->blk.n_heads = m->n_heads;
    sl->blk.window_size = is_global ? 0 : 14;
    sl->blk.use_rope_2d = 0;
    sl->blk.use_rel_pos_2d = 1;
  }

  // Neck: conv1 [256, D, 1, 1] bound as 2D Linear [256, D] (zero-transpose HWC -> HWC!)
  {
    const float *c1 = must_f32(&st, "vision_encoder.neck.conv1.weight", sh, &rk);
    int64_t sh2[5] = { 256, m->D, 0, 0, 0 };
    if (make_weight_f32(ctx, c1, 2, sh2, prec, 1, &m->neck_c1_w)) return -1;
  }
  bind_st(ctx, &st, "vision_encoder.neck.layer_norm1.weight", PREC_FP32, 0, &m->neck_ln1_w);
  bind_st(ctx, &st, "vision_encoder.neck.layer_norm1.bias",   PREC_FP32, 0, &m->neck_ln1_b);
  bind_st(ctx, &st, "vision_encoder.neck.conv2.weight",       prec,      0, &m->neck_c2_w);
  bind_st(ctx, &st, "vision_encoder.neck.layer_norm2.weight", PREC_FP32, 0, &m->neck_ln2_w);
  bind_st(ctx, &st, "vision_encoder.neck.layer_norm2.bias",   PREC_FP32, 0, &m->neck_ln2_b);

  // Decoder (use FP16 for FAST tier even when encoder is INT8 -> keeps mask logits lossless & fast!)
  BenchPrec dec_prec = (prec == PREC_FP32) ? PREC_FP32 : PREC_FP16;
  for (int l = 0; l < 2; l++) {
    SamDecLayer *dl = &m->dec[l];
    char pfx[160], k[256];
    dl->skip_first_layer_pe = (l == 0) ? 1 : 0;
    snprintf(pfx, sizeof pfx, "mask_decoder.transformer.layers.%d.self_attn", l);
    load_sam_attn(ctx, &st, pfx, 256, 256, 8, dec_prec, &dl->sa);
    snprintf(pfx, sizeof pfx, "mask_decoder.transformer.layers.%d.cross_attn_token_to_image", l);
    load_sam_attn(ctx, &st, pfx, 256, 128, 8, dec_prec, &dl->t2i);
    snprintf(pfx, sizeof pfx, "mask_decoder.transformer.layers.%d.cross_attn_image_to_token", l);
    load_sam_attn(ctx, &st, pfx, 256, 128, 8, dec_prec, &dl->i2t);
    snprintf(k, sizeof k, "mask_decoder.transformer.layers.%d.layer_norm1.weight", l); bind_st(ctx, &st, k, PREC_FP32, 0, &dl->ln1_w);
    snprintf(k, sizeof k, "mask_decoder.transformer.layers.%d.layer_norm1.bias", l);   bind_st(ctx, &st, k, PREC_FP32, 0, &dl->ln1_b);
    snprintf(k, sizeof k, "mask_decoder.transformer.layers.%d.layer_norm2.weight", l); bind_st(ctx, &st, k, PREC_FP32, 0, &dl->ln2_w);
    snprintf(k, sizeof k, "mask_decoder.transformer.layers.%d.layer_norm2.bias", l);   bind_st(ctx, &st, k, PREC_FP32, 0, &dl->ln2_b);
    snprintf(k, sizeof k, "mask_decoder.transformer.layers.%d.layer_norm3.weight", l); bind_st(ctx, &st, k, PREC_FP32, 0, &dl->ln3_w);
    snprintf(k, sizeof k, "mask_decoder.transformer.layers.%d.layer_norm3.bias", l);   bind_st(ctx, &st, k, PREC_FP32, 0, &dl->ln3_b);
    snprintf(k, sizeof k, "mask_decoder.transformer.layers.%d.layer_norm4.weight", l); bind_st(ctx, &st, k, PREC_FP32, 0, &dl->ln4_w);
    snprintf(k, sizeof k, "mask_decoder.transformer.layers.%d.layer_norm4.bias", l);   bind_st(ctx, &st, k, PREC_FP32, 0, &dl->ln4_b);
    snprintf(k, sizeof k, "mask_decoder.transformer.layers.%d.mlp.lin1.weight", l);    bind_st(ctx, &st, k, dec_prec, 1, &dl->mlp1_w);
    snprintf(k, sizeof k, "mask_decoder.transformer.layers.%d.mlp.lin1.bias", l);      bind_st(ctx, &st, k, PREC_FP32, 0, &dl->mlp1_b);
    snprintf(k, sizeof k, "mask_decoder.transformer.layers.%d.mlp.lin2.weight", l);    bind_st(ctx, &st, k, dec_prec, 1, &dl->mlp2_w);
    snprintf(k, sizeof k, "mask_decoder.transformer.layers.%d.mlp.lin2.bias", l);      bind_st(ctx, &st, k, PREC_FP32, 0, &dl->mlp2_b);
  }
  load_sam_attn(ctx, &st, "mask_decoder.transformer.final_attn_token_to_image", 256, 128, 8, dec_prec, &m->final_t2i);
  bind_st(ctx, &st, "mask_decoder.transformer.layer_norm_final_attn.weight", PREC_FP32, 0, &m->final_ln_w);
  bind_st(ctx, &st, "mask_decoder.transformer.layer_norm_final_attn.bias",   PREC_FP32, 0, &m->final_ln_b);

  bind_st(ctx, &st, "mask_decoder.upscale_conv1.weight",     dec_prec,  0, &m->up1_w);
  bind_st(ctx, &st, "mask_decoder.upscale_conv1.bias",       PREC_FP32, 0, &m->up1_b);
  bind_st(ctx, &st, "mask_decoder.upscale_layer_norm.weight",PREC_FP32, 0, &m->up_ln_w);
  bind_st(ctx, &st, "mask_decoder.upscale_layer_norm.bias",  PREC_FP32, 0, &m->up_ln_b);
  bind_st(ctx, &st, "mask_decoder.upscale_conv2.weight",     dec_prec,  0, &m->up2_w);
  bind_st(ctx, &st, "mask_decoder.upscale_conv2.bias",       PREC_FP32, 0, &m->up2_b);

  for (int i = 0; i < 4; i++) {
    char pfx[128];
    snprintf(pfx, sizeof pfx, "mask_decoder.output_hypernetworks_mlps.%d", i);
    load_sam_mlp3(ctx, &st, pfx, 32, dec_prec, &m->hyper[i]);
  }
  load_sam_mlp3(ctx, &st, "mask_decoder.iou_prediction_head", 4, dec_prec, &m->iou_head);

  // Precompute image PE [4096, 256], broadcast no_mask [4096, 256], and prompt tokens [7, 256]
  const float *gauss = must_f32(&st, "shared_image_embedding.positional_embedding", sh, &rk);
  const float *no_m  = must_f32(&st, "prompt_encoder.no_mask_embed.weight", sh, &rk);
  const float *iou_t = must_f32(&st, "mask_decoder.iou_token.weight", sh, &rk);
  const float *msk_t = must_f32(&st, "mask_decoder.mask_tokens.weight", sh, &rk);
  const float *pt1_e = must_f32(&st, "prompt_encoder.point_embed.1.weight", sh, &rk);
  const float *not_p = must_f32(&st, "prompt_encoder.not_a_point_embed.weight", sh, &rk);

  float *h_img_pe  = (float *)malloc(4096u * 256u * sizeof(float));
  float *h_no_mask = (float *)malloc(4096u * 256u * sizeof(float));
  float h_pts[7 * 256];
  for (int y = 0; y < 64; y++) {
    for (int x = 0; x < 64; x++) {
      float xn = ((float)x + 0.5f) / 64.0f;
      float yn = ((float)y + 0.5f) / 64.0f;
      pe_encode_point(xn, yn, gauss, h_img_pe + ((size_t)y * 64u + (size_t)x) * 256u);
      memcpy(h_no_mask + ((size_t)y * 64u + (size_t)x) * 256u, no_m, 256u * sizeof(float));
    }
  }
  memcpy(h_pts + 0 * 256, iou_t, 256u * sizeof(float));
  memcpy(h_pts + 1 * 256, msk_t, 4u * 256u * sizeof(float));
  pe_encode_point((pt_x + 0.5f) / 1024.0f, (pt_y + 0.5f) / 1024.0f, gauss, h_pts + 5 * 256);
  for (int c = 0; c < 256; c++) h_pts[5 * 256 + c] += pt1_e[c];
  memcpy(h_pts + 6 * 256, not_p, 256u * sizeof(float));

  ec_p_buf_alloc(ctx, &m->d_img_pe, 4096u * 256u);
  ec_p_buf_upload(ctx, &m->d_img_pe, h_img_pe, 4096u * 256u);
  ec_p_buf_alloc(ctx, &m->d_no_mask, 4096u * 256u);
  ec_p_buf_upload(ctx, &m->d_no_mask, h_no_mask, 4096u * 256u);
  ec_p_buf_alloc(ctx, &m->d_point_pe, 7u * 256u);
  ec_p_buf_upload(ctx, &m->d_point_pe, h_pts, 7u * 256u);

  free(h_img_pe);
  free(h_no_mask);
  ec_st_close(&st);
  return 0;
}

static void sam_free(SamModelC *m) {
  owned_w_free(&m->pe_w); owned_w_free(&m->pe_b);
  ec_p_buf_free(&m->pos_embed);
  for (int l = 0; l < m->n_layers; l++) {
    for (int i = 0; i < 14; i++) owned_w_free(&m->enc[l].ow[i]);
  }
  owned_w_free(&m->neck_c1_w);
  owned_w_free(&m->neck_ln1_w); owned_w_free(&m->neck_ln1_b);
  owned_w_free(&m->neck_c2_w);
  owned_w_free(&m->neck_ln2_w); owned_w_free(&m->neck_ln2_b);
  for (int l = 0; l < 2; l++) {
    free_sam_attn(&m->dec[l].sa);
    free_sam_attn(&m->dec[l].t2i);
    free_sam_attn(&m->dec[l].i2t);
    owned_w_free(&m->dec[l].ln1_w); owned_w_free(&m->dec[l].ln1_b);
    owned_w_free(&m->dec[l].ln2_w); owned_w_free(&m->dec[l].ln2_b);
    owned_w_free(&m->dec[l].ln3_w); owned_w_free(&m->dec[l].ln3_b);
    owned_w_free(&m->dec[l].ln4_w); owned_w_free(&m->dec[l].ln4_b);
    owned_w_free(&m->dec[l].mlp1_w); owned_w_free(&m->dec[l].mlp1_b);
    owned_w_free(&m->dec[l].mlp2_w); owned_w_free(&m->dec[l].mlp2_b);
  }
  free_sam_attn(&m->final_t2i);
  owned_w_free(&m->final_ln_w); owned_w_free(&m->final_ln_b);
  owned_w_free(&m->up1_w); owned_w_free(&m->up1_b);
  owned_w_free(&m->up_ln_w); owned_w_free(&m->up_ln_b);
  owned_w_free(&m->up2_w); owned_w_free(&m->up2_b);
  for (int i = 0; i < 4; i++) free_sam_mlp3(&m->hyper[i]);
  free_sam_mlp3(&m->iou_head);
  ec_p_buf_free(&m->d_img_pe);
  ec_p_buf_free(&m->d_no_mask);
  ec_p_buf_free(&m->d_point_pe);
}

// Vision Encoder: img [3, 1024, 1024] -> emb_chw [256, 64, 64]
static int sam_encoder_forward(ec_p_ctx_t *ctx, const SamModelC *m,
                               const ec_p_buf_t *d_img,
                               ec_p_buf_t *d_pe_chw, ec_p_buf_t *d_a, ec_p_buf_t *d_b,
                               ec_p_buf_t *d_n1, ec_p_buf_t *d_n2, ec_p_buf_t *d_emb_chw) {
  const int D = m->D;
  if (ec_p_conv2d(ctx, d_img->data, &m->pe_w.w, &m->pe_b.w, d_pe_chw->data,
                  3, 1024, 1024, D, 16, 16, 16, 16, 0, 0, 1, 1, 1, EC_P_ACT_NONE) != 0) return -1;
  if (ec_p_chw_to_hwc(ctx, d_pe_chw->data, d_a->data, D, 64, 64) != 0) return -1;
  if (ec_p_add(ctx, d_a->data, m->pos_embed.data, d_a->data, (size_t)4096 * (size_t)D) != 0) return -1;

  for (int l = 0; l < m->n_layers; l++) {
    const float *in_p = (l & 1) ? d_b->data : d_a->data;
    float *out_p      = (l & 1) ? d_a->data : d_b->data;
    if (ec_p_vit_block_forward(ctx, &m->enc[l].blk, in_p, out_p, 64, 64) != 0) return -1;
  }
  const float *enc_out = (m->n_layers & 1) ? d_b->data : d_a->data;
  // Neck: 1x1 conv1 (as HWC Linear [4096, D] -> [4096, 256]) + LN1 + hwc_to_chw + 3x3 conv2 + LN2!
  if (ec_p_linear(ctx, enc_out, &m->neck_c1_w.w, NULL, NULL, d_n1->data, 4096, 256, D, EC_P_ACT_NONE) != 0) return -1;
  if (ec_p_layernorm(ctx, d_n1->data, &m->neck_ln1_w.w, &m->neck_ln1_b.w, d_n2->data, 4096, 256, 1e-6f) != 0) return -1;
  if (ec_p_hwc_to_chw(ctx, d_n2->data, d_n1->data, 256, 64, 64) != 0) return -1;
  if (ec_p_conv2d(ctx, d_n1->data, &m->neck_c2_w.w, NULL, d_n2->data,
                  256, 64, 64, 256, 3, 3, 1, 1, 1, 1, 1, 1, 1, EC_P_ACT_NONE) != 0) return -1;
  if (ec_p_chw_to_hwc(ctx, d_n2->data, d_n1->data, 256, 64, 64) != 0) return -1;
  if (ec_p_layernorm(ctx, d_n1->data, &m->neck_ln2_w.w, &m->neck_ln2_b.w, d_n2->data, 4096, 256, 1e-6f) != 0) return -1;
  if (ec_p_hwc_to_chw(ctx, d_n2->data, d_emb_chw->data, 256, 64, 64) != 0) return -1;
  return 0;
}

static int run_sam_attn(ec_p_ctx_t *ctx, const SamAttn *a,
                        const float *q_in, int n_q,
                        const float *k_in, const float *v_in, int n_kv,
                        float *out, const float *res,
                        float *b_q, float *b_k, float *b_v, float *b_o) {
  if (ec_p_linear(ctx, q_in, &a->q_w.w, &a->q_b.w, NULL, b_q, n_q,  a->d_att, a->d_in, EC_P_ACT_NONE) != 0) return -1;
  if (ec_p_linear(ctx, k_in, &a->k_w.w, &a->k_b.w, NULL, b_k, n_kv, a->d_att, a->d_in, EC_P_ACT_NONE) != 0) return -1;
  if (ec_p_linear(ctx, v_in, &a->v_w.w, &a->v_b.w, NULL, b_v, n_kv, a->d_att, a->d_in, EC_P_ACT_NONE) != 0) return -1;
  if (ec_p_mha(ctx, b_q, b_k, b_v, b_o, 1, n_q, n_kv, a->n_heads, a->d_att / a->n_heads, 0.0f, 0) != 0) return -1;
  if (ec_p_linear(ctx, b_o, &a->o_w.w, &a->o_b.w, res, out, n_q, a->d_in, a->d_att, EC_P_ACT_NONE) != 0) return -1;
  return 0;
}

static int run_sam_mlp3(ec_p_ctx_t *ctx, const SamMLP3 *m, const float *in_row, float *out_row,
                        float *h0, float *h1) {
  if (ec_p_linear(ctx, in_row, &m->proj_in_w.w, &m->proj_in_b.w, NULL, h0, 1, 256, 256, EC_P_ACT_RELU) != 0) return -1;
  if (ec_p_linear(ctx, h0, &m->l0_w.w, &m->l0_b.w, NULL, h1, 1, 256, 256, EC_P_ACT_RELU) != 0) return -1;
  if (ec_p_linear(ctx, h1, &m->proj_out_w.w, &m->proj_out_b.w, NULL, out_row, 1, m->d_out, 256, EC_P_ACT_NONE) != 0) return -1;
  return 0;
}

typedef struct {
  ec_p_buf_t queries, keys, q_pe, k_pe, tmp_q, tmp_k, tmp_v, tmp_o, tmp_mlp;
  ec_p_buf_t up1_chw, up1_hwc, up2_chw, hyper_out, masks_4, ious_4;
  ec_p_buf_t h0, h1;
} SamDecWork;

static void sam_dec_work_alloc(ec_p_ctx_t *ctx, SamDecWork *w) {
  ec_p_buf_alloc(ctx, &w->queries,  7u * 256u);
  ec_p_buf_alloc(ctx, &w->keys,     4096u * 256u);
  ec_p_buf_alloc(ctx, &w->q_pe,     7u * 256u);
  ec_p_buf_alloc(ctx, &w->k_pe,     4096u * 256u);
  ec_p_buf_alloc(ctx, &w->tmp_q,    4096u * 256u);
  ec_p_buf_alloc(ctx, &w->tmp_k,    4096u * 256u);
  ec_p_buf_alloc(ctx, &w->tmp_v,    4096u * 256u);
  ec_p_buf_alloc(ctx, &w->tmp_o,    4096u * 256u);
  ec_p_buf_alloc(ctx, &w->tmp_mlp,  7u * 2048u);
  ec_p_buf_alloc(ctx, &w->up1_chw,  64u * 128u * 128u);
  ec_p_buf_alloc(ctx, &w->up1_hwc,  64u * 128u * 128u);
  ec_p_buf_alloc(ctx, &w->up2_chw,  32u * 256u * 256u);
  ec_p_buf_alloc(ctx, &w->hyper_out, 4u * 32u);
  ec_p_buf_alloc(ctx, &w->masks_4,  4u * 256u * 256u);
  ec_p_buf_alloc(ctx, &w->ious_4,   4u);
  ec_p_buf_alloc(ctx, &w->h0,       256u);
  ec_p_buf_alloc(ctx, &w->h1,       256u);
}

static void sam_dec_work_free(SamDecWork *w) {
  ec_p_buf_free(&w->queries); ec_p_buf_free(&w->keys);
  ec_p_buf_free(&w->q_pe);    ec_p_buf_free(&w->k_pe);
  ec_p_buf_free(&w->tmp_q);   ec_p_buf_free(&w->tmp_k);
  ec_p_buf_free(&w->tmp_v);   ec_p_buf_free(&w->tmp_o);
  ec_p_buf_free(&w->tmp_mlp);
  ec_p_buf_free(&w->up1_chw); ec_p_buf_free(&w->up1_hwc);
  ec_p_buf_free(&w->up2_chw); ec_p_buf_free(&w->hyper_out);
  ec_p_buf_free(&w->masks_4); ec_p_buf_free(&w->ious_4);
  ec_p_buf_free(&w->h0);      ec_p_buf_free(&w->h1);
}

// Mask Decoder: emb_chw [256, 64, 64] -> masks_4 [4, 256, 256] + ious_4 [4]
static int sam_decoder_forward(ec_p_ctx_t *ctx, const SamModelC *m,
                               const ec_p_buf_t *d_emb_chw, SamDecWork *w) {
  // keys [4096, 256] = HWC(emb_chw) + no_mask_embed; queries [7, 256] = point_pe
  if (ec_p_chw_to_hwc(ctx, d_emb_chw->data, w->keys.data, 256, 64, 64) != 0) return -1;
  if (ec_p_add(ctx, w->keys.data, m->d_no_mask.data, w->keys.data, 4096u * 256u) != 0) return -1;
  if (ec_p_buf_copy(ctx, &w->queries, &m->d_point_pe, 7u * 256u) != 0) return -1;

  for (int l = 0; l < 2; l++) {
    const SamDecLayer *dl = &m->dec[l];
    // 1. Self-attention on queries [7, 256]
    if (dl->skip_first_layer_pe) {
      if (run_sam_attn(ctx, &dl->sa, w->queries.data, 7, w->queries.data, w->queries.data, 7,
                       w->q_pe.data, NULL, w->tmp_q.data, w->tmp_k.data, w->tmp_v.data, w->tmp_o.data) != 0) return -1;
    } else {
      if (ec_p_add(ctx, w->queries.data, m->d_point_pe.data, w->q_pe.data, 7u * 256u) != 0) return -1;
      if (run_sam_attn(ctx, &dl->sa, w->q_pe.data, 7, w->q_pe.data, w->queries.data, 7,
                       w->q_pe.data, w->queries.data, w->tmp_q.data, w->tmp_k.data, w->tmp_v.data, w->tmp_o.data) != 0) return -1;
    }
    if (ec_p_layernorm(ctx, w->q_pe.data, &dl->ln1_w.w, &dl->ln1_b.w, w->queries.data, 7, 256, 1e-6f) != 0) return -1;

    // 2. Cross-attention: tokens -> image
    if (ec_p_add(ctx, w->queries.data, m->d_point_pe.data, w->q_pe.data, 7u * 256u) != 0) return -1;
    if (ec_p_add(ctx, w->keys.data, m->d_img_pe.data, w->k_pe.data, 4096u * 256u) != 0) return -1;
    if (run_sam_attn(ctx, &dl->t2i, w->q_pe.data, 7, w->k_pe.data, w->keys.data, 4096,
                     w->q_pe.data, w->queries.data, w->tmp_q.data, w->tmp_k.data, w->tmp_v.data, w->tmp_o.data) != 0) return -1;
    if (ec_p_layernorm(ctx, w->q_pe.data, &dl->ln2_w.w, &dl->ln2_b.w, w->queries.data, 7, 256, 1e-6f) != 0) return -1;

    // 3. MLP (ReLU) + residual + LN3
    if (ec_p_linear(ctx, w->queries.data, &dl->mlp1_w.w, &dl->mlp1_b.w, NULL, w->tmp_mlp.data, 7, 2048, 256, EC_P_ACT_RELU) != 0) return -1;
    if (ec_p_linear(ctx, w->tmp_mlp.data, &dl->mlp2_w.w, &dl->mlp2_b.w, w->queries.data, w->q_pe.data, 7, 256, 2048, EC_P_ACT_NONE) != 0) return -1;
    if (ec_p_layernorm(ctx, w->q_pe.data, &dl->ln3_w.w, &dl->ln3_b.w, w->queries.data, 7, 256, 1e-6f) != 0) return -1;

    // 4. Cross-attention: image -> tokens
    if (ec_p_add(ctx, w->queries.data, m->d_point_pe.data, w->q_pe.data, 7u * 256u) != 0) return -1;
    if (ec_p_add(ctx, w->keys.data, m->d_img_pe.data, w->k_pe.data, 4096u * 256u) != 0) return -1;
    if (run_sam_attn(ctx, &dl->i2t, w->k_pe.data, 4096, w->q_pe.data, w->queries.data, 7,
                     w->k_pe.data, w->keys.data, w->tmp_q.data, w->tmp_k.data, w->tmp_v.data, w->tmp_o.data) != 0) return -1;
    if (ec_p_layernorm(ctx, w->k_pe.data, &dl->ln4_w.w, &dl->ln4_b.w, w->keys.data, 4096, 256, 1e-6f) != 0) return -1;
  }

  // Final token-to-image attention
  if (ec_p_add(ctx, w->queries.data, m->d_point_pe.data, w->q_pe.data, 7u * 256u) != 0) return -1;
  if (ec_p_add(ctx, w->keys.data, m->d_img_pe.data, w->k_pe.data, 4096u * 256u) != 0) return -1;
  if (run_sam_attn(ctx, &m->final_t2i, w->q_pe.data, 7, w->k_pe.data, w->keys.data, 4096,
                   w->q_pe.data, w->queries.data, w->tmp_q.data, w->tmp_k.data, w->tmp_v.data, w->tmp_o.data) != 0) return -1;
  if (ec_p_layernorm(ctx, w->q_pe.data, &m->final_ln_w.w, &m->final_ln_b.w, w->queries.data, 7, 256, 1e-6f) != 0) return -1;

  // Upscale keys [4096, 256] -> CHW [256, 64, 64] -> ConvT2d -> LN+GELU -> ConvT2d(GELU) -> [32, 256, 256]
  if (ec_p_hwc_to_chw(ctx, w->keys.data, w->k_pe.data, 256, 64, 64) != 0) return -1;
  if (ec_p_conv_transpose2d(ctx, w->k_pe.data, &m->up1_w.w, &m->up1_b.w, w->up1_chw.data,
                            256, 64, 64, 64, 2, 2, 2, 2, 0, 0, EC_P_ACT_NONE) != 0) return -1;
  if (ec_p_chw_to_hwc(ctx, w->up1_chw.data, w->up1_hwc.data, 64, 128, 128) != 0) return -1;
  if (ec_p_layernorm(ctx, w->up1_hwc.data, &m->up_ln_w.w, &m->up_ln_b.w, w->up1_chw.data, 128 * 128, 64, 1e-6f) != 0) return -1;
  if (ec_p_act_inplace(ctx, w->up1_chw.data, 64u * 128u * 128u, EC_P_ACT_GELU) != 0) return -1;
  if (ec_p_hwc_to_chw(ctx, w->up1_chw.data, w->up1_hwc.data, 64, 128, 128) != 0) return -1;
  if (ec_p_conv_transpose2d(ctx, w->up1_hwc.data, &m->up2_w.w, &m->up2_b.w, w->up2_chw.data,
                            64, 128, 128, 32, 2, 2, 2, 2, 0, 0, EC_P_ACT_GELU) != 0) return -1;

  // 4 Hypernetwork MLPs -> [4, 32]
  for (int i = 0; i < 4; i++) {
    if (run_sam_mlp3(ctx, &m->hyper[i], w->queries.data + (size_t)(1 + i) * 256u,
                     w->hyper_out.data + (size_t)i * 32u, w->h0.data, w->h1.data) != 0) return -1;
  }
  // IoU prediction head -> [4]
  if (run_sam_mlp3(ctx, &m->iou_head, w->queries.data, w->ious_4.data, w->h0.data, w->h1.data) != 0) return -1;

  // Mask projection: [4, 32] @ [32, 65536] -> [4, 65536] via 1x1 conv2d (C_in=32, C_out=4, 256x256)!
  ec_p_weight_t w_hyper;
  memset(&w_hyper, 0, sizeof w_hyper);
  w_hyper.dev_ptr = w->hyper_out.data;
  w_hyper.dtype = EC_DTYPE_F32;
  w_hyper.rank = 4;
  w_hyper.shape[0] = 4; w_hyper.shape[1] = 32; w_hyper.shape[2] = 1; w_hyper.shape[3] = 1;
  w_hyper.scalar_scale = 1.0f;
  w_hyper.dev = ctx->dev;
  if (ec_p_conv2d(ctx, w->up2_chw.data, &w_hyper, NULL, w->masks_4.data,
                  32, 256, 256, 4, 1, 1, 1, 1, 0, 0, 1, 1, 1, EC_P_ACT_NONE) != 0) return -1;
  return 0;
}

static void run_sam_bench(const char *tag, const char *st_path,
                          const char *emb_ref_path, const char *masks_ref_path, const char *ious_ref_path,
                          const float *img_host, float pt_x, float pt_y,
                          BenchPrec prec, int n_warm, int n_runs, int export_png) {
  ec_p_ctx_t ctx;
  if (ec_p_ctx_init(&ctx, EC_P_DEV_CUDA) != 0) { fprintf(stderr, "CUDA init failed\n"); exit(1); }
  ec_p_ctx_set_tier(&ctx, prec == PREC_FP32 ? EC_P_TIER_EXACT : EC_P_TIER_FAST);
  // 320 MB persistent arena -> fits SAM-ViT-Large (D=1024, MLP=4096, 16 heads) zero-malloc Graph capture!
  if (ec_p_arena_reserve(&ctx, 80u * 1024u * 1024u) != 0) { fprintf(stderr, "arena reserve failed\n"); exit(1); }

  SamModelC m;
  if (sam_load(&ctx, st_path, prec, pt_x, pt_y, &m) != 0) { fprintf(stderr, "sam_load failed\n"); exit(1); }

  ec_p_buf_t d_img, d_pe_chw, d_a, d_b, d_n1, d_n2, d_emb_chw;
  ec_p_buf_alloc(&ctx, &d_img,     3u * 1024u * 1024u);
  ec_p_buf_upload(&ctx, &d_img, img_host, 3u * 1024u * 1024u);
  ec_p_buf_alloc(&ctx, &d_pe_chw,  (size_t)m.D * 4096u);
  ec_p_buf_alloc(&ctx, &d_a,       (size_t)m.D * 4096u);
  ec_p_buf_alloc(&ctx, &d_b,       (size_t)m.D * 4096u);
  ec_p_buf_alloc(&ctx, &d_n1,      256u * 4096u);
  ec_p_buf_alloc(&ctx, &d_n2,      256u * 4096u);
  ec_p_buf_alloc(&ctx, &d_emb_chw, 256u * 4096u);

  SamDecWork dw;
  sam_dec_work_alloc(&ctx, &dw);

  // First eager run + verification
  if (sam_encoder_forward(&ctx, &m, &d_img, &d_pe_chw, &d_a, &d_b, &d_n1, &d_n2, &d_emb_chw) != 0 ||
      sam_decoder_forward(&ctx, &m, &d_emb_chw, &dw) != 0) {
    fprintf(stderr, "FATAL: forward failed on %s %s\n", tag, prec_name(prec));
    exit(1);
  }
  ec_p_ctx_sync(&ctx);

  float *got_emb   = (float *)malloc(256u * 4096u * sizeof(float));
  float *got_masks = (float *)malloc(4u * 256u * 256u * sizeof(float));
  float got_ious[4];
  ec_p_buf_download(&ctx, got_emb,   &d_emb_chw,  256u * 4096u);
  ec_p_buf_download(&ctx, got_masks, &dw.masks_4, 4u * 256u * 256u);
  ec_p_buf_download(&ctx, got_ious,  &dw.ious_4,  4u);

  float *ref_emb   = read_f32_file(emb_ref_path,   256u * 4096u);
  float *ref_masks = read_f32_file(masks_ref_path, 3u * 256u * 256u); // slices 1..3
  float *ref_ious  = read_f32_file(ious_ref_path,  3u);

  double emb_cos = 0, emb_mae = 0, emb_max = 0;
  compare_arrays(got_emb, ref_emb, 256u * 4096u, &emb_cos, &emb_mae, &emb_max);

  // Compare multimask slices 1..3 against PyTorch FP32 reference!
  double msk_cos = 0, msk_mae = 0, msk_max = 0;
  compare_arrays(got_masks + 256u * 256u, ref_masks, 3u * 256u * 256u, &msk_cos, &msk_mae, &msk_max);

  // Binary IoU on best mask (slice 1 of multimask = index 2 of got_masks[0..3], index 1 of ref_masks[0..2])
  int best_i = 0;
  for (int i = 1; i < 3; i++) if (ref_ious[i] > ref_ious[best_i]) best_i = i;
  const float *gm = got_masks + (size_t)(1 + best_i) * 256u * 256u;
  const float *rm = ref_masks + (size_t)best_i * 256u * 256u;
  size_t inter = 0, uni = 0, fg = 0;
  for (size_t i = 0; i < 256u * 256u; i++) {
    int a = (gm[i] > 0.0f), b = (rm[i] > 0.0f);
    if (a && b) inter++;
    if (a || b) uni++;
    if (a) fg++;
  }
  double mask_iou = (uni > 0) ? ((double)inter / (double)uni) : 1.0;

  if (export_png) {
    uint8_t *bin = (uint8_t *)malloc(256u * 256u);
    for (size_t i = 0; i < 256u * 256u; i++) bin[i] = (gm[i] > 0.0f) ? 1u : 0u;
    char png_path[256];
    snprintf(png_path, sizeof png_path, "/var/tmp/vision-bench-vs-pytorch/eureka_%s_%s_mask.png", tag, prec_name(prec));
    ec_p_export_mask_png(png_path, bin, 256, 256, NULL);
    free(bin);
  }

  // Capture CUDA Graphs for Encoder-only AND Full (Encoder + Decoder)
  ec_p_graph_t g_enc = {0}, g_full = {0};
  int use_graph = (prec != PREC_FP32);
  if (use_graph) {
    if (ec_p_graph_begin(&ctx) == 0 &&
        sam_encoder_forward(&ctx, &m, &d_img, &d_pe_chw, &d_a, &d_b, &d_n1, &d_n2, &d_emb_chw) == 0 &&
        ec_p_graph_end(&ctx, &g_enc) == 0) {
      // captured enc graph
    }
    if (ec_p_graph_begin(&ctx) == 0 &&
        sam_encoder_forward(&ctx, &m, &d_img, &d_pe_chw, &d_a, &d_b, &d_n1, &d_n2, &d_emb_chw) == 0 &&
        sam_decoder_forward(&ctx, &m, &d_emb_chw, &dw) == 0 &&
        ec_p_graph_end(&ctx, &g_full) == 0) {
      // captured full graph
    }
  }

  // Timed runs: Encoder-only
  double *ts_enc  = (double *)malloc((size_t)n_runs * sizeof(double));
  double *ts_full = (double *)malloc((size_t)n_runs * sizeof(double));
  for (int i = 0; i < n_warm; i++) {
    if (g_enc.valid) ec_p_graph_replay(&ctx, &g_enc);
    else sam_encoder_forward(&ctx, &m, &d_img, &d_pe_chw, &d_a, &d_b, &d_n1, &d_n2, &d_emb_chw);
  }
  ec_p_ctx_sync(&ctx);
  for (int i = 0; i < n_runs; i++) {
    double t0 = ec_p_now_ms();
    if (g_enc.valid) ec_p_graph_replay(&ctx, &g_enc);
    else sam_encoder_forward(&ctx, &m, &d_img, &d_pe_chw, &d_a, &d_b, &d_n1, &d_n2, &d_emb_chw);
    ec_p_ctx_sync(&ctx);
    ts_enc[i] = ec_p_now_ms() - t0;
  }

  for (int i = 0; i < n_warm; i++) {
    if (g_full.valid) ec_p_graph_replay(&ctx, &g_full);
    else {
      sam_encoder_forward(&ctx, &m, &d_img, &d_pe_chw, &d_a, &d_b, &d_n1, &d_n2, &d_emb_chw);
      sam_decoder_forward(&ctx, &m, &d_emb_chw, &dw);
    }
  }
  ec_p_ctx_sync(&ctx);
  for (int i = 0; i < n_runs; i++) {
    double t0 = ec_p_now_ms();
    if (g_full.valid) ec_p_graph_replay(&ctx, &g_full);
    else {
      sam_encoder_forward(&ctx, &m, &d_img, &d_pe_chw, &d_a, &d_b, &d_n1, &d_n2, &d_emb_chw);
      sam_decoder_forward(&ctx, &m, &d_emb_chw, &dw);
    }
    ec_p_ctx_sync(&ctx);
    ts_full[i] = ec_p_now_ms() - t0;
  }

  qsort(ts_enc,  (size_t)n_runs, sizeof(double), cmp_double);
  qsort(ts_full, (size_t)n_runs, sizeof(double), cmp_double);
  double med_enc  = ts_enc[n_runs / 2];
  double med_full = ts_full[n_runs / 2];

  printf("RESULT model=%s prec=%s graph=%d/%d enc_ms=%.3f enc_fps=%.1f full_ms=%.3f full_fps=%.1f "
         "emb_cos=%.6f emb_mae=%.5f msk_cos=%.6f mask_iou=%.6f pred_iou=%.4f/%.4f fg=%.4f\n",
         tag, prec_name(prec), g_enc.valid, g_full.valid,
         med_enc, 1000.0 / med_enc, med_full, 1000.0 / med_full,
         emb_cos, emb_mae, msk_cos, mask_iou,
         got_ious[1 + best_i], ref_ious[best_i], (double)fg / (256.0 * 256.0));
  fflush(stdout);

  free(ts_enc); free(ts_full);
  free(got_emb); free(got_masks); free(ref_emb); free(ref_masks); free(ref_ious);
  ec_p_graph_free(&g_enc); ec_p_graph_free(&g_full);
  sam_dec_work_free(&dw);
  ec_p_buf_free(&d_img); ec_p_buf_free(&d_pe_chw); ec_p_buf_free(&d_a); ec_p_buf_free(&d_b);
  ec_p_buf_free(&d_n1); ec_p_buf_free(&d_n2); ec_p_buf_free(&d_emb_chw);
  sam_free(&m);
  ec_p_ctx_free(&ctx);
}

int main(int argc, char **argv) {
  float *img_1024 = read_f32_file("/var/tmp/vision-bench-vs-pytorch/img_1024.f32", 3u * 1024u * 1024u);
  const float pt_x = 288.0f, pt_y = 469.3f;
  const char *filter = (argc > 1) ? argv[1] : "all";

  if (strcmp(filter, "all") == 0 || strcmp(filter, "base") == 0) {
    run_sam_bench("sam_vit_base",
                  "/mnt/storage/models/vision/sam-vit-base/model.safetensors",
                  "/var/tmp/vision-bench-vs-pytorch/sam-vit-base_emb_fp32.f32",
                  "/var/tmp/vision-bench-vs-pytorch/sam-vit-base_masks_fp32.f32",
                  "/var/tmp/vision-bench-vs-pytorch/sam-vit-base_ious_fp32.f32",
                  img_1024, pt_x, pt_y, PREC_FP32, 2, 10, 0);
    run_sam_bench("sam_vit_base",
                  "/mnt/storage/models/vision/sam-vit-base/model.safetensors",
                  "/var/tmp/vision-bench-vs-pytorch/sam-vit-base_emb_fp32.f32",
                  "/var/tmp/vision-bench-vs-pytorch/sam-vit-base_masks_fp32.f32",
                  "/var/tmp/vision-bench-vs-pytorch/sam-vit-base_ious_fp32.f32",
                  img_1024, pt_x, pt_y, PREC_FP16, 10, 50, 1);
    run_sam_bench("sam_vit_base",
                  "/mnt/storage/models/vision/sam-vit-base/model.safetensors",
                  "/var/tmp/vision-bench-vs-pytorch/sam-vit-base_emb_fp32.f32",
                  "/var/tmp/vision-bench-vs-pytorch/sam-vit-base_masks_fp32.f32",
                  "/var/tmp/vision-bench-vs-pytorch/sam-vit-base_ious_fp32.f32",
                  img_1024, pt_x, pt_y, PREC_INT8, 10, 50, 1);
  }

  if (strcmp(filter, "all") == 0 || strcmp(filter, "slimsam77") == 0) {
    run_sam_bench("slimsam_77",
                  "/mnt/storage/models/vision/slimsam/uniform-77/model.safetensors",
                  "/var/tmp/vision-bench-vs-pytorch/slimsam-77_emb_fp32.f32",
                  "/var/tmp/vision-bench-vs-pytorch/slimsam-77_masks_fp32.f32",
                  "/var/tmp/vision-bench-vs-pytorch/slimsam-77_ious_fp32.f32",
                  img_1024, pt_x, pt_y, PREC_FP32, 2, 10, 0);
    run_sam_bench("slimsam_77",
                  "/mnt/storage/models/vision/slimsam/uniform-77/model.safetensors",
                  "/var/tmp/vision-bench-vs-pytorch/slimsam-77_emb_fp32.f32",
                  "/var/tmp/vision-bench-vs-pytorch/slimsam-77_masks_fp32.f32",
                  "/var/tmp/vision-bench-vs-pytorch/slimsam-77_ious_fp32.f32",
                  img_1024, pt_x, pt_y, PREC_FP16, 10, 50, 1);
    run_sam_bench("slimsam_77",
                  "/mnt/storage/models/vision/slimsam/uniform-77/model.safetensors",
                  "/var/tmp/vision-bench-vs-pytorch/slimsam-77_emb_fp32.f32",
                  "/var/tmp/vision-bench-vs-pytorch/slimsam-77_masks_fp32.f32",
                  "/var/tmp/vision-bench-vs-pytorch/slimsam-77_ious_fp32.f32",
                  img_1024, pt_x, pt_y, PREC_INT8, 10, 50, 1);
  }

  if (strcmp(filter, "all") == 0 || strcmp(filter, "slimsam50") == 0) {
    run_sam_bench("slimsam_50",
                  "/mnt/storage/models/vision/slimsam-50/model.safetensors",
                  "/var/tmp/vision-bench-vs-pytorch/slimsam-50_emb_fp32.f32",
                  "/var/tmp/vision-bench-vs-pytorch/slimsam-50_masks_fp32.f32",
                  "/var/tmp/vision-bench-vs-pytorch/slimsam-50_ious_fp32.f32",
                  img_1024, pt_x, pt_y, PREC_FP32, 2, 10, 0);
    run_sam_bench("slimsam_50",
                  "/mnt/storage/models/vision/slimsam-50/model.safetensors",
                  "/var/tmp/vision-bench-vs-pytorch/slimsam-50_emb_fp32.f32",
                  "/var/tmp/vision-bench-vs-pytorch/slimsam-50_masks_fp32.f32",
                  "/var/tmp/vision-bench-vs-pytorch/slimsam-50_ious_fp32.f32",
                  img_1024, pt_x, pt_y, PREC_FP16, 10, 50, 1);
    run_sam_bench("slimsam_50",
                  "/mnt/storage/models/vision/slimsam-50/model.safetensors",
                  "/var/tmp/vision-bench-vs-pytorch/slimsam-50_emb_fp32.f32",
                  "/var/tmp/vision-bench-vs-pytorch/slimsam-50_masks_fp32.f32",
                  "/var/tmp/vision-bench-vs-pytorch/slimsam-50_ious_fp32.f32",
                  img_1024, pt_x, pt_y, PREC_INT8, 10, 50, 1);
  }

  if (strcmp(filter, "all") == 0 || strcmp(filter, "large") == 0) {
    run_sam_bench("sam_vit_large",
                  "/mnt/storage/models/vision/sam-vit-large/model.safetensors",
                  "/var/tmp/vision-bench-vs-pytorch/sam-vit-large_emb_fp32.f32",
                  "/var/tmp/vision-bench-vs-pytorch/sam-vit-large_masks_fp32.f32",
                  "/var/tmp/vision-bench-vs-pytorch/sam-vit-large_ious_fp32.f32",
                  img_1024, pt_x, pt_y, PREC_FP32, 1, 5, 0);
    run_sam_bench("sam_vit_large",
                  "/mnt/storage/models/vision/sam-vit-large/model.safetensors",
                  "/var/tmp/vision-bench-vs-pytorch/sam-vit-large_emb_fp32.f32",
                  "/var/tmp/vision-bench-vs-pytorch/sam-vit-large_masks_fp32.f32",
                  "/var/tmp/vision-bench-vs-pytorch/sam-vit-large_ious_fp32.f32",
                  img_1024, pt_x, pt_y, PREC_FP16, 10, 30, 1);
    run_sam_bench("sam_vit_large",
                  "/mnt/storage/models/vision/sam-vit-large/model.safetensors",
                  "/var/tmp/vision-bench-vs-pytorch/sam-vit-large_emb_fp32.f32",
                  "/var/tmp/vision-bench-vs-pytorch/sam-vit-large_masks_fp32.f32",
                  "/var/tmp/vision-bench-vs-pytorch/sam-vit-large_ious_fp32.f32",
                  img_1024, pt_x, pt_y, PREC_INT8, 10, 30, 1);
  }

  free(img_1024);
  return 0;
}
