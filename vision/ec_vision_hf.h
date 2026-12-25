// ec_vision_hf.h — Real HuggingFace Safetensors Adapters for Eureka Native Perception HTTP API
// Supports zero-Python, zero-PyTorch, zero-cuBLAS native CUDA/CPU execution of:
//   1. SAM-ViT-Base / SAM-ViT-Large / SlimSAM-50 / SlimSAM-77  (Fused 2D Rel-Pos HMMA FA2 + HMMA ConvTranspose2d)
//   2. Depth-Anything-V2-Small / Depth-Anything-V2-Base        (DINOv2 ViT + DPT Neck + Fusion + Head)
//   3. YOLOS-Small / YOLOS-Tiny                                (ViT + 100 Det Tokens + COCO-91 Classifier & Box MLP)
//
// Zero exit() calls (returns clean errors to HTTP layer), strict resource cleanup on all paths,
// and exact aspect-ratio / coordinate mapping back to original input image dimensions.

#pragma once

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
  VHF_PREC_FP32 = 0,
  VHF_PREC_FP16 = 1,
} vhf_prec_t;

typedef struct {
  void         *owned_data;
  float        *owned_scale;
  ec_p_weight_t w;
} vhf_owned_w_t;

static void vhf_owned_w_free(vhf_owned_w_t *ow) {
  if (!ow) return;
  ec_p_weight_free(&ow->w);
  free(ow->owned_data);
  free(ow->owned_scale);
  memset(ow, 0, sizeof *ow);
}

// Convert any safetensors float/f16/bf16 entry into temporary F32 array (caller frees if *must_free != 0)
static const float *vhf_get_f32(
    const ec_safetensors_t *st, const char *name,
    int64_t out_shape[5], int *out_rank, int *must_free) {
  if (must_free) *must_free = 0;
  const ec_st_entry_t *e = ec_st_find(st, name);
  if (!e || e->rank <= 0 || e->rank > 5) return NULL;
  if (out_rank) *out_rank = e->rank;
  size_t ne = 1u;
  for (int i = 0; i < 5; i++) {
    int64_t d = (i < e->rank) ? e->shape[i] : 0;
    if (out_shape) out_shape[i] = d;
    if (i < e->rank) {
      if (d <= 0) return NULL;
      ne *= (size_t)d;
    }
  }
  const void *raw = ec_st_ptr(st, e);
  if (!raw) return NULL;
  if (e->dtype == EC_DTYPE_F32) return (const float *)raw;
  if (e->dtype == EC_DTYPE_F16 || e->dtype == EC_DTYPE_BF16) {
    float *tmp = (float *)malloc(ne * sizeof(float));
    if (!tmp) return NULL;
    const uint16_t *u = (const uint16_t *)raw;
    if (e->dtype == EC_DTYPE_F16) {
      for (size_t i = 0; i < ne; i++) tmp[i] = ec_p_f16_to_f32(u[i]);
    } else {
      for (size_t i = 0; i < ne; i++) tmp[i] = ec_p_bf16_to_f32(u[i]);
    }
    if (must_free) *must_free = 1;
    return tmp;
  }
  return NULL;
}

static int vhf_make_weight_f32(
    ec_p_ctx_t *ctx, const float *src, int rank, const int64_t shape[5],
    vhf_prec_t prec, int quantize_linear, vhf_owned_w_t *out) {
  memset(out, 0, sizeof *out);
  if (!src || rank <= 0 || rank > 5) return -1;
  size_t ne = 1u;
  for (int i = 0; i < rank; i++) {
    if (shape[i] <= 0) return -1;
    ne *= (size_t)shape[i];
  }
  int use_f16 = 0;
  if (prec == VHF_PREC_FP16) {
    if (quantize_linear) use_f16 = 1;
    else if (rank == 4 && shape[0] >= 16) use_f16 = 1;
  }
  if (use_f16) {
    uint16_t *h = (uint16_t *)malloc(ne * sizeof(uint16_t));
    if (!h) return -1;
    for (size_t i = 0; i < ne; i++) h[i] = ec_p_f32_to_f16(src[i]);
    out->owned_data = h;
    if (ec_p_weight_from_host(ctx, h, EC_DTYPE_F16, rank, shape, NULL, 0, 1.0f, &out->w) != 0) {
      vhf_owned_w_free(out);
      return -1;
    }
    return 0;
  }
  float *cp = (float *)malloc(ne * sizeof(float));
  if (!cp) return -1;
  memcpy(cp, src, ne * sizeof(float));
  out->owned_data = cp;
  if (ec_p_weight_from_host(ctx, cp, EC_DTYPE_F32, rank, shape, NULL, 0, 1.0f, &out->w) != 0) {
    vhf_owned_w_free(out);
    return -1;
  }
  return 0;
}

static int vhf_bind_st(
    ec_p_ctx_t *ctx, const ec_safetensors_t *st, const char *name,
    vhf_prec_t prec, int quantize_linear, vhf_owned_w_t *out) {
  int64_t sh[5] = {0};
  int rk = 0, mf = 0;
  const float *p = vhf_get_f32(st, name, sh, &rk, &mf);
  if (!p) return -1;
  int rc = vhf_make_weight_f32(ctx, p, rk, sh, prec, quantize_linear, out);
  if (mf) free((void *)p);
  return rc;
}

static int vhf_bind_st_opt(
    ec_p_ctx_t *ctx, const ec_safetensors_t *st, const char *name,
    vhf_prec_t prec, int quantize_linear, vhf_owned_w_t *out) {
  memset(out, 0, sizeof *out);
  if (!ec_st_find(st, name)) return 0;
  return vhf_bind_st(ctx, st, name, prec, quantize_linear, out);
}

// ============================================================================
// Architecture Detection (disjoint from Eureka canonical fixture schemas)
// ============================================================================

static int vhf_is_hf_sam(const ec_safetensors_t *st) {
  return ec_st_find(st, "vision_encoder.patch_embed.projection.weight") != NULL &&
         ec_st_find(st, "mask_decoder.transformer.layers.0.self_attn.q_proj.weight") != NULL;
}

static int vhf_is_hf_depth_v2(const ec_safetensors_t *st) {
  return ec_st_find(st, "backbone.embeddings.patch_embeddings.projection.weight") != NULL &&
         ec_st_find(st, "neck.reassemble_stage.layers.0.projection.weight") != NULL &&
         ec_st_find(st, "head.conv1.weight") != NULL;
}

static int vhf_is_hf_yolos(const ec_safetensors_t *st) {
  return ec_st_find(st, "vit.embeddings.patch_embeddings.projection.weight") != NULL &&
         ec_st_find(st, "vit.embeddings.detection_tokens") != NULL &&
         ec_st_find(st, "class_labels_classifier.layers.0.weight") != NULL;
}

// Bilinear resize of single-channel F32 [src_H, src_W] -> [dst_H, dst_W] (CPU)
static void vhf_bilinear_1ch_crop(
    const float *src, int src_H, int src_W, int valid_H, int valid_W,
    float *dst, int dst_H, int dst_W) {
  if (valid_H <= 0) valid_H = 1;
  if (valid_W <= 0) valid_W = 1;
  if (valid_H > src_H) valid_H = src_H;
  if (valid_W > src_W) valid_W = src_W;
  for (int y = 0; y < dst_H; y++) {
    float fy = ((float)y + 0.5f) * (float)valid_H / (float)dst_H - 0.5f;
    if (fy < 0.0f) fy = 0.0f;
    if (fy > (float)(valid_H - 1)) fy = (float)(valid_H - 1);
    int y0 = (int)fy;
    int y1 = (y0 + 1 < valid_H) ? (y0 + 1) : y0;
    float wy = fy - (float)y0;
    for (int x = 0; x < dst_W; x++) {
      float fx = ((float)x + 0.5f) * (float)valid_W / (float)dst_W - 0.5f;
      if (fx < 0.0f) fx = 0.0f;
      if (fx > (float)(valid_W - 1)) fx = (float)(valid_W - 1);
      int x0 = (int)fx;
      int x1 = (x0 + 1 < valid_W) ? (x0 + 1) : x0;
      float wx = fx - (float)x0;
      float v00 = src[(size_t)y0 * (size_t)src_W + (size_t)x0];
      float v01 = src[(size_t)y0 * (size_t)src_W + (size_t)x1];
      float v10 = src[(size_t)y1 * (size_t)src_W + (size_t)x0];
      float v11 = src[(size_t)y1 * (size_t)src_W + (size_t)x1];
      float v0 = v00 + (v01 - v00) * wx;
      float v1 = v10 + (v11 - v10) * wx;
      dst[(size_t)y * (size_t)dst_W + (size_t)x] = v0 + (v1 - v0) * wy;
    }
  }
}

// ============================================================================
// 1. HuggingFace SAM-ViT-Base / SAM-ViT-Large / SlimSAM-50 / SlimSAM-77
// ============================================================================

typedef struct {
  ec_p_vit_block_t blk;
  vhf_owned_w_t    ow[14];
} vhf_sam_enc_layer_t;

typedef struct {
  vhf_owned_w_t q_w, q_b, k_w, k_b, v_w, v_b, o_w, o_b;
  int d_in, d_att, n_heads;
} vhf_sam_attn_t;

typedef struct {
  vhf_sam_attn_t sa, t2i, i2t;
  vhf_owned_w_t  ln1_w, ln1_b, ln2_w, ln2_b, ln3_w, ln3_b, ln4_w, ln4_b;
  vhf_owned_w_t  mlp1_w, mlp1_b, mlp2_w, mlp2_b;
  int skip_first_layer_pe;
} vhf_sam_dec_layer_t;

typedef struct {
  vhf_owned_w_t proj_in_w, proj_in_b, l0_w, l0_b, proj_out_w, proj_out_b;
  int d_out;
} vhf_sam_mlp3_t;

typedef struct {
  int D, MLP, n_heads, head_dim, n_layers, n_q;
  vhf_owned_w_t       pe_w, pe_b;
  ec_p_buf_t          pos_embed;
  vhf_sam_enc_layer_t enc[32];
  vhf_owned_w_t       neck_c1_w, neck_ln1_w, neck_ln1_b, neck_c2_w, neck_ln2_w, neck_ln2_b;
  vhf_sam_dec_layer_t dec[2];
  vhf_sam_attn_t      final_t2i;
  vhf_owned_w_t       final_ln_w, final_ln_b;
  vhf_owned_w_t       up1_w, up1_b, up_ln_w, up_ln_b, up2_w, up2_b;
  vhf_sam_mlp3_t      hyper[4];
  vhf_sam_mlp3_t      iou_head;
  ec_p_buf_t          d_img_pe, d_no_mask, d_point_pe;
} vhf_sam_model_t;

static void vhf_sam_attn_free(vhf_sam_attn_t *a) {
  vhf_owned_w_free(&a->q_w); vhf_owned_w_free(&a->q_b);
  vhf_owned_w_free(&a->k_w); vhf_owned_w_free(&a->k_b);
  vhf_owned_w_free(&a->v_w); vhf_owned_w_free(&a->v_b);
  vhf_owned_w_free(&a->o_w); vhf_owned_w_free(&a->o_b);
}

static int vhf_sam_attn_load(
    ec_p_ctx_t *ctx, const ec_safetensors_t *st, const char *pfx,
    int d_in, int d_att, int n_heads, vhf_prec_t prec, vhf_sam_attn_t *a) {
  char k[256];
  a->d_in = d_in; a->d_att = d_att; a->n_heads = n_heads;
  snprintf(k, sizeof k, "%s.q_proj.weight", pfx);   if (vhf_bind_st(ctx, st, k, prec, 1, &a->q_w)) return -1;
  snprintf(k, sizeof k, "%s.q_proj.bias", pfx);     if (vhf_bind_st(ctx, st, k, VHF_PREC_FP32, 0, &a->q_b)) return -1;
  snprintf(k, sizeof k, "%s.k_proj.weight", pfx);   if (vhf_bind_st(ctx, st, k, prec, 1, &a->k_w)) return -1;
  snprintf(k, sizeof k, "%s.k_proj.bias", pfx);     if (vhf_bind_st(ctx, st, k, VHF_PREC_FP32, 0, &a->k_b)) return -1;
  snprintf(k, sizeof k, "%s.v_proj.weight", pfx);   if (vhf_bind_st(ctx, st, k, prec, 1, &a->v_w)) return -1;
  snprintf(k, sizeof k, "%s.v_proj.bias", pfx);     if (vhf_bind_st(ctx, st, k, VHF_PREC_FP32, 0, &a->v_b)) return -1;
  snprintf(k, sizeof k, "%s.out_proj.weight", pfx); if (vhf_bind_st(ctx, st, k, prec, 1, &a->o_w)) return -1;
  snprintf(k, sizeof k, "%s.out_proj.bias", pfx);   if (vhf_bind_st(ctx, st, k, VHF_PREC_FP32, 0, &a->o_b)) return -1;
  return 0;
}

static void vhf_sam_mlp3_free(vhf_sam_mlp3_t *m) {
  vhf_owned_w_free(&m->proj_in_w); vhf_owned_w_free(&m->proj_in_b);
  vhf_owned_w_free(&m->l0_w); vhf_owned_w_free(&m->l0_b);
  vhf_owned_w_free(&m->proj_out_w); vhf_owned_w_free(&m->proj_out_b);
}

static int vhf_sam_mlp3_load(
    ec_p_ctx_t *ctx, const ec_safetensors_t *st, const char *pfx,
    int d_out, vhf_prec_t prec, vhf_sam_mlp3_t *m) {
  char k[256];
  m->d_out = d_out;
  snprintf(k, sizeof k, "%s.proj_in.weight", pfx);  if (vhf_bind_st(ctx, st, k, prec, 1, &m->proj_in_w)) return -1;
  snprintf(k, sizeof k, "%s.proj_in.bias", pfx);    if (vhf_bind_st(ctx, st, k, VHF_PREC_FP32, 0, &m->proj_in_b)) return -1;
  snprintf(k, sizeof k, "%s.layers.0.weight", pfx); if (vhf_bind_st(ctx, st, k, prec, 1, &m->l0_w)) return -1;
  snprintf(k, sizeof k, "%s.layers.0.bias", pfx);   if (vhf_bind_st(ctx, st, k, VHF_PREC_FP32, 0, &m->l0_b)) return -1;
  snprintf(k, sizeof k, "%s.proj_out.weight", pfx); if (vhf_bind_st(ctx, st, k, prec, 1, &m->proj_out_w)) return -1;
  snprintf(k, sizeof k, "%s.proj_out.bias", pfx);   if (vhf_bind_st(ctx, st, k, VHF_PREC_FP32, 0, &m->proj_out_b)) return -1;
  return 0;
}

static void vhf_sam_pe_point(float x_norm, float y_norm, const float *gauss_2x128, float out_256[256]) {
  float cx = 2.0f * x_norm - 1.0f;
  float cy = 2.0f * y_norm - 1.0f;
  for (int i = 0; i < 128; i++) {
    float v = (cx * gauss_2x128[i] + cy * gauss_2x128[128 + i]) * (float)(2.0 * M_PI);
    out_256[i]       = sinf(v);
    out_256[128 + i] = cosf(v);
  }
}

static void vhf_sam_model_free(vhf_sam_model_t *m) {
  if (!m) return;
  vhf_owned_w_free(&m->pe_w); vhf_owned_w_free(&m->pe_b);
  ec_p_buf_free(&m->pos_embed);
  for (int l = 0; l < 32; l++) {
    for (int i = 0; i < 14; i++) vhf_owned_w_free(&m->enc[l].ow[i]);
  }
  vhf_owned_w_free(&m->neck_c1_w);
  vhf_owned_w_free(&m->neck_ln1_w); vhf_owned_w_free(&m->neck_ln1_b);
  vhf_owned_w_free(&m->neck_c2_w);
  vhf_owned_w_free(&m->neck_ln2_w); vhf_owned_w_free(&m->neck_ln2_b);
  for (int l = 0; l < 2; l++) {
    vhf_sam_attn_free(&m->dec[l].sa);
    vhf_sam_attn_free(&m->dec[l].t2i);
    vhf_sam_attn_free(&m->dec[l].i2t);
    vhf_owned_w_free(&m->dec[l].ln1_w); vhf_owned_w_free(&m->dec[l].ln1_b);
    vhf_owned_w_free(&m->dec[l].ln2_w); vhf_owned_w_free(&m->dec[l].ln2_b);
    vhf_owned_w_free(&m->dec[l].ln3_w); vhf_owned_w_free(&m->dec[l].ln3_b);
    vhf_owned_w_free(&m->dec[l].ln4_w); vhf_owned_w_free(&m->dec[l].ln4_b);
    vhf_owned_w_free(&m->dec[l].mlp1_w); vhf_owned_w_free(&m->dec[l].mlp1_b);
    vhf_owned_w_free(&m->dec[l].mlp2_w); vhf_owned_w_free(&m->dec[l].mlp2_b);
  }
  vhf_sam_attn_free(&m->final_t2i);
  vhf_owned_w_free(&m->final_ln_w); vhf_owned_w_free(&m->final_ln_b);
  vhf_owned_w_free(&m->up1_w); vhf_owned_w_free(&m->up1_b);
  vhf_owned_w_free(&m->up_ln_w); vhf_owned_w_free(&m->up_ln_b);
  vhf_owned_w_free(&m->up2_w); vhf_owned_w_free(&m->up2_b);
  for (int i = 0; i < 4; i++) vhf_sam_mlp3_free(&m->hyper[i]);
  vhf_sam_mlp3_free(&m->iou_head);
  ec_p_buf_free(&m->d_img_pe);
  ec_p_buf_free(&m->d_no_mask);
  ec_p_buf_free(&m->d_point_pe);
  memset(m, 0, sizeof *m);
}

static int vhf_sam_run_attn(
    ec_p_ctx_t *ctx, const vhf_sam_attn_t *a,
    const float *q_in, int n_q, const float *k_in, const float *v_in, int n_kv,
    float *out, const float *res,
    float *b_q, float *b_k, float *b_v, float *b_o) {
  if (ec_p_linear(ctx, q_in, &a->q_w.w, &a->q_b.w, NULL, b_q, n_q,  a->d_att, a->d_in, EC_P_ACT_NONE) != 0) return -1;
  if (ec_p_linear(ctx, k_in, &a->k_w.w, &a->k_b.w, NULL, b_k, n_kv, a->d_att, a->d_in, EC_P_ACT_NONE) != 0) return -1;
  if (ec_p_linear(ctx, v_in, &a->v_w.w, &a->v_b.w, NULL, b_v, n_kv, a->d_att, a->d_in, EC_P_ACT_NONE) != 0) return -1;
  if (ec_p_mha(ctx, b_q, b_k, b_v, b_o, 1, n_q, n_kv, a->n_heads, a->d_att / a->n_heads, 0.0f, 0) != 0) return -1;
  if (ec_p_linear(ctx, b_o, &a->o_w.w, &a->o_b.w, res, out, n_q, a->d_in, a->d_att, EC_P_ACT_NONE) != 0) return -1;
  return 0;
}

static int vhf_sam_run_mlp3(
    ec_p_ctx_t *ctx, const vhf_sam_mlp3_t *m, const float *in_row, float *out_row,
    float *h0, float *h1) {
  if (ec_p_linear(ctx, in_row, &m->proj_in_w.w, &m->proj_in_b.w, NULL, h0, 1, 256, 256, EC_P_ACT_RELU) != 0) return -1;
  if (ec_p_linear(ctx, h0, &m->l0_w.w, &m->l0_b.w, NULL, h1, 1, 256, 256, EC_P_ACT_RELU) != 0) return -1;
  if (ec_p_linear(ctx, h1, &m->proj_out_w.w, &m->proj_out_b.w, NULL, out_row, 1, m->d_out, 256, EC_P_ACT_NONE) != 0) return -1;
  return 0;
}

typedef struct {
  int      ok;
  char     arch[48];
  int      out_W, out_H;
  float    pred_iou;
  float    stability;
  float    box[4]; // [x1, y1, x2, y2] in original image pixels
  uint8_t *mask;   // binary [out_H * out_W] (caller frees)
  double   elapsed_ms;
} vhf_sam_result_t;

// Runs HF SAM-ViT-Base / SAM-ViT-Large / SlimSAM-50 / SlimSAM-77 on ImageNet-normalized
// [3, new_H, new_W] input (resized with longest_edge=1024), zero-padded to [3, 1024, 1024].
// Prompts are in normalized [0, 1] image coordinates.
static int vhf_run_sam(
    ec_p_ctx_t *ctx, const ec_safetensors_t *st,
    const float *img_resized_chw, int new_W, int new_H, int orig_W, int orig_H,
    int has_pt, float pt_x_norm, float pt_y_norm, int pt_label,
    int has_box, float bx1_n, float by1_n, float bx2_n, float by2_n,
    vhf_sam_result_t *out_res, char err[256]) {
  memset(out_res, 0, sizeof *out_res);
  double t0 = ec_p_now_ms();
  vhf_prec_t prec = (ctx->dev == EC_P_DEV_CUDA) ? VHF_PREC_FP16 : VHF_PREC_FP32;
  if (ctx->dev == EC_P_DEV_CUDA) ec_p_arena_reserve(ctx, 80u * 1024u * 1024u);

  vhf_sam_model_t *m = (vhf_sam_model_t *)calloc(1, sizeof *m);
  if (!m) { snprintf(err, 256, "hf_sam: OOM"); return -1; }

  int64_t sh[5] = {0};
  int rk = 0, mf = 0;
  const float *p_tmp = vhf_get_f32(st, "vision_encoder.patch_embed.projection.weight", sh, &rk, &mf);
  if (!p_tmp || rk != 4) { if (mf) free((void *)p_tmp); vhf_sam_model_free(m); free(m); snprintf(err, 256, "hf_sam: bad patch_embed"); return -1; }
  m->D = (int)sh[0];
  if (mf) free((void *)p_tmp);

  p_tmp = vhf_get_f32(st, "vision_encoder.layers.0.mlp.lin1.weight", sh, &rk, &mf);
  if (!p_tmp || rk != 2) { if (mf) free((void *)p_tmp); vhf_sam_model_free(m); free(m); snprintf(err, 256, "hf_sam: bad mlp.lin1"); return -1; }
  m->MLP = (int)sh[0];
  if (mf) free((void *)p_tmp);

  p_tmp = vhf_get_f32(st, "vision_encoder.layers.0.attn.rel_pos_h", sh, &rk, &mf);
  if (!p_tmp || rk != 2 || sh[1] <= 0) { if (mf) free((void *)p_tmp); vhf_sam_model_free(m); free(m); snprintf(err, 256, "hf_sam: bad rel_pos_h"); return -1; }
  m->head_dim = (int)sh[1];
  if (mf) free((void *)p_tmp);
  m->n_heads = m->D / m->head_dim;
  m->n_layers = 0;
  for (int l = 0; l < 32; l++) {
    char k[128];
    snprintf(k, sizeof k, "vision_encoder.layers.%d.attn.qkv.weight", l);
    if (ec_st_find(st, k)) m->n_layers = l + 1;
    else break;
  }
  if (m->n_layers <= 0 || m->n_heads <= 0) {
    vhf_sam_model_free(m); free(m); snprintf(err, 256, "hf_sam: no ViT blocks"); return -1;
  }

  if (m->D >= 1024 && m->n_layers >= 24) snprintf(out_res->arch, sizeof out_res->arch, "SAM-ViT-Large");
  else if (m->D >= 768)                  snprintf(out_res->arch, sizeof out_res->arch, "SAM-ViT-Base");
  else                                   snprintf(out_res->arch, sizeof out_res->arch, "SlimSAM");

  int rc = 0;
  rc |= vhf_bind_st(ctx, st, "vision_encoder.patch_embed.projection.weight", prec, 0, &m->pe_w);
  rc |= vhf_bind_st(ctx, st, "vision_encoder.patch_embed.projection.bias",   VHF_PREC_FP32, 0, &m->pe_b);
  const float *pos = vhf_get_f32(st, "vision_encoder.pos_embed", sh, &rk, &mf);
  if (!pos || ec_p_buf_alloc(ctx, &m->pos_embed, (size_t)4096 * (size_t)m->D) != 0 ||
      ec_p_buf_upload(ctx, &m->pos_embed, pos, (size_t)4096 * (size_t)m->D) != 0) rc = -1;
  if (mf) free((void *)pos);

  for (int l = 0; l < m->n_layers && rc == 0; l++) {
    vhf_sam_enc_layer_t *sl = &m->enc[l];
    char k[256];
    snprintf(k, sizeof k, "vision_encoder.layers.%d.attn.rel_pos_h", l);
    int rmf = 0;
    const float *rp = vhf_get_f32(st, k, sh, &rk, &rmf);
    if (!rp) { rc = -1; break; }
    int is_global = (sh[0] == 127);
    if (rmf) free((void *)rp);

    snprintf(k, sizeof k, "vision_encoder.layers.%d.layer_norm1.weight", l); rc |= vhf_bind_st(ctx, st, k, VHF_PREC_FP32, 0, &sl->ow[0]);
    snprintf(k, sizeof k, "vision_encoder.layers.%d.layer_norm1.bias", l);   rc |= vhf_bind_st(ctx, st, k, VHF_PREC_FP32, 0, &sl->ow[1]);
    snprintf(k, sizeof k, "vision_encoder.layers.%d.attn.qkv.weight", l);    rc |= vhf_bind_st(ctx, st, k, prec, 1, &sl->ow[2]);
    snprintf(k, sizeof k, "vision_encoder.layers.%d.attn.qkv.bias", l);      rc |= vhf_bind_st(ctx, st, k, VHF_PREC_FP32, 0, &sl->ow[3]);
    snprintf(k, sizeof k, "vision_encoder.layers.%d.attn.proj.weight", l);   rc |= vhf_bind_st(ctx, st, k, prec, 1, &sl->ow[4]);
    snprintf(k, sizeof k, "vision_encoder.layers.%d.attn.proj.bias", l);     rc |= vhf_bind_st(ctx, st, k, VHF_PREC_FP32, 0, &sl->ow[5]);
    snprintf(k, sizeof k, "vision_encoder.layers.%d.layer_norm2.weight", l); rc |= vhf_bind_st(ctx, st, k, VHF_PREC_FP32, 0, &sl->ow[6]);
    snprintf(k, sizeof k, "vision_encoder.layers.%d.layer_norm2.bias", l);   rc |= vhf_bind_st(ctx, st, k, VHF_PREC_FP32, 0, &sl->ow[7]);
    snprintf(k, sizeof k, "vision_encoder.layers.%d.mlp.lin1.weight", l);    rc |= vhf_bind_st(ctx, st, k, prec, 1, &sl->ow[8]);
    snprintf(k, sizeof k, "vision_encoder.layers.%d.mlp.lin1.bias", l);      rc |= vhf_bind_st(ctx, st, k, VHF_PREC_FP32, 0, &sl->ow[9]);
    snprintf(k, sizeof k, "vision_encoder.layers.%d.mlp.lin2.weight", l);    rc |= vhf_bind_st(ctx, st, k, prec, 1, &sl->ow[10]);
    snprintf(k, sizeof k, "vision_encoder.layers.%d.mlp.lin2.bias", l);      rc |= vhf_bind_st(ctx, st, k, VHF_PREC_FP32, 0, &sl->ow[11]);
    snprintf(k, sizeof k, "vision_encoder.layers.%d.attn.rel_pos_h", l);     rc |= vhf_bind_st(ctx, st, k, VHF_PREC_FP32, 0, &sl->ow[12]);
    snprintf(k, sizeof k, "vision_encoder.layers.%d.attn.rel_pos_w", l);     rc |= vhf_bind_st(ctx, st, k, VHF_PREC_FP32, 0, &sl->ow[13]);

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

  if (rc == 0) {
    int cmf = 0;
    const float *c1 = vhf_get_f32(st, "vision_encoder.neck.conv1.weight", sh, &rk, &cmf);
    int64_t sh2[5] = { 256, m->D, 0, 0, 0 };
    if (!c1 || vhf_make_weight_f32(ctx, c1, 2, sh2, prec, 1, &m->neck_c1_w) != 0) rc = -1;
    if (cmf) free((void *)c1);
    rc |= vhf_bind_st(ctx, st, "vision_encoder.neck.layer_norm1.weight", VHF_PREC_FP32, 0, &m->neck_ln1_w);
    rc |= vhf_bind_st(ctx, st, "vision_encoder.neck.layer_norm1.bias",   VHF_PREC_FP32, 0, &m->neck_ln1_b);
    rc |= vhf_bind_st(ctx, st, "vision_encoder.neck.conv2.weight",       prec,          0, &m->neck_c2_w);
    rc |= vhf_bind_st(ctx, st, "vision_encoder.neck.layer_norm2.weight", VHF_PREC_FP32, 0, &m->neck_ln2_w);
    rc |= vhf_bind_st(ctx, st, "vision_encoder.neck.layer_norm2.bias",   VHF_PREC_FP32, 0, &m->neck_ln2_b);
  }

  for (int l = 0; l < 2 && rc == 0; l++) {
    vhf_sam_dec_layer_t *dl = &m->dec[l];
    char pfx[160], k[256];
    dl->skip_first_layer_pe = (l == 0) ? 1 : 0;
    snprintf(pfx, sizeof pfx, "mask_decoder.transformer.layers.%d.self_attn", l);
    rc |= vhf_sam_attn_load(ctx, st, pfx, 256, 256, 8, prec, &dl->sa);
    snprintf(pfx, sizeof pfx, "mask_decoder.transformer.layers.%d.cross_attn_token_to_image", l);
    rc |= vhf_sam_attn_load(ctx, st, pfx, 256, 128, 8, prec, &dl->t2i);
    snprintf(pfx, sizeof pfx, "mask_decoder.transformer.layers.%d.cross_attn_image_to_token", l);
    rc |= vhf_sam_attn_load(ctx, st, pfx, 256, 128, 8, prec, &dl->i2t);
    snprintf(k, sizeof k, "mask_decoder.transformer.layers.%d.layer_norm1.weight", l); rc |= vhf_bind_st(ctx, st, k, VHF_PREC_FP32, 0, &dl->ln1_w);
    snprintf(k, sizeof k, "mask_decoder.transformer.layers.%d.layer_norm1.bias", l);   rc |= vhf_bind_st(ctx, st, k, VHF_PREC_FP32, 0, &dl->ln1_b);
    snprintf(k, sizeof k, "mask_decoder.transformer.layers.%d.layer_norm2.weight", l); rc |= vhf_bind_st(ctx, st, k, VHF_PREC_FP32, 0, &dl->ln2_w);
    snprintf(k, sizeof k, "mask_decoder.transformer.layers.%d.layer_norm2.bias", l);   rc |= vhf_bind_st(ctx, st, k, VHF_PREC_FP32, 0, &dl->ln2_b);
    snprintf(k, sizeof k, "mask_decoder.transformer.layers.%d.layer_norm3.weight", l); rc |= vhf_bind_st(ctx, st, k, VHF_PREC_FP32, 0, &dl->ln3_w);
    snprintf(k, sizeof k, "mask_decoder.transformer.layers.%d.layer_norm3.bias", l);   rc |= vhf_bind_st(ctx, st, k, VHF_PREC_FP32, 0, &dl->ln3_b);
    snprintf(k, sizeof k, "mask_decoder.transformer.layers.%d.layer_norm4.weight", l); rc |= vhf_bind_st(ctx, st, k, VHF_PREC_FP32, 0, &dl->ln4_w);
    snprintf(k, sizeof k, "mask_decoder.transformer.layers.%d.layer_norm4.bias", l);   rc |= vhf_bind_st(ctx, st, k, VHF_PREC_FP32, 0, &dl->ln4_b);
    snprintf(k, sizeof k, "mask_decoder.transformer.layers.%d.mlp.lin1.weight", l);    rc |= vhf_bind_st(ctx, st, k, prec, 1, &dl->mlp1_w);
    snprintf(k, sizeof k, "mask_decoder.transformer.layers.%d.mlp.lin1.bias", l);      rc |= vhf_bind_st(ctx, st, k, VHF_PREC_FP32, 0, &dl->mlp1_b);
    snprintf(k, sizeof k, "mask_decoder.transformer.layers.%d.mlp.lin2.weight", l);    rc |= vhf_bind_st(ctx, st, k, prec, 1, &dl->mlp2_w);
    snprintf(k, sizeof k, "mask_decoder.transformer.layers.%d.mlp.lin2.bias", l);      rc |= vhf_bind_st(ctx, st, k, VHF_PREC_FP32, 0, &dl->mlp2_b);
  }
  if (rc == 0) {
    rc |= vhf_sam_attn_load(ctx, st, "mask_decoder.transformer.final_attn_token_to_image", 256, 128, 8, prec, &m->final_t2i);
    rc |= vhf_bind_st(ctx, st, "mask_decoder.transformer.layer_norm_final_attn.weight", VHF_PREC_FP32, 0, &m->final_ln_w);
    rc |= vhf_bind_st(ctx, st, "mask_decoder.transformer.layer_norm_final_attn.bias",   VHF_PREC_FP32, 0, &m->final_ln_b);
    rc |= vhf_bind_st(ctx, st, "mask_decoder.upscale_conv1.weight",     prec,          0, &m->up1_w);
    rc |= vhf_bind_st(ctx, st, "mask_decoder.upscale_conv1.bias",       VHF_PREC_FP32, 0, &m->up1_b);
    rc |= vhf_bind_st(ctx, st, "mask_decoder.upscale_layer_norm.weight",VHF_PREC_FP32, 0, &m->up_ln_w);
    rc |= vhf_bind_st(ctx, st, "mask_decoder.upscale_layer_norm.bias",  VHF_PREC_FP32, 0, &m->up_ln_b);
    rc |= vhf_bind_st(ctx, st, "mask_decoder.upscale_conv2.weight",     prec,          0, &m->up2_w);
    rc |= vhf_bind_st(ctx, st, "mask_decoder.upscale_conv2.bias",       VHF_PREC_FP32, 0, &m->up2_b);
    for (int i = 0; i < 4; i++) {
      char pfx[128];
      snprintf(pfx, sizeof pfx, "mask_decoder.output_hypernetworks_mlps.%d", i);
      rc |= vhf_sam_mlp3_load(ctx, st, pfx, 32, prec, &m->hyper[i]);
    }
    rc |= vhf_sam_mlp3_load(ctx, st, "mask_decoder.iou_prediction_head", 4, prec, &m->iou_head);
  }

  // Prompt & spatial positional encodings
  int mf_g = 0, mf_nm = 0, mf_iou = 0, mf_msk = 0, mf_p0 = 0, mf_p1 = 0, mf_p2 = 0, mf_p3 = 0, mf_np = 0;
  const float *gauss = vhf_get_f32(st, "shared_image_embedding.positional_embedding", sh, &rk, &mf_g);
  const float *no_m  = vhf_get_f32(st, "prompt_encoder.no_mask_embed.weight", sh, &rk, &mf_nm);
  const float *iou_t = vhf_get_f32(st, "mask_decoder.iou_token.weight", sh, &rk, &mf_iou);
  const float *msk_t = vhf_get_f32(st, "mask_decoder.mask_tokens.weight", sh, &rk, &mf_msk);
  const float *pt0_e = vhf_get_f32(st, "prompt_encoder.point_embed.0.weight", sh, &rk, &mf_p0);
  const float *pt1_e = vhf_get_f32(st, "prompt_encoder.point_embed.1.weight", sh, &rk, &mf_p1);
  const float *pt2_e = vhf_get_f32(st, "prompt_encoder.point_embed.2.weight", sh, &rk, &mf_p2);
  const float *pt3_e = vhf_get_f32(st, "prompt_encoder.point_embed.3.weight", sh, &rk, &mf_p3);
  const float *not_p = vhf_get_f32(st, "prompt_encoder.not_a_point_embed.weight", sh, &rk, &mf_np);
  if (!gauss || !no_m || !iou_t || !msk_t || !pt0_e || !pt1_e || !pt2_e || !pt3_e || !not_p) rc = -1;

  if (rc == 0) {
    float *h_img_pe  = (float *)malloc(4096u * 256u * sizeof(float));
    float *h_no_mask = (float *)malloc(4096u * 256u * sizeof(float));
    float h_pts[8 * 256];
    memset(h_pts, 0, sizeof h_pts);
    if (!h_img_pe || !h_no_mask) {
      free(h_img_pe); free(h_no_mask); rc = -1;
    } else {
      for (int y = 0; y < 64; y++) {
        for (int x = 0; x < 64; x++) {
          float xn = ((float)x + 0.5f) / 64.0f;
          float yn = ((float)y + 0.5f) / 64.0f;
          vhf_sam_pe_point(xn, yn, gauss, h_img_pe + ((size_t)y * 64u + (size_t)x) * 256u);
          memcpy(h_no_mask + ((size_t)y * 64u + (size_t)x) * 256u, no_m, 256u * sizeof(float));
        }
      }
      memcpy(h_pts + 0 * 256, iou_t, 256u * sizeof(float));
      memcpy(h_pts + 1 * 256, msk_t, 4u * 256u * sizeof(float));
      int n_q = 5;
      if (has_pt || !has_box) {
        float px = (has_pt ? pt_x_norm : 0.5f) * (float)new_W;
        float py = (has_pt ? pt_y_norm : 0.5f) * (float)new_H;
        const float *pe = (pt_label == 0) ? pt0_e : pt1_e;
        vhf_sam_pe_point((px + 0.5f) / 1024.0f, (py + 0.5f) / 1024.0f, gauss, h_pts + (size_t)n_q * 256u);
        for (int c = 0; c < 256; c++) h_pts[(size_t)n_q * 256u + (size_t)c] += pe[c];
        n_q++;
      }
      if (has_box) {
        float x1 = bx1_n * (float)new_W, y1 = by1_n * (float)new_H;
        float x2 = bx2_n * (float)new_W, y2 = by2_n * (float)new_H;
        vhf_sam_pe_point((x1 + 0.5f) / 1024.0f, (y1 + 0.5f) / 1024.0f, gauss, h_pts + (size_t)n_q * 256u);
        for (int c = 0; c < 256; c++) h_pts[(size_t)n_q * 256u + (size_t)c] += pt2_e[c];
        n_q++;
        vhf_sam_pe_point((x2 + 0.5f) / 1024.0f, (y2 + 0.5f) / 1024.0f, gauss, h_pts + (size_t)n_q * 256u);
        for (int c = 0; c < 256; c++) h_pts[(size_t)n_q * 256u + (size_t)c] += pt3_e[c];
        n_q++;
      } else {
        // Point-only prompt adds SAM's canonical padding not_a_point token (matches HF SamModel!)
        memcpy(h_pts + (size_t)n_q * 256u, not_p, 256u * sizeof(float));
        n_q++;
      }
      m->n_q = n_q;
      rc |= ec_p_buf_alloc(ctx, &m->d_img_pe,   4096u * 256u);
      rc |= ec_p_buf_upload(ctx, &m->d_img_pe,  h_img_pe,  4096u * 256u);
      rc |= ec_p_buf_alloc(ctx, &m->d_no_mask,  4096u * 256u);
      rc |= ec_p_buf_upload(ctx, &m->d_no_mask, h_no_mask, 4096u * 256u);
      rc |= ec_p_buf_alloc(ctx, &m->d_point_pe, (size_t)n_q * 256u);
      rc |= ec_p_buf_upload(ctx, &m->d_point_pe, h_pts, (size_t)n_q * 256u);
      free(h_img_pe);
      free(h_no_mask);
    }
  }
  if (mf_g) free((void *)gauss);
  if (mf_nm) free((void *)no_m);
  if (mf_iou) free((void *)iou_t);
  if (mf_msk) free((void *)msk_t);
  if (mf_p0) free((void *)pt0_e);
  if (mf_p1) free((void *)pt1_e);
  if (mf_p2) free((void *)pt2_e);
  if (mf_p3) free((void *)pt3_e);
  if (mf_np) free((void *)not_p);

  if (rc != 0) {
    vhf_sam_model_free(m); free(m);
    snprintf(err, 256, "hf_sam: failed binding checkpoint tensors");
    return -1;
  }

  // Zero-pad [3, new_H, new_W] -> [3, 1024, 1024] in normalized space (matches HF SamImageProcessor!)
  float *img_pad = (float *)calloc(3u * 1024u * 1024u, sizeof(float));
  if (!img_pad) { vhf_sam_model_free(m); free(m); snprintf(err, 256, "hf_sam: OOM img_pad"); return -1; }
  for (int c = 0; c < 3; c++) {
    const float *sc = img_resized_chw + (size_t)c * (size_t)new_H * (size_t)new_W;
    float *dc       = img_pad + (size_t)c * 1024u * 1024u;
    for (int y = 0; y < new_H && y < 1024; y++) {
      int cw = (new_W < 1024) ? new_W : 1024;
      memcpy(dc + (size_t)y * 1024u, sc + (size_t)y * (size_t)new_W, (size_t)cw * sizeof(float));
    }
  }

  // Allocate encoder + decoder workspaces
  ec_p_buf_t d_img = {0}, d_pe_chw = {0}, d_a = {0}, d_b = {0}, d_n1 = {0}, d_n2 = {0}, d_emb_chw = {0};
  ec_p_buf_t w_queries = {0}, w_keys = {0}, w_q_pe = {0}, w_k_pe = {0};
  ec_p_buf_t w_tq = {0}, w_tk = {0}, w_tv = {0}, w_to = {0}, w_mlp = {0};
  ec_p_buf_t w_up1c = {0}, w_up1h = {0}, w_up2c = {0}, w_hyp = {0}, w_m4 = {0}, w_i4 = {0}, w_h0 = {0}, w_h1 = {0};
  const int n_q = m->n_q;

  rc |= ec_p_buf_alloc(ctx, &d_img,     3u * 1024u * 1024u);
  rc |= ec_p_buf_upload(ctx, &d_img, img_pad, 3u * 1024u * 1024u);
  free(img_pad);
  rc |= ec_p_buf_alloc(ctx, &d_pe_chw,  (size_t)m->D * 4096u);
  rc |= ec_p_buf_alloc(ctx, &d_a,       (size_t)m->D * 4096u);
  rc |= ec_p_buf_alloc(ctx, &d_b,       (size_t)m->D * 4096u);
  rc |= ec_p_buf_alloc(ctx, &d_n1,      256u * 4096u);
  rc |= ec_p_buf_alloc(ctx, &d_n2,      256u * 4096u);
  rc |= ec_p_buf_alloc(ctx, &d_emb_chw, 256u * 4096u);

  rc |= ec_p_buf_alloc(ctx, &w_queries, (size_t)n_q * 256u);
  rc |= ec_p_buf_alloc(ctx, &w_keys,    4096u * 256u);
  rc |= ec_p_buf_alloc(ctx, &w_q_pe,    (size_t)n_q * 256u);
  rc |= ec_p_buf_alloc(ctx, &w_k_pe,    4096u * 256u);
  rc |= ec_p_buf_alloc(ctx, &w_tq,      4096u * 256u);
  rc |= ec_p_buf_alloc(ctx, &w_tk,      4096u * 256u);
  rc |= ec_p_buf_alloc(ctx, &w_tv,      4096u * 256u);
  rc |= ec_p_buf_alloc(ctx, &w_to,      4096u * 256u);
  rc |= ec_p_buf_alloc(ctx, &w_mlp,     (size_t)n_q * 2048u);
  rc |= ec_p_buf_alloc(ctx, &w_up1c,    64u * 128u * 128u);
  rc |= ec_p_buf_alloc(ctx, &w_up1h,    64u * 128u * 128u);
  rc |= ec_p_buf_alloc(ctx, &w_up2c,    32u * 256u * 256u);
  rc |= ec_p_buf_alloc(ctx, &w_hyp,     4u * 32u);
  rc |= ec_p_buf_alloc(ctx, &w_m4,      4u * 256u * 256u);
  rc |= ec_p_buf_alloc(ctx, &w_i4,      4u);
  rc |= ec_p_buf_alloc(ctx, &w_h0,      256u);
  rc |= ec_p_buf_alloc(ctx, &w_h1,      256u);

  // Encoder forward
  if (rc == 0) {
    rc |= ec_p_conv2d(ctx, d_img.data, &m->pe_w.w, &m->pe_b.w, d_pe_chw.data,
                      3, 1024, 1024, m->D, 16, 16, 16, 16, 0, 0, 1, 1, 1, EC_P_ACT_NONE);
    rc |= ec_p_chw_to_hwc(ctx, d_pe_chw.data, d_a.data, m->D, 64, 64);
    rc |= ec_p_add(ctx, d_a.data, m->pos_embed.data, d_a.data, (size_t)4096 * (size_t)m->D);
    for (int l = 0; l < m->n_layers && rc == 0; l++) {
      const float *in_p = (l & 1) ? d_b.data : d_a.data;
      float *out_p      = (l & 1) ? d_a.data : d_b.data;
      rc |= ec_p_vit_block_forward(ctx, &m->enc[l].blk, in_p, out_p, 64, 64);
    }
    const float *enc_out = (m->n_layers & 1) ? d_b.data : d_a.data;
    rc |= ec_p_linear(ctx, enc_out, &m->neck_c1_w.w, NULL, NULL, d_n1.data, 4096, 256, m->D, EC_P_ACT_NONE);
    rc |= ec_p_layernorm(ctx, d_n1.data, &m->neck_ln1_w.w, &m->neck_ln1_b.w, d_n2.data, 4096, 256, 1e-6f);
    rc |= ec_p_hwc_to_chw(ctx, d_n2.data, d_n1.data, 256, 64, 64);
    rc |= ec_p_conv2d(ctx, d_n1.data, &m->neck_c2_w.w, NULL, d_n2.data,
                      256, 64, 64, 256, 3, 3, 1, 1, 1, 1, 1, 1, 1, EC_P_ACT_NONE);
    rc |= ec_p_chw_to_hwc(ctx, d_n2.data, d_n1.data, 256, 64, 64);
    rc |= ec_p_layernorm(ctx, d_n1.data, &m->neck_ln2_w.w, &m->neck_ln2_b.w, d_n2.data, 4096, 256, 1e-6f);
    rc |= ec_p_hwc_to_chw(ctx, d_n2.data, d_emb_chw.data, 256, 64, 64);
  }

  // Decoder forward
  if (rc == 0) {
    rc |= ec_p_chw_to_hwc(ctx, d_emb_chw.data, w_keys.data, 256, 64, 64);
    rc |= ec_p_add(ctx, w_keys.data, m->d_no_mask.data, w_keys.data, 4096u * 256u);
    rc |= ec_p_buf_copy(ctx, &w_queries, &m->d_point_pe, (size_t)n_q * 256u);
    for (int l = 0; l < 2 && rc == 0; l++) {
      const vhf_sam_dec_layer_t *dl = &m->dec[l];
      if (dl->skip_first_layer_pe) {
        rc |= vhf_sam_run_attn(ctx, &dl->sa, w_queries.data, n_q, w_queries.data, w_queries.data, n_q,
                               w_q_pe.data, NULL, w_tq.data, w_tk.data, w_tv.data, w_to.data);
      } else {
        rc |= ec_p_add(ctx, w_queries.data, m->d_point_pe.data, w_q_pe.data, (size_t)n_q * 256u);
        rc |= vhf_sam_run_attn(ctx, &dl->sa, w_q_pe.data, n_q, w_q_pe.data, w_queries.data, n_q,
                               w_q_pe.data, w_queries.data, w_tq.data, w_tk.data, w_tv.data, w_to.data);
      }
      rc |= ec_p_layernorm(ctx, w_q_pe.data, &dl->ln1_w.w, &dl->ln1_b.w, w_queries.data, n_q, 256, 1e-6f);
      rc |= ec_p_add(ctx, w_queries.data, m->d_point_pe.data, w_q_pe.data, (size_t)n_q * 256u);
      rc |= ec_p_add(ctx, w_keys.data, m->d_img_pe.data, w_k_pe.data, 4096u * 256u);
      rc |= vhf_sam_run_attn(ctx, &dl->t2i, w_q_pe.data, n_q, w_k_pe.data, w_keys.data, 4096,
                             w_q_pe.data, w_queries.data, w_tq.data, w_tk.data, w_tv.data, w_to.data);
      rc |= ec_p_layernorm(ctx, w_q_pe.data, &dl->ln2_w.w, &dl->ln2_b.w, w_queries.data, n_q, 256, 1e-6f);
      rc |= ec_p_linear(ctx, w_queries.data, &dl->mlp1_w.w, &dl->mlp1_b.w, NULL, w_mlp.data, n_q, 2048, 256, EC_P_ACT_RELU);
      rc |= ec_p_linear(ctx, w_mlp.data, &dl->mlp2_w.w, &dl->mlp2_b.w, w_queries.data, w_q_pe.data, n_q, 256, 2048, EC_P_ACT_NONE);
      rc |= ec_p_layernorm(ctx, w_q_pe.data, &dl->ln3_w.w, &dl->ln3_b.w, w_queries.data, n_q, 256, 1e-6f);
      rc |= ec_p_add(ctx, w_queries.data, m->d_point_pe.data, w_q_pe.data, (size_t)n_q * 256u);
      rc |= ec_p_add(ctx, w_keys.data, m->d_img_pe.data, w_k_pe.data, 4096u * 256u);
      rc |= vhf_sam_run_attn(ctx, &dl->i2t, w_k_pe.data, 4096, w_q_pe.data, w_queries.data, n_q,
                             w_k_pe.data, w_keys.data, w_tq.data, w_tk.data, w_tv.data, w_to.data);
      rc |= ec_p_layernorm(ctx, w_k_pe.data, &dl->ln4_w.w, &dl->ln4_b.w, w_keys.data, 4096, 256, 1e-6f);
    }
    rc |= ec_p_add(ctx, w_queries.data, m->d_point_pe.data, w_q_pe.data, (size_t)n_q * 256u);
    rc |= ec_p_add(ctx, w_keys.data, m->d_img_pe.data, w_k_pe.data, 4096u * 256u);
    rc |= vhf_sam_run_attn(ctx, &m->final_t2i, w_q_pe.data, n_q, w_k_pe.data, w_keys.data, 4096,
                           w_q_pe.data, w_queries.data, w_tq.data, w_tk.data, w_tv.data, w_to.data);
    rc |= ec_p_layernorm(ctx, w_q_pe.data, &m->final_ln_w.w, &m->final_ln_b.w, w_queries.data, n_q, 256, 1e-6f);
    rc |= ec_p_hwc_to_chw(ctx, w_keys.data, w_k_pe.data, 256, 64, 64);
    rc |= ec_p_conv_transpose2d(ctx, w_k_pe.data, &m->up1_w.w, &m->up1_b.w, w_up1c.data,
                                256, 64, 64, 64, 2, 2, 2, 2, 0, 0, EC_P_ACT_NONE);
    rc |= ec_p_chw_to_hwc(ctx, w_up1c.data, w_up1h.data, 64, 128, 128);
    rc |= ec_p_layernorm(ctx, w_up1h.data, &m->up_ln_w.w, &m->up_ln_b.w, w_up1c.data, 128 * 128, 64, 1e-6f);
    rc |= ec_p_act_inplace(ctx, w_up1c.data, 64u * 128u * 128u, EC_P_ACT_GELU);
    rc |= ec_p_hwc_to_chw(ctx, w_up1c.data, w_up1h.data, 64, 128, 128);
    rc |= ec_p_conv_transpose2d(ctx, w_up1h.data, &m->up2_w.w, &m->up2_b.w, w_up2c.data,
                                64, 128, 128, 32, 2, 2, 2, 2, 0, 0, EC_P_ACT_GELU);
    for (int i = 0; i < 4 && rc == 0; i++) {
      rc |= vhf_sam_run_mlp3(ctx, &m->hyper[i], w_queries.data + (size_t)(1 + i) * 256u,
                             w_hyp.data + (size_t)i * 32u, w_h0.data, w_h1.data);
    }
    rc |= vhf_sam_run_mlp3(ctx, &m->iou_head, w_queries.data, w_i4.data, w_h0.data, w_h1.data);
    ec_p_weight_t w_hyper;
    memset(&w_hyper, 0, sizeof w_hyper);
    w_hyper.dev_ptr = w_hyp.data;
    w_hyper.dtype = EC_DTYPE_F32;
    w_hyper.rank = 4;
    w_hyper.shape[0] = 4; w_hyper.shape[1] = 32; w_hyper.shape[2] = 1; w_hyper.shape[3] = 1;
    w_hyper.scalar_scale = 1.0f;
    w_hyper.dev = ctx->dev;
    rc |= ec_p_conv2d(ctx, w_up2c.data, &w_hyper, NULL, w_m4.data,
                      32, 256, 256, 4, 1, 1, 1, 1, 0, 0, 1, 1, 1, EC_P_ACT_NONE);
  }

  float *got_masks = NULL;
  float got_ious[4] = {0};
  if (rc == 0) {
    ec_p_ctx_sync(ctx);
    got_masks = (float *)malloc(4u * 256u * 256u * sizeof(float));
    if (!got_masks) rc = -1;
    else {
      rc |= ec_p_buf_download(ctx, got_masks, &w_m4, 4u * 256u * 256u);
      rc |= ec_p_buf_download(ctx, got_ious,  &w_i4, 4u);
    }
  }

  ec_p_buf_free(&d_img); ec_p_buf_free(&d_pe_chw); ec_p_buf_free(&d_a); ec_p_buf_free(&d_b);
  ec_p_buf_free(&d_n1); ec_p_buf_free(&d_n2); ec_p_buf_free(&d_emb_chw);
  ec_p_buf_free(&w_queries); ec_p_buf_free(&w_keys); ec_p_buf_free(&w_q_pe); ec_p_buf_free(&w_k_pe);
  ec_p_buf_free(&w_tq); ec_p_buf_free(&w_tk); ec_p_buf_free(&w_tv); ec_p_buf_free(&w_to); ec_p_buf_free(&w_mlp);
  ec_p_buf_free(&w_up1c); ec_p_buf_free(&w_up1h); ec_p_buf_free(&w_up2c); ec_p_buf_free(&w_hyp);
  ec_p_buf_free(&w_m4); ec_p_buf_free(&w_i4); ec_p_buf_free(&w_h0); ec_p_buf_free(&w_h1);
  vhf_sam_model_free(m);
  free(m);

  if (rc != 0 || !got_masks) {
    free(got_masks);
    snprintf(err, 256, "hf_sam: forward inference failed");
    return -1;
  }

  // Pick best multimask (slices 1..3 for point prompts; slice 0 for box-only prompt)
  int best_i = 1;
  if (has_box && !has_pt) {
    best_i = 0;
  } else {
    for (int i = 2; i < 4; i++) if (got_ious[i] > got_ious[best_i]) best_i = i;
  }
  const float *gm = got_masks + (size_t)best_i * 256u * 256u;

  int valid_h = (int)lrintf(256.0f * (float)new_H / 1024.0f);
  int valid_w = (int)lrintf(256.0f * (float)new_W / 1024.0f);
  if (valid_h < 1) valid_h = 1;
  if (valid_w < 1) valid_w = 1;
  if (valid_h > 256) valid_h = 256;
  if (valid_w > 256) valid_w = 256;

  float *up_logits = (float *)malloc((size_t)orig_H * (size_t)orig_W * sizeof(float));
  uint8_t *bin_mask = (uint8_t *)malloc((size_t)orig_H * (size_t)orig_W);
  if (!up_logits || !bin_mask) {
    free(got_masks); free(up_logits); free(bin_mask);
    snprintf(err, 256, "hf_sam: OOM upsampling mask");
    return -1;
  }
  vhf_bilinear_1ch_crop(gm, 256, 256, valid_h, valid_w, up_logits, orig_H, orig_W);
  free(got_masks);

  int x1 = orig_W, y1 = orig_H, x2 = 0, y2 = 0;
  size_t cnt_hi = 0, cnt_lo = 0, cnt_pos = 0;
  for (int y = 0; y < orig_H; y++) {
    for (int x = 0; x < orig_W; x++) {
      float v = up_logits[(size_t)y * (size_t)orig_W + (size_t)x];
      if (v > 1.0f) cnt_hi++;
      if (v > -1.0f) cnt_lo++;
      if (v > 0.0f) {
        bin_mask[(size_t)y * (size_t)orig_W + (size_t)x] = 1u;
        cnt_pos++;
        if (x < x1) x1 = x;
        if (x > x2) x2 = x;
        if (y < y1) y1 = y;
        if (y > y2) y2 = y;
      } else {
        bin_mask[(size_t)y * (size_t)orig_W + (size_t)x] = 0u;
      }
    }
  }
  free(up_logits);

  out_res->ok = 1;
  out_res->out_W = orig_W;
  out_res->out_H = orig_H;
  float raw_iou = isfinite(got_ious[best_i]) ? got_ious[best_i] : 0.0f;
  out_res->pred_iou = (raw_iou < 0.0f) ? 0.0f : ((raw_iou > 1.0f) ? 1.0f : raw_iou);
  out_res->stability = (cnt_lo > 0u) ? ((float)cnt_hi / (float)cnt_lo) : 0.0f;
  if (cnt_pos > 0u) {
    out_res->box[0] = (float)x1; out_res->box[1] = (float)y1;
    out_res->box[2] = (float)(x2 + 1); out_res->box[3] = (float)(y2 + 1);
  }
  out_res->mask = bin_mask;
  out_res->elapsed_ms = ec_p_now_ms() - t0;
  return 0;
}

// ============================================================================
// 2. HuggingFace Depth-Anything-V2-Small / Depth-Anything-V2-Base
// ============================================================================

typedef struct {
  ec_p_vit_block_t blk;
  vhf_owned_w_t ln1_w, ln1_b, qkv_w, qkv_b, proj_w, proj_b;
  vhf_owned_w_t ln2_w, ln2_b, fc1_w, fc1_b, fc2_w, fc2_b;
} vhf_dv2_vit_t;

typedef struct {
  vhf_owned_w_t conv1_w, conv1_b, conv2_w, conv2_b;
} vhf_dv2_res_t;

typedef struct {
  int has_res1;
  vhf_dv2_res_t res1, res2;
  vhf_owned_w_t proj_w, proj_b;
} vhf_dv2_fus_t;

typedef struct {
  int D, n_heads, n_layers, mlp_dim, patch_size, grid_h, grid_w, n_tok;
  int neck_c[4], fusion_c, head_c1;
  vhf_owned_w_t patch_w, patch_b;
  ec_p_buf_t    cls_buf, pos_buf;
  vhf_dv2_vit_t layers[24];
  vhf_owned_w_t final_ln_w, final_ln_b;
  vhf_owned_w_t re_proj_w[4], re_proj_b[4];
  vhf_owned_w_t re_resize_w[4], re_resize_b[4];
  vhf_owned_w_t neck_conv_w[4];
  vhf_dv2_fus_t fusion[4];
  vhf_owned_w_t head_c1_w, head_c1_b, head_c2_w, head_c2_b, head_c3_w, head_c3_b;
} vhf_dv2_model_t;

static void vhf_dv2_free(vhf_dv2_model_t *m) {
  if (!m) return;
  vhf_owned_w_free(&m->patch_w); vhf_owned_w_free(&m->patch_b);
  ec_p_buf_free(&m->cls_buf); ec_p_buf_free(&m->pos_buf);
  for (int i = 0; i < 24; i++) {
    vhf_owned_w_free(&m->layers[i].ln1_w); vhf_owned_w_free(&m->layers[i].ln1_b);
    vhf_owned_w_free(&m->layers[i].qkv_w); vhf_owned_w_free(&m->layers[i].qkv_b);
    vhf_owned_w_free(&m->layers[i].proj_w); vhf_owned_w_free(&m->layers[i].proj_b);
    vhf_owned_w_free(&m->layers[i].ln2_w); vhf_owned_w_free(&m->layers[i].ln2_b);
    vhf_owned_w_free(&m->layers[i].fc1_w); vhf_owned_w_free(&m->layers[i].fc1_b);
    vhf_owned_w_free(&m->layers[i].fc2_w); vhf_owned_w_free(&m->layers[i].fc2_b);
  }
  vhf_owned_w_free(&m->final_ln_w); vhf_owned_w_free(&m->final_ln_b);
  for (int t = 0; t < 4; t++) {
    vhf_owned_w_free(&m->re_proj_w[t]); vhf_owned_w_free(&m->re_proj_b[t]);
    vhf_owned_w_free(&m->re_resize_w[t]); vhf_owned_w_free(&m->re_resize_b[t]);
    vhf_owned_w_free(&m->neck_conv_w[t]);
    vhf_owned_w_free(&m->fusion[t].res1.conv1_w); vhf_owned_w_free(&m->fusion[t].res1.conv1_b);
    vhf_owned_w_free(&m->fusion[t].res1.conv2_w); vhf_owned_w_free(&m->fusion[t].res1.conv2_b);
    vhf_owned_w_free(&m->fusion[t].res2.conv1_w); vhf_owned_w_free(&m->fusion[t].res2.conv1_b);
    vhf_owned_w_free(&m->fusion[t].res2.conv2_w); vhf_owned_w_free(&m->fusion[t].res2.conv2_b);
    vhf_owned_w_free(&m->fusion[t].proj_w); vhf_owned_w_free(&m->fusion[t].proj_b);
  }
  vhf_owned_w_free(&m->head_c1_w); vhf_owned_w_free(&m->head_c1_b);
  vhf_owned_w_free(&m->head_c2_w); vhf_owned_w_free(&m->head_c2_b);
  vhf_owned_w_free(&m->head_c3_w); vhf_owned_w_free(&m->head_c3_b);
  memset(m, 0, sizeof *m);
}

static int vhf_dv2_run_res(
    ec_p_ctx_t *ctx, const vhf_dv2_res_t *r,
    const float *in, float *out, float *t1, float *t2, int C, int H, int W) {
  size_t n = (size_t)C * (size_t)H * (size_t)W;
  ec_p_buf_t s = { .data = (float *)in, .count = n, .dev = ctx->dev, .owner = ctx };
  ec_p_buf_t d = { .data = t1,          .count = n, .dev = ctx->dev, .owner = ctx };
  if (ec_p_buf_copy(ctx, &d, &s, n) != 0) return -1;
  if (ec_p_act_inplace(ctx, t1, n, EC_P_ACT_RELU) != 0) return -1;
  if (ec_p_conv2d(ctx, t1, &r->conv1_w.w, &r->conv1_b.w, t2, C, H, W, C, 3, 3, 1, 1, 1, 1, 1, 1, 1, EC_P_ACT_RELU) != 0) return -1;
  if (ec_p_conv2d_res(ctx, t2, &r->conv2_w.w, &r->conv2_b.w, in, out, C, H, W, C, 3, 3, 1, 1, 1, 1, 1, 1, 1, EC_P_ACT_NONE) != 0) return -1;
  return 0;
}

typedef struct {
  int    ok;
  char   arch[48];
  int    out_W, out_H;
  float  min_depth, max_depth;
  float *depth; // [out_H * out_W] (caller frees)
  double elapsed_ms;
} vhf_depth_result_t;

static int vhf_run_depth_v2(
    ec_p_ctx_t *ctx, const ec_safetensors_t *st,
    const float *img_518_chw, int orig_W, int orig_H,
    vhf_depth_result_t *out_res, char err[256]) {
  memset(out_res, 0, sizeof *out_res);
  double t0 = ec_p_now_ms();
  vhf_prec_t prec = (ctx->dev == EC_P_DEV_CUDA) ? VHF_PREC_FP16 : VHF_PREC_FP32;
  if (ctx->dev == EC_P_DEV_CUDA) ec_p_arena_reserve(ctx, 80u * 1024u * 1024u);

  vhf_dv2_model_t *m = (vhf_dv2_model_t *)calloc(1, sizeof *m);
  if (!m) { snprintf(err, 256, "hf_depth_v2: OOM"); return -1; }

  int64_t sh[5] = {0};
  int rk = 0, mf = 0, rc = 0;
  char k[256];

  const float *pw = vhf_get_f32(st, "backbone.embeddings.patch_embeddings.projection.weight", sh, &rk, &mf);
  if (!pw || rk != 4 || sh[2] != 14) { if (mf) free((void *)pw); vhf_dv2_free(m); free(m); snprintf(err, 256, "hf_depth_v2: bad patch_embed"); return -1; }
  m->D = (int)sh[0];
  m->patch_size = (int)sh[2];
  m->n_heads = m->D / 64;
  m->grid_h = 518 / m->patch_size;
  m->grid_w = 518 / m->patch_size;
  m->n_tok  = 1 + m->grid_h * m->grid_w;
  rc |= vhf_make_weight_f32(ctx, pw, rk, sh, prec, 0, &m->patch_w);
  if (mf) free((void *)pw);
  rc |= vhf_bind_st(ctx, st, "backbone.embeddings.patch_embeddings.projection.bias", VHF_PREC_FP32, 0, &m->patch_b);

  if (m->D >= 768) snprintf(out_res->arch, sizeof out_res->arch, "Depth-Anything-V2-Base");
  else             snprintf(out_res->arch, sizeof out_res->arch, "Depth-Anything-V2-Small");

  const float *cls_p = vhf_get_f32(st, "backbone.embeddings.cls_token", sh, &rk, &mf);
  if (!cls_p || ec_p_buf_alloc(ctx, &m->cls_buf, (size_t)m->D) != 0 ||
      ec_p_buf_upload(ctx, &m->cls_buf, cls_p, (size_t)m->D) != 0) rc = -1;
  if (mf) free((void *)cls_p);

  const float *pos_p = vhf_get_f32(st, "backbone.embeddings.position_embeddings", sh, &rk, &mf);
  if (!pos_p || (int)sh[1] != m->n_tok || (int)sh[2] != m->D ||
      ec_p_buf_alloc(ctx, &m->pos_buf, (size_t)m->n_tok * (size_t)m->D) != 0 ||
      ec_p_buf_upload(ctx, &m->pos_buf, pos_p, (size_t)m->n_tok * (size_t)m->D) != 0) rc = -1;
  if (mf) free((void *)pos_p);

  m->n_layers = 0;
  for (int i = 0; i < 24; i++) {
    snprintf(k, sizeof k, "backbone.encoder.layer.%d.norm1.weight", i);
    if (!ec_st_find(st, k)) break;
    m->n_layers = i + 1;
  }
  if (m->n_layers < 12) rc = -1;

  size_t dd = (size_t)m->D * (size_t)m->D;
  float *qkv_w_buf = (float *)malloc(3u * dd * sizeof(float));
  float *qkv_b_buf = (float *)malloc(3u * (size_t)m->D * sizeof(float));
  if (!qkv_w_buf || !qkv_b_buf) rc = -1;

  for (int i = 0; i < m->n_layers && rc == 0; i++) {
    vhf_dv2_vit_t *hb = &m->layers[i];
    snprintf(k, sizeof k, "backbone.encoder.layer.%d.norm1.weight", i); rc |= vhf_bind_st(ctx, st, k, VHF_PREC_FP32, 0, &hb->ln1_w);
    snprintf(k, sizeof k, "backbone.encoder.layer.%d.norm1.bias", i);   rc |= vhf_bind_st(ctx, st, k, VHF_PREC_FP32, 0, &hb->ln1_b);

    int mq = 0, mk = 0, mv = 0, mqb = 0, mkb = 0, mvb = 0;
    snprintf(k, sizeof k, "backbone.encoder.layer.%d.attention.attention.query.weight", i); const float *qw = vhf_get_f32(st, k, sh, &rk, &mq);
    snprintf(k, sizeof k, "backbone.encoder.layer.%d.attention.attention.key.weight", i);   const float *kw = vhf_get_f32(st, k, sh, &rk, &mk);
    snprintf(k, sizeof k, "backbone.encoder.layer.%d.attention.attention.value.weight", i); const float *vw = vhf_get_f32(st, k, sh, &rk, &mv);
    snprintf(k, sizeof k, "backbone.encoder.layer.%d.attention.attention.query.bias", i);   const float *qb = vhf_get_f32(st, k, sh, &rk, &mqb);
    snprintf(k, sizeof k, "backbone.encoder.layer.%d.attention.attention.key.bias", i);     const float *kb = vhf_get_f32(st, k, sh, &rk, &mkb);
    snprintf(k, sizeof k, "backbone.encoder.layer.%d.attention.attention.value.bias", i);   const float *vb = vhf_get_f32(st, k, sh, &rk, &mvb);
    if (!qw || !kw || !vw || !qb || !kb || !vb) { rc = -1; }
    else {
      memcpy(qkv_w_buf + 0 * dd, qw, dd * sizeof(float));
      memcpy(qkv_w_buf + 1 * dd, kw, dd * sizeof(float));
      memcpy(qkv_w_buf + 2 * dd, vw, dd * sizeof(float));
      memcpy(qkv_b_buf + 0 * m->D, qb, (size_t)m->D * sizeof(float));
      memcpy(qkv_b_buf + 1 * m->D, kb, (size_t)m->D * sizeof(float));
      memcpy(qkv_b_buf + 2 * m->D, vb, (size_t)m->D * sizeof(float));
      int64_t qkv_w_sh[5] = { 3 * m->D, m->D, 0, 0, 0 };
      int64_t qkv_b_sh[5] = { 3 * m->D, 0, 0, 0, 0 };
      rc |= vhf_make_weight_f32(ctx, qkv_w_buf, 2, qkv_w_sh, prec, 1, &hb->qkv_w);
      rc |= vhf_make_weight_f32(ctx, qkv_b_buf, 1, qkv_b_sh, VHF_PREC_FP32, 0, &hb->qkv_b);
    }
    if (mq) free((void *)qw);
    if (mk) free((void *)kw);
    if (mv) free((void *)vw);
    if (mqb) free((void *)qb);
    if (mkb) free((void *)kb);
    if (mvb) free((void *)vb);

    int mow = 0, mob = 0, mls1 = 0;
    snprintf(k, sizeof k, "backbone.encoder.layer.%d.attention.output.dense.weight", i); const float *ow  = vhf_get_f32(st, k, sh, &rk, &mow);
    snprintf(k, sizeof k, "backbone.encoder.layer.%d.attention.output.dense.bias", i);   const float *ob  = vhf_get_f32(st, k, sh, &rk, &mob);
    snprintf(k, sizeof k, "backbone.encoder.layer.%d.layer_scale1.lambda1", i);          const float *ls1 = vhf_get_f32(st, k, sh, &rk, &mls1);
    if (!ow || !ob || !ls1) { rc = -1; }
    else {
      float *ow_s = (float *)malloc(dd * sizeof(float));
      float *ob_s = (float *)malloc((size_t)m->D * sizeof(float));
      if (!ow_s || !ob_s) { rc = -1; }
      else {
        for (int r = 0; r < m->D; r++) {
          float lam = ls1[r];
          ob_s[r] = ob[r] * lam;
          for (int c = 0; c < m->D; c++) ow_s[(size_t)r * (size_t)m->D + (size_t)c] = ow[(size_t)r * (size_t)m->D + (size_t)c] * lam;
        }
        int64_t ow_sh[5] = { m->D, m->D, 0, 0, 0 };
        int64_t ob_sh[5] = { m->D, 0, 0, 0, 0 };
        rc |= vhf_make_weight_f32(ctx, ow_s, 2, ow_sh, prec, 1, &hb->proj_w);
        rc |= vhf_make_weight_f32(ctx, ob_s, 1, ob_sh, VHF_PREC_FP32, 0, &hb->proj_b);
      }
      free(ow_s); free(ob_s);
    }
    if (mow) free((void *)ow);
    if (mob) free((void *)ob);
    if (mls1) free((void *)ls1);

    snprintf(k, sizeof k, "backbone.encoder.layer.%d.norm2.weight", i); rc |= vhf_bind_st(ctx, st, k, VHF_PREC_FP32, 0, &hb->ln2_w);
    snprintf(k, sizeof k, "backbone.encoder.layer.%d.norm2.bias", i);   rc |= vhf_bind_st(ctx, st, k, VHF_PREC_FP32, 0, &hb->ln2_b);

    int mf1 = 0;
    snprintf(k, sizeof k, "backbone.encoder.layer.%d.mlp.fc1.weight", i);
    const float *fc1w = vhf_get_f32(st, k, sh, &rk, &mf1);
    if (!fc1w) { rc = -1; }
    else {
      m->mlp_dim = (int)sh[0];
      rc |= vhf_make_weight_f32(ctx, fc1w, 2, sh, prec, 1, &hb->fc1_w);
    }
    if (mf1) free((void *)fc1w);
    snprintf(k, sizeof k, "backbone.encoder.layer.%d.mlp.fc1.bias", i); rc |= vhf_bind_st(ctx, st, k, VHF_PREC_FP32, 0, &hb->fc1_b);

    int mf2w = 0, mf2b = 0, mls2 = 0;
    snprintf(k, sizeof k, "backbone.encoder.layer.%d.mlp.fc2.weight", i);   const float *fc2w = vhf_get_f32(st, k, sh, &rk, &mf2w);
    snprintf(k, sizeof k, "backbone.encoder.layer.%d.mlp.fc2.bias", i);     const float *fc2b = vhf_get_f32(st, k, sh, &rk, &mf2b);
    snprintf(k, sizeof k, "backbone.encoder.layer.%d.layer_scale2.lambda1", i); const float *ls2 = vhf_get_f32(st, k, sh, &rk, &mls2);
    if (!fc2w || !fc2b || !ls2) { rc = -1; }
    else {
      size_t dm = (size_t)m->D * (size_t)m->mlp_dim;
      float *f2_s  = (float *)malloc(dm * sizeof(float));
      float *f2b_s = (float *)malloc((size_t)m->D * sizeof(float));
      if (!f2_s || !f2b_s) { rc = -1; }
      else {
        for (int r = 0; r < m->D; r++) {
          float lam = ls2[r];
          f2b_s[r] = fc2b[r] * lam;
          for (int c = 0; c < m->mlp_dim; c++) f2_s[(size_t)r * (size_t)m->mlp_dim + (size_t)c] = fc2w[(size_t)r * (size_t)m->mlp_dim + (size_t)c] * lam;
        }
        int64_t f2w_sh[5] = { m->D, m->mlp_dim, 0, 0, 0 };
        int64_t ob_sh[5]  = { m->D, 0, 0, 0, 0 };
        rc |= vhf_make_weight_f32(ctx, f2_s, 2, f2w_sh, prec, 1, &hb->fc2_w);
        rc |= vhf_make_weight_f32(ctx, f2b_s, 1, ob_sh, VHF_PREC_FP32, 0, &hb->fc2_b);
      }
      free(f2_s); free(f2b_s);
    }
    if (mf2w) free((void *)fc2w);
    if (mf2b) free((void *)fc2b);
    if (mls2) free((void *)ls2);

    hb->blk.ln1_w = hb->ln1_w.w; hb->blk.ln1_b = hb->ln1_b.w;
    hb->blk.qkv_w = hb->qkv_w.w; hb->blk.qkv_b = hb->qkv_b.w;
    hb->blk.proj_w = hb->proj_w.w; hb->blk.proj_b = hb->proj_b.w;
    hb->blk.ln2_w = hb->ln2_w.w; hb->blk.ln2_b = hb->ln2_b.w;
    hb->blk.fc1_w = hb->fc1_w.w; hb->blk.fc1_b = hb->fc1_b.w;
    hb->blk.fc2_w = hb->fc2_w.w; hb->blk.fc2_b = hb->fc2_b.w;
    hb->blk.dim = m->D; hb->blk.mlp_dim = m->mlp_dim; hb->blk.n_heads = m->n_heads;
    hb->blk.window_size = 0; hb->blk.use_rope_2d = 0; hb->blk.rope_theta = 10000.0f;
  }
  free(qkv_w_buf); free(qkv_b_buf);

  if (rc == 0) {
    rc |= vhf_bind_st(ctx, st, "backbone.layernorm.weight", VHF_PREC_FP32, 0, &m->final_ln_w);
    rc |= vhf_bind_st(ctx, st, "backbone.layernorm.bias",   VHF_PREC_FP32, 0, &m->final_ln_b);
    for (int t = 0; t < 4 && rc == 0; t++) {
      snprintf(k, sizeof k, "neck.reassemble_stage.layers.%d.projection.weight", t);
      rc |= vhf_bind_st(ctx, st, k, prec, 0, &m->re_proj_w[t]);
      m->neck_c[t] = (int)m->re_proj_w[t].w.shape[0];
      snprintf(k, sizeof k, "neck.reassemble_stage.layers.%d.projection.bias", t);
      rc |= vhf_bind_st(ctx, st, k, VHF_PREC_FP32, 0, &m->re_proj_b[t]);
      snprintf(k, sizeof k, "neck.reassemble_stage.layers.%d.resize.weight", t);
      rc |= vhf_bind_st_opt(ctx, st, k, prec, 0, &m->re_resize_w[t]);
      snprintf(k, sizeof k, "neck.reassemble_stage.layers.%d.resize.bias", t);
      rc |= vhf_bind_st_opt(ctx, st, k, VHF_PREC_FP32, 0, &m->re_resize_b[t]);
      snprintf(k, sizeof k, "neck.convs.%d.weight", t);
      rc |= vhf_bind_st(ctx, st, k, prec, 0, &m->neck_conv_w[t]);
    }
    m->fusion_c = (int)m->neck_conv_w[0].w.shape[0];
    for (int l = 0; l < 4 && rc == 0; l++) {
      vhf_dv2_fus_t *fl = &m->fusion[l];
      fl->has_res1 = (l > 0);
      if (fl->has_res1) {
        snprintf(k, sizeof k, "neck.fusion_stage.layers.%d.residual_layer1.convolution1.weight", l); rc |= vhf_bind_st(ctx, st, k, prec, 0, &fl->res1.conv1_w);
        snprintf(k, sizeof k, "neck.fusion_stage.layers.%d.residual_layer1.convolution1.bias", l);   rc |= vhf_bind_st(ctx, st, k, VHF_PREC_FP32, 0, &fl->res1.conv1_b);
        snprintf(k, sizeof k, "neck.fusion_stage.layers.%d.residual_layer1.convolution2.weight", l); rc |= vhf_bind_st(ctx, st, k, prec, 0, &fl->res1.conv2_w);
        snprintf(k, sizeof k, "neck.fusion_stage.layers.%d.residual_layer1.convolution2.bias", l);   rc |= vhf_bind_st(ctx, st, k, VHF_PREC_FP32, 0, &fl->res1.conv2_b);
      }
      snprintf(k, sizeof k, "neck.fusion_stage.layers.%d.residual_layer2.convolution1.weight", l); rc |= vhf_bind_st(ctx, st, k, prec, 0, &fl->res2.conv1_w);
      snprintf(k, sizeof k, "neck.fusion_stage.layers.%d.residual_layer2.convolution1.bias", l);   rc |= vhf_bind_st(ctx, st, k, VHF_PREC_FP32, 0, &fl->res2.conv1_b);
      snprintf(k, sizeof k, "neck.fusion_stage.layers.%d.residual_layer2.convolution2.weight", l); rc |= vhf_bind_st(ctx, st, k, prec, 0, &fl->res2.conv2_w);
      snprintf(k, sizeof k, "neck.fusion_stage.layers.%d.residual_layer2.convolution2.bias", l);   rc |= vhf_bind_st(ctx, st, k, VHF_PREC_FP32, 0, &fl->res2.conv2_b);
      snprintf(k, sizeof k, "neck.fusion_stage.layers.%d.projection.weight", l); rc |= vhf_bind_st(ctx, st, k, prec, 0, &fl->proj_w);
      snprintf(k, sizeof k, "neck.fusion_stage.layers.%d.projection.bias", l);   rc |= vhf_bind_st(ctx, st, k, VHF_PREC_FP32, 0, &fl->proj_b);
    }
    rc |= vhf_bind_st(ctx, st, "head.conv1.weight", prec, 0, &m->head_c1_w);
    rc |= vhf_bind_st(ctx, st, "head.conv1.bias", VHF_PREC_FP32, 0, &m->head_c1_b);
    m->head_c1 = (int)m->head_c1_w.w.shape[0];
    rc |= vhf_bind_st(ctx, st, "head.conv2.weight", prec, 0, &m->head_c2_w);
    rc |= vhf_bind_st(ctx, st, "head.conv2.bias", VHF_PREC_FP32, 0, &m->head_c2_b);
    rc |= vhf_bind_st(ctx, st, "head.conv3.weight", prec, 0, &m->head_c3_w);
    rc |= vhf_bind_st(ctx, st, "head.conv3.bias", VHF_PREC_FP32, 0, &m->head_c3_b);
  }

  if (rc != 0) {
    vhf_dv2_free(m); free(m);
    snprintf(err, 256, "hf_depth_v2: failed binding checkpoint tensors");
    return -1;
  }

  ec_p_buf_t img_in = {0}, patch_chw = {0}, tok_a = {0}, tok_b = {0}, tap_ln = {0};
  ec_p_buf_t tap_tok[4] = {{0}}, feat_chw[4] = {{0}};
  ec_p_buf_t re_tmp1 = {0}, re_tmp2 = {0}, fus_a = {0}, fus_b = {0}, fus_t1 = {0}, fus_t2 = {0}, fus_r1 = {0};
  ec_p_buf_t head_a = {0}, head_b = {0}, out_buf = {0};

  const int tap_hw[4] = { 148, 74, 37, 19 };
  rc |= ec_p_buf_alloc(ctx, &img_in, 3u * 518u * 518u);
  rc |= ec_p_buf_upload(ctx, &img_in, img_518_chw, 3u * 518u * 518u);
  rc |= ec_p_buf_alloc(ctx, &patch_chw, (size_t)m->D * 37u * 37u);
  rc |= ec_p_buf_alloc(ctx, &tok_a, (size_t)m->n_tok * (size_t)m->D);
  rc |= ec_p_buf_alloc(ctx, &tok_b, (size_t)m->n_tok * (size_t)m->D);
  rc |= ec_p_buf_alloc(ctx, &tap_ln, (size_t)m->n_tok * (size_t)m->D);
  for (int t = 0; t < 4; t++) {
    rc |= ec_p_buf_alloc(ctx, &tap_tok[t], (size_t)m->n_tok * (size_t)m->D);
    rc |= ec_p_buf_alloc(ctx, &feat_chw[t], (size_t)m->fusion_c * (size_t)tap_hw[t] * (size_t)tap_hw[t]);
  }
  rc |= ec_p_buf_alloc(ctx, &re_tmp1, (size_t)m->D * 37u * 37u);
  rc |= ec_p_buf_alloc(ctx, &re_tmp2, (size_t)m->neck_c[0] * 148u * 148u);
  size_t fmax = (size_t)m->fusion_c * 296u * 296u;
  rc |= ec_p_buf_alloc(ctx, &fus_a, fmax);
  rc |= ec_p_buf_alloc(ctx, &fus_b, fmax);
  rc |= ec_p_buf_alloc(ctx, &fus_t1, fmax);
  rc |= ec_p_buf_alloc(ctx, &fus_t2, fmax);
  rc |= ec_p_buf_alloc(ctx, &fus_r1, fmax);
  rc |= ec_p_buf_alloc(ctx, &head_a, (size_t)m->head_c1 * 518u * 518u);
  rc |= ec_p_buf_alloc(ctx, &head_b, 32u * 518u * 518u);
  rc |= ec_p_buf_alloc(ctx, &out_buf, 518u * 518u);

  if (rc == 0) {
    rc |= ec_p_conv2d(ctx, img_in.data, &m->patch_w.w, &m->patch_b.w, patch_chw.data,
                      3, 518, 518, m->D, 14, 14, 14, 14, 0, 0, 1, 1, 1, EC_P_ACT_NONE);
    ec_p_buf_t tok0_view = { .data = tok_a.data, .count = (size_t)m->D, .dev = ctx->dev, .owner = ctx };
    rc |= ec_p_buf_copy(ctx, &tok0_view, &m->cls_buf, (size_t)m->D);
    rc |= ec_p_chw_to_hwc(ctx, patch_chw.data, tok_a.data + m->D, m->D, 37, 37);
    rc |= ec_p_add(ctx, tok_a.data, m->pos_buf.data, tok_a.data, (size_t)m->n_tok * (size_t)m->D);

    float *cur = tok_a.data, *nxt = tok_b.data;
    int tap_layers[4] = { m->n_layers / 4 - 1, m->n_layers / 2 - 1, (3 * m->n_layers) / 4 - 1, m->n_layers - 1 };
    int tap_idx = 0;
    for (int i = 0; i < m->n_layers && rc == 0; i++) {
      rc |= ec_p_vit_block_forward(ctx, &m->layers[i].blk, cur, nxt, 1, m->n_tok);
      float *sw = cur; cur = nxt; nxt = sw;
      if (tap_idx < 4 && i == tap_layers[tap_idx]) {
        ec_p_buf_t src_v = { .data = cur, .count = (size_t)m->n_tok * (size_t)m->D, .dev = ctx->dev, .owner = ctx };
        rc |= ec_p_buf_copy(ctx, &tap_tok[tap_idx], &src_v, src_v.count);
        tap_idx++;
      }
    }

    for (int t = 0; t < 4 && rc == 0; t++) {
      rc |= ec_p_layernorm(ctx, tap_tok[t].data, &m->final_ln_w.w, &m->final_ln_b.w, tap_ln.data, m->n_tok, m->D, 1e-6f);
      rc |= ec_p_hwc_to_chw(ctx, tap_ln.data + m->D, re_tmp1.data, m->D, 37, 37);
      float *proj_out = (t == 2) ? re_tmp2.data : fus_t1.data;
      rc |= ec_p_conv2d(ctx, re_tmp1.data, &m->re_proj_w[t].w, &m->re_proj_b[t].w, proj_out,
                        m->D, 37, 37, m->neck_c[t], 1, 1, 1, 1, 0, 0, 1, 1, 1, EC_P_ACT_NONE);
      float *resized = proj_out;
      if (t == 0) {
        rc |= ec_p_conv_transpose2d(ctx, proj_out, &m->re_resize_w[0].w, &m->re_resize_b[0].w, re_tmp2.data,
                                    m->neck_c[0], 37, 37, m->neck_c[0], 4, 4, 4, 4, 0, 0, EC_P_ACT_NONE);
        resized = re_tmp2.data;
      } else if (t == 1) {
        rc |= ec_p_conv_transpose2d(ctx, proj_out, &m->re_resize_w[1].w, &m->re_resize_b[1].w, re_tmp2.data,
                                    m->neck_c[1], 37, 37, m->neck_c[1], 2, 2, 2, 2, 0, 0, EC_P_ACT_NONE);
        resized = re_tmp2.data;
      } else if (t == 3) {
        rc |= ec_p_conv2d(ctx, proj_out, &m->re_resize_w[3].w, &m->re_resize_b[3].w, re_tmp2.data,
                          m->neck_c[3], 37, 37, m->neck_c[3], 3, 3, 2, 2, 1, 1, 1, 1, 1, EC_P_ACT_NONE);
        resized = re_tmp2.data;
      }
      rc |= ec_p_conv2d(ctx, resized, &m->neck_conv_w[t].w, NULL, feat_chw[t].data,
                        m->neck_c[t], tap_hw[t], tap_hw[t], m->fusion_c, 3, 3, 1, 1, 1, 1, 1, 1, 1, EC_P_ACT_NONE);
    }

    const int in_hw[4]   = { 19, 37, 74, 148 };
    const int out_hw[4]  = { 37, 74, 148, 296 };
    const int tap_map[4] = { 3, 2, 1, 0 };
    float *fcur = fus_a.data, *fnxt = fus_b.data;
    for (int l = 0; l < 4 && rc == 0; l++) {
      int H = in_hw[l], W = in_hw[l], Ho = out_hw[l], Wo = out_hw[l];
      const float *tap_f = feat_chw[tap_map[l]].data;
      if (l == 0) {
        rc |= vhf_dv2_run_res(ctx, &m->fusion[0].res2, tap_f, fcur, fus_t1.data, fus_t2.data, m->fusion_c, H, W);
      } else {
        rc |= vhf_dv2_run_res(ctx, &m->fusion[l].res1, tap_f, fus_r1.data, fus_t1.data, fus_t2.data, m->fusion_c, H, W);
        rc |= ec_p_add(ctx, fcur, fus_r1.data, fnxt, (size_t)m->fusion_c * (size_t)H * (size_t)W);
        rc |= vhf_dv2_run_res(ctx, &m->fusion[l].res2, fnxt, fcur, fus_t1.data, fus_t2.data, m->fusion_c, H, W);
      }
      rc |= ec_p_bilinear_resize(ctx, fcur, fnxt, m->fusion_c, H, W, Ho, Wo, 1);
      rc |= ec_p_conv2d(ctx, fnxt, &m->fusion[l].proj_w.w, &m->fusion[l].proj_b.w, fcur,
                        m->fusion_c, Ho, Wo, m->fusion_c, 1, 1, 1, 1, 0, 0, 1, 1, 1, EC_P_ACT_NONE);
    }
    rc |= ec_p_conv2d(ctx, fcur, &m->head_c1_w.w, &m->head_c1_b.w, fus_t1.data,
                      m->fusion_c, 296, 296, m->head_c1, 3, 3, 1, 1, 1, 1, 1, 1, 1, EC_P_ACT_NONE);
    rc |= ec_p_bilinear_resize(ctx, fus_t1.data, head_a.data, m->head_c1, 296, 296, 518, 518, 1);
    rc |= ec_p_conv2d(ctx, head_a.data, &m->head_c2_w.w, &m->head_c2_b.w, head_b.data,
                      m->head_c1, 518, 518, 32, 3, 3, 1, 1, 1, 1, 1, 1, 1, EC_P_ACT_RELU);
    rc |= ec_p_conv2d(ctx, head_b.data, &m->head_c3_w.w, &m->head_c3_b.w, out_buf.data,
                      32, 518, 518, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, EC_P_ACT_RELU);
  }

  float *d518 = NULL;
  if (rc == 0) {
    ec_p_ctx_sync(ctx);
    d518 = (float *)malloc(518u * 518u * sizeof(float));
    if (!d518) rc = -1;
    else rc |= ec_p_buf_download(ctx, d518, &out_buf, 518u * 518u);
  }

  ec_p_buf_free(&img_in); ec_p_buf_free(&patch_chw); ec_p_buf_free(&tok_a); ec_p_buf_free(&tok_b); ec_p_buf_free(&tap_ln);
  for (int t = 0; t < 4; t++) { ec_p_buf_free(&tap_tok[t]); ec_p_buf_free(&feat_chw[t]); }
  ec_p_buf_free(&re_tmp1); ec_p_buf_free(&re_tmp2);
  ec_p_buf_free(&fus_a); ec_p_buf_free(&fus_b); ec_p_buf_free(&fus_t1); ec_p_buf_free(&fus_t2); ec_p_buf_free(&fus_r1);
  ec_p_buf_free(&head_a); ec_p_buf_free(&head_b); ec_p_buf_free(&out_buf);
  vhf_dv2_free(m);
  free(m);

  if (rc != 0 || !d518) {
    free(d518);
    snprintf(err, 256, "hf_depth_v2: forward inference failed");
    return -1;
  }

  int dst_W = (orig_W > 0) ? orig_W : 518;
  int dst_H = (orig_H > 0) ? orig_H : 518;
  float *out_d = (float *)malloc((size_t)dst_H * (size_t)dst_W * sizeof(float));
  if (!out_d) { free(d518); snprintf(err, 256, "hf_depth_v2: OOM output"); return -1; }
  if (dst_W == 518 && dst_H == 518) {
    memcpy(out_d, d518, 518u * 518u * sizeof(float));
  } else {
    vhf_bilinear_1ch_crop(d518, 518, 518, 518, 518, out_d, dst_H, dst_W);
  }
  free(d518);

  float mn = FLT_MAX, mx = -FLT_MAX;
  size_t n_px = (size_t)dst_H * (size_t)dst_W;
  for (size_t i = 0; i < n_px; i++) {
    if (out_d[i] < mn) mn = out_d[i];
    if (out_d[i] > mx) mx = out_d[i];
  }
  out_res->ok = 1;
  out_res->out_W = dst_W;
  out_res->out_H = dst_H;
  out_res->min_depth = mn;
  out_res->max_depth = mx;
  out_res->depth = out_d;
  out_res->elapsed_ms = ec_p_now_ms() - t0;
  return 0;
}

// ============================================================================
// 3. HuggingFace YOLOS-Small / YOLOS-Tiny (COCO-91 Object Detection)
// ============================================================================

static const char *const VHF_COCO91_LABELS[91] = {
  "N/A", "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
  "traffic light", "fire hydrant", "N/A", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse",
  "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "N/A", "backpack", "umbrella", "N/A",
  "N/A", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
  "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "N/A", "wine glass", "cup", "fork", "knife",
  "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza",
  "donut", "cake", "chair", "couch", "potted plant", "bed", "N/A", "dining table", "N/A", "N/A",
  "toilet", "N/A", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven",
  "toaster", "sink", "refrigerator", "N/A", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
  "toothbrush"
};

typedef struct {
  ec_p_vit_block_t blk;
  vhf_owned_w_t    ow[12];
} vhf_yolos_layer_t;

typedef struct {
  int D, MLP, n_heads, H, W, Hp, Wp, N_patch, N_det, N_tok, has_mid_pos;
  vhf_owned_w_t     pe_w, pe_b;
  ec_p_buf_t        d_cls, d_det, d_pos;
  ec_p_buf_t        d_mid[11];
  vhf_yolos_layer_t layers[12];
  vhf_owned_w_t     ln_f_w, ln_f_b;
  vhf_owned_w_t     cls_w[3], cls_b[3];
  vhf_owned_w_t     box_w[3], box_b[3];
} vhf_yolos_model_t;

static void vhf_yolos_free(vhf_yolos_model_t *m) {
  if (!m) return;
  vhf_owned_w_free(&m->pe_w); vhf_owned_w_free(&m->pe_b);
  ec_p_buf_free(&m->d_cls); ec_p_buf_free(&m->d_det); ec_p_buf_free(&m->d_pos);
  for (int l = 0; l < 11; l++) ec_p_buf_free(&m->d_mid[l]);
  for (int l = 0; l < 12; l++) for (int i = 0; i < 12; i++) vhf_owned_w_free(&m->layers[l].ow[i]);
  vhf_owned_w_free(&m->ln_f_w); vhf_owned_w_free(&m->ln_f_b);
  for (int i = 0; i < 3; i++) {
    vhf_owned_w_free(&m->cls_w[i]); vhf_owned_w_free(&m->cls_b[i]);
    vhf_owned_w_free(&m->box_w[i]); vhf_owned_w_free(&m->box_b[i]);
  }
  memset(m, 0, sizeof *m);
}

static int vhf_yolos_native_hw(const ec_safetensors_t *st, int *out_H, int *out_W) {
  const ec_st_entry_t *e = ec_st_find(st, "vit.embeddings.position_embeddings");
  if (!e || e->rank < 2) return -1;
  int n_tok = (int)e->shape[1];
  int n_patch = n_tok - 101;
  if (n_patch == 1728) { *out_H = 512; *out_W = 864; return 0; }  // yolos-small (32 x 54)
  if (n_patch == 4150) { *out_H = 800; *out_W = 1328; return 0; } // yolos-tiny  (50 x 83)
  if (n_patch <= 0) return -1;
  int best_h = 1;
  for (int h = 1; h * h <= n_patch; h++) {
    if (n_patch % h == 0) best_h = h;
  }
  *out_H = best_h * 16;
  *out_W = (n_patch / best_h) * 16;
  return 0;
}

typedef struct {
  float box[4];
  float score;
  int   class_id;
  char  label[32];
} vhf_det_t;

typedef struct {
  int       ok;
  char      arch[48];
  int       n_dets;
  vhf_det_t dets[128];
  double    elapsed_ms;
} vhf_yolos_result_t;

static int vhf_det_cmp_desc(const void *a, const void *b) {
  float sa = ((const vhf_det_t *)a)->score;
  float sb = ((const vhf_det_t *)b)->score;
  return (sa < sb) ? 1 : (sa > sb ? -1 : 0);
}

static int vhf_run_yolos(
    ec_p_ctx_t *ctx, const ec_safetensors_t *st,
    const float *img_hw_chw, int H_m, int W_m, int orig_W, int orig_H,
    float score_thresh, float iou_thresh, int max_dets,
    vhf_yolos_result_t *out_res, char err[256]) {
  memset(out_res, 0, sizeof *out_res);
  double t0 = ec_p_now_ms();
  vhf_prec_t prec = (ctx->dev == EC_P_DEV_CUDA) ? VHF_PREC_FP16 : VHF_PREC_FP32;
  if (ctx->dev == EC_P_DEV_CUDA) ec_p_arena_reserve(ctx, 80u * 1024u * 1024u);

  vhf_yolos_model_t *m = (vhf_yolos_model_t *)calloc(1, sizeof *m);
  if (!m) { snprintf(err, 256, "hf_yolos: OOM"); return -1; }

  int64_t sh[5] = {0};
  int rk = 0, mf = 0, rc = 0;

  const float *p_tmp = vhf_get_f32(st, "vit.embeddings.patch_embeddings.projection.weight", sh, &rk, &mf);
  if (!p_tmp || rk != 4) { if (mf) free((void *)p_tmp); vhf_yolos_free(m); free(m); snprintf(err, 256, "hf_yolos: bad patch_embed"); return -1; }
  m->D = (int)sh[0];
  if (mf) free((void *)p_tmp);

  p_tmp = vhf_get_f32(st, "vit.encoder.layer.0.intermediate.dense.weight", sh, &rk, &mf);
  if (!p_tmp || rk != 2) { if (mf) free((void *)p_tmp); vhf_yolos_free(m); free(m); snprintf(err, 256, "hf_yolos: bad mlp"); return -1; }
  m->MLP = (int)sh[0];
  if (mf) free((void *)p_tmp);

  m->n_heads = m->D / 64;
  m->H = H_m; m->W = W_m;
  m->Hp = H_m / 16; m->Wp = W_m / 16;
  m->N_patch = m->Hp * m->Wp;
  m->N_det = 100;
  m->N_tok = 1 + m->N_patch + m->N_det;
  snprintf(out_res->arch, sizeof out_res->arch, "%s", (m->D >= 384) ? "YOLOS-Small" : "YOLOS-Tiny");

  rc |= vhf_bind_st(ctx, st, "vit.embeddings.patch_embeddings.projection.weight", prec, 0, &m->pe_w);
  rc |= vhf_bind_st(ctx, st, "vit.embeddings.patch_embeddings.projection.bias",   VHF_PREC_FP32, 0, &m->pe_b);

  int mf_c = 0, mf_d = 0, mf_p = 0;
  const float *cls = vhf_get_f32(st, "vit.embeddings.cls_token", sh, &rk, &mf_c);
  const float *det = vhf_get_f32(st, "vit.embeddings.detection_tokens", sh, &rk, &mf_d);
  const float *pos = vhf_get_f32(st, "vit.embeddings.position_embeddings", sh, &rk, &mf_p);
  if (!cls || !det || !pos || (int)sh[1] != m->N_tok) rc = -1;
  else {
    rc |= ec_p_buf_alloc(ctx, &m->d_cls, (size_t)m->D);
    rc |= ec_p_buf_upload(ctx, &m->d_cls, cls, (size_t)m->D);
    rc |= ec_p_buf_alloc(ctx, &m->d_det, (size_t)m->N_det * (size_t)m->D);
    rc |= ec_p_buf_upload(ctx, &m->d_det, det, (size_t)m->N_det * (size_t)m->D);
    rc |= ec_p_buf_alloc(ctx, &m->d_pos, (size_t)m->N_tok * (size_t)m->D);
    rc |= ec_p_buf_upload(ctx, &m->d_pos, pos, (size_t)m->N_tok * (size_t)m->D);
  }
  if (mf_c) free((void *)cls);
  if (mf_d) free((void *)det);
  if (mf_p) free((void *)pos);

  if (rc == 0 && ec_st_find(st, "vit.encoder.mid_position_embeddings")) {
    m->has_mid_pos = 1;
    int mf_m = 0;
    const float *mp = vhf_get_f32(st, "vit.encoder.mid_position_embeddings", sh, &rk, &mf_m);
    if (!mp) rc = -1;
    else {
      for (int l = 0; l < 11 && rc == 0; l++) {
        rc |= ec_p_buf_alloc(ctx, &m->d_mid[l], (size_t)m->N_tok * (size_t)m->D);
        rc |= ec_p_buf_upload(ctx, &m->d_mid[l], mp + (size_t)l * (size_t)m->N_tok * (size_t)m->D,
                              (size_t)m->N_tok * (size_t)m->D);
      }
    }
    if (mf_m) free((void *)mp);
  }

  size_t dd = (size_t)m->D * (size_t)m->D;
  float *qkv_w = (float *)malloc(3u * dd * sizeof(float));
  float *qkv_b = (float *)malloc(3u * (size_t)m->D * sizeof(float));
  if (!qkv_w || !qkv_b) rc = -1;

  for (int l = 0; l < 12 && rc == 0; l++) {
    vhf_yolos_layer_t *yl = &m->layers[l];
    char k[256];
    snprintf(k, sizeof k, "vit.encoder.layer.%d.layernorm_before.weight", l); rc |= vhf_bind_st(ctx, st, k, VHF_PREC_FP32, 0, &yl->ow[0]);
    snprintf(k, sizeof k, "vit.encoder.layer.%d.layernorm_before.bias", l);   rc |= vhf_bind_st(ctx, st, k, VHF_PREC_FP32, 0, &yl->ow[1]);

    int mq = 0, mk = 0, mv = 0, mqb = 0, mkb = 0, mvb = 0;
    snprintf(k, sizeof k, "vit.encoder.layer.%d.attention.attention.query.weight", l); const float *qw = vhf_get_f32(st, k, sh, &rk, &mq);
    snprintf(k, sizeof k, "vit.encoder.layer.%d.attention.attention.key.weight", l);   const float *kw = vhf_get_f32(st, k, sh, &rk, &mk);
    snprintf(k, sizeof k, "vit.encoder.layer.%d.attention.attention.value.weight", l); const float *vw = vhf_get_f32(st, k, sh, &rk, &mv);
    snprintf(k, sizeof k, "vit.encoder.layer.%d.attention.attention.query.bias", l);   const float *qb = vhf_get_f32(st, k, sh, &rk, &mqb);
    snprintf(k, sizeof k, "vit.encoder.layer.%d.attention.attention.key.bias", l);     const float *kb = vhf_get_f32(st, k, sh, &rk, &mkb);
    snprintf(k, sizeof k, "vit.encoder.layer.%d.attention.attention.value.bias", l);   const float *vb = vhf_get_f32(st, k, sh, &rk, &mvb);
    if (!qw || !kw || !vw || !qb || !kb || !vb) { rc = -1; }
    else {
      memcpy(qkv_w + 0 * dd, qw, dd * sizeof(float));
      memcpy(qkv_w + 1 * dd, kw, dd * sizeof(float));
      memcpy(qkv_w + 2 * dd, vw, dd * sizeof(float));
      memcpy(qkv_b + 0 * m->D, qb, (size_t)m->D * sizeof(float));
      memcpy(qkv_b + 1 * m->D, kb, (size_t)m->D * sizeof(float));
      memcpy(qkv_b + 2 * m->D, vb, (size_t)m->D * sizeof(float));
      int64_t sh_qkv[5]  = { 3 * m->D, m->D, 0, 0, 0 };
      int64_t sh_qkvb[5] = { 3 * m->D, 0, 0, 0, 0 };
      rc |= vhf_make_weight_f32(ctx, qkv_w, 2, sh_qkv, prec, 1, &yl->ow[2]);
      rc |= vhf_make_weight_f32(ctx, qkv_b, 1, sh_qkvb, VHF_PREC_FP32, 0, &yl->ow[3]);
    }
    if (mq) free((void *)qw);
    if (mk) free((void *)kw);
    if (mv) free((void *)vw);
    if (mqb) free((void *)qb);
    if (mkb) free((void *)kb);
    if (mvb) free((void *)vb);

    snprintf(k, sizeof k, "vit.encoder.layer.%d.attention.output.dense.weight", l); rc |= vhf_bind_st(ctx, st, k, prec, 1, &yl->ow[4]);
    snprintf(k, sizeof k, "vit.encoder.layer.%d.attention.output.dense.bias", l);   rc |= vhf_bind_st(ctx, st, k, VHF_PREC_FP32, 0, &yl->ow[5]);
    snprintf(k, sizeof k, "vit.encoder.layer.%d.layernorm_after.weight", l);        rc |= vhf_bind_st(ctx, st, k, VHF_PREC_FP32, 0, &yl->ow[6]);
    snprintf(k, sizeof k, "vit.encoder.layer.%d.layernorm_after.bias", l);          rc |= vhf_bind_st(ctx, st, k, VHF_PREC_FP32, 0, &yl->ow[7]);
    snprintf(k, sizeof k, "vit.encoder.layer.%d.intermediate.dense.weight", l);     rc |= vhf_bind_st(ctx, st, k, prec, 1, &yl->ow[8]);
    snprintf(k, sizeof k, "vit.encoder.layer.%d.intermediate.dense.bias", l);       rc |= vhf_bind_st(ctx, st, k, VHF_PREC_FP32, 0, &yl->ow[9]);
    snprintf(k, sizeof k, "vit.encoder.layer.%d.output.dense.weight", l);           rc |= vhf_bind_st(ctx, st, k, prec, 1, &yl->ow[10]);
    snprintf(k, sizeof k, "vit.encoder.layer.%d.output.dense.bias", l);             rc |= vhf_bind_st(ctx, st, k, VHF_PREC_FP32, 0, &yl->ow[11]);

    yl->blk.ln1_w = yl->ow[0].w;  yl->blk.ln1_b = yl->ow[1].w;
    yl->blk.qkv_w = yl->ow[2].w;  yl->blk.qkv_b = yl->ow[3].w;
    yl->blk.proj_w = yl->ow[4].w; yl->blk.proj_b = yl->ow[5].w;
    yl->blk.ln2_w = yl->ow[6].w;  yl->blk.ln2_b = yl->ow[7].w;
    yl->blk.fc1_w = yl->ow[8].w;  yl->blk.fc1_b = yl->ow[9].w;
    yl->blk.fc2_w = yl->ow[10].w; yl->blk.fc2_b = yl->ow[11].w;
    yl->blk.dim = m->D; yl->blk.mlp_dim = m->MLP; yl->blk.n_heads = m->n_heads;
  }
  free(qkv_w); free(qkv_b);

  if (rc == 0) {
    rc |= vhf_bind_st(ctx, st, "vit.layernorm.weight", VHF_PREC_FP32, 0, &m->ln_f_w);
    rc |= vhf_bind_st(ctx, st, "vit.layernorm.bias",   VHF_PREC_FP32, 0, &m->ln_f_b);
    for (int i = 0; i < 3 && rc == 0; i++) {
      char k[128];
      snprintf(k, sizeof k, "class_labels_classifier.layers.%d.weight", i); rc |= vhf_bind_st(ctx, st, k, prec, 1, &m->cls_w[i]);
      snprintf(k, sizeof k, "class_labels_classifier.layers.%d.bias", i);   rc |= vhf_bind_st(ctx, st, k, VHF_PREC_FP32, 0, &m->cls_b[i]);
      snprintf(k, sizeof k, "bbox_predictor.layers.%d.weight", i);          rc |= vhf_bind_st(ctx, st, k, prec, 1, &m->box_w[i]);
      snprintf(k, sizeof k, "bbox_predictor.layers.%d.bias", i);            rc |= vhf_bind_st(ctx, st, k, VHF_PREC_FP32, 0, &m->box_b[i]);
    }
  }

  if (rc != 0) {
    vhf_yolos_free(m); free(m);
    snprintf(err, 256, "hf_yolos: failed binding checkpoint tensors");
    return -1;
  }

  ec_p_buf_t d_img = {0}, d_pe = {0}, d_a = {0}, d_b = {0}, d_h0 = {0}, d_h1 = {0}, d_logits = {0}, d_boxes = {0};
  rc |= ec_p_buf_alloc(ctx, &d_img, 3u * (size_t)H_m * (size_t)W_m);
  rc |= ec_p_buf_upload(ctx, &d_img, img_hw_chw, 3u * (size_t)H_m * (size_t)W_m);
  rc |= ec_p_buf_alloc(ctx, &d_pe, (size_t)m->D * (size_t)m->N_patch);
  rc |= ec_p_buf_alloc(ctx, &d_a,  (size_t)m->N_tok * (size_t)m->D);
  rc |= ec_p_buf_alloc(ctx, &d_b,  (size_t)m->N_tok * (size_t)m->D);
  rc |= ec_p_buf_alloc(ctx, &d_h0, (size_t)m->N_det * (size_t)m->D);
  rc |= ec_p_buf_alloc(ctx, &d_h1, (size_t)m->N_det * (size_t)m->D);
  rc |= ec_p_buf_alloc(ctx, &d_logits, (size_t)m->N_det * 92u);
  rc |= ec_p_buf_alloc(ctx, &d_boxes,  (size_t)m->N_det * 4u);

  if (rc == 0) {
    rc |= ec_p_conv2d(ctx, d_img.data, &m->pe_w.w, &m->pe_b.w, d_pe.data,
                      3, m->H, m->W, m->D, 16, 16, 16, 16, 0, 0, 1, 1, 1, EC_P_ACT_NONE);
    ec_p_buf_t v_cls = { .data = d_a.data, .count = (size_t)m->D, .dev = ctx->dev, .owner = ctx };
    ec_p_buf_t v_det = { .data = d_a.data + (size_t)(1 + m->N_patch) * (size_t)m->D,
                         .count = (size_t)m->N_det * (size_t)m->D, .dev = ctx->dev, .owner = ctx };
    rc |= ec_p_buf_copy(ctx, &v_cls, &m->d_cls, (size_t)m->D);
    rc |= ec_p_chw_to_hwc(ctx, d_pe.data, d_a.data + (size_t)m->D, m->D, m->Hp, m->Wp);
    rc |= ec_p_buf_copy(ctx, &v_det, &m->d_det, (size_t)m->N_det * (size_t)m->D);
    rc |= ec_p_add(ctx, d_a.data, m->d_pos.data, d_a.data, (size_t)m->N_tok * (size_t)m->D);

    for (int l = 0; l < 12 && rc == 0; l++) {
      const float *in_p = (l & 1) ? d_b.data : d_a.data;
      float *out_p      = (l & 1) ? d_a.data : d_b.data;
      rc |= ec_p_vit_block_forward(ctx, &m->layers[l].blk, in_p, out_p, 1, m->N_tok);
      if (m->has_mid_pos && l < 11) {
        rc |= ec_p_add(ctx, out_p, m->d_mid[l].data, out_p, (size_t)m->N_tok * (size_t)m->D);
      }
    }
    const float *det_in = d_a.data + (size_t)(m->N_tok - m->N_det) * (size_t)m->D;
    rc |= ec_p_layernorm(ctx, det_in, &m->ln_f_w.w, &m->ln_f_b.w, d_b.data, m->N_det, m->D, 1e-6f);
    rc |= ec_p_linear(ctx, d_b.data,  &m->cls_w[0].w, &m->cls_b[0].w, NULL, d_h0.data, m->N_det, m->D, m->D, EC_P_ACT_RELU);
    rc |= ec_p_linear(ctx, d_h0.data, &m->cls_w[1].w, &m->cls_b[1].w, NULL, d_h1.data, m->N_det, m->D, m->D, EC_P_ACT_RELU);
    rc |= ec_p_linear(ctx, d_h1.data, &m->cls_w[2].w, &m->cls_b[2].w, NULL, d_logits.data, m->N_det, 92, m->D, EC_P_ACT_NONE);
    rc |= ec_p_linear(ctx, d_b.data,  &m->box_w[0].w, &m->box_b[0].w, NULL, d_h0.data, m->N_det, m->D, m->D, EC_P_ACT_RELU);
    rc |= ec_p_linear(ctx, d_h0.data, &m->box_w[1].w, &m->box_b[1].w, NULL, d_h1.data, m->N_det, m->D, m->D, EC_P_ACT_RELU);
    rc |= ec_p_linear(ctx, d_h1.data, &m->box_w[2].w, &m->box_b[2].w, NULL, d_boxes.data, m->N_det, 4, m->D, EC_P_ACT_SIGMOID);
  }

  float got_l[100 * 92], got_b[100 * 4];
  if (rc == 0) {
    ec_p_ctx_sync(ctx);
    rc |= ec_p_buf_download(ctx, got_l, &d_logits, 100u * 92u);
    rc |= ec_p_buf_download(ctx, got_b, &d_boxes,  100u * 4u);
  }

  ec_p_buf_free(&d_img); ec_p_buf_free(&d_pe); ec_p_buf_free(&d_a); ec_p_buf_free(&d_b);
  ec_p_buf_free(&d_h0); ec_p_buf_free(&d_h1); ec_p_buf_free(&d_logits); ec_p_buf_free(&d_boxes);
  vhf_yolos_free(m);
  free(m);

  if (rc != 0) {
    snprintf(err, 256, "hf_yolos: forward inference failed");
    return -1;
  }

  // Decode 100 COCO queries -> [x1, y1, x2, y2] in original image pixels
  vhf_det_t cands[100];
  int nc = 0;
  float fw = (float)((orig_W > 0) ? orig_W : W_m);
  float fh = (float)((orig_H > 0) ? orig_H : H_m);
  for (int q = 0; q < 100; q++) {
    float mx = got_l[q * 92];
    for (int c = 1; c < 92; c++) if (got_l[q * 92 + c] > mx) mx = got_l[q * 92 + c];
    double sm = 0.0;
    for (int c = 0; c < 92; c++) sm += exp((double)(got_l[q * 92 + c] - mx));
    int best_c = 0;
    double best_p = 0.0;
    for (int c = 0; c < 91; c++) {
      double p = exp((double)(got_l[q * 92 + c] - mx)) / sm;
      if (p > best_p) { best_p = p; best_c = c; }
    }
    if ((float)best_p < score_thresh) continue;
    const char *lbl = (best_c >= 0 && best_c < 91) ? VHF_COCO91_LABELS[best_c] : "object";
    if (!strcmp(lbl, "N/A")) continue;
    float cx = got_b[q * 4 + 0] * fw;
    float cy = got_b[q * 4 + 1] * fh;
    float bw = got_b[q * 4 + 2] * fw;
    float bh = got_b[q * 4 + 3] * fh;
    float x1 = cx - 0.5f * bw; if (x1 < 0.0f) x1 = 0.0f;
    float y1 = cy - 0.5f * bh; if (y1 < 0.0f) y1 = 0.0f;
    float x2 = cx + 0.5f * bw; if (x2 > fw) x2 = fw;
    float y2 = cy + 0.5f * bh; if (y2 > fh) y2 = fh;
    cands[nc].box[0] = x1; cands[nc].box[1] = y1; cands[nc].box[2] = x2; cands[nc].box[3] = y2;
    cands[nc].score = (float)best_p;
    cands[nc].class_id = best_c;
    snprintf(cands[nc].label, sizeof cands[nc].label, "%s", lbl);
    nc++;
  }
  qsort(cands, (size_t)nc, sizeof(vhf_det_t), vhf_det_cmp_desc);

  // Class-wise NMS
  int cap = (max_dets > 0 && max_dets < 128) ? max_dets : 32;
  int kept = 0;
  for (int i = 0; i < nc && kept < cap; i++) {
    int sup = 0;
    for (int j = 0; j < kept; j++) {
      if (out_res->dets[j].class_id == cands[i].class_id &&
          ec_p_box_iou(out_res->dets[j].box, cands[i].box) > iou_thresh) {
        sup = 1;
        break;
      }
    }
    if (!sup) out_res->dets[kept++] = cands[i];
  }
  out_res->ok = 1;
  out_res->n_dets = kept;
  out_res->elapsed_ms = ec_p_now_ms() - t0;
  return 0;
}
