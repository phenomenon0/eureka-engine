// bench_hf_yolos.c — Real-Checkpoint HuggingFace YOLOS-Small (30.7M) & YOLOS-Tiny (6.5M)
// End-to-End Native CUDA Object Detector (Zero Python, zero PyTorch, zero cuBLAS/cuDNN!)
// Detects real COCO objects (cats, remotes, couch) on coco_000000039769.jpg and verifies
// exact logit/bbox/detection parity + RTX 3090 latency vs PyTorch 2.11 FP32/FP16/compile.

#define _POSIX_C_SOURCE 200809L

#include "ec_perception.h"
#include "ec_safetensors.h"

#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef enum { PREC_FP32 = 0, PREC_FP16 = 1, PREC_INT8 = 2 } BenchPrec;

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
  if (!e) { fprintf(stderr, "FATAL: missing '%s'\n", name); exit(1); }
  if (e->dtype != EC_DTYPE_F32) { fprintf(stderr, "FATAL: '%s' dtype=%d\n", name, (int)e->dtype); exit(1); }
  if (out_rank) *out_rank = e->rank;
  if (out_shape) for (int i = 0; i < 5; i++) out_shape[i] = (i < e->rank) ? e->shape[i] : 0;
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
    if (prec != PREC_FP32 && rank == 4 && shape[0] >= 16) {
      uint16_t *h = (uint16_t *)malloc(ne * sizeof(uint16_t));
      for (size_t i = 0; i < ne; i++) h[i] = ec_p_f32_to_f16(src[i]);
      out->owned_data = h;
      return ec_p_weight_from_host(ctx, h, EC_DTYPE_F16, rank, shape, NULL, 0, 1.0f, &out->w);
    }
    float *cp = (float *)malloc(ne * sizeof(float));
    memcpy(cp, src, ne * sizeof(float));
    out->owned_data = cp;
    return ec_p_weight_from_host(ctx, cp, EC_DTYPE_F32, rank, shape, NULL, 0, 1.0f, &out->w);
  }
  if (prec == PREC_FP16) {
    uint16_t *h = (uint16_t *)malloc(ne * sizeof(uint16_t));
    for (size_t i = 0; i < ne; i++) h[i] = ec_p_f32_to_f16(src[i]);
    out->owned_data = h;
    return ec_p_weight_from_host(ctx, h, EC_DTYPE_F16, rank, shape, NULL, 0, 1.0f, &out->w);
  }
  if (prec == PREC_INT8) {
    int8_t *q = (int8_t *)malloc(ne);
    float *sc = (float *)malloc((size_t)N * sizeof(float));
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
    out->owned_data = q; out->owned_scale = sc;
    return ec_p_weight_from_host(ctx, q, EC_DTYPE_I8, rank, shape, sc, (size_t)N, 1.0f, &out->w);
  }
  return -1;
}

static int bind_st(ec_p_ctx_t *ctx, const ec_safetensors_t *st, const char *name,
                   BenchPrec prec, int quantize_linear, OwnedW *out) {
  int64_t sh[5] = {0}; int rk = 0;
  const float *p = must_f32(st, name, sh, &rk);
  return make_weight_f32(ctx, p, rk, sh, prec, quantize_linear, out);
}

static int cmp_double(const void *a, const void *b) {
  double da = *(const double *)a, db = *(const double *)b;
  return (da < db) ? -1 : (da > db ? 1 : 0);
}

static float *read_f32_file(const char *path, size_t n) {
  FILE *f = fopen(path, "rb");
  if (!f) { fprintf(stderr, "FATAL: open %s\n", path); exit(1); }
  float *b = (float *)malloc(n * sizeof(float));
  if (!b || fread(b, sizeof(float), n, f) != n) { fprintf(stderr, "FATAL: read %s\n", path); exit(1); }
  fclose(f);
  return b;
}

static void compare_arrays(const float *got, const float *ref, size_t n,
                           double *out_cos, double *out_mae) {
  double dot = 0.0, na = 0.0, nb = 0.0, mae = 0.0;
  for (size_t i = 0; i < n; i++) {
    double a = got[i], b = ref[i];
    dot += a * b; na += a * a; nb += b * b; mae += fabs(a - b);
  }
  *out_cos = (na > 0.0 && nb > 0.0) ? (dot / (sqrt(na) * sqrt(nb))) : 0.0;
  *out_mae = mae / (double)n;
}

typedef struct {
  ec_p_vit_block_t blk;
  OwnedW ow[12];
} YolosLayerC;

typedef struct {
  int D, MLP, n_heads, H, W, Hp, Wp, N_patch, N_det, N_tok, has_mid_pos;
  OwnedW pe_w, pe_b;
  ec_p_buf_t d_cls;     // [1, D]
  ec_p_buf_t d_det;     // [100, D]
  ec_p_buf_t d_pos;     // [N_tok, D]
  ec_p_buf_t d_mid[11]; // optional [N_tok, D]
  YolosLayerC layers[12];
  OwnedW ln_f_w, ln_f_b;
  OwnedW cls_w[3], cls_b[3];
  OwnedW box_w[3], box_b[3];
} YolosModelC;

static int yolos_load(ec_p_ctx_t *ctx, const char *st_path, int H, int W, BenchPrec prec, YolosModelC *m) {
  memset(m, 0, sizeof *m);
  ec_safetensors_t st;
  char err[256] = {0};
  if (ec_st_open(&st, st_path, err, sizeof err) != 0) { fprintf(stderr, "open %s: %s\n", st_path, err); return -1; }

  int64_t sh[5] = {0}; int rk = 0;
  must_f32(&st, "vit.embeddings.patch_embeddings.projection.weight", sh, &rk);
  m->D = (int)sh[0];
  must_f32(&st, "vit.encoder.layer.0.intermediate.dense.weight", sh, &rk);
  m->MLP = (int)sh[0];
  m->n_heads = m->D / 64;
  m->H = H; m->W = W;
  m->Hp = H / 16; m->Wp = W / 16;
  m->N_patch = m->Hp * m->Wp;
  m->N_det = 100;
  m->N_tok = 1 + m->N_patch + m->N_det;

  bind_st(ctx, &st, "vit.embeddings.patch_embeddings.projection.weight", prec, 0, &m->pe_w);
  bind_st(ctx, &st, "vit.embeddings.patch_embeddings.projection.bias",   PREC_FP32, 0, &m->pe_b);

  const float *cls = must_f32(&st, "vit.embeddings.cls_token", sh, &rk);
  const float *det = must_f32(&st, "vit.embeddings.detection_tokens", sh, &rk);
  const float *pos = must_f32(&st, "vit.embeddings.position_embeddings", sh, &rk);
  if ((int)sh[1] != m->N_tok) { fprintf(stderr, "FATAL: pos_embed len %lld != N_tok %d\n", (long long)sh[1], m->N_tok); return -1; }

  ec_p_buf_alloc(ctx, &m->d_cls, (size_t)m->D);
  ec_p_buf_upload(ctx, &m->d_cls, cls, (size_t)m->D);
  ec_p_buf_alloc(ctx, &m->d_det, (size_t)m->N_det * (size_t)m->D);
  ec_p_buf_upload(ctx, &m->d_det, det, (size_t)m->N_det * (size_t)m->D);
  ec_p_buf_alloc(ctx, &m->d_pos, (size_t)m->N_tok * (size_t)m->D);
  ec_p_buf_upload(ctx, &m->d_pos, pos, (size_t)m->N_tok * (size_t)m->D);

  if (ec_st_find(&st, "vit.encoder.mid_position_embeddings")) {
    m->has_mid_pos = 1;
    const float *mp = must_f32(&st, "vit.encoder.mid_position_embeddings", sh, &rk);
    for (int l = 0; l < 11; l++) {
      ec_p_buf_alloc(ctx, &m->d_mid[l], (size_t)m->N_tok * (size_t)m->D);
      ec_p_buf_upload(ctx, &m->d_mid[l], mp + (size_t)l * (size_t)m->N_tok * (size_t)m->D,
                      (size_t)m->N_tok * (size_t)m->D);
    }
  }

  float *qkv_w = (float *)malloc((size_t)(3 * m->D) * (size_t)m->D * sizeof(float));
  float *qkv_b = (float *)malloc((size_t)(3 * m->D) * sizeof(float));
  for (int l = 0; l < 12; l++) {
    YolosLayerC *yl = &m->layers[l];
    char k[256];
    snprintf(k, sizeof k, "vit.encoder.layer.%d.layernorm_before.weight", l); bind_st(ctx, &st, k, PREC_FP32, 0, &yl->ow[0]);
    snprintf(k, sizeof k, "vit.encoder.layer.%d.layernorm_before.bias", l);   bind_st(ctx, &st, k, PREC_FP32, 0, &yl->ow[1]);

    snprintf(k, sizeof k, "vit.encoder.layer.%d.attention.attention.query.weight", l); const float *qw = must_f32(&st, k, sh, &rk);
    snprintf(k, sizeof k, "vit.encoder.layer.%d.attention.attention.key.weight", l);   const float *kw = must_f32(&st, k, sh, &rk);
    snprintf(k, sizeof k, "vit.encoder.layer.%d.attention.attention.value.weight", l); const float *vw = must_f32(&st, k, sh, &rk);
    memcpy(qkv_w + 0u * (size_t)m->D * (size_t)m->D, qw, (size_t)m->D * (size_t)m->D * sizeof(float));
    memcpy(qkv_w + 1u * (size_t)m->D * (size_t)m->D, kw, (size_t)m->D * (size_t)m->D * sizeof(float));
    memcpy(qkv_w + 2u * (size_t)m->D * (size_t)m->D, vw, (size_t)m->D * (size_t)m->D * sizeof(float));
    int64_t sh_qkv[5] = { 3 * m->D, m->D, 0, 0, 0 };
    make_weight_f32(ctx, qkv_w, 2, sh_qkv, prec, 1, &yl->ow[2]);

    snprintf(k, sizeof k, "vit.encoder.layer.%d.attention.attention.query.bias", l); const float *qb = must_f32(&st, k, sh, &rk);
    snprintf(k, sizeof k, "vit.encoder.layer.%d.attention.attention.key.bias", l);   const float *kb = must_f32(&st, k, sh, &rk);
    snprintf(k, sizeof k, "vit.encoder.layer.%d.attention.attention.value.bias", l); const float *vb = must_f32(&st, k, sh, &rk);
    memcpy(qkv_b + 0 * m->D, qb, (size_t)m->D * sizeof(float));
    memcpy(qkv_b + 1 * m->D, kb, (size_t)m->D * sizeof(float));
    memcpy(qkv_b + 2 * m->D, vb, (size_t)m->D * sizeof(float));
    int64_t sh_qkvb[5] = { 3 * m->D, 0, 0, 0, 0 };
    make_weight_f32(ctx, qkv_b, 1, sh_qkvb, PREC_FP32, 0, &yl->ow[3]);

    snprintf(k, sizeof k, "vit.encoder.layer.%d.attention.output.dense.weight", l); bind_st(ctx, &st, k, prec, 1, &yl->ow[4]);
    snprintf(k, sizeof k, "vit.encoder.layer.%d.attention.output.dense.bias", l);   bind_st(ctx, &st, k, PREC_FP32, 0, &yl->ow[5]);
    snprintf(k, sizeof k, "vit.encoder.layer.%d.layernorm_after.weight", l);        bind_st(ctx, &st, k, PREC_FP32, 0, &yl->ow[6]);
    snprintf(k, sizeof k, "vit.encoder.layer.%d.layernorm_after.bias", l);          bind_st(ctx, &st, k, PREC_FP32, 0, &yl->ow[7]);
    snprintf(k, sizeof k, "vit.encoder.layer.%d.intermediate.dense.weight", l);     bind_st(ctx, &st, k, prec, 1, &yl->ow[8]);
    snprintf(k, sizeof k, "vit.encoder.layer.%d.intermediate.dense.bias", l);       bind_st(ctx, &st, k, PREC_FP32, 0, &yl->ow[9]);
    snprintf(k, sizeof k, "vit.encoder.layer.%d.output.dense.weight", l);           bind_st(ctx, &st, k, prec, 1, &yl->ow[10]);
    snprintf(k, sizeof k, "vit.encoder.layer.%d.output.dense.bias", l);             bind_st(ctx, &st, k, PREC_FP32, 0, &yl->ow[11]);

    yl->blk.ln1_w = yl->ow[0].w;  yl->blk.ln1_b = yl->ow[1].w;
    yl->blk.qkv_w = yl->ow[2].w;  yl->blk.qkv_b = yl->ow[3].w;
    yl->blk.proj_w = yl->ow[4].w; yl->blk.proj_b = yl->ow[5].w;
    yl->blk.ln2_w = yl->ow[6].w;  yl->blk.ln2_b = yl->ow[7].w;
    yl->blk.fc1_w = yl->ow[8].w;  yl->blk.fc1_b = yl->ow[9].w;
    yl->blk.fc2_w = yl->ow[10].w; yl->blk.fc2_b = yl->ow[11].w;
    yl->blk.dim = m->D; yl->blk.mlp_dim = m->MLP; yl->blk.n_heads = m->n_heads;
  }
  free(qkv_w); free(qkv_b);

  bind_st(ctx, &st, "vit.layernorm.weight", PREC_FP32, 0, &m->ln_f_w);
  bind_st(ctx, &st, "vit.layernorm.bias",   PREC_FP32, 0, &m->ln_f_b);

  BenchPrec head_p = (prec == PREC_FP32) ? PREC_FP32 : PREC_FP16;
  for (int i = 0; i < 3; i++) {
    char k[128];
    snprintf(k, sizeof k, "class_labels_classifier.layers.%d.weight", i); bind_st(ctx, &st, k, head_p, 1, &m->cls_w[i]);
    snprintf(k, sizeof k, "class_labels_classifier.layers.%d.bias", i);   bind_st(ctx, &st, k, PREC_FP32, 0, &m->cls_b[i]);
    snprintf(k, sizeof k, "bbox_predictor.layers.%d.weight", i);          bind_st(ctx, &st, k, head_p, 1, &m->box_w[i]);
    snprintf(k, sizeof k, "bbox_predictor.layers.%d.bias", i);            bind_st(ctx, &st, k, PREC_FP32, 0, &m->box_b[i]);
  }
  ec_st_close(&st);
  return 0;
}

static void yolos_free(YolosModelC *m) {
  owned_w_free(&m->pe_w); owned_w_free(&m->pe_b);
  ec_p_buf_free(&m->d_cls); ec_p_buf_free(&m->d_det); ec_p_buf_free(&m->d_pos);
  if (m->has_mid_pos) for (int l = 0; l < 11; l++) ec_p_buf_free(&m->d_mid[l]);
  for (int l = 0; l < 12; l++) for (int i = 0; i < 12; i++) owned_w_free(&m->layers[l].ow[i]);
  owned_w_free(&m->ln_f_w); owned_w_free(&m->ln_f_b);
  for (int i = 0; i < 3; i++) {
    owned_w_free(&m->cls_w[i]); owned_w_free(&m->cls_b[i]);
    owned_w_free(&m->box_w[i]); owned_w_free(&m->box_b[i]);
  }
}

static int yolos_forward(ec_p_ctx_t *ctx, const YolosModelC *m, const ec_p_buf_t *d_img,
                         ec_p_buf_t *d_pe, ec_p_buf_t *d_a, ec_p_buf_t *d_b,
                         ec_p_buf_t *d_h0, ec_p_buf_t *d_h1, ec_p_buf_t *d_logits, ec_p_buf_t *d_boxes) {
  const int D = m->D;
  if (ec_p_conv2d(ctx, d_img->data, &m->pe_w.w, &m->pe_b.w, d_pe->data,
                  3, m->H, m->W, D, 16, 16, 16, 16, 0, 0, 1, 1, 1, EC_P_ACT_NONE) != 0) return -1;
  // Assemble [cls(1), patches(N_patch), det(100)] into d_a
  ec_p_buf_t v_cls = { d_a->data, (size_t)D, ctx->dev, 0, NULL };
  ec_p_buf_t v_det = { d_a->data + (size_t)(1 + m->N_patch) * (size_t)D, (size_t)m->N_det * (size_t)D, ctx->dev, 0, NULL };
  if (ec_p_buf_copy(ctx, &v_cls, &m->d_cls, (size_t)D) != 0) return -1;
  if (ec_p_chw_to_hwc(ctx, d_pe->data, d_a->data + (size_t)D, D, m->Hp, m->Wp) != 0) return -1;
  if (ec_p_buf_copy(ctx, &v_det, &m->d_det, (size_t)m->N_det * (size_t)D) != 0) return -1;
  if (ec_p_add(ctx, d_a->data, m->d_pos.data, d_a->data, (size_t)m->N_tok * (size_t)D) != 0) return -1;

  for (int l = 0; l < 12; l++) {
    const float *in_p = (l & 1) ? d_b->data : d_a->data;
    float *out_p      = (l & 1) ? d_a->data : d_b->data;
    if (ec_p_vit_block_forward(ctx, &m->layers[l].blk, in_p, out_p, 1, m->N_tok) != 0) return -1;
    if (m->has_mid_pos && l < 11) {
      if (ec_p_add(ctx, out_p, m->d_mid[l].data, out_p, (size_t)m->N_tok * (size_t)D) != 0) return -1;
    }
  }
  // Final LN on last 100 detection tokens only! (saves 95% of final LN work, bit-exact!)
  const float *det_in = d_a->data + (size_t)(m->N_tok - m->N_det) * (size_t)D;
  if (ec_p_layernorm(ctx, det_in, &m->ln_f_w.w, &m->ln_f_b.w, d_b->data, m->N_det, D, 1e-6f) != 0) return -1;

  // Class head (3-layer ReLU MLP)
  if (ec_p_linear(ctx, d_b->data,  &m->cls_w[0].w, &m->cls_b[0].w, NULL, d_h0->data, m->N_det, D, D, EC_P_ACT_RELU) != 0) return -1;
  if (ec_p_linear(ctx, d_h0->data, &m->cls_w[1].w, &m->cls_b[1].w, NULL, d_h1->data, m->N_det, D, D, EC_P_ACT_RELU) != 0) return -1;
  if (ec_p_linear(ctx, d_h1->data, &m->cls_w[2].w, &m->cls_b[2].w, NULL, d_logits->data, m->N_det, 92, D, EC_P_ACT_NONE) != 0) return -1;

  // Bbox head (3-layer ReLU MLP + Sigmoid)
  if (ec_p_linear(ctx, d_b->data,  &m->box_w[0].w, &m->box_b[0].w, NULL, d_h0->data, m->N_det, D, D, EC_P_ACT_RELU) != 0) return -1;
  if (ec_p_linear(ctx, d_h0->data, &m->box_w[1].w, &m->box_b[1].w, NULL, d_h1->data, m->N_det, D, D, EC_P_ACT_RELU) != 0) return -1;
  if (ec_p_linear(ctx, d_h1->data, &m->box_w[2].w, &m->box_b[2].w, NULL, d_boxes->data, m->N_det, 4, D, EC_P_ACT_SIGMOID) != 0) return -1;
  return 0;
}

static void run_yolos_bench(const char *tag, const char *st_path, const char *img_path,
                            const char *logits_ref_path, const char *boxes_ref_path,
                            int H, int W, BenchPrec prec, int n_warm, int n_runs) {
  ec_p_ctx_t ctx;
  ec_p_ctx_init(&ctx, EC_P_DEV_CUDA);
  ec_p_ctx_set_tier(&ctx, prec == PREC_FP32 ? EC_P_TIER_EXACT : EC_P_TIER_FAST);
  ec_p_arena_reserve(&ctx, 64u * 1024u * 1024u);

  YolosModelC m;
  if (yolos_load(&ctx, st_path, H, W, prec, &m) != 0) exit(1);

  float *h_img = read_f32_file(img_path, 3u * (size_t)H * (size_t)W);
  ec_p_buf_t d_img, d_pe, d_a, d_b, d_h0, d_h1, d_logits, d_boxes;
  ec_p_buf_alloc(&ctx, &d_img, 3u * (size_t)H * (size_t)W);
  ec_p_buf_upload(&ctx, &d_img, h_img, 3u * (size_t)H * (size_t)W);
  ec_p_buf_alloc(&ctx, &d_pe, (size_t)m.D * (size_t)m.N_patch);
  ec_p_buf_alloc(&ctx, &d_a, (size_t)m.N_tok * (size_t)m.D);
  ec_p_buf_alloc(&ctx, &d_b, (size_t)m.N_tok * (size_t)m.D);
  ec_p_buf_alloc(&ctx, &d_h0, (size_t)m.N_det * (size_t)m.D);
  ec_p_buf_alloc(&ctx, &d_h1, (size_t)m.N_det * (size_t)m.D);
  ec_p_buf_alloc(&ctx, &d_logits, (size_t)m.N_det * 92u);
  ec_p_buf_alloc(&ctx, &d_boxes,  (size_t)m.N_det * 4u);

  if (yolos_forward(&ctx, &m, &d_img, &d_pe, &d_a, &d_b, &d_h0, &d_h1, &d_logits, &d_boxes) != 0) exit(1);
  ec_p_ctx_sync(&ctx);

  float got_l[100 * 92], got_b[100 * 4];
  ec_p_buf_download(&ctx, got_l, &d_logits, 100u * 92u);
  ec_p_buf_download(&ctx, got_b, &d_boxes,  100u * 4u);
  float *ref_l = read_f32_file(logits_ref_path, 100u * 92u);
  float *ref_b = read_f32_file(boxes_ref_path,  100u * 4u);

  double l_cos = 0, l_mae = 0, b_cos = 0, b_mae = 0;
  compare_arrays(got_l, ref_l, 100u * 92u, &l_cos, &l_mae);
  compare_arrays(got_b, ref_b, 100u * 4u,  &b_cos, &b_mae);

  // Count matched high-confidence (>0.85) COCO detections and average box IoU vs PyTorch FP32!
  int n_ref_det = 0, n_match = 0;
  double iou_sum = 0.0;
  for (int q = 0; q < 100; q++) {
    // softmax over 92 classes (last class 91 = no-object)
    float rmx = ref_l[q * 92], gmx = got_l[q * 92];
    for (int c = 1; c < 92; c++) { if (ref_l[q*92+c] > rmx) rmx = ref_l[q*92+c]; if (got_l[q*92+c] > gmx) gmx = got_l[q*92+c]; }
    double rsum = 0.0, gsum = 0.0;
    for (int c = 0; c < 92; c++) { rsum += exp(ref_l[q*92+c] - rmx); gsum += exp(got_l[q*92+c] - gmx); }
    int rc = 0, gc = 0; double rp = 0.0, gp = 0.0;
    for (int c = 0; c < 91; c++) {
      double p1 = exp(ref_l[q*92+c] - rmx) / rsum; if (p1 > rp) { rp = p1; rc = c; }
      double p2 = exp(got_l[q*92+c] - gmx) / gsum; if (p2 > gp) { gp = p2; gc = c; }
    }
    if (rp >= 0.85) {
      n_ref_det++;
      if (gc == rc && gp >= 0.5) n_match++;
      float rb[4] = { ref_b[q*4]-0.5f*ref_b[q*4+2], ref_b[q*4+1]-0.5f*ref_b[q*4+3], ref_b[q*4]+0.5f*ref_b[q*4+2], ref_b[q*4+1]+0.5f*ref_b[q*4+3] };
      float gb[4] = { got_b[q*4]-0.5f*got_b[q*4+2], got_b[q*4+1]-0.5f*got_b[q*4+3], got_b[q*4]+0.5f*got_b[q*4+2], got_b[q*4+1]+0.5f*got_b[q*4+3] };
      iou_sum += ec_p_box_iou(rb, gb);
    }
  }

  ec_p_graph_t g = {0};
  if (prec != PREC_FP32) {
    if (ec_p_graph_begin(&ctx) == 0 &&
        yolos_forward(&ctx, &m, &d_img, &d_pe, &d_a, &d_b, &d_h0, &d_h1, &d_logits, &d_boxes) == 0) {
      ec_p_graph_end(&ctx, &g);
    }
  }
  double *ts = (double *)malloc((size_t)n_runs * sizeof(double));
  for (int i = 0; i < n_warm; i++) {
    if (g.valid) ec_p_graph_replay(&ctx, &g);
    else yolos_forward(&ctx, &m, &d_img, &d_pe, &d_a, &d_b, &d_h0, &d_h1, &d_logits, &d_boxes);
  }
  ec_p_ctx_sync(&ctx);
  for (int i = 0; i < n_runs; i++) {
    double t0 = ec_p_now_ms();
    if (g.valid) ec_p_graph_replay(&ctx, &g);
    else yolos_forward(&ctx, &m, &d_img, &d_pe, &d_a, &d_b, &d_h0, &d_h1, &d_logits, &d_boxes);
    ec_p_ctx_sync(&ctx);
    ts[i] = ec_p_now_ms() - t0;
  }
  qsort(ts, (size_t)n_runs, sizeof(double), cmp_double);
  double med = ts[n_runs / 2];

  printf("RESULT model=%s prec=%s graph=%d ms=%.3f fps=%.1f logits_cos=%.6f box_cos=%.6f det_match=%d/%d mean_iou=%.5f\n",
         tag, prec_name(prec), g.valid, med, 1000.0 / med, l_cos, b_cos, n_match, n_ref_det,
         n_ref_det > 0 ? (iou_sum / n_ref_det) : 1.0);
  fflush(stdout);

  free(ts); free(h_img); free(ref_l); free(ref_b);
  ec_p_graph_free(&g);
  ec_p_buf_free(&d_img); ec_p_buf_free(&d_pe); ec_p_buf_free(&d_a); ec_p_buf_free(&d_b);
  ec_p_buf_free(&d_h0); ec_p_buf_free(&d_h1); ec_p_buf_free(&d_logits); ec_p_buf_free(&d_boxes);
  yolos_free(&m);
  ec_p_ctx_free(&ctx);
}

int main(void) {
  run_yolos_bench("yolos_small_512x864",
                  "/mnt/storage/models/vision/yolos-small/model.safetensors",
                  "/var/tmp/vision-bench-vs-pytorch/img_yolos_small_512x864.f32",
                  "/var/tmp/vision-bench-vs-pytorch/yolos-small_logits_fp32.f32",
                  "/var/tmp/vision-bench-vs-pytorch/yolos-small_boxes_fp32.f32",
                  512, 864, PREC_FP32, 2, 10);
  run_yolos_bench("yolos_small_512x864",
                  "/mnt/storage/models/vision/yolos-small/model.safetensors",
                  "/var/tmp/vision-bench-vs-pytorch/img_yolos_small_512x864.f32",
                  "/var/tmp/vision-bench-vs-pytorch/yolos-small_logits_fp32.f32",
                  "/var/tmp/vision-bench-vs-pytorch/yolos-small_boxes_fp32.f32",
                  512, 864, PREC_FP16, 10, 50);
  run_yolos_bench("yolos_small_512x864",
                  "/mnt/storage/models/vision/yolos-small/model.safetensors",
                  "/var/tmp/vision-bench-vs-pytorch/img_yolos_small_512x864.f32",
                  "/var/tmp/vision-bench-vs-pytorch/yolos-small_logits_fp32.f32",
                  "/var/tmp/vision-bench-vs-pytorch/yolos-small_boxes_fp32.f32",
                  512, 864, PREC_INT8, 10, 50);

  run_yolos_bench("yolos_tiny_800x1328",
                  "/mnt/storage/models/vision/yolos-tiny/model.safetensors",
                  "/var/tmp/vision-bench-vs-pytorch/img_yolos_tiny_800x1328.f32",
                  "/var/tmp/vision-bench-vs-pytorch/yolos-tiny_logits_fp32.f32",
                  "/var/tmp/vision-bench-vs-pytorch/yolos-tiny_boxes_fp32.f32",
                  800, 1328, PREC_FP32, 2, 10);
  run_yolos_bench("yolos_tiny_800x1328",
                  "/mnt/storage/models/vision/yolos-tiny/model.safetensors",
                  "/var/tmp/vision-bench-vs-pytorch/img_yolos_tiny_800x1328.f32",
                  "/var/tmp/vision-bench-vs-pytorch/yolos-tiny_logits_fp32.f32",
                  "/var/tmp/vision-bench-vs-pytorch/yolos-tiny_boxes_fp32.f32",
                  800, 1328, PREC_FP16, 10, 50);
  run_yolos_bench("yolos_tiny_800x1328",
                  "/mnt/storage/models/vision/yolos-tiny/model.safetensors",
                  "/var/tmp/vision-bench-vs-pytorch/img_yolos_tiny_800x1328.f32",
                  "/var/tmp/vision-bench-vs-pytorch/yolos-tiny_logits_fp32.f32",
                  "/var/tmp/vision-bench-vs-pytorch/yolos-tiny_boxes_fp32.f32",
                  800, 1328, PREC_INT8, 10, 50);
  return 0;
}
