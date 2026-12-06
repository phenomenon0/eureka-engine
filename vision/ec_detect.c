// ec_detect.c — Unified RT-DETR/RF-DETR/D-FINE, Grounding-DINO/OWL-v2, YOLOv11/12 & Depth Anything V2/V3
// Built 100% on shared ec_perception primitives (zero duplicated math, zero external ML libs).

#include "ec_detect.h"
#include "ec_sam3.h" // for shared ec_sam3_tokenize_text

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DET_MAX_VIT  8
#define DET_MAX_DEC  6
#define DET_MAX_PHR 16

struct ec_detect_model {
  ec_p_ctx_t      *ctx;
  ec_safetensors_t st;
  ec_detect_cfg_t  cfg;

  // Shared ViT Backbone + SimpleFPN (RF-DETR, Grounding-DINO, OWL-v2, Depth Anything V2/V3)
  int               has_vit;
  ec_p_weight_t     patch_w, patch_b, pos_embed;
  ec_p_vit_block_t  vit[DET_MAX_VIT];
  int               n_vit;
  ec_p_simple_fpn_t fpn;
  int               has_fpn;

  // Shared Conv Backbone stages (RT-DETR, D-FINE, YOLOv11, YOLOv12)
  ec_p_weight_t stem_w, stem_b, stem_gn_w, stem_gn_b; // stride 2 -> 1/2
  ec_p_weight_t s2_w, s2_b, s2_gn_w, s2_gn_b;         // stride 2 -> 1/4
  ec_p_weight_t s3_w, s3_b, s3_gn_w, s3_gn_b;         // stride 2 -> 1/8 (P3)
  ec_p_weight_t s4_w, s4_b, s4_gn_w, s4_gn_b;         // stride 2 -> 1/16 (P4)
  ec_p_weight_t s5_w, s5_b, s5_gn_w, s5_gn_b;         // stride 2 -> 1/32 (P5)

  // RT-DETR / RF-DETR / D-FINE / Grounding-DINO / OWL-v2 Shared Neck, Query Selection & Decoder
  ec_p_bifpn_layer_t        bifpn;
  int                       has_bifpn;
  ec_p_weight_t             enc_cls_w, enc_cls_b;     // IoU-aware encoder scoring
  ec_p_weight_t             enc_box_w, enc_box_b;     // encoder box prior [4, D]
  ec_p_detr_decoder_layer_t dec[DET_MAX_DEC];
  ec_p_weight_t             cls_w, cls_b;             // [C, D] or [D, D] contrastive proj
  ec_p_weight_t             box_fc1_w, box_fc1_b;     // [D, D]
  ec_p_weight_t             box_fc2_w, box_fc2_b;     // [4, D] or [4*reg_max, D] for D-FINE FDR

  // Open-Vocab Text Encoder (Grounding-DINO / OWL-v2)
  ec_p_weight_t txt_emb, txt_q_w, txt_q_b, txt_k_w, txt_k_b, txt_v_w, txt_v_b, txt_o_w, txt_o_b;
  ec_p_weight_t txt_ln_w, txt_ln_b, txt_proj_w, txt_proj_b;
  ec_p_weight_t fus_q_w, fus_q_b, fus_k_w, fus_k_b, fus_v_w, fus_v_b, fus_o_w, fus_o_b;
  ec_p_weight_t fus_ln_w, fus_ln_b;

  // YOLOv11 / YOLOv12 / YOLOv11-Pose / YOLOv11-OBB Backbone C3k2 + SPPF + C2PSA + CSP-PAN + DFL Head
  ec_p_c3k2_t   y_c3[3];     // backbone P3, P4, P5 C3k2
  ec_p_weight_t y_sppf_w, y_sppf_b; // [D, 4*D, 1, 1]
  ec_p_c3k2_t   y_pan[4];    // td4, td3, bu4, bu5
  ec_p_weight_t y_dn3_w, y_dn3_b, y_dn4_w, y_dn4_b; // bottom-up stride-2 convs
  ec_p_weight_t y_box1_w[3], y_box1_b[3], y_box2_w[3], y_box2_b[3]; // -> 4*reg_max
  ec_p_weight_t y_cls1_w[3], y_cls1_b[3], y_cls2_w[3], y_cls2_b[3]; // -> num_classes
  ec_p_weight_t y_kpt1_w[3], y_kpt1_b[3], y_kpt2_w[3], y_kpt2_b[3]; // -> num_kpts*3 (YOLOv11-Pose)
  ec_p_weight_t y_ang1_w[3], y_ang1_b[3], y_ang2_w[3], y_ang2_b[3]; // -> 1 angle (YOLOv11-OBB)

  // Depth Anything V2 / V3 DPT Head (Reassemble + RefineNet + Depth + V3 Confidence)
  ec_p_weight_t dpt_re_w[4], dpt_re_b[4];   // reassemble 4 taps (up2x, 1x1, dn2x, dn4x)
  ec_p_weight_t dpt_ref_w[3], dpt_ref_b[3]; // RefineNet 3x3 fusion convs
  ec_p_weight_t dpt_out_w[3], dpt_out_b[3]; // RefineNet 1x1 out proj
  ec_p_weight_t dpt_h1_w, dpt_h1_b, dpt_h2_w, dpt_h2_b;
  ec_p_weight_t dpt_c1_w, dpt_c1_b, dpt_c2_w, dpt_c2_b; // V3 confidence head
};

static void det_set_err(char *err, size_t cap, const char *msg) {
  if (err && cap > 0) snprintf(err, cap, "%s", msg);
}

static int bind_vit_blocks(ec_p_ctx_t *ctx, const ec_safetensors_t *st, const char *pfx,
                           int dim, int n_heads, int win, ec_p_vit_block_t *out, int max_n) {
  int cnt = 0;
  for (int i = 0; i < max_n; i++) {
    char k[224];
    snprintf(k, sizeof k, "%s%d.qkv.weight", pfx, i);
    if (!ec_st_find(st, k)) break;
    ec_p_vit_block_t *b = &out[i];
    b->dim = dim; b->n_heads = n_heads; b->use_rope_2d = 1; b->rope_theta = 10000.0f;
    b->window_size = ((i % 2) == 0) ? win : 0;
    snprintf(k, sizeof k, "%s%d.ln1.weight",  pfx, i); ec_p_weight_bind(ctx, st, k, &b->ln1_w, 0);
    snprintf(k, sizeof k, "%s%d.ln1.bias",    pfx, i); ec_p_weight_bind(ctx, st, k, &b->ln1_b, 1);
    snprintf(k, sizeof k, "%s%d.qkv.weight",  pfx, i); ec_p_weight_bind(ctx, st, k, &b->qkv_w, 0);
    snprintf(k, sizeof k, "%s%d.qkv.bias",    pfx, i); ec_p_weight_bind(ctx, st, k, &b->qkv_b, 1);
    snprintf(k, sizeof k, "%s%d.proj.weight", pfx, i); ec_p_weight_bind(ctx, st, k, &b->proj_w, 0);
    snprintf(k, sizeof k, "%s%d.proj.bias",   pfx, i); ec_p_weight_bind(ctx, st, k, &b->proj_b, 1);
    snprintf(k, sizeof k, "%s%d.ln2.weight",  pfx, i); ec_p_weight_bind(ctx, st, k, &b->ln2_w, 0);
    snprintf(k, sizeof k, "%s%d.ln2.bias",    pfx, i); ec_p_weight_bind(ctx, st, k, &b->ln2_b, 1);
    snprintf(k, sizeof k, "%s%d.fc1.weight",  pfx, i); ec_p_weight_bind(ctx, st, k, &b->fc1_w, 0);
    snprintf(k, sizeof k, "%s%d.fc1.bias",    pfx, i); ec_p_weight_bind(ctx, st, k, &b->fc1_b, 1);
    snprintf(k, sizeof k, "%s%d.fc2.weight",  pfx, i); ec_p_weight_bind(ctx, st, k, &b->fc2_w, 0);
    snprintf(k, sizeof k, "%s%d.fc2.bias",    pfx, i); ec_p_weight_bind(ctx, st, k, &b->fc2_b, 1);
    b->mlp_dim = (int)b->fc1_w.shape[0];
    cnt++;
  }
  return cnt;
}

static int bind_simple_fpn(ec_p_ctx_t *ctx, const ec_safetensors_t *st, const char *pfx,
                           int C_in, int C_out, ec_p_simple_fpn_t *fpn) {
  char k[224];
  fpn->C_in = C_in; fpn->C_out = C_out; fpn->gn_groups = (C_out % 4 == 0) ? 4 : 1;
  snprintf(k, sizeof k, "%sup.weight",     pfx); if (ec_p_weight_bind(ctx, st, k, &fpn->up_w, 0)) return -1;
  snprintf(k, sizeof k, "%sup.bias",       pfx); ec_p_weight_bind(ctx, st, k, &fpn->up_b, 1);
  snprintf(k, sizeof k, "%sup_gn.weight",  pfx); ec_p_weight_bind(ctx, st, k, &fpn->up_gn_w, 1);
  snprintf(k, sizeof k, "%sup_gn.bias",    pfx); ec_p_weight_bind(ctx, st, k, &fpn->up_gn_b, 1);
  snprintf(k, sizeof k, "%smid.weight",    pfx); if (ec_p_weight_bind(ctx, st, k, &fpn->mid_w, 0)) return -1;
  snprintf(k, sizeof k, "%smid.bias",      pfx); ec_p_weight_bind(ctx, st, k, &fpn->mid_b, 1);
  snprintf(k, sizeof k, "%smid_gn.weight", pfx); ec_p_weight_bind(ctx, st, k, &fpn->mid_gn_w, 1);
  snprintf(k, sizeof k, "%smid_gn.bias",   pfx); ec_p_weight_bind(ctx, st, k, &fpn->mid_gn_b, 1);
  snprintf(k, sizeof k, "%sdn.weight",     pfx); if (ec_p_weight_bind(ctx, st, k, &fpn->dn_w, 0)) return -1;
  snprintf(k, sizeof k, "%sdn.bias",       pfx); ec_p_weight_bind(ctx, st, k, &fpn->dn_b, 1);
  snprintf(k, sizeof k, "%sdn_gn.weight",  pfx); ec_p_weight_bind(ctx, st, k, &fpn->dn_gn_w, 1);
  snprintf(k, sizeof k, "%sdn_gn.bias",    pfx); ec_p_weight_bind(ctx, st, k, &fpn->dn_gn_b, 1);
  return 0;
}

static int bind_bifpn(ec_p_ctx_t *ctx, const ec_safetensors_t *st, const char *pfx, int C, ec_p_bifpn_layer_t *bf) {
  char k[224];
  bf->C = C; bf->gn_groups = (C % 4 == 0) ? 4 : 1;
  bf->td_w[0][0] = 0.5f; bf->td_w[0][1] = 0.5f;
  bf->td_w[1][0] = 0.5f; bf->td_w[1][1] = 0.5f;
  bf->bu_w[0][0] = 0.34f; bf->bu_w[0][1] = 0.33f; bf->bu_w[0][2] = 0.33f;
  bf->bu_w[1][0] = 0.5f; bf->bu_w[1][1] = 0.5f;
  for (int i = 0; i < 4; i++) {
    snprintf(k, sizeof k, "%sdw%d.weight", pfx, i); if (ec_p_weight_bind(ctx, st, k, &bf->dw_w[i], 0)) return -1;
    snprintf(k, sizeof k, "%sdw%d.bias",   pfx, i); ec_p_weight_bind(ctx, st, k, &bf->dw_b[i], 1);
    snprintf(k, sizeof k, "%spw%d.weight", pfx, i); if (ec_p_weight_bind(ctx, st, k, &bf->pw_w[i], 0)) return -1;
    snprintf(k, sizeof k, "%spw%d.bias",   pfx, i); ec_p_weight_bind(ctx, st, k, &bf->pw_b[i], 1);
    snprintf(k, sizeof k, "%sgn%d.weight", pfx, i); ec_p_weight_bind(ctx, st, k, &bf->gn_w[i], 1);
    snprintf(k, sizeof k, "%sgn%d.bias",   pfx, i); ec_p_weight_bind(ctx, st, k, &bf->gn_b[i], 1);
  }
  return 0;
}

static int bind_c3k2(ec_p_ctx_t *ctx, const ec_safetensors_t *st, const char *pfx, ec_p_c3k2_t *c3) {
  char k[224];
  snprintf(k, sizeof k, "%scv1.weight", pfx); if (ec_p_weight_bind(ctx, st, k, &c3->cv1_w, 0)) return -1;
  snprintf(k, sizeof k, "%scv1.bias",   pfx); ec_p_weight_bind(ctx, st, k, &c3->cv1_b, 1);
  snprintf(k, sizeof k, "%sb1.weight",  pfx); if (ec_p_weight_bind(ctx, st, k, &c3->b1_w, 0)) return -1;
  snprintf(k, sizeof k, "%sb1.bias",    pfx); ec_p_weight_bind(ctx, st, k, &c3->b1_b, 1);
  snprintf(k, sizeof k, "%sb2.weight",  pfx); if (ec_p_weight_bind(ctx, st, k, &c3->b2_w, 0)) return -1;
  snprintf(k, sizeof k, "%sb2.bias",    pfx); ec_p_weight_bind(ctx, st, k, &c3->b2_b, 1);
  snprintf(k, sizeof k, "%scv2.weight", pfx); if (ec_p_weight_bind(ctx, st, k, &c3->cv2_w, 0)) return -1;
  snprintf(k, sizeof k, "%scv2.bias",   pfx); ec_p_weight_bind(ctx, st, k, &c3->cv2_b, 1);
  c3->C_in  = (int)c3->cv1_w.shape[1];
  c3->C_h   = (int)(c3->cv1_w.shape[0] / 2);
  c3->C_out = (int)c3->cv2_w.shape[0];
  return 0;
}

static int bind_detr_dec(ec_p_ctx_t *ctx, const ec_safetensors_t *st, const char *pfx,
                         int dim, int n_heads, ec_p_detr_decoder_layer_t *out, int max_n) {
  int cnt = 0;
  for (int i = 0; i < max_n; i++) {
    char k[224];
    snprintf(k, sizeof k, "%s%d.sa_q.weight", pfx, i);
    if (!ec_st_find(st, k)) break;
    ec_p_detr_decoder_layer_t *dl = &out[i];
    dl->dim = dim; dl->n_heads = n_heads;
    snprintf(k, sizeof k, "%s%d.sa_q.weight", pfx, i); ec_p_weight_bind(ctx, st, k, &dl->sa_q_w, 0);
    snprintf(k, sizeof k, "%s%d.sa_q.bias",   pfx, i); ec_p_weight_bind(ctx, st, k, &dl->sa_q_b, 1);
    snprintf(k, sizeof k, "%s%d.sa_k.weight", pfx, i); ec_p_weight_bind(ctx, st, k, &dl->sa_k_w, 0);
    snprintf(k, sizeof k, "%s%d.sa_k.bias",   pfx, i); ec_p_weight_bind(ctx, st, k, &dl->sa_k_b, 1);
    snprintf(k, sizeof k, "%s%d.sa_v.weight", pfx, i); ec_p_weight_bind(ctx, st, k, &dl->sa_v_w, 0);
    snprintf(k, sizeof k, "%s%d.sa_v.bias",   pfx, i); ec_p_weight_bind(ctx, st, k, &dl->sa_v_b, 1);
    snprintf(k, sizeof k, "%s%d.sa_o.weight", pfx, i); ec_p_weight_bind(ctx, st, k, &dl->sa_o_w, 0);
    snprintf(k, sizeof k, "%s%d.sa_o.bias",   pfx, i); ec_p_weight_bind(ctx, st, k, &dl->sa_o_b, 1);
    snprintf(k, sizeof k, "%s%d.ln1.weight",  pfx, i); ec_p_weight_bind(ctx, st, k, &dl->ln1_w, 1);
    snprintf(k, sizeof k, "%s%d.ln1.bias",    pfx, i); ec_p_weight_bind(ctx, st, k, &dl->ln1_b, 1);

    snprintf(k, sizeof k, "%s%d.tx_q.weight", pfx, i);
    if (ec_st_find(st, k)) {
      dl->has_text_cross = 1;
      ec_p_weight_bind(ctx, st, k, &dl->tx_q_w, 0);
      snprintf(k, sizeof k, "%s%d.tx_q.bias",   pfx, i); ec_p_weight_bind(ctx, st, k, &dl->tx_q_b, 1);
      snprintf(k, sizeof k, "%s%d.tx_k.weight", pfx, i); ec_p_weight_bind(ctx, st, k, &dl->tx_k_w, 0);
      snprintf(k, sizeof k, "%s%d.tx_k.bias",   pfx, i); ec_p_weight_bind(ctx, st, k, &dl->tx_k_b, 1);
      snprintf(k, sizeof k, "%s%d.tx_v.weight", pfx, i); ec_p_weight_bind(ctx, st, k, &dl->tx_v_w, 0);
      snprintf(k, sizeof k, "%s%d.tx_v.bias",   pfx, i); ec_p_weight_bind(ctx, st, k, &dl->tx_v_b, 1);
      snprintf(k, sizeof k, "%s%d.tx_o.weight", pfx, i); ec_p_weight_bind(ctx, st, k, &dl->tx_o_w, 0);
      snprintf(k, sizeof k, "%s%d.tx_o.bias",   pfx, i); ec_p_weight_bind(ctx, st, k, &dl->tx_o_b, 1);
      snprintf(k, sizeof k, "%s%d.ln_tx.weight",pfx, i); ec_p_weight_bind(ctx, st, k, &dl->ln_tx_w, 1);
      snprintf(k, sizeof k, "%s%d.ln_tx.bias",  pfx, i); ec_p_weight_bind(ctx, st, k, &dl->ln_tx_b, 1);
    }

    dl->use_deformable = 1;
    dl->deform.dim = dim; dl->deform.n_heads = n_heads; dl->deform.n_levels = 3;
    snprintf(k, sizeof k, "%s%d.deform.offset.weight", pfx, i); ec_p_weight_bind(ctx, st, k, &dl->deform.offset_w, 0);
    dl->deform.n_pts = (int)(dl->deform.offset_w.shape[0] / (n_heads * 3 * 2));
    if (dl->deform.n_pts <= 0) dl->deform.n_pts = 2;
    snprintf(k, sizeof k, "%s%d.deform.offset.bias", pfx, i); ec_p_weight_bind(ctx, st, k, &dl->deform.offset_b, 1);
    snprintf(k, sizeof k, "%s%d.deform.attn.weight", pfx, i); ec_p_weight_bind(ctx, st, k, &dl->deform.attn_w, 0);
    snprintf(k, sizeof k, "%s%d.deform.attn.bias",   pfx, i); ec_p_weight_bind(ctx, st, k, &dl->deform.attn_b, 1);
    snprintf(k, sizeof k, "%s%d.deform.val.weight",  pfx, i); ec_p_weight_bind(ctx, st, k, &dl->deform.val_w, 0);
    snprintf(k, sizeof k, "%s%d.deform.val.bias",    pfx, i); ec_p_weight_bind(ctx, st, k, &dl->deform.val_b, 1);
    snprintf(k, sizeof k, "%s%d.deform.out.weight",  pfx, i); ec_p_weight_bind(ctx, st, k, &dl->deform.out_w, 0);
    snprintf(k, sizeof k, "%s%d.deform.out.bias",    pfx, i); ec_p_weight_bind(ctx, st, k, &dl->deform.out_b, 1);
    snprintf(k, sizeof k, "%s%d.ln2.weight", pfx, i); ec_p_weight_bind(ctx, st, k, &dl->ln2_w, 1);
    snprintf(k, sizeof k, "%s%d.ln2.bias",   pfx, i); ec_p_weight_bind(ctx, st, k, &dl->ln2_b, 1);
    snprintf(k, sizeof k, "%s%d.fc1.weight", pfx, i); ec_p_weight_bind(ctx, st, k, &dl->fc1_w, 0);
    snprintf(k, sizeof k, "%s%d.fc1.bias",   pfx, i); ec_p_weight_bind(ctx, st, k, &dl->fc1_b, 1);
    snprintf(k, sizeof k, "%s%d.fc2.weight", pfx, i); ec_p_weight_bind(ctx, st, k, &dl->fc2_w, 0);
    snprintf(k, sizeof k, "%s%d.fc2.bias",   pfx, i); ec_p_weight_bind(ctx, st, k, &dl->fc2_b, 1);
    snprintf(k, sizeof k, "%s%d.ln3.weight", pfx, i); ec_p_weight_bind(ctx, st, k, &dl->ln3_w, 1);
    snprintf(k, sizeof k, "%s%d.ln3.bias",   pfx, i); ec_p_weight_bind(ctx, st, k, &dl->ln3_b, 1);
    dl->ffn_dim = (int)dl->fc1_w.shape[0];
    cnt++;
  }
  return cnt;
}

static const char *arch_prefix(ec_p_arch_t a) {
  switch (a) {
    case EC_P_ARCH_RTDETR:            return "rtdetr.";
    case EC_P_ARCH_RFDETR:            return "rfdetr.";
    case EC_P_ARCH_DFINE:             return "dfine.";
    case EC_P_ARCH_GROUNDING_DINO:    return "grounding_dino.";
    case EC_P_ARCH_OWLV2:             return "owlv2.";
    case EC_P_ARCH_YOLOV11:           return "yolo11.";
    case EC_P_ARCH_YOLOV12:           return "yolo12.";
    case EC_P_ARCH_YOLOV11_POSE:      return "yolo11_pose.";
    case EC_P_ARCH_YOLOV11_OBB:       return "yolo11_obb.";
    case EC_P_ARCH_DEPTH_ANYTHING_V2: return "depth_head.";
    case EC_P_ARCH_DEPTH_ANYTHING_V3: return "depth_head.";
    default:                          return "";
  }
}

// ---------------------------------------------------------------------------
// 1. Unified Loader Across All 4 Detection & Depth Paradigm Families
// ---------------------------------------------------------------------------

int ec_detect_load(
    ec_p_ctx_t *ctx, const char *safetensors_path, ec_detect_model_t **out_model,
    char *err, size_t err_cap) {
  if (!ctx || !safetensors_path || !out_model) return -1;
  *out_model = NULL;
  ec_detect_model_t *m = (ec_detect_model_t *)calloc(1, sizeof *m);
  if (!m) { det_set_err(err, err_cap, "detect: OOM"); return -1; }
  m->ctx = ctx;

  if (ec_st_open(&m->st, safetensors_path, err, err_cap) != 0) { free(m); return -1; }
  ec_p_arch_t a = ec_p_probe_safetensors(&m->st);
  if (a == EC_P_ARCH_UNKNOWN || a == EC_P_ARCH_SAM3 || a == EC_P_ARCH_SAM2) {
    det_set_err(err, err_cap, "detect: unsupported or non-detector safetensors archive");
    ec_detect_free(m);
    return -1;
  }
  m->cfg.arch = a;
  const char *px = arch_prefix(a);
  char k[96];

  // A. RT-DETR / RF-DETR / D-FINE
  if (a == EC_P_ARCH_RTDETR || a == EC_P_ARCH_RFDETR || a == EC_P_ARCH_DFINE) {
    m->cfg.img_size = 64;
    m->cfg.num_queries = 8;
    snprintf(k, sizeof k, "%spatch_embed.weight", px);
    if (ec_st_find(&m->st, k)) {
      m->has_vit = 1;
      ec_p_weight_bind(ctx, &m->st, k, &m->patch_w, 0);
      m->cfg.dim = (int)m->patch_w.shape[0];
      m->cfg.patch_size = (int)m->patch_w.shape[2];
      snprintf(k, sizeof k, "%spatch_embed.bias", px); ec_p_weight_bind(ctx, &m->st, k, &m->patch_b, 1);
      snprintf(k, sizeof k, "%spos_embed", px);        ec_p_weight_bind(ctx, &m->st, k, &m->pos_embed, 0);
      int g = (int)lrintf(sqrtf((float)m->pos_embed.shape[0]));
      if (g > 0) m->cfg.img_size = g * m->cfg.patch_size;
      snprintf(k, sizeof k, "%sblocks.", px);
      m->n_vit = bind_vit_blocks(ctx, &m->st, k, m->cfg.dim, 2, 4, m->vit, DET_MAX_VIT);
      snprintf(k, sizeof k, "%sfpn.", px);
      m->has_fpn = (bind_simple_fpn(ctx, &m->st, k, m->cfg.dim, m->cfg.dim, &m->fpn) == 0);
    } else {
      // Conv stem + P3/P4/P5 stages + AIFI on P5
      snprintf(k, sizeof k, "%sstem.weight", px); if (ec_p_weight_bind(ctx, &m->st, k, &m->stem_w, 0)) { ec_detect_free(m); return -1; }
      m->cfg.dim = (int)m->stem_w.shape[0];
      snprintf(k, sizeof k, "%sstem.bias", px);    ec_p_weight_bind(ctx, &m->st, k, &m->stem_b, 1);
      snprintf(k, sizeof k, "%sstem_gn.weight", px); ec_p_weight_bind(ctx, &m->st, k, &m->stem_gn_w, 1);
      snprintf(k, sizeof k, "%sstem_gn.bias", px);   ec_p_weight_bind(ctx, &m->st, k, &m->stem_gn_b, 1);
      snprintf(k, sizeof k, "%ss2.weight", px);    ec_p_weight_bind(ctx, &m->st, k, &m->s2_w, 0);
      snprintf(k, sizeof k, "%ss2.bias", px);      ec_p_weight_bind(ctx, &m->st, k, &m->s2_b, 1);
      snprintf(k, sizeof k, "%ss3.weight", px);    ec_p_weight_bind(ctx, &m->st, k, &m->s3_w, 0);
      snprintf(k, sizeof k, "%ss3.bias", px);      ec_p_weight_bind(ctx, &m->st, k, &m->s3_b, 1);
      snprintf(k, sizeof k, "%ss4.weight", px);    ec_p_weight_bind(ctx, &m->st, k, &m->s4_w, 0);
      snprintf(k, sizeof k, "%ss4.bias", px);      ec_p_weight_bind(ctx, &m->st, k, &m->s4_b, 1);
      snprintf(k, sizeof k, "%ss5.weight", px);    ec_p_weight_bind(ctx, &m->st, k, &m->s5_w, 0);
      snprintf(k, sizeof k, "%ss5.bias", px);      ec_p_weight_bind(ctx, &m->st, k, &m->s5_b, 1);
      snprintf(k, sizeof k, "%shybrid_encoder.aifi.", px);
      m->n_vit = bind_vit_blocks(ctx, &m->st, k, m->cfg.dim, 2, 0, m->vit, 2);
    }
    snprintf(k, sizeof k, "%shybrid_encoder.bifpn.", px);
    m->has_bifpn = (bind_bifpn(ctx, &m->st, k, m->cfg.dim, &m->bifpn) == 0);
    snprintf(k, sizeof k, "%senc_score_head.weight", px); ec_p_weight_bind(ctx, &m->st, k, &m->enc_cls_w, 0);
    snprintf(k, sizeof k, "%senc_score_head.bias", px);   ec_p_weight_bind(ctx, &m->st, k, &m->enc_cls_b, 1);
    snprintf(k, sizeof k, "%senc_box_head.weight", px);   ec_p_weight_bind(ctx, &m->st, k, &m->enc_box_w, 0);
    snprintf(k, sizeof k, "%senc_box_head.bias", px);     ec_p_weight_bind(ctx, &m->st, k, &m->enc_box_b, 1);
    m->cfg.num_classes = (int)m->enc_cls_w.shape[0];

    snprintf(k, sizeof k, "%sdec.", px);
    m->cfg.dec_layers = bind_detr_dec(ctx, &m->st, k, m->cfg.dim, 2, m->dec, DET_MAX_DEC);
    snprintf(k, sizeof k, "%scls_head.weight", px); ec_p_weight_bind(ctx, &m->st, k, &m->cls_w, 0);
    snprintf(k, sizeof k, "%scls_head.bias", px);   ec_p_weight_bind(ctx, &m->st, k, &m->cls_b, 1);
    snprintf(k, sizeof k, "%sbox_fc1.weight", px);  ec_p_weight_bind(ctx, &m->st, k, &m->box_fc1_w, 0);
    snprintf(k, sizeof k, "%sbox_fc1.bias", px);    ec_p_weight_bind(ctx, &m->st, k, &m->box_fc1_b, 1);
    if (a == EC_P_ARCH_DFINE) {
      snprintf(k, sizeof k, "%sfdr_head.weight", px); ec_p_weight_bind(ctx, &m->st, k, &m->box_fc2_w, 0);
      snprintf(k, sizeof k, "%sfdr_head.bias", px);   ec_p_weight_bind(ctx, &m->st, k, &m->box_fc2_b, 1);
      m->cfg.reg_max = (int)(m->box_fc2_w.shape[0] / 4);
    } else {
      snprintf(k, sizeof k, "%sbox_fc2.weight", px); ec_p_weight_bind(ctx, &m->st, k, &m->box_fc2_w, 0);
      snprintf(k, sizeof k, "%sbox_fc2.bias", px);   ec_p_weight_bind(ctx, &m->st, k, &m->box_fc2_b, 1);
    }
  }
  // B. Grounding-DINO / OWL-v2 (Open-Vocab Cross-Modal Transformer)
  else if (a == EC_P_ARCH_GROUNDING_DINO || a == EC_P_ARCH_OWLV2) {
    m->has_vit = 1;
    m->cfg.num_queries = 8;
    snprintf(k, sizeof k, "%spatch_embed.weight", px); if (ec_p_weight_bind(ctx, &m->st, k, &m->patch_w, 0)) { ec_detect_free(m); return -1; }
    m->cfg.dim = (int)m->patch_w.shape[0];
    m->cfg.patch_size = (int)m->patch_w.shape[2];
    snprintf(k, sizeof k, "%spatch_embed.bias", px); ec_p_weight_bind(ctx, &m->st, k, &m->patch_b, 1);
    snprintf(k, sizeof k, "%spos_embed", px);        ec_p_weight_bind(ctx, &m->st, k, &m->pos_embed, 0);
    int g = (int)lrintf(sqrtf((float)m->pos_embed.shape[0]));
    m->cfg.img_size = (g > 0) ? (g * m->cfg.patch_size) : 64;
    snprintf(k, sizeof k, "%sblocks.", px);
    m->n_vit = bind_vit_blocks(ctx, &m->st, k, m->cfg.dim, 2, 4, m->vit, DET_MAX_VIT);
    snprintf(k, sizeof k, "%sfpn.", px);
    m->has_fpn = (bind_simple_fpn(ctx, &m->st, k, m->cfg.dim, m->cfg.dim, &m->fpn) == 0);

    snprintf(k, sizeof k, "%stext_backbone.emb.weight", px); ec_p_weight_bind(ctx, &m->st, k, &m->txt_emb, 0);
    m->cfg.vocab_size = (int)m->txt_emb.shape[0];
    snprintf(k, sizeof k, "%stext_backbone.q.weight", px);    ec_p_weight_bind(ctx, &m->st, k, &m->txt_q_w, 0);
    snprintf(k, sizeof k, "%stext_backbone.q.bias", px);      ec_p_weight_bind(ctx, &m->st, k, &m->txt_q_b, 1);
    snprintf(k, sizeof k, "%stext_backbone.k.weight", px);    ec_p_weight_bind(ctx, &m->st, k, &m->txt_k_w, 0);
    snprintf(k, sizeof k, "%stext_backbone.k.bias", px);      ec_p_weight_bind(ctx, &m->st, k, &m->txt_k_b, 1);
    snprintf(k, sizeof k, "%stext_backbone.v.weight", px);    ec_p_weight_bind(ctx, &m->st, k, &m->txt_v_w, 0);
    snprintf(k, sizeof k, "%stext_backbone.v.bias", px);      ec_p_weight_bind(ctx, &m->st, k, &m->txt_v_b, 1);
    snprintf(k, sizeof k, "%stext_backbone.o.weight", px);    ec_p_weight_bind(ctx, &m->st, k, &m->txt_o_w, 0);
    snprintf(k, sizeof k, "%stext_backbone.o.bias", px);      ec_p_weight_bind(ctx, &m->st, k, &m->txt_o_b, 1);
    snprintf(k, sizeof k, "%stext_backbone.ln.weight", px);   ec_p_weight_bind(ctx, &m->st, k, &m->txt_ln_w, 1);
    snprintf(k, sizeof k, "%stext_backbone.ln.bias", px);     ec_p_weight_bind(ctx, &m->st, k, &m->txt_ln_b, 1);
    snprintf(k, sizeof k, "%stext_backbone.proj.weight", px); ec_p_weight_bind(ctx, &m->st, k, &m->txt_proj_w, 0);
    snprintf(k, sizeof k, "%stext_backbone.proj.bias", px);   ec_p_weight_bind(ctx, &m->st, k, &m->txt_proj_b, 1);

    snprintf(k, sizeof k, "%sfus.q.weight", px);  ec_p_weight_bind(ctx, &m->st, k, &m->fus_q_w, 0);
    snprintf(k, sizeof k, "%sfus.q.bias", px);    ec_p_weight_bind(ctx, &m->st, k, &m->fus_q_b, 1);
    snprintf(k, sizeof k, "%sfus.k.weight", px);  ec_p_weight_bind(ctx, &m->st, k, &m->fus_k_w, 0);
    snprintf(k, sizeof k, "%sfus.k.bias", px);    ec_p_weight_bind(ctx, &m->st, k, &m->fus_k_b, 1);
    snprintf(k, sizeof k, "%sfus.v.weight", px);  ec_p_weight_bind(ctx, &m->st, k, &m->fus_v_w, 0);
    snprintf(k, sizeof k, "%sfus.v.bias", px);    ec_p_weight_bind(ctx, &m->st, k, &m->fus_v_b, 1);
    snprintf(k, sizeof k, "%sfus.o.weight", px);  ec_p_weight_bind(ctx, &m->st, k, &m->fus_o_w, 0);
    snprintf(k, sizeof k, "%sfus.o.bias", px);    ec_p_weight_bind(ctx, &m->st, k, &m->fus_o_b, 1);
    snprintf(k, sizeof k, "%sfus.ln.weight", px); ec_p_weight_bind(ctx, &m->st, k, &m->fus_ln_w, 1);
    snprintf(k, sizeof k, "%sfus.ln.bias", px);   ec_p_weight_bind(ctx, &m->st, k, &m->fus_ln_b, 1);

    snprintf(k, sizeof k, "%sdec.", px);
    m->cfg.dec_layers = bind_detr_dec(ctx, &m->st, k, m->cfg.dim, 2, m->dec, DET_MAX_DEC);
    snprintf(k, sizeof k, "%scls_proj.weight", px); ec_p_weight_bind(ctx, &m->st, k, &m->cls_w, 0);
    snprintf(k, sizeof k, "%scls_proj.bias", px);   ec_p_weight_bind(ctx, &m->st, k, &m->cls_b, 1);
    snprintf(k, sizeof k, "%sbox_fc1.weight", px);  ec_p_weight_bind(ctx, &m->st, k, &m->box_fc1_w, 0);
    snprintf(k, sizeof k, "%sbox_fc1.bias", px);    ec_p_weight_bind(ctx, &m->st, k, &m->box_fc1_b, 1);
    snprintf(k, sizeof k, "%sbox_fc2.weight", px);  ec_p_weight_bind(ctx, &m->st, k, &m->box_fc2_w, 0);
    snprintf(k, sizeof k, "%sbox_fc2.bias", px);    ec_p_weight_bind(ctx, &m->st, k, &m->box_fc2_b, 1);
  }
  // C. YOLOv11 / YOLOv12 / YOLOv11-Pose / YOLOv11-OBB (CSP-PAN + C3k2 + SPPF + C2PSA + DFL)
  else if (a == EC_P_ARCH_YOLOV11 || a == EC_P_ARCH_YOLOV12 ||
           a == EC_P_ARCH_YOLOV11_POSE || a == EC_P_ARCH_YOLOV11_OBB) {
    m->cfg.img_size = 64;
    snprintf(k, sizeof k, "%sstem.weight", px); if (ec_p_weight_bind(ctx, &m->st, k, &m->stem_w, 0)) { ec_detect_free(m); return -1; }
    m->cfg.dim = (int)m->stem_w.shape[0];
    snprintf(k, sizeof k, "%sstem.bias", px); ec_p_weight_bind(ctx, &m->st, k, &m->stem_b, 1);
    snprintf(k, sizeof k, "%ss2.weight", px); ec_p_weight_bind(ctx, &m->st, k, &m->s2_w, 0);
    snprintf(k, sizeof k, "%ss2.bias", px);   ec_p_weight_bind(ctx, &m->st, k, &m->s2_b, 1);
    snprintf(k, sizeof k, "%ss3.weight", px); ec_p_weight_bind(ctx, &m->st, k, &m->s3_w, 0);
    snprintf(k, sizeof k, "%ss3.bias", px);   ec_p_weight_bind(ctx, &m->st, k, &m->s3_b, 1);
    snprintf(k, sizeof k, "%ss4.weight", px); ec_p_weight_bind(ctx, &m->st, k, &m->s4_w, 0);
    snprintf(k, sizeof k, "%ss4.bias", px);   ec_p_weight_bind(ctx, &m->st, k, &m->s4_b, 1);
    snprintf(k, sizeof k, "%ss5.weight", px); ec_p_weight_bind(ctx, &m->st, k, &m->s5_w, 0);
    snprintf(k, sizeof k, "%ss5.bias", px);   ec_p_weight_bind(ctx, &m->st, k, &m->s5_b, 1);

    for (int i = 0; i < 3; i++) {
      snprintf(k, sizeof k, "%sc3k2.%d.", px, i);
      if (bind_c3k2(ctx, &m->st, k, &m->y_c3[i]) != 0) { ec_detect_free(m); return -1; }
    }
    snprintf(k, sizeof k, "%ssppf.weight", px); ec_p_weight_bind(ctx, &m->st, k, &m->y_sppf_w, 0);
    snprintf(k, sizeof k, "%ssppf.bias", px);   ec_p_weight_bind(ctx, &m->st, k, &m->y_sppf_b, 1);
    snprintf(k, sizeof k, "%sc2psa.", px);
    m->n_vit = bind_vit_blocks(ctx, &m->st, k, m->cfg.dim, 2, (a == EC_P_ARCH_YOLOV12) ? 2 : 0, m->vit, 1);

    for (int i = 0; i < 4; i++) {
      snprintf(k, sizeof k, "%span.%d.", px, i);
      if (bind_c3k2(ctx, &m->st, k, &m->y_pan[i]) != 0) { ec_detect_free(m); return -1; }
    }
    snprintf(k, sizeof k, "%span.dn3.weight", px); ec_p_weight_bind(ctx, &m->st, k, &m->y_dn3_w, 0);
    snprintf(k, sizeof k, "%span.dn3.bias", px);   ec_p_weight_bind(ctx, &m->st, k, &m->y_dn3_b, 1);
    snprintf(k, sizeof k, "%span.dn4.weight", px); ec_p_weight_bind(ctx, &m->st, k, &m->y_dn4_w, 0);
    snprintf(k, sizeof k, "%span.dn4.bias", px);   ec_p_weight_bind(ctx, &m->st, k, &m->y_dn4_b, 1);

    for (int s = 0; s < 3; s++) {
      snprintf(k, sizeof k, "%sdetect.cv2.%d.0.weight", px, s); ec_p_weight_bind(ctx, &m->st, k, &m->y_box1_w[s], 0);
      snprintf(k, sizeof k, "%sdetect.cv2.%d.0.bias",   px, s); ec_p_weight_bind(ctx, &m->st, k, &m->y_box1_b[s], 1);
      snprintf(k, sizeof k, "%sdetect.cv2.%d.1.weight", px, s); ec_p_weight_bind(ctx, &m->st, k, &m->y_box2_w[s], 0);
      snprintf(k, sizeof k, "%sdetect.cv2.%d.1.bias",   px, s); ec_p_weight_bind(ctx, &m->st, k, &m->y_box2_b[s], 1);
      snprintf(k, sizeof k, "%sdetect.cv3.%d.0.weight", px, s); ec_p_weight_bind(ctx, &m->st, k, &m->y_cls1_w[s], 0);
      snprintf(k, sizeof k, "%sdetect.cv3.%d.0.bias",   px, s); ec_p_weight_bind(ctx, &m->st, k, &m->y_cls1_b[s], 1);
      snprintf(k, sizeof k, "%sdetect.cv3.%d.1.weight", px, s); ec_p_weight_bind(ctx, &m->st, k, &m->y_cls2_w[s], 0);
      snprintf(k, sizeof k, "%sdetect.cv3.%d.1.bias",   px, s); ec_p_weight_bind(ctx, &m->st, k, &m->y_cls2_b[s], 1);
      if (a == EC_P_ARCH_YOLOV11_POSE) {
        snprintf(k, sizeof k, "%sdetect.cv4.%d.0.weight", px, s); ec_p_weight_bind(ctx, &m->st, k, &m->y_kpt1_w[s], 0);
        snprintf(k, sizeof k, "%sdetect.cv4.%d.0.bias",   px, s); ec_p_weight_bind(ctx, &m->st, k, &m->y_kpt1_b[s], 1);
        snprintf(k, sizeof k, "%sdetect.cv4.%d.1.weight", px, s); ec_p_weight_bind(ctx, &m->st, k, &m->y_kpt2_w[s], 0);
        snprintf(k, sizeof k, "%sdetect.cv4.%d.1.bias",   px, s); ec_p_weight_bind(ctx, &m->st, k, &m->y_kpt2_b[s], 1);
      } else if (a == EC_P_ARCH_YOLOV11_OBB) {
        snprintf(k, sizeof k, "%sdetect.cv_ang.%d.0.weight", px, s); ec_p_weight_bind(ctx, &m->st, k, &m->y_ang1_w[s], 0);
        snprintf(k, sizeof k, "%sdetect.cv_ang.%d.0.bias",   px, s); ec_p_weight_bind(ctx, &m->st, k, &m->y_ang1_b[s], 1);
        snprintf(k, sizeof k, "%sdetect.cv_ang.%d.1.weight", px, s); ec_p_weight_bind(ctx, &m->st, k, &m->y_ang2_w[s], 0);
        snprintf(k, sizeof k, "%sdetect.cv_ang.%d.1.bias",   px, s); ec_p_weight_bind(ctx, &m->st, k, &m->y_ang2_b[s], 1);
      }
    }
    m->cfg.reg_max     = (int)(m->y_box2_w[0].shape[0] / 4);
    m->cfg.num_classes = (int)m->y_cls2_w[0].shape[0];
    m->cfg.num_kpts    = (a == EC_P_ARCH_YOLOV11_POSE) ? (int)(m->y_kpt2_w[0].shape[0] / 3) : 0;
  }
  // D. Depth Anything V2 / V3 (Shared ViT Backbone + DPT RefineNet)
  else if (a == EC_P_ARCH_DEPTH_ANYTHING_V2 || a == EC_P_ARCH_DEPTH_ANYTHING_V3) {
    m->has_vit = 1;
    if (ec_p_weight_bind(ctx, &m->st, "backbone.patch_embed.weight", &m->patch_w, 0)) { ec_detect_free(m); return -1; }
    m->cfg.dim = (int)m->patch_w.shape[0];
    m->cfg.patch_size = (int)m->patch_w.shape[2];
    ec_p_weight_bind(ctx, &m->st, "backbone.patch_embed.bias", &m->patch_b, 1);
    ec_p_weight_bind(ctx, &m->st, "backbone.pos_embed", &m->pos_embed, 0);
    int g = (int)lrintf(sqrtf((float)m->pos_embed.shape[0]));
    m->cfg.img_size = (g > 0) ? (g * m->cfg.patch_size) : 64;
    m->n_vit = bind_vit_blocks(ctx, &m->st, "backbone.blocks.", m->cfg.dim, 2, 0, m->vit, DET_MAX_VIT);
    for (int i = 0; i < 4; i++) {
      snprintf(k, sizeof k, "depth_head.reassemble.%d.weight", i); ec_p_weight_bind(ctx, &m->st, k, &m->dpt_re_w[i], 0);
      snprintf(k, sizeof k, "depth_head.reassemble.%d.bias",   i); ec_p_weight_bind(ctx, &m->st, k, &m->dpt_re_b[i], 1);
    }
    for (int i = 0; i < 3; i++) {
      snprintf(k, sizeof k, "depth_head.refinenet.%d.conv.weight", i); ec_p_weight_bind(ctx, &m->st, k, &m->dpt_ref_w[i], 0);
      snprintf(k, sizeof k, "depth_head.refinenet.%d.conv.bias",   i); ec_p_weight_bind(ctx, &m->st, k, &m->dpt_ref_b[i], 1);
      snprintf(k, sizeof k, "depth_head.refinenet.%d.out.weight",  i); ec_p_weight_bind(ctx, &m->st, k, &m->dpt_out_w[i], 0);
      snprintf(k, sizeof k, "depth_head.refinenet.%d.out.bias",    i); ec_p_weight_bind(ctx, &m->st, k, &m->dpt_out_b[i], 1);
    }
    ec_p_weight_bind(ctx, &m->st, "depth_head.out1.weight", &m->dpt_h1_w, 0);
    ec_p_weight_bind(ctx, &m->st, "depth_head.out1.bias",   &m->dpt_h1_b, 1);
    ec_p_weight_bind(ctx, &m->st, "depth_head.out2.weight", &m->dpt_h2_w, 0);
    ec_p_weight_bind(ctx, &m->st, "depth_head.out2.bias",   &m->dpt_h2_b, 1);
    if (a == EC_P_ARCH_DEPTH_ANYTHING_V3) {
      ec_p_weight_bind(ctx, &m->st, "confidence_head.c1.weight", &m->dpt_c1_w, 0);
      ec_p_weight_bind(ctx, &m->st, "confidence_head.c1.bias",   &m->dpt_c1_b, 1);
      ec_p_weight_bind(ctx, &m->st, "confidence_head.c2.weight", &m->dpt_c2_w, 0);
      ec_p_weight_bind(ctx, &m->st, "confidence_head.c2.bias",   &m->dpt_c2_b, 1);
    }
  }

  *out_model = m;
  return 0;
}

void ec_detect_free(ec_detect_model_t *m) {
  if (!m) return;
  ec_p_weight_free(&m->patch_w); ec_p_weight_free(&m->patch_b); ec_p_weight_free(&m->pos_embed);
  for (int i = 0; i < m->n_vit; i++) ec_p_vit_block_free(&m->vit[i]);
  if (m->has_fpn) ec_p_simple_fpn_free(&m->fpn);
  ec_p_weight_free(&m->stem_w); ec_p_weight_free(&m->stem_b); ec_p_weight_free(&m->stem_gn_w); ec_p_weight_free(&m->stem_gn_b);
  ec_p_weight_free(&m->s2_w); ec_p_weight_free(&m->s2_b); ec_p_weight_free(&m->s2_gn_w); ec_p_weight_free(&m->s2_gn_b);
  ec_p_weight_free(&m->s3_w); ec_p_weight_free(&m->s3_b); ec_p_weight_free(&m->s3_gn_w); ec_p_weight_free(&m->s3_gn_b);
  ec_p_weight_free(&m->s4_w); ec_p_weight_free(&m->s4_b); ec_p_weight_free(&m->s4_gn_w); ec_p_weight_free(&m->s4_gn_b);
  ec_p_weight_free(&m->s5_w); ec_p_weight_free(&m->s5_b); ec_p_weight_free(&m->s5_gn_w); ec_p_weight_free(&m->s5_gn_b);
  if (m->has_bifpn) ec_p_bifpn_free(&m->bifpn);
  ec_p_weight_free(&m->enc_cls_w); ec_p_weight_free(&m->enc_cls_b);
  ec_p_weight_free(&m->enc_box_w); ec_p_weight_free(&m->enc_box_b);
  for (int i = 0; i < m->cfg.dec_layers; i++) ec_p_detr_decoder_layer_free(&m->dec[i]);
  ec_p_weight_free(&m->cls_w); ec_p_weight_free(&m->cls_b);
  ec_p_weight_free(&m->box_fc1_w); ec_p_weight_free(&m->box_fc1_b);
  ec_p_weight_free(&m->box_fc2_w); ec_p_weight_free(&m->box_fc2_b);
  ec_p_weight_free(&m->txt_emb);
  ec_p_weight_free(&m->txt_q_w); ec_p_weight_free(&m->txt_q_b);
  ec_p_weight_free(&m->txt_k_w); ec_p_weight_free(&m->txt_k_b);
  ec_p_weight_free(&m->txt_v_w); ec_p_weight_free(&m->txt_v_b);
  ec_p_weight_free(&m->txt_o_w); ec_p_weight_free(&m->txt_o_b);
  ec_p_weight_free(&m->txt_ln_w); ec_p_weight_free(&m->txt_ln_b);
  ec_p_weight_free(&m->txt_proj_w); ec_p_weight_free(&m->txt_proj_b);
  ec_p_weight_free(&m->fus_q_w); ec_p_weight_free(&m->fus_q_b);
  ec_p_weight_free(&m->fus_k_w); ec_p_weight_free(&m->fus_k_b);
  ec_p_weight_free(&m->fus_v_w); ec_p_weight_free(&m->fus_v_b);
  ec_p_weight_free(&m->fus_o_w); ec_p_weight_free(&m->fus_o_b);
  ec_p_weight_free(&m->fus_ln_w); ec_p_weight_free(&m->fus_ln_b);
  for (int i = 0; i < 3; i++) ec_p_c3k2_free(&m->y_c3[i]);
  ec_p_weight_free(&m->y_sppf_w); ec_p_weight_free(&m->y_sppf_b);
  for (int i = 0; i < 4; i++) ec_p_c3k2_free(&m->y_pan[i]);
  ec_p_weight_free(&m->y_dn3_w); ec_p_weight_free(&m->y_dn3_b);
  ec_p_weight_free(&m->y_dn4_w); ec_p_weight_free(&m->y_dn4_b);
  for (int i = 0; i < 3; i++) {
    ec_p_weight_free(&m->y_box1_w[i]); ec_p_weight_free(&m->y_box1_b[i]);
    ec_p_weight_free(&m->y_box2_w[i]); ec_p_weight_free(&m->y_box2_b[i]);
    ec_p_weight_free(&m->y_cls1_w[i]); ec_p_weight_free(&m->y_cls1_b[i]);
    ec_p_weight_free(&m->y_cls2_w[i]); ec_p_weight_free(&m->y_cls2_b[i]);
    ec_p_weight_free(&m->y_kpt1_w[i]); ec_p_weight_free(&m->y_kpt1_b[i]);
    ec_p_weight_free(&m->y_kpt2_w[i]); ec_p_weight_free(&m->y_kpt2_b[i]);
    ec_p_weight_free(&m->y_ang1_w[i]); ec_p_weight_free(&m->y_ang1_b[i]);
    ec_p_weight_free(&m->y_ang2_w[i]); ec_p_weight_free(&m->y_ang2_b[i]);
  }
  for (int i = 0; i < 4; i++) { ec_p_weight_free(&m->dpt_re_w[i]); ec_p_weight_free(&m->dpt_re_b[i]); }
  for (int i = 0; i < 3; i++) {
    ec_p_weight_free(&m->dpt_ref_w[i]); ec_p_weight_free(&m->dpt_ref_b[i]);
    ec_p_weight_free(&m->dpt_out_w[i]); ec_p_weight_free(&m->dpt_out_b[i]);
  }
  ec_p_weight_free(&m->dpt_h1_w); ec_p_weight_free(&m->dpt_h1_b);
  ec_p_weight_free(&m->dpt_h2_w); ec_p_weight_free(&m->dpt_h2_b);
  ec_p_weight_free(&m->dpt_c1_w); ec_p_weight_free(&m->dpt_c1_b);
  ec_p_weight_free(&m->dpt_c2_w); ec_p_weight_free(&m->dpt_c2_b);
  ec_st_close(&m->st);
  free(m);
}

const ec_detect_cfg_t *ec_detect_get_cfg(const ec_detect_model_t *m) {
  return m ? &m->cfg : NULL;
}

// Shared helper: upload + resize input image to [3, S, S] on ctx->dev
static int upload_resized_img(ec_p_ctx_t *ctx, const float *img_chw, int H, int W, int S, ec_p_buf_t *out) {
  ec_p_buf_t raw = {0};
  if (ec_p_buf_alloc(ctx, &raw, (size_t)3 * (size_t)H * (size_t)W) != 0) return -1;
  if (ec_p_buf_upload(ctx, &raw, img_chw, raw.count) != 0) { ec_p_buf_free(&raw); return -1; }
  if (H == S && W == S) { *out = raw; return 0; }
  if (ec_p_buf_alloc(ctx, out, (size_t)3 * (size_t)S * (size_t)S) != 0) { ec_p_buf_free(&raw); return -1; }
  int rc = ec_p_bilinear_resize(ctx, raw.data, out->data, 3, H, W, S, S, 0);
  ec_p_buf_free(&raw);
  if (rc != 0) ec_p_buf_free(out);
  return rc;
}

// Shared ViT backbone runner (optionally records up to 4 intermediate block taps in CHW for DPT!)
static int run_vit_backbone(
    ec_detect_model_t *m, const float *img_dev,
    ec_p_buf_t *out_final_chw, ec_p_buf_t taps_chw[4], int *out_Hf, int *out_Wf) {
  ec_p_ctx_t *ctx = m->ctx;
  int S = m->cfg.img_size, P = m->cfg.patch_size, D = m->cfg.dim;
  int Hf = S / P, Wf = S / P, N = Hf * Wf;
  *out_Hf = Hf; *out_Wf = Wf;

  ec_p_buf_t b_patch = {0}, b_tok = {0}, b_pos = {0};
  float *pos_h = (float *)malloc((size_t)N * (size_t)D * sizeof(float));
  int rc = -1;
  if (!pos_h) goto cleanup;
  if (ec_p_buf_alloc(ctx, &b_patch, (size_t)D * (size_t)N) != 0) goto cleanup;
  if (ec_p_buf_alloc(ctx, &b_tok,   (size_t)N * (size_t)D) != 0) goto cleanup;
  if (ec_p_buf_alloc(ctx, &b_pos,   (size_t)N * (size_t)D) != 0) goto cleanup;

  if (ec_p_conv2d(ctx, img_dev, &m->patch_w, &m->patch_b, b_patch.data,
                  3, S, S, D, P, P, P, P, 0, 0, 1, 1, 1, EC_P_ACT_NONE) != 0) goto cleanup;
  if (ec_p_chw_to_hwc(ctx, b_patch.data, b_tok.data, D, Hf, Wf) != 0) goto cleanup;
  for (int i = 0; i < N; i++) ec_p_weight_read_row_f32(&m->pos_embed, i, D, pos_h + (size_t)i * (size_t)D);
  if (ec_p_buf_upload(ctx, &b_pos, pos_h, (size_t)N * (size_t)D) != 0) goto cleanup;
  if (ec_p_add(ctx, b_tok.data, b_pos.data, b_tok.data, (size_t)N * (size_t)D) != 0) goto cleanup;

  for (int i = 0; i < m->n_vit; i++) {
    if (ec_p_vit_block_forward(ctx, &m->vit[i], b_tok.data, b_tok.data, Hf, Wf) != 0) goto cleanup;
    if (taps_chw && i < 4) {
      if (ec_p_buf_alloc(ctx, &taps_chw[i], (size_t)D * (size_t)N) != 0) goto cleanup;
      if (ec_p_hwc_to_chw(ctx, b_tok.data, taps_chw[i].data, D, Hf, Wf) != 0) goto cleanup;
    }
  }
  if (out_final_chw) {
    if (ec_p_buf_alloc(ctx, out_final_chw, (size_t)D * (size_t)N) != 0) goto cleanup;
    if (ec_p_hwc_to_chw(ctx, b_tok.data, out_final_chw->data, D, Hf, Wf) != 0) goto cleanup;
  }
  rc = 0;

cleanup:
  free(pos_h);
  ec_p_buf_free(&b_patch); ec_p_buf_free(&b_tok); ec_p_buf_free(&b_pos);
  return rc;
}

static int cmp_det_desc_l(const void *pa, const void *pb) {
  const ec_p_det_t *a = (const ec_p_det_t *)pa;
  const ec_p_det_t *b = (const ec_p_det_t *)pb;
  if (a->score > b->score) return -1;
  if (a->score < b->score) return 1;
  return 0;
}

// ---------------------------------------------------------------------------
// 2. Paradigm A: RT-DETR / RF-DETR / D-FINE (End-to-End NMS-Free Transformer)
// ---------------------------------------------------------------------------

static int run_detr_family(
    ec_detect_model_t *m, const float *img_dev, int out_H, int out_W,
    float score_thresh, int max_dets, ec_detect_result_t *out_res) {
  ec_p_ctx_t *ctx = m->ctx;
  const int S = m->cfg.img_size, D = m->cfg.dim, NC = m->cfg.num_classes, NQ = m->cfg.num_queries;
  ec_p_buf_t b_p[3] = {{0}}, b_fpn[3] = {{0}}, b_stem = {0}, b_s2 = {0}, b_vit_chw = {0}, b_aifi = {0};
  ec_p_buf_t b_enc_tok = {0}, b_enc_cls = {0}, b_enc_box = {0};
  ec_p_buf_t b_q = {0}, b_ref = {0}, b_cls = {0}, b_b1 = {0}, b_b2 = {0}, b_dfl = {0};
  float *enc_cls_h = NULL, *enc_box_h = NULL, *enc_tok_h = NULL, *q_sel_h = NULL, *ref_sel_h = NULL;
  float *cls_h = NULL, *box_h = NULL;
  int rc = -1;
  int H_l[3] = {0}, W_l[3] = {0};

  if (m->has_vit) {
    int Hf = 0, Wf = 0;
    if (run_vit_backbone(m, img_dev, &b_vit_chw, NULL, &Hf, &Wf) != 0) goto cleanup;
    H_l[0] = Hf * 2; W_l[0] = Wf * 2;
    H_l[1] = Hf;     W_l[1] = Wf;
    H_l[2] = (Hf + 1) / 2; W_l[2] = (Wf + 1) / 2;
    for (int l = 0; l < 3; l++) {
      if (ec_p_buf_alloc(ctx, &b_p[l], (size_t)D * (size_t)H_l[l] * (size_t)W_l[l]) != 0) goto cleanup;
    }
    ec_p_feat_t in_f = { b_vit_chw.data, D, Hf, Wf };
    ec_p_feat_t o0 = { b_p[0].data, D, H_l[0], W_l[0] };
    ec_p_feat_t o1 = { b_p[1].data, D, H_l[1], W_l[1] };
    ec_p_feat_t o2 = { b_p[2].data, D, H_l[2], W_l[2] };
    if (ec_p_simple_fpn_forward(ctx, &m->fpn, &in_f, &o0, &o1, &o2) != 0) goto cleanup;
  } else {
    int H1 = S / 2, H2 = S / 4;
    H_l[0] = S / 8;  W_l[0] = S / 8;
    H_l[1] = S / 16; W_l[1] = S / 16;
    H_l[2] = S / 32; W_l[2] = S / 32;
    if (ec_p_buf_alloc(ctx, &b_stem, (size_t)D * (size_t)H1 * (size_t)H1) != 0) goto cleanup;
    if (ec_p_buf_alloc(ctx, &b_s2,   (size_t)D * (size_t)H2 * (size_t)H2) != 0) goto cleanup;
    for (int l = 0; l < 3; l++)
      if (ec_p_buf_alloc(ctx, &b_p[l], (size_t)D * (size_t)H_l[l] * (size_t)W_l[l]) != 0) goto cleanup;

    if (ec_p_conv2d(ctx, img_dev,    &m->stem_w, &m->stem_b, b_stem.data, 3, S,  S,  D, 3, 3, 2, 2, 1, 1, 1, 1, 1, EC_P_ACT_SILU) != 0) goto cleanup;
    if (ec_p_conv2d(ctx, b_stem.data,&m->s2_w,   &m->s2_b,   b_s2.data,   D, H1, H1, D, 3, 3, 2, 2, 1, 1, 1, 1, 1, EC_P_ACT_SILU) != 0) goto cleanup;
    if (ec_p_conv2d(ctx, b_s2.data,  &m->s3_w,   &m->s3_b,   b_p[0].data, D, H2, H2, D, 3, 3, 2, 2, 1, 1, 1, 1, 1, EC_P_ACT_SILU) != 0) goto cleanup;
    if (ec_p_conv2d(ctx, b_p[0].data,&m->s4_w,   &m->s4_b,   b_p[1].data, D, H_l[0], W_l[0], D, 3, 3, 2, 2, 1, 1, 1, 1, 1, EC_P_ACT_SILU) != 0) goto cleanup;
    if (ec_p_conv2d(ctx, b_p[1].data,&m->s5_w,   &m->s5_b,   b_p[2].data, D, H_l[1], W_l[1], D, 3, 3, 2, 2, 1, 1, 1, 1, 1, EC_P_ACT_SILU) != 0) goto cleanup;

    // AIFI intra-scale self-attention on top level P5
    if (m->n_vit > 0) {
      size_t n5 = (size_t)H_l[2] * (size_t)W_l[2];
      if (ec_p_buf_alloc(ctx, &b_aifi, n5 * (size_t)D) != 0) goto cleanup;
      if (ec_p_chw_to_hwc(ctx, b_p[2].data, b_aifi.data, D, H_l[2], W_l[2]) != 0) goto cleanup;
      if (ec_p_vit_block_forward(ctx, &m->vit[0], b_aifi.data, b_aifi.data, H_l[2], W_l[2]) != 0) goto cleanup;
      if (ec_p_hwc_to_chw(ctx, b_aifi.data, b_p[2].data, D, H_l[2], W_l[2]) != 0) goto cleanup;
    }
  }

  // BiFPN cross-scale feature fusion (Hybrid Encoder CCFF/BiFPN)
  ec_p_feat_t in_p[3], out_p[3];
  for (int l = 0; l < 3; l++) {
    in_p[l] = (ec_p_feat_t){ b_p[l].data, D, H_l[l], W_l[l] };
    if (ec_p_buf_alloc(ctx, &b_fpn[l], (size_t)D * (size_t)H_l[l] * (size_t)W_l[l]) != 0) goto cleanup;
    out_p[l] = (ec_p_feat_t){ b_fpn[l].data, D, H_l[l], W_l[l] };
  }
  if (m->has_bifpn) {
    if (ec_p_bifpn_forward(ctx, &m->bifpn, in_p, out_p) != 0) goto cleanup;
  } else {
    for (int l = 0; l < 3; l++) ec_p_buf_copy(ctx, &b_fpn[l], &b_p[l], b_p[l].count);
  }

  // IoU-Aware Query Selection from encoder multi-scale tokens (P3 + P4 + P5)
  int n_enc = H_l[0] * W_l[0] + H_l[1] * W_l[1] + H_l[2] * W_l[2];
  if (ec_p_buf_alloc(ctx, &b_enc_tok, (size_t)n_enc * (size_t)D)  != 0) goto cleanup;
  if (ec_p_buf_alloc(ctx, &b_enc_cls, (size_t)n_enc * (size_t)NC) != 0) goto cleanup;
  if (ec_p_buf_alloc(ctx, &b_enc_box, (size_t)n_enc * 4u)         != 0) goto cleanup;
  {
    size_t off = 0;
    for (int l = 0; l < 3; l++) {
      if (ec_p_chw_to_hwc(ctx, b_fpn[l].data, b_enc_tok.data + off, D, H_l[l], W_l[l]) != 0) goto cleanup;
      off += (size_t)H_l[l] * (size_t)W_l[l] * (size_t)D;
    }
  }
  if (ec_p_linear(ctx, b_enc_tok.data, &m->enc_cls_w, &m->enc_cls_b, NULL, b_enc_cls.data, n_enc, NC, D, EC_P_ACT_NONE) != 0) goto cleanup;
  if (ec_p_linear(ctx, b_enc_tok.data, &m->enc_box_w, &m->enc_box_b, NULL, b_enc_box.data, n_enc, 4,  D, EC_P_ACT_NONE) != 0) goto cleanup;

  enc_cls_h = (float *)malloc((size_t)n_enc * (size_t)NC * sizeof(float));
  enc_box_h = (float *)malloc((size_t)n_enc * 4u * sizeof(float));
  enc_tok_h = (float *)malloc((size_t)n_enc * (size_t)D * sizeof(float));
  int K = (NQ < n_enc) ? NQ : n_enc;
  q_sel_h   = (float *)malloc((size_t)K * (size_t)D * sizeof(float));
  ref_sel_h = (float *)malloc((size_t)K * 2u * sizeof(float));
  if (!enc_cls_h || !enc_box_h || !enc_tok_h || !q_sel_h || !ref_sel_h) goto cleanup;

  if (ec_p_buf_download(ctx, enc_cls_h, &b_enc_cls, (size_t)n_enc * (size_t)NC) != 0) goto cleanup;
  if (ec_p_buf_download(ctx, enc_box_h, &b_enc_box, (size_t)n_enc * 4u)         != 0) goto cleanup;
  if (ec_p_buf_download(ctx, enc_tok_h, &b_enc_tok, (size_t)n_enc * (size_t)D)  != 0) goto cleanup;

  // Pick Top-K encoder spatial tokens by max class logit (deterministic tie-break)
  uint8_t *used = (uint8_t *)calloc((size_t)n_enc, 1);
  if (!used) goto cleanup;
  for (int q = 0; q < K; q++) {
    int best_i = 0; float best_s = -FLT_MAX;
    for (int i = 0; i < n_enc; i++) {
      if (used[i]) continue;
      float mx = enc_cls_h[(size_t)i * (size_t)NC];
      for (int c = 1; c < NC; c++) {
        float v = enc_cls_h[(size_t)i * (size_t)NC + (size_t)c];
        if (v > mx) mx = v;
      }
      if (mx > best_s) { best_s = mx; best_i = i; }
    }
    used[best_i] = 1;
    memcpy(q_sel_h + (size_t)q * (size_t)D, enc_tok_h + (size_t)best_i * (size_t)D, (size_t)D * sizeof(float));
    ref_sel_h[q * 2 + 0] = ec_p_sigmoidf(enc_box_h[best_i * 4 + 0]);
    ref_sel_h[q * 2 + 1] = ec_p_sigmoidf(enc_box_h[best_i * 4 + 1]);
  }
  free(used);

  // Shared Deformable DETR Decoder
  if (ec_p_buf_alloc(ctx, &b_q,   (size_t)K * (size_t)D) != 0) goto cleanup;
  if (ec_p_buf_alloc(ctx, &b_ref, (size_t)K * 2u)        != 0) goto cleanup;
  if (ec_p_buf_upload(ctx, &b_q,   q_sel_h,   (size_t)K * (size_t)D) != 0) goto cleanup;
  if (ec_p_buf_upload(ctx, &b_ref, ref_sel_h, (size_t)K * 2u)        != 0) goto cleanup;

  for (int l = 0; l < m->cfg.dec_layers; l++) {
    if (ec_p_detr_decoder_layer_forward(ctx, &m->dec[l], b_q.data, K,
                                        b_ref.data, out_p, NULL, 0, NULL, 0) != 0) goto cleanup;
  }

  // Class & Box (or D-FINE FDR DFL) Heads — End-to-End NMS-Free!
  int box_out_dim = (m->cfg.arch == EC_P_ARCH_DFINE) ? (4 * m->cfg.reg_max) : 4;
  if (ec_p_buf_alloc(ctx, &b_cls, (size_t)K * (size_t)NC)          != 0) goto cleanup;
  if (ec_p_buf_alloc(ctx, &b_b1,  (size_t)K * (size_t)D)           != 0) goto cleanup;
  if (ec_p_buf_alloc(ctx, &b_b2,  (size_t)K * (size_t)box_out_dim) != 0) goto cleanup;

  if (ec_p_linear(ctx, b_q.data,  &m->cls_w,     &m->cls_b,     NULL, b_cls.data, K, NC,          D, EC_P_ACT_NONE) != 0) goto cleanup;
  if (ec_p_linear(ctx, b_q.data,  &m->box_fc1_w, &m->box_fc1_b, NULL, b_b1.data,  K, D,           D, EC_P_ACT_GELU) != 0) goto cleanup;
  if (ec_p_linear(ctx, b_b1.data, &m->box_fc2_w, &m->box_fc2_b, NULL, b_b2.data,  K, box_out_dim, D, EC_P_ACT_NONE) != 0) goto cleanup;

  cls_h = (float *)malloc((size_t)K * (size_t)NC * sizeof(float));
  box_h = (float *)malloc((size_t)K * 4u * sizeof(float));
  if (!cls_h || !box_h) goto cleanup;
  if (ec_p_buf_download(ctx, cls_h, &b_cls, (size_t)K * (size_t)NC) != 0) goto cleanup;

  if (m->cfg.arch == EC_P_ARCH_DFINE) {
    if (ec_p_buf_alloc(ctx, &b_dfl, (size_t)K * 4u) != 0) goto cleanup;
    if (ec_p_dfl_decode(ctx, b_b2.data, b_dfl.data, K, m->cfg.reg_max) != 0) goto cleanup;
    if (ec_p_buf_download(ctx, box_h, &b_dfl, (size_t)K * 4u) != 0) goto cleanup;
    // Normalize DFL distances [0..reg_max-1] around query reference point (rx, ry)
    float scale = 0.5f / (float)(m->cfg.reg_max - 1);
    for (int q = 0; q < K; q++) {
      float rx = ref_sel_h[q * 2 + 0], ry = ref_sel_h[q * 2 + 1];
      float l = box_h[q * 4 + 0] * scale, t = box_h[q * 4 + 1] * scale;
      float r = box_h[q * 4 + 2] * scale, b = box_h[q * 4 + 3] * scale;
      float cx = rx + 0.5f * (r - l), cy = ry + 0.5f * (b - t);
      box_h[q * 4 + 0] = cx; box_h[q * 4 + 1] = cy;
      box_h[q * 4 + 2] = l + r; box_h[q * 4 + 3] = t + b;
    }
  } else {
    if (ec_p_buf_download(ctx, box_h, &b_b2, (size_t)K * 4u) != 0) goto cleanup;
    for (int i = 0; i < K * 4; i++) box_h[i] = ec_p_sigmoidf(box_h[i]);
  }

  out_res->dets = (ec_p_det_t *)calloc((size_t)K, sizeof(ec_p_det_t));
  if (!out_res->dets) goto cleanup;
  int n_out = 0;
  for (int q = 0; q < K; q++) {
    int best_c = 0; float best_p = 0.0f;
    for (int c = 0; c < NC; c++) {
      float p = ec_p_sigmoidf(cls_h[(size_t)q * (size_t)NC + (size_t)c]);
      if (p > best_p) { best_p = p; best_c = c; }
    }
    if (best_p >= score_thresh) {
      float xyxy[4];
      ec_p_cxcywh_to_xyxy(&box_h[q * 4], xyxy, (float)out_W, (float)out_H);
      out_res->dets[n_out].x1 = xyxy[0]; out_res->dets[n_out].y1 = xyxy[1];
      out_res->dets[n_out].x2 = xyxy[2]; out_res->dets[n_out].y2 = xyxy[3];
      out_res->dets[n_out].score = best_p;
      out_res->dets[n_out].class_id = best_c;
      out_res->dets[n_out].track_id = -1;
      n_out++;
    }
  }
  qsort(out_res->dets, (size_t)n_out, sizeof(ec_p_det_t), cmp_det_desc_l);
  if (max_dets > 0 && n_out > max_dets) n_out = max_dets;
  out_res->n_dets = n_out;
  rc = 0;

cleanup:
  free(enc_cls_h); free(enc_box_h); free(enc_tok_h); free(q_sel_h); free(ref_sel_h);
  free(cls_h); free(box_h);
  ec_p_buf_free(&b_stem); ec_p_buf_free(&b_s2); ec_p_buf_free(&b_vit_chw); ec_p_buf_free(&b_aifi);
  for (int l = 0; l < 3; l++) { ec_p_buf_free(&b_p[l]); ec_p_buf_free(&b_fpn[l]); }
  ec_p_buf_free(&b_enc_tok); ec_p_buf_free(&b_enc_cls); ec_p_buf_free(&b_enc_box);
  ec_p_buf_free(&b_q); ec_p_buf_free(&b_ref); ec_p_buf_free(&b_cls);
  ec_p_buf_free(&b_b1); ec_p_buf_free(&b_b2); ec_p_buf_free(&b_dfl);
  return rc;
}

// ---------------------------------------------------------------------------
// 3. Paradigm B: Grounding-DINO / OWL-v2 (Open-Vocab Cross-Modal Detection)
// ---------------------------------------------------------------------------

static int run_openvocab_family(
    ec_detect_model_t *m, const float *img_dev, int out_H, int out_W,
    const char *text_prompts, float score_thresh, int max_dets, ec_detect_result_t *out_res) {
  ec_p_ctx_t *ctx = m->ctx;
  const int D = m->cfg.dim, NQ = m->cfg.num_queries;
  const char *prompt_str = (text_prompts && text_prompts[0]) ? text_prompts : "object";

  // Split dot-separated phrases: "red ball . dog . car"
  char phrases[DET_MAX_PHR][64];
  int n_phr = 0;
  {
    const char *p = prompt_str;
    while (*p && n_phr < DET_MAX_PHR) {
      while (*p == ' ' || *p == '.') p++;
      if (!*p) break;
      int len = 0;
      while (*p && *p != '.' && len < 63) phrases[n_phr][len++] = *p++;
      while (len > 0 && phrases[n_phr][len - 1] == ' ') len--;
      phrases[n_phr][len] = '\0';
      if (len > 0) n_phr++;
    }
    if (n_phr == 0) { snprintf(phrases[0], 64, "object"); n_phr = 1; }
  }

  ec_p_buf_t b_vit = {0}, b_p[3] = {{0}}, b_txt = {0}, b_tq = {0}, b_tk = {0}, b_tv = {0}, b_to = {0}, b_t2 = {0};
  ec_p_buf_t b_img_hwc = {0}, b_fq = {0}, b_fk = {0}, b_fv = {0}, b_fo = {0}, b_ft = {0};
  ec_p_buf_t b_q = {0}, b_ref = {0}, b_cls_p = {0}, b_b1 = {0}, b_b2 = {0};
  float *phr_emb_h = NULL, *img_h = NULL, *q_sel_h = NULL, *ref_sel_h = NULL, *cls_p_h = NULL, *box_h = NULL;
  int rc = -1;

  int Hf = 0, Wf = 0;
  if (run_vit_backbone(m, img_dev, &b_vit, NULL, &Hf, &Wf) != 0) goto cleanup;
  int H_l[3] = { Hf * 2, Hf, (Hf + 1) / 2 };
  int W_l[3] = { Wf * 2, Wf, (Wf + 1) / 2 };
  for (int l = 0; l < 3; l++)
    if (ec_p_buf_alloc(ctx, &b_p[l], (size_t)D * (size_t)H_l[l] * (size_t)W_l[l]) != 0) goto cleanup;
  {
    ec_p_feat_t in_f = { b_vit.data, D, Hf, Wf };
    ec_p_feat_t o0 = { b_p[0].data, D, H_l[0], W_l[0] };
    ec_p_feat_t o1 = { b_p[1].data, D, H_l[1], W_l[1] };
    ec_p_feat_t o2 = { b_p[2].data, D, H_l[2], W_l[2] };
    if (ec_p_simple_fpn_forward(ctx, &m->fpn, &in_f, &o0, &o1, &o2) != 0) goto cleanup;
  }

  // Encode phrases via shared text transformer
  phr_emb_h = (float *)calloc((size_t)n_phr * (size_t)D, sizeof(float));
  if (!phr_emb_h) goto cleanup;
  for (int i = 0; i < n_phr; i++) {
    int32_t ids[16];
    int nt = ec_sam3_tokenize_text(phrases[i], m->cfg.vocab_size, ids, 16);
    int c0 = (nt > 2) ? 1 : 0, c1 = (nt > 2) ? (nt - 1) : nt;
    float row[512];
    int D_lim = (D < 512) ? D : 512;
    for (int t = c0; t < c1; t++) {
      ec_p_weight_read_row_f32(&m->txt_emb, ids[t], D_lim, row);
      for (int d = 0; d < D_lim; d++) phr_emb_h[(size_t)i * (size_t)D + (size_t)d] += row[d] / (float)(c1 - c0);
    }
  }
  if (ec_p_buf_alloc(ctx, &b_txt, (size_t)n_phr * (size_t)D) != 0) goto cleanup;
  if (ec_p_buf_alloc(ctx, &b_tq,  (size_t)n_phr * (size_t)D) != 0) goto cleanup;
  if (ec_p_buf_alloc(ctx, &b_tk,  (size_t)n_phr * (size_t)D) != 0) goto cleanup;
  if (ec_p_buf_alloc(ctx, &b_tv,  (size_t)n_phr * (size_t)D) != 0) goto cleanup;
  if (ec_p_buf_alloc(ctx, &b_to,  (size_t)n_phr * (size_t)D) != 0) goto cleanup;
  if (ec_p_buf_alloc(ctx, &b_t2,  (size_t)n_phr * (size_t)D) != 0) goto cleanup;
  if (ec_p_buf_upload(ctx, &b_txt, phr_emb_h, (size_t)n_phr * (size_t)D) != 0) goto cleanup;

  int nH = 2, dH = D / nH;
  if (ec_p_linear(ctx, b_txt.data, &m->txt_q_w, &m->txt_q_b, NULL, b_tq.data, n_phr, D, D, EC_P_ACT_NONE) != 0) goto cleanup;
  if (ec_p_linear(ctx, b_txt.data, &m->txt_k_w, &m->txt_k_b, NULL, b_tk.data, n_phr, D, D, EC_P_ACT_NONE) != 0) goto cleanup;
  if (ec_p_linear(ctx, b_txt.data, &m->txt_v_w, &m->txt_v_b, NULL, b_tv.data, n_phr, D, D, EC_P_ACT_NONE) != 0) goto cleanup;
  if (ec_p_mha(ctx, b_tq.data, b_tk.data, b_tv.data, b_to.data, 1, n_phr, n_phr, nH, dH, 0.0f, 0) != 0) goto cleanup;
  if (ec_p_linear(ctx, b_to.data, &m->txt_o_w, &m->txt_o_b, b_txt.data, b_t2.data, n_phr, D, D, EC_P_ACT_NONE) != 0) goto cleanup;
  if (ec_p_layernorm(ctx, b_t2.data, &m->txt_ln_w, &m->txt_ln_b, b_txt.data, n_phr, D, 1e-6f) != 0) goto cleanup;
  if (ec_p_linear(ctx, b_txt.data, &m->txt_proj_w, &m->txt_proj_b, NULL, b_t2.data, n_phr, D, D, EC_P_ACT_NONE) != 0) goto cleanup;
  if (ec_p_buf_copy(ctx, &b_txt, &b_t2, (size_t)n_phr * (size_t)D) != 0) goto cleanup;
  if (ec_p_buf_download(ctx, phr_emb_h, &b_txt, (size_t)n_phr * (size_t)D) != 0) goto cleanup;

  // Cross-modal fusion on s1
  int N_img = Hf * Wf;
  if (ec_p_buf_alloc(ctx, &b_img_hwc, (size_t)N_img * (size_t)D) != 0) goto cleanup;
  if (ec_p_buf_alloc(ctx, &b_fq,      (size_t)N_img * (size_t)D) != 0) goto cleanup;
  if (ec_p_buf_alloc(ctx, &b_fk,      (size_t)n_phr * (size_t)D) != 0) goto cleanup;
  if (ec_p_buf_alloc(ctx, &b_fv,      (size_t)n_phr * (size_t)D) != 0) goto cleanup;
  if (ec_p_buf_alloc(ctx, &b_fo,      (size_t)N_img * (size_t)D) != 0) goto cleanup;
  if (ec_p_buf_alloc(ctx, &b_ft,      (size_t)N_img * (size_t)D) != 0) goto cleanup;
  if (ec_p_chw_to_hwc(ctx, b_p[1].data, b_img_hwc.data, D, Hf, Wf) != 0) goto cleanup;
  if (ec_p_linear(ctx, b_img_hwc.data, &m->fus_q_w, &m->fus_q_b, NULL, b_fq.data, N_img, D, D, EC_P_ACT_NONE) != 0) goto cleanup;
  if (ec_p_linear(ctx, b_txt.data,     &m->fus_k_w, &m->fus_k_b, NULL, b_fk.data, n_phr, D, D, EC_P_ACT_NONE) != 0) goto cleanup;
  if (ec_p_linear(ctx, b_txt.data,     &m->fus_v_w, &m->fus_v_b, NULL, b_fv.data, n_phr, D, D, EC_P_ACT_NONE) != 0) goto cleanup;
  if (ec_p_mha(ctx, b_fq.data, b_fk.data, b_fv.data, b_fo.data, 1, N_img, n_phr, nH, dH, 0.0f, 0) != 0) goto cleanup;
  if (ec_p_linear(ctx, b_fo.data, &m->fus_o_w, &m->fus_o_b, b_img_hwc.data, b_ft.data, N_img, D, D, EC_P_ACT_NONE) != 0) goto cleanup;
  if (ec_p_layernorm(ctx, b_ft.data, &m->fus_ln_w, &m->fus_ln_b, b_img_hwc.data, N_img, D, 1e-6f) != 0) goto cleanup;
  if (ec_p_hwc_to_chw(ctx, b_img_hwc.data, b_p[1].data, D, Hf, Wf) != 0) goto cleanup;

  // Text-conditioned Top-K query selection
  img_h = (float *)malloc((size_t)N_img * (size_t)D * sizeof(float));
  int K = (NQ < N_img) ? NQ : N_img;
  q_sel_h   = (float *)malloc((size_t)K * (size_t)D * sizeof(float));
  ref_sel_h = (float *)malloc((size_t)K * 2u * sizeof(float));
  if (!img_h || !q_sel_h || !ref_sel_h) goto cleanup;
  if (ec_p_buf_download(ctx, img_h, &b_img_hwc, (size_t)N_img * (size_t)D) != 0) goto cleanup;

  uint8_t *used = (uint8_t *)calloc((size_t)N_img, 1);
  if (!used) goto cleanup;
  for (int q = 0; q < K; q++) {
    int best_i = 0; float best_s = -FLT_MAX;
    for (int i = 0; i < N_img; i++) {
      if (used[i]) continue;
      float mx = -FLT_MAX;
      for (int p = 0; p < n_phr; p++) {
        float dot = 0.0f;
        for (int d = 0; d < D; d++) dot += img_h[(size_t)i * (size_t)D + (size_t)d] * phr_emb_h[(size_t)p * (size_t)D + (size_t)d];
        if (dot > mx) mx = dot;
      }
      if (mx > best_s) { best_s = mx; best_i = i; }
    }
    used[best_i] = 1;
    memcpy(q_sel_h + (size_t)q * (size_t)D, img_h + (size_t)best_i * (size_t)D, (size_t)D * sizeof(float));
    ref_sel_h[q * 2 + 0] = ((float)(best_i % Wf) + 0.5f) / (float)Wf;
    ref_sel_h[q * 2 + 1] = ((float)(best_i / Wf) + 0.5f) / (float)Hf;
  }
  free(used);

  // Shared Cross-Modal Deformable DETR Decoder
  if (ec_p_buf_alloc(ctx, &b_q,   (size_t)K * (size_t)D) != 0) goto cleanup;
  if (ec_p_buf_alloc(ctx, &b_ref, (size_t)K * 2u)        != 0) goto cleanup;
  if (ec_p_buf_upload(ctx, &b_q,   q_sel_h,   (size_t)K * (size_t)D) != 0) goto cleanup;
  if (ec_p_buf_upload(ctx, &b_ref, ref_sel_h, (size_t)K * 2u)        != 0) goto cleanup;

  ec_p_feat_t lvls[3] = {
    { b_p[0].data, D, H_l[0], W_l[0] },
    { b_p[1].data, D, H_l[1], W_l[1] },
    { b_p[2].data, D, H_l[2], W_l[2] },
  };
  for (int l = 0; l < m->cfg.dec_layers; l++) {
    if (ec_p_detr_decoder_layer_forward(ctx, &m->dec[l], b_q.data, K, b_ref.data, lvls,
                                        b_img_hwc.data, N_img, b_txt.data, n_phr) != 0) goto cleanup;
  }

  // Contrastive Text-Query Scoring + Box MLP
  if (ec_p_buf_alloc(ctx, &b_cls_p, (size_t)K * (size_t)D) != 0) goto cleanup;
  if (ec_p_buf_alloc(ctx, &b_b1,    (size_t)K * (size_t)D) != 0) goto cleanup;
  if (ec_p_buf_alloc(ctx, &b_b2,    (size_t)K * 4u)        != 0) goto cleanup;
  if (ec_p_linear(ctx, b_q.data,  &m->cls_w,     &m->cls_b,     NULL, b_cls_p.data, K, D, D, EC_P_ACT_NONE) != 0) goto cleanup;
  if (ec_p_linear(ctx, b_q.data,  &m->box_fc1_w, &m->box_fc1_b, NULL, b_b1.data,    K, D, D, EC_P_ACT_GELU) != 0) goto cleanup;
  if (ec_p_linear(ctx, b_b1.data, &m->box_fc2_w, &m->box_fc2_b, NULL, b_b2.data,    K, 4, D, EC_P_ACT_NONE) != 0) goto cleanup;

  cls_p_h = (float *)malloc((size_t)K * (size_t)D * sizeof(float));
  box_h   = (float *)malloc((size_t)K * 4u * sizeof(float));
  if (!cls_p_h || !box_h) goto cleanup;
  if (ec_p_buf_download(ctx, cls_p_h, &b_cls_p, (size_t)K * (size_t)D) != 0) goto cleanup;
  if (ec_p_buf_download(ctx, box_h,   &b_b2,    (size_t)K * 4u)        != 0) goto cleanup;

  out_res->dets = (ec_p_det_t *)calloc((size_t)K, sizeof(ec_p_det_t));
  if (!out_res->dets) goto cleanup;
  int n_out = 0;
  float inv_sqrt_d = 1.0f / sqrtf((float)D);
  for (int q = 0; q < K; q++) {
    int best_p = 0; float best_sc = 0.0f;
    for (int p = 0; p < n_phr; p++) {
      float dot = 0.0f;
      for (int d = 0; d < D; d++) dot += cls_p_h[(size_t)q * (size_t)D + (size_t)d] * phr_emb_h[(size_t)p * (size_t)D + (size_t)d];
      float sc = ec_p_sigmoidf(dot * inv_sqrt_d + 0.8f);
      if (sc > best_sc) { best_sc = sc; best_p = p; }
    }
    if (best_sc >= score_thresh) {
      float cxcywh[4] = {
        ec_p_sigmoidf(box_h[q * 4 + 0]), ec_p_sigmoidf(box_h[q * 4 + 1]),
        ec_p_sigmoidf(box_h[q * 4 + 2]), ec_p_sigmoidf(box_h[q * 4 + 3])
      };
      float xyxy[4];
      ec_p_cxcywh_to_xyxy(cxcywh, xyxy, (float)out_W, (float)out_H);
      out_res->dets[n_out].x1 = xyxy[0]; out_res->dets[n_out].y1 = xyxy[1];
      out_res->dets[n_out].x2 = xyxy[2]; out_res->dets[n_out].y2 = xyxy[3];
      out_res->dets[n_out].score = best_sc;
      out_res->dets[n_out].class_id = best_p;
      out_res->dets[n_out].track_id = -1;
      n_out++;
    }
  }
  qsort(out_res->dets, (size_t)n_out, sizeof(ec_p_det_t), cmp_det_desc_l);
  if (max_dets > 0 && n_out > max_dets) n_out = max_dets;
  out_res->n_dets = n_out;
  rc = 0;

cleanup:
  free(phr_emb_h); free(img_h); free(q_sel_h); free(ref_sel_h); free(cls_p_h); free(box_h);
  ec_p_buf_free(&b_vit);
  for (int l = 0; l < 3; l++) ec_p_buf_free(&b_p[l]);
  ec_p_buf_free(&b_txt); ec_p_buf_free(&b_tq); ec_p_buf_free(&b_tk); ec_p_buf_free(&b_tv);
  ec_p_buf_free(&b_to); ec_p_buf_free(&b_t2);
  ec_p_buf_free(&b_img_hwc); ec_p_buf_free(&b_fq); ec_p_buf_free(&b_fk); ec_p_buf_free(&b_fv);
  ec_p_buf_free(&b_fo); ec_p_buf_free(&b_ft);
  ec_p_buf_free(&b_q); ec_p_buf_free(&b_ref); ec_p_buf_free(&b_cls_p); ec_p_buf_free(&b_b1); ec_p_buf_free(&b_b2);
  return rc;
}

// ---------------------------------------------------------------------------
// 4. Paradigm C: YOLOv11 / YOLOv12 (CSP-PAN + C3k2 + SPPF + C2PSA + DFL + NMS)
// ---------------------------------------------------------------------------

static int run_yolo_family(
    ec_detect_model_t *m, const float *img_dev, int out_H, int out_W,
    float score_thresh, float iou_thresh, int max_dets, ec_detect_result_t *out_res) {
  ec_p_ctx_t *ctx = m->ctx;
  const int S = m->cfg.img_size, D = m->cfg.dim, RM = m->cfg.reg_max, NC = m->cfg.num_classes;
  int H1 = S / 2, H2 = S / 4;
  int Hs[3] = { S / 8, S / 16, S / 32 };
  int strides[3] = { 8, 16, 32 };

  ec_p_buf_t b_st = {0}, b_s2 = {0}, b_raw[3] = {{0}}, b_p[3] = {{0}};
  ec_p_buf_t b_mp1 = {0}, b_mp2 = {0}, b_mp3 = {0}, b_cat01 = {0}, b_cat23 = {0}, b_sppf_in = {0}, b_psa = {0};
  ec_p_buf_t b_up5 = {0}, b_cat4 = {0}, b_n4 = {0}, b_up4 = {0}, b_cat3 = {0}, b_o[3] = {{0}};
  ec_p_buf_t b_dn3 = {0}, b_cat4b = {0}, b_dn4 = {0}, b_cat5b = {0};
  ec_p_det_t *raw_dets = NULL;
  int rc = -1;

  if (ec_p_buf_alloc(ctx, &b_st, (size_t)D * (size_t)H1 * (size_t)H1) != 0) goto cleanup;
  if (ec_p_buf_alloc(ctx, &b_s2, (size_t)D * (size_t)H2 * (size_t)H2) != 0) goto cleanup;
  for (int l = 0; l < 3; l++) {
    size_t nl = (size_t)D * (size_t)Hs[l] * (size_t)Hs[l];
    if (ec_p_buf_alloc(ctx, &b_raw[l], nl) != 0 || ec_p_buf_alloc(ctx, &b_p[l], nl) != 0 ||
        ec_p_buf_alloc(ctx, &b_o[l], nl) != 0) goto cleanup;
  }

  // Backbone + C3k2 stages
  if (ec_p_conv2d(ctx, img_dev,    &m->stem_w, &m->stem_b, b_st.data,     3, S,  S,  D, 3, 3, 2, 2, 1, 1, 1, 1, 1, EC_P_ACT_SILU) != 0) goto cleanup;
  if (ec_p_conv2d(ctx, b_st.data,  &m->s2_w,   &m->s2_b,   b_s2.data,     D, H1, H1, D, 3, 3, 2, 2, 1, 1, 1, 1, 1, EC_P_ACT_SILU) != 0) goto cleanup;
  if (ec_p_conv2d(ctx, b_s2.data,  &m->s3_w,   &m->s3_b,   b_raw[0].data, D, H2, H2, D, 3, 3, 2, 2, 1, 1, 1, 1, 1, EC_P_ACT_SILU) != 0) goto cleanup;
  if (ec_p_c3k2_forward(ctx, &m->y_c3[0], b_raw[0].data, b_p[0].data, Hs[0], Hs[0]) != 0) goto cleanup;
  if (ec_p_conv2d(ctx, b_p[0].data,&m->s4_w,   &m->s4_b,   b_raw[1].data, D, Hs[0], Hs[0], D, 3, 3, 2, 2, 1, 1, 1, 1, 1, EC_P_ACT_SILU) != 0) goto cleanup;
  if (ec_p_c3k2_forward(ctx, &m->y_c3[1], b_raw[1].data, b_p[1].data, Hs[1], Hs[1]) != 0) goto cleanup;
  if (ec_p_conv2d(ctx, b_p[1].data,&m->s5_w,   &m->s5_b,   b_raw[2].data, D, Hs[1], Hs[1], D, 3, 3, 2, 2, 1, 1, 1, 1, 1, EC_P_ACT_SILU) != 0) goto cleanup;
  if (ec_p_c3k2_forward(ctx, &m->y_c3[2], b_raw[2].data, b_p[2].data, Hs[2], Hs[2]) != 0) goto cleanup;

  // SPPF (3 cascaded 5x5 maxpools + concat 4*D -> 1x1 conv)
  {
    size_t n5 = (size_t)D * (size_t)Hs[2] * (size_t)Hs[2];
    if (ec_p_buf_alloc(ctx, &b_mp1, n5) != 0 || ec_p_buf_alloc(ctx, &b_mp2, n5) != 0 ||
        ec_p_buf_alloc(ctx, &b_mp3, n5) != 0 || ec_p_buf_alloc(ctx, &b_cat01, 2u * n5) != 0 ||
        ec_p_buf_alloc(ctx, &b_cat23, 2u * n5) != 0 || ec_p_buf_alloc(ctx, &b_sppf_in, 4u * n5) != 0) goto cleanup;
    if (ec_p_maxpool2d(ctx, b_p[2].data, b_mp1.data, D, Hs[2], Hs[2], 5, 1, 2) != 0) goto cleanup;
    if (ec_p_maxpool2d(ctx, b_mp1.data,  b_mp2.data, D, Hs[2], Hs[2], 5, 1, 2) != 0) goto cleanup;
    if (ec_p_maxpool2d(ctx, b_mp2.data,  b_mp3.data, D, Hs[2], Hs[2], 5, 1, 2) != 0) goto cleanup;
    if (ec_p_concat_c(ctx, b_p[2].data, D, b_mp1.data, D, b_cat01.data, Hs[2], Hs[2]) != 0) goto cleanup;
    if (ec_p_concat_c(ctx, b_mp2.data,  D, b_mp3.data, D, b_cat23.data, Hs[2], Hs[2]) != 0) goto cleanup;
    if (ec_p_concat_c(ctx, b_cat01.data, 2 * D, b_cat23.data, 2 * D, b_sppf_in.data, Hs[2], Hs[2]) != 0) goto cleanup;
    if (ec_p_conv2d(ctx, b_sppf_in.data, &m->y_sppf_w, &m->y_sppf_b, b_p[2].data,
                    4 * D, Hs[2], Hs[2], D, 1, 1, 1, 1, 0, 0, 1, 1, 1, EC_P_ACT_SILU) != 0) goto cleanup;
  }

  // C2PSA (YOLOv11) / Area Attention (YOLOv12) reusing shared ViT block on P5!
  if (m->n_vit > 0) {
    size_t n5 = (size_t)D * (size_t)Hs[2] * (size_t)Hs[2];
    if (ec_p_buf_alloc(ctx, &b_psa, n5) != 0) goto cleanup;
    if (ec_p_chw_to_hwc(ctx, b_p[2].data, b_psa.data, D, Hs[2], Hs[2]) != 0) goto cleanup;
    if (ec_p_vit_block_forward(ctx, &m->vit[0], b_psa.data, b_psa.data, Hs[2], Hs[2]) != 0) goto cleanup;
    if (ec_p_hwc_to_chw(ctx, b_psa.data, b_p[2].data, D, Hs[2], Hs[2]) != 0) goto cleanup;
  }

  // CSP-PAN Multi-Scale Neck (Top-down + Bottom-up)
  {
    size_t n3 = (size_t)D * (size_t)Hs[0] * (size_t)Hs[0];
    size_t n4 = (size_t)D * (size_t)Hs[1] * (size_t)Hs[1];
    size_t n5 = (size_t)D * (size_t)Hs[2] * (size_t)Hs[2];
    if (ec_p_buf_alloc(ctx, &b_up5, n4) != 0 || ec_p_buf_alloc(ctx, &b_cat4, 2u * n4) != 0 ||
        ec_p_buf_alloc(ctx, &b_n4,  n4) != 0 || ec_p_buf_alloc(ctx, &b_up4,  n3) != 0 ||
        ec_p_buf_alloc(ctx, &b_cat3, 2u * n3) != 0 || ec_p_buf_alloc(ctx, &b_dn3, n4) != 0 ||
        ec_p_buf_alloc(ctx, &b_cat4b, 2u * n4) != 0 || ec_p_buf_alloc(ctx, &b_dn4, n5) != 0 ||
        ec_p_buf_alloc(ctx, &b_cat5b, 2u * n5) != 0) goto cleanup;

    // Top-down P5 -> N4 -> O3
    if (ec_p_bilinear_resize(ctx, b_p[2].data, b_up5.data, D, Hs[2], Hs[2], Hs[1], Hs[1], 0) != 0) goto cleanup;
    if (ec_p_concat_c(ctx, b_p[1].data, D, b_up5.data, D, b_cat4.data, Hs[1], Hs[1]) != 0) goto cleanup;
    if (ec_p_c3k2_forward(ctx, &m->y_pan[0], b_cat4.data, b_n4.data, Hs[1], Hs[1]) != 0) goto cleanup;

    if (ec_p_bilinear_resize(ctx, b_n4.data, b_up4.data, D, Hs[1], Hs[1], Hs[0], Hs[0], 0) != 0) goto cleanup;
    if (ec_p_concat_c(ctx, b_p[0].data, D, b_up4.data, D, b_cat3.data, Hs[0], Hs[0]) != 0) goto cleanup;
    if (ec_p_c3k2_forward(ctx, &m->y_pan[1], b_cat3.data, b_o[0].data, Hs[0], Hs[0]) != 0) goto cleanup;

    // Bottom-up O3 -> O4 -> O5
    if (ec_p_conv2d(ctx, b_o[0].data, &m->y_dn3_w, &m->y_dn3_b, b_dn3.data,
                    D, Hs[0], Hs[0], D, 3, 3, 2, 2, 1, 1, 1, 1, 1, EC_P_ACT_SILU) != 0) goto cleanup;
    if (ec_p_concat_c(ctx, b_dn3.data, D, b_n4.data, D, b_cat4b.data, Hs[1], Hs[1]) != 0) goto cleanup;
    if (ec_p_c3k2_forward(ctx, &m->y_pan[2], b_cat4b.data, b_o[1].data, Hs[1], Hs[1]) != 0) goto cleanup;

    if (ec_p_conv2d(ctx, b_o[1].data, &m->y_dn4_w, &m->y_dn4_b, b_dn4.data,
                    D, Hs[1], Hs[1], D, 3, 3, 2, 2, 1, 1, 1, 1, 1, EC_P_ACT_SILU) != 0) goto cleanup;
    if (ec_p_concat_c(ctx, b_dn4.data, D, b_p[2].data, D, b_cat5b.data, Hs[2], Hs[2]) != 0) goto cleanup;
    if (ec_p_c3k2_forward(ctx, &m->y_pan[3], b_cat5b.data, b_o[2].data, Hs[2], Hs[2]) != 0) goto cleanup;
  }

  // Decoupled Anchor-Free Box (DFL) + Class + Optional Pose (17-kpt) / OBB Angle Heads -> NMS
  const int is_pose = (m->cfg.arch == EC_P_ARCH_YOLOV11_POSE && m->cfg.num_kpts > 0);
  const int is_obb  = (m->cfg.arch == EC_P_ARCH_YOLOV11_OBB);
  const int NK = is_pose ? m->cfg.num_kpts : 0;
  int max_raw = Hs[0] * Hs[0] + Hs[1] * Hs[1] + Hs[2] * Hs[2];
  raw_dets = (ec_p_det_t *)calloc((size_t)max_raw, sizeof(ec_p_det_t));
  float *raw_kpts = is_pose ? (float *)calloc((size_t)max_raw * (size_t)NK * 3u, sizeof(float)) : NULL;
  if (!raw_dets || (is_pose && !raw_kpts)) { free(raw_kpts); goto cleanup; }
  int n_raw = 0;

  float sx = (float)out_W / (float)S;
  float sy = (float)out_H / (float)S;

  for (int l = 0; l < 3; l++) {
    int Hl = Hs[l], Wl = Hs[l], Nl = Hl * Wl;
    ec_p_buf_t bb1 = {0}, bb2 = {0}, bb_hwc = {0}, b_ltrb = {0}, bc1 = {0}, bc2 = {0}, bc_hwc = {0};
    ec_p_buf_t bk1 = {0}, bk2 = {0}, bk_hwc = {0}, ba1 = {0}, ba2 = {0};
    float *ltrb_h = NULL, *cls_h = NULL, *kpt_h = NULL, *ang_h = NULL;
    int lrc = -1;
    if (ec_p_buf_alloc(ctx, &bb1,    (size_t)D * (size_t)Nl)          != 0) goto lvl_clean;
    if (ec_p_buf_alloc(ctx, &bb2,    (size_t)(4 * RM) * (size_t)Nl)   != 0) goto lvl_clean;
    if (ec_p_buf_alloc(ctx, &bb_hwc, (size_t)Nl * (size_t)(4 * RM))   != 0) goto lvl_clean;
    if (ec_p_buf_alloc(ctx, &b_ltrb, (size_t)Nl * 4u)                 != 0) goto lvl_clean;
    if (ec_p_buf_alloc(ctx, &bc1,    (size_t)D * (size_t)Nl)          != 0) goto lvl_clean;
    if (ec_p_buf_alloc(ctx, &bc2,    (size_t)NC * (size_t)Nl)         != 0) goto lvl_clean;
    if (ec_p_buf_alloc(ctx, &bc_hwc, (size_t)Nl * (size_t)NC)         != 0) goto lvl_clean;

    if (ec_p_conv2d(ctx, b_o[l].data, &m->y_box1_w[l], &m->y_box1_b[l], bb1.data, D, Hl, Wl, D, 3, 3, 1, 1, 1, 1, 1, 1, 1, EC_P_ACT_SILU) != 0) goto lvl_clean;
    if (ec_p_conv2d(ctx, bb1.data,    &m->y_box2_w[l], &m->y_box2_b[l], bb2.data, D, Hl, Wl, 4 * RM, 1, 1, 1, 1, 0, 0, 1, 1, 1, EC_P_ACT_NONE) != 0) goto lvl_clean;
    if (ec_p_chw_to_hwc(ctx, bb2.data, bb_hwc.data, 4 * RM, Hl, Wl) != 0) goto lvl_clean;
    if (ec_p_dfl_decode(ctx, bb_hwc.data, b_ltrb.data, Nl, RM) != 0) goto lvl_clean;

    if (ec_p_conv2d(ctx, b_o[l].data, &m->y_cls1_w[l], &m->y_cls1_b[l], bc1.data, D, Hl, Wl, D, 3, 3, 1, 1, 1, 1, 1, 1, 1, EC_P_ACT_SILU) != 0) goto lvl_clean;
    if (ec_p_conv2d(ctx, bc1.data,    &m->y_cls2_w[l], &m->y_cls2_b[l], bc2.data, D, Hl, Wl, NC, 1, 1, 1, 1, 0, 0, 1, 1, 1, EC_P_ACT_NONE) != 0) goto lvl_clean;
    if (ec_p_chw_to_hwc(ctx, bc2.data, bc_hwc.data, NC, Hl, Wl) != 0) goto lvl_clean;

    if (is_pose) {
      if (ec_p_buf_alloc(ctx, &bk1,    (size_t)D * (size_t)Nl)          != 0) goto lvl_clean;
      if (ec_p_buf_alloc(ctx, &bk2,    (size_t)(NK * 3) * (size_t)Nl)   != 0) goto lvl_clean;
      if (ec_p_buf_alloc(ctx, &bk_hwc, (size_t)Nl * (size_t)(NK * 3))   != 0) goto lvl_clean;
      if (ec_p_conv2d(ctx, b_o[l].data, &m->y_kpt1_w[l], &m->y_kpt1_b[l], bk1.data, D, Hl, Wl, D, 3, 3, 1, 1, 1, 1, 1, 1, 1, EC_P_ACT_SILU) != 0) goto lvl_clean;
      if (ec_p_conv2d(ctx, bk1.data,    &m->y_kpt2_w[l], &m->y_kpt2_b[l], bk2.data, D, Hl, Wl, NK * 3, 1, 1, 1, 1, 0, 0, 1, 1, 1, EC_P_ACT_NONE) != 0) goto lvl_clean;
      if (ec_p_chw_to_hwc(ctx, bk2.data, bk_hwc.data, NK * 3, Hl, Wl) != 0) goto lvl_clean;
      kpt_h = (float *)malloc((size_t)Nl * (size_t)(NK * 3) * sizeof(float));
      if (!kpt_h || ec_p_buf_download(ctx, kpt_h, &bk_hwc, (size_t)Nl * (size_t)(NK * 3)) != 0) goto lvl_clean;
    } else if (is_obb) {
      if (ec_p_buf_alloc(ctx, &ba1, (size_t)D * (size_t)Nl) != 0) goto lvl_clean;
      if (ec_p_buf_alloc(ctx, &ba2, (size_t)Nl)             != 0) goto lvl_clean;
      if (ec_p_conv2d(ctx, b_o[l].data, &m->y_ang1_w[l], &m->y_ang1_b[l], ba1.data, D, Hl, Wl, D, 3, 3, 1, 1, 1, 1, 1, 1, 1, EC_P_ACT_SILU) != 0) goto lvl_clean;
      if (ec_p_conv2d(ctx, ba1.data,    &m->y_ang2_w[l], &m->y_ang2_b[l], ba2.data, D, Hl, Wl, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, EC_P_ACT_NONE) != 0) goto lvl_clean;
      ang_h = (float *)malloc((size_t)Nl * sizeof(float));
      if (!ang_h || ec_p_buf_download(ctx, ang_h, &ba2, (size_t)Nl) != 0) goto lvl_clean;
    }

    ltrb_h = (float *)malloc((size_t)Nl * 4u * sizeof(float));
    cls_h  = (float *)malloc((size_t)Nl * (size_t)NC * sizeof(float));
    if (!ltrb_h || !cls_h) goto lvl_clean;
    if (ec_p_buf_download(ctx, ltrb_h, &b_ltrb, (size_t)Nl * 4u)         != 0) goto lvl_clean;
    if (ec_p_buf_download(ctx, cls_h,  &bc_hwc, (size_t)Nl * (size_t)NC) != 0) goto lvl_clean;

    float st = (float)strides[l];
    for (int y = 0; y < Hl; y++) {
      for (int x = 0; x < Wl; x++) {
        int i = y * Wl + x;
        int best_c = 0; float best_p = 0.0f;
        for (int c = 0; c < NC; c++) {
          float p = ec_p_sigmoidf(cls_h[(size_t)i * (size_t)NC + (size_t)c]);
          if (p > best_p) { best_p = p; best_c = c; }
        }
        if (best_p >= score_thresh && n_raw < max_raw) {
          float cx = ((float)x + 0.5f) * st;
          float cy = ((float)y + 0.5f) * st;
          float x1 = (cx - ltrb_h[i * 4 + 0] * st) * sx;
          float y1 = (cy - ltrb_h[i * 4 + 1] * st) * sy;
          float x2 = (cx + ltrb_h[i * 4 + 2] * st) * sx;
          float y2 = (cy + ltrb_h[i * 4 + 3] * st) * sy;
          if (x1 < 0.0f) x1 = 0.0f;
          if (y1 < 0.0f) y1 = 0.0f;
          if (x2 > (float)out_W) x2 = (float)out_W;
          if (y2 > (float)out_H) y2 = (float)out_H;
          if (x2 > x1 + 1.0f && y2 > y1 + 1.0f) {
            raw_dets[n_raw].x1 = x1; raw_dets[n_raw].y1 = y1;
            raw_dets[n_raw].x2 = x2; raw_dets[n_raw].y2 = y2;
            raw_dets[n_raw].score = best_p;
            raw_dets[n_raw].class_id = best_c;
            raw_dets[n_raw].track_id = -1;
            raw_dets[n_raw].aux_idx = n_raw;
            if (is_obb && ang_h) {
              raw_dets[n_raw].angle_rad = (ec_p_sigmoidf(ang_h[i]) - 0.25f) * 3.1415926535f;
              raw_dets[n_raw].has_obb = 1;
            }
            if (is_pose && kpt_h) {
              float *dk = raw_kpts + (size_t)n_raw * (size_t)NK * 3u;
              const float *sk = kpt_h + (size_t)i * (size_t)NK * 3u;
              for (int k = 0; k < NK; k++) {
                float kx = (((float)x + 0.5f) + sk[k * 3 + 0] * 2.0f) * st * sx;
                float ky = (((float)y + 0.5f) + sk[k * 3 + 1] * 2.0f) * st * sy;
                if (kx < 0.0f) kx = 0.0f;
                if (kx > (float)out_W) kx = (float)out_W;
                if (ky < 0.0f) ky = 0.0f;
                if (ky > (float)out_H) ky = (float)out_H;
                dk[k * 3 + 0] = kx;
                dk[k * 3 + 1] = ky;
                dk[k * 3 + 2] = ec_p_sigmoidf(sk[k * 3 + 2]);
              }
            }
            n_raw++;
          }
        }
      }
    }
    lrc = 0;

lvl_clean:
    free(ltrb_h); free(cls_h); free(kpt_h); free(ang_h);
    ec_p_buf_free(&bb1); ec_p_buf_free(&bb2); ec_p_buf_free(&bb_hwc); ec_p_buf_free(&b_ltrb);
    ec_p_buf_free(&bc1); ec_p_buf_free(&bc2); ec_p_buf_free(&bc_hwc);
    ec_p_buf_free(&bk1); ec_p_buf_free(&bk2); ec_p_buf_free(&bk_hwc);
    ec_p_buf_free(&ba1); ec_p_buf_free(&ba2);
    if (lrc != 0) { free(raw_kpts); goto cleanup; }
  }

  int cap_keep = (max_dets > 0) ? max_dets : 64;
  out_res->dets = (ec_p_det_t *)calloc((size_t)cap_keep, sizeof(ec_p_det_t));
  if (!out_res->dets) { free(raw_kpts); goto cleanup; }
  int kept = is_obb
                 ? ec_p_nms_obb(raw_dets, n_raw, score_thresh, iou_thresh, 0, cap_keep, out_res->dets)
                 : ec_p_nms(ctx, raw_dets, n_raw, score_thresh, iou_thresh, 0, cap_keep, out_res->dets);
  if (kept < 0) { free(raw_kpts); goto cleanup; }
  out_res->n_dets = kept;
  if (is_pose && kept > 0) {
    out_res->keypoints = (float *)calloc((size_t)kept * (size_t)NK * 3u, sizeof(float));
    if (!out_res->keypoints) { free(raw_kpts); goto cleanup; }
    out_res->num_kpts = NK;
    for (int i = 0; i < kept; i++) {
      int ai = out_res->dets[i].aux_idx;
      if (ai >= 0 && ai < n_raw) {
        memcpy(out_res->keypoints + (size_t)i * (size_t)NK * 3u,
               raw_kpts + (size_t)ai * (size_t)NK * 3u,
               (size_t)NK * 3u * sizeof(float));
      }
    }
  }
  free(raw_kpts);
  rc = 0;

cleanup:
  free(raw_dets);
  ec_p_buf_free(&b_st); ec_p_buf_free(&b_s2);
  for (int l = 0; l < 3; l++) { ec_p_buf_free(&b_raw[l]); ec_p_buf_free(&b_p[l]); ec_p_buf_free(&b_o[l]); }
  ec_p_buf_free(&b_mp1); ec_p_buf_free(&b_mp2); ec_p_buf_free(&b_mp3);
  ec_p_buf_free(&b_cat01); ec_p_buf_free(&b_cat23); ec_p_buf_free(&b_sppf_in); ec_p_buf_free(&b_psa);
  ec_p_buf_free(&b_up5); ec_p_buf_free(&b_cat4); ec_p_buf_free(&b_n4); ec_p_buf_free(&b_up4);
  ec_p_buf_free(&b_cat3); ec_p_buf_free(&b_dn3); ec_p_buf_free(&b_cat4b); ec_p_buf_free(&b_dn4); ec_p_buf_free(&b_cat5b);
  return rc;
}

int ec_detect_run(
    ec_detect_model_t *m,
    const float *image_chw, int img_H, int img_W,
    const char *text_prompts,
    float score_thresh, float iou_thresh, int max_dets,
    ec_detect_result_t *out_res) {
  if (out_res) memset(out_res, 0, sizeof *out_res);
  if (!m || !image_chw || !out_res || img_H <= 0 || img_W <= 0) return -1;
  out_res->out_H = img_H;
  out_res->out_W = img_W;
  double t0 = ec_p_now_ms();

  ec_p_buf_t b_img = {0};
  if (upload_resized_img(m->ctx, image_chw, img_H, img_W, m->cfg.img_size, &b_img) != 0) return -1;

  int rc = -1;
  ec_p_arch_t a = m->cfg.arch;
  if (a == EC_P_ARCH_RTDETR || a == EC_P_ARCH_RFDETR || a == EC_P_ARCH_DFINE) {
    rc = run_detr_family(m, b_img.data, img_H, img_W, score_thresh, max_dets, out_res);
  } else if (a == EC_P_ARCH_GROUNDING_DINO || a == EC_P_ARCH_OWLV2) {
    rc = run_openvocab_family(m, b_img.data, img_H, img_W, text_prompts, score_thresh, max_dets, out_res);
  } else if (a == EC_P_ARCH_YOLOV11 || a == EC_P_ARCH_YOLOV12 ||
             a == EC_P_ARCH_YOLOV11_POSE || a == EC_P_ARCH_YOLOV11_OBB) {
    rc = run_yolo_family(m, b_img.data, img_H, img_W, score_thresh, iou_thresh, max_dets, out_res);
  }

  ec_p_ctx_sync(m->ctx);
  out_res->elapsed_ms = ec_p_now_ms() - t0;
  ec_p_buf_free(&b_img);
  if (rc != 0) ec_detect_result_free(out_res);
  return rc;
}

void ec_detect_result_free(ec_detect_result_t *res) {
  if (!res) return;
  free(res->dets);
  free(res->keypoints);
  memset(res, 0, sizeof *res);
}

// ---------------------------------------------------------------------------
// 5. Paradigm D: Depth Anything V2 / V3 (Shared ViT + DPT RefineNet Decoder)
// ---------------------------------------------------------------------------

int ec_depth_run(
    ec_detect_model_t *m,
    const float *image_chw, int img_H, int img_W,
    ec_depth_result_t *out_res) {
  if (out_res) memset(out_res, 0, sizeof *out_res);
  if (!m || !image_chw || !out_res || img_H <= 0 || img_W <= 0) return -1;
  if (m->cfg.arch != EC_P_ARCH_DEPTH_ANYTHING_V2 && m->cfg.arch != EC_P_ARCH_DEPTH_ANYTHING_V3) return -1;
  out_res->out_H = img_H;
  out_res->out_W = img_W;
  double t0 = ec_p_now_ms();

  ec_p_ctx_t *ctx = m->ctx;
  const int D = m->cfg.dim;
  ec_p_buf_t b_img = {0}, taps[4] = {{0}}, s[4] = {{0}}, f[3] = {{0}}, up = {0};
  ec_p_buf_t b_h1 = {0}, b_up_out = {0}, b_h2 = {0}, b_c1 = {0}, b_c2 = {0};
  int rc = -1;

  if (upload_resized_img(ctx, image_chw, img_H, img_W, m->cfg.img_size, &b_img) != 0) return -1;
  int Hf = 0, Wf = 0;
  if (run_vit_backbone(m, b_img.data, NULL, taps, &Hf, &Wf) != 0) goto cleanup;

  // DPT Reassemble 4 taps into multi-scale pyramid:
  // s[0]: 2x (ConvTranspose2d), s[1]: 1x (1x1), s[2]: 0.5x (stride 2), s[3]: 0.25x (stride 4)
  int H_s[4] = { Hf * 2, Hf, (Hf + 1) / 2, (Hf + 3) / 4 };
  int W_s[4] = { Wf * 2, Wf, (Wf + 1) / 2, (Wf + 3) / 4 };
  for (int i = 0; i < 4; i++) {
    if (H_s[i] < 1) H_s[i] = 1;
    if (W_s[i] < 1) W_s[i] = 1;
    if (ec_p_buf_alloc(ctx, &s[i], (size_t)D * (size_t)H_s[i] * (size_t)W_s[i]) != 0) goto cleanup;
  }
  int t0_idx = 0, t1_idx = (m->n_vit > 1) ? 1 : 0, t2_idx = (m->n_vit > 2) ? 2 : t1_idx, t3_idx = (m->n_vit > 3) ? 3 : t2_idx;
  if (ec_p_conv_transpose2d(ctx, taps[t0_idx].data, &m->dpt_re_w[0], &m->dpt_re_b[0], s[0].data,
                            D, Hf, Wf, D, 2, 2, 2, 2, 0, 0, EC_P_ACT_GELU) != 0) goto cleanup;
  if (ec_p_conv2d(ctx, taps[t1_idx].data, &m->dpt_re_w[1], &m->dpt_re_b[1], s[1].data,
                  D, Hf, Wf, D, 1, 1, 1, 1, 0, 0, 1, 1, 1, EC_P_ACT_GELU) != 0) goto cleanup;
  if (ec_p_conv2d(ctx, taps[t2_idx].data, &m->dpt_re_w[2], &m->dpt_re_b[2], s[2].data,
                  D, Hf, Wf, D, 3, 3, 2, 2, 1, 1, 1, 1, 1, EC_P_ACT_GELU) != 0) goto cleanup;
  if (ec_p_conv2d(ctx, taps[t3_idx].data, &m->dpt_re_w[3], &m->dpt_re_b[3], s[3].data,
                  D, Hf, Wf, D, 3, 3, 4, 4, 1, 1, 1, 1, 1, EC_P_ACT_GELU) != 0) goto cleanup;

  // Top-down RefineNet Fusion: s3 -> f2(H2) -> f1(H1) -> f0(H0)
  for (int stage = 2; stage >= 0; stage--) {
    int Ht = H_s[stage], Wt = W_s[stage];
    size_t nt = (size_t)D * (size_t)Ht * (size_t)Wt;
    const float *prev_ptr = (stage == 2) ? s[3].data : f[stage + 1].data;
    int Hp = (stage == 2) ? H_s[3] : H_s[stage + 1];
    int Wp = (stage == 2) ? W_s[3] : W_s[stage + 1];
    ec_p_buf_t b_sum = {0}, b_rc = {0};
    if (ec_p_buf_alloc(ctx, &up, nt) != 0 || ec_p_buf_alloc(ctx, &b_sum, nt) != 0 ||
        ec_p_buf_alloc(ctx, &b_rc, nt) != 0 || ec_p_buf_alloc(ctx, &f[stage], nt) != 0) {
      ec_p_buf_free(&up); ec_p_buf_free(&b_sum); ec_p_buf_free(&b_rc);
      goto cleanup;
    }
    int frc = ec_p_bilinear_resize(ctx, prev_ptr, up.data, D, Hp, Wp, Ht, Wt, 0);
    if (frc == 0) frc = ec_p_add(ctx, up.data, s[stage].data, b_sum.data, nt);
    if (frc == 0) frc = ec_p_conv2d(ctx, b_sum.data, &m->dpt_ref_w[stage], &m->dpt_ref_b[stage], b_rc.data,
                                    D, Ht, Wt, D, 3, 3, 1, 1, 1, 1, 1, 1, 1, EC_P_ACT_RELU);
    if (frc == 0) frc = ec_p_add(ctx, b_rc.data, b_sum.data, b_sum.data, nt);
    if (frc == 0) frc = ec_p_conv2d(ctx, b_sum.data, &m->dpt_out_w[stage], &m->dpt_out_b[stage], f[stage].data,
                                    D, Ht, Wt, D, 1, 1, 1, 1, 0, 0, 1, 1, 1, EC_P_ACT_NONE);
    ec_p_buf_free(&up); ec_p_buf_free(&b_sum); ec_p_buf_free(&b_rc);
    if (frc != 0) goto cleanup;
  }

  // Final Depth Head -> upsample to (img_H, img_W) -> non-negative ReLU depth
  int H0 = H_s[0], W0 = W_s[0];
  size_t n_out = (size_t)img_H * (size_t)img_W;
  if (ec_p_buf_alloc(ctx, &b_h1,     (size_t)D * (size_t)H0 * (size_t)W0) != 0) goto cleanup;
  if (ec_p_buf_alloc(ctx, &b_up_out, (size_t)D * n_out)                   != 0) goto cleanup;
  if (ec_p_buf_alloc(ctx, &b_h2,     n_out)                               != 0) goto cleanup;

  if (ec_p_conv2d(ctx, f[0].data, &m->dpt_h1_w, &m->dpt_h1_b, b_h1.data,
                  D, H0, W0, D, 3, 3, 1, 1, 1, 1, 1, 1, 1, EC_P_ACT_RELU) != 0) goto cleanup;
  if (ec_p_bilinear_resize(ctx, b_h1.data, b_up_out.data, D, H0, W0, img_H, img_W, 0) != 0) goto cleanup;
  if (ec_p_conv2d(ctx, b_up_out.data, &m->dpt_h2_w, &m->dpt_h2_b, b_h2.data,
                  D, img_H, img_W, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, EC_P_ACT_RELU) != 0) goto cleanup;

  out_res->depth = (float *)malloc(n_out * sizeof(float));
  if (!out_res->depth) goto cleanup;
  if (ec_p_buf_download(ctx, out_res->depth, &b_h2, n_out) != 0) goto cleanup;

  float mn = out_res->depth[0], mx = out_res->depth[0];
  for (size_t i = 1; i < n_out; i++) {
    if (out_res->depth[i] < mn) mn = out_res->depth[i];
    if (out_res->depth[i] > mx) mx = out_res->depth[i];
  }
  out_res->min_depth = mn;
  out_res->max_depth = mx;

  // Depth Anything V3 Auxiliary Confidence Head
  if (m->cfg.arch == EC_P_ARCH_DEPTH_ANYTHING_V3 && m->dpt_c1_w.host_ptr) {
    if (ec_p_buf_alloc(ctx, &b_c1, (size_t)D * (size_t)H0 * (size_t)W0) != 0) goto cleanup;
    if (ec_p_buf_alloc(ctx, &b_c2, n_out) != 0) goto cleanup;
    if (ec_p_conv2d(ctx, f[0].data, &m->dpt_c1_w, &m->dpt_c1_b, b_c1.data,
                    D, H0, W0, D, 3, 3, 1, 1, 1, 1, 1, 1, 1, EC_P_ACT_RELU) != 0) goto cleanup;
    if (ec_p_bilinear_resize(ctx, b_c1.data, b_up_out.data, D, H0, W0, img_H, img_W, 0) != 0) goto cleanup;
    if (ec_p_conv2d(ctx, b_up_out.data, &m->dpt_c2_w, &m->dpt_c2_b, b_c2.data,
                    D, img_H, img_W, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, EC_P_ACT_NONE) != 0) goto cleanup;
    out_res->confidence = (float *)malloc(n_out * sizeof(float));
    if (!out_res->confidence) goto cleanup;
    if (ec_p_buf_download(ctx, out_res->confidence, &b_c2, n_out) != 0) goto cleanup;
    for (size_t i = 0; i < n_out; i++) out_res->confidence[i] = ec_p_sigmoidf(out_res->confidence[i]);
  }
  rc = 0;

cleanup:
  ec_p_ctx_sync(ctx);
  out_res->elapsed_ms = ec_p_now_ms() - t0;
  ec_p_buf_free(&b_img);
  for (int i = 0; i < 4; i++) { ec_p_buf_free(&taps[i]); ec_p_buf_free(&s[i]); }
  for (int i = 0; i < 3; i++) ec_p_buf_free(&f[i]);
  ec_p_buf_free(&b_h1); ec_p_buf_free(&b_up_out); ec_p_buf_free(&b_h2);
  ec_p_buf_free(&b_c1); ec_p_buf_free(&b_c2);
  if (rc != 0) ec_depth_result_free(out_res);
  return rc;
}

void ec_depth_result_free(ec_depth_result_t *res) {
  if (!res) return;
  free(res->depth);
  free(res->confidence);
  memset(res, 0, sizeof *res);
}

// ---------------------------------------------------------------------------
// 6. Unified Fixture Generator for All 4 Detection & Depth Paradigm Families
// ---------------------------------------------------------------------------

static int add_vit_block_fix(ec_p_stb_t *b, const char *pfx, int idx, int D, int MLP, ec_dtype_t dt, uint32_t *sd) {
  char k[224]; int rc = 0;
  snprintf(k, sizeof k, "%s%d.ln1.weight",  pfx, idx); rc |= ec_p_stb_add_const(b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 1.0f);
  snprintf(k, sizeof k, "%s%d.ln1.bias",    pfx, idx); rc |= ec_p_stb_add_const(b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
  snprintf(k, sizeof k, "%s%d.qkv.weight",  pfx, idx); rc |= ec_p_stb_add_rand(b,  k, dt, 2, 3 * D, D, 0, 0, (*sd)++, 0.08f);
  snprintf(k, sizeof k, "%s%d.qkv.bias",    pfx, idx); rc |= ec_p_stb_add_const(b, k, EC_DTYPE_F32, 1, 3 * D, 0, 0, 0, 0.0f);
  snprintf(k, sizeof k, "%s%d.proj.weight", pfx, idx); rc |= ec_p_stb_add_rand(b,  k, dt, 2, D, D, 0, 0, (*sd)++, 0.08f);
  snprintf(k, sizeof k, "%s%d.proj.bias",   pfx, idx); rc |= ec_p_stb_add_const(b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
  snprintf(k, sizeof k, "%s%d.ln2.weight",  pfx, idx); rc |= ec_p_stb_add_const(b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 1.0f);
  snprintf(k, sizeof k, "%s%d.ln2.bias",    pfx, idx); rc |= ec_p_stb_add_const(b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
  snprintf(k, sizeof k, "%s%d.fc1.weight",  pfx, idx); rc |= ec_p_stb_add_rand(b,  k, dt, 2, MLP, D, 0, 0, (*sd)++, 0.08f);
  snprintf(k, sizeof k, "%s%d.fc1.bias",    pfx, idx); rc |= ec_p_stb_add_const(b, k, EC_DTYPE_F32, 1, MLP, 0, 0, 0, 0.0f);
  snprintf(k, sizeof k, "%s%d.fc2.weight",  pfx, idx); rc |= ec_p_stb_add_rand(b,  k, dt, 2, D, MLP, 0, 0, (*sd)++, 0.08f);
  snprintf(k, sizeof k, "%s%d.fc2.bias",    pfx, idx); rc |= ec_p_stb_add_const(b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
  return rc;
}

static int add_fpn_fix(ec_p_stb_t *b, const char *pfx, int D, ec_dtype_t dt, uint32_t *sd) {
  char k[224]; int rc = 0;
  snprintf(k, sizeof k, "%sup.weight",     pfx); rc |= ec_p_stb_add_rand(b,  k, dt, 4, D, D, 2, 2, (*sd)++, 0.08f);
  snprintf(k, sizeof k, "%sup.bias",       pfx); rc |= ec_p_stb_add_const(b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
  snprintf(k, sizeof k, "%sup_gn.weight",  pfx); rc |= ec_p_stb_add_const(b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 1.0f);
  snprintf(k, sizeof k, "%sup_gn.bias",    pfx); rc |= ec_p_stb_add_const(b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
  snprintf(k, sizeof k, "%smid.weight",    pfx); rc |= ec_p_stb_add_rand(b,  k, dt, 4, D, D, 1, 1, (*sd)++, 0.12f);
  snprintf(k, sizeof k, "%smid.bias",      pfx); rc |= ec_p_stb_add_const(b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
  snprintf(k, sizeof k, "%smid_gn.weight", pfx); rc |= ec_p_stb_add_const(b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 1.0f);
  snprintf(k, sizeof k, "%smid_gn.bias",   pfx); rc |= ec_p_stb_add_const(b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
  snprintf(k, sizeof k, "%sdn.weight",     pfx); rc |= ec_p_stb_add_rand(b,  k, dt, 4, D, D, 3, 3, (*sd)++, 0.08f);
  snprintf(k, sizeof k, "%sdn.bias",       pfx); rc |= ec_p_stb_add_const(b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
  snprintf(k, sizeof k, "%sdn_gn.weight",  pfx); rc |= ec_p_stb_add_const(b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 1.0f);
  snprintf(k, sizeof k, "%sdn_gn.bias",    pfx); rc |= ec_p_stb_add_const(b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
  return rc;
}

static int add_bifpn_fix(ec_p_stb_t *b, const char *pfx, int D, ec_dtype_t dt, uint32_t *sd) {
  char k[224]; int rc = 0;
  for (int i = 0; i < 4; i++) {
    snprintf(k, sizeof k, "%sdw%d.weight", pfx, i); rc |= ec_p_stb_add_rand(b,  k, dt, 4, D, 1, 3, 3, (*sd)++, 0.12f);
    snprintf(k, sizeof k, "%sdw%d.bias",   pfx, i); rc |= ec_p_stb_add_const(b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    snprintf(k, sizeof k, "%spw%d.weight", pfx, i); rc |= ec_p_stb_add_rand(b,  k, dt, 4, D, D, 1, 1, (*sd)++, 0.10f);
    snprintf(k, sizeof k, "%spw%d.bias",   pfx, i); rc |= ec_p_stb_add_const(b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    snprintf(k, sizeof k, "%sgn%d.weight", pfx, i); rc |= ec_p_stb_add_const(b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 1.0f);
    snprintf(k, sizeof k, "%sgn%d.bias",   pfx, i); rc |= ec_p_stb_add_const(b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
  }
  return rc;
}

static int add_c3k2_fix(ec_p_stb_t *b, const char *pfx, int Cin, int Cout, ec_dtype_t dt, uint32_t *sd) {
  char k[224]; int rc = 0;
  int Ch = Cout / 2;
  snprintf(k, sizeof k, "%scv1.weight", pfx); rc |= ec_p_stb_add_rand(b,  k, dt, 4, 2 * Ch, Cin, 1, 1, (*sd)++, 0.10f);
  snprintf(k, sizeof k, "%scv1.bias",   pfx); rc |= ec_p_stb_add_const(b, k, EC_DTYPE_F32, 1, 2 * Ch, 0, 0, 0, 0.0f);
  snprintf(k, sizeof k, "%sb1.weight",  pfx); rc |= ec_p_stb_add_rand(b,  k, dt, 4, Ch, Ch, 3, 3, (*sd)++, 0.10f);
  snprintf(k, sizeof k, "%sb1.bias",    pfx); rc |= ec_p_stb_add_const(b, k, EC_DTYPE_F32, 1, Ch, 0, 0, 0, 0.0f);
  snprintf(k, sizeof k, "%sb2.weight",  pfx); rc |= ec_p_stb_add_rand(b,  k, dt, 4, Ch, Ch, 3, 3, (*sd)++, 0.10f);
  snprintf(k, sizeof k, "%sb2.bias",    pfx); rc |= ec_p_stb_add_const(b, k, EC_DTYPE_F32, 1, Ch, 0, 0, 0, 0.0f);
  snprintf(k, sizeof k, "%scv2.weight", pfx); rc |= ec_p_stb_add_rand(b,  k, dt, 4, Cout, 3 * Ch, 1, 1, (*sd)++, 0.10f);
  snprintf(k, sizeof k, "%scv2.bias",   pfx); rc |= ec_p_stb_add_const(b, k, EC_DTYPE_F32, 1, Cout, 0, 0, 0, 0.0f);
  return rc;
}

static int add_detr_dec_fix(ec_p_stb_t *b, const char *pfx, int idx, int D, int MLP, int with_tx, ec_dtype_t dt, uint32_t *sd) {
  char k[224]; int rc = 0;
  int nH = 2, nL = 3, nP = 2;
  snprintf(k, sizeof k, "%s%d.sa_q.weight", pfx, idx); rc |= ec_p_stb_add_rand(b,  k, dt, 2, D, D, 0, 0, (*sd)++, 0.08f);
  snprintf(k, sizeof k, "%s%d.sa_q.bias",   pfx, idx); rc |= ec_p_stb_add_const(b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
  snprintf(k, sizeof k, "%s%d.sa_k.weight", pfx, idx); rc |= ec_p_stb_add_rand(b,  k, dt, 2, D, D, 0, 0, (*sd)++, 0.08f);
  snprintf(k, sizeof k, "%s%d.sa_k.bias",   pfx, idx); rc |= ec_p_stb_add_const(b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
  snprintf(k, sizeof k, "%s%d.sa_v.weight", pfx, idx); rc |= ec_p_stb_add_rand(b,  k, dt, 2, D, D, 0, 0, (*sd)++, 0.08f);
  snprintf(k, sizeof k, "%s%d.sa_v.bias",   pfx, idx); rc |= ec_p_stb_add_const(b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
  snprintf(k, sizeof k, "%s%d.sa_o.weight", pfx, idx); rc |= ec_p_stb_add_rand(b,  k, dt, 2, D, D, 0, 0, (*sd)++, 0.08f);
  snprintf(k, sizeof k, "%s%d.sa_o.bias",   pfx, idx); rc |= ec_p_stb_add_const(b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
  snprintf(k, sizeof k, "%s%d.ln1.weight",  pfx, idx); rc |= ec_p_stb_add_const(b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 1.0f);
  snprintf(k, sizeof k, "%s%d.ln1.bias",    pfx, idx); rc |= ec_p_stb_add_const(b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
  if (with_tx) {
    snprintf(k, sizeof k, "%s%d.tx_q.weight",  pfx, idx); rc |= ec_p_stb_add_rand(b,  k, dt, 2, D, D, 0, 0, (*sd)++, 0.08f);
    snprintf(k, sizeof k, "%s%d.tx_q.bias",    pfx, idx); rc |= ec_p_stb_add_const(b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    snprintf(k, sizeof k, "%s%d.tx_k.weight",  pfx, idx); rc |= ec_p_stb_add_rand(b,  k, dt, 2, D, D, 0, 0, (*sd)++, 0.08f);
    snprintf(k, sizeof k, "%s%d.tx_k.bias",    pfx, idx); rc |= ec_p_stb_add_const(b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    snprintf(k, sizeof k, "%s%d.tx_v.weight",  pfx, idx); rc |= ec_p_stb_add_rand(b,  k, dt, 2, D, D, 0, 0, (*sd)++, 0.08f);
    snprintf(k, sizeof k, "%s%d.tx_v.bias",    pfx, idx); rc |= ec_p_stb_add_const(b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    snprintf(k, sizeof k, "%s%d.tx_o.weight",  pfx, idx); rc |= ec_p_stb_add_rand(b,  k, dt, 2, D, D, 0, 0, (*sd)++, 0.08f);
    snprintf(k, sizeof k, "%s%d.tx_o.bias",    pfx, idx); rc |= ec_p_stb_add_const(b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    snprintf(k, sizeof k, "%s%d.ln_tx.weight", pfx, idx); rc |= ec_p_stb_add_const(b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 1.0f);
    snprintf(k, sizeof k, "%s%d.ln_tx.bias",   pfx, idx); rc |= ec_p_stb_add_const(b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
  }
  snprintf(k, sizeof k, "%s%d.deform.offset.weight", pfx, idx); rc |= ec_p_stb_add_rand(b,  k, dt, 2, nH * nL * nP * 2, D, 0, 0, (*sd)++, 0.08f);
  snprintf(k, sizeof k, "%s%d.deform.offset.bias",   pfx, idx); rc |= ec_p_stb_add_const(b, k, EC_DTYPE_F32, 1, nH * nL * nP * 2, 0, 0, 0, 0.0f);
  snprintf(k, sizeof k, "%s%d.deform.attn.weight",   pfx, idx); rc |= ec_p_stb_add_rand(b,  k, dt, 2, nH * nL * nP, D, 0, 0, (*sd)++, 0.08f);
  snprintf(k, sizeof k, "%s%d.deform.attn.bias",     pfx, idx); rc |= ec_p_stb_add_const(b, k, EC_DTYPE_F32, 1, nH * nL * nP, 0, 0, 0, 0.0f);
  snprintf(k, sizeof k, "%s%d.deform.val.weight",    pfx, idx); rc |= ec_p_stb_add_rand(b,  k, dt, 2, D, D, 0, 0, (*sd)++, 0.08f);
  snprintf(k, sizeof k, "%s%d.deform.val.bias",      pfx, idx); rc |= ec_p_stb_add_const(b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
  snprintf(k, sizeof k, "%s%d.deform.out.weight",    pfx, idx); rc |= ec_p_stb_add_rand(b,  k, dt, 2, D, D, 0, 0, (*sd)++, 0.08f);
  snprintf(k, sizeof k, "%s%d.deform.out.bias",      pfx, idx); rc |= ec_p_stb_add_const(b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
  snprintf(k, sizeof k, "%s%d.ln2.weight", pfx, idx); rc |= ec_p_stb_add_const(b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 1.0f);
  snprintf(k, sizeof k, "%s%d.ln2.bias",   pfx, idx); rc |= ec_p_stb_add_const(b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
  snprintf(k, sizeof k, "%s%d.fc1.weight", pfx, idx); rc |= ec_p_stb_add_rand(b,  k, dt, 2, MLP, D, 0, 0, (*sd)++, 0.08f);
  snprintf(k, sizeof k, "%s%d.fc1.bias",   pfx, idx); rc |= ec_p_stb_add_const(b, k, EC_DTYPE_F32, 1, MLP, 0, 0, 0, 0.0f);
  snprintf(k, sizeof k, "%s%d.fc2.weight", pfx, idx); rc |= ec_p_stb_add_rand(b,  k, dt, 2, D, MLP, 0, 0, (*sd)++, 0.08f);
  snprintf(k, sizeof k, "%s%d.fc2.bias",   pfx, idx); rc |= ec_p_stb_add_const(b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
  snprintf(k, sizeof k, "%s%d.ln3.weight", pfx, idx); rc |= ec_p_stb_add_const(b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 1.0f);
  snprintf(k, sizeof k, "%s%d.ln3.bias",   pfx, idx); rc |= ec_p_stb_add_const(b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
  return rc;
}

int ec_detect_write_fixture(const char *path, ec_p_arch_t arch, ec_dtype_t dt) {
  if (!path) return -1;
  ec_p_stb_t b = {0};
  const char *px = arch_prefix(arch);
  const int D = 32, MLP = 64, P = 8, G = 8, NC = 8, RM = 8, V = 256;
  char k[160], sub[64];
  int rc = 0;
  uint32_t sd = 2001u + (uint32_t)arch * 97u;

  if (arch == EC_P_ARCH_RTDETR || arch == EC_P_ARCH_RFDETR || arch == EC_P_ARCH_DFINE) {
    if (arch == EC_P_ARCH_RFDETR) {
      snprintf(k, sizeof k, "%spatch_embed.weight", px); rc |= ec_p_stb_add_rand(&b,  k, dt, 4, D, 3, P, P, sd++, 0.08f);
      snprintf(k, sizeof k, "%spatch_embed.bias", px);   rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
      snprintf(k, sizeof k, "%spos_embed", px);          rc |= ec_p_stb_add_rand(&b,  k, EC_DTYPE_F32, 2, G * G, D, 0, 0, sd++, 0.02f);
      snprintf(sub, sizeof sub, "%sblocks.", px);
      for (int i = 0; i < 2; i++) rc |= add_vit_block_fix(&b, sub, i, D, MLP, dt, &sd);
      snprintf(sub, sizeof sub, "%sfpn.", px);
      rc |= add_fpn_fix(&b, sub, D, dt, &sd);
    } else {
      snprintf(k, sizeof k, "%sstem.weight", px); rc |= ec_p_stb_add_rand(&b,  k, dt, 4, D, 3, 3, 3, sd++, 0.12f);
      snprintf(k, sizeof k, "%sstem.bias", px);   rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
      snprintf(k, sizeof k, "%ss2.weight", px);   rc |= ec_p_stb_add_rand(&b,  k, dt, 4, D, D, 3, 3, sd++, 0.10f);
      snprintf(k, sizeof k, "%ss2.bias", px);     rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
      snprintf(k, sizeof k, "%ss3.weight", px);   rc |= ec_p_stb_add_rand(&b,  k, dt, 4, D, D, 3, 3, sd++, 0.10f);
      snprintf(k, sizeof k, "%ss3.bias", px);     rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
      snprintf(k, sizeof k, "%ss4.weight", px);   rc |= ec_p_stb_add_rand(&b,  k, dt, 4, D, D, 3, 3, sd++, 0.10f);
      snprintf(k, sizeof k, "%ss4.bias", px);     rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
      snprintf(k, sizeof k, "%ss5.weight", px);   rc |= ec_p_stb_add_rand(&b,  k, dt, 4, D, D, 3, 3, sd++, 0.10f);
      snprintf(k, sizeof k, "%ss5.bias", px);     rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
      snprintf(sub, sizeof sub, "%shybrid_encoder.aifi.", px);
      rc |= add_vit_block_fix(&b, sub, 0, D, MLP, dt, &sd);
    }
    snprintf(sub, sizeof sub, "%shybrid_encoder.bifpn.", px);
    rc |= add_bifpn_fix(&b, sub, D, dt, &sd);
    snprintf(k, sizeof k, "%senc_score_head.weight", px); rc |= ec_p_stb_add_rand(&b,  k, dt, 2, NC, D, 0, 0, sd++, 0.12f);
    snprintf(k, sizeof k, "%senc_score_head.bias", px);   rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, NC, 0, 0, 0, 0.4f);
    snprintf(k, sizeof k, "%senc_box_head.weight", px);   rc |= ec_p_stb_add_rand(&b,  k, dt, 2, 4, D, 0, 0, sd++, 0.10f);
    snprintf(k, sizeof k, "%senc_box_head.bias", px);     rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, 4, 0, 0, 0, 0.0f);
    snprintf(sub, sizeof sub, "%sdec.", px);
    for (int l = 0; l < 2; l++) rc |= add_detr_dec_fix(&b, sub, l, D, MLP, 0, dt, &sd);
    snprintf(k, sizeof k, "%scls_head.weight", px); rc |= ec_p_stb_add_rand(&b,  k, dt, 2, NC, D, 0, 0, sd++, 0.12f);
    snprintf(k, sizeof k, "%scls_head.bias", px);   rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, NC, 0, 0, 0, 0.8f);
    snprintf(k, sizeof k, "%sbox_fc1.weight", px);  rc |= ec_p_stb_add_rand(&b,  k, dt, 2, D, D, 0, 0, sd++, 0.10f);
    snprintf(k, sizeof k, "%sbox_fc1.bias", px);    rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    if (arch == EC_P_ARCH_DFINE) {
      snprintf(k, sizeof k, "%sfdr_head.weight", px); rc |= ec_p_stb_add_rand(&b,  k, dt, 2, 4 * RM, D, 0, 0, sd++, 0.10f);
      snprintf(k, sizeof k, "%sfdr_head.bias", px);   rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, 4 * RM, 0, 0, 0, 0.0f);
    } else {
      snprintf(k, sizeof k, "%sbox_fc2.weight", px); rc |= ec_p_stb_add_rand(&b,  k, dt, 2, 4, D, 0, 0, sd++, 0.10f);
      snprintf(k, sizeof k, "%sbox_fc2.bias", px);   rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, 4, 0, 0, 0, -0.3f);
    }
  } else if (arch == EC_P_ARCH_GROUNDING_DINO || arch == EC_P_ARCH_OWLV2) {
    snprintf(k, sizeof k, "%spatch_embed.weight", px); rc |= ec_p_stb_add_rand(&b,  k, dt, 4, D, 3, P, P, sd++, 0.08f);
    snprintf(k, sizeof k, "%spatch_embed.bias", px);   rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    snprintf(k, sizeof k, "%spos_embed", px);          rc |= ec_p_stb_add_rand(&b,  k, EC_DTYPE_F32, 2, G * G, D, 0, 0, sd++, 0.02f);
    snprintf(sub, sizeof sub, "%sblocks.", px);
    for (int i = 0; i < 2; i++) rc |= add_vit_block_fix(&b, sub, i, D, MLP, dt, &sd);
    snprintf(sub, sizeof sub, "%sfpn.", px);
    rc |= add_fpn_fix(&b, sub, D, dt, &sd);
    snprintf(k, sizeof k, "%stext_backbone.emb.weight", px);  rc |= ec_p_stb_add_rand(&b,  k, EC_DTYPE_F32, 2, V, D, 0, 0, sd++, 0.35f);
    snprintf(k, sizeof k, "%stext_backbone.q.weight", px);    rc |= ec_p_stb_add_rand(&b,  k, dt, 2, D, D, 0, 0, sd++, 0.08f);
    snprintf(k, sizeof k, "%stext_backbone.q.bias", px);      rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    snprintf(k, sizeof k, "%stext_backbone.k.weight", px);    rc |= ec_p_stb_add_rand(&b,  k, dt, 2, D, D, 0, 0, sd++, 0.08f);
    snprintf(k, sizeof k, "%stext_backbone.k.bias", px);      rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    snprintf(k, sizeof k, "%stext_backbone.v.weight", px);    rc |= ec_p_stb_add_rand(&b,  k, dt, 2, D, D, 0, 0, sd++, 0.08f);
    snprintf(k, sizeof k, "%stext_backbone.v.bias", px);      rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    snprintf(k, sizeof k, "%stext_backbone.o.weight", px);    rc |= ec_p_stb_add_rand(&b,  k, dt, 2, D, D, 0, 0, sd++, 0.08f);
    snprintf(k, sizeof k, "%stext_backbone.o.bias", px);      rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    snprintf(k, sizeof k, "%stext_backbone.ln.weight", px);   rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 1.0f);
    snprintf(k, sizeof k, "%stext_backbone.ln.bias", px);     rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    snprintf(k, sizeof k, "%stext_backbone.proj.weight", px); rc |= ec_p_stb_add_rand(&b,  k, dt, 2, D, D, 0, 0, sd++, 0.12f);
    snprintf(k, sizeof k, "%stext_backbone.proj.bias", px);   rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    snprintf(k, sizeof k, "%sfus.q.weight", px);  rc |= ec_p_stb_add_rand(&b,  k, dt, 2, D, D, 0, 0, sd++, 0.08f);
    snprintf(k, sizeof k, "%sfus.q.bias", px);    rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    snprintf(k, sizeof k, "%sfus.k.weight", px);  rc |= ec_p_stb_add_rand(&b,  k, dt, 2, D, D, 0, 0, sd++, 0.08f);
    snprintf(k, sizeof k, "%sfus.k.bias", px);    rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    snprintf(k, sizeof k, "%sfus.v.weight", px);  rc |= ec_p_stb_add_rand(&b,  k, dt, 2, D, D, 0, 0, sd++, 0.08f);
    snprintf(k, sizeof k, "%sfus.v.bias", px);    rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    snprintf(k, sizeof k, "%sfus.o.weight", px);  rc |= ec_p_stb_add_rand(&b,  k, dt, 2, D, D, 0, 0, sd++, 0.08f);
    snprintf(k, sizeof k, "%sfus.o.bias", px);    rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    snprintf(k, sizeof k, "%sfus.ln.weight", px); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 1.0f);
    snprintf(k, sizeof k, "%sfus.ln.bias", px);   rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    snprintf(sub, sizeof sub, "%sdec.", px);
    for (int l = 0; l < 2; l++) rc |= add_detr_dec_fix(&b, sub, l, D, MLP, 1, dt, &sd);
    snprintf(k, sizeof k, "%scls_proj.weight", px); rc |= ec_p_stb_add_rand(&b,  k, dt, 2, D, D, 0, 0, sd++, 0.12f);
    snprintf(k, sizeof k, "%scls_proj.bias", px);   rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    snprintf(k, sizeof k, "%sbox_fc1.weight", px);  rc |= ec_p_stb_add_rand(&b,  k, dt, 2, D, D, 0, 0, sd++, 0.10f);
    snprintf(k, sizeof k, "%sbox_fc1.bias", px);    rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    snprintf(k, sizeof k, "%sbox_fc2.weight", px);  rc |= ec_p_stb_add_rand(&b,  k, dt, 2, 4, D, 0, 0, sd++, 0.10f);
    snprintf(k, sizeof k, "%sbox_fc2.bias", px);    rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, 4, 0, 0, 0, -0.3f);
  } else if (arch == EC_P_ARCH_YOLOV11 || arch == EC_P_ARCH_YOLOV12 ||
             arch == EC_P_ARCH_YOLOV11_POSE || arch == EC_P_ARCH_YOLOV11_OBB) {
    snprintf(k, sizeof k, "%sstem.weight", px); rc |= ec_p_stb_add_rand(&b,  k, dt, 4, D, 3, 3, 3, sd++, 0.12f);
    snprintf(k, sizeof k, "%sstem.bias", px);   rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    snprintf(k, sizeof k, "%ss2.weight", px);   rc |= ec_p_stb_add_rand(&b,  k, dt, 4, D, D, 3, 3, sd++, 0.10f);
    snprintf(k, sizeof k, "%ss2.bias", px);     rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    snprintf(k, sizeof k, "%ss3.weight", px);   rc |= ec_p_stb_add_rand(&b,  k, dt, 4, D, D, 3, 3, sd++, 0.10f);
    snprintf(k, sizeof k, "%ss3.bias", px);     rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    snprintf(k, sizeof k, "%ss4.weight", px);   rc |= ec_p_stb_add_rand(&b,  k, dt, 4, D, D, 3, 3, sd++, 0.10f);
    snprintf(k, sizeof k, "%ss4.bias", px);     rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    snprintf(k, sizeof k, "%ss5.weight", px);   rc |= ec_p_stb_add_rand(&b,  k, dt, 4, D, D, 3, 3, sd++, 0.10f);
    snprintf(k, sizeof k, "%ss5.bias", px);     rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    for (int i = 0; i < 3; i++) {
      snprintf(sub, sizeof sub, "%sc3k2.%d.", px, i);
      rc |= add_c3k2_fix(&b, sub, D, D, dt, &sd);
    }
    snprintf(k, sizeof k, "%ssppf.weight", px); rc |= ec_p_stb_add_rand(&b,  k, dt, 4, D, 4 * D, 1, 1, sd++, 0.08f);
    snprintf(k, sizeof k, "%ssppf.bias", px);   rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    snprintf(sub, sizeof sub, "%sc2psa.", px);
    rc |= add_vit_block_fix(&b, sub, 0, D, MLP, dt, &sd);
    for (int i = 0; i < 4; i++) {
      snprintf(sub, sizeof sub, "%span.%d.", px, i);
      rc |= add_c3k2_fix(&b, sub, 2 * D, D, dt, &sd);
    }
    snprintf(k, sizeof k, "%span.dn3.weight", px); rc |= ec_p_stb_add_rand(&b,  k, dt, 4, D, D, 3, 3, sd++, 0.10f);
    snprintf(k, sizeof k, "%span.dn3.bias", px);   rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    snprintf(k, sizeof k, "%span.dn4.weight", px); rc |= ec_p_stb_add_rand(&b,  k, dt, 4, D, D, 3, 3, sd++, 0.10f);
    snprintf(k, sizeof k, "%span.dn4.bias", px);   rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    for (int s = 0; s < 3; s++) {
      snprintf(k, sizeof k, "%sdetect.cv2.%d.0.weight", px, s); rc |= ec_p_stb_add_rand(&b,  k, dt, 4, D, D, 3, 3, sd++, 0.10f);
      snprintf(k, sizeof k, "%sdetect.cv2.%d.0.bias",   px, s); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
      snprintf(k, sizeof k, "%sdetect.cv2.%d.1.weight", px, s); rc |= ec_p_stb_add_rand(&b,  k, dt, 4, 4 * RM, D, 1, 1, sd++, 0.10f);
      snprintf(k, sizeof k, "%sdetect.cv2.%d.1.bias",   px, s); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, 4 * RM, 0, 0, 0, 0.0f);
      snprintf(k, sizeof k, "%sdetect.cv3.%d.0.weight", px, s); rc |= ec_p_stb_add_rand(&b,  k, dt, 4, D, D, 3, 3, sd++, 0.10f);
      snprintf(k, sizeof k, "%sdetect.cv3.%d.0.bias",   px, s); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
      snprintf(k, sizeof k, "%sdetect.cv3.%d.1.weight", px, s); rc |= ec_p_stb_add_rand(&b,  k, dt, 4, NC, D, 1, 1, sd++, 0.10f);
      snprintf(k, sizeof k, "%sdetect.cv3.%d.1.bias",   px, s); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, NC, 0, 0, 0, 0.3f);
      if (arch == EC_P_ARCH_YOLOV11_POSE) {
        const int NK = 17;
        snprintf(k, sizeof k, "%sdetect.cv4.%d.0.weight", px, s); rc |= ec_p_stb_add_rand(&b,  k, dt, 4, D, D, 3, 3, sd++, 0.10f);
        snprintf(k, sizeof k, "%sdetect.cv4.%d.0.bias",   px, s); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
        snprintf(k, sizeof k, "%sdetect.cv4.%d.1.weight", px, s); rc |= ec_p_stb_add_rand(&b,  k, dt, 4, NK * 3, D, 1, 1, sd++, 0.12f);
        snprintf(k, sizeof k, "%sdetect.cv4.%d.1.bias",   px, s); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, NK * 3, 0, 0, 0, 0.4f);
      } else if (arch == EC_P_ARCH_YOLOV11_OBB) {
        snprintf(k, sizeof k, "%sdetect.cv_ang.%d.0.weight", px, s); rc |= ec_p_stb_add_rand(&b,  k, dt, 4, D, D, 3, 3, sd++, 0.10f);
        snprintf(k, sizeof k, "%sdetect.cv_ang.%d.0.bias",   px, s); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
        snprintf(k, sizeof k, "%sdetect.cv_ang.%d.1.weight", px, s); rc |= ec_p_stb_add_rand(&b,  k, dt, 4, 1, D, 1, 1, sd++, 0.15f);
        snprintf(k, sizeof k, "%sdetect.cv_ang.%d.1.bias",   px, s); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, 1, 0, 0, 0, 0.35f);
      }
    }
  } else if (arch == EC_P_ARCH_DEPTH_ANYTHING_V2 || arch == EC_P_ARCH_DEPTH_ANYTHING_V3) {
    rc |= ec_p_stb_add_rand(&b,  "backbone.patch_embed.weight", dt, 4, D, 3, P, P, sd++, 0.10f);
    rc |= ec_p_stb_add_const(&b, "backbone.patch_embed.bias",   EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    rc |= ec_p_stb_add_rand(&b,  "backbone.pos_embed",          EC_DTYPE_F32, 2, G * G, D, 0, 0, sd++, 0.04f);
    for (int i = 0; i < 4; i++) rc |= add_vit_block_fix(&b, "backbone.blocks.", i, D, MLP, dt, &sd);
    rc |= ec_p_stb_add_rand(&b,  "depth_head.reassemble.0.weight", dt, 4, D, D, 2, 2, sd++, 0.10f);
    rc |= ec_p_stb_add_const(&b, "depth_head.reassemble.0.bias",   EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    rc |= ec_p_stb_add_rand(&b,  "depth_head.reassemble.1.weight", dt, 4, D, D, 1, 1, sd++, 0.10f);
    rc |= ec_p_stb_add_const(&b, "depth_head.reassemble.1.bias",   EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    rc |= ec_p_stb_add_rand(&b,  "depth_head.reassemble.2.weight", dt, 4, D, D, 3, 3, sd++, 0.10f);
    rc |= ec_p_stb_add_const(&b, "depth_head.reassemble.2.bias",   EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    rc |= ec_p_stb_add_rand(&b,  "depth_head.reassemble.3.weight", dt, 4, D, D, 3, 3, sd++, 0.10f);
    rc |= ec_p_stb_add_const(&b, "depth_head.reassemble.3.bias",   EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    for (int i = 0; i < 3; i++) {
      snprintf(k, sizeof k, "depth_head.refinenet.%d.conv.weight", i); rc |= ec_p_stb_add_rand(&b,  k, dt, 4, D, D, 3, 3, sd++, 0.08f);
      snprintf(k, sizeof k, "depth_head.refinenet.%d.conv.bias",   i); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
      snprintf(k, sizeof k, "depth_head.refinenet.%d.out.weight",  i); rc |= ec_p_stb_add_rand(&b,  k, dt, 4, D, D, 1, 1, sd++, 0.10f);
      snprintf(k, sizeof k, "depth_head.refinenet.%d.out.bias",    i); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    }
    rc |= ec_p_stb_add_rand(&b,  "depth_head.out1.weight", dt, 4, D, D, 3, 3, sd++, 0.10f);
    rc |= ec_p_stb_add_const(&b, "depth_head.out1.bias",   EC_DTYPE_F32, 1, D, 0, 0, 0, 0.15f);
    rc |= ec_p_stb_add_rand(&b,  "depth_head.out2.weight", dt, 4, 1, D, 1, 1, sd++, 0.15f);
    rc |= ec_p_stb_add_const(&b, "depth_head.out2.bias",   EC_DTYPE_F32, 1, 1, 0, 0, 0, 1.5f);
    if (arch == EC_P_ARCH_DEPTH_ANYTHING_V3) {
      rc |= ec_p_stb_add_rand(&b,  "confidence_head.c1.weight", dt, 4, D, D, 3, 3, sd++, 0.10f);
      rc |= ec_p_stb_add_const(&b, "confidence_head.c1.bias",   EC_DTYPE_F32, 1, D, 0, 0, 0, 0.1f);
      rc |= ec_p_stb_add_rand(&b,  "confidence_head.c2.weight", dt, 4, 1, D, 1, 1, sd++, 0.12f);
      rc |= ec_p_stb_add_const(&b, "confidence_head.c2.bias",   EC_DTYPE_F32, 1, 1, 0, 0, 0, 1.0f);
    }
  } else {
    ec_p_stb_free(&b);
    return -1;
  }

  if (rc == 0) rc = ec_p_stb_write(&b, path);
  ec_p_stb_free(&b);
  return rc;
}
