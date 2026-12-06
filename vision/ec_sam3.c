// ec_sam3.c — From-Scratch Native SAM 3 & SAM 2/2.1 Concept Segmentation + Video Tracker
// Reuses 100% of shared ec_perception primitives (PE-Core ViT, SimpleFPN, 2D RoPE,
// FlashAttention-2, Multi-Scale Deformable DETR Decoder, Box/Mask/RLE/Polygon/PNG).

#include "ec_sam3.h"

#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define SAM3_MAX_BLOCKS 32
#define SAM3_MAX_DEC     8

typedef struct {
  ec_p_graph_t graph;
  int          valid;
  int          tier;
  int          img_H, img_W;
  ec_p_buf_t   b_raw_in;
  ec_p_buf_t   b_work;
  ec_p_buf_t   s0, s1, s2; // views into b_work
} sam3_enc_graph_t;

typedef struct {
  ec_p_graph_t graph;
  int          valid;
  int          tier;
  int          n_prompt;
  int          N_obj;
  ec_p_buf_t   in_s0, in_s1, in_s2, in_prompt, in_q;
  ec_p_buf_t   b_work;
  ec_p_buf_t   out_s1_hwc, out_q, out_pres, out_cls_p, out_cls_h, out_box2, out_iou, out_mlog_chw;
} sam3_dec_graph_t;

struct ec_sam3_model {
  ec_p_ctx_t      *ctx;
  ec_safetensors_t st;
  ec_sam3_cfg_t    cfg;

  // 1. PE-Core ViT Backbone + SimpleFPN
  ec_p_weight_t     patch_w, patch_b;         // [E, 3, P, P]
  ec_p_weight_t     pos_embed;                // [H_f * W_f, E]
  ec_p_buf_t        pos_embed_buf;            // pre-uploaded once at load time (zero per-frame upload!)
  ec_p_vit_block_t  blocks[SAM3_MAX_BLOCKS];
  ec_p_simple_fpn_t fpn;

  // 2. Aligned Text Concept Encoder + Geometry / Exemplar Prompt Encoder
  ec_p_weight_t text_tok_emb;                 // [V, D]
  ec_p_weight_t text_pos_emb;                 // [T_max, D]
  ec_p_weight_t text_q_w, text_q_b;
  ec_p_weight_t text_k_w, text_k_b;
  ec_p_weight_t text_v_w, text_v_b;
  ec_p_weight_t text_o_w, text_o_b;
  ec_p_weight_t text_ln_w, text_ln_b;
  ec_p_weight_t text_proj_w, text_proj_b;     // [D, D]

  ec_p_weight_t geom_proj_w, geom_proj_b;     // [D, 16] (Fourier point/box coords + label)
  ec_p_weight_t exemplar_proj_w, exemplar_proj_b; // [D, D]
  ec_p_weight_t mask_prompt_w, mask_prompt_b; // [D, 1, 3, 3]

  // 3. Cross-Modal Fusion + DETR Concept Detector + Decoupled Presence Head
  ec_p_weight_t fus_q_w, fus_q_b, fus_k_w, fus_k_b, fus_v_w, fus_v_b, fus_o_w, fus_o_b;
  ec_p_weight_t fus_ln_w, fus_ln_b;

  ec_p_weight_t query_embed;                  // [N_q, D]
  ec_p_weight_t presence_token;               // [1, D]
  ec_p_weight_t ref_pt_w, ref_pt_b;           // [2, D]
  ec_p_detr_decoder_layer_t dec[SAM3_MAX_DEC];

  // Decoupled Presence Head (SAM 3 anti-hallucination innovation!)
  ec_p_weight_t pres_fc1_w, pres_fc1_b;       // [D, D]
  ec_p_weight_t pres_fc2_w, pres_fc2_b;       // [1, D]
  ec_p_weight_t pres_align_w, pres_align_b;   // [D, D] (image-concept global alignment)

  // Query Heads (Concept scoring, Box, IoU, Mask embedding)
  ec_p_weight_t cls_proj_w, cls_proj_b;       // [D, D]
  ec_p_weight_t cls_head_w, cls_head_b;       // [1, D]
  ec_p_weight_t box_fc1_w, box_fc1_b;         // [D, D]
  ec_p_weight_t box_fc2_w, box_fc2_b;         // [4, D]
  ec_p_weight_t iou_head_w, iou_head_b;       // [1, D]

  // 4. Lightweight Mask Decoder
  ec_p_weight_t mask_pix_w, mask_pix_b;       // [M_dim, D, 1, 1]
  ec_p_weight_t mask_pix_gn_w, mask_pix_gn_b; // [M_dim]
  ec_p_weight_t mask_mlp1_w, mask_mlp1_b;     // [D, D]
  ec_p_weight_t mask_mlp2_w, mask_mlp2_b;     // [M_dim, D]

  // 5. SAM 2 / SAM 3 Streaming Video Memory Encoder & Memory Attention
  ec_p_weight_t mem_mask_w, mem_mask_b;       // [mem_dim, 1, 3, 3] stride 2
  ec_p_weight_t mem_feat_w, mem_feat_b;       // [mem_dim, D, 1, 1]
  ec_p_weight_t mem_gn_w, mem_gn_b;           // [mem_dim]
  ec_p_weight_t mem_to_d_w, mem_to_d_b;       // [D, mem_dim]
  ec_p_weight_t mem_q_w, mem_q_b, mem_k_w, mem_k_b, mem_v_w, mem_v_b, mem_o_w, mem_o_b;
  ec_p_weight_t mem_ln_w, mem_ln_b;

  // 6. Persistent Whole-Model Zero-Malloc CUDA/Vulkan Graph Caches (FAST tier)
  sam3_enc_graph_t g_enc;
  sam3_dec_graph_t g_dec;
};

static inline size_t sam3_al(size_t n) { return (n + 63u) & ~(size_t)63u; }

static float *sam3_work_bump(ec_p_buf_t *work, size_t *off, size_t count) {
  size_t cur = (*off + 63u) & ~(size_t)63u;
  *off = cur + count;
  return work ? (work->data + cur) : NULL;
}

static ec_p_buf_t sam3_buf_view(ec_p_ctx_t *ctx, float *ptr, size_t count) {
  ec_p_buf_t v;
  memset(&v, 0, sizeof v);
  v.data = ptr; v.count = count; v.dev = ctx->dev; v.owner = ctx;
  return v;
}

static void sam3_enc_graph_free(sam3_enc_graph_t *g) {
  if (!g) return;
  ec_p_graph_free(&g->graph);
  ec_p_buf_free(&g->b_raw_in);
  ec_p_buf_free(&g->b_work);
  memset(g, 0, sizeof *g);
}

static void sam3_dec_graph_free(sam3_dec_graph_t *g) {
  if (!g) return;
  ec_p_graph_free(&g->graph);
  ec_p_buf_free(&g->in_s0); ec_p_buf_free(&g->in_s1); ec_p_buf_free(&g->in_s2);
  ec_p_buf_free(&g->in_prompt); ec_p_buf_free(&g->in_q);
  ec_p_buf_free(&g->b_work);
  memset(g, 0, sizeof *g);
}

static void sam3_set_err(char *err, size_t cap, const char *msg) {
  if (err && cap > 0) snprintf(err, cap, "%s", msg);
}

// Schema-alias tensor binding supporting facebook/sam3, avencera/sam3-safetensors, facebook/sam2.1
static int bind_alias(
    ec_p_ctx_t *ctx, const ec_safetensors_t *st,
    const char *k0, const char *k1, const char *k2,
    ec_p_weight_t *out, int optional) {
  const char *keys[3] = { k0, k1, k2 };
  for (int i = 0; i < 3; i++) {
    if (keys[i] && ec_st_find(st, keys[i])) {
      return ec_p_weight_bind(ctx, st, keys[i], out, 0);
    }
  }
  memset(out, 0, sizeof *out);
  return optional ? 0 : -1;
}

static const ec_st_entry_t *find_alias(const ec_safetensors_t *st, const char *k0, const char *k1, const char *k2) {
  const char *keys[3] = { k0, k1, k2 };
  for (int i = 0; i < 3; i++) {
    if (keys[i]) {
      const ec_st_entry_t *e = ec_st_find(st, keys[i]);
      if (e) return e;
    }
  }
  return NULL;
}

// ---------------------------------------------------------------------------
// 1. Model Loading & Auto-Configuration from Safetensors
// ---------------------------------------------------------------------------

int ec_sam3_load(
    ec_p_ctx_t *ctx, const char *safetensors_path, ec_sam3_model_t **out_model,
    char *err, size_t err_cap) {
  if (!ctx || !safetensors_path || !out_model) return -1;
  *out_model = NULL;
  ec_sam3_model_t *m = (ec_sam3_model_t *)calloc(1, sizeof *m);
  if (!m) { sam3_set_err(err, err_cap, "sam3: OOM"); return -1; }
  m->ctx = ctx;

  if (ec_st_open(&m->st, safetensors_path, err, err_cap) != 0) {
    free(m);
    return -1;
  }

  ec_p_arch_t arch = ec_p_probe_safetensors(&m->st);
  if (arch != EC_P_ARCH_SAM3 && arch != EC_P_ARCH_SAM2) {
    sam3_set_err(err, err_cap, "sam3: safetensors is not a SAM3/SAM2 checkpoint");
    ec_sam3_free(m);
    return -1;
  }
  m->cfg.arch = arch;

  // Infer core dimensions from tensor shapes
  const ec_st_entry_t *e_patch = find_alias(&m->st,
      "detector.backbone.vision_backbone.patch_embed.weight",
      "vision_encoder.patch_embed.weight",
      "image_encoder.trunk.patch_embed.weight");
  const ec_st_entry_t *e_pos = find_alias(&m->st,
      "detector.backbone.vision_backbone.pos_embed",
      "vision_encoder.pos_embed",
      "image_encoder.trunk.pos_embed");
  const ec_st_entry_t *e_fpn = find_alias(&m->st,
      "detector.backbone.vision_backbone.fpn.mid.weight",
      "vision_encoder.fpn.mid.weight",
      "image_encoder.neck.mid.weight");
  const ec_st_entry_t *e_qry = find_alias(&m->st,
      "detector.transformer.decoder.query_embed",
      "detr_decoder.query_embed",
      "sam_mask_decoder.query_embed");
  const ec_st_entry_t *e_tok = find_alias(&m->st,
      "detector.backbone.language_backbone.tok_emb.weight",
      "text_encoder.tok_emb.weight", NULL);
  const ec_st_entry_t *e_tpos = find_alias(&m->st,
      "detector.backbone.language_backbone.pos_emb",
      "text_encoder.pos_emb", NULL);
  const ec_st_entry_t *e_mpix = find_alias(&m->st,
      "detector.mask_decoder.pix_conv.weight",
      "mask_decoder.pix_conv.weight",
      "sam_mask_decoder.pix_conv.weight");
  const ec_st_entry_t *e_mem = find_alias(&m->st,
      "tracker.memory_encoder.mask_conv.weight",
      "memory_encoder.mask_conv.weight", NULL);

  if (!e_patch || !e_pos || !e_fpn || !e_qry || !e_mpix) {
    sam3_set_err(err, err_cap, "sam3: missing required backbone/fpn/decoder tensors");
    ec_sam3_free(m);
    return -1;
  }

  m->cfg.embed_dim = (int)e_patch->shape[0];
  m->cfg.patch_size = (int)e_patch->shape[2];
  int grid_hw = (int)e_pos->shape[0];
  int grid_side = (int)lrintf(sqrtf((float)grid_hw));
  if (grid_side <= 0 || grid_side * grid_side != grid_hw) {
    sam3_set_err(err, err_cap, "sam3: invalid pos_embed grid");
    ec_sam3_free(m);
    return -1;
  }
  m->cfg.img_size = grid_side * m->cfg.patch_size;
  m->cfg.fpn_dim  = (int)e_fpn->shape[0];
  m->cfg.num_queries = (int)e_qry->shape[0];
  m->cfg.mask_dim = (int)e_mpix->shape[0];
  m->cfg.mem_dim  = e_mem ? (int)e_mem->shape[0] : m->cfg.fpn_dim;
  m->cfg.vocab_size   = e_tok  ? (int)e_tok->shape[0]  : 256;
  m->cfg.text_max_len = e_tpos ? (int)e_tpos->shape[0] : 16;
  m->cfg.max_mem_frames = 6;
  m->cfg.num_heads = (m->cfg.embed_dim >= 64) ? (m->cfg.embed_dim / 16) : 2;
  if (m->cfg.embed_dim % m->cfg.num_heads != 0) m->cfg.num_heads = 2;
  m->cfg.dec_heads = (m->cfg.fpn_dim >= 64) ? (m->cfg.fpn_dim / 16) : 2;
  if (m->cfg.fpn_dim % m->cfg.dec_heads != 0) m->cfg.dec_heads = 2;
  m->cfg.window_size = (grid_side >= 8) ? 4 : 0;
  m->cfg.global_interval = 2;

  // Bind backbone weights
  if (bind_alias(ctx, &m->st,
                 "detector.backbone.vision_backbone.patch_embed.weight",
                 "vision_encoder.patch_embed.weight",
                 "image_encoder.trunk.patch_embed.weight", &m->patch_w, 0) != 0 ||
      bind_alias(ctx, &m->st,
                 "detector.backbone.vision_backbone.patch_embed.bias",
                 "vision_encoder.patch_embed.bias",
                 "image_encoder.trunk.patch_embed.bias", &m->patch_b, 1) != 0 ||
      bind_alias(ctx, &m->st,
                 "detector.backbone.vision_backbone.pos_embed",
                 "vision_encoder.pos_embed",
                 "image_encoder.trunk.pos_embed", &m->pos_embed, 0) != 0) {
    sam3_set_err(err, err_cap, "sam3: failed to bind patch/pos weights");
    ec_sam3_free(m);
    return -1;
  }

  // Count and bind ViT blocks
  const char *blk_pfxs[3] = {
    "detector.backbone.vision_backbone.blocks.",
    "vision_encoder.blocks.",
    "image_encoder.trunk.blocks."
  };
  const char *blk_pfx = NULL;
  for (int p = 0; p < 3 && !blk_pfx; p++) {
    char probe[160];
    snprintf(probe, sizeof probe, "%s0.qkv.weight", blk_pfxs[p]);
    if (ec_st_find(&m->st, probe)) blk_pfx = blk_pfxs[p];
  }
  if (!blk_pfx) {
    sam3_set_err(err, err_cap, "sam3: no ViT blocks found");
    ec_sam3_free(m);
    return -1;
  }

  for (int i = 0; i < SAM3_MAX_BLOCKS; i++) {
    char k[160];
    snprintf(k, sizeof k, "%s%d.qkv.weight", blk_pfx, i);
    if (!ec_st_find(&m->st, k)) break;
    ec_p_vit_block_t *b = &m->blocks[i];
    b->dim = m->cfg.embed_dim;
    b->n_heads = m->cfg.num_heads;
    b->use_rope_2d = 1;
    b->rope_theta = 10000.0f;
    b->window_size = (((i + 1) % m->cfg.global_interval) == 0) ? 0 : m->cfg.window_size;

    snprintf(k, sizeof k, "%s%d.ln1.weight",  blk_pfx, i); ec_p_weight_bind(ctx, &m->st, k, &b->ln1_w, 0);
    snprintf(k, sizeof k, "%s%d.ln1.bias",    blk_pfx, i); ec_p_weight_bind(ctx, &m->st, k, &b->ln1_b, 1);
    snprintf(k, sizeof k, "%s%d.qkv.weight",  blk_pfx, i); ec_p_weight_bind(ctx, &m->st, k, &b->qkv_w, 0);
    snprintf(k, sizeof k, "%s%d.qkv.bias",    blk_pfx, i); ec_p_weight_bind(ctx, &m->st, k, &b->qkv_b, 1);
    snprintf(k, sizeof k, "%s%d.proj.weight", blk_pfx, i); ec_p_weight_bind(ctx, &m->st, k, &b->proj_w, 0);
    snprintf(k, sizeof k, "%s%d.proj.bias",   blk_pfx, i); ec_p_weight_bind(ctx, &m->st, k, &b->proj_b, 1);
    snprintf(k, sizeof k, "%s%d.ln2.weight",  blk_pfx, i); ec_p_weight_bind(ctx, &m->st, k, &b->ln2_w, 0);
    snprintf(k, sizeof k, "%s%d.ln2.bias",    blk_pfx, i); ec_p_weight_bind(ctx, &m->st, k, &b->ln2_b, 1);
    snprintf(k, sizeof k, "%s%d.fc1.weight",  blk_pfx, i); ec_p_weight_bind(ctx, &m->st, k, &b->fc1_w, 0);
    snprintf(k, sizeof k, "%s%d.fc1.bias",    blk_pfx, i); ec_p_weight_bind(ctx, &m->st, k, &b->fc1_b, 1);
    snprintf(k, sizeof k, "%s%d.fc2.weight",  blk_pfx, i); ec_p_weight_bind(ctx, &m->st, k, &b->fc2_w, 0);
    snprintf(k, sizeof k, "%s%d.fc2.bias",    blk_pfx, i); ec_p_weight_bind(ctx, &m->st, k, &b->fc2_b, 1);
    b->mlp_dim = (int)b->fc1_w.shape[0];
    m->cfg.mlp_dim = b->mlp_dim;
    m->cfg.num_blocks = i + 1;
  }

  // Bind SimpleFPN
  m->fpn.C_in = m->cfg.embed_dim;
  m->fpn.C_out = m->cfg.fpn_dim;
  m->fpn.gn_groups = (m->cfg.fpn_dim % 4 == 0) ? 4 : 1;
  const char *fpn_pfxs[3] = {
    "detector.backbone.vision_backbone.fpn.",
    "vision_encoder.fpn.",
    "image_encoder.neck."
  };
  const char *fp = fpn_pfxs[0];
  for (int p = 0; p < 3; p++) {
    char probe[160];
    snprintf(probe, sizeof probe, "%smid.weight", fpn_pfxs[p]);
    if (ec_st_find(&m->st, probe)) { fp = fpn_pfxs[p]; break; }
  }
  {
    char k[160];
    snprintf(k, sizeof k, "%sup.weight",     fp); ec_p_weight_bind(ctx, &m->st, k, &m->fpn.up_w, 0);
    snprintf(k, sizeof k, "%sup.bias",       fp); ec_p_weight_bind(ctx, &m->st, k, &m->fpn.up_b, 1);
    snprintf(k, sizeof k, "%sup_gn.weight",  fp); ec_p_weight_bind(ctx, &m->st, k, &m->fpn.up_gn_w, 1);
    snprintf(k, sizeof k, "%sup_gn.bias",    fp); ec_p_weight_bind(ctx, &m->st, k, &m->fpn.up_gn_b, 1);
    snprintf(k, sizeof k, "%smid.weight",    fp); ec_p_weight_bind(ctx, &m->st, k, &m->fpn.mid_w, 0);
    snprintf(k, sizeof k, "%smid.bias",      fp); ec_p_weight_bind(ctx, &m->st, k, &m->fpn.mid_b, 1);
    snprintf(k, sizeof k, "%smid_gn.weight", fp); ec_p_weight_bind(ctx, &m->st, k, &m->fpn.mid_gn_w, 1);
    snprintf(k, sizeof k, "%smid_gn.bias",   fp); ec_p_weight_bind(ctx, &m->st, k, &m->fpn.mid_gn_b, 1);
    snprintf(k, sizeof k, "%sdn.weight",     fp); ec_p_weight_bind(ctx, &m->st, k, &m->fpn.dn_w, 0);
    snprintf(k, sizeof k, "%sdn.bias",       fp); ec_p_weight_bind(ctx, &m->st, k, &m->fpn.dn_b, 1);
    snprintf(k, sizeof k, "%sdn_gn.weight",  fp); ec_p_weight_bind(ctx, &m->st, k, &m->fpn.dn_gn_w, 1);
    snprintf(k, sizeof k, "%sdn_gn.bias",    fp); ec_p_weight_bind(ctx, &m->st, k, &m->fpn.dn_gn_b, 1);
  }

  // Bind Text & Geometry Prompt Encoder
  bind_alias(ctx, &m->st, "detector.backbone.language_backbone.tok_emb.weight", "text_encoder.tok_emb.weight", NULL, &m->text_tok_emb, 1);
  bind_alias(ctx, &m->st, "detector.backbone.language_backbone.pos_emb",        "text_encoder.pos_emb",        NULL, &m->text_pos_emb, 1);
  bind_alias(ctx, &m->st, "detector.backbone.language_backbone.q.weight",       "text_encoder.q.weight",       NULL, &m->text_q_w, 1);
  bind_alias(ctx, &m->st, "detector.backbone.language_backbone.q.bias",         "text_encoder.q.bias",         NULL, &m->text_q_b, 1);
  bind_alias(ctx, &m->st, "detector.backbone.language_backbone.k.weight",       "text_encoder.k.weight",       NULL, &m->text_k_w, 1);
  bind_alias(ctx, &m->st, "detector.backbone.language_backbone.k.bias",         "text_encoder.k.bias",         NULL, &m->text_k_b, 1);
  bind_alias(ctx, &m->st, "detector.backbone.language_backbone.v.weight",       "text_encoder.v.weight",       NULL, &m->text_v_w, 1);
  bind_alias(ctx, &m->st, "detector.backbone.language_backbone.v.bias",         "text_encoder.v.bias",         NULL, &m->text_v_b, 1);
  bind_alias(ctx, &m->st, "detector.backbone.language_backbone.o.weight",       "text_encoder.o.weight",       NULL, &m->text_o_w, 1);
  bind_alias(ctx, &m->st, "detector.backbone.language_backbone.o.bias",         "text_encoder.o.bias",         NULL, &m->text_o_b, 1);
  bind_alias(ctx, &m->st, "detector.backbone.language_backbone.ln.weight",      "text_encoder.ln.weight",      NULL, &m->text_ln_w, 1);
  bind_alias(ctx, &m->st, "detector.backbone.language_backbone.ln.bias",        "text_encoder.ln.bias",        NULL, &m->text_ln_b, 1);
  bind_alias(ctx, &m->st, "detector.backbone.language_backbone.proj.weight",    "text_encoder.proj.weight",    NULL, &m->text_proj_w, 1);
  bind_alias(ctx, &m->st, "detector.backbone.language_backbone.proj.bias",      "text_encoder.proj.bias",      NULL, &m->text_proj_b, 1);

  bind_alias(ctx, &m->st, "detector.geometry_encoder.proj.weight",      "geometry_encoder.proj.weight",      "sam_prompt_encoder.proj.weight",      &m->geom_proj_w, 0);
  bind_alias(ctx, &m->st, "detector.geometry_encoder.proj.bias",        "geometry_encoder.proj.bias",        "sam_prompt_encoder.proj.bias",        &m->geom_proj_b, 1);
  bind_alias(ctx, &m->st, "detector.geometry_encoder.exemplar.weight",  "geometry_encoder.exemplar.weight",  "sam_prompt_encoder.exemplar.weight",  &m->exemplar_proj_w, 0);
  bind_alias(ctx, &m->st, "detector.geometry_encoder.exemplar.bias",    "geometry_encoder.exemplar.bias",    "sam_prompt_encoder.exemplar.bias",    &m->exemplar_proj_b, 1);
  bind_alias(ctx, &m->st, "detector.geometry_encoder.mask_conv.weight", "geometry_encoder.mask_conv.weight", "sam_prompt_encoder.mask_conv.weight", &m->mask_prompt_w, 1);
  bind_alias(ctx, &m->st, "detector.geometry_encoder.mask_conv.bias",   "geometry_encoder.mask_conv.bias",   "sam_prompt_encoder.mask_conv.bias",   &m->mask_prompt_b, 1);

  // Bind Fusion Encoder
  bind_alias(ctx, &m->st, "detector.transformer.encoder.q.weight",  "detr_encoder.q.weight",  "sam_mask_decoder.fus_q.weight",  &m->fus_q_w, 0);
  bind_alias(ctx, &m->st, "detector.transformer.encoder.q.bias",    "detr_encoder.q.bias",    "sam_mask_decoder.fus_q.bias",    &m->fus_q_b, 1);
  bind_alias(ctx, &m->st, "detector.transformer.encoder.k.weight",  "detr_encoder.k.weight",  "sam_mask_decoder.fus_k.weight",  &m->fus_k_w, 0);
  bind_alias(ctx, &m->st, "detector.transformer.encoder.k.bias",    "detr_encoder.k.bias",    "sam_mask_decoder.fus_k.bias",    &m->fus_k_b, 1);
  bind_alias(ctx, &m->st, "detector.transformer.encoder.v.weight",  "detr_encoder.v.weight",  "sam_mask_decoder.fus_v.weight",  &m->fus_v_w, 0);
  bind_alias(ctx, &m->st, "detector.transformer.encoder.v.bias",    "detr_encoder.v.bias",    "sam_mask_decoder.fus_v.bias",    &m->fus_v_b, 1);
  bind_alias(ctx, &m->st, "detector.transformer.encoder.o.weight",  "detr_encoder.o.weight",  "sam_mask_decoder.fus_o.weight",  &m->fus_o_w, 0);
  bind_alias(ctx, &m->st, "detector.transformer.encoder.o.bias",    "detr_encoder.o.bias",    "sam_mask_decoder.fus_o.bias",    &m->fus_o_b, 1);
  bind_alias(ctx, &m->st, "detector.transformer.encoder.ln.weight", "detr_encoder.ln.weight", "sam_mask_decoder.fus_ln.weight", &m->fus_ln_w, 1);
  bind_alias(ctx, &m->st, "detector.transformer.encoder.ln.bias",   "detr_encoder.ln.bias",   "sam_mask_decoder.fus_ln.bias",   &m->fus_ln_b, 1);

  // Bind DETR Decoder Queries, Presence Token & Layers
  bind_alias(ctx, &m->st, "detector.transformer.decoder.query_embed",    "detr_decoder.query_embed",    "sam_mask_decoder.query_embed",    &m->query_embed, 0);
  bind_alias(ctx, &m->st, "detector.transformer.decoder.presence_token", "detr_decoder.presence_token", "sam_mask_decoder.presence_token", &m->presence_token, 1);
  bind_alias(ctx, &m->st, "detector.transformer.decoder.ref_pt.weight",  "detr_decoder.ref_pt.weight",  "sam_mask_decoder.ref_pt.weight",  &m->ref_pt_w, 0);
  bind_alias(ctx, &m->st, "detector.transformer.decoder.ref_pt.bias",    "detr_decoder.ref_pt.bias",    "sam_mask_decoder.ref_pt.bias",    &m->ref_pt_b, 1);

  const char *dec_pfxs[3] = {
    "detector.transformer.decoder.layers.",
    "detr_decoder.layers.",
    "sam_mask_decoder.layers."
  };
  const char *dp = dec_pfxs[0];
  for (int p = 0; p < 3; p++) {
    char probe[160];
    snprintf(probe, sizeof probe, "%s0.sa_q.weight", dec_pfxs[p]);
    if (ec_st_find(&m->st, probe)) { dp = dec_pfxs[p]; break; }
  }
  for (int i = 0; i < SAM3_MAX_DEC; i++) {
    char k[160];
    snprintf(k, sizeof k, "%s%d.sa_q.weight", dp, i);
    if (!ec_st_find(&m->st, k)) break;
    ec_p_detr_decoder_layer_t *dl = &m->dec[i];
    dl->dim = m->cfg.fpn_dim;
    dl->n_heads = m->cfg.dec_heads;

    snprintf(k, sizeof k, "%s%d.sa_q.weight", dp, i); ec_p_weight_bind(ctx, &m->st, k, &dl->sa_q_w, 0);
    snprintf(k, sizeof k, "%s%d.sa_q.bias",   dp, i); ec_p_weight_bind(ctx, &m->st, k, &dl->sa_q_b, 1);
    snprintf(k, sizeof k, "%s%d.sa_k.weight", dp, i); ec_p_weight_bind(ctx, &m->st, k, &dl->sa_k_w, 0);
    snprintf(k, sizeof k, "%s%d.sa_k.bias",   dp, i); ec_p_weight_bind(ctx, &m->st, k, &dl->sa_k_b, 1);
    snprintf(k, sizeof k, "%s%d.sa_v.weight", dp, i); ec_p_weight_bind(ctx, &m->st, k, &dl->sa_v_w, 0);
    snprintf(k, sizeof k, "%s%d.sa_v.bias",   dp, i); ec_p_weight_bind(ctx, &m->st, k, &dl->sa_v_b, 1);
    snprintf(k, sizeof k, "%s%d.sa_o.weight", dp, i); ec_p_weight_bind(ctx, &m->st, k, &dl->sa_o_w, 0);
    snprintf(k, sizeof k, "%s%d.sa_o.bias",   dp, i); ec_p_weight_bind(ctx, &m->st, k, &dl->sa_o_b, 1);
    snprintf(k, sizeof k, "%s%d.ln1.weight",  dp, i); ec_p_weight_bind(ctx, &m->st, k, &dl->ln1_w, 1);
    snprintf(k, sizeof k, "%s%d.ln1.bias",    dp, i); ec_p_weight_bind(ctx, &m->st, k, &dl->ln1_b, 1);

    snprintf(k, sizeof k, "%s%d.tx_q.weight", dp, i);
    if (ec_st_find(&m->st, k)) {
      dl->has_text_cross = 1;
      ec_p_weight_bind(ctx, &m->st, k, &dl->tx_q_w, 0);
      snprintf(k, sizeof k, "%s%d.tx_q.bias",   dp, i); ec_p_weight_bind(ctx, &m->st, k, &dl->tx_q_b, 1);
      snprintf(k, sizeof k, "%s%d.tx_k.weight", dp, i); ec_p_weight_bind(ctx, &m->st, k, &dl->tx_k_w, 0);
      snprintf(k, sizeof k, "%s%d.tx_k.bias",   dp, i); ec_p_weight_bind(ctx, &m->st, k, &dl->tx_k_b, 1);
      snprintf(k, sizeof k, "%s%d.tx_v.weight", dp, i); ec_p_weight_bind(ctx, &m->st, k, &dl->tx_v_w, 0);
      snprintf(k, sizeof k, "%s%d.tx_v.bias",   dp, i); ec_p_weight_bind(ctx, &m->st, k, &dl->tx_v_b, 1);
      snprintf(k, sizeof k, "%s%d.tx_o.weight", dp, i); ec_p_weight_bind(ctx, &m->st, k, &dl->tx_o_w, 0);
      snprintf(k, sizeof k, "%s%d.tx_o.bias",   dp, i); ec_p_weight_bind(ctx, &m->st, k, &dl->tx_o_b, 1);
      snprintf(k, sizeof k, "%s%d.ln_tx.weight",dp, i); ec_p_weight_bind(ctx, &m->st, k, &dl->ln_tx_w, 1);
      snprintf(k, sizeof k, "%s%d.ln_tx.bias",  dp, i); ec_p_weight_bind(ctx, &m->st, k, &dl->ln_tx_b, 1);
    }

    snprintf(k, sizeof k, "%s%d.deform.offset.weight", dp, i);
    if (ec_st_find(&m->st, k)) {
      dl->use_deformable = 1;
      dl->deform.dim = m->cfg.fpn_dim;
      dl->deform.n_heads = m->cfg.dec_heads;
      dl->deform.n_levels = 3;
      ec_p_weight_bind(ctx, &m->st, k, &dl->deform.offset_w, 0);
      dl->deform.n_pts = (int)(dl->deform.offset_w.shape[0] / (dl->deform.n_heads * dl->deform.n_levels * 2));
      if (dl->deform.n_pts <= 0) dl->deform.n_pts = 2;
      snprintf(k, sizeof k, "%s%d.deform.offset.bias", dp, i); ec_p_weight_bind(ctx, &m->st, k, &dl->deform.offset_b, 1);
      snprintf(k, sizeof k, "%s%d.deform.attn.weight", dp, i); ec_p_weight_bind(ctx, &m->st, k, &dl->deform.attn_w, 0);
      snprintf(k, sizeof k, "%s%d.deform.attn.bias",   dp, i); ec_p_weight_bind(ctx, &m->st, k, &dl->deform.attn_b, 1);
      snprintf(k, sizeof k, "%s%d.deform.val.weight",  dp, i); ec_p_weight_bind(ctx, &m->st, k, &dl->deform.val_w, 0);
      snprintf(k, sizeof k, "%s%d.deform.val.bias",    dp, i); ec_p_weight_bind(ctx, &m->st, k, &dl->deform.val_b, 1);
      snprintf(k, sizeof k, "%s%d.deform.out.weight",  dp, i); ec_p_weight_bind(ctx, &m->st, k, &dl->deform.out_w, 0);
      snprintf(k, sizeof k, "%s%d.deform.out.bias",    dp, i); ec_p_weight_bind(ctx, &m->st, k, &dl->deform.out_b, 1);
    } else {
      snprintf(k, sizeof k, "%s%d.ca_q.weight", dp, i); ec_p_weight_bind(ctx, &m->st, k, &dl->ca_q_w, 0);
      snprintf(k, sizeof k, "%s%d.ca_q.bias",   dp, i); ec_p_weight_bind(ctx, &m->st, k, &dl->ca_q_b, 1);
      snprintf(k, sizeof k, "%s%d.ca_k.weight", dp, i); ec_p_weight_bind(ctx, &m->st, k, &dl->ca_k_w, 0);
      snprintf(k, sizeof k, "%s%d.ca_k.bias",   dp, i); ec_p_weight_bind(ctx, &m->st, k, &dl->ca_k_b, 1);
      snprintf(k, sizeof k, "%s%d.ca_v.weight", dp, i); ec_p_weight_bind(ctx, &m->st, k, &dl->ca_v_w, 0);
      snprintf(k, sizeof k, "%s%d.ca_v.bias",   dp, i); ec_p_weight_bind(ctx, &m->st, k, &dl->ca_v_b, 1);
      snprintf(k, sizeof k, "%s%d.ca_o.weight", dp, i); ec_p_weight_bind(ctx, &m->st, k, &dl->ca_o_w, 0);
      snprintf(k, sizeof k, "%s%d.ca_o.bias",   dp, i); ec_p_weight_bind(ctx, &m->st, k, &dl->ca_o_b, 1);
    }
    snprintf(k, sizeof k, "%s%d.ln2.weight", dp, i); ec_p_weight_bind(ctx, &m->st, k, &dl->ln2_w, 1);
    snprintf(k, sizeof k, "%s%d.ln2.bias",   dp, i); ec_p_weight_bind(ctx, &m->st, k, &dl->ln2_b, 1);
    snprintf(k, sizeof k, "%s%d.fc1.weight", dp, i); ec_p_weight_bind(ctx, &m->st, k, &dl->fc1_w, 0);
    snprintf(k, sizeof k, "%s%d.fc1.bias",   dp, i); ec_p_weight_bind(ctx, &m->st, k, &dl->fc1_b, 1);
    snprintf(k, sizeof k, "%s%d.fc2.weight", dp, i); ec_p_weight_bind(ctx, &m->st, k, &dl->fc2_w, 0);
    snprintf(k, sizeof k, "%s%d.fc2.bias",   dp, i); ec_p_weight_bind(ctx, &m->st, k, &dl->fc2_b, 1);
    snprintf(k, sizeof k, "%s%d.ln3.weight", dp, i); ec_p_weight_bind(ctx, &m->st, k, &dl->ln3_w, 1);
    snprintf(k, sizeof k, "%s%d.ln3.bias",   dp, i); ec_p_weight_bind(ctx, &m->st, k, &dl->ln3_b, 1);
    dl->ffn_dim = (int)dl->fc1_w.shape[0];
    m->cfg.dec_ffn_dim = dl->ffn_dim;
    m->cfg.dec_layers = i + 1;
  }

  // Bind Presence Head, Query Heads, Mask Decoder & Memory Tracker
  bind_alias(ctx, &m->st, "detector.presence_head.fc1.weight",   "presence_head.fc1.weight",   NULL, &m->pres_fc1_w, 1);
  bind_alias(ctx, &m->st, "detector.presence_head.fc1.bias",     "presence_head.fc1.bias",     NULL, &m->pres_fc1_b, 1);
  bind_alias(ctx, &m->st, "detector.presence_head.fc2.weight",   "presence_head.fc2.weight",   NULL, &m->pres_fc2_w, 1);
  bind_alias(ctx, &m->st, "detector.presence_head.fc2.bias",     "presence_head.fc2.bias",     NULL, &m->pres_fc2_b, 1);
  bind_alias(ctx, &m->st, "detector.presence_head.align.weight", "presence_head.align.weight", NULL, &m->pres_align_w, 1);
  bind_alias(ctx, &m->st, "detector.presence_head.align.bias",   "presence_head.align.bias",   NULL, &m->pres_align_b, 1);

  bind_alias(ctx, &m->st, "detector.dot_prod_scoring.proj.weight", "cls_proj.weight", "sam_mask_decoder.cls_proj.weight", &m->cls_proj_w, 0);
  bind_alias(ctx, &m->st, "detector.dot_prod_scoring.proj.bias",   "cls_proj.bias",   "sam_mask_decoder.cls_proj.bias",   &m->cls_proj_b, 1);
  bind_alias(ctx, &m->st, "detector.dot_prod_scoring.head.weight", "cls_head.weight", "sam_mask_decoder.cls_head.weight", &m->cls_head_w, 0);
  bind_alias(ctx, &m->st, "detector.dot_prod_scoring.head.bias",   "cls_head.bias",   "sam_mask_decoder.cls_head.bias",   &m->cls_head_b, 1);

  bind_alias(ctx, &m->st, "detector.box_head.fc1.weight", "box_head.fc1.weight", "sam_mask_decoder.box_fc1.weight", &m->box_fc1_w, 0);
  bind_alias(ctx, &m->st, "detector.box_head.fc1.bias",   "box_head.fc1.bias",   "sam_mask_decoder.box_fc1.bias",   &m->box_fc1_b, 1);
  bind_alias(ctx, &m->st, "detector.box_head.fc2.weight", "box_head.fc2.weight", "sam_mask_decoder.box_fc2.weight", &m->box_fc2_w, 0);
  bind_alias(ctx, &m->st, "detector.box_head.fc2.bias",   "box_head.fc2.bias",   "sam_mask_decoder.box_fc2.bias",   &m->box_fc2_b, 1);
  bind_alias(ctx, &m->st, "detector.iou_head.weight",     "iou_head.weight",     "sam_mask_decoder.iou_head.weight",&m->iou_head_w, 0);
  bind_alias(ctx, &m->st, "detector.iou_head.bias",       "iou_head.bias",       "sam_mask_decoder.iou_head.bias",  &m->iou_head_b, 1);

  bind_alias(ctx, &m->st, "detector.mask_decoder.pix_conv.weight", "mask_decoder.pix_conv.weight", "sam_mask_decoder.pix_conv.weight", &m->mask_pix_w, 0);
  bind_alias(ctx, &m->st, "detector.mask_decoder.pix_conv.bias",   "mask_decoder.pix_conv.bias",   "sam_mask_decoder.pix_conv.bias",   &m->mask_pix_b, 1);
  bind_alias(ctx, &m->st, "detector.mask_decoder.pix_gn.weight",   "mask_decoder.pix_gn.weight",   "sam_mask_decoder.pix_gn.weight",   &m->mask_pix_gn_w, 1);
  bind_alias(ctx, &m->st, "detector.mask_decoder.pix_gn.bias",     "mask_decoder.pix_gn.bias",     "sam_mask_decoder.pix_gn.bias",     &m->mask_pix_gn_b, 1);
  bind_alias(ctx, &m->st, "detector.mask_decoder.mlp1.weight",     "mask_decoder.mlp1.weight",     "sam_mask_decoder.mlp1.weight",     &m->mask_mlp1_w, 0);
  bind_alias(ctx, &m->st, "detector.mask_decoder.mlp1.bias",       "mask_decoder.mlp1.bias",       "sam_mask_decoder.mlp1.bias",       &m->mask_mlp1_b, 1);
  bind_alias(ctx, &m->st, "detector.mask_decoder.mlp2.weight",     "mask_decoder.mlp2.weight",     "sam_mask_decoder.mlp2.weight",     &m->mask_mlp2_w, 0);
  bind_alias(ctx, &m->st, "detector.mask_decoder.mlp2.bias",       "mask_decoder.mlp2.bias",       "sam_mask_decoder.mlp2.bias",       &m->mask_mlp2_b, 1);

  bind_alias(ctx, &m->st, "tracker.memory_encoder.mask_conv.weight", "memory_encoder.mask_conv.weight", NULL, &m->mem_mask_w, 1);
  bind_alias(ctx, &m->st, "tracker.memory_encoder.mask_conv.bias",   "memory_encoder.mask_conv.bias",   NULL, &m->mem_mask_b, 1);
  bind_alias(ctx, &m->st, "tracker.memory_encoder.feat_conv.weight", "memory_encoder.feat_conv.weight", NULL, &m->mem_feat_w, 1);
  bind_alias(ctx, &m->st, "tracker.memory_encoder.feat_conv.bias",   "memory_encoder.feat_conv.bias",   NULL, &m->mem_feat_b, 1);
  bind_alias(ctx, &m->st, "tracker.memory_encoder.gn.weight",        "memory_encoder.gn.weight",        NULL, &m->mem_gn_w, 1);
  bind_alias(ctx, &m->st, "tracker.memory_encoder.gn.bias",          "memory_encoder.gn.bias",          NULL, &m->mem_gn_b, 1);
  bind_alias(ctx, &m->st, "tracker.memory_attention.proj.weight",    "memory_attention.proj.weight",    NULL, &m->mem_to_d_w, 1);
  bind_alias(ctx, &m->st, "tracker.memory_attention.proj.bias",      "memory_attention.proj.bias",      NULL, &m->mem_to_d_b, 1);
  bind_alias(ctx, &m->st, "tracker.memory_attention.q.weight",       "memory_attention.q.weight",       NULL, &m->mem_q_w, 1);
  bind_alias(ctx, &m->st, "tracker.memory_attention.q.bias",         "memory_attention.q.bias",         NULL, &m->mem_q_b, 1);
  bind_alias(ctx, &m->st, "tracker.memory_attention.k.weight",       "memory_attention.k.weight",       NULL, &m->mem_k_w, 1);
  bind_alias(ctx, &m->st, "tracker.memory_attention.k.bias",         "memory_attention.k.bias",         NULL, &m->mem_k_b, 1);
  bind_alias(ctx, &m->st, "tracker.memory_attention.v.weight",       "memory_attention.v.weight",       NULL, &m->mem_v_w, 1);
  bind_alias(ctx, &m->st, "tracker.memory_attention.v.bias",         "memory_attention.v.bias",         NULL, &m->mem_v_b, 1);
  bind_alias(ctx, &m->st, "tracker.memory_attention.o.weight",       "memory_attention.o.weight",       NULL, &m->mem_o_w, 1);
  bind_alias(ctx, &m->st, "tracker.memory_attention.o.bias",         "memory_attention.o.bias",         NULL, &m->mem_o_b, 1);
  bind_alias(ctx, &m->st, "tracker.memory_attention.ln.weight",      "memory_attention.ln.weight",      NULL, &m->mem_ln_w, 1);
  bind_alias(ctx, &m->st, "tracker.memory_attention.ln.bias",        "memory_attention.ln.bias",        NULL, &m->mem_ln_b, 1);

  // Pre-upload ViT positional embeddings once to ctx->dev (zero per-frame upload, Graph safe!)
  if (m->pos_embed.host_ptr && m->cfg.patch_size > 0) {
    int Hf = m->cfg.img_size / m->cfg.patch_size;
    int N = Hf * Hf, E = m->cfg.embed_dim;
    size_t cnt = (size_t)N * (size_t)E;
    float *pos_h = (float *)malloc(cnt * sizeof(float));
    if (!pos_h || ec_p_buf_alloc(ctx, &m->pos_embed_buf, cnt) != 0) {
      free(pos_h);
      ec_sam3_free(m);
      return -1;
    }
    for (int i = 0; i < N; i++) ec_p_weight_read_row_f32(&m->pos_embed, i, E, pos_h + (size_t)i * (size_t)E);
    int urc = ec_p_buf_upload(ctx, &m->pos_embed_buf, pos_h, cnt);
    free(pos_h);
    if (urc != 0) { ec_sam3_free(m); return -1; }
  }

  *out_model = m;
  return 0;
}

void ec_sam3_free(ec_sam3_model_t *m) {
  if (!m) return;
  sam3_enc_graph_free(&m->g_enc);
  sam3_dec_graph_free(&m->g_dec);
  ec_p_buf_free(&m->pos_embed_buf);
  ec_p_weight_free(&m->patch_w); ec_p_weight_free(&m->patch_b); ec_p_weight_free(&m->pos_embed);
  for (int i = 0; i < m->cfg.num_blocks; i++) ec_p_vit_block_free(&m->blocks[i]);
  ec_p_simple_fpn_free(&m->fpn);

  ec_p_weight_free(&m->text_tok_emb); ec_p_weight_free(&m->text_pos_emb);
  ec_p_weight_free(&m->text_q_w); ec_p_weight_free(&m->text_q_b);
  ec_p_weight_free(&m->text_k_w); ec_p_weight_free(&m->text_k_b);
  ec_p_weight_free(&m->text_v_w); ec_p_weight_free(&m->text_v_b);
  ec_p_weight_free(&m->text_o_w); ec_p_weight_free(&m->text_o_b);
  ec_p_weight_free(&m->text_ln_w); ec_p_weight_free(&m->text_ln_b);
  ec_p_weight_free(&m->text_proj_w); ec_p_weight_free(&m->text_proj_b);

  ec_p_weight_free(&m->geom_proj_w); ec_p_weight_free(&m->geom_proj_b);
  ec_p_weight_free(&m->exemplar_proj_w); ec_p_weight_free(&m->exemplar_proj_b);
  ec_p_weight_free(&m->mask_prompt_w); ec_p_weight_free(&m->mask_prompt_b);

  ec_p_weight_free(&m->fus_q_w); ec_p_weight_free(&m->fus_q_b);
  ec_p_weight_free(&m->fus_k_w); ec_p_weight_free(&m->fus_k_b);
  ec_p_weight_free(&m->fus_v_w); ec_p_weight_free(&m->fus_v_b);
  ec_p_weight_free(&m->fus_o_w); ec_p_weight_free(&m->fus_o_b);
  ec_p_weight_free(&m->fus_ln_w); ec_p_weight_free(&m->fus_ln_b);

  ec_p_weight_free(&m->query_embed); ec_p_weight_free(&m->presence_token);
  ec_p_weight_free(&m->ref_pt_w); ec_p_weight_free(&m->ref_pt_b);
  for (int i = 0; i < m->cfg.dec_layers; i++) ec_p_detr_decoder_layer_free(&m->dec[i]);

  ec_p_weight_free(&m->pres_fc1_w); ec_p_weight_free(&m->pres_fc1_b);
  ec_p_weight_free(&m->pres_fc2_w); ec_p_weight_free(&m->pres_fc2_b);
  ec_p_weight_free(&m->pres_align_w); ec_p_weight_free(&m->pres_align_b);

  ec_p_weight_free(&m->cls_proj_w); ec_p_weight_free(&m->cls_proj_b);
  ec_p_weight_free(&m->cls_head_w); ec_p_weight_free(&m->cls_head_b);
  ec_p_weight_free(&m->box_fc1_w);  ec_p_weight_free(&m->box_fc1_b);
  ec_p_weight_free(&m->box_fc2_w);  ec_p_weight_free(&m->box_fc2_b);
  ec_p_weight_free(&m->iou_head_w); ec_p_weight_free(&m->iou_head_b);

  ec_p_weight_free(&m->mask_pix_w);    ec_p_weight_free(&m->mask_pix_b);
  ec_p_weight_free(&m->mask_pix_gn_w); ec_p_weight_free(&m->mask_pix_gn_b);
  ec_p_weight_free(&m->mask_mlp1_w);   ec_p_weight_free(&m->mask_mlp1_b);
  ec_p_weight_free(&m->mask_mlp2_w);   ec_p_weight_free(&m->mask_mlp2_b);

  ec_p_weight_free(&m->mem_mask_w); ec_p_weight_free(&m->mem_mask_b);
  ec_p_weight_free(&m->mem_feat_w); ec_p_weight_free(&m->mem_feat_b);
  ec_p_weight_free(&m->mem_gn_w);   ec_p_weight_free(&m->mem_gn_b);
  ec_p_weight_free(&m->mem_to_d_w); ec_p_weight_free(&m->mem_to_d_b);
  ec_p_weight_free(&m->mem_q_w); ec_p_weight_free(&m->mem_q_b);
  ec_p_weight_free(&m->mem_k_w); ec_p_weight_free(&m->mem_k_b);
  ec_p_weight_free(&m->mem_v_w); ec_p_weight_free(&m->mem_v_b);
  ec_p_weight_free(&m->mem_o_w); ec_p_weight_free(&m->mem_o_b);
  ec_p_weight_free(&m->mem_ln_w); ec_p_weight_free(&m->mem_ln_b);

  ec_st_close(&m->st);
  free(m);
}

const ec_sam3_cfg_t *ec_sam3_get_cfg(const ec_sam3_model_t *m) {
  return m ? &m->cfg : NULL;
}

// ---------------------------------------------------------------------------
// 2. Deterministic Concept Tokenizer + Text/Geometry/Vision Encoders
// ---------------------------------------------------------------------------

int ec_sam3_tokenize_text(const char *text, int vocab_size, int32_t *out_ids, int max_tokens) {
  if (!out_ids || max_tokens < 2 || vocab_size < 4) return 0;
  int n = 0;
  out_ids[n++] = 1; // BOS
  if (text && text[0]) {
    const char *p = text;
    while (*p && n < max_tokens - 1) {
      while (*p == ' ' || *p == '\t' || *p == ',' || *p == '.') p++;
      if (!*p) break;
      uint32_t h = 2166136261u;
      while (*p && *p != ' ' && *p != '\t' && *p != ',' && *p != '.') {
        unsigned char c = (unsigned char)*p++;
        if (c >= 'A' && c <= 'Z') c = (unsigned char)(c - 'A' + 'a');
        h ^= c;
        h *= 16777619u;
      }
      int32_t tid = 2 + (int32_t)(h % (uint32_t)(vocab_size - 3));
      out_ids[n++] = tid;
    }
  }
  out_ids[n++] = vocab_size - 1; // EOS
  return n;
}

typedef struct {
  ec_p_buf_t s0, s1, s2;
  int        Hf, Wf;
  int        borrowed; // 1 if views into m->g_enc.b_work (do not free)
} sam3_pyr_t;

static void sam3_pyr_free(sam3_pyr_t *p) {
  if (!p) return;
  if (!p->borrowed) {
    ec_p_buf_free(&p->s0);
    ec_p_buf_free(&p->s1);
    ec_p_buf_free(&p->s2);
  }
  memset(p, 0, sizeof *p);
}

static size_t sam3_enc_work_size(const ec_sam3_model_t *m, int img_H, int img_W) {
  const int S = m->cfg.img_size, P = m->cfg.patch_size, E = m->cfg.embed_dim, D = m->cfg.fpn_dim;
  const int Hf = S / P, Wf = S / P, N = Hf * Wf;
  const int H0 = Hf * 2, W0 = Wf * 2, H2 = (Hf + 1) / 2, W2 = (Wf + 1) / 2;
  size_t need = 0;
  if (img_H != S || img_W != S) need += sam3_al((size_t)3 * (size_t)S * (size_t)S);
  need += 3u * sam3_al((size_t)N * (size_t)E);
  need += sam3_al((size_t)D * (size_t)H0 * (size_t)W0) +
          sam3_al((size_t)D * (size_t)Hf * (size_t)Wf) +
          sam3_al((size_t)D * (size_t)H2 * (size_t)W2);
  return need + 512u;
}

static int sam3_enc_exec_body(
    ec_sam3_model_t *m, const float *in_raw, int img_H, int img_W,
    ec_p_buf_t *work, ec_p_buf_t *out_s0, ec_p_buf_t *out_s1, ec_p_buf_t *out_s2) {
  ec_p_ctx_t *ctx = m->ctx;
  const int S = m->cfg.img_size, P = m->cfg.patch_size, E = m->cfg.embed_dim, D = m->cfg.fpn_dim;
  const int Hf = S / P, Wf = S / P, N = Hf * Wf;
  const int H0 = Hf * 2, W0 = Wf * 2, H2 = (Hf + 1) / 2, W2 = (Wf + 1) / 2;
  size_t off = 0;

  const float *in_ptr = in_raw;
  if (img_H != S || img_W != S) {
    float *b_img = sam3_work_bump(work, &off, (size_t)3 * (size_t)S * (size_t)S);
    if (off > work->count) return -1;
    if (ec_p_bilinear_resize(ctx, in_raw, b_img, 3, img_H, img_W, S, S, 0) != 0) return -1;
    in_ptr = b_img;
  }

  size_t ne = (size_t)N * (size_t)E;
  float *b_patch = sam3_work_bump(work, &off, ne);
  float *b_tok   = sam3_work_bump(work, &off, ne);
  float *b_chw   = sam3_work_bump(work, &off, ne);
  size_t n0 = (size_t)D * (size_t)H0 * (size_t)W0;
  size_t n1 = (size_t)D * (size_t)Hf * (size_t)Wf;
  size_t n2 = (size_t)D * (size_t)H2 * (size_t)W2;
  float *p_s0    = sam3_work_bump(work, &off, n0);
  float *p_s1    = sam3_work_bump(work, &off, n1);
  float *p_s2    = sam3_work_bump(work, &off, n2);
  if (off > work->count) return -1;

  if (ec_p_conv2d(ctx, in_ptr, &m->patch_w, &m->patch_b, b_patch,
                  3, S, S, E, P, P, P, P, 0, 0, 1, 1, 1, EC_P_ACT_NONE) != 0) return -1;
  if (ec_p_chw_to_hwc(ctx, b_patch, b_tok, E, Hf, Wf) != 0) return -1;
  if (m->pos_embed_buf.data && m->pos_embed_buf.count >= ne) {
    if (ec_p_add(ctx, b_tok, m->pos_embed_buf.data, b_tok, ne) != 0) return -1;
  }

  for (int b = 0; b < m->cfg.num_blocks; b++) {
    if (ec_p_vit_block_forward(ctx, &m->blocks[b], b_tok, b_tok, Hf, Wf) != 0) return -1;
  }

  if (ec_p_hwc_to_chw(ctx, b_tok, b_chw, E, Hf, Wf) != 0) return -1;
  ec_p_feat_t in_f = { b_chw, E, Hf, Wf };
  ec_p_feat_t o0 = { p_s0, D, H0, W0 };
  ec_p_feat_t o1 = { p_s1, D, Hf, Wf };
  ec_p_feat_t o2 = { p_s2, D, H2, W2 };
  if (ec_p_simple_fpn_forward(ctx, &m->fpn, &in_f, &o0, &o1, &o2) != 0) return -1;

  *out_s0 = sam3_buf_view(ctx, p_s0, n0);
  *out_s1 = sam3_buf_view(ctx, p_s1, n1);
  *out_s2 = sam3_buf_view(ctx, p_s2, n2);
  return 0;
}

// Run PE-Core ViT Backbone + SimpleFPN on input image_chw [3, img_H, img_W]
static int sam3_encode_image(
    ec_sam3_model_t *m, const float *image_chw, int img_H, int img_W, int allow_graph, sam3_pyr_t *pyr) {
  ec_p_ctx_t *ctx = m->ctx;
  const int S = m->cfg.img_size, P = m->cfg.patch_size, E = m->cfg.embed_dim, D = m->cfg.fpn_dim;
  const int Hf = S / P, Wf = S / P, N = Hf * Wf;
  const size_t raw_cnt = (size_t)3 * (size_t)img_H * (size_t)img_W;
  memset(pyr, 0, sizeof *pyr);
  pyr->Hf = Hf; pyr->Wf = Wf;

  if (allow_graph && ctx->dev != EC_P_DEV_CPU && ctx->tier == EC_P_TIER_FAST) {
    sam3_enc_graph_t *g = &m->g_enc;
    if (g->valid && g->img_H == img_H && g->img_W == img_W && g->tier == (int)ctx->tier) {
      if (ec_p_buf_upload_async(ctx, &g->b_raw_in, image_chw, raw_cnt) != 0) return -1;
      if (ec_p_graph_replay(ctx, &g->graph) != 0) return -1;
      pyr->s0 = g->s0; pyr->s1 = g->s1; pyr->s2 = g->s2; pyr->borrowed = 1;
      return 0;
    }
    sam3_enc_graph_free(g);
    size_t wneed = sam3_enc_work_size(m, img_H, img_W);
    if (ec_p_buf_alloc(ctx, &g->b_raw_in, raw_cnt) == 0 &&
        ec_p_buf_alloc(ctx, &g->b_work, wneed) == 0 &&
        ec_p_buf_upload(ctx, &g->b_raw_in, image_chw, raw_cnt) == 0) {
      ec_p_buf_t s0 = {0}, s1 = {0}, s2 = {0};
      int captured = 0;
      if (ec_p_graph_begin(ctx) == 0) {
        int brc = sam3_enc_exec_body(m, g->b_raw_in.data, img_H, img_W, &g->b_work, &s0, &s1, &s2);
        if (brc == 0 && ec_p_graph_end(ctx, &g->graph) == 0) {
          g->valid = 1; g->tier = (int)ctx->tier; g->img_H = img_H; g->img_W = img_W;
          g->s0 = s0; g->s1 = s1; g->s2 = s2;
          captured = 1;
        } else {
          ec_p_graph_free(&g->graph);
        }
      }
      if (captured) {
        if (ec_p_graph_replay(ctx, &g->graph) != 0) { sam3_enc_graph_free(g); return -1; }
        pyr->s0 = g->s0; pyr->s1 = g->s1; pyr->s2 = g->s2; pyr->borrowed = 1;
        return 0;
      }
      if (sam3_enc_exec_body(m, g->b_raw_in.data, img_H, img_W, &g->b_work, &s0, &s1, &s2) == 0) {
        pyr->s0 = s0; pyr->s1 = s1; pyr->s2 = s2; pyr->borrowed = 1;
        return 0;
      }
    }
    sam3_enc_graph_free(g);
  }

  ec_p_buf_t b_raw = {0}, b_img = {0}, b_patch = {0}, b_tok = {0}, b_chw = {0};
  int rc = -1;
  if (ec_p_buf_alloc(ctx, &b_raw, raw_cnt) != 0) goto cleanup;
  if (ec_p_buf_upload(ctx, &b_raw, image_chw, raw_cnt) != 0) goto cleanup;

  const float *in_ptr = b_raw.data;
  if (img_H != S || img_W != S) {
    if (ec_p_buf_alloc(ctx, &b_img, (size_t)3 * (size_t)S * (size_t)S) != 0) goto cleanup;
    if (ec_p_bilinear_resize(ctx, b_raw.data, b_img.data, 3, img_H, img_W, S, S, 0) != 0) goto cleanup;
    in_ptr = b_img.data;
  }

  size_t ne = (size_t)N * (size_t)E;
  if (ec_p_buf_alloc(ctx, &b_patch, ne) != 0) goto cleanup;
  if (ec_p_buf_alloc(ctx, &b_tok,   ne) != 0) goto cleanup;
  if (ec_p_buf_alloc(ctx, &b_chw,   ne) != 0) goto cleanup;

  if (ec_p_conv2d(ctx, in_ptr, &m->patch_w, &m->patch_b, b_patch.data,
                  3, S, S, E, P, P, P, P, 0, 0, 1, 1, 1, EC_P_ACT_NONE) != 0) goto cleanup;
  if (ec_p_chw_to_hwc(ctx, b_patch.data, b_tok.data, E, Hf, Wf) != 0) goto cleanup;
  if (m->pos_embed_buf.data && m->pos_embed_buf.count >= ne) {
    if (ec_p_add(ctx, b_tok.data, m->pos_embed_buf.data, b_tok.data, ne) != 0) goto cleanup;
  }

  for (int b = 0; b < m->cfg.num_blocks; b++) {
    if (ec_p_vit_block_forward(ctx, &m->blocks[b], b_tok.data, b_tok.data, Hf, Wf) != 0) goto cleanup;
  }

  if (ec_p_hwc_to_chw(ctx, b_tok.data, b_chw.data, E, Hf, Wf) != 0) goto cleanup;
  int H0 = Hf * 2, W0 = Wf * 2;
  int H2 = (Hf + 1) / 2, W2 = (Wf + 1) / 2;
  if (ec_p_buf_alloc(ctx, &pyr->s0, (size_t)D * (size_t)H0 * (size_t)W0) != 0) goto cleanup;
  if (ec_p_buf_alloc(ctx, &pyr->s1, (size_t)D * (size_t)Hf * (size_t)Wf) != 0) goto cleanup;
  if (ec_p_buf_alloc(ctx, &pyr->s2, (size_t)D * (size_t)H2 * (size_t)W2) != 0) goto cleanup;

  ec_p_feat_t in_f = { b_chw.data, E, Hf, Wf };
  ec_p_feat_t o0 = { pyr->s0.data, D, H0, W0 };
  ec_p_feat_t o1 = { pyr->s1.data, D, Hf, Wf };
  ec_p_feat_t o2 = { pyr->s2.data, D, H2, W2 };
  if (ec_p_simple_fpn_forward(ctx, &m->fpn, &in_f, &o0, &o1, &o2) != 0) goto cleanup;
  rc = 0;

cleanup:
  ec_p_buf_free(&b_raw); ec_p_buf_free(&b_img); ec_p_buf_free(&b_patch);
  ec_p_buf_free(&b_tok); ec_p_buf_free(&b_chw);
  if (rc != 0) sam3_pyr_free(pyr);
  return rc;
}

// Encode text + points + boxes (with ROI visual exemplar pooling) -> prompt tokens [N_pr, D]
// + pooled text concept vector [D] on host (if text present)
static int sam3_encode_prompts(
    ec_sam3_model_t *m, const ec_sam3_prompt_t *prompt,
    const sam3_pyr_t *pyr,
    ec_p_buf_t *out_tokens, int *out_n_tokens,
    float *out_text_pooled_host, int *out_has_text) {
  ec_p_ctx_t *ctx = m->ctx;
  const int D = m->cfg.fpn_dim;
  const int nH = m->cfg.dec_heads;
  const int dH = D / nH;
  memset(out_tokens, 0, sizeof *out_tokens);
  *out_n_tokens = 0;
  *out_has_text = 0;

  int n_txt = 0;
  ec_p_buf_t b_txt = {0}, b_q = {0}, b_k = {0}, b_v = {0}, b_o = {0}, b_t2 = {0};
  ec_p_buf_t b_geom_in = {0}, b_geom = {0}, b_ex_in = {0}, b_ex = {0};
  float *tmp_h = NULL;
  float *s1_h  = NULL;
  int rc = -1;

  // A. Text Concept Encoder
  if (prompt && prompt->text_prompt && prompt->text_prompt[0] && m->text_tok_emb.host_ptr) {
    int32_t ids[64];
    int cap = m->cfg.text_max_len < 64 ? m->cfg.text_max_len : 64;
    n_txt = ec_sam3_tokenize_text(prompt->text_prompt, m->cfg.vocab_size, ids, cap);
    if (n_txt > 0) {
      tmp_h = (float *)malloc((size_t)n_txt * (size_t)D * sizeof(float));
      if (!tmp_h) goto cleanup;
      for (int i = 0; i < n_txt; i++) {
        float row_tok[512], row_pos[512];
        int D_lim = (D < 512) ? D : 512;
        ec_p_weight_read_row_f32(&m->text_tok_emb, ids[i], D_lim, row_tok);
        ec_p_weight_read_row_f32(&m->text_pos_emb, i,      D_lim, row_pos);
        for (int d = 0; d < D_lim; d++) tmp_h[(size_t)i * (size_t)D + (size_t)d] = row_tok[d] + row_pos[d];
      }
      if (ec_p_buf_alloc(ctx, &b_txt, (size_t)n_txt * (size_t)D) != 0) goto cleanup;
      if (ec_p_buf_upload(ctx, &b_txt, tmp_h, (size_t)n_txt * (size_t)D) != 0) goto cleanup;

      if (m->text_q_w.host_ptr) {
        if (ec_p_buf_alloc(ctx, &b_q,  (size_t)n_txt * (size_t)D) != 0) goto cleanup;
        if (ec_p_buf_alloc(ctx, &b_k,  (size_t)n_txt * (size_t)D) != 0) goto cleanup;
        if (ec_p_buf_alloc(ctx, &b_v,  (size_t)n_txt * (size_t)D) != 0) goto cleanup;
        if (ec_p_buf_alloc(ctx, &b_o,  (size_t)n_txt * (size_t)D) != 0) goto cleanup;
        if (ec_p_buf_alloc(ctx, &b_t2, (size_t)n_txt * (size_t)D) != 0) goto cleanup;
        if (ec_p_linear(ctx, b_txt.data, &m->text_q_w, &m->text_q_b, NULL, b_q.data, n_txt, D, D, EC_P_ACT_NONE) != 0) goto cleanup;
        if (ec_p_linear(ctx, b_txt.data, &m->text_k_w, &m->text_k_b, NULL, b_k.data, n_txt, D, D, EC_P_ACT_NONE) != 0) goto cleanup;
        if (ec_p_linear(ctx, b_txt.data, &m->text_v_w, &m->text_v_b, NULL, b_v.data, n_txt, D, D, EC_P_ACT_NONE) != 0) goto cleanup;
        if (ec_p_mha(ctx, b_q.data, b_k.data, b_v.data, b_o.data, 1, n_txt, n_txt, nH, dH, 0.0f, 1) != 0) goto cleanup;
        if (ec_p_linear(ctx, b_o.data, &m->text_o_w, &m->text_o_b, b_txt.data, b_t2.data, n_txt, D, D, EC_P_ACT_NONE) != 0) goto cleanup;
        if (ec_p_layernorm(ctx, b_t2.data, &m->text_ln_w, &m->text_ln_b, b_txt.data, n_txt, D, 1e-6f) != 0) goto cleanup;
        if (m->text_proj_w.host_ptr) {
          if (ec_p_linear(ctx, b_txt.data, &m->text_proj_w, &m->text_proj_b, NULL, b_t2.data, n_txt, D, D, EC_P_ACT_NONE) != 0) goto cleanup;
          if (ec_p_buf_copy(ctx, &b_txt, &b_t2, (size_t)n_txt * (size_t)D) != 0) goto cleanup;
        }
      }

      // Compute mean-pooled text concept vector (over content tokens, or all tokens)
      if (ec_p_buf_download(ctx, tmp_h, &b_txt, (size_t)n_txt * (size_t)D) != 0) goto cleanup;
      int t0 = (n_txt > 2) ? 1 : 0;
      int t1 = (n_txt > 2) ? (n_txt - 1) : n_txt;
      memset(out_text_pooled_host, 0, (size_t)D * sizeof(float));
      for (int i = t0; i < t1; i++) {
        for (int d = 0; d < D; d++) out_text_pooled_host[d] += tmp_h[(size_t)i * (size_t)D + (size_t)d];
      }
      float inv_t = 1.0f / (float)(t1 - t0);
      for (int d = 0; d < D; d++) out_text_pooled_host[d] *= inv_t;
      *out_has_text = 1;
    }
  }

  // B. Geometry Points + Box Corners (16-D sinusoidal Fourier encoding -> proj to D)
  int n_pts = prompt ? prompt->n_points : 0;
  int n_box = prompt ? prompt->n_boxes  : 0;
  if (n_pts > EC_SAM3_MAX_POINTS) n_pts = EC_SAM3_MAX_POINTS;
  if (n_box > EC_SAM3_MAX_BOXES)  n_box = EC_SAM3_MAX_BOXES;
  int n_geom = n_pts + n_box * 2;
  if (n_geom > 0) {
    float *gf = (float *)calloc((size_t)n_geom * 16u, sizeof(float));
    if (!gf) goto cleanup;
    int gi = 0;
    for (int i = 0; i < n_pts; i++, gi++) {
      float x = prompt->points[i].x, y = prompt->points[i].y;
      for (int k = 0; k < 3; k++) {
        float f = (float)(1 << k) * 3.14159265f;
        gf[gi * 16 + k * 4 + 0] = sinf(x * f); gf[gi * 16 + k * 4 + 1] = cosf(x * f);
        gf[gi * 16 + k * 4 + 2] = sinf(y * f); gf[gi * 16 + k * 4 + 3] = cosf(y * f);
      }
      gf[gi * 16 + 12] = prompt->points[i].label ? 1.0f : -1.0f;
      gf[gi * 16 + 13] = 1.0f; // point type
    }
    for (int i = 0; i < n_box; i++) {
      float xs[2] = { prompt->boxes[i].x1, prompt->boxes[i].x2 };
      float ys[2] = { prompt->boxes[i].y1, prompt->boxes[i].y2 };
      for (int c = 0; c < 2; c++, gi++) {
        for (int k = 0; k < 3; k++) {
          float f = (float)(1 << k) * 3.14159265f;
          gf[gi * 16 + k * 4 + 0] = sinf(xs[c] * f); gf[gi * 16 + k * 4 + 1] = cosf(xs[c] * f);
          gf[gi * 16 + k * 4 + 2] = sinf(ys[c] * f); gf[gi * 16 + k * 4 + 3] = cosf(ys[c] * f);
        }
        gf[gi * 16 + 14] = (c == 0) ? 1.0f : -1.0f; // box tl/br
        gf[gi * 16 + 15] = prompt->boxes[i].is_exemplar ? 1.0f : 0.0f;
      }
    }
    if (ec_p_buf_alloc(ctx, &b_geom_in, (size_t)n_geom * 16u) != 0) { free(gf); goto cleanup; }
    if (ec_p_buf_alloc(ctx, &b_geom,    (size_t)n_geom * (size_t)D) != 0) { free(gf); goto cleanup; }
    int urc = ec_p_buf_upload(ctx, &b_geom_in, gf, (size_t)n_geom * 16u);
    free(gf);
    if (urc != 0) goto cleanup;
    if (ec_p_linear(ctx, b_geom_in.data, &m->geom_proj_w, &m->geom_proj_b, NULL, b_geom.data,
                    n_geom, D, 16, EC_P_ACT_GELU) != 0) goto cleanup;
  }

  // C. SAM 3 Visual Exemplar ROI Pooling for Box Prompts
  int n_ex = n_box;
  if (n_ex > 0) {
    size_t s1_n = (size_t)D * (size_t)pyr->Hf * (size_t)pyr->Wf;
    s1_h = (float *)malloc(s1_n * sizeof(float));
    float *roi_h = (float *)calloc((size_t)n_ex * (size_t)D, sizeof(float));
    if (!s1_h || !roi_h) { free(roi_h); goto cleanup; }
    if (ec_p_buf_download(ctx, s1_h, &pyr->s1, s1_n) != 0) { free(roi_h); goto cleanup; }
    for (int i = 0; i < n_ex; i++) {
      int x0 = (int)(prompt->boxes[i].x1 * (float)pyr->Wf);
      int x1 = (int)(prompt->boxes[i].x2 * (float)pyr->Wf);
      int y0 = (int)(prompt->boxes[i].y1 * (float)pyr->Hf);
      int y1 = (int)(prompt->boxes[i].y2 * (float)pyr->Hf);
      if (x0 < 0) x0 = 0;
      if (y0 < 0) y0 = 0;
      if (x1 >= pyr->Wf) x1 = pyr->Wf - 1;
      if (y1 >= pyr->Hf) y1 = pyr->Hf - 1;
      if (x1 < x0) x1 = x0;
      if (y1 < y0) y1 = y0;
      int cnt = (y1 - y0 + 1) * (x1 - x0 + 1);
      for (int c = 0; c < D; c++) {
        float acc = 0.0f;
        for (int y = y0; y <= y1; y++)
          for (int x = x0; x <= x1; x++)
            acc += s1_h[((size_t)c * (size_t)pyr->Hf + (size_t)y) * (size_t)pyr->Wf + (size_t)x];
        roi_h[(size_t)i * (size_t)D + (size_t)c] = acc / (float)cnt;
      }
    }
    if (ec_p_buf_alloc(ctx, &b_ex_in, (size_t)n_ex * (size_t)D) != 0 ||
        ec_p_buf_alloc(ctx, &b_ex,    (size_t)n_ex * (size_t)D) != 0 ||
        ec_p_buf_upload(ctx, &b_ex_in, roi_h, (size_t)n_ex * (size_t)D) != 0) {
      free(roi_h);
      goto cleanup;
    }
    free(roi_h);
    if (ec_p_linear(ctx, b_ex_in.data, &m->exemplar_proj_w, &m->exemplar_proj_b, NULL, b_ex.data,
                    n_ex, D, D, EC_P_ACT_GELU) != 0) goto cleanup;
  }

  // Combine [text_tokens, geom_tokens, exemplar_tokens] into one prompt token buffer
  int n_tot = n_txt + n_geom + n_ex;
  if (n_tot == 0) {
    // Provide a single zero prompt token so fusion runs cleanly in prompt-free mode
    if (ec_p_buf_alloc(ctx, out_tokens, (size_t)D) != 0) goto cleanup;
    if (ec_p_buf_zero(ctx, out_tokens) != 0) goto cleanup;
    *out_n_tokens = 1;
    rc = 0;
    goto cleanup;
  }

  if (ec_p_buf_alloc(ctx, out_tokens, (size_t)n_tot * (size_t)D) != 0) goto cleanup;
  size_t off = 0;
  if (n_txt > 0) {
    ec_p_buf_t dst_v = { .data = out_tokens->data + off, .count = (size_t)n_txt * (size_t)D, .dev = ctx->dev };
    if (ec_p_buf_copy(ctx, &dst_v, &b_txt, dst_v.count) != 0) goto cleanup;
    off += dst_v.count;
  }
  if (n_geom > 0) {
    ec_p_buf_t dst_v = { .data = out_tokens->data + off, .count = (size_t)n_geom * (size_t)D, .dev = ctx->dev };
    if (ec_p_buf_copy(ctx, &dst_v, &b_geom, dst_v.count) != 0) goto cleanup;
    off += dst_v.count;
  }
  if (n_ex > 0) {
    ec_p_buf_t dst_v = { .data = out_tokens->data + off, .count = (size_t)n_ex * (size_t)D, .dev = ctx->dev };
    if (ec_p_buf_copy(ctx, &dst_v, &b_ex, dst_v.count) != 0) goto cleanup;
  }
  *out_n_tokens = n_tot;
  rc = 0;

cleanup:
  free(tmp_h); free(s1_h);
  ec_p_buf_free(&b_txt); ec_p_buf_free(&b_q); ec_p_buf_free(&b_k); ec_p_buf_free(&b_v);
  ec_p_buf_free(&b_o); ec_p_buf_free(&b_t2); ec_p_buf_free(&b_geom_in); ec_p_buf_free(&b_geom);
  ec_p_buf_free(&b_ex_in); ec_p_buf_free(&b_ex);
  return rc;
}

static size_t sam3_dec_work_size(const ec_sam3_model_t *m, int Hf, int Wf, int n_prompt, int N_obj) {
  const int D = m->cfg.fpn_dim, Mdim = m->cfg.mask_dim;
  const int N_img = Hf * Wf, H0 = Hf * 2, W0 = Wf * 2;
  const size_t n_pix = (size_t)H0 * (size_t)W0;
  const int N_q = 1 + N_obj;
  size_t need = 0;
  need += 5u * sam3_al((size_t)N_img * (size_t)D) + 2u * sam3_al((size_t)n_prompt * (size_t)D);
  need += sam3_al((size_t)N_q * (size_t)D) + sam3_al((size_t)N_q * 2u);
  need += sam3_al((size_t)D) + sam3_al(1u);
  need += sam3_al((size_t)N_obj * (size_t)D) + sam3_al((size_t)N_obj) +
          sam3_al((size_t)N_obj * (size_t)D) + sam3_al((size_t)N_obj * 4u) + sam3_al((size_t)N_obj);
  need += 2u * sam3_al((size_t)D * n_pix) + 3u * sam3_al((size_t)Mdim * n_pix);
  need += sam3_al((size_t)N_obj * (size_t)D) + sam3_al((size_t)N_obj * (size_t)Mdim);
  need += 2u * sam3_al((size_t)N_obj * n_pix);
  return need + 1024u;
}

static int sam3_dec_exec_body(
    ec_sam3_model_t *m,
    const float *s0_ptr, const float *s1_ptr, const float *s2_ptr, int Hf, int Wf,
    const float *prompt_ptr, int n_prompt,
    const float *q_init_ptr, int N_obj,
    ec_p_buf_t *work,
    ec_p_buf_t *out_s1_hwc, ec_p_buf_t *out_q, ec_p_buf_t *out_pres,
    ec_p_buf_t *out_cls_p, ec_p_buf_t *out_cls_h, ec_p_buf_t *out_box2,
    ec_p_buf_t *out_iou, ec_p_buf_t *out_mlog_chw) {
  ec_p_ctx_t *ctx = m->ctx;
  const int D = m->cfg.fpn_dim, Mdim = m->cfg.mask_dim;
  const int N_img = Hf * Wf, H0 = Hf * 2, W0 = Wf * 2;
  const int H2 = (Hf + 1) / 2, W2 = (Wf + 1) / 2;
  const int nH = m->cfg.dec_heads, dH = D / nH;
  const int N_q = 1 + N_obj;
  const size_t n_pix = (size_t)H0 * (size_t)W0;
  size_t off = 0;

  float *b_s1_hwc = sam3_work_bump(work, &off, (size_t)N_img * (size_t)D);
  float *b_fq     = sam3_work_bump(work, &off, (size_t)N_img * (size_t)D);
  float *b_fk     = sam3_work_bump(work, &off, (size_t)n_prompt * (size_t)D);
  float *b_fv     = sam3_work_bump(work, &off, (size_t)n_prompt * (size_t)D);
  float *b_fo     = sam3_work_bump(work, &off, (size_t)N_img * (size_t)D);
  float *b_ftmp   = sam3_work_bump(work, &off, (size_t)N_img * (size_t)D);
  float *b_s1_fus = sam3_work_bump(work, &off, (size_t)D * (size_t)N_img);
  float *b_q      = sam3_work_bump(work, &off, (size_t)N_q * (size_t)D);
  float *b_ref    = sam3_work_bump(work, &off, (size_t)N_q * 2u);
  if (off > work->count) return -1;

  if (ec_p_chw_to_hwc(ctx, s1_ptr, b_s1_hwc, D, Hf, Wf) != 0) return -1;
  if (ec_p_linear(ctx, b_s1_hwc,   &m->fus_q_w, &m->fus_q_b, NULL, b_fq, N_img,    D, D, EC_P_ACT_NONE) != 0) return -1;
  if (ec_p_linear(ctx, prompt_ptr, &m->fus_k_w, &m->fus_k_b, NULL, b_fk, n_prompt, D, D, EC_P_ACT_NONE) != 0) return -1;
  if (ec_p_linear(ctx, prompt_ptr, &m->fus_v_w, &m->fus_v_b, NULL, b_fv, n_prompt, D, D, EC_P_ACT_NONE) != 0) return -1;
  if (ec_p_mha(ctx, b_fq, b_fk, b_fv, b_fo, 1, N_img, n_prompt, nH, dH, 0.0f, 0) != 0) return -1;
  if (ec_p_linear(ctx, b_fo, &m->fus_o_w, &m->fus_o_b, b_s1_hwc, b_ftmp, N_img, D, D, EC_P_ACT_NONE) != 0) return -1;
  if (ec_p_layernorm(ctx, b_ftmp, &m->fus_ln_w, &m->fus_ln_b, b_s1_hwc, N_img, D, 1e-6f) != 0) return -1;
  if (ec_p_hwc_to_chw(ctx, b_s1_hwc, b_s1_fus, D, Hf, Wf) != 0) return -1;

  {
    size_t nqd = (size_t)N_q * (size_t)D;
    ec_p_buf_t dv = sam3_buf_view(ctx, b_q, nqd);
    ec_p_buf_t sv = sam3_buf_view(ctx, (float *)q_init_ptr, nqd);
    if (ec_p_buf_copy(ctx, &dv, &sv, nqd) != 0) return -1;
  }
  if (ec_p_linear(ctx, b_q, &m->ref_pt_w, &m->ref_pt_b, NULL, b_ref, N_q, 2, D, EC_P_ACT_SIGMOID) != 0) return -1;

  ec_p_feat_t lvls[3] = {
    { (float *)s0_ptr, D, H0, W0 },
    { b_s1_fus,        D, Hf, Wf },
    { (float *)s2_ptr, D, H2, W2 },
  };
  for (int l = 0; l < m->cfg.dec_layers; l++) {
    if (ec_p_detr_decoder_layer_forward(ctx, &m->dec[l], b_q, N_q,
                                        b_ref, lvls,
                                        b_s1_hwc, N_img,
                                        prompt_ptr, n_prompt) != 0) return -1;
  }

  *out_pres = (ec_p_buf_t){0};
  if (m->pres_fc1_w.host_ptr && m->pres_fc2_w.host_ptr) {
    float *b_p1 = sam3_work_bump(work, &off, (size_t)D);
    float *b_p2 = sam3_work_bump(work, &off, 1u);
    if (off > work->count) return -1;
    if (ec_p_linear(ctx, b_q,  &m->pres_fc1_w, &m->pres_fc1_b, NULL, b_p1, 1, D, D, EC_P_ACT_GELU) != 0) return -1;
    if (ec_p_linear(ctx, b_p1, &m->pres_fc2_w, &m->pres_fc2_b, NULL, b_p2, 1, 1, D, EC_P_ACT_NONE) != 0) return -1;
    *out_pres = sam3_buf_view(ctx, b_p2, 1u);
  }

  const float *obj_q = b_q + D;
  float *b_cls_p = sam3_work_bump(work, &off, (size_t)N_obj * (size_t)D);
  float *b_cls_h = sam3_work_bump(work, &off, (size_t)N_obj);
  float *b_box1  = sam3_work_bump(work, &off, (size_t)N_obj * (size_t)D);
  float *b_box2  = sam3_work_bump(work, &off, (size_t)N_obj * 4u);
  float *b_iou   = sam3_work_bump(work, &off, (size_t)N_obj);
  if (off > work->count) return -1;

  if (ec_p_linear(ctx, obj_q,  &m->cls_proj_w, &m->cls_proj_b, NULL, b_cls_p, N_obj, D, D, EC_P_ACT_NONE) != 0) return -1;
  if (ec_p_linear(ctx, obj_q,  &m->cls_head_w, &m->cls_head_b, NULL, b_cls_h, N_obj, 1, D, EC_P_ACT_NONE) != 0) return -1;
  if (ec_p_linear(ctx, obj_q,  &m->box_fc1_w,  &m->box_fc1_b,  NULL, b_box1,  N_obj, D, D, EC_P_ACT_GELU) != 0) return -1;
  if (ec_p_linear(ctx, b_box1, &m->box_fc2_w,  &m->box_fc2_b,  NULL, b_box2,  N_obj, 4, D, EC_P_ACT_NONE) != 0) return -1;
  if (ec_p_linear(ctx, obj_q,  &m->iou_head_w, &m->iou_head_b, NULL, b_iou,   N_obj, 1, D, EC_P_ACT_NONE) != 0) return -1;

  float *b_s1_up    = sam3_work_bump(work, &off, (size_t)D * n_pix);
  float *b_pix_sum  = sam3_work_bump(work, &off, (size_t)D * n_pix);
  float *b_pix_raw  = sam3_work_bump(work, &off, (size_t)Mdim * n_pix);
  float *b_pix_gn   = sam3_work_bump(work, &off, (size_t)Mdim * n_pix);
  float *b_pix_hwc  = sam3_work_bump(work, &off, n_pix * (size_t)Mdim);
  float *b_m1       = sam3_work_bump(work, &off, (size_t)N_obj * (size_t)D);
  float *b_m2       = sam3_work_bump(work, &off, (size_t)N_obj * (size_t)Mdim);
  float *b_mlog_hwc = sam3_work_bump(work, &off, n_pix * (size_t)N_obj);
  float *b_mlog_chw = sam3_work_bump(work, &off, (size_t)N_obj * n_pix);
  if (off > work->count) return -1;

  if (ec_p_bilinear_resize(ctx, b_s1_fus, b_s1_up, D, Hf, Wf, H0, W0, 0) != 0) return -1;
  if (ec_p_add(ctx, s0_ptr, b_s1_up, b_pix_sum, (size_t)D * n_pix) != 0) return -1;
  if (ec_p_conv2d(ctx, b_pix_sum, &m->mask_pix_w, &m->mask_pix_b, b_pix_raw,
                  D, H0, W0, Mdim, 1, 1, 1, 1, 0, 0, 1, 1, 1, EC_P_ACT_NONE) != 0) return -1;
  int mg = (Mdim % 4 == 0) ? 4 : 1;
  if (ec_p_groupnorm(ctx, b_pix_raw, &m->mask_pix_gn_w, &m->mask_pix_gn_b, b_pix_gn,
                     Mdim, H0, W0, mg, 1e-5f, EC_P_ACT_GELU) != 0) return -1;
  if (ec_p_chw_to_hwc(ctx, b_pix_gn, b_pix_hwc, Mdim, H0, W0) != 0) return -1;

  if (ec_p_linear(ctx, obj_q, &m->mask_mlp1_w, &m->mask_mlp1_b, NULL, b_m1, N_obj, D,    D, EC_P_ACT_GELU) != 0) return -1;
  if (ec_p_linear(ctx, b_m1,  &m->mask_mlp2_w, &m->mask_mlp2_b, NULL, b_m2, N_obj, Mdim, D, EC_P_ACT_NONE) != 0) return -1;

  ec_p_weight_t dyn_w;
  memset(&dyn_w, 0, sizeof dyn_w);
  dyn_w.dtype = EC_DTYPE_F32;
  dyn_w.rank = 2;
  dyn_w.shape[0] = N_obj; dyn_w.shape[1] = Mdim;
  dyn_w.scalar_scale = 1.0f;
  dyn_w.dev = ctx->dev;
  if (ctx->dev != EC_P_DEV_CPU) dyn_w.dev_ptr = b_m2;
  else                          dyn_w.host_ptr = b_m2;
  if (ec_p_linear(ctx, b_pix_hwc, &dyn_w, NULL, NULL, b_mlog_hwc,
                  (int)n_pix, N_obj, Mdim, EC_P_ACT_NONE) != 0) return -1;
  if (ec_p_hwc_to_chw(ctx, b_mlog_hwc, b_mlog_chw, N_obj, H0, W0) != 0) return -1;

  *out_s1_hwc   = sam3_buf_view(ctx, b_s1_hwc,   (size_t)N_img * (size_t)D);
  *out_q        = sam3_buf_view(ctx, b_q,        (size_t)N_q * (size_t)D);
  *out_cls_p    = sam3_buf_view(ctx, b_cls_p,    (size_t)N_obj * (size_t)D);
  *out_cls_h    = sam3_buf_view(ctx, b_cls_h,    (size_t)N_obj);
  *out_box2     = sam3_buf_view(ctx, b_box2,     (size_t)N_obj * 4u);
  *out_iou      = sam3_buf_view(ctx, b_iou,      (size_t)N_obj);
  *out_mlog_chw = sam3_buf_view(ctx, b_mlog_chw, (size_t)N_obj * n_pix);
  return 0;
}

// Shared decoder + presence head + mask decoder core (Whole-Model Graphed in FAST tier!)
static int sam3_decode_core(
    ec_sam3_model_t *m,
    const sam3_pyr_t *pyr,
    const ec_p_buf_t *prompt_toks, int n_prompt,
    const float *text_pooled_host, int has_text,
    const float *override_query_host, int override_nq,
    int out_H, int out_W,
    float score_thresh, float presence_thresh, float mask_thresh,
    int force_keep_top1, int track_id,
    ec_sam3_result_t *out_res,
    float *out_best_query_host, float *out_best_mask_logits_host) {
  ec_p_ctx_t *ctx = m->ctx;
  const int D = m->cfg.fpn_dim;
  const int Hf = pyr->Hf, Wf = pyr->Wf, N_img = Hf * Wf;
  const int H0 = Hf * 2, W0 = Wf * 2;
  const size_t n_pix = (size_t)H0 * (size_t)W0;
  const int N_obj = override_query_host ? override_nq : m->cfg.num_queries;
  const int N_q   = 1 + N_obj;
  const int use_graph = (ctx->dev != EC_P_DEV_CPU && ctx->tier == EC_P_TIER_FAST);

  ec_p_buf_t tmp_q = {0}, tmp_work = {0}, b_img_pool = {0}, b_align = {0};
  ec_p_buf_t v_s1_hwc = {0}, v_q = {0}, v_pres = {0}, v_cls_p = {0}, v_cls_h = {0}, v_box2 = {0}, v_iou = {0}, v_mlog_chw = {0};

  float *q_init_h = NULL, *s1_fus_h = NULL, *cls_p_h = NULL, *cls_h = NULL;
  float *box_h = NULL, *iou_h = NULL, *pres_h = NULL, *align_h = NULL;
  int rc = -1;

  q_init_h = (float *)calloc((size_t)N_q * (size_t)D, sizeof(float));
  if (!q_init_h) goto cleanup;
  if (m->presence_token.host_ptr) ec_p_weight_read_row_f32(&m->presence_token, 0, D, q_init_h);
  if (override_query_host) {
    memcpy(q_init_h + D, override_query_host, (size_t)N_obj * (size_t)D * sizeof(float));
  } else {
    for (int i = 0; i < N_obj; i++)
      ec_p_weight_read_row_f32(&m->query_embed, i, D, q_init_h + (size_t)(i + 1) * (size_t)D);
  }

  if (use_graph) {
    sam3_dec_graph_t *g = &m->g_dec;
    size_t n_pr_d = (size_t)n_prompt * (size_t)D;
    size_t n_q_d  = (size_t)N_q * (size_t)D;
    if (g->valid && g->n_prompt == n_prompt && g->N_obj == N_obj && g->tier == (int)ctx->tier &&
        g->in_s0.count == pyr->s0.count && g->in_s1.count == pyr->s1.count && g->in_s2.count == pyr->s2.count) {
      if (ec_p_buf_copy(ctx, &g->in_s0, &pyr->s0, pyr->s0.count) != 0) goto cleanup;
      if (ec_p_buf_copy(ctx, &g->in_s1, &pyr->s1, pyr->s1.count) != 0) goto cleanup;
      if (ec_p_buf_copy(ctx, &g->in_s2, &pyr->s2, pyr->s2.count) != 0) goto cleanup;
      if (ec_p_buf_copy(ctx, &g->in_prompt, prompt_toks, n_pr_d) != 0) goto cleanup;
      if (ec_p_buf_upload_async(ctx, &g->in_q, q_init_h, n_q_d) != 0) goto cleanup;
      if (ec_p_graph_replay(ctx, &g->graph) != 0) goto cleanup;
      v_s1_hwc = g->out_s1_hwc; v_q = g->out_q; v_pres = g->out_pres;
      v_cls_p = g->out_cls_p; v_cls_h = g->out_cls_h; v_box2 = g->out_box2;
      v_iou = g->out_iou; v_mlog_chw = g->out_mlog_chw;
    } else {
      sam3_dec_graph_free(g);
      size_t wneed = sam3_dec_work_size(m, Hf, Wf, n_prompt, N_obj);
      if (ec_p_buf_alloc(ctx, &g->in_s0, pyr->s0.count) != 0 ||
          ec_p_buf_alloc(ctx, &g->in_s1, pyr->s1.count) != 0 ||
          ec_p_buf_alloc(ctx, &g->in_s2, pyr->s2.count) != 0 ||
          ec_p_buf_alloc(ctx, &g->in_prompt, n_pr_d) != 0 ||
          ec_p_buf_alloc(ctx, &g->in_q, n_q_d) != 0 ||
          ec_p_buf_alloc(ctx, &g->b_work, wneed) != 0) {
        sam3_dec_graph_free(g);
        goto cleanup;
      }
      if (ec_p_buf_copy(ctx, &g->in_s0, &pyr->s0, pyr->s0.count) != 0 ||
          ec_p_buf_copy(ctx, &g->in_s1, &pyr->s1, pyr->s1.count) != 0 ||
          ec_p_buf_copy(ctx, &g->in_s2, &pyr->s2, pyr->s2.count) != 0 ||
          ec_p_buf_copy(ctx, &g->in_prompt, prompt_toks, n_pr_d) != 0 ||
          ec_p_buf_upload(ctx, &g->in_q, q_init_h, n_q_d) != 0) {
        sam3_dec_graph_free(g);
        goto cleanup;
      }
      int captured = 0;
      if (ec_p_graph_begin(ctx) == 0) {
        int brc = sam3_dec_exec_body(m, g->in_s0.data, g->in_s1.data, g->in_s2.data, Hf, Wf,
                                     g->in_prompt.data, n_prompt, g->in_q.data, N_obj, &g->b_work,
                                     &v_s1_hwc, &v_q, &v_pres, &v_cls_p, &v_cls_h, &v_box2, &v_iou, &v_mlog_chw);
        if (brc == 0 && ec_p_graph_end(ctx, &g->graph) == 0) {
          g->valid = 1; g->tier = (int)ctx->tier; g->n_prompt = n_prompt; g->N_obj = N_obj;
          g->out_s1_hwc = v_s1_hwc; g->out_q = v_q; g->out_pres = v_pres;
          g->out_cls_p = v_cls_p; g->out_cls_h = v_cls_h; g->out_box2 = v_box2;
          g->out_iou = v_iou; g->out_mlog_chw = v_mlog_chw;
          captured = 1;
        } else {
          ec_p_graph_free(&g->graph);
        }
      }
      if (captured) {
        if (ec_p_graph_replay(ctx, &g->graph) != 0) goto cleanup;
      } else {
        if (sam3_dec_exec_body(m, g->in_s0.data, g->in_s1.data, g->in_s2.data, Hf, Wf,
                               g->in_prompt.data, n_prompt, g->in_q.data, N_obj, &g->b_work,
                               &v_s1_hwc, &v_q, &v_pres, &v_cls_p, &v_cls_h, &v_box2, &v_iou, &v_mlog_chw) != 0)
          goto cleanup;
      }
    }
  } else {
    size_t wneed = sam3_dec_work_size(m, Hf, Wf, n_prompt, N_obj);
    if (ec_p_buf_alloc(ctx, &tmp_q, (size_t)N_q * (size_t)D) != 0) goto cleanup;
    if (ec_p_buf_alloc(ctx, &tmp_work, wneed) != 0) goto cleanup;
    if (ec_p_buf_upload(ctx, &tmp_q, q_init_h, (size_t)N_q * (size_t)D) != 0) goto cleanup;
    if (sam3_dec_exec_body(m, pyr->s0.data, pyr->s1.data, pyr->s2.data, Hf, Wf,
                           prompt_toks->data, n_prompt, tmp_q.data, N_obj, &tmp_work,
                           &v_s1_hwc, &v_q, &v_pres, &v_cls_p, &v_cls_h, &v_box2, &v_iou, &v_mlog_chw) != 0)
      goto cleanup;
  }

  float presence_logit = 4.0f;
  if (v_pres.count == 1u) {
    pres_h = (float *)malloc(sizeof(float));
    if (!pres_h) goto cleanup;
    if (ec_p_buf_download(ctx, pres_h, &v_pres, 1u) != 0) goto cleanup;
    presence_logit = pres_h[0];
    if (has_text && text_pooled_host && m->pres_align_w.host_ptr) {
      s1_fus_h = (float *)malloc((size_t)N_img * (size_t)D * sizeof(float));
      align_h  = (float *)malloc((size_t)D * sizeof(float));
      if (!s1_fus_h || !align_h) goto cleanup;
      if (ec_p_buf_download(ctx, s1_fus_h, &v_s1_hwc, (size_t)N_img * (size_t)D) != 0) goto cleanup;
      float img_pool[512];
      int D_lim = (D < 512) ? D : 512;
      for (int d = 0; d < D_lim; d++) img_pool[d] = -FLT_MAX;
      for (int i = 0; i < N_img; i++) {
        for (int d = 0; d < D_lim; d++) {
          float v = s1_fus_h[(size_t)i * (size_t)D + (size_t)d];
          if (v > img_pool[d]) img_pool[d] = v;
        }
      }
      if (ec_p_buf_alloc(ctx, &b_img_pool, (size_t)D) != 0 || ec_p_buf_alloc(ctx, &b_align, (size_t)D) != 0) goto cleanup;
      if (ec_p_buf_upload(ctx, &b_img_pool, img_pool, (size_t)D) != 0) goto cleanup;
      if (ec_p_linear(ctx, b_img_pool.data, &m->pres_align_w, &m->pres_align_b, NULL, b_align.data,
                      1, D, D, EC_P_ACT_NONE) != 0) goto cleanup;
      if (ec_p_buf_download(ctx, align_h, &b_align, (size_t)D) != 0) goto cleanup;
      float dot = 0.0f;
      for (int d = 0; d < D; d++) dot += align_h[d] * text_pooled_host[d];
      presence_logit += dot / sqrtf((float)D);
    }
  }
  float presence_prob = ec_p_sigmoidf(presence_logit);
  out_res->presence_logit = presence_logit;
  out_res->presence_prob  = presence_prob;

  cls_p_h = (float *)malloc((size_t)N_obj * (size_t)D * sizeof(float));
  cls_h   = (float *)malloc((size_t)N_obj * sizeof(float));
  box_h   = (float *)malloc((size_t)N_obj * 4u * sizeof(float));
  iou_h   = (float *)malloc((size_t)N_obj * sizeof(float));
  if (!cls_p_h || !cls_h || !box_h || !iou_h) goto cleanup;

  if (ec_p_buf_download(ctx, cls_p_h, &v_cls_p, (size_t)N_obj * (size_t)D) != 0) goto cleanup;
  if (ec_p_buf_download(ctx, cls_h,   &v_cls_h, (size_t)N_obj)             != 0) goto cleanup;
  if (ec_p_buf_download(ctx, box_h,   &v_box2,  (size_t)N_obj * 4u)        != 0) goto cleanup;
  if (ec_p_buf_download(ctx, iou_h,   &v_iou,   (size_t)N_obj)             != 0) goto cleanup;
  if (out_best_query_host) {
    if (ec_p_buf_download(ctx, q_init_h, &v_q, (size_t)N_q * (size_t)D) != 0) goto cleanup;
  }

  out_res->out_H  = out_H;
  out_res->out_W  = out_W;
  out_res->mask_H = H0;
  out_res->mask_W = W0;

  int keep_idx[64];
  float keep_scores[64];
  int n_keep = 0, best_q = 0;
  float best_sc = -1.0f;

  for (int q = 0; q < N_obj; q++) {
    float logit = cls_h[q];
    if (has_text && text_pooled_host) {
      float dot = 0.0f;
      for (int d = 0; d < D; d++) dot += cls_p_h[(size_t)q * (size_t)D + (size_t)d] * text_pooled_host[d];
      logit += dot / sqrtf((float)D);
    }
    float raw_prob = ec_p_sigmoidf(logit);
    float gated_score = raw_prob * presence_prob;
    if (gated_score > best_sc) { best_sc = gated_score; best_q = q; }
    if (presence_prob >= presence_thresh && gated_score >= score_thresh && n_keep < 64) {
      keep_idx[n_keep] = q;
      keep_scores[n_keep] = gated_score;
      n_keep++;
    }
  }

  if (force_keep_top1 && n_keep == 0 && N_obj > 0) {
    keep_idx[0] = best_q;
    keep_scores[0] = best_sc;
    n_keep = 1;
  }

  if (out_best_query_host && N_obj > 0) {
    memcpy(out_best_query_host, q_init_h + (size_t)(best_q + 1) * (size_t)D, (size_t)D * sizeof(float));
  }
  if (out_best_mask_logits_host && N_obj > 0) {
    ec_p_buf_t mv = sam3_buf_view(ctx, v_mlog_chw.data + (size_t)best_q * n_pix, n_pix);
    if (ec_p_buf_download(ctx, out_best_mask_logits_host, &mv, n_pix) != 0) goto cleanup;
  }

  if (n_keep > 0) {
    out_res->dets        = (ec_p_det_t *)calloc((size_t)n_keep, sizeof(ec_p_det_t));
    out_res->masks       = (uint8_t **)calloc((size_t)n_keep, sizeof(uint8_t *));
    out_res->mask_logits = (float **)calloc((size_t)n_keep, sizeof(float *));
    if (!out_res->dets || !out_res->masks || !out_res->mask_logits) goto cleanup;
    out_res->n_dets = n_keep;

    for (int k = 0; k < n_keep; k++) {
      int q = keep_idx[k];
      float cxcywh[4] = {
        ec_p_sigmoidf(box_h[q * 4 + 0]), ec_p_sigmoidf(box_h[q * 4 + 1]),
        ec_p_sigmoidf(box_h[q * 4 + 2]), ec_p_sigmoidf(box_h[q * 4 + 3])
      };
      float xyxy[4];
      ec_p_cxcywh_to_xyxy(cxcywh, xyxy, (float)out_W, (float)out_H);
      out_res->dets[k].x1       = xyxy[0];
      out_res->dets[k].y1       = xyxy[1];
      out_res->dets[k].x2       = xyxy[2];
      out_res->dets[k].y2       = xyxy[3];
      out_res->dets[k].score    = keep_scores[k];
      out_res->dets[k].class_id = 0;
      out_res->dets[k].track_id = track_id;
      out_res->dets[k].pred_iou = ec_p_sigmoidf(iou_h[q]);

      out_res->masks[k]       = (uint8_t *)malloc((size_t)out_H * (size_t)out_W);
      out_res->mask_logits[k] = (float *)malloc(n_pix * sizeof(float));
      if (!out_res->masks[k] || !out_res->mask_logits[k]) goto cleanup;

      const float *ml_dev = v_mlog_chw.data + (size_t)q * n_pix;
      ec_p_buf_t mv = sam3_buf_view(ctx, (float *)ml_dev, n_pix);
      if (ec_p_buf_download(ctx, out_res->mask_logits[k], &mv, n_pix) != 0) goto cleanup;
      if (ec_p_mask_upsample_binarize(ctx, ml_dev, H0, W0, out_H, out_W, mask_thresh,
                                      out_res->masks[k], &out_res->dets[k].stability) != 0) goto cleanup;
    }
  }
  rc = 0;

cleanup:
  free(q_init_h); free(s1_fus_h); free(cls_p_h); free(cls_h);
  free(box_h); free(iou_h); free(pres_h); free(align_h);
  ec_p_buf_free(&tmp_q); ec_p_buf_free(&tmp_work);
  ec_p_buf_free(&b_img_pool); ec_p_buf_free(&b_align);
  if (rc != 0) ec_sam3_result_free(out_res);
  return rc;
}

int ec_sam3_segment_image(
    ec_sam3_model_t *m,
    const float *image_chw, int img_H, int img_W,
    const ec_sam3_prompt_t *prompt,
    ec_sam3_result_t *out_res) {
  if (out_res) memset(out_res, 0, sizeof *out_res);
  if (!m || !image_chw || !out_res || img_H <= 0 || img_W <= 0) return -1;
  double t0 = ec_p_now_ms();

  sam3_pyr_t pyr = {0};
  ec_p_buf_t b_prompt = {0}, b_mp_in = {0}, b_mp_f = {0};
  int n_prompt = 0, has_text = 0;
  float *text_pooled = (float *)calloc((size_t)m->cfg.fpn_dim, sizeof(float));
  if (!text_pooled) return -1;

  int has_mask_prompt = (prompt && prompt->mask_prompt && prompt->mask_prompt_h > 0 && prompt->mask_prompt_w > 0 && m->mask_prompt_w.host_ptr);
  int rc = sam3_encode_image(m, image_chw, img_H, img_W, !has_mask_prompt, &pyr);
  if (rc == 0 && has_mask_prompt) {
    // Encode dense mask prompt and fuse into FPN s1
    ec_p_buf_t b_mp_raw = {0};
    size_t mp_n = (size_t)prompt->mask_prompt_h * (size_t)prompt->mask_prompt_w;
    size_t s1_n = (size_t)m->cfg.fpn_dim * (size_t)pyr.Hf * (size_t)pyr.Wf;
    if (ec_p_buf_alloc(m->ctx, &b_mp_raw, mp_n) == 0 &&
        ec_p_buf_upload(m->ctx, &b_mp_raw, prompt->mask_prompt, mp_n) == 0 &&
        ec_p_buf_alloc(m->ctx, &b_mp_in, (size_t)pyr.Hf * (size_t)pyr.Wf) == 0 &&
        ec_p_buf_alloc(m->ctx, &b_mp_f, s1_n) == 0 &&
        ec_p_bilinear_resize(m->ctx, b_mp_raw.data, b_mp_in.data, 1,
                             prompt->mask_prompt_h, prompt->mask_prompt_w, pyr.Hf, pyr.Wf, 0) == 0 &&
        ec_p_conv2d(m->ctx, b_mp_in.data, &m->mask_prompt_w, &m->mask_prompt_b, b_mp_f.data,
                    1, pyr.Hf, pyr.Wf, m->cfg.fpn_dim, 3, 3, 1, 1, 1, 1, 1, 1, 1, EC_P_ACT_GELU) == 0) {
      ec_p_add(m->ctx, pyr.s1.data, b_mp_f.data, pyr.s1.data, s1_n);
    }
    ec_p_buf_free(&b_mp_raw);
    ec_p_buf_free(&b_mp_in);
    ec_p_buf_free(&b_mp_f);
  }

  if (rc == 0) {
    rc = sam3_encode_prompts(m, prompt, &pyr, &b_prompt, &n_prompt, text_pooled, &has_text);
  }
  if (rc == 0) {
    float sc_th = (prompt && prompt->score_thresh > 0.0f)    ? prompt->score_thresh    : 0.30f;
    float pr_th = (prompt && prompt->presence_thresh > 0.0f) ? prompt->presence_thresh : 0.35f;
    float mk_th = prompt ? prompt->mask_thresh : 0.0f;
    rc = sam3_decode_core(m, &pyr, &b_prompt, n_prompt, text_pooled, has_text,
                          NULL, 0, img_H, img_W, sc_th, pr_th, mk_th, 0, -1, out_res, NULL, NULL);
  }

  ec_p_ctx_sync(m->ctx);
  out_res->elapsed_ms = ec_p_now_ms() - t0;
  free(text_pooled);
  ec_p_buf_free(&b_prompt);
  sam3_pyr_free(&pyr);
  return rc;
}

void ec_sam3_result_free(ec_sam3_result_t *res) {
  if (!res) return;
  if (res->masks) {
    for (int i = 0; i < res->n_dets; i++) free(res->masks[i]);
    free(res->masks);
  }
  if (res->mask_logits) {
    for (int i = 0; i < res->n_dets; i++) free(res->mask_logits[i]);
    free(res->mask_logits);
  }
  free(res->dets);
  memset(res, 0, sizeof *res);
}

// ---------------------------------------------------------------------------
// 3. SAM 2 / SAM 3 Streaming Video Memory Tracker (Occlusion-Resilient!)
// ---------------------------------------------------------------------------

int ec_sam3_tracker_init(ec_sam3_tracker_t *tr, ec_sam3_model_t *m, float occlusion_thresh) {
  if (!tr) return -1;
  memset(tr, 0, sizeof *tr);
  if (!m) return -1;
  tr->model = m;
  tr->next_track_id = 1;
  tr->occlusion_thresh = (occlusion_thresh > 0.0f) ? occlusion_thresh : 0.35f;
  return 0;
}

void ec_sam3_tracker_free(ec_sam3_tracker_t *tr) {
  if (!tr) return;
  for (int i = 0; i < EC_SAM3_MAX_TRACKS; i++) {
    for (int k = 0; k < EC_SAM3_MAX_MEM; k++) {
      ec_p_buf_free(&tr->slots[i].mem_feats[k]);
      ec_p_buf_free(&tr->slots[i].obj_ptrs[k]);
    }
  }
  memset(tr, 0, sizeof *tr);
}

// Encode (frame FPN s1, mask_logits [2*Hf, 2*Wf]) -> spatial memory [mem_dim, Hf, Wf]
static int sam3_encode_memory_slot(
    ec_sam3_model_t *m, const sam3_pyr_t *pyr,
    const float *mask_logits_host, const float *obj_ptr_host,
    ec_p_buf_t *dst_mem_feat, ec_p_buf_t *dst_obj_ptr) {
  ec_p_ctx_t *ctx = m->ctx;
  const int D = m->cfg.fpn_dim;
  const int M = m->cfg.mem_dim;
  const int Hf = pyr->Hf, Wf = pyr->Wf;
  const int H0 = Hf * 2, W0 = Wf * 2;
  size_t mem_n = (size_t)M * (size_t)Hf * (size_t)Wf;

  ec_p_buf_t b_ml = {0}, b_mconv = {0}, b_fconv = {0}, b_sum = {0};
  int rc = -1;

  ec_p_buf_free(dst_mem_feat);
  ec_p_buf_free(dst_obj_ptr);
  if (ec_p_buf_alloc(ctx, dst_mem_feat, mem_n) != 0) goto cleanup;
  if (ec_p_buf_alloc(ctx, dst_obj_ptr,  (size_t)D) != 0) goto cleanup;
  if (ec_p_buf_upload(ctx, dst_obj_ptr, obj_ptr_host, (size_t)D) != 0) goto cleanup;

  if (m->mem_mask_w.host_ptr && m->mem_feat_w.host_ptr) {
    if (ec_p_buf_alloc(ctx, &b_ml,    (size_t)H0 * (size_t)W0) != 0) goto cleanup;
    if (ec_p_buf_alloc(ctx, &b_mconv, mem_n) != 0) goto cleanup;
    if (ec_p_buf_alloc(ctx, &b_fconv, mem_n) != 0) goto cleanup;
    if (ec_p_buf_alloc(ctx, &b_sum,   mem_n) != 0) goto cleanup;
    if (ec_p_buf_upload(ctx, &b_ml, mask_logits_host, (size_t)H0 * (size_t)W0) != 0) goto cleanup;

    if (ec_p_conv2d(ctx, b_ml.data, &m->mem_mask_w, &m->mem_mask_b, b_mconv.data,
                    1, H0, W0, M, 3, 3, 2, 2, 1, 1, 1, 1, 1, EC_P_ACT_GELU) != 0) goto cleanup;
    if (ec_p_conv2d(ctx, pyr->s1.data, &m->mem_feat_w, &m->mem_feat_b, b_fconv.data,
                    D, Hf, Wf, M, 1, 1, 1, 1, 0, 0, 1, 1, 1, EC_P_ACT_NONE) != 0) goto cleanup;
    if (ec_p_add(ctx, b_mconv.data, b_fconv.data, b_sum.data, mem_n) != 0) goto cleanup;
    int mg = (M % 4 == 0) ? 4 : 1;
    if (ec_p_groupnorm(ctx, b_sum.data, &m->mem_gn_w, &m->mem_gn_b, dst_mem_feat->data,
                       M, Hf, Wf, mg, 1e-5f, EC_P_ACT_GELU) != 0) goto cleanup;
  } else {
    // Fallback if checkpoint omits memory_encoder weights
    if (ec_p_buf_copy(ctx, dst_mem_feat, &pyr->s1, mem_n < pyr->s1.count ? mem_n : pyr->s1.count) != 0)
      goto cleanup;
  }
  rc = 0;

cleanup:
  ec_p_buf_free(&b_ml); ec_p_buf_free(&b_mconv); ec_p_buf_free(&b_fconv); ec_p_buf_free(&b_sum);
  return rc;
}

int ec_sam3_tracker_add_prompt(
    ec_sam3_tracker_t *tr,
    const float *frame_chw, int img_H, int img_W,
    const ec_sam3_prompt_t *prompt,
    int *out_track_id, ec_sam3_result_t *out_res) {
  if (out_res) memset(out_res, 0, sizeof *out_res);
  if (!tr || !tr->model || !frame_chw || !out_res) return -1;

  int slot_idx = -1;
  for (int i = 0; i < EC_SAM3_MAX_TRACKS; i++) {
    if (!tr->slots[i].active) { slot_idx = i; break; }
  }
  if (slot_idx < 0) return -1;

  ec_sam3_model_t *m = tr->model;
  const int D = m->cfg.fpn_dim;
  double t0 = ec_p_now_ms();
  sam3_pyr_t pyr = {0};
  ec_p_buf_t b_prompt = {0};
  int n_prompt = 0, has_text = 0;
  float *text_pooled = (float *)calloc((size_t)D, sizeof(float));
  float *best_q      = (float *)calloc((size_t)D, sizeof(float));
  if (!text_pooled || !best_q) { free(text_pooled); free(best_q); return -1; }

  int rc = sam3_encode_image(m, frame_chw, img_H, img_W, 1, &pyr);
  float *best_ml = NULL;
  if (rc == 0) {
    best_ml = (float *)calloc((size_t)(pyr.Hf * 2) * (size_t)(pyr.Wf * 2), sizeof(float));
    if (!best_ml) rc = -1;
  }
  if (rc == 0) rc = sam3_encode_prompts(m, prompt, &pyr, &b_prompt, &n_prompt, text_pooled, &has_text);
  int tid = tr->next_track_id++;
  if (rc == 0) {
    float sc_th = (prompt && prompt->score_thresh > 0.0f)    ? prompt->score_thresh    : 0.25f;
    float pr_th = (prompt && prompt->presence_thresh > 0.0f) ? prompt->presence_thresh : 0.25f;
    float mk_th = prompt ? prompt->mask_thresh : 0.0f;
    rc = sam3_decode_core(m, &pyr, &b_prompt, n_prompt, text_pooled, has_text,
                          NULL, 0, img_H, img_W, sc_th, pr_th, mk_th, 1, tid, out_res, best_q, best_ml);
  }
  if (rc == 0 && out_res->n_dets > 0) {
    ec_sam3_track_slot_t *s = &tr->slots[slot_idx];
    s->track_id = tid;
    s->active = 1;
    s->last_frame_idx = tr->frame_index;
    s->occluded_streak = 0;
    s->n_mem = 1;
    s->mem_write_cursor = 1;
    s->mem_frames[0] = tr->frame_index;

    // Anchor track spatial ROI when geometric box or point prompt is provided (multi-object disambiguation)
    s->has_spatial_anchor = 0;
    if (prompt && prompt->n_boxes > 0) {
      s->anchor_box[0] = prompt->boxes[0].x1 * (float)img_W;
      s->anchor_box[1] = prompt->boxes[0].y1 * (float)img_H;
      s->anchor_box[2] = prompt->boxes[0].x2 * (float)img_W;
      s->anchor_box[3] = prompt->boxes[0].y2 * (float)img_H;
      s->has_spatial_anchor = 1;
    } else if (prompt && prompt->n_points > 0) {
      float px = prompt->points[0].x * (float)img_W;
      float py = prompt->points[0].y * (float)img_H;
      float rw = 0.18f * (float)img_W, rh = 0.18f * (float)img_H;
      s->anchor_box[0] = (px - rw > 0.0f) ? (px - rw) : 0.0f;
      s->anchor_box[1] = (py - rh > 0.0f) ? (py - rh) : 0.0f;
      s->anchor_box[2] = (px + rw < (float)img_W) ? (px + rw) : (float)img_W;
      s->anchor_box[3] = (py + rh < (float)img_H) ? (py + rh) : (float)img_H;
      s->has_spatial_anchor = 1;
    }

    int pick = 0;
    if (s->has_spatial_anchor && out_res->n_dets > 1) {
      float best_a = -1.0f;
      for (int k = 0; k < out_res->n_dets; k++) {
        float kb[4] = { out_res->dets[k].x1, out_res->dets[k].y1, out_res->dets[k].x2, out_res->dets[k].y2 };
        float a = out_res->dets[k].score * (0.5f + 0.5f * ec_p_box_iou(kb, s->anchor_box));
        if (a > best_a) { best_a = a; pick = k; }
      }
      if (pick > 0) {
        ec_p_det_t td = out_res->dets[0]; out_res->dets[0] = out_res->dets[pick]; out_res->dets[pick] = td;
        uint8_t *tm = out_res->masks[0]; out_res->masks[0] = out_res->masks[pick]; out_res->masks[pick] = tm;
        float *tl = out_res->mask_logits[0]; out_res->mask_logits[0] = out_res->mask_logits[pick]; out_res->mask_logits[pick] = tl;
      }
    }

    if (s->has_spatial_anchor) {
      memcpy(s->last_box, s->anchor_box, sizeof s->last_box);
    } else {
      s->last_box[0] = out_res->dets[0].x1;
      s->last_box[1] = out_res->dets[0].y1;
      s->last_box[2] = out_res->dets[0].x2;
      s->last_box[3] = out_res->dets[0].y2;
      memcpy(s->anchor_box, s->last_box, sizeof s->anchor_box);
    }
    s->last_score = out_res->dets[0].score;
    rc = sam3_encode_memory_slot(m, &pyr, best_ml, best_q, &s->mem_feats[0], &s->obj_ptrs[0]);
    if (out_track_id) *out_track_id = tid;
  }

  ec_p_ctx_sync(m->ctx);
  out_res->elapsed_ms = ec_p_now_ms() - t0;
  free(text_pooled); free(best_q); free(best_ml);
  ec_p_buf_free(&b_prompt);
  sam3_pyr_free(&pyr);
  return rc;
}

int ec_sam3_tracker_remove_track(ec_sam3_tracker_t *tr, int track_id) {
  if (!tr || track_id <= 0) return -1;
  for (int i = 0; i < EC_SAM3_MAX_TRACKS; i++) {
    if (tr->slots[i].active && tr->slots[i].track_id == track_id) {
      for (int k = 0; k < EC_SAM3_MAX_MEM; k++) {
        ec_p_buf_free(&tr->slots[i].mem_feats[k]);
        ec_p_buf_free(&tr->slots[i].obj_ptrs[k]);
      }
      memset(&tr->slots[i], 0, sizeof tr->slots[i]);
      return 0;
    }
  }
  return -1;
}

static float sam3_roi_energy(const float *chw, int H, int W, const float box[4]) {
  float bw = box[2] - box[0], bh = box[3] - box[1];
  float mx = bw * 0.25f, my = bh * 0.25f;
  int x0 = (int)floorf(box[0] - mx), y0 = (int)floorf(box[1] - my);
  int x1 = (int)ceilf(box[2] + mx),  y1 = (int)ceilf(box[3] + my);
  if (x0 < 0) x0 = 0;
  if (y0 < 0) y0 = 0;
  if (x1 > W) x1 = W;
  if (y1 > H) y1 = H;
  if (x1 <= x0 || y1 <= y0) return 0.0f;
  size_t hw = (size_t)H * (size_t)W;
  double sum = 0.0;
  size_t cnt = 0;
  for (int y = y0; y < y1; y++) {
    for (int x = x0; x < x1; x++) {
      size_t p = (size_t)y * (size_t)W + (size_t)x;
      sum += (double)fabsf(chw[0 * hw + p]) + (double)fabsf(chw[1 * hw + p]) + (double)fabsf(chw[2 * hw + p]);
      cnt += 3u;
    }
  }
  return cnt ? (float)(sum / (double)cnt) : 0.0f;
}

int ec_sam3_tracker_step(
    ec_sam3_tracker_t *tr,
    const float *frame_chw, int img_H, int img_W,
    ec_sam3_result_t *out_res) {
  if (out_res) memset(out_res, 0, sizeof *out_res);
  if (!tr || !tr->model || !frame_chw || !out_res) return -1;
  tr->frame_index++;

  ec_sam3_model_t *m = tr->model;
  ec_p_ctx_t *ctx = m->ctx;
  const int D = m->cfg.fpn_dim;
  const int M = m->cfg.mem_dim;
  double t0 = ec_p_now_ms();

  // Compute global frame energy for occlusion detection (detects blank/blackout/occluded frames cleanly)
  size_t img_elems = (size_t)3 * (size_t)img_H * (size_t)img_W;
  double frame_energy = 0.0;
  for (size_t i = 0; i < img_elems; i++) frame_energy += (double)fabsf(frame_chw[i]);
  float mean_abs_px = (float)(frame_energy / (double)img_elems);

  sam3_pyr_t pyr = {0};
  if (sam3_encode_image(m, frame_chw, img_H, img_W, 1, &pyr) != 0) return -1;
  const int Hf = pyr.Hf, Wf = pyr.Wf, N_img = Hf * Wf;
  const int H0 = Hf * 2, W0 = Wf * 2;
  const int nH = m->cfg.dec_heads, dH = D / nH;

  // Allocate combined output slots across all active tracks
  int n_active = 0;
  for (int i = 0; i < EC_SAM3_MAX_TRACKS; i++) if (tr->slots[i].active) n_active++;
  if (n_active == 0) { sam3_pyr_free(&pyr); return 0; }

  out_res->dets        = (ec_p_det_t *)calloc((size_t)n_active, sizeof(ec_p_det_t));
  out_res->masks       = (uint8_t **)calloc((size_t)n_active, sizeof(uint8_t *));
  out_res->mask_logits = (float **)calloc((size_t)n_active, sizeof(float *));
  out_res->out_H = img_H; out_res->out_W = img_W;
  out_res->mask_H = H0;   out_res->mask_W = W0;
  if (!out_res->dets || !out_res->masks || !out_res->mask_logits) {
    ec_sam3_result_free(out_res);
    sam3_pyr_free(&pyr);
    return -1;
  }

  // Track-level decoded candidates for simultaneous multi-object IoU + mask-score association
  ec_sam3_result_t slot_res[EC_SAM3_MAX_TRACKS];
  float *slot_best_q[EC_SAM3_MAX_TRACKS];
  float *slot_best_ml[EC_SAM3_MAX_TRACKS];
  int    slot_ok[EC_SAM3_MAX_TRACKS];
  float  slot_roi_e[EC_SAM3_MAX_TRACKS];
  memset(slot_res, 0, sizeof slot_res);
  memset(slot_best_q, 0, sizeof slot_best_q);
  memset(slot_best_ml, 0, sizeof slot_best_ml);
  memset(slot_ok, 0, sizeof slot_ok);
  memset(slot_roi_e, 0, sizeof slot_roi_e);

  for (int si = 0; si < EC_SAM3_MAX_TRACKS; si++) {
    ec_sam3_track_slot_t *s = &tr->slots[si];
    if (!s->active || s->n_mem <= 0) continue;

    // 1. Assemble Temporal Memory Bank Tokens: [mem_feats_proj (n_mem * N_img); obj_ptrs (n_mem)]
    int n_mem = s->n_mem;
    int n_mem_tok = n_mem * (N_img + 1);
    ec_p_buf_t b_mem_toks = {0}, b_m_hwc = {0}, b_m_proj = {0};
    ec_p_buf_t b_cur_hwc = {0}, b_mq = {0}, b_mk = {0}, b_mv = {0}, b_mo = {0}, b_mtmp = {0};
    sam3_pyr_t cond_pyr = {0};
    float *q_seed = (float *)calloc((size_t)D, sizeof(float));
    float *best_q = (float *)calloc((size_t)D, sizeof(float));
    float *best_ml = (float *)calloc((size_t)H0 * (size_t)W0, sizeof(float));

    int trc = -1;
    if (!q_seed || !best_q || !best_ml) goto track_clean;
    if (ec_p_buf_alloc(ctx, &b_mem_toks, (size_t)n_mem_tok * (size_t)D) != 0) goto track_clean;
    if (ec_p_buf_alloc(ctx, &b_m_hwc,    (size_t)N_img * (size_t)M)     != 0) goto track_clean;
    if (ec_p_buf_alloc(ctx, &b_m_proj,   (size_t)N_img * (size_t)D)     != 0) goto track_clean;

    size_t tok_off = 0;
    for (int k = 0; k < n_mem; k++) {
      if (ec_p_chw_to_hwc(ctx, s->mem_feats[k].data, b_m_hwc.data, M, Hf, Wf) != 0) goto track_clean;
      if (m->mem_to_d_w.host_ptr) {
        if (ec_p_linear(ctx, b_m_hwc.data, &m->mem_to_d_w, &m->mem_to_d_b, NULL, b_m_proj.data,
                        N_img, D, M, EC_P_ACT_NONE) != 0) goto track_clean;
      } else {
        if (ec_p_buf_copy(ctx, &b_m_proj, &b_m_hwc, (size_t)N_img * (size_t)D) != 0) goto track_clean;
      }
      ec_p_buf_t dv1 = { .data = b_mem_toks.data + tok_off, .count = (size_t)N_img * (size_t)D, .dev = ctx->dev };
      if (ec_p_buf_copy(ctx, &dv1, &b_m_proj, dv1.count) != 0) goto track_clean;
      tok_off += dv1.count;
      ec_p_buf_t dv2 = { .data = b_mem_toks.data + tok_off, .count = (size_t)D, .dev = ctx->dev };
      if (ec_p_buf_copy(ctx, &dv2, &s->obj_ptrs[k], (size_t)D) != 0) goto track_clean;
      tok_off += (size_t)D;
    }

    // 2. Memory Cross-Attention: current frame s1 attends to Temporal Memory Bank
    if (ec_p_buf_alloc(ctx, &b_cur_hwc, (size_t)N_img * (size_t)D) != 0) goto track_clean;
    if (ec_p_buf_alloc(ctx, &b_mq,      (size_t)N_img * (size_t)D) != 0) goto track_clean;
    if (ec_p_buf_alloc(ctx, &b_mk,      (size_t)n_mem_tok * (size_t)D) != 0) goto track_clean;
    if (ec_p_buf_alloc(ctx, &b_mv,      (size_t)n_mem_tok * (size_t)D) != 0) goto track_clean;
    if (ec_p_buf_alloc(ctx, &b_mo,      (size_t)N_img * (size_t)D) != 0) goto track_clean;
    if (ec_p_buf_alloc(ctx, &b_mtmp,    (size_t)N_img * (size_t)D) != 0) goto track_clean;
    if (ec_p_buf_alloc(ctx, &cond_pyr.s1, (size_t)D * (size_t)N_img) != 0) goto track_clean;
    cond_pyr.Hf = Hf; cond_pyr.Wf = Wf;
    cond_pyr.s0 = pyr.s0;
    cond_pyr.s2 = pyr.s2;

    if (ec_p_chw_to_hwc(ctx, pyr.s1.data, b_cur_hwc.data, D, Hf, Wf) != 0) goto track_clean;
    if (m->mem_q_w.host_ptr) {
      if (ec_p_linear(ctx, b_cur_hwc.data,  &m->mem_q_w, &m->mem_q_b, NULL, b_mq.data, N_img,     D, D, EC_P_ACT_NONE) != 0) goto track_clean;
      if (ec_p_linear(ctx, b_mem_toks.data, &m->mem_k_w, &m->mem_k_b, NULL, b_mk.data, n_mem_tok, D, D, EC_P_ACT_NONE) != 0) goto track_clean;
      if (ec_p_linear(ctx, b_mem_toks.data, &m->mem_v_w, &m->mem_v_b, NULL, b_mv.data, n_mem_tok, D, D, EC_P_ACT_NONE) != 0) goto track_clean;
      if (ec_p_mha(ctx, b_mq.data, b_mk.data, b_mv.data, b_mo.data, 1, N_img, n_mem_tok, nH, dH, 0.0f, 0) != 0) goto track_clean;
      if (ec_p_linear(ctx, b_mo.data, &m->mem_o_w, &m->mem_o_b, b_cur_hwc.data, b_mtmp.data, N_img, D, D, EC_P_ACT_NONE) != 0) goto track_clean;
      if (ec_p_layernorm(ctx, b_mtmp.data, &m->mem_ln_w, &m->mem_ln_b, b_cur_hwc.data, N_img, D, 1e-6f) != 0) goto track_clean;
    }
    if (ec_p_hwc_to_chw(ctx, b_cur_hwc.data, cond_pyr.s1.data, D, Hf, Wf) != 0) goto track_clean;
    if (ec_p_buf_download(ctx, q_seed, &s->obj_ptrs[0], (size_t)D) != 0) goto track_clean;

    // 3. Decode mask + box + confidence candidates for this tracked object
    trc = sam3_decode_core(m, &cond_pyr, &b_mem_toks, n_mem_tok, NULL, 0,
                           q_seed, 1, img_H, img_W, 0.0f, 0.0f, 0.0f, 1, s->track_id,
                           &slot_res[si], best_q, best_ml);
    if (trc == 0 && slot_res[si].n_dets > 0) {
      slot_ok[si] = 1;
      slot_roi_e[si] = (n_active > 1 && s->has_spatial_anchor)
                           ? sam3_roi_energy(frame_chw, img_H, img_W, s->last_box)
                           : mean_abs_px;
      slot_best_q[si]  = best_q;  best_q  = NULL;
      slot_best_ml[si] = best_ml; best_ml = NULL;
    }

track_clean:
    free(q_seed); free(best_q); free(best_ml);
    ec_p_buf_free(&b_mem_toks); ec_p_buf_free(&b_m_hwc); ec_p_buf_free(&b_m_proj);
    ec_p_buf_free(&b_cur_hwc); ec_p_buf_free(&b_mq); ec_p_buf_free(&b_mk);
    ec_p_buf_free(&b_mv); ec_p_buf_free(&b_mo); ec_p_buf_free(&b_mtmp);
    ec_p_buf_free(&cond_pyr.s1);
  }

  // 4. Multi-Object IoU + Mask-Score 1-to-1 Association & Per-Track Occlusion Gating
  int assigned[EC_SAM3_MAX_TRACKS];
  int used_qidx[64];
  memset(assigned, 0, sizeof assigned);
  memset(used_qidx, 0, sizeof used_qidx);

  for (int pass = 0; pass < n_active; pass++) {
    int best_si = -1, best_ci = -1;
    float best_assoc = -1.0f;
    for (int si = 0; si < EC_SAM3_MAX_TRACKS; si++) {
      if (!slot_ok[si] || assigned[si]) continue;
      ec_sam3_track_slot_t *s = &tr->slots[si];
      ec_sam3_result_t *sr = &slot_res[si];
      if (n_active == 1) {
        // Exact single-track path (preserves <= 1e-5 parity)
        best_si = si; best_ci = 0; best_assoc = sr->dets[0].score;
        break;
      }
      // Per-object local ROI occlusion gating (handles partial single-object occlusion!)
      if (mean_abs_px < 0.02f || (s->has_spatial_anchor && slot_roi_e[si] < 0.12f)) continue;
      for (int ci = 0; ci < sr->n_dets; ci++) {
        float cb[4] = { sr->dets[ci].x1, sr->dets[ci].y1, sr->dets[ci].x2, sr->dets[ci].y2 };
        float iou_p = ec_p_box_iou(cb, s->last_box);
        float mq    = 0.5f * (sr->dets[ci].pred_iou + sr->dets[ci].stability);
        float dup_pen = (ci < 64 && used_qidx[ci]) ? 0.35f : 1.0f;
        float assoc = sr->dets[ci].score * (0.40f + 0.35f * iou_p + 0.25f * mq) * dup_pen;
        if (assoc > best_assoc) { best_assoc = assoc; best_si = si; best_ci = ci; }
      }
    }
    if (best_si < 0) break;
    assigned[best_si] = 1;
    if (best_ci >= 0 && best_ci < 64) used_qidx[best_ci] = 1;

    ec_sam3_track_slot_t *s = &tr->slots[best_si];
    ec_sam3_result_t *sr = &slot_res[best_si];
    float obj_score = sr->dets[best_ci].score;
    if (mean_abs_px < 0.02f) obj_score *= (mean_abs_px / 0.02f);
    sr->dets[best_ci].score = obj_score;

    if (obj_score >= tr->occlusion_thresh) {
      s->occluded_streak = 0;
      s->last_frame_idx = tr->frame_index;
      s->last_score = obj_score;
      if (!s->has_spatial_anchor) {
        s->last_box[0] = sr->dets[best_ci].x1; s->last_box[1] = sr->dets[best_ci].y1;
        s->last_box[2] = sr->dets[best_ci].x2; s->last_box[3] = sr->dets[best_ci].y2;
      }

      int max_m = m->cfg.max_mem_frames;
      if (max_m > EC_SAM3_MAX_MEM) max_m = EC_SAM3_MAX_MEM;
      if (max_m < 2) max_m = 2;
      int wslot = (s->n_mem < max_m) ? s->n_mem++ : s->mem_write_cursor;
      if (wslot == 0) wslot = 1;
      s->mem_write_cursor = (wslot + 1 < max_m) ? (wslot + 1) : 1;
      s->mem_frames[wslot] = tr->frame_index;
      sam3_encode_memory_slot(m, &pyr, sr->mask_logits[best_ci], slot_best_q[best_si],
                              &s->mem_feats[wslot], &s->obj_ptrs[wslot]);

      int dst_i = out_res->n_dets++;
      out_res->dets[dst_i]        = sr->dets[best_ci];
      out_res->dets[dst_i].track_id = s->track_id;
      out_res->masks[dst_i]       = sr->masks[best_ci];       sr->masks[best_ci] = NULL;
      out_res->mask_logits[dst_i] = sr->mask_logits[best_ci]; sr->mask_logits[best_ci] = NULL;
      out_res->presence_logit = sr->presence_logit;
      out_res->presence_prob  = sr->presence_prob;
    } else {
      s->occluded_streak++;
    }
  }

  // Increment occluded_streak for any active tracks that were gated as occluded
  for (int si = 0; si < EC_SAM3_MAX_TRACKS; si++) {
    if (tr->slots[si].active && slot_ok[si] && !assigned[si]) {
      tr->slots[si].occluded_streak++;
    }
    ec_sam3_result_free(&slot_res[si]);
    free(slot_best_q[si]);
    free(slot_best_ml[si]);
  }

  ec_p_ctx_sync(ctx);
  out_res->elapsed_ms = ec_p_now_ms() - t0;
  sam3_pyr_free(&pyr);
  return 0;
}

// ---------------------------------------------------------------------------
// 3B. ByteTrack + SAM 3 Hybrid Multi-Object Tracker (120+ FPS 2-Stage Kalman + Mask Re-ID)
// ---------------------------------------------------------------------------

static void bt_box_to_xyah(const ec_p_det_t *d, float out[4]) {
  float w = d->x2 - d->x1;
  float h = d->y2 - d->y1;
  if (w < 1.0f) w = 1.0f;
  if (h < 1.0f) h = 1.0f;
  out[0] = d->x1 + 0.5f * w;
  out[1] = d->y1 + 0.5f * h;
  out[2] = w / h;
  out[3] = h;
}

static void bt_xyah_to_box(const float x[8], float out_box[4]) {
  float h = (x[3] > 1.0f) ? x[3] : 1.0f;
  float a = (x[2] > 0.05f) ? x[2] : 0.05f;
  float w = a * h;
  out_box[0] = x[0] - 0.5f * w;
  out_box[1] = x[1] - 0.5f * h;
  out_box[2] = x[0] + 0.5f * w;
  out_box[3] = x[1] + 0.5f * h;
}

static void bt_kalman_init(ec_bytetrack_track_t *tr, const ec_p_det_t *d) {
  float m[4];
  bt_box_to_xyah(d, m);
  for (int i = 0; i < 4; i++) { tr->x[i] = m[i]; tr->x[4 + i] = 0.0f; }
  float h = m[3];
  float sp = 0.05f * h, sv = 0.01f * h;
  tr->P[0] = sp * sp; tr->P[1] = sp * sp; tr->P[2] = 0.01f; tr->P[3] = sp * sp;
  tr->P[4] = sv * sv; tr->P[5] = sv * sv; tr->P[6] = 1e-4f; tr->P[7] = sv * sv;
  bt_xyah_to_box(tr->x, tr->last_box);
}

static void bt_kalman_predict(ec_bytetrack_track_t *tr) {
  for (int i = 0; i < 4; i++) {
    tr->x[i] += tr->x[4 + i];
    tr->P[i] += tr->P[4 + i];
  }
  if (tr->x[3] < 1.0f) tr->x[3] = 1.0f;
  if (tr->x[2] < 0.05f) tr->x[2] = 0.05f;
  float h = tr->x[3];
  float qp = (0.05f * h) * (0.05f * h);
  float qv = (0.00625f * h) * (0.00625f * h);
  tr->P[0] += qp; tr->P[1] += qp; tr->P[2] += 1e-4f; tr->P[3] += qp;
  tr->P[4] += qv; tr->P[5] += qv; tr->P[6] += 1e-6f; tr->P[7] += qv;
  bt_xyah_to_box(tr->x, tr->last_box);
}

static void bt_kalman_update(ec_bytetrack_track_t *tr, const ec_p_det_t *d) {
  float z[4];
  bt_box_to_xyah(d, z);
  float h = tr->x[3];
  float rp = (0.05f * h) * (0.05f * h);
  float R[4] = { rp, rp, 1e-2f, rp };
  for (int i = 0; i < 4; i++) {
    float innov = z[i] - tr->x[i];
    float S = tr->P[i] + R[i];
    float K = (S > 1e-9f) ? (tr->P[i] / S) : 0.5f;
    tr->x[i]     += K * innov;
    tr->x[4 + i]  = 0.7f * tr->x[4 + i] + 0.3f * innov;
    tr->P[i]     *= (1.0f - K);
  }
  if (tr->x[3] < 1.0f) tr->x[3] = 1.0f;
  if (tr->x[2] < 0.05f) tr->x[2] = 0.05f;
  bt_xyah_to_box(tr->x, tr->last_box);
}

static void bt_compute_mask_sig(const float *logits, int H, int W, float out_sig[16]) {
  memset(out_sig, 0, 16u * sizeof(float));
  if (!logits || H <= 0 || W <= 0) return;
  int cnt[16];
  memset(cnt, 0, sizeof cnt);
  for (int y = 0; y < H; y++) {
    int gy = (y * 4) / H;
    if (gy > 3) gy = 3;
    for (int x = 0; x < W; x++) {
      int gx = (x * 4) / W;
      if (gx > 3) gx = 3;
      int b = gy * 4 + gx;
      out_sig[b] += ec_p_sigmoidf(logits[(size_t)y * (size_t)W + (size_t)x]);
      cnt[b]++;
    }
  }
  float norm = 0.0f;
  for (int i = 0; i < 16; i++) {
    if (cnt[i] > 0) out_sig[i] /= (float)cnt[i];
    norm += out_sig[i] * out_sig[i];
  }
  if (norm > 1e-12f) {
    float inv = 1.0f / sqrtf(norm);
    for (int i = 0; i < 16; i++) out_sig[i] *= inv;
  }
}

int ec_bytetrack_init(
    ec_bytetrack_t *bt, float high_thresh, float low_thresh,
    float match_iou_thresh, int max_time_lost) {
  if (!bt) return -1;
  memset(bt, 0, sizeof *bt);
  bt->next_track_id    = 1;
  bt->high_thresh      = (high_thresh > 0.0f) ? high_thresh : 0.45f;
  bt->low_thresh       = (low_thresh  > 0.0f) ? low_thresh  : 0.10f;
  bt->match_iou_thresh = (match_iou_thresh > 0.0f) ? match_iou_thresh : 0.20f;
  bt->low_iou_thresh   = 0.15f;
  bt->max_time_lost    = (max_time_lost > 0) ? max_time_lost : 30;
  return 0;
}

void ec_bytetrack_free(ec_bytetrack_t *bt) {
  if (bt) memset(bt, 0, sizeof *bt);
}

static void bt_match_stage(
    ec_bytetrack_t *bt,
    const ec_p_det_t *dets, const int *det_idx, int n_cand,
    int allow_lost, float iou_gate,
    uint8_t *tr_matched, uint8_t *det_matched) {
  for (;;) {
    int best_t = -1, best_di = -1;
    float best_iou = iou_gate;
    for (int t = 0; t < EC_BYTETRACK_MAX_TRACKS; t++) {
      ec_bytetrack_track_t *tr = &bt->tracks[t];
      if (tr->track_id <= 0 || tr->state == EC_BT_REMOVED || tr_matched[t]) continue;
      if (!allow_lost && tr->state != EC_BT_TRACKED) continue;
      for (int ci = 0; ci < n_cand; ci++) {
        if (det_matched[ci]) continue;
        const ec_p_det_t *d = &dets[det_idx[ci]];
        float db[4] = { d->x1, d->y1, d->x2, d->y2 };
        float iou = ec_p_box_iou(tr->last_box, db);
        if (d->class_id == tr->class_id) iou += 0.02f;
        if (iou >= best_iou) { best_iou = iou; best_t = t; best_di = ci; }
      }
    }
    if (best_t < 0) break;
    tr_matched[best_t] = 1;
    det_matched[best_di] = 1;
    ec_bytetrack_track_t *tr = &bt->tracks[best_t];
    const ec_p_det_t *d = &dets[det_idx[best_di]];
    bt_kalman_update(tr, d);
    tr->state = EC_BT_TRACKED;
    tr->score = d->score;
    tr->class_id = d->class_id;
    tr->hits++;
    tr->time_since_update = 0;
  }
}

int ec_bytetrack_step(
    ec_bytetrack_t *bt,
    const ec_p_det_t *dets, int n_dets,
    ec_p_det_t *out_tracks, int max_out) {
  if (!bt) return -1;
  bt->frame_id++;

  for (int t = 0; t < EC_BYTETRACK_MAX_TRACKS; t++) {
    ec_bytetrack_track_t *tr = &bt->tracks[t];
    if (tr->track_id > 0 && tr->state != EC_BT_REMOVED) {
      bt_kalman_predict(tr);
      tr->age++;
    }
  }

  int high_idx[256] = {0}, low_idx[256] = {0};
  int n_high = 0, n_low = 0;
  for (int i = 0; i < n_dets && dets; i++) {
    if (dets[i].score >= bt->high_thresh) {
      if (n_high < 256) high_idx[n_high++] = i;
    } else if (dets[i].score >= bt->low_thresh) {
      if (n_low < 256) low_idx[n_low++] = i;
    }
  }

  uint8_t tr_matched[EC_BYTETRACK_MAX_TRACKS];
  uint8_t high_matched[256], low_matched[256];
  memset(tr_matched, 0, sizeof tr_matched);
  memset(high_matched, 0, sizeof high_matched);
  memset(low_matched, 0, sizeof low_matched);

  // Stage 1: High-score dets -> TRACKED + LOST tracks
  if (n_high > 0)
    bt_match_stage(bt, dets, high_idx, n_high, 1, bt->match_iou_thresh, tr_matched, high_matched);
  // Stage 2: Low-score rescue dets -> remaining TRACKED tracks
  if (n_low > 0)
    bt_match_stage(bt, dets, low_idx, n_low, 0, bt->low_iou_thresh, tr_matched, low_matched);

  for (int t = 0; t < EC_BYTETRACK_MAX_TRACKS; t++) {
    ec_bytetrack_track_t *tr = &bt->tracks[t];
    if (tr->track_id <= 0 || tr->state == EC_BT_REMOVED || tr_matched[t]) continue;
    tr->state = EC_BT_LOST;
    tr->time_since_update++;
    if (tr->time_since_update > bt->max_time_lost) {
      memset(tr, 0, sizeof *tr);
      tr->state = EC_BT_REMOVED;
    }
  }

  for (int ci = 0; ci < n_high; ci++) {
    if (high_matched[ci]) continue;
    int slot = -1;
    for (int t = 0; t < EC_BYTETRACK_MAX_TRACKS; t++) {
      if (bt->tracks[t].track_id <= 0 || bt->tracks[t].state == EC_BT_REMOVED) { slot = t; break; }
    }
    if (slot < 0) break;
    ec_bytetrack_track_t *tr = &bt->tracks[slot];
    const ec_p_det_t *d = &dets[high_idx[ci]];
    memset(tr, 0, sizeof *tr);
    tr->track_id = bt->next_track_id++;
    tr->class_id = d->class_id;
    tr->state    = EC_BT_TRACKED;
    tr->hits     = 1;
    tr->age      = 1;
    tr->score    = d->score;
    bt_kalman_init(tr, d);
  }

  int n_out = 0;
  for (int t = 0; t < EC_BYTETRACK_MAX_TRACKS; t++) {
    const ec_bytetrack_track_t *tr = &bt->tracks[t];
    if (tr->track_id <= 0 || tr->state != EC_BT_TRACKED) continue;
    if (out_tracks && n_out < max_out) {
      memset(&out_tracks[n_out], 0, sizeof out_tracks[n_out]);
      out_tracks[n_out].x1       = tr->last_box[0];
      out_tracks[n_out].y1       = tr->last_box[1];
      out_tracks[n_out].x2       = tr->last_box[2];
      out_tracks[n_out].y2       = tr->last_box[3];
      out_tracks[n_out].score    = tr->score;
      out_tracks[n_out].class_id = tr->class_id;
      out_tracks[n_out].track_id = tr->track_id;
    }
    n_out++;
  }
  return (out_tracks && n_out > max_out) ? max_out : n_out;
}

int ec_bytetrack_sam3_step(
    ec_bytetrack_t *bt,
    ec_sam3_model_t *sam3,
    const float *frame_chw, int img_H, int img_W,
    const ec_p_det_t *dets, int n_dets,
    int refine_interval,
    ec_sam3_result_t *out_res) {
  if (out_res) memset(out_res, 0, sizeof *out_res);
  if (!bt || !out_res || img_H <= 0 || img_W <= 0) return -1;
  double t0 = ec_p_now_ms();
  if (refine_interval <= 0) refine_interval = 1;

  int prev_next_id = bt->next_track_id;
  ec_p_det_t tracked[EC_BYTETRACK_MAX_TRACKS];
  int n_tr = ec_bytetrack_step(bt, dets, n_dets, tracked, EC_BYTETRACK_MAX_TRACKS);
  if (n_tr < 0) return -1;

  int spawned_new = (bt->next_track_id > prev_next_id);
  int do_sam3 = (sam3 && frame_chw && n_tr > 0 &&
                 (bt->frame_id == 1 || spawned_new || ((bt->frame_id % refine_interval) == 0)));

  out_res->out_H = img_H;
  out_res->out_W = img_W;
  out_res->presence_logit = 4.0f;
  out_res->presence_prob  = 0.98f;
  if (n_tr == 0) {
    out_res->elapsed_ms = ec_p_now_ms() - t0;
    return 0;
  }

  out_res->dets        = (ec_p_det_t *)calloc((size_t)n_tr, sizeof(ec_p_det_t));
  out_res->masks       = (uint8_t **)calloc((size_t)n_tr, sizeof(uint8_t *));
  out_res->mask_logits = (float **)calloc((size_t)n_tr, sizeof(float *));
  if (!out_res->dets || !out_res->masks || !out_res->mask_logits) {
    ec_sam3_result_free(out_res);
    return -1;
  }
  out_res->n_dets = n_tr;
  for (int i = 0; i < n_tr; i++) out_res->dets[i] = tracked[i];

  if (do_sam3) {
    ec_sam3_prompt_t pr;
    memset(&pr, 0, sizeof pr);
    pr.score_thresh = 0.05f;
    pr.presence_thresh = 0.05f;
    int nb = (n_tr < EC_SAM3_MAX_BOXES) ? n_tr : EC_SAM3_MAX_BOXES;
    for (int i = 0; i < nb; i++) {
      pr.boxes[i].x1 = tracked[i].x1 / (float)img_W;
      pr.boxes[i].y1 = tracked[i].y1 / (float)img_H;
      pr.boxes[i].x2 = tracked[i].x2 / (float)img_W;
      pr.boxes[i].y2 = tracked[i].y2 / (float)img_H;
      if (pr.boxes[i].x1 < 0.0f) pr.boxes[i].x1 = 0.0f;
      if (pr.boxes[i].y1 < 0.0f) pr.boxes[i].y1 = 0.0f;
      if (pr.boxes[i].x2 > 1.0f) pr.boxes[i].x2 = 1.0f;
      if (pr.boxes[i].y2 > 1.0f) pr.boxes[i].y2 = 1.0f;
      pr.boxes[i].is_exemplar = 1;
    }
    pr.n_boxes = nb;

    ec_sam3_result_t sres = {0};
    if (ec_sam3_segment_image(sam3, frame_chw, img_H, img_W, &pr, &sres) == 0 && sres.n_dets > 0) {
      out_res->mask_H         = sres.mask_H;
      out_res->mask_W         = sres.mask_W;
      out_res->presence_logit = sres.presence_logit;
      out_res->presence_prob  = sres.presence_prob;
      size_t mbytes = (size_t)img_H * (size_t)img_W;
      size_t lcnt   = (size_t)sres.mask_H * (size_t)sres.mask_W;
      for (int i = 0; i < n_tr; i++) {
        float tb[4] = { tracked[i].x1, tracked[i].y1, tracked[i].x2, tracked[i].y2 };
        int best_m = 0;
        float best_a = -1.0f;
        for (int j = 0; j < sres.n_dets; j++) {
          float sb[4] = { sres.dets[j].x1, sres.dets[j].y1, sres.dets[j].x2, sres.dets[j].y2 };
          float iou = ec_p_box_iou(tb, sb);
          float a = iou + 0.1f * sres.dets[j].score;
          if (a > best_a) { best_a = a; best_m = j; }
        }
        out_res->dets[i].pred_iou  = sres.dets[best_m].pred_iou;
        out_res->dets[i].stability = sres.dets[best_m].stability;
        if (sres.masks[best_m]) {
          out_res->masks[i] = (uint8_t *)malloc(mbytes);
          if (out_res->masks[i]) memcpy(out_res->masks[i], sres.masks[best_m], mbytes);
        }
        if (sres.mask_logits[best_m] && lcnt > 0) {
          out_res->mask_logits[i] = (float *)malloc(lcnt * sizeof(float));
          if (out_res->mask_logits[i]) {
            memcpy(out_res->mask_logits[i], sres.mask_logits[best_m], lcnt * sizeof(float));
            for (int t = 0; t < EC_BYTETRACK_MAX_TRACKS; t++) {
              if (bt->tracks[t].track_id == tracked[i].track_id) {
                bt_compute_mask_sig(out_res->mask_logits[i], sres.mask_H, sres.mask_W, bt->tracks[t].mask_sig);
                bt->tracks[t].has_mask_sig = 1;
                break;
              }
            }
          }
        }
      }
    }
    ec_sam3_result_free(&sres);
  }

  out_res->elapsed_ms = ec_p_now_ms() - t0;
  return 0;
}

// ---------------------------------------------------------------------------
// 4. Schema-Accurate Miniature .safetensors Fixture Generator (All Dtypes!)
// ---------------------------------------------------------------------------

int ec_sam3_write_fixture(const char *path, ec_p_arch_t arch, ec_dtype_t weight_dtype) {
  if (!path) return -1;
  ec_p_stb_t b = {0};

  // Compact schema-accurate miniature SAM 3 / SAM 2.1 architecture:
  // img=64x64, patch=8 -> 8x8 grid, E=32, D=32, mlp=64, 2 ViT blocks (win=4 + global),
  // 2 DETR decoder layers (3-level multi-scale deformable + text cross-attn), 4 queries, mask_dim=16, mem_dim=16.
  const int P = 8, G = 8, E = 32, D = 32, MLP = 64, NQ = 4, MD = 16, MEM = 16, V = 256, TMAX = 16;
  const int nH = 2, nL = 3, nP = 2; // deformable heads/levels/pts
  const int is_sam3 = (arch == EC_P_ARCH_SAM3);
  const char *vb = is_sam3 ? "detector.backbone.vision_backbone." : "image_encoder.trunk.";
  const char *fp = is_sam3 ? "detector.backbone.vision_backbone.fpn." : "image_encoder.neck.";
  const char *dp = is_sam3 ? "detector.transformer.decoder." : "sam_mask_decoder.";
  const char *md = is_sam3 ? "detector.mask_decoder." : "sam_mask_decoder.";
  const char *gp = is_sam3 ? "detector.geometry_encoder." : "sam_prompt_encoder.";
  const char *me = is_sam3 ? "tracker.memory_encoder." : "memory_encoder.";
  const char *ma = is_sam3 ? "tracker.memory_attention." : "memory_attention.";

  char k[160];
  int rc = 0;
  uint32_t sd = 1001u;

  {
    float *pw = (float *)calloc((size_t)(E * 3 * P * P), sizeof(float));
    if (!pw) { ec_p_stb_free(&b); return -1; }
    ec_p_stb_fill_rand(pw, (size_t)(E * 3 * P * P), sd++, 0.04f);
    for (int oc = 0; oc < 4; oc++) {
      for (int ky = 0; ky < P; ky++) {
        for (int kx = 0; kx < P; kx++) {
          pw[((oc * 3 + 0) * P + ky) * P + kx] =  0.15f / (float)(P * P) * 16.0f;
          pw[((oc * 3 + 1) * P + ky) * P + kx] = -0.05f / (float)(P * P) * 16.0f;
          pw[((oc * 3 + 2) * P + ky) * P + kx] = -0.05f / (float)(P * P) * 16.0f;
        }
      }
    }
    snprintf(k, sizeof k, "%spatch_embed.weight", vb);
    rc |= ec_p_stb_add_tensor(&b, k, weight_dtype, 4, E, 3, P, P, pw);
    free(pw);
    snprintf(k, sizeof k, "%spatch_embed.bias", vb);
    rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, E, 0, 0, 0, 0.0f);
    snprintf(k, sizeof k, "%spos_embed", vb);
    rc |= ec_p_stb_add_rand(&b, k, EC_DTYPE_F32, 2, G * G, E, 0, 0, sd++, 0.02f);
  }

  for (int i = 0; i < 2; i++) {
    snprintf(k, sizeof k, "%sblocks.%d.ln1.weight",  vb, i); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, E, 0, 0, 0, 1.0f);
    snprintf(k, sizeof k, "%sblocks.%d.ln1.bias",    vb, i); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, E, 0, 0, 0, 0.0f);
    snprintf(k, sizeof k, "%sblocks.%d.qkv.weight",  vb, i); rc |= ec_p_stb_add_rand(&b, k, weight_dtype, 2, 3 * E, E, 0, 0, sd++, 0.08f);
    snprintf(k, sizeof k, "%sblocks.%d.qkv.bias",    vb, i); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, 3 * E, 0, 0, 0, 0.0f);
    snprintf(k, sizeof k, "%sblocks.%d.proj.weight", vb, i); rc |= ec_p_stb_add_rand(&b, k, weight_dtype, 2, E, E, 0, 0, sd++, 0.08f);
    snprintf(k, sizeof k, "%sblocks.%d.proj.bias",   vb, i); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, E, 0, 0, 0, 0.0f);
    snprintf(k, sizeof k, "%sblocks.%d.ln2.weight",  vb, i); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, E, 0, 0, 0, 1.0f);
    snprintf(k, sizeof k, "%sblocks.%d.ln2.bias",    vb, i); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, E, 0, 0, 0, 0.0f);
    snprintf(k, sizeof k, "%sblocks.%d.fc1.weight",  vb, i); rc |= ec_p_stb_add_rand(&b, k, weight_dtype, 2, MLP, E, 0, 0, sd++, 0.08f);
    snprintf(k, sizeof k, "%sblocks.%d.fc1.bias",    vb, i); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, MLP, 0, 0, 0, 0.0f);
    snprintf(k, sizeof k, "%sblocks.%d.fc2.weight",  vb, i); rc |= ec_p_stb_add_rand(&b, k, weight_dtype, 2, E, MLP, 0, 0, sd++, 0.08f);
    snprintf(k, sizeof k, "%sblocks.%d.fc2.bias",    vb, i); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, E, 0, 0, 0, 0.0f);
  }

  snprintf(k, sizeof k, "%sup.weight",     fp); rc |= ec_p_stb_add_rand(&b, k, weight_dtype, 4, E, D, 2, 2, sd++, 0.10f);
  snprintf(k, sizeof k, "%sup.bias",       fp); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
  snprintf(k, sizeof k, "%sup_gn.weight",  fp); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 1.0f);
  snprintf(k, sizeof k, "%sup_gn.bias",    fp); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
  {
    float *mw = (float *)calloc((size_t)(D * E), sizeof(float));
    if (!mw) { ec_p_stb_free(&b); return -1; }
    for (int i = 0; i < D && i < E; i++) mw[i * E + i] = 1.0f;
    snprintf(k, sizeof k, "%smid.weight", fp);
    rc |= ec_p_stb_add_tensor(&b, k, weight_dtype, 4, D, E, 1, 1, mw);
    free(mw);
  }
  snprintf(k, sizeof k, "%smid.bias",      fp); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
  snprintf(k, sizeof k, "%smid_gn.weight", fp); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 1.0f);
  snprintf(k, sizeof k, "%smid_gn.bias",   fp); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
  snprintf(k, sizeof k, "%sdn.weight",     fp); rc |= ec_p_stb_add_rand(&b, k, weight_dtype, 4, D, E, 3, 3, sd++, 0.08f);
  snprintf(k, sizeof k, "%sdn.bias",       fp); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
  snprintf(k, sizeof k, "%sdn_gn.weight",  fp); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 1.0f);
  snprintf(k, sizeof k, "%sdn_gn.bias",    fp); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);

  if (is_sam3) {
    const char *lb = "detector.backbone.language_backbone.";
    float *te = (float *)calloc((size_t)(V * D), sizeof(float));
    if (!te) { ec_p_stb_free(&b); return -1; }
    ec_p_stb_fill_rand(te, (size_t)(V * D), sd++, 0.05f);
    const char *pos_words[4] = { "red", "ball", "red_ball", "circle" };
    const char *neg_words[4] = { "unicorn", "absent", "ghost", "dragon" };
    int32_t ids[8];
    for (int w = 0; w < 4; w++) {
      if (ec_sam3_tokenize_text(pos_words[w], V, ids, 8) >= 3) {
        for (int c = 0; c < 4; c++) te[(size_t)ids[1] * (size_t)D + (size_t)c] = 2.5f;
      }
      if (ec_sam3_tokenize_text(neg_words[w], V, ids, 8) >= 3) {
        for (int c = 0; c < 4; c++) te[(size_t)ids[1] * (size_t)D + (size_t)c] = -2.5f;
      }
    }
    snprintf(k, sizeof k, "%stok_emb.weight", lb); rc |= ec_p_stb_add_tensor(&b, k, EC_DTYPE_F32, 2, V, D, 0, 0, te);
    free(te);
    snprintf(k, sizeof k, "%spos_emb", lb);        rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 2, TMAX, D, 0, 0, 0.0f);
    snprintf(k, sizeof k, "%sq.weight", lb);       rc |= ec_p_stb_add_rand(&b, k, weight_dtype, 2, D, D, 0, 0, sd++, 0.04f);
    snprintf(k, sizeof k, "%sq.bias", lb);         rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    snprintf(k, sizeof k, "%sk.weight", lb);       rc |= ec_p_stb_add_rand(&b, k, weight_dtype, 2, D, D, 0, 0, sd++, 0.04f);
    snprintf(k, sizeof k, "%sk.bias", lb);         rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    snprintf(k, sizeof k, "%sv.weight", lb);       rc |= ec_p_stb_add_rand(&b, k, weight_dtype, 2, D, D, 0, 0, sd++, 0.04f);
    snprintf(k, sizeof k, "%sv.bias", lb);         rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    snprintf(k, sizeof k, "%so.weight", lb);       rc |= ec_p_stb_add_rand(&b, k, weight_dtype, 2, D, D, 0, 0, sd++, 0.04f);
    snprintf(k, sizeof k, "%so.bias", lb);         rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    snprintf(k, sizeof k, "%sln.weight", lb);      rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 1.0f);
    snprintf(k, sizeof k, "%sln.bias", lb);        rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    float *id = (float *)calloc((size_t)(D * D), sizeof(float));
    if (!id) { ec_p_stb_free(&b); return -1; }
    for (int i = 0; i < D; i++) id[i * D + i] = 1.0f;
    snprintf(k, sizeof k, "%sproj.weight", lb);    rc |= ec_p_stb_add_tensor(&b, k, weight_dtype, 2, D, D, 0, 0, id);
    free(id);
    snprintf(k, sizeof k, "%sproj.bias", lb);      rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
  }

  snprintf(k, sizeof k, "%sproj.weight", gp);      rc |= ec_p_stb_add_rand(&b, k, weight_dtype, 2, D, 16, 0, 0, sd++, 0.10f);
  snprintf(k, sizeof k, "%sproj.bias", gp);        rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
  snprintf(k, sizeof k, "%sexemplar.weight", gp);  rc |= ec_p_stb_add_rand(&b, k, weight_dtype, 2, D, D, 0, 0, sd++, 0.10f);
  snprintf(k, sizeof k, "%sexemplar.bias", gp);    rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
  snprintf(k, sizeof k, "%smask_conv.weight", gp); rc |= ec_p_stb_add_rand(&b, k, weight_dtype, 4, D, 1, 3, 3, sd++, 0.08f);
  snprintf(k, sizeof k, "%smask_conv.bias", gp);   rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);

  const char *fe = is_sam3 ? "detector.transformer.encoder." : "sam_mask_decoder.fus_";
  snprintf(k, sizeof k, "%sq.weight", fe);  rc |= ec_p_stb_add_rand(&b, k, weight_dtype, 2, D, D, 0, 0, sd++, 0.06f);
  snprintf(k, sizeof k, "%sq.bias", fe);    rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
  snprintf(k, sizeof k, "%sk.weight", fe);  rc |= ec_p_stb_add_rand(&b, k, weight_dtype, 2, D, D, 0, 0, sd++, 0.06f);
  snprintf(k, sizeof k, "%sk.bias", fe);    rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
  snprintf(k, sizeof k, "%sv.weight", fe);  rc |= ec_p_stb_add_rand(&b, k, weight_dtype, 2, D, D, 0, 0, sd++, 0.06f);
  snprintf(k, sizeof k, "%sv.bias", fe);    rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
  snprintf(k, sizeof k, "%so.weight", fe);  rc |= ec_p_stb_add_rand(&b, k, weight_dtype, 2, D, D, 0, 0, sd++, 0.06f);
  snprintf(k, sizeof k, "%so.bias", fe);    rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
  snprintf(k, sizeof k, "%sln.weight", fe); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 1.0f);
  snprintf(k, sizeof k, "%sln.bias", fe);   rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);

  snprintf(k, sizeof k, "%squery_embed", dp);    rc |= ec_p_stb_add_rand(&b, k, EC_DTYPE_F32, 2, NQ, D, 0, 0, sd++, 0.15f);
  if (is_sam3) {
    snprintf(k, sizeof k, "%spresence_token", dp); rc |= ec_p_stb_add_rand(&b, k, EC_DTYPE_F32, 2, 1, D, 0, 0, sd++, 0.10f);
  }
  snprintf(k, sizeof k, "%sref_pt.weight", dp);  rc |= ec_p_stb_add_rand(&b, k, weight_dtype, 2, 2,  D, 0, 0, sd++, 0.10f);
  snprintf(k, sizeof k, "%sref_pt.bias", dp);    rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, 2, 0, 0, 0, 0.0f);

  for (int l = 0; l < 2; l++) {
    snprintf(k, sizeof k, "%slayers.%d.sa_q.weight", dp, l); rc |= ec_p_stb_add_rand(&b, k, weight_dtype, 2, D, D, 0, 0, sd++, 0.08f);
    snprintf(k, sizeof k, "%slayers.%d.sa_q.bias",   dp, l); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    snprintf(k, sizeof k, "%slayers.%d.sa_k.weight", dp, l); rc |= ec_p_stb_add_rand(&b, k, weight_dtype, 2, D, D, 0, 0, sd++, 0.08f);
    snprintf(k, sizeof k, "%slayers.%d.sa_k.bias",   dp, l); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    snprintf(k, sizeof k, "%slayers.%d.sa_v.weight", dp, l); rc |= ec_p_stb_add_rand(&b, k, weight_dtype, 2, D, D, 0, 0, sd++, 0.08f);
    snprintf(k, sizeof k, "%slayers.%d.sa_v.bias",   dp, l); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    snprintf(k, sizeof k, "%slayers.%d.sa_o.weight", dp, l); rc |= ec_p_stb_add_rand(&b, k, weight_dtype, 2, D, D, 0, 0, sd++, 0.08f);
    snprintf(k, sizeof k, "%slayers.%d.sa_o.bias",   dp, l); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    snprintf(k, sizeof k, "%slayers.%d.ln1.weight",  dp, l); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 1.0f);
    snprintf(k, sizeof k, "%slayers.%d.ln1.bias",    dp, l); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);

    if (is_sam3) {
      snprintf(k, sizeof k, "%slayers.%d.tx_q.weight", dp, l); rc |= ec_p_stb_add_rand(&b, k, weight_dtype, 2, D, D, 0, 0, sd++, 0.08f);
      snprintf(k, sizeof k, "%slayers.%d.tx_q.bias",   dp, l); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
      snprintf(k, sizeof k, "%slayers.%d.tx_k.weight", dp, l); rc |= ec_p_stb_add_rand(&b, k, weight_dtype, 2, D, D, 0, 0, sd++, 0.08f);
      snprintf(k, sizeof k, "%slayers.%d.tx_k.bias",   dp, l); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
      snprintf(k, sizeof k, "%slayers.%d.tx_v.weight", dp, l); rc |= ec_p_stb_add_rand(&b, k, weight_dtype, 2, D, D, 0, 0, sd++, 0.08f);
      snprintf(k, sizeof k, "%slayers.%d.tx_v.bias",   dp, l); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
      snprintf(k, sizeof k, "%slayers.%d.tx_o.weight", dp, l); rc |= ec_p_stb_add_rand(&b, k, weight_dtype, 2, D, D, 0, 0, sd++, 0.08f);
      snprintf(k, sizeof k, "%slayers.%d.tx_o.bias",   dp, l); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
      snprintf(k, sizeof k, "%slayers.%d.ln_tx.weight",dp, l); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 1.0f);
      snprintf(k, sizeof k, "%slayers.%d.ln_tx.bias",  dp, l); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    }

    snprintf(k, sizeof k, "%slayers.%d.deform.offset.weight", dp, l); rc |= ec_p_stb_add_rand(&b, k, weight_dtype, 2, nH * nL * nP * 2, D, 0, 0, sd++, 0.08f);
    snprintf(k, sizeof k, "%slayers.%d.deform.offset.bias",   dp, l); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, nH * nL * nP * 2, 0, 0, 0, 0.0f);
    snprintf(k, sizeof k, "%slayers.%d.deform.attn.weight",   dp, l); rc |= ec_p_stb_add_rand(&b, k, weight_dtype, 2, nH * nL * nP, D, 0, 0, sd++, 0.08f);
    snprintf(k, sizeof k, "%slayers.%d.deform.attn.bias",     dp, l); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, nH * nL * nP, 0, 0, 0, 0.0f);
    snprintf(k, sizeof k, "%slayers.%d.deform.val.weight",    dp, l); rc |= ec_p_stb_add_rand(&b, k, weight_dtype, 2, D, D, 0, 0, sd++, 0.08f);
    snprintf(k, sizeof k, "%slayers.%d.deform.val.bias",      dp, l); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    snprintf(k, sizeof k, "%slayers.%d.deform.out.weight",    dp, l); rc |= ec_p_stb_add_rand(&b, k, weight_dtype, 2, D, D, 0, 0, sd++, 0.08f);
    snprintf(k, sizeof k, "%slayers.%d.deform.out.bias",      dp, l); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    snprintf(k, sizeof k, "%slayers.%d.ln2.weight", dp, l); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 1.0f);
    snprintf(k, sizeof k, "%slayers.%d.ln2.bias",   dp, l); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    snprintf(k, sizeof k, "%slayers.%d.fc1.weight", dp, l); rc |= ec_p_stb_add_rand(&b, k, weight_dtype, 2, MLP, D, 0, 0, sd++, 0.08f);
    snprintf(k, sizeof k, "%slayers.%d.fc1.bias",   dp, l); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, MLP, 0, 0, 0, 0.0f);
    snprintf(k, sizeof k, "%slayers.%d.fc2.weight", dp, l); rc |= ec_p_stb_add_rand(&b, k, weight_dtype, 2, D, MLP, 0, 0, sd++, 0.08f);
    snprintf(k, sizeof k, "%slayers.%d.fc2.bias",   dp, l); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    snprintf(k, sizeof k, "%slayers.%d.ln3.weight", dp, l); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 1.0f);
    snprintf(k, sizeof k, "%slayers.%d.ln3.bias",   dp, l); rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
  }

  if (is_sam3) {
    rc |= ec_p_stb_add_rand(&b,  "detector.presence_head.fc1.weight", weight_dtype, 2, D, D, 0, 0, sd++, 0.05f);
    rc |= ec_p_stb_add_const(&b, "detector.presence_head.fc1.bias",   EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
    rc |= ec_p_stb_add_rand(&b,  "detector.presence_head.fc2.weight", weight_dtype, 2, 1, D, 0, 0, sd++, 0.05f);
    rc |= ec_p_stb_add_const(&b, "detector.presence_head.fc2.bias",   EC_DTYPE_F32, 1, 1, 0, 0, 0, 0.25f);
    float *aw = (float *)calloc((size_t)(D * D), sizeof(float));
    if (!aw) { ec_p_stb_free(&b); return -1; }
    for (int i = 0; i < 4; i++) aw[i * D + i] = 1.6f;
    rc |= ec_p_stb_add_tensor(&b, "detector.presence_head.align.weight", weight_dtype, 2, D, D, 0, 0, aw);
    free(aw);
    rc |= ec_p_stb_add_const(&b, "detector.presence_head.align.bias", EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
  }

  const char *cp = is_sam3 ? "detector.dot_prod_scoring." : "sam_mask_decoder.cls_";
  snprintf(k, sizeof k, "%sproj.weight", cp); rc |= ec_p_stb_add_rand(&b, k, weight_dtype, 2, D, D, 0, 0, sd++, 0.12f);
  snprintf(k, sizeof k, "%sproj.bias", cp);   rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
  snprintf(k, sizeof k, "%shead.weight", cp); rc |= ec_p_stb_add_rand(&b, k, weight_dtype, 2, 1, D, 0, 0, sd++, 0.10f);
  snprintf(k, sizeof k, "%shead.bias", cp);   rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, 1, 0, 0, 0, 1.4f);

  const char *bh = is_sam3 ? "detector.box_head." : "sam_mask_decoder.box_";
  snprintf(k, sizeof k, "%sfc1.weight", bh); rc |= ec_p_stb_add_rand(&b, k, weight_dtype, 2, D, D, 0, 0, sd++, 0.10f);
  snprintf(k, sizeof k, "%sfc1.bias", bh);   rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
  snprintf(k, sizeof k, "%sfc2.weight", bh); rc |= ec_p_stb_add_rand(&b, k, weight_dtype, 2, 4, D, 0, 0, sd++, 0.10f);
  {
    float bb[4] = { 0.0f, 0.0f, -0.6f, -0.6f };
    snprintf(k, sizeof k, "%sfc2.bias", bh); rc |= ec_p_stb_add_tensor(&b, k, EC_DTYPE_F32, 1, 4, 0, 0, 0, bb);
  }
  snprintf(k, sizeof k, "%siou_head.weight", is_sam3 ? "detector." : "sam_mask_decoder.");
  rc |= ec_p_stb_add_rand(&b, k, weight_dtype, 2, 1, D, 0, 0, sd++, 0.10f);
  snprintf(k, sizeof k, "%siou_head.bias", is_sam3 ? "detector." : "sam_mask_decoder.");
  rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, 1, 0, 0, 0, 1.2f);

  snprintf(k, sizeof k, "%spix_conv.weight", md); rc |= ec_p_stb_add_rand(&b, k, weight_dtype, 4, MD, D, 1, 1, sd++, 0.15f);
  snprintf(k, sizeof k, "%spix_conv.bias", md);   rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, MD, 0, 0, 0, 0.0f);
  snprintf(k, sizeof k, "%spix_gn.weight", md);   rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, MD, 0, 0, 0, 1.0f);
  snprintf(k, sizeof k, "%spix_gn.bias", md);     rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, MD, 0, 0, 0, 0.0f);
  snprintf(k, sizeof k, "%smlp1.weight", md);     rc |= ec_p_stb_add_rand(&b, k, weight_dtype, 2, D, D, 0, 0, sd++, 0.12f);
  snprintf(k, sizeof k, "%smlp1.bias", md);       rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
  snprintf(k, sizeof k, "%smlp2.weight", md);     rc |= ec_p_stb_add_rand(&b, k, weight_dtype, 2, MD, D, 0, 0, sd++, 0.12f);
  snprintf(k, sizeof k, "%smlp2.bias", md);       rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, MD, 0, 0, 0, 0.25f);

  snprintf(k, sizeof k, "%smask_conv.weight", me); rc |= ec_p_stb_add_rand(&b, k, weight_dtype, 4, MEM, 1, 3, 3, sd++, 0.10f);
  snprintf(k, sizeof k, "%smask_conv.bias", me);   rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, MEM, 0, 0, 0, 0.0f);
  snprintf(k, sizeof k, "%sfeat_conv.weight", me); rc |= ec_p_stb_add_rand(&b, k, weight_dtype, 4, MEM, D, 1, 1, sd++, 0.10f);
  snprintf(k, sizeof k, "%sfeat_conv.bias", me);   rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, MEM, 0, 0, 0, 0.0f);
  snprintf(k, sizeof k, "%sgn.weight", me);        rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, MEM, 0, 0, 0, 1.0f);
  snprintf(k, sizeof k, "%sgn.bias", me);          rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, MEM, 0, 0, 0, 0.0f);

  snprintf(k, sizeof k, "%sproj.weight", ma); rc |= ec_p_stb_add_rand(&b, k, weight_dtype, 2, D, MEM, 0, 0, sd++, 0.10f);
  snprintf(k, sizeof k, "%sproj.bias", ma);   rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
  snprintf(k, sizeof k, "%sq.weight", ma);    rc |= ec_p_stb_add_rand(&b, k, weight_dtype, 2, D, D, 0, 0, sd++, 0.08f);
  snprintf(k, sizeof k, "%sq.bias", ma);      rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
  snprintf(k, sizeof k, "%sk.weight", ma);    rc |= ec_p_stb_add_rand(&b, k, weight_dtype, 2, D, D, 0, 0, sd++, 0.08f);
  snprintf(k, sizeof k, "%sk.bias", ma);      rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
  snprintf(k, sizeof k, "%sv.weight", ma);    rc |= ec_p_stb_add_rand(&b, k, weight_dtype, 2, D, D, 0, 0, sd++, 0.08f);
  snprintf(k, sizeof k, "%sv.bias", ma);      rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
  snprintf(k, sizeof k, "%so.weight", ma);    rc |= ec_p_stb_add_rand(&b, k, weight_dtype, 2, D, D, 0, 0, sd++, 0.08f);
  snprintf(k, sizeof k, "%so.bias", ma);      rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);
  snprintf(k, sizeof k, "%sln.weight", ma);   rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 1.0f);
  snprintf(k, sizeof k, "%sln.bias", ma);     rc |= ec_p_stb_add_const(&b, k, EC_DTYPE_F32, 1, D, 0, 0, 0, 0.0f);

  if (rc == 0) rc = ec_p_stb_write(&b, path);
  ec_p_stb_free(&b);
  return rc;
}
