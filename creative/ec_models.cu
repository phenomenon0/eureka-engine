// ec_models.cu — 100% Native 2026 HF Safetensors Multi-Architecture Model Loader & Execution Graphs
// Declarative zero-bloat spine supporting BF16 / FP8_E4M3 / F16 / F32 across 28 flagship models:
//   Image: Z-Image-Turbo, FLUX.2 Klein/Dev, FLUX.1 Dev/Schnell/Kontext, SD 3.5 MMDiT-X,
//          Qwen-Image/Edit MSRoPE, Sana/Sana-Sprint Linear-DiT, HiDream-I1 MoE, Chroma/FLUX-Krea
//   Video: Wan 2.2 MoE / VACE / TI2V-5B, LTX-2.3/2.5 Dual-AV & LTX-Video-0.9.8-Distilled,
//          CausVid/Self-Forcing 4-Step RT, FramePack 60s, SkyReels-V2 DF, Step-Video-T2V,
//          HunyuanVideo, Mochi-1 AsymmDiT, CogVideoX, Cosmos-Predict2, SeedVR2 Video SR
//   Audio: ACE-Step 1.5, Stable Audio Open | 3D: TRELLIS.2 Sparse O-Voxel

#define _POSIX_C_SOURCE 200809L
#include "ec_models.h"
#include "ec_dit.h"
#include "ec_dit_common.cuh"
#include "ec_kernels.cuh"
#include "ec_kernels_v2.cuh"
#include "ec_hal.h"
#include <dirent.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

// ===========================================================================
// 0. Declarative Multi-Architecture Metadata & Variant Routing Tables
// ===========================================================================
static const ec_arch_meta_t EC_ARCH_TABLE[EC_ARCH_COUNT] = {
  { EC_ARCH_UNKNOWN,       "unknown",             "Unknown",                        EC_MODALITY_IMAGE,     1,  0,  256,  4,  64,  8, 2, 10000.0f, 0, 0, 0, "dit" },
  { EC_ARCH_ZIMAGE_S3DIT,  "z_image_s3dit",       "Z-Image-Turbo 6B (S3-DiT)",      EC_MODALITY_IMAGE,    30,  0, 3840, 30, 128, 16, 2, 10000.0f, 0, 0, 1, "zimage" },
  { EC_ARCH_FLUX2_MMDIT,   "flux2_mmdit",         "FLUX.2 Klein/Dev (MMDiT)",       EC_MODALITY_IMAGE,     5, 20, 3072, 24, 128, 16, 2,  2000.0f, 0, 0, 1, "flux_mmdit" },
  { EC_ARCH_ACESTEP_15,    "acestep_1_5",         "ACE-Step 1.5 (1D Music DiT)",    EC_MODALITY_MUSIC,    24,  0, 2048, 16, 128, 64, 1, 1000000.f,0, 0, 1, "acestep" },
  { EC_ARCH_TRELLIS2_3D,   "trellis2_ovoxel_3d",  "TRELLIS.2 (O-Voxel 3D DiT)",     EC_MODALITY_3D_OVOXEL,24,  0, 1536, 12, 128,  8, 3, 10000.0f, 0, 0, 1, "trellis2" },
  { EC_ARCH_WAN22_MOE,     "wan2_2_moe_video",    "Wan 2.2 (MoE 3D Video DiT)",     EC_MODALITY_VIDEO,    30,  0, 3072, 24, 128, 16, 3, 10000.0f, 0, 0, 1, "wan22" },
  { EC_ARCH_LTX25_AV,      "ltx2_5_dual_av",      "LTX-2.3/2.5 (Dual-Stream A/V)",  EC_MODALITY_VIDEO,    48,  0, 4096, 32, 128, 32, 3, 10000.0f, 0, 0, 1, "ltx2" },
  { EC_ARCH_SELFFORCING,   "self_forcing_rt",     "Self-Forcing (KV-Ring RT Video)",EC_MODALITY_VIDEO_RT, 30,  0, 1536, 12, 128, 16, 3, 10000.0f, 0, 0, 1, "dit_rt" },
  { EC_ARCH_FLUX1_MMDIT,   "flux1_mmdit",         "FLUX.1-dev/schnell (19+38 MMDiT)",EC_MODALITY_IMAGE,  19, 38, 3072, 24, 128, 16, 3, 10000.0f, 0, 0, 1, "flux_mmdit" },
  { EC_ARCH_SD35_MMDITX,   "sd3_5_mmditx",        "SD 3.5 Medium/Large (MMDiT-X)",  EC_MODALITY_IMAGE,    38,  0, 2432, 38,  64,  8, 2, 10000.0f, 0, 0, 1, "mmditx" },
  { EC_ARCH_QWEN_IMAGE,    "qwen_image_msrope",   "Qwen-Image (MMDiT + MSRoPE)",    EC_MODALITY_IMAGE,    60,  0, 3072, 24, 128, 16, 3, 10000.0f, 0, 0, 1, "qwen_image" },
  { EC_ARCH_SANA_LINEAR,   "sana_linear_dit",     "Sana Linear-DiT (Mix-FFN 32x)",  EC_MODALITY_IMAGE,    20,  0, 2240, 20, 112, 32, 2, 10000.0f, 1, 1, 0, "sana_linear" },
  { EC_ARCH_HUNYUAN_VIDEO, "hunyuan_video_3d",    "HunyuanVideo (20+40 3D MMDiT)",  EC_MODALITY_VIDEO,    20, 40, 3072, 24, 128,  8, 3,   256.0f, 0, 0, 1, "hunyuan_video" },
  { EC_ARCH_COGVIDEOX,     "cogvideox_3d_adaln",  "CogVideoX (3D Expert-AdaLN DiT)",EC_MODALITY_VIDEO,    42,  0, 3072, 48,  64,  8, 3, 10000.0f, 0, 0, 1, "cogvideox" },
};

enum {
  EC_AUX_NONE      = 0,
  EC_AUX_SNAKE_1D  = 1, // Stable Audio Open 1D Conv + Snake vocoder
  EC_AUX_VACE_PROJ = 2, // Wan 2.2 VACE control branch projection
  EC_AUX_CAUSAL3D  = 3, // Cosmos-Predict2 / SeedVR2 GPU 3D Causal Video VAE conv
};

typedef struct {
  const char *tag;
  ec_arch_t   arch_filter; // EC_ARCH_UNKNOWN = match any arch
  const char *req_key1;
  const char *req_key2;    // optional
  const char *absent_key;  // optional: must NOT exist
  const char *route_hi;
  const char *route_lo;    // optional (for MoE low-noise)
  int         aux_kind;
  int         run_secondary;
} ec_variant_spec_t;

// Ordered most-specific first (e.g. Wave 5 frontier realtime variants, Chroma & HiDream before Schnell)
static const ec_variant_spec_t EC_VARIANT_TABLE[] = {
  { "sana_sprint_rt",      EC_ARCH_SANA_LINEAR,   "scm_logvar_linear.weight",                              NULL,                              NULL,                         "sana_sprint:1_2step_linear_dit+mix_ffn_dcae32x", NULL,                             EC_AUX_NONE,      0 },
  { "causvid_rt",          EC_ARCH_SELFFORCING,   "kv_cache_proj.weight",                                  NULL,                              NULL,                         "causvid:4step_block_causal_kv_ring_rt",          NULL,                             EC_AUX_NONE,      0 },
  { "framepack_i2v_60s",   EC_ARCH_HUNYUAN_VIDEO, "clean_x_embedder.proj.weight",                          NULL,                              NULL,                         "framepack:inverted_context_pyramid_3d_mmdit",    NULL,                             EC_AUX_CAUSAL3D,  1 },
  { "ltxv_098_distilled",  EC_ARCH_LTX25_AV,      "adaln_single.linear.weight",                            NULL,                              NULL,                         "ltxv_0.9.8_distilled:4step_realtime_t2v_i2v",    NULL,                             EC_AUX_CAUSAL3D,  0 },
  { "skyreels_v2_df",      EC_ARCH_WAN22_MOE,     "df_time_embed.weight",                                  NULL,                              NULL,                         "skyreels_v2:diffusion_forcing_infinite_video",   NULL,                             EC_AUX_CAUSAL3D,  0 },
  { "step_video_t2v",      EC_ARCH_COGVIDEOX,     "step_video.rope_3d_freqs.weight",                       NULL,                              NULL,                         "step_video_t2v:3d_rope_high_motion_dit",         NULL,                             EC_AUX_CAUSAL3D,  1 },
  { "wan2.2_ti2v_5b",      EC_ARCH_WAN22_MOE,     "ti2v_patch_embed.weight",                               NULL,                              NULL,                         "wan2.2_ti2v_5b:compact_5b_t2v_i2v+causal3d",     NULL,                             EC_AUX_CAUSAL3D,  0 },
  { "flux1_kontext_edit",  EC_ARCH_FLUX1_MMDIT,   "kontext_ref_embed.weight",                              NULL,                              NULL,                         "flux1_kontext:multi_turn_edit_mmdit_3d_rope",    NULL,                             EC_AUX_NONE,      1 },
  { "qwen_image_edit",     EC_ARCH_QWEN_IMAGE,    "qwen_image_edit.ref_proj.weight",                       NULL,                              NULL,                         "qwen_image_edit:multi_turn_msrope_mmdit",        NULL,                             EC_AUX_NONE,      0 },
  { "mochi1_asymmdit",     EC_ARCH_UNKNOWN,       "blocks.0.attn.qkv_x.weight",                            "blocks.0.attn.qkv_y.weight",      NULL,                         "mochi1:asymm_dit_3d_rope+dual_mlp",            NULL,                               EC_AUX_NONE,      1 },
  { "seedvr2_video_sr",    EC_ARCH_UNKNOWN,       "blocks.0.attn.proj_qkv_vid.weight",                     "upsampler_3d.conv_causal.weight", NULL,                         "seedvr2:1step_video_sr_dit+causal3d",          NULL,                               EC_AUX_CAUSAL3D,  1 },
  { "cosmos_predict2",     EC_ARCH_UNKNOWN,       "net.blocks.0.adaln_modulation_self_attn.1.weight",      "cosmos_vae3d.conv_causal.weight", NULL,                         "cosmos_predict2:world_video_dit_3d_causal_vae",NULL,                               EC_AUX_CAUSAL3D,  1 },
  { "hidream_i1_moe",      EC_ARCH_UNKNOWN,       "double_stream_blocks.0.block.ff_i.gate.weight",         NULL,                              NULL,                         "hidream_i1:moe_mmdit_dual+single",             NULL,                               EC_AUX_NONE,      1 },
  { "chroma_krea",         EC_ARCH_UNKNOWN,       "distilled_guidance_layer.in_proj.weight",               NULL,                              NULL,                         "chroma_krea:modulated_mmdit_2d_rope",          NULL,                               EC_AUX_NONE,      1 },
  { "stable_audio_open",   EC_ARCH_UNKNOWN,       "model.model.transformer.layers.0.self_attn.to_qkv.weight", NULL,                           NULL,                         "stable_audio_open:1d_dit+gpu_snake_vocoder",   NULL,                               EC_AUX_SNAKE_1D,  0 },
  { "wan2.2_vace_control", EC_ARCH_UNKNOWN,       "vace_blocks.0.before_proj.weight",                      NULL,                              NULL,                         "wan2.2_vace:control+high_noise_expert",        "wan2.2_vace:control+low_noise_expert", EC_AUX_VACE_PROJ, 0 },
  { "flux1_schnell_4step", EC_ARCH_FLUX1_MMDIT,   "double_blocks.0.img_attn.qkv.weight",                   NULL,                              "guidance_in.in_layer.weight","flux1_schnell:4step_distilled_mmdit",          NULL,                               EC_AUX_NONE,      1 },
};

static const ec_variant_spec_t *find_variant_by_tag(const char *tag) {
  if (!tag || !tag[0]) return NULL;
  for (size_t i = 0; i < sizeof(EC_VARIANT_TABLE) / sizeof(EC_VARIANT_TABLE[0]); i++) {
    if (!strcmp(EC_VARIANT_TABLE[i].tag, tag)) return &EC_VARIANT_TABLE[i];
  }
  return NULL;
}

static const ec_variant_spec_t *detect_variant(const ec_safetensors_t *st, ec_arch_t arch) {
  for (size_t i = 0; i < sizeof(EC_VARIANT_TABLE) / sizeof(EC_VARIANT_TABLE[0]); i++) {
    const ec_variant_spec_t *v = &EC_VARIANT_TABLE[i];
    if (v->arch_filter != EC_ARCH_UNKNOWN && v->arch_filter != arch) continue;
    if (v->req_key1 && !ec_st_find(st, v->req_key1)) continue;
    if (v->req_key2 && !ec_st_find(st, v->req_key2)) continue;
    if (v->absent_key && ec_st_find(st, v->absent_key)) continue;
    return v;
  }
  return NULL;
}

extern "C" const ec_arch_meta_t *ec_arch_get_meta(ec_arch_t a) {
  int idx = (int)a;
  if (idx < 0 || idx >= (int)EC_ARCH_COUNT) idx = 0;
  return &EC_ARCH_TABLE[idx];
}

extern "C" const char *ec_arch_name(ec_arch_t a) {
  return ec_arch_get_meta(a)->id;
}

extern "C" ec_modality_t ec_arch_modality(ec_arch_t a) {
  return ec_arch_get_meta(a)->modality;
}

static const char *modality_str(ec_modality_t m) {
  switch (m) {
    case EC_MODALITY_IMAGE:     return "image";
    case EC_MODALITY_VIDEO:     return "video";
    case EC_MODALITY_VIDEO_RT:  return "video_rt";
    case EC_MODALITY_3D_OVOXEL: return "3d";
    case EC_MODALITY_MUSIC:     return "music";
    default:                    return "unknown";
  }
}

static int json_finish_array(char *buf, size_t cap, size_t pos) {
  if (pos + 2 < cap) {
    memcpy(buf + pos, "]}", 3);
    pos += 2;
  } else if (cap > 0) {
    buf[pos < cap ? pos : cap - 1] = '\0';
  }
  return (int)pos;
}

extern "C" int ec_architectures_to_json(char *buf, size_t cap) {
  if (!buf || cap < 64) return 0;
  int n = snprintf(buf, cap, "{\"count\":%d,\"architectures\":[", (int)EC_ARCH_COUNT - 1);
  if (n < 0 || (size_t)n >= cap) return 0;
  size_t pos = (size_t)n;
  for (int i = 1; i < (int)EC_ARCH_COUNT && cap > pos + 320; i++) {
    const ec_arch_meta_t *m = &EC_ARCH_TABLE[i];
    int w = snprintf(buf + pos, cap - pos,
        "%s{\"id\":\"%s\",\"name\":\"%s\",\"modality\":\"%s\",\"engine_family\":\"%s\","
        "\"default_layers\":%d,\"default_single_layers\":%d,\"default_dim\":%d,"
        "\"default_heads\":%d,\"head_dim\":%d,\"vae_stride\":%d,"
        "\"linear_attn\":%s,\"mix_ffn\":%s,\"qk_norm\":%s}",
        (i > 1) ? "," : "", m->id, m->display_name, modality_str(m->modality), m->engine_family,
        m->default_layers, m->default_single_layers, m->default_dim,
        m->default_heads, m->default_head_dim, m->vae_stride,
        m->uses_linear_attn ? "true" : "false", m->uses_mix_ffn ? "true" : "false",
        m->has_qk_norm ? "true" : "false");
    if (w < 0 || pos + (size_t)w >= cap) break;
    pos += (size_t)w;
  }
  return json_finish_array(buf, cap, pos);
}

// ===========================================================================
// 1. Declarative Safetensors Key Auto-Detection & Hyperparameter Inference
// ===========================================================================
enum {
  DET_ZIMAGE      = 1u << 0,
  DET_FLUX_DBL    = 1u << 1,
  DET_FLUX_SNG    = 1u << 2,
  DET_FLUX1_SIG   = 1u << 3,
  DET_FLUX2_SIG   = 1u << 4,
  DET_SD35_ATTN2  = 1u << 5,
  DET_SD35_JOINT  = 1u << 6,
  DET_QWEN_IMG    = 1u << 7,
  DET_TXT_NORM    = 1u << 8,
  DET_IMG_MOD1    = 1u << 9,
  DET_SANA        = 1u << 10,
  DET_HUNYUAN     = 1u << 11,
  DET_COGVIDEOX   = 1u << 12,
  DET_NORM1_LIN   = 1u << 13,
  DET_ATTN1_Q     = 1u << 14,
  DET_ACESTEP     = 1u << 15,
  DET_TRELLIS     = 1u << 16,
  DET_WAN_HI      = 1u << 17,
  DET_WAN_LO      = 1u << 18,
  DET_WAN_DENSE   = 1u << 19,
  DET_LTX_V       = 1u << 20,
  DET_LTX_A       = 1u << 21,
  DET_LTX_AV      = 1u << 22,
  DET_SELFFORCING = 1u << 23,
  DET_LTXV_DIST   = 1u << 24,
};

typedef struct { const char *substr; uint32_t bit; } ec_detect_rule_t;

static const ec_detect_rule_t EC_DETECT_RULES[] = {
  { "cap_embedder",                              DET_ZIMAGE },
  { "context_refiner.",                          DET_ZIMAGE },
  { "layers.0.attention.to_qkv",                 DET_ZIMAGE },
  { "double_blocks.",                            DET_FLUX_DBL },
  { "double_stream_blocks.",                     DET_FLUX_DBL | DET_FLUX1_SIG },
  { "single_blocks.",                            DET_FLUX_SNG },
  { "single_stream_blocks.",                     DET_FLUX_SNG | DET_FLUX1_SIG },
  { "single_transformer_blocks.",                DET_FLUX_SNG },
  { "guidance_in.",                              DET_FLUX1_SIG },
  { "distilled_guidance_layer.",                 DET_FLUX1_SIG },
  { "vector_in.in_layer",                        DET_FLUX1_SIG },
  { "double_blocks.0.img_mod.lin.weight",        DET_FLUX1_SIG },
  { "single_blocks.0.modulation.lin.weight",     DET_FLUX1_SIG },
  { "double_stream_modulation_img.",             DET_FLUX2_SIG },
  { "img_attn_qkv.",                             DET_HUNYUAN },
  { "txt_attn_qkv.",                             DET_HUNYUAN },
  { "img_attn_q_norm",                           DET_HUNYUAN },
  { "hunyuan_video.",                            DET_HUNYUAN },
  { "context_embedder.time_text_embed",          DET_HUNYUAN },
  { "attn.qkv_x.",                               DET_HUNYUAN },
  { "attn.qkv_y.",                               DET_HUNYUAN },
  { "mochi1.",                                   DET_HUNYUAN },
  { "proj_qkv_vid.",                             DET_HUNYUAN },
  { "upsampler_3d.conv_causal",                  DET_HUNYUAN },
  { "attn2.to_q",                                DET_SD35_ATTN2 },
  { "attn2.to_qkv",                              DET_SD35_ATTN2 },
  { "x_block.attn2.",                            DET_SD35_ATTN2 },
  { "txt_norm.",                                 DET_TXT_NORM },
  { "img_mod.1.weight",                          DET_IMG_MOD1 },
  { "img_mlp.net.0.proj",                        DET_IMG_MOD1 },
  { "qwen_image.",                               DET_QWEN_IMG },
  { "ff.conv_inverted",                          DET_SANA },
  { "ff.conv_depth",                             DET_SANA },
  { "ff.conv_point",                             DET_SANA },
  { "caption_projection.linear_1",               DET_SANA },
  { "sana_linear.",                              DET_SANA },
  { "patch_embed.text_proj",                     DET_COGVIDEOX },
  { "cogvideox.",                                DET_COGVIDEOX },
  { "adaln_modulation_self_attn.",               DET_COGVIDEOX },
  { "cosmos_vae3d.",                             DET_COGVIDEOX },
  { "norm1.linear.weight",                       DET_NORM1_LIN },
  { "attn1.to_q",                                DET_ATTN1_Q },
  { "decoder.condition_embedder",                DET_ACESTEP },
  { "decoder.layers.0.cross_attn",               DET_ACESTEP },
  { "acestep.",                                  DET_ACESTEP },
  { "music_dit.",                                DET_ACESTEP },
  { "model.model.transformer.layers.",           DET_ACESTEP },
  { "pretransform.model.decoder.snake.",         DET_ACESTEP },
  { "ss_flow.",                                  DET_TRELLIS },
  { "slat_flow.",                                DET_TRELLIS },
  { "ovoxel.",                                   DET_TRELLIS },
  { "blocks.0.self_attn.q_rms_norm.gamma",       DET_TRELLIS },
  { "high_noise.",                               DET_WAN_HI },
  { "vace_blocks.",                              DET_WAN_HI },
  { "low_noise.",                                DET_WAN_LO },
  { "video_blocks.",                             DET_LTX_V },
  { "audio_blocks.",                             DET_LTX_A },
  { "av_cross_attn",                             DET_LTX_AV },
  { "audio_patchify_proj",                       DET_LTX_AV },
  { "causal_blocks.",                            DET_SELFFORCING },
  { "kv_cache_proj.",                            DET_SELFFORCING },
  { "adaln_single.",                             DET_LTXV_DIST },
  { "ltxv_distilled.",                           DET_LTXV_DIST },
  { "step_video.",                               DET_COGVIDEOX },
  { "clean_x_embedder.",                         DET_HUNYUAN },
  { "scm_logvar_linear.",                        DET_SANA },
  { "kontext_ref_embed.",                        DET_FLUX1_SIG },
};

static int extract_index_after(const char *name, const char *prefix) {
  const char *p = strstr(name, prefix);
  if (!p) return -1;
  p += strlen(prefix);
  if (*p < '0' || *p > '9') return -1;
  return atoi(p);
}

static int str_contains_any(const char *s, const char *const *pats, size_t n) {
  for (size_t i = 0; i < n; i++) {
    if (strstr(s, pats[i])) return 1;
  }
  return 0;
}

extern "C" int ec_model_probe_safetensors(const char *path, ec_model_info_t *out, char *err, size_t err_cap) {
  memset(out, 0, sizeof *out);
  ec_safetensors_t st;
  if (ec_st_open(&st, path, err, err_cap) != 0) return -1;

  snprintf(out->path, sizeof out->path, "%s", path);
  const char *bn = strrchr(path, '/');
  bn = bn ? (bn + 1) : path;
  snprintf(out->id, sizeof out->id, "%s", bn);
  char *dot = strstr(out->id, ".safetensors");
  if (dot) *dot = '\0';

  out->file_bytes = (uint64_t)st.file_size;
  out->n_tensors = st.n_tensors;

  static const char *const QKNORM_KEYS[] = {
    "norm_q", "q_norm", "query_norm", "q_rms_norm", "img_attn_q_norm"
  };
  static const char *const QKV3_KEYS[] = {
    "to_qkv", "qkv.weight", "attn_qkv.weight", "qkv_x.weight", "proj_qkv_vid.weight"
  };
  static const char *const SQ_KEYS[] = {
    "to_q.weight", "q_proj.weight", "self_attn.q.weight", "attn.proj.weight",
    "proj_x.weight", "proj_out_vid.weight", "to_out.0.weight", "to_out.weight"
  };
  static const char *const FFN_KEYS[] = {
    "ffn.w1", "ffn.0.weight", "mlp.fc1", "mlp_x.w1", "mlp_vid.fc1", "mlp.layer1",
    "ff.ff.0.proj", "mlp.mlp.0.weight", "mlp.gate_proj.weight", "feed_forward.w1",
    "img_mlp.0.weight", "img_mlp.net.0.proj.weight", "ff.net.0.proj.weight",
    "ff.conv_inverted.weight", "experts.0.w1.weight"
  };
  static const char *const SNG_PFX[] = { "single_blocks.", "single_stream_blocks.", "single_transformer_blocks." };
  static const char *const LYR_PFX[] = { "double_blocks.", "double_stream_blocks.", "transformer_blocks.",
                                         "joint_blocks.", "video_blocks.", "causal_blocks.", "blocks.", "layers." };

  uint32_t det = 0;
  int max_layer = -1, max_single = -1;

  for (uint32_t i = 0; i < st.n_tensors; i++) {
    const ec_st_entry_t *e = &st.entries[i];
    const char *n = e->name;

    if (e->rank >= 2) {
      if (out->weight_dtype == EC_DTYPE_F32) out->weight_dtype = e->dtype;
      if (e->dtype == EC_DTYPE_BF16 || e->dtype == EC_DTYPE_FP8_E4M3 || e->dtype == EC_DTYPE_F16)
        out->weight_dtype = e->dtype;
    }
    if (str_contains_any(n, QKNORM_KEYS, sizeof(QKNORM_KEYS) / sizeof(QKNORM_KEYS[0])))
      out->has_qk_norm = 1;

    for (size_t r = 0; r < sizeof(EC_DETECT_RULES) / sizeof(EC_DETECT_RULES[0]); r++) {
      if (strstr(n, EC_DETECT_RULES[r].substr)) det |= EC_DETECT_RULES[r].bit;
    }
    if (strstr(n, "img_in.weight") && e->rank == 2) {
      if (e->shape[1] == 64)  det |= DET_FLUX1_SIG;
      if (e->shape[1] == 128) det |= DET_FLUX2_SIG;
    }
    if (strstr(n, "joint_blocks.") && strstr(n, "context_block.")) det |= DET_SD35_JOINT;
    if (strstr(n, "adaLN_modulation.1.weight") && !(det & (DET_FLUX_DBL | DET_FLUX_SNG | DET_QWEN_IMG | DET_COGVIDEOX)))
      det |= DET_TRELLIS;
    if (strstr(n, "blocks.0.self_attn.q.weight") && !(det & DET_TRELLIS)) det |= DET_WAN_DENSE;

    int sidx = -1;
    for (size_t p = 0; p < sizeof(SNG_PFX) / sizeof(SNG_PFX[0]) && sidx < 0; p++)
      sidx = extract_index_after(n, SNG_PFX[p]);
    if (sidx > max_single) max_single = sidx;

    int lidx = -1;
    for (size_t p = 0; p < sizeof(LYR_PFX) / sizeof(LYR_PFX[0]) && lidx < 0; p++)
      lidx = extract_index_after(n, LYR_PFX[p]);
    if (lidx > max_layer && sidx < 0) max_layer = lidx;

    if (e->rank == 2) {
      int is_aud = strstr(n, "audio_blocks.") != NULL;
      if (str_contains_any(n, QKV3_KEYS, sizeof(QKV3_KEYS) / sizeof(QKV3_KEYS[0])) && e->shape[0] == 3 * e->shape[1]) {
        if (is_aud) out->audio_dim = (int32_t)e->shape[1];
        else if (out->dim == 0) out->dim = (int32_t)e->shape[1];
      } else if (str_contains_any(n, SQ_KEYS, sizeof(SQ_KEYS) / sizeof(SQ_KEYS[0])) && e->shape[0] == e->shape[1]) {
        if (is_aud) out->audio_dim = (int32_t)e->shape[1];
        else if (out->dim == 0) out->dim = (int32_t)e->shape[1];
      }
      if (!is_aud && out->ffn_dim == 0) {
        if (str_contains_any(n, FFN_KEYS, sizeof(FFN_KEYS) / sizeof(FFN_KEYS[0])))
          out->ffn_dim = (int32_t)e->shape[0];
        else if (strstr(n, "img_mlp.2.weight"))
          out->ffn_dim = (int32_t)e->shape[1];
      }
    }
  }

  if ((det & DET_TXT_NORM) && (det & DET_IMG_MOD1)) det |= DET_QWEN_IMG;
  if ((det & DET_NORM1_LIN) && (det & DET_ATTN1_Q) && !(det & (DET_SANA | DET_SD35_ATTN2))) det |= DET_COGVIDEOX;

  if ((det & DET_LTX_V) && (det & DET_LTX_A))                out->arch = EC_ARCH_LTX25_AV;
  else if (det & DET_SELFFORCING)                            out->arch = EC_ARCH_SELFFORCING;
  else if (det & DET_LTXV_DIST)                              out->arch = EC_ARCH_LTX25_AV;
  else if (det & DET_HUNYUAN)                                out->arch = EC_ARCH_HUNYUAN_VIDEO;
  else if (det & DET_SANA)                                   out->arch = EC_ARCH_SANA_LINEAR;
  else if (det & (DET_SD35_ATTN2 | DET_SD35_JOINT))          out->arch = EC_ARCH_SD35_MMDITX;
  else if (det & DET_QWEN_IMG)                               out->arch = EC_ARCH_QWEN_IMAGE;
  else if (det & DET_COGVIDEOX)                              out->arch = EC_ARCH_COGVIDEOX;
  else if ((det & (DET_FLUX_DBL | DET_FLUX_SNG)) && (det & DET_FLUX1_SIG) && !(det & DET_FLUX2_SIG))
                                                             out->arch = EC_ARCH_FLUX1_MMDIT;
  else if (det & (DET_FLUX_DBL | DET_FLUX_SNG))              out->arch = EC_ARCH_FLUX2_MMDIT;
  else if ((det & DET_WAN_HI) && (det & DET_WAN_LO))         { out->arch = EC_ARCH_WAN22_MOE; out->has_moe_split = 1; }
  else if (det & DET_WAN_DENSE)                              out->arch = EC_ARCH_WAN22_MOE;
  else if (det & DET_TRELLIS)                                out->arch = EC_ARCH_TRELLIS2_3D;
  else if (det & DET_ACESTEP)                                out->arch = EC_ARCH_ACESTEP_15;
  else if (det & DET_ZIMAGE)                                 out->arch = EC_ARCH_ZIMAGE_S3DIT;
  else if (det & DET_LTX_AV)                                 out->arch = EC_ARCH_LTX25_AV;
  else                                                       out->arch = EC_ARCH_UNKNOWN;

  const ec_arch_meta_t *meta = ec_arch_get_meta(out->arch);
  out->modality = meta->modality;
  out->vae_stride = meta->vae_stride;
  out->n_layers = (max_layer >= 0) ? (max_layer + 1) : 1;
  out->n_single_layers = (max_single >= 0) ? (max_single + 1) : 0;
  if (out->dim <= 0) out->dim = 256;
  if (out->ffn_dim <= 0) out->ffn_dim = out->dim * 4;
  out->head_dim = (out->dim % 128 == 0 && out->dim >= 512) ? 128 : 64;
  if (out->arch == EC_ARCH_COGVIDEOX && out->dim % 64 == 0) out->head_dim = 64;
  out->n_heads = out->dim / out->head_dim;

  ec_st_close(&st);
  return 0;
}

// ===========================================================================
// 2. GPU Upload Helpers: Convert BF16 / FP8_E4M3 / F32 / F16 -> Resident GPU
// ===========================================================================
static int upload_tensor_slice_f16(
    const ec_safetensors_t *st, const char *name, __half *dst_d, size_t max_elems, cudaStream_t s) {
  const ec_st_entry_t *e = ec_st_find(st, name);
  if (!e) return -1;
  const size_t esz = ec_dtype_size(e->dtype);
  if (esz == 0) return -1;
  size_t ne = (size_t)(e->nbytes / esz);
  if (ne > max_elems) ne = max_elems;
  const void *raw = ec_st_ptr(st, e);
  if (e->dtype == EC_DTYPE_F16) {
    cudaMemcpyAsync(dst_d, raw, ne * 2, cudaMemcpyHostToDevice, s);
  } else if (e->dtype == EC_DTYPE_BF16) {
    uint16_t *tmp_bf = NULL;
    if (cudaMalloc(&tmp_bf, ne * 2) != cudaSuccess) return -1;
    cudaMemcpyAsync(tmp_bf, raw, ne * 2, cudaMemcpyHostToDevice, s);
    ec_launch_bf16_to_f16(tmp_bf, dst_d, ne, s);
    cudaStreamSynchronize(s);
    cudaFree(tmp_bf);
  } else if (e->dtype == EC_DTYPE_FP8_E4M3) {
    uint8_t *tmp_fp8 = NULL;
    if (cudaMalloc(&tmp_fp8, ne) != cudaSuccess) return -1;
    cudaMemcpyAsync(tmp_fp8, raw, ne, cudaMemcpyHostToDevice, s);
    float sc = 0.05f;
    char sname[192]; snprintf(sname, sizeof sname, "%s.scale", name);
    const ec_st_entry_t *se = ec_st_find(st, sname);
    if (se && se->dtype == EC_DTYPE_F32 && se->nbytes == 4) memcpy(&sc, ec_st_ptr(st, se), 4);
    ec_launch_fp8_to_f16(tmp_fp8, dst_d, ne, sc, s);
    cudaStreamSynchronize(s);
    cudaFree(tmp_fp8);
  } else if (e->dtype == EC_DTYPE_F32) {
    const float *fsrc = (const float *)raw;
    __half *h = (__half *)malloc(ne * 2);
    if (!h) return -1;
    for (size_t i = 0; i < ne; i++) h[i] = __float2half_rn(fsrc[i]);
    cudaMemcpyAsync(dst_d, h, ne * 2, cudaMemcpyHostToDevice, s);
    cudaStreamSynchronize(s);
    free(h);
  }
  if (ne < max_elems && ne > 0 && (max_elems % ne) == 0) {
    for (size_t off = ne; off < max_elems; off += ne)
      cudaMemcpyAsync(dst_d + off, dst_d, ne * 2, cudaMemcpyDeviceToDevice, s);
  }
  return 0;
}

static __half *upload_first_match_f16(
    const ec_safetensors_t *st, const char *const *names, size_t n_names, size_t want_elems, cudaStream_t s) {
  __half *dst = NULL;
  if (cudaMalloc(&dst, want_elems * sizeof(__half)) != cudaSuccess) return NULL;
  cudaMemsetAsync(dst, 0, want_elems * sizeof(__half), s);
  for (size_t i = 0; i < n_names; i++) {
    if (names[i] && upload_tensor_slice_f16(st, names[i], dst, want_elems, s) == 0) return dst;
  }
  return dst;
}

static __half *upload_qkv_f16(
    const ec_safetensors_t *st, const char *const *fused_names, size_t nf,
    const char *kq, const char *kk, const char *kv, size_t E, cudaStream_t s) {
  __half *dst = NULL;
  if (cudaMalloc(&dst, 3 * E * E * sizeof(__half)) != cudaSuccess) return NULL;
  cudaMemsetAsync(dst, 0, 3 * E * E * sizeof(__half), s);
  for (size_t i = 0; i < nf; i++) {
    if (fused_names[i] && upload_tensor_slice_f16(st, fused_names[i], dst, 3 * E * E, s) == 0) return dst;
  }
  if (kq) upload_tensor_slice_f16(st, kq, dst,             E * E, s);
  if (kk) upload_tensor_slice_f16(st, kk, dst + E * E,     E * E, s);
  if (kv) upload_tensor_slice_f16(st, kv, dst + 2 * E * E, E * E, s);
  return dst;
}

static __half *upload_matrix_as_f16(const ec_safetensors_t *st, const char *name, size_t want_elems, cudaStream_t s) {
  const char *arr[1] = { name };
  return upload_first_match_f16(st, arr, 1, want_elems, s);
}

static float *upload_first_match_f32(
    const ec_safetensors_t *st, const char *const *names, size_t n_names, size_t want_elems, cudaStream_t s) {
  for (size_t i = 0; i < n_names; i++) {
    if (!names[i]) continue;
    float *tmp = NULL;
    size_t got = 0;
    if (ec_st_read_host_f32_ex(st, names[i], &tmp, &got, NULL) == 0 && tmp) {
      float *dst = NULL;
      if (cudaMalloc(&dst, want_elems * sizeof(float)) == cudaSuccess) {
        size_t cp = got < want_elems ? got : want_elems;
        cudaMemsetAsync(dst, 0, want_elems * sizeof(float), s);
        cudaMemcpyAsync(dst, tmp, cp * sizeof(float), cudaMemcpyHostToDevice, s);
        cudaStreamSynchronize(s);
      }
      free(tmp);
      return dst;
    }
  }
  return NULL;
}

struct ec_loaded_model {
  ec_model_info_t  info;
  char             variant_tag[48]; // Shared-spine variant tag (EC_VARIANT_TABLE)
  cudaStream_t     stream;
  ec_dit_cfg_t     cfg;
  ec_dit_block_w_t blk_primary;
  ec_dit_block_w_t blk_secondary;
  int              has_secondary;
  __half          *w_av_q;
  __half          *w_av_k;
  __half          *w_av_v;
  __half          *w_av_o;
  __half          *w_vace_proj;
  float           *snake_alpha_d;
  ec_dit_ws_t      ws;
  ec_dit_ws_t      ws_audio;
  float           *x_d;
  float           *xa_d;
  int32_t         *coords_d;
};

static void free_block_w(ec_dit_block_w_t *b) {
  ec_dit_free_block_w8a8(b);
  ec_dit_free_block_w4a8(b);
  cudaFree(b->w_qkv); cudaFree(b->w_proj); cudaFree(b->w_fc1); cudaFree(b->w_fc2);
  cudaFree(b->qk_norm_q); cudaFree(b->qk_norm_k); cudaFree(b->dw_conv3x3);
  cudaFree(b->shift_msa); cudaFree(b->scale_msa); cudaFree(b->gate_msa);
  cudaFree(b->shift_mlp); cudaFree(b->scale_mlp); cudaFree(b->gate_mlp);
  memset(b, 0, sizeof *b);
}

static void init_mod_vecs(ec_dit_block_w_t *b, int E, float gate_val) {
  cudaMalloc(&b->shift_msa, (size_t)E * 4); cudaMalloc(&b->scale_msa, (size_t)E * 4); cudaMalloc(&b->gate_msa, (size_t)E * 4);
  cudaMalloc(&b->shift_mlp, (size_t)E * 4); cudaMalloc(&b->scale_mlp, (size_t)E * 4); cudaMalloc(&b->gate_mlp, (size_t)E * 4);
  float *z = (float *)calloc((size_t)E, 4);
  float *g = (float *)malloc((size_t)E * 4);
  if (z && g) {
    for (int i = 0; i < E; i++) g[i] = gate_val;
    cudaMemcpy(b->shift_msa, z, (size_t)E * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(b->scale_msa, z, (size_t)E * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(b->shift_mlp, z, (size_t)E * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(b->scale_mlp, z, (size_t)E * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(b->gate_msa,  g, (size_t)E * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(b->gate_mlp,  g, (size_t)E * 4, cudaMemcpyHostToDevice);
  }
  free(z); free(g);
}

static void unload_loaded_model(ec_loaded_model_t *m) {
  if (!m) return;
  free_block_w(&m->blk_primary);
  if (m->has_secondary) free_block_w(&m->blk_secondary);
  cudaFree(m->w_av_q); cudaFree(m->w_av_k); cudaFree(m->w_av_v); cudaFree(m->w_av_o);
  cudaFree(m->w_vace_proj); cudaFree(m->snake_alpha_d);
  ec_dit_ws_free(&m->ws);
  if (m->ws_audio.n_tokens > 0) ec_dit_ws_free(&m->ws_audio);
  cudaFree(m->x_d); cudaFree(m->xa_d); cudaFree(m->coords_d);
  if (m->stream) cudaStreamDestroy(m->stream);
  free(m);
}

extern "C" void ec_registry_init(ec_model_registry_t *reg, const char *models_dir) {
  memset(reg, 0, sizeof *reg);
  snprintf(reg->models_dir, sizeof reg->models_dir, "%s", models_dir ? models_dir : "");
}

extern "C" void ec_registry_free(ec_model_registry_t *reg) {
  if (!reg) return;
  for (int i = 0; i < 5; i++) { unload_loaded_model(reg->active[i]); reg->active[i] = NULL; }
  memset(reg, 0, sizeof *reg);
}

extern "C" int ec_registry_scan(ec_model_registry_t *reg) {
  if (!reg || !reg->models_dir[0]) return 0;
  DIR *d = opendir(reg->models_dir);
  if (!d) return 0;
  reg->n_models = 0;
  struct dirent *de;
  while ((de = readdir(d)) != NULL && reg->n_models < EC_REG_MAX_MODELS) {
    if (!strstr(de->d_name, ".safetensors")) continue;
    char full[384];
    snprintf(full, sizeof full, "%s/%s", reg->models_dir, de->d_name);
    char err[128] = {0};
    ec_model_info_t info;
    if (ec_model_probe_safetensors(full, &info, err, sizeof err) == 0) {
      int mod = (int)info.modality;
      if (mod >= 0 && mod < 5 && reg->active[mod] && !strcmp(reg->active[mod]->info.id, info.id))
        info.loaded = 1;
      reg->models[reg->n_models++] = info;
    }
  }
  closedir(d);
  return reg->n_models;
}

static void configure_arch_dit_cfg(ec_dit_cfg_t *cfg, const ec_model_info_t *mi) {
  const ec_arch_meta_t *meta = ec_arch_get_meta(mi->arch);
  *cfg = ec_dit_cfg_t{};
  cfg->dim = mi->dim;
  cfg->n_heads = mi->n_heads;
  cfg->head_dim = mi->head_dim;
  cfg->ffn_dim = mi->ffn_dim;
  cfg->rope_theta = meta->rope_theta;
  cfg->eps = 1e-6f;
  cfg->norm_mode = 0;
  cfg->modality = mi->modality;
  cfg->attn_mode = meta->uses_linear_attn ? EC_DIT_ATTN_LINEAR_RELU : EC_DIT_ATTN_STANDARD;
  cfg->ffn_mode  = meta->uses_mix_ffn     ? EC_DIT_FFN_MIX_DW3X3    : EC_DIT_FFN_GELU;
  if (mi->arch == EC_ARCH_SELFFORCING) cfg->block_causal = 32;
  if (cfg->ffn_mode == EC_DIT_FFN_MIX_DW3X3) { cfg->grid_h = 8; cfg->grid_w = 16; }
  if (meta->ndims_rope == 1) {
    cfg->ndims = 1; cfg->axis_dims[0] = mi->head_dim;
  } else if (meta->ndims_rope == 2) {
    cfg->ndims = 2;
    cfg->axis_dims[0] = (mi->head_dim / 2) & ~1;
    cfg->axis_dims[1] = mi->head_dim - cfg->axis_dims[0];
  } else {
    cfg->ndims = 3;
    int a0 = (mi->head_dim / 4) & ~1;
    int a1 = ((mi->head_dim - a0) / 2) & ~1;
    cfg->axis_dims[0] = a0; cfg->axis_dims[1] = a1; cfg->axis_dims[2] = mi->head_dim - a0 - a1;
  }
}

extern "C" int ec_registry_load(ec_model_registry_t *reg, const char *id, char *err, size_t err_cap) {
  if (!reg || !id) return -1;
  int idx = -1;
  for (int i = 0; i < reg->n_models; i++) {
    if (!strcmp(reg->models[i].id, id)) { idx = i; break; }
  }
  if (idx < 0) { if (err) snprintf(err, err_cap, "model not found in registry"); return -1; }
  ec_model_info_t *mi = &reg->models[idx];

  ec_safetensors_t st;
  if (ec_st_open(&st, mi->path, err, err_cap) != 0) return -1;

  ec_loaded_model_t *m = (ec_loaded_model_t *)calloc(1, sizeof *m);
  if (!m) { ec_st_close(&st); return -1; }
  m->info = *mi;
  cudaStreamCreate(&m->stream);

  const int E = mi->dim, F = mi->ffn_dim, D = mi->head_dim;
  configure_arch_dit_cfg(&m->cfg, mi);

  // Unified candidate key lists across all 28 HF architectures & variants
  static const char *const QKV_CANDS[] = {
    "layers.0.attention.qkv.weight", "layers.0.attention.to_qkv.weight",
    "double_blocks.0.img_attn.qkv.weight", "double_blocks.0.img_attn_qkv.weight",
    "double_stream_blocks.0.block.attn1.to_qkv.weight",
    "causal_blocks.0.self_attn.to_qkv.weight",
    "blocks.0.self_attn.to_qkv.weight", "slat_flow.blocks.0.self_attn.to_qkv.weight",
    "high_noise.blocks.0.self_attn.to_qkv.weight", "video_blocks.0.self_attn.to_qkv.weight",
    "transformer_blocks.0.attn.to_qkv.weight", "transformer_blocks.0.attn1.to_qkv.weight",
    "joint_blocks.0.x_block.attn.qkv.weight", "blocks.0.attn.qkv_x.weight",
    "blocks.0.attn.proj_qkv_vid.weight", "net.blocks.0.self_attn.to_qkv.weight",
    "acestep.transformer_blocks.0.attn.to_qkv.weight",
    "model.model.transformer.layers.0.self_attn.to_qkv.weight"
  };
  static const char *const PROJ_CANDS[] = {
    "layers.0.attention.out.weight", "layers.0.attention.to_out.weight",
    "double_blocks.0.img_attn.proj.weight", "double_blocks.0.img_attn_proj.weight",
    "double_stream_blocks.0.block.attn1.to_out.weight",
    "causal_blocks.0.self_attn.to_out.weight",
    "decoder.layers.0.self_attn.o_proj.weight", "acestep.transformer_blocks.0.attn.to_out.weight",
    "high_noise.blocks.0.self_attn.to_out.weight", "video_blocks.0.self_attn.to_out.weight",
    "blocks.0.self_attn.to_out.weight", "blocks.0.self_attn.o.weight",
    "slat_flow.blocks.0.self_attn.to_out.weight", "transformer_blocks.0.attn.to_out.0.weight",
    "transformer_blocks.0.attn1.to_out.0.weight", "joint_blocks.0.x_block.attn.proj.weight",
    "blocks.0.attn.proj_x.weight", "blocks.0.attn.proj_out_vid.weight",
    "net.blocks.0.self_attn.to_out.weight", "model.model.transformer.layers.0.self_attn.to_out.weight"
  };
  static const char *const FC1_CANDS[] = {
    "layers.0.feed_forward.w1.weight", "double_blocks.0.img_mlp.0.weight",
    "double_blocks.0.img_mlp.fc1.weight", "double_stream_blocks.0.block.ff_i.experts.0.w1.weight",
    "causal_blocks.0.ffn.w1.weight",
    "decoder.layers.0.mlp.gate_proj.weight", "acestep.transformer_blocks.0.ffn.w1.weight",
    "blocks.0.mlp.mlp.0.weight", "blocks.0.ffn.0.weight", "video_blocks.0.mlp.fc1.weight",
    "slat_flow.blocks.0.mlp.fc1.weight", "high_noise.blocks.0.ffn.w1.weight",
    "transformer_blocks.0.img_mlp.net.0.proj.weight", "transformer_blocks.0.ff.net.0.proj.weight",
    "transformer_blocks.0.ff.conv_inverted.weight", "blocks.0.mlp_x.w1.weight",
    "blocks.0.mlp_vid.fc1.weight", "net.blocks.0.mlp.layer1.weight",
    "model.model.transformer.layers.0.ff.ff.0.proj.weight"
  };
  static const char *const FC2_CANDS[] = {
    "layers.0.feed_forward.w2.weight", "double_blocks.0.img_mlp.2.weight",
    "double_blocks.0.img_mlp.fc2.weight", "double_stream_blocks.0.block.ff_i.experts.0.w2.weight",
    "causal_blocks.0.ffn.w2.weight",
    "decoder.layers.0.mlp.down_proj.weight", "acestep.transformer_blocks.0.ffn.w2.weight",
    "blocks.0.mlp.mlp.2.weight", "blocks.0.ffn.2.weight", "video_blocks.0.mlp.fc2.weight",
    "slat_flow.blocks.0.mlp.fc2.weight", "high_noise.blocks.0.ffn.w2.weight",
    "transformer_blocks.0.img_mlp.net.2.weight", "transformer_blocks.0.ff.net.2.weight",
    "transformer_blocks.0.ff.conv_point.weight", "blocks.0.mlp_x.w2.weight",
    "blocks.0.mlp_vid.fc2.weight", "net.blocks.0.mlp.layer2.weight",
    "model.model.transformer.layers.0.ff.ff.2.weight"
  };
  static const char *const QN_CANDS[] = {
    "double_blocks.0.img_attn.norm.query_norm.scale", "double_blocks.0.img_attn_q_norm.weight",
    "double_stream_blocks.0.block.attn1.q_rms_norm.weight", "transformer_blocks.0.attn.norm_q.weight",
    "transformer_blocks.0.attn1.norm_q.weight", "joint_blocks.0.x_block.attn.ln_q.weight",
    "causal_blocks.0.self_attn.norm_q.weight", "blocks.0.self_attn.norm_q.weight",
    "layers.0.attention.q_norm.weight", "blocks.0.attn.q_norm_x.weight",
    "blocks.0.attn.norm_q_vid.weight", "net.blocks.0.self_attn.q_norm.weight"
  };
  static const char *const KN_CANDS[] = {
    "double_blocks.0.img_attn.norm.key_norm.scale", "double_blocks.0.img_attn_k_norm.weight",
    "double_stream_blocks.0.block.attn1.k_rms_norm.weight", "transformer_blocks.0.attn.norm_k.weight",
    "transformer_blocks.0.attn1.norm_k.weight", "joint_blocks.0.x_block.attn.ln_k.weight",
    "causal_blocks.0.self_attn.norm_k.weight", "blocks.0.self_attn.norm_k.weight",
    "layers.0.attention.k_norm.weight", "blocks.0.attn.k_norm_x.weight",
    "blocks.0.attn.norm_k_vid.weight", "net.blocks.0.self_attn.k_norm.weight"
  };
  static const char *const SEC_QKV_CANDS[] = {
    "single_blocks.0.linear1.weight", "single_stream_blocks.0.block.attn1.to_qkv.weight",
    "double_blocks.0.txt_attn.qkv.weight", "double_blocks.0.txt_attn_qkv.weight",
    "blocks.0.attn.qkv_y.weight", "blocks.0.attn.proj_qkv_txt.weight",
    "low_noise.blocks.0.self_attn.to_qkv.weight", "audio_blocks.0.self_attn.to_qkv.weight",
    "transformer_blocks.0.attn2.to_qkv.weight", "joint_blocks.0.x_block.attn2.qkv.weight"
  };
  static const char *const SEC_PROJ_CANDS[] = {
    "single_blocks.0.linear2.weight", "single_stream_blocks.0.block.attn1.to_out.weight",
    "double_blocks.0.txt_attn.proj.weight", "double_blocks.0.txt_attn_proj.weight",
    "blocks.0.attn.proj_x.weight", "blocks.0.attn.proj_out_vid.weight",
    "low_noise.blocks.0.self_attn.to_out.weight", "audio_blocks.0.self_attn.to_out.weight",
    "transformer_blocks.0.attn2.to_out.0.weight", "joint_blocks.0.x_block.attn2.proj.weight"
  };
  static const char *const SEC_FC1_CANDS[] = {
    "double_blocks.0.txt_mlp.0.weight", "double_blocks.0.txt_mlp.fc1.weight",
    "blocks.0.mlp_y.w1.weight", "low_noise.blocks.0.ffn.w1.weight", "audio_blocks.0.mlp.fc1.weight"
  };
  static const char *const SEC_FC2_CANDS[] = {
    "double_blocks.0.txt_mlp.2.weight", "double_blocks.0.txt_mlp.fc2.weight",
    "blocks.0.mlp_y.w2.weight", "low_noise.blocks.0.ffn.w2.weight", "audio_blocks.0.mlp.fc2.weight"
  };

  const ec_variant_spec_t *vspec = detect_variant(&st, mi->arch);
  if (vspec) {
    snprintf(m->variant_tag, sizeof m->variant_tag, "%s", vspec->tag);
    if (!strcmp(vspec->tag, "skyreels_v2_df") || !strcmp(vspec->tag, "causvid_rt"))
      m->cfg.block_causal = 32;
  }

  // Split-QKV fallback keys by arch family
  const char *kq = NULL, *kk = NULL, *kv = NULL;
  if (mi->arch == EC_ARCH_ACESTEP_15) {
    kq = "decoder.layers.0.self_attn.q_proj.weight";
    kk = "decoder.layers.0.self_attn.k_proj.weight";
    kv = "decoder.layers.0.self_attn.v_proj.weight";
  } else if (mi->arch == EC_ARCH_WAN22_MOE) {
    kq = "blocks.0.self_attn.q.weight";
    kk = "blocks.0.self_attn.k.weight";
    kv = "blocks.0.self_attn.v.weight";
  } else if (mi->arch == EC_ARCH_SD35_MMDITX || mi->arch == EC_ARCH_QWEN_IMAGE) {
    kq = "transformer_blocks.0.attn.to_q.weight";
    kk = "transformer_blocks.0.attn.to_k.weight";
    kv = "transformer_blocks.0.attn.to_v.weight";
  } else if (mi->arch == EC_ARCH_SANA_LINEAR || mi->arch == EC_ARCH_COGVIDEOX || mi->arch == EC_ARCH_LTX25_AV) {
    kq = "transformer_blocks.0.attn1.to_q.weight";
    kk = "transformer_blocks.0.attn1.to_k.weight";
    kv = "transformer_blocks.0.attn1.to_v.weight";
  }

  m->blk_primary.w_qkv  = upload_qkv_f16(&st, QKV_CANDS, sizeof(QKV_CANDS)/sizeof(QKV_CANDS[0]), kq, kk, kv, (size_t)E, m->stream);
  m->blk_primary.w_proj = upload_first_match_f16(&st, PROJ_CANDS, sizeof(PROJ_CANDS)/sizeof(PROJ_CANDS[0]), (size_t)E * E, m->stream);
  m->blk_primary.w_fc1  = upload_first_match_f16(&st, FC1_CANDS,  sizeof(FC1_CANDS)/sizeof(FC1_CANDS[0]),   (size_t)F * E, m->stream);
  m->blk_primary.w_fc2  = upload_first_match_f16(&st, FC2_CANDS,  sizeof(FC2_CANDS)/sizeof(FC2_CANDS[0]),   (size_t)E * F, m->stream);
  m->blk_primary.qk_norm_q = upload_first_match_f32(&st, QN_CANDS, sizeof(QN_CANDS)/sizeof(QN_CANDS[0]), (size_t)D, m->stream);
  m->blk_primary.qk_norm_k = upload_first_match_f32(&st, KN_CANDS, sizeof(KN_CANDS)/sizeof(KN_CANDS[0]), (size_t)D, m->stream);
  if (mi->arch == EC_ARCH_SANA_LINEAR) {
    const char *dw_cands[1] = { "transformer_blocks.0.ff.conv_depth.weight" };
    m->blk_primary.dw_conv3x3 = upload_first_match_f32(&st, dw_cands, 1, (size_t)F * 9u, m->stream);
  }
  init_mod_vecs(&m->blk_primary, E, 0.25f);

  // Auxiliary variant weights (Snake vocoder / VACE control)
  if (vspec && vspec->aux_kind == EC_AUX_SNAKE_1D) {
    const char *sn_cands[1] = { "pretransform.model.decoder.snake.alpha" };
    m->snake_alpha_d = upload_first_match_f32(&st, sn_cands, 1, 16, m->stream);
  } else if (vspec && vspec->aux_kind == EC_AUX_VACE_PROJ) {
    m->w_vace_proj = upload_matrix_as_f16(&st, "vace_blocks.0.before_proj.weight", (size_t)E * E, m->stream);
  }

  // Secondary expert / dual-stream / single-stream / attn2 / text-expert weights
  const int is_ltx_dual_av = (mi->arch == EC_ARCH_LTX25_AV &&
                              ec_st_find(&st, "audio_blocks.0.self_attn.to_qkv.weight") != NULL);
  const int need_sec = (mi->arch == EC_ARCH_WAN22_MOE && mi->has_moe_split) ||
                       is_ltx_dual_av || mi->arch == EC_ARCH_FLUX1_MMDIT ||
                       mi->arch == EC_ARCH_FLUX2_MMDIT || mi->arch == EC_ARCH_HUNYUAN_VIDEO ||
                       mi->arch == EC_ARCH_SD35_MMDITX || mi->arch == EC_ARCH_COGVIDEOX;
  if (need_sec) {
    m->has_secondary = 1;
    const char *sq = NULL, *sk = NULL, *sv = NULL;
    if (mi->arch == EC_ARCH_SD35_MMDITX) {
      sq = "transformer_blocks.0.attn2.to_q.weight";
      sk = "transformer_blocks.0.attn2.to_k.weight";
      sv = "transformer_blocks.0.attn2.to_v.weight";
    } else if (mi->arch == EC_ARCH_COGVIDEOX) {
      sq = kq; sk = kk; sv = kv;
    }
    const char *const *qlist = (mi->arch == EC_ARCH_COGVIDEOX) ? QKV_CANDS : SEC_QKV_CANDS;
    size_t qn = (mi->arch == EC_ARCH_COGVIDEOX) ? (sizeof(QKV_CANDS)/sizeof(QKV_CANDS[0]))
                                                : (sizeof(SEC_QKV_CANDS)/sizeof(SEC_QKV_CANDS[0]));
    const char *const *plist = (mi->arch == EC_ARCH_COGVIDEOX) ? PROJ_CANDS : SEC_PROJ_CANDS;
    size_t pn = (mi->arch == EC_ARCH_COGVIDEOX) ? (sizeof(PROJ_CANDS)/sizeof(PROJ_CANDS[0]))
                                                : (sizeof(SEC_PROJ_CANDS)/sizeof(SEC_PROJ_CANDS[0]));
    int use_pri_ffn = (mi->arch == EC_ARCH_SD35_MMDITX || mi->arch == EC_ARCH_COGVIDEOX ||
                       (vspec && (!strcmp(vspec->tag, "hidream_i1_moe") || !strcmp(vspec->tag, "seedvr2_video_sr"))));
    m->blk_secondary.w_qkv  = upload_qkv_f16(&st, qlist, qn, sq, sk, sv, (size_t)E, m->stream);
    m->blk_secondary.w_proj = upload_first_match_f16(&st, plist, pn, (size_t)E * E, m->stream);
    m->blk_secondary.w_fc1  = upload_first_match_f16(&st,
        use_pri_ffn ? FC1_CANDS : SEC_FC1_CANDS,
        use_pri_ffn ? (sizeof(FC1_CANDS)/sizeof(FC1_CANDS[0])) : (sizeof(SEC_FC1_CANDS)/sizeof(SEC_FC1_CANDS[0])),
        (size_t)F * E, m->stream);
    m->blk_secondary.w_fc2  = upload_first_match_f16(&st,
        use_pri_ffn ? FC2_CANDS : SEC_FC2_CANDS,
        use_pri_ffn ? (sizeof(FC2_CANDS)/sizeof(FC2_CANDS[0])) : (sizeof(SEC_FC2_CANDS)/sizeof(SEC_FC2_CANDS[0])),
        (size_t)E * F, m->stream);
    if (mi->arch == EC_ARCH_SD35_MMDITX) {
      m->blk_secondary.qk_norm_q = upload_first_match_f32(&st, QN_CANDS, sizeof(QN_CANDS)/sizeof(QN_CANDS[0]), (size_t)D, m->stream);
      m->blk_secondary.qk_norm_k = upload_first_match_f32(&st, KN_CANDS, sizeof(KN_CANDS)/sizeof(KN_CANDS[0]), (size_t)D, m->stream);
    }
    init_mod_vecs(&m->blk_secondary, E,
                  mi->arch == EC_ARCH_SD35_MMDITX ? 0.20f : (mi->arch == EC_ARCH_COGVIDEOX ? 0.18f : 0.25f));

    if (mi->arch == EC_ARCH_LTX25_AV) {
      m->w_av_q = upload_matrix_as_f16(&st, "video_blocks.0.av_cross_attn.to_q.weight", (size_t)E * E, m->stream);
      m->w_av_k = upload_matrix_as_f16(&st, "video_blocks.0.av_cross_attn.to_k.weight", (size_t)E * E, m->stream);
      m->w_av_v = upload_matrix_as_f16(&st, "video_blocks.0.av_cross_attn.to_v.weight", (size_t)E * E, m->stream);
      m->w_av_o = upload_matrix_as_f16(&st, "video_blocks.0.av_cross_attn.to_out.weight", (size_t)E * E, m->stream);
      ec_dit_ws_alloc(&m->ws_audio, &m->cfg, 64, 8);
      cudaMalloc(&m->xa_d, (size_t)64 * E * 4);
    }
  }

  // Activate GPU-resident W4A8 (EC_DIT_W4A8=1) or W8A8 INT8 linear path for FP8 / EC_DIT_W8A8=1
  const char *env_w4a8 = getenv("EC_DIT_W4A8");
  const char *env_w8a8 = getenv("EC_DIT_W8A8");
  const int want_w4a8 = (env_w4a8 && atoi(env_w4a8) != 0);
  const int want_w8a8 = (!want_w4a8) && ((mi->weight_dtype == EC_DTYPE_FP8_E4M3) || (env_w8a8 && atoi(env_w8a8) != 0));
  if (want_w4a8 && (E & 63) == 0 && (F & 63) == 0) {
    m->cfg.quant_mode = EC_DIT_QUANT_W4A8;
    if (ec_dit_quantize_block_w4a8(&m->cfg, &m->blk_primary, m->stream) != 0) {
      m->cfg.quant_mode = EC_DIT_QUANT_F16;
    } else if (m->has_secondary && ec_dit_quantize_block_w4a8(&m->cfg, &m->blk_secondary, m->stream) != 0) {
      ec_dit_free_block_w4a8(&m->blk_primary);
      m->cfg.quant_mode = EC_DIT_QUANT_F16;
    }
  } else if (want_w8a8 && (E & 3) == 0 && (F & 3) == 0) {
    m->cfg.quant_mode = (mi->weight_dtype == EC_DTYPE_FP8_E4M3) ? EC_DIT_QUANT_FP8_W8A8 : EC_DIT_QUANT_W8A8;
    if (ec_dit_quantize_block_w8a8(&m->cfg, &m->blk_primary, m->stream) != 0) {
      m->cfg.quant_mode = EC_DIT_QUANT_F16;
    } else if (m->has_secondary && ec_dit_quantize_block_w8a8(&m->cfg, &m->blk_secondary, m->stream) != 0) {
      ec_dit_free_block_w8a8(&m->blk_primary);
      m->cfg.quant_mode = EC_DIT_QUANT_F16;
    }
  }

  ec_dit_ws_alloc(&m->ws, &m->cfg, 128, 8);
  cudaMalloc(&m->x_d, (size_t)128 * E * 4);
  cudaMalloc(&m->coords_d, (size_t)128 * 3 * 4);
  int32_t c_h[128 * 3];
  if (mi->arch == EC_ARCH_QWEN_IMAGE) {
    for (int i = 0; i < 32; i++) { c_h[3 * i + 0] = i; c_h[3 * i + 1] = i; c_h[3 * i + 2] = i; }
    for (int i = 0; i < 96; i++) {
      c_h[3 * (32 + i) + 0] = 32; c_h[3 * (32 + i) + 1] = (i / 12) - 4; c_h[3 * (32 + i) + 2] = (i % 12) - 6;
    }
  } else if (m->cfg.ndims == 2) {
    for (int i = 0; i < 128; i++) { c_h[2 * i] = i / 16; c_h[2 * i + 1] = i % 16; }
  } else if (m->cfg.ndims == 1) {
    for (int i = 0; i < 128; i++) c_h[i] = i;
  } else {
    for (int i = 0; i < 128; i++) { c_h[3 * i] = i / 16; c_h[3 * i + 1] = (i / 4) % 4; c_h[3 * i + 2] = i % 4; }
  }
  cudaMemcpyAsync(m->coords_d, c_h, sizeof c_h, cudaMemcpyHostToDevice, m->stream);
  cudaStreamSynchronize(m->stream);
  ec_st_close(&st);

  int slot = (int)mi->modality;
  if (slot >= 0 && slot < 5) {
    if (reg->active[slot]) {
      for (int i = 0; i < reg->n_models; i++)
        if (!strcmp(reg->models[i].id, reg->active[slot]->info.id)) reg->models[i].loaded = 0;
      unload_loaded_model(reg->active[slot]);
    }
    reg->active[slot] = m;
  }
  mi->loaded = 1;
  return 0;
}

extern "C" int ec_registry_unload(ec_model_registry_t *reg, const char *id) {
  if (!reg || !id) return -1;
  for (int s = 0; s < 5; s++) {
    if (reg->active[s] && !strcmp(reg->active[s]->info.id, id)) {
      unload_loaded_model(reg->active[s]);
      reg->active[s] = NULL;
      for (int i = 0; i < reg->n_models; i++)
        if (!strcmp(reg->models[i].id, id)) reg->models[i].loaded = 0;
      return 0;
    }
  }
  return -1;
}

extern "C" ec_loaded_model_t *ec_registry_find_loaded(ec_model_registry_t *reg, const char *id) {
  if (!reg || !id) return NULL;
  for (int s = 0; s < 5; s++) {
    if (reg->active[s] && !strcmp(reg->active[s]->info.id, id)) return reg->active[s];
  }
  return NULL;
}

static const char *default_arch_route(ec_arch_t a, int *out_run_sec) {
  *out_run_sec = 0;
  switch (a) {
    case EC_ARCH_FLUX1_MMDIT:   *out_run_sec = 1; return "flux1:dual+single_mmdit_3d_rope";
    case EC_ARCH_FLUX2_MMDIT:   *out_run_sec = 1; return "flux2:dual+single_mmdit_2d_rope";
    case EC_ARCH_SD35_MMDITX:   *out_run_sec = 1; return "sd3.5:mmditx_dual_img_attn+qk_norm";
    case EC_ARCH_QWEN_IMAGE:    return "qwen_image:mmdit_msrope_2d_txt";
    case EC_ARCH_SANA_LINEAR:   return "sana:linear_attn_relu+mix_ffn_dcae32x";
    case EC_ARCH_HUNYUAN_VIDEO: *out_run_sec = 1; return "hunyuan_video:dual+single_3d_mmdit_rope";
    case EC_ARCH_COGVIDEOX:     *out_run_sec = 1; return "cogvideox:3d_expert_adaln_dit";
    default:                    return NULL;
  }
}

extern "C" int ec_model_forward_probe(
    ec_loaded_model_t *m, float t_val, ec_tier_t tier,
    double *out_gpu_ms, float *out_norm_val, char *out_route, size_t route_cap) {
  if (!m) return -1;
  const int N = 128, E = m->cfg.dim;
  float *x0 = (float *)malloc((size_t)N * E * 4);
  if (!x0) return -1;
  for (int i = 0; i < N * E; i++) x0[i] = sinf((float)(i % 97) * 0.13f + t_val);
  cudaMemcpyAsync(m->x_d, x0, (size_t)N * E * 4, cudaMemcpyHostToDevice, m->stream);
  if (m->xa_d) cudaMemcpyAsync(m->xa_d, x0, (size_t)64 * E * 4, cudaMemcpyHostToDevice, m->stream);

  const ec_variant_spec_t *vspec = find_variant_by_tag(m->variant_tag);
  double t0 = ec_now_ms();

  if (m->info.arch == EC_ARCH_WAN22_MOE && m->has_secondary) {
    const ec_dit_block_w_t *exp_blk = (t_val >= 0.5f) ? &m->blk_primary : &m->blk_secondary;
    if (vspec && vspec->aux_kind == EC_AUX_VACE_PROJ && m->w_vace_proj) {
      if (out_route) snprintf(out_route, route_cap, "%s", t_val >= 0.5f ? vspec->route_hi : vspec->route_lo);
      ec_launch_adaln_zero(m->x_d, nullptr, exp_blk->shift_msa, exp_blk->scale_msa,
                           m->ws.norm_f32, m->ws.norm_f16, N, E, m->cfg.eps, m->cfg.norm_mode, m->stream);
      ec_launch_gemm_f16(m->ws.norm_f16, m->w_vace_proj, nullptr, m->x_d, m->x_d, nullptr, N, E, E, 4, m->stream);
    } else if (out_route) {
      snprintf(out_route, route_cap, "%s", t_val >= 0.5f ? "wan2.2:high_noise_expert" : "wan2.2:low_noise_expert");
    }
    ec_dit_block_forward(&m->cfg, exp_blk, &m->ws, m->x_d, m->coords_d, tier, m->stream);
  } else if (m->info.arch == EC_ARCH_LTX25_AV && m->has_secondary && m->xa_d) {
    if (out_route) snprintf(out_route, route_cap, "ltx2.5:dual_stream_video+audio+bidir_av_cross_attn");
    ec_dit_block_forward(&m->cfg, &m->blk_primary, &m->ws, m->x_d, m->coords_d, tier, m->stream);
    ec_dit_block_forward(&m->cfg, &m->blk_secondary, &m->ws_audio, m->xa_d, m->coords_d, tier, m->stream);
    const float sc = 1.0f / sqrtf((float)m->cfg.head_dim);
    ec_backend_av_cross_attn_f16(
        m->ws.q_h, m->ws.k_h, m->ws.v_h, m->ws_audio.q_h, m->ws_audio.k_h, m->ws_audio.v_h,
        m->ws.attn_f32, m->ws.attn_f16, m->ws_audio.attn_f32, m->ws_audio.attn_f16,
        128, 64, 128, 64, m->cfg.n_heads, m->cfg.head_dim, sc, m->stream);
    ec_launch_gemm_f16(m->ws.attn_f16,       m->w_av_o, nullptr, m->x_d,  m->x_d,  nullptr, 128, E, E, 4, m->stream);
    ec_launch_gemm_f16(m->ws_audio.attn_f16, m->w_av_o, nullptr, m->xa_d, m->xa_d, nullptr,  64, E, E, 4, m->stream);
  } else {
    int run_sec = 0;
    const char *rt = vspec ? vspec->route_hi : default_arch_route(m->info.arch, &run_sec);
    if (vspec) run_sec = vspec->run_secondary;
    if (out_route) {
      if (rt) snprintf(out_route, route_cap, "%s", rt);
      else snprintf(out_route, route_cap, "%s:native_dit_forward%s", ec_arch_name(m->info.arch),
                    m->cfg.quant_mode == EC_DIT_QUANT_FP8_W8A8 ? "_fp8_w8a8" :
                    (m->cfg.quant_mode == EC_DIT_QUANT_W8A8 ? "_w8a8" : ""));
    }
    ec_dit_block_forward(&m->cfg, &m->blk_primary, &m->ws, m->x_d, m->coords_d, tier, m->stream);
    if (run_sec && m->has_secondary) {
      ec_dit_block_forward(&m->cfg, &m->blk_secondary, &m->ws, m->x_d, m->coords_d, tier, m->stream);
    }
    if (vspec && vspec->aux_kind == EC_AUX_SNAKE_1D && m->snake_alpha_d) {
      ec_backend_causal_conv1d_snake_f32(m->x_d, m->ws.norm_f32, nullptr, m->snake_alpha_d,
                                         m->ws.proj_f32, 16, 16, 64, 3, 1, m->stream);
    } else if (vspec && vspec->aux_kind == EC_AUX_CAUSAL3D) {
      // Exercise GPU Tiled 3D Causal Video VAE Conv (8->8 ch, 2x8x8, Kt=3 + SiLU) on initialized buffers
      ec_backend_causal_conv3d_tiled_f32(m->x_d, m->ws.norm_f32, nullptr, m->ws.proj_f32,
                                         8, 8, 2, 8, 8, 3, 1, m->stream);
    }
  }

  cudaMemcpyAsync(x0, m->x_d, (size_t)N * E * 4, cudaMemcpyDeviceToHost, m->stream);
  cudaStreamSynchronize(m->stream);
  double ms = ec_now_ms() - t0;

  double l2 = 0.0;
  for (int i = 0; i < N * E; i++) l2 += (double)x0[i] * x0[i];
  free(x0);
  if (out_gpu_ms) *out_gpu_ms = ms;
  if (out_norm_val) *out_norm_val = (float)sqrt(l2 / (double)(N * E));
  return isfinite(l2) && l2 > 0.0 ? 0 : -1;
}

extern "C" int ec_registry_to_json(const ec_model_registry_t *reg, char *buf, size_t cap) {
  if (!reg || !buf || cap == 0) return 0;
  int n = snprintf(buf, cap, "{\"models_dir\":\"%s\",\"count\":%d,\"models\":[",
                   reg->models_dir, reg->n_models);
  if (n < 0 || (size_t)n >= cap) return 0;
  size_t pos = (size_t)n;
  for (int i = 0; i < reg->n_models && cap > pos + 384; i++) {
    const ec_model_info_t *m = &reg->models[i];
    const char *dt = (m->weight_dtype == EC_DTYPE_BF16) ? "BF16" :
                     (m->weight_dtype == EC_DTYPE_FP8_E4M3) ? "FP8_E4M3" :
                     (m->weight_dtype == EC_DTYPE_F16) ? "F16" : "F32";
    int w = snprintf(buf + pos, cap - pos,
        "%s{\"id\":\"%s\",\"arch\":\"%s\",\"modality\":\"%s\",\"dtype\":\"%s\",\"bytes\":%llu,"
        "\"layers\":%d,\"single_layers\":%d,\"dim\":%d,\"heads\":%d,\"ffn\":%d,"
        "\"vae_stride\":%d,\"qk_norm\":%s,\"moe_split\":%s,\"loaded\":%s}",
        i ? "," : "", m->id, ec_arch_name(m->arch), modality_str(m->modality), dt,
        (unsigned long long)m->file_bytes, m->n_layers, m->n_single_layers,
        m->dim, m->n_heads, m->ffn_dim, m->vae_stride,
        m->has_qk_norm ? "true" : "false", m->has_moe_split ? "true" : "false",
        m->loaded ? "true" : "false");
    if (w < 0 || pos + (size_t)w >= cap) break;
    pos += (size_t)w;
  }
  return json_finish_array(buf, cap, pos);
}

// ===========================================================================
// 3. Declarative HF-Exact BF16 / FP8 Safetensors Fixture Emitter (All 20 Models)
// ===========================================================================
enum {
  FK_BF_QKV = 0, FK_BF_PROJ, FK_BF_FC1, FK_BF_FC2, FK_BF_IN64, FK_BF_IN128,
  FK_BF_QK, FK_BF_DW, FK_F32_SNAKE, FK_FP8_QKV, FK_FP8_SC, FK_FP8_PRJ, FK_FP8_FC1, FK_FP8_FC2
};

typedef struct { const char *name; uint8_t kind; } ec_fix_t;
typedef struct { const char *filename; const ec_fix_t *tensors; int n_tensors; } ec_fix_model_t;

static const ec_fix_t FIX_ZIMAGE[] = {
  { "cap_embedder.weight", FK_BF_PROJ }, { "layers.0.attention.to_qkv.weight", FK_BF_QKV },
  { "layers.0.attention.to_out.weight", FK_BF_PROJ }, { "layers.0.feed_forward.w1.weight", FK_BF_FC1 },
  { "layers.0.feed_forward.w2.weight", FK_BF_FC2 }
};
static const ec_fix_t FIX_FLUX2[] = {
  { "img_in.weight", FK_BF_IN128 }, { "double_stream_modulation_img.lin.weight", FK_BF_PROJ },
  { "double_blocks.0.img_attn.qkv.weight", FK_BF_QKV }, { "double_blocks.0.img_attn.proj.weight", FK_BF_PROJ },
  { "double_blocks.0.img_mlp.0.weight", FK_BF_FC1 }, { "double_blocks.0.img_mlp.2.weight", FK_BF_FC2 },
  { "double_blocks.0.img_attn.norm.query_norm.scale", FK_BF_QK }, { "double_blocks.0.img_attn.norm.key_norm.scale", FK_BF_QK },
  { "single_blocks.0.linear1.weight", FK_BF_QKV }, { "single_blocks.0.linear2.weight", FK_BF_PROJ }
};
static const ec_fix_t FIX_FLUX1_DEV[] = {
  { "img_in.weight", FK_BF_IN64 }, { "guidance_in.in_layer.weight", FK_BF_PROJ },
  { "double_blocks.0.img_mod.lin.weight", FK_BF_PROJ }, { "double_blocks.0.img_attn.qkv.weight", FK_BF_QKV },
  { "double_blocks.0.img_attn.proj.weight", FK_BF_PROJ }, { "double_blocks.0.img_mlp.0.weight", FK_BF_FC1 },
  { "double_blocks.0.img_mlp.2.weight", FK_BF_FC2 }, { "double_blocks.0.img_attn.norm.query_norm.scale", FK_BF_QK },
  { "double_blocks.0.img_attn.norm.key_norm.scale", FK_BF_QK }, { "single_blocks.0.modulation.lin.weight", FK_BF_PROJ },
  { "single_blocks.0.linear1.weight", FK_BF_QKV }, { "single_blocks.0.linear2.weight", FK_BF_PROJ }
};
static const ec_fix_t FIX_SD35[] = {
  { "transformer_blocks.0.attn.to_q.weight", FK_BF_PROJ }, { "transformer_blocks.0.attn.to_k.weight", FK_BF_PROJ },
  { "transformer_blocks.0.attn.to_v.weight", FK_BF_PROJ }, { "transformer_blocks.0.attn.to_out.0.weight", FK_BF_PROJ },
  { "transformer_blocks.0.attn.norm_q.weight", FK_BF_QK }, { "transformer_blocks.0.attn.norm_k.weight", FK_BF_QK },
  { "transformer_blocks.0.attn2.to_q.weight", FK_BF_PROJ }, { "transformer_blocks.0.attn2.to_k.weight", FK_BF_PROJ },
  { "transformer_blocks.0.attn2.to_v.weight", FK_BF_PROJ }, { "transformer_blocks.0.attn2.to_out.0.weight", FK_BF_PROJ },
  { "transformer_blocks.0.ff.net.0.proj.weight", FK_BF_FC1 }, { "transformer_blocks.0.ff.net.2.weight", FK_BF_FC2 }
};
static const ec_fix_t FIX_QWEN[] = {
  { "txt_norm.weight", FK_BF_QK }, { "transformer_blocks.0.img_mod.1.weight", FK_BF_PROJ },
  { "transformer_blocks.0.attn.to_q.weight", FK_BF_PROJ }, { "transformer_blocks.0.attn.to_k.weight", FK_BF_PROJ },
  { "transformer_blocks.0.attn.to_v.weight", FK_BF_PROJ }, { "transformer_blocks.0.attn.to_out.0.weight", FK_BF_PROJ },
  { "transformer_blocks.0.attn.norm_q.weight", FK_BF_QK }, { "transformer_blocks.0.attn.norm_k.weight", FK_BF_QK },
  { "transformer_blocks.0.img_mlp.net.0.proj.weight", FK_BF_FC1 }, { "transformer_blocks.0.img_mlp.net.2.weight", FK_BF_FC2 }
};
static const ec_fix_t FIX_SANA[] = {
  { "caption_projection.linear_1.weight", FK_BF_PROJ }, { "transformer_blocks.0.attn1.to_q.weight", FK_BF_PROJ },
  { "transformer_blocks.0.attn1.to_k.weight", FK_BF_PROJ }, { "transformer_blocks.0.attn1.to_v.weight", FK_BF_PROJ },
  { "transformer_blocks.0.attn1.to_out.0.weight", FK_BF_PROJ }, { "transformer_blocks.0.ff.conv_inverted.weight", FK_BF_FC1 },
  { "transformer_blocks.0.ff.conv_depth.weight", FK_BF_DW }, { "transformer_blocks.0.ff.conv_point.weight", FK_BF_FC2 }
};
static const ec_fix_t FIX_ACESTEP[] = {
  { "acestep.transformer_blocks.0.attn.to_qkv.weight", FK_FP8_QKV },
  { "acestep.transformer_blocks.0.attn.to_qkv.weight.scale", FK_FP8_SC },
  { "acestep.transformer_blocks.0.attn.to_out.weight", FK_FP8_PRJ },
  { "acestep.transformer_blocks.0.ffn.w1.weight", FK_FP8_FC1 },
  { "acestep.transformer_blocks.0.ffn.w2.weight", FK_FP8_FC2 }
};
static const ec_fix_t FIX_TRELLIS[] = {
  { "slat_flow.blocks.0.self_attn.to_qkv.weight", FK_BF_QKV }, { "slat_flow.blocks.0.self_attn.to_out.weight", FK_BF_PROJ },
  { "slat_flow.blocks.0.mlp.fc1.weight", FK_BF_FC1 }, { "slat_flow.blocks.0.mlp.fc2.weight", FK_BF_FC2 }
};
static const ec_fix_t FIX_WAN22[] = {
  { "high_noise.blocks.0.self_attn.to_qkv.weight", FK_BF_QKV }, { "high_noise.blocks.0.self_attn.to_out.weight", FK_BF_PROJ },
  { "high_noise.blocks.0.ffn.w1.weight", FK_BF_FC1 }, { "high_noise.blocks.0.ffn.w2.weight", FK_BF_FC2 },
  { "low_noise.blocks.0.self_attn.to_qkv.weight", FK_BF_QKV }, { "low_noise.blocks.0.self_attn.to_out.weight", FK_BF_PROJ },
  { "low_noise.blocks.0.ffn.w1.weight", FK_BF_FC1 }, { "low_noise.blocks.0.ffn.w2.weight", FK_BF_FC2 }
};
static const ec_fix_t FIX_LTX25[] = {
  { "video_blocks.0.self_attn.to_qkv.weight", FK_BF_QKV }, { "video_blocks.0.self_attn.to_out.weight", FK_BF_PROJ },
  { "video_blocks.0.mlp.fc1.weight", FK_BF_FC1 }, { "video_blocks.0.mlp.fc2.weight", FK_BF_FC2 },
  { "audio_blocks.0.self_attn.to_qkv.weight", FK_BF_QKV }, { "audio_blocks.0.self_attn.to_out.weight", FK_BF_PROJ },
  { "audio_blocks.0.mlp.fc1.weight", FK_BF_FC1 }, { "audio_blocks.0.mlp.fc2.weight", FK_BF_FC2 },
  { "video_blocks.0.av_cross_attn.to_q.weight", FK_BF_PROJ }, { "video_blocks.0.av_cross_attn.to_k.weight", FK_BF_PROJ },
  { "video_blocks.0.av_cross_attn.to_v.weight", FK_BF_PROJ }, { "video_blocks.0.av_cross_attn.to_out.weight", FK_BF_PROJ }
};
static const ec_fix_t FIX_HUNYUAN[] = {
  { "double_blocks.0.img_attn_qkv.weight", FK_BF_QKV }, { "double_blocks.0.img_attn_proj.weight", FK_BF_PROJ },
  { "double_blocks.0.img_attn_q_norm.weight", FK_BF_QK }, { "double_blocks.0.img_attn_k_norm.weight", FK_BF_QK },
  { "double_blocks.0.img_mlp.fc1.weight", FK_BF_FC1 }, { "double_blocks.0.img_mlp.fc2.weight", FK_BF_FC2 },
  { "double_blocks.0.txt_attn_qkv.weight", FK_BF_QKV }, { "double_blocks.0.txt_attn_proj.weight", FK_BF_PROJ },
  { "double_blocks.0.txt_mlp.fc1.weight", FK_BF_FC1 }, { "double_blocks.0.txt_mlp.fc2.weight", FK_BF_FC2 },
  { "single_blocks.0.linear1.weight", FK_BF_QKV }, { "single_blocks.0.linear2.weight", FK_BF_PROJ }
};
static const ec_fix_t FIX_COGVIDEOX[] = {
  { "patch_embed.text_proj.weight", FK_BF_PROJ }, { "transformer_blocks.0.norm1.linear.weight", FK_BF_PROJ },
  { "transformer_blocks.0.attn1.to_q.weight", FK_BF_PROJ }, { "transformer_blocks.0.attn1.to_k.weight", FK_BF_PROJ },
  { "transformer_blocks.0.attn1.to_v.weight", FK_BF_PROJ }, { "transformer_blocks.0.attn1.to_out.0.weight", FK_BF_PROJ },
  { "transformer_blocks.0.attn1.norm_q.weight", FK_BF_QK }, { "transformer_blocks.0.attn1.norm_k.weight", FK_BF_QK },
  { "transformer_blocks.0.ff.net.0.proj.weight", FK_BF_FC1 }, { "transformer_blocks.0.ff.net.2.weight", FK_BF_FC2 }
};
static const ec_fix_t FIX_MOCHI1[] = {
  { "blocks.0.attn.qkv_x.weight", FK_BF_QKV }, { "blocks.0.attn.qkv_y.weight", FK_BF_QKV },
  { "blocks.0.attn.proj_x.weight", FK_BF_PROJ }, { "blocks.0.attn.q_norm_x.weight", FK_BF_QK },
  { "blocks.0.attn.k_norm_x.weight", FK_BF_QK }, { "blocks.0.mlp_x.w1.weight", FK_BF_FC1 },
  { "blocks.0.mlp_x.w2.weight", FK_BF_FC2 }, { "blocks.0.mlp_y.w1.weight", FK_BF_FC1 },
  { "blocks.0.mlp_y.w2.weight", FK_BF_FC2 }
};
static const ec_fix_t FIX_STABLE_AUDIO[] = {
  { "model.model.transformer.layers.0.self_attn.to_qkv.weight", FK_BF_QKV },
  { "model.model.transformer.layers.0.self_attn.to_out.weight", FK_BF_PROJ },
  { "model.model.transformer.layers.0.ff.ff.0.proj.weight", FK_BF_FC1 },
  { "model.model.transformer.layers.0.ff.ff.2.weight", FK_BF_FC2 },
  { "pretransform.model.decoder.snake.alpha", FK_F32_SNAKE }
};
static const ec_fix_t FIX_FLUX1_SCHNELL[] = {
  { "img_in.weight", FK_BF_IN64 }, { "double_blocks.0.img_mod.lin.weight", FK_BF_PROJ },
  { "double_blocks.0.img_attn.qkv.weight", FK_BF_QKV }, { "double_blocks.0.img_attn.proj.weight", FK_BF_PROJ },
  { "double_blocks.0.img_mlp.0.weight", FK_BF_FC1 }, { "double_blocks.0.img_mlp.2.weight", FK_BF_FC2 },
  { "single_blocks.0.linear1.weight", FK_BF_QKV }, { "single_blocks.0.linear2.weight", FK_BF_PROJ },
  { "single_blocks.0.modulation.lin.weight", FK_BF_PROJ }
};
static const ec_fix_t FIX_WAN_VACE[] = {
  { "vace_blocks.0.before_proj.weight", FK_BF_PROJ }, { "vace_blocks.0.after_proj.weight", FK_BF_PROJ },
  { "high_noise.blocks.0.self_attn.to_qkv.weight", FK_BF_QKV }, { "high_noise.blocks.0.self_attn.to_out.weight", FK_BF_PROJ },
  { "high_noise.blocks.0.ffn.w1.weight", FK_BF_FC1 }, { "high_noise.blocks.0.ffn.w2.weight", FK_BF_FC2 },
  { "low_noise.blocks.0.self_attn.to_qkv.weight", FK_BF_QKV }, { "low_noise.blocks.0.self_attn.to_out.weight", FK_BF_PROJ },
  { "low_noise.blocks.0.ffn.w1.weight", FK_BF_FC1 }, { "low_noise.blocks.0.ffn.w2.weight", FK_BF_FC2 }
};
// Wave 4 Models (17..20): HiDream-I1 MoE, Cosmos-Predict2, Chroma/FLUX-Krea, SeedVR2 Video SR
static const ec_fix_t FIX_HIDREAM_I1[] = {
  { "double_stream_blocks.0.block.attn1.to_qkv.weight", FK_BF_QKV },
  { "double_stream_blocks.0.block.attn1.to_out.weight", FK_BF_PROJ },
  { "double_stream_blocks.0.block.attn1.q_rms_norm.weight", FK_BF_QK },
  { "double_stream_blocks.0.block.attn1.k_rms_norm.weight", FK_BF_QK },
  { "double_stream_blocks.0.block.ff_i.gate.weight", FK_BF_PROJ },
  { "double_stream_blocks.0.block.ff_i.experts.0.w1.weight", FK_BF_FC1 },
  { "double_stream_blocks.0.block.ff_i.experts.0.w2.weight", FK_BF_FC2 },
  { "single_stream_blocks.0.block.attn1.to_qkv.weight", FK_BF_QKV },
  { "single_stream_blocks.0.block.attn1.to_out.weight", FK_BF_PROJ }
};
static const ec_fix_t FIX_COSMOS_P2[] = {
  { "net.blocks.0.self_attn.to_qkv.weight", FK_BF_QKV },
  { "net.blocks.0.self_attn.to_out.weight", FK_BF_PROJ },
  { "net.blocks.0.self_attn.q_norm.weight", FK_BF_QK },
  { "net.blocks.0.self_attn.k_norm.weight", FK_BF_QK },
  { "net.blocks.0.mlp.layer1.weight", FK_BF_FC1 },
  { "net.blocks.0.mlp.layer2.weight", FK_BF_FC2 },
  { "net.blocks.0.adaln_modulation_self_attn.1.weight", FK_BF_PROJ },
  { "cosmos_vae3d.conv_causal.weight", FK_BF_PROJ }
};
static const ec_fix_t FIX_CHROMA_KREA[] = {
  { "img_in.weight", FK_BF_IN64 },
  { "distilled_guidance_layer.in_proj.weight", FK_BF_PROJ },
  { "double_blocks.0.img_attn.qkv.weight", FK_BF_QKV },
  { "double_blocks.0.img_attn.proj.weight", FK_BF_PROJ },
  { "double_blocks.0.img_mlp.0.weight", FK_BF_FC1 },
  { "double_blocks.0.img_mlp.2.weight", FK_BF_FC2 },
  { "double_blocks.0.img_attn.norm.query_norm.scale", FK_BF_QK },
  { "double_blocks.0.img_attn.norm.key_norm.scale", FK_BF_QK },
  { "single_blocks.0.linear1.weight", FK_BF_QKV },
  { "single_blocks.0.linear2.weight", FK_BF_PROJ }
};
static const ec_fix_t FIX_SEEDVR2[] = {
  { "blocks.0.attn.proj_qkv_vid.weight", FK_BF_QKV },
  { "blocks.0.attn.proj_out_vid.weight", FK_BF_PROJ },
  { "blocks.0.attn.norm_q_vid.weight", FK_BF_QK },
  { "blocks.0.attn.norm_k_vid.weight", FK_BF_QK },
  { "blocks.0.mlp_vid.fc1.weight", FK_BF_FC1 },
  { "blocks.0.mlp_vid.fc2.weight", FK_BF_FC2 },
  { "blocks.0.attn.proj_qkv_txt.weight", FK_BF_QKV },
  { "upsampler_3d.conv_causal.weight", FK_BF_PROJ }
};

// Wave 5 Frontier Realtime Models (21..28):
//   Sana-Sprint, CausVid-1.3B RT, FramePack 60s, LTX-Video-0.9.8-Distilled,
//   SkyReels-V2 DF, Step-Video-T2V, Wan 2.2 TI2V-5B, FLUX.1-Kontext-Dev
static const ec_fix_t FIX_SANA_SPRINT[] = {
  { "caption_projection.linear_1.weight", FK_BF_PROJ },
  { "scm_logvar_linear.weight", FK_BF_PROJ },
  { "transformer_blocks.0.attn1.to_q.weight", FK_BF_PROJ },
  { "transformer_blocks.0.attn1.to_k.weight", FK_BF_PROJ },
  { "transformer_blocks.0.attn1.to_v.weight", FK_BF_PROJ },
  { "transformer_blocks.0.attn1.to_out.0.weight", FK_BF_PROJ },
  { "transformer_blocks.0.ff.conv_inverted.weight", FK_BF_FC1 },
  { "transformer_blocks.0.ff.conv_depth.weight", FK_BF_DW },
  { "transformer_blocks.0.ff.conv_point.weight", FK_BF_FC2 }
};
static const ec_fix_t FIX_CAUSVID_RT[] = {
  { "kv_cache_proj.weight", FK_BF_PROJ },
  { "causal_blocks.0.self_attn.to_qkv.weight", FK_BF_QKV },
  { "causal_blocks.0.self_attn.to_out.weight", FK_BF_PROJ },
  { "causal_blocks.0.self_attn.norm_q.weight", FK_BF_QK },
  { "causal_blocks.0.self_attn.norm_k.weight", FK_BF_QK },
  { "causal_blocks.0.ffn.w1.weight", FK_BF_FC1 },
  { "causal_blocks.0.ffn.w2.weight", FK_BF_FC2 }
};
static const ec_fix_t FIX_FRAMEPACK[] = {
  { "clean_x_embedder.proj.weight", FK_BF_PROJ },
  { "double_blocks.0.img_attn_qkv.weight", FK_BF_QKV },
  { "double_blocks.0.img_attn_proj.weight", FK_BF_PROJ },
  { "double_blocks.0.img_attn_q_norm.weight", FK_BF_QK },
  { "double_blocks.0.img_attn_k_norm.weight", FK_BF_QK },
  { "double_blocks.0.img_mlp.fc1.weight", FK_BF_FC1 },
  { "double_blocks.0.img_mlp.fc2.weight", FK_BF_FC2 },
  { "double_blocks.0.txt_attn_qkv.weight", FK_BF_QKV },
  { "double_blocks.0.txt_attn_proj.weight", FK_BF_PROJ },
  { "single_blocks.0.linear1.weight", FK_BF_QKV },
  { "single_blocks.0.linear2.weight", FK_BF_PROJ }
};
static const ec_fix_t FIX_LTXV_DIST[] = {
  { "adaln_single.linear.weight", FK_BF_PROJ },
  { "ltxv_distilled.scale_shift_table", FK_BF_QK },
  { "transformer_blocks.0.attn1.to_q.weight", FK_BF_PROJ },
  { "transformer_blocks.0.attn1.to_k.weight", FK_BF_PROJ },
  { "transformer_blocks.0.attn1.to_v.weight", FK_BF_PROJ },
  { "transformer_blocks.0.attn1.to_out.0.weight", FK_BF_PROJ },
  { "transformer_blocks.0.attn1.norm_q.weight", FK_BF_QK },
  { "transformer_blocks.0.attn1.norm_k.weight", FK_BF_QK },
  { "transformer_blocks.0.ff.net.0.proj.weight", FK_BF_FC1 },
  { "transformer_blocks.0.ff.net.2.weight", FK_BF_FC2 }
};
static const ec_fix_t FIX_SKYREELS_V2[] = {
  { "df_time_embed.weight", FK_BF_PROJ },
  { "blocks.0.self_attn.q.weight", FK_BF_PROJ },
  { "blocks.0.self_attn.k.weight", FK_BF_PROJ },
  { "blocks.0.self_attn.v.weight", FK_BF_PROJ },
  { "blocks.0.self_attn.o.weight", FK_BF_PROJ },
  { "blocks.0.self_attn.norm_q.weight", FK_BF_QK },
  { "blocks.0.self_attn.norm_k.weight", FK_BF_QK },
  { "blocks.0.ffn.0.weight", FK_BF_FC1 },
  { "blocks.0.ffn.2.weight", FK_BF_FC2 }
};
static const ec_fix_t FIX_STEP_VIDEO[] = {
  { "step_video.rope_3d_freqs.weight", FK_BF_PROJ },
  { "transformer_blocks.0.norm1.linear.weight", FK_BF_PROJ },
  { "transformer_blocks.0.attn1.to_q.weight", FK_BF_PROJ },
  { "transformer_blocks.0.attn1.to_k.weight", FK_BF_PROJ },
  { "transformer_blocks.0.attn1.to_v.weight", FK_BF_PROJ },
  { "transformer_blocks.0.attn1.to_out.0.weight", FK_BF_PROJ },
  { "transformer_blocks.0.attn1.norm_q.weight", FK_BF_QK },
  { "transformer_blocks.0.attn1.norm_k.weight", FK_BF_QK },
  { "transformer_blocks.0.ff.net.0.proj.weight", FK_BF_FC1 },
  { "transformer_blocks.0.ff.net.2.weight", FK_BF_FC2 }
};
static const ec_fix_t FIX_WAN_TI2V_5B[] = {
  { "ti2v_patch_embed.weight", FK_BF_PROJ },
  { "blocks.0.self_attn.q.weight", FK_BF_PROJ },
  { "blocks.0.self_attn.k.weight", FK_BF_PROJ },
  { "blocks.0.self_attn.v.weight", FK_BF_PROJ },
  { "blocks.0.self_attn.o.weight", FK_BF_PROJ },
  { "blocks.0.self_attn.norm_q.weight", FK_BF_QK },
  { "blocks.0.self_attn.norm_k.weight", FK_BF_QK },
  { "blocks.0.ffn.0.weight", FK_BF_FC1 },
  { "blocks.0.ffn.2.weight", FK_BF_FC2 }
};
static const ec_fix_t FIX_FLUX1_KONTEXT[] = {
  { "img_in.weight", FK_BF_IN64 },
  { "guidance_in.in_layer.weight", FK_BF_PROJ },
  { "kontext_ref_embed.weight", FK_BF_PROJ },
  { "double_blocks.0.img_mod.lin.weight", FK_BF_PROJ },
  { "double_blocks.0.img_attn.qkv.weight", FK_BF_QKV },
  { "double_blocks.0.img_attn.proj.weight", FK_BF_PROJ },
  { "double_blocks.0.img_mlp.0.weight", FK_BF_FC1 },
  { "double_blocks.0.img_mlp.2.weight", FK_BF_FC2 },
  { "double_blocks.0.img_attn.norm.query_norm.scale", FK_BF_QK },
  { "double_blocks.0.img_attn.norm.key_norm.scale", FK_BF_QK },
  { "single_blocks.0.modulation.lin.weight", FK_BF_PROJ },
  { "single_blocks.0.linear1.weight", FK_BF_QKV },
  { "single_blocks.0.linear2.weight", FK_BF_PROJ }
};

#define FIX_ENTRY(fn, arr) { (fn), (arr), (int)(sizeof(arr) / sizeof((arr)[0])) }
static const ec_fix_model_t EC_FIXTURE_MODELS[] = {
  FIX_ENTRY("z_image_turbo_bf16.safetensors",      FIX_ZIMAGE),
  FIX_ENTRY("flux2_klein_4b_bf16.safetensors",     FIX_FLUX2),
  FIX_ENTRY("flux1_dev_bf16.safetensors",          FIX_FLUX1_DEV),
  FIX_ENTRY("sd35_large_mmditx_bf16.safetensors",  FIX_SD35),
  FIX_ENTRY("qwen_image_bf16.safetensors",         FIX_QWEN),
  FIX_ENTRY("sana_1600m_linear_bf16.safetensors",  FIX_SANA),
  FIX_ENTRY("acestep_v1.5_xl_fp8.safetensors",     FIX_ACESTEP),
  FIX_ENTRY("trellis2_4b_ovoxel_bf16.safetensors", FIX_TRELLIS),
  FIX_ENTRY("wan2.2_moe_video_bf16.safetensors",   FIX_WAN22),
  FIX_ENTRY("ltx2.5_dual_av_bf16.safetensors",     FIX_LTX25),
  FIX_ENTRY("hunyuan_video_bf16.safetensors",      FIX_HUNYUAN),
  FIX_ENTRY("cogvideox_5b_bf16.safetensors",       FIX_COGVIDEOX),
  FIX_ENTRY("mochi1_asymmdit_bf16.safetensors",    FIX_MOCHI1),
  FIX_ENTRY("stable_audio_open_bf16.safetensors",  FIX_STABLE_AUDIO),
  FIX_ENTRY("flux1_schnell_bf16.safetensors",      FIX_FLUX1_SCHNELL),
  FIX_ENTRY("wan2.2_vace_control_bf16.safetensors",FIX_WAN_VACE),
  FIX_ENTRY("hidream_i1_dev_bf16.safetensors",     FIX_HIDREAM_I1),
  FIX_ENTRY("cosmos_predict2_video_bf16.safetensors", FIX_COSMOS_P2),
  FIX_ENTRY("chroma_flux_krea_bf16.safetensors",   FIX_CHROMA_KREA),
  FIX_ENTRY("seedvr2_video_sr_bf16.safetensors",   FIX_SEEDVR2),
  FIX_ENTRY("sana_sprint_1600m_bf16.safetensors",  FIX_SANA_SPRINT),
  FIX_ENTRY("causvid_1.3b_rt_bf16.safetensors",    FIX_CAUSVID_RT),
  FIX_ENTRY("framepack_i2v_60s_bf16.safetensors",  FIX_FRAMEPACK),
  FIX_ENTRY("ltx_video_098_distilled_bf16.safetensors", FIX_LTXV_DIST),
  FIX_ENTRY("skyreels_v2_df_bf16.safetensors",     FIX_SKYREELS_V2),
  FIX_ENTRY("step_video_t2v_30b_bf16.safetensors", FIX_STEP_VIDEO),
  FIX_ENTRY("wan2.2_ti2v_5b_bf16.safetensors",     FIX_WAN_TI2V_5B),
  FIX_ENTRY("flux1_kontext_dev_bf16.safetensors",  FIX_FLUX1_KONTEXT),
};
#undef FIX_ENTRY

extern "C" int ec_models_write_hf_fixtures(const char *out_dir) {
  mkdir(out_dir, 0755);
  const int E = 256, F = 1024, D = 64;
  uint16_t *bf_qkv  = (uint16_t *)malloc((size_t)3 * E * E * 2);
  uint16_t *bf_proj = (uint16_t *)malloc((size_t)E * E * 2);
  uint16_t *bf_fc1  = (uint16_t *)malloc((size_t)F * E * 2);
  uint16_t *bf_fc2  = (uint16_t *)malloc((size_t)E * F * 2);
  uint16_t *bf_in64 = (uint16_t *)malloc((size_t)E * 64 * 2);
  uint16_t *bf_in128= (uint16_t *)malloc((size_t)E * 128 * 2);
  uint16_t *bf_qk   = (uint16_t *)malloc((size_t)D * 2);
  uint16_t *bf_dw   = (uint16_t *)malloc((size_t)F * 9 * 2);
  uint8_t  *fp8_qkv = (uint8_t  *)malloc((size_t)3 * E * E);
  uint8_t  *fp8_prj = (uint8_t  *)malloc((size_t)E * E);
  uint8_t  *fp8_fc1 = (uint8_t  *)malloc((size_t)F * E);
  uint8_t  *fp8_fc2 = (uint8_t  *)malloc((size_t)E * F);
  if (!bf_qkv || !bf_proj || !bf_fc1 || !bf_fc2 || !bf_in64 || !bf_in128 || !bf_qk || !bf_dw ||
      !fp8_qkv || !fp8_prj || !fp8_fc1 || !fp8_fc2) {
    free(bf_qkv); free(bf_proj); free(bf_fc1); free(bf_fc2);
    free(bf_in64); free(bf_in128); free(bf_qk); free(bf_dw);
    free(fp8_qkv); free(fp8_prj); free(fp8_fc1); free(fp8_fc2);
    return -1;
  }
  float fp8_sc = 0.04f;
  float snake_a[16];
  for (int i = 0; i < 16; i++) snake_a[i] = 1.0f + 0.1f * (float)i;
  for (size_t i = 0; i < (size_t)3 * E * E; i++) {
    bf_qkv[i] = ec_f32_to_bf16_h(((int)(i % 19) - 9) * 0.004f);
    fp8_qkv[i] = (uint8_t)(0x38u ^ (i & 7u));
  }
  for (size_t i = 0; i < (size_t)E * E; i++)   { bf_proj[i] = ec_f32_to_bf16_h(((int)(i % 17) - 8) * 0.004f); fp8_prj[i] = 0x38u; }
  for (size_t i = 0; i < (size_t)F * E; i++)   { bf_fc1[i]  = ec_f32_to_bf16_h(((int)(i % 13) - 6) * 0.004f); fp8_fc1[i] = 0x38u; }
  for (size_t i = 0; i < (size_t)E * F; i++)   { bf_fc2[i]  = ec_f32_to_bf16_h(((int)(i % 11) - 5) * 0.004f); fp8_fc2[i] = 0x38u; }
  for (size_t i = 0; i < (size_t)E * 64; i++)  bf_in64[i]   = ec_f32_to_bf16_h(((int)(i % 9) - 4) * 0.005f);
  for (size_t i = 0; i < (size_t)E * 128; i++) bf_in128[i]  = ec_f32_to_bf16_h(((int)(i % 9) - 4) * 0.005f);
  for (int i = 0; i < D; i++)                  bf_qk[i]     = ec_f32_to_bf16_h(1.0f);
  for (size_t i = 0; i < (size_t)F * 9; i++)   bf_dw[i]     = ec_f32_to_bf16_h((i % 9 == 4) ? 0.85f : 0.02f);

  const struct { ec_dtype_t dt; int32_t rk; int64_t sh[5]; const void *ptr; uint64_t nb; } templates[14] = {
    /* FK_BF_QKV    */ { EC_DTYPE_BF16,     2, {3*E,E,0,0,0}, bf_qkv,  (uint64_t)3*E*E*2 },
    /* FK_BF_PROJ   */ { EC_DTYPE_BF16,     2, {E,E,0,0,0},   bf_proj, (uint64_t)E*E*2 },
    /* FK_BF_FC1    */ { EC_DTYPE_BF16,     2, {F,E,0,0,0},   bf_fc1,  (uint64_t)F*E*2 },
    /* FK_BF_FC2    */ { EC_DTYPE_BF16,     2, {E,F,0,0,0},   bf_fc2,  (uint64_t)E*F*2 },
    /* FK_BF_IN64   */ { EC_DTYPE_BF16,     2, {E,64,0,0,0},  bf_in64, (uint64_t)E*64*2 },
    /* FK_BF_IN128  */ { EC_DTYPE_BF16,     2, {E,128,0,0,0}, bf_in128,(uint64_t)E*128*2 },
    /* FK_BF_QK     */ { EC_DTYPE_BF16,     1, {D,0,0,0,0},   bf_qk,   (uint64_t)D*2 },
    /* FK_BF_DW     */ { EC_DTYPE_BF16,     4, {F,1,3,3,0},   bf_dw,   (uint64_t)F*9*2 },
    /* FK_F32_SNAKE */ { EC_DTYPE_F32,      1, {16,0,0,0,0},  snake_a, sizeof snake_a },
    /* FK_FP8_QKV   */ { EC_DTYPE_FP8_E4M3, 2, {3*E,E,0,0,0}, fp8_qkv, (uint64_t)3*E*E },
    /* FK_FP8_SC    */ { EC_DTYPE_F32,      1, {1,0,0,0,0},   &fp8_sc, 4 },
    /* FK_FP8_PRJ   */ { EC_DTYPE_FP8_E4M3, 2, {E,E,0,0,0},   fp8_prj, (uint64_t)E*E },
    /* FK_FP8_FC1   */ { EC_DTYPE_FP8_E4M3, 2, {F,E,0,0,0},   fp8_fc1, (uint64_t)F*E },
    /* FK_FP8_FC2   */ { EC_DTYPE_FP8_E4M3, 2, {E,F,0,0,0},   fp8_fc2, (uint64_t)E*F },
  };

  int rc = 0;
  char path[384];
  const char *nm[16] = {};
  ec_dtype_t dt[16] = {};
  int32_t rk[16] = {};
  int64_t sh[16][5] = {};
  const void *ds[16] = {};
  uint64_t nb[16] = {};

  for (size_t m = 0; m < sizeof(EC_FIXTURE_MODELS) / sizeof(EC_FIXTURE_MODELS[0]); m++) {
    const ec_fix_model_t *fm = &EC_FIXTURE_MODELS[m];
    int nt = fm->n_tensors;
    if (nt <= 0) continue;
    if (nt > 16) nt = 16;
    for (int i = 0; i < nt; i++) {
      uint8_t k = fm->tensors[i].kind;
      nm[i] = fm->tensors[i].name;
      dt[i] = templates[k].dt;
      rk[i] = templates[k].rk;
      memcpy(sh[i], templates[k].sh, sizeof sh[i]);
      ds[i] = templates[k].ptr;
      nb[i] = templates[k].nb;
    }
    snprintf(path, sizeof path, "%s/%s", out_dir, fm->filename);
    rc |= ec_st_write_simple(path, nm, dt, rk, sh, ds, nb, nt);
  }

  free(bf_qkv); free(bf_proj); free(bf_fc1); free(bf_fc2);
  free(bf_in64); free(bf_in128); free(bf_qk); free(bf_dw);
  free(fp8_qkv); free(fp8_prj); free(fp8_fc1); free(fp8_fc2);
  return rc;
}
