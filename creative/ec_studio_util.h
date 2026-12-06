// ec_studio_util.h — Self-Contained Utility, JSON, String, Path, Timing & GPU-Info Helpers for ec_studio.cu
// Extracted from creative/ec_studio.cu to keep the studio runtime modular and maintainable.

#pragma once

#include "ec_dit_common.cuh"
#include "ec_hal.h"
#include "ec_json.h"
#include "ec_lora.h"
#include "ec_safetensors.h"
#include "ec_storage.h"
#include "ec_studio.h"

#include <limits.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <time.h>
#include <unistd.h>

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

// ===========================================================================
// 1. Timing Helpers
// ===========================================================================
static inline double st_now_ms(void) { return ec_now_ms(); }

static inline double st_elapsed_ms(const struct timespec *ts0, const struct timespec *ts1) {
  return ((double)(ts1->tv_sec - ts0->tv_sec) * 1000.0) +
         ((double)(ts1->tv_nsec - ts0->tv_nsec) / 1e6);
}

// ===========================================================================
// 2. Hashing & Deterministic PRNG Helpers
// ===========================================================================
static inline uint64_t hash_prompt_seed(const char *prompt, uint32_t seed) {
  uint64_t h = 14695981039346656037ULL ^ ((uint64_t)seed * 0x9E3779B97F4A7C15ULL);
  if (prompt) {
    for (const unsigned char *p = (const unsigned char *)prompt; *p; p++) {
      h ^= (uint64_t)*p;
      h *= 1099511628211ULL;
    }
  }
  return h;
}

static inline uint64_t hash_mix_str(uint64_t h, const char *s) {
  if (!s || !s[0]) return h;
  for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
    h ^= (uint64_t)*p;
    h *= 1099511628211ULL;
  }
  return h;
}

static inline uint32_t st_next_artifact_hash32(uint64_t *seq_counter, uint64_t h) {
  uint64_t seq = __sync_add_and_fetch(seq_counter, 1ULL);
  h ^= seq * 0xBF58476D1CE4E5B9ULL;
  h ^= (uint64_t)time(NULL) * 0x94D049BB133111EBULL;
  h ^= h >> 30;
  h *= 0xBF58476D1CE4E5B9ULL;
  h ^= h >> 27;
  return (uint32_t)(h ^ (h >> 32));
}

static inline float prng_next(uint64_t *s) {
  uint64_t x = *s;
  x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
  *s = x;
  uint32_t v = (uint32_t)((x * 2685821657736338717ULL) >> 40);
  return ((float)v / 8388608.0f) - 1.0f;
}

// ===========================================================================
// 3. String, JSON Escaping & Path Resolution Helpers
// ===========================================================================
static inline int ci_substr(const char *hay, const char *needle) {
  if (!hay || !needle || !*needle) return 0;
  size_t nl = strlen(needle);
  for (const char *p = hay; *p; p++) if (strncasecmp(p, needle, nl) == 0) return 1;
  return 0;
}

static inline void st_json_esc(const char *src, char *dst, size_t cap) {
  ec_json_esc(src, dst, cap);
}

static inline void st_str_copy(char *dst, size_t cap, const char *src) {
  if (!dst || cap == 0) return;
  if (!src) { dst[0] = '\0'; return; }
  size_t n = strlen(src);
  if (n >= cap) n = cap - 1;
  memcpy(dst, src, n);
  dst[n] = '\0';
}

static inline void st_artifact_path(char *dst, size_t cap, const char *dir, const char *fmt, ...) {
  if (!dst || cap == 0) return;
  size_t dlen = dir ? strlen(dir) : 0;
  if (dlen + 2 >= cap) { dst[0] = '\0'; return; }
  if (dlen > 0) memcpy(dst, dir, dlen);
  dst[dlen] = '/';
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(dst + dlen + 1, cap - dlen - 1, fmt, ap);
  va_end(ap);
}

static inline const char *flow_bname(const char *p) {
  if (!p || !p[0]) return "";
  const char *s = strrchr(p, '/');
  return s ? s + 1 : p;
}

static inline void st_sanitize_prefix(const char *pre, char *safe_pre, size_t cap, const char *fallback) {
  size_t j = 0;
  if (pre) {
    for (size_t i = 0; pre[i] && j + 1 < cap; i++) {
      char ch = pre[i];
      if ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
          (ch >= '0' && ch <= '9') || ch == '_' || ch == '-') {
        safe_pre[j++] = ch;
      }
    }
  }
  safe_pre[j] = '\0';
  if (!safe_pre[0] && fallback) snprintf(safe_pre, cap, "%s", fallback);
}

static inline const char *st_detect_upload_ext(const char *ext) {
  if (!ext) return "png";
  if (!strcmp(ext, "jpg") || !strcmp(ext, "jpeg")) return "jpg";
  if (!strcmp(ext, "webp")) return "webp";
  if (!strcmp(ext, "wav"))  return "wav";
  if (!strcmp(ext, "mp3"))  return "mp3";
  if (!strcmp(ext, "flac")) return "flac";
  if (!strcmp(ext, "ogg"))  return "ogg";
  return "png";
}

static inline int st_resolve_media_path(const char *artifact_dir, const char *raw, char *out, size_t cap) {
  if (!out || cap == 0) return -1;
  out[0] = '\0';
  if (!artifact_dir || !artifact_dir[0] || !raw || !raw[0]) return -1;
  for (const unsigned char *p = (const unsigned char *)raw; *p; p++) {
    if (*p < 0x20u || *p == '\\') return -1;
  }
  if (strstr(raw, "..")) return -1;
  char cand[PATH_MAX];
  int n = -1;
  if (!strncmp(raw, "/artifacts/", 11)) {
    const char *bn = raw + 11;
    if (!bn[0] || strchr(bn, '/')) return -1;
    n = snprintf(cand, sizeof cand, "%s/%s", artifact_dir, bn);
  } else if (raw[0] == '/') {
    n = snprintf(cand, sizeof cand, "%s", raw);
  } else {
    if (strchr(raw, '/')) return -1;
    n = snprintf(cand, sizeof cand, "%s/%s", artifact_dir, raw);
  }
  if (n <= 0 || (size_t)n >= sizeof cand) return -1;
#ifndef _WIN32
  char real_dir[PATH_MAX], real_cand[PATH_MAX];
  if (!realpath(artifact_dir, real_dir) || !realpath(cand, real_cand)) return -1;
  size_t dlen = strlen(real_dir);
  while (dlen > 1 && real_dir[dlen - 1] == '/') dlen--;
  if (strncmp(real_cand, real_dir, dlen) != 0 || real_cand[dlen] != '/') return -1;
  if (access(real_cand, R_OK) != 0) return -1;
  size_t clen = strlen(real_cand);
  if (clen >= cap) return -1;
  memcpy(out, real_cand, clen + 1);
  return 0;
#else
  size_t dlen = strlen(artifact_dir);
  if (strncmp(cand, artifact_dir, dlen) != 0 || (cand[dlen] != '/' && cand[dlen] != '\\')) return -1;
  if (access(cand, R_OK) != 0) return -1;
  if ((size_t)n >= cap) return -1;
  memcpy(out, cand, (size_t)n + 1);
  return 0;
#endif
}

static inline int st_resolve_lora_stack(
    const ec_storage_vault_t *vault, const ec_studio_lora_t *in, int n_in,
    ec_lora_spec_t out[EC_LORA_MAX_STACK]) {
  int nl = 0;
  for (int i = 0; i < n_in && nl < EC_LORA_MAX_STACK; i++) {
    if (!in[i].path[0]) continue;
    const ec_storage_asset_t *la = ec_storage_find(vault, EC_ASSET_LORA, in[i].path);
    snprintf(out[nl].path, sizeof out[nl].path, "%s", la ? la->path : in[i].path);
    out[nl].strength = in[i].strength;
    nl++;
  }
  return nl;
}

// ===========================================================================
// 4. GPU Device & VRAM Info Helpers
// ===========================================================================
static inline int st_query_gpu_device_info(
    char *gpu_name, size_t name_cap, int *sm_major, int *sm_minor, double *vram_total_gb) {
  cudaDeviceProp prop;
  if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) return -1;
  if (gpu_name && name_cap > 0) st_str_copy(gpu_name, name_cap, prop.name);
  if (sm_major) *sm_major = prop.major;
  if (sm_minor) *sm_minor = prop.minor;
  if (vram_total_gb) *vram_total_gb = (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0);
  return 0;
}

static inline int st_query_vram_free_mb(double *out_free_mb) {
  size_t free_b = 0, tot_b = 0;
  if (cudaMemGetInfo(&free_b, &tot_b) != cudaSuccess) return -1;
  if (out_free_mb) *out_free_mb = (double)free_b / (1024.0 * 1024.0);
  return 0;
}

// ===========================================================================
// 5. Safetensors Checkpoint Family & Recommendation Inspector
// ===========================================================================
static inline int inspect_supported_ckpt(
    const char *path, const char *name,
    const char **out_family, const char **out_mod, const char **out_variant,
    int *out_rec_steps, float *out_rec_cfg, int *out_supports_neg) {
  if (!path || !path[0]) return 0;
  ec_safetensors_t st;
  char err[128] = {0};
  if (ec_st_open(&st, path, err, sizeof err) != 0) return 0;
  int ok = 0;
  const ec_st_entry_t *qkv = ec_st_find(&st, "double_blocks.0.img_attn.qkv.weight");
  const ec_st_entry_t *s19 = ec_st_find(&st, "single_blocks.19.linear1.weight");
  if (qkv && s19 && qkv->rank == 2 && qkv->shape[0] == 9216 && qkv->shape[1] == 3072 &&
      s19->rank == 2 && s19->shape[0] == 27648 && s19->shape[1] == 3072 &&
      (qkv->dtype == EC_DTYPE_BF16 || qkv->dtype == EC_DTYPE_F16 || qkv->dtype == EC_DTYPE_F32)) {
    int is_base = ci_substr(name, "base");
    *out_family = "flux2"; *out_mod = "image";
    *out_variant = is_base ? "base" : "distilled";
    *out_rec_steps = is_base ? 28 : 4;
    *out_rec_cfg = is_base ? 4.0f : 1.0f;
    *out_supports_neg = is_base ? 1 : 0;
    ok = 1;
  } else {
    const ec_st_entry_t *zi_qkv = ec_st_find(&st, "layers.0.attention.qkv.weight");
    const ec_st_entry_t *zi_cap = ec_st_find(&st, "cap_embedder.1.weight");
    if (zi_qkv && zi_cap && zi_qkv->rank == 2 && zi_qkv->shape[0] == 11520 && zi_qkv->shape[1] == 3840) {
      int is_base = ci_substr(name, "base");
      *out_family = "zimage"; *out_mod = "image";
      *out_variant = is_base ? "base" : "turbo";
      *out_rec_steps = is_base ? 30 : 8;
      *out_rec_cfg = is_base ? 4.0f : 1.0f;
      *out_supports_neg = is_base ? 1 : 0;
      ok = 1;
    } else {
      const ec_st_entry_t *as_q = ec_st_find(&st, "decoder.layers.0.self_attn.q_proj.weight");
      if (as_q && as_q->rank == 2 &&
          ((as_q->shape[0] == 2048 && as_q->shape[1] == 2048) ||
           (as_q->shape[0] == 4096 && as_q->shape[1] == 2560))) {
        int is_xl  = (as_q->shape[1] == 2560) ? 1 : 0;
        int is_sft = ci_substr(name, "sft") || (ec_st_find(&st, "null_condition_emb") != NULL && !ci_substr(name, "turbo"));
        *out_family = "acestep"; *out_mod = "music";
        *out_variant = is_xl ? (is_sft ? "xl_sft" : "xl_turbo") : (is_sft ? "sft" : "turbo");
        *out_rec_steps = is_sft ? (is_xl ? 40 : 32) : 8;
        *out_rec_cfg = is_sft ? (is_xl ? 7.0f : 6.5f) : 1.0f;
        *out_supports_neg = 0;
        ok = 1;
      } else if (ec_st_find(&st, "model.diffusion_model.transformer_blocks.47.attn1.to_q.weight") &&
                 ec_st_find(&st, "vocoder.bwe_generator.conv_post.weight")) {
        *out_family = "ltx2"; *out_mod = "video";
        *out_variant = "distilled_av";
        *out_rec_steps = 8;
        *out_rec_cfg = 1.0f;
        *out_supports_neg = 0;
        ok = 1;
      } else if (ec_st_find(&st, "blocks.0.self_attn.q.weight") &&
                 ec_st_find(&st, "patch_embedding.weight")) {
        *out_family = "wan22"; *out_mod = "video";
        *out_variant = "ti2v_5b";
        *out_rec_steps = 30;
        *out_rec_cfg = 4.0f;
        *out_supports_neg = 1;
        ok = 1;
      }
    }
  }
  ec_st_close(&st);
  return ok;
}

// ===========================================================================
// 6. ComfyUI Node Object Info & Workflow Templates JSON Formatters
// ===========================================================================
static inline int st_format_flow_object_info_json(
    const char *ckpt_opts, const char *lora_opts, char *buf, size_t cap) {
  return snprintf(buf, cap,
      "{"
      "\"UNETLoader\":{\"category\":\"loaders\",\"title\":\"Load Diffusion Model\",\"outputs\":[\"MODEL\"],\"inputs\":{\"unet_name\":{\"type\":\"COMBO\",\"options\":%s,\"default\":\"flux2_klein_4b_bf16.safetensors\"}}},"
      "\"CheckpointLoaderSimple\":{\"category\":\"loaders\",\"title\":\"Load Checkpoint\",\"outputs\":[\"MODEL\",\"CLIP\",\"VAE\"],\"inputs\":{\"ckpt_name\":{\"type\":\"COMBO\",\"options\":%s,\"default\":\"flux2_klein_4b_bf16.safetensors\"}}},"
      "\"LoraLoader\":{\"category\":\"loaders\",\"title\":\"Load LoRA / QLoRA (BF16/NF4/FP8/DoRA/LoKr)\",\"outputs\":[\"MODEL\",\"CLIP\"],\"inputs\":{\"model\":{\"type\":\"MODEL\"},\"lora_name\":{\"type\":\"COMBO\",\"options\":%s,\"default\":\"None\"},\"strength_model\":{\"type\":\"FLOAT\",\"default\":0.85,\"min\":-2,\"max\":2,\"step\":0.05}}},"
      "\"QLoRALoader\":{\"category\":\"loaders\",\"title\":\"Load QLoRA / DoRA / LoHa / LoKr\",\"outputs\":[\"MODEL\"],\"inputs\":{\"model\":{\"type\":\"MODEL\"},\"lora_name\":{\"type\":\"COMBO\",\"options\":%s,\"default\":\"None\"},\"strength_model\":{\"type\":\"FLOAT\",\"default\":0.85,\"min\":-2,\"max\":2,\"step\":0.05}}},"
      "\"LoadImage\":{\"category\":\"loaders\",\"title\":\"Load Image\",\"outputs\":[\"IMAGE\"],\"inputs\":{\"image\":{\"type\":\"IMAGE_UPLOAD\",\"default\":\"\"}}},"
      "\"LoadAudio\":{\"category\":\"audio\",\"title\":\"Load Audio (WAV/MP3/FLAC)\",\"outputs\":[\"AUDIO\"],\"inputs\":{\"audio\":{\"type\":\"AUDIO_UPLOAD\",\"default\":\"\"}}},"
      "\"VAEEncode\":{\"category\":\"latent\",\"title\":\"VAE Encode (FLUX.2 Img2Img)\",\"outputs\":[\"LATENT\"],\"inputs\":{\"pixels\":{\"type\":\"IMAGE\"},\"denoise\":{\"type\":\"FLOAT\",\"default\":0.65,\"min\":0.05,\"max\":1.0,\"step\":0.05}}},"
      "\"ImageInpaintMask\":{\"category\":\"latent\",\"title\":\"Image + Inpaint Mask\",\"outputs\":[\"LATENT\"],\"inputs\":{\"image\":{\"type\":\"IMAGE\"},\"mask\":{\"type\":\"IMAGE_UPLOAD\",\"default\":\"\"}}},"
      "\"WanFirstLastFrameToVideo\":{\"category\":\"video\",\"title\":\"Wan 2.2 First + Last Frame (FLF2V)\",\"outputs\":[\"LATENT\"],\"inputs\":{\"start_image\":{\"type\":\"IMAGE\"},\"end_image\":{\"type\":\"IMAGE\"},\"width\":{\"type\":\"INT\",\"default\":832,\"min\":480,\"max\":1280,\"step\":32},\"height\":{\"type\":\"INT\",\"default\":480,\"min\":480,\"max\":1024,\"step\":32},\"length\":{\"type\":\"INT\",\"default\":17,\"min\":17,\"max\":81,\"step\":4},\"camera_motion\":{\"type\":\"COMBO\",\"options\":[\"auto\",\"orbit\",\"dolly_in\",\"pan_left\",\"pan_right\",\"crane_up\",\"fpv\",\"static\"],\"default\":\"auto\"}}},"
      "\"TrellisImageTo3D\":{\"category\":\"3d\",\"title\":\"TRELLIS.2 Direct Photo -> 3D\",\"outputs\":[\"MESH3D\"],\"inputs\":{\"image\":{\"type\":\"IMAGE\"},\"steps\":{\"type\":\"INT\",\"default\":12,\"min\":4,\"max\":30},\"cfg\":{\"type\":\"FLOAT\",\"default\":7.5,\"min\":1,\"max\":12,\"step\":0.5},\"isolate_fg\":{\"type\":\"BOOL\",\"default\":true},\"seed\":{\"type\":\"INT\",\"default\":101},\"full_model\":{\"type\":\"BOOL\",\"default\":true}}},"
      "\"AceStepAudioEncode\":{\"category\":\"audio\",\"title\":\"ACE-Step Oobleck VAE Encode (Cover)\",\"outputs\":[\"LATENT\"],\"inputs\":{\"audio\":{\"type\":\"AUDIO\"},\"audio_mode\":{\"type\":\"COMBO\",\"options\":[\"cover\",\"repaint\",\"extend\"],\"default\":\"cover\"},\"denoise\":{\"type\":\"FLOAT\",\"default\":0.65,\"min\":0.1,\"max\":1.0,\"step\":0.05}}},"
      "\"AceStepRepaint\":{\"category\":\"audio\",\"title\":\"ACE-Step Audio Repaint [t0..t1]\",\"outputs\":[\"LATENT\"],\"inputs\":{\"audio\":{\"type\":\"AUDIO\"},\"start_sec\":{\"type\":\"FLOAT\",\"default\":4.0,\"min\":0,\"max\":115,\"step\":0.5},\"end_sec\":{\"type\":\"FLOAT\",\"default\":8.0,\"min\":0.5,\"max\":120,\"step\":0.5}}},"
      "\"AceStepExtend\":{\"category\":\"audio\",\"title\":\"ACE-Step Song Extender (up to 120s)\",\"outputs\":[\"LATENT\"],\"inputs\":{\"audio\":{\"type\":\"AUDIO\"},\"target_seconds\":{\"type\":\"FLOAT\",\"default\":45.0,\"min\":8,\"max\":120,\"step\":1}}},"
      "\"CLIPTextEncode\":{\"category\":\"conditioning\",\"title\":\"CLIP Text Encode (Prompt)\",\"outputs\":[\"CONDITIONING\"],\"inputs\":{\"clip\":{\"type\":\"CLIP\"},\"text\":{\"type\":\"STRING\",\"multiline\":true,\"default\":\"Candid editorial portrait in a sunlit Kyoto ceramic workshop, 85mm f/1.4, Kodak Portra 400, photorealistic\"}}},"
      "\"ConditioningZeroOut\":{\"category\":\"conditioning\",\"title\":\"Conditioning Zero Out\",\"outputs\":[\"CONDITIONING\"],\"inputs\":{\"conditioning\":{\"type\":\"CONDITIONING\"}}},"
      "\"FluxGuidance\":{\"category\":\"conditioning\",\"title\":\"FLUX Guidance\",\"outputs\":[\"CONDITIONING\"],\"inputs\":{\"conditioning\":{\"type\":\"CONDITIONING\"},\"guidance\":{\"type\":\"FLOAT\",\"default\":3.5,\"min\":1,\"max\":12,\"step\":0.5}}},"
      "\"TextEncodeAceStepAudio\":{\"category\":\"audio\",\"title\":\"ACE-Step 1.5 Tags + Lyrics\",\"outputs\":[\"CONDITIONING\"],\"inputs\":{\"tags\":{\"type\":\"STRING\",\"multiline\":true,\"default\":\"warm upbeat jazz house groove, electric rhodes chords, funky bassline, crisp acoustic percussion\"},\"lyrics\":{\"type\":\"STRING\",\"multiline\":true,\"default\":\"\"},\"bpm\":{\"type\":\"INT\",\"default\":124,\"min\":50,\"max\":220}}},"
      "\"EmptyFlux2LatentImage\":{\"category\":\"latent\",\"title\":\"Empty FLUX.2 Latent\",\"outputs\":[\"LATENT\"],\"inputs\":{\"width\":{\"type\":\"INT\",\"default\":512,\"min\":256,\"max\":1536,\"step\":64},\"height\":{\"type\":\"INT\",\"default\":512,\"min\":256,\"max\":1536,\"step\":64}}},"
      "\"EmptyLatentImage\":{\"category\":\"latent\",\"title\":\"Empty Latent Image\",\"outputs\":[\"LATENT\"],\"inputs\":{\"width\":{\"type\":\"INT\",\"default\":512,\"min\":256,\"max\":1536,\"step\":64},\"height\":{\"type\":\"INT\",\"default\":512,\"min\":256,\"max\":1536,\"step\":64}}},"
      "\"EmptyAceStepLatentAudio\":{\"category\":\"audio\",\"title\":\"Empty ACE-Step Latent Audio\",\"outputs\":[\"LATENT\"],\"inputs\":{\"seconds\":{\"type\":\"FLOAT\",\"default\":10,\"min\":2,\"max\":30,\"step\":1}}},"
      "\"Wan22ImageToVideoLatent\":{\"category\":\"video\",\"title\":\"Wan 2.2 TI2V Latent\",\"outputs\":[\"LATENT\"],\"inputs\":{\"image\":{\"type\":\"IMAGE\"},\"width\":{\"type\":\"INT\",\"default\":832,\"min\":480,\"max\":1280,\"step\":32},\"height\":{\"type\":\"INT\",\"default\":480,\"min\":480,\"max\":1024,\"step\":32},\"length\":{\"type\":\"INT\",\"default\":17,\"min\":17,\"max\":81,\"step\":4}}},"
      "\"KSampler\":{\"category\":\"sampling\",\"title\":\"KSampler (Native CUDA PTX)\",\"outputs\":[\"LATENT\"],\"inputs\":{\"model\":{\"type\":\"MODEL\"},\"positive\":{\"type\":\"CONDITIONING\"},\"negative\":{\"type\":\"CONDITIONING\"},\"latent_image\":{\"type\":\"LATENT\"},\"seed\":{\"type\":\"INT\",\"default\":1042,\"min\":0,\"max\":9999999},\"steps\":{\"type\":\"INT\",\"default\":4,\"min\":1,\"max\":64},\"cfg\":{\"type\":\"FLOAT\",\"default\":1.0,\"min\":1,\"max\":12,\"step\":0.5},\"full_model\":{\"type\":\"BOOL\",\"default\":true}}},"
      "\"VAEDecode\":{\"category\":\"decoders\",\"title\":\"VAE Decode (Image)\",\"outputs\":[\"IMAGE\"],\"inputs\":{\"samples\":{\"type\":\"LATENT\"},\"vae\":{\"type\":\"VAE\"}}},"
      "\"VAEDecodeAudio\":{\"category\":\"audio\",\"title\":\"Oobleck 48kHz Audio Decode\",\"outputs\":[\"AUDIO\"],\"inputs\":{\"samples\":{\"type\":\"LATENT\"}}},"
      "\"ImageColorGrade\":{\"category\":\"image_fx\",\"title\":\"Film Color Grade (Pure C11)\",\"outputs\":[\"IMAGE\"],\"inputs\":{\"image\":{\"type\":\"IMAGE\"},\"contrast\":{\"type\":\"FLOAT\",\"default\":1.08,\"min\":0.4,\"max\":2.0,\"step\":0.02},\"warmth\":{\"type\":\"FLOAT\",\"default\":0.15,\"min\":-1,\"max\":1,\"step\":0.05},\"saturation\":{\"type\":\"FLOAT\",\"default\":1.12,\"min\":0,\"max\":2.0,\"step\":0.05},\"vignette\":{\"type\":\"FLOAT\",\"default\":0.25,\"min\":0,\"max\":1,\"step\":0.05},\"sharpen\":{\"type\":\"FLOAT\",\"default\":0.30,\"min\":0,\"max\":1.5,\"step\":0.05}}},"
      "\"ImageGrayscale\":{\"category\":\"image_fx\",\"title\":\"Monochrome B&W Film\",\"outputs\":[\"IMAGE\"],\"inputs\":{\"image\":{\"type\":\"IMAGE\"},\"contrast\":{\"type\":\"FLOAT\",\"default\":1.18,\"min\":0.5,\"max\":2.0,\"step\":0.02}}},"
      "\"ImageInvert\":{\"category\":\"image_fx\",\"title\":\"Invert Image\",\"outputs\":[\"IMAGE\"],\"inputs\":{\"image\":{\"type\":\"IMAGE\"}}},"
      "\"TRELLIS2ImageTo3D\":{\"category\":\"3d\",\"title\":\"TRELLIS.2 1.3B (Image/Text -> 3D)\",\"outputs\":[\"MESH3D\"],\"inputs\":{\"image\":{\"type\":\"IMAGE\"},\"prompt\":{\"type\":\"STRING\",\"multiline\":true,\"default\":\"sculptural matte-white porcelain teapot with curved spout and warm bamboo handle\"},\"seed\":{\"type\":\"INT\",\"default\":777,\"min\":0,\"max\":9999999},\"full_model\":{\"type\":\"BOOL\",\"default\":true}}},"
      "\"ACEStepMusic\":{\"category\":\"audio\",\"title\":\"ACE-Step 1.5 Direct Music\",\"outputs\":[\"AUDIO\"],\"inputs\":{\"prompt\":{\"type\":\"STRING\",\"multiline\":true,\"default\":\"warm jazz house groove, rhodes chords, funky bass\"},\"bpm\":{\"type\":\"INT\",\"default\":124,\"min\":50,\"max\":220},\"duration_sec\":{\"type\":\"FLOAT\",\"default\":10,\"min\":2,\"max\":30},\"seed\":{\"type\":\"INT\",\"default\":4242},\"full_model\":{\"type\":\"BOOL\",\"default\":true}}},"
      "\"Wan22VideoGen\":{\"category\":\"video\",\"title\":\"Wan 2.2 TI2V-5B Cinema Video\",\"outputs\":[\"VIDEO\"],\"inputs\":{\"image\":{\"type\":\"IMAGE\"},\"audio\":{\"type\":\"AUDIO\"},\"prompt\":{\"type\":\"STRING\",\"multiline\":true,\"default\":\"Aerial drone footage along black basalt sea cliffs in Iceland at golden sunset, 35mm film\"},\"width\":{\"type\":\"INT\",\"default\":832},\"height\":{\"type\":\"INT\",\"default\":480},\"frames\":{\"type\":\"INT\",\"default\":17},\"steps\":{\"type\":\"INT\",\"default\":20},\"seed\":{\"type\":\"INT\",\"default\":42},\"with_audio\":{\"type\":\"BOOL\",\"default\":true},\"full_model\":{\"type\":\"BOOL\",\"default\":true}}},"
      "\"SaveImage\":{\"category\":\"output\",\"title\":\"Save Image (+Embed ComfyUI PNG)\",\"outputs\":[],\"inputs\":{\"images\":{\"type\":\"IMAGE\"},\"filename_prefix\":{\"type\":\"STRING\",\"default\":\"EurekaFlow\"}}},"
      "\"SaveAudio\":{\"category\":\"output\",\"title\":\"Save 48kHz Audio + Stems\",\"outputs\":[],\"inputs\":{\"audio\":{\"type\":\"AUDIO\"}}},"
      "\"Save3D\":{\"category\":\"output\",\"title\":\"Save 3D GLB + 3DGS PLY\",\"outputs\":[],\"inputs\":{\"mesh\":{\"type\":\"MESH3D\"}}},"
      "\"SaveVideo\":{\"category\":\"output\",\"title\":\"Save NVENC H.264 MP4\",\"outputs\":[],\"inputs\":{\"video\":{\"type\":\"VIDEO\"}}},"
      "\"EurekaImageGen\":{\"category\":\"sampling\",\"title\":\"Eureka Photoreal Image\",\"outputs\":[\"IMAGE\"],\"inputs\":{\"prompt\":{\"type\":\"STRING\",\"multiline\":true,\"default\":\"Brutalist concrete architectural pavilion at dawn\"},\"seed\":{\"type\":\"INT\",\"default\":2026},\"width\":{\"type\":\"INT\",\"default\":512},\"height\":{\"type\":\"INT\",\"default\":512},\"full_model\":{\"type\":\"BOOL\",\"default\":false}}},"
      "\"Eureka3DGen\":{\"category\":\"3d\",\"title\":\"Eureka 3D O-Voxel / TRELLIS.2\",\"outputs\":[\"MESH3D\"],\"inputs\":{\"image\":{\"type\":\"IMAGE\"},\"prompt\":{\"type\":\"STRING\",\"multiline\":true,\"default\":\"Sculptural architectural artifact\"},\"seed\":{\"type\":\"INT\",\"default\":2026},\"full_model\":{\"type\":\"BOOL\",\"default\":false}}},"
      "\"EurekaMusicGen\":{\"category\":\"audio\",\"title\":\"Eureka 4-Stem Music\",\"outputs\":[\"AUDIO\"],\"inputs\":{\"prompt\":{\"type\":\"STRING\",\"multiline\":true,\"default\":\"Nordic ambient analog synth soundtrack\"},\"seed\":{\"type\":\"INT\",\"default\":2026},\"bpm\":{\"type\":\"INT\",\"default\":118},\"duration_sec\":{\"type\":\"FLOAT\",\"default\":2},\"full_model\":{\"type\":\"BOOL\",\"default\":false}}},"
      "\"EurekaVideoGen\":{\"category\":\"video\",\"title\":\"Eureka NVENC Cinema Video\",\"outputs\":[\"VIDEO\"],\"inputs\":{\"image\":{\"type\":\"IMAGE\"},\"audio\":{\"type\":\"AUDIO\"},\"prompt\":{\"type\":\"STRING\",\"multiline\":true,\"default\":\"Architectural dawn timelapse\"},\"seed\":{\"type\":\"INT\",\"default\":2026},\"width\":{\"type\":\"INT\",\"default\":320},\"height\":{\"type\":\"INT\",\"default\":180},\"frames\":{\"type\":\"INT\",\"default\":16},\"full_model\":{\"type\":\"BOOL\",\"default\":false}}}"
      "}",
      ckpt_opts, ckpt_opts, lora_opts, lora_opts);
}

static inline int st_format_flow_templates_json(char *buf, size_t cap) {
  return snprintf(buf, cap, "%s",
      "{\"templates\":["
      // ==================== PHOTOREAL IMAGE (6) ====================
      "{\"id\":\"flux2-photoreal-grade\",\"name\":\"FLUX.2-klein-4B + LoRA + Film Color Grade\",\"modality\":\"image\","
      "\"desc\":\"Full native ComfyUI photoreal pipeline with hot-fused LoRA/QLoRA, pure-C11 Film Color Grade (instant Merkle cache hits!), and PNG tEXt workflow embedding.\","
      "\"positions\":{\"1\":[40,40],\"2\":[310,40],\"3\":[40,210],\"4\":[310,270],\"5\":[610,110],\"6\":[900,110],\"7\":[1150,90],\"8\":[1440,110]},"
      "\"workflow\":{"
      "\"1\":{\"class_type\":\"UNETLoader\",\"inputs\":{\"unet_name\":\"flux2_klein_4b_bf16.safetensors\"}},"
      "\"2\":{\"class_type\":\"LoraLoader\",\"inputs\":{\"model\":[\"1\",0],\"lora_name\":\"None\",\"strength_model\":0.85}},"
      "\"3\":{\"class_type\":\"CLIPTextEncode\",\"inputs\":{\"text\":\"Candid editorial portrait of a ceramic artist in a sunlit Kyoto workshop, natural window sidelight, 85mm f/1.4, Kodak Portra 400, photorealistic\"}},"
      "\"4\":{\"class_type\":\"EmptyFlux2LatentImage\",\"inputs\":{\"width\":768,\"height\":1024}},"
      "\"5\":{\"class_type\":\"KSampler\",\"inputs\":{\"model\":[\"2\",0],\"positive\":[\"3\",0],\"latent_image\":[\"4\",0],\"seed\":1042,\"steps\":4,\"cfg\":1.0,\"full_model\":true}},"
      "\"6\":{\"class_type\":\"VAEDecode\",\"inputs\":{\"samples\":[\"5\",0]}},"
      "\"7\":{\"class_type\":\"ImageColorGrade\",\"inputs\":{\"image\":[\"6\",0],\"contrast\":1.08,\"warmth\":0.12,\"saturation\":1.10,\"vignette\":0.20,\"sharpen\":0.25}},"
      "\"8\":{\"class_type\":\"SaveImage\",\"inputs\":{\"images\":[\"7\",0],\"filename_prefix\":\"Flux2Studio\"}}"
      "}},"
      "{\"id\":\"flux2-img2img-restyle\",\"name\":\"FLUX.2 Photo-to-Photo Img2Img Restyle\",\"modality\":\"image\","
      "\"desc\":\"Load any photograph, encode through native AutoencoderKLFlux2 VAE Encoder, and re-render style & lighting with adjustable denoise strength.\","
      "\"positions\":{\"1\":[40,40],\"2\":[40,210],\"3\":[340,210],\"4\":[340,40],\"5\":[660,110],\"6\":[950,110],\"7\":[1210,110]},"
      "\"workflow\":{"
      "\"1\":{\"class_type\":\"UNETLoader\",\"inputs\":{\"unet_name\":\"flux2_klein_4b_bf16.safetensors\"}},"
      "\"2\":{\"class_type\":\"LoadImage\",\"inputs\":{\"image\":\"\"}},"
      "\"3\":{\"class_type\":\"VAEEncode\",\"inputs\":{\"pixels\":[\"2\",0],\"denoise\":0.65}},"
      "\"4\":{\"class_type\":\"CLIPTextEncode\",\"inputs\":{\"text\":\"Transformed into golden-hour 35mm Leica cinema still with warm sun flare and Kodak Portra 400 grain, photorealistic\"}},"
      "\"5\":{\"class_type\":\"KSampler\",\"inputs\":{\"model\":[\"1\",0],\"positive\":[\"4\",0],\"latent_image\":[\"3\",0],\"seed\":2042,\"steps\":6,\"cfg\":1.0,\"denoise\":0.65,\"full_model\":true}},"
      "\"6\":{\"class_type\":\"VAEDecode\",\"inputs\":{\"samples\":[\"5\",0]}},"
      "\"7\":{\"class_type\":\"SaveImage\",\"inputs\":{\"images\":[\"6\",0],\"filename_prefix\":\"Flux2Img2Img\"}}"
      "}},"
      "{\"id\":\"flux2-masked-inpaint\",\"name\":\"FLUX.2 Precision Masked Inpainting\",\"modality\":\"image\","
      "\"desc\":\"Paint a mask region over any photo and selectively repaint only the masked area via exact flow-matching latent projection.\","
      "\"positions\":{\"1\":[40,40],\"2\":[40,210],\"3\":[340,210],\"4\":[340,40],\"5\":[660,110],\"6\":[960,110]},"
      "\"workflow\":{"
      "\"1\":{\"class_type\":\"UNETLoader\",\"inputs\":{\"unet_name\":\"flux2_klein_4b_bf16.safetensors\"}},"
      "\"2\":{\"class_type\":\"LoadImage\",\"inputs\":{\"image\":\"\"}},"
      "\"3\":{\"class_type\":\"ImageInpaintMask\",\"inputs\":{\"image\":[\"2\",0],\"mask\":\"\"}},"
      "\"4\":{\"class_type\":\"CLIPTextEncode\",\"inputs\":{\"text\":\"Replace masked region seamlessly with weathered handmade stoneware vase holding wild eucalyptus branches, matching ambient lighting\"}},"
      "\"5\":{\"class_type\":\"KSampler\",\"inputs\":{\"model\":[\"1\",0],\"positive\":[\"4\",0],\"latent_image\":[\"3\",0],\"seed\":3033,\"steps\":6,\"cfg\":1.0,\"denoise\":0.92,\"full_model\":true}},"
      "\"6\":{\"class_type\":\"SaveImage\",\"inputs\":{\"images\":[\"5\",0],\"filename_prefix\":\"Flux2Inpaint\"}}"
      "}},"
      "{\"id\":\"flux2-2x-tile-upscale\",\"name\":\"FLUX.2 2x Latent Detail Tile Upscaler\",\"modality\":\"image\","
      "\"desc\":\"Generates or loads a base frame and runs overlapping 2x tiled VAE-encode + flow-detail refinement for razor-sharp 1536px+ editorial prints.\","
      "\"positions\":{\"1\":[40,40],\"2\":[40,210],\"3\":[340,120],\"4\":[650,120],\"5\":[960,120],\"6\":[1240,120]},"
      "\"workflow\":{"
      "\"1\":{\"class_type\":\"UNETLoader\",\"inputs\":{\"unet_name\":\"flux2_klein_4b_bf16.safetensors\"}},"
      "\"2\":{\"class_type\":\"CLIPTextEncode\",\"inputs\":{\"text\":\"Commercial macro photograph of a brushed titanium mechanical chronograph on dark wet slate, strip softbox lighting, Canon R5 100mm macro\"}},"
      "\"3\":{\"class_type\":\"EmptyFlux2LatentImage\",\"inputs\":{\"width\":512,\"height\":512}},"
      "\"4\":{\"class_type\":\"KSampler\",\"inputs\":{\"model\":[\"1\",0],\"positive\":[\"2\",0],\"latent_image\":[\"3\",0],\"seed\":777,\"steps\":4,\"tile_upscale\":true,\"full_model\":true}},"
      "\"5\":{\"class_type\":\"ImageColorGrade\",\"inputs\":{\"image\":[\"4\",0],\"contrast\":1.05,\"sharpen\":0.30}},"
      "\"6\":{\"class_type\":\"SaveImage\",\"inputs\":{\"images\":[\"5\",0],\"filename_prefix\":\"Flux2Upscale2x\"}}"
      "}},"
      "{\"id\":\"flux2-monochrome-darkroom\",\"name\":\"Leica Monochrom Silver Gelatin Darkroom\",\"modality\":\"image\","
      "\"desc\":\"High-contrast documentary street photography pipeline with native C11 monochrome silver-gelatin darkroom finishing.\","
      "\"positions\":{\"1\":[40,40],\"2\":[40,210],\"3\":[340,240],\"4\":[640,120],\"5\":[940,120],\"6\":[1220,120]},"
      "\"workflow\":{"
      "\"1\":{\"class_type\":\"UNETLoader\",\"inputs\":{\"unet_name\":\"flux2_klein_4b_bf16.safetensors\"}},"
      "\"2\":{\"class_type\":\"CLIPTextEncode\",\"inputs\":{\"text\":\"Street documentary photograph of a jazz saxophonist under a rainy Paris cafe awning at twilight, Leica M11 50mm Summilux f/1.4, Ilford HP5 film grain\"}},"
      "\"3\":{\"class_type\":\"EmptyFlux2LatentImage\",\"inputs\":{\"width\":1024,\"height\":768}},"
      "\"4\":{\"class_type\":\"KSampler\",\"inputs\":{\"model\":[\"1\",0],\"positive\":[\"2\",0],\"latent_image\":[\"3\",0],\"seed\":314,\"steps\":4,\"full_model\":true}},"
      "\"5\":{\"class_type\":\"ImageGrayscale\",\"inputs\":{\"image\":[\"4\",0],\"contrast\":1.22}},"
      "\"6\":{\"class_type\":\"SaveImage\",\"inputs\":{\"images\":[\"5\",0],\"filename_prefix\":\"LeicaMono\"}}"
      "}},"
      "{\"id\":\"flux2-qlora-style-stack\",\"name\":\"FLUX.2 Multi-LoRA / QLoRA NF4 Style Stack\",\"modality\":\"image\","
      "\"desc\":\"Hot-fuses chained LoRA / QLoRA NF4 / DoRA / LoKr adapters on GPU into BF16 DiT weights with zero Python or PEFT overhead.\","
      "\"positions\":{\"1\":[40,40],\"2\":[310,40],\"3\":[40,210],\"4\":[310,270],\"5\":[610,110],\"6\":[910,110]},"
      "\"workflow\":{"
      "\"1\":{\"class_type\":\"UNETLoader\",\"inputs\":{\"unet_name\":\"flux2_klein_4b_bf16.safetensors\"}},"
      "\"2\":{\"class_type\":\"QLoRALoader\",\"inputs\":{\"model\":[\"1\",0],\"lora_name\":\"None\",\"strength_model\":0.85}},"
      "\"3\":{\"class_type\":\"CLIPTextEncode\",\"inputs\":{\"text\":\"Anamorphic 65mm film still of a lone astronaut walking across an obsidian volcanic plain under two crescent moons, ARRI Alexa 65\"}},"
      "\"4\":{\"class_type\":\"EmptyFlux2LatentImage\",\"inputs\":{\"width\":1024,\"height\":576}},"
      "\"5\":{\"class_type\":\"KSampler\",\"inputs\":{\"model\":[\"2\",0],\"positive\":[\"3\",0],\"latent_image\":[\"4\",0],\"seed\":2049,\"steps\":4,\"full_model\":true}},"
      "\"6\":{\"class_type\":\"SaveImage\",\"inputs\":{\"images\":[\"5\",0],\"filename_prefix\":\"Flux2QLoRA\"}}"
      "}},"
      // ==================== CINEMA VIDEO (6) ====================
      "{\"id\":\"wan22-cinema-av\",\"name\":\"Wan 2.2 TI2V-5B Cinema Video + Synced Audio\",\"modality\":\"video\","
      "\"desc\":\"30-block 3D RoPE Wan 2.2 TI2V-5B with isolated positive/negative prompts, 832x480x17f latent, and hardware NVENC H.264 + 48 kHz AAC mux.\","
      "\"positions\":{\"1\":[40,40],\"2\":[40,190],\"3\":[40,390],\"4\":[370,320],\"5\":[680,140],\"6\":[990,140]},"
      "\"workflow\":{"
      "\"1\":{\"class_type\":\"UNETLoader\",\"inputs\":{\"unet_name\":\"wan2.2_ti2v_5b_fp16.safetensors\"}},"
      "\"2\":{\"class_type\":\"CLIPTextEncode\",\"inputs\":{\"text\":\"Aerial drone footage flying slowly along dramatic black volcanic basalt sea cliffs in Iceland at golden sunset, turquoise ocean waves, cinematic 35mm film\"}},"
      "\"3\":{\"class_type\":\"CLIPTextEncode\",\"inputs\":{\"text\":\"blurry, static, overexposed, distorted, watermark, low quality\"}},"
      "\"4\":{\"class_type\":\"Wan22ImageToVideoLatent\",\"inputs\":{\"width\":832,\"height\":480,\"length\":17}},"
      "\"5\":{\"class_type\":\"KSampler\",\"inputs\":{\"model\":[\"1\",0],\"positive\":[\"2\",0],\"negative\":[\"3\",0],\"latent_image\":[\"4\",0],\"seed\":42,\"steps\":20,\"cfg\":5.0,\"full_model\":true}},"
      "\"6\":{\"class_type\":\"SaveVideo\",\"inputs\":{\"video\":[\"5\",0]}}"
      "}},"
      "{\"id\":\"wan22-start-frame-i2v\",\"name\":\"Wan 2.2 Start-Frame Image-to-Video (I2V)\",\"modality\":\"video\","
      "\"desc\":\"Animate any uploaded photo or FLUX.2 hero still by encoding Frame 0 via native Causal 3D VAE and anchoring the opening frame cleanly.\","
      "\"positions\":{\"1\":[40,40],\"2\":[40,210],\"3\":[340,210],\"4\":[340,40],\"5\":[680,120],\"6\":[990,120]},"
      "\"workflow\":{"
      "\"1\":{\"class_type\":\"UNETLoader\",\"inputs\":{\"unet_name\":\"wan2.2_ti2v_5b_fp16.safetensors\"}},"
      "\"2\":{\"class_type\":\"LoadImage\",\"inputs\":{\"image\":\"\"}},"
      "\"3\":{\"class_type\":\"Wan22ImageToVideoLatent\",\"inputs\":{\"image\":[\"2\",0],\"width\":832,\"height\":480,\"length\":17,\"camera_motion\":\"dolly_in\"}},"
      "\"4\":{\"class_type\":\"CLIPTextEncode\",\"inputs\":{\"text\":\"Gentle atmospheric motion, soft breeze and shifting natural cinema light, smooth camera dolly-in, 35mm film\"}},"
      "\"5\":{\"class_type\":\"KSampler\",\"inputs\":{\"model\":[\"1\",0],\"positive\":[\"4\",0],\"latent_image\":[\"3\",0],\"seed\":808,\"steps\":20,\"cfg\":5.0,\"full_model\":true}},"
      "\"6\":{\"class_type\":\"SaveVideo\",\"inputs\":{\"video\":[\"5\",0]}}"
      "}},"
      "{\"id\":\"wan22-first-last-frame\",\"name\":\"Wan 2.2 First + Last Frame Keyframe Bridge (FLF2V)\",\"modality\":\"video\","
      "\"desc\":\"Pin BOTH Start Frame and End Frame in Wan 2.2 Causal 3D latent space to synthesize seamless transitions, camera orbits, or morph shots.\","
      "\"positions\":{\"1\":[40,40],\"2\":[40,190],\"3\":[40,360],\"4\":[360,240],\"5\":[690,140],\"6\":[1000,140]},"
      "\"workflow\":{"
      "\"1\":{\"class_type\":\"UNETLoader\",\"inputs\":{\"unet_name\":\"wan2.2_ti2v_5b_fp16.safetensors\"}},"
      "\"2\":{\"class_type\":\"LoadImage\",\"inputs\":{\"image\":\"\"}},"
      "\"3\":{\"class_type\":\"LoadImage\",\"inputs\":{\"image\":\"\"}},"
      "\"4\":{\"class_type\":\"WanFirstLastFrameToVideo\",\"inputs\":{\"start_image\":[\"2\",0],\"end_image\":[\"3\",0],\"width\":832,\"height\":480,\"length\":17,\"camera_motion\":\"orbit\"}},"
      "\"5\":{\"class_type\":\"KSampler\",\"inputs\":{\"model\":[\"1\",0],\"latent_image\":[\"4\",0],\"prompt\":\"Seamless continuous camera glide transitioning fluidly from start frame to closing frame, 35mm cinema\",\"seed\":515,\"steps\":20,\"cfg\":5.0,\"full_model\":true}},"
      "\"6\":{\"class_type\":\"SaveVideo\",\"inputs\":{\"video\":[\"5\",0]}}"
      "}},"
      "{\"id\":\"wan22-seamless-loop\",\"name\":\"Wan 2.2 Seamless Infinite Loop (Cinemagraph)\",\"modality\":\"video\","
      "\"desc\":\"Locks Start Frame == End Frame on a 1:1 canvas for hypnotic infinitely-looping ambient backdrops and product cinemagraphs.\","
      "\"positions\":{\"1\":[40,40],\"2\":[40,210],\"3\":[350,150],\"4\":[670,120],\"5\":[980,120]},"
      "\"workflow\":{"
      "\"1\":{\"class_type\":\"UNETLoader\",\"inputs\":{\"unet_name\":\"wan2.2_ti2v_5b_fp16.safetensors\"}},"
      "\"2\":{\"class_type\":\"LoadImage\",\"inputs\":{\"image\":\"\"}},"
      "\"3\":{\"class_type\":\"WanFirstLastFrameToVideo\",\"inputs\":{\"start_image\":[\"2\",0],\"end_image\":[\"2\",0],\"width\":640,\"height\":640,\"length\":17,\"camera_motion\":\"static\"}},"
      "\"4\":{\"class_type\":\"KSampler\",\"inputs\":{\"model\":[\"1\",0],\"latent_image\":[\"3\",0],\"prompt\":\"Hypnotic seamless loop, gentle ambient light shimmer and curling steam, locked tripod camera\",\"seed\":108,\"steps\":18,\"cfg\":5.0,\"full_model\":true}},"
      "\"5\":{\"class_type\":\"SaveVideo\",\"inputs\":{\"video\":[\"4\",0]}}"
      "}},"
      "{\"id\":\"wan22-vertical-9x16\",\"name\":\"Wan 2.2 Vertical 9:16 Social Reel (480x832)\",\"modality\":\"video\","
      "\"desc\":\"Native vertical 480x832 portrait cinema pipeline with synced ACE-Step 1.5 soundtrack for Reels, Shorts, and fashion stories.\","
      "\"positions\":{\"1\":[40,40],\"2\":[40,210],\"3\":[350,240],\"4\":[670,120],\"5\":[980,120]},"
      "\"workflow\":{"
      "\"1\":{\"class_type\":\"UNETLoader\",\"inputs\":{\"unet_name\":\"wan2.2_ti2v_5b_fp16.safetensors\"}},"
      "\"2\":{\"class_type\":\"CLIPTextEncode\",\"inputs\":{\"text\":\"Vertical 9:16 editorial fashion film of silk trench coat billowing on a sunlit Milan rooftop, slow tracking shot, 35mm cinema\"}},"
      "\"3\":{\"class_type\":\"Wan22ImageToVideoLatent\",\"inputs\":{\"width\":480,\"height\":832,\"length\":17,\"camera_motion\":\"orbit\"}},"
      "\"4\":{\"class_type\":\"KSampler\",\"inputs\":{\"model\":[\"1\",0],\"positive\":[\"2\",0],\"latent_image\":[\"3\",0],\"seed\":916,\"steps\":20,\"cfg\":5.0,\"full_model\":true}},"
      "\"5\":{\"class_type\":\"SaveVideo\",\"inputs\":{\"video\":[\"4\",0]}}"
      "}},"
      "{\"id\":\"flux2-to-wan22-hero\",\"name\":\"FLUX.2 Concept Still -> Wan 2.2 I2V Cinema Shot\",\"modality\":\"video\","
      "\"desc\":\"Two-model director chain: synthesize a crisp FLUX.2 hero still first, then animate it live through Wan 2.2 Causal 3D VAE I2V.\","
      "\"positions\":{\"1\":[40,40],\"2\":[40,210],\"3\":[350,120],\"4\":[660,120],\"5\":[980,120]},"
      "\"workflow\":{"
      "\"1\":{\"class_type\":\"UNETLoader\",\"inputs\":{\"unet_name\":\"flux2_klein_4b_bf16.safetensors\"}},"
      "\"2\":{\"class_type\":\"CLIPTextEncode\",\"inputs\":{\"text\":\"Rain-beaded vintage bronze astrolabe glowing softly by warm candlelight inside a wood-paneled observatory, 35mm cinema\"}},"
      "\"3\":{\"class_type\":\"KSampler\",\"inputs\":{\"model\":[\"1\",0],\"positive\":[\"2\",0],\"width\":832,\"height\":480,\"seed\":303,\"steps\":4,\"full_model\":true}},"
      "\"4\":{\"class_type\":\"Wan22VideoGen\",\"inputs\":{\"image\":[\"3\",0],\"prompt\":\"Slow orbital camera dolly around glowing bronze astrolabe, flickering candlelight reflections\",\"width\":832,\"height\":480,\"frames\":17,\"steps\":18,\"seed\":303,\"with_audio\":true,\"full_model\":true}},"
      "\"5\":{\"class_type\":\"SaveVideo\",\"inputs\":{\"video\":[\"4\",0]}}"
      "}},"
      // ==================== 3D ASSETS (6) ====================
      "{\"id\":\"trellis2-hero-3d\",\"name\":\"FLUX.2 Hero -> TRELLIS.2 1.3B 3D GLB + PLY\",\"modality\":\"3d\","
      "\"desc\":\"Two-stage multimodal graph: FLUX.2 generates a studio concept image, then TRELLIS.2 lifts it to a watertight GLB 2.0 + 3DGS PLY.\","
      "\"positions\":{\"1\":[40,60],\"2\":[40,230],\"3\":[360,120],\"4\":[660,120],\"5\":[960,100],\"6\":[1280,120]},"
      "\"workflow\":{"
      "\"1\":{\"class_type\":\"UNETLoader\",\"inputs\":{\"unet_name\":\"flux2_klein_4b_bf16.safetensors\"}},"
      "\"2\":{\"class_type\":\"CLIPTextEncode\",\"inputs\":{\"text\":\"sculptural matte-white porcelain teapot with curved spout and warm bamboo handle\"}},"
      "\"3\":{\"class_type\":\"EmptyFlux2LatentImage\",\"inputs\":{\"width\":512,\"height\":512}},"
      "\"4\":{\"class_type\":\"KSampler\",\"inputs\":{\"model\":[\"1\",0],\"positive\":[\"2\",0],\"latent_image\":[\"3\",0],\"seed\":777,\"steps\":4,\"full_model\":true}},"
      "\"5\":{\"class_type\":\"TRELLIS2ImageTo3D\",\"inputs\":{\"image\":[\"4\",0],\"prompt\":\"sculptural matte-white porcelain teapot with curved spout and warm bamboo handle\",\"seed\":777,\"full_model\":true}},"
      "\"6\":{\"class_type\":\"Save3D\",\"inputs\":{\"mesh\":[\"5\",0]}}"
      "}},"
      "{\"id\":\"trellis2-direct-photo\",\"name\":\"Direct Photo-to-3D Upload (Skip FLUX.2!)\",\"modality\":\"3d\","
      "\"desc\":\"Upload any product photo directly into DINOv3-ViT-L/16 + TRELLIS.2 1.3B with automatic studio backdrop isolation -> watertight GLB 2.0 + 3DGS PLY.\","
      "\"positions\":{\"1\":[40,120],\"2\":[380,120],\"3\":[740,120]},"
      "\"workflow\":{"
      "\"1\":{\"class_type\":\"LoadImage\",\"inputs\":{\"image\":\"\"}},"
      "\"2\":{\"class_type\":\"TrellisImageTo3D\",\"inputs\":{\"image\":[\"1\",0],\"steps\":12,\"cfg\":7.5,\"isolate_fg\":true,\"seed\":101,\"full_model\":true}},"
      "\"3\":{\"class_type\":\"Save3D\",\"inputs\":{\"mesh\":[\"2\",0]}}"
      "}},"
      "{\"id\":\"trellis2-game-prop-cad\",\"name\":\"Hard-Surface Sci-Fi Game Prop (GLB + PLY)\",\"modality\":\"3d\","
      "\"desc\":\"Clean symmetric hard-surface prop generation tuned for Unity, Unreal Engine 5, and Blender PBR asset pipelines.\","
      "\"positions\":{\"1\":[40,120],\"2\":[420,120]},"
      "\"workflow\":{"
      "\"1\":{\"class_type\":\"TRELLIS2ImageTo3D\",\"inputs\":{\"prompt\":\"hard-surface orbital pilot helmet in weathered titanium and dark amber visor glass, studio product render\",\"seed\":2099,\"steps\":14,\"full_model\":true}},"
      "\"2\":{\"class_type\":\"Save3D\",\"inputs\":{\"mesh\":[\"1\",0]}}"
      "}},"
      "{\"id\":\"trellis2-archviz-furniture\",\"name\":\"ArchViz Mid-Century Furniture 3D Asset\",\"modality\":\"3d\","
      "\"desc\":\"Architectural visualization furniture generator exporting clean glTF 2.0 meshes with auto-sampled PBR base albedo.\","
      "\"positions\":{\"1\":[40,120],\"2\":[420,120]},"
      "\"workflow\":{"
      "\"1\":{\"class_type\":\"TRELLIS2ImageTo3D\",\"inputs\":{\"prompt\":\"Danish mid-century sculpted walnut lounge chair with saddle tan leather cushion, neutral studio turntable\",\"seed\":1958,\"steps\":12,\"full_model\":true}},"
      "\"2\":{\"class_type\":\"Save3D\",\"inputs\":{\"mesh\":[\"1\",0]}}"
      "}},"
      "{\"id\":\"trellis2-fast-ovoxel-draft\",\"name\":\"Fast O-Voxel 3D Concept Draft (< 150ms)\",\"modality\":\"3d\","
      "\"desc\":\"Ultra-fast GPU sparse O-Voxel hash-grid + Surface Nets draft for instant silhouette ideation before committing to full 1.3B flow.\","
      "\"positions\":{\"1\":[40,120],\"2\":[420,120]},"
      "\"workflow\":{"
      "\"1\":{\"class_type\":\"Eureka3DGen\",\"inputs\":{\"prompt\":\"Brutalist concrete architectural sculpture\",\"seed\":2026,\"full_model\":false}},"
      "\"2\":{\"class_type\":\"Save3D\",\"inputs\":{\"mesh\":[\"1\",0]}}"
      "}},"
      "{\"id\":\"director-4-modality\",\"name\":\"4-Modality Director Master Graph (Image+3D+Music+MP4)\",\"modality\":\"3d\","
      "\"desc\":\"All 4 creative modalities linked in one compiled Merkle-cached DAG — tweak any downstream node and upstream nodes hit cache in 0 ms.\","
      "\"positions\":{\"1\":[40,150],\"2\":[360,30],\"3\":[360,270],\"4\":[690,150],\"5\":[980,30],\"6\":[980,270]},"
      "\"workflow\":{"
      "\"1\":{\"class_type\":\"EurekaImageGen\",\"inputs\":{\"prompt\":\"Brutalist concrete architectural pavilion over misty Norwegian fjord at dawn\",\"seed\":2026,\"width\":256,\"height\":256,\"full_model\":false}},"
      "\"2\":{\"class_type\":\"Eureka3DGen\",\"inputs\":{\"image\":[\"1\",0],\"prompt\":\"Brutalist fjord pavilion sculpture\",\"seed\":2026,\"full_model\":false}},"
      "\"3\":{\"class_type\":\"EurekaMusicGen\",\"inputs\":{\"prompt\":\"Nordic ambient analog synth soundtrack\",\"seed\":2026,\"bpm\":118,\"duration_sec\":2.0,\"full_model\":false}},"
      "\"4\":{\"class_type\":\"EurekaVideoGen\",\"inputs\":{\"image\":[\"1\",0],\"audio\":[\"3\",0],\"prompt\":\"Brutalist fjord pavilion dawn timelapse\",\"seed\":2026,\"width\":320,\"height\":180,\"frames\":16,\"full_model\":false}},"
      "\"5\":{\"class_type\":\"Save3D\",\"inputs\":{\"mesh\":[\"2\",0]}},"
      "\"6\":{\"class_type\":\"SaveVideo\",\"inputs\":{\"video\":[\"4\",0]}}"
      "}},"
      // ==================== MUSIC & AUDIO (6) ====================
      "{\"id\":\"acestep-15-8stem-band\",\"name\":\"ACE-Step 1.5 Turbo — 8-Stem Full Band Master\",\"modality\":\"music\","
      "\"desc\":\"24L GQA Sliding-Window DiT + Oobleck 48 kHz stereo decoder exporting 8 complementary stems (Drums, Bass, Vocals, Guitar, Piano, Synth, Strings, FX).\","
      "\"positions\":{\"1\":[40,40],\"2\":[40,210],\"3\":[360,310],\"4\":[660,120],\"5\":[950,120],\"6\":[1210,120]},"
      "\"workflow\":{"
      "\"1\":{\"class_type\":\"CheckpointLoaderSimple\",\"inputs\":{\"ckpt_name\":\"acestep_v15_turbo_bf16.safetensors\"}},"
      "\"2\":{\"class_type\":\"TextEncodeAceStepAudio\",\"inputs\":{\"tags\":\"warm upbeat jazz house groove, electric rhodes chords, funky bassline, crisp acoustic percussion, studio mix\",\"lyrics\":\"\",\"bpm\":124,\"key_scale\":\"D minor\",\"stem_mode\":8}},"
      "\"3\":{\"class_type\":\"EmptyAceStepLatentAudio\",\"inputs\":{\"seconds\":15}},"
      "\"4\":{\"class_type\":\"KSampler\",\"inputs\":{\"model\":[\"1\",0],\"positive\":[\"2\",0],\"latent_image\":[\"3\",0],\"seed\":4242,\"steps\":8,\"cfg\":1.0,\"full_model\":true}},"
      "\"5\":{\"class_type\":\"VAEDecodeAudio\",\"inputs\":{\"samples\":[\"4\",0]}},"
      "\"6\":{\"class_type\":\"SaveAudio\",\"inputs\":{\"audio\":[\"5\",0]}}"
      "}},"
      "{\"id\":\"acestep-15-vocal-2stem\",\"name\":\"ACE-Step 1.5 Vocal Song — 2-Stem (Vocals + Inst)\",\"modality\":\"music\","
      "\"desc\":\"Structured lyric-to-song pipeline with [Verse]/[Chorus] tags and clean 2-stem Vocals + Instrumental separation.\","
      "\"positions\":{\"1\":[40,40],\"2\":[40,210],\"3\":[360,310],\"4\":[660,120],\"5\":[950,120]},"
      "\"workflow\":{"
      "\"1\":{\"class_type\":\"CheckpointLoaderSimple\",\"inputs\":{\"ckpt_name\":\"acestep_v15_turbo_bf16.safetensors\"}},"
      "\"2\":{\"class_type\":\"TextEncodeAceStepAudio\",\"inputs\":{\"tags\":\"shimmering indie dream-pop anthem, airy female vocals, jangly electric guitar, warm analog synths\",\"lyrics\":\"[Verse 1]\\nNeon rain on window glass tonight\\nChasing echoes in the city light\\n[Chorus]\\nHold the skyline till the morning comes\",\"bpm\":118,\"key_scale\":\"A major\",\"vocal_mode\":\"female\",\"stem_mode\":2}},"
      "\"3\":{\"class_type\":\"EmptyAceStepLatentAudio\",\"inputs\":{\"seconds\":20}},"
      "\"4\":{\"class_type\":\"KSampler\",\"inputs\":{\"model\":[\"1\",0],\"positive\":[\"2\",0],\"latent_image\":[\"3\",0],\"seed\":404,\"steps\":8,\"full_model\":true}},"
      "\"5\":{\"class_type\":\"SaveAudio\",\"inputs\":{\"audio\":[\"4\",0]}}"
      "}},"
      "{\"id\":\"acestep-15-audio-cover\",\"name\":\"ACE-Step 1.5 Audio-to-Audio Cover / Remix\",\"modality\":\"music\","
      "\"desc\":\"Upload a reference WAV/MP3 loop, encode via native Oobleck 1D Audio VAE, and transform genre & instrumentation while keeping melody & groove.\","
      "\"positions\":{\"1\":[40,40],\"2\":[40,210],\"3\":[350,210],\"4\":[680,120],\"5\":[980,120]},"
      "\"workflow\":{"
      "\"1\":{\"class_type\":\"LoadAudio\",\"inputs\":{\"audio\":\"\"}},"
      "\"2\":{\"class_type\":\"TextEncodeAceStepAudio\",\"inputs\":{\"tags\":\"lush orchestral jazz arrangement with warm Fender Rhodes, brushed snare, upright bass, vinyl warmth\",\"bpm\":112,\"stem_mode\":8}},"
      "\"3\":{\"class_type\":\"AceStepAudioEncode\",\"inputs\":{\"audio\":[\"1\",0],\"audio_mode\":\"cover\",\"denoise\":0.65}},"
      "\"4\":{\"class_type\":\"ACEStepMusic\",\"inputs\":{\"positive\":[\"2\",0],\"latent_image\":[\"3\",0],\"duration_sec\":15,\"seed\":505,\"full_model\":true}},"
      "\"5\":{\"class_type\":\"SaveAudio\",\"inputs\":{\"audio\":[\"4\",0]}}"
      "}},"
      "{\"id\":\"acestep-15-repaint-section\",\"name\":\"ACE-Step 1.5 Precision Audio Repaint [t0..t1]\",\"modality\":\"music\","
      "\"desc\":\"Keep intro and outro 100% locked while repainting a target time window (e.g. 4s–8s) using native ACE-Step ctx_d mask conditioning.\","
      "\"positions\":{\"1\":[40,40],\"2\":[40,210],\"3\":[360,140],\"4\":[690,140],\"5\":[980,140]},"
      "\"workflow\":{"
      "\"1\":{\"class_type\":\"LoadAudio\",\"inputs\":{\"audio\":\"\"}},"
      "\"2\":{\"class_type\":\"TextEncodeAceStepAudio\",\"inputs\":{\"tags\":\"explosive synth lead solo with crisp drum fill transition\",\"bpm\":124,\"stem_mode\":4}},"
      "\"3\":{\"class_type\":\"AceStepRepaint\",\"inputs\":{\"audio\":[\"1\",0],\"start_sec\":4.0,\"end_sec\":8.0}},"
      "\"4\":{\"class_type\":\"ACEStepMusic\",\"inputs\":{\"positive\":[\"2\",0],\"latent_image\":[\"3\",0],\"duration_sec\":12,\"seed\":606,\"full_model\":true}},"
      "\"5\":{\"class_type\":\"SaveAudio\",\"inputs\":{\"audio\":[\"4\",0]}}"
      "}},"
      "{\"id\":\"acestep-15-extend-track\",\"name\":\"ACE-Step 1.5 Long-Form Song Extender (up to 120s)\",\"modality\":\"music\","
      "\"desc\":\"Lock an existing 10s–30s clip in context latents and seamlessly compose a continuous chorus, bridge, and outro up to 2 minutes.\","
      "\"positions\":{\"1\":[40,40],\"2\":[40,210],\"3\":[360,140],\"4\":[690,140],\"5\":[980,140]},"
      "\"workflow\":{"
      "\"1\":{\"class_type\":\"LoadAudio\",\"inputs\":{\"audio\":\"\"}},"
      "\"2\":{\"class_type\":\"TextEncodeAceStepAudio\",\"inputs\":{\"tags\":\"evolving build into soaring euphoric chorus and warm fadeout outro\",\"bpm\":124,\"stem_mode\":8}},"
      "\"3\":{\"class_type\":\"AceStepExtend\",\"inputs\":{\"audio\":[\"1\",0],\"target_seconds\":45.0}},"
      "\"4\":{\"class_type\":\"ACEStepMusic\",\"inputs\":{\"positive\":[\"2\",0],\"latent_image\":[\"3\",0],\"duration_sec\":45,\"seed\":707,\"full_model\":true}},"
      "\"5\":{\"class_type\":\"SaveAudio\",\"inputs\":{\"audio\":[\"4\",0]}}"
      "}},"
      "{\"id\":\"acestep-15-lokr-master\",\"name\":\"ACE-Step 1.5 + LoKr Mastering Adapter (Full Mix)\",\"modality\":\"music\","
      "\"desc\":\"Clean full-mix 48 kHz studio track with hot-fused Kronecker LoKr / QLoRA adapter support and zero stem split overhead.\","
      "\"positions\":{\"1\":[40,40],\"2\":[310,40],\"3\":[40,210],\"4\":[620,120],\"5\":[940,120]},"
      "\"workflow\":{"
      "\"1\":{\"class_type\":\"CheckpointLoaderSimple\",\"inputs\":{\"ckpt_name\":\"acestep_v15_turbo_bf16.safetensors\"}},"
      "\"2\":{\"class_type\":\"QLoRALoader\",\"inputs\":{\"model\":[\"1\",0],\"lora_name\":\"None\",\"strength_model\":0.85}},"
      "\"3\":{\"class_type\":\"TextEncodeAceStepAudio\",\"inputs\":{\"tags\":\"cinematic Hans Zimmer orchestral trailer, deep resonant cellos, French horns, taiko drums, soaring piano\",\"bpm\":96,\"key_scale\":\"G minor\",\"stem_mode\":0}},"
      "\"4\":{\"class_type\":\"KSampler\",\"inputs\":{\"model\":[\"2\",0],\"positive\":[\"3\",0],\"duration_sec\":20,\"seed\":609,\"steps\":8,\"full_model\":true}},"
      "\"5\":{\"class_type\":\"SaveAudio\",\"inputs\":{\"audio\":[\"4\",0]}}"
      "}}"
      "]}");
}
