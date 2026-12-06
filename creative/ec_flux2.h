// ec_flux2.h — 100% Pure Native Eureka Photoreal FLUX.2-klein-4B Pipeline
// Zero Python, zero cuBLAS, zero ggml, zero stable-diffusion.cpp!
// Runs native Qwen3-4B text encoder (layers 0..26 -> [512, 7680]),
// native FLUX.2-klein-4B MMDiT (5 double + 20 single blocks, 4-step shifted RF, BF16 PTX MMA,
// dynamic finetune checkpoints & stacked LoRAs), and full AutoencoderKLFlux2 2D VAE -> RGB PNG!

#pragma once

#include "ec_lora.h"
#include "ec_types.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
  EC_FLUX_VARIANT_V2_KLEIN   = 0, // FLUX.2-klein-4B (5 double + 20 single, patch=128, txt=7680, SwiGLU)
  EC_FLUX_VARIANT_V1_DEV     = 1, // FLUX.1-dev      (19 double + 38 single, patch=64, txt=4096, guidance_in, GELU)
  EC_FLUX_VARIANT_V1_SCHNELL = 2, // FLUX.1-schnell  (19 double + 38 single, patch=64, txt=4096, guidance-free, GELU)
} ec_flux_variant_t;

typedef struct {
  ec_flux_variant_t variant;
  int               n_double;
  int               n_single;
  int               dim;
  int               n_heads;
  int               head_dim;
  int               ffn_dim;
  int               patch_in_dim;
  int               txt_in_dim;
  int               has_guidance_in;
  int               per_block_mod;
  int               uses_swiglu;
  float             rope_theta;
} ec_flux_arch_cfg_t;

// Inspect a FLUX.1 or FLUX.2 safetensors checkpoint and return its parameterized MMDiT configuration.
int ec_flux_probe_variant(const char *ckpt_path, ec_flux_arch_cfg_t *out_cfg);

typedef struct ec_flux2 ec_flux2_t;

typedef struct {
  char checkpoint_path[512];   // e.g. flux2_klein_4b_bf16.safetensors or custom finetune!
  char vae_path[512];          // e.g. flux2_klein_vae.safetensors
  char text_encoder_path[512]; // e.g. qwen_3_4b.safetensors (can live on /mnt/storage or network drive!)
  char tokenizer_path[512];    // e.g. qwen3_tokenizer.json
} ec_flux2_paths_t;

typedef struct {
  const char           *prompt;
  const char           *neg_prompt;          // optional negative prompt (used when cfg_scale > 1.05)
  uint32_t              seed;
  int                   width;               // multiple of 16 (e.g. 512, 768, 1024)
  int                   height;              // multiple of 16 (e.g. 512, 768, 1024)
  int                   steps;               // 4 default for FLUX.2-klein-4B distilled (1..50)
  float                 cfg_scale;           // 1.0 default (distilled); >1.05 runs pos/neg CFG
  const char           *checkpoint_override; // optional finetune checkpoint path
  const ec_lora_spec_t *loras;
  int                   n_loras;
  // v8 Native Multimodal Image Inputs (VAE Encode -> Img2Img / Inpaint / Outpaint / 2x Tile Upscale)
  const uint8_t        *init_rgb;            // optional RGB24 input image [init_h * init_w * 3]
  int                   init_w;
  int                   init_h;
  const float          *mask_gray;           // optional [init_h * init_w] float mask (1=repaint, 0=keep)
  float                 denoise;             // 0.05..1.0 (default 1.0 for txt2img, 0.72 for img2img)
  int                   tile_upscale;        // 1 -> run 2x overlapping tiled latent detail upscale
  ec_tier_t             tier;                // EC_TIER_FAST (Q8_G64 + SageAttn-I8) or EC_TIER_EXACT (BF16 + FA2 oracle)
  float                 diversity;           // 0.0..1.0 (default 0.0 = 100% deterministic legacy replay)
} ec_flux2_req_t;

typedef struct {
  int    ok;
  int    width;
  int    height;
  int    steps_run;
  int    steps_skipped;
  int    lora_tensors_fused;
  double text_enc_ms;
  double dit_ms;
  double vae_ms;
  double total_ms;
  char   checkpoint_used[256];
  char   error[256];
} ec_flux2_res_t;

typedef int (*ec_flux2_progress_fn)(int step, int total_steps, const char *stage, void *ctx);

ec_flux2_t *ec_flux2_create(const ec_flux2_paths_t *paths);
void        ec_flux2_destroy(ec_flux2_t *fx);
int         ec_flux2_is_ready(const ec_flux2_t *fx);

// Releases resident GPU weights (keeps lightweight mmap & BPE open) so VRAM shares cleanly across engines.
void ec_flux2_unload_vram(ec_flux2_t *fx);

// Generates a real photorealistic RGB image into out_png_path (RFC 2083 PNG).
int ec_flux2_generate_png(
    ec_flux2_t *fx,
    const ec_flux2_req_t *req,
    const char *out_png_path,
    ec_flux2_progress_fn cb, void *cb_ctx,
    ec_flux2_res_t *res);

// Generates photoreal RGB24 buffer (out_rgb allocated via malloc, caller frees) and optionally writes out_png_path.
int ec_flux2_generate_rgb(
    ec_flux2_t *fx,
    const ec_flux2_req_t *req,
    uint8_t **out_rgb,
    const char *out_png_path,
    ec_flux2_progress_fn cb, void *cb_ctx,
    ec_flux2_res_t *res);

// Native AutoencoderKLFlux2 2D VAE Encode -> Decode roundtrip helper (for G-C7 verification!)
int ec_flux2_vae_roundtrip_rgb(
    ec_flux2_t *fx, const uint8_t *in_rgb, int width, int height,
    uint8_t *out_rgb, double *enc_ms, double *dec_ms);

// Native AutoencoderKLFlux2 2D VAE Encoder -> GPU BN-normalized packed latents [H/16 * W/16, 128] F32 (used by Idol 3DGS!)
int ec_flux2_vae_encode_packed_d(
    ec_flux2_t *fx, const uint8_t *in_rgb, int width, int height,
    float *out_packed_latents_d, double *enc_ms);

// Zero-reload GPU BF16 LoRA/QLoRA stack hot-swap (< 8ms delta unfuse/refuse without reloading 7.75 GB DiT!).
int ec_flux2_hot_swap_loras(
    ec_flux2_t *fx, const char *ckpt_override,
    const ec_lora_spec_t *loras, int n_loras,
    double *out_ms, int *out_delta_used);

#ifdef __cplusplus
}
#endif
