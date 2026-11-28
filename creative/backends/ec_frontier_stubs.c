// ec_frontier_stubs.c — Portable Non-CUDA Stubs for CUDA-Only v18 Frontier Engines
// Compiled on EC_BACKEND_VULKAN and EC_BACKEND_METAL so ec_studio.cu links cleanly
// with zero CUDA runtime dependency while reporting these engines as unavailable.

#include "../ec_idol.h"
#include "../ec_ltx2.h"
#include "../ec_zimage.h"

#include <stdio.h>
#include <string.h>

// --- Z-Image-Turbo 6.15B (CUDA-only) ---
ec_zimage_t *ec_zimage_create(const ec_zimage_paths_t *paths) {
  (void)paths;
  return NULL;
}

void ec_zimage_destroy(ec_zimage_t *zi) {
  (void)zi;
}

int ec_zimage_is_ready(const ec_zimage_t *zi) {
  (void)zi;
  return 0;
}

void ec_zimage_unload_vram(ec_zimage_t *zi) {
  (void)zi;
}

int ec_zimage_generate_rgb(
    ec_zimage_t *zi,
    const ec_zimage_req_t *req,
    uint8_t **out_rgb,
    const char *out_png_path,
    ec_zimage_progress_fn cb, void *cb_ctx,
    ec_zimage_res_t *res) {
  (void)zi; (void)req; (void)out_png_path; (void)cb; (void)cb_ctx;
  if (out_rgb) *out_rgb = NULL;
  if (res) {
    memset(res, 0, sizeof *res);
    snprintf(res->error, sizeof res->error, "z_image engine requires CUDA backend");
  }
  return -1;
}

int ec_zimage_generate_png(
    ec_zimage_t *zi,
    const ec_zimage_req_t *req,
    const char *out_png_path,
    ec_zimage_progress_fn cb, void *cb_ctx,
    ec_zimage_res_t *res) {
  (void)zi; (void)req; (void)out_png_path; (void)cb; (void)cb_ctx;
  if (res) {
    memset(res, 0, sizeof *res);
    snprintf(res->error, sizeof res->error, "z_image engine requires CUDA backend");
  }
  return -1;
}

// --- LTX-2.3 22B Joint A/V (CUDA-only) ---
ec_ltx2_t *ec_ltx2_create(const ec_ltx2_paths_t *paths) {
  (void)paths;
  return NULL;
}

void ec_ltx2_destroy(ec_ltx2_t *eng) {
  (void)eng;
}

int ec_ltx2_is_ready(const ec_ltx2_t *eng) {
  (void)eng;
  return 0;
}

void ec_ltx2_unload_vram(ec_ltx2_t *eng) {
  (void)eng;
}

int ec_ltx2_generate(
    ec_ltx2_t *eng,
    const ec_ltx2_req_t *req,
    const char *out_mp4_path,
    const char *out_wav_path,
    const char *out_keyframe0_png,
    const char *out_last_frame_png,
    ec_ltx2_progress_cb_t cb,
    void *cb_ctx,
    ec_ltx2_stats_t *stats) {
  (void)eng; (void)req; (void)out_mp4_path; (void)out_wav_path;
  (void)out_keyframe0_png; (void)out_last_frame_png; (void)cb; (void)cb_ctx;
  if (stats) memset(stats, 0, sizeof *stats);
  return -1;
}

// --- speridlabs/idol 1M 3DGS (CUDA-only) ---
ec_idol_t *ec_idol_create(const ec_idol_paths_t *paths) {
  (void)paths;
  return NULL;
}

void ec_idol_destroy(ec_idol_t *id) {
  (void)id;
}

int ec_idol_is_ready(const ec_idol_t *id) {
  (void)id;
  return 0;
}

void ec_idol_unload_vram(ec_idol_t *id) {
  (void)id;
}

int ec_idol_generate_splats(
    ec_idol_t *id,
    ec_flux2_t *flux2_vae_host,
    const ec_idol_req_t *req,
    const char *out_ply_path,
    const char *out_glb_preview_path,
    ec_idol_progress_fn cb, void *cb_ctx,
    ec_idol_res_t *res) {
  (void)id; (void)flux2_vae_host; (void)req; (void)out_ply_path;
  (void)out_glb_preview_path; (void)cb; (void)cb_ctx;
  if (res) {
    memset(res, 0, sizeof *res);
    snprintf(res->error, sizeof res->error, "idol 3DGS engine requires CUDA backend");
  }
  return -1;
}
