// ec_frontier_stubs.c — Portable Non-CUDA Stubs for Remaining CUDA-Only v18 Frontier Engines
// Compiled on EC_BACKEND_VULKAN and EC_BACKEND_METAL so ec_studio.cu links cleanly
// with zero CUDA runtime dependency while reporting these engines as unavailable.
// Note: Z-Image-Turbo 6.15B (ec_zimage.cu) is now natively compiled on Vulkan & Metal!

#include "../ec_idol.h"
#include "../ec_ltx2.h"

#include <stdio.h>
#include <string.h>

// --- LTX-2.3 22B Joint A/V (CUDA-only; Wave 3 portable target) ---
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
