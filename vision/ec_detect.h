// ec_detect.h — Unified Detection & Dense Vision Paradigms on Shared ec_perception Primitives
// Covers:
//   1. RT-DETR / RF-DETR / D-FINE / DEIM (NMS-free Transformer + on-GPU Top-K + FDR/DFL + Whole-Model Graph)
//   2. Grounding-DINO / OWL-v2 / YOLO-World (open-vocabulary text-grounded detection on shared spine)
//   3. YOLOv11 / YOLOv12 / Pose / OBB (anchor-free CSP-PAN + C3k2 + SPPF + C2PSA/AreaAttn + DFL + Whole-Model Graph)
//   4. Depth Anything V2 / V3 & Depth Pro (shared ViT + DPT RefineNet + metric meters + focal_px / fov_deg)

#pragma once

#include "ec_perception.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
  ec_p_arch_t arch;
  int         img_size;
  int         patch_size;
  int         dim;         // main feature / d_model channel count
  int         num_classes;
  int         num_queries; // DETR family
  int         dec_layers;  // DETR family
  int         reg_max;     // DFL bins (YOLOv11/12, D-FINE)
  int         vocab_size;  // Grounding-DINO / OWL-v2
  int         num_kpts;    // Pose keypoints per detection (17 for YOLOv11-Pose, 0 otherwise)
} ec_detect_cfg_t;

typedef struct {
  ec_p_det_t *dets;
  int         n_dets;
  float      *keypoints;   // optional [n_dets * num_kpts * 3] interleaved (x, y, visibility)
  int         num_kpts;    // > 0 for Pose models (e.g. 17 COCO keypoints), 0 otherwise
  int         out_H, out_W;
  double      elapsed_ms;
} ec_detect_result_t;

typedef struct {
  float  *depth;       // [out_H * out_W] non-negative dense depth map (metric meters when is_metric=1)
  float  *confidence;  // [out_H * out_W] Depth Anything V3 / Depth Pro confidence map (NULL for V2)
  int     out_H, out_W;
  float   min_depth, max_depth;
  int     is_metric;   // 1 for Depth Pro (metric meters), 0 for relative depth (V2/V3)
  float   focal_px;    // predicted camera focal length in pixels (Depth Pro, 0 otherwise)
  float   fov_deg;     // predicted vertical field-of-view in degrees (Depth Pro, 0 otherwise)
  double  elapsed_ms;
} ec_depth_result_t;

typedef struct ec_detect_model ec_detect_model_t;

// Load any supported detector or depth model from .safetensors (auto-detects architecture!)
int  ec_detect_load(ec_p_ctx_t *ctx, const char *safetensors_path, ec_detect_model_t **out_model,
                    char *err, size_t err_cap);
void ec_detect_free(ec_detect_model_t *m);
const ec_detect_cfg_t *ec_detect_get_cfg(const ec_detect_model_t *m);

// Run detection (RT-DETR / RF-DETR / D-FINE / Grounding-DINO / OWL-v2 / YOLOv11 / YOLOv12)
// text_prompts: optional dot-separated phrases for open-vocab models (e.g. "red ball . dog . car")
int  ec_detect_run(
    ec_detect_model_t *m,
    const float *image_chw, int img_H, int img_W,
    const char *text_prompts,
    float score_thresh, float iou_thresh, int max_dets,
    ec_detect_result_t *out_res);
void ec_detect_result_free(ec_detect_result_t *res);

// Run dense monocular depth estimation (Depth Anything V2 / V3)
int  ec_depth_run(
    ec_detect_model_t *m,
    const float *image_chw, int img_H, int img_W,
    ec_depth_result_t *out_res);
void ec_depth_result_free(ec_depth_result_t *res);

// Generate schema-accurate miniature .safetensors fixture for any supported architecture & dtype
int  ec_detect_write_fixture(const char *path, ec_p_arch_t arch, ec_dtype_t weight_dtype);

#ifdef __cplusplus
}
#endif
