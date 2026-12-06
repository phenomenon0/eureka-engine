// ec_perception_cli.c — Lean Unified CLI for Native SAM 3, Detection & Depth Perception
// Zero Python, zero PyTorch, zero ONNX Runtime, zero cuBLAS.

#include "ec_detect.h"
#include "ec_perception.h"
#include "ec_sam3.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void usage(void) {
  fprintf(stderr,
      "Usage: ec-perception-cli <command> [args]\n"
      "Commands:\n"
      "  probe        <model.safetensors>\n"
      "  segment      <model.safetensors> <image> [--text \"...\"] [--out mask.png] [--cpu|--cuda|--vulkan|--metal] [--fast|--exact]\n"
      "  detect       <model.safetensors> <image> [--text \"a . b\"] [--thresh 0.3] [--iou 0.45] [--cpu|--cuda|--vulkan|--metal] [--fast|--exact]\n"
      "  depth        <model.safetensors> <image> [--out depth.png] [--cpu|--cuda|--vulkan|--metal] [--fast|--exact]\n"
      "  gen-fixtures <out_dir>\n");
}

int main(int argc, char **argv) {
  if (argc < 2) { usage(); return 1; }
  const char *cmd = argv[1];

  if (!strcmp(cmd, "probe")) {
    if (argc < 3) { usage(); return 1; }
    ec_safetensors_t st;
    char err[256] = {0};
    if (ec_st_open(&st, argv[2], err, sizeof err) != 0) {
      fprintf(stderr, "error: %s\n", err);
      return 2;
    }
    ec_p_arch_t a = ec_p_probe_safetensors(&st);
    printf("file=%s arch=%s tensors=%u bytes=%zu\n", argv[2], ec_p_arch_name(a), st.n_tensors, st.file_size);
    ec_st_close(&st);
    return 0;
  }

  if (!strcmp(cmd, "gen-fixtures")) {
    if (argc < 3) { usage(); return 1; }
    const char *dir = argv[2];
    char p[512];
    int rc = 0;
    snprintf(p, sizeof p, "%s/sam3_f32.safetensors", dir);    rc |= ec_sam3_write_fixture(p, EC_P_ARCH_SAM3, EC_DTYPE_F32);
    snprintf(p, sizeof p, "%s/sam2_f32.safetensors", dir);    rc |= ec_sam3_write_fixture(p, EC_P_ARCH_SAM2, EC_DTYPE_F32);
    snprintf(p, sizeof p, "%s/rtdetr_f32.safetensors", dir);  rc |= ec_detect_write_fixture(p, EC_P_ARCH_RTDETR, EC_DTYPE_F32);
    snprintf(p, sizeof p, "%s/rfdetr_f32.safetensors", dir);  rc |= ec_detect_write_fixture(p, EC_P_ARCH_RFDETR, EC_DTYPE_F32);
    snprintf(p, sizeof p, "%s/dfine_f32.safetensors", dir);      rc |= ec_detect_write_fixture(p, EC_P_ARCH_DFINE, EC_DTYPE_F32);
    snprintf(p, sizeof p, "%s/deim_f32.safetensors", dir);       rc |= ec_detect_write_fixture(p, EC_P_ARCH_DEIM, EC_DTYPE_F32);
    snprintf(p, sizeof p, "%s/gdino_f32.safetensors", dir);      rc |= ec_detect_write_fixture(p, EC_P_ARCH_GROUNDING_DINO, EC_DTYPE_F32);
    snprintf(p, sizeof p, "%s/owlv2_f32.safetensors", dir);      rc |= ec_detect_write_fixture(p, EC_P_ARCH_OWLV2, EC_DTYPE_F32);
    snprintf(p, sizeof p, "%s/yolo11_f32.safetensors", dir);     rc |= ec_detect_write_fixture(p, EC_P_ARCH_YOLOV11, EC_DTYPE_F32);
    snprintf(p, sizeof p, "%s/yolo12_f32.safetensors", dir);     rc |= ec_detect_write_fixture(p, EC_P_ARCH_YOLOV12, EC_DTYPE_F32);
    snprintf(p, sizeof p, "%s/yolo_world_f32.safetensors", dir); rc |= ec_detect_write_fixture(p, EC_P_ARCH_YOLO_WORLD, EC_DTYPE_F32);
    snprintf(p, sizeof p, "%s/yolo11_pose_f32.safetensors", dir);rc |= ec_detect_write_fixture(p, EC_P_ARCH_YOLOV11_POSE, EC_DTYPE_F32);
    snprintf(p, sizeof p, "%s/yolo11_obb_f32.safetensors", dir); rc |= ec_detect_write_fixture(p, EC_P_ARCH_YOLOV11_OBB, EC_DTYPE_F32);
    snprintf(p, sizeof p, "%s/depthv2_f32.safetensors", dir);    rc |= ec_detect_write_fixture(p, EC_P_ARCH_DEPTH_ANYTHING_V2, EC_DTYPE_F32);
    snprintf(p, sizeof p, "%s/depthv3_f32.safetensors", dir);    rc |= ec_detect_write_fixture(p, EC_P_ARCH_DEPTH_ANYTHING_V3, EC_DTYPE_F32);
    snprintf(p, sizeof p, "%s/depth_pro_f32.safetensors", dir);  rc |= ec_detect_write_fixture(p, EC_P_ARCH_DEPTH_PRO, EC_DTYPE_F32);
    printf("gen-fixtures dir=%s rc=%d\n", dir, rc);
    return rc ? 2 : 0;
  }

  if (argc < 4) { usage(); return 1; }
  const char *model_path = argv[2];
  const char *img_path   = argv[3];
  const char *text       = NULL;
  const char *out_path   = NULL;
  float thresh = 0.30f, iou = 0.45f;
  ec_p_dev_t dev = ec_p_cuda_available() ? EC_P_DEV_CUDA :
                   ec_p_vulkan_available() ? EC_P_DEV_VULKAN :
                   ec_p_metal_available() ? EC_P_DEV_METAL : EC_P_DEV_CPU;
  ec_p_tier_t tier = EC_P_TIER_FAST;

  for (int i = 4; i < argc; i++) {
    if (!strcmp(argv[i], "--text") && i + 1 < argc) text = argv[++i];
    else if (!strcmp(argv[i], "--out") && i + 1 < argc) out_path = argv[++i];
    else if (!strcmp(argv[i], "--thresh") && i + 1 < argc) thresh = (float)atof(argv[++i]);
    else if (!strcmp(argv[i], "--iou") && i + 1 < argc) iou = (float)atof(argv[++i]);
    else if (!strcmp(argv[i], "--cpu")) dev = EC_P_DEV_CPU;
    else if (!strcmp(argv[i], "--cuda")) dev = EC_P_DEV_CUDA;
    else if (!strcmp(argv[i], "--vulkan")) dev = EC_P_DEV_VULKAN;
    else if (!strcmp(argv[i], "--metal")) dev = EC_P_DEV_METAL;
    else if (!strcmp(argv[i], "--fast")) tier = EC_P_TIER_FAST;
    else if (!strcmp(argv[i], "--exact")) tier = EC_P_TIER_EXACT;
    else { fprintf(stderr, "unknown option: %s\n", argv[i]); return 1; }
  }

  ec_p_ctx_t ctx;
  if (ec_p_ctx_init(&ctx, dev) != 0) {
    fprintf(stderr, "failed to initialize device=%d\n", (int)dev);
    return 2;
  }
  ec_p_ctx_set_tier(&ctx, tier);

  char err[256] = {0};
  int rc = 0;

  if (!strcmp(cmd, "segment")) {
    ec_sam3_model_t *m = NULL;
    if (ec_sam3_load(&ctx, model_path, &m, err, sizeof err) != 0) {
      fprintf(stderr, "sam3 load error: %s\n", err);
      ec_p_ctx_free(&ctx);
      return 2;
    }
    const ec_sam3_cfg_t *cfg = ec_sam3_get_cfg(m);
    float *img = NULL; int ow = 0, oh = 0;
    if (ec_p_load_image_chw(img_path, cfg->img_size, cfg->img_size, NULL, NULL, &img, &ow, &oh) != 0) {
      fprintf(stderr, "failed to load image: %s\n", img_path);
      ec_sam3_free(m); ec_p_ctx_free(&ctx);
      return 2;
    }
    ec_sam3_prompt_t pr;
    memset(&pr, 0, sizeof pr);
    pr.text_prompt = text;
    pr.score_thresh = thresh;
    pr.presence_thresh = 0.35f;
    ec_sam3_result_t res;
    if (ec_sam3_segment_image(m, img, cfg->img_size, cfg->img_size, &pr, &res) == 0) {
      printf("arch=%s dev=%s presence=%.4f dets=%d elapsed_ms=%.3f\n",
             ec_p_arch_name(cfg->arch), ec_p_dev_name(dev),
             res.presence_prob, res.n_dets, res.elapsed_ms);
      for (int i = 0; i < res.n_dets; i++) {
        printf("  [%d] box=(%.1f,%.1f,%.1f,%.1f) score=%.4f iou=%.4f stab=%.4f\n",
               i, res.dets[i].x1, res.dets[i].y1, res.dets[i].x2, res.dets[i].y2,
               res.dets[i].score, res.dets[i].pred_iou, res.dets[i].stability);
      }
      if (out_path && res.n_dets > 0) {
        ec_p_export_mask_png(out_path, res.masks[0], res.out_H, res.out_W, NULL);
      }
      ec_sam3_result_free(&res);
    } else {
      rc = 2;
    }
    free(img);
    ec_sam3_free(m);
  } else if (!strcmp(cmd, "detect")) {
    ec_detect_model_t *m = NULL;
    if (ec_detect_load(&ctx, model_path, &m, err, sizeof err) != 0) {
      fprintf(stderr, "detect load error: %s\n", err);
      ec_p_ctx_free(&ctx);
      return 2;
    }
    const ec_detect_cfg_t *cfg = ec_detect_get_cfg(m);
    float *img = NULL; int ow = 0, oh = 0;
    if (ec_p_load_image_chw(img_path, cfg->img_size, cfg->img_size, NULL, NULL, &img, &ow, &oh) != 0) {
      fprintf(stderr, "failed to load image: %s\n", img_path);
      ec_detect_free(m); ec_p_ctx_free(&ctx);
      return 2;
    }
    ec_detect_result_t res;
    if (ec_detect_run(m, img, cfg->img_size, cfg->img_size, text, thresh, iou, 32, &res) == 0) {
      printf("arch=%s dev=%s dets=%d elapsed_ms=%.3f\n",
             ec_p_arch_name(cfg->arch), ec_p_dev_name(dev),
             res.n_dets, res.elapsed_ms);
      for (int i = 0; i < res.n_dets; i++) {
        printf("  [%d] cls=%d box=(%.1f,%.1f,%.1f,%.1f) score=%.4f",
               i, res.dets[i].class_id, res.dets[i].x1, res.dets[i].y1,
               res.dets[i].x2, res.dets[i].y2, res.dets[i].score);
        if (res.dets[i].has_obb) printf(" angle=%.4frad", res.dets[i].angle_rad);
        if (res.keypoints && res.num_kpts > 0) printf(" kpts=%d", res.num_kpts);
        printf("\n");
      }
      ec_detect_result_free(&res);
    } else {
      rc = 2;
    }
    free(img);
    ec_detect_free(m);
  } else if (!strcmp(cmd, "depth")) {
    ec_detect_model_t *m = NULL;
    if (ec_detect_load(&ctx, model_path, &m, err, sizeof err) != 0) {
      fprintf(stderr, "depth load error: %s\n", err);
      ec_p_ctx_free(&ctx);
      return 2;
    }
    const ec_detect_cfg_t *cfg = ec_detect_get_cfg(m);
    float *img = NULL; int ow = 0, oh = 0;
    if (ec_p_load_image_chw(img_path, cfg->img_size, cfg->img_size, NULL, NULL, &img, &ow, &oh) != 0) {
      fprintf(stderr, "failed to load image: %s\n", img_path);
      ec_detect_free(m); ec_p_ctx_free(&ctx);
      return 2;
    }
    ec_depth_result_t res;
    if (ec_depth_run(m, img, cfg->img_size, cfg->img_size, &res) == 0) {
      printf("arch=%s dev=%s min=%.4f max=%.4f has_conf=%d metric=%d focal_px=%.1f fov_deg=%.1f elapsed_ms=%.3f\n",
             ec_p_arch_name(cfg->arch), ec_p_dev_name(dev),
             res.min_depth, res.max_depth, res.confidence != NULL,
             res.is_metric, res.focal_px, res.fov_deg, res.elapsed_ms);
      if (out_path) ec_p_export_depth_png(out_path, res.depth, res.out_H, res.out_W);
      ec_depth_result_free(&res);
    } else {
      rc = 2;
    }
    free(img);
    ec_detect_free(m);
  } else {
    usage();
    rc = 1;
  }

  ec_p_ctx_free(&ctx);
  return rc;
}
