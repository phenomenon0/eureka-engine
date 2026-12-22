// ec_vision_http.h — Native HTTP/JSON Router for Eureka Perception Suite (/v1/vision/*)
// Wires SAM 3 / SAM 2.1 (image + streaming video tracker), RT-DETR, RF-DETR, D-FINE,
// Grounding-DINO, OWL-v2, YOLOv11/12, and Depth Anything V2/V3 into creative/ec_serve.c
// with zero edits to creative/build.sh and zero external ML dependencies.
//
// Security invariants:
//   - Strict realpath() containment inside art_dir / models_dir (no "..", no symlink escape)
//   - Mutex-guarded runtime context & 8-slot SAM 3 streaming video tracker session table
//   - Finite-clamped numeric params, bounded JSON builder, RFC-8259 string escaping
//   - Clean ec_vision_http_shutdown() releasing all models, sessions & context buffers

#pragma once

#ifdef __APPLE__
#  ifndef _DARWIN_C_SOURCE
#    define _DARWIN_C_SOURCE 1
#  endif
#endif

#include "ec_json.h"
#include "ec_detect.h"
#include "ec_perception.h"
#include "ec_sam3.h"

#ifndef EC_VISION_LINKED
#  include "ec_perception.c"
#  include "ec_sam3.c"
#  include "ec_detect.c"
#endif

#include <ctype.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#ifdef _WIN32
#  include <process.h>
#else
#  include <fcntl.h>
#  include <unistd.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define EC_VISION_MAX_SESSIONS 8

typedef struct {
  int                in_use;
  int                session_id;
  int                track_id;
  int                is_bytetrack;
  uint64_t           last_used_seq;
  ec_sam3_model_t   *model;
  ec_detect_model_t *det_model;
  ec_sam3_tracker_t  tracker;
  ec_bytetrack_t     bt;
} ec_vision_session_t;

static pthread_mutex_t     g_vision_mu = PTHREAD_MUTEX_INITIALIZER;
static ec_p_ctx_t          g_vision_ctx;
static int                 g_vision_ctx_init = 0;
static ec_vision_session_t g_vision_sessions[EC_VISION_MAX_SESSIONS];
static int                 g_vision_next_sid = 1;
static uint64_t            g_vision_lru_seq  = 1;
static _Atomic uint32_t    g_vision_art_seq  = 0;

// Bounded safe JSON writer (never overflows, always NUL-terminated)
typedef struct {
  char  *buf;
  size_t cap;
  size_t len;
} ec_vjb_t;

static void vjb_printf(ec_vjb_t *jb, const char *fmt, ...) {
  if (!jb || !jb->buf || jb->cap == 0 || jb->len + 1 >= jb->cap) return;
  va_list ap;
  va_start(ap, fmt);
  int n = vsnprintf(jb->buf + jb->len, jb->cap - jb->len, fmt, ap);
  va_end(ap);
  if (n > 0) {
    size_t add = (size_t)n;
    if (jb->len + add >= jb->cap) jb->len = jb->cap - 1;
    else jb->len += add;
  }
}

static float v_clamp_unit(double v, float def) {
  if (!isfinite(v)) return def;
  if (v < 0.0) return 0.0f;
  if (v > 1.0) return 1.0f;
  return (float)v;
}

static int v_has_bad_path_chars(const char *p) {
  if (!p || !p[0]) return 1;
  if (strstr(p, "..") != NULL) return 1;
  if (strchr(p, '\\') != NULL) return 1;
  for (size_t i = 0; p[i]; i++) {
    unsigned char c = (unsigned char)p[i];
    if (c < 0x20u || c == 0x7fu) return 1;
  }
  return 0;
}

static int v_realpath_within(const char *candidate, const char *root_dir, char out_real[PATH_MAX]) {
  if (!candidate || !candidate[0] || !root_dir || !root_dir[0]) return 0;
  char real_root[PATH_MAX];
  if (!realpath(root_dir, real_root)) return 0;
  char real_cand[PATH_MAX];
  if (!realpath(candidate, real_cand)) return 0;
  size_t rlen = strlen(real_root);
  while (rlen > 1 && real_root[rlen - 1] == '/') rlen--;
  if (strncmp(real_cand, real_root, rlen) != 0) return 0;
  if (real_cand[rlen] != '/' && real_cand[rlen] != '\0') return 0;
  struct stat st;
  if (stat(real_cand, &st) != 0 || !S_ISREG(st.st_mode)) return 0;
  snprintf(out_real, PATH_MAX, "%s", real_cand);
  return 1;
}

static int v_ensure_ctx_locked(void) {
  if (g_vision_ctx_init) return 0;
  ec_p_dev_t dev = ec_p_cuda_available() ? EC_P_DEV_CUDA :
                   ec_p_vulkan_available() ? EC_P_DEV_VULKAN :
                   ec_p_metal_available() ? EC_P_DEV_METAL : EC_P_DEV_CPU;
  if (ec_p_ctx_init(&g_vision_ctx, dev) != 0) {
    if (dev != EC_P_DEV_CPU && ec_p_ctx_init(&g_vision_ctx, EC_P_DEV_CPU) == 0) {
      g_vision_ctx_init = 1;
      return 0;
    }
    return -1;
  }
  ec_p_ctx_set_tier(&g_vision_ctx, EC_P_TIER_FAST);
  g_vision_ctx_init = 1;
  return 0;
}

static void v_make_synthetic_scene(float *chw, int H, int W, int has_obj, float cx, float cy, float rad) {
  size_t hw = (size_t)H * (size_t)W;
  if (!has_obj) {
    memset(chw, 0, 3u * hw * sizeof(float));
    return;
  }
  for (int y = 0; y < H; y++) {
    for (int x = 0; x < W; x++) {
      size_t p = (size_t)y * (size_t)W + (size_t)x;
      float bg = 0.08f + 0.04f * sinf((float)x * 0.15f) * cosf((float)y * 0.15f);
      float r = bg, g = bg, b = bg;
      float dx = (float)x - cx, dy = (float)y - cy;
      if (dx * dx + dy * dy <= rad * rad) {
        r = 2.4f; g = -0.6f; b = -0.6f;
      }
      chw[0 * hw + p] = r;
      chw[1 * hw + p] = g;
      chw[2 * hw + p] = b;
    }
  }
}

static int v_resolve_or_synth_model_locked(
    const char *spec, const char *art_dir, const char *models_dir,
    int want_sam, char out_path[PATH_MAX], char err[256]) {
  out_path[0] = '\0';
  if (!spec || !spec[0]) spec = want_sam ? "sam3" : "rtdetr";

  // Built-in verified fixture aliases (cached under <art_dir>/_vision_fixtures/)
  ec_p_arch_t alias_arch = EC_P_ARCH_UNKNOWN;
  const char *alias_file = NULL;
  ec_dtype_t alias_dt = EC_DTYPE_F32;
  if      (!strcmp(spec, "sam3"))           { alias_arch = EC_P_ARCH_SAM3;             alias_file = "sam3_f32.safetensors"; }
  else if (!strcmp(spec, "sam3_f16"))       { alias_arch = EC_P_ARCH_SAM3;             alias_file = "sam3_f16.safetensors"; alias_dt = EC_DTYPE_F16; }
  else if (!strcmp(spec, "sam2") || !strcmp(spec, "sam2.1"))
                                            { alias_arch = EC_P_ARCH_SAM2;             alias_file = "sam2_f32.safetensors"; }
  else if (!strcmp(spec, "rtdetr") || !strcmp(spec, "rt-detr"))
                                            { alias_arch = EC_P_ARCH_RTDETR;           alias_file = "rtdetr_f32.safetensors"; }
  else if (!strcmp(spec, "rfdetr") || !strcmp(spec, "rf-detr"))
                                            { alias_arch = EC_P_ARCH_RFDETR;           alias_file = "rfdetr_f32.safetensors"; }
  else if (!strcmp(spec, "dfine") || !strcmp(spec, "d-fine"))
                                            { alias_arch = EC_P_ARCH_DFINE;            alias_file = "dfine_f32.safetensors"; }
  else if (!strcmp(spec, "deim"))
                                            { alias_arch = EC_P_ARCH_DEIM;             alias_file = "deim_f32.safetensors"; }
  else if (!strcmp(spec, "gdino") || !strcmp(spec, "grounding-dino") || !strcmp(spec, "grounding_dino"))
                                            { alias_arch = EC_P_ARCH_GROUNDING_DINO;   alias_file = "gdino_f32.safetensors"; }
  else if (!strcmp(spec, "owlv2") || !strcmp(spec, "owl-v2"))
                                            { alias_arch = EC_P_ARCH_OWLV2;            alias_file = "owlv2_f32.safetensors"; }
  else if (!strcmp(spec, "yolo11") || !strcmp(spec, "yolov11"))
                                            { alias_arch = EC_P_ARCH_YOLOV11;          alias_file = "yolo11_f32.safetensors"; }
  else if (!strcmp(spec, "yolo12") || !strcmp(spec, "yolov12"))
                                            { alias_arch = EC_P_ARCH_YOLOV12;          alias_file = "yolo12_f32.safetensors"; }
  else if (!strcmp(spec, "yolo-world") || !strcmp(spec, "yoloworld") || !strcmp(spec, "yolo_world"))
                                            { alias_arch = EC_P_ARCH_YOLO_WORLD;       alias_file = "yolo_world_f32.safetensors"; }
  else if (!strcmp(spec, "yolo11-pose") || !strcmp(spec, "yolov11-pose") || !strcmp(spec, "yolo11_pose"))
                                            { alias_arch = EC_P_ARCH_YOLOV11_POSE;     alias_file = "yolo11_pose_f32.safetensors"; }
  else if (!strcmp(spec, "yolo11-obb") || !strcmp(spec, "yolov11-obb") || !strcmp(spec, "yolo11_obb"))
                                            { alias_arch = EC_P_ARCH_YOLOV11_OBB;      alias_file = "yolo11_obb_f32.safetensors"; }
  else if (!strcmp(spec, "depthv2") || !strcmp(spec, "depth-anything-v2"))
                                            { alias_arch = EC_P_ARCH_DEPTH_ANYTHING_V2; alias_file = "depthv2_f32.safetensors"; }
  else if (!strcmp(spec, "depthv3") || !strcmp(spec, "depth-anything-v3") || !strcmp(spec, "depth"))
                                            { alias_arch = EC_P_ARCH_DEPTH_ANYTHING_V3; alias_file = "depthv3_f32.safetensors"; }
  else if (!strcmp(spec, "depth-pro") || !strcmp(spec, "depthpro") || !strcmp(spec, "depth_pro"))
                                            { alias_arch = EC_P_ARCH_DEPTH_PRO;         alias_file = "depth_pro_f32.safetensors"; }

  if (alias_arch != EC_P_ARCH_UNKNOWN && alias_file) {
    char fdir[PATH_MAX - 64];
    int fn = snprintf(fdir, sizeof fdir, "%s/_vision_fixtures", art_dir && art_dir[0] ? art_dir : "/var/tmp");
    if (fn < 0 || (size_t)fn >= sizeof fdir) {
      snprintf(err, 256, "artifact path too long");
      return -1;
    }
    (void)mkdir(fdir, 0755);
    int pn = snprintf(out_path, PATH_MAX, "%s/%s", fdir, alias_file);
    if (pn < 0 || (size_t)pn >= PATH_MAX) {
      snprintf(err, 256, "fixture path too long");
      return -1;
    }
    struct stat st;
    if (stat(out_path, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 64) {
      int rc = (alias_arch == EC_P_ARCH_SAM3 || alias_arch == EC_P_ARCH_SAM2)
                   ? ec_sam3_write_fixture(out_path, alias_arch, alias_dt)
                   : ec_detect_write_fixture(out_path, alias_arch, alias_dt);
      if (rc != 0) {
        snprintf(err, 256, "failed to create vision fixture for '%s'", spec);
        return -1;
      }
    }
    return 0;
  }

  // Otherwise resolve explicit .safetensors path strictly contained inside models_dir or art_dir
  if (v_has_bad_path_chars(spec)) {
    snprintf(err, 256, "invalid model path characters");
    return -1;
  }
  size_t slen = strlen(spec);
  if (slen < 13 || strcmp(spec + slen - 12, ".safetensors") != 0) {
    snprintf(err, 256, "model must be a known alias or .safetensors file");
    return -1;
  }

  char cand[PATH_MAX];
  if (spec[0] == '/') {
    if (models_dir && models_dir[0] && v_realpath_within(spec, models_dir, out_path)) return 0;
    if (art_dir && art_dir[0] && v_realpath_within(spec, art_dir, out_path)) return 0;
  } else {
    if (models_dir && models_dir[0]) {
      snprintf(cand, sizeof cand, "%s/%s", models_dir, spec);
      if (v_realpath_within(cand, models_dir, out_path)) return 0;
    }
    if (art_dir && art_dir[0]) {
      snprintf(cand, sizeof cand, "%s/%s", art_dir, spec);
      if (v_realpath_within(cand, art_dir, out_path)) return 0;
    }
  }
  snprintf(err, 256, "model path not found or outside allowed directories");
  return -1;
}

static int v_b64_val(unsigned char c) {
  if (c >= 'A' && c <= 'Z') return c - 'A';
  if (c >= 'a' && c <= 'z') return c - 'a' + 26;
  if (c >= '0' && c <= '9') return c - '0' + 52;
  if (c == '+') return 62;
  if (c == '/') return 63;
  return -1;
}

static unsigned char *v_decode_b64_image_field(const char *body, size_t *out_len) {
  *out_len = 0;
  if (!body) return NULL;
  const char *p = body;
  const char *q1 = NULL;
  while ((p = strstr(p, "\"image_b64\"")) != NULL) {
    const char *c = p + 11;
    while (*c == ' ' || *c == '\t' || *c == '\r' || *c == '\n') c++;
    if (*c != ':') { p += 11; continue; }
    c++;
    while (*c == ' ' || *c == '\t' || *c == '\r' || *c == '\n') c++;
    if (*c == '"') { q1 = c; break; }
    p += 11;
  }
  if (!q1) return NULL;
  p = q1 + 1;
  const char *q2 = strchr(p, '"');
  if (!q2 || q2 <= p) return NULL;
  const char *comma = (const char *)memchr(p, ',', (size_t)(q2 - p));
  if (comma && comma > p && (size_t)(comma - p) < 64) p = comma + 1;
  size_t slen = (size_t)(q2 - p);
  if (slen < 8 || slen > (24u << 20)) return NULL;
  unsigned char *buf = (unsigned char *)malloc((slen * 3u) / 4u + 4u);
  if (!buf) return NULL;
  size_t n = 0;
  int vals[4], vi = 0;
  for (size_t i = 0; i < slen; i++) {
    unsigned char ch = (unsigned char)p[i];
    if (ch == '=' || ch == '\r' || ch == '\n' || ch == ' ' || ch == '\t') continue;
    int v = v_b64_val(ch);
    if (v < 0) { free(buf); return NULL; }
    vals[vi++] = v;
    if (vi == 4) {
      buf[n++] = (unsigned char)((vals[0] << 2) | (vals[1] >> 4));
      buf[n++] = (unsigned char)(((vals[1] & 0xf) << 4) | (vals[2] >> 2));
      buf[n++] = (unsigned char)(((vals[2] & 0x3) << 6) | vals[3]);
      vi = 0;
    }
  }
  if (vi == 1) {
    free(buf);
    return NULL;
  } else if (vi == 2) {
    buf[n++] = (unsigned char)((vals[0] << 2) | (vals[1] >> 4));
  } else if (vi == 3) {
    buf[n++] = (unsigned char)((vals[0] << 2) | (vals[1] >> 4));
    buf[n++] = (unsigned char)(((vals[1] & 0xf) << 4) | (vals[2] >> 2));
  }
  *out_len = n;
  return buf;
}

static int v_load_image_or_synth(
    const char *img_spec, const char *art_dir, const char *body,
    int dst_H, int dst_W, float **out_chw, int *orig_W, int *orig_H, char err[256]) {
  *out_chw = NULL;
  // Support direct inline base64 PNG/JPEG payloads (`image_b64`) via exclusive transient staging file
  if ((!img_spec || !img_spec[0]) && body && strstr(body, "\"image_b64\"")) {
    size_t blen = 0;
    unsigned char *raw = v_decode_b64_image_field(body, &blen);
    if (!raw || blen < 8) {
      free(raw);
      snprintf(err, 256, "invalid image_b64 payload");
      return -1;
    }
    char tmp_path[PATH_MAX];
    uint32_t seq = atomic_fetch_add(&g_vision_art_seq, 1u) + 1u;
    const char *stage_dir = (art_dir && art_dir[0]) ? art_dir : "/var/tmp";
#ifdef _WIN32
    long pid = (long)_getpid();
#else
    long pid = (long)getpid();
#endif
    int pn = snprintf(tmp_path, sizeof tmp_path, "%s/_b64_%ld_%u.img", stage_dir, pid, seq);
    if (pn <= 0 || (size_t)pn >= sizeof tmp_path) {
      free(raw);
      snprintf(err, 256, "image_b64 stage path too long");
      return -1;
    }
#ifdef _WIN32
    FILE *fp = fopen(tmp_path, "wb");
#else
    int fd = open(tmp_path, O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW, 0600);
    FILE *fp = (fd >= 0) ? fdopen(fd, "wb") : NULL;
    if (!fp && fd >= 0) close(fd);
#endif
    if (!fp) { free(raw); snprintf(err, 256, "failed to stage image_b64"); return -1; }
    size_t wr = fwrite(raw, 1, blen, fp);
    int cf = fclose(fp);
    free(raw);
    if (wr != blen || cf != 0) { (void)remove(tmp_path); snprintf(err, 256, "short write staging image_b64"); return -1; }
    int rc = ec_p_load_image_chw(tmp_path, dst_H, dst_W, NULL, NULL, out_chw, orig_W, orig_H);
    (void)remove(tmp_path);
    if (rc != 0) { snprintf(err, 256, "failed to decode image_b64 frame"); return -1; }
    return 0;
  }
  if (!img_spec || !img_spec[0] || !strcmp(img_spec, "synthetic")) {
    float *buf = (float *)malloc(3u * (size_t)dst_H * (size_t)dst_W * sizeof(float));
    if (!buf) { snprintf(err, 256, "OOM allocating synthetic scene"); return -1; }
    int occluded = ec_json_get_bool(body, "occluded", 0);
    double cx_d = ec_json_get_num(body, "cx", (double)dst_W * 0.5);
    double cy_d = ec_json_get_num(body, "cy", (double)dst_H * 0.5);
    double r_d  = ec_json_get_num(body, "radius", (double)dst_W * 0.22);
    float cx = isfinite(cx_d) ? (float)cx_d : (float)dst_W * 0.5f;
    float cy = isfinite(cy_d) ? (float)cy_d : (float)dst_H * 0.5f;
    float rad = (isfinite(r_d) && r_d > 1.0) ? (float)r_d : (float)dst_W * 0.22f;
    v_make_synthetic_scene(buf, dst_H, dst_W, !occluded, cx, cy, rad);
    *out_chw = buf;
    if (orig_W) *orig_W = dst_W;
    if (orig_H) *orig_H = dst_H;
    return 0;
  }

  const char *rel = img_spec;
  if (!strncmp(rel, "/artifacts/", 11)) rel += 11;
  if (v_has_bad_path_chars(rel)) {
    snprintf(err, 256, "invalid image path characters");
    return -1;
  }
  char cand[PATH_MAX], resolved[PATH_MAX];
  if (rel[0] == '/') {
    snprintf(cand, sizeof cand, "%s", rel);
  } else {
    snprintf(cand, sizeof cand, "%s/%s", art_dir && art_dir[0] ? art_dir : ".", rel);
  }
  if (!v_realpath_within(cand, art_dir, resolved)) {
    snprintf(err, 256, "image path not found or outside artifacts directory");
    return -1;
  }
  if (ec_p_load_image_chw(resolved, dst_H, dst_W, NULL, NULL, out_chw, orig_W, orig_H) != 0) {
    snprintf(err, 256, "failed to decode image file");
    return -1;
  }
  return 0;
}

static void v_free_session_slot_locked(ec_vision_session_t *s) {
  if (!s || !s->in_use) return;
  if (s->is_bytetrack) ec_bytetrack_free(&s->bt);
  else ec_sam3_tracker_free(&s->tracker);
  if (s->det_model) ec_detect_free(s->det_model);
  ec_sam3_free(s->model);
  memset(s, 0, sizeof *s);
}

static ec_vision_session_t *v_find_session_locked(int sid) {
  for (int i = 0; i < EC_VISION_MAX_SESSIONS; i++) {
    if (g_vision_sessions[i].in_use && g_vision_sessions[i].session_id == sid) {
      return &g_vision_sessions[i];
    }
  }
  return NULL;
}

static ec_vision_session_t *v_alloc_session_locked(void) {
  int lru = 0;
  uint64_t best = UINT64_MAX;
  for (int i = 0; i < EC_VISION_MAX_SESSIONS; i++) {
    if (!g_vision_sessions[i].in_use) return &g_vision_sessions[i];
    if (g_vision_sessions[i].last_used_seq < best) {
      best = g_vision_sessions[i].last_used_seq;
      lru = i;
    }
  }
  v_free_session_slot_locked(&g_vision_sessions[lru]);
  return &g_vision_sessions[lru];
}

static int v_tracker_mem_slots(const ec_sam3_tracker_t *tr, int tid) {
  if (!tr) return 0;
  for (int i = 0; i < EC_SAM3_MAX_TRACKS; i++) {
    if (tr->slots[i].active && (tid <= 0 || tr->slots[i].track_id == tid)) {
      return tr->slots[i].n_mem;
    }
  }
  return 0;
}

static void v_write_sam3_dets_json(ec_vjb_t *jb, const ec_sam3_result_t *res) {
  vjb_printf(jb, "[");
  for (int i = 0; i < res->n_dets; i++) {
    if (i > 0) vjb_printf(jb, ",");
    const ec_p_det_t *d = &res->dets[i];
    size_t rle_runs = 0, poly_pts = 0;
    if (res->masks && res->masks[i] && res->out_H > 0 && res->out_W > 0) {
      ec_p_rle_t rle;
      if (ec_p_mask_to_rle(res->masks[i], res->out_H, res->out_W, &rle) == 0) {
        rle_runs = rle.n_counts;
        ec_p_rle_free(&rle);
      }
      ec_p_polygon_t poly;
      if (ec_p_mask_to_polygon(res->masks[i], res->out_H, res->out_W, 1.5f, &poly) == 0) {
        poly_pts = poly.n_pts;
        ec_p_polygon_free(&poly);
      }
    }
    vjb_printf(jb,
        "{\"box\":[%.2f,%.2f,%.2f,%.2f],\"score\":%.4f,\"iou\":%.4f,\"stability\":%.4f,"
        "\"track_id\":%d,\"rle_runs\":%zu,\"polygon_pts\":%zu}",
        d->x1, d->y1, d->x2, d->y2, d->score, d->pred_iou, d->stability,
        d->track_id, rle_runs, poly_pts);
  }
  vjb_printf(jb, "]");
}

static void v_err_json(char *resp, size_t cap, const char *msg) {
  char esc[512];
  ec_json_esc(msg ? msg : "vision error", esc, sizeof esc);
  snprintf(resp, cap, "{\"ok\":false,\"error\":\"%s\"}", esc);
}

static inline void ec_vision_http_shutdown(void) {
  pthread_mutex_lock(&g_vision_mu);
  for (int i = 0; i < EC_VISION_MAX_SESSIONS; i++) {
    v_free_session_slot_locked(&g_vision_sessions[i]);
  }
  if (g_vision_ctx_init) {
    ec_p_ctx_free(&g_vision_ctx);
    g_vision_ctx_init = 0;
  }
  pthread_mutex_unlock(&g_vision_mu);
}

// Handle any /v1/vision/* request; returns HTTP status code and writes JSON into resp[resp_cap].
static void v_parse_sam3_geom(const char *body, int img_size, ec_sam3_prompt_t *pr) {
  double px = ec_json_get_num(body, "point_x", -1.0);
  double py = ec_json_get_num(body, "point_y", -1.0);
  if (isfinite(px) && isfinite(py) && px >= 0.0 && py >= 0.0) {
    float nx = (px > 1.0) ? (float)(px / (double)img_size) : (float)px;
    float ny = (py > 1.0) ? (float)(py / (double)img_size) : (float)py;
    pr->points[0].x = v_clamp_unit(nx, 0.5f);
    pr->points[0].y = v_clamp_unit(ny, 0.5f);
    pr->points[0].label = (int)ec_json_get_num(body, "point_label", 1.0) ? 1 : 0;
    pr->n_points = 1;
  }
  double bx1 = ec_json_get_num(body, "box_x1", -1.0);
  double bx2 = ec_json_get_num(body, "box_x2", -1.0);
  double by1 = ec_json_get_num(body, "box_y1", 0.0);
  double by2 = ec_json_get_num(body, "box_y2", (double)img_size);
  if (isfinite(bx1) && isfinite(bx2) && isfinite(by1) && isfinite(by2) && bx2 > bx1 && by2 > by1) {
    float inv_s = (bx2 > 1.0 || by2 > 1.0) ? (1.0f / (float)img_size) : 1.0f;
    pr->boxes[0].x1 = v_clamp_unit(bx1 * inv_s, 0.0f);
    pr->boxes[0].y1 = v_clamp_unit(by1 * inv_s, 0.0f);
    pr->boxes[0].x2 = v_clamp_unit(bx2 * inv_s, 1.0f);
    pr->boxes[0].y2 = v_clamp_unit(by2 * inv_s, 1.0f);
    pr->boxes[0].is_exemplar = ec_json_get_bool(body, "box_exemplar", 0);
    pr->n_boxes = 1;
  }
}

static inline int ec_vision_http_handle(
    const char *method, const char *path,
    const char *body, size_t body_len,
    const char *art_dir, const char *models_dir,
    char *resp, size_t resp_cap) {
  (void)body_len;
  if (!method || !path || !resp || resp_cap < 128) return 500;
  if (!body) body = "{}";

  // 1. GET /v1/vision/health or /v1/vision/models
  if (!strcmp(method, "GET") &&
      (!strcmp(path, "/v1/vision/health") || !strcmp(path, "/v1/vision/models"))) {
    pthread_mutex_lock(&g_vision_mu);
    int active = 0;
    for (int i = 0; i < EC_VISION_MAX_SESSIONS; i++) {
      if (g_vision_sessions[i].in_use) active++;
    }
    int cuda_ok = ec_p_cuda_available();
    int vk_ok   = ec_p_vulkan_available();
    int mtl_ok  = ec_p_metal_available();
    const char *be = g_vision_ctx_init ? ec_p_dev_name(g_vision_ctx.dev)
                     : (cuda_ok ? "cuda" : vk_ok ? "vulkan" : mtl_ok ? "metal" : "cpu");
    pthread_mutex_unlock(&g_vision_mu);
    snprintf(resp, resp_cap,
        "{\"ok\":true,\"engine\":\"eureka-native-perception-v2\","
        "\"backend\":\"%s\",\"cuda_available\":%s,\"vulkan_available\":%s,\"metal_available\":%s,"
        "\"architectures\":[\"SAM3\",\"SAM2.1\",\"ByteTrack+SAM3\",\"RT-DETR\",\"RF-DETR\",\"D-FINE\",\"DEIM\","
        "\"Grounding-DINO\",\"OWL-v2\",\"YOLOv11\",\"YOLOv12\",\"YOLO-World\",\"YOLOv11-Pose\",\"YOLOv11-OBB\","
        "\"Depth-Anything-V2\",\"Depth-Anything-V3\",\"Depth-Pro\"],"
        "\"active_track_sessions\":%d,\"max_track_sessions\":%d,"
        "\"routes\":[\"/v1/vision/health\",\"/v1/vision/segment\",\"/v1/vision/track\","
        "\"/v1/vision/detect\",\"/v1/vision/depth\"]}",
        be, cuda_ok ? "true" : "false", vk_ok ? "true" : "false", mtl_ok ? "true" : "false",
        active, EC_VISION_MAX_SESSIONS);
    return 200;
  }

  // 2. POST /v1/vision/segment (SAM 3 / SAM 2.1)
  if (!strcmp(method, "POST") && !strcmp(path, "/v1/vision/segment")) {
    char model_spec[256], img_spec[512], text[256];
    ec_json_get_str(body, "model", model_spec, sizeof model_spec, "sam3");
    ec_json_get_str(body, "image", img_spec, sizeof img_spec, "synthetic");
    ec_json_get_str(body, "prompt", text, sizeof text, "");
    if (!text[0]) ec_json_get_str(body, "text", text, sizeof text, "red ball");
    float score_th = v_clamp_unit(ec_json_get_num(body, "score_thresh", 0.25), 0.25f);
    float pres_th  = v_clamp_unit(ec_json_get_num(body, "presence_thresh", 0.45), 0.45f);
    int export_mask = ec_json_get_bool(body, "export_mask", 1);

    pthread_mutex_lock(&g_vision_mu);
    if (v_ensure_ctx_locked() != 0) {
      pthread_mutex_unlock(&g_vision_mu);
      v_err_json(resp, resp_cap, "vision runtime init failed");
      return 500;
    }
    char mpath[PATH_MAX], err[256] = {0};
    if (v_resolve_or_synth_model_locked(model_spec, art_dir, models_dir, 1, mpath, err) != 0) {
      pthread_mutex_unlock(&g_vision_mu);
      v_err_json(resp, resp_cap, err);
      return 400;
    }
    ec_sam3_model_t *m = NULL;
    if (ec_sam3_load(&g_vision_ctx, mpath, &m, err, sizeof err) != 0) {
      pthread_mutex_unlock(&g_vision_mu);
      v_err_json(resp, resp_cap, err[0] ? err : "sam3 model load failed");
      return 400;
    }
    const ec_sam3_cfg_t *cfg = ec_sam3_get_cfg(m);
    float *img = NULL; int ow = 0, oh = 0;
    if (v_load_image_or_synth(img_spec, art_dir, body, cfg->img_size, cfg->img_size, &img, &ow, &oh, err) != 0) {
      ec_sam3_free(m);
      pthread_mutex_unlock(&g_vision_mu);
      v_err_json(resp, resp_cap, err);
      return 400;
    }

    ec_sam3_prompt_t pr;
    memset(&pr, 0, sizeof pr);
    pr.text_prompt = text[0] ? text : NULL;
    pr.score_thresh = score_th;
    pr.presence_thresh = pres_th;

    v_parse_sam3_geom(body, cfg->img_size, &pr);

    ec_sam3_result_t res;
    memset(&res, 0, sizeof res);
    int rc = ec_sam3_segment_image(m, img, cfg->img_size, cfg->img_size, &pr, &res);
    char mask_url[160] = {0};
    if (rc == 0 && export_mask && res.n_dets > 0 && res.masks && res.masks[0] && art_dir && art_dir[0]) {
      uint32_t seq = atomic_fetch_add(&g_vision_art_seq, 1) + 1u;
      char mname[96], mfpath[PATH_MAX];
      snprintf(mname, sizeof mname, "vision_mask_%u.png", seq);
      snprintf(mfpath, sizeof mfpath, "%s/%s", art_dir, mname);
      if (ec_p_export_mask_png(mfpath, res.masks[0], res.out_H, res.out_W, NULL) == 0) {
        snprintf(mask_url, sizeof mask_url, "/artifacts/%s", mname);
      }
    }
    const char *arch_nm = ec_p_arch_name(cfg->arch);
    const char *be_nm = ec_p_dev_name(g_vision_ctx.dev);

    ec_vjb_t jb = { resp, resp_cap, 0 };
    if (rc == 0) {
      vjb_printf(&jb,
          "{\"ok\":true,\"arch\":\"%s\",\"backend\":\"%s\","
          "\"presence_prob\":%.4f,\"presence_passed\":%s,\"n_dets\":%d,"
          "\"width\":%d,\"height\":%d,\"elapsed_ms\":%.3f,\"mask_url\":\"%s\",\"detections\":",
          arch_nm, be_nm, res.presence_prob,
          res.presence_prob >= pres_th ? "true" : "false",
          res.n_dets, res.out_W, res.out_H, res.elapsed_ms, mask_url);
      v_write_sam3_dets_json(&jb, &res);
      vjb_printf(&jb, "}");
    } else {
      v_err_json(resp, resp_cap, "sam3 segmentation failed");
    }
    ec_sam3_result_free(&res);
    free(img);
    ec_sam3_free(m);
    pthread_mutex_unlock(&g_vision_mu);
    return (rc == 0) ? 200 : 500;
  }

  // 3. POST /v1/vision/track (SAM 3 / SAM 2.1 Streaming Video Memory Tracker)
  if (!strcmp(method, "POST") && !strcmp(path, "/v1/vision/track")) {
    char action[32], model_spec[256], img_spec[512], text[256];
    int sid_in = (int)ec_json_get_num(body, "session_id", 0.0);
    ec_json_get_str(body, "action", action, sizeof action, sid_in > 0 ? "step" : "start");
    ec_json_get_str(body, "model", model_spec, sizeof model_spec, "sam3");
    ec_json_get_str(body, "image", img_spec, sizeof img_spec, "synthetic");
    ec_json_get_str(body, "prompt", text, sizeof text, "");
    if (!text[0]) ec_json_get_str(body, "text", text, sizeof text, "red ball");
    float score_th = v_clamp_unit(ec_json_get_num(body, "score_thresh", 0.25), 0.25f);
    float pres_th  = v_clamp_unit(ec_json_get_num(body, "presence_thresh", 0.35), 0.35f);
    int export_mask = ec_json_get_bool(body, "export_mask", 1);

    pthread_mutex_lock(&g_vision_mu);
    if (!strcmp(action, "list")) {
      ec_vjb_t jb = { resp, resp_cap, 0 };
      vjb_printf(&jb, "{\"ok\":true,\"sessions\":[");
      int first = 1;
      for (int i = 0; i < EC_VISION_MAX_SESSIONS; i++) {
        if (g_vision_sessions[i].in_use) {
          if (!first) vjb_printf(&jb, ",");
          first = 0;
          int fidx = g_vision_sessions[i].is_bytetrack
                       ? g_vision_sessions[i].bt.frame_id
                       : g_vision_sessions[i].tracker.frame_index;
          int mslots = g_vision_sessions[i].is_bytetrack
                         ? 0
                         : v_tracker_mem_slots(&g_vision_sessions[i].tracker, g_vision_sessions[i].track_id);
          vjb_printf(&jb, "{\"session_id\":%d,\"track_id\":%d,\"frame_idx\":%d,\"mem_slots\":%d,\"mode\":\"%s\"}",
              g_vision_sessions[i].session_id, g_vision_sessions[i].track_id,
              fidx, mslots, g_vision_sessions[i].is_bytetrack ? "bytetrack+sam3" : "sam3");
        }
      }
      vjb_printf(&jb, "]}");
      pthread_mutex_unlock(&g_vision_mu);
      return 200;
    }

    if (!strcmp(action, "close")) {
      ec_vision_session_t *s = v_find_session_locked(sid_in);
      if (!s) {
        pthread_mutex_unlock(&g_vision_mu);
        v_err_json(resp, resp_cap, "track session not found");
        return 404;
      }
      v_free_session_slot_locked(s);
      pthread_mutex_unlock(&g_vision_mu);
      snprintf(resp, resp_cap, "{\"ok\":true,\"closed\":true,\"session_id\":%d}", sid_in);
      return 200;
    }

    if (v_ensure_ctx_locked() != 0) {
      pthread_mutex_unlock(&g_vision_mu);
      v_err_json(resp, resp_cap, "vision runtime init failed");
      return 500;
    }

    if (!strcmp(action, "start")) {
      char mode_str[32], det_spec[256];
      ec_json_get_str(body, "mode", mode_str, sizeof mode_str, "");
      int use_bt = (!strcmp(mode_str, "bytetrack") || !strcmp(mode_str, "bytetrack+sam3") ||
                    !strcmp(model_spec, "bytetrack") || !strcmp(model_spec, "bytetrack+sam3"));
      if (use_bt) {
        ec_json_get_str(body, "detector", det_spec, sizeof det_spec, "yolo11");
        char sam_spec[256];
        if (!strcmp(model_spec, "bytetrack") || !strcmp(model_spec, "bytetrack+sam3")) {
          snprintf(sam_spec, sizeof sam_spec, "sam3");
        } else {
          snprintf(sam_spec, sizeof sam_spec, "%s", model_spec);
        }
        char spath[PATH_MAX], dpath[PATH_MAX], err[256] = {0};
        if (v_resolve_or_synth_model_locked(sam_spec, art_dir, models_dir, 1, spath, err) != 0 ||
            v_resolve_or_synth_model_locked(det_spec, art_dir, models_dir, 0, dpath, err) != 0) {
          pthread_mutex_unlock(&g_vision_mu);
          v_err_json(resp, resp_cap, err);
          return 400;
        }
        ec_sam3_model_t *m = NULL;
        ec_detect_model_t *dm = NULL;
        if (ec_sam3_load(&g_vision_ctx, spath, &m, err, sizeof err) != 0 ||
            ec_detect_load(&g_vision_ctx, dpath, &dm, err, sizeof err) != 0) {
          if (dm) ec_detect_free(dm);
          if (m) ec_sam3_free(m);
          pthread_mutex_unlock(&g_vision_mu);
          v_err_json(resp, resp_cap, err[0] ? err : "bytetrack+sam3 model load failed");
          return 400;
        }
        const ec_detect_cfg_t *dcfg = ec_detect_get_cfg(dm);
        float *img = NULL; int ow = 0, oh = 0;
        if (v_load_image_or_synth(img_spec, art_dir, body, dcfg->img_size, dcfg->img_size, &img, &ow, &oh, err) != 0) {
          ec_detect_free(dm); ec_sam3_free(m);
          pthread_mutex_unlock(&g_vision_mu);
          v_err_json(resp, resp_cap, err);
          return 400;
        }
        ec_vision_session_t *s = v_alloc_session_locked();
        memset(s, 0, sizeof *s);
        if (ec_bytetrack_init(&s->bt, 0.35f, 0.10f, 0.25f, 30) != 0) {
          free(img); ec_detect_free(dm); ec_sam3_free(m);
          pthread_mutex_unlock(&g_vision_mu);
          v_err_json(resp, resp_cap, "bytetrack init failed");
          return 500;
        }
        ec_detect_result_t dres = {0};
        ec_sam3_result_t sres = {0};
        int rc = ec_detect_run(dm, img, dcfg->img_size, dcfg->img_size, text[0] ? text : NULL, 0.10f, 0.45f, 32, &dres);
        if (rc == 0) {
          rc = ec_bytetrack_sam3_step(&s->bt, m, img, dcfg->img_size, dcfg->img_size,
                                      dres.dets, dres.n_dets, 5, &sres);
        }
        free(img);
        if (rc != 0) {
          ec_sam3_result_free(&sres);
          ec_detect_result_free(&dres);
          ec_bytetrack_free(&s->bt);
          ec_detect_free(dm); ec_sam3_free(m);
          memset(s, 0, sizeof *s);
          pthread_mutex_unlock(&g_vision_mu);
          v_err_json(resp, resp_cap, "bytetrack+sam3 start failed");
          return 500;
        }
        s->in_use = 1;
        s->is_bytetrack = 1;
        s->session_id = g_vision_next_sid++;
        s->track_id = (sres.n_dets > 0) ? sres.dets[0].track_id : 1;
        s->last_used_seq = g_vision_lru_seq++;
        s->model = m;
        s->det_model = dm;

        ec_vjb_t jb = { resp, resp_cap, 0 };
        vjb_printf(&jb,
            "{\"ok\":true,\"action\":\"start\",\"mode\":\"bytetrack+sam3\",\"session_id\":%d,"
            "\"frame_idx\":%d,\"n_dets\":%d,\"elapsed_ms\":%.3f,\"detections\":",
            s->session_id, s->bt.frame_id, sres.n_dets, dres.elapsed_ms + sres.elapsed_ms);
        v_write_sam3_dets_json(&jb, &sres);
        vjb_printf(&jb, "}");
        ec_sam3_result_free(&sres);
        ec_detect_result_free(&dres);
        pthread_mutex_unlock(&g_vision_mu);
        return 200;
      }

      char mpath[PATH_MAX], err[256] = {0};
      if (v_resolve_or_synth_model_locked(model_spec, art_dir, models_dir, 1, mpath, err) != 0) {
        pthread_mutex_unlock(&g_vision_mu);
        v_err_json(resp, resp_cap, err);
        return 400;
      }
      ec_sam3_model_t *m = NULL;
      if (ec_sam3_load(&g_vision_ctx, mpath, &m, err, sizeof err) != 0) {
        pthread_mutex_unlock(&g_vision_mu);
        v_err_json(resp, resp_cap, err[0] ? err : "sam3 model load failed");
        return 400;
      }
      const ec_sam3_cfg_t *cfg = ec_sam3_get_cfg(m);
      float *img = NULL; int ow = 0, oh = 0;
      if (v_load_image_or_synth(img_spec, art_dir, body, cfg->img_size, cfg->img_size, &img, &ow, &oh, err) != 0) {
        ec_sam3_free(m);
        pthread_mutex_unlock(&g_vision_mu);
        v_err_json(resp, resp_cap, err);
        return 400;
      }
      ec_vision_session_t *s = v_alloc_session_locked();
      memset(s, 0, sizeof *s);
      if (ec_sam3_tracker_init(&s->tracker, m, pres_th) != 0) {
        free(img); ec_sam3_free(m);
        pthread_mutex_unlock(&g_vision_mu);
        v_err_json(resp, resp_cap, "sam3 tracker init failed");
        return 500;
      }
      ec_sam3_prompt_t pr;
      memset(&pr, 0, sizeof pr);
      pr.text_prompt = text[0] ? text : NULL;
      pr.score_thresh = score_th;
      pr.presence_thresh = pres_th;
      v_parse_sam3_geom(body, cfg->img_size, &pr);
      int tid = 0;
      ec_sam3_result_t res;
      memset(&res, 0, sizeof res);
      int rc = ec_sam3_tracker_add_prompt(&s->tracker, img, cfg->img_size, cfg->img_size, &pr, &tid, &res);
      free(img);
      if (rc != 0) {
        ec_sam3_result_free(&res);
        ec_sam3_tracker_free(&s->tracker);
        ec_sam3_free(m);
        memset(s, 0, sizeof *s);
        pthread_mutex_unlock(&g_vision_mu);
        v_err_json(resp, resp_cap, "sam3 tracker prompt failed");
        return 500;
      }
      s->in_use = 1;
      s->session_id = g_vision_next_sid++;
      s->track_id = tid;
      s->last_used_seq = g_vision_lru_seq++;
      s->model = m;

      char mask_url[160] = {0};
      if (export_mask && res.n_dets > 0 && res.masks && res.masks[0] && art_dir && art_dir[0]) {
        uint32_t seq = atomic_fetch_add(&g_vision_art_seq, 1) + 1u;
        char mname[96], mfpath[PATH_MAX];
        snprintf(mname, sizeof mname, "vision_track_%d_f0_%u.png", s->session_id, seq);
        snprintf(mfpath, sizeof mfpath, "%s/%s", art_dir, mname);
        if (ec_p_export_mask_png(mfpath, res.masks[0], res.out_H, res.out_W, NULL) == 0) {
          snprintf(mask_url, sizeof mask_url, "/artifacts/%s", mname);
        }
      }
      ec_vjb_t jb = { resp, resp_cap, 0 };
      vjb_printf(&jb,
          "{\"ok\":true,\"action\":\"start\",\"session_id\":%d,\"track_id\":%d,"
          "\"frame_idx\":%d,\"mem_slots\":%d,\"presence_prob\":%.4f,\"n_dets\":%d,"
          "\"elapsed_ms\":%.3f,\"mask_url\":\"%s\",\"detections\":",
          s->session_id, s->track_id, s->tracker.frame_index,
          v_tracker_mem_slots(&s->tracker, s->track_id),
          res.presence_prob, res.n_dets, res.elapsed_ms, mask_url);
      v_write_sam3_dets_json(&jb, &res);
      vjb_printf(&jb, "}");
      ec_sam3_result_free(&res);
      pthread_mutex_unlock(&g_vision_mu);
      return 200;
    }

    if (!strcmp(action, "add_prompt")) {
      ec_vision_session_t *s = v_find_session_locked(sid_in);
      if (!s) {
        pthread_mutex_unlock(&g_vision_mu);
        v_err_json(resp, resp_cap, "track session not found");
        return 404;
      }
      const ec_sam3_cfg_t *cfg = ec_sam3_get_cfg(s->model);
      float *img = NULL; int ow = 0, oh = 0;
      char err[256] = {0};
      if (v_load_image_or_synth(img_spec, art_dir, body, cfg->img_size, cfg->img_size, &img, &ow, &oh, err) != 0) {
        pthread_mutex_unlock(&g_vision_mu);
        v_err_json(resp, resp_cap, err);
        return 400;
      }
      ec_sam3_prompt_t pr;
      memset(&pr, 0, sizeof pr);
      pr.text_prompt = text[0] ? text : NULL;
      pr.score_thresh = score_th;
      pr.presence_thresh = pres_th;
      v_parse_sam3_geom(body, cfg->img_size, &pr);
      int tid = 0;
      ec_sam3_result_t res;
      memset(&res, 0, sizeof res);
      int rc = ec_sam3_tracker_add_prompt(&s->tracker, img, cfg->img_size, cfg->img_size, &pr, &tid, &res);
      free(img);
      s->last_used_seq = g_vision_lru_seq++;
      ec_vjb_t jb = { resp, resp_cap, 0 };
      if (rc == 0) {
        vjb_printf(&jb,
            "{\"ok\":true,\"action\":\"add_prompt\",\"session_id\":%d,\"track_id\":%d,"
            "\"frame_idx\":%d,\"mem_slots\":%d,\"n_dets\":%d,\"elapsed_ms\":%.3f,\"detections\":",
            s->session_id, tid, s->tracker.frame_index,
            v_tracker_mem_slots(&s->tracker, tid), res.n_dets, res.elapsed_ms);
        v_write_sam3_dets_json(&jb, &res);
        vjb_printf(&jb, "}");
      } else {
        v_err_json(resp, resp_cap, "sam3 tracker add_prompt failed");
      }
      ec_sam3_result_free(&res);
      pthread_mutex_unlock(&g_vision_mu);
      return (rc == 0) ? 200 : 500;
    }

    if (!strcmp(action, "remove")) {
      ec_vision_session_t *s = v_find_session_locked(sid_in);
      int tid_rm = (int)ec_json_get_num(body, "track_id", 0.0);
      if (!s || ec_sam3_tracker_remove_track(&s->tracker, tid_rm) != 0) {
        pthread_mutex_unlock(&g_vision_mu);
        v_err_json(resp, resp_cap, "track session or track_id not found");
        return 404;
      }
      pthread_mutex_unlock(&g_vision_mu);
      snprintf(resp, resp_cap, "{\"ok\":true,\"action\":\"remove\",\"session_id\":%d,\"track_id\":%d}", sid_in, tid_rm);
      return 200;
    }

    if (!strcmp(action, "step")) {
      ec_vision_session_t *s = v_find_session_locked(sid_in);
      if (!s) {
        pthread_mutex_unlock(&g_vision_mu);
        v_err_json(resp, resp_cap, "track session not found");
        return 404;
      }
      if (s->is_bytetrack) {
        const ec_detect_cfg_t *dcfg = ec_detect_get_cfg(s->det_model);
        float *img = NULL; int ow = 0, oh = 0;
        char err[256] = {0};
        if (v_load_image_or_synth(img_spec, art_dir, body, dcfg->img_size, dcfg->img_size, &img, &ow, &oh, err) != 0) {
          pthread_mutex_unlock(&g_vision_mu);
          v_err_json(resp, resp_cap, err);
          return 400;
        }
        ec_detect_result_t dres = {0};
        ec_sam3_result_t sres = {0};
        int rc = ec_detect_run(s->det_model, img, dcfg->img_size, dcfg->img_size, text[0] ? text : NULL, 0.10f, 0.45f, 32, &dres);
        if (rc == 0) {
          rc = ec_bytetrack_sam3_step(&s->bt, s->model, img, dcfg->img_size, dcfg->img_size,
                                      dres.dets, dres.n_dets, 5, &sres);
        }
        free(img);
        s->last_used_seq = g_vision_lru_seq++;
        ec_vjb_t jb = { resp, resp_cap, 0 };
        if (rc == 0) {
          vjb_printf(&jb,
              "{\"ok\":true,\"action\":\"step\",\"mode\":\"bytetrack+sam3\",\"session_id\":%d,"
              "\"frame_idx\":%d,\"n_dets\":%d,\"elapsed_ms\":%.3f,\"detections\":",
              s->session_id, s->bt.frame_id, sres.n_dets, dres.elapsed_ms + sres.elapsed_ms);
          v_write_sam3_dets_json(&jb, &sres);
          vjb_printf(&jb, "}");
        } else {
          v_err_json(resp, resp_cap, "bytetrack+sam3 step failed");
        }
        ec_sam3_result_free(&sres);
        ec_detect_result_free(&dres);
        pthread_mutex_unlock(&g_vision_mu);
        return (rc == 0) ? 200 : 500;
      }
      const ec_sam3_cfg_t *cfg = ec_sam3_get_cfg(s->model);
      float *img = NULL; int ow = 0, oh = 0;
      char err[256] = {0};
      if (v_load_image_or_synth(img_spec, art_dir, body, cfg->img_size, cfg->img_size, &img, &ow, &oh, err) != 0) {
        pthread_mutex_unlock(&g_vision_mu);
        v_err_json(resp, resp_cap, err);
        return 400;
      }
      ec_sam3_result_t res;
      memset(&res, 0, sizeof res);
      int rc = ec_sam3_tracker_step(&s->tracker, img, cfg->img_size, cfg->img_size, &res);
      free(img);
      s->last_used_seq = g_vision_lru_seq++;
      char mask_url[160] = {0};
      if (rc == 0 && export_mask && res.n_dets > 0 && res.masks && res.masks[0] && art_dir && art_dir[0]) {
        uint32_t seq = atomic_fetch_add(&g_vision_art_seq, 1) + 1u;
        char mname[96], mfpath[PATH_MAX];
        snprintf(mname, sizeof mname, "vision_track_%d_f%d_%u.png", s->session_id, s->tracker.frame_index, seq);
        snprintf(mfpath, sizeof mfpath, "%s/%s", art_dir, mname);
        if (ec_p_export_mask_png(mfpath, res.masks[0], res.out_H, res.out_W, NULL) == 0) {
          snprintf(mask_url, sizeof mask_url, "/artifacts/%s", mname);
        }
      }
      ec_vjb_t jb = { resp, resp_cap, 0 };
      if (rc == 0) {
        vjb_printf(&jb,
            "{\"ok\":true,\"action\":\"step\",\"session_id\":%d,\"track_id\":%d,"
            "\"frame_idx\":%d,\"mem_slots\":%d,\"presence_prob\":%.4f,\"n_dets\":%d,"
            "\"elapsed_ms\":%.3f,\"mask_url\":\"%s\",\"detections\":",
            s->session_id, s->track_id, s->tracker.frame_index,
            v_tracker_mem_slots(&s->tracker, s->track_id),
            res.presence_prob, res.n_dets, res.elapsed_ms, mask_url);
        v_write_sam3_dets_json(&jb, &res);
        vjb_printf(&jb, "}");
      } else {
        v_err_json(resp, resp_cap, "sam3 tracker step failed");
      }
      ec_sam3_result_free(&res);
      pthread_mutex_unlock(&g_vision_mu);
      return (rc == 0) ? 200 : 500;
    }

    pthread_mutex_unlock(&g_vision_mu);
    v_err_json(resp, resp_cap, "invalid track action (expected start|add_prompt|step|remove|close|list)");
    return 400;
  }

  // 4. POST /v1/vision/detect (RT-DETR / RF-DETR / D-FINE / Grounding-DINO / OWL-v2 / YOLOv11-12)
  if (!strcmp(method, "POST") && !strcmp(path, "/v1/vision/detect")) {
    char model_spec[256], img_spec[512], text[256];
    ec_json_get_str(body, "model", model_spec, sizeof model_spec, "rtdetr");
    ec_json_get_str(body, "image", img_spec, sizeof img_spec, "synthetic");
    ec_json_get_str(body, "prompt", text, sizeof text, "");
    if (!text[0]) ec_json_get_str(body, "text", text, sizeof text, "red ball . dog . car");
    float score_th = v_clamp_unit(ec_json_get_num(body, "score_thresh", 0.25), 0.25f);
    float iou_th   = v_clamp_unit(ec_json_get_num(body, "iou_thresh", 0.45), 0.45f);
    double md_d    = ec_json_get_num(body, "max_dets", 32.0);
    int max_dets   = (isfinite(md_d) && md_d >= 1.0) ? ((md_d > 256.0) ? 256 : (int)md_d) : 32;

    pthread_mutex_lock(&g_vision_mu);
    if (v_ensure_ctx_locked() != 0) {
      pthread_mutex_unlock(&g_vision_mu);
      v_err_json(resp, resp_cap, "vision runtime init failed");
      return 500;
    }
    char mpath[PATH_MAX], err[256] = {0};
    if (v_resolve_or_synth_model_locked(model_spec, art_dir, models_dir, 0, mpath, err) != 0) {
      pthread_mutex_unlock(&g_vision_mu);
      v_err_json(resp, resp_cap, err);
      return 400;
    }
    ec_detect_model_t *m = NULL;
    if (ec_detect_load(&g_vision_ctx, mpath, &m, err, sizeof err) != 0) {
      pthread_mutex_unlock(&g_vision_mu);
      v_err_json(resp, resp_cap, err[0] ? err : "detector model load failed");
      return 400;
    }
    const ec_detect_cfg_t *cfg = ec_detect_get_cfg(m);
    if (cfg->arch == EC_P_ARCH_DEPTH_ANYTHING_V2 || cfg->arch == EC_P_ARCH_DEPTH_ANYTHING_V3 ||
        cfg->arch == EC_P_ARCH_DEPTH_PRO) {
      ec_detect_free(m);
      pthread_mutex_unlock(&g_vision_mu);
      v_err_json(resp, resp_cap, "depth model provided to /v1/vision/detect; use /v1/vision/depth");
      return 400;
    }
    float *img = NULL; int ow = 0, oh = 0;
    if (v_load_image_or_synth(img_spec, art_dir, body, cfg->img_size, cfg->img_size, &img, &ow, &oh, err) != 0) {
      ec_detect_free(m);
      pthread_mutex_unlock(&g_vision_mu);
      v_err_json(resp, resp_cap, err);
      return 400;
    }

    ec_detect_result_t res;
    memset(&res, 0, sizeof res);
    int rc = ec_detect_run(m, img, cfg->img_size, cfg->img_size, text[0] ? text : NULL,
                           score_th, iou_th, max_dets, &res);
    const char *arch_nm = ec_p_arch_name(cfg->arch);
    const char *be_nm = ec_p_dev_name(g_vision_ctx.dev);

    ec_vjb_t jb = { resp, resp_cap, 0 };
    if (rc == 0) {
      vjb_printf(&jb,
          "{\"ok\":true,\"arch\":\"%s\",\"backend\":\"%s\",\"n_dets\":%d,"
          "\"width\":%d,\"height\":%d,\"elapsed_ms\":%.3f,\"detections\":[",
          arch_nm, be_nm, res.n_dets, ow, oh, res.elapsed_ms);
      for (int i = 0; i < res.n_dets; i++) {
        if (i > 0) vjb_printf(&jb, ",");
        const ec_p_det_t *d = &res.dets[i];
        vjb_printf(&jb, "{\"box\":[%.2f,%.2f,%.2f,%.2f],\"score\":%.4f,\"class_id\":%d",
            d->x1, d->y1, d->x2, d->y2, d->score, d->class_id);
        if (d->has_obb) vjb_printf(&jb, ",\"angle_rad\":%.5f", d->angle_rad);
        if (res.keypoints && res.num_kpts > 0) {
          vjb_printf(&jb, ",\"keypoints\":[");
          const float *kp = res.keypoints + (size_t)i * (size_t)res.num_kpts * 3u;
          for (int k = 0; k < res.num_kpts; k++) {
            if (k > 0) vjb_printf(&jb, ",");
            vjb_printf(&jb, "[%.1f,%.1f,%.3f]", kp[k * 3 + 0], kp[k * 3 + 1], kp[k * 3 + 2]);
          }
          vjb_printf(&jb, "]");
        }
        vjb_printf(&jb, "}");
      }
      vjb_printf(&jb, "]}");
    } else {
      v_err_json(resp, resp_cap, "detector inference failed");
    }
    ec_detect_result_free(&res);
    free(img);
    ec_detect_free(m);
    pthread_mutex_unlock(&g_vision_mu);
    return (rc == 0) ? 200 : 500;
  }

  // 5. POST /v1/vision/depth (Depth Anything V2 / V3)
  if (!strcmp(method, "POST") && !strcmp(path, "/v1/vision/depth")) {
    char model_spec[256], img_spec[512];
    ec_json_get_str(body, "model", model_spec, sizeof model_spec, "depthv3");
    ec_json_get_str(body, "image", img_spec, sizeof img_spec, "synthetic");
    int export_png = ec_json_get_bool(body, "export_png", 1);

    pthread_mutex_lock(&g_vision_mu);
    if (v_ensure_ctx_locked() != 0) {
      pthread_mutex_unlock(&g_vision_mu);
      v_err_json(resp, resp_cap, "vision runtime init failed");
      return 500;
    }
    char mpath[PATH_MAX], err[256] = {0};
    if (v_resolve_or_synth_model_locked(model_spec, art_dir, models_dir, 0, mpath, err) != 0) {
      pthread_mutex_unlock(&g_vision_mu);
      v_err_json(resp, resp_cap, err);
      return 400;
    }
    ec_detect_model_t *m = NULL;
    if (ec_detect_load(&g_vision_ctx, mpath, &m, err, sizeof err) != 0) {
      pthread_mutex_unlock(&g_vision_mu);
      v_err_json(resp, resp_cap, err[0] ? err : "depth model load failed");
      return 400;
    }
    const ec_detect_cfg_t *cfg = ec_detect_get_cfg(m);
    if (cfg->arch != EC_P_ARCH_DEPTH_ANYTHING_V2 && cfg->arch != EC_P_ARCH_DEPTH_ANYTHING_V3 &&
        cfg->arch != EC_P_ARCH_DEPTH_PRO) {
      ec_detect_free(m);
      pthread_mutex_unlock(&g_vision_mu);
      v_err_json(resp, resp_cap, "non-depth model provided to /v1/vision/depth");
      return 400;
    }
    float *img = NULL; int ow = 0, oh = 0;
    if (v_load_image_or_synth(img_spec, art_dir, body, cfg->img_size, cfg->img_size, &img, &ow, &oh, err) != 0) {
      ec_detect_free(m);
      pthread_mutex_unlock(&g_vision_mu);
      v_err_json(resp, resp_cap, err);
      return 400;
    }
    ec_depth_result_t res;
    memset(&res, 0, sizeof res);
    int rc = ec_depth_run(m, img, cfg->img_size, cfg->img_size, &res);
    char depth_url[160] = {0};
    if (rc == 0 && export_png && res.depth && art_dir && art_dir[0]) {
      uint32_t seq = atomic_fetch_add(&g_vision_art_seq, 1) + 1u;
      char dname[96], dfpath[PATH_MAX];
      snprintf(dname, sizeof dname, "vision_depth_%u.png", seq);
      snprintf(dfpath, sizeof dfpath, "%s/%s", art_dir, dname);
      if (ec_p_export_depth_png(dfpath, res.depth, res.out_H, res.out_W) == 0) {
        snprintf(depth_url, sizeof depth_url, "/artifacts/%s", dname);
      }
    }
    const char *arch_nm = ec_p_arch_name(cfg->arch);
    const char *be_nm = ec_p_dev_name(g_vision_ctx.dev);
    if (rc == 0) {
      snprintf(resp, resp_cap,
          "{\"ok\":true,\"arch\":\"%s\",\"backend\":\"%s\",\"width\":%d,\"height\":%d,"
          "\"min_depth\":%.4f,\"max_depth\":%.4f,\"has_confidence\":%s,"
          "\"is_metric\":%s,\"focal_px\":%.2f,\"fov_deg\":%.2f,"
          "\"elapsed_ms\":%.3f,\"depth_url\":\"%s\"}",
          arch_nm, be_nm, res.out_W, res.out_H, res.min_depth, res.max_depth,
          res.confidence ? "true" : "false",
          res.is_metric ? "true" : "false", res.focal_px, res.fov_deg,
          res.elapsed_ms, depth_url);
    } else {
      v_err_json(resp, resp_cap, "depth inference failed");
    }
    ec_depth_result_free(&res);
    free(img);
    ec_detect_free(m);
    pthread_mutex_unlock(&g_vision_mu);
    return (rc == 0) ? 200 : 500;
  }

  v_err_json(resp, resp_cap, "unknown vision route");
  return 404;
}

#ifdef __cplusplus
}
#endif
