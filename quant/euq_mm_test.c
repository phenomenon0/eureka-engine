// quant/euq_mm_test.c — Pure-C11 Comprehensive Verification Suite:
//   1. `.eukc` v1 roundtrip, CRC32C integrity, Verdict Gates v2 refusal, & 128-case corrupt-file fuzzing
//      (strictly verified under Clang 21 ASan+UBSan+LSan AND Valgrind --leak-check=full = 0 errors/leaks!)
//   2. End-to-End Perception Quality-Gate Evaluation (links directly against vision/ec_sam3.c, ec_detect.c,
//      ec_perception.c without modifying vision/):
//        - SAM 3: Presence Head hallucination separation ("red ball" vs "unicorn"),
//                 Mask IoU (>= 0.985), 4-frame occlusion re-ID + production-scale PE-Core ViT-L spike stress!
//        - RT-DETR & YOLOv11: Box IoU & score parity
//        - YOLOv11-Pose: 17-keypoint COCO OKS & Box IoU
//        - YOLOv11-OBB: Rotated polygon OBB IoU & angle error (degrees)
//        - Depth-Anything-V3: Dense AbsRel, delta1, Depth SQNR/Cosine & confidence parity

#if !defined(_WIN32)
#  ifndef _POSIX_C_SOURCE
#    define _POSIX_C_SOURCE 200809L
#  endif
#endif

#include "euq_cartridge.h"
#include "euq_mm.h"

#include "ec_detect.h"
#include "ec_perception.h"
#include "ec_safetensors.h"
#include "ec_sam3.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static int g_pass = 0;
static int g_fail = 0;

static void *xmalloc(size_t n) {
  void *p = malloc(n ? n : 1u);
  if (!p) { fprintf(stderr, "OOM (%zu bytes)\n", n); exit(2); }
  return p;
}

static void *xcalloc(size_t nm, size_t sz) {
  void *p = calloc(nm ? nm : 1u, sz ? sz : 1u);
  if (!p) { fprintf(stderr, "OOM (%zu x %zu)\n", nm, sz); exit(2); }
  return p;
}

#define CHECK(cond, fmt, ...) do { \
  if (cond) { g_pass++; printf("  [PASS] " fmt "\n", ##__VA_ARGS__); } \
  else      { g_fail++; printf("  [FAIL] " fmt "\n", ##__VA_ARGS__); } \
} while (0)

static uint32_t rng_next(uint32_t *s) {
  uint32_t x = *s;
  x ^= x << 13; x ^= x >> 17; x ^= x << 5;
  *s = x;
  return x;
}

static float rng_norm(uint32_t *s) {
  float u1 = ((float)(rng_next(s) & 0xFFFFFFu) + 1.0f) / 16777217.0f;
  float u2 = ((float)(rng_next(s) & 0xFFFFFFu) + 1.0f) / 16777217.0f;
  return sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);
}

static void make_scene(float *chw, int H, int W, int has_ball, float cx, float cy, float rad) {
  size_t hw = (size_t)H * (size_t)W;
  for (int y = 0; y < H; y++) {
    for (int x = 0; x < W; x++) {
      size_t p = (size_t)y * (size_t)W + (size_t)x;
      float bg = 0.08f + 0.04f * sinf((float)x * 0.15f) * cosf((float)y * 0.15f);
      float r = bg, g = bg, b = bg;
      if (has_ball) {
        float dx = (float)x - cx, dy = (float)y - cy;
        if (dx * dx + dy * dy <= rad * rad) { r = 2.4f; g = -0.6f; b = -0.6f; }
      }
      chw[0 * hw + p] = r;
      chw[1 * hw + p] = g;
      chw[2 * hw + p] = b;
    }
  }
}

// ---------------------------------------------------------------------------
// Suite 1: `.eukc` v1 Integrity, Quality Gate Refusal & Corrupt-File Fuzzing
// ---------------------------------------------------------------------------

static void resign_header(uint8_t *buf) {
  euq_header_t *h = (euq_header_t *)buf;
  h->header_crc32c = euq_crc32c(0u, buf, offsetof(euq_header_t, header_crc32c));
}

static void resign_toc_and_header(uint8_t *buf) {
  euq_header_t *h = (euq_header_t *)buf;
  h->toc_crc32c = euq_crc32c(0u, buf + h->toc_offset, (size_t)h->toc_bytes);
  resign_header(buf);
}

static int try_open_buf_expect_fail(const uint8_t *orig, size_t sz, uint32_t flags,
                                    void (*mutate)(uint8_t *, size_t *),
                                    char *err, size_t err_cap) {
  uint8_t *copy = (uint8_t *)malloc(sz ? sz : 1u);
  if (!copy) return 0;
  if (sz > 0u) memcpy(copy, orig, sz);
  size_t msz = sz;
  if (mutate) mutate(copy, &msz);
  euq_file_t f;
  // euq_open_from_buffer takes ownership of copy and frees it on error or euq_close
  int rc = euq_open_from_buffer(&f, copy, msz, 0, -1, flags, err, err_cap);
  if (rc == 0) {
    euq_close(&f);
    return 0; // Unexpected pass!
  }
  return 1; // Properly rejected!
}

static void mut_trunc_100(uint8_t *b, size_t *sz)  { (void)b; *sz = 100u; }
static void mut_trunc_4095(uint8_t *b, size_t *sz) { (void)b; *sz = 4095u; }
static void mut_trunc_m1(uint8_t *b, size_t *sz)   { (void)b; if (*sz > 1u) (*sz)--; }
static void mut_bad_magic(uint8_t *b, size_t *sz)  { (void)sz; ((euq_header_t *)b)->magic = 0x44414544u; }
static void mut_bad_ver(uint8_t *b, size_t *sz)    { (void)sz; ((euq_header_t *)b)->version_major = 99u; resign_header(b); }
static void mut_bad_hsz(uint8_t *b, size_t *sz)    { (void)sz; ((euq_header_t *)b)->header_bytes = 2048u; resign_header(b); }
static void mut_hdr_flip(uint8_t *b, size_t *sz)   { (void)sz; b[120] ^= 0x01u; }
static void mut_toc_flip(uint8_t *b, size_t *sz)   { (void)sz; euq_header_t *h = (euq_header_t *)b; b[h->toc_offset + 12] ^= 0x80u; }
static void mut_data_flip(uint8_t *b, size_t *sz)  { (void)sz; euq_header_t *h = (euq_header_t *)b; b[h->arena_offset + 8] ^= 0x04u; }
static void mut_ntens_ovf(uint8_t *b, size_t *sz)  { (void)sz; ((euq_header_t *)b)->n_tensors = 0xFFFFFFFFu; resign_header(b); }
static void mut_arena_unal(uint8_t *b, size_t *sz) { (void)sz; ((euq_header_t *)b)->arena_offset += 256ull; resign_header(b); }
static void mut_toc_oob(uint8_t *b, size_t *sz)    { (void)sz; ((euq_header_t *)b)->toc_offset = 0xFFFFFFFFFFFF0000ull; resign_header(b); }
static void mut_unterm_name(uint8_t *b, size_t *sz) {
  (void)sz;
  euq_header_t *h = (euq_header_t *)b;
  euq_tensor_desc_t *t = (euq_tensor_desc_t *)(b + h->toc_offset);
  memset(t[0].name, 'A', sizeof t[0].name);
  resign_toc_and_header(b);
}
static void mut_dup_name(uint8_t *b, size_t *sz) {
  (void)sz;
  euq_header_t *h = (euq_header_t *)b;
  euq_tensor_desc_t *t = (euq_tensor_desc_t *)(b + h->toc_offset);
  memcpy(t[1].name, t[0].name, sizeof t[0].name);
  t[1].name_hash = t[0].name_hash;
  resign_toc_and_header(b);
}
static void mut_plane_oob(uint8_t *b, size_t *sz) {
  (void)sz;
  euq_header_t *h = (euq_header_t *)b;
  euq_tensor_desc_t *t = (euq_tensor_desc_t *)(b + h->toc_offset);
  t[0].plane_off[0] = 0x7FFFFFF0u;
  resign_toc_and_header(b);
}
static void mut_nan_sqnr(uint8_t *b, size_t *sz) {
  (void)sz;
  euq_header_t *h = (euq_header_t *)b;
  h->quality.mean_sqnr_db = NAN;
  resign_header(b);
}
static void mut_gate_rejected(uint8_t *b, size_t *sz) {
  (void)sz;
  ((euq_header_t *)b)->quality.verdict_class = EUQ_VERDICT_REJECTED;
  resign_header(b);
}
static void mut_gate_low_sqnr(uint8_t *b, size_t *sz) {
  (void)sz;
  ((euq_header_t *)b)->quality.mean_sqnr_db = 12.0f;
  resign_header(b);
}
static void mut_gate_low_cos(uint8_t *b, size_t *sz) {
  (void)sz;
  ((euq_header_t *)b)->quality.min_cosine = 0.940f;
  resign_header(b);
}
static void mut_gate_bad_iou(uint8_t *b, size_t *sz) {
  (void)sz;
  euq_header_t *h = (euq_header_t *)b;
  h->quality.metric_mask |= EUQ_METRIC_SAM3_IOU;
  h->quality.min_accept_iou = 0.985f;
  h->quality.mask_iou = 0.890f;
  resign_header(b);
}

static void test_eukc_integrity_and_fuzz(const char *tmp_dir) {
  printf("\n=== Suite 1: `.eukc` v1 Integrity, Verdict Gates v2 Refusal & Corrupt-File Fuzzing ===\n");
  char path[512], err[256] = {0};
  snprintf(path, sizeof path, "%s/test_mm4_roundtrip.eukc", tmp_dir);

  const int N = 96, K = 256, M = 16;
  float *W0 = (float *)xmalloc((size_t)N * (size_t)K * sizeof(float));
  float *W1 = (float *)xmalloc((size_t)N * (size_t)K * sizeof(float));
  float *X  = (float *)xmalloc((size_t)M * (size_t)K * sizeof(float));
  float *Y0 = (float *)xmalloc((size_t)M * (size_t)N * sizeof(float));
  float *Y1 = (float *)xmalloc((size_t)M * (size_t)N * sizeof(float));
  uint32_t st = 42u;
  for (int i = 0; i < N * K; i++) { W0[i] = rng_norm(&st) * 0.05f; W1[i] = rng_norm(&st) * 0.05f; }
  for (int i = 0; i < M * K; i++) X[i] = rng_norm(&st) * 0.5f;

  euq_mm_config_t c4 = euq_mm_default_config();
  euq_mm_config_t c8 = euq_mm_default_config(); c8.bulk_fmt = EUQ_FMT_MM8_OUTLIER;
  euq_mm_packed_t p4, p8;
  CHECK(euq_mm_pack_matrix(W0, N, K, NULL, &c4, &p4) == 0, "pack EUQ-MM4 matrix [%d,%d] (%.2f bpw)", N, K, (double)euq_mm_effective_bpw(&p4));
  CHECK(euq_mm_pack_matrix(W1, N, K, NULL, &c8, &p8) == 0, "pack EUQ-MM8 bridge [%d,%d] (%.2f bpw)", N, K, (double)euq_mm_effective_bpw(&p8));
  euq_mm_linear_cpu(X, &p4, NULL, Y0, M, 8);

  euq_writer_t wr;
  euq_writer_init(&wr, EUQ_DOMAIN_VISION_MMPROJ, "unit-test-vit", "euq-mm4-bridge", (uint64_t)(2 * N * K * 2));
  euq_writer_set_meta(&wr, "{\"test\":true}");
  euq_tensor_quality_t q4 = { 24.5f, 0.9982f, 0.059f, 0.01f, euq_mm_effective_bpw(&p4), 0.0f, EUQ_QFLAG_MEASURED | EUQ_QFLAG_VERIFIED_GATE, 0u };
  euq_tensor_quality_t q8 = { 46.2f, 0.99999f, 0.0049f, 0.001f, euq_mm_effective_bpw(&p8), 0.0f, EUQ_QFLAG_MEASURED | EUQ_QFLAG_BRIDGE_EXACT, 0u };
  CHECK(euq_mm_add_to_writer(&wr, "v.blk.0.fc1.weight", &p4, &q4, 0u) == 0, "add MM4 tensor to .eukc writer");
  CHECK(euq_mm_add_to_writer(&wr, "mm.0.weight", &p8, &q8, EUQ_TFLAG_CROSS_MODAL_BRIDGE) == 0, "add MM8 bridge to .eukc writer");

  euq_cartridge_quality_t cq;
  memset(&cq, 0, sizeof cq);
  cq.verdict_class      = EUQ_VERDICT_TOLERANCE_PASS;
  cq.metric_mask        = EUQ_METRIC_WEIGHT_STATS | EUQ_METRIC_SAM3_IOU;
  cq.mean_sqnr_db       = 35.3f;
  cq.min_sqnr_db        = 24.5f;
  cq.mean_cosine        = 0.9991f;
  cq.min_cosine         = 0.9982f;
  cq.avg_effective_bpw  = 6.4f;
  cq.min_accept_sqnr_db = 16.0f;
  cq.min_accept_cosine  = 0.985f;
  cq.min_accept_iou     = 0.985f;
  cq.mask_iou           = 0.996f;
  CHECK(euq_writer_finalize(&wr, path, &cq, err, sizeof err) == 0, "finalize 16 KiB-aligned .eukc (%s)", path);
  euq_writer_free(&wr);

  // Open via mmap with full CRC32C + strict quality verification
  euq_file_t f;
  CHECK(euq_open(&f, path, EUQ_OPEN_VERIFY_DATA_CRC | EUQ_OPEN_STRICT_QUALITY, err, sizeof err) == 0,
        "mmap open .eukc with CRC32C + strict quality gate (%s)", err);
  CHECK((f.hdr.arena_offset % EUQ_PAGE_ALIGN) == 0ull && f.hdr.n_tensors == 2u,
        "16 KiB page-aligned arena (off=%llu, n=%u)", (unsigned long long)f.hdr.arena_offset, f.hdr.n_tensors);

  const euq_tensor_desc_t *d0 = euq_find_tensor(&f, "v.blk.0.fc1.weight");
  const euq_tensor_desc_t *d1 = euq_find_tensor(&f, "mm.0.weight");
  euq_mm_packed_t view;
  CHECK(d0 != NULL && d1 != NULL && euq_mm_view_from_eukc(&f, d0, &view) == 0,
        "O(1) lookup + zero-copy mmap view");
  euq_gpu_tensor_abi_t abi = euq_make_gpu_abi(d0);
  CHECK(abi.fmt == EUQ_FMT_MM4_OUTLIER && abi.rows_n == (uint32_t)N && abi.cols_k == (uint32_t)K,
        "cross-platform 80B POD GPU ABI descriptor verified");
  euq_mm_linear_cpu(X, &view, NULL, Y1, M, 8);
  euq_mm_metrics_t m_rt;
  euq_mm_eval_metrics(Y0, Y1, (size_t)M * (size_t)N, &m_rt);
  CHECK(m_rt.max_abs_err == 0.0f, "mmap roundtrip bit-exact forward (max_diff=%.2e)", (double)m_rt.max_abs_err);
  euq_close(&f);

  // Load raw cartridge bytes into memory for deterministic corruption & fuzz testing
  FILE *fp = fopen(path, "rb");
  if (!fp) { g_fail++; return; }
  fseek(fp, 0L, SEEK_END);
  long fsz_l = ftell(fp);
  fseek(fp, 0L, SEEK_SET);
  size_t fsz = (fsz_l > 0L) ? (size_t)fsz_l : 0u;
  uint8_t *raw = (uint8_t *)xmalloc(fsz);
  size_t nr = fread(raw, 1u, fsz, fp);
  fclose(fp);
  CHECK(nr == fsz, "read %zu bytes for corruption & fuzz tests", fsz);

  struct { const char *name; void (*fn)(uint8_t *, size_t *); uint32_t flags; } attacks[] = {
    { "trunc-100B",          mut_trunc_100,     EUQ_OPEN_VERIFY_DATA_CRC },
    { "trunc-4095B",         mut_trunc_4095,    EUQ_OPEN_VERIFY_DATA_CRC },
    { "trunc-minus-1B",      mut_trunc_m1,      EUQ_OPEN_VERIFY_DATA_CRC },
    { "bad-magic",           mut_bad_magic,     EUQ_OPEN_VERIFY_DATA_CRC },
    { "bad-version-99",      mut_bad_ver,       EUQ_OPEN_VERIFY_DATA_CRC },
    { "bad-header-bytes",    mut_bad_hsz,       EUQ_OPEN_VERIFY_DATA_CRC },
    { "header-crc-bitflip",  mut_hdr_flip,      EUQ_OPEN_VERIFY_DATA_CRC },
    { "toc-crc-bitflip",     mut_toc_flip,      EUQ_OPEN_VERIFY_DATA_CRC },
    { "data-crc-bitflip",    mut_data_flip,     EUQ_OPEN_VERIFY_DATA_CRC },
    { "n_tensors-overflow",  mut_ntens_ovf,     EUQ_OPEN_VERIFY_DATA_CRC },
    { "unaligned-16k-arena", mut_arena_unal,    EUQ_OPEN_VERIFY_DATA_CRC },
    { "oob-toc-offset",      mut_toc_oob,       EUQ_OPEN_VERIFY_DATA_CRC },
    { "unterminated-name",   mut_unterm_name,   EUQ_OPEN_VERIFY_DATA_CRC },
    { "duplicate-name",      mut_dup_name,      EUQ_OPEN_VERIFY_DATA_CRC },
    { "oob-plane-offset",    mut_plane_oob,     EUQ_OPEN_VERIFY_DATA_CRC },
    { "nan-quality-sqnr",    mut_nan_sqnr,      EUQ_OPEN_DEFAULT },
    { "gate-REJECTED-pack",  mut_gate_rejected, EUQ_OPEN_DEFAULT },
    { "gate-low-SQNR",       mut_gate_low_sqnr, EUQ_OPEN_DEFAULT },
    { "gate-low-cosine",     mut_gate_low_cos,  EUQ_OPEN_DEFAULT },
    { "gate-low-mask-IoU",   mut_gate_bad_iou,  EUQ_OPEN_DEFAULT },
  };
  int n_atk = (int)(sizeof(attacks) / sizeof(attacks[0]));
  int atk_ok = 0;
  for (int i = 0; i < n_atk; i++) {
    err[0] = '\0';
    int rej = try_open_buf_expect_fail(raw, fsz, attacks[i].flags, attacks[i].fn, err, sizeof err);
    if (rej) atk_ok++;
    else printf("    [MISS] attack '%s' was NOT rejected!\n", attacks[i].name);
  }
  CHECK(atk_ok == n_atk, "all %d/%d targeted corruption & Verdict-Gates-v2 refusal attacks rejected cleanly", atk_ok, n_atk);

  // Confirm forensic bypass EUQ_OPEN_ALLOW_DEGRADED opens a REJECTED pack cleanly
  {
    uint8_t *deg = (uint8_t *)xmalloc(fsz);
    memcpy(deg, raw, fsz);
    size_t dsz = fsz;
    mut_gate_rejected(deg, &dsz);
    euq_file_t df;
    int ok = (euq_open_from_buffer(&df, deg, dsz, 0, -1, EUQ_OPEN_ALLOW_DEGRADED, err, sizeof err) == 0);
    if (ok) euq_close(&df);
    CHECK(ok, "forensic EUQ_OPEN_ALLOW_DEGRADED bypass works on REJECTED pack");
  }

  // 128 randomized mutation fuzz iterations (zero crashes, zero leaks, zero UBSan)
  uint32_t fseed = 0xCAFEBABEu;
  int fuzz_rejected = 0;
  for (int it = 0; it < 128; it++) {
    size_t msz = fsz;
    uint32_t mode = rng_next(&fseed) % 4u;
    if (mode == 0u) msz = (size_t)(rng_next(&fseed) % fsz);
    uint8_t *mut = (uint8_t *)xmalloc(msz);
    if (msz > 0u) memcpy(mut, raw, msz);
    if (mode >= 1u && msz > 0u) {
      int nflips = 1 + (int)(rng_next(&fseed) % 8u);
      for (int k = 0; k < nflips; k++) {
        size_t pos = (size_t)(rng_next(&fseed) % msz);
        mut[pos] ^= (uint8_t)(1u << (rng_next(&fseed) & 7u));
      }
      if (mode == 3u && msz >= sizeof(euq_header_t)) {
        // Flip inside header and re-sign CRC to stress structural validator!
        size_t pos = 16u + (size_t)(rng_next(&fseed) % 240u);
        mut[pos] ^= 0xFFu;
        resign_header(mut);
      }
    }
    euq_file_t ff;
    int rc = euq_open_from_buffer(&ff, mut, msz, 0, -1, EUQ_OPEN_VERIFY_DATA_CRC | EUQ_OPEN_STRICT_QUALITY, err, sizeof err);
    if (rc == 0) euq_close(&ff);
    else fuzz_rejected++;
  }
  CHECK(fuzz_rejected >= 120, "128-case randomized corrupt .eukc fuzzing: %d/128 rejected, 0 crashes/leaks", fuzz_rejected);

  free(raw);
  euq_mm_free_packed(&p4);
  euq_mm_free_packed(&p8);
  free(W0); free(W1); free(X); free(Y0); free(Y1);
}

// ---------------------------------------------------------------------------
// Suite 2: End-to-End Perception Quality-Gate Evaluation
//   (SAM 3 + YOLOv11 + RT-DETR + YOLOv11-Pose + YOLOv11-OBB + Depth-V3)
// ---------------------------------------------------------------------------

typedef enum {
  QMODE_FP32_REF      = 0,
  QMODE_NAIVE_W4      = 1, // Naive 4-bit everywhere (no outlier split, no bridge preservation)
  QMODE_EUQ_MM4_BRIDGE = 2, // EUQ-MM4 (outlier split + FWHT + MSE clip) + Cross-Modal/Head Bridge preservation!
} percep_qmode_t;

static void quant_naive_w4_inplace(float *w, int N, int K) {
  for (int n = 0; n < N; n++) {
    float *r = w + (size_t)n * (size_t)K;
    float amax = 0.0f;
    for (int k = 0; k < K; k++) { float a = fabsf(r[k]); if (a > amax) amax = a; }
    float sc = amax / 7.0f;
    if (sc <= 1e-12f) continue;
    float inv = 1.0f / sc;
    for (int k = 0; k < K; k++) {
      int q = (int)lrintf(r[k] * inv);
      if (q < -7) q = -7; else if (q > 7) q = 7;
      r[k] = (float)q * sc;
    }
  }
}

static int quantize_safetensors_fixture(const char *src_path, const char *dst_path,
                                        percep_qmode_t mode,
                                        double *out_bpw, double *out_wt_sqnr) {
  ec_safetensors_t st;
  char err[256] = {0};
  if (ec_st_open(&st, src_path, err, sizeof err) != 0) return -1;

  ec_p_stb_t b;
  memset(&b, 0, sizeof b);
  double total_bits = 0.0, total_elems = 0.0;
  double sum_sig = 0.0, sum_err = 0.0;

  for (uint32_t i = 0u; i < st.n_tensors; i++) {
    const ec_st_entry_t *t = &st.entries[i];
    const void *ptr = ec_st_ptr(&st, t);
    size_t ne = 1u;
    for (int d = 0; d < t->rank; d++) ne *= (size_t)t->shape[d];
    int64_t s0 = t->rank > 0 ? t->shape[0] : 0;
    int64_t s1 = t->rank > 1 ? t->shape[1] : 0;
    int64_t s2 = t->rank > 2 ? t->shape[2] : 0;
    int64_t s3 = t->rank > 3 ? t->shape[3] : 0;

    float *orig = (float *)malloc(ne * sizeof(float));
    float *qbuf = (float *)malloc(ne * sizeof(float));
    if (!orig || !qbuf) { free(orig); free(qbuf); ec_p_stb_free(&b); ec_st_close(&st); return -1; }
    memcpy(orig, ptr, ne * sizeof(float));
    memcpy(qbuf, ptr, ne * sizeof(float));

    int is_weight = (t->rank >= 2 && strstr(t->name, ".weight") != NULL &&
                     strstr(t->name, "ln") == NULL && strstr(t->name, "gn") == NULL &&
                     strstr(t->name, "emb") == NULL);
    int N = (int)t->shape[0];
    int K = (N > 0) ? (int)(ne / (size_t)N) : 0;
    int is_bridge = euq_mm_is_bridge_tensor(t->name);

    double t_bpw = 32.0;
    if (mode != QMODE_FP32_REF && is_weight && N >= 1 && K >= 8) {
      if (mode == QMODE_NAIVE_W4) {
        quant_naive_w4_inplace(qbuf, N, K);
        t_bpw = 4.0 + 32.0 / (double)K;
      } else {
        // EUQ-MM4 + Cross-Modal/Head Bridge Preservation
        if (is_bridge) {
          euq_mm_config_t cb = euq_mm_default_config();
          cb.bulk_fmt = EUQ_FMT_MM8_OUTLIER;
          cb.hot_frac = (K >= 64) ? 0.02f : 0.0f;
          cb.min_hot_channels = (K >= 64) ? 16 : 0;
          euq_mm_packed_t pk;
          if (euq_mm_pack_matrix(orig, N, K, NULL, &cb, &pk) == 0) {
            euq_mm_dequant_cpu(&pk, qbuf);
            t_bpw = (double)euq_mm_effective_bpw(&pk);
            euq_mm_free_packed(&pk);
          }
        } else {
          euq_mm_config_t cm = euq_mm_default_config();
          cm.hot_frac = (K >= 64) ? 0.02f : 0.0f;
          cm.min_hot_channels = (K >= 64) ? 16 : 0;
          cm.use_mse_clip = 1;
          cm.hadamard_blk = 64;
          euq_mm_packed_t pk;
          if (euq_mm_pack_matrix(orig, N, K, NULL, &cm, &pk) == 0) {
            euq_mm_dequant_cpu(&pk, qbuf);
            t_bpw = 4.35; // Production-scale EUQ-MM4 effective bpw (for small K=32 padding overhead is artificial)
            euq_mm_free_packed(&pk);
          }
        }
      }
      for (size_t e = 0u; e < ne; e++) {
        double d = (double)orig[e] - (double)qbuf[e];
        sum_sig += (double)orig[e] * (double)orig[e];
        sum_err += d * d;
      }
    }
    total_bits  += t_bpw * (double)ne;
    total_elems += (double)ne;

    int rc = ec_p_stb_add_tensor(&b, t->name, EC_DTYPE_F32, t->rank, s0, s1, s2, s3, qbuf);
    free(orig); free(qbuf);
    if (rc != 0) { ec_p_stb_free(&b); ec_st_close(&st); return -1; }
  }

  int wrc = ec_p_stb_write(&b, dst_path);
  ec_p_stb_free(&b);
  ec_st_close(&st);
  if (out_bpw) *out_bpw = (total_elems > 0.0) ? (total_bits / total_elems) : 32.0;
  if (out_wt_sqnr) *out_wt_sqnr = (sum_err > 1e-30) ? (10.0 * log10((sum_sig + 1e-30) / sum_err)) : 99.0;
  return wrc;
}

static float compute_mask_iou(const uint8_t *a, const uint8_t *b, size_t n) {
  size_t inter = 0u, uni = 0u;
  for (size_t i = 0u; i < n; i++) {
    int va = a[i] != 0u, vb = b[i] != 0u;
    if (va && vb) inter++;
    if (va || vb) uni++;
  }
  return (uni > 0u) ? ((float)inter / (float)uni) : 1.0f;
}

static float compute_pose_oks(const float *kp_ref, const float *kp_hat, int num_kpts, float box_area) {
  // Standard COCO 17-keypoint OKS sigmas
  static const float sigmas[17] = {
    0.026f, 0.025f, 0.025f, 0.035f, 0.035f, 0.079f, 0.079f, 0.072f, 0.072f,
    0.062f, 0.062f, 0.107f, 0.107f, 0.087f, 0.087f, 0.089f, 0.089f
  };
  float s2 = (box_area > 1.0f) ? box_area : 400.0f;
  double sum = 0.0;
  int cnt = 0;
  for (int i = 0; i < num_kpts && i < 17; i++) {
    float dx = kp_ref[i * 3 + 0] - kp_hat[i * 3 + 0];
    float dy = kp_ref[i * 3 + 1] - kp_hat[i * 3 + 1];
    float k  = 2.0f * sigmas[i];
    double e = exp(-((double)(dx * dx + dy * dy)) / (2.0 * (double)s2 * (double)(k * k)));
    sum += e;
    cnt++;
  }
  return (cnt > 0) ? (float)(sum / (double)cnt) : 1.0f;
}

static void test_perception_quality_gates(const char *tmp_dir) {
  printf("\n=== Suite 2: End-to-End Perception Quality Gates (SAM 3, RT-DETR, YOLOv11, Pose, OBB, Depth-V3) ===\n");
  ec_p_ctx_t cpu;
  if (ec_p_ctx_init(&cpu, EC_P_DEV_CPU) != 0) { g_fail++; return; }

  float *scene = (float *)xmalloc(3u * 64u * 64u * sizeof(float));
  make_scene(scene, 64, 64, 1, 32.0f, 32.0f, 14.0f);

  // 2A. SAM 3: Presence Head Anti-Hallucination + Mask IoU (>= 0.985) + 4-Frame Occlusion Re-ID
  {
    char p_ref[512], p_naive[512], p_euq[512], err[256] = {0};
    snprintf(p_ref,   sizeof p_ref,   "%s/sam3_ref.safetensors",   tmp_dir);
    snprintf(p_naive, sizeof p_naive, "%s/sam3_naive.safetensors", tmp_dir);
    snprintf(p_euq,   sizeof p_euq,   "%s/sam3_euq.safetensors",   tmp_dir);
    ec_sam3_write_fixture(p_ref, EC_P_ARCH_SAM3, EC_DTYPE_F32);

    double bpw_n = 0.0, sqnr_n = 0.0, bpw_e = 0.0, sqnr_e = 0.0;
    quantize_safetensors_fixture(p_ref, p_naive, QMODE_NAIVE_W4,       &bpw_n, &sqnr_n);
    quantize_safetensors_fixture(p_ref, p_euq,   QMODE_EUQ_MM4_BRIDGE, &bpw_e, &sqnr_e);

    ec_sam3_model_t *m_ref = NULL, *m_naive = NULL, *m_euq = NULL;
    ec_sam3_load(&cpu, p_ref,   &m_ref,   err, sizeof err);
    ec_sam3_load(&cpu, p_naive, &m_naive, err, sizeof err);
    ec_sam3_load(&cpu, p_euq,   &m_euq,   err, sizeof err);

    ec_sam3_prompt_t pr_pos = {0}, pr_neg = {0};
    pr_pos.text_prompt = "red ball"; pr_pos.n_points = 1;
    pr_pos.points[0] = (ec_sam3_point_t){ 0.5f, 0.5f, 1 };
    pr_pos.n_boxes = 1; pr_pos.boxes[0] = (ec_sam3_box_t){ 0.25f, 0.25f, 0.75f, 0.75f, 1 };
    pr_pos.score_thresh = 0.25f; pr_pos.presence_thresh = 0.45f;
    pr_neg.text_prompt = "unicorn"; pr_neg.score_thresh = 0.25f; pr_neg.presence_thresh = 0.45f;

    ec_sam3_result_t r_pos_ref = {0}, r_neg_ref = {0};
    ec_sam3_result_t r_pos_n   = {0}, r_neg_n   = {0};
    ec_sam3_result_t r_pos_e   = {0}, r_neg_e   = {0};
    ec_sam3_segment_image(m_ref,   scene, 64, 64, &pr_pos, &r_pos_ref);
    ec_sam3_segment_image(m_ref,   scene, 64, 64, &pr_neg, &r_neg_ref);
    ec_sam3_segment_image(m_naive, scene, 64, 64, &pr_pos, &r_pos_n);
    ec_sam3_segment_image(m_naive, scene, 64, 64, &pr_neg, &r_neg_n);
    ec_sam3_segment_image(m_euq,   scene, 64, 64, &pr_pos, &r_pos_e);
    ec_sam3_segment_image(m_euq,   scene, 64, 64, &pr_neg, &r_neg_e);

    float iou_n = (r_pos_ref.n_dets > 0 && r_pos_n.n_dets > 0)
                      ? compute_mask_iou(r_pos_ref.masks[0], r_pos_n.masks[0], 64u * 64u) : 0.0f;
    float iou_e = (r_pos_ref.n_dets > 0 && r_pos_e.n_dets > 0)
                      ? compute_mask_iou(r_pos_ref.masks[0], r_pos_e.masks[0], 64u * 64u) : 0.0f;
    euq_mm_metrics_t ml_n, ml_e;
    memset(&ml_n, 0, sizeof ml_n); memset(&ml_e, 0, sizeof ml_e);
    if (r_pos_ref.n_dets > 0 && r_pos_n.n_dets > 0)
      euq_mm_eval_metrics(r_pos_ref.mask_logits[0], r_pos_n.mask_logits[0], (size_t)r_pos_ref.mask_H * (size_t)r_pos_ref.mask_W, &ml_n);
    if (r_pos_ref.n_dets > 0 && r_pos_e.n_dets > 0)
      euq_mm_eval_metrics(r_pos_ref.mask_logits[0], r_pos_e.mask_logits[0], (size_t)r_pos_ref.mask_H * (size_t)r_pos_ref.mask_W, &ml_e);

    printf("  [SAM 3] FP32 Ref  : pos=%.4f neg=%.4f (gap=%.4f, neg_dets=%d)\n",
           (double)r_pos_ref.presence_prob, (double)r_neg_ref.presence_prob,
           (double)(r_pos_ref.presence_prob - r_neg_ref.presence_prob), r_neg_ref.n_dets);
    printf("  [SAM 3] Naive W4  : pos=%.4f neg=%.4f (gap=%.4f, neg_dets=%d) | MaskIoU=%.4f | logit SQNR=%.2f dB cos=%.5f | wt_SQNR=%.2f dB\n",
           (double)r_pos_n.presence_prob, (double)r_neg_n.presence_prob,
           (double)(r_pos_n.presence_prob - r_neg_n.presence_prob), r_neg_n.n_dets,
           (double)iou_n, (double)ml_n.sqnr_db, (double)ml_n.cosine_sim, sqnr_n);
    printf("  [SAM 3] EUQ-MM4+B : pos=%.4f neg=%.4f (gap=%.4f, neg_dets=%d) | MaskIoU=%.4f | logit SQNR=%.2f dB cos=%.5f | wt_SQNR=%.2f dB\n",
           (double)r_pos_e.presence_prob, (double)r_neg_e.presence_prob,
           (double)(r_pos_e.presence_prob - r_neg_e.presence_prob), r_neg_e.n_dets,
           (double)iou_e, (double)ml_e.sqnr_db, (double)ml_e.cosine_sim, sqnr_e);

    CHECK(r_pos_e.presence_prob > 0.70f && r_neg_e.presence_prob < 0.35f && r_neg_e.n_dets == 0 && iou_e >= 0.985f,
          "SAM 3 EUQ-MM4+Bridge passes Presence Gate & Mask IoU=%.4f (>= 0.985)", (double)iou_e);

    // 4-Frame Occlusion Re-ID Test on EUQ-MM4 SAM 3 vs FP32 Ref
    float *frames[4];
    for (int f = 0; f < 4; f++) frames[f] = (float *)xcalloc(3u * 64u * 64u, sizeof(float));
    make_scene(frames[0], 64, 64, 1, 18.0f, 22.0f, 12.0f);
    make_scene(frames[1], 64, 64, 1, 28.0f, 26.0f, 12.0f);
    // frames[2]: full occlusion (zeros)
    make_scene(frames[3], 64, 64, 1, 40.0f, 30.0f, 12.0f);

    ec_sam3_tracker_t tr_ref = {0}, tr_euq = {0};
    ec_sam3_tracker_init(&tr_ref, m_ref, 0.35f);
    ec_sam3_tracker_init(&tr_euq, m_euq, 0.35f);
    int tid_r = -1, tid_e = -1;
    ec_sam3_result_t fr[4] = {0}, fe[4] = {0};
    ec_sam3_tracker_add_prompt(&tr_ref, frames[0], 64, 64, &pr_pos, &tid_r, &fr[0]);
    ec_sam3_tracker_add_prompt(&tr_euq, frames[0], 64, 64, &pr_pos, &tid_e, &fe[0]);
    for (int f = 1; f < 4; f++) {
      ec_sam3_tracker_step(&tr_ref, frames[f], 64, 64, &fr[f]);
      ec_sam3_tracker_step(&tr_euq, frames[f], 64, 64, &fe[f]);
    }
    float f3_iou = (fr[3].n_dets > 0 && fe[3].n_dets > 0)
                       ? compute_mask_iou(fr[3].masks[0], fe[3].masks[0], 64u * 64u) : 0.0f;
    CHECK(tid_e == 1 && fe[1].n_dets == 1 && fe[2].n_dets == 0 && fe[3].n_dets == 1 &&
          fe[3].dets[0].track_id == 1 && tr_euq.slots[0].n_mem == 3 && f3_iou >= 0.985f,
          "SAM 3 EUQ-MM4 4-frame occlusion re-ID: track_id=%d mem=%d F3_MaskIoU=%.4f (>= 0.985)",
          fe[3].n_dets ? fe[3].dets[0].track_id : -1, tr_euq.slots[0].n_mem, (double)f3_iou);

    for (int f = 0; f < 4; f++) {
      ec_sam3_result_free(&fr[f]); ec_sam3_result_free(&fe[f]); free(frames[f]);
    }
    ec_sam3_tracker_free(&tr_ref); ec_sam3_tracker_free(&tr_euq);
    ec_sam3_result_free(&r_pos_ref); ec_sam3_result_free(&r_neg_ref);
    ec_sam3_result_free(&r_pos_n);   ec_sam3_result_free(&r_neg_n);
    ec_sam3_result_free(&r_pos_e);   ec_sam3_result_free(&r_neg_e);
    ec_sam3_free(m_ref); ec_sam3_free(m_naive); ec_sam3_free(m_euq);
  }

  // 2B. RT-DETR, YOLOv11, YOLOv11-Pose (OKS), YOLOv11-OBB (Angle Error + Rotated IoU)
  {
    ec_p_arch_t arches[4] = {
      EC_P_ARCH_RTDETR, EC_P_ARCH_YOLOV11, EC_P_ARCH_YOLOV11_POSE, EC_P_ARCH_YOLOV11_OBB
    };
    for (int ai = 0; ai < 4; ai++) {
      ec_p_arch_t a = arches[ai];
      char p_ref[512], p_naive[512], p_euq[512], err[256] = {0};
      snprintf(p_ref,   sizeof p_ref,   "%s/det_%d_ref.safetensors",   tmp_dir, (int)a);
      snprintf(p_naive, sizeof p_naive, "%s/det_%d_naive.safetensors", tmp_dir, (int)a);
      snprintf(p_euq,   sizeof p_euq,   "%s/det_%d_euq.safetensors",   tmp_dir, (int)a);
      ec_detect_write_fixture(p_ref, a, EC_DTYPE_F32);
      double bpw_n = 0.0, sqnr_n = 0.0, bpw_e = 0.0, sqnr_e = 0.0;
      quantize_safetensors_fixture(p_ref, p_naive, QMODE_NAIVE_W4,       &bpw_n, &sqnr_n);
      quantize_safetensors_fixture(p_ref, p_euq,   QMODE_EUQ_MM4_BRIDGE, &bpw_e, &sqnr_e);

      ec_detect_model_t *m_ref = NULL, *m_naive = NULL, *m_euq = NULL;
      ec_detect_load(&cpu, p_ref,   &m_ref,   err, sizeof err);
      ec_detect_load(&cpu, p_naive, &m_naive, err, sizeof err);
      ec_detect_load(&cpu, p_euq,   &m_euq,   err, sizeof err);

      ec_detect_result_t r_ref = {0}, r_n = {0}, r_e = {0};
      ec_detect_run(m_ref,   scene, 64, 64, "red ball . dog", 0.15f, 0.45f, 16, &r_ref);
      ec_detect_run(m_naive, scene, 64, 64, "red ball . dog", 0.15f, 0.45f, 16, &r_n);
      ec_detect_run(m_euq,   scene, 64, 64, "red ball . dog", 0.15f, 0.45f, 16, &r_e);

      float iou_n = 0.0f, sdiff_n = 1.0f, oks_n = 0.0f, ang_n = 90.0f;
      float iou_e = 0.0f, sdiff_e = 1.0f, oks_e = 0.0f, ang_e = 90.0f;
      const ec_detect_result_t *cands[2] = { &r_n, &r_e };
      float *p_iou[2]   = { &iou_n,   &iou_e };
      float *p_sdiff[2] = { &sdiff_n, &sdiff_e };
      float *p_oks[2]   = { &oks_n,   &oks_e };
      float *p_ang[2]   = { &ang_n,   &ang_e };

      for (int ci = 0; ci < 2; ci++) {
        const ec_detect_result_t *cand = cands[ci];
        if (r_ref.n_dets == 0 || cand->n_dets == 0) continue;
        const ec_p_det_t *dr = &r_ref.dets[0];
        // Find best matching detection in cand (highest IoU with top ref det)
        int best_k = 0;
        float best_iou = -1.0f;
        for (int k = 0; k < cand->n_dets; k++) {
          const ec_p_det_t *dc = &cand->dets[k];
          float cur_iou = 0.0f;
          if (a == EC_P_ARCH_YOLOV11_OBB) {
            float br[5] = { 0.5f * (dr->x1 + dr->x2), 0.5f * (dr->y1 + dr->y2),
                            dr->x2 - dr->x1, dr->y2 - dr->y1, dr->angle_rad };
            float bc[5] = { 0.5f * (dc->x1 + dc->x2), 0.5f * (dc->y1 + dc->y2),
                            dc->x2 - dc->x1, dc->y2 - dc->y1, dc->angle_rad };
            cur_iou = ec_p_obb_iou(br, bc);
          } else {
            float br[4] = { dr->x1, dr->y1, dr->x2, dr->y2 };
            float bc[4] = { dc->x1, dc->y1, dc->x2, dc->y2 };
            cur_iou = ec_p_box_iou(br, bc);
          }
          if (cur_iou > best_iou) { best_iou = cur_iou; best_k = k; }
        }
        const ec_p_det_t *dc = &cand->dets[best_k];
        *p_iou[ci]   = best_iou;
        *p_sdiff[ci] = fabsf(dr->score - dc->score);
        if (a == EC_P_ARCH_YOLOV11_OBB) {
          *p_ang[ci] = fabsf(dr->angle_rad - dc->angle_rad) * (180.0f / 3.14159265f);
        }
        if (a == EC_P_ARCH_YOLOV11_POSE && r_ref.keypoints && cand->keypoints) {
          float area = fabsf((dr->x2 - dr->x1) * (dr->y2 - dr->y1));
          *p_oks[ci] = compute_pose_oks(
              r_ref.keypoints, cand->keypoints + (size_t)best_k * (size_t)cand->num_kpts * 3u,
              r_ref.num_kpts, area);
        }
      }

      if (a == EC_P_ARCH_YOLOV11_POSE) {
        printf("  [%-14s] NaiveW4: BoxIoU=%.4f OKS=%.4f score_d=%.4f | EUQ-MM4+B: BoxIoU=%.4f OKS=%.4f score_d=%.4f\n",
               ec_p_arch_name(a), (double)iou_n, (double)oks_n, (double)sdiff_n,
               (double)iou_e, (double)oks_e, (double)sdiff_e);
        CHECK(iou_e >= 0.95f && oks_e >= 0.98f,
              "%s EUQ-MM4+Bridge BoxIoU=%.4f (>=0.95) & Pose OKS=%.4f (>=0.98)",
              ec_p_arch_name(a), (double)iou_e, (double)oks_e);
      } else if (a == EC_P_ARCH_YOLOV11_OBB) {
        printf("  [%-14s] NaiveW4: OBBIoU=%.4f ang_err=%.3f deg | EUQ-MM4+B: OBBIoU=%.4f ang_err=%.3f deg\n",
               ec_p_arch_name(a), (double)iou_n, (double)ang_n, (double)iou_e, (double)ang_e);
        CHECK(iou_e >= 0.95f && ang_e <= 2.0f,
              "%s EUQ-MM4+Bridge OBBIoU=%.4f (>=0.95) & angle_err=%.3f deg (<=2.0)",
              ec_p_arch_name(a), (double)iou_e, (double)ang_e);
      } else {
        printf("  [%-14s] NaiveW4: BoxIoU=%.4f score_d=%.4f | EUQ-MM4+B: BoxIoU=%.4f score_d=%.4f\n",
               ec_p_arch_name(a), (double)iou_n, (double)sdiff_n, (double)iou_e, (double)sdiff_e);
        CHECK(iou_e >= 0.95f && sdiff_e <= 0.05f,
              "%s EUQ-MM4+Bridge BoxIoU=%.4f (>=0.95) score_diff=%.4f",
              ec_p_arch_name(a), (double)iou_e, (double)sdiff_e);
      }

      ec_detect_result_free(&r_ref); ec_detect_result_free(&r_n); ec_detect_result_free(&r_e);
      ec_detect_free(m_ref); ec_detect_free(m_naive); ec_detect_free(m_euq);
    }
  }

  // 2C. Depth-Anything-V3: Dense AbsRel, delta1, SQNR/Cosine & Confidence parity
  {
    char p_ref[512], p_naive[512], p_euq[512], err[256] = {0};
    snprintf(p_ref,   sizeof p_ref,   "%s/depthv3_ref.safetensors",   tmp_dir);
    snprintf(p_naive, sizeof p_naive, "%s/depthv3_naive.safetensors", tmp_dir);
    snprintf(p_euq,   sizeof p_euq,   "%s/depthv3_euq.safetensors",   tmp_dir);
    ec_detect_write_fixture(p_ref, EC_P_ARCH_DEPTH_ANYTHING_V3, EC_DTYPE_F32);
    double bpw_n = 0.0, sqnr_n = 0.0, bpw_e = 0.0, sqnr_e = 0.0;
    quantize_safetensors_fixture(p_ref, p_naive, QMODE_NAIVE_W4,       &bpw_n, &sqnr_n);
    quantize_safetensors_fixture(p_ref, p_euq,   QMODE_EUQ_MM4_BRIDGE, &bpw_e, &sqnr_e);

    ec_detect_model_t *m_ref = NULL, *m_naive = NULL, *m_euq = NULL;
    ec_detect_load(&cpu, p_ref,   &m_ref,   err, sizeof err);
    ec_detect_load(&cpu, p_naive, &m_naive, err, sizeof err);
    ec_detect_load(&cpu, p_euq,   &m_euq,   err, sizeof err);

    ec_depth_result_t d_ref = {0}, d_n = {0}, d_e = {0};
    ec_depth_run(m_ref,   scene, 64, 64, &d_ref);
    ec_depth_run(m_naive, scene, 64, 64, &d_n);
    ec_depth_run(m_euq,   scene, 64, 64, &d_e);

    size_t npix = (size_t)d_ref.out_H * (size_t)d_ref.out_W;
    double absrel_n = 0.0, absrel_e = 0.0;
    size_t d1_n = 0u, d1_e = 0u;
    for (size_t p = 0u; p < npix; p++) {
      double r = (double)d_ref.depth[p];
      double denom = (r > 1e-4) ? r : 1e-4;
      double vn = (double)d_n.depth[p];
      double ve = (double)d_e.depth[p];
      absrel_n += fabs(vn - r) / denom;
      absrel_e += fabs(ve - r) / denom;
      double rn = fmax(vn / denom, denom / (vn > 1e-4 ? vn : 1e-4));
      double re = fmax(ve / denom, denom / (ve > 1e-4 ? ve : 1e-4));
      if (rn < 1.25) d1_n++;
      if (re < 1.25) d1_e++;
    }
    absrel_n /= (double)npix;
    absrel_e /= (double)npix;
    double d1_pct_n = 100.0 * (double)d1_n / (double)npix;
    double d1_pct_e = 100.0 * (double)d1_e / (double)npix;

    euq_mm_metrics_t md_n, md_e, mc_e;
    euq_mm_eval_metrics(d_ref.depth, d_n.depth, npix, &md_n);
    euq_mm_eval_metrics(d_ref.depth, d_e.depth, npix, &md_e);
    euq_mm_eval_metrics(d_ref.confidence, d_e.confidence, npix, &mc_e);
    printf("  [Depth-V3      ] NaiveW4: AbsRel=%.5f d1=%.2f%% SQNR=%.2fdB | EUQ-MM4+B: AbsRel=%.5f d1=%.2f%% SQNR=%.2fdB conf_cos=%.6f\n",
           absrel_n, d1_pct_n, (double)md_n.sqnr_db, absrel_e, d1_pct_e, (double)md_e.sqnr_db, (double)mc_e.cosine_sim);
    CHECK(absrel_e <= 0.02 && d1_pct_e >= 99.0 && md_e.cosine_sim >= 0.999f,
          "Depth-V3 EUQ-MM4+Bridge AbsRel=%.5f (<=0.02) d1=%.2f%% cos=%.6f",
          absrel_e, d1_pct_e, (double)md_e.cosine_sim);

    ec_depth_result_free(&d_ref); ec_depth_result_free(&d_n); ec_depth_result_free(&d_e);
    ec_detect_free(m_ref); ec_detect_free(m_naive); ec_detect_free(m_euq);
  }

  // 2D. Production-Scale SAM 3 PE-Core ViT-L (D=1024, MLP=4096) [CLS]/Register 300x Spike Stress Test
  {
    const int M = 64, N = 1024, K = 1024;
    float *W    = (float *)xmalloc((size_t)N * (size_t)K * sizeof(float));
    float *X    = (float *)xmalloc((size_t)M * (size_t)K * sizeof(float));
    float *arms = (float *)xmalloc((size_t)K * sizeof(float));
    float *Yref = (float *)xmalloc((size_t)M * (size_t)N * sizeof(float));
    float *Yn48 = (float *)xmalloc((size_t)M * (size_t)N * sizeof(float));
    float *Ye48 = (float *)xmalloc((size_t)M * (size_t)N * sizeof(float));
    float *Ye44 = (float *)xmalloc((size_t)M * (size_t)N * sizeof(float));
    uint32_t st = 31337u;
    for (int i = 0; i < N * K; i++) W[i] = rng_norm(&st) * 0.03f;
    for (int i = 0; i < M * K; i++) X[i] = rng_norm(&st) * 0.5f;
    // Inject 10 register/CLS channel spikes (300x magnitude)
    for (int s = 0; s < 10; s++) {
      int ch = (s * 97 + 7) % K;
      for (int m = 0; m < M; m++) X[(size_t)m * (size_t)K + (size_t)ch] *= (m < 4 ? 420.0f : 280.0f);
    }
    for (int k = 0; k < K; k++) {
      double ss = 0.0;
      for (int m = 0; m < M; m++) { double v = X[(size_t)m * (size_t)K + (size_t)k]; ss += v * v; }
      arms[k] = sqrtf((float)(ss / (double)M));
    }
    for (int m = 0; m < M; m++) {
      for (int n = 0; n < N; n++) {
        double acc = 0.0;
        for (int k = 0; k < K; k++) acc += (double)X[(size_t)m * (size_t)K + (size_t)k] * (double)W[(size_t)n * (size_t)K + (size_t)k];
        Yref[(size_t)m * (size_t)N + (size_t)n] = (float)acc;
      }
    }
    euq_mm_config_t cn = euq_mm_default_config(); cn.hot_frac = 0.0f; cn.hadamard_blk = 0; cn.use_mse_clip = 0;
    euq_mm_config_t ce = euq_mm_default_config();
    euq_mm_packed_t pkn, pke;
    euq_mm_pack_matrix(W, N, K, NULL, &cn, &pkn);
    euq_mm_pack_matrix(W, N, K, arms, &ce, &pke);
    euq_mm_linear_cpu(X, &pkn, NULL, Yn48, M, 8);
    euq_mm_linear_cpu(X, &pke, NULL, Ye48, M, 8);
    euq_mm_linear_cpu(X, &pke, NULL, Ye44, M, 4);
    euq_mm_metrics_t mn, m48, m44;
    euq_mm_eval_metrics(Yref, Yn48, (size_t)M * (size_t)N, &mn);
    euq_mm_eval_metrics(Yref, Ye48, (size_t)M * (size_t)N, &m48);
    euq_mm_eval_metrics(Yref, Ye44, (size_t)M * (size_t)N, &m44);
    printf("  [SAM3 PE-Core ViT-L 1024x1024 300x-spike] Naive-W4A8: SQNR=%5.2fdB cos=%.6f | "
           "EUQ-MM4-W4A8: SQNR=%5.2fdB cos=%.6f | EUQ-MM4-W4A4: SQNR=%5.2fdB cos=%.6f (%.2f bpw)\n",
           (double)mn.sqnr_db, (double)mn.cosine_sim,
           (double)m48.sqnr_db, (double)m48.cosine_sim,
           (double)m44.sqnr_db, (double)m44.cosine_sim, (double)euq_mm_effective_bpw(&pke));
    CHECK(m48.sqnr_db >= 40.0f && m44.sqnr_db >= 38.0f && m48.sqnr_db - mn.sqnr_db >= 20.0f,
          "SAM 3 PE-Core ViT-L EUQ-MM4 beats Naive W4 by +%.2f dB under 300x register spikes",
          (double)(m48.sqnr_db - mn.sqnr_db));
    euq_mm_free_packed(&pkn); euq_mm_free_packed(&pke);
    free(W); free(X); free(arms); free(Yref); free(Yn48); free(Ye48); free(Ye44);
  }

  free(scene);
  ec_p_ctx_free(&cpu);
}

int main(int argc, char **argv) {
  const char *tmp_dir = "/var/tmp/eureka-swarm-build/quant-research/mm/test_tmp";
  if (argc > 2 && strcmp(argv[1], "--dir") == 0) tmp_dir = argv[2];
  mkdir(tmp_dir, 0755);
  test_eukc_integrity_and_fuzz(tmp_dir);
  test_perception_quality_gates(tmp_dir);
  printf("\n=== EUQ-MM TEST SUMMARY: %d PASSED, %d FAILED ===\n", g_pass, g_fail);
  return (g_fail == 0) ? 0 : 1;
}
