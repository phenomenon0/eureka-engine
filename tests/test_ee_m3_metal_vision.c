/* tests/test_ee_m3_metal_vision.c — Stage M3 Verification Harness for:
 *   1. Vision Perception Vulkan verified SPIR-V override consumer (`vision/ec_perception_vk.c`)
 *      - Baseline (unset LLB_EE_DISPATCH_TABLE): ee_override_count == 0
 *      - Valid SHA-256-verified allowlisted Vision slots (`ec_conv2d_tc`, `ec_fa2`,
 *        `ec_gemm_w4a8`, `ec_sam3_roi`): ee_override_count == 4, bit-exact GPU outputs vs baseline
 *      - 1-bit tampered .spv: fail-closed rollback (ee_override_count == 0, bit-exact outputs)
 *      - Valid SHA-256 + SPIR-V magic but invalid SPIR-V body: Vulkan driver rejects cleanly,
 *        partial shader destroyed, stock fallback produces bit-exact outputs (0 leaks)
 *      - Non-allowlisted Vision slot key & gate_selected=="baseline": fail-closed (0 overrides)
 *   2. Metal 4 `.metallib` dispatch slot resolution, SHA-256, `"MTLB"` >=16B magic, TOCTOU tamper,
 *      and path-traversal contract for whole-library (`ec_creative_metallib`) + 6 hot Creative
 *      PSO slots (`ec_gemm_bf16`, `ec_gemm_f16`, `ec_fa2_bf16`, `ec_fa2_f16`, `ec_conv3x3`,
 *      `ec_gemm_w4a8`).
 *
 * Build strictly in scratch (e.g. /var/tmp/ee-m3-mv/), never inside the repo.
 */
#if !defined(_WIN32)
#  ifndef _XOPEN_SOURCE
#    define _XOPEN_SOURCE 700
#  endif
#  ifndef _POSIX_C_SOURCE
#    define _POSIX_C_SOURCE 200809L
#  endif
#endif

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "../host/llb_ee_dispatch_v2.h"

#if !defined(EE_M3_TEST_NO_VULKAN) && !defined(EE_M3_TEST_WITH_VULKAN)
#  if defined(__has_include)
#    if !__has_include(<vulkan/vulkan.h>)
#      define EE_M3_TEST_NO_VULKAN 1
#    endif
#  endif
#endif

#if !defined(EE_M3_TEST_NO_VULKAN)
#  include "../vision/ec_perception.h"
#  include "../vision/ec_perception_vk.h"
#  include "../vision/ec_perception_vk_spv.h"
#endif

#define PROOF_HASH_OK \
  "aa4ed87a50b17f9011223344556677889900aabbccddeeff0123456789abcdef"
#define DECISION_HASH_OK \
  "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do {                                              \
  if (cond) {                                                                   \
    g_pass++;                                                                   \
    printf("  [PASS] " fmt "\n", ##__VA_ARGS__);                                \
  } else {                                                                      \
    g_fail++;                                                                   \
    fprintf(stderr, "  [FAIL %s:%d] " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
  }                                                                             \
} while (0)

static void path_join(char *out, size_t cap, const char *dir, const char *sub) {
  int wn = snprintf(out, cap, "%s/%s", dir, sub);
  CHECK(wn > 0 && (size_t)wn < cap, "path_join(%s)", sub);
}

static int ensure_dir(const char *path) {
  char buf[512];
  size_t len = strlen(path);
  if (len == 0u || len >= sizeof buf) return -1;
  memcpy(buf, path, len + 1u);
  for (size_t i = 1u; i < len; i++) {
    if (buf[i] == '/') {
      buf[i] = '\0';
      if (mkdir(buf, 0755) != 0 && errno != EEXIST) return -1;
      buf[i] = '/';
    }
  }
  if (mkdir(buf, 0755) != 0 && errno != EEXIST) return -1;
  return 0;
}

static int write_bytes(const char *path, const void *data, size_t nbytes) {
  FILE *fp = fopen(path, "wb");
  if (!fp) return -1;
  if (nbytes > 0u && fwrite(data, 1u, nbytes, fp) != nbytes) {
    fclose(fp);
    return -1;
  }
  return fclose(fp) == 0 ? 0 : -1;
}

#if !defined(EE_M3_TEST_NO_VULKAN)
static int write_spv_u32(const char *path, const uint32_t *words, size_t nbytes) {
  /* Emit little-endian bytes explicitly for host-endian portability */
  size_t nwords = nbytes / sizeof(uint32_t);
  uint8_t *raw = (uint8_t *)malloc(nwords * 4u);
  if (!raw) return -1;
  for (size_t i = 0u; i < nwords; i++) {
    uint32_t w = words[i];
    raw[i * 4u + 0u] = (uint8_t)(w & 0xffu);
    raw[i * 4u + 1u] = (uint8_t)((w >> 8) & 0xffu);
    raw[i * 4u + 2u] = (uint8_t)((w >> 16) & 0xffu);
    raw[i * 4u + 3u] = (uint8_t)((w >> 24) & 0xffu);
  }
  int rc = write_bytes(path, raw, nwords * 4u);
  free(raw);
  return rc;
}

#endif /* !EE_M3_TEST_NO_VULKAN */

static int flip_one_bit(const char *path, size_t byte_off) {
  uint8_t *buf = NULL;
  size_t len = 0u;
  if (llb_ee_d2_read_reg_file(path, LLB_EE_D2_MAX_ARTIFACT_BYTES, &buf, &len) != EE_D2_OK) {
    return -1;
  }
  if (byte_off >= len) {
    free(buf);
    return -1;
  }
  buf[byte_off] ^= 0x01u;
  int rc = write_bytes(path, buf, len);
  free(buf);
  return rc;
}

#if !defined(EE_M3_TEST_NO_VULKAN)
static float max_abs_diff(const float *a, const float *b, size_t n) {
  float mx = 0.0f;
  for (size_t i = 0u; i < n; i++) {
    float d = fabsf(a[i] - b[i]);
    if (d > mx) mx = d;
  }
  return mx;
}

/* -------------------------------------------------------------------------
 * Shared Vision Vulkan workload covering all 4 allowlisted Vision slots:
 *   - ec_conv2d_tc  -> PVK_PIPE_CONV2D / PVK_PIPE_COOP_CONV2D_F16
 *   - ec_fa2        -> PVK_PIPE_FA2    / PVK_PIPE_COOP_FA2_F16
 *   - ec_gemm_w4a8  -> PVK_PIPE_LINEAR_64 / PVK_PIPE_COOP_GEMM_W4A8
 *   - ec_sam3_roi   -> PVK_PIPE_SPATIAL (bilinear_resize)
 * ------------------------------------------------------------------------- */
typedef struct {
  float conv_out[8 * 8 * 8];   /* C_out=8, H_out=8, W_out=8 = 512 */
  float mha_out[1 * 16 * 64];  /* B=1, N=16, H=2, D=32      = 1024 */
  float lin_out[16 * 24];      /* M=16, N=24                = 384 */
  float spa_out[4 * 12 * 12];  /* C=4, H_out=12, W_out=12   = 576 */
} VisionOutputs;

static int run_vision_workload(ec_p_ctx_t *ctx, VisionOutputs *out) {
  memset(out, 0, sizeof *out);

  /* 1. Conv2d (3x3, pad=1, stride=1, C_in=4 -> C_out=8, 8x8) */
  {
    const int Cin = 4, H = 8, W = 8, Cout = 8, kH = 3, kW = 3;
    float x_h[4 * 8 * 8], w_h[8 * 4 * 3 * 3], b_h[8];
    ec_p_stb_fill_rand(x_h, sizeof(x_h) / sizeof(float), 101u, 0.5f);
    ec_p_stb_fill_rand(w_h, sizeof(w_h) / sizeof(float), 102u, 0.3f);
    ec_p_stb_fill_rand(b_h, sizeof(b_h) / sizeof(float), 103u, 0.1f);

    int64_t wsh[5] = { Cout, Cin, kH, kW, 0 };
    int64_t bsh[5] = { Cout, 0, 0, 0, 0 };
    ec_p_weight_t ww = {0}, bw = {0};
    ec_p_buf_t dx = {0}, dy = {0};
    if (ec_p_weight_from_host(ctx, w_h, EC_DTYPE_F32, 4, wsh, NULL, 0, 1.0f, &ww) != 0) return -1;
    if (ec_p_weight_from_host(ctx, b_h, EC_DTYPE_F32, 1, bsh, NULL, 0, 1.0f, &bw) != 0) {
      ec_p_weight_free(&ww); return -1;
    }
    if (ec_p_buf_alloc(ctx, &dx, sizeof(x_h) / sizeof(float)) != 0 ||
        ec_p_buf_alloc(ctx, &dy, sizeof(out->conv_out) / sizeof(float)) != 0 ||
        ec_p_buf_upload(ctx, &dx, x_h, dx.count) != 0 ||
        ec_p_conv2d(ctx, dx.data, &ww, &bw, dy.data, Cin, H, W, Cout, kH, kW, 1, 1, 1, 1, 1, 1, 1, EC_P_ACT_GELU) != 0 ||
        ec_p_buf_download(ctx, out->conv_out, &dy, dy.count) != 0) {
      ec_p_buf_free(&dx); ec_p_buf_free(&dy); ec_p_weight_free(&ww); ec_p_weight_free(&bw);
      return -1;
    }
    ec_p_buf_free(&dx); ec_p_buf_free(&dy); ec_p_weight_free(&ww); ec_p_weight_free(&bw);
  }

  /* 2. FlashAttention-2 MHA (B=1, Nq=Nkv=16, H=2, D=32) */
  {
    const int B = 1, Nq = 16, Nkv = 16, H = 2, D = 32;
    float q_h[16 * 64], k_h[16 * 64], v_h[16 * 64];
    ec_p_stb_fill_rand(q_h, sizeof(q_h) / sizeof(float), 201u, 0.4f);
    ec_p_stb_fill_rand(k_h, sizeof(k_h) / sizeof(float), 202u, 0.4f);
    ec_p_stb_fill_rand(v_h, sizeof(v_h) / sizeof(float), 203u, 0.4f);
    ec_p_buf_t dq = {0}, dk = {0}, dv = {0}, do_b = {0};
    if (ec_p_buf_alloc(ctx, &dq, 16u * 64u) != 0 ||
        ec_p_buf_alloc(ctx, &dk, 16u * 64u) != 0 ||
        ec_p_buf_alloc(ctx, &dv, 16u * 64u) != 0 ||
        ec_p_buf_alloc(ctx, &do_b, 16u * 64u) != 0 ||
        ec_p_buf_upload(ctx, &dq, q_h, dq.count) != 0 ||
        ec_p_buf_upload(ctx, &dk, k_h, dk.count) != 0 ||
        ec_p_buf_upload(ctx, &dv, v_h, dv.count) != 0 ||
        ec_p_mha(ctx, dq.data, dk.data, dv.data, do_b.data, B, Nq, Nkv, H, D, 1.0f / sqrtf((float)D), 0) != 0 ||
        ec_p_buf_download(ctx, out->mha_out, &do_b, do_b.count) != 0) {
      ec_p_buf_free(&dq); ec_p_buf_free(&dk); ec_p_buf_free(&dv); ec_p_buf_free(&do_b);
      return -1;
    }
    ec_p_buf_free(&dq); ec_p_buf_free(&dk); ec_p_buf_free(&dv); ec_p_buf_free(&do_b);
  }

  /* 3. Linear (M=16, N=24, K=32) */
  {
    const int M = 16, N = 24, K = 32;
    float x_h[16 * 32], w_h[24 * 32], b_h[24];
    ec_p_stb_fill_rand(x_h, sizeof(x_h) / sizeof(float), 301u, 0.5f);
    ec_p_stb_fill_rand(w_h, sizeof(w_h) / sizeof(float), 302u, 0.3f);
    ec_p_stb_fill_rand(b_h, sizeof(b_h) / sizeof(float), 303u, 0.1f);
    int64_t wsh[5] = { N, K, 0, 0, 0 };
    int64_t bsh[5] = { N, 0, 0, 0, 0 };
    ec_p_weight_t ww = {0}, bw = {0};
    ec_p_buf_t dx = {0}, dy = {0};
    if (ec_p_weight_from_host(ctx, w_h, EC_DTYPE_F32, 2, wsh, NULL, 0, 1.0f, &ww) != 0) return -1;
    if (ec_p_weight_from_host(ctx, b_h, EC_DTYPE_F32, 1, bsh, NULL, 0, 1.0f, &bw) != 0) {
      ec_p_weight_free(&ww); return -1;
    }
    if (ec_p_buf_alloc(ctx, &dx, 16u * 32u) != 0 ||
        ec_p_buf_alloc(ctx, &dy, 16u * 24u) != 0 ||
        ec_p_buf_upload(ctx, &dx, x_h, dx.count) != 0 ||
        ec_p_linear(ctx, dx.data, &ww, &bw, NULL, dy.data, M, N, K, EC_P_ACT_SILU) != 0 ||
        ec_p_buf_download(ctx, out->lin_out, &dy, dy.count) != 0) {
      ec_p_buf_free(&dx); ec_p_buf_free(&dy); ec_p_weight_free(&ww); ec_p_weight_free(&bw);
      return -1;
    }
    ec_p_buf_free(&dx); ec_p_buf_free(&dy); ec_p_weight_free(&ww); ec_p_weight_free(&bw);
  }

  /* 4. Spatial Bilinear Resize (C=4, 6x6 -> 12x12) */
  {
    const int C = 4, Hin = 6, Win = 6, Hout = 12, Wout = 12;
    float x_h[4 * 6 * 6];
    ec_p_stb_fill_rand(x_h, sizeof(x_h) / sizeof(float), 401u, 0.8f);
    ec_p_buf_t dx = {0}, dy = {0};
    if (ec_p_buf_alloc(ctx, &dx, 4u * 6u * 6u) != 0 ||
        ec_p_buf_alloc(ctx, &dy, 4u * 12u * 12u) != 0 ||
        ec_p_buf_upload(ctx, &dx, x_h, dx.count) != 0 ||
        ec_p_bilinear_resize(ctx, dx.data, dy.data, C, Hin, Win, Hout, Wout, 0) != 0 ||
        ec_p_buf_download(ctx, out->spa_out, &dy, dy.count) != 0) {
      ec_p_buf_free(&dx); ec_p_buf_free(&dy);
      return -1;
    }
    ec_p_buf_free(&dx); ec_p_buf_free(&dy);
  }

  return 0;
}

static int outputs_bit_exact(const VisionOutputs *a, const VisionOutputs *b) {
  return memcmp(a->conv_out, b->conv_out, sizeof a->conv_out) == 0 &&
         memcmp(a->mha_out,  b->mha_out,  sizeof a->mha_out)  == 0 &&
         memcmp(a->lin_out,  b->lin_out,  sizeof a->lin_out)  == 0 &&
         memcmp(a->spa_out,  b->spa_out,  sizeof a->spa_out)  == 0;
}

static void test_vision_vulkan_overrides(const char *root) {
  printf("\n=== Suite A: Live Vision Perception Vulkan EE Dispatch Consumer ===\n");

  /* CPU reference first */
  ec_p_ctx_t cpu;
  VisionOutputs cpu_out;
  CHECK(ec_p_ctx_init(&cpu, EC_P_DEV_CPU) == 0, "init CPU reference context");
  CHECK(run_vision_workload(&cpu, &cpu_out) == 0, "run CPU reference vision workload");
  ec_p_ctx_free(&cpu);

  /* V0: Blocker #1 regression — non-Vulkan ctx (e.g. EC_P_DEV_METAL with 64B hal_ctx)
   * must NEVER be cast to ec_p_vk_state_t* (ASan heap-buffer-overflow guard). */
  {
    void *small_hal = calloc(1u, 64u);
    CHECK(small_hal != NULL, "V0 alloc 64B foreign hal_ctx");
    ec_p_ctx_t fake_mtl = {0};
    fake_mtl.dev = EC_P_DEV_METAL;
    fake_mtl.hal_ctx = small_hal;
    ec_p_ctx_t fake_cpu = {0};
    fake_cpu.dev = EC_P_DEV_CPU;
    fake_cpu.hal_ctx = small_hal;
    CHECK(ec_p_vk_ee_override_count(&fake_mtl) == 0 &&
          strcmp(ec_p_vk_device_name(&fake_mtl), "none") == 0 &&
          ec_p_vk_ee_override_count(&fake_cpu) == 0 &&
          ec_p_vk_ee_override_count(NULL) == 0,
          "V0 foreign-device ctx rejected cleanly without OOB cast");
    free(small_hal);
  }

  /* V1: Baseline (LLB_EE_DISPATCH_TABLE unset) */
  unsetenv(LLB_EE_D2_ENV_VAR);
  ec_p_ctx_t vk_base;
  VisionOutputs base_out;
  int base_ok = (ec_p_ctx_init(&vk_base, EC_P_DEV_VULKAN) == 0);
  CHECK(base_ok, "V1 baseline Vulkan init (%s)", base_ok ? ec_p_ctx_device_name(&vk_base) : "FAILED");
  if (!base_ok) return;

  CHECK(ec_p_vk_ee_override_count(&vk_base) == 0, "V1 baseline ee_override_count == 0 (got %d)",
        ec_p_vk_ee_override_count(&vk_base));
  CHECK(run_vision_workload(&vk_base, &base_out) == 0, "V1 baseline Vulkan workload ran");
  float err_c = max_abs_diff(cpu_out.conv_out, base_out.conv_out, sizeof(base_out.conv_out) / sizeof(float));
  float err_m = max_abs_diff(cpu_out.mha_out,  base_out.mha_out,  sizeof(base_out.mha_out)  / sizeof(float));
  float err_l = max_abs_diff(cpu_out.lin_out,  base_out.lin_out,  sizeof(base_out.lin_out)  / sizeof(float));
  float err_s = max_abs_diff(cpu_out.spa_out,  base_out.spa_out,  sizeof(base_out.spa_out)  / sizeof(float));
  CHECK(err_c <= 1e-5f && err_m <= 1e-5f && err_l <= 1e-5f && err_s <= 1e-5f,
        "V1 baseline Vulkan vs CPU parity (conv=%.2e mha=%.2e lin=%.2e spa=%.2e)",
        err_c, err_m, err_l, err_s);
  ec_p_ctx_free(&vk_base);

  /* Prepare real SPV artifacts extracted from built-in ec_p_vk_spv_op_* */
  char bdir[512], adir[640], man_valid[640], man_base[640], man_bad_spv[640], man_unk[640];
  char p_conv[768], p_fa2[768], p_lin[768], p_spa[768], p_corrupt[768];
  path_join(bdir, sizeof bdir, root, "vision_vk_bundle");
  path_join(adir, sizeof adir, bdir, "spv");
  path_join(p_conv, sizeof p_conv, adir, "ec_conv2d.spv");
  path_join(p_fa2, sizeof p_fa2, adir, "ec_fa2.spv");
  path_join(p_lin, sizeof p_lin, adir, "ec_linear_64.spv");
  path_join(p_spa, sizeof p_spa, adir, "ec_spatial.spv");
  path_join(p_corrupt, sizeof p_corrupt, adir, "ec_corrupt.spv");
  path_join(man_valid, sizeof man_valid, bdir, "dispatch_valid.json");
  path_join(man_base, sizeof man_base, bdir, "dispatch_baseline.json");
  path_join(man_bad_spv, sizeof man_bad_spv, bdir, "dispatch_corrupt_body.json");
  path_join(man_unk, sizeof man_unk, bdir, "dispatch_unknown_slot.json");

  CHECK(ensure_dir(adir) == 0, "create vision bundle directory");
  CHECK(write_spv_u32(p_conv, ec_p_vk_spv_op_conv2d, sizeof ec_p_vk_spv_op_conv2d) == 0 &&
        write_spv_u32(p_fa2,  ec_p_vk_spv_op_fa2,    sizeof ec_p_vk_spv_op_fa2)    == 0 &&
        write_spv_u32(p_lin,  ec_p_vk_spv_op_linear_64, sizeof ec_p_vk_spv_op_linear_64) == 0 &&
        write_spv_u32(p_spa,  ec_p_vk_spv_op_spatial, sizeof ec_p_vk_spv_op_spatial) == 0,
        "extract real built-in Vision SPIR-V binaries");

  /* Valid SPIR-V header magic + version 1.3, but invalid SPIR-V instruction stream */
  const uint32_t bad_words[16] = {
    LLB_EE_D2_SPV_MAGIC, 0x00010300u, 0u, 1u, 0u,
    0xffffffffu, 0xdeadbeefu, 0xbadc0de0u, 0x12345678u, 0x9abcdef0u,
    0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu
  };
  CHECK(write_spv_u32(p_corrupt, bad_words, sizeof bad_words) == 0, "write invalid-body SPIR-V fixture");

  char sha_conv[65], sha_fa2[65], sha_lin[65], sha_spa[65], sha_bad[65];
  uint64_t sz_conv = 0, sz_fa2 = 0, sz_lin = 0, sz_spa = 0, sz_bad = 0;
  CHECK(llb_ee_d2_hash_reg_file(p_conv, LLB_EE_D2_MAX_ARTIFACT_BYTES, &sz_conv, sha_conv) == EE_D2_OK &&
        llb_ee_d2_hash_reg_file(p_fa2,  LLB_EE_D2_MAX_ARTIFACT_BYTES, &sz_fa2,  sha_fa2)  == EE_D2_OK &&
        llb_ee_d2_hash_reg_file(p_lin,  LLB_EE_D2_MAX_ARTIFACT_BYTES, &sz_lin,  sha_lin)  == EE_D2_OK &&
        llb_ee_d2_hash_reg_file(p_spa,  LLB_EE_D2_MAX_ARTIFACT_BYTES, &sz_spa,  sha_spa)  == EE_D2_OK &&
        llb_ee_d2_hash_reg_file(p_corrupt, LLB_EE_D2_MAX_ARTIFACT_BYTES, &sz_bad, sha_bad) == EE_D2_OK,
        "hash extracted Vision SPIR-V fixtures");

  char json[4096];
  snprintf(json, sizeof json,
    "{\n"
    "  \"schema_version\": \"ee.dispatch_table.v2\",\n"
    "  \"lean_proof_hash\": \"%s\",\n"
    "  \"decision_receipt_sha256\": \"%s\",\n"
    "  \"evidence_verdict\": \"pass\",\n"
    "  \"gate_selected\": \"candidate\",\n"
    "  \"entries\": [\n"
    "    {\"slot_key\":\"ec_conv2d_tc\",\"backend\":\"vulkan\",\"artifact_relpath\":\"spv/ec_conv2d.spv\",\"sha256\":\"%s\",\"size_bytes\":%llu,\"entry_point\":\"main\"},\n"
    "    {\"slot_key\":\"ec_fa2\",\"backend\":\"vulkan\",\"artifact_relpath\":\"spv/ec_fa2.spv\",\"sha256\":\"%s\",\"size_bytes\":%llu,\"entry_point\":\"main\"},\n"
    "    {\"slot_key\":\"ec_gemm_w4a8\",\"backend\":\"vulkan\",\"artifact_relpath\":\"spv/ec_linear_64.spv\",\"sha256\":\"%s\",\"size_bytes\":%llu,\"entry_point\":\"main\"},\n"
    "    {\"slot_key\":\"ec_sam3_roi\",\"backend\":\"vulkan\",\"artifact_relpath\":\"spv/ec_spatial.spv\",\"sha256\":\"%s\",\"size_bytes\":%llu,\"entry_point\":\"main\"}\n"
    "  ]\n"
    "}\n",
    PROOF_HASH_OK, DECISION_HASH_OK,
    sha_conv, (unsigned long long)sz_conv,
    sha_fa2,  (unsigned long long)sz_fa2,
    sha_lin,  (unsigned long long)sz_lin,
    sha_spa,  (unsigned long long)sz_spa);
  CHECK(write_bytes(man_valid, json, strlen(json)) == 0, "write valid Vision dispatch manifest");

  /* V2: Valid verified Vision SPIR-V overrides */
  setenv(LLB_EE_D2_ENV_VAR, man_valid, 1);
  setenv("EC_PERCEPTION_EE_VERBOSE", "1", 1);
  ec_p_ctx_t vk_ov;
  VisionOutputs ov_out;
  CHECK(ec_p_ctx_init(&vk_ov, EC_P_DEV_VULKAN) == 0, "V2 valid override Vulkan init");
  CHECK(ec_p_vk_ee_override_count(&vk_ov) == 4, "V2 valid override ee_override_count == 4 (got %d)",
        ec_p_vk_ee_override_count(&vk_ov));
  CHECK(run_vision_workload(&vk_ov, &ov_out) == 0, "V2 valid override Vulkan workload ran");
  CHECK(outputs_bit_exact(&base_out, &ov_out), "V2 valid override outputs BIT-EXACT vs baseline");
  ec_p_ctx_free(&vk_ov);

  /* V4a: Valid SHA-256 + valid magic but malformed SPIR-V body -> fail-closed stock fallback */
  snprintf(json, sizeof json,
    "{\n"
    "  \"schema_version\": \"ee.dispatch_table.v2\",\n"
    "  \"lean_proof_hash\": \"%s\",\n"
    "  \"decision_receipt_sha256\": \"%s\",\n"
    "  \"evidence_verdict\": \"pass\",\n"
    "  \"gate_selected\": \"candidate\",\n"
    "  \"entries\": [\n"
    "    {\"slot_key\":\"ec_conv2d_tc\",\"backend\":\"vulkan\",\"artifact_relpath\":\"spv/ec_conv2d.spv\",\"sha256\":\"%s\",\"size_bytes\":%llu,\"entry_point\":\"main\"},\n"
    "    {\"slot_key\":\"ec_sam3_roi\",\"backend\":\"vulkan\",\"artifact_relpath\":\"spv/ec_corrupt.spv\",\"sha256\":\"%s\",\"size_bytes\":%llu,\"entry_point\":\"main\"}\n"
    "  ]\n"
    "}\n",
    PROOF_HASH_OK, DECISION_HASH_OK,
    sha_conv, (unsigned long long)sz_conv,
    sha_bad,  (unsigned long long)sz_bad);
  CHECK(write_bytes(man_bad_spv, json, strlen(json)) == 0, "write corrupt-SPV-body manifest");
  setenv(LLB_EE_D2_ENV_VAR, man_bad_spv, 1);
  ec_p_ctx_t vk_bad;
  VisionOutputs bad_out;
  CHECK(ec_p_ctx_init(&vk_bad, EC_P_DEV_VULKAN) == 0, "V4a malformed SPV init succeeds via stock fallback");
  CHECK(ec_p_vk_ee_override_count(&vk_bad) == 1,
        "V4a malformed SPV rejected cleanly while valid sibling accepted (count=%d, want 1)",
        ec_p_vk_ee_override_count(&vk_bad));
  CHECK(run_vision_workload(&vk_bad, &bad_out) == 0, "V4a malformed SPV fallback workload ran");
  CHECK(outputs_bit_exact(&base_out, &bad_out), "V4a malformed SPV fallback outputs BIT-EXACT vs baseline");
  ec_p_ctx_free(&vk_bad);

  /* V4b: Valid SPIR-V module but missing entry_point -> vkCreateComputePipelines rejects -> destroy partial shader + fallback */
  snprintf(json, sizeof json,
    "{\n"
    "  \"schema_version\": \"ee.dispatch_table.v2\",\n"
    "  \"lean_proof_hash\": \"%s\",\n"
    "  \"decision_receipt_sha256\": \"%s\",\n"
    "  \"evidence_verdict\": \"pass\",\n"
    "  \"gate_selected\": \"candidate\",\n"
    "  \"entries\": [\n"
    "    {\"slot_key\":\"ec_conv2d_tc\",\"backend\":\"vulkan\",\"artifact_relpath\":\"spv/ec_conv2d.spv\",\"sha256\":\"%s\",\"size_bytes\":%llu,\"entry_point\":\"main\"},\n"
    "    {\"slot_key\":\"ec_sam3_roi\",\"backend\":\"vulkan\",\"artifact_relpath\":\"spv/ec_spatial.spv\",\"sha256\":\"%s\",\"size_bytes\":%llu,\"entry_point\":\"nonexistent_ee_entry\"}\n"
    "  ]\n"
    "}\n",
    PROOF_HASH_OK, DECISION_HASH_OK,
    sha_conv, (unsigned long long)sz_conv,
    sha_spa,  (unsigned long long)sz_spa);
  CHECK(write_bytes(man_bad_spv, json, strlen(json)) == 0, "write bad-entrypoint manifest");
  setenv(LLB_EE_D2_ENV_VAR, man_bad_spv, 1);
  ec_p_ctx_t vk_bad_ep;
  VisionOutputs bad_ep_out;
  CHECK(ec_p_ctx_init(&vk_bad_ep, EC_P_DEV_VULKAN) == 0, "V4b missing-entrypoint SPV init succeeds via stock fallback");
  CHECK(ec_p_vk_ee_override_count(&vk_bad_ep) == 1,
        "V4b driver-rejected entrypoint rolled back while valid sibling accepted (count=%d, want 1)",
        ec_p_vk_ee_override_count(&vk_bad_ep));
  CHECK(run_vision_workload(&vk_bad_ep, &bad_ep_out) == 0, "V4b missing-entrypoint fallback workload ran");
  CHECK(outputs_bit_exact(&base_out, &bad_ep_out), "V4b missing-entrypoint fallback outputs BIT-EXACT vs baseline");
  ec_p_ctx_free(&vk_bad_ep);

  /* V4c: Crafted SPIR-V with valid OpEntryPoint(GLCompute, id=4, "main") but NO OpFunction
   * (Lavapipe SEGV defense-in-depth regression) -> rejected before Vulkan ICD! */
  {
    char p_nofn[768];
    path_join(p_nofn, sizeof p_nofn, adir, "ec_nofn.spv");
    const uint32_t nofn_words[15] = {
      LLB_EE_D2_SPV_MAGIC, 0x00010300u, 0u, 16u, 0u,
      0x00020011u, 1u,                                 /* OpCapability Shader */
      0x0003000eu, 0u, 1u,                             /* OpMemoryModel Logical GLSL450 */
      0x0005000fu, 5u, 4u, 0x6e69616du, 0u             /* OpEntryPoint GLCompute %4 "main" (NO OpFunction!) */
    };
    char sha_nofn[65];
    uint64_t sz_nofn = 0;
    CHECK(write_spv_u32(p_nofn, nofn_words, sizeof nofn_words) == 0 &&
          llb_ee_d2_hash_reg_file(p_nofn, LLB_EE_D2_MAX_ARTIFACT_BYTES, &sz_nofn, sha_nofn) == EE_D2_OK,
          "V4c write & hash crafted OpEntryPoint-without-OpFunction SPV");
    snprintf(json, sizeof json,
      "{\n"
      "  \"schema_version\": \"ee.dispatch_table.v2\",\n"
      "  \"lean_proof_hash\": \"%s\",\n"
      "  \"decision_receipt_sha256\": \"%s\",\n"
      "  \"evidence_verdict\": \"pass\",\n"
      "  \"gate_selected\": \"candidate\",\n"
      "  \"entries\": [\n"
      "    {\"slot_key\":\"ec_conv2d_tc\",\"backend\":\"vulkan\",\"artifact_relpath\":\"spv/ec_conv2d.spv\",\"sha256\":\"%s\",\"size_bytes\":%llu,\"entry_point\":\"main\"},\n"
      "    {\"slot_key\":\"ec_sam3_roi\",\"backend\":\"vulkan\",\"artifact_relpath\":\"spv/ec_nofn.spv\",\"sha256\":\"%s\",\"size_bytes\":%llu,\"entry_point\":\"main\"}\n"
      "  ]\n"
      "}\n",
      PROOF_HASH_OK, DECISION_HASH_OK,
      sha_conv, (unsigned long long)sz_conv,
      sha_nofn, (unsigned long long)sz_nofn);
    CHECK(write_bytes(man_bad_spv, json, strlen(json)) == 0, "V4c write missing-OpFunction manifest");
    setenv(LLB_EE_D2_ENV_VAR, man_bad_spv, 1);
    ec_p_ctx_t vk_nofn;
    VisionOutputs nofn_out;
    CHECK(ec_p_ctx_init(&vk_nofn, EC_P_DEV_VULKAN) == 0, "V4c missing-OpFunction SPV rejected without ICD crash");
    CHECK(ec_p_vk_ee_override_count(&vk_nofn) == 1,
          "V4c missing-OpFunction rolled back while valid sibling accepted (count=%d, want 1)",
          ec_p_vk_ee_override_count(&vk_nofn));
    CHECK(run_vision_workload(&vk_nofn, &nofn_out) == 0 && outputs_bit_exact(&base_out, &nofn_out),
          "V4c missing-OpFunction fallback outputs BIT-EXACT vs baseline");
    ec_p_ctx_free(&vk_nofn);
  }

  /* V7: EC_EE_EXPECTED_LEAN_HASH matching vs mismatched */
  {
    setenv(LLB_EE_D2_ENV_VAR, man_valid, 1);
    setenv("EC_EE_EXPECTED_LEAN_HASH", PROOF_HASH_OK, 1);
    ec_p_ctx_t vk_lh_ok;
    CHECK(ec_p_ctx_init(&vk_lh_ok, EC_P_DEV_VULKAN) == 0 && ec_p_vk_ee_override_count(&vk_lh_ok) == 4,
          "V7a matching EC_EE_EXPECTED_LEAN_HASH accepts 4 overrides");
    ec_p_ctx_free(&vk_lh_ok);

    setenv("EC_EE_EXPECTED_LEAN_HASH", "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff", 1);
    ec_p_ctx_t vk_lh_bad;
    VisionOutputs lh_bad_out;
    CHECK(ec_p_ctx_init(&vk_lh_bad, EC_P_DEV_VULKAN) == 0 && ec_p_vk_ee_override_count(&vk_lh_bad) == 0,
          "V7b mismatched EC_EE_EXPECTED_LEAN_HASH fails closed (count=0)");
    CHECK(run_vision_workload(&vk_lh_bad, &lh_bad_out) == 0 && outputs_bit_exact(&base_out, &lh_bad_out),
          "V7b mismatched lean hash fallback BIT-EXACT vs baseline");
    ec_p_ctx_free(&vk_lh_bad);
    unsetenv("EC_EE_EXPECTED_LEAN_HASH");
  }

  /* V5: Non-allowlisted slot key rejected fail-closed */
  snprintf(json, sizeof json,
    "{\n"
    "  \"schema_version\": \"ee.dispatch_table.v2\",\n"
    "  \"lean_proof_hash\": \"%s\",\n"
    "  \"decision_receipt_sha256\": \"%s\",\n"
    "  \"evidence_verdict\": \"pass\",\n"
    "  \"gate_selected\": \"candidate\",\n"
    "  \"entries\": [\n"
    "    {\"slot_key\":\"ec_unknown_vision_op\",\"backend\":\"vulkan\",\"artifact_relpath\":\"spv/ec_conv2d.spv\",\"sha256\":\"%s\",\"size_bytes\":%llu,\"entry_point\":\"main\"}\n"
    "  ]\n"
    "}\n",
    PROOF_HASH_OK, DECISION_HASH_OK, sha_conv, (unsigned long long)sz_conv);
  CHECK(write_bytes(man_unk, json, strlen(json)) == 0, "write unknown-slot manifest");
  setenv(LLB_EE_D2_ENV_VAR, man_unk, 1);
  ec_p_ctx_t vk_unk;
  CHECK(ec_p_ctx_init(&vk_unk, EC_P_DEV_VULKAN) == 0, "V5 unknown-slot Vulkan init");
  CHECK(ec_p_vk_ee_override_count(&vk_unk) == 0, "V5 unknown slot rejected fail-closed (count=%d)",
        ec_p_vk_ee_override_count(&vk_unk));
  ec_p_ctx_free(&vk_unk);

  /* V6: gate_selected == "baseline" retains stock pipelines */
  snprintf(json, sizeof json,
    "{\n"
    "  \"schema_version\": \"ee.dispatch_table.v2\",\n"
    "  \"lean_proof_hash\": \"%s\",\n"
    "  \"decision_receipt_sha256\": \"%s\",\n"
    "  \"evidence_verdict\": \"pass\",\n"
    "  \"gate_selected\": \"baseline\",\n"
    "  \"entries\": [\n"
    "    {\"slot_key\":\"ec_conv2d_tc\",\"backend\":\"vulkan\",\"artifact_relpath\":\"spv/ec_conv2d.spv\",\"sha256\":\"%s\",\"size_bytes\":%llu,\"entry_point\":\"main\"}\n"
    "  ]\n"
    "}\n",
    PROOF_HASH_OK, DECISION_HASH_OK, sha_conv, (unsigned long long)sz_conv);
  CHECK(write_bytes(man_base, json, strlen(json)) == 0, "write baseline-gated manifest");
  setenv(LLB_EE_D2_ENV_VAR, man_base, 1);
  ec_p_ctx_t vk_bg;
  CHECK(ec_p_ctx_init(&vk_bg, EC_P_DEV_VULKAN) == 0, "V6 baseline-gated Vulkan init");
  CHECK(ec_p_vk_ee_override_count(&vk_bg) == 0, "V6 baseline-gated ee_override_count == 0 (got %d)",
        ec_p_vk_ee_override_count(&vk_bg));
  ec_p_ctx_free(&vk_bg);

  /* V3: 1-bit tampered .spv in valid manifest -> SHA-256 mismatch -> fail-closed rollback */
  CHECK(flip_one_bit(p_conv, 24u) == 0, "V3 flip 1 bit in ec_conv2d.spv");
  setenv(LLB_EE_D2_ENV_VAR, man_valid, 1);
  ec_p_ctx_t vk_tamper;
  VisionOutputs tamper_out;
  CHECK(ec_p_ctx_init(&vk_tamper, EC_P_DEV_VULKAN) == 0, "V3 1-bit tamper Vulkan init succeeds via fail-closed rollback");
  CHECK(ec_p_vk_ee_override_count(&vk_tamper) == 0, "V3 1-bit tamper ee_override_count == 0 (got %d)",
        ec_p_vk_ee_override_count(&vk_tamper));
  CHECK(run_vision_workload(&vk_tamper, &tamper_out) == 0, "V3 1-bit tamper fallback workload ran");
  CHECK(outputs_bit_exact(&base_out, &tamper_out), "V3 1-bit tamper fallback outputs BIT-EXACT vs baseline");
  ec_p_ctx_free(&vk_tamper);

  unsetenv(LLB_EE_D2_ENV_VAR);
  unsetenv("EC_PERCEPTION_EE_VERBOSE");
}

#endif /* !EE_M3_TEST_NO_VULKAN */

/* -------------------------------------------------------------------------
 * Suite B: Metal 4 `.metallib` dispatch slot resolution, SHA-256, MTLB magic,
 *          truncation, TOCTOU tamper, and path-traversal contract
 * ------------------------------------------------------------------------- */
static void test_metal_metallib_dispatch_contract(const char *root) {
  printf("\n=== Suite B: Metal 4 .metallib Dispatch & Security Contract ===\n");

  static const char *const kSlots[7] = {
    "ec_creative_metallib",
    "ec_gemm_bf16",
    "ec_gemm_f16",
    "ec_fa2_bf16",
    "ec_fa2_f16",
    "ec_conv3x3",
    "ec_gemm_w4a8"
  };
  static const char *const kEntries[7] = {
    "ec_creative_metallib",
    "k_metal_gemm_bf16_bf",
    "k_metal_gemm_f16",
    "k_metal_fa2_bf16",
    "k_metal_fa2_f16",
    "k_metal_conv2d_3x3_nhwc_bf16_bf",
    "k_metal_gemm_w4a8"
  };

  char bdir[512], adir[640], man_ok[640], man_bad[640], man_trav[640];
  path_join(bdir, sizeof bdir, root, "metal_bundle");
  path_join(adir, sizeof adir, bdir, "mtlb");
  path_join(man_ok, sizeof man_ok, bdir, "dispatch_metal_ok.json");
  path_join(man_bad, sizeof man_bad, bdir, "dispatch_metal_bad.json");
  path_join(man_trav, sizeof man_trav, bdir, "dispatch_metal_trav.json");
  CHECK(ensure_dir(adir) == 0, "create metal bundle directory");

  char shas[7][65];
  uint64_t szs[7];
  char fpaths[7][768];
  for (int i = 0; i < 7; i++) {
    uint8_t payload[64];
    memset(payload, 0, sizeof payload);
    payload[0] = 'M'; payload[1] = 'T'; payload[2] = 'L'; payload[3] = 'B';
    payload[4] = 0x04u; /* Metal 4.0 marker byte */
    payload[5] = (uint8_t)(i + 1);
    for (size_t k = 6u; k < sizeof payload; k++) payload[k] = (uint8_t)((i * 31u + k * 17u) & 0xffu);
    char fname[128];
    snprintf(fname, sizeof fname, "%s.metallib", kSlots[i]);
    path_join(fpaths[i], sizeof fpaths[i], adir, fname);
    CHECK(write_bytes(fpaths[i], payload, sizeof payload) == 0, "write fixture %s.metallib", kSlots[i]);
    CHECK(llb_ee_d2_hash_reg_file(fpaths[i], LLB_EE_D2_MAX_ARTIFACT_BYTES, &szs[i], shas[i]) == EE_D2_OK,
          "hash fixture %s.metallib", kSlots[i]);
  }

  char json[4096];
  int off = snprintf(json, sizeof json,
    "{\n"
    "  \"schema_version\": \"ee.dispatch_table.v2\",\n"
    "  \"lean_proof_hash\": \"%s\",\n"
    "  \"decision_receipt_sha256\": \"%s\",\n"
    "  \"evidence_verdict\": \"pass\",\n"
    "  \"gate_selected\": \"candidate\",\n"
    "  \"entries\": [\n",
    PROOF_HASH_OK, DECISION_HASH_OK);
  for (int i = 0; i < 7; i++) {
    off += snprintf(json + off, sizeof(json) - (size_t)off,
      "    {\"slot_key\":\"%s\",\"backend\":\"metal\",\"artifact_relpath\":\"mtlb/%s.metallib\","
      "\"sha256\":\"%s\",\"size_bytes\":%llu,\"entry_point\":\"%s\"}%s\n",
      kSlots[i], kSlots[i], shas[i], (unsigned long long)szs[i], kEntries[i],
      (i + 1 < 7) ? "," : "");
  }
  snprintf(json + off, sizeof(json) - (size_t)off, "  ]\n}\n");
  CHECK(write_bytes(man_ok, json, strlen(json)) == 0, "write valid Metal dispatch manifest");

  /* M1: Load via LLB_EE_DISPATCH_TABLE env var and verify all 7 slots */
  setenv(LLB_EE_D2_ENV_VAR, man_ok, 1);
  LlbEeDispatchV2 d2;
  CHECK(llb_ee_d2_load(&d2, NULL) == EE_D2_OK && d2.active_is_candidate == 1,
        "M1 llb_ee_d2_load(env) active for Metal manifest");
  for (int i = 0; i < 7; i++) {
    uint8_t *buf = NULL;
    size_t len = 0u;
    int ok = llb_ee_d2_load_metallib(&d2, kSlots[i], &buf, &len);
    const char *ep = llb_ee_d2_slot_entry_point(&d2, kSlots[i]);
    CHECK(ok == 1 && buf != NULL && len == 64u &&
          memcmp(buf, "MTLB", 4u) == 0 && buf[5] == (uint8_t)(i + 1) &&
          ep != NULL && strcmp(ep, kEntries[i]) == 0,
          "M1 verified metallib slot '%s' (len=%zu, ep=%s)", kSlots[i], len, ep ? ep : "null");
    free(buf);
  }

  /* M2a: Post-load TOCTOU 1-bit tamper on ec_gemm_bf16 -> rejected by load_metallib */
  CHECK(flip_one_bit(fpaths[1], 32u) == 0, "M2a flip 1 bit in ec_gemm_bf16.metallib (TOCTOU)");
  {
    uint8_t *buf = (uint8_t *)(uintptr_t)0x1;
    size_t len = 999u;
    int ok = llb_ee_d2_load_metallib(&d2, "ec_gemm_bf16", &buf, &len);
    CHECK(ok == 0 && buf == NULL && len == 0u, "M2a TOCTOU 1-bit tamper rejected fail-closed");
  }
  llb_ee_d2_destroy(&d2);

  /* M2b: Load-time 1-bit tamper -> EE_D2_ERR_HASH_MISMATCH */
  LlbEeDispatchV2 d2_tamper;
  int trc = llb_ee_d2_load(&d2_tamper, NULL);
  CHECK(trc == EE_D2_ERR_HASH_MISMATCH && d2_tamper.active_is_candidate == 0,
        "M2b load-time 1-bit tamper returns EE_D2_ERR_HASH_MISMATCH (got %d)", trc);
  llb_ee_d2_destroy(&d2_tamper);

  /* M3: Bad magic ("MTLX") and truncated (<16B) metallib with valid SHA-256 -> both rejected */
  char p_bad_magic[768], p_trunc[768];
  path_join(p_bad_magic, sizeof p_bad_magic, adir, "bad_magic.metallib");
  path_join(p_trunc, sizeof p_trunc, adir, "trunc15.metallib");
  uint8_t bad_magic[32] = { 'M', 'T', 'L', 'X', 1, 2, 3, 4 };
  uint8_t trunc15[15] = { 'M', 'T', 'L', 'B', 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11 };
  CHECK(write_bytes(p_bad_magic, bad_magic, sizeof bad_magic) == 0 &&
        write_bytes(p_trunc, trunc15, sizeof trunc15) == 0,
        "M3 write bad-magic and 15B-truncated metallib fixtures");
  char sha_bm[65], sha_tr[65];
  uint64_t sz_bm = 0, sz_tr = 0;
  CHECK(llb_ee_d2_hash_reg_file(p_bad_magic, LLB_EE_D2_MAX_ARTIFACT_BYTES, &sz_bm, sha_bm) == EE_D2_OK &&
        llb_ee_d2_hash_reg_file(p_trunc, LLB_EE_D2_MAX_ARTIFACT_BYTES, &sz_tr, sha_tr) == EE_D2_OK,
        "M3 hash bad-magic and truncated fixtures");
  snprintf(json, sizeof json,
    "{\n"
    "  \"schema_version\": \"ee.dispatch_table.v2\",\n"
    "  \"lean_proof_hash\": \"%s\",\n"
    "  \"decision_receipt_sha256\": \"%s\",\n"
    "  \"evidence_verdict\": \"pass\",\n"
    "  \"gate_selected\": \"candidate\",\n"
    "  \"entries\": [\n"
    "    {\"slot_key\":\"ec_gemm_f16\",\"backend\":\"metal\",\"artifact_relpath\":\"mtlb/bad_magic.metallib\",\"sha256\":\"%s\",\"size_bytes\":%llu,\"entry_point\":\"k_metal_gemm_f16\"},\n"
    "    {\"slot_key\":\"ec_fa2_f16\",\"backend\":\"metal\",\"artifact_relpath\":\"mtlb/trunc15.metallib\",\"sha256\":\"%s\",\"size_bytes\":%llu,\"entry_point\":\"k_metal_fa2_f16\"}\n"
    "  ]\n"
    "}\n",
    PROOF_HASH_OK, DECISION_HASH_OK,
    sha_bm, (unsigned long long)sz_bm,
    sha_tr, (unsigned long long)sz_tr);
  CHECK(write_bytes(man_bad, json, strlen(json)) == 0, "M3 write bad-format Metal manifest");
  LlbEeDispatchV2 d2_bad;
  CHECK(llb_ee_d2_load(&d2_bad, man_bad) == EE_D2_OK, "M3 manifest SHA-256 loads cleanly");
  {
    uint8_t *buf = NULL; size_t len = 0u;
    CHECK(llb_ee_d2_load_metallib(&d2_bad, "ec_gemm_f16", &buf, &len) == 0 && buf == NULL && len == 0u,
          "M3 bad magic 'MTLX' rejected by load_metallib");
    CHECK(llb_ee_d2_load_metallib(&d2_bad, "ec_fa2_f16", &buf, &len) == 0 && buf == NULL && len == 0u,
          "M3 truncated 15B (<16B) MTLB rejected by load_metallib");
  }
  llb_ee_d2_destroy(&d2_bad);

  /* M4: Path traversal rejected */
  snprintf(json, sizeof json,
    "{\n"
    "  \"schema_version\": \"ee.dispatch_table.v2\",\n"
    "  \"lean_proof_hash\": \"%s\",\n"
    "  \"decision_receipt_sha256\": \"%s\",\n"
    "  \"evidence_verdict\": \"pass\",\n"
    "  \"gate_selected\": \"candidate\",\n"
    "  \"entries\": [\n"
    "    {\"slot_key\":\"ec_creative_metallib\",\"backend\":\"metal\",\"artifact_relpath\":\"../escape.metallib\",\"sha256\":\"%s\",\"size_bytes\":%llu,\"entry_point\":\"ec_creative_metallib\"}\n"
    "  ]\n"
    "}\n",
    PROOF_HASH_OK, DECISION_HASH_OK, shas[0], (unsigned long long)szs[0]);
  CHECK(write_bytes(man_trav, json, strlen(json)) == 0, "M4 write path-traversal manifest");
  LlbEeDispatchV2 d2_trav;
  int ptrc = llb_ee_d2_load(&d2_trav, man_trav);
  CHECK(ptrc == EE_D2_ERR_PATH_TRAVERSAL && d2_trav.active_is_candidate == 0,
        "M4 path traversal rejected (rc=%d)", ptrc);
  llb_ee_d2_destroy(&d2_trav);

  /* M5: Vision allowlist helper direct verification */
  CHECK(llb_ee_d2_is_vision_slot("ec_conv2d_tc") == 1 &&
        llb_ee_d2_is_vision_slot("ec_fa2") == 1 &&
        llb_ee_d2_is_vision_slot("ec_gemm_w4a8") == 1 &&
        llb_ee_d2_is_vision_slot("ec_sam3_roi") == 1 &&
        llb_ee_d2_is_vision_slot("ec_conv2d") == 0 &&
        llb_ee_d2_is_vision_slot("ec_unknown") == 0 &&
        llb_ee_d2_is_vision_slot(NULL) == 0,
        "M5 exact 4-slot Vision allowlist enforced");

  unsetenv(LLB_EE_D2_ENV_VAR);
}

int main(int argc, char **argv) {
  const char *root = "/var/tmp/ee-m3-mv/test_fixtures";
  int skip_vk = 0;
  for (int i = 1; i < argc; i++) {
    if (strcmp(argv[i], "--dir") == 0 && i + 1 < argc) root = argv[++i];
    else if (strcmp(argv[i], "--no-vulkan") == 0) skip_vk = 1;
  }
  if (ensure_dir(root) != 0) {
    fprintf(stderr, "failed to create test dir %s\n", root);
    return 2;
  }

#if !defined(EE_M3_TEST_NO_VULKAN)
  if (!skip_vk) {
    test_vision_vulkan_overrides(root);
  }
#else
  (void)skip_vk;
#endif
  test_metal_metallib_dispatch_contract(root);

  printf("\n=== SUMMARY: %d PASSED, %d FAILED ===\n", g_pass, g_fail);
  return (g_fail == 0) ? 0 : 1;
}
