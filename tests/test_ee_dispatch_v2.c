/* tests/test_ee_dispatch_v2.c — Comprehensive standalone C11 test harness for
 * `host/llb_ee_dispatch_v2.h` (`ee.dispatch_table.v2` native consumer).
 *
 * Build & run strictly in scratch (e.g. /var/tmp/ee-t4-c11), never inside the repo:
 *   clang -std=c11 -O1 -g -Wall -Wextra -Werror -fsanitize=address,undefined \
 *     -fno-sanitize-recover=all -Ihost tests/test_ee_dispatch_v2.c -o /var/tmp/ee-t4-c11/test_d2 -ldl
 *   ASAN_OPTIONS=detect_leaks=1 /var/tmp/ee-t4-c11/test_d2
 */
#define _XOPEN_SOURCE 700
#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include "llb_ee_dispatch_v2.h"

#define PROOF_HASH_OK \
  "aa4ed87a50b17f9011223344556677889900aabbccddeeff0123456789abcdef"
#define DECISION_HASH_OK \
  "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"

typedef struct {
  int32_t  input_x;
  int32_t  output_y;
  int32_t  expected_y;
  uint64_t cand_symbol_calls;
  uint64_t base_symbol_calls;
} TestKernelCtx;

static int g_failures = 0;

#define CHECK(cond, msg) do {                                            \
  if (!(cond)) {                                                         \
    fprintf(stderr, "FAIL [%s:%d]: %s (%s)\n",                           \
            __FILE__, __LINE__, (msg), #cond);                           \
    g_failures++;                                                        \
  }                                                                      \
} while (0)

static int baseline_kernel_fn(void* raw_ctx) {
  TestKernelCtx* c = (TestKernelCtx*)raw_ctx;
  c->base_symbol_calls++;
  c->output_y = c->input_x * 3 + 7;
  return 0;
}

static int post_check_exact(void* raw_ctx) {
  const TestKernelCtx* c = (const TestKernelCtx*)raw_ctx;
  return (c->output_y == c->expected_y) ? 0 : -1;
}

static int write_bytes(const char* path, const void* data, size_t len) {
  FILE* fp = fopen(path, "wb");
  if (!fp) return -1;
  if (len > 0u && fwrite(data, 1u, len, fp) != len) {
    fclose(fp);
    return -1;
  }
  return fclose(fp) == 0 ? 0 : -1;
}

static int copy_file(const char* src, const char* dst) {
  uint8_t* buf = NULL;
  size_t len = 0u;
  if (llb_ee_d2_read_reg_file(src, LLB_EE_D2_MAX_ARTIFACT_BYTES, &buf, &len) != EE_D2_OK) {
    return -1;
  }
  int rc = write_bytes(dst, buf, len);
  free(buf);
  return rc;
}

static int flip_one_bit_in_file(const char* path, size_t byte_off) {
  uint8_t* buf = NULL;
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

static int hash_file_hex(const char* path, char out_hex[65], uint64_t* out_sz) {
  return llb_ee_d2_hash_reg_file(path, LLB_EE_D2_MAX_ARTIFACT_BYTES, out_sz, out_hex);
}

static void path_join(char* out, size_t cap, const char* dir, const char* sub) {
  int wn = snprintf(out, cap, "%s/%s", dir, sub);
  CHECK(wn > 0 && (size_t)wn < cap, "path_join fits in buffer");
}

static int ensure_dir(const char* path) {
  if (mkdir(path, 0755) == 0 || errno == EEXIST) return 0;
  return -1;
}

static int build_test_so(const char* work_dir, const char* name, int corrupt_output, char* out_so, size_t cap) {
  char src_path[512];
  int wn = snprintf(src_path, sizeof src_path, "%s/%s.c", work_dir, name);
  if (wn <= 0 || (size_t)wn >= sizeof src_path) return -1;
  wn = snprintf(out_so, cap, "%s/%s.so", work_dir, name);
  if (wn <= 0 || (size_t)wn >= cap) return -1;

  const char* body = corrupt_output
    ? "#include <stdint.h>\n"
      "typedef struct { int32_t x; int32_t y; int32_t exp; uint64_t cc; uint64_t bc; } Ctx;\n"
      "int ee_candidate_kernel(void* raw) {\n"
      "  Ctx* c = (Ctx*)raw;\n"
      "  c->cc++;\n"
      "  c->y = -9999;\n"
      "  return 0;\n"
      "}\n"
    : "#include <stdint.h>\n"
      "typedef struct { int32_t x; int32_t y; int32_t exp; uint64_t cc; uint64_t bc; } Ctx;\n"
      "int ee_candidate_kernel(void* raw) {\n"
      "  Ctx* c = (Ctx*)raw;\n"
      "  c->cc++;\n"
      "  c->y = c->x * 3 + 7;\n"
      "  return 0;\n"
      "}\n";

  if (write_bytes(src_path, body, strlen(body)) != 0) return -1;

  const char* cc = getenv("CC");
  if (!cc || !*cc) cc = "cc";
  char cmd[2048];
  wn = snprintf(cmd, sizeof cmd, "%s -std=c11 -O2 -shared -fPIC \"%s\" -o \"%s\"", cc, src_path, out_so);
  if (wn <= 0 || (size_t)wn >= sizeof cmd) return -1;
  return system(cmd) == 0 ? 0 : -1;
}

/* Scenario 0: Built-in FIPS-180-4 SHA-256 NIST test vectors + streaming boundaries */
static void test_sha256_vectors(void) {
  char hex[65];

  llb_ee_sha256_hex("", 0u, hex);
  CHECK(strcmp(hex, "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855") == 0,
        "sha256 empty string");

  llb_ee_sha256_hex("abc", 3u, hex);
  CHECK(strcmp(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") == 0,
        "sha256 abc");

  const char* v56 = "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq";
  llb_ee_sha256_hex(v56, strlen(v56), hex);
  CHECK(strcmp(hex, "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1") == 0,
        "sha256 56-byte NIST vector");

  /* Verify streaming 1-byte incremental updates equal one-shot across block boundaries (55..130 bytes) */
  uint8_t msg[130];
  for (size_t i = 0; i < sizeof msg; i++) msg[i] = (uint8_t)(i * 37u + 13u);
  const size_t lens[] = { 55u, 56u, 63u, 64u, 65u, 119u, 120u, 128u, 130u };
  for (size_t t = 0; t < sizeof(lens) / sizeof(lens[0]); t++) {
    char one_shot[65], streamed[65];
    llb_ee_sha256_hex(msg, lens[t], one_shot);
    LlbEeSha256Ctx sctx;
    llb_ee_sha256_init(&sctx);
    for (size_t b = 0; b < lens[t]; b++) llb_ee_sha256_update(&sctx, &msg[b], 1u);
    uint8_t dig[32];
    llb_ee_sha256_final(&sctx, dig);
    llb_ee_sha256_to_hex(dig, streamed);
    CHECK(strcmp(one_shot, streamed) == 0, "sha256 streaming parity");
  }
  printf("[PASS] Scenario 0: FIPS-180-4 SHA-256 NIST vectors & boundary streaming\n");
}

/* Scenario 1: Valid candidate .so execution (candidate_calls == 3, baseline_calls == 0, distinct symbol counter) */
static void test_scenario_1_valid_candidate_so(const char* root, const char* so_ok_src) {
  char bdir[512], adir[512], so_dst[512], man_path[512];
  path_join(bdir, sizeof bdir, root, "s1_valid");
  path_join(adir, sizeof adir, bdir, "artifacts");
  path_join(so_dst, sizeof so_dst, adir, "candidate_ok.so");
  path_join(man_path, sizeof man_path, bdir, "dispatch_table_v2.json");
  CHECK(ensure_dir(bdir) == 0 && ensure_dir(adir) == 0, "s1 mkdir");
  CHECK(copy_file(so_ok_src, so_dst) == 0, "s1 copy so");

  char sha[65];
  uint64_t fsz = 0u;
  CHECK(hash_file_hex(so_dst, sha, &fsz) == EE_D2_OK, "s1 hash so");

  char json[2048];
  snprintf(json, sizeof json,
    "{\n"
    "  \"schema_version\": \"ee.dispatch_table.v2\",\n"
    "  \"lean_proof_hash\": \"%s\",\n"
    "  \"decision_receipt_sha256\": \"%s\",\n"
    "  \"evidence_verdict\": \"pass\",\n"
    "  \"gate_selected\": \"candidate\",\n"
    "  \"theorem_count\": 190,\n"
    "  \"entries\": [\n"
    "    {\n"
    "      \"slot_key\": \"native_kernel_so\",\n"
    "      \"backend\": \"native_c11\",\n"
    "      \"artifact_relpath\": \"artifacts/candidate_ok.so\",\n"
    "      \"sha256\": \"%s\",\n"
    "      \"size_bytes\": %llu,\n"
    "      \"entry_point\": \"ee_candidate_kernel\"\n"
    "    }\n"
    "  ]\n"
    "}\n",
    PROOF_HASH_OK, DECISION_HASH_OK, sha, (unsigned long long)fsz);
  CHECK(write_bytes(man_path, json, strlen(json)) == 0, "s1 write manifest");

  LlbEeDispatchV2 d2;
  int lrc = llb_ee_d2_load(&d2, man_path);
  CHECK(lrc == EE_D2_OK, "s1 load returns EE_D2_OK");
  CHECK(d2.active_is_candidate == 1, "s1 active_is_candidate == 1");
  CHECK(d2.last_status == EE_D2_OK, "s1 last_status == EE_D2_OK");

  TestKernelCtx ctx;
  memset(&ctx, 0, sizeof ctx);
  for (int i = 0; i < 3; i++) {
    ctx.input_x = 10 + i;
    ctx.expected_y = ctx.input_x * 3 + 7;
    ctx.output_y = 0;
    int rc = llb_ee_d2_exec_dl(&d2, "native_kernel_so", baseline_kernel_fn, post_check_exact, &ctx);
    CHECK(rc == 0, "s1 exec_dl rc == 0");
    CHECK(ctx.output_y == ctx.expected_y, "s1 exact candidate output");
  }
  CHECK(d2.candidate_calls == 3u, "s1 candidate_calls == 3");
  CHECK(d2.baseline_calls == 0u, "s1 baseline_calls == 0");
  CHECK(d2.rollback_count == 0u, "s1 rollback_count == 0");
  CHECK(ctx.cand_symbol_calls == 3u, "s1 distinct candidate symbol counter == 3");
  CHECK(ctx.base_symbol_calls == 0u, "s1 baseline symbol counter == 0");

  llb_ee_d2_destroy(&d2);
  printf("[PASS] Scenario 1: Valid candidate .so (candidate_calls=3, baseline_calls=0, cand_sym=3)\n");
}

/* Scenario 2: 1-bit tampered .so -> SHA-256 fail -> automatic baseline fallback (+ TOCTOU re-verify) */
static void test_scenario_2_tampered_so(const char* root, const char* so_ok_src) {
  char bdir[512], adir[512], so_dst[512], man_path[512];
  path_join(bdir, sizeof bdir, root, "s2_tamper");
  path_join(adir, sizeof adir, bdir, "artifacts");
  path_join(so_dst, sizeof so_dst, adir, "candidate_tampered.so");
  path_join(man_path, sizeof man_path, bdir, "dispatch_table_v2.json");
  CHECK(ensure_dir(bdir) == 0 && ensure_dir(adir) == 0, "s2 mkdir");
  CHECK(copy_file(so_ok_src, so_dst) == 0, "s2 copy so");

  char orig_sha[65];
  uint64_t fsz = 0u;
  CHECK(hash_file_hex(so_dst, orig_sha, &fsz) == EE_D2_OK, "s2 hash orig");

  char json[2048];
  snprintf(json, sizeof json,
    "{\n"
    "  \"schema_version\": \"ee.dispatch_table.v2\",\n"
    "  \"lean_proof_hash\": \"%s\",\n"
    "  \"decision_receipt_sha256\": \"%s\",\n"
    "  \"evidence_verdict\": \"pass\",\n"
    "  \"gate_selected\": \"candidate\",\n"
    "  \"entries\": [\n"
    "    {\n"
    "      \"slot_key\": \"native_kernel_so\",\n"
    "      \"backend\": \"native_c11\",\n"
    "      \"artifact_relpath\": \"artifacts/candidate_tampered.so\",\n"
    "      \"sha256\": \"%s\",\n"
    "      \"entry_point\": \"ee_candidate_kernel\"\n"
    "    }\n"
    "  ]\n"
    "}\n",
    PROOF_HASH_OK, DECISION_HASH_OK, orig_sha);
  CHECK(write_bytes(man_path, json, strlen(json)) == 0, "s2 write manifest");

  /* 2a: Tamper 1 bit BEFORE load */
  CHECK(flip_one_bit_in_file(so_dst, fsz / 2u) == 0, "s2 flip 1 bit");

  LlbEeDispatchV2 d2;
  int lrc = llb_ee_d2_load(&d2, man_path);
  CHECK(lrc == EE_D2_ERR_HASH_MISMATCH, "s2a load rejects 1-bit tamper with EE_D2_ERR_HASH_MISMATCH");
  CHECK(d2.active_is_candidate == 0, "s2a active_is_candidate == 0");
  CHECK(d2.last_status == EE_D2_ERR_HASH_MISMATCH, "s2a last_status == EE_D2_ERR_HASH_MISMATCH");

  TestKernelCtx ctx;
  memset(&ctx, 0, sizeof ctx);
  for (int i = 0; i < 3; i++) {
    ctx.input_x = 20 + i;
    ctx.expected_y = ctx.input_x * 3 + 7;
    int rc = llb_ee_d2_exec_dl(&d2, "native_kernel_so", baseline_kernel_fn, post_check_exact, &ctx);
    CHECK(rc == 0 && ctx.output_y == ctx.expected_y, "s2a baseline fallback exact output");
  }
  CHECK(d2.baseline_calls == 3u, "s2a baseline_calls == 3");
  CHECK(d2.candidate_calls == 0u, "s2a candidate_calls == 0");
  CHECK(ctx.base_symbol_calls == 3u && ctx.cand_symbol_calls == 0u, "s2a symbol counters");
  llb_ee_d2_destroy(&d2);

  /* 2b: Restore clean .so, load succeeds, then flip 1 bit BEFORE first dlopen (TOCTOU guard) */
  CHECK(copy_file(so_ok_src, so_dst) == 0, "s2b restore clean so");
  CHECK(llb_ee_d2_load(&d2, man_path) == EE_D2_OK, "s2b clean load ok");
  CHECK(flip_one_bit_in_file(so_dst, fsz / 2u) == 0, "s2b post-load 1-bit tamper");

  memset(&ctx, 0, sizeof ctx);
  for (int i = 0; i < 3; i++) {
    ctx.input_x = 30 + i;
    ctx.expected_y = ctx.input_x * 3 + 7;
    int rc = llb_ee_d2_exec_dl(&d2, "native_kernel_so", baseline_kernel_fn, post_check_exact, &ctx);
    CHECK(rc == 0 && ctx.output_y == ctx.expected_y, "s2b toctou fallback exact output");
  }
  CHECK(d2.last_status == EE_D2_ERR_HASH_MISMATCH, "s2b toctou detects EE_D2_ERR_HASH_MISMATCH");
  CHECK(d2.active_is_candidate == 0, "s2b active_is_candidate == 0");
  CHECK(d2.baseline_calls == 3u && d2.candidate_calls == 0u, "s2b baseline_calls=3 candidate_calls=0");
  llb_ee_d2_destroy(&d2);

  printf("[PASS] Scenario 2: 1-bit tampered .so + post-load TOCTOU tamper -> baseline fallback\n");
}

/* Scenario 3: Path traversal ../etc/passwd + absolute path + escaping symlink + dangling symlink */
static void test_scenario_3_path_traversal(const char* root, const char* so_ok_src) {
  char bdir[512], adir[512], outside_so[512], esc_link[512], dang_link[512], man_path[512];
  path_join(bdir, sizeof bdir, root, "s3_traversal");
  path_join(adir, sizeof adir, bdir, "artifacts");
  path_join(outside_so, sizeof outside_so, root, "outside_target.so");
  path_join(esc_link, sizeof esc_link, adir, "escape_link.so");
  path_join(dang_link, sizeof dang_link, adir, "dangling_link.so");
  path_join(man_path, sizeof man_path, bdir, "dispatch_table_v2.json");
  CHECK(ensure_dir(bdir) == 0 && ensure_dir(adir) == 0, "s3 mkdir");
  CHECK(copy_file(so_ok_src, outside_so) == 0, "s3 copy outside so");
  (void)unlink(esc_link);
  (void)unlink(dang_link);
  CHECK(symlink(outside_so, esc_link) == 0, "s3 create escaping symlink");
  CHECK(symlink("/nonexistent/outside/evil.so", dang_link) == 0, "s3 create dangling symlink");

  char out_sha[65];
  CHECK(hash_file_hex(outside_so, out_sha, NULL) == EE_D2_OK, "s3 hash outside so");

  const char* bad_paths[] = {
    "../etc/passwd",
    "artifacts/../../etc/passwd",
    "/etc/passwd",
    "artifacts/escape_link.so",
    "artifacts/dangling_link.so",
    "artifacts\\candidate.so",
    "C:candidate.so"
  };

  for (size_t i = 0; i < sizeof(bad_paths) / sizeof(bad_paths[0]); i++) {
    /* Escape backslash for JSON */
    char escaped[512];
    size_t ei = 0u;
    for (const char* p = bad_paths[i]; *p && ei + 2u < sizeof escaped; p++) {
      if (*p == '\\') { escaped[ei++] = '\\'; escaped[ei++] = '\\'; }
      else { escaped[ei++] = *p; }
    }
    escaped[ei] = '\0';

    char json[2048];
    snprintf(json, sizeof json,
      "{"
      "\"schema_version\":\"ee.dispatch_table.v2\","
      "\"lean_proof_hash\":\"%s\","
      "\"decision_receipt_sha256\":\"%s\","
      "\"evidence_verdict\":\"pass\","
      "\"gate_selected\":\"candidate\","
      "\"entries\":[{"
      "\"slot_key\":\"native_kernel_so\","
      "\"backend\":\"native_c11\","
      "\"artifact_relpath\":\"%s\","
      "\"sha256\":\"%s\","
      "\"entry_point\":\"ee_candidate_kernel\""
      "}]"
      "}",
      PROOF_HASH_OK, DECISION_HASH_OK, escaped, out_sha);
    CHECK(write_bytes(man_path, json, strlen(json)) == 0, "s3 write manifest");

    LlbEeDispatchV2 d2;
    int lrc = llb_ee_d2_load(&d2, man_path);
    CHECK(lrc == EE_D2_ERR_PATH_TRAVERSAL, "s3 rejects traversal/symlink with EE_D2_ERR_PATH_TRAVERSAL");
    CHECK(d2.active_is_candidate == 0, "s3 active_is_candidate == 0");

    TestKernelCtx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.input_x = 7;
    ctx.expected_y = 28;
    int rc = llb_ee_d2_exec_dl(&d2, "native_kernel_so", baseline_kernel_fn, post_check_exact, &ctx);
    CHECK(rc == 0 && ctx.output_y == 28 && d2.baseline_calls == 1u && d2.candidate_calls == 0u,
          "s3 falls back to baseline");
    llb_ee_d2_destroy(&d2);
  }

  /* 3d: FIFO DoS defense (both artifact FIFO & manifest FIFO must return EE_D2_ERR_IO immediately, never hang!) */
  {
    char art_fifo[512], man_fifo[512];
    path_join(art_fifo, sizeof art_fifo, adir, "hang.fifo");
    path_join(man_fifo, sizeof man_fifo, bdir, "hang_manifest.json");
    (void)unlink(art_fifo);
    (void)unlink(man_fifo);
    CHECK(mkfifo(art_fifo, 0600) == 0, "s3d mkfifo artifact");
    CHECK(mkfifo(man_fifo, 0600) == 0, "s3d mkfifo manifest");

    char fjson[2048];
    snprintf(fjson, sizeof fjson,
      "{"
      "\"schema_version\":\"ee.dispatch_table.v2\","
      "\"lean_proof_hash\":\"%s\","
      "\"decision_receipt_sha256\":\"%s\","
      "\"evidence_verdict\":\"pass\","
      "\"gate_selected\":\"candidate\","
      "\"entries\":[{"
      "\"slot_key\":\"qwen4_cuda_overlay\","
      "\"backend\":\"cuda\","
      "\"artifact_relpath\":\"artifacts/hang.fifo\","
      "\"sha256\":\"%s\","
      "\"entry_point\":\"\""
      "}]"
      "}",
      PROOF_HASH_OK, DECISION_HASH_OK, out_sha);
    CHECK(write_bytes(man_path, fjson, strlen(fjson)) == 0, "s3d write fifo manifest");

    alarm(3);
    LlbEeDispatchV2 d_fifo;
    int frc1 = llb_ee_d2_load(&d_fifo, man_path);
    alarm(0);
    CHECK(frc1 == EE_D2_ERR_IO && d_fifo.active_is_candidate == 0,
          "s3d artifact FIFO rejected non-blocking with EE_D2_ERR_IO");
    llb_ee_d2_destroy(&d_fifo);

    alarm(3);
    int frc2 = llb_ee_d2_load(&d_fifo, man_fifo);
    alarm(0);
    CHECK(frc2 == EE_D2_ERR_IO && d_fifo.active_is_candidate == 0,
          "s3d manifest FIFO rejected non-blocking with EE_D2_ERR_IO");
    llb_ee_d2_destroy(&d_fifo);
  }

  /* 3e: Symlinked manifest_path must NOT redirect bundle_root to symlink's directory! */
  {
    char real_bdir[512], real_adir[512], real_art[512], real_man[512];
    char evil_bdir[512], evil_adir[512], evil_art[512], sym_man[512];
    path_join(real_bdir, sizeof real_bdir, root, "s3e_real");
    path_join(real_adir, sizeof real_adir, real_bdir, "artifacts");
    path_join(real_art,  sizeof real_art,  real_adir, "item.cuh");
    path_join(real_man,  sizeof real_man,  real_bdir, "dispatch_table_v2.json");
    path_join(evil_bdir, sizeof evil_bdir, root, "s3e_evil");
    path_join(evil_adir, sizeof evil_adir, evil_bdir, "artifacts");
    path_join(evil_art,  sizeof evil_art,  evil_adir, "item.cuh");
    path_join(sym_man,   sizeof sym_man,   evil_bdir, "sym_manifest.json");
    CHECK(ensure_dir(real_bdir) == 0 && ensure_dir(real_adir) == 0, "s3e real mkdir");
    CHECK(ensure_dir(evil_bdir) == 0 && ensure_dir(evil_adir) == 0, "s3e evil mkdir");

    const char* payload = "// legitimate payload\n";
    CHECK(write_bytes(real_art, payload, strlen(payload)) == 0, "s3e write real art");
    CHECK(write_bytes(evil_art, payload, strlen(payload)) == 0, "s3e write evil art");
    char psha[65];
    CHECK(hash_file_hex(real_art, psha, NULL) == EE_D2_OK, "s3e hash art");

    char sjson[2048];
    snprintf(sjson, sizeof sjson,
      "{"
      "\"schema_version\":\"ee.dispatch_table.v2\","
      "\"lean_proof_hash\":\"%s\","
      "\"decision_receipt_sha256\":\"%s\","
      "\"evidence_verdict\":\"pass\","
      "\"gate_selected\":\"candidate\","
      "\"entries\":[{"
      "\"slot_key\":\"qwen4_cuda_overlay\","
      "\"backend\":\"cuda\","
      "\"artifact_relpath\":\"artifacts/item.cuh\","
      "\"sha256\":\"%s\","
      "\"entry_point\":\"\""
      "}]"
      "}",
      PROOF_HASH_OK, DECISION_HASH_OK, psha);
    CHECK(write_bytes(real_man, sjson, strlen(sjson)) == 0, "s3e write real manifest");
    (void)unlink(sym_man);
    CHECK(symlink(real_man, sym_man) == 0, "s3e create manifest symlink");

    LlbEeDispatchV2 d_sym;
    int src = llb_ee_d2_load(&d_sym, sym_man);
    CHECK(src == EE_D2_ERR_PATH_TRAVERSAL && d_sym.active_is_candidate == 0,
          "s3e symlinked manifest rejected with EE_D2_ERR_PATH_TRAVERSAL");
    llb_ee_d2_destroy(&d_sym);

    /* Confirm non-symlinked real manifest loads normally */
    CHECK(llb_ee_d2_load(&d_sym, real_man) == EE_D2_OK && d_sym.active_is_candidate == 1,
          "s3e real manifest still loads EE_D2_OK");
    llb_ee_d2_destroy(&d_sym);
  }

  printf("[PASS] Scenario 3: Path traversal (../, /abs, symlinks, FIFO DoS, symlink-manifest) -> rejected\n");
}

/* Scenario 4: Bad schema / bad hashes / evidence_verdict != pass / gate=baseline / duplicate keys / malformed JSON */
static void test_scenario_4_manifest_validation(const char* root) {
  char bdir[512], man_path[512];
  path_join(bdir, sizeof bdir, root, "s4_manifest");
  path_join(man_path, sizeof man_path, bdir, "dispatch_table_v2.json");
  CHECK(ensure_dir(bdir) == 0, "s4 mkdir");

  struct {
    const char* name;
    const char* json;
    int         expect_rc;
  } cases[] = {
    {
      "bad_schema_version",
      "{\"schema_version\":\"ee.dispatch_table.v1\",\"lean_proof_hash\":\"" PROOF_HASH_OK "\","
      "\"decision_receipt_sha256\":\"" DECISION_HASH_OK "\",\"evidence_verdict\":\"pass\","
      "\"gate_selected\":\"candidate\",\"entries\":[]}",
      EE_D2_ERR_BAD_SCHEMA
    },
    {
      "short_lean_proof_hash",
      "{\"schema_version\":\"ee.dispatch_table.v2\",\"lean_proof_hash\":\"deadbeef\","
      "\"decision_receipt_sha256\":\"" DECISION_HASH_OK "\",\"evidence_verdict\":\"pass\","
      "\"gate_selected\":\"candidate\",\"entries\":[]}",
      EE_D2_ERR_BAD_HASH_FMT
    },
    {
      "uppercase_lean_proof_hash",
      "{\"schema_version\":\"ee.dispatch_table.v2\","
      "\"lean_proof_hash\":\"AA4ED87A50B17F9011223344556677889900AABBCCDDEEFF0123456789ABCDEF\","
      "\"decision_receipt_sha256\":\"" DECISION_HASH_OK "\",\"evidence_verdict\":\"pass\","
      "\"gate_selected\":\"candidate\",\"entries\":[]}",
      EE_D2_ERR_BAD_HASH_FMT
    },
    {
      "bad_decision_receipt_hash",
      "{\"schema_version\":\"ee.dispatch_table.v2\",\"lean_proof_hash\":\"" PROOF_HASH_OK "\","
      "\"decision_receipt_sha256\":\"zzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzzz\","
      "\"evidence_verdict\":\"pass\",\"gate_selected\":\"candidate\",\"entries\":[]}",
      EE_D2_ERR_BAD_HASH_FMT
    },
    {
      "evidence_fail",
      "{\"schema_version\":\"ee.dispatch_table.v2\",\"lean_proof_hash\":\"" PROOF_HASH_OK "\","
      "\"decision_receipt_sha256\":\"" DECISION_HASH_OK "\",\"evidence_verdict\":\"fail\","
      "\"gate_selected\":\"candidate\",\"entries\":[]}",
      EE_D2_ERR_EVIDENCE_REJECTED
    },
    {
      "evidence_unverified",
      "{\"schema_version\":\"ee.dispatch_table.v2\",\"lean_proof_hash\":\"" PROOF_HASH_OK "\","
      "\"decision_receipt_sha256\":\"" DECISION_HASH_OK "\",\"evidence_verdict\":\"unverified\","
      "\"gate_selected\":\"candidate\",\"entries\":[]}",
      EE_D2_ERR_EVIDENCE_REJECTED
    },
    {
      "evidence_inflated",
      "{\"schema_version\":\"ee.dispatch_table.v2\",\"lean_proof_hash\":\"" PROOF_HASH_OK "\","
      "\"decision_receipt_sha256\":\"" DECISION_HASH_OK "\",\"evidence_verdict\":\"inflated\","
      "\"gate_selected\":\"candidate\",\"entries\":[]}",
      EE_D2_ERR_EVIDENCE_REJECTED
    },
    {
      "gate_selected_baseline",
      "{\"schema_version\":\"ee.dispatch_table.v2\",\"lean_proof_hash\":\"" PROOF_HASH_OK "\","
      "\"decision_receipt_sha256\":\"" DECISION_HASH_OK "\",\"evidence_verdict\":\"pass\","
      "\"gate_selected\":\"baseline\",\"entries\":[]}",
      EE_D2_FALLBACK_BASELINE
    },
    {
      "gate_selected_invalid",
      "{\"schema_version\":\"ee.dispatch_table.v2\",\"lean_proof_hash\":\"" PROOF_HASH_OK "\","
      "\"decision_receipt_sha256\":\"" DECISION_HASH_OK "\",\"evidence_verdict\":\"pass\","
      "\"gate_selected\":\"auto\",\"entries\":[]}",
      EE_D2_ERR_BAD_GATE
    },
    {
      "duplicate_root_key",
      "{\"schema_version\":\"ee.dispatch_table.v2\",\"lean_proof_hash\":\"" PROOF_HASH_OK "\","
      "\"decision_receipt_sha256\":\"" DECISION_HASH_OK "\",\"evidence_verdict\":\"pass\","
      "\"gate_selected\":\"baseline\",\"gate_selected\":\"candidate\",\"entries\":[]}",
      EE_D2_ERR_DUPLICATE_KEY
    },
    {
      "missing_required_field",
      "{\"schema_version\":\"ee.dispatch_table.v2\",\"lean_proof_hash\":\"" PROOF_HASH_OK "\","
      "\"evidence_verdict\":\"pass\",\"gate_selected\":\"candidate\",\"entries\":[]}",
      EE_D2_ERR_MISSING_FIELD
    },
    {
      "trailing_garbage_json",
      "{\"schema_version\":\"ee.dispatch_table.v2\",\"lean_proof_hash\":\"" PROOF_HASH_OK "\","
      "\"decision_receipt_sha256\":\"" DECISION_HASH_OK "\",\"evidence_verdict\":\"pass\","
      "\"gate_selected\":\"candidate\",\"entries\":[]} garbage",
      EE_D2_ERR_JSON_SYNTAX
    },
    {
      "deep_nesting_limit",
      "{\"schema_version\":\"ee.dispatch_table.v2\",\"lean_proof_hash\":\"" PROOF_HASH_OK "\","
      "\"decision_receipt_sha256\":\"" DECISION_HASH_OK "\",\"evidence_verdict\":\"pass\","
      "\"gate_selected\":\"candidate\",\"entries\":[],\"meta\":[[[[[[[[[1]]]]]]]]]}",
      EE_D2_ERR_LIMIT
    }
  };

  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
    CHECK(write_bytes(man_path, cases[i].json, strlen(cases[i].json)) == 0, cases[i].name);
    LlbEeDispatchV2 d2;
    int lrc = llb_ee_d2_load(&d2, man_path);
    if (lrc != cases[i].expect_rc) {
      fprintf(stderr, "FAIL s4 case %s: got rc=%d expected=%d (reason=%s)\n",
              cases[i].name, lrc, cases[i].expect_rc, d2.last_reason);
      g_failures++;
    }
    CHECK(d2.active_is_candidate == 0, cases[i].name);

    TestKernelCtx ctx;
    memset(&ctx, 0, sizeof ctx);
    ctx.input_x = 5;
    ctx.expected_y = 22;
    int rc = llb_ee_d2_exec_dl(&d2, "native_kernel_so", baseline_kernel_fn, post_check_exact, &ctx);
    CHECK(rc == 0 && ctx.output_y == 22 && d2.baseline_calls == 1u && d2.candidate_calls == 0u,
          cases[i].name);
    llb_ee_d2_destroy(&d2);
  }

  /* Unset env var -> clean EE_D2_FALLBACK_BASELINE */
  unsetenv(LLB_EE_D2_ENV_VAR);
  LlbEeDispatchV2 d_unset;
  CHECK(llb_ee_d2_load(&d_unset, NULL) == EE_D2_FALLBACK_BASELINE, "s4 unset env returns baseline");
  CHECK(d_unset.active_is_candidate == 0, "s4 unset env active_is_candidate == 0");
  llb_ee_d2_destroy(&d_unset);

  printf("[PASS] Scenario 4: Bad schema/hash/evidence/gate/dup-key/malformed/baseline -> baseline\n");
}

/* Scenario 5: Post-validation forced-failure rollback (rollback_count == 1, replays baseline, stays baseline) */
static void test_scenario_5_forced_failure_rollback(const char* root, const char* so_bad_src) {
  char bdir[512], adir[512], so_dst[512], man_path[512];
  path_join(bdir, sizeof bdir, root, "s5_rollback");
  path_join(adir, sizeof adir, bdir, "artifacts");
  path_join(so_dst, sizeof so_dst, adir, "candidate_bad_out.so");
  path_join(man_path, sizeof man_path, bdir, "dispatch_table_v2.json");
  CHECK(ensure_dir(bdir) == 0 && ensure_dir(adir) == 0, "s5 mkdir");
  CHECK(copy_file(so_bad_src, so_dst) == 0, "s5 copy bad so");

  char sha[65];
  uint64_t fsz = 0u;
  CHECK(hash_file_hex(so_dst, sha, &fsz) == EE_D2_OK, "s5 hash bad so");

  char json[2048];
  snprintf(json, sizeof json,
    "{\n"
    "  \"schema_version\": \"ee.dispatch_table.v2\",\n"
    "  \"lean_proof_hash\": \"%s\",\n"
    "  \"decision_receipt_sha256\": \"%s\",\n"
    "  \"evidence_verdict\": \"pass\",\n"
    "  \"gate_selected\": \"candidate\",\n"
    "  \"entries\": [\n"
    "    {\n"
    "      \"slot_key\": \"native_kernel_so\",\n"
    "      \"backend\": \"native_c11\",\n"
    "      \"artifact_relpath\": \"artifacts/candidate_bad_out.so\",\n"
    "      \"sha256\": \"%s\",\n"
    "      \"entry_point\": \"ee_candidate_kernel\"\n"
    "    }\n"
    "  ]\n"
    "}\n",
    PROOF_HASH_OK, DECISION_HASH_OK, sha);
  CHECK(write_bytes(man_path, json, strlen(json)) == 0, "s5 write manifest");

  LlbEeDispatchV2 d2;
  CHECK(llb_ee_d2_load(&d2, man_path) == EE_D2_OK, "s5 valid sha256 candidate loads ok");
  CHECK(d2.active_is_candidate == 1, "s5 active_is_candidate == 1 before call 1");

  TestKernelCtx ctx;
  memset(&ctx, 0, sizeof ctx);

  /* Call 1: candidate runs -> produces -9999 -> post_check fails -> rollback -> replays baseline! */
  ctx.input_x = 12;
  ctx.expected_y = 43;
  int rc1 = llb_ee_d2_exec_dl(&d2, "native_kernel_so", baseline_kernel_fn, post_check_exact, &ctx);
  CHECK(rc1 == 0, "s5 call1 returns baseline rc 0");
  CHECK(ctx.output_y == 43, "s5 call1 output equals exact baseline result after replay");
  CHECK(d2.active_is_candidate == 0, "s5 active_is_candidate flipped to 0");
  CHECK(d2.rollback_count == 1u, "s5 rollback_count == 1");
  CHECK(d2.last_status == EE_D2_ERR_ROLLED_BACK, "s5 last_status == EE_D2_ERR_ROLLED_BACK");
  CHECK(d2.candidate_calls == 1u && ctx.cand_symbol_calls == 1u, "s5 candidate ran exactly once");
  CHECK(d2.baseline_calls == 1u && ctx.base_symbol_calls == 1u, "s5 baseline replayed once");

  /* Calls 2 & 3: must stay strictly on baseline (never touch candidate again!) */
  for (int i = 0; i < 2; i++) {
    ctx.input_x = 100 + i;
    ctx.expected_y = ctx.input_x * 3 + 7;
    ctx.output_y = 0;
    int rcn = llb_ee_d2_exec_dl(&d2, "native_kernel_so", baseline_kernel_fn, post_check_exact, &ctx);
    CHECK(rcn == 0 && ctx.output_y == ctx.expected_y, "s5 subsequent call stays on baseline");
  }
  CHECK(d2.rollback_count == 1u, "s5 rollback_count stays 1");
  CHECK(d2.candidate_calls == 1u && ctx.cand_symbol_calls == 1u, "s5 candidate never called again");
  CHECK(d2.baseline_calls == 3u && ctx.base_symbol_calls == 3u, "s5 baseline_calls == 3");

  /* Verify overlay & SPV resolution also report 0 after rollback */
  char pbuf[256];
  CHECK(llb_ee_d2_resolve_overlay(&d2, "native_kernel_so", pbuf, sizeof pbuf) == 0,
        "s5 resolve_overlay disabled after rollback");

  llb_ee_d2_destroy(&d2);
  printf("[PASS] Scenario 5: Post-validation forced-failure rollback (rollback=1, replay=baseline, sticky)\n");
}

/* Scenario 6: Verified Vulkan SPIR-V override (magic 0x07230203 + SHA-256 + corrupt magic + unaligned) */
static void test_scenario_6_vulkan_spv(const char* root) {
  char bdir[512], adir[512], ok_spv[512], bad_magic_spv[512], unaligned_spv[512], man_path[512];
  path_join(bdir, sizeof bdir, root, "s6_spv");
  path_join(adir, sizeof adir, bdir, "artifacts");
  path_join(ok_spv, sizeof ok_spv, adir, "qwen4_ok.spv");
  path_join(bad_magic_spv, sizeof bad_magic_spv, adir, "bad_magic.spv");
  path_join(unaligned_spv, sizeof unaligned_spv, adir, "unaligned.spv");
  path_join(man_path, sizeof man_path, bdir, "dispatch_table_v2.json");
  CHECK(ensure_dir(bdir) == 0 && ensure_dir(adir) == 0, "s6 mkdir");

  const uint32_t valid_words[8] = {
    0x07230203u, 0x00010600u, 0x00000000u, 0x00000010u,
    0x00000000u, 0x00020011u, 0x00000001u, 0x00000000u
  };
  const uint32_t corrupt_words[8] = {
    0xdeadbeefu, 0x00010600u, 0x00000000u, 0x00000010u,
    0x00000000u, 0x00020011u, 0x00000001u, 0x00000000u
  };
  uint8_t unaligned_bytes[21];
  memcpy(unaligned_bytes, valid_words, 20u);
  unaligned_bytes[20] = 0x42u;

  CHECK(write_bytes(ok_spv, valid_words, sizeof valid_words) == 0, "s6 write ok_spv");
  CHECK(write_bytes(bad_magic_spv, corrupt_words, sizeof corrupt_words) == 0, "s6 write bad_magic_spv");
  CHECK(write_bytes(unaligned_spv, unaligned_bytes, sizeof unaligned_bytes) == 0, "s6 write unaligned_spv");

  char sha_ok[65], sha_bad[65], sha_un[65];
  CHECK(hash_file_hex(ok_spv, sha_ok, NULL) == EE_D2_OK, "s6 hash ok");
  CHECK(hash_file_hex(bad_magic_spv, sha_bad, NULL) == EE_D2_OK, "s6 hash bad");
  CHECK(hash_file_hex(unaligned_spv, sha_un, NULL) == EE_D2_OK, "s6 hash unaligned");

  char json[4096];
  snprintf(json, sizeof json,
    "{\n"
    "  \"schema_version\": \"ee.dispatch_table.v2\",\n"
    "  \"lean_proof_hash\": \"%s\",\n"
    "  \"decision_receipt_sha256\": \"%s\",\n"
    "  \"evidence_verdict\": \"pass\",\n"
    "  \"gate_selected\": \"candidate\",\n"
    "  \"entries\": [\n"
    "    {\"slot_key\":\"qwen4_vulkan_spv\",\"backend\":\"vulkan\",\"artifact_relpath\":\"artifacts/qwen4_ok.spv\",\"sha256\":\"%s\",\"entry_point\":\"main\"},\n"
    "    {\"slot_key\":\"gemma4_vulkan_spv:flash_decode\",\"backend\":\"vulkan\",\"artifact_relpath\":\"artifacts/qwen4_ok.spv\",\"sha256\":\"%s\",\"entry_point\":\"main\"},\n"
    "    {\"slot_key\":\"qwen4_vulkan_spv:bad_magic\",\"backend\":\"vulkan\",\"artifact_relpath\":\"artifacts/bad_magic.spv\",\"sha256\":\"%s\",\"entry_point\":\"main\"},\n"
    "    {\"slot_key\":\"qwen4_vulkan_spv:unaligned\",\"backend\":\"vulkan\",\"artifact_relpath\":\"artifacts/unaligned.spv\",\"sha256\":\"%s\",\"entry_point\":\"main\"}\n"
    "  ]\n"
    "}\n",
    PROOF_HASH_OK, DECISION_HASH_OK, sha_ok, sha_ok, sha_bad, sha_un);
  CHECK(write_bytes(man_path, json, strlen(json)) == 0, "s6 write manifest");

  LlbEeDispatchV2 d2;
  CHECK(llb_ee_d2_load(&d2, man_path) == EE_D2_OK, "s6 load manifest");

  uint32_t* words = NULL;
  size_t nwords = 0u;
  CHECK(llb_ee_d2_load_spv(&d2, "qwen4_vulkan_spv", &words, &nwords) == 1, "s6 valid spv loads");
  CHECK(words != NULL && nwords == 8u && words[0] == 0x07230203u && words[1] == 0x00010600u,
        "s6 valid spv header & word count");
  const char* ep = llb_ee_d2_slot_entry_point(&d2, "qwen4_vulkan_spv");
  CHECK(ep != NULL && strcmp(ep, "main") == 0, "s6 entry_point main");
  free(words);

  words = NULL; nwords = 0u;
  CHECK(llb_ee_d2_load_spv(&d2, "gemma4_vulkan_spv:flash_decode", &words, &nwords) == 1,
        "s6 per-pipeline gemma4 spv loads");
  free(words);

  words = NULL; nwords = 0u;
  CHECK(llb_ee_d2_load_spv(&d2, "qwen4_vulkan_spv:bad_magic", &words, &nwords) == 0,
        "s6 corrupt magic rejected");
  CHECK(words == NULL && nwords == 0u, "s6 corrupt magic clears outputs");
  free(words);

  words = NULL; nwords = 0u;
  CHECK(llb_ee_d2_load_spv(&d2, "qwen4_vulkan_spv:unaligned", &words, &nwords) == 0,
        "s6 unaligned spv rejected");
  CHECK(words == NULL && nwords == 0u, "s6 unaligned clears outputs");
  free(words);

  /* Post-load 1-bit tamper of valid SPV -> rejected at load_spv */
  CHECK(flip_one_bit_in_file(ok_spv, 16u) == 0, "s6 tamper ok_spv");
  words = NULL; nwords = 0u;
  CHECK(llb_ee_d2_load_spv(&d2, "qwen4_vulkan_spv", &words, &nwords) == 0,
        "s6 post-load tampered spv rejected");
  CHECK(words == NULL && nwords == 0u, "s6 tampered spv clears outputs");
  free(words);

  llb_ee_d2_destroy(&d2);
  printf("[PASS] Scenario 6: Vulkan SPIR-V override (magic 0x07230203 + SHA-256 + corrupt/unaligned/tamper reject)\n");
}

/* Scenario 7: CUDA LLB_Q4_CUH_PATH / LLB_G4_CUH_PATH verified overlay resolution + env precedence */
static void test_scenario_7_cuda_overlays(const char* root) {
  char bdir[512], adir[512], q4_cuh[512], g4_cuh[512], man_path[512];
  path_join(bdir, sizeof bdir, root, "s7_cuda");
  path_join(adir, sizeof adir, bdir, "artifacts");
  path_join(q4_cuh, sizeof q4_cuh, adir, "qwen4_overlay.cuh");
  path_join(g4_cuh, sizeof g4_cuh, adir, "gemma4_overlay.cuh");
  path_join(man_path, sizeof man_path, bdir, "dispatch_table_v2.json");
  CHECK(ensure_dir(bdir) == 0 && ensure_dir(adir) == 0, "s7 mkdir");

  const char* q4_src = "// verified qwen4 overlay\nextern \"C\" __global__ void ee_q4_noop() {}\n";
  const char* g4_src = "// verified gemma4 overlay\nextern \"C\" __global__ void ee_g4_noop() {}\n";
  CHECK(write_bytes(q4_cuh, q4_src, strlen(q4_src)) == 0, "s7 write q4 cuh");
  CHECK(write_bytes(g4_cuh, g4_src, strlen(g4_src)) == 0, "s7 write g4 cuh");

  char sha_q4[65], sha_g4[65];
  CHECK(hash_file_hex(q4_cuh, sha_q4, NULL) == EE_D2_OK, "s7 hash q4");
  CHECK(hash_file_hex(g4_cuh, sha_g4, NULL) == EE_D2_OK, "s7 hash g4");

  char json[4096];
  snprintf(json, sizeof json,
    "{\n"
    "  \"schema_version\": \"ee.dispatch_table.v2\",\n"
    "  \"lean_proof_hash\": \"%s\",\n"
    "  \"decision_receipt_sha256\": \"%s\",\n"
    "  \"evidence_verdict\": \"pass\",\n"
    "  \"gate_selected\": \"candidate\",\n"
    "  \"entries\": [\n"
    "    {\"slot_key\":\"qwen4_cuda_overlay\",\"backend\":\"cuda\",\"artifact_relpath\":\"artifacts/qwen4_overlay.cuh\",\"sha256\":\"%s\",\"entry_point\":\"\"},\n"
    "    {\"slot_key\":\"gemma4_cuda_overlay\",\"backend\":\"cuda\",\"artifact_relpath\":\"artifacts/gemma4_overlay.cuh\",\"sha256\":\"%s\",\"entry_point\":\"\"}\n"
    "  ]\n"
    "}\n",
    PROOF_HASH_OK, DECISION_HASH_OK, sha_q4, sha_g4);
  CHECK(write_bytes(man_path, json, strlen(json)) == 0, "s7 write manifest");

  /* Load directly via LLB_EE_DISPATCH_TABLE env var (manifest_path == NULL) */
  CHECK(setenv(LLB_EE_D2_ENV_VAR, man_path, 1) == 0, "s7 setenv LLB_EE_DISPATCH_TABLE");
  unsetenv("LLB_Q4_CUH_PATH");
  unsetenv("LLB_G4_CUH_PATH");

  LlbEeDispatchV2 d2;
  CHECK(llb_ee_d2_load(&d2, NULL) == EE_D2_OK, "s7 load via env var");

  char resolved_q4[LLB_EE_D2_MAX_PATH], resolved_g4[LLB_EE_D2_MAX_PATH];
  CHECK(llb_ee_d2_resolve_overlay(&d2, "qwen4_cuda_overlay", resolved_q4, sizeof resolved_q4) == 1,
        "s7 resolve qwen4_cuda_overlay");
  CHECK(llb_ee_d2_resolve_overlay(&d2, "gemma4_cuda_overlay", resolved_g4, sizeof resolved_g4) == 1,
        "s7 resolve gemma4_cuda_overlay");
  CHECK(strstr(resolved_q4, "qwen4_overlay.cuh") != NULL, "s7 qwen4 path matches");
  CHECK(strstr(resolved_g4, "gemma4_overlay.cuh") != NULL, "s7 gemma4 path matches");
  CHECK(llb_ee_d2_resolve_overlay(&d2, "nonexistent_slot", resolved_q4, sizeof resolved_q4) == 0,
        "s7 missing slot returns 0");

  /* Precedence check mirroring host/llb_qwen4.h & host/llb_gemma4.h */
  CHECK(setenv("LLB_Q4_CUH_PATH", "/explicit/user/override.cuh", 1) == 0, "s7 set explicit Q4 env");
  const char* chosen = getenv("LLB_Q4_CUH_PATH");
  char ee_buf[LLB_EE_D2_MAX_PATH];
  if (!chosen || !*chosen) {
    if (llb_ee_d2_resolve_overlay(&d2, "qwen4_cuda_overlay", ee_buf, sizeof ee_buf)) chosen = ee_buf;
  }
  CHECK(chosen != NULL && strcmp(chosen, "/explicit/user/override.cuh") == 0,
        "s7 explicit LLB_Q4_CUH_PATH takes precedence");
  unsetenv("LLB_Q4_CUH_PATH");

  /* Post-load 1-bit tamper of qwen4_overlay.cuh -> resolve_overlay rejects and returns 0 */
  CHECK(flip_one_bit_in_file(q4_cuh, 4u) == 0, "s7 tamper q4 cuh");
  CHECK(llb_ee_d2_resolve_overlay(&d2, "qwen4_cuda_overlay", resolved_q4, sizeof resolved_q4) == 0,
        "s7 tampered q4 cuh rejected at resolve time");

  unsetenv(LLB_EE_D2_ENV_VAR);
  llb_ee_d2_destroy(&d2);
  printf("[PASS] Scenario 7: CUDA Q4/G4 overlay resolution, env var load, precedence & tamper guard\n");
}

/* Scenario 8: Apple Metal `.metallib` loader (valid 16B/64B, truncated 15B, bad-magic, 1-bit tamper) */
static void test_scenario_8_metallib(const char* root) {
  char bdir[512], adir[512], man_path[512];
  char ok16_p[512], ok64_p[512], trunc_p[512], bad1_p[512], bad2_p[512];
  path_join(bdir, sizeof bdir, root, "s8_metallib");
  path_join(adir, sizeof adir, bdir, "artifacts");
  path_join(ok16_p,  sizeof ok16_p,  adir, "valid_16b.metallib");
  path_join(ok64_p,  sizeof ok64_p,  adir, "valid_64b.metallib");
  path_join(trunc_p, sizeof trunc_p, adir, "trunc_15b.metallib");
  path_join(bad1_p,  sizeof bad1_p,  adir, "bad_magic_mtlx.metallib");
  path_join(bad2_p,  sizeof bad2_p,  adir, "bad_magic_nul.metallib");
  path_join(man_path, sizeof man_path, bdir, "dispatch_table_v2.json");
  CHECK(ensure_dir(bdir) == 0 && ensure_dir(adir) == 0, "s8 mkdir");

  uint8_t ok16[16];
  memset(ok16, 0xA5, sizeof ok16);
  ok16[0] = 'M'; ok16[1] = 'T'; ok16[2] = 'L'; ok16[3] = 'B';

  uint8_t ok64[64];
  for (size_t i = 0; i < sizeof ok64; i++) ok64[i] = (uint8_t)(0x10u + i);
  ok64[0] = 'M'; ok64[1] = 'T'; ok64[2] = 'L'; ok64[3] = 'B';
  ok64[4] = 0x03u; ok64[5] = 0x00u; /* version header bytes */

  uint8_t trunc15[15];
  memcpy(trunc15, ok16, sizeof trunc15);

  uint8_t bad_mtlx[32];
  memcpy(bad_mtlx, ok64, sizeof bad_mtlx);
  bad_mtlx[3] = 'X';

  uint8_t bad_nul[32];
  memcpy(bad_nul, ok64, sizeof bad_nul);
  bad_nul[0] = 0x00u;

  CHECK(write_bytes(ok16_p,  ok16,     sizeof ok16)     == 0, "s8 write ok16");
  CHECK(write_bytes(ok64_p,  ok64,     sizeof ok64)     == 0, "s8 write ok64");
  CHECK(write_bytes(trunc_p, trunc15,  sizeof trunc15)  == 0, "s8 write trunc15");
  CHECK(write_bytes(bad1_p,  bad_mtlx, sizeof bad_mtlx) == 0, "s8 write bad_mtlx");
  CHECK(write_bytes(bad2_p,  bad_nul,  sizeof bad_nul)  == 0, "s8 write bad_nul");

  char sha16[65], sha64[65], sha_tr[65], sha_b1[65], sha_b2[65];
  CHECK(hash_file_hex(ok16_p,  sha16,  NULL) == EE_D2_OK, "s8 hash ok16");
  CHECK(hash_file_hex(ok64_p,  sha64,  NULL) == EE_D2_OK, "s8 hash ok64");
  CHECK(hash_file_hex(trunc_p, sha_tr, NULL) == EE_D2_OK, "s8 hash trunc");
  CHECK(hash_file_hex(bad1_p,  sha_b1, NULL) == EE_D2_OK, "s8 hash bad1");
  CHECK(hash_file_hex(bad2_p,  sha_b2, NULL) == EE_D2_OK, "s8 hash bad2");

  char json[4096];
  snprintf(json, sizeof json,
    "{\n"
    "  \"schema_version\": \"ee.dispatch_table.v2\",\n"
    "  \"lean_proof_hash\": \"%s\",\n"
    "  \"decision_receipt_sha256\": \"%s\",\n"
    "  \"evidence_verdict\": \"pass\",\n"
    "  \"gate_selected\": \"candidate\",\n"
    "  \"entries\": [\n"
    "    {\"slot_key\":\"ec_metallib_16b\",\"backend\":\"metal\",\"artifact_relpath\":\"artifacts/valid_16b.metallib\",\"sha256\":\"%s\",\"size_bytes\":16,\"entry_point\":\"ec_gemm_f16\"},\n"
    "    {\"slot_key\":\"ec_metallib_64b\",\"backend\":\"metal\",\"artifact_relpath\":\"artifacts/valid_64b.metallib\",\"sha256\":\"%s\",\"size_bytes\":64,\"entry_point\":\"ec_fa2_bf16\"},\n"
    "    {\"slot_key\":\"ec_metallib_trunc\",\"backend\":\"metal\",\"artifact_relpath\":\"artifacts/trunc_15b.metallib\",\"sha256\":\"%s\",\"size_bytes\":15,\"entry_point\":\"k\"},\n"
    "    {\"slot_key\":\"ec_metallib_bad1\",\"backend\":\"metal\",\"artifact_relpath\":\"artifacts/bad_magic_mtlx.metallib\",\"sha256\":\"%s\",\"size_bytes\":32,\"entry_point\":\"k\"},\n"
    "    {\"slot_key\":\"ec_metallib_bad2\",\"backend\":\"metal\",\"artifact_relpath\":\"artifacts/bad_magic_nul.metallib\",\"sha256\":\"%s\",\"size_bytes\":32,\"entry_point\":\"k\"}\n"
    "  ]\n"
    "}\n",
    PROOF_HASH_OK, DECISION_HASH_OK, sha16, sha64, sha_tr, sha_b1, sha_b2);
  CHECK(write_bytes(man_path, json, strlen(json)) == 0, "s8 write manifest");

  LlbEeDispatchV2 d2;
  CHECK(llb_ee_d2_load(&d2, man_path) == EE_D2_OK, "s8 load manifest");

  uint8_t* buf = NULL;
  size_t sz = 999u;
  CHECK(llb_ee_d2_load_metallib(&d2, "ec_metallib_16b", &buf, &sz) == 1, "s8 valid 16B metallib loads");
  CHECK(buf != NULL && sz == 16u && memcmp(buf, ok16, 16u) == 0, "s8 valid 16B payload exact");
  const char* ep16 = llb_ee_d2_slot_entry_point(&d2, "ec_metallib_16b");
  CHECK(ep16 != NULL && strcmp(ep16, "ec_gemm_f16") == 0, "s8 entry_point exact");
  free(buf);

  buf = NULL; sz = 0u;
  CHECK(llb_ee_d2_load_metallib(&d2, "ec_metallib_64b", &buf, &sz) == 1, "s8 valid 64B metallib loads");
  CHECK(buf != NULL && sz == 64u && memcmp(buf, ok64, 64u) == 0, "s8 valid 64B payload exact");
  free(buf);

  buf = (uint8_t*)(uintptr_t)0x1; sz = 77u;
  CHECK(llb_ee_d2_load_metallib(&d2, "ec_metallib_trunc", &buf, &sz) == 0, "s8 15B truncated rejected");
  CHECK(buf == NULL && sz == 0u, "s8 truncated clears outputs");
  free(buf);

  buf = (uint8_t*)(uintptr_t)0x1; sz = 77u;
  CHECK(llb_ee_d2_load_metallib(&d2, "ec_metallib_bad1", &buf, &sz) == 0, "s8 bad magic MTLX rejected");
  CHECK(buf == NULL && sz == 0u, "s8 bad magic MTLX clears outputs");
  free(buf);

  buf = (uint8_t*)(uintptr_t)0x1; sz = 77u;
  CHECK(llb_ee_d2_load_metallib(&d2, "ec_metallib_bad2", &buf, &sz) == 0, "s8 bad magic NUL rejected");
  CHECK(buf == NULL && sz == 0u, "s8 bad magic NUL clears outputs");
  free(buf);

  buf = (uint8_t*)(uintptr_t)0x1; sz = 77u;
  CHECK(llb_ee_d2_load_metallib(&d2, "ec_metallib_missing", &buf, &sz) == 0, "s8 missing slot rejected");
  CHECK(buf == NULL && sz == 0u, "s8 missing slot clears outputs");
  free(buf);
  CHECK(llb_ee_d2_load_metallib(NULL, "ec_metallib_64b", &buf, &sz) == 0, "s8 NULL d2 rejected");
  free(buf);
  CHECK(llb_ee_d2_load_metallib(&d2, NULL, &buf, &sz) == 0, "s8 NULL slot rejected");
  free(buf);

  /* Post-load 1-bit tamper (zero-TOCTOU verification) */
  CHECK(flip_one_bit_in_file(ok64_p, 31u) == 0, "s8 flip 1 bit in ok64");
  buf = (uint8_t*)(uintptr_t)0x1; sz = 77u;
  CHECK(llb_ee_d2_load_metallib(&d2, "ec_metallib_64b", &buf, &sz) == 0, "s8 post-load 1-bit tamper rejected");
  CHECK(buf == NULL && sz == 0u, "s8 post-load tamper clears outputs");
  free(buf);
  llb_ee_d2_destroy(&d2);

  /* Pre-load 1-bit tamper fails closed at manifest load */
  LlbEeDispatchV2 d_tamper;
  CHECK(llb_ee_d2_load(&d_tamper, man_path) == EE_D2_ERR_HASH_MISMATCH, "s8 pre-load 1-bit tamper rejected");
  CHECK(d_tamper.active_is_candidate == 0, "s8 pre-load tamper inactive");
  CHECK(llb_ee_d2_load_metallib(&d_tamper, "ec_metallib_16b", &buf, &sz) == 0, "s8 inactive table rejects load_metallib");
  free(buf);
  llb_ee_d2_destroy(&d_tamper);

  printf("[PASS] Scenario 8: Metal .metallib loader (valid 16B/64B, truncated, bad-magic, 1-bit tamper)\n");
}

static void make_elf_hdr(uint8_t* dst, size_t len, uint8_t ei_class, uint8_t ei_data, uint16_t e_machine) {
  memset(dst, 0, len);
  if (len >= 4u) { dst[0] = 0x7fu; dst[1] = 'E'; dst[2] = 'L'; dst[3] = 'F'; }
  if (len >= 5u) dst[4] = ei_class;
  if (len >= 6u) dst[5] = ei_data;
  if (len >= 7u) dst[6] = 1u; /* EV_CURRENT */
  if (len >= 18u) { dst[16] = 3u; dst[17] = 0u; } /* ET_DYN */
  if (len >= 20u) {
    dst[18] = (uint8_t)(e_machine & 0xffu);
    dst[19] = (uint8_t)((e_machine >> 8) & 0xffu);
  }
  for (size_t i = 64u; i < len; i++) dst[i] = (uint8_t)((i * 17u) ^ 0x5au);
}

/* Scenario 9: AMD HIP `.hsaco` ELF64 AMDGPU loader (valid/wrong-machine/32-bit/BE/bad-magic/truncated/1-bit-tamper) */
static void test_scenario_9_hsaco(const char* root) {
  char bdir[512], adir[512], man_path[512];
  char ok64_p[512], ok128_p[512], x86_p[512], cuda_p[512], elf32_p[512], be_p[512], magic_p[512], trunc_p[512];
  path_join(bdir, sizeof bdir, root, "s9_hsaco");
  path_join(adir, sizeof adir, bdir, "artifacts");
  path_join(ok64_p,  sizeof ok64_p,  adir, "valid_64b.hsaco");
  path_join(ok128_p, sizeof ok128_p, adir, "valid_128b.hsaco");
  path_join(x86_p,   sizeof x86_p,   adir, "wrong_x86.hsaco");
  path_join(cuda_p,  sizeof cuda_p,  adir, "wrong_cuda.hsaco");
  path_join(elf32_p, sizeof elf32_p, adir, "elf32.hsaco");
  path_join(be_p,    sizeof be_p,    adir, "big_endian.hsaco");
  path_join(magic_p, sizeof magic_p, adir, "bad_magic.hsaco");
  path_join(trunc_p, sizeof trunc_p, adir, "trunc_63b.hsaco");
  path_join(man_path, sizeof man_path, bdir, "dispatch_table_v2.json");
  CHECK(ensure_dir(bdir) == 0 && ensure_dir(adir) == 0, "s9 mkdir");

  uint8_t ok64[64], ok128[128], x86[64], cuda_m[64], elf32[64], be[64], bad_mag[64], trunc63[63];
  make_elf_hdr(ok64,    sizeof ok64,    2u, 1u, 224u); /* ELF64 LE EM_AMDGPU */
  make_elf_hdr(ok128,   sizeof ok128,   2u, 1u, 224u); /* ELF64 LE EM_AMDGPU + payload */
  make_elf_hdr(x86,     sizeof x86,     2u, 1u, 62u);  /* EM_X86_64 */
  make_elf_hdr(cuda_m,  sizeof cuda_m,  2u, 1u, 190u); /* EM_CUDA */
  make_elf_hdr(elf32,   sizeof elf32,   1u, 1u, 224u); /* ELFCLASS32 */
  make_elf_hdr(be,      sizeof be,      2u, 2u, 224u); /* ELFDATA2MSB */
  make_elf_hdr(bad_mag, sizeof bad_mag, 2u, 1u, 224u);
  bad_mag[0] = 0x7eu;
  make_elf_hdr(trunc63, sizeof trunc63, 2u, 1u, 224u);

  CHECK(write_bytes(ok64_p,  ok64,    sizeof ok64)    == 0, "s9 write ok64");
  CHECK(write_bytes(ok128_p, ok128,   sizeof ok128)   == 0, "s9 write ok128");
  CHECK(write_bytes(x86_p,   x86,     sizeof x86)     == 0, "s9 write x86");
  CHECK(write_bytes(cuda_p,  cuda_m,  sizeof cuda_m)  == 0, "s9 write cuda");
  CHECK(write_bytes(elf32_p, elf32,   sizeof elf32)   == 0, "s9 write elf32");
  CHECK(write_bytes(be_p,    be,      sizeof be)      == 0, "s9 write be");
  CHECK(write_bytes(magic_p, bad_mag, sizeof bad_mag) == 0, "s9 write bad_mag");
  CHECK(write_bytes(trunc_p, trunc63, sizeof trunc63) == 0, "s9 write trunc63");

  char s_ok64[65], s_ok128[65], s_x86[65], s_cuda[65], s_32[65], s_be[65], s_mag[65], s_tr[65];
  CHECK(hash_file_hex(ok64_p,  s_ok64,  NULL) == EE_D2_OK, "s9 hash ok64");
  CHECK(hash_file_hex(ok128_p, s_ok128, NULL) == EE_D2_OK, "s9 hash ok128");
  CHECK(hash_file_hex(x86_p,   s_x86,   NULL) == EE_D2_OK, "s9 hash x86");
  CHECK(hash_file_hex(cuda_p,  s_cuda,  NULL) == EE_D2_OK, "s9 hash cuda");
  CHECK(hash_file_hex(elf32_p, s_32,    NULL) == EE_D2_OK, "s9 hash elf32");
  CHECK(hash_file_hex(be_p,    s_be,    NULL) == EE_D2_OK, "s9 hash be");
  CHECK(hash_file_hex(magic_p, s_mag,   NULL) == EE_D2_OK, "s9 hash magic");
  CHECK(hash_file_hex(trunc_p, s_tr,    NULL) == EE_D2_OK, "s9 hash trunc");

  char json[6144];
  snprintf(json, sizeof json,
    "{\n"
    "  \"schema_version\": \"ee.dispatch_table.v2\",\n"
    "  \"lean_proof_hash\": \"%s\",\n"
    "  \"decision_receipt_sha256\": \"%s\",\n"
    "  \"evidence_verdict\": \"pass\",\n"
    "  \"gate_selected\": \"candidate\",\n"
    "  \"entries\": [\n"
    "    {\"slot_key\":\"hip_ok64\",\"backend\":\"hip\",\"artifact_relpath\":\"artifacts/valid_64b.hsaco\",\"sha256\":\"%s\",\"size_bytes\":64,\"entry_point\":\"ec_hip_vel_blend_f32\"},\n"
    "    {\"slot_key\":\"hip_ok128\",\"backend\":\"hip\",\"artifact_relpath\":\"artifacts/valid_128b.hsaco\",\"sha256\":\"%s\",\"size_bytes\":128,\"entry_point\":\"ec_hip_gemm_bf16\"},\n"
    "    {\"slot_key\":\"hip_x86\",\"backend\":\"hip\",\"artifact_relpath\":\"artifacts/wrong_x86.hsaco\",\"sha256\":\"%s\",\"size_bytes\":64,\"entry_point\":\"k\"},\n"
    "    {\"slot_key\":\"hip_cuda\",\"backend\":\"hip\",\"artifact_relpath\":\"artifacts/wrong_cuda.hsaco\",\"sha256\":\"%s\",\"size_bytes\":64,\"entry_point\":\"k\"},\n"
    "    {\"slot_key\":\"hip_elf32\",\"backend\":\"hip\",\"artifact_relpath\":\"artifacts/elf32.hsaco\",\"sha256\":\"%s\",\"size_bytes\":64,\"entry_point\":\"k\"},\n"
    "    {\"slot_key\":\"hip_be\",\"backend\":\"hip\",\"artifact_relpath\":\"artifacts/big_endian.hsaco\",\"sha256\":\"%s\",\"size_bytes\":64,\"entry_point\":\"k\"},\n"
    "    {\"slot_key\":\"hip_magic\",\"backend\":\"hip\",\"artifact_relpath\":\"artifacts/bad_magic.hsaco\",\"sha256\":\"%s\",\"size_bytes\":64,\"entry_point\":\"k\"},\n"
    "    {\"slot_key\":\"hip_trunc\",\"backend\":\"hip\",\"artifact_relpath\":\"artifacts/trunc_63b.hsaco\",\"sha256\":\"%s\",\"size_bytes\":63,\"entry_point\":\"k\"}\n"
    "  ]\n"
    "}\n",
    PROOF_HASH_OK, DECISION_HASH_OK,
    s_ok64, s_ok128, s_x86, s_cuda, s_32, s_be, s_mag, s_tr);
  CHECK(write_bytes(man_path, json, strlen(json)) == 0, "s9 write manifest");

  LlbEeDispatchV2 d2;
  CHECK(llb_ee_d2_load(&d2, man_path) == EE_D2_OK, "s9 load manifest");

  uint8_t* buf = NULL;
  size_t sz = 0u;
  CHECK(llb_ee_d2_load_hsaco(&d2, "hip_ok64", &buf, &sz) == 1, "s9 valid 64B ELF64 AMDGPU loads");
  CHECK(buf != NULL && sz == 64u && memcmp(buf, ok64, 64u) == 0, "s9 64B payload exact");
  const char* ep = llb_ee_d2_slot_entry_point(&d2, "hip_ok64");
  CHECK(ep != NULL && strcmp(ep, "ec_hip_vel_blend_f32") == 0, "s9 entry_point exact");
  free(buf);

  buf = NULL; sz = 0u;
  CHECK(llb_ee_d2_load_hsaco(&d2, "hip_ok128", &buf, &sz) == 1, "s9 valid 128B ELF64 AMDGPU loads");
  CHECK(buf != NULL && sz == 128u && memcmp(buf, ok128, 128u) == 0, "s9 128B payload exact");
  free(buf);

  const char* bad_slots[] = { "hip_x86", "hip_cuda", "hip_elf32", "hip_be", "hip_magic", "hip_trunc", "hip_missing" };
  for (size_t i = 0; i < sizeof(bad_slots) / sizeof(bad_slots[0]); i++) {
    buf = (uint8_t*)(uintptr_t)0x1;
    sz = 88u;
    CHECK(llb_ee_d2_load_hsaco(&d2, bad_slots[i], &buf, &sz) == 0, bad_slots[i]);
    CHECK(buf == NULL && sz == 0u, bad_slots[i]);
    free(buf);
  }
  CHECK(llb_ee_d2_load_hsaco(NULL, "hip_ok64", &buf, &sz) == 0, "s9 NULL d2 rejected");
  free(buf);
  CHECK(llb_ee_d2_load_hsaco(&d2, NULL, &buf, &sz) == 0, "s9 NULL slot rejected");
  free(buf);

  /* Post-load 1-bit tamper in payload byte -> rejected */
  CHECK(flip_one_bit_in_file(ok128_p, 100u) == 0, "s9 flip 1 bit in ok128");
  buf = (uint8_t*)(uintptr_t)0x1; sz = 88u;
  CHECK(llb_ee_d2_load_hsaco(&d2, "hip_ok128", &buf, &sz) == 0, "s9 post-load 1-bit tamper rejected");
  CHECK(buf == NULL && sz == 0u, "s9 post-load tamper clears outputs");
  free(buf);
  llb_ee_d2_destroy(&d2);

  /* Pre-load 1-bit tamper -> manifest rejected */
  LlbEeDispatchV2 d_tamper;
  CHECK(llb_ee_d2_load(&d_tamper, man_path) == EE_D2_ERR_HASH_MISMATCH, "s9 pre-load 1-bit tamper rejected");
  CHECK(llb_ee_d2_load_hsaco(&d_tamper, "hip_ok64", &buf, &sz) == 0, "s9 inactive table rejects load_hsaco");
  free(buf);
  llb_ee_d2_destroy(&d_tamper);

  printf("[PASS] Scenario 9: HIP .hsaco ELF64 loader (EM_AMDGPU=224, wrong-machine/32-bit/BE/bad-magic/trunc/tamper)\n");
}

/* Scenario 10: WebGPU `.wgsl` UTF-8 loader (valid multi-byte UTF-8, NUL, empty, overlong, surrogates, >U+10FFFF, truncated, 1-bit tamper) */
static void test_scenario_10_wgsl(const char* root) {
  char bdir[512], adir[512], man_path[512];
  char ok_p[512], nul_p[512], empty_p[512], ov2_p[512], ov3_p[512], ov4_p[512];
  char sur_lo_p[512], sur_hi_p[512], hi_cp_p[512], tr_mb_p[512];
  path_join(bdir,     sizeof bdir,     root, "s10_wgsl");
  path_join(adir,     sizeof adir,     bdir, "artifacts");
  path_join(ok_p,     sizeof ok_p,     adir, "valid_utf8.wgsl");
  path_join(nul_p,    sizeof nul_p,    adir, "nul_byte.wgsl");
  path_join(empty_p,  sizeof empty_p,  adir, "empty.wgsl");
  path_join(ov2_p,    sizeof ov2_p,    adir, "overlong_2b.wgsl");
  path_join(ov3_p,    sizeof ov3_p,    adir, "overlong_3b.wgsl");
  path_join(ov4_p,    sizeof ov4_p,    adir, "overlong_4b.wgsl");
  path_join(sur_lo_p, sizeof sur_lo_p, adir, "surrogate_d800.wgsl");
  path_join(sur_hi_p, sizeof sur_hi_p, adir, "surrogate_dfff.wgsl");
  path_join(hi_cp_p,  sizeof hi_cp_p,  adir, "gt_10ffff.wgsl");
  path_join(tr_mb_p,  sizeof tr_mb_p,  adir, "trunc_mb.wgsl");
  path_join(man_path, sizeof man_path, bdir, "dispatch_table_v2.json");
  CHECK(ensure_dir(bdir) == 0 && ensure_dir(adir) == 0, "s10 mkdir");

  /* Covers 1B ASCII, 2B U+03B1 (CE B1), 3B U+20AC (E2 82 AC), 4B U+1F680 (F0 9F 9A 80) */
  static const uint8_t valid_wgsl[] =
    "// \xCE\xB1 \xE2\x82\xAC \xF0\x9F\x9A\x80\n"
    "@compute @workgroup_size(64) fn main() {}\n";
  const size_t valid_len = sizeof(valid_wgsl) - 1u;

  static const uint8_t nul_wgsl[]    = { '@','c','o','m','p','u','t','e', 0x00u, 'f','n','\n' };
  static const uint8_t ov2_wgsl[]    = { '/','/',' ', 0xC0u, 0xAFu, '\n' };             /* overlong '/' */
  static const uint8_t ov3_wgsl[]    = { '/','/',' ', 0xE0u, 0x80u, 0xAFu, '\n' };      /* overlong 3B */
  static const uint8_t ov4_wgsl[]    = { '/','/',' ', 0xF0u, 0x80u, 0x80u, 0xAFu, '\n' };/* overlong 4B */
  static const uint8_t sur_lo_wgsl[] = { '/','/',' ', 0xEDu, 0xA0u, 0x80u, '\n' };      /* U+D800 */
  static const uint8_t sur_hi_wgsl[] = { '/','/',' ', 0xEDu, 0xBFu, 0xBFu, '\n' };      /* U+DFFF */
  static const uint8_t hi_cp_wgsl[]  = { '/','/',' ', 0xF4u, 0x90u, 0x80u, 0x80u, '\n' };/* U+110000 */
  static const uint8_t tr_mb_wgsl[]  = { '/','/',' ', 0xE2u, 0x82u };                   /* truncated 3B */

  CHECK(write_bytes(ok_p,     valid_wgsl,  valid_len)          == 0, "s10 write ok");
  CHECK(write_bytes(nul_p,    nul_wgsl,    sizeof nul_wgsl)    == 0, "s10 write nul");
  CHECK(write_bytes(empty_p,  "",          0u)                 == 0, "s10 write empty");
  CHECK(write_bytes(ov2_p,    ov2_wgsl,    sizeof ov2_wgsl)    == 0, "s10 write ov2");
  CHECK(write_bytes(ov3_p,    ov3_wgsl,    sizeof ov3_wgsl)    == 0, "s10 write ov3");
  CHECK(write_bytes(ov4_p,    ov4_wgsl,    sizeof ov4_wgsl)    == 0, "s10 write ov4");
  CHECK(write_bytes(sur_lo_p, sur_lo_wgsl, sizeof sur_lo_wgsl) == 0, "s10 write sur_lo");
  CHECK(write_bytes(sur_hi_p, sur_hi_wgsl, sizeof sur_hi_wgsl) == 0, "s10 write sur_hi");
  CHECK(write_bytes(hi_cp_p,  hi_cp_wgsl,  sizeof hi_cp_wgsl)  == 0, "s10 write hi_cp");
  CHECK(write_bytes(tr_mb_p,  tr_mb_wgsl,  sizeof tr_mb_wgsl)  == 0, "s10 write tr_mb");

  char s_ok[65], s_nul[65], s_emp[65], s_ov2[65], s_ov3[65], s_ov4[65], s_slo[65], s_shi[65], s_hi[65], s_tr[65];
  CHECK(hash_file_hex(ok_p,     s_ok,  NULL) == EE_D2_OK, "s10 hash ok");
  CHECK(hash_file_hex(nul_p,    s_nul, NULL) == EE_D2_OK, "s10 hash nul");
  CHECK(hash_file_hex(empty_p,  s_emp, NULL) == EE_D2_OK, "s10 hash empty");
  CHECK(hash_file_hex(ov2_p,    s_ov2, NULL) == EE_D2_OK, "s10 hash ov2");
  CHECK(hash_file_hex(ov3_p,    s_ov3, NULL) == EE_D2_OK, "s10 hash ov3");
  CHECK(hash_file_hex(ov4_p,    s_ov4, NULL) == EE_D2_OK, "s10 hash ov4");
  CHECK(hash_file_hex(sur_lo_p, s_slo, NULL) == EE_D2_OK, "s10 hash sur_lo");
  CHECK(hash_file_hex(sur_hi_p, s_shi, NULL) == EE_D2_OK, "s10 hash sur_hi");
  CHECK(hash_file_hex(hi_cp_p,  s_hi,  NULL) == EE_D2_OK, "s10 hash hi_cp");
  CHECK(hash_file_hex(tr_mb_p,  s_tr,  NULL) == EE_D2_OK, "s10 hash tr_mb");

  char json[8192];
  snprintf(json, sizeof json,
    "{\n"
    "  \"schema_version\": \"ee.dispatch_table.v2\",\n"
    "  \"lean_proof_hash\": \"%s\",\n"
    "  \"decision_receipt_sha256\": \"%s\",\n"
    "  \"evidence_verdict\": \"pass\",\n"
    "  \"gate_selected\": \"candidate\",\n"
    "  \"entries\": [\n"
    "    {\"slot_key\":\"wgsl_ok\",\"backend\":\"webgpu\",\"artifact_relpath\":\"artifacts/valid_utf8.wgsl\",\"sha256\":\"%s\",\"entry_point\":\"main\"},\n"
    "    {\"slot_key\":\"wgsl_nul\",\"backend\":\"webgpu\",\"artifact_relpath\":\"artifacts/nul_byte.wgsl\",\"sha256\":\"%s\",\"entry_point\":\"main\"},\n"
    "    {\"slot_key\":\"wgsl_empty\",\"backend\":\"webgpu\",\"artifact_relpath\":\"artifacts/empty.wgsl\",\"sha256\":\"%s\",\"entry_point\":\"main\"},\n"
    "    {\"slot_key\":\"wgsl_ov2\",\"backend\":\"webgpu\",\"artifact_relpath\":\"artifacts/overlong_2b.wgsl\",\"sha256\":\"%s\",\"entry_point\":\"main\"},\n"
    "    {\"slot_key\":\"wgsl_ov3\",\"backend\":\"webgpu\",\"artifact_relpath\":\"artifacts/overlong_3b.wgsl\",\"sha256\":\"%s\",\"entry_point\":\"main\"},\n"
    "    {\"slot_key\":\"wgsl_ov4\",\"backend\":\"webgpu\",\"artifact_relpath\":\"artifacts/overlong_4b.wgsl\",\"sha256\":\"%s\",\"entry_point\":\"main\"},\n"
    "    {\"slot_key\":\"wgsl_sur_lo\",\"backend\":\"webgpu\",\"artifact_relpath\":\"artifacts/surrogate_d800.wgsl\",\"sha256\":\"%s\",\"entry_point\":\"main\"},\n"
    "    {\"slot_key\":\"wgsl_sur_hi\",\"backend\":\"webgpu\",\"artifact_relpath\":\"artifacts/surrogate_dfff.wgsl\",\"sha256\":\"%s\",\"entry_point\":\"main\"},\n"
    "    {\"slot_key\":\"wgsl_hi_cp\",\"backend\":\"webgpu\",\"artifact_relpath\":\"artifacts/gt_10ffff.wgsl\",\"sha256\":\"%s\",\"entry_point\":\"main\"},\n"
    "    {\"slot_key\":\"wgsl_trunc\",\"backend\":\"webgpu\",\"artifact_relpath\":\"artifacts/trunc_mb.wgsl\",\"sha256\":\"%s\",\"entry_point\":\"main\"}\n"
    "  ]\n"
    "}\n",
    PROOF_HASH_OK, DECISION_HASH_OK,
    s_ok, s_nul, s_emp, s_ov2, s_ov3, s_ov4, s_slo, s_shi, s_hi, s_tr);
  CHECK(write_bytes(man_path, json, strlen(json)) == 0, "s10 write manifest");

  LlbEeDispatchV2 d2;
  CHECK(llb_ee_d2_load(&d2, man_path) == EE_D2_OK, "s10 load manifest");

  char* src = NULL;
  size_t len = 0u;
  CHECK(llb_ee_d2_load_wgsl(&d2, "wgsl_ok", &src, &len) == 1, "s10 valid UTF-8 WGSL loads");
  CHECK(src != NULL && len == valid_len && src[len] == '\0' && memcmp(src, valid_wgsl, valid_len) == 0,
        "s10 valid WGSL exact bytes + NUL termination");
  const char* ep = llb_ee_d2_slot_entry_point(&d2, "wgsl_ok");
  CHECK(ep != NULL && strcmp(ep, "main") == 0, "s10 entry_point exact");
  free(src);

  const char* bad_slots[] = {
    "wgsl_nul", "wgsl_empty", "wgsl_ov2", "wgsl_ov3", "wgsl_ov4",
    "wgsl_sur_lo", "wgsl_sur_hi", "wgsl_hi_cp", "wgsl_trunc", "wgsl_missing"
  };
  for (size_t i = 0; i < sizeof(bad_slots) / sizeof(bad_slots[0]); i++) {
    src = (char*)(uintptr_t)0x1;
    len = 99u;
    CHECK(llb_ee_d2_load_wgsl(&d2, bad_slots[i], &src, &len) == 0, bad_slots[i]);
    CHECK(src == NULL && len == 0u, bad_slots[i]);
    free(src);
  }
  CHECK(llb_ee_d2_load_wgsl(NULL, "wgsl_ok", &src, &len) == 0, "s10 NULL d2 rejected");
  free(src);
  CHECK(llb_ee_d2_load_wgsl(&d2, NULL, &src, &len) == 0, "s10 NULL slot rejected");
  free(src);

  /* Post-load 1-bit tamper */
  CHECK(flip_one_bit_in_file(ok_p, 18u) == 0, "s10 flip 1 bit in valid_utf8.wgsl");
  src = (char*)(uintptr_t)0x1; len = 99u;
  CHECK(llb_ee_d2_load_wgsl(&d2, "wgsl_ok", &src, &len) == 0, "s10 post-load 1-bit tamper rejected");
  CHECK(src == NULL && len == 0u, "s10 post-load tamper clears outputs");
  free(src);
  llb_ee_d2_destroy(&d2);

  /* Pre-load 1-bit tamper */
  LlbEeDispatchV2 d_tamper;
  CHECK(llb_ee_d2_load(&d_tamper, man_path) == EE_D2_ERR_HASH_MISMATCH, "s10 pre-load 1-bit tamper rejected");
  CHECK(llb_ee_d2_load_wgsl(&d_tamper, "wgsl_ok", &src, &len) == 0, "s10 inactive table rejects load_wgsl");
  free(src);
  llb_ee_d2_destroy(&d_tamper);

  printf("[PASS] Scenario 10: WebGPU .wgsl UTF-8 loader (1-4B UTF-8, NUL, empty, overlong, surrogates, >10FFFF, tamper)\n");
}

/* Scenario 11: Vision perception allowlisted slot resolver (all 4 slots + unknown rejection + tamper + baseline) */
static void test_scenario_11_vision_slots(const char* root) {
  char bdir[512], adir[512], man_path[512], man_base_path[512];
  char p_conv[512], p_fa2[512], p_w4a8[512], p_sam3[512], p_evil[512], p_extra[512];
  path_join(bdir,          sizeof bdir,          root, "s11_vision");
  path_join(adir,          sizeof adir,          bdir, "artifacts");
  path_join(p_conv,        sizeof p_conv,        adir, "conv2d_tc.spv");
  path_join(p_fa2,         sizeof p_fa2,         adir, "fa2.spv");
  path_join(p_w4a8,        sizeof p_w4a8,        adir, "gemm_w4a8.spv");
  path_join(p_sam3,        sizeof p_sam3,        adir, "sam3_roi.spv");
  path_join(p_evil,        sizeof p_evil,        adir, "unknown_vision.spv");
  path_join(p_extra,       sizeof p_extra,       adir, "conv2d_extra.spv");
  path_join(man_path,      sizeof man_path,      bdir, "dispatch_table_v2.json");
  path_join(man_base_path, sizeof man_base_path, bdir, "dispatch_table_v2_baseline.json");
  CHECK(ensure_dir(bdir) == 0 && ensure_dir(adir) == 0, "s11 mkdir");

  const uint32_t spv_stub[5] = { 0x07230203u, 0x00010500u, 0u, 8u, 0u };
  CHECK(write_bytes(p_conv,  spv_stub, sizeof spv_stub) == 0, "s11 write conv2d");
  CHECK(write_bytes(p_fa2,   spv_stub, sizeof spv_stub) == 0, "s11 write fa2");
  CHECK(write_bytes(p_w4a8,  spv_stub, sizeof spv_stub) == 0, "s11 write w4a8");
  CHECK(write_bytes(p_sam3,  spv_stub, sizeof spv_stub) == 0, "s11 write sam3");
  CHECK(write_bytes(p_evil,  spv_stub, sizeof spv_stub) == 0, "s11 write evil");
  CHECK(write_bytes(p_extra, spv_stub, sizeof spv_stub) == 0, "s11 write extra");

  char s_conv[65], s_fa2[65], s_w4a8[65], s_sam3[65], s_evil[65], s_extra[65];
  CHECK(hash_file_hex(p_conv,  s_conv,  NULL) == EE_D2_OK, "s11 hash conv");
  CHECK(hash_file_hex(p_fa2,   s_fa2,   NULL) == EE_D2_OK, "s11 hash fa2");
  CHECK(hash_file_hex(p_w4a8,  s_w4a8,  NULL) == EE_D2_OK, "s11 hash w4a8");
  CHECK(hash_file_hex(p_sam3,  s_sam3,  NULL) == EE_D2_OK, "s11 hash sam3");
  CHECK(hash_file_hex(p_evil,  s_evil,  NULL) == EE_D2_OK, "s11 hash evil");
  CHECK(hash_file_hex(p_extra, s_extra, NULL) == EE_D2_OK, "s11 hash extra");

  char json[6144];
  snprintf(json, sizeof json,
    "{\n"
    "  \"schema_version\": \"ee.dispatch_table.v2\",\n"
    "  \"lean_proof_hash\": \"%s\",\n"
    "  \"decision_receipt_sha256\": \"%s\",\n"
    "  \"evidence_verdict\": \"pass\",\n"
    "  \"gate_selected\": \"candidate\",\n"
    "  \"entries\": [\n"
    "    {\"slot_key\":\"ec_conv2d_tc\",\"backend\":\"vulkan\",\"artifact_relpath\":\"artifacts/conv2d_tc.spv\",\"sha256\":\"%s\",\"entry_point\":\"main\"},\n"
    "    {\"slot_key\":\"ec_fa2\",\"backend\":\"vulkan\",\"artifact_relpath\":\"artifacts/fa2.spv\",\"sha256\":\"%s\",\"entry_point\":\"main\"},\n"
    "    {\"slot_key\":\"ec_gemm_w4a8\",\"backend\":\"vulkan\",\"artifact_relpath\":\"artifacts/gemm_w4a8.spv\",\"sha256\":\"%s\",\"entry_point\":\"main\"},\n"
    "    {\"slot_key\":\"ec_sam3_roi\",\"backend\":\"vulkan\",\"artifact_relpath\":\"artifacts/sam3_roi.spv\",\"sha256\":\"%s\",\"entry_point\":\"main\"},\n"
    "    {\"slot_key\":\"ec_unknown_vision\",\"backend\":\"vulkan\",\"artifact_relpath\":\"artifacts/unknown_vision.spv\",\"sha256\":\"%s\",\"entry_point\":\"main\"},\n"
    "    {\"slot_key\":\"ec_conv2d_tc:extra\",\"backend\":\"vulkan\",\"artifact_relpath\":\"artifacts/conv2d_extra.spv\",\"sha256\":\"%s\",\"entry_point\":\"main\"}\n"
    "  ]\n"
    "}\n",
    PROOF_HASH_OK, DECISION_HASH_OK, s_conv, s_fa2, s_w4a8, s_sam3, s_evil, s_extra);
  CHECK(write_bytes(man_path, json, strlen(json)) == 0, "s11 write candidate manifest");

  LlbEeDispatchV2 d2;
  CHECK(llb_ee_d2_load(&d2, man_path) == EE_D2_OK, "s11 load manifest");

  const struct { const char* slot; const char* fname; } allow[4] = {
    { LLB_EE_D2_VISION_SLOT_CONV2D_TC, "conv2d_tc.spv" },
    { LLB_EE_D2_VISION_SLOT_FA2,       "fa2.spv"       },
    { LLB_EE_D2_VISION_SLOT_GEMM_W4A8, "gemm_w4a8.spv" },
    { LLB_EE_D2_VISION_SLOT_SAM3_ROI,  "sam3_roi.spv"  }
  };
  char resolved[LLB_EE_D2_MAX_PATH];
  for (size_t i = 0; i < 4u; i++) {
    CHECK(llb_ee_d2_is_vision_slot(allow[i].slot) == 1, "s11 allowlisted vision slot recognized");
    resolved[0] = '\0';
    CHECK(llb_ee_d2_resolve_vision_slot(&d2, allow[i].slot, resolved, sizeof resolved) == 1,
          "s11 allowlisted vision slot resolves");
    CHECK(strstr(resolved, allow[i].fname) != NULL, "s11 allowlisted vision filename matches");
  }

  /* Unknown / non-allowlisted slots MUST be rejected even when present & SHA-256 valid in the manifest! */
  CHECK(llb_ee_d2_resolve_overlay(&d2, "ec_unknown_vision", resolved, sizeof resolved) == 1,
        "s11 sanity: unknown slot exists in manifest for generic resolve_overlay");
  CHECK(llb_ee_d2_resolve_overlay(&d2, "ec_conv2d_tc:extra", resolved, sizeof resolved) == 1,
        "s11 sanity: suffixed slot exists in manifest for generic resolve_overlay");

  const char* rejected_slots[] = {
    "ec_unknown_vision", "ec_conv2d_tc:extra", "qwen4_cuda_overlay", "ec_sam3_roi_v2", "", NULL
  };
  for (size_t i = 0; i < sizeof(rejected_slots) / sizeof(rejected_slots[0]); i++) {
    CHECK(llb_ee_d2_is_vision_slot(rejected_slots[i]) == 0, "s11 is_vision_slot rejects unknown");
    snprintf(resolved, sizeof resolved, "sentinel");
    CHECK(llb_ee_d2_resolve_vision_slot(&d2, rejected_slots[i], resolved, sizeof resolved) == 0,
          "s11 resolve_vision_slot rejects unknown");
    CHECK(resolved[0] == '\0', "s11 rejected vision slot clears out_path");
  }

  /* Small output buffer fails closed */
  char tiny[8] = "abcdefg";
  CHECK(llb_ee_d2_resolve_vision_slot(&d2, LLB_EE_D2_VISION_SLOT_CONV2D_TC, tiny, sizeof tiny) == 0,
        "s11 tiny buffer rejected");
  CHECK(tiny[0] == '\0', "s11 tiny buffer cleared");

  /* Post-load 1-bit tamper of ec_fa2 -> fails closed while sibling ec_conv2d_tc stays active */
  CHECK(flip_one_bit_in_file(p_fa2, 12u) == 0, "s11 tamper fa2.spv");
  snprintf(resolved, sizeof resolved, "sentinel");
  CHECK(llb_ee_d2_resolve_vision_slot(&d2, LLB_EE_D2_VISION_SLOT_FA2, resolved, sizeof resolved) == 0,
        "s11 post-load tampered ec_fa2 rejected");
  CHECK(resolved[0] == '\0', "s11 tampered ec_fa2 clears out_path");
  CHECK(llb_ee_d2_resolve_vision_slot(&d2, LLB_EE_D2_VISION_SLOT_CONV2D_TC, resolved, sizeof resolved) == 1,
        "s11 untampered ec_conv2d_tc still resolves");
  llb_ee_d2_destroy(&d2);

  /* Gate baseline -> inactive table rejects all 4 vision slots */
  snprintf(json, sizeof json,
    "{"
    "\"schema_version\":\"ee.dispatch_table.v2\","
    "\"lean_proof_hash\":\"%s\","
    "\"decision_receipt_sha256\":\"%s\","
    "\"evidence_verdict\":\"pass\","
    "\"gate_selected\":\"baseline\","
    "\"entries\":[{\"slot_key\":\"ec_conv2d_tc\",\"backend\":\"vulkan\",\"artifact_relpath\":\"artifacts/conv2d_tc.spv\",\"sha256\":\"%s\",\"entry_point\":\"main\"}]"
    "}",
    PROOF_HASH_OK, DECISION_HASH_OK, s_conv);
  CHECK(write_bytes(man_base_path, json, strlen(json)) == 0, "s11 write baseline manifest");
  LlbEeDispatchV2 d_base;
  CHECK(llb_ee_d2_load(&d_base, man_base_path) == EE_D2_FALLBACK_BASELINE, "s11 baseline manifest");
  CHECK(llb_ee_d2_resolve_vision_slot(&d_base, LLB_EE_D2_VISION_SLOT_CONV2D_TC, resolved, sizeof resolved) == 0,
        "s11 baseline gate rejects vision slot");
  llb_ee_d2_destroy(&d_base);

  printf("[PASS] Scenario 11: Vision 4-slot allowlist resolver (all 4 slots + unknown reject + tamper + baseline)\n");
}

int main(void) {
  char root[256];
  const char* scratch_env = getenv("EE_TEST_SCRATCH_DIR");
  if (scratch_env && *scratch_env) {
    snprintf(root, sizeof root, "%s/ee-d2-run-%ld", scratch_env, (long)getpid());
  } else {
    snprintf(root, sizeof root, "/var/tmp/ee-t4-c11-run-%ld", (long)getpid());
  }
  CHECK(ensure_dir(root) == 0, "create scratch root");

  char so_ok[512], so_bad[512];
  const char* env_ok = getenv("EE_TEST_SO_OK");
  const char* env_bad = getenv("EE_TEST_SO_BAD");
  if (env_ok && *env_ok && env_bad && *env_bad) {
    snprintf(so_ok, sizeof so_ok, "%s", env_ok);
    snprintf(so_bad, sizeof so_bad, "%s", env_bad);
  } else {
    CHECK(build_test_so(root, "candidate_ok_tmpl", 0, so_ok, sizeof so_ok) == 0, "compile candidate_ok.so");
    CHECK(build_test_so(root, "candidate_bad_tmpl", 1, so_bad, sizeof so_bad) == 0, "compile candidate_bad.so");
  }

  test_sha256_vectors();
  test_scenario_1_valid_candidate_so(root, so_ok);
  test_scenario_2_tampered_so(root, so_ok);
  test_scenario_3_path_traversal(root, so_ok);
  test_scenario_4_manifest_validation(root);
  test_scenario_5_forced_failure_rollback(root, so_bad);
  test_scenario_6_vulkan_spv(root);
  test_scenario_7_cuda_overlays(root);
  test_scenario_8_metallib(root);
  test_scenario_9_hsaco(root);
  test_scenario_10_wgsl(root);
  test_scenario_11_vision_slots(root);

  if (g_failures != 0) {
    fprintf(stderr, "FAILED: %d assertion(s) failed\n", g_failures);
    return 1;
  }
  printf("ALL 12 SUITES (Scenario 0..11) PASSED (0 failures).\n");
  return 0;
}
