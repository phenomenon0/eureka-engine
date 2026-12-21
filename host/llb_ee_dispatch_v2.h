/* host/llb_ee_dispatch_v2.h — Zero-dependency C11/C++ native consumer for Effortless Eureka
 * `ee.dispatch_table.v2` verified kernel dispatch tables.
 *
 * Security & correctness invariants:
 *  - Built-in FIPS-180-4 SHA-256 (zero external OpenSSL dependency).
 *  - Strict bounded RFC 8259 JSON parser (no arbitrary recursion; rejects malformed syntax,
 *    embedded NUL bytes, duplicate keys in any object, duplicate slot_keys, missing required
 *    fields, non-64-lower-hex digests, and oversized manifests).
 *  - Strict path containment: rejects absolute paths, backslashes, drive prefixes, `..`/`.`
 *    segments, non-regular files, and symlinks resolving outside the manifest bundle root.
 *  - Cryptographic binding: verifies `schema_version == "ee.dispatch_table.v2"`, 64-lower-hex
 *    `lean_proof_hash` and `decision_receipt_sha256`, `evidence_verdict == "pass"`,
 *    `gate_selected` in {"candidate", "baseline"}, and exact on-disk SHA-256 for every entry.
 *  - Fail-closed runtime rollback: `llb_ee_d2_exec_dl` runs the verified candidate symbol via
 *    `dlopen(RTLD_NOW|RTLD_LOCAL)` + `dlsym`, checks candidate status & `post_check(ctx)`
 *    (0 == pass, non-zero == fail), and on failure atomically disables candidate dispatch,
 *    increments `rollback_count`, closes candidate handles, and replays `baseline_fn(ctx)`.
 */
#ifndef LLB_EE_DISPATCH_V2_H
#define LLB_EE_DISPATCH_V2_H

#if !defined(_WIN32)
#if !defined(_GNU_SOURCE) && !defined(_XOPEN_SOURCE)
#define _XOPEN_SOURCE 700
#endif
#if !defined(_GNU_SOURCE) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif
#endif

#include <errno.h>
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if !defined(_WIN32)
#include <dlfcn.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#else
#include <sys/stat.h>
#endif

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

/* Ensure realpath/lstat remain visible even if a strict -std=c11 caller included
 * <stdlib.h> or <sys/stat.h> before this header without defining _XOPEN_SOURCE. */
#if !defined(_WIN32) && defined(__GLIBC__)
#ifdef __cplusplus
extern "C" {
#endif
#if !defined(__USE_XOPEN_EXTENDED) && !defined(__USE_MISC)
extern char* realpath(const char* path, char* resolved_path);
#endif
#if !defined(__USE_XOPEN2K8) && !defined(__USE_XOPEN_EXTENDED) && !defined(__USE_MISC)
extern int lstat(const char* path, struct stat* buf);
#endif
#ifdef __cplusplus
}
#endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define LLB_EE_D2_SCHEMA_VERSION     "ee.dispatch_table.v2"
#define LLB_EE_D2_ENV_VAR            "LLB_EE_DISPATCH_TABLE"
#define LLB_EE_D2_MAX_MANIFEST_BYTES (1024u * 1024u)
#define LLB_EE_D2_MAX_ARTIFACT_BYTES (64u * 1024u * 1024u)
#define LLB_EE_D2_MAX_ENTRIES        64u
#define LLB_EE_D2_MAX_OBJ_KEYS       64u
#define LLB_EE_D2_MAX_JSON_DEPTH     8
#define LLB_EE_D2_MAX_PATH           4096u
#define LLB_EE_D2_SPV_MAGIC             0x07230203u
#define LLB_EE_D2_SPV_MIN_BYTES         20u
#define LLB_EE_D2_METALLIB_MAGIC_0      'M'
#define LLB_EE_D2_METALLIB_MAGIC_1      'T'
#define LLB_EE_D2_METALLIB_MAGIC_2      'L'
#define LLB_EE_D2_METALLIB_MAGIC_3      'B'
#define LLB_EE_D2_METALLIB_MIN_BYTES    16u
#define LLB_EE_D2_ELF_MAGIC_0           0x7fu
#define LLB_EE_D2_ELF_MAGIC_1           'E'
#define LLB_EE_D2_ELF_MAGIC_2           'L'
#define LLB_EE_D2_ELF_MAGIC_3           'F'
#define LLB_EE_D2_ELFCLASS64            2u
#define LLB_EE_D2_ELFDATA2LSB           1u
#define LLB_EE_D2_EM_AMDGPU             224u
#define LLB_EE_D2_HSACO_MIN_BYTES       64u
#define LLB_EE_D2_VISION_SLOT_CONV2D_TC "ec_conv2d_tc"
#define LLB_EE_D2_VISION_SLOT_FA2       "ec_fa2"
#define LLB_EE_D2_VISION_SLOT_GEMM_W4A8 "ec_gemm_w4a8"
#define LLB_EE_D2_VISION_SLOT_SAM3_ROI  "ec_sam3_roi"

enum LlbEeDispatchV2Status {
  EE_D2_OK                    = 0,
  EE_D2_FALLBACK_BASELINE     = 1,
  EE_D2_ERR_INVALID_ARG       = -1,
  EE_D2_ERR_IO                = -2,
  EE_D2_ERR_JSON_SYNTAX       = -3,
  EE_D2_ERR_DUPLICATE_KEY     = -4,
  EE_D2_ERR_MISSING_FIELD     = -5,
  EE_D2_ERR_BAD_SCHEMA        = -6,
  EE_D2_ERR_BAD_HASH_FMT      = -7,
  EE_D2_ERR_EVIDENCE_REJECTED = -8,
  EE_D2_ERR_BAD_GATE          = -9,
  EE_D2_ERR_PATH_TRAVERSAL    = -10,
  EE_D2_ERR_HASH_MISMATCH     = -11,
  EE_D2_ERR_SLOT_NOT_FOUND    = -12,
  EE_D2_ERR_BAD_SPV           = -13,
  EE_D2_ERR_DLOPEN            = -14,
  EE_D2_ERR_DLSYM             = -15,
  EE_D2_ERR_ROLLED_BACK       = -16,
  EE_D2_ERR_LIMIT             = -17
};

/* Callback contract: 0 == OK / pass, non-zero == failure (triggers rollback in exec_dl). */
typedef int (*LlbEeKernelFn)(void* ctx);
typedef int (*LlbEePostCheckFn)(void* ctx);

typedef struct {
  char          slot_key[128];
  char          backend[32];
  char          artifact_relpath[512];
  char          sha256[65];
  char          entry_point[128];
  uint64_t      size_bytes;
  int           has_size_bytes;
  void*         dl_handle;
  LlbEeKernelFn dl_fn;
} LlbEeDispatchV2Entry;

typedef struct {
  uint64_t              candidate_calls;
  uint64_t              baseline_calls;
  uint64_t              rollback_count;
  int                   active_is_candidate;
  int                   last_status;
  char                  last_reason[128];
  char                  bundle_root[LLB_EE_D2_MAX_PATH];
  char                  lean_proof_hash[65];
  char                  decision_receipt_sha256[65];
  char                  evidence_verdict[32];
  char                  gate_selected[16];
  LlbEeDispatchV2Entry* entries;
  size_t                entry_count;
} LlbEeDispatchV2;

/* ---- Atomic helpers (C11 & C++ compatible) --------------------------------- */
static inline int llb_ee_d2_atomic_load_int(const int* p) {
#if defined(__GNUC__) || defined(__clang__)
  return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#else
  return *(const volatile int*)p;
#endif
}

static inline void llb_ee_d2_atomic_store_int(int* p, int v) {
#if defined(__GNUC__) || defined(__clang__)
  __atomic_store_n(p, v, __ATOMIC_RELEASE);
#else
  *(volatile int*)p = v;
#endif
}

/* ---- Built-in FIPS-180-4 SHA-256 ------------------------------------------- */
typedef struct {
  uint32_t state[8];
  uint64_t bitlen;
  uint8_t  buf[64];
  size_t   buflen;
} LlbEeSha256Ctx;

static inline uint32_t llb_ee_rotr32(uint32_t x, unsigned n) {
  return (x >> n) | (x << (32u - n));
}

static inline void llb_ee_sha256_compress(LlbEeSha256Ctx* ctx, const uint8_t block[64]) {
  static const uint32_t k[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
  };
  uint32_t w[64];
  for (unsigned i = 0; i < 16u; i++) {
    w[i] = ((uint32_t)block[i * 4u] << 24) |
           ((uint32_t)block[i * 4u + 1u] << 16) |
           ((uint32_t)block[i * 4u + 2u] << 8) |
           ((uint32_t)block[i * 4u + 3u]);
  }
  for (unsigned i = 16u; i < 64u; i++) {
    uint32_t s0 = llb_ee_rotr32(w[i - 15u], 7u) ^ llb_ee_rotr32(w[i - 15u], 18u) ^ (w[i - 15u] >> 3);
    uint32_t s1 = llb_ee_rotr32(w[i - 2u], 17u) ^ llb_ee_rotr32(w[i - 2u], 19u) ^ (w[i - 2u] >> 10);
    w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
  }
  uint32_t a = ctx->state[0], b = ctx->state[1], c = ctx->state[2], d = ctx->state[3];
  uint32_t e = ctx->state[4], f = ctx->state[5], g = ctx->state[6], h = ctx->state[7];
  for (unsigned i = 0; i < 64u; i++) {
    uint32_t S1 = llb_ee_rotr32(e, 6u) ^ llb_ee_rotr32(e, 11u) ^ llb_ee_rotr32(e, 25u);
    uint32_t ch = (e & f) ^ ((~e) & g);
    uint32_t t1 = h + S1 + ch + k[i] + w[i];
    uint32_t S0 = llb_ee_rotr32(a, 2u) ^ llb_ee_rotr32(a, 13u) ^ llb_ee_rotr32(a, 22u);
    uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
    uint32_t t2 = S0 + maj;
    h = g; g = f; f = e; e = d + t1;
    d = c; c = b; b = a; a = t1 + t2;
  }
  ctx->state[0] += a; ctx->state[1] += b; ctx->state[2] += c; ctx->state[3] += d;
  ctx->state[4] += e; ctx->state[5] += f; ctx->state[6] += g; ctx->state[7] += h;
}

static inline void llb_ee_sha256_init(LlbEeSha256Ctx* ctx) {
  ctx->state[0] = 0x6a09e667u; ctx->state[1] = 0xbb67ae85u;
  ctx->state[2] = 0x3c6ef372u; ctx->state[3] = 0xa54ff53au;
  ctx->state[4] = 0x510e527fu; ctx->state[5] = 0x9b05688cu;
  ctx->state[6] = 0x1f83d9abu; ctx->state[7] = 0x5be0cd19u;
  ctx->bitlen = 0u;
  ctx->buflen = 0u;
}

static inline void llb_ee_sha256_update(LlbEeSha256Ctx* ctx, const void* data, size_t len) {
  const uint8_t* p = (const uint8_t*)data;
  if (!p || len == 0u) return;
  ctx->bitlen += (uint64_t)len * 8u;
  if (ctx->buflen > 0u) {
    size_t take = 64u - ctx->buflen;
    if (take > len) take = len;
    memcpy(ctx->buf + ctx->buflen, p, take);
    ctx->buflen += take;
    p += take;
    len -= take;
    if (ctx->buflen == 64u) {
      llb_ee_sha256_compress(ctx, ctx->buf);
      ctx->buflen = 0u;
    }
  }
  while (len >= 64u) {
    llb_ee_sha256_compress(ctx, p);
    p += 64u;
    len -= 64u;
  }
  if (len > 0u) {
    memcpy(ctx->buf, p, len);
    ctx->buflen = len;
  }
}

static inline void llb_ee_sha256_final(LlbEeSha256Ctx* ctx, uint8_t out32[32]) {
  size_t i = ctx->buflen;
  ctx->buf[i++] = 0x80u;
  if (i > 56u) {
    memset(ctx->buf + i, 0, 64u - i);
    llb_ee_sha256_compress(ctx, ctx->buf);
    i = 0u;
  }
  memset(ctx->buf + i, 0, 56u - i);
  for (unsigned j = 0; j < 8u; j++) {
    ctx->buf[56u + j] = (uint8_t)(ctx->bitlen >> (56u - 8u * j));
  }
  llb_ee_sha256_compress(ctx, ctx->buf);
  for (unsigned j = 0; j < 8u; j++) {
    out32[j * 4u]      = (uint8_t)(ctx->state[j] >> 24);
    out32[j * 4u + 1u] = (uint8_t)(ctx->state[j] >> 16);
    out32[j * 4u + 2u] = (uint8_t)(ctx->state[j] >> 8);
    out32[j * 4u + 3u] = (uint8_t)(ctx->state[j]);
  }
}

static inline void llb_ee_sha256_bytes(const void* data, size_t len, uint8_t out32[32]) {
  LlbEeSha256Ctx ctx;
  llb_ee_sha256_init(&ctx);
  llb_ee_sha256_update(&ctx, data, len);
  llb_ee_sha256_final(&ctx, out32);
}

static inline void llb_ee_sha256_to_hex(const uint8_t digest[32], char out_hex[65]) {
  static const char hex[] = "0123456789abcdef";
  for (unsigned i = 0; i < 32u; i++) {
    out_hex[i * 2u]      = hex[(digest[i] >> 4) & 0x0fu];
    out_hex[i * 2u + 1u] = hex[digest[i] & 0x0fu];
  }
  out_hex[64] = '\0';
}

static inline void llb_ee_sha256_hex(const void* data, size_t len, char out_hex[65]) {
  uint8_t d[32];
  llb_ee_sha256_bytes(data, len, d);
  llb_ee_sha256_to_hex(d, out_hex);
}

static inline int llb_ee_is_lower_hex64(const char* s) {
  if (!s) return 0;
  for (size_t i = 0; i < 64u; i++) {
    unsigned char c = (unsigned char)s[i];
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return 0;
  }
  return s[64] == '\0';
}

static inline int llb_ee_ct_eq_hex64(const char a[65], const char b[65]) {
  unsigned char diff = 0u;
  for (size_t i = 0; i < 64u; i++) {
    diff |= (unsigned char)((unsigned char)a[i] ^ (unsigned char)b[i]);
  }
  return diff == 0u;
}

/* ---- Internal validation & filesystem helpers ------------------------------ */
static inline void llb_ee_d2_set_status(LlbEeDispatchV2* d2, int status, const char* reason) {
  if (!d2) return;
  d2->last_status = status;
  if (reason) {
    snprintf(d2->last_reason, sizeof d2->last_reason, "%s", reason);
  } else {
    d2->last_reason[0] = '\0';
  }
}

static inline int llb_ee_d2_valid_slot_key(const char* s) {
  if (!s || !s[0]) return 0;
  size_t n = strlen(s);
  if (n >= 128u) return 0;
  for (size_t i = 0; i < n; i++) {
    unsigned char c = (unsigned char)s[i];
    int ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
             (c >= '0' && c <= '9') || c == '_' || c == '.' || c == ':' || c == '-';
    if (!ok) return 0;
  }
  return 1;
}

static inline int llb_ee_d2_valid_backend(const char* s) {
  if (!s || !s[0]) return 0;
  size_t n = strlen(s);
  if (n >= 32u) return 0;
  for (size_t i = 0; i < n; i++) {
    unsigned char c = (unsigned char)s[i];
    int ok = (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_' || c == '-';
    if (!ok) return 0;
  }
  return 1;
}

static inline int llb_ee_d2_valid_entry_point(const char* s) {
  if (!s) return 0;
  size_t n = strlen(s);
  if (n >= 128u) return 0;
  for (size_t i = 0; i < n; i++) {
    unsigned char c = (unsigned char)s[i];
    int ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
             (c >= '0' && c <= '9') || c == '_' || c == '.' || c == '$' || c == ':';
    if (!ok) return 0;
  }
  return 1;
}

/* Rejects absolute paths, backslashes, drive prefixes, control chars, and `.`/`..`/empty segments. */
static inline int llb_ee_d2_valid_relpath_syntax(const char* rel) {
  if (!rel || !rel[0]) return 0;
  size_t len = strlen(rel);
  if (len >= 512u) return 0;
  if (rel[0] == '/' || rel[0] == '\\') return 0;
  size_t seg_start = 0u;
  for (size_t i = 0; i <= len; i++) {
    unsigned char c = (unsigned char)rel[i];
    if (c == '\0' || c == '/') {
      size_t seg_len = i - seg_start;
      if (seg_len == 0u) return 0;
      if (seg_len == 1u && rel[seg_start] == '.') return 0;
      if (seg_len == 2u && rel[seg_start] == '.' && rel[seg_start + 1u] == '.') return 0;
      seg_start = i + 1u;
    } else if (c == '\\' || c == ':' || c < 0x20u || c == 0x7fu) {
      return 0;
    }
  }
  return 1;
}

static inline int llb_ee_d2_path_inside_root(const char* root_real, const char* cand_real) {
  size_t rlen = strlen(root_real);
  if (rlen == 0u) return 0;
  if (rlen == 1u && root_real[0] == '/') {
    return cand_real[0] == '/' && cand_real[1] != '\0';
  }
  return strncmp(cand_real, root_real, rlen) == 0 &&
         cand_real[rlen] == '/' &&
         cand_real[rlen + 1u] != '\0';
}

static inline int llb_ee_d2_resolve_artifact_path(const char* bundle_root,
                                                  const char* relpath,
                                                  char* out_real,
                                                  size_t out_cap) {
  if (!bundle_root || !bundle_root[0] || !out_real || out_cap == 0u) {
    return EE_D2_ERR_INVALID_ARG;
  }
  out_real[0] = '\0';
  if (!llb_ee_d2_valid_relpath_syntax(relpath)) {
    return EE_D2_ERR_PATH_TRAVERSAL;
  }

  char joined[LLB_EE_D2_MAX_PATH];
  int wn;
  if (strcmp(bundle_root, "/") == 0) {
    wn = snprintf(joined, sizeof joined, "/%s", relpath);
  } else {
    wn = snprintf(joined, sizeof joined, "%s/%s", bundle_root, relpath);
  }
  if (wn <= 0 || (size_t)wn >= sizeof joined) {
    return EE_D2_ERR_LIMIT;
  }

#if !defined(_WIN32)
  char resolved[PATH_MAX];
  if (!realpath(joined, resolved)) {
    if (errno == ELOOP) return EE_D2_ERR_PATH_TRAVERSAL;
    /* Walk each prefix component of relpath inside bundle_root to catch dangling symlinks. */
    char probe[LLB_EE_D2_MAX_PATH];
    size_t rlen_root = strlen(bundle_root);
    const char* p = relpath;
    while (*p) {
      const char* sl = strchr(p, '/');
      size_t sub_len = sl ? (size_t)(sl - relpath) : strlen(relpath);
      int pw = (rlen_root == 1u && bundle_root[0] == '/')
        ? snprintf(probe, sizeof probe, "/%.*s", (int)sub_len, relpath)
        : snprintf(probe, sizeof probe, "%s/%.*s", bundle_root, (int)sub_len, relpath);
      if (pw > 0 && (size_t)pw < sizeof probe) {
        struct stat lst;
        if (lstat(probe, &lst) == 0 && S_ISLNK(lst.st_mode)) {
          return EE_D2_ERR_PATH_TRAVERSAL;
        }
      }
      if (!sl) break;
      p = sl + 1;
    }
    return EE_D2_ERR_IO;
  }
  if (!llb_ee_d2_path_inside_root(bundle_root, resolved)) {
    return EE_D2_ERR_PATH_TRAVERSAL;
  }
  size_t rlen = strlen(resolved);
  if (rlen + 1u > out_cap) return EE_D2_ERR_LIMIT;
  memcpy(out_real, resolved, rlen + 1u);
  return EE_D2_OK;
#else
  char resolved[LLB_EE_D2_MAX_PATH];
  if (!_fullpath(resolved, joined, sizeof resolved)) return EE_D2_ERR_IO;
  for (size_t i = 0; resolved[i]; i++) {
    if (resolved[i] == '\\') resolved[i] = '/';
  }
  if (!llb_ee_d2_path_inside_root(bundle_root, resolved)) {
    return EE_D2_ERR_PATH_TRAVERSAL;
  }
  size_t rlen = strlen(resolved);
  if (rlen + 1u > out_cap) return EE_D2_ERR_LIMIT;
  memcpy(out_real, resolved, rlen + 1u);
  return EE_D2_OK;
#endif
}

#if !defined(_WIN32)
static inline int llb_ee_d2_open_reg_nofollow(const char* path, struct stat* out_st, int* out_fd) {
  *out_fd = -1;
  int oflags = O_RDONLY;
#ifdef O_NONBLOCK
  oflags |= O_NONBLOCK;
#endif
#ifdef O_NOFOLLOW
  oflags |= O_NOFOLLOW;
#else
  struct stat lst;
  if (lstat(path, &lst) != 0) {
    return (errno == ELOOP) ? EE_D2_ERR_PATH_TRAVERSAL : EE_D2_ERR_IO;
  }
  if (S_ISLNK(lst.st_mode)) return EE_D2_ERR_PATH_TRAVERSAL;
#endif
  int fd = open(path, oflags);
  if (fd < 0) {
    return (errno == ELOOP) ? EE_D2_ERR_PATH_TRAVERSAL : EE_D2_ERR_IO;
  }
  if (fstat(fd, out_st) != 0 || !S_ISREG(out_st->st_mode) || out_st->st_size < 0) {
    close(fd);
    return EE_D2_ERR_IO;
  }
#ifndef O_NOFOLLOW
  if (lst.st_dev != out_st->st_dev || lst.st_ino != out_st->st_ino) {
    close(fd);
    return EE_D2_ERR_PATH_TRAVERSAL;
  }
#endif
  *out_fd = fd;
  return EE_D2_OK;
}
#endif

static inline int llb_ee_d2_read_reg_file(const char* path,
                                          size_t max_bytes,
                                          uint8_t** out_buf,
                                          size_t* out_len) {
  if (!path || !out_buf || !out_len) return EE_D2_ERR_INVALID_ARG;
  *out_buf = NULL;
  *out_len = 0u;

#if !defined(_WIN32)
  int fd = -1;
  struct stat st;
  int orc = llb_ee_d2_open_reg_nofollow(path, &st, &fd);
  if (orc != EE_D2_OK) return orc;
  uint64_t fsz = (uint64_t)st.st_size;
  if (fsz > (uint64_t)max_bytes) {
    close(fd);
    return EE_D2_ERR_LIMIT;
  }
  size_t alloc_sz = (fsz > 0u) ? (size_t)fsz : 1u;
  uint8_t* buf = (uint8_t*)malloc(alloc_sz);
  if (!buf) {
    close(fd);
    return EE_D2_ERR_IO;
  }
  size_t total = 0u;
  while (total < (size_t)fsz) {
    ssize_t n = read(fd, buf + total, (size_t)fsz - total);
    if (n < 0) {
      if (errno == EINTR) continue;
      free(buf);
      close(fd);
      return EE_D2_ERR_IO;
    }
    if (n == 0) {
      free(buf);
      close(fd);
      return EE_D2_ERR_IO;
    }
    total += (size_t)n;
  }
  /* Confirm EOF so a concurrently growing file cannot bypass hashing. */
  uint8_t extra = 0u;
  ssize_t tail;
  do {
    tail = read(fd, &extra, 1u);
  } while (tail < 0 && errno == EINTR);
  close(fd);
  if (tail != 0) {
    free(buf);
    return EE_D2_ERR_IO;
  }
  *out_buf = buf;
  *out_len = total;
  return EE_D2_OK;
#else
  FILE* fp = fopen(path, "rb");
  if (!fp) return EE_D2_ERR_IO;
  if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); return EE_D2_ERR_IO; }
  long sz = ftell(fp);
  if (sz < 0 || (uint64_t)sz > (uint64_t)max_bytes || fseek(fp, 0, SEEK_SET) != 0) {
    fclose(fp);
    return (sz > 0 && (uint64_t)sz > (uint64_t)max_bytes) ? EE_D2_ERR_LIMIT : EE_D2_ERR_IO;
  }
  size_t alloc_sz = (sz > 0) ? (size_t)sz : 1u;
  uint8_t* buf = (uint8_t*)malloc(alloc_sz);
  if (!buf) { fclose(fp); return EE_D2_ERR_IO; }
  size_t got = (sz > 0) ? fread(buf, 1u, (size_t)sz, fp) : 0u;
  int extra = fgetc(fp);
  fclose(fp);
  if (got != (size_t)sz || extra != EOF) {
    free(buf);
    return EE_D2_ERR_IO;
  }
  *out_buf = buf;
  *out_len = got;
  return EE_D2_OK;
#endif
}

static inline int llb_ee_d2_hash_reg_file(const char* path,
                                          size_t max_bytes,
                                          uint64_t* out_size,
                                          char out_hex[65]) {
  if (!path || !out_hex) return EE_D2_ERR_INVALID_ARG;
  if (out_size) *out_size = 0u;

#if !defined(_WIN32)
  int fd = -1;
  struct stat st;
  int orc = llb_ee_d2_open_reg_nofollow(path, &st, &fd);
  if (orc != EE_D2_OK) return orc;
  if ((uint64_t)st.st_size > (uint64_t)max_bytes) {
    close(fd);
    return EE_D2_ERR_LIMIT;
  }
  LlbEeSha256Ctx sha;
  llb_ee_sha256_init(&sha);
  uint8_t chunk[16384];
  uint64_t total = 0u;
  for (;;) {
    ssize_t n = read(fd, chunk, sizeof chunk);
    if (n < 0) {
      if (errno == EINTR) continue;
      close(fd);
      return EE_D2_ERR_IO;
    }
    if (n == 0) break;
    total += (uint64_t)n;
    if (total > (uint64_t)max_bytes) {
      close(fd);
      return EE_D2_ERR_LIMIT;
    }
    llb_ee_sha256_update(&sha, chunk, (size_t)n);
  }
  close(fd);
  uint8_t digest[32];
  llb_ee_sha256_final(&sha, digest);
  llb_ee_sha256_to_hex(digest, out_hex);
  if (out_size) *out_size = total;
  return EE_D2_OK;
#else
  uint8_t* buf = NULL;
  size_t len = 0u;
  int rc = llb_ee_d2_read_reg_file(path, max_bytes, &buf, &len);
  if (rc != EE_D2_OK) return rc;
  llb_ee_sha256_hex(buf, len, out_hex);
  free(buf);
  if (out_size) *out_size = (uint64_t)len;
  return EE_D2_OK;
#endif
}

static inline int llb_ee_d2_verify_entry_on_disk(const char* bundle_root,
                                                 const LlbEeDispatchV2Entry* e,
                                                 char* out_real,
                                                 size_t out_cap) {
  int rc = llb_ee_d2_resolve_artifact_path(bundle_root, e->artifact_relpath, out_real, out_cap);
  if (rc != EE_D2_OK) return rc;
  uint64_t actual_sz = 0u;
  char actual_hex[65];
  rc = llb_ee_d2_hash_reg_file(out_real, LLB_EE_D2_MAX_ARTIFACT_BYTES, &actual_sz, actual_hex);
  if (rc != EE_D2_OK) return rc;
  if (e->has_size_bytes && actual_sz != e->size_bytes) return EE_D2_ERR_HASH_MISMATCH;
  if (!llb_ee_ct_eq_hex64(actual_hex, e->sha256)) return EE_D2_ERR_HASH_MISMATCH;
  return EE_D2_OK;
}

/* ---- Strict bounded RFC 8259 JSON parser ----------------------------------- */
typedef struct {
  const char* src;
  size_t      len;
  size_t      pos;
} LlbEeJsonCur;

static inline void llb_ee_j_ws(LlbEeJsonCur* c) {
  while (c->pos < c->len) {
    char ch = c->src[c->pos];
    if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
      c->pos++;
    } else {
      break;
    }
  }
}

static inline int llb_ee_j_hex_val(char ch) {
  if (ch >= '0' && ch <= '9') return (int)(ch - '0');
  if (ch >= 'a' && ch <= 'f') return (int)(ch - 'a') + 10;
  if (ch >= 'A' && ch <= 'F') return (int)(ch - 'A') + 10;
  return -1;
}

static inline int llb_ee_j_parse_hex4(LlbEeJsonCur* c, uint32_t* out) {
  if (c->pos + 4u > c->len) return EE_D2_ERR_JSON_SYNTAX;
  uint32_t v = 0u;
  for (unsigned i = 0; i < 4u; i++) {
    int d = llb_ee_j_hex_val(c->src[c->pos++]);
    if (d < 0) return EE_D2_ERR_JSON_SYNTAX;
    v = (v << 4) | (uint32_t)d;
  }
  *out = v;
  return EE_D2_OK;
}

static inline int llb_ee_j_append_byte(char* out, size_t cap, size_t* n, char ch) {
  if (out) {
    if (*n + 1u >= cap) return EE_D2_ERR_LIMIT;
    out[*n] = ch;
  }
  (*n)++;
  return EE_D2_OK;
}

static inline int llb_ee_j_append_utf8(char* out, size_t cap, size_t* n, uint32_t cp) {
  if (cp == 0u || cp > 0x10ffffu || (cp >= 0xd800u && cp <= 0xdfffu)) {
    return EE_D2_ERR_JSON_SYNTAX;
  }
  int rc;
  if (cp < 0x80u) {
    return llb_ee_j_append_byte(out, cap, n, (char)cp);
  } else if (cp < 0x800u) {
    rc = llb_ee_j_append_byte(out, cap, n, (char)(0xc0u | (cp >> 6)));
    if (rc != EE_D2_OK) return rc;
    return llb_ee_j_append_byte(out, cap, n, (char)(0x80u | (cp & 0x3fu)));
  } else if (cp < 0x10000u) {
    rc = llb_ee_j_append_byte(out, cap, n, (char)(0xe0u | (cp >> 12)));
    if (rc != EE_D2_OK) return rc;
    rc = llb_ee_j_append_byte(out, cap, n, (char)(0x80u | ((cp >> 6) & 0x3fu)));
    if (rc != EE_D2_OK) return rc;
    return llb_ee_j_append_byte(out, cap, n, (char)(0x80u | (cp & 0x3fu)));
  } else {
    rc = llb_ee_j_append_byte(out, cap, n, (char)(0xf0u | (cp >> 18)));
    if (rc != EE_D2_OK) return rc;
    rc = llb_ee_j_append_byte(out, cap, n, (char)(0x80u | ((cp >> 12) & 0x3fu)));
    if (rc != EE_D2_OK) return rc;
    rc = llb_ee_j_append_byte(out, cap, n, (char)(0x80u | ((cp >> 6) & 0x3fu)));
    if (rc != EE_D2_OK) return rc;
    return llb_ee_j_append_byte(out, cap, n, (char)(0x80u | (cp & 0x3fu)));
  }
}

/* Parses a JSON string into `out` (or validates without writing if `out == NULL`). */
static inline int llb_ee_j_parse_string(LlbEeJsonCur* c, char* out, size_t cap) {
  llb_ee_j_ws(c);
  if (c->pos >= c->len || c->src[c->pos] != '"') return EE_D2_ERR_JSON_SYNTAX;
  c->pos++;
  size_t n = 0u;
  while (c->pos < c->len) {
    unsigned char ch = (unsigned char)c->src[c->pos++];
    if (ch == '"') {
      if (out) {
        if (cap == 0u || n >= cap) return EE_D2_ERR_LIMIT;
        out[n] = '\0';
      }
      return EE_D2_OK;
    }
    if (ch < 0x20u) return EE_D2_ERR_JSON_SYNTAX;
    if (ch == '\\') {
      if (c->pos >= c->len) return EE_D2_ERR_JSON_SYNTAX;
      char esc = c->src[c->pos++];
      char decoded = '\0';
      switch (esc) {
        case '"':  decoded = '"';  break;
        case '\\': decoded = '\\'; break;
        case '/':  decoded = '/';  break;
        case 'b':  decoded = '\b'; break;
        case 'f':  decoded = '\f'; break;
        case 'n':  decoded = '\n'; break;
        case 'r':  decoded = '\r'; break;
        case 't':  decoded = '\t'; break;
        case 'u': {
          uint32_t u1 = 0u;
          int rc = llb_ee_j_parse_hex4(c, &u1);
          if (rc != EE_D2_OK) return rc;
          uint32_t cp = u1;
          if (u1 >= 0xd800u && u1 <= 0xdbffu) {
            if (c->pos + 2u > c->len || c->src[c->pos] != '\\' || c->src[c->pos + 1u] != 'u') {
              return EE_D2_ERR_JSON_SYNTAX;
            }
            c->pos += 2u;
            uint32_t u2 = 0u;
            rc = llb_ee_j_parse_hex4(c, &u2);
            if (rc != EE_D2_OK || u2 < 0xdc00u || u2 > 0xdfffu) return EE_D2_ERR_JSON_SYNTAX;
            cp = 0x10000u + (((u1 - 0xd800u) << 10) | (u2 - 0xdc00u));
          } else if (u1 >= 0xdc00u && u1 <= 0xdfffu) {
            return EE_D2_ERR_JSON_SYNTAX;
          }
          rc = llb_ee_j_append_utf8(out, cap, &n, cp);
          if (rc != EE_D2_OK) return rc;
          continue;
        }
        default:
          return EE_D2_ERR_JSON_SYNTAX;
      }
      int rc = llb_ee_j_append_byte(out, cap, &n, decoded);
      if (rc != EE_D2_OK) return rc;
    } else {
      int rc = llb_ee_j_append_byte(out, cap, &n, (char)ch);
      if (rc != EE_D2_OK) return rc;
    }
  }
  return EE_D2_ERR_JSON_SYNTAX;
}

static inline int llb_ee_j_parse_uint64(LlbEeJsonCur* c, uint64_t* out) {
  llb_ee_j_ws(c);
  if (c->pos >= c->len) return EE_D2_ERR_JSON_SYNTAX;
  char ch = c->src[c->pos];
  if (ch < '0' || ch > '9') return EE_D2_ERR_JSON_SYNTAX;
  if (ch == '0') {
    c->pos++;
    if (c->pos < c->len && c->src[c->pos] >= '0' && c->src[c->pos] <= '9') {
      return EE_D2_ERR_JSON_SYNTAX;
    }
    if (c->pos < c->len && (c->src[c->pos] == '.' || c->src[c->pos] == 'e' || c->src[c->pos] == 'E')) {
      return EE_D2_ERR_JSON_SYNTAX;
    }
    *out = 0u;
    return EE_D2_OK;
  }
  uint64_t v = 0u;
  while (c->pos < c->len && c->src[c->pos] >= '0' && c->src[c->pos] <= '9') {
    uint64_t d = (uint64_t)(c->src[c->pos++] - '0');
    if (v > (UINT64_MAX - d) / 10u) return EE_D2_ERR_LIMIT;
    v = v * 10u + d;
  }
  if (c->pos < c->len && (c->src[c->pos] == '.' || c->src[c->pos] == 'e' || c->src[c->pos] == 'E')) {
    return EE_D2_ERR_JSON_SYNTAX;
  }
  *out = v;
  return EE_D2_OK;
}

static inline int llb_ee_j_skip_number(LlbEeJsonCur* c) {
  if (c->pos < c->len && c->src[c->pos] == '-') c->pos++;
  if (c->pos >= c->len) return EE_D2_ERR_JSON_SYNTAX;
  if (c->src[c->pos] == '0') {
    c->pos++;
    if (c->pos < c->len && c->src[c->pos] >= '0' && c->src[c->pos] <= '9') {
      return EE_D2_ERR_JSON_SYNTAX;
    }
  } else if (c->src[c->pos] >= '1' && c->src[c->pos] <= '9') {
    while (c->pos < c->len && c->src[c->pos] >= '0' && c->src[c->pos] <= '9') c->pos++;
  } else {
    return EE_D2_ERR_JSON_SYNTAX;
  }
  if (c->pos < c->len && c->src[c->pos] == '.') {
    c->pos++;
    if (c->pos >= c->len || c->src[c->pos] < '0' || c->src[c->pos] > '9') {
      return EE_D2_ERR_JSON_SYNTAX;
    }
    while (c->pos < c->len && c->src[c->pos] >= '0' && c->src[c->pos] <= '9') c->pos++;
  }
  if (c->pos < c->len && (c->src[c->pos] == 'e' || c->src[c->pos] == 'E')) {
    c->pos++;
    if (c->pos < c->len && (c->src[c->pos] == '+' || c->src[c->pos] == '-')) c->pos++;
    if (c->pos >= c->len || c->src[c->pos] < '0' || c->src[c->pos] > '9') {
      return EE_D2_ERR_JSON_SYNTAX;
    }
    while (c->pos < c->len && c->src[c->pos] >= '0' && c->src[c->pos] <= '9') c->pos++;
  }
  return EE_D2_OK;
}

typedef struct {
  char   keys[LLB_EE_D2_MAX_OBJ_KEYS][128];
  size_t count;
} LlbEeKeySet;

static inline int llb_ee_keyset_add(LlbEeKeySet* ks, const char* key) {
  for (size_t i = 0; i < ks->count; i++) {
    if (strcmp(ks->keys[i], key) == 0) return EE_D2_ERR_DUPLICATE_KEY;
  }
  if (ks->count >= LLB_EE_D2_MAX_OBJ_KEYS) return EE_D2_ERR_LIMIT;
  size_t klen = strlen(key);
  if (klen >= sizeof ks->keys[0]) return EE_D2_ERR_LIMIT;
  memcpy(ks->keys[ks->count], key, klen + 1u);
  ks->count++;
  return EE_D2_OK;
}

static inline int llb_ee_j_skip_value(LlbEeJsonCur* c, int depth) {
  if (depth > LLB_EE_D2_MAX_JSON_DEPTH) return EE_D2_ERR_LIMIT;
  llb_ee_j_ws(c);
  if (c->pos >= c->len) return EE_D2_ERR_JSON_SYNTAX;
  char ch = c->src[c->pos];
  if (ch == '"') {
    return llb_ee_j_parse_string(c, NULL, 0u);
  }
  if (ch == 't') {
    if (c->pos + 4u <= c->len && memcmp(c->src + c->pos, "true", 4u) == 0) {
      c->pos += 4u;
      return EE_D2_OK;
    }
    return EE_D2_ERR_JSON_SYNTAX;
  }
  if (ch == 'f') {
    if (c->pos + 5u <= c->len && memcmp(c->src + c->pos, "false", 5u) == 0) {
      c->pos += 5u;
      return EE_D2_OK;
    }
    return EE_D2_ERR_JSON_SYNTAX;
  }
  if (ch == 'n') {
    if (c->pos + 4u <= c->len && memcmp(c->src + c->pos, "null", 4u) == 0) {
      c->pos += 4u;
      return EE_D2_OK;
    }
    return EE_D2_ERR_JSON_SYNTAX;
  }
  if (ch == '-' || (ch >= '0' && ch <= '9')) {
    return llb_ee_j_skip_number(c);
  }
  if (ch == '[') {
    c->pos++;
    llb_ee_j_ws(c);
    if (c->pos < c->len && c->src[c->pos] == ']') {
      c->pos++;
      return EE_D2_OK;
    }
    for (;;) {
      int rc = llb_ee_j_skip_value(c, depth + 1);
      if (rc != EE_D2_OK) return rc;
      llb_ee_j_ws(c);
      if (c->pos >= c->len) return EE_D2_ERR_JSON_SYNTAX;
      if (c->src[c->pos] == ']') { c->pos++; return EE_D2_OK; }
      if (c->src[c->pos] != ',') return EE_D2_ERR_JSON_SYNTAX;
      c->pos++;
    }
  }
  if (ch == '{') {
    LlbEeKeySet* ks = (LlbEeKeySet*)calloc(1u, sizeof *ks);
    if (!ks) return EE_D2_ERR_IO;
    c->pos++;
    llb_ee_j_ws(c);
    if (c->pos < c->len && c->src[c->pos] == '}') {
      c->pos++;
      free(ks);
      return EE_D2_OK;
    }
    for (;;) {
      char key[128];
      int rc = llb_ee_j_parse_string(c, key, sizeof key);
      if (rc != EE_D2_OK) { free(ks); return rc; }
      rc = llb_ee_keyset_add(ks, key);
      if (rc != EE_D2_OK) { free(ks); return rc; }
      llb_ee_j_ws(c);
      if (c->pos >= c->len || c->src[c->pos] != ':') { free(ks); return EE_D2_ERR_JSON_SYNTAX; }
      c->pos++;
      rc = llb_ee_j_skip_value(c, depth + 1);
      if (rc != EE_D2_OK) { free(ks); return rc; }
      llb_ee_j_ws(c);
      if (c->pos >= c->len) { free(ks); return EE_D2_ERR_JSON_SYNTAX; }
      if (c->src[c->pos] == '}') { c->pos++; free(ks); return EE_D2_OK; }
      if (c->src[c->pos] != ',') { free(ks); return EE_D2_ERR_JSON_SYNTAX; }
      c->pos++;
    }
  }
  return EE_D2_ERR_JSON_SYNTAX;
}

static inline int llb_ee_j_parse_entry(LlbEeJsonCur* c, LlbEeDispatchV2Entry* e) {
  memset(e, 0, sizeof *e);
  llb_ee_j_ws(c);
  if (c->pos >= c->len || c->src[c->pos] != '{') return EE_D2_ERR_JSON_SYNTAX;
  c->pos++;
  llb_ee_j_ws(c);
  if (c->pos < c->len && c->src[c->pos] == '}') {
    c->pos++;
    return EE_D2_ERR_MISSING_FIELD;
  }

  LlbEeKeySet* ks = (LlbEeKeySet*)calloc(1u, sizeof *ks);
  if (!ks) return EE_D2_ERR_IO;
  unsigned seen_mask = 0u; /* bit0:slot_key, 1:backend, 2:artifact_relpath, 3:sha256, 4:entry_point */
  int rc = EE_D2_OK;

  for (;;) {
    char key[128];
    rc = llb_ee_j_parse_string(c, key, sizeof key);
    if (rc != EE_D2_OK) break;
    rc = llb_ee_keyset_add(ks, key);
    if (rc != EE_D2_OK) break;
    llb_ee_j_ws(c);
    if (c->pos >= c->len || c->src[c->pos] != ':') { rc = EE_D2_ERR_JSON_SYNTAX; break; }
    c->pos++;

    if (strcmp(key, "slot_key") == 0) {
      rc = llb_ee_j_parse_string(c, e->slot_key, sizeof e->slot_key);
      if (rc == EE_D2_OK && !llb_ee_d2_valid_slot_key(e->slot_key)) rc = EE_D2_ERR_JSON_SYNTAX;
      seen_mask |= 1u;
    } else if (strcmp(key, "backend") == 0) {
      rc = llb_ee_j_parse_string(c, e->backend, sizeof e->backend);
      if (rc == EE_D2_OK && !llb_ee_d2_valid_backend(e->backend)) rc = EE_D2_ERR_JSON_SYNTAX;
      seen_mask |= 2u;
    } else if (strcmp(key, "artifact_relpath") == 0) {
      rc = llb_ee_j_parse_string(c, e->artifact_relpath, sizeof e->artifact_relpath);
      if (rc == EE_D2_OK && !llb_ee_d2_valid_relpath_syntax(e->artifact_relpath)) {
        rc = EE_D2_ERR_PATH_TRAVERSAL;
      }
      seen_mask |= 4u;
    } else if (strcmp(key, "sha256") == 0) {
      rc = llb_ee_j_parse_string(c, e->sha256, sizeof e->sha256);
      if (rc == EE_D2_ERR_LIMIT || (rc == EE_D2_OK && !llb_ee_is_lower_hex64(e->sha256))) {
        rc = EE_D2_ERR_BAD_HASH_FMT;
      }
      seen_mask |= 8u;
    } else if (strcmp(key, "entry_point") == 0) {
      rc = llb_ee_j_parse_string(c, e->entry_point, sizeof e->entry_point);
      if (rc == EE_D2_OK && !llb_ee_d2_valid_entry_point(e->entry_point)) rc = EE_D2_ERR_JSON_SYNTAX;
      seen_mask |= 16u;
    } else if (strcmp(key, "size_bytes") == 0) {
      rc = llb_ee_j_parse_uint64(c, &e->size_bytes);
      e->has_size_bytes = 1;
    } else if (strcmp(key, "format") == 0) {
      char fmt[32];
      rc = llb_ee_j_parse_string(c, fmt, sizeof fmt);
    } else {
      rc = llb_ee_j_skip_value(c, 3);
    }
    if (rc != EE_D2_OK) break;

    llb_ee_j_ws(c);
    if (c->pos >= c->len) { rc = EE_D2_ERR_JSON_SYNTAX; break; }
    if (c->src[c->pos] == '}') { c->pos++; break; }
    if (c->src[c->pos] != ',') { rc = EE_D2_ERR_JSON_SYNTAX; break; }
    c->pos++;
  }

  free(ks);
  if (rc != EE_D2_OK) return rc;
  if (seen_mask != 31u) return EE_D2_ERR_MISSING_FIELD;
  return EE_D2_OK;
}

static inline int llb_ee_d2_resolve_manifest_dir(const char* manifest_path,
                                                 char* out_root,
                                                 size_t out_cap) {
  if (!manifest_path || !manifest_path[0] || !out_root || out_cap == 0u) {
    return EE_D2_ERR_INVALID_ARG;
  }
  const char* slash = strrchr(manifest_path, '/');
#if defined(_WIN32)
  const char* bslash = strrchr(manifest_path, '\\');
  if (bslash && (!slash || bslash > slash)) slash = bslash;
#endif
  char dir[LLB_EE_D2_MAX_PATH];
  if (!slash) {
    snprintf(dir, sizeof dir, ".");
  } else if (slash == manifest_path) {
    snprintf(dir, sizeof dir, "/");
  } else {
    size_t dlen = (size_t)(slash - manifest_path);
    if (dlen >= sizeof dir) return EE_D2_ERR_LIMIT;
    memcpy(dir, manifest_path, dlen);
    dir[dlen] = '\0';
  }
#if !defined(_WIN32)
  char resolved[PATH_MAX];
  if (!realpath(dir, resolved)) return EE_D2_ERR_IO;
  size_t rlen = strlen(resolved);
  if (rlen + 1u > out_cap) return EE_D2_ERR_LIMIT;
  memcpy(out_root, resolved, rlen + 1u);
  return EE_D2_OK;
#else
  char resolved[LLB_EE_D2_MAX_PATH];
  if (!_fullpath(resolved, dir, sizeof resolved)) return EE_D2_ERR_IO;
  for (size_t i = 0; resolved[i]; i++) {
    if (resolved[i] == '\\') resolved[i] = '/';
  }
  size_t rlen = strlen(resolved);
  while (rlen > 1u && resolved[rlen - 1u] == '/') resolved[--rlen] = '\0';
  if (rlen + 1u > out_cap) return EE_D2_ERR_LIMIT;
  memcpy(out_root, resolved, rlen + 1u);
  return EE_D2_OK;
#endif
}

/* ---- Public Lifecycle & Dispatch API --------------------------------------- */
static inline void llb_ee_d2_init(LlbEeDispatchV2* d2) {
  if (!d2) return;
  memset(d2, 0, sizeof *d2);
  d2->last_status = EE_D2_FALLBACK_BASELINE;
  snprintf(d2->last_reason, sizeof d2->last_reason, "uninitialized");
}

static inline void llb_ee_d2_close_handles(LlbEeDispatchV2* d2) {
  if (!d2 || !d2->entries) return;
  for (size_t i = 0; i < d2->entry_count; i++) {
#if !defined(_WIN32)
    if (d2->entries[i].dl_handle) {
      dlclose(d2->entries[i].dl_handle);
      d2->entries[i].dl_handle = NULL;
    }
#else
    d2->entries[i].dl_handle = NULL;
#endif
    d2->entries[i].dl_fn = NULL;
  }
}

static inline void llb_ee_d2_destroy(LlbEeDispatchV2* d2) {
  if (!d2) return;
  llb_ee_d2_atomic_store_int(&d2->active_is_candidate, 0);
  llb_ee_d2_close_handles(d2);
  free(d2->entries);
  d2->entries = NULL;
  d2->entry_count = 0u;
}

static inline const LlbEeDispatchV2Entry* llb_ee_d2_find_entry_const(const LlbEeDispatchV2* d2,
                                                                     const char* slot_key) {
  if (!d2 || !slot_key || !slot_key[0] || !d2->entries) return NULL;
  for (size_t i = 0; i < d2->entry_count; i++) {
    if (strcmp(d2->entries[i].slot_key, slot_key) == 0) return &d2->entries[i];
  }
  return NULL;
}

static inline LlbEeDispatchV2Entry* llb_ee_d2_find_entry(LlbEeDispatchV2* d2,
                                                         const char* slot_key) {
  if (!d2 || !slot_key || !slot_key[0] || !d2->entries) return NULL;
  for (size_t i = 0; i < d2->entry_count; i++) {
    if (strcmp(d2->entries[i].slot_key, slot_key) == 0) return &d2->entries[i];
  }
  return NULL;
}

static inline const char* llb_ee_d2_slot_entry_point(const LlbEeDispatchV2* d2,
                                                     const char* slot_key) {
  if (!d2 || !llb_ee_d2_atomic_load_int(&d2->active_is_candidate)) return NULL;
  const LlbEeDispatchV2Entry* e = llb_ee_d2_find_entry_const(d2, slot_key);
  if (!e || !e->entry_point[0]) return NULL;
  return e->entry_point;
}

/* Loads and cryptographically validates `ee.dispatch_table.v2` manifest.
 * If `manifest_path == NULL`, reads `getenv("LLB_EE_DISPATCH_TABLE")`.
 * Always initializes `d2` fresh; callers must call `llb_ee_d2_destroy(d2)` when done.
 * Returns EE_D2_OK (0) when candidate is verified & active, EE_D2_FALLBACK_BASELINE (1)
 * when unset or gate_selected=="baseline", or negative EE_D2_ERR_* (always fails closed). */
static inline int llb_ee_d2_load(LlbEeDispatchV2* d2, const char* manifest_path) {
  if (!d2) return EE_D2_ERR_INVALID_ARG;
  llb_ee_d2_init(d2);

  if (!manifest_path) manifest_path = getenv(LLB_EE_D2_ENV_VAR);
  if (!manifest_path || !manifest_path[0]) {
    llb_ee_d2_set_status(d2, EE_D2_FALLBACK_BASELINE, "dispatch_table_unset");
    return EE_D2_FALLBACK_BASELINE;
  }

#if !defined(_WIN32)
  {
    struct stat mst;
    if (lstat(manifest_path, &mst) != 0) {
      int mrc = (errno == ELOOP) ? EE_D2_ERR_PATH_TRAVERSAL : EE_D2_ERR_IO;
      llb_ee_d2_set_status(d2, mrc,
        mrc == EE_D2_ERR_PATH_TRAVERSAL ? "manifest_symlink_rejected" : "manifest_stat_failed");
      return mrc;
    }
    if (S_ISLNK(mst.st_mode)) {
      llb_ee_d2_set_status(d2, EE_D2_ERR_PATH_TRAVERSAL, "manifest_symlink_rejected");
      return EE_D2_ERR_PATH_TRAVERSAL;
    }
    if (!S_ISREG(mst.st_mode)) {
      llb_ee_d2_set_status(d2, EE_D2_ERR_IO, "manifest_not_regular_file");
      return EE_D2_ERR_IO;
    }
  }
#endif

  int rc = llb_ee_d2_resolve_manifest_dir(manifest_path, d2->bundle_root, sizeof d2->bundle_root);
  if (rc != EE_D2_OK) {
    llb_ee_d2_set_status(d2, rc, "manifest_dir_resolve_failed");
    return rc;
  }

  uint8_t* raw = NULL;
  size_t raw_len = 0u;
  rc = llb_ee_d2_read_reg_file(manifest_path, LLB_EE_D2_MAX_MANIFEST_BYTES, &raw, &raw_len);
  if (rc != EE_D2_OK) {
    llb_ee_d2_set_status(d2, rc,
      rc == EE_D2_ERR_PATH_TRAVERSAL ? "manifest_symlink_rejected" : "manifest_read_failed");
    return rc;
  }
  if (raw_len == 0u || memchr(raw, '\0', raw_len) != NULL) {
    free(raw);
    llb_ee_d2_set_status(d2, EE_D2_ERR_JSON_SYNTAX, "manifest_empty_or_nul");
    return EE_D2_ERR_JSON_SYNTAX;
  }

  LlbEeJsonCur cur;
  cur.src = (const char*)raw;
  cur.len = raw_len;
  cur.pos = 0u;

  LlbEeKeySet* root_ks = (LlbEeKeySet*)calloc(1u, sizeof *root_ks);
  LlbEeDispatchV2Entry* entries = (LlbEeDispatchV2Entry*)calloc(LLB_EE_D2_MAX_ENTRIES, sizeof *entries);
  if (!root_ks || !entries) {
    free(root_ks);
    free(entries);
    free(raw);
    llb_ee_d2_set_status(d2, EE_D2_ERR_IO, "oom");
    return EE_D2_ERR_IO;
  }

  char schema[64];
  schema[0] = '\0';
  size_t n_entries = 0u;
  unsigned seen_mask = 0u; /* bit0:schema, 1:lean, 2:decision, 3:evidence, 4:gate, 5:entries */
  const char* fail_reason = "json_parse_failed";

  llb_ee_j_ws(&cur);
  if (cur.pos >= cur.len || cur.src[cur.pos] != '{') {
    rc = EE_D2_ERR_JSON_SYNTAX;
    fail_reason = "root_not_object";
  } else {
    cur.pos++;
    llb_ee_j_ws(&cur);
    if (cur.pos < cur.len && cur.src[cur.pos] == '}') {
      cur.pos++;
      rc = EE_D2_ERR_MISSING_FIELD;
      fail_reason = "empty_root_object";
    } else {
      for (;;) {
        char key[128];
        rc = llb_ee_j_parse_string(&cur, key, sizeof key);
        if (rc != EE_D2_OK) { fail_reason = "bad_root_key"; break; }
        rc = llb_ee_keyset_add(root_ks, key);
        if (rc != EE_D2_OK) { fail_reason = "duplicate_root_key"; break; }
        llb_ee_j_ws(&cur);
        if (cur.pos >= cur.len || cur.src[cur.pos] != ':') {
          rc = EE_D2_ERR_JSON_SYNTAX;
          fail_reason = "expected_colon";
          break;
        }
        cur.pos++;

        if (strcmp(key, "schema_version") == 0) {
          rc = llb_ee_j_parse_string(&cur, schema, sizeof schema);
          if (rc == EE_D2_ERR_LIMIT || (rc == EE_D2_OK && strcmp(schema, LLB_EE_D2_SCHEMA_VERSION) != 0)) {
            rc = EE_D2_ERR_BAD_SCHEMA;
            fail_reason = "bad_schema_version";
          }
          seen_mask |= 1u;
        } else if (strcmp(key, "lean_proof_hash") == 0) {
          rc = llb_ee_j_parse_string(&cur, d2->lean_proof_hash, sizeof d2->lean_proof_hash);
          if (rc == EE_D2_ERR_LIMIT || (rc == EE_D2_OK && !llb_ee_is_lower_hex64(d2->lean_proof_hash))) {
            rc = EE_D2_ERR_BAD_HASH_FMT;
            fail_reason = "bad_lean_proof_hash";
          }
          seen_mask |= 2u;
        } else if (strcmp(key, "decision_receipt_sha256") == 0) {
          rc = llb_ee_j_parse_string(&cur, d2->decision_receipt_sha256, sizeof d2->decision_receipt_sha256);
          if (rc == EE_D2_ERR_LIMIT || (rc == EE_D2_OK && !llb_ee_is_lower_hex64(d2->decision_receipt_sha256))) {
            rc = EE_D2_ERR_BAD_HASH_FMT;
            fail_reason = "bad_decision_receipt_sha256";
          }
          seen_mask |= 4u;
        } else if (strcmp(key, "evidence_verdict") == 0) {
          rc = llb_ee_j_parse_string(&cur, d2->evidence_verdict, sizeof d2->evidence_verdict);
          if (rc == EE_D2_ERR_LIMIT) {
            rc = EE_D2_ERR_EVIDENCE_REJECTED;
            fail_reason = "evidence_verdict_rejected";
          }
          seen_mask |= 8u;
        } else if (strcmp(key, "gate_selected") == 0) {
          rc = llb_ee_j_parse_string(&cur, d2->gate_selected, sizeof d2->gate_selected);
          if (rc == EE_D2_ERR_LIMIT ||
              (rc == EE_D2_OK &&
               strcmp(d2->gate_selected, "candidate") != 0 &&
               strcmp(d2->gate_selected, "baseline") != 0)) {
            rc = EE_D2_ERR_BAD_GATE;
            fail_reason = "bad_gate_selected";
          }
          seen_mask |= 16u;
        } else if (strcmp(key, "entries") == 0) {
          llb_ee_j_ws(&cur);
          if (cur.pos >= cur.len || cur.src[cur.pos] != '[') {
            rc = EE_D2_ERR_JSON_SYNTAX;
            fail_reason = "entries_not_array";
          } else {
            cur.pos++;
            llb_ee_j_ws(&cur);
            if (cur.pos < cur.len && cur.src[cur.pos] == ']') {
              cur.pos++;
            } else {
              for (;;) {
                if (n_entries >= LLB_EE_D2_MAX_ENTRIES) {
                  rc = EE_D2_ERR_LIMIT;
                  fail_reason = "too_many_entries";
                  break;
                }
                rc = llb_ee_j_parse_entry(&cur, &entries[n_entries]);
                if (rc != EE_D2_OK) {
                  fail_reason = (rc == EE_D2_ERR_PATH_TRAVERSAL) ? "artifact_path_traversal"
                              : (rc == EE_D2_ERR_BAD_HASH_FMT)   ? "bad_entry_sha256"
                              : (rc == EE_D2_ERR_DUPLICATE_KEY)  ? "duplicate_entry_key"
                              : (rc == EE_D2_ERR_MISSING_FIELD)  ? "missing_entry_field"
                                                                 : "invalid_entry";
                  break;
                }
                for (size_t j = 0; j < n_entries; j++) {
                  if (strcmp(entries[j].slot_key, entries[n_entries].slot_key) == 0) {
                    rc = EE_D2_ERR_DUPLICATE_KEY;
                    fail_reason = "duplicate_slot_key";
                    break;
                  }
                }
                if (rc != EE_D2_OK) break;
                n_entries++;
                llb_ee_j_ws(&cur);
                if (cur.pos >= cur.len) {
                  rc = EE_D2_ERR_JSON_SYNTAX;
                  fail_reason = "unterminated_entries";
                  break;
                }
                if (cur.src[cur.pos] == ']') { cur.pos++; break; }
                if (cur.src[cur.pos] != ',') {
                  rc = EE_D2_ERR_JSON_SYNTAX;
                  fail_reason = "expected_entries_comma";
                  break;
                }
                cur.pos++;
              }
            }
          }
          seen_mask |= 32u;
        } else if (strcmp(key, "evidence_card_sha256") == 0) {
          char card_sha[65];
          rc = llb_ee_j_parse_string(&cur, card_sha, sizeof card_sha);
          if (rc == EE_D2_ERR_LIMIT || (rc == EE_D2_OK && !llb_ee_is_lower_hex64(card_sha))) {
            rc = EE_D2_ERR_BAD_HASH_FMT;
            fail_reason = "bad_evidence_card_sha256";
          }
        } else if (strcmp(key, "theorem_count") == 0) {
          uint64_t tc = 0u;
          rc = llb_ee_j_parse_uint64(&cur, &tc);
          if (rc != EE_D2_OK) fail_reason = "bad_theorem_count";
        } else if (strcmp(key, "bundle_id") == 0) {
          char bid[129];
          rc = llb_ee_j_parse_string(&cur, bid, sizeof bid);
          if (rc != EE_D2_OK) fail_reason = "bad_bundle_id";
        } else {
          rc = llb_ee_j_skip_value(&cur, 1);
          if (rc != EE_D2_OK) fail_reason = "invalid_extra_field";
        }
        if (rc != EE_D2_OK) break;

        llb_ee_j_ws(&cur);
        if (cur.pos >= cur.len) {
          rc = EE_D2_ERR_JSON_SYNTAX;
          fail_reason = "unterminated_root";
          break;
        }
        if (cur.src[cur.pos] == '}') { cur.pos++; break; }
        if (cur.src[cur.pos] != ',') {
          rc = EE_D2_ERR_JSON_SYNTAX;
          fail_reason = "expected_root_comma";
          break;
        }
        cur.pos++;
      }
    }
  }

  if (rc == EE_D2_OK) {
    llb_ee_j_ws(&cur);
    if (cur.pos != cur.len) {
      rc = EE_D2_ERR_JSON_SYNTAX;
      fail_reason = "trailing_json_bytes";
    }
  }

  free(root_ks);
  free(raw);
  if (rc == EE_D2_OK && seen_mask != 63u) {
    rc = EE_D2_ERR_MISSING_FIELD;
    fail_reason = "missing_required_root_field";
  }
  if (rc == EE_D2_OK && strcmp(d2->evidence_verdict, "pass") != 0) {
    rc = EE_D2_ERR_EVIDENCE_REJECTED;
    fail_reason = "evidence_verdict_not_pass";
  }

  /* Verify every entry's path containment and exact on-disk SHA-256. */
  if (rc == EE_D2_OK) {
    for (size_t i = 0; i < n_entries; i++) {
      char resolved[LLB_EE_D2_MAX_PATH];
      rc = llb_ee_d2_verify_entry_on_disk(d2->bundle_root, &entries[i], resolved, sizeof resolved);
      if (rc != EE_D2_OK) {
        fail_reason = (rc == EE_D2_ERR_PATH_TRAVERSAL) ? "artifact_path_traversal"
                    : (rc == EE_D2_ERR_HASH_MISMATCH)  ? "artifact_sha256_mismatch"
                                                       : "artifact_io_error";
        break;
      }
    }
  }

  if (rc != EE_D2_OK) {
    free(entries);
    llb_ee_d2_atomic_store_int(&d2->active_is_candidate, 0);
    llb_ee_d2_set_status(d2, rc, fail_reason);
    return rc;
  }

  if (strcmp(d2->gate_selected, "baseline") == 0) {
    free(entries);
    llb_ee_d2_atomic_store_int(&d2->active_is_candidate, 0);
    llb_ee_d2_set_status(d2, EE_D2_FALLBACK_BASELINE, "gate_selected_baseline");
    return EE_D2_FALLBACK_BASELINE;
  }

  if (n_entries > 0u) {
    LlbEeDispatchV2Entry* compact = (LlbEeDispatchV2Entry*)calloc(n_entries, sizeof *compact);
    if (!compact) {
      free(entries);
      llb_ee_d2_atomic_store_int(&d2->active_is_candidate, 0);
      llb_ee_d2_set_status(d2, EE_D2_ERR_IO, "oom");
      return EE_D2_ERR_IO;
    }
    memcpy(compact, entries, n_entries * sizeof *compact);
    free(entries);
    d2->entries = compact;
    d2->entry_count = n_entries;
  } else {
    free(entries);
    d2->entries = NULL;
    d2->entry_count = 0u;
  }

  llb_ee_d2_atomic_store_int(&d2->active_is_candidate, 1);
  llb_ee_d2_set_status(d2, EE_D2_OK, "candidate_active");
  return EE_D2_OK;
}

/* Resolves verified candidate artifact path (e.g. CUDA .cuh overlay) for `slot_key`.
 * Re-verifies path containment + on-disk SHA-256 to eliminate TOCTOU drift.
 * Returns 1 and populates `out_path` iff candidate is active & verified; else 0 (use baseline). */
static inline int llb_ee_d2_resolve_overlay(const LlbEeDispatchV2* d2,
                                            const char* slot_key,
                                            char* out_path,
                                            size_t cap) {
  if (out_path && cap > 0u) out_path[0] = '\0';
  if (!d2 || !slot_key || !out_path || cap == 0u) return 0;
  if (!llb_ee_d2_atomic_load_int(&d2->active_is_candidate)) return 0;

  const LlbEeDispatchV2Entry* e = llb_ee_d2_find_entry_const(d2, slot_key);
  if (!e) return 0;

  char resolved[LLB_EE_D2_MAX_PATH];
  if (llb_ee_d2_verify_entry_on_disk(d2->bundle_root, e, resolved, sizeof resolved) != EE_D2_OK) {
    return 0;
  }
  size_t rlen = strlen(resolved);
  if (rlen + 1u > cap) return 0;
  memcpy(out_path, resolved, rlen + 1u);
  return 1;
}

/* Internal fail-closed verified slot reader (zero TOCTOU):
 * resolves `slot_key` inside `bundle_root`, reads the regular file once with
 * O_NONBLOCK|O_NOFOLLOW (<= LLB_EE_D2_MAX_ARTIFACT_BYTES), verifies optional
 * `size_bytes` and exact FIPS-180-4 SHA-256 over the returned buffer.
 * When `add_nul_terminator != 0`, allocates `nbytes + 1` and appends '\0'
 * while preserving exact byte count in `*out_len`. */
static inline int llb_ee_d2_read_verified_slot(const LlbEeDispatchV2* d2,
                                               const char* slot_key,
                                               int add_nul_terminator,
                                               uint8_t** out_bytes,
                                               size_t* out_len) {
  if (out_bytes) *out_bytes = NULL;
  if (out_len) *out_len = 0u;
  if (!d2 || !slot_key || !slot_key[0] || !out_bytes || !out_len) return 0;
  if (!llb_ee_d2_atomic_load_int(&d2->active_is_candidate)) return 0;

  const LlbEeDispatchV2Entry* e = llb_ee_d2_find_entry_const(d2, slot_key);
  if (!e) return 0;

  char resolved[LLB_EE_D2_MAX_PATH];
  if (llb_ee_d2_resolve_artifact_path(d2->bundle_root, e->artifact_relpath,
                                      resolved, sizeof resolved) != EE_D2_OK) {
    return 0;
  }

  uint8_t* bytes = NULL;
  size_t nbytes = 0u;
  if (llb_ee_d2_read_reg_file(resolved, LLB_EE_D2_MAX_ARTIFACT_BYTES, &bytes, &nbytes) != EE_D2_OK) {
    return 0;
  }
  if (e->has_size_bytes && (uint64_t)nbytes != e->size_bytes) {
    free(bytes);
    return 0;
  }

  char actual_hex[65];
  llb_ee_sha256_hex(bytes, nbytes, actual_hex);
  if (!llb_ee_ct_eq_hex64(actual_hex, e->sha256)) {
    free(bytes);
    return 0;
  }

  if (add_nul_terminator) {
    uint8_t* grown = (uint8_t*)realloc(bytes, nbytes + 1u);
    if (!grown) {
      free(bytes);
      return 0;
    }
    grown[nbytes] = '\0';
    bytes = grown;
  }

  *out_bytes = bytes;
  *out_len = nbytes;
  return 1;
}

/* Loads verified SPIR-V override words for `slot_key`.
 * Reads file once into memory, verifies 4-byte alignment, SPIR-V magic 0x07230203,
 * optional `size_bytes`, and exact SHA-256 over the returned buffer (zero TOCTOU).
 * Returns 1 with heap-allocated `*out_words` (caller frees with `free()`) on verified override;
 * returns 0 with `*out_words = NULL, *out_word_count = 0` otherwise (caller uses stock SPV). */
static inline int llb_ee_d2_load_spv(const LlbEeDispatchV2* d2,
                                     const char* slot_key,
                                     uint32_t** out_words,
                                     size_t* out_word_count) {
  if (out_words) *out_words = NULL;
  if (out_word_count) *out_word_count = 0u;
  if (!d2 || !slot_key || !out_words || !out_word_count) return 0;

  uint8_t* bytes = NULL;
  size_t nbytes = 0u;
  if (!llb_ee_d2_read_verified_slot(d2, slot_key, 0, &bytes, &nbytes)) return 0;

  if (nbytes < LLB_EE_D2_SPV_MIN_BYTES || (nbytes & 3u) != 0u) {
    free(bytes);
    return 0;
  }

  uint32_t magic = ((uint32_t)bytes[0]) |
                   ((uint32_t)bytes[1] << 8) |
                   ((uint32_t)bytes[2] << 16) |
                   ((uint32_t)bytes[3] << 24);
  if (magic != LLB_EE_D2_SPV_MAGIC) {
    free(bytes);
    return 0;
  }

  size_t nwords = nbytes / 4u;
  uint32_t* words = (uint32_t*)malloc(nwords * sizeof(uint32_t));
  if (!words) {
    free(bytes);
    return 0;
  }
  for (size_t i = 0; i < nwords; i++) {
    words[i] = ((uint32_t)bytes[i * 4u]) |
               ((uint32_t)bytes[i * 4u + 1u] << 8) |
               ((uint32_t)bytes[i * 4u + 2u] << 16) |
               ((uint32_t)bytes[i * 4u + 3u] << 24);
  }
  free(bytes);

  *out_words = words;
  *out_word_count = nwords;
  return 1;
}

/* Strict RFC 3629 UTF-8 validator requiring non-empty input and zero embedded NUL bytes. */
static inline int llb_ee_d2_valid_utf8_no_nul(const uint8_t* data, size_t len) {
  if (!data || len == 0u) return 0;
  size_t i = 0u;
  while (i < len) {
    uint8_t b0 = data[i];
    if (b0 == 0x00u) return 0;
    if (b0 <= 0x7fu) {
      i += 1u;
    } else if (b0 >= 0xc2u && b0 <= 0xdfu) {
      if (len - i < 2u) return 0;
      uint8_t b1 = data[i + 1u];
      if (b1 < 0x80u || b1 > 0xbfu) return 0;
      i += 2u;
    } else if (b0 >= 0xe0u && b0 <= 0xefu) {
      if (len - i < 3u) return 0;
      uint8_t b1 = data[i + 1u];
      uint8_t b2 = data[i + 2u];
      uint8_t b1_lo = (b0 == 0xe0u) ? 0xa0u : 0x80u;
      uint8_t b1_hi = (b0 == 0xedu) ? 0x9fu : 0xbfu;
      if (b1 < b1_lo || b1 > b1_hi || b2 < 0x80u || b2 > 0xbfu) return 0;
      i += 3u;
    } else if (b0 >= 0xf0u && b0 <= 0xf4u) {
      if (len - i < 4u) return 0;
      uint8_t b1 = data[i + 1u];
      uint8_t b2 = data[i + 2u];
      uint8_t b3 = data[i + 3u];
      uint8_t b1_lo = (b0 == 0xf0u) ? 0x90u : 0x80u;
      uint8_t b1_hi = (b0 == 0xf4u) ? 0x8fu : 0xbfu;
      if (b1 < b1_lo || b1 > b1_hi || b2 < 0x80u || b2 > 0xbfu || b3 < 0x80u || b3 > 0xbfu) {
        return 0;
      }
      i += 4u;
    } else {
      return 0;
    }
  }
  return 1;
}

/* Loads verified Apple Metal `.metallib` bytes for `slot_key`.
 * Validates bundle-root containment, O_NONBLOCK|O_NOFOLLOW regular file
 * (<= LLB_EE_D2_MAX_ARTIFACT_BYTES), exact SHA-256, minimum 16-byte MetalLib header,
 * and 4-byte `"MTLB"` magic (zero TOCTOU).
 * Returns 1 with heap-allocated `*out_bytes` (caller frees with `free()`) and `*out_size`
 * on verified override; returns 0 with `*out_bytes = NULL, *out_size = 0` otherwise. */
static inline int llb_ee_d2_load_metallib(const LlbEeDispatchV2* d2,
                                          const char* slot_key,
                                          uint8_t** out_bytes,
                                          size_t* out_size) {
  if (out_bytes) *out_bytes = NULL;
  if (out_size) *out_size = 0u;
  if (!d2 || !slot_key || !out_bytes || !out_size) return 0;

  uint8_t* bytes = NULL;
  size_t nbytes = 0u;
  if (!llb_ee_d2_read_verified_slot(d2, slot_key, 0, &bytes, &nbytes)) return 0;
  if (nbytes < LLB_EE_D2_METALLIB_MIN_BYTES ||
      bytes[0] != (uint8_t)LLB_EE_D2_METALLIB_MAGIC_0 ||
      bytes[1] != (uint8_t)LLB_EE_D2_METALLIB_MAGIC_1 ||
      bytes[2] != (uint8_t)LLB_EE_D2_METALLIB_MAGIC_2 ||
      bytes[3] != (uint8_t)LLB_EE_D2_METALLIB_MAGIC_3) {
    free(bytes);
    return 0;
  }

  *out_bytes = bytes;
  *out_size = nbytes;
  return 1;
}

/* Loads verified AMD HIP `.hsaco` ELF64 AMDGPU code object bytes for `slot_key`.
 * Validates bundle-root containment, O_NONBLOCK|O_NOFOLLOW regular file
 * (<= LLB_EE_D2_MAX_ARTIFACT_BYTES), exact SHA-256, >= 64-byte ELF64 header,
 * ELF magic (`0x7f 'E' 'L' 'F'`), ELFCLASS64 (2), ELFDATA2LSB (1), and
 * `e_machine == EM_AMDGPU (224)` (zero TOCTOU).
 * Returns 1 with heap-allocated `*out_bytes` (caller frees with `free()`) and `*out_size`
 * on verified override; returns 0 with `*out_bytes = NULL, *out_size = 0` otherwise. */
static inline int llb_ee_d2_load_hsaco(const LlbEeDispatchV2* d2,
                                       const char* slot_key,
                                       uint8_t** out_bytes,
                                       size_t* out_size) {
  if (out_bytes) *out_bytes = NULL;
  if (out_size) *out_size = 0u;
  if (!d2 || !slot_key || !out_bytes || !out_size) return 0;

  uint8_t* bytes = NULL;
  size_t nbytes = 0u;
  if (!llb_ee_d2_read_verified_slot(d2, slot_key, 0, &bytes, &nbytes)) return 0;
  uint16_t e_machine = (nbytes >= LLB_EE_D2_HSACO_MIN_BYTES)
    ? (uint16_t)((uint16_t)bytes[18] | ((uint16_t)bytes[19] << 8))
    : 0u;
  if (nbytes < LLB_EE_D2_HSACO_MIN_BYTES ||
      bytes[0] != (uint8_t)LLB_EE_D2_ELF_MAGIC_0 ||
      bytes[1] != (uint8_t)LLB_EE_D2_ELF_MAGIC_1 ||
      bytes[2] != (uint8_t)LLB_EE_D2_ELF_MAGIC_2 ||
      bytes[3] != (uint8_t)LLB_EE_D2_ELF_MAGIC_3 ||
      bytes[4] != (uint8_t)LLB_EE_D2_ELFCLASS64 ||
      bytes[5] != (uint8_t)LLB_EE_D2_ELFDATA2LSB ||
      e_machine != (uint16_t)LLB_EE_D2_EM_AMDGPU) {
    free(bytes);
    return 0;
  }

  *out_bytes = bytes;
  *out_size = nbytes;
  return 1;
}

/* Loads verified WebGPU `.wgsl` UTF-8 shader source for `slot_key`.
 * Validates bundle-root containment, O_NONBLOCK|O_NOFOLLOW regular file
 * (<= LLB_EE_D2_MAX_ARTIFACT_BYTES), exact SHA-256, non-empty strict RFC 3629 UTF-8,
 * and zero embedded NUL bytes (zero TOCTOU). `*out_src` is NUL-terminated at `[*out_len]`.
 * Returns 1 with heap-allocated `*out_src` (caller frees with `free()`) and `*out_len`
 * on verified override; returns 0 with `*out_src = NULL, *out_len = 0` otherwise. */
static inline int llb_ee_d2_load_wgsl(const LlbEeDispatchV2* d2,
                                      const char* slot_key,
                                      char** out_src,
                                      size_t* out_len) {
  if (out_src) *out_src = NULL;
  if (out_len) *out_len = 0u;
  if (!d2 || !slot_key || !out_src || !out_len) return 0;

  uint8_t* bytes = NULL;
  size_t nbytes = 0u;
  if (!llb_ee_d2_read_verified_slot(d2, slot_key, 1, &bytes, &nbytes)) return 0;
  if (!llb_ee_d2_valid_utf8_no_nul(bytes, nbytes)) {
    free(bytes);
    return 0;
  }

  *out_src = (char*)bytes;
  *out_len = nbytes;
  return 1;
}

static inline int llb_ee_d2_is_vision_slot(const char* slot_key) {
  if (!slot_key) return 0;
  return strcmp(slot_key, LLB_EE_D2_VISION_SLOT_CONV2D_TC) == 0 ||
         strcmp(slot_key, LLB_EE_D2_VISION_SLOT_FA2) == 0 ||
         strcmp(slot_key, LLB_EE_D2_VISION_SLOT_GEMM_W4A8) == 0 ||
         strcmp(slot_key, LLB_EE_D2_VISION_SLOT_SAM3_ROI) == 0;
}

/* Resolves a verified Vision perception override slot (`ec_conv2d_tc`, `ec_fa2`,
 * `ec_gemm_w4a8`, `ec_sam3_roi`) cleanly through the manifest & on-disk SHA-256 gate.
 * Rejects any unrecognized slot key fail-closed. Re-verifies bundle-root containment,
 * O_NONBLOCK|O_NOFOLLOW regular-file check, optional `size_bytes`, and FIPS-180-4 SHA-256.
 * Returns 1 and populates `out_path` iff candidate is active & verified; else 0. */
static inline int llb_ee_d2_resolve_vision_slot(const LlbEeDispatchV2* d2,
                                                const char* slot_key,
                                                char* out_path,
                                                size_t cap) {
  if (out_path && cap > 0u) out_path[0] = '\0';
  if (!llb_ee_d2_is_vision_slot(slot_key)) return 0;
  return llb_ee_d2_resolve_overlay(d2, slot_key, out_path, cap);
}

/* Executes verified candidate `.so` symbol via dlopen(RTLD_NOW|RTLD_LOCAL) + dlsym,
 * or falls back seamlessly to `baseline_fn(ctx)`.
 * If candidate returns non-zero OR `post_check(ctx)` returns non-zero:
 *   atomically flips `active_is_candidate = 0`, increments `rollback_count`,
 *   closes open candidate handles, and replays `baseline_fn(ctx)` (`baseline_calls++`). */
static inline int llb_ee_d2_exec_dl(LlbEeDispatchV2* d2,
                                    const char* slot_key,
                                    LlbEeKernelFn baseline_fn,
                                    LlbEePostCheckFn post_check,
                                    void* ctx) {
  if (!d2 || !baseline_fn) return EE_D2_ERR_INVALID_ARG;

  if (!llb_ee_d2_atomic_load_int(&d2->active_is_candidate) || !slot_key || !slot_key[0]) {
    d2->baseline_calls++;
    return baseline_fn(ctx);
  }

#if defined(_WIN32)
  d2->baseline_calls++;
  return baseline_fn(ctx);
#else
  LlbEeDispatchV2Entry* e = llb_ee_d2_find_entry(d2, slot_key);
  if (!e || !e->entry_point[0]) {
    d2->baseline_calls++;
    return baseline_fn(ctx);
  }

  if (!e->dl_handle) {
    char resolved[LLB_EE_D2_MAX_PATH];
    int vrc = llb_ee_d2_verify_entry_on_disk(d2->bundle_root, e, resolved, sizeof resolved);
    if (vrc != EE_D2_OK) {
      llb_ee_d2_atomic_store_int(&d2->active_is_candidate, 0);
      llb_ee_d2_set_status(d2, vrc,
        vrc == EE_D2_ERR_HASH_MISMATCH ? "dl_reverify_sha256_mismatch" : "dl_reverify_failed");
      llb_ee_d2_close_handles(d2);
      d2->baseline_calls++;
      return baseline_fn(ctx);
    }
    void* handle = dlopen(resolved, RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
      llb_ee_d2_atomic_store_int(&d2->active_is_candidate, 0);
      llb_ee_d2_set_status(d2, EE_D2_ERR_DLOPEN, "dlopen_failed");
      llb_ee_d2_close_handles(d2);
      d2->baseline_calls++;
      return baseline_fn(ctx);
    }
    (void)dlerror();
    void* sym = dlsym(handle, e->entry_point);
    const char* dl_err = dlerror();
    if (!sym || dl_err != NULL) {
      dlclose(handle);
      llb_ee_d2_atomic_store_int(&d2->active_is_candidate, 0);
      llb_ee_d2_set_status(d2, EE_D2_ERR_DLSYM, "dlsym_failed");
      llb_ee_d2_close_handles(d2);
      d2->baseline_calls++;
      return baseline_fn(ctx);
    }
    LlbEeKernelFn fn = NULL;
    memcpy(&fn, &sym, sizeof fn);
    e->dl_handle = handle;
    e->dl_fn = fn;
  }

  d2->candidate_calls++;
  int cand_rc = e->dl_fn(ctx);
  int post_rc = (cand_rc == 0 && post_check != NULL) ? post_check(ctx) : 0;
  if (cand_rc != 0 || post_rc != 0) {
    llb_ee_d2_atomic_store_int(&d2->active_is_candidate, 0);
    d2->rollback_count++;
    llb_ee_d2_set_status(d2, EE_D2_ERR_ROLLED_BACK,
      cand_rc != 0 ? "candidate_failed_rollback" : "post_check_failed_rollback");
    llb_ee_d2_close_handles(d2);
    d2->baseline_calls++;
    return baseline_fn(ctx);
  }
  return 0;
#endif
}

#ifdef __cplusplus
}
#endif

#endif /* LLB_EE_DISPATCH_V2_H */
