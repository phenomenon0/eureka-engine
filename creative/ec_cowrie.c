// ec_cowrie.c — Zero-Build-Dep Cowrie v1.3.1 Bridge for Eureka Creative Engine
// Pure portable C11 using dlopen("libcowrie_core.{so,dylib,dll}") resolved via
// COWRIE_LIB or $ORIGIN / @executable_path / GetModuleFileNameA (no dev paths).
// Real FIPS 180-4 SHA-256 fallback when libcowrie_core is absent (cowrie_enabled=false).

#ifdef __linux__
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#else
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#endif

#include "ec_cowrie.h"
#include "ec_json.h"

#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

// ===========================================================================
// 1. Exact libcowrie_core v1.3.1 C-ABI Function Pointers (include/cowrie.h)
// ===========================================================================
typedef struct {
  uint8_t *data;
  size_t   len;
  size_t   cap;
} cw_buf_t;

typedef struct CowrieStatePageHandle cw_sp_handle_t;
typedef struct CowrieWalHandle       cw_wal_handle_t;

typedef void           (*fn_buf_free_t)(cw_buf_t);
typedef const char    *(*fn_err_name_t)(int);
typedef uint8_t        (*fn_has_shani_t)(void);
typedef int            (*fn_sha256_hex_t)(const uint8_t *, size_t, char *);
typedef int            (*fn_model_fp_t)(const char *, char *);
typedef int            (*fn_encode_json_t)(const uint8_t *, size_t, uint8_t, uint8_t, cw_buf_t *);
typedef int            (*fn_decode_json_t)(const uint8_t *, size_t, cw_buf_t *);
typedef int            (*fn_frame_verify_t)(const uint8_t *, size_t, uint8_t *, uint8_t *, uint8_t *);
typedef int            (*fn_project_lens_t)(const uint8_t *, size_t, uint8_t, size_t, cw_buf_t *);
typedef int            (*fn_project_r2_compact_t)(const uint8_t *, size_t, cw_buf_t *);
typedef int            (*fn_alpha_handle_t)(const uint8_t *, char *);
typedef uint8_t        (*fn_propagate_auth_t)(uint8_t, const uint8_t *, size_t);
typedef uint8_t        (*fn_is_tainted_t)(uint8_t);
typedef int            (*fn_sp_save_ext_opts_t)(const char *, const char *, const char *, const char *, uint16_t, uint32_t, uint8_t, uint8_t, const uint8_t *, size_t, uint8_t);
typedef int            (*fn_sp_save_ext_t)(const char *, const char *, const char *, const char *, uint16_t, uint32_t, uint8_t, uint8_t, const uint8_t *, size_t);
typedef int            (*fn_sp_open_strict_t)(const char *, const char *, const char *, const char *, int, int, uint8_t, cw_sp_handle_t **);
typedef int            (*fn_sp_probe_header_t)(const char *, const char *, const char *, const char *, int, int, uint32_t *, uint64_t *);
typedef const uint8_t *(*fn_sp_data_t)(const cw_sp_handle_t *);
typedef size_t         (*fn_sp_len_t)(const cw_sp_handle_t *);
typedef uint32_t       (*fn_sp_ctx_tokens_t)(const cw_sp_handle_t *);
typedef uint8_t        (*fn_sp_hmac_verified_t)(const cw_sp_handle_t *);
typedef void           (*fn_sp_close_t)(cw_sp_handle_t *);

typedef int            (*fn_ed25519_pubkey_t)(const uint8_t *, uint8_t *);
typedef int            (*fn_canonical_args_hash_t)(const uint8_t *, size_t, uint8_t *);
typedef int            (*fn_session_taint_root_t)(const uint8_t *, size_t, uint8_t *, uint8_t *);
typedef int            (*fn_cap_v2_sign_t)(const uint8_t *, const uint8_t *, uint8_t, const uint8_t *, size_t, const uint8_t *, const uint8_t *, size_t, const uint8_t *, size_t, uint64_t, uint64_t, const uint8_t *, uint8_t *);
typedef int            (*fn_cap_v2_verify_t)(const uint8_t *, const uint8_t *, uint8_t, const uint8_t *, size_t, const uint8_t *, const uint8_t *, size_t, const uint8_t *, size_t, uint64_t, uint64_t, const uint8_t *, const uint8_t *, uint64_t, uint64_t);
typedef int            (*fn_lease_v1_sign_json_t)(const uint8_t *, const uint8_t *, const uint8_t *, size_t, cw_buf_t *);
typedef int            (*fn_lease_v1_verify_json_t)(const uint8_t *, const uint8_t *, const uint8_t *, size_t, const uint8_t *, size_t, uint64_t);
typedef int            (*fn_lease_check_path_t)(const uint8_t *, size_t, const uint8_t *, size_t, const uint8_t *, size_t, cw_buf_t *);

typedef int            (*fn_wal_open_t)(const char *, uint8_t, cw_wal_handle_t **);
typedef int            (*fn_wal_append_frame_t)(cw_wal_handle_t *, const uint8_t *, size_t, uint8_t, uint64_t *, uint8_t *);
typedef size_t         (*fn_wal_len_t)(const cw_wal_handle_t *);
typedef size_t         (*fn_wal_live_len_t)(const cw_wal_handle_t *);
typedef int            (*fn_wal_live_frame_at_t)(const cw_wal_handle_t *, size_t, cw_buf_t *);
typedef void           (*fn_wal_close_t)(cw_wal_handle_t *);

typedef struct {
  void                      *dl;
  int                        loaded;
  int                        shani;
  fn_buf_free_t              buf_free;
  fn_err_name_t              err_name;
  fn_has_shani_t             has_shani;
  fn_sha256_hex_t            sha256_hex;
  fn_model_fp_t              model_fp;
  fn_encode_json_t           encode_json;
  fn_decode_json_t           decode_json;
  fn_frame_verify_t          frame_verify;
  fn_project_lens_t          project_lens;
  fn_project_r2_compact_t    project_r2_compact;
  fn_alpha_handle_t          alpha_handle;
  fn_propagate_auth_t        propagate_auth;
  fn_is_tainted_t            is_tainted;
  fn_sp_save_ext_opts_t      sp_save_ext_opts;
  fn_sp_save_ext_t           sp_save_ext;
  fn_sp_open_strict_t        sp_open_strict;
  fn_sp_probe_header_t       sp_probe_header;
  fn_sp_data_t               sp_data;
  fn_sp_len_t                sp_len;
  fn_sp_ctx_tokens_t         sp_ctx_tokens;
  fn_sp_hmac_verified_t      sp_hmac_verified;
  fn_sp_close_t              sp_close;
  fn_ed25519_pubkey_t        ed25519_pubkey;
  fn_canonical_args_hash_t   canonical_args_hash;
  fn_session_taint_root_t    session_taint_root;
  fn_cap_v2_sign_t           cap_v2_sign;
  fn_cap_v2_verify_t         cap_v2_verify;
  fn_lease_v1_sign_json_t    lease_v1_sign_json;
  fn_lease_v1_verify_json_t  lease_v1_verify_json;
  fn_lease_check_path_t      lease_check_path;
  fn_wal_open_t              wal_open;
  fn_wal_append_frame_t      wal_append_frame;
  fn_wal_len_t               wal_len;
  fn_wal_live_len_t          wal_live_len;
  fn_wal_live_frame_at_t     wal_live_frame_at;
  fn_wal_close_t             wal_close;
} cw_api_t;

static const char     *EC_RUNTIME_ID = "eureka-creative";
static cw_api_t        g_cw;
static pthread_once_t  g_cw_once = PTHREAD_ONCE_INIT;
static pthread_mutex_t g_cw_mu   = PTHREAD_MUTEX_INITIALIZER;

static _Atomic uint64_t g_sp_saves      = 0;
static _Atomic uint64_t g_sp_hits       = 0;
static _Atomic uint64_t g_sp_misses     = 0;
static _Atomic uint64_t g_sp_mismatches = 0;

static char g_cache_dir[320] = "";

// Host-pinned Ed25519 trust anchors (NEVER taken from untrusted request bodies!)
static uint8_t g_owner_pk[32];
static int     g_has_owner_pk = 0;
static uint8_t g_hr_pk[32];
static int     g_has_hr_pk    = 0;

// Bounded single-use CAP_V2 nonce replay ledger (skew-guarded expiry pruning)
#define EC_NONCE_MAX 1024
typedef struct {
  int      used;
  uint8_t  nonce[16];
  uint64_t expiry_unix_secs;
} burned_nonce_t;

static burned_nonce_t g_nonces[EC_NONCE_MAX];
static int            g_nonce_next = 0;

#define EC_TRUST_MAX 4096
typedef struct {
  int     used;
  char    cid_hex[69];
  char    handle[24];
  char    source[64];
  char    label[96];
  uint8_t authority;
  uint8_t epistemic;
  int     tainted;
  size_t  raw_bytes;
  size_t  cowr_bytes;
  char    r0[160];
  char    r1[1024];
} trust_rec_t;

static trust_rec_t      g_trust[EC_TRUST_MAX];
static int              g_trust_next      = 0;
static int              g_trust_count     = 0;
static cw_wal_handle_t *g_trust_wal       = NULL;
static char             g_trust_wal_dir[320] = {0};

// Forward declarations for startup WAL replay & key loading
static int  cw_hex_to_bytes(const char *hex, uint8_t *out, size_t nbytes);
static void cw_bytes_to_hex(const uint8_t *in, size_t n, char *out);
static void cw_mkdir_p(const char *path);
static void cw_wal_ensure_open_locked(int create_if_missing);
static void cw_load_owner_keys_from_env_or_dir_locked(void);

// ===========================================================================
// 2. Real FIPS 180-4 SHA-256 Fallback (used ONLY when libcowrie_core absent)
// ===========================================================================
static const uint32_t CW_SHA256_K[64] = {
  0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
  0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
  0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
  0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
  0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
  0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
  0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
  0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

typedef struct {
  uint32_t h[8];
  uint8_t  buf[64];
  size_t   blen;
  uint64_t total;
} cw_sha256_t;

static inline uint32_t cw_rotr32(uint32_t x, unsigned n) {
  return (x >> n) | (x << (32u - n));
}

static void cw_sha256_init(cw_sha256_t *s) {
  s->h[0] = 0x6a09e667u; s->h[1] = 0xbb67ae85u; s->h[2] = 0x3c6ef372u; s->h[3] = 0xa54ff53au;
  s->h[4] = 0x510e527fu; s->h[5] = 0x9b05688cu; s->h[6] = 0x1f83d9abu; s->h[7] = 0x5be0cd19u;
  s->blen = 0;
  s->total = 0;
}

static void cw_sha256_block(uint32_t h[8], const uint8_t b[64]) {
  uint32_t w[64];
  for (int i = 0; i < 16; i++) {
    w[i] = ((uint32_t)b[4 * i] << 24) | ((uint32_t)b[4 * i + 1] << 16) |
           ((uint32_t)b[4 * i + 2] << 8) | (uint32_t)b[4 * i + 3];
  }
  for (int i = 16; i < 64; i++) {
    uint32_t s0 = cw_rotr32(w[i - 15], 7) ^ cw_rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
    uint32_t s1 = cw_rotr32(w[i - 2], 17) ^ cw_rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }
  uint32_t a = h[0], bb = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
  for (int i = 0; i < 64; i++) {
    uint32_t s1 = cw_rotr32(e, 6) ^ cw_rotr32(e, 11) ^ cw_rotr32(e, 25);
    uint32_t ch = (e & f) ^ ((~e) & g);
    uint32_t t1 = hh + s1 + ch + CW_SHA256_K[i] + w[i];
    uint32_t s0 = cw_rotr32(a, 2) ^ cw_rotr32(a, 13) ^ cw_rotr32(a, 22);
    uint32_t mj = (a & bb) ^ (a & c) ^ (bb & c);
    uint32_t t2 = s0 + mj;
    hh = g; g = f; f = e; e = d + t1;
    d = c; c = bb; bb = a; a = t1 + t2;
  }
  h[0] += a; h[1] += bb; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
}

static void cw_sha256_update(cw_sha256_t *s, const void *data, size_t len) {
  const uint8_t *p = (const uint8_t *)data;
  s->total += (uint64_t)len;
  if (s->blen > 0) {
    size_t need = 64u - s->blen;
    if (len < need) {
      memcpy(s->buf + s->blen, p, len);
      s->blen += len;
      return;
    }
    memcpy(s->buf + s->blen, p, need);
    cw_sha256_block(s->h, s->buf);
    s->blen = 0;
    p += need;
    len -= need;
  }
  while (len >= 64u) {
    cw_sha256_block(s->h, p);
    p += 64u;
    len -= 64u;
  }
  if (len > 0) {
    memcpy(s->buf, p, len);
    s->blen = len;
  }
}

static void cw_sha256_final(cw_sha256_t *s, uint8_t out[32]) {
  uint64_t bits = s->total * 8ULL;
  s->buf[s->blen++] = 0x80u;
  if (s->blen > 56u) {
    memset(s->buf + s->blen, 0, 64u - s->blen);
    cw_sha256_block(s->h, s->buf);
    s->blen = 0;
  }
  memset(s->buf + s->blen, 0, 56u - s->blen);
  for (int i = 0; i < 8; i++) s->buf[56 + i] = (uint8_t)(bits >> (56 - 8 * i));
  cw_sha256_block(s->h, s->buf);
  for (int i = 0; i < 8; i++) {
    out[4 * i]     = (uint8_t)(s->h[i] >> 24);
    out[4 * i + 1] = (uint8_t)(s->h[i] >> 16);
    out[4 * i + 2] = (uint8_t)(s->h[i] >> 8);
    out[4 * i + 3] = (uint8_t)(s->h[i]);
  }
}

static void cw_sha256_fallback_hex(const void *data, size_t len, char out_hex_65[65]) {
  cw_sha256_t ctx;
  uint8_t dig[32];
  cw_sha256_init(&ctx);
  if (data && len > 0) cw_sha256_update(&ctx, data, len);
  cw_sha256_final(&ctx, dig);
  cw_bytes_to_hex(dig, 32, out_hex_65);
}

// ===========================================================================
// 3. Dynamic Library Loader ($ORIGIN / @executable_path / GetModuleFileNameA)
// ===========================================================================
static void cw_default_cache_dir(char *dst, size_t cap) {
  const char *env_cache = getenv("EC_COWRIE_CACHE_DIR");
  if (env_cache && env_cache[0]) {
    snprintf(dst, cap, "%s", env_cache);
    return;
  }
  const char *xdg = getenv("XDG_CACHE_HOME");
  if (xdg && xdg[0]) {
    snprintf(dst, cap, "%s/eureka/cowrie", xdg);
    return;
  }
  const char *home = getenv("HOME");
  if (home && home[0]) {
    snprintf(dst, cap, "%s/.cache/eureka/cowrie", home);
    return;
  }
  snprintf(dst, cap, "/tmp/eureka-cowrie-cache");
}

static void cw_strip_basename(char *path) {
  char *slash = strrchr(path, '/');
#ifdef _WIN32
  char *bs = strrchr(path, '\\');
  if (bs && (!slash || bs > slash)) slash = bs;
#endif
  if (slash) *slash = '\0';
  else path[0] = '\0';
}

static void cw_load_once(void) {
  memset(&g_cw, 0, sizeof g_cw);
  cw_default_cache_dir(g_cache_dir, sizeof g_cache_dir);

  char cands[12][512];
  int nc = 0;

  // 1. Explicit override via COWRIE_LIB env var (highest priority)
  const char *env_lib = getenv("COWRIE_LIB");
  if (env_lib && env_lib[0] && nc < 12) {
    snprintf(cands[nc++], sizeof cands[0], "%s", env_lib);
  }

#ifdef __APPLE__
  snprintf(cands[nc++], sizeof cands[0], "@executable_path/libcowrie_core.dylib");
  snprintf(cands[nc++], sizeof cands[0], "@executable_path/../lib/libcowrie_core.dylib");
  snprintf(cands[nc++], sizeof cands[0], "libcowrie_core.dylib");
  snprintf(cands[nc++], sizeof cands[0], "/usr/local/lib/libcowrie_core.dylib");
#elif defined(_WIN32)
  {
    char mod_dir[448] = {0};
    DWORD n = GetModuleFileNameA(NULL, mod_dir, (DWORD)(sizeof mod_dir - 1));
    if (n > 0 && n < sizeof mod_dir) {
      mod_dir[n] = '\0';
      cw_strip_basename(mod_dir);
      if (mod_dir[0] && nc + 2 <= 12) {
        snprintf(cands[nc++], sizeof cands[0], "%s\\cowrie_core.dll", mod_dir);
        snprintf(cands[nc++], sizeof cands[0], "%s\\libcowrie_core.dll", mod_dir);
      }
    }
  }
  if (nc < 12) snprintf(cands[nc++], sizeof cands[0], "cowrie_core.dll");
  if (nc < 12) snprintf(cands[nc++], sizeof cands[0], "libcowrie_core.dll");
#else
  // Linux / POSIX: resolve $ORIGIN via /proc/self/exe and dladdr() — zero hardcoded dev paths!
  {
    char exe_dir[448] = {0};
    ssize_t rlen = readlink("/proc/self/exe", exe_dir, sizeof exe_dir - 1);
    if (rlen > 0) {
      exe_dir[rlen] = '\0';
      cw_strip_basename(exe_dir);
      if (exe_dir[0] && nc + 2 <= 12) {
        snprintf(cands[nc++], sizeof cands[0], "%s/libcowrie_core.so", exe_dir);
        snprintf(cands[nc++], sizeof cands[0], "%s/../lib/libcowrie_core.so", exe_dir);
      }
    }
#ifdef __linux__
    Dl_info dli;
    if (dladdr((const void *)cw_load_once, &dli) != 0 && dli.dli_fname && strchr(dli.dli_fname, '/')) {
      char dl_dir[448];
      snprintf(dl_dir, sizeof dl_dir, "%s", dli.dli_fname);
      cw_strip_basename(dl_dir);
      if (dl_dir[0] && strcmp(dl_dir, exe_dir) != 0 && nc < 12) {
        snprintf(cands[nc++], sizeof cands[0], "%s/libcowrie_core.so", dl_dir);
      }
    }
#endif
  }
  if (nc < 12) snprintf(cands[nc++], sizeof cands[0], "libcowrie_core.so");
  if (nc < 12) snprintf(cands[nc++], sizeof cands[0], "/usr/local/lib/libcowrie_core.so");
#endif

  void *h = NULL;
  for (int i = 0; i < nc && !h; i++) {
    h = dlopen(cands[i], RTLD_NOW | RTLD_LOCAL);
  }
  if (!h) {
    cw_load_owner_keys_from_env_or_dir_locked();
    return;
  }

  g_cw.dl                  = h;
  g_cw.buf_free            = (fn_buf_free_t)dlsym(h, "cowrie_buf_free");
  g_cw.err_name            = (fn_err_name_t)dlsym(h, "cowrie_err_name");
  g_cw.has_shani           = (fn_has_shani_t)dlsym(h, "cowrie_has_shani");
  g_cw.sha256_hex          = (fn_sha256_hex_t)dlsym(h, "cowrie_sha256_hex");
  g_cw.model_fp            = (fn_model_fp_t)dlsym(h, "cowrie_model_fingerprint");
  g_cw.encode_json         = (fn_encode_json_t)dlsym(h, "cowrie_encode_json");
  g_cw.decode_json         = (fn_decode_json_t)dlsym(h, "cowrie_decode_to_json");
  g_cw.frame_verify        = (fn_frame_verify_t)dlsym(h, "cowrie_frame_verify");
  g_cw.project_lens        = (fn_project_lens_t)dlsym(h, "cowrie_project_lens");
  g_cw.project_r2_compact  = (fn_project_r2_compact_t)dlsym(h, "cowrie_project_r2_compact");
  g_cw.alpha_handle        = (fn_alpha_handle_t)dlsym(h, "cowrie_alpha_handle");
  g_cw.propagate_auth      = (fn_propagate_auth_t)dlsym(h, "cowrie_propagate_authority");
  g_cw.is_tainted          = (fn_is_tainted_t)dlsym(h, "cowrie_is_tainted");
  g_cw.sp_save_ext_opts    = (fn_sp_save_ext_opts_t)dlsym(h, "cowrie_statepage_save_ext_opts");
  g_cw.sp_save_ext         = (fn_sp_save_ext_t)dlsym(h, "cowrie_statepage_save_ext");
  g_cw.sp_open_strict      = (fn_sp_open_strict_t)dlsym(h, "cowrie_statepage_open_strict");
  g_cw.sp_probe_header     = (fn_sp_probe_header_t)dlsym(h, "cowrie_statepage_probe_header");
  g_cw.sp_data             = (fn_sp_data_t)dlsym(h, "cowrie_statepage_data");
  g_cw.sp_len              = (fn_sp_len_t)dlsym(h, "cowrie_statepage_len");
  g_cw.sp_ctx_tokens       = (fn_sp_ctx_tokens_t)dlsym(h, "cowrie_statepage_ctx_tokens");
  g_cw.sp_hmac_verified    = (fn_sp_hmac_verified_t)dlsym(h, "cowrie_statepage_hmac_verified");
  g_cw.sp_close            = (fn_sp_close_t)dlsym(h, "cowrie_statepage_close");
  g_cw.ed25519_pubkey      = (fn_ed25519_pubkey_t)dlsym(h, "cowrie_ed25519_pubkey");
  g_cw.canonical_args_hash = (fn_canonical_args_hash_t)dlsym(h, "cowrie_canonical_args_hash");
  g_cw.session_taint_root  = (fn_session_taint_root_t)dlsym(h, "cowrie_session_taint_root");
  g_cw.cap_v2_sign         = (fn_cap_v2_sign_t)dlsym(h, "cowrie_cap_v2_sign");
  g_cw.cap_v2_verify       = (fn_cap_v2_verify_t)dlsym(h, "cowrie_cap_v2_verify");
  g_cw.lease_v1_sign_json  = (fn_lease_v1_sign_json_t)dlsym(h, "cowrie_lease_v1_sign_json");
  g_cw.lease_v1_verify_json= (fn_lease_v1_verify_json_t)dlsym(h, "cowrie_lease_v1_verify_json");
  g_cw.lease_check_path    = (fn_lease_check_path_t)dlsym(h, "cowrie_lease_check_path");
  g_cw.wal_open            = (fn_wal_open_t)dlsym(h, "cowrie_wal_open");
  g_cw.wal_append_frame    = (fn_wal_append_frame_t)dlsym(h, "cowrie_wal_append_frame");
  g_cw.wal_len             = (fn_wal_len_t)dlsym(h, "cowrie_wal_len");
  g_cw.wal_live_len        = (fn_wal_live_len_t)dlsym(h, "cowrie_wal_live_len");
  g_cw.wal_live_frame_at   = (fn_wal_live_frame_at_t)dlsym(h, "cowrie_wal_live_frame_at");
  g_cw.wal_close           = (fn_wal_close_t)dlsym(h, "cowrie_wal_close");

  // Require full Cowrie v1.3.1 Plane A/B/D ABI (+ Plane C strict StatePages on Unix)
  int core_ok = (g_cw.buf_free && g_cw.sha256_hex && g_cw.encode_json && g_cw.frame_verify &&
                 g_cw.project_lens && g_cw.project_r2_compact && g_cw.alpha_handle &&
                 g_cw.propagate_auth && g_cw.is_tainted &&
                 g_cw.canonical_args_hash && g_cw.cap_v2_verify && g_cw.lease_v1_verify_json);
#ifndef _WIN32
  int sp_ok = (g_cw.sp_save_ext_opts && g_cw.sp_open_strict && g_cw.sp_probe_header &&
               g_cw.sp_data && g_cw.sp_len && g_cw.sp_close);
#else
  int sp_ok = 1;
#endif
  if (!core_ok || !sp_ok) {
    dlclose(h);
    memset(&g_cw, 0, sizeof g_cw);
    cw_load_owner_keys_from_env_or_dir_locked();
    return;
  }

  g_cw.loaded = 1;
  g_cw.shani  = g_cw.has_shani ? (int)g_cw.has_shani() : 0;
  cw_load_owner_keys_from_env_or_dir_locked();
  cw_wal_ensure_open_locked(0); // Replay existing <cache_dir>/trust.cwwal on startup if present
}

int ec_cowrie_init(void) {
  pthread_once(&g_cw_once, cw_load_once);
  return g_cw.loaded ? 0 : -1;
}

int ec_cowrie_available(void) {
  pthread_once(&g_cw_once, cw_load_once);
  return g_cw.loaded;
}

int ec_cowrie_has_shani(void) {
  pthread_once(&g_cw_once, cw_load_once);
  return g_cw.loaded ? g_cw.shani : 0;
}

// Create private 0700 cache directories (prevents multi-user /tmp StatePage poisoning)
static void cw_mkdir_p(const char *path) {
  char tmp[384];
  snprintf(tmp, sizeof tmp, "%s", path);
  for (char *p = tmp + 1; *p; p++) {
    if (*p == '/') {
      *p = '\0';
      mkdir(tmp, 0700);
      *p = '/';
    }
  }
  mkdir(tmp, 0700);
  chmod(tmp, 0700);
}

static int cw_read_hex_key_file(const char *path, uint8_t out_32[32]) {
  FILE *f = fopen(path, "rb");
  if (!f) return 0;
  char buf[128] = {0};
  size_t nr = fread(buf, 1, sizeof buf - 1, f);
  fclose(f);
  while (nr > 0 && (buf[nr - 1] == '\n' || buf[nr - 1] == '\r' || buf[nr - 1] == ' ' || buf[nr - 1] == '\t')) {
    buf[--nr] = '\0';
  }
  return cw_hex_to_bytes(buf, out_32, 32);
}

static void cw_load_owner_keys_from_env_or_dir_locked(void) {
  if (!g_has_owner_pk) {
    const char *env_pk = getenv("EC_COWRIE_OWNER_PUBKEY");
    if (env_pk && cw_hex_to_bytes(env_pk, g_owner_pk, 32)) {
      g_has_owner_pk = 1;
    } else if (g_cache_dir[0]) {
      char kpath[400];
      snprintf(kpath, sizeof kpath, "%s/owner_pubkey.hex", g_cache_dir);
      if (cw_read_hex_key_file(kpath, g_owner_pk)) g_has_owner_pk = 1;
    }
  }
  if (!g_has_hr_pk) {
    const char *env_hr = getenv("EC_COWRIE_HIGH_RISK_PUBKEY");
    if (env_hr && cw_hex_to_bytes(env_hr, g_hr_pk, 32)) {
      g_has_hr_pk = 1;
    } else if (g_cache_dir[0]) {
      char kpath[400];
      snprintf(kpath, sizeof kpath, "%s/high_risk_pubkey.hex", g_cache_dir);
      if (cw_read_hex_key_file(kpath, g_hr_pk)) g_has_hr_pk = 1;
    }
  }
}

int ec_cowrie_set_owner_pubkey(const uint8_t pubkey_32[32], const uint8_t *high_risk_pubkey_32_or_null) {
  if (!pubkey_32) return -1;
  pthread_once(&g_cw_once, cw_load_once);
  pthread_mutex_lock(&g_cw_mu);
  memcpy(g_owner_pk, pubkey_32, 32);
  g_has_owner_pk = 1;
  if (high_risk_pubkey_32_or_null) {
    memcpy(g_hr_pk, high_risk_pubkey_32_or_null, 32);
    g_has_hr_pk = 1;
  } else {
    memset(g_hr_pk, 0, 32);
    g_has_hr_pk = 0;
  }
  pthread_mutex_unlock(&g_cw_mu);
  return 0;
}

void ec_cowrie_set_cache_dir(const char *dir) {
  pthread_once(&g_cw_once, cw_load_once);
  const char *env_cache = getenv("EC_COWRIE_CACHE_DIR");
  const char *use = (env_cache && env_cache[0]) ? env_cache : dir;
  if (!use || !use[0]) return;
  pthread_mutex_lock(&g_cw_mu);
  snprintf(g_cache_dir, sizeof g_cache_dir, "%s", use);
  cw_mkdir_p(g_cache_dir);
  cw_load_owner_keys_from_env_or_dir_locked();
  cw_wal_ensure_open_locked(1);
  pthread_mutex_unlock(&g_cw_mu);
}

const char *ec_cowrie_get_cache_dir(void) {
  pthread_once(&g_cw_once, cw_load_once);
  return g_cache_dir;
}

size_t ec_cowrie_trust_wal_len(void) {
  pthread_once(&g_cw_once, cw_load_once);
  pthread_mutex_lock(&g_cw_mu);
  size_t n = (g_trust_wal && g_cw.wal_len) ? g_cw.wal_len(g_trust_wal) : 0;
  pthread_mutex_unlock(&g_cw_mu);
  return n;
}

void ec_cowrie_get_stats(ec_cowrie_stats_t *out) {
  if (!out) return;
  memset(out, 0, sizeof *out);
  pthread_once(&g_cw_once, cw_load_once);
  out->enabled       = g_cw.loaded;
  out->shani         = g_cw.shani;
  out->sp_saves      = atomic_load(&g_sp_saves);
  out->sp_hits       = atomic_load(&g_sp_hits);
  out->sp_misses     = atomic_load(&g_sp_misses);
  out->sp_mismatches = atomic_load(&g_sp_mismatches);
  pthread_mutex_lock(&g_cw_mu);
  out->trust_entries = g_trust_count;
  out->wal_entries   = (g_trust_wal && g_cw.wal_len) ? g_cw.wal_len(g_trust_wal) : 0;
  snprintf(out->cache_dir, sizeof out->cache_dir, "%s", g_cache_dir);
  pthread_mutex_unlock(&g_cw_mu);
}

// ===========================================================================
// 4. Hashing & Unified 64-Stride Model Contract Fingerprinting
// ===========================================================================
static void cw_bytes_to_hex(const uint8_t *in, size_t n, char *out) {
  static const char H[] = "0123456789abcdef";
  for (size_t i = 0; i < n; i++) {
    out[2 * i]     = H[(in[i] >> 4) & 0xFu];
    out[2 * i + 1] = H[in[i] & 0xFu];
  }
  out[2 * n] = '\0';
}

static int cw_hex_to_bytes(const char *hex, uint8_t *out, size_t nbytes) {
  if (!hex || strlen(hex) != 2u * nbytes) return 0;
  for (size_t i = 0; i < nbytes; i++) {
    int v[2];
    for (int k = 0; k < 2; k++) {
      char c = hex[2u * i + (size_t)k];
      if (c >= '0' && c <= '9') v[k] = c - '0';
      else if (c >= 'a' && c <= 'f') v[k] = c - 'a' + 10;
      else if (c >= 'A' && c <= 'F') v[k] = c - 'A' + 10;
      else return 0;
    }
    out[i] = (uint8_t)((v[0] << 4) | v[1]);
  }
  return 1;
}

static void cw_put_le64(uint8_t out[8], uint64_t v) {
  for (int i = 0; i < 8; i++) out[i] = (uint8_t)((v >> (8 * i)) & 0xFFu);
}

int ec_cowrie_sha256_hex(const void *data, size_t len, char out_hex_65[65]) {
  if (!out_hex_65) return -1;
  pthread_once(&g_cw_once, cw_load_once);
  if (g_cw.loaded && g_cw.sha256_hex) {
    static const uint8_t dummy = 0;
    const uint8_t *ptr = (data && len > 0) ? (const uint8_t *)data : &dummy;
    if (g_cw.sha256_hex(ptr, len, out_hex_65) == 0) return 0;
  }
  cw_sha256_fallback_hex(data, len, out_hex_65);
  return 0;
}

int ec_cowrie_file_fingerprint(const char *path, char out_hex_65[65]) {
  if (!out_hex_65) return -1;
  out_hex_65[0] = '\0';
  if (!path || !path[0]) {
    return ec_cowrie_sha256_hex("empty", 5, out_hex_65);
  }
  pthread_once(&g_cw_once, cw_load_once);
  if (g_cw.loaded && g_cw.model_fp) {
    if (g_cw.model_fp(path, out_hex_65) == 0) return 0;
  }
  // Exact byte-for-byte parity with cowrie-core/src/shard.rs::fingerprint_model_file
  struct stat st;
  if (stat(path, &st) != 0 || !S_ISREG(st.st_mode)) {
    return ec_cowrie_sha256_hex(path, strlen(path), out_hex_65);
  }
  FILE *f = fopen(path, "rb");
  if (!f) {
    return ec_cowrie_sha256_hex(path, strlen(path), out_hex_65);
  }
  const uint64_t WINDOW        = 65536ULL;
  const uint64_t STRIDES       = 64ULL;
  const uint64_t FULL_HASH_MAX = 16ULL * 1024ULL * 1024ULL;
  uint8_t *buf = (uint8_t *)malloc((size_t)WINDOW);
  if (!buf) {
    fclose(f);
    return ec_cowrie_sha256_hex(path, strlen(path), out_hex_65);
  }
  uint64_t fsz = (uint64_t)st.st_size;
  uint8_t le[8];
  cw_sha256_t h;
  cw_sha256_init(&h);
  cw_sha256_update(&h, "COWRIE_MODEL_FP_V1\0", 19);
  cw_put_le64(le, fsz);
  cw_sha256_update(&h, le, 8);
  if (fsz <= FULL_HASH_MAX) {
    uint64_t rem = fsz;
    while (rem > 0) {
      size_t want = (rem < WINDOW) ? (size_t)rem : (size_t)WINDOW;
      size_t nr = fread(buf, 1, want, f);
      if (nr == 0) break;
      cw_sha256_update(&h, buf, nr);
      rem -= nr;
    }
  } else {
    uint64_t span = fsz - WINDOW;
    for (uint64_t i = 0; i < STRIDES; i++) {
      uint64_t off = (i + 1ULL == STRIDES) ? span : ((span * i) / (STRIDES - 1ULL));
      cw_put_le64(le, off);
      cw_sha256_update(&h, le, 8);
      if (fseeko(f, (off_t)off, SEEK_SET) == 0) {
        size_t nr = fread(buf, 1, (size_t)WINDOW, f);
        if (nr > 0) cw_sha256_update(&h, buf, nr);
      }
    }
  }
  fclose(f);
  free(buf);
  uint8_t dig[32];
  cw_sha256_final(&h, dig);
  cw_bytes_to_hex(dig, 32, out_hex_65);
  return 0;
}

int ec_cowrie_composite_sha(const char *const *parts, int n_parts, char out_hex_65[65]) {
  char joined[2048];
  size_t pos = 0;
  joined[0] = '\0';
  for (int i = 0; i < n_parts && pos + 8 < sizeof joined; i++) {
    const char *s = (parts && parts[i]) ? parts[i] : "";
    int n = snprintf(joined + pos, sizeof joined - pos, "%s%s", i ? "|" : "", s);
    if (n > 0) pos += (size_t)n;
  }
  return ec_cowrie_sha256_hex(joined, pos, out_hex_65);
}

// ===========================================================================
// 5. Plane C: Cowrie v1.3.1 Strict StatePage Persistence & Zero-Copy mmap
// ===========================================================================
static uint8_t cw_sp_durable_flag(void) {
  const char *v = getenv("EC_COWRIE_DURABLE");
  if (!v || !v[0]) return 0u;
  return (v[0] == '1' || strcmp(v, "true") == 0) ? 1u : 0u;
}

static int cw_is_sp_mismatch_code(int rc) {
  return (rc == EC_COWRIE_ERR_ROOT_MISMATCH ||
          rc == EC_COWRIE_ERR_MODEL_MISMATCH ||
          rc == EC_COWRIE_ERR_STATEPAGE_HASH_MISMATCH ||
          rc == EC_COWRIE_ERR_INVALID_CONTRACT ||
          rc == EC_COWRIE_ERR_KV_QUANT_MISMATCH ||
          rc == EC_COWRIE_ERR_SSM_DTYPE_MISMATCH ||
          rc == EC_COWRIE_ERR_RUNTIME_MISMATCH ||
          rc == EC_COWRIE_ERR_AUTH_MAC_MISMATCH) ? 1 : 0;
}

static void cw_sp_build_path(const char *ns, const char *doc_cid, char *out_path, size_t cap) {
  pthread_mutex_lock(&g_cw_mu);
  char dir[320];
  snprintf(dir, sizeof dir, "%s", g_cache_dir);
  pthread_mutex_unlock(&g_cw_mu);
  snprintf(out_path, cap, "%s/%s_%.24s.state.cowrie", dir, ns ? ns : "sp", doc_cid);
}

int ec_cowrie_sp_save_file(
    const char *path,
    const char *model_sha_64,
    const char *doc_cid_64,
    uint32_t ctx_tokens, uint8_t kv_quant,
    const void *state_data, size_t state_len) {
  pthread_once(&g_cw_once, cw_load_once);
  if (!g_cw.loaded || !path || !model_sha_64 || !doc_cid_64 || !state_data || state_len == 0) {
    return -1;
  }
  uint8_t durable = cw_sp_durable_flag();
  int rc = g_cw.sp_save_ext_opts
      ? g_cw.sp_save_ext_opts(path, model_sha_64, doc_cid_64, EC_RUNTIME_ID, 1,
                              ctx_tokens, kv_quant, 0, (const uint8_t *)state_data, state_len, durable)
      : (g_cw.sp_save_ext
          ? g_cw.sp_save_ext(path, model_sha_64, doc_cid_64, EC_RUNTIME_ID, 1,
                             ctx_tokens, kv_quant, 0, (const uint8_t *)state_data, state_len)
          : -1);
  if (rc == 0) {
    atomic_fetch_add(&g_sp_saves, 1);
    return 0;
  }
  return rc > 0 ? -rc : -1;
}

int ec_cowrie_sp_probe_file(
    const char *path,
    const char *expected_model_sha_64,
    const char *expected_doc_cid_64,
    int expected_kv_quant,
    uint32_t *out_ctx_tokens,
    uint64_t *out_state_len) {
  pthread_once(&g_cw_once, cw_load_once);
  if (!g_cw.loaded || !g_cw.sp_probe_header || !path || !expected_model_sha_64 || !expected_doc_cid_64) {
    return -EC_COWRIE_ERR_INVALID_CONTRACT;
  }
  int rc = g_cw.sp_probe_header(
      path, expected_model_sha_64, expected_doc_cid_64, EC_RUNTIME_ID,
      expected_kv_quant, -1, out_ctx_tokens, out_state_len);
  return rc == 0 ? 0 : (rc > 0 ? -rc : -1);
}

int ec_cowrie_sp_mmap_open_file(
    const char *path,
    const char *expected_model_sha_64,
    const char *expected_doc_cid_64,
    int expected_kv_quant,
    size_t expected_len,
    ec_cowrie_sp_view_t *out_view) {
  if (out_view) memset(out_view, 0, sizeof *out_view);
  pthread_once(&g_cw_once, cw_load_once);
  if (!g_cw.loaded || !g_cw.sp_open_strict || !path || !expected_model_sha_64 ||
      !expected_doc_cid_64 || !out_view) {
    return -EC_COWRIE_ERR_INVALID_CONTRACT;
  }

  // O(1) header + HMAC + pin probe via pread before mmap+Merkle payload verification
  if (g_cw.sp_probe_header) {
    uint32_t ptok = 0;
    uint64_t plen = 0;
    int prc = g_cw.sp_probe_header(
        path, expected_model_sha_64, expected_doc_cid_64, EC_RUNTIME_ID,
        expected_kv_quant, -1, &ptok, &plen);
    if (prc != 0) {
      if (cw_is_sp_mismatch_code(prc)) atomic_fetch_add(&g_sp_mismatches, 1);
      else atomic_fetch_add(&g_sp_misses, 1);
      return prc > 0 ? -prc : -1;
    }
    if (expected_len > 0 && plen != (uint64_t)expected_len) {
      atomic_fetch_add(&g_sp_misses, 1);
      return -EC_COWRIE_ERR_INVALID_CONTRACT;
    }
  }

  cw_sp_handle_t *h = NULL;
  int rc = g_cw.sp_open_strict(
      path, expected_model_sha_64, expected_doc_cid_64, EC_RUNTIME_ID,
      expected_kv_quant, -1, 1, &h);
  if (rc != 0 || !h) {
    if (cw_is_sp_mismatch_code(rc)) atomic_fetch_add(&g_sp_mismatches, 1);
    else atomic_fetch_add(&g_sp_misses, 1);
    return rc > 0 ? -rc : -1;
  }

  size_t slen = g_cw.sp_len(h);
  const uint8_t *sptr = g_cw.sp_data(h);
  if (!sptr || slen == 0 || (expected_len > 0 && slen != expected_len)) {
    g_cw.sp_close(h);
    atomic_fetch_add(&g_sp_misses, 1);
    return -EC_COWRIE_ERR_INVALID_CONTRACT;
  }

  out_view->handle        = h;
  out_view->data          = sptr;
  out_view->len           = slen;
  out_view->ctx_tokens    = g_cw.sp_ctx_tokens ? g_cw.sp_ctx_tokens(h) : 0u;
  out_view->hmac_verified = g_cw.sp_hmac_verified ? g_cw.sp_hmac_verified(h) : 0u;
  atomic_fetch_add(&g_sp_hits, 1);
  return 0;
}

void ec_cowrie_sp_mmap_close(ec_cowrie_sp_view_t *view) {
  if (!view) return;
  if (view->handle && g_cw.loaded && g_cw.sp_close) {
    g_cw.sp_close((cw_sp_handle_t *)view->handle);
  }
  memset(view, 0, sizeof *view);
}

int ec_cowrie_sp_mmap_open(
    const char *ns,
    const char *expected_model_sha_64,
    const void *key_data, size_t key_len,
    int expected_kv_quant,
    size_t expected_len,
    ec_cowrie_sp_view_t *out_view) {
  if (out_view) memset(out_view, 0, sizeof *out_view);
  if (!ec_cowrie_available() || !expected_model_sha_64 || strlen(expected_model_sha_64) != 64 || !out_view) {
    return -EC_COWRIE_ERR_INVALID_CONTRACT;
  }
  char doc_cid[65];
  ec_cowrie_sha256_hex(key_data, key_len, doc_cid);
  char path[512];
  cw_sp_build_path(ns, doc_cid, path, sizeof path);
  return ec_cowrie_sp_mmap_open_file(
      path, expected_model_sha_64, doc_cid, expected_kv_quant, expected_len, out_view);
}

int ec_cowrie_sp_load_file(
    const char *path,
    const char *expected_model_sha_64,
    const char *expected_doc_cid_64,
    int expected_kv_quant,
    void *out_buf, size_t max_len, size_t *out_actual_len) {
  if (out_actual_len) *out_actual_len = 0;
  if (!out_buf) return -EC_COWRIE_ERR_INVALID_CONTRACT;
  ec_cowrie_sp_view_t view;
  int rc = ec_cowrie_sp_mmap_open_file(
      path, expected_model_sha_64, expected_doc_cid_64, expected_kv_quant, 0, &view);
  if (rc != 0) return rc;
  if (out_actual_len) *out_actual_len = view.len;
  if (view.len > max_len) {
    ec_cowrie_sp_mmap_close(&view);
    return -EC_COWRIE_ERR_INVALID_CONTRACT;
  }
  memcpy(out_buf, view.data, view.len);
  ec_cowrie_sp_mmap_close(&view);
  return 0;
}

int ec_cowrie_sp_save(
    const char *ns,
    const char *model_sha_64,
    const void *key_data, size_t key_len,
    uint32_t ctx_tokens, uint8_t kv_quant,
    const void *state_data, size_t state_len) {
  if (!ec_cowrie_available() || !model_sha_64 || strlen(model_sha_64) != 64 || !state_data || state_len == 0) {
    return -1;
  }
  pthread_mutex_lock(&g_cw_mu);
  cw_mkdir_p(g_cache_dir);
  pthread_mutex_unlock(&g_cw_mu);

  char doc_cid[65];
  ec_cowrie_sha256_hex(key_data, key_len, doc_cid);
  char path[512];
  cw_sp_build_path(ns, doc_cid, path, sizeof path);
  return ec_cowrie_sp_save_file(path, model_sha_64, doc_cid, ctx_tokens, kv_quant, state_data, state_len);
}

int ec_cowrie_sp_load(
    const char *ns,
    const char *expected_model_sha_64,
    const void *key_data, size_t key_len,
    int expected_kv_quant,
    void *out_buf, size_t expected_len) {
  if (!ec_cowrie_available() || !expected_model_sha_64 || strlen(expected_model_sha_64) != 64 ||
      !out_buf || expected_len == 0) {
    return -1;
  }
  ec_cowrie_sp_view_t view;
  int rc = ec_cowrie_sp_mmap_open(
      ns, expected_model_sha_64, key_data, key_len, expected_kv_quant, expected_len, &view);
  if (rc != 0) return rc;
  memcpy(out_buf, view.data, view.len);
  ec_cowrie_sp_mmap_close(&view);
  return 0;
}

int ec_cowrie_sp_purge_prefix(const char *ns_prefix) {
  pthread_once(&g_cw_once, cw_load_once);
  pthread_mutex_lock(&g_cw_mu);
  char dir[320];
  snprintf(dir, sizeof dir, "%s", g_cache_dir);
  pthread_mutex_unlock(&g_cw_mu);

  DIR *d = opendir(dir);
  if (!d) return 0;
  size_t plen = ns_prefix ? strlen(ns_prefix) : 0;
  int removed = 0;
  struct dirent *de;
  while ((de = readdir(d)) != NULL) {
    if (de->d_name[0] == '.') continue;
    if (!strstr(de->d_name, ".state.cowrie")) continue;
    if (plen > 0 && strncmp(de->d_name, ns_prefix, plen) != 0) continue;
    char full[600];
    snprintf(full, sizeof full, "%s/%s", dir, de->d_name);
    if (unlink(full) == 0) removed++;
  }
  closedir(d);
  return removed;
}

// ===========================================================================
// 6. Plane D: Causal Trust Membrane, Durable .cwwal WAL, CAP_V2 & LEASE_V1
// ===========================================================================
uint8_t ec_cowrie_propagate_authority(uint8_t base_auth, const uint8_t *parents, size_t n_parents) {
  pthread_once(&g_cw_once, cw_load_once);
  if (g_cw.loaded && g_cw.propagate_auth) {
    return g_cw.propagate_auth(base_auth, parents, n_parents);
  }
  uint8_t eff = base_auth;
  if ((eff & (EC_COWRIE_BIT_TAINTED | EC_COWRIE_AUTH_UNTRUSTED_EXT)) != 0) {
    eff |= EC_COWRIE_BIT_TAINTED;
  }
  for (size_t i = 0; i < n_parents; i++) {
    if ((parents[i] & (EC_COWRIE_BIT_TAINTED | EC_COWRIE_AUTH_UNTRUSTED_EXT)) != 0) {
      eff |= EC_COWRIE_BIT_TAINTED;
    }
  }
  return eff;
}

int ec_cowrie_is_tainted(uint8_t authority) {
  pthread_once(&g_cw_once, cw_load_once);
  if (g_cw.loaded && g_cw.is_tainted) {
    return (int)g_cw.is_tainted(authority);
  }
  return ((authority & (EC_COWRIE_BIT_TAINTED | EC_COWRIE_AUTH_UNTRUSTED_EXT)) != 0) ? 1 : 0;
}

int ec_cowrie_ed25519_pubkey(const uint8_t seed_32[32], uint8_t out_pubkey_32[32]) {
  pthread_once(&g_cw_once, cw_load_once);
  if (!g_cw.loaded || !g_cw.ed25519_pubkey || !seed_32 || !out_pubkey_32) return -EC_COWRIE_ERR_INVALID_CONTRACT;
  int rc = g_cw.ed25519_pubkey(seed_32, out_pubkey_32);
  return rc == 0 ? 0 : -rc;
}

int ec_cowrie_canonical_args_hash(const char *args_json, size_t args_len, uint8_t out_hash_32[32]) {
  pthread_once(&g_cw_once, cw_load_once);
  if (!g_cw.loaded || !g_cw.canonical_args_hash || !out_hash_32) return -EC_COWRIE_ERR_INVALID_CONTRACT;
  const char *aj = (args_json && args_json[0]) ? args_json : "{}";
  size_t alen = (args_len > 0) ? args_len : strlen(aj);
  int rc = g_cw.canonical_args_hash((const uint8_t *)aj, alen, out_hash_32);
  return rc == 0 ? 0 : -rc;
}

int ec_cowrie_session_taint_root(
    const uint8_t *cids_34_flat, size_t cid_count,
    uint8_t out_root_32[32], uint8_t out_root_cid_34[34]) {
  pthread_once(&g_cw_once, cw_load_once);
  if (!g_cw.loaded || !g_cw.session_taint_root) return -EC_COWRIE_ERR_INVALID_CONTRACT;
  int rc = g_cw.session_taint_root(cids_34_flat, cid_count, out_root_32, out_root_cid_34);
  return rc == 0 ? 0 : -rc;
}

int ec_cowrie_cap_v2_sign(
    const uint8_t seed_32[32],
    const uint8_t target_cid_34[34],
    uint8_t action_code,
    const char *tool,
    const uint8_t args_hash_32[32],
    const char *dest,
    const char *sess,
    uint64_t issued_at_unix_secs,
    uint64_t expiry_unix_secs,
    const uint8_t nonce_16[16],
    uint8_t out_sig_64[64]) {
  pthread_once(&g_cw_once, cw_load_once);
  if (!g_cw.loaded || !g_cw.cap_v2_sign || !seed_32 || !target_cid_34 || !tool || !args_hash_32 ||
      !dest || !sess || !nonce_16 || !out_sig_64) {
    return -EC_COWRIE_ERR_INVALID_CONTRACT;
  }
  int rc = g_cw.cap_v2_sign(
      seed_32, target_cid_34, action_code,
      (const uint8_t *)tool, strlen(tool),
      args_hash_32,
      (const uint8_t *)dest, strlen(dest),
      (const uint8_t *)sess, strlen(sess),
      issued_at_unix_secs, expiry_unix_secs, nonce_16, out_sig_64);
  return rc == 0 ? 0 : -rc;
}

int ec_cowrie_lease_v1_sign_json(
    const uint8_t seed_32[32],
    const uint8_t *high_risk_seed_32_or_null,
    const char *spec_json, size_t spec_len,
    char *out_json, size_t out_cap) {
  pthread_once(&g_cw_once, cw_load_once);
  if (!g_cw.loaded || !g_cw.lease_v1_sign_json || !seed_32 || !spec_json || !out_json || out_cap < 16) {
    return -EC_COWRIE_ERR_INVALID_CONTRACT;
  }
  size_t slen = spec_len > 0 ? spec_len : strlen(spec_json);
  cw_buf_t ob = {0};
  int rc = g_cw.lease_v1_sign_json(seed_32, high_risk_seed_32_or_null, (const uint8_t *)spec_json, slen, &ob);
  if (rc != 0 || !ob.data || ob.len + 1 > out_cap) {
    if (ob.data) g_cw.buf_free(ob);
    return rc > 0 ? -rc : -EC_COWRIE_ERR_INVALID_CONTRACT;
  }
  memcpy(out_json, ob.data, ob.len);
  out_json[ob.len] = '\0';
  g_cw.buf_free(ob);
  return 0;
}

// Strict collision-aware lookup:
// - Accepts exact CID (68-hex COWR multihash or 64-hex SHA-256 fallback), >= 32-hex prefix, or unambiguous `@handle`.
// - If >= 2 distinct CIDs collide on the same `@handle` or prefix, sets `*out_ambiguous = 1` and returns NULL!
static trust_rec_t *trust_find_strict_locked(const char *id, int *out_ambiguous) {
  if (out_ambiguous) *out_ambiguous = 0;
  if (!id || !id[0]) return NULL;
  size_t ilen = strlen(id);
  trust_rec_t *found = NULL;

  for (int i = 0; i < EC_TRUST_MAX; i++) {
    if (!g_trust[i].used) continue;
    int match = 0;
    if (!strcmp(g_trust[i].cid_hex, id)) {
      return &g_trust[i];
    }
    if (id[0] == '@' && !strcmp(g_trust[i].handle, id)) {
      match = 1;
    } else if (id[0] != '@' && ilen >= 32 && !strncmp(g_trust[i].cid_hex, id, ilen)) {
      match = 1;
    }
    if (match) {
      if (found && strcmp(found->cid_hex, g_trust[i].cid_hex) != 0) {
        if (out_ambiguous) *out_ambiguous = 1;
        return NULL;
      }
      found = &g_trust[i];
    }
  }
  return found;
}

static trust_rec_t *trust_alloc_slot_locked(void) {
  for (int step = 0; step < EC_TRUST_MAX; step++) {
    int idx = (g_trust_next + step) % EC_TRUST_MAX;
    if (!g_trust[idx].used) {
      g_trust_count++;
      g_trust_next = (idx + 1) % EC_TRUST_MAX;
      return &g_trust[idx];
    }
  }
  for (int step = 0; step < EC_TRUST_MAX; step++) {
    int idx = (g_trust_next + step) % EC_TRUST_MAX;
    if (!g_trust[idx].tainted) {
      g_trust_next = (idx + 1) % EC_TRUST_MAX;
      return &g_trust[idx];
    }
  }
  trust_rec_t *dst = &g_trust[g_trust_next % EC_TRUST_MAX];
  g_trust_next = (g_trust_next + 1) % EC_TRUST_MAX;
  return dst;
}

static void trust_upsert_locked(const ec_cowrie_trust_meta_t *meta_in, const char *source, const char *label) {
  ec_cowrie_trust_meta_t meta = *meta_in;
  trust_rec_t *dst = trust_find_strict_locked(meta.cid_hex, NULL);
  // Sticky taint: re-registering an existing CID can NEVER clear taint!
  if (dst && dst->tainted && !meta.tainted) {
    meta.authority |= EC_COWRIE_BIT_TAINTED;
    meta.tainted = 1;
  }
  if (!dst) {
    dst = trust_alloc_slot_locked();
  }
  dst->used       = 1;
  dst->authority  = meta.authority;
  dst->epistemic  = meta.epistemic;
  dst->tainted    = meta.tainted;
  dst->raw_bytes  = meta.raw_bytes;
  dst->cowr_bytes = meta.cowr_bytes;
  snprintf(dst->cid_hex, sizeof dst->cid_hex, "%s", meta.cid_hex);
  snprintf(dst->handle,  sizeof dst->handle,  "%s", meta.handle);
  snprintf(dst->source,  sizeof dst->source,  "%s", (source && source[0]) ? source : "external");
  snprintf(dst->label,   sizeof dst->label,   "%s", (label && label[0])   ? label  : "workflow");
  snprintf(dst->r0,      sizeof dst->r0,      "%s", meta.r0);
  snprintf(dst->r1,      sizeof dst->r1,      "%s", meta.r1);
}

// Replay all live frames from <cache_dir>/trust.cwwal into g_trust[] (preserves taint across restarts!)
static void cw_wal_replay_locked(void) {
  if (!g_cw.loaded || !g_trust_wal || !g_cw.wal_live_len || !g_cw.wal_live_frame_at) return;
  size_t nlive = g_cw.wal_live_len(g_trust_wal);
  for (size_t i = 0; i < nlive; i++) {
    cw_buf_t fb = {0};
    if (g_cw.wal_live_frame_at(g_trust_wal, i, &fb) != 0 || !fb.data || fb.len == 0) {
      if (fb.data) g_cw.buf_free(fb);
      continue;
    }
    uint8_t v_auth = 0, v_epi = 0, frame_cid34[34] = {0};
    if (g_cw.frame_verify(fb.data, fb.len, &v_auth, &v_epi, frame_cid34) == 0) {
      ec_cowrie_trust_meta_t m;
      memset(&m, 0, sizeof m);
      m.ok        = 1;
      m.authority = v_auth;
      m.epistemic = v_epi;
      m.tainted   = g_cw.is_tainted ? (int)g_cw.is_tainted(v_auth)
                                    : (((v_auth & (EC_COWRIE_BIT_TAINTED | EC_COWRIE_AUTH_UNTRUSTED_EXT)) != 0) ? 1 : 0);

      char src[64] = "wal_replay";
      char lbl[96] = "restored";
      int decoded_envelope = 0;

      if (g_cw.decode_json) {
        cw_buf_t jb = {0};
        if (g_cw.decode_json(fb.data, fb.len, &jb) == 0 && jb.data && jb.len > 0) {
          char *jstr = (char *)malloc(jb.len + 1);
          if (jstr) {
            memcpy(jstr, jb.data, jb.len);
            jstr[jb.len] = '\0';
            char env_cid[69] = {0};
            ec_json_get_str(jstr, "cid", env_cid, sizeof env_cid, "");
            uint8_t env_cid34[34];
            if (cw_hex_to_bytes(env_cid, env_cid34, 34)) {
              snprintf(m.cid_hex, sizeof m.cid_hex, "%s", env_cid);
              if (g_cw.alpha_handle(env_cid34, m.handle) != 0) {
                snprintf(m.handle, sizeof m.handle, "@%.10s", m.cid_hex);
              }
              ec_json_get_str(jstr, "source", src, sizeof src, "wal_replay");
              ec_json_get_str(jstr, "label",  lbl, sizeof lbl, "restored");
              ec_json_get_str(jstr, "r0",     m.r0, sizeof m.r0, "");
              ec_json_get_str(jstr, "r1",     m.r1, sizeof m.r1, "");
              m.raw_bytes  = (size_t)ec_json_get_u64(jstr, "raw_bytes", fb.len);
              m.cowr_bytes = (size_t)ec_json_get_u64(jstr, "cowr_bytes", fb.len);
              decoded_envelope = 1;
            }
            free(jstr);
          }
        }
        if (jb.data) g_cw.buf_free(jb);
      }

      if (!decoded_envelope) {
        // Fallback: direct non-envelope COWR frame persisted in WAL
        cw_bytes_to_hex(frame_cid34, 34, m.cid_hex);
        if (g_cw.alpha_handle(frame_cid34, m.handle) != 0) {
          snprintf(m.handle, sizeof m.handle, "@%.10s", m.cid_hex);
        }
        m.raw_bytes  = fb.len;
        m.cowr_bytes = fb.len;
        cw_buf_t b0 = {0};
        if (g_cw.project_lens(fb.data, fb.len, 0, 0, &b0) == 0 && b0.data && b0.len > 0) {
          size_t cp = b0.len < sizeof(m.r0) - 1 ? b0.len : sizeof(m.r0) - 1;
          memcpy(m.r0, b0.data, cp);
          m.r0[cp] = '\0';
        }
        if (b0.data) g_cw.buf_free(b0);
      }
      trust_upsert_locked(&m, src, lbl);
    }
    g_cw.buf_free(fb);
  }
}

static void cw_wal_ensure_open_locked(int create_if_missing) {
  if (!g_cw.loaded || !g_cw.wal_open || !g_cache_dir[0]) return;
  if (g_trust_wal && strcmp(g_trust_wal_dir, g_cache_dir) == 0) return;

  char wpath[400];
  snprintf(wpath, sizeof wpath, "%s/trust.cwwal", g_cache_dir);
  if (!create_if_missing) {
    struct stat st;
    if (stat(wpath, &st) != 0) return;
  } else {
    cw_mkdir_p(g_cache_dir);
  }

  if (g_trust_wal && g_cw.wal_close) {
    g_cw.wal_close(g_trust_wal);
    g_trust_wal = NULL;
    g_trust_wal_dir[0] = '\0';
  }
  cw_wal_handle_t *wh = NULL;
  if (g_cw.wal_open(wpath, 1, &wh) == 0 && wh) {
    g_trust_wal = wh;
    snprintf(g_trust_wal_dir, sizeof g_trust_wal_dir, "%s", g_cache_dir);
    cw_wal_replay_locked();
  }
}

static void cw_wal_persist_record_locked(
    const ec_cowrie_trust_meta_t *meta, const char *source, const char *label) {
  if (!g_cw.loaded || !g_cw.wal_open || !g_cw.wal_append_frame || !meta || !meta->cid_hex[0]) return;
  cw_wal_ensure_open_locked(1);
  if (!g_trust_wal) return;

  char e_src[128], e_lbl[192], e_r0[320], e_r1[1600];
  ec_json_esc((source && source[0]) ? source : "external", e_src, sizeof e_src);
  ec_json_esc((label && label[0])   ? label  : "workflow", e_lbl, sizeof e_lbl);
  ec_json_esc(meta->r0, e_r0, sizeof e_r0);
  ec_json_esc(meta->r1, e_r1, sizeof e_r1);

  char env_json[2800];
  int n = snprintf(env_json, sizeof env_json,
      "{\"cid\":\"%s\",\"source\":\"%s\",\"label\":\"%s\","
      "\"raw_bytes\":%zu,\"cowr_bytes\":%zu,\"r0\":\"%s\",\"r1\":\"%s\"}",
      meta->cid_hex, e_src, e_lbl, meta->raw_bytes, meta->cowr_bytes, e_r0, e_r1);
  if (n <= 0 || (size_t)n >= sizeof env_json) return;

  cw_buf_t frame = {0};
  if (g_cw.encode_json((const uint8_t *)env_json, (size_t)n, meta->authority, meta->epistemic, &frame) == 0 &&
      frame.data && frame.len > 0) {
    uint64_t seq = 0;
    uint8_t out_cid[34];
    g_cw.wal_append_frame(g_trust_wal, frame.data, frame.len, 1u, &seq, out_cid);
  }
  if (frame.data) g_cw.buf_free(frame);
}

int ec_cowrie_canonical_json_cid(
    const char *json, size_t json_len, uint8_t authority,
    char out_cid_hex[69], size_t *out_cowr_len) {
  if (!json || !out_cid_hex) return -1;
  out_cid_hex[0] = '\0';
  if (out_cowr_len) *out_cowr_len = 0;
  if (!ec_cowrie_available()) return -1;

  cw_buf_t frame = {0};
  int rc = g_cw.encode_json((const uint8_t *)json, json_len, authority, EC_COWRIE_EPI_OBSERVED, &frame);
  if (rc != 0 || !frame.data || frame.len == 0) {
    if (frame.data) g_cw.buf_free(frame);
    return rc > 0 ? -rc : -1;
  }
  uint8_t v_auth = 0, v_epi = 0, cid34[34] = {0};
  int vrc = g_cw.frame_verify(frame.data, frame.len, &v_auth, &v_epi, cid34);
  if (vrc == 0) {
    cw_bytes_to_hex(cid34, 34, out_cid_hex);
    if (out_cowr_len) *out_cowr_len = frame.len;
  }
  g_cw.buf_free(frame);
  return vrc == 0 ? 0 : -vrc;
}

int ec_cowrie_trust_register_json(
    const char *json, size_t json_len,
    uint8_t base_authority,
    const char *source, const char *label,
    const char *const *parent_ids, int n_parents,
    ec_cowrie_trust_meta_t *out_meta) {
  if (out_meta) memset(out_meta, 0, sizeof *out_meta);
  if (!json || json_len == 0 || n_parents < 0) return -1;
  pthread_once(&g_cw_once, cw_load_once);

  uint8_t stack_pauths[64];
  uint8_t *pauths = stack_pauths;
  if (n_parents > 64) {
    pauths = (uint8_t *)malloc((size_t)n_parents);
    if (!pauths) return -1;
  }
  size_t np = 0;
  pthread_mutex_lock(&g_cw_mu);
  cw_wal_ensure_open_locked(0);
  for (int i = 0; i < n_parents; i++) {
    int ambig = 0;
    const char *pid = parent_ids ? parent_ids[i] : NULL;
    trust_rec_t *pr = trust_find_strict_locked(pid, &ambig);
    if (pr && !ambig) {
      pauths[np++] = pr->authority;
    } else {
      pauths[np++] = (uint8_t)(EC_COWRIE_AUTH_UNTRUSTED_EXT | EC_COWRIE_BIT_TAINTED);
    }
  }
  pthread_mutex_unlock(&g_cw_mu);

  uint8_t eff_auth = ec_cowrie_propagate_authority(base_authority, pauths, np);
  if (pauths != stack_pauths) free(pauths);
  int tainted = ec_cowrie_is_tainted(eff_auth);

  ec_cowrie_trust_meta_t meta;
  memset(&meta, 0, sizeof meta);
  meta.authority = eff_auth;
  meta.epistemic = EC_COWRIE_EPI_OBSERVED;
  meta.tainted   = tainted;
  meta.raw_bytes = json_len;

  if (g_cw.loaded) {
    cw_buf_t frame = {0};
    int rc = g_cw.encode_json((const uint8_t *)json, json_len, eff_auth, EC_COWRIE_EPI_OBSERVED, &frame);
    if (rc == 0 && frame.data && frame.len > 0) {
      uint8_t v_auth = 0, v_epi = 0, cid34[34] = {0};
      if (g_cw.frame_verify(frame.data, frame.len, &v_auth, &v_epi, cid34) == 0) {
        meta.ok         = 1;
        meta.authority  = v_auth;
        meta.epistemic  = v_epi;
        meta.tainted    = ec_cowrie_is_tainted(v_auth);
        meta.cowr_bytes = frame.len;
        cw_bytes_to_hex(cid34, 34, meta.cid_hex);

        if (g_cw.alpha_handle(cid34, meta.handle) != 0) {
          snprintf(meta.handle, sizeof meta.handle, "@%.10s", meta.cid_hex);
        }

        cw_buf_t b0 = {0}, b1 = {0};
        if (g_cw.project_lens(frame.data, frame.len, EC_COWRIE_LENS_R0, 0, &b0) == 0 && b0.data && b0.len > 0) {
          size_t cp = b0.len < sizeof(meta.r0) - 1 ? b0.len : sizeof(meta.r0) - 1;
          memcpy(meta.r0, b0.data, cp);
          meta.r0[cp] = '\0';
        }
        if (b0.data) g_cw.buf_free(b0);

        if (g_cw.project_lens(frame.data, frame.len, EC_COWRIE_LENS_R1, 0, &b1) == 0 && b1.data && b1.len > 0) {
          size_t cp = b1.len < sizeof(meta.r1) - 1 ? b1.len : sizeof(meta.r1) - 1;
          memcpy(meta.r1, b1.data, cp);
          meta.r1[cp] = '\0';
        }
        if (b1.data) g_cw.buf_free(b1);
      }
    }
    if (frame.data) g_cw.buf_free(frame);
  }

  if (!meta.ok) {
    // Honest fallback without libcowrie_core: real FIPS 180-4 SHA-256 (NEVER fake 1220 COWR multihash!)
    char h64[65];
    ec_cowrie_sha256_hex(json, json_len, h64);
    snprintf(meta.cid_hex, sizeof meta.cid_hex, "%s", h64);
    snprintf(meta.handle, sizeof meta.handle, "@%.10s", h64);
    snprintf(meta.r0, sizeof meta.r0, "%s auth=0x%02x %zuB", meta.handle, eff_auth, json_len);
    meta.cowr_bytes = json_len;
    meta.ok = 1;
  }

  pthread_mutex_lock(&g_cw_mu);
  trust_upsert_locked(&meta, source, label);
  // Refresh meta taint in case existing sticky-tainted entry escalated authority
  trust_rec_t *cur = trust_find_strict_locked(meta.cid_hex, NULL);
  if (cur) {
    meta.authority = cur->authority;
    meta.tainted   = cur->tainted;
  }
  if (g_cw.loaded && strlen(meta.cid_hex) == 68) {
    cw_wal_persist_record_locked(&meta, source, label);
  }
  pthread_mutex_unlock(&g_cw_mu);

  if (out_meta) *out_meta = meta;
  return 0;
}

static int cw_action_to_code(const char *action) {
  if (!action || !action[0]) return -1;
  if (!strcmp(action, "read_only") || !strcmp(action, "read_only_safe") ||
      !strcmp(action, "search") || !strcmp(action, "preview") || !strcmp(action, "inspect")) {
    return (int)EC_COWRIE_ACT_READ_ONLY;
  }
  if (!strcmp(action, "shell_exec") || !strcmp(action, "custom_node_exec") ||
      !strcmp(action, "execute") || !strcmp(action, "run_flow")) {
    return (int)EC_COWRIE_ACT_SHELL_EXEC;
  }
  if (!strcmp(action, "cred_read")) {
    return (int)EC_COWRIE_ACT_CRED_READ;
  }
  if (!strcmp(action, "fs_write") || !strcmp(action, "model_install") || !strcmp(action, "save")) {
    return (int)EC_COWRIE_ACT_FS_WRITE;
  }
  if (!strcmp(action, "net_exfil") || !strcmp(action, "webhook_post") ||
      !strcmp(action, "publish") || !strcmp(action, "payment")) {
    return (int)EC_COWRIE_ACT_NET_EXFIL;
  }
  return -1;
}

static const char *cw_canonical_lease_action(const char *action) {
  if (!action || !action[0]) return "";
  if (!strcmp(action, "custom_node_exec") || !strcmp(action, "execute") || !strcmp(action, "run_flow")) return "shell_exec";
  if (!strcmp(action, "model_install") || !strcmp(action, "save")) return "fs_write";
  if (!strcmp(action, "webhook_post")) return "net_exfil";
  return action;
}

static int cw_nonce_is_burned_locked(const uint8_t nonce[16], uint64_t now_secs) {
  for (int i = 0; i < EC_NONCE_MAX; i++) {
    if (!g_nonces[i].used) continue;
    if (g_nonces[i].expiry_unix_secs + 30ULL < now_secs) {
      g_nonces[i].used = 0;
      continue;
    }
    if (memcmp(g_nonces[i].nonce, nonce, 16) == 0) return 1;
  }
  return 0;
}

static void cw_nonce_burn_locked(const uint8_t nonce[16], uint64_t expiry_unix_secs) {
  int slot = -1;
  for (int i = 0; i < EC_NONCE_MAX; i++) {
    if (!g_nonces[i].used) { slot = i; break; }
  }
  if (slot < 0) {
    slot = g_nonce_next % EC_NONCE_MAX;
    g_nonce_next = (slot + 1) % EC_NONCE_MAX;
  }
  g_nonces[slot].used = 1;
  memcpy(g_nonces[slot].nonce, nonce, 16);
  g_nonces[slot].expiry_unix_secs = expiry_unix_secs;
}

static int cw_verify_cap_v2_auth(
    const ec_cowrie_gate_auth_t *auth,
    int act_code,
    const uint8_t *tainted_cids_flat, size_t n_tainted_cids,
    const uint8_t session_root_cid_34[34],
    uint64_t now_secs,
    char *err_detail, size_t err_cap) {
  if (!g_cw.loaded || !g_cw.cap_v2_verify || !g_cw.canonical_args_hash) {
    snprintf(err_detail, err_cap, "cowrie_v131_unavailable");
    return -EC_COWRIE_ERR_INVALID_CONTRACT;
  }
  if (act_code <= 0 || n_tainted_cids == 0) {
    snprintf(err_detail, err_cap, "invalid_action_or_target");
    return -EC_COWRIE_ERR_INVALID_CONTRACT;
  }

  uint8_t owner_pk[32];
  int has_pk = 0;
  pthread_mutex_lock(&g_cw_mu);
  cw_load_owner_keys_from_env_or_dir_locked();
  if (g_has_owner_pk) {
    memcpy(owner_pk, g_owner_pk, 32);
    has_pk = 1;
  }
  pthread_mutex_unlock(&g_cw_mu);
  if (!has_pk) {
    snprintf(err_detail, err_cap, "owner_pubkey_not_configured");
    return -EC_COWRIE_ERR_AUTH_MAC_MISMATCH;
  }

  // Copy cap_v2 JSON slice to NUL-terminated buffer for safe cursor parsing
  size_t clen = auth->cap_v2_len > 0 ? auth->cap_v2_len : strlen(auth->cap_v2_json);
  if (clen < 2 || clen > 65536) {
    snprintf(err_detail, err_cap, "cap_v2_bad_length");
    return -EC_COWRIE_ERR_INVALID_CONTRACT;
  }
  char *cbuf = (char *)malloc(clen + 1);
  if (!cbuf) return -EC_COWRIE_ERR_INTERNAL;
  memcpy(cbuf, auth->cap_v2_json, clen);
  cbuf[clen] = '\0';

  char cid_hex[80] = {0}, nonce_hex[40] = {0}, sig_hex[144] = {0};
  char cap_tool[128] = {0}, cap_dest[128] = {0}, cap_sess[128] = {0};
  ec_json_get_str(cbuf, "target_cid", cid_hex, sizeof cid_hex, "");
  ec_json_get_str(cbuf, "nonce",      nonce_hex, sizeof nonce_hex, "");
  ec_json_get_str(cbuf, "signature",  sig_hex, sizeof sig_hex, "");
  ec_json_get_str(cbuf, "tool",       cap_tool, sizeof cap_tool, "");
  ec_json_get_str(cbuf, "dest",       cap_dest, sizeof cap_dest, "");
  if (!cap_dest[0]) ec_json_get_str(cbuf, "destination", cap_dest, sizeof cap_dest, "");
  ec_json_get_str(cbuf, "sess",       cap_sess, sizeof cap_sess, "");
  if (!cap_sess[0]) ec_json_get_str(cbuf, "session_id", cap_sess, sizeof cap_sess, "");
  uint64_t issued_at = ec_json_get_u64(cbuf, "issued_at", 0);
  uint64_t expiry    = ec_json_get_u64(cbuf, "expiry", 0);
  if (expiry == 0) expiry = ec_json_get_u64(cbuf, "expires_at", 0);
  free(cbuf);

  const char *exp_tool = (auth->tool && auth->tool[0]) ? auth->tool : "";
  const char *exp_dest = (auth->destination && auth->destination[0]) ? auth->destination : "eureka-creative";
  const char *exp_sess = (auth->session_id && auth->session_id[0]) ? auth->session_id : "eureka-creative-session";
  if ((cap_tool[0] && exp_tool[0] && strcmp(cap_tool, exp_tool) != 0) ||
      (cap_dest[0] && strcmp(cap_dest, exp_dest) != 0) ||
      (cap_sess[0] && strcmp(cap_sess, exp_sess) != 0)) {
    snprintf(err_detail, err_cap, "cap_v2_binding_mismatch");
    return -EC_COWRIE_ERR_AUTH_MAC_MISMATCH;
  }
  const char *use_tool = exp_tool[0] ? exp_tool : cap_tool;
  if (!use_tool[0]) {
    snprintf(err_detail, err_cap, "cap_v2_missing_tool");
    return -EC_COWRIE_ERR_INVALID_CONTRACT;
  }

  uint8_t target_cid[34] = {0};
  if (cid_hex[0]) {
    if (!cw_hex_to_bytes(cid_hex, target_cid, 34)) {
      snprintf(err_detail, err_cap, "cap_v2_bad_target_cid");
      return -EC_COWRIE_ERR_INVALID_CONTRACT;
    }
    int matches_single = (n_tainted_cids == 1 && memcmp(target_cid, tainted_cids_flat, 34) == 0);
    int matches_root   = (memcmp(target_cid, session_root_cid_34, 34) == 0);
    if (!matches_single && !matches_root) {
      snprintf(err_detail, err_cap, "cap_v2_target_cid_mismatch");
      return -EC_COWRIE_ERR_AUTH_MAC_MISMATCH;
    }
  } else {
    memcpy(target_cid, (n_tainted_cids == 1) ? tainted_cids_flat : session_root_cid_34, 34);
  }

  uint8_t nonce[16], sig[64], args_hash[32];
  if (!cw_hex_to_bytes(nonce_hex, nonce, 16) || !cw_hex_to_bytes(sig_hex, sig, 64)) {
    snprintf(err_detail, err_cap, "cap_v2_bad_nonce_or_signature");
    return -EC_COWRIE_ERR_INVALID_CONTRACT;
  }

  const char *aj = (auth->args_json && auth->args_json[0]) ? auth->args_json : "{}";
  size_t alen = auth->args_json_len > 0 ? auth->args_json_len : strlen(aj);
  int ah_rc = g_cw.canonical_args_hash((const uint8_t *)aj, alen, args_hash);
  if (ah_rc != 0) {
    snprintf(err_detail, err_cap, "cap_v2_invalid_args_json");
    return -ah_rc;
  }

  pthread_mutex_lock(&g_cw_mu);
  int replayed = cw_nonce_is_burned_locked(nonce, now_secs);
  pthread_mutex_unlock(&g_cw_mu);
  if (replayed) {
    snprintf(err_detail, err_cap, "cap_v2_nonce_replayed");
    return -EC_COWRIE_ERR_AUTH_MAC_MISMATCH;
  }

  int vrc = g_cw.cap_v2_verify(
      owner_pk, target_cid, (uint8_t)act_code,
      (const uint8_t *)use_tool, strlen(use_tool),
      args_hash,
      (const uint8_t *)exp_dest, strlen(exp_dest),
      (const uint8_t *)exp_sess, strlen(exp_sess),
      issued_at, expiry, nonce, sig, now_secs, 300ULL);
  if (vrc != 0) {
    const char *ename = g_cw.err_name ? g_cw.err_name(vrc) : "ERR_AUTH_MAC_MISMATCH";
    snprintf(err_detail, err_cap, "cap_v2_verify_%s", ename);
    return -vrc;
  }

  pthread_mutex_lock(&g_cw_mu);
  if (cw_nonce_is_burned_locked(nonce, now_secs)) {
    pthread_mutex_unlock(&g_cw_mu);
    snprintf(err_detail, err_cap, "cap_v2_nonce_replayed");
    return -EC_COWRIE_ERR_AUTH_MAC_MISMATCH;
  }
  cw_nonce_burn_locked(nonce, expiry);
  pthread_mutex_unlock(&g_cw_mu);
  return 0;
}

static int cw_verify_lease_v1_auth(
    const ec_cowrie_gate_auth_t *auth,
    const char *action,
    const uint8_t session_root_32[32],
    int tainted,
    uint64_t now_secs,
    char *err_detail, size_t err_cap) {
  if (!g_cw.loaded || !g_cw.lease_v1_verify_json) {
    snprintf(err_detail, err_cap, "cowrie_v131_unavailable");
    return -EC_COWRIE_ERR_INVALID_CONTRACT;
  }

  uint8_t owner_pk[32], hr_pk[32];
  int has_pk = 0, has_hr = 0;
  pthread_mutex_lock(&g_cw_mu);
  cw_load_owner_keys_from_env_or_dir_locked();
  if (g_has_owner_pk) { memcpy(owner_pk, g_owner_pk, 32); has_pk = 1; }
  if (g_has_hr_pk)    { memcpy(hr_pk,    g_hr_pk,    32); has_hr = 1; }
  pthread_mutex_unlock(&g_cw_mu);
  if (!has_pk) {
    snprintf(err_detail, err_cap, "owner_pubkey_not_configured");
    return -EC_COWRIE_ERR_AUTH_MAC_MISMATCH;
  }

  size_t llen = auth->lease_v1_len > 0 ? auth->lease_v1_len : strlen(auth->lease_v1_json);
  if (llen < 2 || llen > 65536) {
    snprintf(err_detail, err_cap, "lease_v1_bad_length");
    return -EC_COWRIE_ERR_INVALID_CONTRACT;
  }
  char *lbuf = (char *)malloc(llen + 1);
  if (!lbuf) return -EC_COWRIE_ERR_INTERNAL;
  memcpy(lbuf, auth->lease_v1_json, llen);
  lbuf[llen] = '\0';

  const char *subj = (auth->session_id && auth->session_id[0]) ? auth->session_id : "eureka-creative-session";
  int vrc = g_cw.lease_v1_verify_json(
      owner_pk, has_hr ? hr_pk : NULL,
      (const uint8_t *)lbuf, llen,
      (const uint8_t *)subj, strlen(subj),
      now_secs);
  if (vrc != 0) {
    free(lbuf);
    const char *ename = g_cw.err_name ? g_cw.err_name(vrc) : "ERR_AUTH_MAC_MISMATCH";
    snprintf(err_detail, err_cap, "lease_v1_verify_%s", ename);
    return -vrc;
  }

  // Enforce action scope against lease's allowed_actions[]
  const char *canon_act = cw_canonical_lease_action(action);
  char allowed_acts[16][48];
  int na = ec_json_get_str_array(lbuf, "allowed_actions", &allowed_acts[0][0], 48, 16);
  int act_allowed = 0;
  for (int i = 0; i < na; i++) {
    if (strcmp(allowed_acts[i], action) == 0 || strcmp(allowed_acts[i], canon_act) == 0) {
      act_allowed = 1;
      break;
    }
  }
  if (!act_allowed) {
    free(lbuf);
    snprintf(err_detail, err_cap, "lease_v1_action_not_allowed");
    return -EC_COWRIE_ERR_TAINTED_EXEC_BLOCKED;
  }

  // Enforce taint-root freshness: lease must be bound to the current taint snapshot!
  if (tainted) {
    char lease_troot[80] = {0}, cur_troot[65] = {0};
    ec_json_get_str(lbuf, "taint_root_at_issue", lease_troot, sizeof lease_troot, "");
    cw_bytes_to_hex(session_root_32, 32, cur_troot);
    if (!lease_troot[0] || strcmp(lease_troot, cur_troot) != 0) {
      free(lbuf);
      snprintf(err_detail, err_cap, "lease_v1_taint_root_stale");
      return -EC_COWRIE_ERR_TAINTED_EXEC_BLOCKED;
    }
  }

  // Optional workspace path confinement via cowrie_lease_check_path when args contain "path"
  if (g_cw.lease_check_path && auth->args_json && auth->args_json[0]) {
    size_t alen = auth->args_json_len > 0 ? auth->args_json_len : strlen(auth->args_json);
    char *abuf = (char *)malloc(alen + 1);
    if (abuf) {
      memcpy(abuf, auth->args_json, alen);
      abuf[alen] = '\0';
      char raw_path[512] = {0};
      ec_json_get_str(abuf, "path", raw_path, sizeof raw_path, "");
      free(abuf);
      if (raw_path[0]) {
        char ws_root[512] = {0};
        ec_json_get_str(lbuf, "workspace_root", ws_root, sizeof ws_root, "");
        const char *dg_s = NULL;
        size_t dg_len = 0;
        ec_json_get_raw_val(lbuf, "denied_path_globs", &dg_s, &dg_len);
        cw_buf_t cp_out = {0};
        int cprc = g_cw.lease_check_path(
            (const uint8_t *)ws_root, strlen(ws_root),
            (const uint8_t *)raw_path, strlen(raw_path),
            (const uint8_t *)dg_s, dg_len,
            &cp_out);
        int path_ok = 0;
        if (cprc == 0 && cp_out.data && cp_out.len > 0) {
          char *pstr = (char *)malloc(cp_out.len + 1);
          if (pstr) {
            memcpy(pstr, cp_out.data, cp_out.len);
            pstr[cp_out.len] = '\0';
            path_ok = ec_json_get_bool(pstr, "allowed_t1", 0);
            free(pstr);
          }
        }
        if (cp_out.data) g_cw.buf_free(cp_out);
        if (!path_ok) {
          free(lbuf);
          snprintf(err_detail, err_cap, "lease_v1_path_confined");
          return -EC_COWRIE_ERR_TAINTED_EXEC_BLOCKED;
        }
      }
    }
  }

  free(lbuf);
  return 0;
}

int ec_cowrie_trust_gate_json(
    const char *action,
    const char *const *arg_ids, int n_args,
    const ec_cowrie_gate_auth_t *auth,
    char *out_json, size_t out_cap) {
  pthread_once(&g_cw_once, cw_load_once);
  const char *act = (action && action[0]) ? action : "unknown";
  int act_code = cw_action_to_code(act);
  int ro = (act_code == (int)EC_COWRIE_ACT_READ_ONLY) ? 1 : 0;

  char e_act[128];
  ec_json_esc(act, e_act, sizeof e_act);

  // ASTRA P0: Unconditionally reject legacy unsigned owner_override: true!
  if (auth && auth->legacy_unsigned_override_attempted) {
    snprintf(out_json, out_cap,
        "{\"ok\":false,\"allowed\":false,\"error\":\"ERR_TAINTED_EXECUTION_BLOCKED\","
        "\"code\":%d,\"action\":\"%s\",\"reason\":\"unsigned_owner_override_removed\","
        "\"cap_v2_or_lease_v1_required\":true}",
        EC_COWRIE_ERR_TAINTED_EXEC_BLOCKED, e_act);
    return 403;
  }

  uint8_t stack_pauths[64];
  uint8_t *pauths = stack_pauths;
  size_t alloc_n = (n_args > 0) ? (size_t)n_args : 1u;
  if (alloc_n > 64) {
    pauths = (uint8_t *)malloc(alloc_n);
    if (!pauths) {
      snprintf(out_json, out_cap, "{\"ok\":false,\"allowed\":false,\"error\":\"ERR_ALLOC_LIMIT\"}");
      return 403;
    }
  }

  uint8_t *tainted_cids = (uint8_t *)malloc(alloc_n * 34u);
  size_t n_tainted_cids = 0;
  size_t np = 0;
  char tainted_src[96] = {0};
  int unknown_args = 0;

  pthread_mutex_lock(&g_cw_mu);
  cw_wal_ensure_open_locked(0);
  if (n_args <= 0 && !ro) {
    pauths[np++] = (uint8_t)(EC_COWRIE_AUTH_UNTRUSTED_EXT | EC_COWRIE_BIT_TAINTED);
    unknown_args++;
    snprintf(tainted_src, sizeof tainted_src, "<empty_lineage>");
  } else {
    for (int i = 0; i < n_args; i++) {
      const char *aid = arg_ids ? arg_ids[i] : NULL;
      int ambig = 0;
      trust_rec_t *r = (aid && aid[0]) ? trust_find_strict_locked(aid, &ambig) : NULL;
      if (r && !ambig) {
        pauths[np++] = r->authority;
        if (r->tainted) {
          if (!tainted_src[0]) {
            snprintf(tainted_src, sizeof tainted_src, "%s (%s)", r->handle, r->source);
          }
          if (tainted_cids && cw_hex_to_bytes(r->cid_hex, tainted_cids + n_tainted_cids * 34u, 34)) {
            n_tainted_cids++;
          }
        }
      } else {
        pauths[np++] = (uint8_t)(EC_COWRIE_AUTH_UNTRUSTED_EXT | EC_COWRIE_BIT_TAINTED);
        unknown_args++;
        if (!tainted_src[0]) {
          snprintf(tainted_src, sizeof tainted_src, "%s (%s)",
                   (aid && aid[0]) ? aid : "<null>",
                   ambig ? "ambiguous_collision" : "unknown_id");
        }
      }
    }
  }
  pthread_mutex_unlock(&g_cw_mu);

  uint8_t eff_auth = ec_cowrie_propagate_authority(EC_COWRIE_AUTH_VERIFIED_TOOL, pauths, np);
  if (pauths != stack_pauths) free(pauths);
  int tainted = ec_cowrie_is_tainted(eff_auth);

  char e_src[160];
  ec_json_esc(tainted_src, e_src, sizeof e_src);

  const char *auth_kind = "none";
  char auth_err[128] = "cap_v2_or_lease_v1_required";

  if (tainted && !ro) {
    int granted = 0;
    if (unknown_args == 0 && auth && n_tainted_cids > 0 && tainted_cids) {
      uint64_t now_secs = (uint64_t)time(NULL);
      uint8_t sess_root_32[32] = {0}, sess_root_cid_34[34] = {0};
      if (g_cw.loaded && g_cw.session_taint_root) {
        g_cw.session_taint_root(tainted_cids, n_tainted_cids, sess_root_32, sess_root_cid_34);
      }
      if (auth->cap_v2_json && auth->cap_v2_json[0]) {
        if (cw_verify_cap_v2_auth(auth, act_code, tainted_cids, n_tainted_cids,
                                  sess_root_cid_34, now_secs, auth_err, sizeof auth_err) == 0) {
          granted = 1;
          auth_kind = "cap_v2";
        }
      } else if (auth->lease_v1_json && auth->lease_v1_json[0]) {
        if (cw_verify_lease_v1_auth(auth, act, sess_root_32, tainted, now_secs,
                                    auth_err, sizeof auth_err) == 0) {
          granted = 1;
          auth_kind = "lease_v1";
        }
      }
    } else if (unknown_args > 0) {
      snprintf(auth_err, sizeof auth_err, "unknown_or_ambiguous_lineage");
    }

    if (!granted) {
      free(tainted_cids);
      char e_reason[160];
      ec_json_esc(auth_err, e_reason, sizeof e_reason);
      snprintf(out_json, out_cap,
          "{\"ok\":false,\"allowed\":false,\"error\":\"ERR_TAINTED_EXECUTION_BLOCKED\","
          "\"code\":%d,\"action\":\"%s\",\"effective_authority\":%u,\"tainted\":true,"
          "\"tainted_source\":\"%s\",\"checked_args\":%zu,\"unknown_args\":%d,"
          "\"reason\":\"%s\",\"cap_v2_or_lease_v1_required\":true}",
          EC_COWRIE_ERR_TAINTED_EXEC_BLOCKED, e_act, (unsigned)eff_auth,
          e_src, np, unknown_args, e_reason);
      return 403;
    }
  }

  free(tainted_cids);
  snprintf(out_json, out_cap,
      "{\"ok\":true,\"allowed\":true,\"action\":\"%s\",\"effective_authority\":%u,"
      "\"tainted\":%s,\"tainted_source\":\"%s\",\"read_only\":%s,\"authorized_by\":\"%s\","
      "\"checked_args\":%zu,\"unknown_args\":%d}",
      e_act, (unsigned)eff_auth, tainted ? "true" : "false", e_src,
      ro ? "true" : "false", auth_kind, np, unknown_args);
  return 200;
}

int ec_cowrie_trust_triage_json(char *out_json, size_t out_cap) {
  if (!out_json || out_cap < 64) return -1;
  pthread_once(&g_cw_once, cw_load_once);
  int avail = g_cw.loaded;
  int shani = avail ? g_cw.shani : 0;

  pthread_mutex_lock(&g_cw_mu);
  cw_wal_ensure_open_locked(0);
  size_t wal_cnt = (g_trust_wal && g_cw.wal_len) ? g_cw.wal_len(g_trust_wal) : 0;
  int pos = snprintf(out_json, out_cap,
      "{\"ok\":true,\"cowrie_enabled\":%s,\"cowrie_shani\":%s,\"wal_entries\":%zu,\"count\":%d,\"entries\":[",
      avail ? "true" : "false",
      shani ? "true" : "false",
      wal_cnt, g_trust_count);
  int emitted = 0;
  for (int i = 0; i < EC_TRUST_MAX && (size_t)pos + 512 < out_cap; i++) {
    const trust_rec_t *r = &g_trust[i];
    if (!r->used) continue;
    char e_src[96], e_lbl[128], e_r0[256];
    ec_json_esc(r->source, e_src, sizeof e_src);
    ec_json_esc(r->label,  e_lbl, sizeof e_lbl);
    ec_json_esc(r->r0,     e_r0,  sizeof e_r0);
    pos += snprintf(out_json + pos, out_cap - (size_t)pos,
        "%s{\"handle\":\"%s\",\"cid\":\"%s\",\"authority\":%u,\"tainted\":%s,"
        "\"source\":\"%s\",\"label\":\"%s\",\"raw_bytes\":%zu,\"cowr_bytes\":%zu,\"r0\":\"%s\"}",
        emitted ? "," : "", r->handle, r->cid_hex, (unsigned)r->authority,
        r->tainted ? "true" : "false", e_src, e_lbl, r->raw_bytes, r->cowr_bytes, e_r0);
    emitted++;
  }
  pos += snprintf(out_json + pos, out_cap - (size_t)pos, "]}");
  pthread_mutex_unlock(&g_cw_mu);
  return pos;
}

int ec_cowrie_lens_response_json(
    const char *target,
    const char *raw_json, size_t raw_len,
    uint8_t authority, int tier,
    char *out_json, size_t out_cap) {
  if (!target || !raw_json || !out_json || out_cap < 256) return -1;
  pthread_once(&g_cw_once, cw_load_once);
  if (tier < EC_COWRIE_LENS_R0 || tier > EC_COWRIE_LENS_R2_COMPACT) {
    tier = EC_COWRIE_LENS_R2;
  }
  const char *tier_name = (tier == EC_COWRIE_LENS_R0)         ? "r0" :
                          (tier == EC_COWRIE_LENS_R1)         ? "r1" :
                          (tier == EC_COWRIE_LENS_R2)         ? "r2" :
                          (tier == EC_COWRIE_LENS_R3)         ? "r3" :
                                                                "r2_compact";

  char cid_hex[69] = {0};
  char handle[24]  = {0};
  size_t cowr_len  = raw_len;
  size_t lens_len  = raw_len;
  char *lens_esc   = NULL;

  if (g_cw.loaded) {
    cw_buf_t frame = {0};
    int rc = g_cw.encode_json((const uint8_t *)raw_json, raw_len, authority, EC_COWRIE_EPI_OBSERVED, &frame);
    if (rc == 0 && frame.data && frame.len > 0) {
      cowr_len = frame.len;
      uint8_t va = 0, ve = 0, cid34[34] = {0};
      if (g_cw.frame_verify(frame.data, frame.len, &va, &ve, cid34) == 0) {
        cw_bytes_to_hex(cid34, 34, cid_hex);
        if (g_cw.alpha_handle(cid34, handle) != 0) {
          snprintf(handle, sizeof handle, "@%.10s", cid_hex);
        }
      }

      cw_buf_t lb = {0};
      int lrc = (tier == EC_COWRIE_LENS_R2_COMPACT && g_cw.project_r2_compact)
          ? g_cw.project_r2_compact(frame.data, frame.len, &lb)
          : g_cw.project_lens(frame.data, frame.len,
                              (uint8_t)(tier == EC_COWRIE_LENS_R2_COMPACT ? EC_COWRIE_LENS_R2 : tier),
                              0, &lb);
      if (lrc == 0 && lb.data) {
        lens_len = lb.len;
        char *lstr = (char *)malloc(lb.len + 1);
        size_t ecap = lb.len * 2 + 64;
        if (ecap > out_cap - 512) ecap = out_cap - 512;
        lens_esc = (char *)malloc(ecap);
        if (lstr && lens_esc) {
          memcpy(lstr, lb.data, lb.len);
          lstr[lb.len] = '\0';
          ec_json_esc(lstr, lens_esc, ecap);
        }
        free(lstr);
      }
      if (lb.data) g_cw.buf_free(lb);
    }
    if (frame.data) g_cw.buf_free(frame);
  }

  if (!lens_esc) {
    // Honest fallback without libcowrie_core: real FIPS 180-4 SHA-256 (no fake 1220 COWR multihash)
    char h64[65];
    ec_cowrie_sha256_hex(raw_json, raw_len, h64);
    snprintf(cid_hex, sizeof cid_hex, "%s", h64);
    snprintf(handle, sizeof handle, "@%.10s", h64);
    size_t ecap = raw_len * 2 + 64;
    if (ecap > out_cap - 512) ecap = out_cap - 512;
    lens_esc = (char *)malloc(ecap);
    if (!lens_esc) return -1;
    ec_json_esc(raw_json, lens_esc, ecap);
    lens_len = raw_len;
  }

  double red_pct = (raw_len > 0) ? (100.0 * (1.0 - ((double)lens_len / (double)raw_len))) : 0.0;
  int n = snprintf(out_json, out_cap,
      "{\"ok\":true,\"target\":\"%s\",\"tier\":\"%s\","
      "\"cowrie_enabled\":%s,\"cowrie_shani\":%s,"
      "\"cid\":\"%s\",\"handle\":\"%s\","
      "\"raw_bytes\":%zu,\"cowr_bytes\":%zu,\"lens_bytes\":%zu,"
      "\"reduction_pct\":%.1f,\"lens\":\"%s\"}",
      target, tier_name,
      g_cw.loaded ? "true" : "false",
      (g_cw.loaded && g_cw.shani) ? "true" : "false",
      cid_hex, handle, raw_len, cowr_len, lens_len, red_pct, lens_esc);
  free(lens_esc);
  return n;
}
