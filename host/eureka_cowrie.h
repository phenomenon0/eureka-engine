// host/eureka_cowrie.h — Shared Cowrie v1.3.1 C11 dlopen Bridge for Eureka Engine
//
// Zero compile-time Rust dependency (-ldl only). Resolves libcowrie_core strictly via:
//   1. $COWRIE_LIB (explicit override)
//   2. Executable directory ($ORIGIN on Linux, @executable_path on macOS, exe dir on Windows)
//   3. Standard dynamic linker search ("libcowrie_core.{so,dylib}" / "cowrie_core.dll")
//
// ZERO hardcoded developer paths (/home/omen/.local/lib, /tmp/...).
// ZERO non-cryptographic FNV-1a fake CID fallbacks: when libcowrie_core is absent or
// lacks v1.3.1 strict StatePage symbols, StatePage / cryptographic APIs fail closed.
//
// Exact C-ABI parity with cowrie/crates/cowrie-core/include/cowrie.h & src/ffi.rs (v1.3.1).
#ifndef EUREKA_COWRIE_H
#define EUREKA_COWRIE_H

#include <dlfcn.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#elif defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Out-of-band authority & causal taint bitmask (Plane D) */
#ifndef COWRIE_AUTH_SYS_POLICY
#define COWRIE_AUTH_SYS_POLICY     0x01u
#define COWRIE_AUTH_VERIFIED_TOOL  0x02u
#define COWRIE_AUTH_UNTRUSTED_EXT  0x04u
#define COWRIE_AUTH_MODEL_SYNTH    0x08u
#define COWRIE_BIT_TAINTED         0x80u
#endif

/* Epistemic classes */
#ifndef COWRIE_EPI_OBSERVED
#define COWRIE_EPI_OBSERVED        0x01u
#define COWRIE_EPI_DERIVED         0x02u
#define COWRIE_EPI_ESTIMATED       0x03u
#endif

/* StatePage KV quantization / SSM dtype tags */
#ifndef COWRIE_KV_FP16
#define COWRIE_KV_FP16             0u
#define COWRIE_KV_Q4_0             1u
#define COWRIE_KV_Q8_0             2u
#define COWRIE_KV_F32              3u
#define COWRIE_SSM_FP16            0u
#define COWRIE_SSM_BF16            1u
#define COWRIE_SSM_FP32            2u
#endif

/* Plane B lens tiers & Plane D action codes */
#ifndef COWRIE_LENS_R0
#define COWRIE_LENS_R0             0u
#define COWRIE_LENS_R1             1u
#define COWRIE_LENS_R2             2u
#define COWRIE_LENS_R3             3u
#define COWRIE_ACT_READ_ONLY       0u
#define COWRIE_ACT_SHELL_EXEC      1u
#define COWRIE_ACT_CRED_READ       2u
#define COWRIE_ACT_FS_WRITE        3u
#define COWRIE_ACT_NET_EXFIL       4u
#endif

/* Exact CowrieError codes from cowrie-core/src/ffi.rs (v1.3.1: 0..=33) */
#define EUREKA_COWRIE_OK                           0
#define EUREKA_COWRIE_ERR_TRUNCATED                1
#define EUREKA_COWRIE_ERR_BAD_MAGIC                2
#define EUREKA_COWRIE_ERR_NON_ZERO_PAD            20
#define EUREKA_COWRIE_ERR_CORRUPT_TRAILER         21
#define EUREKA_COWRIE_ERR_ROOT_MISMATCH           22
#define EUREKA_COWRIE_ERR_MODEL_MISMATCH          23
#define EUREKA_COWRIE_ERR_STATEPAGE_HASH_MISMATCH 24
#define EUREKA_COWRIE_ERR_TAINTED_EXEC_BLOCKED    25
#define EUREKA_COWRIE_ERR_INVALID_JSON            26
#define EUREKA_COWRIE_ERR_INVALID_CONTRACT        27
#define EUREKA_COWRIE_ERR_IO                      28
#define EUREKA_COWRIE_ERR_KV_QUANT_MISMATCH       29
#define EUREKA_COWRIE_ERR_SSM_DTYPE_MISMATCH      30
#define EUREKA_COWRIE_ERR_RUNTIME_MISMATCH        31
#define EUREKA_COWRIE_ERR_AUTH_MAC_MISMATCH       32
#define EUREKA_COWRIE_ERR_INTERNAL                33

#ifndef COWRIE_H
typedef struct CowrieBuf {
  uint8_t* data;
  size_t   len;
  size_t   cap;
} CowrieBuf;

typedef struct CowrieStatePageHandle CowrieStatePageHandle;
typedef struct CowrieWalHandle       CowrieWalHandle;
#endif

typedef struct {
  int   state;        /* 0 = uninitialized, 1 = loaded, -1 = unavailable */
  int   sp_ready;     /* 1 iff strict v1.3.1 StatePage ABI loaded (open_strict + probe_header + save_ext_opts) */
  int   wal_ready;    /* 1 iff .cwwal WAL ABI loaded */
  int   trust_ready;  /* 1 iff Cap V2 + Autonomy Lease V1 ABI loaded */
  void* dl;
  char  loaded_path[1024];

  /* Core / memory / crypto */
  void        (*buf_free)(CowrieBuf buf);
  void        (*free_string)(char* ptr); /* optional: v1.3.1 uses static/borrowed strings + CowrieBuf */
  const char* (*err_name)(int code);
  int         (*sha256_hex)(const uint8_t* data, size_t len, char* out_hex_65);
  int         (*model_fingerprint)(const char* path_cstr, char* out_hex_65);
  uint8_t     (*has_shani)(void);

  /* Plane A: Canonical COWR frames */
  int (*frame_verify)(const uint8_t* data, size_t len, uint8_t* out_auth, uint8_t* out_epi, uint8_t* out_cid_34);
  int (*encode_json)(const uint8_t* json_utf8, size_t json_len, uint8_t authority, uint8_t epistemic, CowrieBuf* out_buf);
  int (*decode_to_json)(const uint8_t* data, size_t len, CowrieBuf* out_buf);

  /* Plane B: Deterministic progressive lenses & Alpha32 handles */
  int (*project_lens)(const uint8_t* frame_data, size_t frame_len, uint8_t tier, size_t tensor_count, CowrieBuf* out_buf);
  int (*project_r2_compact)(const uint8_t* frame_data, size_t frame_len, CowrieBuf* out_buf);
  int (*extract_field)(const uint8_t* frame_data, size_t frame_len, const uint8_t* path_utf8, size_t path_len, CowrieBuf* out_buf);
  int (*alpha_handle)(const uint8_t* cid_34, char* out_handle_12);
  int (*project_virtual_atlas)(const uint8_t* frame_data, size_t frame_len, size_t max_chars, CowrieBuf* out_buf);
  int (*query_frame_slice)(
      const uint8_t* frame_data, size_t frame_len,
      const uint8_t* pointer_utf8, size_t pointer_len,
      const uint8_t* grep_utf8, size_t grep_len,
      size_t line_start, size_t line_end,
      size_t offset, size_t max_chars,
      CowrieBuf* out_buf);

  /* Plane C Profile A: v1.3.1 strict StatePages (NO unpinned open_full/open_checked!) */
  int (*sp_save_ext_opts)(
      const char*    path_cstr,
      const char*    model_sha_cstr,
      const char*    doc_cid_cstr,
      const char*    runtime_id_cstr,
      uint16_t       layout_ver,
      uint32_t       ctx_tokens,
      uint8_t        kv_quant,
      uint8_t        ssm_dtype,
      const uint8_t* state_data,
      size_t         state_len,
      uint8_t        durable);
  int (*sp_save_ext)(
      const char*    path_cstr,
      const char*    model_sha_cstr,
      const char*    doc_cid_cstr,
      const char*    runtime_id_cstr,
      uint16_t       layout_ver,
      uint32_t       ctx_tokens,
      uint8_t        kv_quant,
      uint8_t        ssm_dtype,
      const uint8_t* state_data,
      size_t         state_len);
  int (*sp_open_strict)(
      const char*             path_cstr,
      const char*             expected_model_sha_cstr,
      const char*             expected_doc_cid_cstr,
      const char*             expected_runtime_id_cstr,
      int                     expected_kv_quant,
      int                     expected_ssm_dtype,
      uint8_t                 verify_hash,
      CowrieStatePageHandle** out_handle);
  int (*sp_probe_header)(
      const char* path_cstr,
      const char* expected_model_sha_cstr,
      const char* expected_doc_cid_cstr,
      const char* expected_runtime_id_cstr,
      int         expected_kv_quant,
      int         expected_ssm_dtype,
      uint32_t*   out_ctx_tokens,
      uint64_t*   out_state_len);
  const uint8_t* (*sp_data)(const CowrieStatePageHandle* handle); /* C-ABI: cowrie_statepage_data */
  size_t         (*sp_len)(const CowrieStatePageHandle* handle);  /* C-ABI: cowrie_statepage_len */
  uint32_t       (*sp_ctx_tokens)(const CowrieStatePageHandle* handle);
  uint8_t        (*sp_kv_quant)(const CowrieStatePageHandle* handle);
  uint8_t        (*sp_ssm_dtype)(const CowrieStatePageHandle* handle);
  uint8_t        (*sp_hmac_verified)(const CowrieStatePageHandle* handle);
  uint8_t        (*sp_hash_mode)(const CowrieStatePageHandle* handle);
  const char*    (*sp_model_sha)(const CowrieStatePageHandle* handle);
  const char*    (*sp_doc_cid)(const CowrieStatePageHandle* handle);
  const char*    (*sp_state_sha)(const CowrieStatePageHandle* handle);
  void           (*sp_close)(CowrieStatePageHandle* handle);

  /* Plane D: Causal taint, Ed25519 Capability V2 & Autonomy Leases V1 */
  uint8_t (*propagate_authority)(uint8_t base_auth, const uint8_t* parent_auths, size_t num_parents);
  uint8_t (*is_tainted)(uint8_t authority);
  int (*ed25519_pubkey)(const uint8_t* seed_32, uint8_t* out_pubkey_32);
  int (*canonical_args_hash)(const uint8_t* args_json_utf8, size_t args_json_len, uint8_t* out_hash_32);
  int (*session_taint_root)(const uint8_t* cids_34_flat, size_t cid_count, uint8_t* out_root_32, uint8_t* out_root_cid_34);
  int (*cap_v2_sign)(
      const uint8_t* seed_32,
      const uint8_t* target_cid_34,
      uint8_t        action_code,
      const uint8_t* tool_utf8,
      size_t         tool_len,
      const uint8_t* args_hash_32,
      const uint8_t* dest_utf8,
      size_t         dest_len,
      const uint8_t* sess_utf8,
      size_t         sess_len,
      uint64_t       issued_at_unix_secs,
      uint64_t       expiry_unix_secs,
      const uint8_t* nonce_16,
      uint8_t*       out_sig_64);
  int (*cap_v2_verify)(
      const uint8_t* pubkey_32,
      const uint8_t* target_cid_34,
      uint8_t        action_code,
      const uint8_t* tool_utf8,
      size_t         tool_len,
      const uint8_t* args_hash_32,
      const uint8_t* dest_utf8,
      size_t         dest_len,
      const uint8_t* sess_utf8,
      size_t         sess_len,
      uint64_t       issued_at_unix_secs,
      uint64_t       expiry_unix_secs,
      const uint8_t* nonce_16,
      const uint8_t* sig_64,
      uint64_t       now_unix_secs,
      uint64_t       max_ttl_secs);
  int (*lease_v1_sign_json)(
      const uint8_t* seed_32,
      const uint8_t* high_risk_seed_32_or_null,
      const uint8_t* spec_json_utf8,
      size_t         spec_json_len,
      CowrieBuf*     out_buf);
  int (*lease_v1_verify_json)(
      const uint8_t* lease_pubkey_32,
      const uint8_t* high_risk_pubkey_32_or_null,
      const uint8_t* lease_json_utf8,
      size_t         lease_json_len,
      const uint8_t* expected_subject_utf8,
      size_t         expected_subject_len,
      uint64_t       now_unix_secs);
  int (*lease_check_path)(
      const uint8_t* workspace_root_utf8,
      size_t         workspace_root_len,
      const uint8_t* raw_path_utf8,
      size_t         raw_path_len,
      const uint8_t* denied_globs_json_utf8,
      size_t         denied_globs_json_len,
      CowrieBuf*     out_json);

  /* Streaming Hash-Chained Framed WAL (.cwwal) */
  int    (*wal_open)(const char* path_cstr, uint8_t recover_torn_tail, CowrieWalHandle** out_handle);
  int    (*wal_append_frame)(CowrieWalHandle* handle, const uint8_t* frame_data, size_t frame_len, uint8_t fsync_now, uint64_t* out_seq, uint8_t* out_cid_34);
  int    (*wal_append_tombstone)(CowrieWalHandle* handle, const uint8_t* cid_34, uint8_t fsync_now, uint64_t* out_seq);
  size_t (*wal_len)(const CowrieWalHandle* handle);
  size_t (*wal_live_len)(const CowrieWalHandle* handle);
  int    (*wal_live_frame_at)(const CowrieWalHandle* handle, size_t idx, CowrieBuf* out_buf);
  int    (*wal_compact_shard)(const CowrieWalHandle* handle, const char* out_shard_path_cstr, uint8_t* out_root_34);
  void   (*wal_close)(CowrieWalHandle* handle);
} EurekaCowrieApi;

static EurekaCowrieApi g_eureka_cowrie_api;
static pthread_mutex_t g_eureka_cowrie_mu = PTHREAD_MUTEX_INITIALIZER;

/* Resolve executable directory ($ORIGIN / @executable_path) into out_dir (no trailing slash). */
static int eureka_cowrie_exe_dir(char* out_dir, size_t cap) {
  if (!out_dir || cap < 2) return -1;
  out_dir[0] = 0;
#if defined(__linux__)
  ssize_t n = readlink("/proc/self/exe", out_dir, cap - 1);
  if (n > 0 && (size_t)n < cap) {
    out_dir[n] = 0;
    char* sl = strrchr(out_dir, '/');
    if (sl) {
      if (sl == out_dir) out_dir[1] = 0;
      else *sl = 0;
      return 0;
    }
  }
#elif defined(__APPLE__)
  uint32_t sz = (uint32_t)cap;
  if (_NSGetExecutablePath(out_dir, &sz) == 0) {
    char* sl = strrchr(out_dir, '/');
    if (sl) {
      if (sl == out_dir) out_dir[1] = 0;
      else *sl = 0;
      return 0;
    }
  }
#elif defined(_WIN32)
  DWORD n = GetModuleFileNameA(NULL, out_dir, (DWORD)(cap - 1));
  if (n > 0 && (size_t)n < cap) {
    out_dir[n] = 0;
    char* sl = strrchr(out_dir, '/');
    char* bs = strrchr(out_dir, '\\');
    if (bs && (!sl || bs > sl)) sl = bs;
    if (sl) {
      *sl = 0;
      return 0;
    }
  }
#endif
  out_dir[0] = 0;
  return -1;
}

/* Thread-safe, idempotent v1.3.1 libcowrie_core loader. Returns NULL if unavailable. */
static const EurekaCowrieApi* eureka_cowrie_get(void) {
  pthread_mutex_lock(&g_eureka_cowrie_mu);
  if (g_eureka_cowrie_api.state != 0) {
    const EurekaCowrieApi* res = g_eureka_cowrie_api.state > 0 ? &g_eureka_cowrie_api : NULL;
    pthread_mutex_unlock(&g_eureka_cowrie_mu);
    return res;
  }

  char origin_cand[1024] = {0};
  char origin_cand2[1024] = {0};
  char dl_cand[1024] = {0};
  char exe_dir[896] = {0};
  const char* env_lib = getenv("COWRIE_LIB");
  const char* cands[8] = { NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL };
  int nc = 0;

  if (env_lib && env_lib[0]) {
    cands[nc++] = env_lib;
  }
#if defined(_WIN32)
  if (eureka_cowrie_exe_dir(exe_dir, sizeof exe_dir) == 0 && exe_dir[0]) {
    snprintf(origin_cand, sizeof origin_cand, "%s\\cowrie_core.dll", exe_dir);
    snprintf(origin_cand2, sizeof origin_cand2, "%s\\libcowrie_core.dll", exe_dir);
    cands[nc++] = origin_cand;
    cands[nc++] = origin_cand2;
  }
  cands[nc++] = "cowrie_core.dll";
  cands[nc++] = "libcowrie_core.dll";
#elif defined(__APPLE__)
  if (eureka_cowrie_exe_dir(exe_dir, sizeof exe_dir) == 0 && exe_dir[0]) {
    snprintf(origin_cand, sizeof origin_cand, "%s/libcowrie_core.dylib", exe_dir);
    snprintf(origin_cand2, sizeof origin_cand2, "%s/../lib/libcowrie_core.dylib", exe_dir);
    cands[nc++] = origin_cand;
    cands[nc++] = origin_cand2;
  }
  cands[nc++] = "@executable_path/libcowrie_core.dylib";
  cands[nc++] = "@executable_path/../lib/libcowrie_core.dylib";
  cands[nc++] = "libcowrie_core.dylib";
  cands[nc++] = "/usr/local/lib/libcowrie_core.dylib";
#else
  if (eureka_cowrie_exe_dir(exe_dir, sizeof exe_dir) == 0 && exe_dir[0]) {
    snprintf(origin_cand, sizeof origin_cand, "%s/libcowrie_core.so", exe_dir);
    snprintf(origin_cand2, sizeof origin_cand2, "%s/../lib/libcowrie_core.so", exe_dir);
    cands[nc++] = origin_cand;
    cands[nc++] = origin_cand2;
  }
#if defined(__linux__) && defined(_GNU_SOURCE)
  {
    Dl_info dli;
    if (dladdr((const void*)eureka_cowrie_get, &dli) != 0 && dli.dli_fname && strchr(dli.dli_fname, '/')) {
      char dldir[896];
      snprintf(dldir, sizeof dldir, "%s", dli.dli_fname);
      char* sl = strrchr(dldir, '/');
      if (sl) {
        *sl = 0;
        if (dldir[0] && strcmp(dldir, exe_dir) != 0) {
          snprintf(dl_cand, sizeof dl_cand, "%s/libcowrie_core.so", dldir);
          cands[nc++] = dl_cand;
        }
      }
    }
  }
#else
  (void)dl_cand;
#endif
  cands[nc++] = "libcowrie_core.so";
  cands[nc++] = "/usr/local/lib/libcowrie_core.so";
#endif

  void* dl = NULL;
  const char* used = NULL;
  for (int i = 0; i < nc; i += 1) {
    if (!cands[i] || !cands[i][0]) continue;
    dl = dlopen(cands[i], RTLD_LAZY | RTLD_LOCAL);
    if (dl != NULL) {
      used = cands[i];
      break;
    }
  }

  if (!dl) {
    g_eureka_cowrie_api.state = -1;
    pthread_mutex_unlock(&g_eureka_cowrie_mu);
    return NULL;
  }

  EurekaCowrieApi* a = &g_eureka_cowrie_api;
  a->dl = dl;
  snprintf(a->loaded_path, sizeof a->loaded_path, "%s", used ? used : "");

#define EUREKA_CW_SYM(field, sym, type) a->field = (type)dlsym(dl, sym)
  /* Core / memory / crypto */
  EUREKA_CW_SYM(buf_free,          "cowrie_buf_free",          void (*)(CowrieBuf));
  EUREKA_CW_SYM(free_string,       "cowrie_free_string",       void (*)(char*));
  EUREKA_CW_SYM(err_name,          "cowrie_err_name",          const char* (*)(int));
  EUREKA_CW_SYM(sha256_hex,        "cowrie_sha256_hex",        int (*)(const uint8_t*, size_t, char*));
  EUREKA_CW_SYM(model_fingerprint, "cowrie_model_fingerprint", int (*)(const char*, char*));
  EUREKA_CW_SYM(has_shani,         "cowrie_has_shani",         uint8_t (*)(void));

  /* Plane A */
  EUREKA_CW_SYM(frame_verify,   "cowrie_frame_verify",   int (*)(const uint8_t*, size_t, uint8_t*, uint8_t*, uint8_t*));
  EUREKA_CW_SYM(encode_json,    "cowrie_encode_json",    int (*)(const uint8_t*, size_t, uint8_t, uint8_t, CowrieBuf*));
  EUREKA_CW_SYM(decode_to_json, "cowrie_decode_to_json", int (*)(const uint8_t*, size_t, CowrieBuf*));

  /* Plane B */
  EUREKA_CW_SYM(project_lens,          "cowrie_project_lens",          int (*)(const uint8_t*, size_t, uint8_t, size_t, CowrieBuf*));
  EUREKA_CW_SYM(project_r2_compact,    "cowrie_project_r2_compact",    int (*)(const uint8_t*, size_t, CowrieBuf*));
  EUREKA_CW_SYM(extract_field,         "cowrie_extract_field",         int (*)(const uint8_t*, size_t, const uint8_t*, size_t, CowrieBuf*));
  EUREKA_CW_SYM(alpha_handle,          "cowrie_alpha_handle",          int (*)(const uint8_t*, char*));
  EUREKA_CW_SYM(project_virtual_atlas, "cowrie_project_virtual_atlas", int (*)(const uint8_t*, size_t, size_t, CowrieBuf*));
  EUREKA_CW_SYM(query_frame_slice,     "cowrie_query_frame_slice",
      int (*)(const uint8_t*, size_t, const uint8_t*, size_t, const uint8_t*, size_t, size_t, size_t, size_t, size_t, CowrieBuf*));

  /* Plane C: v1.3.1 strict StatePages */
  EUREKA_CW_SYM(sp_save_ext_opts, "cowrie_statepage_save_ext_opts",
      int (*)(const char*, const char*, const char*, const char*, uint16_t, uint32_t, uint8_t, uint8_t, const uint8_t*, size_t, uint8_t));
  EUREKA_CW_SYM(sp_save_ext, "cowrie_statepage_save_ext",
      int (*)(const char*, const char*, const char*, const char*, uint16_t, uint32_t, uint8_t, uint8_t, const uint8_t*, size_t));
  EUREKA_CW_SYM(sp_open_strict, "cowrie_statepage_open_strict",
      int (*)(const char*, const char*, const char*, const char*, int, int, uint8_t, CowrieStatePageHandle**));
  EUREKA_CW_SYM(sp_probe_header, "cowrie_statepage_probe_header",
      int (*)(const char*, const char*, const char*, const char*, int, int, uint32_t*, uint64_t*));
  EUREKA_CW_SYM(sp_data,          "cowrie_statepage_data",          const uint8_t* (*)(const CowrieStatePageHandle*));
  EUREKA_CW_SYM(sp_len,           "cowrie_statepage_len",           size_t (*)(const CowrieStatePageHandle*));
  EUREKA_CW_SYM(sp_ctx_tokens,    "cowrie_statepage_ctx_tokens",    uint32_t (*)(const CowrieStatePageHandle*));
  EUREKA_CW_SYM(sp_kv_quant,      "cowrie_statepage_kv_quant",      uint8_t (*)(const CowrieStatePageHandle*));
  EUREKA_CW_SYM(sp_ssm_dtype,     "cowrie_statepage_ssm_dtype",     uint8_t (*)(const CowrieStatePageHandle*));
  EUREKA_CW_SYM(sp_hmac_verified, "cowrie_statepage_hmac_verified", uint8_t (*)(const CowrieStatePageHandle*));
  EUREKA_CW_SYM(sp_hash_mode,     "cowrie_statepage_hash_mode",     uint8_t (*)(const CowrieStatePageHandle*));
  EUREKA_CW_SYM(sp_model_sha,     "cowrie_statepage_model_sha",     const char* (*)(const CowrieStatePageHandle*));
  EUREKA_CW_SYM(sp_doc_cid,       "cowrie_statepage_doc_cid",       const char* (*)(const CowrieStatePageHandle*));
  EUREKA_CW_SYM(sp_state_sha,     "cowrie_statepage_state_sha",     const char* (*)(const CowrieStatePageHandle*));
  EUREKA_CW_SYM(sp_close,         "cowrie_statepage_close",         void (*)(CowrieStatePageHandle*));

  /* Plane D: Trust, Capability V2, Autonomy Leases V1 */
  EUREKA_CW_SYM(propagate_authority, "cowrie_propagate_authority", uint8_t (*)(uint8_t, const uint8_t*, size_t));
  EUREKA_CW_SYM(is_tainted,          "cowrie_is_tainted",          uint8_t (*)(uint8_t));
  EUREKA_CW_SYM(ed25519_pubkey,      "cowrie_ed25519_pubkey",      int (*)(const uint8_t*, uint8_t*));
  EUREKA_CW_SYM(canonical_args_hash, "cowrie_canonical_args_hash", int (*)(const uint8_t*, size_t, uint8_t*));
  EUREKA_CW_SYM(session_taint_root,  "cowrie_session_taint_root",  int (*)(const uint8_t*, size_t, uint8_t*, uint8_t*));
  EUREKA_CW_SYM(cap_v2_sign, "cowrie_cap_v2_sign",
      int (*)(const uint8_t*, const uint8_t*, uint8_t, const uint8_t*, size_t, const uint8_t*, const uint8_t*, size_t, const uint8_t*, size_t, uint64_t, uint64_t, const uint8_t*, uint8_t*));
  EUREKA_CW_SYM(cap_v2_verify, "cowrie_cap_v2_verify",
      int (*)(const uint8_t*, const uint8_t*, uint8_t, const uint8_t*, size_t, const uint8_t*, const uint8_t*, size_t, const uint8_t*, size_t, uint64_t, uint64_t, const uint8_t*, const uint8_t*, uint64_t, uint64_t));
  EUREKA_CW_SYM(lease_v1_sign_json, "cowrie_lease_v1_sign_json",
      int (*)(const uint8_t*, const uint8_t*, const uint8_t*, size_t, CowrieBuf*));
  EUREKA_CW_SYM(lease_v1_verify_json, "cowrie_lease_v1_verify_json",
      int (*)(const uint8_t*, const uint8_t*, const uint8_t*, size_t, const uint8_t*, size_t, uint64_t));
  EUREKA_CW_SYM(lease_check_path, "cowrie_lease_check_path",
      int (*)(const uint8_t*, size_t, const uint8_t*, size_t, const uint8_t*, size_t, CowrieBuf*));

  /* Framed Audit WAL (.cwwal) */
  EUREKA_CW_SYM(wal_open,             "cowrie_wal_open",             int (*)(const char*, uint8_t, CowrieWalHandle**));
  EUREKA_CW_SYM(wal_append_frame,     "cowrie_wal_append_frame",     int (*)(CowrieWalHandle*, const uint8_t*, size_t, uint8_t, uint64_t*, uint8_t*));
  EUREKA_CW_SYM(wal_append_tombstone, "cowrie_wal_append_tombstone", int (*)(CowrieWalHandle*, const uint8_t*, uint8_t, uint64_t*));
  EUREKA_CW_SYM(wal_len,              "cowrie_wal_len",              size_t (*)(const CowrieWalHandle*));
  EUREKA_CW_SYM(wal_live_len,         "cowrie_wal_live_len",         size_t (*)(const CowrieWalHandle*));
  EUREKA_CW_SYM(wal_live_frame_at,    "cowrie_wal_live_frame_at",    int (*)(const CowrieWalHandle*, size_t, CowrieBuf*));
  EUREKA_CW_SYM(wal_compact_shard,    "cowrie_wal_compact_shard",    int (*)(const CowrieWalHandle*, const char*, uint8_t*));
  EUREKA_CW_SYM(wal_close,            "cowrie_wal_close",            void (*)(CowrieWalHandle*));
#undef EUREKA_CW_SYM

  if (!a->err_name || !a->buf_free || !a->sha256_hex) {
    dlclose(dl);
    memset(a, 0, sizeof *a);
    a->state = -1;
    pthread_mutex_unlock(&g_eureka_cowrie_mu);
    return NULL;
  }

  a->sp_ready = (a->sp_open_strict && a->sp_probe_header && a->sp_save_ext_opts
                 && a->sp_data && a->sp_len && a->sp_close) ? 1 : 0;
  a->wal_ready = (a->wal_open && a->wal_append_frame && a->wal_close) ? 1 : 0;
  a->trust_ready = (a->cap_v2_verify && a->lease_v1_verify_json && a->propagate_authority && a->is_tainted) ? 1 : 0;
  a->state = 1;

  pthread_mutex_unlock(&g_eureka_cowrie_mu);
  return a;
}

static inline const char* eureka_cowrie_err_str(const EurekaCowrieApi* api, int code) {
  return (api && api->err_name) ? api->err_name(code) : "ERR_COWRIE_UNAVAILABLE";
}

#ifdef __cplusplus
}
#endif

#endif /* EUREKA_COWRIE_H */
