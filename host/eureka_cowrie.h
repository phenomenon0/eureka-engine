// host/eureka_cowrie.h — Shared Cowrie v2 C11 dlopen Bridge for Eureka Engine
//
// Zero compile-time Rust dependency (-ldl only). Resolves libcowrie_core strictly via:
//   1. $COWRIE_LIB (explicit override)
//   2. Executable directory ($ORIGIN on Linux, @executable_path on macOS, exe dir on Windows)
//   3. Standard dynamic linker search ("libcowrie_core.{so,dylib}" / "cowrie_core.dll")
// Optionally resolves sibling libcowrie_lease.{so,dylib} (via $COWRIE_LEASE_LIB or next to
// libcowrie_core) when cowrie_lease_* symbols are split into cowrie-lease (Cowrie v2).
//
// ZERO hardcoded developer paths (/home/omen/.local/lib, /tmp/...).
// ZERO non-cryptographic FNV-1a fake CID fallbacks: when libcowrie_core is absent or
// lacks strict StatePage symbols, StatePage / cryptographic APIs fail closed.
//
// Exact C-ABI parity with cowrie/crates/cowrie-core/include/cowrie.h & cowrie-lease/include/cowrie_lease.h (v2).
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

/* StatePage KV quantization / SSM dtype tags (matches SPEC.md §3.3 & cowrie.h v2) */
#ifndef COWRIE_KV_FP16
#define COWRIE_KV_FP16             0u
#define COWRIE_KV_Q4_0             1u
#define COWRIE_KV_Q8_0             2u
#define COWRIE_KV_F32              3u
#endif
#ifndef COWRIE_KV_BF16
#define COWRIE_KV_BF16             10u
#define COWRIE_KV_U8               11u
#define COWRIE_KV_FP8_E4M3         12u
#define COWRIE_KV_FP8_E5M2         13u
#define COWRIE_KV_OTHER            14u
#endif
#ifndef COWRIE_SSM_FP16
#define COWRIE_SSM_FP16            0u
#define COWRIE_SSM_BF16            1u
#define COWRIE_SSM_FP32            2u
#endif
#ifndef COWRIE_SSM_NONE_PURE_ATTN
#define COWRIE_SSM_NONE_PURE_ATTN  3u
#define COWRIE_SSM_Q8_0_SPLIT      4u
#define COWRIE_SSM_HYBRID_Q8       5u
#endif

/* CWSP v2 geometry flags (layout_ver == 2) */
#ifndef COWRIE_CWSP_GEOM_FOLD_GLOBAL_KV
#define COWRIE_CWSP_GEOM_FOLD_GLOBAL_KV  0x0001u
#define COWRIE_CWSP_GEOM_SWA_RING        0x0002u
#define COWRIE_CWSP_GEOM_HAS_TAINT_ROOT  0x0004u
#endif

/* Two-Level Physical Quarantine verdicts (FrameTaintScope / LlbMinskyVM) */
#ifndef COWRIE_QUARANTINE_PROPAGATED
#define COWRIE_QUARANTINE_PROPAGATED              0u
#define COWRIE_QUARANTINE_LEVEL1_ATTENTION        1u
#define COWRIE_QUARANTINE_LEVEL2_NON_INTERFERENCE 2u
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

#ifndef COWRIE_BUF_DEFINED
#define COWRIE_BUF_DEFINED
typedef struct CowrieBuf {
  uint8_t* data;
  size_t   len;
  size_t   cap;
} CowrieBuf;
#endif

#ifndef COWRIE_H
typedef struct CowrieStatePageHandle CowrieStatePageHandle;
typedef struct CowrieWalHandle       CowrieWalHandle;
#endif

typedef struct {
  int   state;        /* 0 = uninitialized, 1 = loaded, -1 = unavailable */
  int   sp_ready;     /* 1 iff strict StatePage ABI loaded (open_strict + probe_header + save_ext_opts) */
  int   wal_ready;    /* 1 iff .cwwal WAL ABI loaded */
  int   trust_ready;  /* 1 iff Plane D core trust ABI loaded (cap_v2_verify + propagate_authority + is_tainted) */
  int   lease_ready;  /* 1 iff Autonomy Lease V1 ABI loaded (from libcowrie_lease or legacy libcowrie_core) */
  void* dl;
  void* lease_dl;
  char  loaded_path[1024];

  /* Core / memory / crypto */
  void        (*buf_free)(CowrieBuf buf);
  void        (*lease_buf_free)(CowrieBuf buf); /* optional: from split libcowrie_lease.{so,dylib} */
  const char* (*err_name)(int code);
  int         (*sha256_hex)(const uint8_t* data, size_t len, char* out_hex_65);
  int         (*model_fingerprint)(const char* path_cstr, char* out_hex_65);
  int         (*model_fingerprint_full)(const char* path_cstr, char* out_hex_65);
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

  /* Plane C v2: CWSP v2 (layout_ver=2 Minsky Tier-2 hibernation) & CWRF Lifetime III adapter packs */
  int (*sp_save_v2)(
      const char*    path_cstr,
      const char*    model_sha_64,
      const char*    doc_cid_64,
      const char*    runtime_id_cstr,
      uint32_t       ctx_tokens,
      uint8_t        kv_quant,
      uint8_t        ssm_dtype,
      uint16_t       geom_flags,
      uint8_t        kv_shared_layers,
      uint32_t       swa_kv_cap_tokens,
      const uint8_t* taint_root_32_opt,
      const uint8_t* state_bytes,
      size_t         state_len,
      uint8_t        durable);
  int (*sp_meta_v2)(
      const void* handle,
      uint16_t*   out_layout_ver,
      uint16_t*   out_geom_flags,
      uint8_t*    out_kv_shared_layers,
      uint32_t*   out_swa_kv_cap_tokens,
      uint8_t*    out_has_taint_root,
      uint8_t*    out_taint_root_32);
  int (*adapter_pack_verify_file)(
      const char* path_cstr,
      const char* expected_base_model_sha_64,
      uint8_t*    out_merkle_root_34,
      uint32_t*   out_tensor_count);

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

  /* Plane D v2: Durable CWNL0002 Nonce Ledger & FrameTaintScope (Two-Level Quarantine) */
  int    (*nonce_ledger_open)(const char* path_cstr, uint64_t now_unix, void** out_handle);
  int    (*nonce_ledger_consume)(void* handle, const uint8_t* nonce_16, uint64_t expiry_unix, uint64_t now_unix);
  void   (*nonce_ledger_close)(void* handle);
  void*  (*frame_taint_new)(void);
  void   (*frame_taint_free)(void* handle);
  int    (*frame_taint_push)(void* handle);
  int    (*frame_taint_record_cid)(void* handle, const uint8_t* cid_34);
  int    (*frame_taint_pop)(
      void*    handle,
      uint8_t  cap_empty,
      uint8_t  regs_clean,
      uint8_t  world_clean,
      uint8_t  budget_isolated,
      uint8_t  handle_opaque,
      uint8_t* out_verdict);
  int    (*frame_taint_commit)(void* handle);
  uint8_t (*frame_taint_is_tainted)(const void* handle);
  int    (*frame_taint_live_root)(const void* handle, uint8_t* out_root_32, uint8_t* out_root_cid_34);
  size_t (*frame_taint_history_len)(const void* handle);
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
#if defined(__linux__) && defined(_GNU_SOURCE)
  char dl_cand[1024] = {0};
#endif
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
  EUREKA_CW_SYM(buf_free,               "cowrie_buf_free",               void (*)(CowrieBuf));
  EUREKA_CW_SYM(err_name,               "cowrie_err_name",               const char* (*)(int));
  EUREKA_CW_SYM(sha256_hex,             "cowrie_sha256_hex",             int (*)(const uint8_t*, size_t, char*));
  EUREKA_CW_SYM(model_fingerprint,      "cowrie_model_fingerprint",      int (*)(const char*, char*));
  EUREKA_CW_SYM(model_fingerprint_full, "cowrie_model_fingerprint_full", int (*)(const char*, char*));
  EUREKA_CW_SYM(has_shani,              "cowrie_has_shani",              uint8_t (*)(void));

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

  /* Plane C v2: optional CWSP v2 & CWRF Lifetime III adapter packs (NULL on v1.3.1 .so) */
  EUREKA_CW_SYM(sp_save_v2, "cowrie_statepage_save_v2",
      int (*)(const char*, const char*, const char*, const char*, uint32_t, uint8_t, uint8_t, uint16_t, uint8_t, uint32_t, const uint8_t*, const uint8_t*, size_t, uint8_t));
  EUREKA_CW_SYM(sp_meta_v2, "cowrie_statepage_meta_v2",
      int (*)(const void*, uint16_t*, uint16_t*, uint8_t*, uint32_t*, uint8_t*, uint8_t*));
  EUREKA_CW_SYM(adapter_pack_verify_file, "cowrie_adapter_pack_verify_file",
      int (*)(const char*, const char*, uint8_t*, uint32_t*));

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

  /* Plane D v2: optional CWNL0002 Nonce Ledger & FrameTaintScope (NULL on v1.3.1 .so) */
  EUREKA_CW_SYM(nonce_ledger_open,    "cowrie_nonce_ledger_open",    int (*)(const char*, uint64_t, void**));
  EUREKA_CW_SYM(nonce_ledger_consume, "cowrie_nonce_ledger_consume", int (*)(void*, const uint8_t*, uint64_t, uint64_t));
  EUREKA_CW_SYM(nonce_ledger_close,   "cowrie_nonce_ledger_close",   void (*)(void*));
  EUREKA_CW_SYM(frame_taint_new,         "cowrie_frame_taint_new",         void* (*)(void));
  EUREKA_CW_SYM(frame_taint_free,        "cowrie_frame_taint_free",        void (*)(void*));
  EUREKA_CW_SYM(frame_taint_push,        "cowrie_frame_taint_push",        int (*)(void*));
  EUREKA_CW_SYM(frame_taint_record_cid,  "cowrie_frame_taint_record_cid",  int (*)(void*, const uint8_t*));
  EUREKA_CW_SYM(frame_taint_pop,         "cowrie_frame_taint_pop",         int (*)(void*, uint8_t, uint8_t, uint8_t, uint8_t, uint8_t, uint8_t*));
  EUREKA_CW_SYM(frame_taint_commit,      "cowrie_frame_taint_commit",      int (*)(void*));
  EUREKA_CW_SYM(frame_taint_is_tainted,  "cowrie_frame_taint_is_tainted",  uint8_t (*)(const void*));
  EUREKA_CW_SYM(frame_taint_live_root,   "cowrie_frame_taint_live_root",   int (*)(const void*, uint8_t*, uint8_t*));
  EUREKA_CW_SYM(frame_taint_history_len, "cowrie_frame_taint_history_len", size_t (*)(const void*));
#undef EUREKA_CW_SYM

  /* Cowrie v2 split crate: if cowrie_lease_* moved out of libcowrie_core, probe sibling libcowrie_lease */
  if (!a->lease_v1_verify_json) {
    char l_sib[1024] = {0};
    char l_ori[1024] = {0};
    char l_ori2[1024] = {0};
    const char* env_lease = getenv("COWRIE_LEASE_LIB");
    const char* lcands[8] = { NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL };
    int lnc = 0;
    if (env_lease && env_lease[0]) lcands[lnc++] = env_lease;
    if (a->loaded_path[0]) {
      char core_dir[1024];
      size_t lp_len = strlen(a->loaded_path);
      if (lp_len >= sizeof core_dir) lp_len = sizeof core_dir - 1u;
      memcpy(core_dir, a->loaded_path, lp_len);
      core_dir[lp_len] = 0;
      char* sl = strrchr(core_dir, '/');
#if defined(_WIN32)
      char* bs = strrchr(core_dir, '\\');
      if (bs && (!sl || bs > sl)) sl = bs;
#endif
      if (sl) {
        *sl = 0;
        size_t cd_len = strlen(core_dir);
#if defined(_WIN32)
        static const char lname[] = "\\cowrie_lease.dll";
#elif defined(__APPLE__)
        static const char lname[] = "/libcowrie_lease.dylib";
#else
        static const char lname[] = "/libcowrie_lease.so";
#endif
        if (cd_len + sizeof lname <= sizeof l_sib) {
          memcpy(l_sib, core_dir, cd_len);
          memcpy(l_sib + cd_len, lname, sizeof lname);
          lcands[lnc++] = l_sib;
        }
      }
    }
    if (exe_dir[0]) {
#if defined(_WIN32)
      snprintf(l_ori, sizeof l_ori, "%s\\cowrie_lease.dll", exe_dir);
      snprintf(l_ori2, sizeof l_ori2, "%s\\libcowrie_lease.dll", exe_dir);
#elif defined(__APPLE__)
      snprintf(l_ori, sizeof l_ori, "%s/libcowrie_lease.dylib", exe_dir);
      snprintf(l_ori2, sizeof l_ori2, "%s/../lib/libcowrie_lease.dylib", exe_dir);
#else
      snprintf(l_ori, sizeof l_ori, "%s/libcowrie_lease.so", exe_dir);
      snprintf(l_ori2, sizeof l_ori2, "%s/../lib/libcowrie_lease.so", exe_dir);
#endif
      lcands[lnc++] = l_ori;
      lcands[lnc++] = l_ori2;
    }
#if defined(_WIN32)
    lcands[lnc++] = "cowrie_lease.dll";
    lcands[lnc++] = "libcowrie_lease.dll";
#elif defined(__APPLE__)
    lcands[lnc++] = "libcowrie_lease.dylib";
    lcands[lnc++] = "/usr/local/lib/libcowrie_lease.dylib";
#else
    lcands[lnc++] = "libcowrie_lease.so";
    lcands[lnc++] = "/usr/local/lib/libcowrie_lease.so";
#endif
    void* ldl = NULL;
    for (int i = 0; i < lnc; i += 1) {
      if (!lcands[i] || !lcands[i][0]) continue;
      ldl = dlopen(lcands[i], RTLD_LAZY | RTLD_LOCAL);
      if (ldl != NULL) break;
    }
    if (ldl) {
      a->lease_dl = ldl;
#define EUREKA_CW_LSYM(field, sym, type) a->field = (type)dlsym(ldl, sym)
      EUREKA_CW_LSYM(lease_v1_sign_json,   "cowrie_lease_v1_sign_json",
          int (*)(const uint8_t*, const uint8_t*, const uint8_t*, size_t, CowrieBuf*));
      EUREKA_CW_LSYM(lease_v1_verify_json, "cowrie_lease_v1_verify_json",
          int (*)(const uint8_t*, const uint8_t*, const uint8_t*, size_t, const uint8_t*, size_t, uint64_t));
      EUREKA_CW_LSYM(lease_check_path,     "cowrie_lease_check_path",
          int (*)(const uint8_t*, size_t, const uint8_t*, size_t, const uint8_t*, size_t, CowrieBuf*));
      EUREKA_CW_LSYM(lease_buf_free,       "cowrie_lease_buf_free",
          void (*)(CowrieBuf));
#undef EUREKA_CW_LSYM
    }
  }

  if (!a->err_name || !a->buf_free || !a->sha256_hex) {
    if (a->lease_dl) dlclose(a->lease_dl);
    dlclose(dl);
    memset(a, 0, sizeof *a);
    a->state = -1;
    pthread_mutex_unlock(&g_eureka_cowrie_mu);
    return NULL;
  }

  a->sp_ready    = (a->sp_open_strict && a->sp_probe_header && a->sp_save_ext_opts
                    && a->sp_data && a->sp_len && a->sp_close) ? 1 : 0;
  a->wal_ready   = (a->wal_open && a->wal_append_frame && a->wal_close) ? 1 : 0;
  a->trust_ready = (a->cap_v2_verify && a->propagate_authority && a->is_tainted) ? 1 : 0;
  a->lease_ready = (a->lease_v1_verify_json != NULL) ? 1 : 0;
  a->state = 1;

  pthread_mutex_unlock(&g_eureka_cowrie_mu);
  return a;
}

static inline const char* eureka_cowrie_err_str(const EurekaCowrieApi* api, int code) {
  return (api && api->err_name) ? api->err_name(code) : "ERR_COWRIE_UNAVAILABLE";
}

static inline void eureka_cowrie_lease_buf_free(const EurekaCowrieApi* api, CowrieBuf buf) {
  if (!api || !buf.data) return;
  if (api->lease_buf_free) api->lease_buf_free(buf);
  else if (api->buf_free)  api->buf_free(buf);
}

/* ---- Thin Cowrie v2 Optional-Symbol Wrappers (fail-closed when symbol absent) ---- */

static inline int eureka_cowrie_nonce_ledger_open(
    const EurekaCowrieApi* api, const char* path_cstr, uint64_t now_unix, void** out_handle) {
  if (!api || !api->nonce_ledger_open) return EUREKA_COWRIE_ERR_INVALID_CONTRACT;
  return api->nonce_ledger_open(path_cstr, now_unix, out_handle);
}

static inline int eureka_cowrie_nonce_ledger_consume(
    const EurekaCowrieApi* api, void* handle, const uint8_t* nonce_16,
    uint64_t expiry_unix, uint64_t now_unix) {
  if (!api || !api->nonce_ledger_consume) return EUREKA_COWRIE_ERR_INVALID_CONTRACT;
  return api->nonce_ledger_consume(handle, nonce_16, expiry_unix, now_unix);
}

static inline void eureka_cowrie_nonce_ledger_close(const EurekaCowrieApi* api, void* handle) {
  if (api && api->nonce_ledger_close && handle) api->nonce_ledger_close(handle);
}

static inline int eureka_cowrie_model_fingerprint_full(
    const EurekaCowrieApi* api, const char* path_cstr, char* out_hex_65) {
  if (!api || !api->model_fingerprint_full) return EUREKA_COWRIE_ERR_INVALID_CONTRACT;
  return api->model_fingerprint_full(path_cstr, out_hex_65);
}

static inline int eureka_cowrie_query_frame_slice(
    const EurekaCowrieApi* api,
    const uint8_t* frame_data, size_t frame_len,
    const uint8_t* pointer_utf8, size_t pointer_len,
    const uint8_t* grep_utf8, size_t grep_len,
    size_t line_start, size_t line_end,
    size_t offset, size_t max_chars,
    CowrieBuf* out_buf) {
  if (!api || !api->query_frame_slice) return EUREKA_COWRIE_ERR_INVALID_CONTRACT;
  return api->query_frame_slice(frame_data, frame_len, pointer_utf8, pointer_len,
                                grep_utf8, grep_len, line_start, line_end,
                                offset, max_chars, out_buf);
}

static inline int eureka_cowrie_statepage_save_v2(
    const EurekaCowrieApi* api,
    const char* path_cstr, const char* model_sha_64, const char* doc_cid_64,
    const char* runtime_id_cstr, uint32_t ctx_tokens, uint8_t kv_quant, uint8_t ssm_dtype,
    uint16_t geom_flags, uint8_t kv_shared_layers, uint32_t swa_kv_cap_tokens,
    const uint8_t* taint_root_32_opt, const uint8_t* state_bytes, size_t state_len,
    uint8_t durable) {
  if (!api || !api->sp_save_v2) return EUREKA_COWRIE_ERR_INVALID_CONTRACT;
  return api->sp_save_v2(path_cstr, model_sha_64, doc_cid_64, runtime_id_cstr,
                         ctx_tokens, kv_quant, ssm_dtype, geom_flags, kv_shared_layers,
                         swa_kv_cap_tokens, taint_root_32_opt, state_bytes, state_len, durable);
}

static inline int eureka_cowrie_statepage_meta_v2(
    const EurekaCowrieApi* api, const void* handle,
    uint16_t* out_layout_ver, uint16_t* out_geom_flags, uint8_t* out_kv_shared_layers,
    uint32_t* out_swa_kv_cap_tokens, uint8_t* out_has_taint_root, uint8_t* out_taint_root_32) {
  if (!api || !api->sp_meta_v2) return EUREKA_COWRIE_ERR_INVALID_CONTRACT;
  return api->sp_meta_v2(handle, out_layout_ver, out_geom_flags, out_kv_shared_layers,
                         out_swa_kv_cap_tokens, out_has_taint_root, out_taint_root_32);
}

static inline void* eureka_cowrie_frame_taint_new(const EurekaCowrieApi* api) {
  if (!api || !api->frame_taint_new) return NULL;
  return api->frame_taint_new();
}

static inline void eureka_cowrie_frame_taint_free(const EurekaCowrieApi* api, void* handle) {
  if (api && api->frame_taint_free && handle) api->frame_taint_free(handle);
}

static inline int eureka_cowrie_frame_taint_push(const EurekaCowrieApi* api, void* handle) {
  if (!api || !api->frame_taint_push || !handle) return EUREKA_COWRIE_ERR_INVALID_CONTRACT;
  return api->frame_taint_push(handle);
}

static inline int eureka_cowrie_frame_taint_record_cid(
    const EurekaCowrieApi* api, void* handle, const uint8_t* cid_34) {
  if (!api || !api->frame_taint_record_cid || !handle) return EUREKA_COWRIE_ERR_INVALID_CONTRACT;
  return api->frame_taint_record_cid(handle, cid_34);
}

static inline int eureka_cowrie_frame_taint_pop(
    const EurekaCowrieApi* api, void* handle,
    uint8_t cap_empty, uint8_t regs_clean, uint8_t world_clean,
    uint8_t budget_isolated, uint8_t handle_opaque, uint8_t* out_verdict) {
  if (!api || !api->frame_taint_pop || !handle) return EUREKA_COWRIE_ERR_INVALID_CONTRACT;
  return api->frame_taint_pop(handle, cap_empty, regs_clean, world_clean,
                              budget_isolated, handle_opaque, out_verdict);
}

static inline int eureka_cowrie_frame_taint_commit(const EurekaCowrieApi* api, void* handle) {
  if (!api || !api->frame_taint_commit || !handle) return EUREKA_COWRIE_ERR_INVALID_CONTRACT;
  return api->frame_taint_commit(handle);
}

static inline uint8_t eureka_cowrie_frame_taint_is_tainted(
    const EurekaCowrieApi* api, const void* handle) {
  if (!api || !api->frame_taint_is_tainted || !handle) return 1u; /* fail-closed */
  return api->frame_taint_is_tainted(handle);
}

static inline int eureka_cowrie_frame_taint_live_root(
    const EurekaCowrieApi* api, const void* handle,
    uint8_t* out_root_32, uint8_t* out_root_cid_34) {
  if (!api || !api->frame_taint_live_root || !handle) return EUREKA_COWRIE_ERR_INVALID_CONTRACT;
  return api->frame_taint_live_root(handle, out_root_32, out_root_cid_34);
}

static inline size_t eureka_cowrie_frame_taint_history_len(
    const EurekaCowrieApi* api, const void* handle) {
  if (!api || !api->frame_taint_history_len || !handle) return 0u;
  return api->frame_taint_history_len(handle);
}

static inline int eureka_cowrie_adapter_pack_verify_file(
    const EurekaCowrieApi* api, const char* path_cstr,
    const char* expected_base_model_sha_64,
    uint8_t* out_merkle_root_34, uint32_t* out_tensor_count) {
  if (!api || !api->adapter_pack_verify_file) return EUREKA_COWRIE_ERR_INVALID_CONTRACT;
  return api->adapter_pack_verify_file(path_cstr, expected_base_model_sha_64,
                                       out_merkle_root_34, out_tensor_count);
}

#ifdef __cplusplus
}
#endif

#endif /* EUREKA_COWRIE_H */
