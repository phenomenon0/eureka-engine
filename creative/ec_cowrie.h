// ec_cowrie.h — Zero-Build-Dep Cowrie v1.3.1 Bridge for Eureka Creative Engine
// Dynamically loads libcowrie_core.{so,dylib,dll} via COWRIE_LIB or $ORIGIN/@executable_path
// (graceful fallback with real FIPS 180-4 SHA-256 and cowrie_enabled=false when absent).
// Provides:
//   Plane C: 16 KB-aligned SHA-NI Merkle StatePages (.state.cowrie) via cowrie_statepage_open_strict,
//            O(1) cowrie_statepage_probe_header, atomic cowrie_statepage_save_ext_opts (durable=0 default,
//            EC_COWRIE_DURABLE=1 for fsync), zero-copy mmap borrowed views, and 64-stride model fingerprinting.
//   Plane B: Deterministic R0 / R1 / R2 / R3 / R2-Compact Director lenses + cowrie_alpha_handle().
//   Plane D: Canonical COWR framing, durable .cwwal trust store (<cache_dir>/trust.cwwal), sticky
//            BIT_TAINTED = 0x80 causal propagation, and ASTRA-hardened fail-closed Trust Gate requiring
//            signed COWRIE_CAP_V2 or COWRIE_LEASE_V1 (unsigned owner_override permanently removed).

#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Authority & epistemic constants matching Cowrie SPEC.md §5 / cowrie.h
#define EC_COWRIE_AUTH_SYS_POLICY    0x01u
#define EC_COWRIE_AUTH_VERIFIED_TOOL 0x02u
#define EC_COWRIE_AUTH_UNTRUSTED_EXT 0x04u
#define EC_COWRIE_AUTH_MODEL_SYNTH   0x08u
#define EC_COWRIE_BIT_TAINTED        0x80u
#define EC_COWRIE_EPI_OBSERVED       0x01u

// StatePage kv_quant domain tags matching cowrie.h (SPEC.md §3.3) + Creative Engine tensor domains
#define EC_COWRIE_KV_BF16            10u
#define EC_COWRIE_KV_DAG_NODEVAL     14u
#define EC_COWRIE_KV_F32             3u

// Plane B lens tiers (0..3 match cowrie_project_lens; 4 selects cowrie_project_r2_compact)
#define EC_COWRIE_LENS_R0            0
#define EC_COWRIE_LENS_R1            1
#define EC_COWRIE_LENS_R2            2
#define EC_COWRIE_LENS_R3            3
#define EC_COWRIE_LENS_R2_COMPACT    4

// Plane D action codes matching cowrie.h (`COWRIE_ACT_*`)
#define EC_COWRIE_ACT_READ_ONLY      0u
#define EC_COWRIE_ACT_SHELL_EXEC     1u
#define EC_COWRIE_ACT_CRED_READ      2u
#define EC_COWRIE_ACT_FS_WRITE       3u
#define EC_COWRIE_ACT_NET_EXFIL      4u

// Exact CowrieError codes from cowrie-core/src/ffi.rs (v1.3.1)
#define EC_COWRIE_ERR_ROOT_MISMATCH           22
#define EC_COWRIE_ERR_MODEL_MISMATCH          23
#define EC_COWRIE_ERR_STATEPAGE_HASH_MISMATCH 24
#define EC_COWRIE_ERR_TAINTED_EXEC_BLOCKED    25
#define EC_COWRIE_ERR_INVALID_JSON            26
#define EC_COWRIE_ERR_INVALID_CONTRACT        27
#define EC_COWRIE_ERR_IO                      28
#define EC_COWRIE_ERR_KV_QUANT_MISMATCH       29
#define EC_COWRIE_ERR_SSM_DTYPE_MISMATCH      30
#define EC_COWRIE_ERR_RUNTIME_MISMATCH        31
#define EC_COWRIE_ERR_AUTH_MAC_MISMATCH       32
#define EC_COWRIE_ERR_INTERNAL                33

typedef struct {
  int      enabled;
  int      shani;
  uint64_t sp_saves;
  uint64_t sp_hits;
  uint64_t sp_misses;
  uint64_t sp_mismatches;
  int      trust_entries;
  size_t   wal_entries;
  char     cache_dir[320];
} ec_cowrie_stats_t;

typedef struct {
  int     ok;
  char    cid_hex[69];   // 34-byte multihash hex (68 hex chars + NUL; or 64-hex SHA-256 when Cowrie absent)
  char    handle[24];    // Alpha32 R0 10-letter handle (e.g. "@abcdefghij") via cowrie_alpha_handle
  uint8_t authority;
  uint8_t epistemic;
  int     tainted;
  size_t  raw_bytes;
  size_t  cowr_bytes;
  char    r0[160];
  char    r1[1024];
} ec_cowrie_trust_meta_t;

// Zero-copy borrowed mmap view into a strictly verified Cowrie v1.3.1 StatePage.
// Stream directly into cudaMemcpyAsync(dst_d, view.data, view.len, ...) and release via ec_cowrie_sp_mmap_close().
typedef struct {
  void          *handle;
  const uint8_t *data;
  size_t         len;
  uint32_t       ctx_tokens;
  uint8_t        hmac_verified;
} ec_cowrie_sp_view_t;

// Cryptographic authorization payload for privileged tainted Trust Gate evaluation.
// Legacy unsigned `owner_override: boolean` is permanently removed; callers MUST supply
// either a valid Ed25519-signed `cap_v2_json` OR a signed `lease_v1_json`.
typedef struct {
  const char *tool;           // Tool name bound in CAP_V2 (defaults to action if NULL/empty)
  const char *args_json;      // Raw JSON tool arguments hashed via cowrie_canonical_args_hash (defaults to "{}")
  size_t      args_json_len;  // Length of args_json (0 -> strlen if non-NULL)
  const char *destination;    // Bound destination/audience (defaults to "eureka-creative")
  const char *session_id;     // Bound session_id / lease subject (defaults to "eureka-creative-session")
  const char *cap_v2_json;    // Optional raw JSON object for COWRIE_CAP_V2 verification
  size_t      cap_v2_len;
  const char *lease_v1_json;  // Optional raw JSON object for COWRIE_LEASE_V1 verification
  size_t      lease_v1_len;
  int         legacy_unsigned_override_attempted; // Non-zero if caller sent legacy "owner_override":true -> ALWAYS 403!
} ec_cowrie_gate_auth_t;

// Lifecycle & configuration (thread-safe, idempotent)
int  ec_cowrie_init(void);
int  ec_cowrie_available(void);
int  ec_cowrie_has_shani(void);
void ec_cowrie_set_cache_dir(const char *dir);
const char *ec_cowrie_get_cache_dir(void);
void ec_cowrie_get_stats(ec_cowrie_stats_t *out);
size_t ec_cowrie_trust_wal_len(void);

// Pin the host's trusted Ed25519 owner pubkey (and optional high-risk co-sign pubkey) for CAP_V2 & LEASE_V1.
// Also auto-loaded on startup from EC_COWRIE_OWNER_PUBKEY / EC_COWRIE_HIGH_RISK_PUBKEY or <cache_dir>/owner_pubkey.hex.
int ec_cowrie_set_owner_pubkey(const uint8_t pubkey_32[32], const uint8_t *high_risk_pubkey_32_or_null);

// SHA-NI accelerated SHA-256 hex digest (64 hex chars + NUL); real FIPS 180-4 C11 fallback when .so absent.
int ec_cowrie_sha256_hex(const void *data, size_t len, char out_hex_65[65]);

// Unified sub-millisecond deterministic 64-hex model fingerprint (file_size + 64 x 64 KiB strided windows).
int ec_cowrie_file_fingerprint(const char *path, char out_hex_65[65]);

// Combine multiple strings/digests into a deterministic 64-hex composite model contract SHA.
int ec_cowrie_composite_sha(const char *const *parts, int n_parts, char out_hex_65[65]);

// Plane C: Persistent 16 KB-aligned SHA-NI StatePage cache API (v1.3.1 strict + O(1) probe + zero-copy mmap)
int ec_cowrie_sp_save(
    const char *ns,
    const char *model_sha_64,
    const void *key_data, size_t key_len,
    uint32_t ctx_tokens, uint8_t kv_quant,
    const void *state_data, size_t state_len);

int ec_cowrie_sp_load(
    const char *ns,
    const char *expected_model_sha_64,
    const void *key_data, size_t key_len,
    int expected_kv_quant,
    void *out_buf, size_t expected_len);

// Zero-copy mmap borrowed view (avoids duplicate host malloc+memcpy before GPU DMA!).
// Pass expected_len > 0 to validate payload size in O(1) via cowrie_statepage_probe_header before mmap+Merkle.
int ec_cowrie_sp_mmap_open(
    const char *ns,
    const char *expected_model_sha_64,
    const void *key_data, size_t key_len,
    int expected_kv_quant,
    size_t expected_len,
    ec_cowrie_sp_view_t *out_view);

int ec_cowrie_sp_mmap_open_file(
    const char *path,
    const char *expected_model_sha_64,
    const char *expected_doc_cid_64,
    int expected_kv_quant,
    size_t expected_len,
    ec_cowrie_sp_view_t *out_view);

void ec_cowrie_sp_mmap_close(ec_cowrie_sp_view_t *view);

// O(1) read-only header + HMAC + strict-pin probe via cowrie_statepage_probe_header.
int ec_cowrie_sp_probe_file(
    const char *path,
    const char *expected_model_sha_64,
    const char *expected_doc_cid_64,
    int expected_kv_quant,
    uint32_t *out_ctx_tokens,
    uint64_t *out_state_len);

// Low-level path-explicit StatePage API (used for direct G-C6 verification gates)
int ec_cowrie_sp_save_file(
    const char *path,
    const char *model_sha_64,
    const char *doc_cid_64,
    uint32_t ctx_tokens, uint8_t kv_quant,
    const void *state_data, size_t state_len);

int ec_cowrie_sp_load_file(
    const char *path,
    const char *expected_model_sha_64,
    const char *expected_doc_cid_64,
    int expected_kv_quant,
    void *out_buf, size_t max_len, size_t *out_actual_len);

// Purge cached .state.cowrie files whose basename starts with ns_prefix (e.g. "dag_")
int ec_cowrie_sp_purge_prefix(const char *ns_prefix);

// Plane D: Causal Taint, Durable .cwwal Trust Store, CAP_V2 / LEASE_V1 Signing & Fail-Closed Gate
uint8_t ec_cowrie_propagate_authority(uint8_t base_auth, const uint8_t *parents, size_t n_parents);
int     ec_cowrie_is_tainted(uint8_t authority);

int ec_cowrie_ed25519_pubkey(const uint8_t seed_32[32], uint8_t out_pubkey_32[32]);
int ec_cowrie_canonical_args_hash(const char *args_json, size_t args_len, uint8_t out_hash_32[32]);
int ec_cowrie_session_taint_root(
    const uint8_t *cids_34_flat, size_t cid_count,
    uint8_t out_root_32[32], uint8_t out_root_cid_34[34]);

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
    uint8_t out_sig_64[64]);

int ec_cowrie_lease_v1_sign_json(
    const uint8_t seed_32[32],
    const uint8_t *high_risk_seed_32_or_null,
    const char *spec_json, size_t spec_len,
    char *out_json, size_t out_cap);

// Canonicalizes JSON -> COWR frame, persists to <cache_dir>/trust.cwwal, registers in Creative Trust Store.
int ec_cowrie_trust_register_json(
    const char *json, size_t json_len,
    uint8_t base_authority,
    const char *source, const char *label,
    const char *const *parent_ids, int n_parents,
    ec_cowrie_trust_meta_t *out_meta);

// Evaluates fail-closed Trust Gate for privileged vs read-only action.
// Returns HTTP status code: 200 (allowed) or 403 (ERR_TAINTED_EXECUTION_BLOCKED).
int ec_cowrie_trust_gate_json(
    const char *action,
    const char *const *arg_ids, int n_args,
    const ec_cowrie_gate_auth_t *auth,
    char *out_json, size_t out_cap);

// Lists registered Cowrie Trust Membrane entries as compact R0 triage JSON.
int ec_cowrie_trust_triage_json(char *out_json, size_t out_cap);

// Projects arbitrary Studio JSON payload into deterministic R0 (0), R1 (1), R2 (2), R3 (3),
// or R2-Compact (4) lens JSON response.
int ec_cowrie_lens_response_json(
    const char *target,
    const char *raw_json, size_t raw_len,
    uint8_t authority, int tier,
    char *out_json, size_t out_cap);

// Canonical COWR encode/verify helper for direct testing (returns 0 on OK + writes 68-hex CID)
int ec_cowrie_canonical_json_cid(
    const char *json, size_t json_len, uint8_t authority,
    char out_cid_hex[69], size_t *out_cowr_len);

#ifdef __cplusplus
}
#endif
