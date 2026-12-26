// host/llb_oecp2.h — Canonical FIPS 180-4 SHA-256 Merkle-KV & OECP-2 Distributed Wire Protocol
//
// Standalone C11 header (zero CUDA / zero OpenSSL / zero dlopen dependencies):
//   - Self-contained FIPS 180-4 SHA-256 + length-delimited domain-separated LlbCid hashing.
//   - Explicit little-endian canonical wire serialization (zero ABI padding!) for:
//       * Oecp2Header (32 bytes)
//       * LlbContinuationManifest (408 bytes)
//       * LlbPageDescriptor (120 bytes)
//       * LlbKvSemanticContract (92 bytes, including Gemma-4 26B `k_eq_v_scalar_folded`
//         c_l = [0.062255859375, 0.060058593750, 0.063476562500, 0.063476562500, 0.061523437500],
//         global layers [5, 11, 17, 23, 29], kv_heads=2, head_dim=512, NeoX active pairs [0, 64))
//   - Full 10-message OECP-2 protocol over Linux AF_UNIX SOCK_STREAM + POSIX /dev/shm bulk-payload
//     shared-memory pool (with private anti-TOCTOU SHA-256 copy-verify):
//       HELLO / CAPABILITIES / OFFER_MANIFEST / WANT_OBJECTS / OBJECT /
//       SEAL / RESUME / VERIFY_PREFIX / PUBLISH_IF_CURRENT / RELEASE
//   - Optimistic CoW Workspace STM (`PUBLISH_IF_CURRENT`) coupled to LlbEvidenceStore DDB Nogoods.
#ifndef LLB_OECP2_H
#define LLB_OECP2_H

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <signal.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#include "llb_continuation.h"

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// 1. Standalone Self-Contained FIPS 180-4 SHA-256 & Domain-Separated LlbCid
// ============================================================================

typedef struct {
  uint8_t bytes[32];
} LlbCid;

#ifndef __cplusplus
_Static_assert(sizeof(LlbCid) == 32, "LlbCid must be 32 bytes");
#endif

typedef struct {
  uint32_t state[8];
  uint64_t total_bytes;
  uint8_t  buf[64];
  size_t   buf_len;
} LlbSha256Ctx;

static inline uint32_t llb_sha256_rotr(uint32_t x, unsigned n) {
  return (x >> n) | (x << (32u - n));
}

static inline uint32_t llb_sha256_load_be32(const uint8_t p[4]) {
  return ((uint32_t)p[0] << 24) |
         ((uint32_t)p[1] << 16) |
         ((uint32_t)p[2] << 8)  |
         ((uint32_t)p[3]);
}

static inline void llb_sha256_store_be32(uint8_t p[4], uint32_t v) {
  p[0] = (uint8_t)(v >> 24);
  p[1] = (uint8_t)(v >> 16);
  p[2] = (uint8_t)(v >> 8);
  p[3] = (uint8_t)(v);
}

static inline void llb_sha256_compress(uint32_t state[8], const uint8_t block[64]) {
  static const uint32_t K64[64] = {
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
  for (unsigned i = 0u; i < 16u; i++) {
    w[i] = llb_sha256_load_be32(block + i * 4u);
  }
  for (unsigned i = 16u; i < 64u; i++) {
    uint32_t s0 = llb_sha256_rotr(w[i - 15u], 7u) ^ llb_sha256_rotr(w[i - 15u], 18u) ^ (w[i - 15u] >> 3);
    uint32_t s1 = llb_sha256_rotr(w[i - 2u], 17u) ^ llb_sha256_rotr(w[i - 2u], 19u) ^ (w[i - 2u] >> 10);
    w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
  }

  uint32_t a = state[0];
  uint32_t b = state[1];
  uint32_t c = state[2];
  uint32_t d = state[3];
  uint32_t e = state[4];
  uint32_t f = state[5];
  uint32_t g = state[6];
  uint32_t h = state[7];

  for (unsigned i = 0u; i < 64u; i++) {
    uint32_t S1  = llb_sha256_rotr(e, 6u) ^ llb_sha256_rotr(e, 11u) ^ llb_sha256_rotr(e, 25u);
    uint32_t ch  = (e & f) ^ ((~e) & g);
    uint32_t t1  = h + S1 + ch + K64[i] + w[i];
    uint32_t S0  = llb_sha256_rotr(a, 2u) ^ llb_sha256_rotr(a, 13u) ^ llb_sha256_rotr(a, 22u);
    uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
    uint32_t t2  = S0 + maj;

    h = g;
    g = f;
    f = e;
    e = d + t1;
    d = c;
    c = b;
    b = a;
    a = t1 + t2;
  }

  state[0] += a;
  state[1] += b;
  state[2] += c;
  state[3] += d;
  state[4] += e;
  state[5] += f;
  state[6] += g;
  state[7] += h;
}

static inline void llb_sha256_init(LlbSha256Ctx* ctx) {
  if (!ctx) return;
  memset(ctx, 0, sizeof(*ctx));
  ctx->state[0] = 0x6a09e667u;
  ctx->state[1] = 0xbb67ae85u;
  ctx->state[2] = 0x3c6ef372u;
  ctx->state[3] = 0xa54ff53au;
  ctx->state[4] = 0x510e527fu;
  ctx->state[5] = 0x9b05688cu;
  ctx->state[6] = 0x1f83d9abu;
  ctx->state[7] = 0x5be0cd19u;
}

static inline void llb_sha256_update(LlbSha256Ctx* ctx, const void* data, size_t len) {
  if (!ctx || len == 0u) return;
  const uint8_t* p = (const uint8_t*)data;
  ctx->total_bytes += (uint64_t)len;

  if (ctx->buf_len > 0u) {
    size_t take = 64u - ctx->buf_len;
    if (take > len) take = len;
    memcpy(ctx->buf + ctx->buf_len, p, take);
    ctx->buf_len += take;
    p   += take;
    len -= take;
    if (ctx->buf_len == 64u) {
      llb_sha256_compress(ctx->state, ctx->buf);
      ctx->buf_len = 0u;
    }
  }

  while (len >= 64u) {
    llb_sha256_compress(ctx->state, p);
    p   += 64u;
    len -= 64u;
  }

  if (len > 0u) {
    memcpy(ctx->buf, p, len);
    ctx->buf_len = len;
  }
}

static inline void llb_sha256_final(LlbSha256Ctx* ctx, uint8_t out_digest[32]) {
  if (!ctx || !out_digest) return;
  uint64_t total_bits = ctx->total_bytes << 3;

  ctx->buf[ctx->buf_len++] = 0x80u;
  if (ctx->buf_len > 56u) {
    while (ctx->buf_len < 64u) ctx->buf[ctx->buf_len++] = 0u;
    llb_sha256_compress(ctx->state, ctx->buf);
    ctx->buf_len = 0u;
  }
  while (ctx->buf_len < 56u) ctx->buf[ctx->buf_len++] = 0u;

  llb_sha256_store_be32(ctx->buf + 56u, (uint32_t)(total_bits >> 32));
  llb_sha256_store_be32(ctx->buf + 60u, (uint32_t)(total_bits & 0xffffffffu));
  llb_sha256_compress(ctx->state, ctx->buf);

  for (unsigned i = 0u; i < 8u; i++) {
    llb_sha256_store_be32(out_digest + i * 4u, ctx->state[i]);
  }
  memset(ctx, 0, sizeof(*ctx));
}

static inline void llb_sha256_oneshot(const void* data, size_t len, uint8_t out_digest[32]) {
  LlbSha256Ctx ctx;
  llb_sha256_init(&ctx);
  if (len > 0u && data) llb_sha256_update(&ctx, data, len);
  llb_sha256_final(&ctx, out_digest);
}

static inline void llb_bytes_to_hex32(const uint8_t bytes[32], char out_hex[65]) {
  static const char HEX[16] = {
    '0','1','2','3','4','5','6','7','8','9','a','b','c','d','e','f'
  };
  for (unsigned i = 0u; i < 32u; i++) {
    out_hex[i * 2u]      = HEX[(bytes[i] >> 4) & 0x0fu];
    out_hex[i * 2u + 1u] = HEX[bytes[i] & 0x0fu];
  }
  out_hex[64] = '\0';
}

static inline LlbCid llb_cid_zero(void) {
  LlbCid c;
  memset(&c, 0, sizeof(c));
  return c;
}

static inline int llb_cid_eq(const LlbCid* a, const LlbCid* b) {
  if (!a || !b) return 0;
  return memcmp(a->bytes, b->bytes, 32u) == 0;
}

static inline int llb_cid_is_zero(const LlbCid* a) {
  if (!a) return 1;
  uint8_t acc = 0u;
  for (unsigned i = 0u; i < 32u; i++) acc |= a->bytes[i];
  return acc == 0u;
}

static inline void llb_cid_to_hex(const LlbCid* c, char out_hex[65]) {
  if (!c || !out_hex) return;
  llb_bytes_to_hex32(c->bytes, out_hex);
}

// Explicit Little-Endian Wire Primitives (Zero unaligned casts, zero host-endian assumptions)
static inline void oecp2_put_u16_le(uint8_t* p, uint16_t v) {
  p[0] = (uint8_t)(v & 0xffu);
  p[1] = (uint8_t)((v >> 8) & 0xffu);
}

static inline uint16_t oecp2_get_u16_le(const uint8_t* p) {
  return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline void oecp2_put_u32_le(uint8_t* p, uint32_t v) {
  p[0] = (uint8_t)(v & 0xffu);
  p[1] = (uint8_t)((v >> 8) & 0xffu);
  p[2] = (uint8_t)((v >> 16) & 0xffu);
  p[3] = (uint8_t)((v >> 24) & 0xffu);
}

static inline uint32_t oecp2_get_u32_le(const uint8_t* p) {
  return ((uint32_t)p[0])       |
         ((uint32_t)p[1] << 8)  |
         ((uint32_t)p[2] << 16) |
         ((uint32_t)p[3] << 24);
}

static inline void oecp2_put_u64_le(uint8_t* p, uint64_t v) {
  oecp2_put_u32_le(p,      (uint32_t)(v & 0xffffffffULL));
  oecp2_put_u32_le(p + 4u, (uint32_t)(v >> 32));
}

static inline uint64_t oecp2_get_u64_le(const uint8_t* p) {
  return (uint64_t)oecp2_get_u32_le(p) | ((uint64_t)oecp2_get_u32_le(p + 4u) << 32);
}

static inline void oecp2_put_f32_le(uint8_t* p, float f) {
  uint32_t bits = 0u;
  memcpy(&bits, &f, sizeof(bits));
  oecp2_put_u32_le(p, bits);
}

static inline float oecp2_get_f32_le(const uint8_t* p) {
  uint32_t bits = oecp2_get_u32_le(p);
  float f = 0.0f;
  memcpy(&f, &bits, sizeof(f));
  return f;
}

// Length-delimited domain-separated canonical CID construction (Astra Round 0 §5.2):
//   SHA256("LLB-OECP2-CID-v1" || u32_le(|domain|) || domain || u64_le(|payload|) || payload)
static inline void llb_cid_from_domain(const char* domain, const void* payload, size_t len,
                                       LlbCid* out_cid) {
  if (!out_cid) return;
  static const uint8_t PREFIX[16] = {
    'L','L','B','-','O','E','C','P','2','-','C','I','D','-','v','1'
  };
  const char* dom = domain ? domain : "";
  size_t dom_len  = strlen(dom);
  uint8_t len_hdr[12];
  oecp2_put_u32_le(len_hdr,      (uint32_t)dom_len);
  oecp2_put_u64_le(len_hdr + 4u, (uint64_t)len);

  LlbSha256Ctx ctx;
  llb_sha256_init(&ctx);
  llb_sha256_update(&ctx, PREFIX, sizeof(PREFIX));
  llb_sha256_update(&ctx, len_hdr, 4u);
  if (dom_len > 0u) llb_sha256_update(&ctx, dom, dom_len);
  llb_sha256_update(&ctx, len_hdr + 4u, 8u);
  if (len > 0u && payload) llb_sha256_update(&ctx, payload, len);
  llb_sha256_final(&ctx, out_cid->bytes);
}

// ============================================================================
// 2. Canonical Explicit-Endian Protocol Structures (Zero ABI Padding!)
// ============================================================================

typedef enum {
  OECP2_OK                    =  0,
  OECP2_ERR_ARG               = -1,
  OECP2_ERR_IO                = -2,
  OECP2_ERR_OOM               = -3,
  OECP2_ERR_BAD_MAGIC         = -4,
  OECP2_ERR_BAD_VERSION       = -5,
  OECP2_ERR_BAD_OPCODE        = -6,
  OECP2_ERR_FRAME_TOO_LARGE   = -7,
  OECP2_ERR_TRUNCATED         = -8,
  OECP2_ERR_CID_MISMATCH      = -9,
  OECP2_ERR_MODEL_MISMATCH    = -10,
  OECP2_ERR_CONTRACT_MISMATCH = -11,
  OECP2_ERR_ROOT_MISMATCH     = -12,
  OECP2_ERR_MISSING_OBJECT    = -13,
  OECP2_ERR_NOT_SEALED        = -14,
  OECP2_ERR_STALE_WORLD       = -15,
  OECP2_ERR_SHM               = -16
} Oecp2Status;

static inline const char* oecp2_status_name(int rc) {
  switch (rc) {
    case OECP2_OK:                    return "OECP2_OK";
    case OECP2_ERR_ARG:               return "OECP2_ERR_ARG";
    case OECP2_ERR_IO:                return "OECP2_ERR_IO";
    case OECP2_ERR_OOM:               return "OECP2_ERR_OOM";
    case OECP2_ERR_BAD_MAGIC:         return "OECP2_ERR_BAD_MAGIC";
    case OECP2_ERR_BAD_VERSION:       return "OECP2_ERR_BAD_VERSION";
    case OECP2_ERR_BAD_OPCODE:        return "OECP2_ERR_BAD_OPCODE";
    case OECP2_ERR_FRAME_TOO_LARGE:   return "OECP2_ERR_FRAME_TOO_LARGE";
    case OECP2_ERR_TRUNCATED:         return "OECP2_ERR_TRUNCATED";
    case OECP2_ERR_CID_MISMATCH:      return "OECP2_ERR_CID_MISMATCH";
    case OECP2_ERR_MODEL_MISMATCH:    return "OECP2_ERR_MODEL_MISMATCH";
    case OECP2_ERR_CONTRACT_MISMATCH: return "OECP2_ERR_CONTRACT_MISMATCH";
    case OECP2_ERR_ROOT_MISMATCH:     return "OECP2_ERR_ROOT_MISMATCH";
    case OECP2_ERR_MISSING_OBJECT:    return "OECP2_ERR_MISSING_OBJECT";
    case OECP2_ERR_NOT_SEALED:        return "OECP2_ERR_NOT_SEALED";
    case OECP2_ERR_STALE_WORLD:       return "OECP2_ERR_STALE_WORLD";
    case OECP2_ERR_SHM:               return "OECP2_ERR_SHM";
    default:                          return "OECP2_ERR_UNKNOWN";
  }
}

#define OECP2_MAGIC            0x32504345u /* "ECP2" */
#define OECP2_VERSION          2u
#define OECP2_MAX_FRAME_BYTES  (64ULL * 1024ULL * 1024ULL) /* 64 MiB per frame safety ceiling */

// Complete 10-message OECP-2 opcode set (Astra Round 0 §5.5) + graceful daemon stop
typedef enum {
  OECP2_OP_HELLO              = 1,
  OECP2_OP_CAPABILITIES       = 2,
  OECP2_OP_OFFER_MANIFEST     = 3,
  OECP2_OP_WANT_OBJECTS       = 4,
  OECP2_OP_OBJECT             = 5,
  OECP2_OP_SEAL               = 6,
  OECP2_OP_RESUME             = 7,
  OECP2_OP_VERIFY_PREFIX      = 8,
  OECP2_OP_PUBLISH_IF_CURRENT = 9,
  OECP2_OP_RELEASE            = 10,
  OECP2_OP_QUERY_AUTHORITY    = 254,
  OECP2_OP_SHUTDOWN           = 255
} Oecp2Opcode;

// Capability flags negotiated during HELLO / CAPABILITIES
#define OECP2_CAP_FOLDED_KV          (1u << 0)
#define OECP2_CAP_SEPARATE_KV        (1u << 1)
#define OECP2_CAP_MERKLE_DEDUP       (1u << 2)
#define OECP2_CAP_OPTIMISTIC_PUBLISH (1u << 3)
#define OECP2_CAP_SHM_ZEROCOPY       (1u << 4)

typedef struct {
  uint32_t magic;
  uint16_t version;
  uint16_t opcode;
  uint64_t request_id;
  uint64_t payload_bytes;
  uint64_t epoch;
} Oecp2Header;

#define OECP2_HEADER_WIRE_BYTES 32u
#ifndef __cplusplus
_Static_assert(sizeof(Oecp2Header) == 32, "Oecp2Header must be 32 bytes");
#endif

static inline void oecp2_hdr_encode(const Oecp2Header* h, uint8_t out[OECP2_HEADER_WIRE_BYTES]) {
  oecp2_put_u32_le(out + 0u,  h->magic);
  oecp2_put_u16_le(out + 4u,  h->version);
  oecp2_put_u16_le(out + 6u,  h->opcode);
  oecp2_put_u64_le(out + 8u,  h->request_id);
  oecp2_put_u64_le(out + 16u, h->payload_bytes);
  oecp2_put_u64_le(out + 24u, h->epoch);
}

static inline int oecp2_hdr_decode(const uint8_t in[OECP2_HEADER_WIRE_BYTES], Oecp2Header* h) {
  if (!in || !h) return OECP2_ERR_ARG;
  h->magic         = oecp2_get_u32_le(in + 0u);
  h->version       = oecp2_get_u16_le(in + 4u);
  h->opcode        = oecp2_get_u16_le(in + 6u);
  h->request_id    = oecp2_get_u64_le(in + 8u);
  h->payload_bytes = oecp2_get_u64_le(in + 16u);
  h->epoch         = oecp2_get_u64_le(in + 24u);

  if (h->magic != OECP2_MAGIC) return OECP2_ERR_BAD_MAGIC;
  if (h->version != OECP2_VERSION) return OECP2_ERR_BAD_VERSION;
  if (h->payload_bytes > OECP2_MAX_FRAME_BYTES) return OECP2_ERR_FRAME_TOO_LARGE;
  return OECP2_OK;
}

// Canonical Continuation Manifest (Astra Round 0 §5.2)
typedef struct {
  LlbCid model;
  LlbCid tokenizer;
  LlbCid numeric_contract;
  LlbCid program;
  LlbCid policy;
  LlbCid token_prefix;
  LlbCid kv_root;
  LlbCid recurrent_root;
  LlbCid controller_root;
  LlbCid workspace_root;
  LlbCid evidence_root;
  LlbCid parent;

  uint64_t logical_pos;
  uint64_t logical_epoch;
  uint32_t next_token;
  uint32_t flags;
} LlbContinuationManifest;

#define LLB_MANIFEST_WIRE_BYTES 408u

static inline void llb_manifest_encode(const LlbContinuationManifest* m,
                                       uint8_t out[LLB_MANIFEST_WIRE_BYTES]) {
  memcpy(out + 0u   * 32u, m->model.bytes,            32u);
  memcpy(out + 1u   * 32u, m->tokenizer.bytes,        32u);
  memcpy(out + 2u   * 32u, m->numeric_contract.bytes, 32u);
  memcpy(out + 3u   * 32u, m->program.bytes,          32u);
  memcpy(out + 4u   * 32u, m->policy.bytes,           32u);
  memcpy(out + 5u   * 32u, m->token_prefix.bytes,     32u);
  memcpy(out + 6u   * 32u, m->kv_root.bytes,          32u);
  memcpy(out + 7u   * 32u, m->recurrent_root.bytes,   32u);
  memcpy(out + 8u   * 32u, m->controller_root.bytes,  32u);
  memcpy(out + 9u   * 32u, m->workspace_root.bytes,   32u);
  memcpy(out + 10u  * 32u, m->evidence_root.bytes,    32u);
  memcpy(out + 11u  * 32u, m->parent.bytes,           32u);
  oecp2_put_u64_le(out + 384u, m->logical_pos);
  oecp2_put_u64_le(out + 392u, m->logical_epoch);
  oecp2_put_u32_le(out + 400u, m->next_token);
  oecp2_put_u32_le(out + 404u, m->flags);
}

static inline void llb_manifest_decode(const uint8_t in[LLB_MANIFEST_WIRE_BYTES],
                                       LlbContinuationManifest* m) {
  memcpy(m->model.bytes,            in + 0u  * 32u, 32u);
  memcpy(m->tokenizer.bytes,        in + 1u  * 32u, 32u);
  memcpy(m->numeric_contract.bytes, in + 2u  * 32u, 32u);
  memcpy(m->program.bytes,          in + 3u  * 32u, 32u);
  memcpy(m->policy.bytes,           in + 4u  * 32u, 32u);
  memcpy(m->token_prefix.bytes,     in + 5u  * 32u, 32u);
  memcpy(m->kv_root.bytes,          in + 6u  * 32u, 32u);
  memcpy(m->recurrent_root.bytes,   in + 7u  * 32u, 32u);
  memcpy(m->controller_root.bytes,  in + 8u  * 32u, 32u);
  memcpy(m->workspace_root.bytes,   in + 9u  * 32u, 32u);
  memcpy(m->evidence_root.bytes,    in + 10u * 32u, 32u);
  memcpy(m->parent.bytes,           in + 11u * 32u, 32u);
  m->logical_pos   = oecp2_get_u64_le(in + 384u);
  m->logical_epoch = oecp2_get_u64_le(in + 392u);
  m->next_token    = oecp2_get_u32_le(in + 400u);
  m->flags         = oecp2_get_u32_le(in + 404u);
}

static inline void llb_manifest_compute_cid(const LlbContinuationManifest* m, LlbCid* out_cid) {
  uint8_t wire[LLB_MANIFEST_WIRE_BYTES];
  llb_manifest_encode(m, wire);
  llb_cid_from_domain("oecp2.manifest.v1", wire, sizeof(wire), out_cid);
}

// Canonical KV Page Descriptor (Astra Round 0 §5.2)
typedef struct {
  LlbCid semantic_contract;
  LlbCid prefix_at_start;
  LlbCid payload;

  uint64_t logical_start;
  uint32_t valid_tokens;
  uint16_t layer_first;
  uint16_t layer_count;

  uint16_t geometry;
  uint16_t dtype;
  uint16_t codec;
  uint16_t flags;
} LlbPageDescriptor;

#define LLB_PAGE_DESC_WIRE_BYTES 120u

static inline void llb_page_desc_encode(const LlbPageDescriptor* d,
                                        uint8_t out[LLB_PAGE_DESC_WIRE_BYTES]) {
  memcpy(out + 0u,  d->semantic_contract.bytes, 32u);
  memcpy(out + 32u, d->prefix_at_start.bytes,   32u);
  memcpy(out + 64u, d->payload.bytes,           32u);
  oecp2_put_u64_le(out + 96u,  d->logical_start);
  oecp2_put_u32_le(out + 104u, d->valid_tokens);
  oecp2_put_u16_le(out + 108u, d->layer_first);
  oecp2_put_u16_le(out + 110u, d->layer_count);
  oecp2_put_u16_le(out + 112u, d->geometry);
  oecp2_put_u16_le(out + 114u, d->dtype);
  oecp2_put_u16_le(out + 116u, d->codec);
  oecp2_put_u16_le(out + 118u, d->flags);
}

static inline void llb_page_desc_decode(const uint8_t in[LLB_PAGE_DESC_WIRE_BYTES],
                                        LlbPageDescriptor* d) {
  memcpy(d->semantic_contract.bytes, in + 0u,  32u);
  memcpy(d->prefix_at_start.bytes,   in + 32u, 32u);
  memcpy(d->payload.bytes,           in + 64u, 32u);
  d->logical_start = oecp2_get_u64_le(in + 96u);
  d->valid_tokens  = oecp2_get_u32_le(in + 104u);
  d->layer_first   = oecp2_get_u16_le(in + 108u);
  d->layer_count   = oecp2_get_u16_le(in + 110u);
  d->geometry      = oecp2_get_u16_le(in + 112u);
  d->dtype         = oecp2_get_u16_le(in + 114u);
  d->codec         = oecp2_get_u16_le(in + 116u);
  d->flags         = oecp2_get_u16_le(in + 118u);
}

static inline void llb_page_desc_compute_cid(const LlbPageDescriptor* d, LlbCid* out_cid) {
  uint8_t wire[LLB_PAGE_DESC_WIRE_BYTES];
  llb_page_desc_encode(d, wire);
  llb_cid_from_domain("oecp2.page_desc.v1", wire, sizeof(wire), out_cid);
}

// ---- Gemma-4 26B `k_eq_v_scalar_folded` & SWA Semantic Contracts ------------
typedef enum {
  LLB_KV_REP_K_EQ_V_SCALAR_FOLDED = 1, // Single pre-RoPE V plane; K(j) = c[l] * R(j) * V(j)
  LLB_KV_REP_SEPARATE_KV          = 2, // Separate K and V planes (global dual-KV baseline)
  LLB_KV_REP_SWA_SEPARATE_KV      = 3  // Sliding-Window Attention separate K and V planes
} LlbKvRepresentation;

typedef enum {
  LLB_KV_DTYPE_FP16 = 1,
  LLB_KV_DTYPE_Q8_0 = 2,
  LLB_KV_DTYPE_FP32 = 3
} LlbKvDtype;

typedef enum {
  LLB_KV_CODEC_RAW = 0
} LlbKvCodec;

typedef enum {
  LLB_ROPE_NEOX_HALF = 1
} LlbRopePairing;

typedef enum {
  LLB_STORED_NORMALIZED_PRE_ROPE = 1,
  LLB_STORED_BAKED_ROPE_KV       = 2
} LlbStoredValueConvention;

#define LLB_G4_NUM_GLOBAL_LAYERS 5u
#define LLB_G4_NUM_SWA_LAYERS    25u
#define LLB_G4_PAGE_TOKENS       16u
#define LLB_G4_SWA_WINDOW        1024u
#define LLB_MAX_ROPE_PAIRS       256u

typedef struct {
  LlbCid   model_cid;
  uint16_t representation;     // LlbKvRepresentation
  uint16_t payload_dtype;      // LlbKvDtype
  uint16_t codec;              // LlbKvCodec
  uint16_t n_layers;           // 5 for Gemma-4 Global, 25 for Gemma-4 SWA
  uint16_t kv_heads;           // 2 for Global, 8 for SWA
  uint16_t head_dim;           // 512 for Global, 256 for SWA
  uint16_t page_tokens;        // 16
  uint16_t window_tokens;      // 0 for Global, 1024 for SWA
  uint16_t rope_pairing;       // LLB_ROPE_NEOX_HALF
  uint16_t active_pair_start;  // 0
  uint16_t active_pair_end;    // 64 for Global ([0, 64)), 128 for SWA
  uint16_t stored_value;       // LLB_STORED_NORMALIZED_PRE_ROPE vs BAKED_ROPE_KV
  float    rope_theta;         // 1e6f for Global, 1e4f for SWA
  uint16_t global_layers[LLB_G4_NUM_GLOBAL_LAYERS]; // [5, 11, 17, 23, 29] when global
  uint16_t reserved_pad;       // Always serialized as 0
  float    c_l[LLB_G4_NUM_GLOBAL_LAYERS];           // Exact Gemma-4 26B attn_k_norm scalars
  uint16_t rope_dim;           // 512 for Global, 256 for SWA (matches llb_gemma4.h:1033-1041)
  uint16_t rope_reserved;      // Always serialized as 0
  float    rope_freq_weights[LLB_MAX_ROPE_PAIRS];   // Per-pair rope_freqs.weight[r] multipliers
} LlbKvSemanticContract;

#define LLB_KV_CONTRACT_WIRE_BYTES 1120u

// Self-contained IEEE-754 FP64 pow(base, exp) for base > 0 (0 libm / -lm dependency, 0 platform drift)
static inline double oecp2_pow_pos_f64(double base, double exponent) {
  if (base <= 0.0) return 0.0;
  if (exponent == 0.0 || base == 1.0) return 1.0;
  uint64_t u = 0ULL;
  memcpy(&u, &base, sizeof(u));
  int e2 = (int)((u >> 52) & 0x7ffULL) - 1023;
  uint64_t mu = (u & 0x000fffffffffffffULL) | 0x3ff0000000000000ULL;
  double m = 1.0;
  memcpy(&m, &mu, sizeof(m));
  if (m > 1.4142135623730951) {
    m *= 0.5;
    e2 += 1;
  }
  double t = (m - 1.0) / (m + 1.0);
  double t2 = t * t;
  double tk = t;
  double lnm = 0.0;
  for (int k = 0; k < 10; k++) {
    lnm += tk / (double)(2 * k + 1);
    tk *= t2;
  }
  lnm *= 2.0;
  const double ln2 = 0.69314718055994530942;
  double y = exponent * ((double)e2 * ln2 + lnm);
  if (y < -700.0) return 0.0;
  int k2 = (int)(y / ln2 + (y >= 0.0 ? 0.5 : -0.5));
  double r = y - (double)k2 * ln2;
  double term = 1.0;
  double ex = 1.0;
  for (int n = 1; n <= 16; n++) {
    term *= r / (double)n;
    ex += term;
  }
  int64_t biased = (int64_t)k2 + 1023;
  if (biased <= 0) return 0.0;
  if (biased >= 2047) biased = 2046;
  uint64_t scale_u = (uint64_t)biased << 52;
  double scale = 1.0;
  memcpy(&scale, &scale_u, sizeof(scale));
  return ex * scale;
}

// Compute exact effective RoPE angular multiplier omega_r matching host/llb_gemma4.h:1032-1046:
//   omega_r = theta^{-2r / rope_dim} / rope_freq_weights[r]  for active pairs with weight < 1e20,
//   omega_r = 0.0f                                           otherwise.
static inline float llb_kv_contract_effective_omega(const LlbKvSemanticContract* c, uint16_t r) {
  if (!c) return 0.0f;
  uint16_t n_pairs = (uint16_t)(c->head_dim / 2u);
  if (r >= n_pairs || r >= LLB_MAX_ROPE_PAIRS) return 0.0f;
  if (r < c->active_pair_start || r >= c->active_pair_end) return 0.0f;
  float w = c->rope_freq_weights[r];
  if (w <= 0.0f || w >= 1.0e20f) return 0.0f;
  uint16_t rdim = c->rope_dim ? c->rope_dim : c->head_dim;
  double inv = oecp2_pow_pos_f64((double)c->rope_theta, -2.0 * (double)r / (double)rdim);
  return (float)(inv / (double)w);
}

static inline void llb_kv_contract_encode(const LlbKvSemanticContract* c,
                                          uint8_t out[LLB_KV_CONTRACT_WIRE_BYTES]) {
  memcpy(out + 0u, c->model_cid.bytes, 32u);
  oecp2_put_u16_le(out + 32u, c->representation);
  oecp2_put_u16_le(out + 34u, c->payload_dtype);
  oecp2_put_u16_le(out + 36u, c->codec);
  oecp2_put_u16_le(out + 38u, c->n_layers);
  oecp2_put_u16_le(out + 40u, c->kv_heads);
  oecp2_put_u16_le(out + 42u, c->head_dim);
  oecp2_put_u16_le(out + 44u, c->page_tokens);
  oecp2_put_u16_le(out + 46u, c->window_tokens);
  oecp2_put_u16_le(out + 48u, c->rope_pairing);
  oecp2_put_u16_le(out + 50u, c->active_pair_start);
  oecp2_put_u16_le(out + 52u, c->active_pair_end);
  oecp2_put_u16_le(out + 54u, c->stored_value);
  oecp2_put_f32_le(out + 56u, c->rope_theta);
  for (unsigned i = 0u; i < LLB_G4_NUM_GLOBAL_LAYERS; i++) {
    oecp2_put_u16_le(out + 60u + i * 2u, c->global_layers[i]);
  }
  oecp2_put_u16_le(out + 70u, 0u);
  for (unsigned i = 0u; i < LLB_G4_NUM_GLOBAL_LAYERS; i++) {
    oecp2_put_f32_le(out + 72u + i * 4u, c->c_l[i]);
  }
  oecp2_put_u16_le(out + 92u, c->rope_dim);
  oecp2_put_u16_le(out + 94u, 0u);
  for (unsigned r = 0u; r < LLB_MAX_ROPE_PAIRS; r++) {
    oecp2_put_f32_le(out + 96u + r * 4u, c->rope_freq_weights[r]);
  }
}

static inline void llb_kv_contract_decode(const uint8_t in[LLB_KV_CONTRACT_WIRE_BYTES],
                                          LlbKvSemanticContract* c) {
  memset(c, 0, sizeof(*c));
  memcpy(c->model_cid.bytes, in + 0u, 32u);
  c->representation    = oecp2_get_u16_le(in + 32u);
  c->payload_dtype     = oecp2_get_u16_le(in + 34u);
  c->codec             = oecp2_get_u16_le(in + 36u);
  c->n_layers          = oecp2_get_u16_le(in + 38u);
  c->kv_heads          = oecp2_get_u16_le(in + 40u);
  c->head_dim          = oecp2_get_u16_le(in + 42u);
  c->page_tokens       = oecp2_get_u16_le(in + 44u);
  c->window_tokens     = oecp2_get_u16_le(in + 46u);
  c->rope_pairing      = oecp2_get_u16_le(in + 48u);
  c->active_pair_start = oecp2_get_u16_le(in + 50u);
  c->active_pair_end   = oecp2_get_u16_le(in + 52u);
  c->stored_value      = oecp2_get_u16_le(in + 54u);
  c->rope_theta        = oecp2_get_f32_le(in + 56u);
  for (unsigned i = 0u; i < LLB_G4_NUM_GLOBAL_LAYERS; i++) {
    c->global_layers[i] = oecp2_get_u16_le(in + 60u + i * 2u);
  }
  c->reserved_pad      = oecp2_get_u16_le(in + 70u);
  for (unsigned i = 0u; i < LLB_G4_NUM_GLOBAL_LAYERS; i++) {
    c->c_l[i] = oecp2_get_f32_le(in + 72u + i * 4u);
  }
  c->rope_dim          = oecp2_get_u16_le(in + 92u);
  c->rope_reserved     = oecp2_get_u16_le(in + 94u);
  for (unsigned r = 0u; r < LLB_MAX_ROPE_PAIRS; r++) {
    c->rope_freq_weights[r] = oecp2_get_f32_le(in + 96u + r * 4u);
  }
}

static inline void llb_kv_contract_compute_cid(const LlbKvSemanticContract* c, LlbCid* out_cid) {
  uint8_t wire[LLB_KV_CONTRACT_WIRE_BYTES];
  llb_kv_contract_encode(c, wire);
  llb_cid_from_domain("oecp2.kv_contract.v1", wire, sizeof(wire), out_cid);
}

static inline size_t llb_kv_contract_page_bytes(const LlbKvSemanticContract* c) {
  if (!c) return 0u;
  size_t elem_bytes = (c->payload_dtype == (uint16_t)LLB_KV_DTYPE_FP16) ? 2u :
                      (c->payload_dtype == (uint16_t)LLB_KV_DTYPE_FP32) ? 4u : 0u;
  if (elem_bytes == 0u) return 0u;
  size_t planes = (c->representation == (uint16_t)LLB_KV_REP_K_EQ_V_SCALAR_FOLDED) ? 1u : 2u;
  return (size_t)c->page_tokens * (size_t)c->n_layers * planes *
         (size_t)c->kv_heads * (size_t)c->head_dim * elem_bytes;
}

// Exact Gemma-4 26B-A4B `k_eq_v_scalar_folded` Global contract initializer (Astra §§3.7, 5.5)
static inline void llb_gemma4_init_folded_global_contract(const LlbCid* model_cid,
                                                          LlbKvSemanticContract* c) {
  static const uint16_t G4_GLOB_LAYERS[5] = { 5u, 11u, 17u, 23u, 29u };
  static const float    G4_GLOB_CL[5]     = {
    0.062255859375f,
    0.060058593750f,
    0.063476562500f,
    0.063476562500f,
    0.061523437500f
  };
  memset(c, 0, sizeof(*c));
  if (model_cid) c->model_cid = *model_cid;
  c->representation    = (uint16_t)LLB_KV_REP_K_EQ_V_SCALAR_FOLDED;
  c->payload_dtype     = (uint16_t)LLB_KV_DTYPE_FP16;
  c->codec             = (uint16_t)LLB_KV_CODEC_RAW;
  c->n_layers          = LLB_G4_NUM_GLOBAL_LAYERS;
  c->kv_heads          = 2u;
  c->head_dim          = 512u;
  c->page_tokens       = LLB_G4_PAGE_TOKENS;
  c->window_tokens     = 0u;
  c->rope_pairing      = (uint16_t)LLB_ROPE_NEOX_HALF;
  c->active_pair_start = 0u;
  c->active_pair_end   = 64u;
  c->stored_value      = (uint16_t)LLB_STORED_NORMALIZED_PRE_ROPE;
  c->rope_theta        = 1000000.0f;
  c->rope_dim          = 512u;
  for (unsigned i = 0u; i < 5u; i++) {
    c->global_layers[i] = G4_GLOB_LAYERS[i];
    c->c_l[i]           = G4_GLOB_CL[i];
  }
  for (unsigned r = 0u; r < LLB_MAX_ROPE_PAIRS; r++) {
    c->rope_freq_weights[r] = (r < 64u) ? 1.0f : 1.0e30f;
  }
}

// Separate K/V Global contract (for 80 MiB vs 40 MiB Dual-KV baseline benchmark)
static inline void llb_gemma4_init_dual_global_contract(const LlbCid* model_cid,
                                                        LlbKvSemanticContract* c) {
  llb_gemma4_init_folded_global_contract(model_cid, c);
  c->representation = (uint16_t)LLB_KV_REP_SEPARATE_KV;
  c->stored_value   = (uint16_t)LLB_STORED_BAKED_ROPE_KV;
}

// Live Sliding-Window Attention (`W = 1024`, 25 layers, 8 heads, hd=256, separate K/V = 3.125 MiB/page)
static inline void llb_gemma4_init_swa_contract(const LlbCid* model_cid,
                                                LlbKvSemanticContract* c) {
  memset(c, 0, sizeof(*c));
  if (model_cid) c->model_cid = *model_cid;
  c->representation    = (uint16_t)LLB_KV_REP_SWA_SEPARATE_KV;
  c->payload_dtype     = (uint16_t)LLB_KV_DTYPE_FP16;
  c->codec             = (uint16_t)LLB_KV_CODEC_RAW;
  c->n_layers          = LLB_G4_NUM_SWA_LAYERS;
  c->kv_heads          = 8u;
  c->head_dim          = 256u;
  c->page_tokens       = LLB_G4_PAGE_TOKENS;
  c->window_tokens     = LLB_G4_SWA_WINDOW;
  c->rope_pairing      = (uint16_t)LLB_ROPE_NEOX_HALF;
  c->active_pair_start = 0u;
  c->active_pair_end   = 128u;
  c->stored_value      = (uint16_t)LLB_STORED_BAKED_ROPE_KV;
  c->rope_theta        = 10000.0f;
  c->rope_dim          = 256u;
  for (unsigned r = 0u; r < LLB_MAX_ROPE_PAIRS; r++) {
    c->rope_freq_weights[r] = (r < 128u) ? 1.0f : 1.0e30f;
  }
}

// Strict bit-exact contract verifier on the receiving worker (fail-closed on any 1-bit tamper!)
static inline int llb_gemma4_validate_kv_contract(const LlbCid* expected_model_cid,
                                                  const LlbKvSemanticContract* got) {
  if (!expected_model_cid || !got) return OECP2_ERR_ARG;
  if (!llb_cid_eq(&got->model_cid, expected_model_cid)) return OECP2_ERR_MODEL_MISMATCH;
  if (got->reserved_pad != 0u || got->rope_reserved != 0u) return OECP2_ERR_CONTRACT_MISMATCH;

  LlbKvSemanticContract ref;
  if (got->representation == (uint16_t)LLB_KV_REP_K_EQ_V_SCALAR_FOLDED) {
    llb_gemma4_init_folded_global_contract(expected_model_cid, &ref);
  } else if (got->representation == (uint16_t)LLB_KV_REP_SEPARATE_KV) {
    llb_gemma4_init_dual_global_contract(expected_model_cid, &ref);
  } else if (got->representation == (uint16_t)LLB_KV_REP_SWA_SEPARATE_KV) {
    llb_gemma4_init_swa_contract(expected_model_cid, &ref);
  } else {
    return OECP2_ERR_CONTRACT_MISMATCH;
  }

  uint8_t w_got[LLB_KV_CONTRACT_WIRE_BYTES];
  uint8_t w_ref[LLB_KV_CONTRACT_WIRE_BYTES];
  llb_kv_contract_encode(got, w_got);
  llb_kv_contract_encode(&ref, w_ref);
  return (memcmp(w_got, w_ref, LLB_KV_CONTRACT_WIRE_BYTES) == 0)
      ? OECP2_OK
      : OECP2_ERR_CONTRACT_MISMATCH;
}

// Compute canonical Merkle root CID over global + live SWA page descriptor tables
static inline void llb_compute_kv_merkle_root(const LlbKvSemanticContract* glob_contract,
                                              const LlbKvSemanticContract* swa_contract,
                                              uint64_t swa_window_start,
                                              const LlbPageDescriptor* glob_pages,
                                              uint32_t n_glob_pages,
                                              const LlbPageDescriptor* swa_pages,
                                              uint32_t n_swa_pages,
                                              LlbCid* out_kv_root) {
  LlbCid gc_cid, sc_cid;
  llb_kv_contract_compute_cid(glob_contract, &gc_cid);
  llb_kv_contract_compute_cid(swa_contract, &sc_cid);

  size_t total_len = 32u + 32u + 8u + 4u + 4u +
                     ((size_t)n_glob_pages + (size_t)n_swa_pages) * 32u;
  uint8_t* buf = (uint8_t*)malloc(total_len);
  if (!buf) {
    *out_kv_root = llb_cid_zero();
    return;
  }

  memcpy(buf + 0u,  gc_cid.bytes, 32u);
  memcpy(buf + 32u, sc_cid.bytes, 32u);
  oecp2_put_u64_le(buf + 64u, swa_window_start);
  oecp2_put_u32_le(buf + 72u, n_glob_pages);
  oecp2_put_u32_le(buf + 76u, n_swa_pages);

  size_t off = 80u;
  for (uint32_t i = 0u; i < n_glob_pages; i++) {
    LlbCid dc;
    llb_page_desc_compute_cid(&glob_pages[i], &dc);
    memcpy(buf + off, dc.bytes, 32u);
    off += 32u;
  }
  for (uint32_t i = 0u; i < n_swa_pages; i++) {
    LlbCid dc;
    llb_page_desc_compute_cid(&swa_pages[i], &dc);
    memcpy(buf + off, dc.bytes, 32u);
    off += 32u;
  }

  llb_cid_from_domain("oecp2.kv_merkle_root.v1", buf, total_len, out_kv_root);
  free(buf);
}

// Compute canonical RoPE frequency-schedule identity (zero libm rounding drift across platforms):
// commits (head_dim, n_pairs, rope_dim, rope_pairing, active_pair_start..end, rope_theta, AND
// both the per-pair rope_freqs.weight[r] multipliers and effective IEEE-754 float32 omega_r vector).
static inline void llb_compute_rope_freq_cid(const LlbKvSemanticContract* c, LlbCid* out_cid) {
  uint8_t buf[16u + LLB_MAX_ROPE_PAIRS * 9u];
  memset(buf, 0, sizeof(buf));
  uint16_t n_pairs = (uint16_t)(c->head_dim / 2u);
  if (n_pairs > LLB_MAX_ROPE_PAIRS) n_pairs = LLB_MAX_ROPE_PAIRS;
  oecp2_put_u16_le(buf + 0u,  c->head_dim);
  oecp2_put_u16_le(buf + 2u,  n_pairs);
  oecp2_put_u16_le(buf + 4u,  c->rope_pairing);
  oecp2_put_u16_le(buf + 6u,  c->active_pair_start);
  oecp2_put_u16_le(buf + 8u,  c->active_pair_end);
  oecp2_put_u16_le(buf + 10u, c->rope_dim ? c->rope_dim : c->head_dim);
  oecp2_put_f32_le(buf + 12u, c->rope_theta);
  size_t off = 16u;
  for (uint16_t r = 0u; r < n_pairs; r++) {
    uint8_t active = (r >= c->active_pair_start && r < c->active_pair_end &&
                      c->rope_freq_weights[r] > 0.0f && c->rope_freq_weights[r] < 1.0e20f)
                         ? 1u : 0u;
    float omega_r = llb_kv_contract_effective_omega(c, r);
    buf[off] = active;
    oecp2_put_f32_le(buf + off + 1u, c->rope_freq_weights[r]);
    oecp2_put_f32_le(buf + off + 5u, omega_r);
    off += 9u;
  }
  llb_cid_from_domain("oecp2.rope_freq_vec.v2", buf, off, out_cid);
}

// Manifest flag indicating `controller_root` cryptographically binds `(program, policy, premise_mask)`
#define LLB_MANIFEST_FLAG_PREMISE_BOUND (1u << 8)

static inline void llb_compute_bound_controller_cid(const LlbCid* program_cid,
                                                    const LlbCid* policy_cid,
                                                    uint64_t premise_mask,
                                                    LlbCid* out_cid) {
  uint8_t raw[72];
  if (program_cid) memcpy(raw + 0u,  program_cid->bytes, 32u);
  else memset(raw + 0u, 0, 32u);
  if (policy_cid)  memcpy(raw + 32u, policy_cid->bytes,  32u);
  else memset(raw + 32u, 0, 32u);
  oecp2_put_u64_le(raw + 64u, premise_mask);
  llb_cid_from_domain("oecp2.premise_bind.v1", raw, sizeof(raw), out_cid);
}

// Cryptographically bind an explicit `premise_mask` into `m->controller_root` + `m->flags` before sealing
static inline void llb_bind_manifest_premises(LlbContinuationManifest* m, uint64_t premise_mask) {
  if (!m) return;
  llb_compute_bound_controller_cid(&m->program, &m->policy, premise_mask, &m->controller_root);
  m->flags |= LLB_MANIFEST_FLAG_PREMISE_BOUND;
}

// Compute canonical CID of a normal-form LlbEvidenceStore (zero-malloc streaming FIPS SHA-256 + checked status!)
static inline int llb_compute_evidence_store_cid(const LlbEvidenceStore* st, LlbCid* out_cid) {
  if (!out_cid) return OECP2_ERR_ARG;
  if (!st || st->n_nogoods > LLB_EV_MAX_NOGOODS || st->n_atoms > LLB_EV_MAX_ATOMS) {
    *out_cid = llb_cid_zero();
    return OECP2_ERR_ARG;
  }
  static const uint8_t PREFIX[16] = {
    'L','L','B','-','O','E','C','P','2','-','C','I','D','-','v','1'
  };
  static const char DOM[] = "oecp2.evidence_store.v1";
  const size_t dom_len = sizeof(DOM) - 1u;
  uint64_t payload_len = 8ULL + (uint64_t)st->n_nogoods * 8ULL + (uint64_t)st->n_atoms * 48ULL;

  uint8_t hdr[20];
  oecp2_put_u32_le(hdr + 0u,  (uint32_t)dom_len);
  oecp2_put_u64_le(hdr + 4u,  payload_len);
  oecp2_put_u32_le(hdr + 12u, st->n_nogoods);
  oecp2_put_u32_le(hdr + 16u, st->n_atoms);

  LlbSha256Ctx ctx;
  llb_sha256_init(&ctx);
  llb_sha256_update(&ctx, PREFIX, sizeof(PREFIX));
  llb_sha256_update(&ctx, hdr, 4u);
  llb_sha256_update(&ctx, DOM, dom_len);
  llb_sha256_update(&ctx, hdr + 4u, 16u);

  for (uint32_t i = 0u; i < st->n_nogoods; i++) {
    uint8_t ng_b[8];
    oecp2_put_u64_le(ng_b, st->nogoods[i]);
    llb_sha256_update(&ctx, ng_b, 8u);
  }
  for (uint32_t i = 0u; i < st->n_atoms; i++) {
    const LlbEvidenceEvent* a = &st->atoms[i];
    uint8_t ab[48];
    oecp2_put_u64_le(ab + 0u,  a->claim_id);
    oecp2_put_u64_le(ab + 8u,  a->witness_id);
    oecp2_put_u64_le(ab + 16u, a->premise_mask);
    oecp2_put_u64_le(ab + 24u, a->world_id);
    oecp2_put_u32_le(ab + 32u, a->produced_at.slot);
    oecp2_put_u32_le(ab + 36u, a->produced_at.generation);
    oecp2_put_u32_le(ab + 40u, a->kind);
    oecp2_put_u32_le(ab + 44u, a->weight_q16);
    llb_sha256_update(&ctx, ab, 48u);
  }
  llb_sha256_final(&ctx, out_cid->bytes);
  return OECP2_OK;
}

// Compute canonical numeric_contract CID binding model + global/SWA KV contracts + RoPE frequency vectors
static inline void llb_compute_numeric_contract_cid(const LlbKvSemanticContract* glob_contract,
                                                    const LlbKvSemanticContract* swa_contract,
                                                    LlbCid* out_cid) {
  LlbCid g_rope, s_rope;
  llb_compute_rope_freq_cid(glob_contract, &g_rope);
  llb_compute_rope_freq_cid(swa_contract,  &s_rope);

  uint8_t wire[2u * LLB_KV_CONTRACT_WIRE_BYTES + 64u];
  llb_kv_contract_encode(glob_contract, wire);
  llb_kv_contract_encode(swa_contract,  wire + LLB_KV_CONTRACT_WIRE_BYTES);
  memcpy(wire + 2u * LLB_KV_CONTRACT_WIRE_BYTES,       g_rope.bytes, 32u);
  memcpy(wire + 2u * LLB_KV_CONTRACT_WIRE_BYTES + 32u, s_rope.bytes, 32u);
  llb_cid_from_domain("oecp2.numeric_contract.v1", wire, sizeof(wire), out_cid);
}

// ============================================================================
// 3. Content-Addressed Merkle Object Store & POSIX /dev/shm Shared Pool
// ============================================================================

typedef enum {
  OECP2_OBJ_TOKEN_PREFIX = 1,
  OECP2_OBJ_PAGE_PAYLOAD = 2
} Oecp2ObjKind;

typedef enum {
  OECP2_XFER_INLINE = 0, // Payload bytes streamed inline inside OECP2_OP_OBJECT socket frame
  OECP2_XFER_SHM    = 1  // Zero-copy slice (offset, len) inside /dev/shm POSIX shared pool
} Oecp2TransferMode;

typedef struct Oecp2ObjectEntry {
  LlbCid                   cid;
  uint16_t                 kind;
  uint32_t                 ref_count;
  size_t                   len;
  uint8_t*                 data;
  struct Oecp2ObjectEntry* next;
} Oecp2ObjectEntry;

typedef struct Oecp2SealedManifest {
  LlbCid                      manifest_cid;
  LlbContinuationManifest     manifest;
  LlbKvSemanticContract       glob_contract;
  LlbKvSemanticContract       swa_contract;
  uint64_t                    swa_window_start;
  uint32_t                    n_glob_pages;
  uint32_t                    n_swa_pages;
  LlbPageDescriptor*          glob_pages;
  LlbPageDescriptor*          swa_pages;
  int                         sealed;
  uint32_t                    client_ref_count;    // Client SEAL/RELEASE handle ownership
  uint32_t                    world_committed_pin; // Independent pin while published as committed world!
  LlbRef                      committed_cont_ref;  // Continuation inside node->cont_pool (committed authority)
  LlbRef                      session_cont_ref;    // Continuation inside node->session_pool (private RESUME)
  struct Oecp2SealedManifest* next;
} Oecp2SealedManifest;

#define OECP2_STORE_BUCKETS 1024u
#define OECP2_WORLD_MAX_KEYS 64u

typedef struct {
  uint64_t key_id;
  LlbCid   val_cid;
} Oecp2WorldKV;

typedef struct {
  char     shm_name[128];
  int      fd;
  uint8_t* base;
  size_t   capacity;
  size_t   used;
  int      is_owner;
} Oecp2ShmPool;

typedef struct {
  Oecp2ObjectEntry*    buckets[OECP2_STORE_BUCKETS];
  size_t               object_count;
  size_t               resident_bytes;
  Oecp2SealedManifest* manifests;

  // Worker's pinned model identity + committed authority pool vs private exploratory session pool
  LlbCid               expected_model_cid;
  LlbContinuationPool  cont_pool;      // Strictly committed world authority (mutated ONLY by PUBLISH_IF_CURRENT)
  LlbContinuationPool  session_pool;   // Standalone session RESUME pool (cannot hijack committed authority)
  LlbEvidenceStore     evidence_store;

  // Coupled Optimistic CoW Workspace STM state (Herlihy-Moss + DDB)
  LlbCid               current_world_cid;
  LlbCid               active_manifest_cid;
  LlbCid               current_evidence_cid;
  uint64_t             world_epoch;
  Oecp2WorldKV         world_entries[OECP2_WORLD_MAX_KEYS];
  uint32_t             n_world_entries;
  uint64_t             publish_commits;
  uint64_t             publish_conflicts;

  // Optional POSIX /dev/shm pool attached to this node
  Oecp2ShmPool         shm;
  pthread_mutex_t      mu;
} Oecp2NodeState;

static inline const char* oecp2_obj_domain(uint16_t kind) {
  switch ((Oecp2ObjKind)kind) {
    case OECP2_OBJ_TOKEN_PREFIX: return "oecp2.token_prefix.v1";
    case OECP2_OBJ_PAGE_PAYLOAD: return "oecp2.page_payload.v1";
    default:                     return NULL;
  }
}

static inline uint32_t oecp2_cid_bucket(const LlbCid* cid) {
  return oecp2_get_u32_le(cid->bytes) & (OECP2_STORE_BUCKETS - 1u);
}

static inline void oecp2_shm_init_empty(Oecp2ShmPool* shm) {
  if (!shm) return;
  memset(shm, 0, sizeof(*shm));
  shm->fd = -1;
}

static inline void oecp2_shm_close(Oecp2ShmPool* shm) {
  if (!shm) return;
  if (shm->base && shm->base != MAP_FAILED && shm->capacity > 0u) {
    (void)munmap(shm->base, shm->capacity);
  }
  if (shm->fd >= 0) {
    (void)close(shm->fd);
  }
  if (shm->is_owner && shm->shm_name[0] != '\0') {
    (void)shm_unlink(shm->shm_name);
  }
  oecp2_shm_init_empty(shm);
}

static inline int oecp2_shm_create(Oecp2ShmPool* shm, const char* name, size_t capacity) {
  if (!shm || !name || name[0] != '/' || capacity == 0u) return OECP2_ERR_ARG;
  oecp2_shm_close(shm);

  (void)shm_unlink(name);
  int fd = shm_open(name, O_CREAT | O_EXCL | O_RDWR, 0600);
  if (fd < 0) return OECP2_ERR_SHM;
  if (ftruncate(fd, (off_t)capacity) != 0) {
    (void)close(fd);
    (void)shm_unlink(name);
    return OECP2_ERR_SHM;
  }
  void* p = mmap(NULL, capacity, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  if (p == MAP_FAILED) {
    (void)close(fd);
    (void)shm_unlink(name);
    return OECP2_ERR_SHM;
  }

  size_t nlen = strlen(name);
  if (nlen >= sizeof(shm->shm_name)) nlen = sizeof(shm->shm_name) - 1u;
  memcpy(shm->shm_name, name, nlen);
  shm->shm_name[nlen] = '\0';
  shm->fd             = fd;
  shm->base           = (uint8_t*)p;
  shm->capacity       = capacity;
  shm->used           = 0u;
  shm->is_owner       = 1;
  return OECP2_OK;
}

static inline int oecp2_shm_attach_ro(Oecp2ShmPool* shm, const char* name, size_t expected_min_cap) {
  if (!shm || !name || name[0] != '/') return OECP2_ERR_ARG;
  oecp2_shm_close(shm);

  int fd = shm_open(name, O_RDONLY, 0);
  if (fd < 0) return OECP2_ERR_SHM;
  struct stat st;
  if (fstat(fd, &st) != 0 || st.st_size <= 0 || (size_t)st.st_size < expected_min_cap) {
    (void)close(fd);
    return OECP2_ERR_SHM;
  }
  size_t cap = (size_t)st.st_size;
  void* p = mmap(NULL, cap, PROT_READ, MAP_SHARED, fd, 0);
  if (p == MAP_FAILED) {
    (void)close(fd);
    return OECP2_ERR_SHM;
  }

  size_t nlen = strlen(name);
  if (nlen >= sizeof(shm->shm_name)) nlen = sizeof(shm->shm_name) - 1u;
  memcpy(shm->shm_name, name, nlen);
  shm->shm_name[nlen] = '\0';
  shm->fd             = fd;
  shm->base           = (uint8_t*)p;
  shm->capacity       = cap;
  shm->used           = 0u;
  shm->is_owner       = 0;
  return OECP2_OK;
}

static inline int oecp2_shm_alloc_copy(Oecp2ShmPool* shm, const uint8_t* src, size_t len,
                                       uint64_t* out_offset) {
  if (!shm || !shm->base || !out_offset) return OECP2_ERR_ARG;
  size_t aligned = (shm->used + 63u) & ~(size_t)63u;
  if (aligned > shm->capacity || len > shm->capacity - aligned) return OECP2_ERR_SHM;
  if (len > 0u && src) memcpy(shm->base + aligned, src, len);
  shm->used   = aligned + len;
  *out_offset = (uint64_t)aligned;
  return OECP2_OK;
}

static inline int oecp2_node_init(Oecp2NodeState* node, const LlbCid* expected_model_cid,
                                  const LlbCid* initial_world_cid, uint32_t cont_capacity) {
  if (!node || !expected_model_cid) return OECP2_ERR_ARG;
  memset(node, 0, sizeof(*node));
  oecp2_shm_init_empty(&node->shm);
  node->expected_model_cid = *expected_model_cid;
  if (initial_world_cid) node->current_world_cid = *initial_world_cid;
  if (pthread_mutex_init(&node->mu, NULL) != 0) return OECP2_ERR_OOM;

  uint32_t cap = cont_capacity ? cont_capacity : 256u;
  int rc = llb_cont_pool_init(&node->cont_pool, cap);
  if (rc != LLB_CONT_OK) {
    (void)pthread_mutex_destroy(&node->mu);
    return OECP2_ERR_OOM;
  }
  rc = llb_cont_pool_init(&node->session_pool, cap);
  if (rc != LLB_CONT_OK) {
    llb_cont_pool_free(&node->cont_pool);
    (void)pthread_mutex_destroy(&node->mu);
    return OECP2_ERR_OOM;
  }
  llb_ev_store_init(&node->evidence_store);
  if (llb_compute_evidence_store_cid(&node->evidence_store, &node->current_evidence_cid) != OECP2_OK) {
    llb_cont_pool_free(&node->session_pool);
    llb_cont_pool_free(&node->cont_pool);
    (void)pthread_mutex_destroy(&node->mu);
    return OECP2_ERR_ARG;
  }
  return OECP2_OK;
}

static inline void oecp2_node_free(Oecp2NodeState* node) {
  if (!node) return;
  for (uint32_t b = 0u; b < OECP2_STORE_BUCKETS; b++) {
    Oecp2ObjectEntry* e = node->buckets[b];
    while (e) {
      Oecp2ObjectEntry* nxt = e->next;
      free(e->data);
      free(e);
      e = nxt;
    }
    node->buckets[b] = NULL;
  }
  Oecp2SealedManifest* m = node->manifests;
  while (m) {
    Oecp2SealedManifest* nxt = m->next;
    free(m->glob_pages);
    free(m->swa_pages);
    free(m);
    m = nxt;
  }
  node->manifests = NULL;
  oecp2_shm_close(&node->shm);
  llb_cont_pool_free(&node->session_pool);
  llb_cont_pool_free(&node->cont_pool);
  (void)pthread_mutex_destroy(&node->mu);
  memset(node, 0, sizeof(*node));
}

static inline Oecp2ObjectEntry* oecp2_store_find(const Oecp2NodeState* node, const LlbCid* cid) {
  if (!node || !cid) return NULL;
  uint32_t b = oecp2_cid_bucket(cid);
  for (Oecp2ObjectEntry* e = node->buckets[b]; e != NULL; e = e->next) {
    if (llb_cid_eq(&e->cid, cid)) return e;
  }
  return NULL;
}

// Verifies SHA-256 against `expected_cid` on a private heap copy BEFORE inserting (TOCTOU-proof!).
static inline int oecp2_store_put_verified(Oecp2NodeState* node, uint16_t kind,
                                           const LlbCid* expected_cid,
                                           const uint8_t* data, size_t len) {
  if (!node || !expected_cid) return OECP2_ERR_ARG;
  if (len > 0u && !data) return OECP2_ERR_ARG;
  const char* dom = oecp2_obj_domain(kind);
  if (!dom) return OECP2_ERR_ARG;

  Oecp2ObjectEntry* existing = oecp2_store_find(node, expected_cid);
  if (existing) {
    if (existing->kind != kind || existing->len != len) return OECP2_ERR_CID_MISMATCH;
    return OECP2_OK;
  }

  uint8_t* priv = NULL;
  if (len > 0u) {
    priv = (uint8_t*)malloc(len);
    if (!priv) return OECP2_ERR_OOM;
    memcpy(priv, data, len);
  }

  LlbCid actual;
  llb_cid_from_domain(dom, priv, len, &actual);
  if (!llb_cid_eq(&actual, expected_cid)) {
    free(priv);
    return OECP2_ERR_CID_MISMATCH;
  }

  Oecp2ObjectEntry* e = (Oecp2ObjectEntry*)calloc(1u, sizeof(Oecp2ObjectEntry));
  if (!e) {
    free(priv);
    return OECP2_ERR_OOM;
  }
  e->cid       = *expected_cid;
  e->kind      = kind;
  e->ref_count = 0u;
  e->len       = len;
  e->data      = priv;

  uint32_t b       = oecp2_cid_bucket(expected_cid);
  e->next          = node->buckets[b];
  node->buckets[b] = e;
  node->object_count++;
  node->resident_bytes += len;
  return OECP2_OK;
}

static inline void oecp2_store_decref_and_sweep(Oecp2NodeState* node, const LlbCid* cid,
                                                uint64_t* io_freed_objs,
                                                uint64_t* io_freed_bytes) {
  if (!node || !cid) return;
  uint32_t b = oecp2_cid_bucket(cid);
  Oecp2ObjectEntry** pp = &node->buckets[b];
  while (*pp) {
    Oecp2ObjectEntry* e = *pp;
    if (llb_cid_eq(&e->cid, cid)) {
      if (e->ref_count > 0u) e->ref_count--;
      if (e->ref_count == 0u) {
        *pp = e->next;
        if (node->object_count > 0u) node->object_count--;
        if (node->resident_bytes >= e->len) node->resident_bytes -= e->len;
        if (io_freed_objs)  (*io_freed_objs)++;
        if (io_freed_bytes) (*io_freed_bytes) += (uint64_t)e->len;
        free(e->data);
        free(e);
      }
      return;
    }
    pp = &e->next;
  }
}

static inline Oecp2SealedManifest* oecp2_find_manifest(const Oecp2NodeState* node,
                                                       const LlbCid* mcid) {
  if (!node || !mcid) return NULL;
  for (Oecp2SealedManifest* m = node->manifests; m != NULL; m = m->next) {
    if (llb_cid_eq(&m->manifest_cid, mcid)) return m;
  }
  return NULL;
}

// Reclaim an Oecp2SealedManifest ONLY when BOTH client_ref_count == 0 AND world_committed_pin == 0!
static inline void oecp2_reclaim_manifest_locked(Oecp2NodeState* node,
                                                 Oecp2SealedManifest* target,
                                                 uint64_t* io_freed_objs,
                                                 uint64_t* io_freed_bytes) {
  if (!node || !target) return;
  if (target->client_ref_count != 0u || target->world_committed_pin != 0u) return;

  Oecp2SealedManifest** pp = &node->manifests;
  while (*pp) {
    if (*pp == target) {
      *pp = target->next;
      break;
    }
    pp = &(*pp)->next;
  }

  if (target->sealed) {
    oecp2_store_decref_and_sweep(node, &target->manifest.token_prefix,
                                 io_freed_objs, io_freed_bytes);
    for (uint32_t i = 0u; i < target->n_glob_pages; i++) {
      oecp2_store_decref_and_sweep(node, &target->glob_pages[i].payload,
                                   io_freed_objs, io_freed_bytes);
    }
    for (uint32_t i = 0u; i < target->n_swa_pages; i++) {
      oecp2_store_decref_and_sweep(node, &target->swa_pages[i].payload,
                                   io_freed_objs, io_freed_bytes);
    }
  }

  if (!llb_ref_is_nil(target->session_cont_ref)) {
    if (llb_ref_eq(node->session_pool.active, target->session_cont_ref)) {
      node->session_pool.active = llb_ref_nil();
      if (target->session_cont_ref.slot < node->session_pool.capacity) {
        node->session_pool.slots[target->session_cont_ref.slot].active_pin = 0u;
        node->session_pool.slots[target->session_cont_ref.slot].cont.flags &=
            ~LLB_CONT_FLAG_ACTIVE;
      }
    }
    (void)llb_cont_drop(&node->session_pool, target->session_cont_ref);
    target->session_cont_ref = llb_ref_nil();
  }

  if (!llb_ref_is_nil(target->committed_cont_ref)) {
    /* Safe: world_committed_pin == 0 guarantees cont_pool.active has already moved off target */
    (void)llb_cont_drop(&node->cont_pool, target->committed_cont_ref);
    target->committed_cont_ref = llb_ref_nil();
  }

  free(target->glob_pages);
  free(target->swa_pages);
  free(target);
}

static inline int oecp2_world_set_kv_arr(Oecp2WorldKV* entries, uint32_t* io_n,
                                         uint64_t key_id, const LlbCid* val_cid) {
  if (!entries || !io_n || !val_cid) return OECP2_ERR_ARG;
  for (uint32_t i = 0u; i < *io_n; i++) {
    if (entries[i].key_id == key_id) {
      entries[i].val_cid = *val_cid;
      return OECP2_OK;
    }
  }
  if (*io_n >= OECP2_WORLD_MAX_KEYS) return OECP2_ERR_FRAME_TOO_LARGE;
  entries[*io_n].key_id  = key_id;
  entries[*io_n].val_cid = *val_cid;
  (*io_n)++;
  return OECP2_OK;
}

static inline int oecp2_world_set_kv(Oecp2NodeState* node, uint64_t key_id, const LlbCid* val_cid) {
  if (!node) return OECP2_ERR_ARG;
  return oecp2_world_set_kv_arr(node->world_entries, &node->n_world_entries, key_id, val_cid);
}

static inline int oecp2_world_get_kv(const Oecp2NodeState* node, uint64_t key_id,
                                     LlbCid* out_val_cid) {
  for (uint32_t i = 0u; i < node->n_world_entries; i++) {
    if (node->world_entries[i].key_id == key_id) {
      *out_val_cid = node->world_entries[i].val_cid;
      return 1;
    }
  }
  *out_val_cid = llb_cid_zero();
  return 0;
}

// ============================================================================
// 4. AF_UNIX SOCK_STREAM Wire Transport & Exact Byte Accounting
// ============================================================================

typedef struct {
  int      fd;
  uint64_t tx_wire_bytes;
  uint64_t rx_wire_bytes;
  uint64_t next_req_id;
  uint64_t epoch;
} Oecp2Channel;

static inline void oecp2_channel_init(Oecp2Channel* ch, int fd) {
  if (!ch) return;
  memset(ch, 0, sizeof(*ch));
  ch->fd          = fd;
  ch->next_req_id = 1ULL;
}

static inline void oecp2_channel_close(Oecp2Channel* ch) {
  if (!ch) return;
  if (ch->fd >= 0) {
    (void)close(ch->fd);
    ch->fd = -1;
  }
}

static inline int oecp2_send_all(Oecp2Channel* ch, const void* buf, size_t len) {
  const uint8_t* p = (const uint8_t*)buf;
  size_t rem = len;
  while (rem > 0u) {
#ifdef MSG_NOSIGNAL
    ssize_t w = send(ch->fd, p, rem, MSG_NOSIGNAL);
#else
    ssize_t w = write(ch->fd, p, rem);
#endif
    if (w < 0) {
      if (errno == EINTR) continue;
      return OECP2_ERR_IO;
    }
    if (w == 0) return OECP2_ERR_IO;
    p   += (size_t)w;
    rem -= (size_t)w;
    ch->tx_wire_bytes += (uint64_t)w;
  }
  return OECP2_OK;
}

static inline int oecp2_recv_all(Oecp2Channel* ch, void* buf, size_t len) {
  uint8_t* p = (uint8_t*)buf;
  size_t rem = len;
  while (rem > 0u) {
    ssize_t r = read(ch->fd, p, rem);
    if (r < 0) {
      if (errno == EINTR) continue;
      return OECP2_ERR_IO;
    }
    if (r == 0) return OECP2_ERR_TRUNCATED;
    p   += (size_t)r;
    rem -= (size_t)r;
    ch->rx_wire_bytes += (uint64_t)r;
  }
  return OECP2_OK;
}

static inline int oecp2_send_frame(Oecp2Channel* ch, uint16_t opcode, uint64_t req_id,
                                   const void* payload, size_t payload_len) {
  if (!ch || ch->fd < 0) return OECP2_ERR_ARG;
  if (payload_len > 0u && !payload) return OECP2_ERR_ARG;
  if ((uint64_t)payload_len > OECP2_MAX_FRAME_BYTES) return OECP2_ERR_FRAME_TOO_LARGE;

  Oecp2Header hdr;
  hdr.magic         = OECP2_MAGIC;
  hdr.version       = OECP2_VERSION;
  hdr.opcode        = opcode;
  hdr.request_id    = req_id ? req_id : ch->next_req_id++;
  hdr.payload_bytes = (uint64_t)payload_len;
  hdr.epoch         = ch->epoch;

  uint8_t wire_hdr[OECP2_HEADER_WIRE_BYTES];
  oecp2_hdr_encode(&hdr, wire_hdr);

  int rc = oecp2_send_all(ch, wire_hdr, sizeof(wire_hdr));
  if (rc != OECP2_OK) return rc;
  if (payload_len > 0u) {
    rc = oecp2_send_all(ch, payload, payload_len);
  }
  return rc;
}

static inline int oecp2_recv_frame(Oecp2Channel* ch, Oecp2Header* out_hdr, uint8_t** out_payload) {
  if (!ch || ch->fd < 0 || !out_hdr || !out_payload) return OECP2_ERR_ARG;
  *out_payload = NULL;

  uint8_t wire_hdr[OECP2_HEADER_WIRE_BYTES];
  int rc = oecp2_recv_all(ch, wire_hdr, sizeof(wire_hdr));
  if (rc != OECP2_OK) return rc;

  rc = oecp2_hdr_decode(wire_hdr, out_hdr);
  if (rc != OECP2_OK) return rc;

  if (out_hdr->payload_bytes > 0ULL) {
    size_t n = (size_t)out_hdr->payload_bytes;
    uint8_t* buf = (uint8_t*)malloc(n);
    if (!buf) return OECP2_ERR_OOM;
    rc = oecp2_recv_all(ch, buf, n);
    if (rc != OECP2_OK) {
      free(buf);
      return rc;
    }
    *out_payload = buf;
  }
  return OECP2_OK;
}

static inline void oecp2_tune_socket_buffers(int fd) {
  int sz = 4 * 1024 * 1024;
  (void)setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &sz, (socklen_t)sizeof(sz));
  (void)setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &sz, (socklen_t)sizeof(sz));
}

static inline int oecp2_unix_listen(const char* sock_path, int backlog) {
  if (!sock_path) return -1;
  (void)signal(SIGPIPE, SIG_IGN);
  struct sockaddr_un addr;
  memset(&addr, 0, sizeof(addr));
  if (strlen(sock_path) >= sizeof(addr.sun_path)) return -1;

  (void)unlink(sock_path);
  int fd = socket(AF_UNIX, SOCK_STREAM, 0);
  if (fd < 0) return -1;
  oecp2_tune_socket_buffers(fd);

  addr.sun_family = AF_UNIX;
  memcpy(addr.sun_path, sock_path, strlen(sock_path) + 1u);
  if (bind(fd, (const struct sockaddr*)&addr, (socklen_t)sizeof(addr)) != 0) {
    (void)close(fd);
    return -1;
  }
  if (listen(fd, backlog > 0 ? backlog : 32) != 0) {
    (void)close(fd);
    (void)unlink(sock_path);
    return -1;
  }
  return fd;
}

static inline int oecp2_unix_connect(const char* sock_path) {
  if (!sock_path) return -1;
  (void)signal(SIGPIPE, SIG_IGN);
  struct sockaddr_un addr;
  memset(&addr, 0, sizeof(addr));
  if (strlen(sock_path) >= sizeof(addr.sun_path)) return -1;

  int fd = socket(AF_UNIX, SOCK_STREAM, 0);
  if (fd < 0) return -1;
  oecp2_tune_socket_buffers(fd);

  addr.sun_family = AF_UNIX;
  memcpy(addr.sun_path, sock_path, strlen(sock_path) + 1u);

  // Bounded retry up to ~2 seconds while freshly exec'd worker daemon binds its socket
  for (int attempt = 0; attempt < 200; attempt++) {
    if (connect(fd, (const struct sockaddr*)&addr, (socklen_t)sizeof(addr)) == 0) {
      return fd;
    }
    if (errno != ENOENT && errno != ECONNREFUSED) break;
    struct timespec ts;
    ts.tv_sec  = 0;
    ts.tv_nsec = 10000000L; // 10 ms
    (void)nanosleep(&ts, NULL);
  }
  (void)close(fd);
  return -1;
}

// ============================================================================
// 5. OECP-2 Server Request Handlers & Client Protocol Operations
// ============================================================================

typedef struct {
  uint64_t key_id;
  LlbCid   cid;
} Oecp2KeyCid;

typedef struct {
  LlbCid               base_world_cid;
  LlbCid               new_world_cid;
  LlbCid               child_manifest_cid;
  uint64_t             branch_premise_mask;
  const Oecp2KeyCid*   read_set;
  uint32_t             n_reads;
  const Oecp2KeyCid*   write_set;
  uint32_t             n_writes;
  const LlbEvidenceEvent* evidence;
  uint32_t             n_evidence;
} Oecp2PublishTx;

typedef struct {
  int      status;
  uint64_t world_epoch;
  LlbCid   current_world_cid;
  uint32_t n_nogoods;
} Oecp2PublishReply;

// Reconstructs and hashes the full logical continuation state (token_prefix + global pages + SWA pages)
// in canonical logical order so sender & receiver can prove 100% bit-exact state equivalence!
static inline int oecp2_compute_logical_state_sha256(const Oecp2NodeState* node,
                                                     const Oecp2SealedManifest* sm,
                                                     uint8_t out_sha256[32]) {
  if (!node || !sm || !out_sha256) return OECP2_ERR_ARG;
  LlbSha256Ctx ctx;
  llb_sha256_init(&ctx);

  uint8_t mwire[LLB_MANIFEST_WIRE_BYTES];
  llb_manifest_encode(&sm->manifest, mwire);
  llb_sha256_update(&ctx, mwire, sizeof(mwire));

  Oecp2ObjectEntry* tok_obj = oecp2_store_find(node, &sm->manifest.token_prefix);
  if (!tok_obj) return OECP2_ERR_MISSING_OBJECT;
  if (tok_obj->len > 0u) llb_sha256_update(&ctx, tok_obj->data, tok_obj->len);

  for (uint32_t i = 0u; i < sm->n_glob_pages; i++) {
    Oecp2ObjectEntry* po = oecp2_store_find(node, &sm->glob_pages[i].payload);
    if (!po) return OECP2_ERR_MISSING_OBJECT;
    if (po->len > 0u) llb_sha256_update(&ctx, po->data, po->len);
  }
  for (uint32_t i = 0u; i < sm->n_swa_pages; i++) {
    Oecp2ObjectEntry* po = oecp2_store_find(node, &sm->swa_pages[i].payload);
    if (!po) return OECP2_ERR_MISSING_OBJECT;
    if (po->len > 0u) llb_sha256_update(&ctx, po->data, po->len);
  }

  llb_sha256_final(&ctx, out_sha256);
  return OECP2_OK;
}

// Server-side dispatch of a single OECP-2 session loop on `ch`.
// Sets `*out_shutdown_requested = 1` when OECP2_OP_SHUTDOWN is received.
static inline int oecp2_server_serve_session(Oecp2NodeState* node, Oecp2Channel* ch,
                                             int* out_shutdown_requested) {
  if (!node || !ch) return OECP2_ERR_ARG;
  uint32_t negotiated_caps = 0u;
  Oecp2ShmPool session_shm;
  oecp2_shm_init_empty(&session_shm);

  for (;;) {
    Oecp2Header hdr;
    uint8_t* payload = NULL;
    int rc = oecp2_recv_frame(ch, &hdr, &payload);
    if (rc == OECP2_ERR_TRUNCATED) {
      // Clean EOF from client
      oecp2_shm_close(&session_shm);
      return OECP2_OK;
    }
    if (rc != OECP2_OK) {
      free(payload);
      oecp2_shm_close(&session_shm);
      return rc;
    }

    switch ((Oecp2Opcode)hdr.opcode) {
      case OECP2_OP_HELLO: {
        // Wire: u32 client_caps || LlbCid model_cid || u64 shm_size || u16 shm_name_len || shm_name
        if (hdr.payload_bytes < 46ULL) {
          free(payload);
          oecp2_shm_close(&session_shm);
          return OECP2_ERR_TRUNCATED;
        }
        uint32_t client_caps = oecp2_get_u32_le(payload + 0u);
        LlbCid client_model;
        memcpy(client_model.bytes, payload + 4u, 32u);
        uint64_t shm_cap  = oecp2_get_u64_le(payload + 36u);
        uint16_t name_len = oecp2_get_u16_le(payload + 44u);
        if (hdr.payload_bytes < 46ULL + (uint64_t)name_len) {
          free(payload);
          oecp2_shm_close(&session_shm);
          return OECP2_ERR_TRUNCATED;
        }

        int status = OECP2_OK;
        uint32_t srv_caps = OECP2_CAP_FOLDED_KV | OECP2_CAP_SEPARATE_KV |
                            OECP2_CAP_MERKLE_DEDUP | OECP2_CAP_OPTIMISTIC_PUBLISH;

        pthread_mutex_lock(&node->mu);
        if (!llb_cid_eq(&client_model, &node->expected_model_cid)) {
          status = OECP2_ERR_MODEL_MISMATCH;
        }
        LlbCid cur_world = node->current_world_cid;
        uint64_t w_epoch = node->world_epoch;
        pthread_mutex_unlock(&node->mu);

        if (status == OECP2_OK && (client_caps & OECP2_CAP_SHM_ZEROCOPY) != 0u &&
            name_len > 0u && name_len < 120u && shm_cap > 0ULL) {
          char sname[128];
          memcpy(sname, payload + 46u, name_len);
          sname[name_len] = '\0';
          if (oecp2_shm_attach_ro(&session_shm, sname, (size_t)shm_cap) == OECP2_OK) {
            srv_caps |= OECP2_CAP_SHM_ZEROCOPY;
          }
        }
        negotiated_caps = client_caps & srv_caps;

        // Reply with CAPABILITIES: i32 status || u32 agreed_caps || u64 world_epoch || LlbCid world_cid
        uint8_t rep[48];
        oecp2_put_u32_le(rep + 0u,  (uint32_t)(int32_t)status);
        oecp2_put_u32_le(rep + 4u,  negotiated_caps);
        oecp2_put_u64_le(rep + 8u,  w_epoch);
        memcpy(rep + 16u, cur_world.bytes, 32u);
        free(payload);
        rc = oecp2_send_frame(ch, (uint16_t)OECP2_OP_CAPABILITIES, hdr.request_id, rep, sizeof(rep));
        if (rc != OECP2_OK) {
          oecp2_shm_close(&session_shm);
          return rc;
        }
        break;
      }

      case OECP2_OP_OFFER_MANIFEST: {
        // Wire:
        //   [0..32)    manifest_cid
        //   [32..440)  LlbContinuationManifest (408 B)
        //   [440..532) glob_contract (92 B)
        //   [532..624) swa_contract  (92 B)
        //   [624..632) swa_window_start (u64)
        //   [632..636) n_glob_pages (u32)
        //   [636..640) n_swa_pages  (u32)
        //   [640..)    (n_glob_pages + n_swa_pages) * LlbPageDescriptor (120 B each)
#define OECP2_OFFER_GLOB_OFF  (32u + LLB_MANIFEST_WIRE_BYTES)
#define OECP2_OFFER_SWA_OFF   (OECP2_OFFER_GLOB_OFF + LLB_KV_CONTRACT_WIRE_BYTES)
#define OECP2_OFFER_META_OFF  (OECP2_OFFER_SWA_OFF + LLB_KV_CONTRACT_WIRE_BYTES)
#define OECP2_OFFER_PAGES_OFF (OECP2_OFFER_META_OFF + 16u)

        int status = OECP2_OK;
        LlbCid* want_cids  = NULL;
        uint16_t* want_knd = NULL;
        uint32_t n_wants   = 0u;

        if (hdr.payload_bytes < (uint64_t)OECP2_OFFER_PAGES_OFF) {
          status = OECP2_ERR_TRUNCATED;
        } else {
          LlbCid offered_mcid;
          memcpy(offered_mcid.bytes, payload + 0u, 32u);
          LlbContinuationManifest m;
          llb_manifest_decode(payload + 32u, &m);

          LlbKvSemanticContract gc, sc;
          llb_kv_contract_decode(payload + OECP2_OFFER_GLOB_OFF, &gc);
          llb_kv_contract_decode(payload + OECP2_OFFER_SWA_OFF,  &sc);
          uint64_t swa_start = oecp2_get_u64_le(payload + OECP2_OFFER_META_OFF + 0u);
          uint32_t n_glob    = oecp2_get_u32_le(payload + OECP2_OFFER_META_OFF + 8u);
          uint32_t n_swa     = oecp2_get_u32_le(payload + OECP2_OFFER_META_OFF + 12u);

          uint64_t total_pages = (uint64_t)n_glob + (uint64_t)n_swa;
          if (total_pages > 65536ULL ||
              hdr.payload_bytes != (uint64_t)OECP2_OFFER_PAGES_OFF +
                                       total_pages * (uint64_t)LLB_PAGE_DESC_WIRE_BYTES) {
            status = OECP2_ERR_TRUNCATED;
          } else {
            // 1) Verify manifest CID
            LlbCid calc_mcid;
            llb_manifest_compute_cid(&m, &calc_mcid);
            if (!llb_cid_eq(&calc_mcid, &offered_mcid)) {
              status = OECP2_ERR_CID_MISMATCH;
            }

            // 2) Verify model & semantic/numeric contracts (fail-closed!)
            pthread_mutex_lock(&node->mu);
            LlbCid exp_model = node->expected_model_cid;
            pthread_mutex_unlock(&node->mu);

            if (status == OECP2_OK && !llb_cid_eq(&m.model, &exp_model)) {
              status = OECP2_ERR_MODEL_MISMATCH;
            }
            if (status == OECP2_OK) {
              status = llb_gemma4_validate_kv_contract(&exp_model, &gc);
            }
            if (status == OECP2_OK) {
              status = llb_gemma4_validate_kv_contract(&exp_model, &sc);
            }
            if (status == OECP2_OK) {
              LlbCid calc_num;
              llb_compute_numeric_contract_cid(&gc, &sc, &calc_num);
              if (!llb_cid_eq(&calc_num, &m.numeric_contract)) {
                status = OECP2_ERR_CONTRACT_MISMATCH;
              }
            }

            LlbPageDescriptor* gpages = NULL;
            LlbPageDescriptor* spages = NULL;
            if (status == OECP2_OK && n_glob > 0u) {
              gpages = (LlbPageDescriptor*)malloc((size_t)n_glob * sizeof(LlbPageDescriptor));
              if (!gpages) status = OECP2_ERR_OOM;
            }
            if (status == OECP2_OK && n_swa > 0u) {
              spages = (LlbPageDescriptor*)malloc((size_t)n_swa * sizeof(LlbPageDescriptor));
              if (!spages) status = OECP2_ERR_OOM;
            }

            if (status == OECP2_OK) {
              LlbCid gc_cid, sc_cid;
              llb_kv_contract_compute_cid(&gc, &gc_cid);
              llb_kv_contract_compute_cid(&sc, &sc_cid);

              size_t off = OECP2_OFFER_PAGES_OFF;
              for (uint32_t i = 0u; i < n_glob; i++) {
                llb_page_desc_decode(payload + off, &gpages[i]);
                off += LLB_PAGE_DESC_WIRE_BYTES;
                if (!llb_cid_eq(&gpages[i].semantic_contract, &gc_cid)) {
                  status = OECP2_ERR_CONTRACT_MISMATCH;
                }
              }
              for (uint32_t i = 0u; i < n_swa; i++) {
                llb_page_desc_decode(payload + off, &spages[i]);
                off += LLB_PAGE_DESC_WIRE_BYTES;
                if (!llb_cid_eq(&spages[i].semantic_contract, &sc_cid)) {
                  status = OECP2_ERR_CONTRACT_MISMATCH;
                }
              }
            }

            // 3) Recompute and verify Merkle kv_root BEFORE requesting payloads
            if (status == OECP2_OK) {
              LlbCid calc_kv_root;
              llb_compute_kv_merkle_root(&gc, &sc, swa_start, gpages, n_glob, spages, n_swa,
                                         &calc_kv_root);
              if (!llb_cid_eq(&calc_kv_root, &m.kv_root)) {
                status = OECP2_ERR_ROOT_MISMATCH;
              }
            }

            // 4) Compute deduplicated WANT_OBJECTS missing set & stage unsealed manifest
            if (status == OECP2_OK) {
              uint32_t max_wants = 1u + n_glob + n_swa;
              want_cids = (LlbCid*)malloc((size_t)max_wants * sizeof(LlbCid));
              want_knd  = (uint16_t*)malloc((size_t)max_wants * sizeof(uint16_t));
              if (!want_cids || !want_knd) {
                status = OECP2_ERR_OOM;
              } else {
                pthread_mutex_lock(&node->mu);
                if (!oecp2_store_find(node, &m.token_prefix)) {
                  want_cids[n_wants] = m.token_prefix;
                  want_knd[n_wants]  = (uint16_t)OECP2_OBJ_TOKEN_PREFIX;
                  n_wants++;
                }
                for (uint32_t i = 0u; i < n_glob + n_swa; i++) {
                  const LlbCid* pcid = (i < n_glob) ? &gpages[i].payload
                                                    : &spages[i - n_glob].payload;
                  if (oecp2_store_find(node, pcid)) continue;
                  int dup = 0;
                  for (uint32_t k = 0u; k < n_wants; k++) {
                    if (llb_cid_eq(&want_cids[k], pcid)) { dup = 1; break; }
                  }
                  if (!dup) {
                    want_cids[n_wants] = *pcid;
                    want_knd[n_wants]  = (uint16_t)OECP2_OBJ_PAGE_PAYLOAD;
                    n_wants++;
                  }
                }

                Oecp2SealedManifest* sm = oecp2_find_manifest(node, &offered_mcid);
                if (!sm) {
                  sm = (Oecp2SealedManifest*)calloc(1u, sizeof(Oecp2SealedManifest));
                  if (!sm) {
                    status = OECP2_ERR_OOM;
                  } else {
                    sm->manifest_cid     = offered_mcid;
                    sm->manifest         = m;
                    sm->glob_contract    = gc;
                    sm->swa_contract     = sc;
                    sm->swa_window_start = swa_start;
                    sm->n_glob_pages     = n_glob;
                    sm->n_swa_pages      = n_swa;
                    sm->glob_pages       = gpages;
                    sm->swa_pages        = spages;
                    sm->sealed              = 0;
                    sm->client_ref_count    = 0u;
                    sm->world_committed_pin = 0u;
                    sm->committed_cont_ref  = llb_ref_nil();
                    sm->session_cont_ref    = llb_ref_nil();
                    sm->next                = node->manifests;
                    node->manifests      = sm;
                    gpages = NULL;
                    spages = NULL;
                  }
                }
                pthread_mutex_unlock(&node->mu);
              }
            }
            free(gpages);
            free(spages);
          }
        }
        free(payload);

        // Reply WANT_OBJECTS: i32 status || u32 n_wants || n_wants * (u16 kind || u16 pad || LlbCid)
        size_t rep_len = 8u + (size_t)n_wants * 36u;
        uint8_t* rep = (uint8_t*)malloc(rep_len);
        if (!rep) {
          free(want_cids);
          free(want_knd);
          oecp2_shm_close(&session_shm);
          return OECP2_ERR_OOM;
        }
        oecp2_put_u32_le(rep + 0u, (uint32_t)(int32_t)status);
        oecp2_put_u32_le(rep + 4u, (status == OECP2_OK) ? n_wants : 0u);
        if (status == OECP2_OK) {
          for (uint32_t i = 0u; i < n_wants; i++) {
            size_t wo = 8u + (size_t)i * 36u;
            oecp2_put_u16_le(rep + wo + 0u, want_knd[i]);
            oecp2_put_u16_le(rep + wo + 2u, 0u);
            memcpy(rep + wo + 4u, want_cids[i].bytes, 32u);
          }
        }
        free(want_cids);
        free(want_knd);
        rc = oecp2_send_frame(ch, (uint16_t)OECP2_OP_WANT_OBJECTS, hdr.request_id, rep,
                              (status == OECP2_OK) ? rep_len : 8u);
        free(rep);
        if (rc != OECP2_OK) {
          oecp2_shm_close(&session_shm);
          return rc;
        }
        break;
      }

      case OECP2_OP_OBJECT: {
        // Wire:
        //   u16 obj_kind || u16 xfer_mode || LlbCid expected_cid (36 B)
        //   If xfer_mode == INLINE: raw bytes [36 .. hdr.payload_bytes)
        //   If xfer_mode == SHM:    u64 shm_offset || u64 shm_len (16 B, total 52 B)
        int status = OECP2_OK;
        if (hdr.payload_bytes < 36ULL) {
          status = OECP2_ERR_TRUNCATED;
        } else {
          uint16_t kind = oecp2_get_u16_le(payload + 0u);
          uint16_t mode = oecp2_get_u16_le(payload + 2u);
          LlbCid exp_cid;
          memcpy(exp_cid.bytes, payload + 4u, 32u);

          const uint8_t* obj_bytes = NULL;
          size_t obj_len = 0u;

          if (mode == (uint16_t)OECP2_XFER_INLINE) {
            obj_bytes = payload + 36u;
            obj_len   = (size_t)(hdr.payload_bytes - 36ULL);
          } else if (mode == (uint16_t)OECP2_XFER_SHM) {
            if ((negotiated_caps & OECP2_CAP_SHM_ZEROCOPY) == 0u || !session_shm.base) {
              status = OECP2_ERR_SHM;
            } else if (hdr.payload_bytes != 52ULL) {
              status = OECP2_ERR_TRUNCATED;
            } else {
              uint64_t off = oecp2_get_u64_le(payload + 36u);
              uint64_t len = oecp2_get_u64_le(payload + 44u);
              if (off > (uint64_t)session_shm.capacity ||
                  len > (uint64_t)session_shm.capacity - off) {
                status = OECP2_ERR_SHM;
              } else {
                obj_bytes = session_shm.base + (size_t)off;
                obj_len   = (size_t)len;
              }
            }
          } else {
            status = OECP2_ERR_ARG;
          }

          if (status == OECP2_OK) {
            pthread_mutex_lock(&node->mu);
            status = oecp2_store_put_verified(node, kind, &exp_cid, obj_bytes, obj_len);
            pthread_mutex_unlock(&node->mu);
          }
        }
        free(payload);

        // If verification failed (e.g., 1-bit payload tamper!), immediately report error status
        // Note: on clean streaming OBJECTs we only reply on SEAL unless client sets bit0 of epoch
        // requesting immediate per-OBJECT ack, OR we always send a tiny 4-byte status only when
        // hdr.epoch != 0; wait — even simpler and cleaner: let SEAL return the cumulative or missing
        // error, AND if hdr.epoch == 1 (ack-requested), reply 4-byte status immediately!
        if (hdr.epoch == 1ULL) {
          uint8_t rep[4];
          oecp2_put_u32_le(rep, (uint32_t)(int32_t)status);
          rc = oecp2_send_frame(ch, (uint16_t)OECP2_OP_OBJECT, hdr.request_id, rep, sizeof(rep));
          if (rc != OECP2_OK) {
            oecp2_shm_close(&session_shm);
            return rc;
          }
        }
        break;
      }

      case OECP2_OP_SEAL: {
        // Wire: LlbCid manifest_cid (32 B)
        int status = OECP2_OK;
        LlbCid mcid = llb_cid_zero();
        if (hdr.payload_bytes != 32ULL) {
          status = OECP2_ERR_TRUNCATED;
        } else {
          memcpy(mcid.bytes, payload, 32u);
          pthread_mutex_lock(&node->mu);
          Oecp2SealedManifest* sm = oecp2_find_manifest(node, &mcid);
          if (!sm) {
            status = OECP2_ERR_MISSING_OBJECT;
          } else if (!sm->sealed) {
            size_t exp_tok_bytes  = (size_t)sm->manifest.logical_pos * sizeof(int32_t);
            size_t exp_glob_bytes = llb_kv_contract_page_bytes(&sm->glob_contract);
            size_t exp_swa_bytes  = llb_kv_contract_page_bytes(&sm->swa_contract);

            Oecp2ObjectEntry* tok = oecp2_store_find(node, &sm->manifest.token_prefix);
            if (!tok || tok->kind != (uint16_t)OECP2_OBJ_TOKEN_PREFIX ||
                tok->len != exp_tok_bytes) {
              status = OECP2_ERR_MISSING_OBJECT;
            }
            for (uint32_t i = 0u; status == OECP2_OK && i < sm->n_glob_pages; i++) {
              Oecp2ObjectEntry* po = oecp2_store_find(node, &sm->glob_pages[i].payload);
              if (!po || po->kind != (uint16_t)OECP2_OBJ_PAGE_PAYLOAD ||
                  po->len != exp_glob_bytes) {
                status = OECP2_ERR_MISSING_OBJECT;
              }
            }
            for (uint32_t i = 0u; status == OECP2_OK && i < sm->n_swa_pages; i++) {
              Oecp2ObjectEntry* po = oecp2_store_find(node, &sm->swa_pages[i].payload);
              if (!po || po->kind != (uint16_t)OECP2_OBJ_PAGE_PAYLOAD ||
                  po->len != exp_swa_bytes) {
                status = OECP2_ERR_MISSING_OBJECT;
              }
            }

            if (status == OECP2_OK) {
              tok->ref_count++;
              for (uint32_t i = 0u; i < sm->n_glob_pages; i++) {
                oecp2_store_find(node, &sm->glob_pages[i].payload)->ref_count++;
              }
              for (uint32_t i = 0u; i < sm->n_swa_pages; i++) {
                oecp2_store_find(node, &sm->swa_pages[i].payload)->ref_count++;
              }
              sm->sealed           = 1;
              sm->client_ref_count = 1u;
            }
          } else if (sm->client_ref_count == 0u) {
            /* Re-SEAL after client RELEASE while pinned by committed world restores client ref */
            sm->client_ref_count = 1u;
          }
          pthread_mutex_unlock(&node->mu);
        }
        free(payload);

        uint8_t rep[36];
        oecp2_put_u32_le(rep + 0u, (uint32_t)(int32_t)status);
        memcpy(rep + 4u, mcid.bytes, 32u);
        rc = oecp2_send_frame(ch, (uint16_t)OECP2_OP_SEAL, hdr.request_id, rep, sizeof(rep));
        if (rc != OECP2_OK) {
          oecp2_shm_close(&session_shm);
          return rc;
        }
        break;
      }

      case OECP2_OP_VERIFY_PREFIX: {
        // Wire: LlbCid manifest_cid (32 B)
        // Reply: i32 status || u64 logical_pos || u8 full_logical_state_sha256[32] (44 B)
        int status = OECP2_OK;
        uint64_t lpos = 0ULL;
        uint8_t state_sha[32];
        memset(state_sha, 0, sizeof(state_sha));

        if (hdr.payload_bytes != 32ULL) {
          status = OECP2_ERR_TRUNCATED;
        } else {
          LlbCid mcid;
          memcpy(mcid.bytes, payload, 32u);
          pthread_mutex_lock(&node->mu);
          Oecp2SealedManifest* sm = oecp2_find_manifest(node, &mcid);
          if (!sm || !sm->sealed) {
            status = OECP2_ERR_NOT_SEALED;
          } else {
            lpos   = sm->manifest.logical_pos;
            status = oecp2_compute_logical_state_sha256(node, sm, state_sha);
          }
          pthread_mutex_unlock(&node->mu);
        }
        free(payload);

        uint8_t rep[44];
        oecp2_put_u32_le(rep + 0u, (uint32_t)(int32_t)status);
        oecp2_put_u64_le(rep + 4u, lpos);
        memcpy(rep + 12u, state_sha, 32u);
        rc = oecp2_send_frame(ch, (uint16_t)OECP2_OP_VERIFY_PREFIX, hdr.request_id, rep, sizeof(rep));
        if (rc != OECP2_OK) {
          oecp2_shm_close(&session_shm);
          return rc;
        }
        break;
      }

      case OECP2_OP_RESUME: {
        // Wire: LlbCid manifest_cid (32 B)
        // Reply: i32 status || u32 slot || u32 generation || u32 next_token || u64 logical_pos (24 B)
        int status = OECP2_OK;
        LlbRef lref = llb_ref_nil();
        uint64_t lpos = 0ULL;
        uint32_t ntok = 0u;

        if (hdr.payload_bytes != 32ULL) {
          status = OECP2_ERR_TRUNCATED;
        } else {
          LlbCid mcid;
          memcpy(mcid.bytes, payload, 32u);
          pthread_mutex_lock(&node->mu);
          Oecp2SealedManifest* sm = oecp2_find_manifest(node, &mcid);
          if (!sm || !sm->sealed) {
            status = OECP2_ERR_NOT_SEALED;
          } else {
            // Standalone exploratory RESUME operates strictly inside `node->session_pool`
            // so it NEVER hijacks committed world authority `node->cont_pool.active` or
            // creates a `premise_mask=0` root inside `node->cont_pool` (Astra B3.2)!
            if (llb_ref_is_nil(sm->session_cont_ref)) {
              if (llb_cont_create_root(&node->session_pool, sm->manifest.logical_pos,
                                       (int32_t)sm->manifest.next_token, 0ULL,
                                       &sm->session_cont_ref) != LLB_CONT_OK) {
                status = OECP2_ERR_OOM;
              }
            }
            if (status == OECP2_OK) {
              if (llb_cont_resume(&node->session_pool, sm->session_cont_ref) != LLB_CONT_OK) {
                status = OECP2_ERR_NOT_SEALED;
              } else {
                lref = sm->session_cont_ref;
                lpos = sm->manifest.logical_pos;
                ntok = sm->manifest.next_token;
              }
            }
          }
          pthread_mutex_unlock(&node->mu);
        }
        free(payload);

        uint8_t rep[24];
        oecp2_put_u32_le(rep + 0u,  (uint32_t)(int32_t)status);
        oecp2_put_u32_le(rep + 4u,  lref.slot);
        oecp2_put_u32_le(rep + 8u,  lref.generation);
        oecp2_put_u32_le(rep + 12u, ntok);
        oecp2_put_u64_le(rep + 16u, lpos);
        rc = oecp2_send_frame(ch, (uint16_t)OECP2_OP_RESUME, hdr.request_id, rep, sizeof(rep));
        if (rc != OECP2_OK) {
          oecp2_shm_close(&session_shm);
          return rc;
        }
        break;
      }

      case OECP2_OP_PUBLISH_IF_CURRENT: {
        // Wire:
        //   [0..32)   base_world_cid
        //   [32..64)  new_world_cid
        //   [64..96)  child_manifest_cid
        //   [96..104) branch_premise_mask (u64)
        //   [104..108) n_reads (u32)
        //   [108..112) n_writes (u32)
        //   [112..116) n_evidence (u32)
        //   followed by:
        //     n_reads    * (u64 key_id || LlbCid expected_cid)  [40 B each]
        //     n_writes   * (u64 key_id || LlbCid new_cid)       [40 B each]
        //     n_evidence * (u64 claim_id || u64 witness_id || u64 premise_mask ||
        //                   u64 world_id || u32 kind || u32 weight_q16) [40 B each]
        int status = OECP2_OK;
        uint64_t w_epoch = 0ULL;
        LlbCid cur_world = llb_cid_zero();
        uint32_t n_nogoods = 0u;

        if (hdr.payload_bytes < 116ULL) {
          status = OECP2_ERR_TRUNCATED;
        } else {
          LlbCid base_w, new_w, child_m;
          memcpy(base_w.bytes,  payload + 0u,  32u);
          memcpy(new_w.bytes,   payload + 32u, 32u);
          memcpy(child_m.bytes, payload + 64u, 32u);
          uint64_t premise_mask = oecp2_get_u64_le(payload + 96u);
          uint32_t n_reads      = oecp2_get_u32_le(payload + 104u);
          uint32_t n_writes     = oecp2_get_u32_le(payload + 108u);
          uint32_t n_ev         = oecp2_get_u32_le(payload + 112u);

          uint64_t total_items = (uint64_t)n_reads + (uint64_t)n_writes + (uint64_t)n_ev;
          if (total_items > 4096ULL || hdr.payload_bytes != 116ULL + total_items * 40ULL) {
            status = OECP2_ERR_TRUNCATED;
          } else {
            pthread_mutex_lock(&node->mu);

            // Validate baseline world CID + read-set CIDs atomically!
            int conflict = 0;
            if (!llb_cid_eq(&base_w, &node->current_world_cid)) {
              conflict = 1;
            }
            size_t off = 116u;
            for (uint32_t i = 0u; i < n_reads; i++) {
              uint64_t kid = oecp2_get_u64_le(payload + off);
              LlbCid exp_val;
              memcpy(exp_val.bytes, payload + off + 8u, 32u);
              off += 40u;
              if (!conflict) {
                LlbCid live_val;
                (void)oecp2_world_get_kv(node, kid, &live_val);
                if (!llb_cid_eq(&live_val, &exp_val)) {
                  conflict = 1;
                }
              }
            }

            // Astra Round 3B §1: Authenticate sealed child manifest & its `premise_mask` FIRST
            // (before either recording a stale-world conflict nogood or committing!).
            Oecp2SealedManifest* sm = oecp2_find_manifest(node, &child_m);
            if (!sm || !sm->sealed) {
              status = OECP2_ERR_NOT_SEALED;
            } else if (!llb_cid_eq(&sm->manifest.workspace_root, &new_w)) {
              status = OECP2_ERR_CONTRACT_MISMATCH;
            } else if ((sm->manifest.flags & LLB_MANIFEST_FLAG_PREMISE_BOUND) != 0u) {
              LlbCid exp_ctrl;
              llb_compute_bound_controller_cid(&sm->manifest.program, &sm->manifest.policy,
                                               premise_mask, &exp_ctrl);
              if (!llb_cid_eq(&sm->manifest.controller_root, &exp_ctrl)) {
                status = OECP2_ERR_CONTRACT_MISMATCH;
              }
            }

            // Monotonic parent premise inheritance when child references a known committed parent
            if (status == OECP2_OK && !llb_cid_is_zero(&sm->manifest.parent)) {
              Oecp2SealedManifest* psm = oecp2_find_manifest(node, &sm->manifest.parent);
              if (psm && !llb_ref_is_nil(psm->committed_cont_ref)) {
                LlbContinuation parent_c;
                if (llb_cont_get(&node->cont_pool, psm->committed_cont_ref, &parent_c) == LLB_CONT_OK &&
                    psm->committed_cont_ref.slot < node->cont_pool.capacity) {
                  uint64_t parent_pm = node->cont_pool.slots[psm->committed_cont_ref.slot].premise_mask;
                  if ((parent_pm & ~premise_mask) != 0ULL) {
                    status = OECP2_ERR_CONTRACT_MISMATCH;
                  }
                }
              }
            }

            // Parse & authenticate `branch_ev` against `sm->manifest.evidence_root` + `premise_mask`!
            LlbEvidenceStore* branch_ev = NULL;
            size_t writes_off = 116u + (size_t)n_reads * 40u;
            size_t ev_off     = writes_off + (size_t)n_writes * 40u;
            if (status == OECP2_OK) {
              branch_ev = (LlbEvidenceStore*)malloc(sizeof(LlbEvidenceStore));
              if (!branch_ev) {
                status = OECP2_ERR_OOM;
              } else {
                llb_ev_store_init(branch_ev);
                uint64_t ev_union_mask = 0ULL;
                for (uint32_t i = 0u; i < n_ev; i++) {
                  LlbEvidenceEvent ev;
                  memset(&ev, 0, sizeof(ev));
                  ev.claim_id     = oecp2_get_u64_le(payload + ev_off + 0u);
                  ev.witness_id   = oecp2_get_u64_le(payload + ev_off + 8u);
                  ev.premise_mask = oecp2_get_u64_le(payload + ev_off + 16u);
                  ev.world_id     = oecp2_get_u64_le(payload + ev_off + 24u);
                  ev.kind         = oecp2_get_u32_le(payload + ev_off + 32u);
                  ev.weight_q16   = oecp2_get_u32_le(payload + ev_off + 36u);
                  ev_off += 40u;
                  if (!conflict && ev.world_id != node->world_epoch + 1ULL) {
                    status = OECP2_ERR_CONTRACT_MISMATCH;
                    break;
                  }
                  if ((ev.premise_mask & ~premise_mask) != 0ULL) {
                    status = OECP2_ERR_CONTRACT_MISMATCH;
                    break;
                  }
                  ev_union_mask |= ev.premise_mask;
                  int brc = llb_ev_ingest(branch_ev, &ev);
                  if (brc != LLB_CONT_OK) {
                    status = (brc == LLB_CONT_ERR_ARG) ? OECP2_ERR_ARG : OECP2_ERR_FRAME_TOO_LARGE;
                    break;
                  }
                }
                if (status == OECP2_OK &&
                    (sm->manifest.flags & LLB_MANIFEST_FLAG_PREMISE_BOUND) == 0u &&
                    premise_mask != ev_union_mask) {
                  status = OECP2_ERR_CONTRACT_MISMATCH;
                }
                if (status == OECP2_OK) {
                  LlbCid branch_ev_cid;
                  if (llb_compute_evidence_store_cid(branch_ev, &branch_ev_cid) != OECP2_OK ||
                      !llb_cid_eq(&sm->manifest.evidence_root, &branch_ev_cid)) {
                    status = OECP2_ERR_CONTRACT_MISMATCH;
                  }
                }
              }
            }

            if (status == OECP2_OK && conflict) {
              status = OECP2_ERR_STALE_WORLD;
              node->publish_conflicts++;
              if (premise_mask != 0ULL) {
                // Stage authenticated nogood + CID refresh transactionally under node->mu,
                // propagating LLB_CONT_ERR_CAPACITY explicitly if nogood table is saturated!
                LlbEvidenceStore conflict_ev = node->evidence_store;
                int ngrc = llb_ev_record_nogood(&conflict_ev, premise_mask);
                if (ngrc == LLB_CONT_OK) {
                  LlbCid refreshed_cid;
                  if (llb_compute_evidence_store_cid(&conflict_ev, &refreshed_cid) == OECP2_OK) {
                    node->evidence_store       = conflict_ev;
                    node->current_evidence_cid = refreshed_cid;
                  } else {
                    status = OECP2_ERR_OOM;
                  }
                } else if (ngrc == LLB_CONT_ERR_CAPACITY) {
                  status = OECP2_ERR_FRAME_TOO_LARGE;
                } else {
                  status = OECP2_ERR_ARG;
                }
              }
            } else if (status == OECP2_OK) {
              Oecp2WorldKV staged_world[OECP2_WORLD_MAX_KEYS];
              uint32_t staged_n_world = node->n_world_entries;
              memcpy(staged_world, node->world_entries, sizeof(staged_world));
              size_t woff = writes_off;
              for (uint32_t i = 0u; i < n_writes; i++) {
                uint64_t kid = oecp2_get_u64_le(payload + woff);
                LlbCid nval;
                memcpy(nval.bytes, payload + woff + 8u, 32u);
                woff += 40u;
                int wrc = oecp2_world_set_kv_arr(staged_world, &staged_n_world, kid, &nval);
                if (wrc != OECP2_OK) {
                  status = wrc;
                  break;
                }
              }

              LlbEvidenceStore* staged_ev = NULL;
              LlbCid staged_ev_cid = llb_cid_zero();
              if (status == OECP2_OK) {
                staged_ev = (LlbEvidenceStore*)malloc(sizeof(LlbEvidenceStore));
                if (!staged_ev) {
                  status = OECP2_ERR_OOM;
                } else {
                  *staged_ev = node->evidence_store;
                  int mrc = llb_ev_merge(staged_ev, branch_ev);
                  if (mrc != LLB_CONT_OK) {
                    status = (mrc == LLB_CONT_ERR_ARG) ? OECP2_ERR_ARG : OECP2_ERR_FRAME_TOO_LARGE;
                  } else if (!llb_ev_premises_valid(staged_ev, premise_mask)) {
                    status = OECP2_ERR_CONTRACT_MISMATCH;
                  } else if (llb_compute_evidence_store_cid(staged_ev, &staged_ev_cid) != OECP2_OK) {
                    status = OECP2_ERR_OOM;
                  }
                }
              }

              if (status == OECP2_OK) {
                int created_new_ref = 0;
                LlbRef cand_ref = sm->committed_cont_ref;
                if (llb_ref_is_nil(cand_ref)) {
                  if (llb_cont_create_root(&node->cont_pool, sm->manifest.logical_pos,
                                           (int32_t)sm->manifest.next_token, premise_mask,
                                           &cand_ref) != LLB_CONT_OK) {
                    status = OECP2_ERR_OOM;
                  } else {
                    created_new_ref = 1;
                  }
                } else {
                  LlbContinuation existing_c;
                  if (llb_cont_get(&node->cont_pool, cand_ref, &existing_c) != LLB_CONT_OK ||
                      cand_ref.slot >= node->cont_pool.capacity ||
                      node->cont_pool.slots[cand_ref.slot].premise_mask != premise_mask) {
                    status = OECP2_ERR_CONTRACT_MISMATCH;
                  }
                }
                if (status == OECP2_OK) {
                  if (llb_cont_resume(&node->cont_pool, cand_ref) != LLB_CONT_OK) {
                    if (created_new_ref) (void)llb_cont_drop(&node->cont_pool, cand_ref);
                    status = OECP2_ERR_NOT_SEALED;
                  } else {
                    sm->committed_cont_ref = cand_ref;
                  }
                }
              }

              if (status == OECP2_OK) {
                Oecp2SealedManifest* old_sm = oecp2_find_manifest(node, &node->active_manifest_cid);
                sm->world_committed_pin = 1u;
                if (old_sm && old_sm != sm) {
                  old_sm->world_committed_pin = 0u;
                  if (old_sm->client_ref_count == 0u) {
                    oecp2_reclaim_manifest_locked(node, old_sm, NULL, NULL);
                  }
                }

                memcpy(node->world_entries, staged_world, sizeof(staged_world));
                node->n_world_entries      = staged_n_world;
                node->evidence_store       = *staged_ev;
                node->current_evidence_cid = staged_ev_cid;
                node->current_world_cid    = new_w;
                node->active_manifest_cid  = child_m;
                node->world_epoch++;
                node->publish_commits++;
              }
              free(staged_ev);
            }
            free(branch_ev);

            w_epoch   = node->world_epoch;
            cur_world = node->current_world_cid;
            n_nogoods = node->evidence_store.n_nogoods;
            pthread_mutex_unlock(&node->mu);
          }
        }
        free(payload);

        uint8_t rep[48];
        oecp2_put_u32_le(rep + 0u,  (uint32_t)(int32_t)status);
        oecp2_put_u32_le(rep + 4u,  n_nogoods);
        oecp2_put_u64_le(rep + 8u,  w_epoch);
        memcpy(rep + 16u, cur_world.bytes, 32u);
        rc = oecp2_send_frame(ch, (uint16_t)OECP2_OP_PUBLISH_IF_CURRENT, hdr.request_id,
                              rep, sizeof(rep));
        if (rc != OECP2_OK) {
          oecp2_shm_close(&session_shm);
          return rc;
        }
        break;
      }

      case OECP2_OP_RELEASE: {
        // Wire: LlbCid manifest_cid (32 B)
        // Reply: i32 status || u32 pad || u64 freed_objs || u64 freed_bytes (24 B)
        int status = OECP2_OK;
        uint64_t freed_objs  = 0ULL;
        uint64_t freed_bytes = 0ULL;

        if (hdr.payload_bytes != 32ULL) {
          status = OECP2_ERR_TRUNCATED;
        } else {
          LlbCid mcid;
          memcpy(mcid.bytes, payload, 32u);
          pthread_mutex_lock(&node->mu);
          Oecp2SealedManifest* sm = oecp2_find_manifest(node, &mcid);
          if (!sm || sm->client_ref_count == 0u) {
            status = OECP2_ERR_MISSING_OBJECT;
          } else {
            sm->client_ref_count--;
            if (sm->client_ref_count == 0u && sm->world_committed_pin == 0u) {
              oecp2_reclaim_manifest_locked(node, sm, &freed_objs, &freed_bytes);
            }
          }
          pthread_mutex_unlock(&node->mu);
        }
        free(payload);

        uint8_t rep[24];
        oecp2_put_u32_le(rep + 0u,  (uint32_t)(int32_t)status);
        oecp2_put_u32_le(rep + 4u,  0u);
        oecp2_put_u64_le(rep + 8u,  freed_objs);
        oecp2_put_u64_le(rep + 16u, freed_bytes);
        rc = oecp2_send_frame(ch, (uint16_t)OECP2_OP_RELEASE, hdr.request_id, rep, sizeof(rep));
        if (rc != OECP2_OK) {
          oecp2_shm_close(&session_shm);
          return rc;
        }
        break;
      }

      case OECP2_OP_QUERY_AUTHORITY: {
        free(payload);
        uint8_t rep[136];
        memset(rep, 0, sizeof(rep));
        pthread_mutex_lock(&node->mu);
        LlbRef act_ref = node->cont_pool.active;
        LlbContinuation act_c;
        memset(&act_c, 0, sizeof(act_c));
        int act_live = (!llb_ref_is_nil(act_ref) &&
                        llb_cont_get(&node->cont_pool, act_ref, &act_c) == LLB_CONT_OK) ? 1 : 0;
        uint64_t act_pmask = (act_live && act_ref.slot < node->cont_pool.capacity)
                                 ? node->cont_pool.slots[act_ref.slot].premise_mask
                                 : 0ULL;
        Oecp2SealedManifest* pub_sm = oecp2_find_manifest(node, &node->active_manifest_cid);
        int pub_exists = (pub_sm && pub_sm->sealed && pub_sm->world_committed_pin != 0u) ? 1 : 0;
        oecp2_put_u32_le(rep + 0u,   (uint32_t)OECP2_OK);
        oecp2_put_u32_le(rep + 4u,   (uint32_t)(act_live | (pub_exists << 1)));
        oecp2_put_u64_le(rep + 8u,   node->world_epoch);
        oecp2_put_u32_le(rep + 16u,  act_ref.slot);
        oecp2_put_u32_le(rep + 20u,  act_ref.generation);
        oecp2_put_u32_le(rep + 24u,  (uint32_t)act_c.next_token);
        oecp2_put_u32_le(rep + 28u,  node->evidence_store.n_atoms);
        oecp2_put_u64_le(rep + 32u,  act_pmask);
        memcpy(rep + 40u,  node->current_world_cid.bytes,    32u);
        memcpy(rep + 72u,  node->active_manifest_cid.bytes,  32u);
        memcpy(rep + 104u, node->current_evidence_cid.bytes, 32u);
        pthread_mutex_unlock(&node->mu);
        rc = oecp2_send_frame(ch, (uint16_t)OECP2_OP_QUERY_AUTHORITY, hdr.request_id,
                              rep, sizeof(rep));
        if (rc != OECP2_OK) {
          oecp2_shm_close(&session_shm);
          return rc;
        }
        break;
      }

      case OECP2_OP_SHUTDOWN: {
        free(payload);
        uint8_t rep[4];
        oecp2_put_u32_le(rep, 0u);
        (void)oecp2_send_frame(ch, (uint16_t)OECP2_OP_SHUTDOWN, hdr.request_id, rep, sizeof(rep));
        if (out_shutdown_requested) *out_shutdown_requested = 1;
        oecp2_shm_close(&session_shm);
        return OECP2_OK;
      }

      default:
        free(payload);
        oecp2_shm_close(&session_shm);
        return OECP2_ERR_BAD_OPCODE;
    }
  }
}

// ---- Client Protocol Helpers ------------------------------------------------

static inline int oecp2_client_hello(Oecp2Channel* ch, uint32_t client_caps,
                                     const LlbCid* model_cid, const char* shm_name,
                                     uint64_t shm_capacity, uint32_t* out_agreed_caps,
                                     LlbCid* out_world_cid, uint64_t* out_world_epoch) {
  if (!ch || !model_cid) return OECP2_ERR_ARG;
  size_t nlen = (shm_name && shm_name[0]) ? strlen(shm_name) : 0u;
  if (nlen > 120u) return OECP2_ERR_ARG;

  uint8_t req[192];
  oecp2_put_u32_le(req + 0u, client_caps);
  memcpy(req + 4u, model_cid->bytes, 32u);
  oecp2_put_u64_le(req + 36u, shm_capacity);
  oecp2_put_u16_le(req + 44u, (uint16_t)nlen);
  if (nlen > 0u) memcpy(req + 46u, shm_name, nlen);

  int rc = oecp2_send_frame(ch, (uint16_t)OECP2_OP_HELLO, 0ULL, req, 46u + nlen);
  if (rc != OECP2_OK) return rc;

  Oecp2Header rh;
  uint8_t* rp = NULL;
  rc = oecp2_recv_frame(ch, &rh, &rp);
  if (rc != OECP2_OK) return rc;
  if (rh.opcode != (uint16_t)OECP2_OP_CAPABILITIES || rh.payload_bytes != 48ULL) {
    free(rp);
    return OECP2_ERR_BAD_OPCODE;
  }

  int status = (int)(int32_t)oecp2_get_u32_le(rp + 0u);
  if (out_agreed_caps) *out_agreed_caps = oecp2_get_u32_le(rp + 4u);
  if (out_world_epoch) *out_world_epoch = oecp2_get_u64_le(rp + 8u);
  if (out_world_cid)   memcpy(out_world_cid->bytes, rp + 16u, 32u);
  free(rp);
  return status;
}

static inline int oecp2_client_offer_manifest(
    Oecp2Channel* ch,
    const LlbCid* manifest_cid,
    const LlbContinuationManifest* m,
    const LlbKvSemanticContract* glob_contract,
    const LlbKvSemanticContract* swa_contract,
    uint64_t swa_window_start,
    const LlbPageDescriptor* glob_pages, uint32_t n_glob_pages,
    const LlbPageDescriptor* swa_pages,  uint32_t n_swa_pages,
    LlbCid** out_want_cids, uint16_t** out_want_kinds, uint32_t* out_n_wants) {
  if (!ch || !manifest_cid || !m || !glob_contract || !swa_contract || !out_n_wants) {
    return OECP2_ERR_ARG;
  }
  *out_n_wants = 0u;
  if (out_want_cids)  *out_want_cids  = NULL;
  if (out_want_kinds) *out_want_kinds = NULL;

  size_t total_pages = (size_t)n_glob_pages + (size_t)n_swa_pages;
  size_t req_len     = OECP2_OFFER_PAGES_OFF + total_pages * LLB_PAGE_DESC_WIRE_BYTES;
  uint8_t* req       = (uint8_t*)malloc(req_len);
  if (!req) return OECP2_ERR_OOM;

  memcpy(req + 0u, manifest_cid->bytes, 32u);
  llb_manifest_encode(m, req + 32u);
  llb_kv_contract_encode(glob_contract, req + OECP2_OFFER_GLOB_OFF);
  llb_kv_contract_encode(swa_contract,  req + OECP2_OFFER_SWA_OFF);
  oecp2_put_u64_le(req + OECP2_OFFER_META_OFF + 0u,  swa_window_start);
  oecp2_put_u32_le(req + OECP2_OFFER_META_OFF + 8u,  n_glob_pages);
  oecp2_put_u32_le(req + OECP2_OFFER_META_OFF + 12u, n_swa_pages);

  size_t off = OECP2_OFFER_PAGES_OFF;
  for (uint32_t i = 0u; i < n_glob_pages; i++) {
    llb_page_desc_encode(&glob_pages[i], req + off);
    off += LLB_PAGE_DESC_WIRE_BYTES;
  }
  for (uint32_t i = 0u; i < n_swa_pages; i++) {
    llb_page_desc_encode(&swa_pages[i], req + off);
    off += LLB_PAGE_DESC_WIRE_BYTES;
  }

  int rc = oecp2_send_frame(ch, (uint16_t)OECP2_OP_OFFER_MANIFEST, 0ULL, req, req_len);
  free(req);
  if (rc != OECP2_OK) return rc;

  Oecp2Header rh;
  uint8_t* rp = NULL;
  rc = oecp2_recv_frame(ch, &rh, &rp);
  if (rc != OECP2_OK) return rc;
  if (rh.opcode != (uint16_t)OECP2_OP_WANT_OBJECTS || rh.payload_bytes < 8ULL) {
    free(rp);
    return OECP2_ERR_BAD_OPCODE;
  }

  int status = (int)(int32_t)oecp2_get_u32_le(rp + 0u);
  uint32_t nw = oecp2_get_u32_le(rp + 4u);
  if (status != OECP2_OK) {
    free(rp);
    return status;
  }
  if (rh.payload_bytes != 8ULL + (uint64_t)nw * 36ULL) {
    free(rp);
    return OECP2_ERR_TRUNCATED;
  }

  if (nw > 0u) {
    LlbCid*   cids = (LlbCid*)malloc((size_t)nw * sizeof(LlbCid));
    uint16_t* knds = (uint16_t*)malloc((size_t)nw * sizeof(uint16_t));
    if (!cids || !knds) {
      free(cids);
      free(knds);
      free(rp);
      return OECP2_ERR_OOM;
    }
    for (uint32_t i = 0u; i < nw; i++) {
      size_t wo = 8u + (size_t)i * 36u;
      knds[i] = oecp2_get_u16_le(rp + wo + 0u);
      memcpy(cids[i].bytes, rp + wo + 4u, 32u);
    }
    if (out_want_cids)  *out_want_cids  = cids;
    else                free(cids);
    if (out_want_kinds) *out_want_kinds = knds;
    else                free(knds);
  }
  *out_n_wants = nw;
  free(rp);
  return OECP2_OK;
}

static inline int oecp2_client_send_object_inline(Oecp2Channel* ch, uint16_t obj_kind,
                                                  const LlbCid* expected_cid,
                                                  const uint8_t* data, size_t len,
                                                  int wait_ack) {
  if (!ch || !expected_cid) return OECP2_ERR_ARG;
  if (len > 0u && !data) return OECP2_ERR_ARG;
  if (36ULL + (uint64_t)len > OECP2_MAX_FRAME_BYTES) return OECP2_ERR_FRAME_TOO_LARGE;

  Oecp2Header hdr;
  hdr.magic         = OECP2_MAGIC;
  hdr.version       = OECP2_VERSION;
  hdr.opcode        = (uint16_t)OECP2_OP_OBJECT;
  hdr.request_id    = ch->next_req_id++;
  hdr.payload_bytes = 36ULL + (uint64_t)len;
  hdr.epoch         = wait_ack ? 1ULL : 0ULL;

  uint8_t wire[OECP2_HEADER_WIRE_BYTES + 36u];
  oecp2_hdr_encode(&hdr, wire);
  oecp2_put_u16_le(wire + 32u, obj_kind);
  oecp2_put_u16_le(wire + 34u, (uint16_t)OECP2_XFER_INLINE);
  memcpy(wire + 36u, expected_cid->bytes, 32u);

  int rc = oecp2_send_all(ch, wire, sizeof(wire));
  if (rc != OECP2_OK) return rc;
  if (len > 0u) {
    rc = oecp2_send_all(ch, data, len);
    if (rc != OECP2_OK) return rc;
  }

  if (!wait_ack) return OECP2_OK;

  Oecp2Header rh;
  uint8_t* rp = NULL;
  rc = oecp2_recv_frame(ch, &rh, &rp);
  if (rc != OECP2_OK) return rc;
  if (rh.opcode != (uint16_t)OECP2_OP_OBJECT || rh.payload_bytes != 4ULL) {
    free(rp);
    return OECP2_ERR_BAD_OPCODE;
  }
  int status = (int)(int32_t)oecp2_get_u32_le(rp);
  free(rp);
  return status;
}

static inline int oecp2_client_send_object_shm(Oecp2Channel* ch, uint16_t obj_kind,
                                               const LlbCid* expected_cid,
                                               uint64_t shm_offset, uint64_t shm_len,
                                               int wait_ack) {
  if (!ch || !expected_cid) return OECP2_ERR_ARG;
  uint8_t body[52];
  oecp2_put_u16_le(body + 0u, obj_kind);
  oecp2_put_u16_le(body + 2u, (uint16_t)OECP2_XFER_SHM);
  memcpy(body + 4u, expected_cid->bytes, 32u);
  oecp2_put_u64_le(body + 36u, shm_offset);
  oecp2_put_u64_le(body + 44u, shm_len);

  uint64_t saved_epoch = ch->epoch;
  ch->epoch = wait_ack ? 1ULL : 0ULL;
  int rc = oecp2_send_frame(ch, (uint16_t)OECP2_OP_OBJECT, 0ULL, body, sizeof(body));
  ch->epoch = saved_epoch;
  if (rc != OECP2_OK || !wait_ack) return rc;

  Oecp2Header rh;
  uint8_t* rp = NULL;
  rc = oecp2_recv_frame(ch, &rh, &rp);
  if (rc != OECP2_OK) return rc;
  if (rh.opcode != (uint16_t)OECP2_OP_OBJECT || rh.payload_bytes != 4ULL) {
    free(rp);
    return OECP2_ERR_BAD_OPCODE;
  }
  int status = (int)(int32_t)oecp2_get_u32_le(rp);
  free(rp);
  return status;
}

static inline int oecp2_client_seal(Oecp2Channel* ch, const LlbCid* manifest_cid) {
  if (!ch || !manifest_cid) return OECP2_ERR_ARG;
  int rc = oecp2_send_frame(ch, (uint16_t)OECP2_OP_SEAL, 0ULL, manifest_cid->bytes, 32u);
  if (rc != OECP2_OK) return rc;

  Oecp2Header rh;
  uint8_t* rp = NULL;
  rc = oecp2_recv_frame(ch, &rh, &rp);
  if (rc != OECP2_OK) return rc;
  if (rh.opcode != (uint16_t)OECP2_OP_SEAL || rh.payload_bytes != 36ULL) {
    free(rp);
    return OECP2_ERR_BAD_OPCODE;
  }
  int status = (int)(int32_t)oecp2_get_u32_le(rp);
  free(rp);
  return status;
}

static inline int oecp2_client_verify_prefix(Oecp2Channel* ch, const LlbCid* manifest_cid,
                                             uint64_t* out_logical_pos,
                                             uint8_t out_state_sha256[32]) {
  if (!ch || !manifest_cid) return OECP2_ERR_ARG;
  int rc = oecp2_send_frame(ch, (uint16_t)OECP2_OP_VERIFY_PREFIX, 0ULL, manifest_cid->bytes, 32u);
  if (rc != OECP2_OK) return rc;

  Oecp2Header rh;
  uint8_t* rp = NULL;
  rc = oecp2_recv_frame(ch, &rh, &rp);
  if (rc != OECP2_OK) return rc;
  if (rh.opcode != (uint16_t)OECP2_OP_VERIFY_PREFIX || rh.payload_bytes != 44ULL) {
    free(rp);
    return OECP2_ERR_BAD_OPCODE;
  }
  int status = (int)(int32_t)oecp2_get_u32_le(rp + 0u);
  if (out_logical_pos)  *out_logical_pos = oecp2_get_u64_le(rp + 4u);
  if (out_state_sha256) memcpy(out_state_sha256, rp + 12u, 32u);
  free(rp);
  return status;
}

static inline int oecp2_client_resume(Oecp2Channel* ch, const LlbCid* manifest_cid,
                                      LlbRef* out_remote_ref, uint64_t* out_logical_pos,
                                      uint32_t* out_next_token) {
  if (!ch || !manifest_cid) return OECP2_ERR_ARG;
  int rc = oecp2_send_frame(ch, (uint16_t)OECP2_OP_RESUME, 0ULL, manifest_cid->bytes, 32u);
  if (rc != OECP2_OK) return rc;

  Oecp2Header rh;
  uint8_t* rp = NULL;
  rc = oecp2_recv_frame(ch, &rh, &rp);
  if (rc != OECP2_OK) return rc;
  if (rh.opcode != (uint16_t)OECP2_OP_RESUME || rh.payload_bytes != 24ULL) {
    free(rp);
    return OECP2_ERR_BAD_OPCODE;
  }
  int status = (int)(int32_t)oecp2_get_u32_le(rp + 0u);
  if (out_remote_ref) {
    out_remote_ref->slot       = oecp2_get_u32_le(rp + 4u);
    out_remote_ref->generation = oecp2_get_u32_le(rp + 8u);
  }
  if (out_next_token)  *out_next_token  = oecp2_get_u32_le(rp + 12u);
  if (out_logical_pos) *out_logical_pos = oecp2_get_u64_le(rp + 16u);
  free(rp);
  return status;
}

static inline int oecp2_client_publish_if_current(Oecp2Channel* ch, const Oecp2PublishTx* tx,
                                                  Oecp2PublishReply* out_rep) {
  if (!ch || !tx) return OECP2_ERR_ARG;
  size_t total_items = (size_t)tx->n_reads + (size_t)tx->n_writes + (size_t)tx->n_evidence;
  size_t req_len     = 116u + total_items * 40u;
  uint8_t* req       = (uint8_t*)malloc(req_len);
  if (!req) return OECP2_ERR_OOM;

  memcpy(req + 0u,  tx->base_world_cid.bytes,     32u);
  memcpy(req + 32u, tx->new_world_cid.bytes,      32u);
  memcpy(req + 64u, tx->child_manifest_cid.bytes, 32u);
  oecp2_put_u64_le(req + 96u,  tx->branch_premise_mask);
  oecp2_put_u32_le(req + 104u, tx->n_reads);
  oecp2_put_u32_le(req + 108u, tx->n_writes);
  oecp2_put_u32_le(req + 112u, tx->n_evidence);

  size_t off = 116u;
  for (uint32_t i = 0u; i < tx->n_reads; i++) {
    oecp2_put_u64_le(req + off, tx->read_set[i].key_id);
    memcpy(req + off + 8u, tx->read_set[i].cid.bytes, 32u);
    off += 40u;
  }
  for (uint32_t i = 0u; i < tx->n_writes; i++) {
    oecp2_put_u64_le(req + off, tx->write_set[i].key_id);
    memcpy(req + off + 8u, tx->write_set[i].cid.bytes, 32u);
    off += 40u;
  }
  for (uint32_t i = 0u; i < tx->n_evidence; i++) {
    oecp2_put_u64_le(req + off + 0u,  tx->evidence[i].claim_id);
    oecp2_put_u64_le(req + off + 8u,  tx->evidence[i].witness_id);
    oecp2_put_u64_le(req + off + 16u, tx->evidence[i].premise_mask);
    oecp2_put_u64_le(req + off + 24u, tx->evidence[i].world_id);
    oecp2_put_u32_le(req + off + 32u, tx->evidence[i].kind);
    oecp2_put_u32_le(req + off + 36u, tx->evidence[i].weight_q16);
    off += 40u;
  }

  int rc = oecp2_send_frame(ch, (uint16_t)OECP2_OP_PUBLISH_IF_CURRENT, 0ULL, req, req_len);
  free(req);
  if (rc != OECP2_OK) return rc;

  Oecp2Header rh;
  uint8_t* rp = NULL;
  rc = oecp2_recv_frame(ch, &rh, &rp);
  if (rc != OECP2_OK) return rc;
  if (rh.opcode != (uint16_t)OECP2_OP_PUBLISH_IF_CURRENT || rh.payload_bytes != 48ULL) {
    free(rp);
    return OECP2_ERR_BAD_OPCODE;
  }

  int status = (int)(int32_t)oecp2_get_u32_le(rp + 0u);
  if (out_rep) {
    out_rep->status      = status;
    out_rep->n_nogoods   = oecp2_get_u32_le(rp + 4u);
    out_rep->world_epoch = oecp2_get_u64_le(rp + 8u);
    memcpy(out_rep->current_world_cid.bytes, rp + 16u, 32u);
  }
  free(rp);
  return status;
}

static inline int oecp2_client_release(Oecp2Channel* ch, const LlbCid* manifest_cid,
                                       uint64_t* out_freed_objs, uint64_t* out_freed_bytes) {
  if (!ch || !manifest_cid) return OECP2_ERR_ARG;
  int rc = oecp2_send_frame(ch, (uint16_t)OECP2_OP_RELEASE, 0ULL, manifest_cid->bytes, 32u);
  if (rc != OECP2_OK) return rc;

  Oecp2Header rh;
  uint8_t* rp = NULL;
  rc = oecp2_recv_frame(ch, &rh, &rp);
  if (rc != OECP2_OK) return rc;
  if (rh.opcode != (uint16_t)OECP2_OP_RELEASE || rh.payload_bytes != 24ULL) {
    free(rp);
    return OECP2_ERR_BAD_OPCODE;
  }
  int status = (int)(int32_t)oecp2_get_u32_le(rp + 0u);
  if (out_freed_objs)  *out_freed_objs  = oecp2_get_u64_le(rp + 8u);
  if (out_freed_bytes) *out_freed_bytes = oecp2_get_u64_le(rp + 16u);
  free(rp);
  return status;
}

typedef struct {
  int      active_cont_live;
  int      published_manifest_pinned;
  uint64_t world_epoch;
  LlbRef   active_ref;
  uint32_t active_next_token;
  uint32_t evidence_n_atoms;
  uint64_t active_premise_mask;
  LlbCid   current_world_cid;
  LlbCid   active_manifest_cid;
  LlbCid   current_evidence_cid;
} Oecp2AuthoritySnapshot;

static inline int oecp2_client_query_authority(Oecp2Channel* ch, Oecp2AuthoritySnapshot* out) {
  if (!ch || !out) return OECP2_ERR_ARG;
  memset(out, 0, sizeof(*out));
  int rc = oecp2_send_frame(ch, (uint16_t)OECP2_OP_QUERY_AUTHORITY, 0ULL, NULL, 0u);
  if (rc != OECP2_OK) return rc;
  Oecp2Header rh;
  uint8_t* rp = NULL;
  rc = oecp2_recv_frame(ch, &rh, &rp);
  if (rc != OECP2_OK) return rc;
  if (rh.opcode != (uint16_t)OECP2_OP_QUERY_AUTHORITY || rh.payload_bytes != 136ULL) {
    free(rp);
    return OECP2_ERR_BAD_OPCODE;
  }
  int status = (int)(int32_t)oecp2_get_u32_le(rp + 0u);
  uint32_t flags = oecp2_get_u32_le(rp + 4u);
  out->active_cont_live          = (flags & 1u) ? 1 : 0;
  out->published_manifest_pinned = (flags & 2u) ? 1 : 0;
  out->world_epoch               = oecp2_get_u64_le(rp + 8u);
  out->active_ref.slot           = oecp2_get_u32_le(rp + 16u);
  out->active_ref.generation     = oecp2_get_u32_le(rp + 20u);
  out->active_next_token         = oecp2_get_u32_le(rp + 24u);
  out->evidence_n_atoms          = oecp2_get_u32_le(rp + 28u);
  out->active_premise_mask       = oecp2_get_u64_le(rp + 32u);
  memcpy(out->current_world_cid.bytes,    rp + 40u,  32u);
  memcpy(out->active_manifest_cid.bytes,  rp + 72u,  32u);
  memcpy(out->current_evidence_cid.bytes, rp + 104u, 32u);
  free(rp);
  return status;
}

static inline int oecp2_client_shutdown(Oecp2Channel* ch) {
  if (!ch) return OECP2_ERR_ARG;
  int rc = oecp2_send_frame(ch, (uint16_t)OECP2_OP_SHUTDOWN, 0ULL, NULL, 0u);
  if (rc != OECP2_OK) return rc;
  Oecp2Header rh;
  uint8_t* rp = NULL;
  rc = oecp2_recv_frame(ch, &rh, &rp);
  free(rp);
  return rc;
}

#ifdef __cplusplus
}
#endif

#endif // LLB_OECP2_H
