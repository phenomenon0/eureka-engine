// omega/w3_proof_witnesses/llb_proof_dag.h
// Ceiling 5.0 Primitive III (Astra Round 2 §14):
//   1. Backward Proof Obligation DAG (LlbProofDag) with explicit cycle rejection,
//      Bellman derivation-tree cost C(g), shared-subgoal deduplicated DAG work budget,
//      and O(|V| + |E|) monotonic ready-queue propagation (0 GPU FLOPs).
//   2. Canonical 168 + n byte (232 B for n = 64 B certificate) OECP-2 Transferable Proof
//      Witness Envelope:
//        [0..31]    Oecp2Header      (32 B, magic="ECP2", version=2, opcode=11)
//        [32..63]   goal_cid         (32 B, domain-separated FIPS 180-4 SHA-256)
//        [64..95]   world_cid        (32 B, pinned immutable workspace Merkle digest)
//        [96..127]  checker_cid      (32 B, deterministic checker + schema digest)
//        [128..167] LlbEvidenceEvent (40 B, canonical OECP-2 little-endian wire event)
//        [168..231] witness_payload  (64 B: 48 B witness body + 16 B SHA-256 seal128)
//   3. Three independent deterministic obligation checkers Check(g, world, checker, w) == 1
//      that NEVER accept bare print(x) self-assertions (fixing Astra Round 2 §10.2):
//        - LLB_CHK_RECURRENCE_CERT       (coupled nonlinear modular recurrence & invariants)
//        - LLB_CHK_PATCH_BUILD_TEST      (pinned-world AST/delimiter + C11 compile + test)
//        - LLB_CHK_COUNTEREXAMPLE_REFUTE (algebraic polynomial counterexample refutation)
#ifndef LLB_PROOF_DAG_H
#define LLB_PROOF_DAG_H

#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include "llb_continuation.h"

#ifdef __cplusplus
extern "C" {
#endif

#ifdef __SIZEOF_INT128__
__extension__ typedef __int128          llb_i128_t;
__extension__ typedef unsigned __int128 llb_u128_t;
#else
typedef int64_t  llb_i128_t;
typedef uint64_t llb_u128_t;
#endif

// ============================================================================
// 1. OECP-2 Wire Compatibility Layer (Zero-Collision Co-Inclusion with llb_oecp2.h)
// ============================================================================
// When compiled after host/llb_oecp2.h (LLB_OECP2_H defined), reuses its exact
// LlbCid, FIPS 180-4 SHA-256, endian helpers, and Oecp2Header definitions.
// When compiled standalone with only llb_continuation.h, provides byte-identical
// definitions using the exact same "LLB-OECP2-CID-v1" domain prefix.

#ifndef LLB_OECP2_H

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

  uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
  uint32_t e = state[4], f = state[5], g = state[6], h = state[7];

  for (unsigned i = 0u; i < 64u; i++) {
    uint32_t S1  = llb_sha256_rotr(e, 6u) ^ llb_sha256_rotr(e, 11u) ^ llb_sha256_rotr(e, 25u);
    uint32_t ch  = (e & f) ^ ((~e) & g);
    uint32_t t1  = h + S1 + ch + K64[i] + w[i];
    uint32_t S0  = llb_sha256_rotr(a, 2u) ^ llb_sha256_rotr(a, 13u) ^ llb_sha256_rotr(a, 22u);
    uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
    uint32_t t2  = S0 + maj;

    h = g; g = f; f = e; e = d + t1;
    d = c; c = b; b = a; a = t1 + t2;
  }

  state[0] += a; state[1] += b; state[2] += c; state[3] += d;
  state[4] += e; state[5] += f; state[6] += g; state[7] += h;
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

static inline LlbCid llb_cid_zero(void) {
  LlbCid c;
  memset(&c, 0, sizeof(c));
  return c;
}

static inline int llb_cid_eq(const LlbCid* a, const LlbCid* b) {
  if (!a || !b) return 0;
  return memcmp(a->bytes, b->bytes, 32u) == 0;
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

static inline void llb_cid_to_hex(const LlbCid* c, char out_hex[65]) {
  if (!c || !out_hex) return;
  llb_bytes_to_hex32(c->bytes, out_hex);
}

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

#define OECP2_MAGIC            0x32504345u /* "ECP2" */
#define OECP2_VERSION          2u
#define OECP2_MAX_FRAME_BYTES  (64ULL * 1024ULL * 1024ULL)
#define OECP2_HEADER_WIRE_BYTES 32u

typedef struct {
  uint32_t magic;
  uint16_t version;
  uint16_t opcode;
  uint64_t request_id;
  uint64_t payload_bytes;
  uint64_t epoch;
} Oecp2Header;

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
  if (!in || !h) return -1;
  h->magic         = oecp2_get_u32_le(in + 0u);
  h->version       = oecp2_get_u16_le(in + 4u);
  h->opcode        = oecp2_get_u16_le(in + 6u);
  h->request_id    = oecp2_get_u64_le(in + 8u);
  h->payload_bytes = oecp2_get_u64_le(in + 16u);
  h->epoch         = oecp2_get_u64_le(in + 24u);

  if (h->magic != OECP2_MAGIC) return -4;
  if (h->version != OECP2_VERSION) return -5;
  if (h->payload_bytes > OECP2_MAX_FRAME_BYTES) return -7;
  return 0;
}

#endif /* !LLB_OECP2_H */

// Signed 64-bit little-endian helpers for exact algebraic witnesses
static inline void llb_put_i64_le(uint8_t* p, int64_t v) {
  uint64_t u = 0ULL;
  memcpy(&u, &v, sizeof(u));
  oecp2_put_u64_le(p, u);
}

static inline int64_t llb_get_i64_le(const uint8_t* p) {
  uint64_t u = oecp2_get_u64_le(p);
  int64_t v = 0;
  memcpy(&v, &u, sizeof(v));
  return v;
}

// ============================================================================
// 2. Proof Witness OECP-2 Wire Constants & Status Codes
// ============================================================================

#define OECP2_OP_PROOF_WITNESS      11u
#define LLB_EV_EVENT_WIRE_BYTES     40u
#define LLB_PWIT_FIXED_WIRE_BYTES  168u /* 32 hdr + 32 goal + 32 world + 32 checker + 40 ev */
#define LLB_PWIT_BODY_WIRE_BYTES    48u
#define LLB_PWIT_SEAL_WIRE_BYTES    16u
#define LLB_PWIT_CERT_WIRE_BYTES    64u /* 48 B witness body + 16 B SHA-256 seal128 */
#define LLB_PWIT_DEFAULT_WIRE_BYTES 232u /* 168 + 64 = 232 B exact (Astra Round 2 §14) */
#define LLB_PWIT_MAX_PAYLOAD_BYTES 512u

typedef enum {
  LLB_PDAG_OK                 =   0,
  LLB_PDAG_ERR_ARG            =  -1,
  LLB_PDAG_ERR_CAPACITY       =  -2,
  LLB_PDAG_ERR_CYCLE          =  -3,
  LLB_PDAG_ERR_NOT_FOUND      =  -4,
  LLB_PDAG_ERR_BAD_HEADER     =  -5,
  LLB_PDAG_ERR_GOAL_CID       =  -6,
  LLB_PDAG_ERR_WORLD_CID      =  -7,
  LLB_PDAG_ERR_CHECKER_CID    =  -8,
  LLB_PDAG_ERR_BAD_EVENT      =  -9,
  LLB_PDAG_ERR_INTEGRITY      = -10,
  LLB_PDAG_ERR_CHECK_FAILED   = -11,
  LLB_PDAG_ERR_IO             = -12,
  LLB_PDAG_ERR_OVERFLOW       = -13,
  LLB_PDAG_ERR_PROBLEM_CID    = -14
} LlbPdagStatus;

typedef enum {
  LLB_CHK_ERR_OVERFLOW = -1,
  LLB_CHK_REJECT       =  0,
  LLB_CHK_OK           =  1
} LlbChkResult;

typedef enum {
  LLB_PDAG_COST_OPTIMAL         = 0,
  LLB_PDAG_COST_INFEASIBLE      = 1,
  LLB_PDAG_COST_BOUND_EXHAUSTED = 2
} LlbPdagCostStatus;

typedef enum {
  LLB_CHK_NONE                   = 0u,
  LLB_CHK_RECURRENCE_CERT        = 1u,
  LLB_CHK_PATCH_BUILD_TEST       = 2u,
  LLB_CHK_COUNTEREXAMPLE_REFUTE  = 3u,
  LLB_CHK_NETWORK_CORRECT        = 4u,
  LLB_CHK_NETWORK_COUNTEREXAMPLE = 5u
} LlbCheckerKind;

typedef enum {
  LLB_GOAL_OPEN       = 0u,
  LLB_GOAL_DISCHARGED = 1u,
  LLB_GOAL_REFUTED    = 2u
} LlbGoalStatus;

// Canonical 40-byte OECP-2 LlbEvidenceEvent wire encoder/decoder (matching host/llb_oecp2.h:2254)
static inline void llb_ev_event_wire_encode(const LlbEvidenceEvent* ev,
                                            uint8_t out[LLB_EV_EVENT_WIRE_BYTES]) {
  oecp2_put_u64_le(out + 0u,  ev->claim_id);
  oecp2_put_u64_le(out + 8u,  ev->witness_id);
  oecp2_put_u64_le(out + 16u, ev->premise_mask);
  oecp2_put_u64_le(out + 24u, ev->world_id);
  oecp2_put_u32_le(out + 32u, ev->kind);
  oecp2_put_u32_le(out + 36u, ev->weight_q16 ? ev->weight_q16 : 65536u);
}

static inline void llb_ev_event_wire_decode(const uint8_t in[LLB_EV_EVENT_WIRE_BYTES],
                                            LlbEvidenceEvent* ev) {
  memset(ev, 0, sizeof(*ev));
  ev->claim_id     = oecp2_get_u64_le(in + 0u);
  ev->witness_id   = oecp2_get_u64_le(in + 8u);
  ev->premise_mask = oecp2_get_u64_le(in + 16u);
  ev->world_id     = oecp2_get_u64_le(in + 24u);
  ev->produced_at  = llb_ref_nil();
  ev->kind         = oecp2_get_u32_le(in + 32u);
  ev->weight_q16   = oecp2_get_u32_le(in + 36u);
}

// Compute canonical checker_cid from checker kind & schema version
static inline void llb_checker_compute_cid(uint32_t checker_kind, uint32_t schema_version,
                                           LlbCid* out_cid) {
  const char* tag = "unknown";
  switch ((LlbCheckerKind)checker_kind) {
    case LLB_CHK_RECURRENCE_CERT:        tag = "llb.chk.recurrence_cert.v1";        break;
    case LLB_CHK_PATCH_BUILD_TEST:       tag = "llb.chk.patch_build_test.v1";       break;
    case LLB_CHK_COUNTEREXAMPLE_REFUTE:  tag = "llb.chk.counterexample_refute.v1";  break;
    case LLB_CHK_NETWORK_CORRECT:        tag = "llb.chk.network_correct.v1";        break;
    case LLB_CHK_NETWORK_COUNTEREXAMPLE: tag = "llb.chk.network_counterexample.v1"; break;
    default: break;
  }
  size_t tlen = strlen(tag);
  uint8_t buf[8u + 64u];
  if (tlen > 64u) tlen = 64u;
  oecp2_put_u32_le(buf + 0u, checker_kind);
  oecp2_put_u32_le(buf + 4u, schema_version);
  memcpy(buf + 8u, tag, tlen);
  llb_cid_from_domain("oecp2.proof_checker.v1", buf, 8u + tlen, out_cid);
}

static inline void llb_world_compute_cid(const void* world_bytes, size_t world_len,
                                         LlbCid* out_cid) {
  llb_cid_from_domain("oecp2.world_snapshot.v1", world_bytes, world_len, out_cid);
}

// ============================================================================
// 3. Canonical 168 + n Byte (232 B) Transferable Proof Witness Envelope
// ============================================================================

typedef struct {
  Oecp2Header      hdr;
  LlbCid           goal_cid;
  LlbCid           world_cid;
  LlbCid           checker_cid;
  LlbEvidenceEvent ev;
  uint32_t         payload_len;
  uint8_t          witness_payload[LLB_PWIT_MAX_PAYLOAD_BYTES];
} LlbProofWitnessEnvelope;

// Computes 128-bit domain-separated FIPS SHA-256 integrity seal binding wire[0..168+body_len-1]
static inline void llb_pwit_compute_seal128(const uint8_t* wire_prefix, size_t prefix_and_body_len,
                                            uint8_t out_seal16[LLB_PWIT_SEAL_WIRE_BYTES]) {
  static const uint8_t DOM[16] = {
    'L','L','B','-','P','W','I','T','-','S','E','A','L','-','v','1'
  };
  uint8_t digest[32];
  LlbSha256Ctx ctx;
  llb_sha256_init(&ctx);
  llb_sha256_update(&ctx, DOM, sizeof(DOM));
  llb_sha256_update(&ctx, wire_prefix, prefix_and_body_len);
  llb_sha256_final(&ctx, digest);
  memcpy(out_seal16, digest, LLB_PWIT_SEAL_WIRE_BYTES);
}

// Encodes envelope into canonical 168 + n wire format (for n = 64: appends seal128 into [216..231]).
static inline int llb_pwit_encode(const LlbProofWitnessEnvelope* env,
                                  uint8_t* out_wire, size_t out_cap, size_t* out_wire_len) {
  if (!env || !out_wire) return LLB_PDAG_ERR_ARG;
  if (env->payload_len < LLB_PWIT_SEAL_WIRE_BYTES ||
      env->payload_len > LLB_PWIT_MAX_PAYLOAD_BYTES) {
    return LLB_PDAG_ERR_ARG;
  }
  size_t total = (size_t)LLB_PWIT_FIXED_WIRE_BYTES + (size_t)env->payload_len;
  if (out_cap < total) return LLB_PDAG_ERR_CAPACITY;

  Oecp2Header h = env->hdr;
  h.magic         = OECP2_MAGIC;
  h.version       = OECP2_VERSION;
  h.opcode        = (uint16_t)OECP2_OP_PROOF_WITNESS;
  h.payload_bytes = (uint64_t)(total - OECP2_HEADER_WIRE_BYTES);

  oecp2_hdr_encode(&h, out_wire + 0u);
  memcpy(out_wire + 32u,  env->goal_cid.bytes,    32u);
  memcpy(out_wire + 64u,  env->world_cid.bytes,   32u);
  memcpy(out_wire + 96u,  env->checker_cid.bytes, 32u);
  llb_ev_event_wire_encode(&env->ev, out_wire + 128u);

  size_t body_len = (size_t)env->payload_len - LLB_PWIT_SEAL_WIRE_BYTES;
  if (body_len > 0u) {
    memcpy(out_wire + LLB_PWIT_FIXED_WIRE_BYTES, env->witness_payload, body_len);
  }
  llb_pwit_compute_seal128(out_wire, LLB_PWIT_FIXED_WIRE_BYTES + body_len,
                           out_wire + LLB_PWIT_FIXED_WIRE_BYTES + body_len);
  if (out_wire_len) *out_wire_len = total;
  return LLB_PDAG_OK;
}

// Re-seals an already serialized wire buffer after mutating fields [0..total-17] (for adversarial
// semantic tests that isolate Check(...) soundness from transport bit-corruption).
static inline int llb_pwit_reseal_wire(uint8_t* wire, size_t wire_len) {
  if (!wire || wire_len < (size_t)LLB_PWIT_FIXED_WIRE_BYTES + LLB_PWIT_SEAL_WIRE_BYTES) {
    return LLB_PDAG_ERR_ARG;
  }
  size_t prefix_and_body = wire_len - LLB_PWIT_SEAL_WIRE_BYTES;
  llb_pwit_compute_seal128(wire, prefix_and_body, wire + prefix_and_body);
  return LLB_PDAG_OK;
}

// Decodes and cryptographically verifies wire framing + 128-bit SHA-256 envelope seal (fail-closed).
static inline int llb_pwit_decode(const uint8_t* wire, size_t wire_len,
                                  LlbProofWitnessEnvelope* out_env) {
  if (!wire || !out_env) return LLB_PDAG_ERR_ARG;
  if (wire_len < (size_t)LLB_PWIT_FIXED_WIRE_BYTES + LLB_PWIT_SEAL_WIRE_BYTES) {
    return LLB_PDAG_ERR_BAD_HEADER;
  }

  memset(out_env, 0, sizeof(*out_env));
  if (oecp2_hdr_decode(wire, &out_env->hdr) != 0) {
    return LLB_PDAG_ERR_BAD_HEADER;
  }
  if (out_env->hdr.opcode != (uint16_t)OECP2_OP_PROOF_WITNESS) {
    return LLB_PDAG_ERR_BAD_HEADER;
  }
  if (out_env->hdr.payload_bytes != (uint64_t)(wire_len - OECP2_HEADER_WIRE_BYTES)) {
    return LLB_PDAG_ERR_BAD_HEADER;
  }

  size_t pay_len = wire_len - LLB_PWIT_FIXED_WIRE_BYTES;
  if (pay_len < LLB_PWIT_SEAL_WIRE_BYTES || pay_len > LLB_PWIT_MAX_PAYLOAD_BYTES) {
    return LLB_PDAG_ERR_BAD_HEADER;
  }

  memcpy(out_env->goal_cid.bytes,    wire + 32u, 32u);
  memcpy(out_env->world_cid.bytes,   wire + 64u, 32u);
  memcpy(out_env->checker_cid.bytes, wire + 96u, 32u);
  llb_ev_event_wire_decode(wire + 128u, &out_env->ev);

  // Verify explicit non-default wire weight (canonical wire encoder always writes non-zero weight_q16)
  if (oecp2_get_u32_le(wire + 164u) == 0u) {
    return LLB_PDAG_ERR_BAD_EVENT;
  }
  if (!llb_ev_witness_valid(out_env->ev.witness_id)) {
    return LLB_PDAG_ERR_BAD_EVENT;
  }
  if (out_env->ev.kind != (uint32_t)LLB_EV_VERIFIED_SUPPORT &&
      out_env->ev.kind != (uint32_t)LLB_EV_MATH_REFUTATION) {
    return LLB_PDAG_ERR_BAD_EVENT;
  }

  // Constant-time 128-bit SHA-256 envelope integrity seal check across ALL envelope fields
  size_t body_len = pay_len - LLB_PWIT_SEAL_WIRE_BYTES;
  uint8_t expected_seal[LLB_PWIT_SEAL_WIRE_BYTES];
  llb_pwit_compute_seal128(wire, LLB_PWIT_FIXED_WIRE_BYTES + body_len, expected_seal);
  uint8_t diff = 0u;
  for (size_t i = 0u; i < LLB_PWIT_SEAL_WIRE_BYTES; i++) {
    diff |= (uint8_t)(expected_seal[i] ^ wire[LLB_PWIT_FIXED_WIRE_BYTES + body_len + i]);
  }
  if (diff != 0u) {
    return LLB_PDAG_ERR_INTEGRITY;
  }

  out_env->payload_len = (uint32_t)pay_len;
  memcpy(out_env->witness_payload, wire + LLB_PWIT_FIXED_WIRE_BYTES, pay_len);
  return LLB_PDAG_OK;
}

// Blocking AF_UNIX stream helpers for exact 232 B OECP-2 witness frames
static inline int llb_pwit_write_all(int fd, const uint8_t* buf, size_t len) {
  size_t sent = 0u;
  while (sent < len) {
    ssize_t n = write(fd, buf + sent, len - sent);
    if (n < 0) {
      if (errno == EINTR) continue;
      return LLB_PDAG_ERR_IO;
    }
    if (n == 0) return LLB_PDAG_ERR_IO;
    sent += (size_t)n;
  }
  return LLB_PDAG_OK;
}

static inline int llb_pwit_read_all(int fd, uint8_t* buf, size_t len) {
  size_t got = 0u;
  while (got < len) {
    ssize_t n = read(fd, buf + got, len - got);
    if (n < 0) {
      if (errno == EINTR) continue;
      return LLB_PDAG_ERR_IO;
    }
    if (n == 0) return LLB_PDAG_ERR_IO;
    got += (size_t)n;
  }
  return LLB_PDAG_OK;
}

static inline int llb_pwit_send_fd(int fd, const uint8_t* wire, size_t wire_len) {
  return llb_pwit_write_all(fd, wire, wire_len);
}

// Reads exact Oecp2Header (32 B) + hdr.payload_bytes from AF_UNIX stream without extra framing bytes!
static inline int llb_pwit_recv_fd(int fd, uint8_t* out_wire, size_t out_cap, size_t* out_len) {
  if (!out_wire || out_cap < LLB_PWIT_FIXED_WIRE_BYTES + LLB_PWIT_SEAL_WIRE_BYTES) {
    return LLB_PDAG_ERR_ARG;
  }
  int rc = llb_pwit_read_all(fd, out_wire, OECP2_HEADER_WIRE_BYTES);
  if (rc != LLB_PDAG_OK) return rc;

  Oecp2Header hdr;
  if (oecp2_hdr_decode(out_wire, &hdr) != 0 ||
      hdr.opcode != (uint16_t)OECP2_OP_PROOF_WITNESS) {
    return LLB_PDAG_ERR_BAD_HEADER;
  }
  size_t total = (size_t)OECP2_HEADER_WIRE_BYTES + (size_t)hdr.payload_bytes;
  if (hdr.payload_bytes > (uint64_t)(out_cap - OECP2_HEADER_WIRE_BYTES)) {
    return LLB_PDAG_ERR_CAPACITY;
  }
  rc = llb_pwit_read_all(fd, out_wire + OECP2_HEADER_WIRE_BYTES, (size_t)hdr.payload_bytes);
  if (rc != LLB_PDAG_OK) return rc;
  if (out_len) *out_len = total;
  return LLB_PDAG_OK;
}

// ============================================================================
// 4. Three Independent Deterministic Obligation Checkers (Check(...) == 1)
// ============================================================================

// ---- UB-Free Checked 128-Bit Signed Arithmetic Helpers (Astra Round 3A §5.2) ----
#ifdef __SIZEOF_INT128__
#define LLB_I128_POS_MAX_U (((llb_u128_t)1u << 127) - (llb_u128_t)1u)
#define LLB_I128_NEG_MIN_U ((llb_u128_t)1u << 127)

static inline llb_u128_t llb_i128_abs_u(llb_i128_t x, int* out_neg) {
  llb_u128_t ux = (llb_u128_t)x;
  if (x < 0) {
    *out_neg = 1;
    return (~ux) + (llb_u128_t)1u;
  }
  *out_neg = 0;
  return ux;
}

static inline int llb_u128_to_i128_checked(llb_u128_t mag, int neg, llb_i128_t* out) {
  if (mag == 0u) {
    *out = 0;
    return 1;
  }
  if (!neg) {
    if (mag > LLB_I128_POS_MAX_U) return 0;
    *out = (llb_i128_t)mag;
    return 1;
  }
  if (mag > LLB_I128_NEG_MIN_U) return 0;
  if (mag == LLB_I128_NEG_MIN_U) {
    *out = -(llb_i128_t)LLB_I128_POS_MAX_U - (llb_i128_t)1;
    return 1;
  }
  *out = -(llb_i128_t)mag;
  return 1;
}

static inline int llb_i128_checked_add(llb_i128_t a, llb_i128_t b, llb_i128_t* out) {
  int na = 0, nb = 0;
  llb_u128_t ma = llb_i128_abs_u(a, &na);
  llb_u128_t mb = llb_i128_abs_u(b, &nb);
  if (na == nb) {
    if (ma > (~(llb_u128_t)0u) - mb) return 0;
    return llb_u128_to_i128_checked(ma + mb, na, out);
  }
  if (ma >= mb) return llb_u128_to_i128_checked(ma - mb, na, out);
  return llb_u128_to_i128_checked(mb - ma, nb, out);
}

static inline int llb_i128_checked_mul(llb_i128_t a, llb_i128_t b, llb_i128_t* out) {
  int na = 0, nb = 0;
  llb_u128_t ma = llb_i128_abs_u(a, &na);
  llb_u128_t mb = llb_i128_abs_u(b, &nb);
  if (ma == 0u || mb == 0u) {
    *out = 0;
    return 1;
  }
  uint64_t a_lo = (uint64_t)ma, a_hi = (uint64_t)(ma >> 64);
  uint64_t b_lo = (uint64_t)mb, b_hi = (uint64_t)(mb >> 64);
  if (a_hi != 0ULL && b_hi != 0ULL) return 0;

  llb_u128_t p_lo   = (llb_u128_t)a_lo * (llb_u128_t)b_lo;
  llb_u128_t cross1 = (llb_u128_t)a_hi * (llb_u128_t)b_lo;
  llb_u128_t cross2 = (llb_u128_t)a_lo * (llb_u128_t)b_hi;
  if ((cross1 >> 64) != 0u || (cross2 >> 64) != 0u) return 0;
  llb_u128_t cross = cross1 + cross2;
  if ((cross >> 64) != 0u) return 0;

  llb_u128_t hi_shifted = cross << 64;
  if (p_lo > (~(llb_u128_t)0u) - hi_shifted) return 0;
  return llb_u128_to_i128_checked(p_lo + hi_shifted, na ^ nb, out);
}
#else
static inline int llb_i128_checked_add(llb_i128_t a, llb_i128_t b, llb_i128_t* out) {
  if ((b > 0 && a > INT64_MAX - b) || (b < 0 && a < INT64_MIN - b)) return 0;
  *out = a + b;
  return 1;
}
static inline int llb_i128_checked_mul(llb_i128_t a, llb_i128_t b, llb_i128_t* out) {
  if (a == 0 || b == 0) { *out = 0; return 1; }
  if (a == -1 && b == INT64_MIN) return 0;
  if (b == -1 && a == INT64_MIN) return 0;
  if (a > 0) {
    if (b > 0 && a > INT64_MAX / b) return 0;
    if (b < 0 && b < INT64_MIN / a) return 0;
  } else {
    if (b > 0 && a < INT64_MIN / b) return 0;
    if (b < 0 && a < INT64_MAX / b) return 0;
  }
  *out = a * b;
  return 1;
}
#endif

// ---- Checker 1: Coupled Nonlinear Modular Recurrence & Symmetric Invariant Checker ----
// Formal specification: find strictly ordered 6-tuple (x_0 < x_1 < x_2 < x_3 < x_4 < x_5)
// in [1, modulus) satisfying:
//   (1) sum_{i=0}^5 x_i      == target_sum
//   (2) sum_{i=0}^5 x_i^2    == target_sum_sq
//   (3) prod_{i=0}^5 x_i     == target_prod
//   (4) r_0 = seed_a; r_{t+1} = (mul_b * r_t^2 + mul_c * x_{t mod 6} + (t + 1)) mod modulus
//       for t = 0..n_steps-1, with ev.claim_id == (uint64_t)(r_{n_steps} % 1000).
// Self-assertion ("print(840)" / guessed claim_id without the constructive 6-tuple) ALWAYS fails!
typedef struct {
  LlbCid   problem_cid;
  int64_t  modulus;
  int64_t  seed_a;
  int64_t  mul_b;
  int64_t  mul_c;
  int64_t  target_sum;
  int64_t  target_sum_sq;
  int64_t  target_prod;
  uint32_t n_steps;
} LlbRecurrenceGoalSpec;

static inline void llb_recurrence_goal_compute_cid(const LlbRecurrenceGoalSpec* s,
                                                   LlbCid* out_goal_cid) {
  uint8_t buf[92];
  memcpy(buf + 0u, s->problem_cid.bytes, 32u);
  llb_put_i64_le(buf + 32u, s->modulus);
  llb_put_i64_le(buf + 40u, s->seed_a);
  llb_put_i64_le(buf + 48u, s->mul_b);
  llb_put_i64_le(buf + 56u, s->mul_c);
  llb_put_i64_le(buf + 64u, s->target_sum);
  llb_put_i64_le(buf + 72u, s->target_sum_sq);
  llb_put_i64_le(buf + 80u, s->target_prod);
  oecp2_put_u32_le(buf + 88u, s->n_steps);
  llb_cid_from_domain("oecp2.proof_goal.recurrence.v2", buf, sizeof(buf), out_goal_cid);
}

static inline int llb_recurrence_eval_terminal_claim_checked(const LlbRecurrenceGoalSpec* s,
                                                             const int64_t x[6],
                                                             uint64_t* out_claim) {
  if (!s || !x || !out_claim || s->modulus <= 1000) return LLB_CHK_REJECT;
  llb_i128_t mod = (llb_i128_t)s->modulus;
  llb_i128_t r   = ((llb_i128_t)s->seed_a % mod + mod) % mod;
  for (uint32_t t = 0u; t < s->n_steps; t++) {
    llb_i128_t r_sq = 0, b_term = 0, c_term = 0, acc = 0;
    if (!llb_i128_checked_mul(r, r, &r_sq)) return LLB_CHK_ERR_OVERFLOW;
    llb_i128_t r2 = r_sq % mod;
    if (!llb_i128_checked_mul((llb_i128_t)s->mul_b, r2, &b_term)) return LLB_CHK_ERR_OVERFLOW;
    if (!llb_i128_checked_mul((llb_i128_t)s->mul_c, (llb_i128_t)x[t % 6u], &c_term)) {
      return LLB_CHK_ERR_OVERFLOW;
    }
    if (!llb_i128_checked_add(b_term, c_term, &acc)) return LLB_CHK_ERR_OVERFLOW;
    if (!llb_i128_checked_add(acc, (llb_i128_t)(t + 1u), &acc)) return LLB_CHK_ERR_OVERFLOW;
    llb_i128_t term = acc % mod;
    if (term < 0) term += mod;
    r = term;
  }
  *out_claim = (uint64_t)((int64_t)r % 1000);
  return LLB_CHK_OK;
}

static inline uint64_t llb_recurrence_eval_terminal_claim(const LlbRecurrenceGoalSpec* s,
                                                          const int64_t x[6]) {
  uint64_t out = 0ULL;
  if (llb_recurrence_eval_terminal_claim_checked(s, x, &out) != (int)LLB_CHK_OK) return UINT64_MAX;
  return out;
}

static inline void llb_recurrence_pack_witness_body(const int64_t x[6],
                                                    uint8_t out_body[LLB_PWIT_BODY_WIRE_BYTES]) {
  for (unsigned i = 0u; i < 6u; i++) {
    llb_put_i64_le(out_body + i * 8u, x[i]);
  }
}

static inline int llb_check_recurrence_cert(const LlbRecurrenceGoalSpec* s,
                                            uint64_t claimed_answer,
                                            uint32_t ev_kind,
                                            const uint8_t* witness_payload,
                                            uint32_t payload_len) {
  if (!s || !witness_payload || payload_len != LLB_PWIT_CERT_WIRE_BYTES) return LLB_CHK_REJECT;
  if (ev_kind != (uint32_t)LLB_EV_VERIFIED_SUPPORT) return LLB_CHK_REJECT;
  if (s->modulus <= 1000 || s->n_steps == 0u || s->n_steps > 100000u) return LLB_CHK_REJECT;

  int64_t x[6];
  llb_i128_t sum    = 0;
  llb_i128_t sum_sq = 0;
  llb_i128_t prod   = 1;
  for (unsigned i = 0u; i < 6u; i++) {
    x[i] = llb_get_i64_le(witness_payload + i * 8u);
    if (x[i] <= 0 || x[i] >= s->modulus) return LLB_CHK_REJECT;
    if (i > 0u && x[i] <= x[i - 1u]) return LLB_CHK_REJECT;
    llb_i128_t xi_sq = 0;
    if (!llb_i128_checked_add(sum, (llb_i128_t)x[i], &sum)) return LLB_CHK_ERR_OVERFLOW;
    if (!llb_i128_checked_mul((llb_i128_t)x[i], (llb_i128_t)x[i], &xi_sq)) return LLB_CHK_ERR_OVERFLOW;
    if (!llb_i128_checked_add(sum_sq, xi_sq, &sum_sq)) return LLB_CHK_ERR_OVERFLOW;
    if (!llb_i128_checked_mul(prod, (llb_i128_t)x[i], &prod)) return LLB_CHK_ERR_OVERFLOW;
  }
  if (sum != (llb_i128_t)s->target_sum) return LLB_CHK_REJECT;
  if (sum_sq != (llb_i128_t)s->target_sum_sq) return LLB_CHK_REJECT;
  if (prod != (llb_i128_t)s->target_prod) return LLB_CHK_REJECT;

  uint64_t terminal = 0ULL;
  int ev_rc = llb_recurrence_eval_terminal_claim_checked(s, x, &terminal);
  if (ev_rc != (int)LLB_CHK_OK) return ev_rc;
  return (terminal == claimed_answer) ? (int)LLB_CHK_OK : (int)LLB_CHK_REJECT;
}

// ---- Checker 2: Pinned-World AST/Delimiter + Native C11 Build-Test Checker ----
// Verifies a compact 48 B structured patch against an immutable pinned C11 world snapshot:
//   [0..1]   patch_offset (u16_le)
//   [2..3]   delete_len   (u16_le)
//   [4..5]   insert_len   (u16_le, 1..38)
//   [6..7]   old_crc16    (u16_le over world_src[patch_offset..patch_offset+delete_len-1])
//   [8..45]  insert_bytes (38 B, trailing [insert_len..37] strictly zero!)
//   [46..47] reserved_zero (u16_le == 0)
// Blocks edits outside editable_prefix_len (protecting the pinned main() oracle), blocks
// I/O / shell / preprocessor tokens (#, printf, puts, write, system, exec, fork, exit),
// checks C delimiter & quote balance, compiles with /usr/bin/cc -std=c11 -Wall -Wextra -Werror
// via fork()+execv() (zero shell!), runs the test binary, and requires CAND_ORACLE=<claim_id>.
typedef struct {
  const uint8_t* world_src;
  size_t         world_src_len;
  uint32_t       editable_prefix_len;
  uint32_t       test_suite_id;
  uint64_t       expected_oracle_claim; // Independent external expected value (Astra Round 3A §5.2)!
} LlbPatchBuildGoalSpec;

static inline uint16_t llb_crc16_ccitt(const uint8_t* data, size_t len) {
  uint16_t crc = 0xffffu;
  for (size_t i = 0u; i < len; i++) {
    crc ^= (uint16_t)((uint16_t)data[i] << 8);
    for (unsigned b = 0u; b < 8u; b++) {
      if ((crc & 0x8000u) != 0u) crc = (uint16_t)((uint16_t)(crc << 1) ^ 0x1021u);
      else                       crc = (uint16_t)(crc << 1);
    }
  }
  return crc;
}

static inline void llb_patch_goal_compute_cid(const LlbPatchBuildGoalSpec* s,
                                              LlbCid* out_goal_cid) {
  LlbCid wcid;
  llb_world_compute_cid(s->world_src, s->world_src_len, &wcid);
  uint8_t buf[48];
  memcpy(buf, wcid.bytes, 32u);
  oecp2_put_u32_le(buf + 32u, s->editable_prefix_len);
  oecp2_put_u32_le(buf + 36u, s->test_suite_id);
  oecp2_put_u64_le(buf + 40u, s->expected_oracle_claim);
  llb_cid_from_domain("oecp2.proof_goal.patch_build_test.v2", buf, sizeof(buf), out_goal_cid);
}

static inline int llb_patch_pack_witness_body(const LlbPatchBuildGoalSpec* s,
                                              uint16_t patch_offset,
                                              uint16_t delete_len,
                                              const char* replacement_c_snippet,
                                              uint8_t out_body[LLB_PWIT_BODY_WIRE_BYTES]) {
  if (!s || !s->world_src || !replacement_c_snippet || !out_body) return LLB_PDAG_ERR_ARG;
  size_t ins_len = strlen(replacement_c_snippet);
  if (ins_len == 0u || ins_len > 38u) return LLB_PDAG_ERR_ARG;
  if ((size_t)patch_offset + (size_t)delete_len > (size_t)s->editable_prefix_len ||
      (size_t)s->editable_prefix_len > s->world_src_len) {
    return LLB_PDAG_ERR_ARG;
  }
  uint16_t crc = llb_crc16_ccitt(s->world_src + patch_offset, (size_t)delete_len);
  memset(out_body, 0, LLB_PWIT_BODY_WIRE_BYTES);
  oecp2_put_u16_le(out_body + 0u, patch_offset);
  oecp2_put_u16_le(out_body + 2u, delete_len);
  oecp2_put_u16_le(out_body + 4u, (uint16_t)ins_len);
  oecp2_put_u16_le(out_body + 6u, crc);
  memcpy(out_body + 8u, replacement_c_snippet, ins_len);
  oecp2_put_u16_le(out_body + 46u, 0u);
  return LLB_PDAG_OK;
}

static inline int llb_chk_snippet_safe(const char* snip, size_t len) {
  static const char* FORBIDDEN[] = {
    "printf", "puts", "putchar", "fwrite", "write", "fprintf",
    "system", "popen", "exec", "fork", "exit", "_Exit", "abort", "asm", "fopen"
  };
  for (size_t i = 0u; i < len; i++) {
    unsigned char ch = (unsigned char)snip[i];
    if (ch == '#') return 0; // Disallow preprocessor directives
    if (!(ch == '\n' || ch == '\t' || (ch >= 0x20u && ch <= 0x7eu))) return 0;
  }
  for (size_t f = 0u; f < sizeof(FORBIDDEN) / sizeof(FORBIDDEN[0]); f++) {
    if (strstr(snip, FORBIDDEN[f]) != NULL) return 0;
  }
  return 1;
}

static inline int llb_chk_c_delimiter_balance(const uint8_t* src, size_t len) {
  char stack[256];
  size_t sp = 0u;
  int in_str = 0;
  int in_chr = 0;
  for (size_t i = 0u; i < len; i++) {
    char c = (char)src[i];
    if (in_str) {
      if (c == '\\' && i + 1u < len) { i++; continue; }
      if (c == '"') in_str = 0;
      continue;
    }
    if (in_chr) {
      if (c == '\\' && i + 1u < len) { i++; continue; }
      if (c == '\'') in_chr = 0;
      continue;
    }
    if (c == '/' && i + 1u < len && src[i + 1u] == '/') {
      while (i < len && src[i] != '\n') i++;
      continue;
    }
    if (c == '"')  { in_str = 1; continue; }
    if (c == '\'') { in_chr = 1; continue; }
    if (c == '(' || c == '{' || c == '[') {
      if (sp >= sizeof(stack)) return 0;
      stack[sp++] = c;
    } else if (c == ')' || c == '}' || c == ']') {
      if (sp == 0u) return 0;
      char open = stack[--sp];
      if ((c == ')' && open != '(') ||
          (c == '}' && open != '{') ||
          (c == ']' && open != '[')) {
        return 0;
      }
    }
  }
  return (sp == 0u && !in_str && !in_chr) ? 1 : 0;
}

static inline int llb_check_patch_build_test(const LlbPatchBuildGoalSpec* s,
                                             const LlbCid* env_world_cid,
                                             uint64_t claimed_answer,
                                             uint32_t ev_kind,
                                             const uint8_t* witness_payload,
                                             uint32_t payload_len) {
  if (!s || !s->world_src || !env_world_cid || !witness_payload) return 0;
  if (payload_len != LLB_PWIT_CERT_WIRE_BYTES) return 0;
  if (ev_kind != (uint32_t)LLB_EV_VERIFIED_SUPPORT) return 0;
  if (claimed_answer != s->expected_oracle_claim) return 0;
  if ((size_t)s->editable_prefix_len > s->world_src_len) return 0;

  // Verify pinned world CID directly against immutable base source bytes
  LlbCid actual_wcid;
  llb_world_compute_cid(s->world_src, s->world_src_len, &actual_wcid);
  if (!llb_cid_eq(&actual_wcid, env_world_cid)) return 0;

  uint16_t patch_off = oecp2_get_u16_le(witness_payload + 0u);
  uint16_t del_len   = oecp2_get_u16_le(witness_payload + 2u);
  uint16_t ins_len   = oecp2_get_u16_le(witness_payload + 4u);
  uint16_t old_crc   = oecp2_get_u16_le(witness_payload + 6u);
  uint16_t rsv_zero  = oecp2_get_u16_le(witness_payload + 46u);

  if (rsv_zero != 0u || ins_len == 0u || ins_len > 38u) return 0;
  if ((size_t)patch_off + (size_t)del_len > (size_t)s->editable_prefix_len) return 0;

  // Canonical zero-padding check on unused snippet bytes [ins_len..37]
  for (uint16_t k = ins_len; k < 38u; k++) {
    if (witness_payload[8u + k] != 0u) return 0;
  }

  char snip[39];
  memcpy(snip, witness_payload + 8u, (size_t)ins_len);
  snip[ins_len] = '\0';
  if (!llb_chk_snippet_safe(snip, (size_t)ins_len)) return 0;

  uint16_t actual_crc = llb_crc16_ccitt(s->world_src + patch_off, (size_t)del_len);
  if (actual_crc != old_crc) return 0;

  size_t patched_len = s->world_src_len - (size_t)del_len + (size_t)ins_len;
  uint8_t* patched = (uint8_t*)malloc(patched_len + 1u);
  if (!patched) return 0;

  memcpy(patched, s->world_src, (size_t)patch_off);
  memcpy(patched + patch_off, snip, (size_t)ins_len);
  memcpy(patched + patch_off + ins_len,
         s->world_src + patch_off + del_len,
         s->world_src_len - ((size_t)patch_off + (size_t)del_len));
  patched[patched_len] = 0u;

  if (!llb_chk_c_delimiter_balance(patched, patched_len)) {
    free(patched);
    return 0;
  }

  char tmp_dir[] = "/tmp/llb_pwit_chk_XXXXXX";
  if (!mkdtemp(tmp_dir)) {
    free(patched);
    return 0;
  }

  char src_path[128];
  char bin_path[128];
  (void)snprintf(src_path, sizeof(src_path), "%s/cand.c", tmp_dir);
  (void)snprintf(bin_path, sizeof(bin_path), "%s/cand_bin", tmp_dir);

  int src_fd = open(src_path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
  if (src_fd < 0 || llb_pwit_write_all(src_fd, patched, patched_len) != LLB_PDAG_OK) {
    if (src_fd >= 0) (void)close(src_fd);
    (void)unlink(src_path);
    (void)rmdir(tmp_dir);
    free(patched);
    return 0;
  }
  (void)close(src_fd);
  free(patched);

  // Compile patched source with /usr/bin/cc via fork+execv (no shell!)
  pid_t cpid = fork();
  if (cpid < 0) {
    (void)unlink(src_path);
    (void)rmdir(tmp_dir);
    return 0;
  }
  if (cpid == 0) {
    int devnull = open("/dev/null", O_RDWR);
    if (devnull >= 0) {
      (void)dup2(devnull, STDOUT_FILENO);
      (void)dup2(devnull, STDERR_FILENO);
      if (devnull > STDERR_FILENO) (void)close(devnull);
    }
    char* const argv_cc[] = {
      (char*)"/usr/bin/cc", (char*)"-std=c11", (char*)"-O1",
      (char*)"-Wall", (char*)"-Wextra", (char*)"-Werror",
      src_path, (char*)"-o", bin_path, NULL
    };
    execv("/usr/bin/cc", argv_cc);
    _exit(127);
  }

  int cstatus = 0;
  if (waitpid(cpid, &cstatus, 0) < 0 || !WIFEXITED(cstatus) || WEXITSTATUS(cstatus) != 0) {
    (void)unlink(src_path);
    (void)unlink(bin_path);
    (void)rmdir(tmp_dir);
    return 0;
  }

  // Execute deterministic test oracle binary via fork+execv + stdout pipe
  int pfd[2] = { -1, -1 };
  if (pipe(pfd) != 0) {
    (void)unlink(src_path);
    (void)unlink(bin_path);
    (void)rmdir(tmp_dir);
    return 0;
  }

  pid_t rpid = fork();
  if (rpid < 0) {
    (void)close(pfd[0]);
    (void)close(pfd[1]);
    (void)unlink(src_path);
    (void)unlink(bin_path);
    (void)rmdir(tmp_dir);
    return 0;
  }
  if (rpid == 0) {
    (void)close(pfd[0]);
    (void)dup2(pfd[1], STDOUT_FILENO);
    int devnull = open("/dev/null", O_WRONLY);
    if (devnull >= 0) {
      (void)dup2(devnull, STDERR_FILENO);
      if (devnull > STDERR_FILENO) (void)close(devnull);
    }
    (void)close(pfd[1]);
    char* const argv_run[] = { bin_path, NULL };
    execv(bin_path, argv_run);
    _exit(127);
  }

  (void)close(pfd[1]);
  char out_buf[64];
  memset(out_buf, 0, sizeof(out_buf));
  size_t tot_rd = 0u;
  while (tot_rd + 1u < sizeof(out_buf)) {
    ssize_t n = read(pfd[0], out_buf + tot_rd, sizeof(out_buf) - 1u - tot_rd);
    if (n < 0) {
      if (errno == EINTR) continue;
      break;
    }
    if (n == 0) break;
    tot_rd += (size_t)n;
  }
  (void)close(pfd[0]);

  int rstatus = 0;
  int ok = 0;
  if (waitpid(rpid, &rstatus, 0) >= 0 && WIFEXITED(rstatus) && WEXITSTATUS(rstatus) == 0) {
    const char* pfx = "CAND_ORACLE=";
    size_t pfx_len = strlen(pfx);
    if (strncmp(out_buf, pfx, pfx_len) == 0) {
      char* endp = NULL;
      unsigned long long parsed = strtoull(out_buf + pfx_len, &endp, 10);
      if (endp && (*endp == '\n' || *endp == '\0') &&
          (uint64_t)parsed == s->expected_oracle_claim &&
          claimed_answer == s->expected_oracle_claim) {
        ok = 1;
      }
    }
  }

  (void)unlink(src_path);
  (void)unlink(bin_path);
  (void)rmdir(tmp_dir);
  return ok;
}

// ---- Checker 3: Exact Algebraic Substitution / Counterexample Refutation Checker ----
// Formal universal conjecture claim `target_claim_id`:
//   For all (u, v, w) in [dom_min, dom_max]^3:
//     P(u, v, w) == Q(u, v, w)
// where:
//   P(u, v, w) = c_u3 * u^3 + c_v3 * v^3 + c_w3 * w^3 + c_uvw * u * v * w + c_const_p
//   Q(u, v, w) = d_u2v * u^2 * v + d_vw2 * v * w^2 + d_lin * (u + v + w) + d_const_q
// Witness body (48 B):
//   [0..7]   u (i64_le)
//   [8..15]  v (i64_le)
//   [16..23] w (i64_le)
//   [24..31] lhs_eval (i64_le) == P(u, v, w)
//   [32..39] rhs_eval (i64_le) == Q(u, v, w)
//   [40..47] target_claim_id (u64_le)
// Check(...) == 1 iff ev.kind == LLB_EV_MATH_REFUTATION, (u,v,w) in [dom_min, dom_max]^3,
// lhs_eval == P(u,v,w), rhs_eval == Q(u,v,w), AND P(u,v,w) != Q(u,v,w)!
typedef struct {
  int64_t  dom_min;
  int64_t  dom_max;
  int64_t  c_u3;
  int64_t  c_v3;
  int64_t  c_w3;
  int64_t  c_uvw;
  int64_t  c_const_p;
  int64_t  d_u2v;
  int64_t  d_vw2;
  int64_t  d_lin;
  int64_t  d_const_q;
  uint64_t target_claim_id;
} LlbCounterexampleGoalSpec;

static inline void llb_counterexample_goal_compute_cid(const LlbCounterexampleGoalSpec* s,
                                                       LlbCid* out_goal_cid) {
  uint8_t buf[96];
  llb_put_i64_le(buf + 0u,  s->dom_min);
  llb_put_i64_le(buf + 8u,  s->dom_max);
  llb_put_i64_le(buf + 16u, s->c_u3);
  llb_put_i64_le(buf + 24u, s->c_v3);
  llb_put_i64_le(buf + 32u, s->c_w3);
  llb_put_i64_le(buf + 40u, s->c_uvw);
  llb_put_i64_le(buf + 48u, s->c_const_p);
  llb_put_i64_le(buf + 56u, s->d_u2v);
  llb_put_i64_le(buf + 64u, s->d_vw2);
  llb_put_i64_le(buf + 72u, s->d_lin);
  llb_put_i64_le(buf + 80u, s->d_const_q);
  oecp2_put_u64_le(buf + 88u, s->target_claim_id);
  llb_cid_from_domain("oecp2.proof_goal.counterexample.v1", buf, sizeof(buf), out_goal_cid);
}

static inline int llb_i128_checked_cube_term(int64_t coeff, int64_t base, llb_i128_t* out_term) {
  llb_i128_t b2 = 0, b3 = 0;
  if (!llb_i128_checked_mul((llb_i128_t)base, (llb_i128_t)base, &b2)) return 0;
  if (!llb_i128_checked_mul(b2, (llb_i128_t)base, &b3)) return 0;
  return llb_i128_checked_mul((llb_i128_t)coeff, b3, out_term);
}

static inline int llb_counterexample_eval_pq(const LlbCounterexampleGoalSpec* s,
                                             int64_t u, int64_t v, int64_t w,
                                             int64_t* out_p, int64_t* out_q) {
  llb_i128_t tu3 = 0, tv3 = 0, tw3 = 0, uv = 0, uvw = 0, tuvw = 0, p = 0;
  if (!llb_i128_checked_cube_term(s->c_u3, u, &tu3)) return (int)LLB_CHK_ERR_OVERFLOW;
  if (!llb_i128_checked_cube_term(s->c_v3, v, &tv3)) return (int)LLB_CHK_ERR_OVERFLOW;
  if (!llb_i128_checked_cube_term(s->c_w3, w, &tw3)) return (int)LLB_CHK_ERR_OVERFLOW;
  if (!llb_i128_checked_mul((llb_i128_t)u, (llb_i128_t)v, &uv)) return (int)LLB_CHK_ERR_OVERFLOW;
  if (!llb_i128_checked_mul(uv, (llb_i128_t)w, &uvw)) return (int)LLB_CHK_ERR_OVERFLOW;
  if (!llb_i128_checked_mul((llb_i128_t)s->c_uvw, uvw, &tuvw)) return (int)LLB_CHK_ERR_OVERFLOW;

  if (!llb_i128_checked_add(tu3, tv3, &p)) return (int)LLB_CHK_ERR_OVERFLOW;
  if (!llb_i128_checked_add(p, tw3, &p)) return (int)LLB_CHK_ERR_OVERFLOW;
  if (!llb_i128_checked_add(p, tuvw, &p)) return (int)LLB_CHK_ERR_OVERFLOW;
  if (!llb_i128_checked_add(p, (llb_i128_t)s->c_const_p, &p)) return (int)LLB_CHK_ERR_OVERFLOW;

  llb_i128_t u2 = 0, u2v = 0, tu2v = 0, w2 = 0, vw2 = 0, tvw2 = 0, lin_s = 0, tlin = 0, q = 0;
  if (!llb_i128_checked_mul((llb_i128_t)u, (llb_i128_t)u, &u2)) return (int)LLB_CHK_ERR_OVERFLOW;
  if (!llb_i128_checked_mul(u2, (llb_i128_t)v, &u2v)) return (int)LLB_CHK_ERR_OVERFLOW;
  if (!llb_i128_checked_mul((llb_i128_t)s->d_u2v, u2v, &tu2v)) return (int)LLB_CHK_ERR_OVERFLOW;

  if (!llb_i128_checked_mul((llb_i128_t)w, (llb_i128_t)w, &w2)) return (int)LLB_CHK_ERR_OVERFLOW;
  if (!llb_i128_checked_mul((llb_i128_t)v, w2, &vw2)) return (int)LLB_CHK_ERR_OVERFLOW;
  if (!llb_i128_checked_mul((llb_i128_t)s->d_vw2, vw2, &tvw2)) return (int)LLB_CHK_ERR_OVERFLOW;

  if (!llb_i128_checked_add((llb_i128_t)u, (llb_i128_t)v, &lin_s)) return (int)LLB_CHK_ERR_OVERFLOW;
  if (!llb_i128_checked_add(lin_s, (llb_i128_t)w, &lin_s)) return (int)LLB_CHK_ERR_OVERFLOW;
  if (!llb_i128_checked_mul((llb_i128_t)s->d_lin, lin_s, &tlin)) return (int)LLB_CHK_ERR_OVERFLOW;

  if (!llb_i128_checked_add(tu2v, tvw2, &q)) return (int)LLB_CHK_ERR_OVERFLOW;
  if (!llb_i128_checked_add(q, tlin, &q)) return (int)LLB_CHK_ERR_OVERFLOW;
  if (!llb_i128_checked_add(q, (llb_i128_t)s->d_const_q, &q)) return (int)LLB_CHK_ERR_OVERFLOW;

  if (p < (llb_i128_t)INT64_MIN || p > (llb_i128_t)INT64_MAX) return (int)LLB_CHK_ERR_OVERFLOW;
  if (q < (llb_i128_t)INT64_MIN || q > (llb_i128_t)INT64_MAX) return (int)LLB_CHK_ERR_OVERFLOW;
  *out_p = (int64_t)p;
  *out_q = (int64_t)q;
  return (int)LLB_CHK_OK;
}

static inline int llb_counterexample_pack_witness_body(const LlbCounterexampleGoalSpec* s,
                                                       int64_t u, int64_t v, int64_t w,
                                                       uint8_t out_body[LLB_PWIT_BODY_WIRE_BYTES]) {
  int64_t p = 0, q = 0;
  if (!s || !out_body || llb_counterexample_eval_pq(s, u, v, w, &p, &q) != (int)LLB_CHK_OK) {
    return LLB_PDAG_ERR_ARG;
  }
  llb_put_i64_le(out_body + 0u,  u);
  llb_put_i64_le(out_body + 8u,  v);
  llb_put_i64_le(out_body + 16u, w);
  llb_put_i64_le(out_body + 24u, p);
  llb_put_i64_le(out_body + 32u, q);
  oecp2_put_u64_le(out_body + 40u, s->target_claim_id);
  return LLB_PDAG_OK;
}

static inline int llb_check_counterexample_refute(const LlbCounterexampleGoalSpec* s,
                                                  uint64_t claimed_id,
                                                  uint32_t ev_kind,
                                                  const uint8_t* witness_payload,
                                                  uint32_t payload_len) {
  if (!s || !witness_payload || payload_len != LLB_PWIT_CERT_WIRE_BYTES) return (int)LLB_CHK_REJECT;
  if (ev_kind != (uint32_t)LLB_EV_MATH_REFUTATION) return (int)LLB_CHK_REJECT;
  if (claimed_id != s->target_claim_id) return (int)LLB_CHK_REJECT;

  int64_t  u       = llb_get_i64_le(witness_payload + 0u);
  int64_t  v       = llb_get_i64_le(witness_payload + 8u);
  int64_t  w       = llb_get_i64_le(witness_payload + 16u);
  int64_t  lhs_got = llb_get_i64_le(witness_payload + 24u);
  int64_t  rhs_got = llb_get_i64_le(witness_payload + 32u);
  uint64_t cid_got = oecp2_get_u64_le(witness_payload + 40u);

  if (cid_got != s->target_claim_id) return (int)LLB_CHK_REJECT;
  if (u < s->dom_min || u > s->dom_max) return (int)LLB_CHK_REJECT;
  if (v < s->dom_min || v > s->dom_max) return (int)LLB_CHK_REJECT;
  if (w < s->dom_min || w > s->dom_max) return (int)LLB_CHK_REJECT;

  int64_t p = 0, q = 0;
  int eval_rc = llb_counterexample_eval_pq(s, u, v, w, &p, &q);
  if (eval_rc != (int)LLB_CHK_OK) return eval_rc;
  if (lhs_got != p || rhs_got != q) return (int)LLB_CHK_REJECT;
  return (p != q) ? (int)LLB_CHK_OK : (int)LLB_CHK_REJECT;
}

// 4b. Comparator-Network 0-1 Checkers (4u = CORRECT, 5u = COUNTEREXAMPLE)
#define LLB_NET_MAX_WIDTH 12u
#define LLB_NET_MAX_COMPS 96u

typedef struct {
  LlbCid   problem_cid;
  uint16_t width, req_rank_mask, target_comps, max_comps;
  uint32_t family_id;
  uint16_t n_comps, reserved;
  uint8_t  comps_ij[LLB_NET_MAX_COMPS * 2u];
} LlbNetworkGoalSpec;

static inline int llb_network_candidate_compute_cid(
    uint16_t width, const uint8_t* comps_ij, uint16_t n_comps, LlbCid* out_cid) {
  static const char HEX[17] = "0123456789abcdef";
  if (!out_cid || width < 2u || width > LLB_NET_MAX_WIDTH || n_comps > LLB_NET_MAX_COMPS)
    return LLB_PDAG_ERR_ARG;
  if (n_comps > 0u && !comps_ij) return LLB_PDAG_ERR_ARG;
  char buf[8u + LLB_NET_MAX_COMPS * 2u];
  int hdr_len = snprintf(buf, 8u, "%u|", (unsigned)width);
  if (hdr_len <= 0 || hdr_len >= 8) return LLB_PDAG_ERR_ARG;
  size_t pos = (size_t)hdr_len;
  for (uint16_t k = 0u; k < n_comps; k++) {
    uint8_t i = comps_ij[(size_t)k * 2u], j = comps_ij[(size_t)k * 2u + 1u];
    if (i >= j || j >= width) return LLB_PDAG_ERR_ARG;
    buf[pos++] = HEX[i & 0x0fu];
    buf[pos++] = HEX[j & 0x0fu];
  }
  llb_cid_from_domain("llb.c6_arena.net.v1", buf, pos, out_cid);
  return LLB_PDAG_OK;
}

static inline void llb_network_goal_compute_cid(const LlbNetworkGoalSpec* s, LlbCid* out_goal_cid) {
  uint8_t buf[46u + LLB_NET_MAX_COMPS * 2u];
  uint16_t nc = (s->n_comps <= LLB_NET_MAX_COMPS) ? s->n_comps : (uint16_t)LLB_NET_MAX_COMPS;
  memcpy(buf, s->problem_cid.bytes, 32u);
  oecp2_put_u16_le(buf + 32u, s->width);
  oecp2_put_u16_le(buf + 34u, s->req_rank_mask);
  oecp2_put_u16_le(buf + 36u, s->target_comps);
  oecp2_put_u16_le(buf + 38u, s->max_comps);
  oecp2_put_u32_le(buf + 40u, s->family_id);
  oecp2_put_u16_le(buf + 44u, nc);
  if (nc > 0u) memcpy(buf + 46u, s->comps_ij, (size_t)nc * 2u);
  llb_cid_from_domain("oecp2.proof_goal.network.v2", buf, 46u + (size_t)nc * 2u, out_goal_cid);
}

static inline uint16_t llb_network_depth_c11(uint16_t width, const uint8_t* comps_ij, uint16_t n_comps) {
  uint16_t wd[LLB_NET_MAX_WIDTH] = {0}, max_d = 0u;
  (void)width;
  for (uint16_t k = 0u; k < n_comps; k++) {
    uint8_t i = comps_ij[(size_t)k * 2u], j = comps_ij[(size_t)k * 2u + 1u];
    uint16_t d = (uint16_t)((wd[i] >= wd[j] ? wd[i] : wd[j]) + 1u);
    wd[i] = wd[j] = d;
    if (d > max_d) max_d = d;
  }
  return max_d;
}

static inline void llb_network_eval_single_c11(
    uint16_t width, uint16_t req_rank_mask, const uint8_t* comps_ij, uint16_t n_comps,
    uint16_t input_mask, uint16_t* out_exp_mask, uint16_t* out_obs_mask) {
  uint16_t st = input_mask;
  for (uint16_t k = 0u; k < n_comps; k++) {
    uint8_t i = comps_ij[(size_t)k * 2u], j = comps_ij[(size_t)k * 2u + 1u];
    if (((st >> i) & 1u) > ((st >> j) & 1u)) st ^= (uint16_t)((1u << i) | (1u << j));
  }
  unsigned ones = 0u;
  for (uint16_t w = 0u; w < width; w++) ones += (unsigned)((input_mask >> w) & 1u);
  uint16_t exp_m = 0u, obs_m = 0u;
  for (uint16_t r = 0u; r < width; r++) {
    if (((req_rank_mask >> r) & 1u) == 0u) continue;
    if (r >= (uint16_t)(width - ones)) exp_m |= (uint16_t)(1u << r);
    if ((st >> r) & 1u) obs_m |= (uint16_t)(1u << r);
  }
  *out_exp_mask = exp_m;
  *out_obs_mask = obs_m;
}

static inline int llb_network_eval_bitparallel_c11(
    uint16_t width, uint16_t req_rank_mask, const uint8_t* comps_ij, uint16_t n_comps) {
  uint32_t total = 1u << width, n_words = (total + 63u) >> 6;
  uint64_t wires[LLB_NET_MAX_WIDTH][64], ref_r[LLB_NET_MAX_WIDTH][64];
  memset(wires, 0, sizeof(wires));
  memset(ref_r, 0, sizeof(ref_r));
  for (uint32_t m = 0u; m < total; m++) {
    uint32_t widx = m >> 6;
    uint64_t bit = 1ULL << (m & 63u);
    unsigned ones = 0u;
    for (uint16_t w = 0u; w < width; w++)
      if ((m >> w) & 1u) { wires[w][widx] |= bit; ones++; }
    for (uint16_t r = (uint16_t)(width - ones); r < width; r++) ref_r[r][widx] |= bit;
  }
  for (uint16_t k = 0u; k < n_comps; k++) {
    uint8_t i = comps_ij[(size_t)k * 2u], j = comps_ij[(size_t)k * 2u + 1u];
    for (uint32_t widx = 0u; widx < n_words; widx++) {
      uint64_t a = wires[i][widx], b = wires[j][widx];
      wires[i][widx] = a & b;
      wires[j][widx] = a | b;
    }
  }
  for (uint32_t widx = 0u; widx < n_words; widx++)
    for (uint16_t r = 0u; r < width; r++)
      if (((req_rank_mask >> r) & 1u) != 0u && (wires[r][widx] ^ ref_r[r][widx]) != 0ULL) return 0;
  return 1;
}

static inline void llb_network_pack_witness_body(
    const LlbCid* cand_cid, uint16_t inp_m, uint16_t exp_m, uint16_t obs_m,
    uint16_t req_m, uint16_t n_comps, uint16_t depth, uint32_t flags,
    uint8_t out_body[LLB_PWIT_BODY_WIRE_BYTES]) {
  memcpy(out_body, cand_cid->bytes, 32u);
  oecp2_put_u16_le(out_body + 32u, inp_m);
  oecp2_put_u16_le(out_body + 34u, exp_m);
  oecp2_put_u16_le(out_body + 36u, obs_m);
  oecp2_put_u16_le(out_body + 38u, req_m);
  oecp2_put_u16_le(out_body + 40u, n_comps);
  oecp2_put_u16_le(out_body + 42u, depth);
  oecp2_put_u32_le(out_body + 44u, flags);
}

static inline int llb_check_network_witness(
    const LlbNetworkGoalSpec* s, uint32_t checker_kind, uint64_t claimed_id,
    uint32_t ev_kind, const uint8_t* w, uint32_t payload_len) {
  if (!s || !w || payload_len != LLB_PWIT_CERT_WIRE_BYTES) return (int)LLB_CHK_REJECT;
  uint16_t max_c = (s->max_comps == 0u || s->max_comps > LLB_NET_MAX_COMPS) ? LLB_NET_MAX_COMPS : s->max_comps;
  if (s->width < 2u || s->width > LLB_NET_MAX_WIDTH || s->n_comps > max_c) return (int)LLB_CHK_REJECT;
  LlbCid cand_cid;
  if (llb_network_candidate_compute_cid(s->width, s->comps_ij, s->n_comps, &cand_cid) != LLB_PDAG_OK)
    return (int)LLB_CHK_REJECT;
  if (memcmp(w, cand_cid.bytes, 32u) != 0 || claimed_id != oecp2_get_u64_le(cand_cid.bytes))
    return (int)LLB_CHK_REJECT;
  uint16_t inp_m = oecp2_get_u16_le(w + 32u), exp_m = oecp2_get_u16_le(w + 34u),
           obs_m = oecp2_get_u16_le(w + 36u), req_m = oecp2_get_u16_le(w + 38u),
           n_c   = oecp2_get_u16_le(w + 40u), dep   = oecp2_get_u16_le(w + 42u);
  uint32_t flags = oecp2_get_u32_le(w + 44u);
  if (req_m != s->req_rank_mask || n_c != s->n_comps ||
      dep != llb_network_depth_c11(s->width, s->comps_ij, s->n_comps) ||
      flags != ((s->family_id << 8) | (uint32_t)s->width))
    return (int)LLB_CHK_REJECT;
  if (checker_kind == (uint32_t)LLB_CHK_NETWORK_CORRECT) {
    if (ev_kind != (uint32_t)LLB_EV_VERIFIED_SUPPORT || inp_m || exp_m || obs_m) return (int)LLB_CHK_REJECT;
    return llb_network_eval_bitparallel_c11(s->width, s->req_rank_mask, s->comps_ij, s->n_comps)
             ? (int)LLB_CHK_OK : (int)LLB_CHK_REJECT;
  }
  if (checker_kind == (uint32_t)LLB_CHK_NETWORK_COUNTEREXAMPLE) {
    if (ev_kind != (uint32_t)LLB_EV_MATH_REFUTATION || (uint32_t)inp_m >= (1u << s->width))
      return (int)LLB_CHK_REJECT;
    uint16_t true_exp = 0u, true_obs = 0u;
    llb_network_eval_single_c11(s->width, s->req_rank_mask, s->comps_ij, s->n_comps,
                                inp_m, &true_exp, &true_obs);
    return (true_exp != true_obs && exp_m == true_exp && obs_m == true_obs)
             ? (int)LLB_CHK_OK : (int)LLB_CHK_REJECT;
  }
  return (int)LLB_CHK_REJECT;
}

// ============================================================================
// 5. Backward Proof Obligation DAG & O(|V|+|E|) Ready-Queue Propagator
// ============================================================================

#define LLB_PDAG_MAX_GOALS             64u
#define LLB_PDAG_MAX_RULES            128u
#define LLB_PDAG_MAX_PREMISES_PER_RULE  8u
#define LLB_PDAG_MAX_DEP_LINKS       1024u
#define LLB_PDAG_COST_INF             UINT64_MAX

#ifndef __cplusplus
_Static_assert(LLB_PDAG_MAX_GOALS <= 64u, "64-bit goal bitmask invariant requires MAX_GOALS <= 64");
#endif

typedef struct {
  uint32_t                  goal_id;
  LlbCid                    goal_cid;
  LlbCid                    world_cid;
  LlbCid                    checker_cid;
  uint64_t                  expected_world_id;
  uint32_t                  checker_kind;
  uint32_t                  status;            // LlbGoalStatus
  uint64_t                  discharged_claim;  // Winning verified claim_id when DISCHARGED
  uint32_t                  dep_head;          // Linked list head into dag->dep_links[]
  LlbRecurrenceGoalSpec     rec_spec;
  LlbPatchBuildGoalSpec     patch_spec;
  LlbCounterexampleGoalSpec cex_spec;
  LlbNetworkGoalSpec        net_spec;
  LlbEvidenceStore          evidence;          // Strictly partitioned by (goal_cid, world_cid)!
} LlbProofGoal;

typedef struct {
  uint32_t rule_id;
  uint32_t head_goal_id;
  uint32_t n_premises;
  uint32_t premises[LLB_PDAG_MAX_PREMISES_PER_RULE];
  uint64_t intrinsic_cost;
  uint32_t auto_discharge_head; // 1 => zero-search deductive rule discharges head when all premises discharged
  uint32_t open_premise_count;
  uint32_t refuted_premise_count;
} LlbProofRule;

typedef struct {
  uint32_t rule_id;
  uint32_t next;
} LlbPdagDepLink;

typedef struct {
  LlbProofGoal   goals[LLB_PDAG_MAX_GOALS];
  uint32_t       n_goals;

  LlbProofRule   rules[LLB_PDAG_MAX_RULES];
  uint32_t       n_rules;

  LlbPdagDepLink dep_links[LLB_PDAG_MAX_DEP_LINKS];
  uint32_t       n_dep_links;

  uint64_t       cached_tree_cost[LLB_PDAG_MAX_GOALS];
  uint32_t       best_rule_idx[LLB_PDAG_MAX_GOALS];

  // Ready queue for O(|V|+|E|) monotonic forward propagation
  uint32_t       ready_queue[LLB_PDAG_MAX_GOALS];
  uint32_t       rq_head;
  uint32_t       rq_tail;
  uint8_t        in_ready_queue[LLB_PDAG_MAX_GOALS];

  // Telemetry counters proving O(|V|+|E|) host ops and 0 GPU FLOPs
  uint64_t       total_edge_propagations;
  uint64_t       total_cost_relaxations;
  uint64_t       total_checked_accepts;
  uint64_t       total_checked_rejects;
} LlbProofDag;

static inline void llb_pdag_init(LlbProofDag* dag) {
  if (!dag) return;
  memset(dag, 0, sizeof(*dag));
  for (uint32_t i = 0u; i < LLB_PDAG_MAX_GOALS; i++) {
    dag->goals[i].dep_head   = UINT32_MAX;
    dag->cached_tree_cost[i] = LLB_PDAG_COST_INF;
    dag->best_rule_idx[i]    = UINT32_MAX;
  }
}

static inline uint64_t llb_pdag_cost_add(uint64_t a, uint64_t b) {
  if (a == LLB_PDAG_COST_INF || b == LLB_PDAG_COST_INF) return LLB_PDAG_COST_INF;
  if (a > (UINT64_MAX - 1ULL) - b) return UINT64_MAX - 1ULL;
  return a + b;
}

// Recomputes memoized Bellman derivation-tree cost C(g) in O(|V| + |E|) topological pass.
// Because llb_pdag_add_rule enforces strict acyclicity, <= n_goals relaxation passes
// (or 1 pass in topological order) converges deterministically in O(|V| + |E|).
static inline void llb_pdag_recompute_costs(LlbProofDag* dag) {
  if (!dag) return;

  // Compute topological order over premise -> head edges (Kahn's O(|V| + |E|) algorithm)
  uint8_t  resolved[LLB_PDAG_MAX_GOALS];
  uint32_t topo[LLB_PDAG_MAX_GOALS];
  uint32_t topo_len = 0u;

  memset(resolved, 0, sizeof(resolved));

  // Build strict node-level topological sort over edge u -> head(r) using adjacency masks
  uint64_t in_mask[LLB_PDAG_MAX_GOALS];
  memset(in_mask, 0, sizeof(in_mask));
  for (uint32_t r = 0u; r < dag->n_rules; r++) {
    uint32_t h  = dag->rules[r].head_goal_id;
    for (uint32_t j = 0u; j < dag->rules[r].n_premises; j++) {
      uint32_t u = dag->rules[r].premises[j];
      in_mask[h] |= (1ULL << u);
    }
  }

  uint32_t q[LLB_PDAG_MAX_GOALS];
  uint32_t qh = 0u, qt = 0u;
  for (uint32_t g = 0u; g < dag->n_goals; g++) {
    if (in_mask[g] == 0ULL) {
      q[qt++] = g;
      resolved[g] = 1u;
    }
  }
  while (qh < qt) {
    uint32_t u = q[qh++];
    topo[topo_len++] = u;
    uint32_t link = dag->goals[u].dep_head;
    while (link != UINT32_MAX) {
      uint32_t r = dag->dep_links[link].rule_id;
      uint32_t h = dag->rules[r].head_goal_id;
      in_mask[h] &= ~(1ULL << u);
      if (!resolved[h] && in_mask[h] == 0ULL) {
        resolved[h] = 1u;
        q[qt++] = h;
      }
      link = dag->dep_links[link].next;
    }
  }

  for (uint32_t g = 0u; g < dag->n_goals; g++) {
    dag->best_rule_idx[g] = UINT32_MAX;
    if (dag->goals[g].status == (uint32_t)LLB_GOAL_DISCHARGED) {
      dag->cached_tree_cost[g] = 0ULL;
    } else {
      dag->cached_tree_cost[g] = LLB_PDAG_COST_INF;
    }
  }

  // Bucket-process rules in topological order of head_goal_id: O(|V| + |E|)
  uint32_t head_first_rule[LLB_PDAG_MAX_GOALS];
  uint32_t rule_next_same_head[LLB_PDAG_MAX_RULES];
  for (uint32_t g = 0u; g < LLB_PDAG_MAX_GOALS; g++) head_first_rule[g] = UINT32_MAX;
  for (uint32_t r = 0u; r < LLB_PDAG_MAX_RULES; r++) rule_next_same_head[r] = UINT32_MAX;
  for (uint32_t r = 0u; r < dag->n_rules; r++) {
    uint32_t h = dag->rules[r].head_goal_id;
    rule_next_same_head[r] = head_first_rule[h];
    head_first_rule[h]     = r;
  }

  for (uint32_t ti = 0u; ti < topo_len; ti++) {
    uint32_t g = topo[ti];
    if (dag->goals[g].status != (uint32_t)LLB_GOAL_OPEN) continue;

    uint64_t best = LLB_PDAG_COST_INF;
    uint32_t best_r = UINT32_MAX;
    for (uint32_t r = head_first_rule[g]; r != UINT32_MAX; r = rule_next_same_head[r]) {
      const LlbProofRule* rl = &dag->rules[r];
      uint64_t c = rl->intrinsic_cost;
      for (uint32_t j = 0u; j < rl->n_premises; j++) {
        uint32_t u = rl->premises[j];
        c = llb_pdag_cost_add(c, dag->cached_tree_cost[u]);
        dag->total_cost_relaxations++;
      }
      if (c < best || (c == best && c != LLB_PDAG_COST_INF && r < best_r)) {
        best   = c;
        best_r = r;
      }
    }
    dag->cached_tree_cost[g] = best;
    dag->best_rule_idx[g]    = best_r;
  }
}

static inline uint64_t llb_pdag_tree_cost(const LlbProofDag* dag, uint32_t goal_id) {
  if (!dag || goal_id >= dag->n_goals) return LLB_PDAG_COST_INF;
  return dag->cached_tree_cost[goal_id];
}

// Recursive branch-and-bound helper for exact minimum deduplicated And-Or derivation DAG work:
// Resolves pending open goals so shared diamond lemmas are unioned into `pending_mask` via bit-OR
// and charged STRICTLY ONCE across all sibling branches!
// When `use_budget != 0` and `*budget_steps == 0` cuts off an unpruned feasible branch, sets
// `*out_exhausted = 1` so callers receive explicit `LLB_PDAG_COST_BOUND_EXHAUSTED` (Astra §5.1).
static inline void llb_pdag_bnb_shared_work(const LlbProofDag* dag,
                                            const uint32_t* head_first_rule,
                                            const uint32_t* rule_next_same_head,
                                            uint64_t pending_mask,
                                            uint64_t resolved_mask,
                                            uint64_t cur_cost,
                                            uint64_t* best_cost,
                                            int use_budget,
                                            uint32_t* budget_steps,
                                            int* out_exhausted) {
  if (cur_cost >= *best_cost) return;
  if (pending_mask == 0ULL) {
    *best_cost = cur_cost;
    return;
  }
  if (use_budget) {
    if (*budget_steps == 0u) {
      *out_exhausted = 1;
      return;
    }
    (*budget_steps)--;
  }

  // Pick highest-index pending goal (since goals/rules are DAG-ordered, picking an unresolved
  // open goal and marking it resolved guarantees termination in <= n_goals depth).
  uint32_t g = 0u;
  for (uint32_t i = dag->n_goals; i > 0u; i--) {
    uint32_t cand = i - 1u;
    if ((pending_mask & (1ULL << cand)) != 0ULL) {
      g = cand;
      break;
    }
  }

  uint64_t rem_pending = pending_mask & ~(1ULL << g);
  if (dag->goals[g].status == (uint32_t)LLB_GOAL_DISCHARGED) {
    llb_pdag_bnb_shared_work(dag, head_first_rule, rule_next_same_head,
                             rem_pending, resolved_mask | (1ULL << g),
                             cur_cost, best_cost, use_budget, budget_steps, out_exhausted);
    return;
  }
  if (dag->goals[g].status == (uint32_t)LLB_GOAL_REFUTED) {
    return;
  }

  // First try best_rule_idx[g] to establish a tight upper bound early, then any alternative rules
  uint32_t pref = dag->best_rule_idx[g];
  for (unsigned pass = 0u; pass < 2u; pass++) {
    for (uint32_t r = head_first_rule[g]; r != UINT32_MAX; r = rule_next_same_head[r]) {
      if (pass == 0u && r != pref) continue;
      if (pass == 1u && r == pref) continue;

      const LlbProofRule* rl = &dag->rules[r];
      uint64_t next_cost = llb_pdag_cost_add(cur_cost, rl->intrinsic_cost);
      if (next_cost >= *best_cost) continue;

      uint64_t next_pending = rem_pending;
      int feasible = 1;
      for (uint32_t j = 0u; j < rl->n_premises; j++) {
        uint32_t u = rl->premises[j];
        if (dag->cached_tree_cost[u] == LLB_PDAG_COST_INF) {
          feasible = 0;
          break;
        }
        if (dag->goals[u].status == (uint32_t)LLB_GOAL_OPEN &&
            (resolved_mask & (1ULL << u)) == 0ULL) {
          next_pending |= (1ULL << u);
        }
      }
      if (!feasible) continue;

      llb_pdag_bnb_shared_work(dag, head_first_rule, rule_next_same_head,
                               next_pending, resolved_mask | (1ULL << g),
                               next_cost, best_cost, use_budget, budget_steps, out_exhausted);
    }
  }
}

// Explicit-status shared-subgoal deduplicated DAG work solver (Astra Round 3A §5.1):
//   - If `max_bnb_steps > 0`: runs at most `max_bnb_steps` expansions; returns
//     `LLB_PDAG_COST_BOUND_EXHAUSTED` (writing the best found upper bound into `*out_cost`)
//     whenever an unpruned branch is cut off by the step budget, or `LLB_PDAG_COST_OPTIMAL`
//     when search completes within budget!
//   - If `max_bnb_steps == 0`: solves the bounded (<= 64-goal) DAG to completion and returns
//     `LLB_PDAG_COST_OPTIMAL` (or `LLB_PDAG_COST_INFEASIBLE` if root is unreachable/refuted).
static inline LlbPdagCostStatus llb_pdag_min_shared_work_bounded(const LlbProofDag* dag,
                                                                 uint32_t root_goal_id,
                                                                 uint32_t max_bnb_steps,
                                                                 uint64_t* out_cost) {
  if (!dag || !out_cost || root_goal_id >= dag->n_goals) {
    if (out_cost) *out_cost = LLB_PDAG_COST_INF;
    return LLB_PDAG_COST_INFEASIBLE;
  }
  if (dag->cached_tree_cost[root_goal_id] == LLB_PDAG_COST_INF) {
    *out_cost = LLB_PDAG_COST_INF;
    return LLB_PDAG_COST_INFEASIBLE;
  }
  if (dag->goals[root_goal_id].status == (uint32_t)LLB_GOAL_DISCHARGED) {
    *out_cost = 0ULL;
    return LLB_PDAG_COST_OPTIMAL;
  }

  // Greedy upper bound from tree-optimal policy (with visited bitset deduplication)
  uint64_t visited_mask = (1ULL << root_goal_id);
  uint32_t stack[LLB_PDAG_MAX_GOALS];
  uint32_t sp = 0u;
  uint64_t best = 0ULL;
  stack[sp++] = root_goal_id;

  while (sp > 0u) {
    uint32_t g = stack[--sp];
    if (dag->goals[g].status == (uint32_t)LLB_GOAL_DISCHARGED) continue;
    uint32_t r = dag->best_rule_idx[g];
    if (r == UINT32_MAX || r >= dag->n_rules) {
      best = LLB_PDAG_COST_INF;
      break;
    }
    const LlbProofRule* rl = &dag->rules[r];
    best = llb_pdag_cost_add(best, rl->intrinsic_cost);
    for (uint32_t j = 0u; j < rl->n_premises; j++) {
      uint32_t u = rl->premises[j];
      if ((visited_mask & (1ULL << u)) == 0ULL) {
        visited_mask |= (1ULL << u);
        stack[sp++] = u;
      }
    }
  }

  uint32_t head_first_rule[LLB_PDAG_MAX_GOALS];
  uint32_t rule_next_same_head[LLB_PDAG_MAX_RULES];
  for (uint32_t g = 0u; g < LLB_PDAG_MAX_GOALS; g++) head_first_rule[g] = UINT32_MAX;
  for (uint32_t r = 0u; r < LLB_PDAG_MAX_RULES; r++) rule_next_same_head[r] = UINT32_MAX;
  for (uint32_t r = 0u; r < dag->n_rules; r++) {
    uint32_t h = dag->rules[r].head_goal_id;
    rule_next_same_head[r] = head_first_rule[h];
    head_first_rule[h]     = r;
  }

  int use_budget = (max_bnb_steps > 0u) ? 1 : 0;
  uint32_t budget = max_bnb_steps;
  int exhausted = 0;
  llb_pdag_bnb_shared_work(dag, head_first_rule, rule_next_same_head,
                           (1ULL << root_goal_id), 0ULL, 0ULL,
                           &best, use_budget, &budget, &exhausted);
  *out_cost = best;
  if (best == LLB_PDAG_COST_INF) return LLB_PDAG_COST_INFEASIBLE;
  return exhausted ? LLB_PDAG_COST_BOUND_EXHAUSTED : LLB_PDAG_COST_OPTIMAL;
}

// Default 4,096-step status-returning evaluator + exact-completion wrapper
static inline LlbPdagCostStatus llb_pdag_min_shared_work_status(const LlbProofDag* dag,
                                                                uint32_t root_goal_id,
                                                                uint64_t* out_cost) {
  return llb_pdag_min_shared_work_bounded(dag, root_goal_id, 4096u, out_cost);
}

static inline uint64_t llb_pdag_min_shared_work(const LlbProofDag* dag, uint32_t root_goal_id) {
  uint64_t exact_cost = LLB_PDAG_COST_INF;
  (void)llb_pdag_min_shared_work_bounded(dag, root_goal_id, 0u /* solve to completion */,
                                         &exact_cost);
  return exact_cost;
}

static inline int llb_pdag_register_goal_common(LlbProofDag* dag,
                                                const LlbCid* goal_cid,
                                                const LlbCid* world_cid,
                                                uint64_t expected_world_id,
                                                uint32_t checker_kind,
                                                uint32_t* out_goal_id) {
  if (!dag || !goal_cid || !world_cid) return LLB_PDAG_ERR_ARG;
  if (dag->n_goals >= LLB_PDAG_MAX_GOALS) return LLB_PDAG_ERR_CAPACITY;

  uint32_t id = dag->n_goals++;
  LlbProofGoal* g = &dag->goals[id];
  memset(g, 0, sizeof(*g));
  g->goal_id           = id;
  g->goal_cid          = *goal_cid;
  g->world_cid         = *world_cid;
  g->expected_world_id = expected_world_id;
  g->checker_kind      = checker_kind;
  g->status            = (uint32_t)LLB_GOAL_OPEN;
  g->dep_head          = UINT32_MAX;
  if (checker_kind != (uint32_t)LLB_CHK_NONE) {
    llb_checker_compute_cid(checker_kind, 1u, &g->checker_cid);
  }
  llb_ev_store_init(&g->evidence);
  dag->cached_tree_cost[id] = LLB_PDAG_COST_INF;
  dag->best_rule_idx[id]    = UINT32_MAX;
  if (out_goal_id) *out_goal_id = id;
  return LLB_PDAG_OK;
}

static inline int llb_pdag_add_recurrence_goal(LlbProofDag* dag,
                                               const LlbRecurrenceGoalSpec* spec,
                                               const LlbCid* world_cid,
                                               uint64_t expected_world_id,
                                               uint32_t* out_goal_id) {
  if (!spec) return LLB_PDAG_ERR_ARG;
  LlbCid gcid;
  llb_recurrence_goal_compute_cid(spec, &gcid);
  uint32_t gid = 0u;
  int rc = llb_pdag_register_goal_common(dag, &gcid, world_cid, expected_world_id,
                                         (uint32_t)LLB_CHK_RECURRENCE_CERT, &gid);
  if (rc != LLB_PDAG_OK) return rc;
  dag->goals[gid].rec_spec = *spec;
  if (out_goal_id) *out_goal_id = gid;
  return LLB_PDAG_OK;
}

static inline int llb_pdag_add_patch_goal(LlbProofDag* dag,
                                          const LlbPatchBuildGoalSpec* spec,
                                          uint64_t expected_world_id,
                                          uint32_t* out_goal_id) {
  if (!spec || !spec->world_src) return LLB_PDAG_ERR_ARG;
  LlbCid wcid, gcid;
  llb_world_compute_cid(spec->world_src, spec->world_src_len, &wcid);
  llb_patch_goal_compute_cid(spec, &gcid);
  uint32_t gid = 0u;
  int rc = llb_pdag_register_goal_common(dag, &gcid, &wcid, expected_world_id,
                                         (uint32_t)LLB_CHK_PATCH_BUILD_TEST, &gid);
  if (rc != LLB_PDAG_OK) return rc;
  dag->goals[gid].patch_spec = *spec;
  if (out_goal_id) *out_goal_id = gid;
  return LLB_PDAG_OK;
}

static inline int llb_pdag_add_counterexample_goal(LlbProofDag* dag,
                                                   const LlbCounterexampleGoalSpec* spec,
                                                   const LlbCid* world_cid,
                                                   uint64_t expected_world_id,
                                                   uint32_t* out_goal_id) {
  if (!spec) return LLB_PDAG_ERR_ARG;
  LlbCid gcid;
  llb_counterexample_goal_compute_cid(spec, &gcid);
  uint32_t gid = 0u;
  int rc = llb_pdag_register_goal_common(dag, &gcid, world_cid, expected_world_id,
                                         (uint32_t)LLB_CHK_COUNTEREXAMPLE_REFUTE, &gid);
  if (rc != LLB_PDAG_OK) return rc;
  dag->goals[gid].cex_spec = *spec;
  if (out_goal_id) *out_goal_id = gid;
  return LLB_PDAG_OK;
}

static inline int llb_pdag_add_network_goal(LlbProofDag* dag,
                                            const LlbNetworkGoalSpec* spec,
                                            uint32_t checker_kind,
                                            const LlbCid* world_cid,
                                            uint64_t expected_world_id,
                                            uint32_t* out_goal_id) {
  if (!spec) return LLB_PDAG_ERR_ARG;
  if (checker_kind != (uint32_t)LLB_CHK_NETWORK_CORRECT &&
      checker_kind != (uint32_t)LLB_CHK_NETWORK_COUNTEREXAMPLE) {
    return LLB_PDAG_ERR_ARG;
  }
  LlbCid gcid;
  llb_network_goal_compute_cid(spec, &gcid);
  uint32_t gid = 0u;
  int rc = llb_pdag_register_goal_common(dag, &gcid, world_cid, expected_world_id,
                                         checker_kind, &gid);
  if (rc != LLB_PDAG_OK) return rc;
  dag->goals[gid].net_spec = *spec;
  if (out_goal_id) *out_goal_id = gid;
  return LLB_PDAG_OK;
}

static inline int llb_pdag_add_composite_goal(LlbProofDag* dag,
                                              const char* goal_name,
                                              const LlbCid* world_cid,
                                              uint64_t expected_world_id,
                                              uint32_t* out_goal_id) {
  if (!goal_name) return LLB_PDAG_ERR_ARG;
  LlbCid gcid;
  llb_cid_from_domain("oecp2.proof_goal.composite.v1", goal_name, strlen(goal_name), &gcid);
  return llb_pdag_register_goal_common(dag, &gcid, world_cid, expected_world_id,
                                       (uint32_t)LLB_CHK_NONE, out_goal_id);
}

// Returns 1 iff `dst` is already reachable from `src` along premise -> head edges
static inline int llb_pdag_reaches(const LlbProofDag* dag, uint32_t src, uint32_t dst) {
  if (src == dst) return 1;
  uint64_t visited = (1ULL << src);
  uint32_t q[LLB_PDAG_MAX_GOALS];
  uint32_t qh = 0u, qt = 0u;
  q[qt++] = src;
  while (qh < qt) {
    uint32_t u = q[qh++];
    uint32_t link = dag->goals[u].dep_head;
    while (link != UINT32_MAX) {
      uint32_t r = dag->dep_links[link].rule_id;
      uint32_t h = dag->rules[r].head_goal_id;
      if (h == dst) return 1;
      if ((visited & (1ULL << h)) == 0ULL) {
        visited |= (1ULL << h);
        q[qt++] = h;
      }
      link = dag->dep_links[link].next;
    }
  }
  return 0;
}

// Adds backward inference rule (premises[0..n_premises-1] => head_goal_id) with explicit cycle rejection!
static inline int llb_pdag_add_rule(LlbProofDag* dag,
                                    uint32_t head_goal_id,
                                    const uint32_t* premises,
                                    uint32_t n_premises,
                                    uint64_t intrinsic_cost,
                                    uint32_t auto_discharge_head,
                                    uint32_t* out_rule_id) {
  if (!dag || head_goal_id >= dag->n_goals) return LLB_PDAG_ERR_ARG;
  if (n_premises > LLB_PDAG_MAX_PREMISES_PER_RULE) return LLB_PDAG_ERR_ARG;
  if (n_premises > 0u && !premises) return LLB_PDAG_ERR_ARG;
  if (dag->n_rules >= LLB_PDAG_MAX_RULES) return LLB_PDAG_ERR_CAPACITY;
  if (dag->n_dep_links + n_premises > LLB_PDAG_MAX_DEP_LINKS) return LLB_PDAG_ERR_CAPACITY;

  // Validate premise IDs, reject duplicate premises in same rule, and reject cycles (head ~> premise_j)!
  for (uint32_t j = 0u; j < n_premises; j++) {
    uint32_t u = premises[j];
    if (u >= dag->n_goals) return LLB_PDAG_ERR_ARG;
    for (uint32_t k = 0u; k < j; k++) {
      if (premises[k] == u) return LLB_PDAG_ERR_ARG;
    }
    if (llb_pdag_reaches(dag, head_goal_id, u)) {
      return LLB_PDAG_ERR_CYCLE;
    }
  }

  uint32_t rid = dag->n_rules++;
  LlbProofRule* rl = &dag->rules[rid];
  memset(rl, 0, sizeof(*rl));
  rl->rule_id             = rid;
  rl->head_goal_id        = head_goal_id;
  rl->n_premises          = n_premises;
  rl->intrinsic_cost      = intrinsic_cost;
  rl->auto_discharge_head = (n_premises > 0u && auto_discharge_head != 0u) ? 1u : 0u;

  for (uint32_t j = 0u; j < n_premises; j++) {
    uint32_t u = premises[j];
    rl->premises[j] = u;
    if (dag->goals[u].status == (uint32_t)LLB_GOAL_OPEN) {
      rl->open_premise_count++;
    } else if (dag->goals[u].status == (uint32_t)LLB_GOAL_REFUTED) {
      rl->refuted_premise_count++;
    }

    uint32_t lid = dag->n_dep_links++;
    dag->dep_links[lid].rule_id = rid;
    dag->dep_links[lid].next    = dag->goals[u].dep_head;
    dag->goals[u].dep_head      = lid;
  }

  llb_pdag_recompute_costs(dag);
  if (out_rule_id) *out_rule_id = rid;
  return LLB_PDAG_OK;
}

static inline int llb_pdag_find_goal_by_cid(const LlbProofDag* dag, const LlbCid* goal_cid,
                                            uint32_t* out_goal_id) {
  if (!dag || !goal_cid) return LLB_PDAG_ERR_ARG;
  for (uint32_t i = 0u; i < dag->n_goals; i++) {
    if (llb_cid_eq(&dag->goals[i].goal_cid, goal_cid)) {
      if (out_goal_id) *out_goal_id = i;
      return LLB_PDAG_OK;
    }
  }
  return LLB_PDAG_ERR_NOT_FOUND;
}

// Monotonic O(|V| + |E|) ready-queue drainage along indexed reverse premise edges (0 GPU FLOPs)
static inline void llb_pdag_enqueue_ready(LlbProofDag* dag, uint32_t goal_id) {
  if (!dag || goal_id >= dag->n_goals || dag->in_ready_queue[goal_id]) return;
  dag->in_ready_queue[goal_id] = 1u;
  dag->ready_queue[dag->rq_tail % LLB_PDAG_MAX_GOALS] = goal_id;
  dag->rq_tail++;
}

static inline void llb_pdag_drain_ready_queue(LlbProofDag* dag) {
  if (!dag) return;
  while (dag->rq_head < dag->rq_tail) {
    uint32_t u = dag->ready_queue[dag->rq_head % LLB_PDAG_MAX_GOALS];
    dag->rq_head++;
    dag->in_ready_queue[u] = 0u;

    uint32_t st = dag->goals[u].status;
    uint32_t link = dag->goals[u].dep_head;
    while (link != UINT32_MAX) {
      dag->total_edge_propagations++;
      uint32_t r = dag->dep_links[link].rule_id;
      LlbProofRule* rl = &dag->rules[r];
      if (st == (uint32_t)LLB_GOAL_DISCHARGED) {
        if (rl->open_premise_count > 0u) rl->open_premise_count--;
        if (rl->open_premise_count == 0u &&
            rl->refuted_premise_count == 0u &&
            rl->auto_discharge_head != 0u &&
            dag->goals[rl->head_goal_id].status == (uint32_t)LLB_GOAL_OPEN) {
          dag->goals[rl->head_goal_id].status = (uint32_t)LLB_GOAL_DISCHARGED;
          llb_pdag_enqueue_ready(dag, rl->head_goal_id);
        }
      } else if (st == (uint32_t)LLB_GOAL_REFUTED) {
        if (rl->open_premise_count > 0u) rl->open_premise_count--;
        rl->refuted_premise_count++;
      }
      link = dag->dep_links[link].next;
    }
  }
  llb_pdag_recompute_costs(dag);
}

// Evaluate Check(goal, world_cid, checker_cid, witness) == 1 on a decoded witness envelope
static inline int llb_pdag_check_goal_witness(const LlbProofGoal* g,
                                              const LlbProofWitnessEnvelope* env) {
  if (!g || !env) return 0;
  switch ((LlbCheckerKind)g->checker_kind) {
    case LLB_CHK_RECURRENCE_CERT:
      return llb_check_recurrence_cert(&g->rec_spec, env->ev.claim_id, env->ev.kind,
                                       env->witness_payload, env->payload_len);
    case LLB_CHK_PATCH_BUILD_TEST:
      return llb_check_patch_build_test(&g->patch_spec, &env->world_cid,
                                        env->ev.claim_id, env->ev.kind,
                                        env->witness_payload, env->payload_len);
    case LLB_CHK_COUNTEREXAMPLE_REFUTE:
      return llb_check_counterexample_refute(&g->cex_spec, env->ev.claim_id, env->ev.kind,
                                             env->witness_payload, env->payload_len);
    case LLB_CHK_NETWORK_CORRECT:
    case LLB_CHK_NETWORK_COUNTEREXAMPLE:
      return llb_check_network_witness(&g->net_spec, g->checker_kind,
                                       env->ev.claim_id, env->ev.kind,
                                       env->witness_payload, env->payload_len);
    default:
      return 0;
  }
}

// Full fail-closed OECP-2 witness verification, (goal_cid, world_cid)-scoped LlbEvidenceStore
// ingestion, and O(|V| + |E|) LlbProofDag propagation!
// Note: model_cid is intentionally NOT checked — heterogeneous models share checked witnesses
// under a common (goal_cid, world_cid, checker_cid) (Astra Round 2 §14)!
static inline int llb_pwit_verify_and_ingest(LlbProofDag* dag,
                                             uint32_t expected_goal_id,
                                             const uint8_t* wire,
                                             size_t wire_len,
                                             uint32_t* out_goal_id) {
  if (!dag || !wire) return LLB_PDAG_ERR_ARG;

  LlbProofWitnessEnvelope env;
  int rc = llb_pwit_decode(wire, wire_len, &env);
  if (rc != LLB_PDAG_OK) {
    dag->total_checked_rejects++;
    return rc;
  }

  uint32_t gid = expected_goal_id;
  if (gid == UINT32_MAX) {
    rc = llb_pdag_find_goal_by_cid(dag, &env.goal_cid, &gid);
    if (rc != LLB_PDAG_OK) {
      dag->total_checked_rejects++;
      return LLB_PDAG_ERR_GOAL_CID;
    }
  } else {
    if (gid >= dag->n_goals || !llb_cid_eq(&dag->goals[gid].goal_cid, &env.goal_cid)) {
      dag->total_checked_rejects++;
      return LLB_PDAG_ERR_GOAL_CID;
    }
  }

  LlbProofGoal* g = &dag->goals[gid];
  if (!llb_cid_eq(&g->world_cid, &env.world_cid) ||
      env.hdr.epoch != g->expected_world_id ||
      env.ev.world_id != g->expected_world_id) {
    dag->total_checked_rejects++;
    return LLB_PDAG_ERR_WORLD_CID;
  }
  if (g->checker_kind == (uint32_t)LLB_CHK_NONE ||
      !llb_cid_eq(&g->checker_cid, &env.checker_cid)) {
    dag->total_checked_rejects++;
    return LLB_PDAG_ERR_CHECKER_CID;
  }

  // Deterministic independent obligation check: Check(g, world_cid, checker_cid, witness) == 1
  int chk_rc = llb_pdag_check_goal_witness(g, &env);
  if (chk_rc != (int)LLB_CHK_OK) {
    dag->total_checked_rejects++;
    return (chk_rc == (int)LLB_CHK_ERR_OVERFLOW) ? LLB_PDAG_ERR_OVERFLOW
                                                 : LLB_PDAG_ERR_CHECK_FAILED;
  }

  // Atomic ingest into (goal_cid, world_cid)-partitioned C11 LlbEvidenceStore
  int ev_rc = llb_ev_ingest(&g->evidence, &env.ev);
  if (ev_rc != LLB_CONT_OK) {
    dag->total_checked_rejects++;
    return (ev_rc == LLB_CONT_ERR_CAPACITY) ? LLB_PDAG_ERR_CAPACITY : LLB_PDAG_ERR_BAD_EVENT;
  }

  dag->total_checked_accepts++;
  LlbBelnapState st = llb_ev_claim_state(&g->evidence, env.ev.claim_id);

  if (env.ev.kind == (uint32_t)LLB_EV_VERIFIED_SUPPORT &&
      st == LLB_BELNAP_SUPPORTED &&
      g->status == (uint32_t)LLB_GOAL_OPEN) {
    g->status           = (uint32_t)LLB_GOAL_DISCHARGED;
    g->discharged_claim = env.ev.claim_id;
    llb_pdag_enqueue_ready(dag, gid);
    llb_pdag_drain_ready_queue(dag);
  } else if (env.ev.kind == (uint32_t)LLB_EV_MATH_REFUTATION &&
             (st == LLB_BELNAP_REFUTED || st == LLB_BELNAP_CONFLICTED) &&
             g->status == (uint32_t)LLB_GOAL_OPEN) {
    g->status = (uint32_t)LLB_GOAL_REFUTED;
    llb_pdag_enqueue_ready(dag, gid);
    llb_pdag_drain_ready_queue(dag);
  }

  if (out_goal_id) *out_goal_id = gid;
  return LLB_PDAG_OK;
}

// Helper to construct a complete 232 B checked witness wire frame for any 48 B witness body
static inline int llb_pwit_build_232b_frame(const LlbCid* goal_cid,
                                            const LlbCid* world_cid,
                                            uint32_t checker_kind,
                                            uint64_t request_id,
                                            uint64_t world_epoch,
                                            uint64_t claim_id,
                                            uint64_t witness_id,
                                            uint64_t premise_mask,
                                            uint32_t ev_kind,
                                            uint32_t weight_q16,
                                            const uint8_t body48[LLB_PWIT_BODY_WIRE_BYTES],
                                            uint8_t out_wire232[LLB_PWIT_DEFAULT_WIRE_BYTES]) {
  if (!goal_cid || !world_cid || !body48 || !out_wire232) return LLB_PDAG_ERR_ARG;
  LlbProofWitnessEnvelope env;
  memset(&env, 0, sizeof(env));
  env.hdr.request_id   = request_id;
  env.hdr.epoch        = world_epoch;
  env.goal_cid         = *goal_cid;
  env.world_cid        = *world_cid;
  llb_checker_compute_cid(checker_kind, 1u, &env.checker_cid);
  env.ev.claim_id      = claim_id;
  env.ev.witness_id    = witness_id;
  env.ev.premise_mask  = premise_mask;
  env.ev.world_id      = world_epoch;
  env.ev.kind          = ev_kind;
  env.ev.weight_q16    = weight_q16 ? weight_q16 : 65536u;
  env.payload_len      = LLB_PWIT_CERT_WIRE_BYTES;
  memcpy(env.witness_payload, body48, LLB_PWIT_BODY_WIRE_BYTES);

  size_t wlen = 0u;
  int rc = llb_pwit_encode(&env, out_wire232, LLB_PWIT_DEFAULT_WIRE_BYTES, &wlen);
  if (rc != LLB_PDAG_OK || wlen != LLB_PWIT_DEFAULT_WIRE_BYTES) return LLB_PDAG_ERR_ARG;
  return LLB_PDAG_OK;
}

#ifdef __cplusplus
}
#endif

#endif /* LLB_PROOF_DAG_H */
