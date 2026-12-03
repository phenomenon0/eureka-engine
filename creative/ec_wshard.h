// ec_wshard.h — Lean Pure C11 W-SHARD v0.3.0 Creative Take Cartridges + WVID v1 + Cowrie v1.3.1 Twin
// Zero external dependencies (reuses ec_cowrie_sha256_hex() SHA-NI / FIPS 180-4 fallback).
// Bit-for-bit compatible with W-SHARD Go, Python, and TypeScript (@wshard/core & wshard/viewer):
//   - Shard v2 container (SHRD, v2, role=0x05, 64B header, 48B IndexEntry, 32B alignment, NONE default)
//   - CRC32C Castagnoli (0x82F63B78) + xxHash64 (seed=0) + canonical UTF-8 byte-sorted meta/identity
//   - WVID v1 keyframe index (16B header + N*32B frame records) + O(1) enclosing-GOP lookup
//   - Derived meta/overlay retakes (wshard.overlay.v1) with fail-closed parent_identity verification
//   - Cowrie v1.3.1 Twin: CONTENT_TYPE_COWRIE (0x0003) workflow blocks + episode_identity == CWSP doc_cid

#pragma once

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#ifdef __cplusplus
extern "C" {
#endif

// Shard v2 wire constants (docs/FORMAT.md)
#define EC_WSHARD_HEADER_SIZE            64u
#define EC_WSHARD_INDEX_ENTRY_SIZE       48u
#define EC_WSHARD_VERSION                0x02u
#define EC_WSHARD_ROLE_WSHARD            0x05u
#define EC_WSHARD_ROLE_WPACK             0x09u
#define EC_WSHARD_ALIGN_DEFAULT          32u

#define EC_WSHARD_FLAG_LITTLE_ENDIAN     0x0002u
#define EC_WSHARD_FLAG_HAS_SCHEMA        0x0010u
#define EC_WSHARD_FLAG_HAS_CHECKSUMS     0x0020u
#define EC_WSHARD_FLAG_STREAMING         0x0040u
#define EC_WSHARD_FLAG_HAS_CONTENT_TYPES 0x0080u

#define EC_WSHARD_COMP_NONE              0u
#define EC_WSHARD_COMP_ZSTD              1u
#define EC_WSHARD_COMP_LZ4               2u

#define EC_WSHARD_ENTRY_COMPRESSED       0x0001u
#define EC_WSHARD_ENTRY_ZSTD             0x0002u
#define EC_WSHARD_ENTRY_LZ4              0x0004u
#define EC_WSHARD_ENTRY_CHUNKED          0x0008u

// Built-in Shard v2 ContentType registry (IndexEntry.reserved low 16 bits)
#define EC_WSHARD_CT_UNKNOWN             0x0000u
#define EC_WSHARD_CT_TENSOR              0x0001u
#define EC_WSHARD_CT_JSON                0x0002u
#define EC_WSHARD_CT_COWRIE              0x0003u
#define EC_WSHARD_CT_GLYPH               0x0004u
#define EC_WSHARD_CT_TEXT                0x0005u
#define EC_WSHARD_CT_IMAGE               0x0006u
#define EC_WSHARD_CT_AUDIO               0x0007u
#define EC_WSHARD_CT_VIDEO               0x0008u
#define EC_WSHARD_CT_PROTO               0x0009u
#define EC_WSHARD_CT_BLOB                0x000Au

// WVID v1 video keyframe index constants (ROBOTICS_V02_SPEC.md §1.3-1.4 / js/src/video.ts)
#define EC_WVID_HEADER_SIZE              16u
#define EC_WVID_RECORD_SIZE              32u
#define EC_WVID_VERSION                  1u
#define EC_WVID_FLAG_KEYFRAME            0x00000001u
#define EC_WVID_MAX_FRAMES               1000000u
#define EC_WVID_MAX_PACKET_BYTES         (64u * 1024u * 1024u)
#define EC_WVID_MAX_PACKET_GAP_BYTES     64u
#define EC_WVID_MAX_GOP_BYTES            (256u * 1024u * 1024u)

// ===========================================================================
// 1. Core Wire Hash & Checksum Primitives
// ===========================================================================
uint32_t ec_wshard_crc32c(const void *data, size_t len);
uint64_t ec_wshard_xxhash64(const void *data, size_t len);
const char *ec_wshard_content_type_name(uint16_t ct);

// ===========================================================================
// 2. WVID v1 Keyframe Index & O(1) Enclosing-GOP Lookup
// ===========================================================================
typedef struct {
  uint32_t frame_idx;
  uint32_t flags;       // bit 0 = EC_WVID_FLAG_KEYFRAME; bits 1..31 must be 0
  int64_t  pts_ns;      // presentation timestamp in nanoseconds (monotonic)
  uint64_t byte_offset; // byte offset inside uncompressed signal/<cam>
  uint32_t byte_len;    // packet byte length
  uint32_t reserved;    // must be 0
} ec_wvid_frame_t;

typedef struct {
  uint16_t         version;
  uint32_t         flags;
  uint32_t         frame_count;
  uint32_t         keyframe_count;
  ec_wvid_frame_t *frames;
} ec_wvid_index_t;

typedef struct {
  uint32_t keyframe_idx;
  uint32_t frame_idx;
  uint64_t byte_offset;
  uint64_t byte_len;
  uint32_t packet_count;
} ec_wvid_gop_t;

// Encode & fail-closed validate WVID v1 index; caller frees *out_buf with free().
// Pass bitstream_len_or_0 == 0 to skip upper bitstream bound check.
int  ec_wvid_encode(
    const ec_wvid_frame_t *frames, uint32_t frame_count,
    uint64_t bitstream_len_or_0, uint8_t **out_buf, size_t *out_len);
int  ec_wvid_decode(
    const uint8_t *buf, size_t len, uint64_t bitstream_len_or_0,
    ec_wvid_index_t *out);
void ec_wvid_free(ec_wvid_index_t *idx);
int  ec_wvid_enclosing_gop(
    const ec_wvid_index_t *idx, uint32_t frame_idx, ec_wvid_gop_t *out_gop);

// ===========================================================================
// 3. W-SHARD v2 Writer API (Atomic temp+rename + canonical meta/identity)
// ===========================================================================
typedef struct {
  char     *name;
  uint8_t  *data;
  size_t    len;
  uint16_t  content_type;
  uint32_t  checksum;
  char      sha256_hex[65];
} ec_wshard_pending_t;

typedef struct {
  ec_wshard_pending_t *blocks;
  size_t               count;
  size_t               cap;
  uint8_t              alignment;
  int                  has_overlay;
  char                 parent_identity[65];
  char                 parent_episode_id[128];
  char                 overlay_kind[64];
  int                  allow_override;
} ec_wshard_writer_t;

void ec_wshard_writer_init(ec_wshard_writer_t *w);
void ec_wshard_writer_free(ec_wshard_writer_t *w);
int  ec_wshard_writer_add_block(
    ec_wshard_writer_t *w, const char *name, uint16_t content_type,
    const void *data, size_t len);
int  ec_wshard_writer_add_json(
    ec_wshard_writer_t *w, const char *name, const char *json, size_t len);
int  ec_wshard_writer_add_cowrie(
    ec_wshard_writer_t *w, const char *name, const void *data, size_t len);
int  ec_wshard_writer_set_overlay(
    ec_wshard_writer_t *w, const char *parent_identity_64,
    const char *parent_episode_id);
int  ec_wshard_writer_set_overlay_ex(
    ec_wshard_writer_t *w, const char *parent_identity_64,
    const char *parent_episode_id, const char *overlay_kind, int allow_override);
int  ec_wshard_writer_seal_to_file(
    ec_wshard_writer_t *w, const char *path, char out_identity_hex_65[65]);

// ===========================================================================
// 4. W-SHARD v2 Reader & Fail-Closed Verifier API
// ===========================================================================
typedef struct {
  char     *name;
  uint64_t  name_hash;
  uint16_t  flags;
  uint16_t  content_type;
  uint64_t  data_offset;
  uint64_t  disk_size;
  uint64_t  orig_size;
  uint32_t  checksum;
} ec_wshard_entry_t;

typedef struct {
  int  present;
  char schema[32];
  char parent_identity[65];
  char parent_episode_id[128];
  char overlay_kind[64];
  int  allow_override;
} ec_wshard_overlay_t;

typedef struct {
  FILE              *fp;
  uint8_t            version;
  uint8_t            role;
  uint16_t           flags;
  uint8_t            alignment;
  uint8_t            compression_default;
  uint32_t           entry_count;
  uint64_t           string_table_offset;
  uint64_t           data_section_offset;
  uint64_t           total_file_size;
  ec_wshard_entry_t *entries;
} ec_wshard_reader_t;

int      ec_wshard_reader_open_file(ec_wshard_reader_t *r, const char *path);
void     ec_wshard_reader_close(ec_wshard_reader_t *r);
uint32_t ec_wshard_reader_block_count(const ec_wshard_reader_t *r);
const ec_wshard_entry_t *ec_wshard_reader_entry(const ec_wshard_reader_t *r, uint32_t idx);
int      ec_wshard_reader_find_block(const ec_wshard_reader_t *r, const char *name);

// Reads full block and verifies CRC32C unconditionally when HAS_CHECKSUMS is set.
// Caller frees *out_buf with free().
int ec_wshard_reader_read_block(
    const ec_wshard_reader_t *r, const char *name, uint8_t **out_buf, size_t *out_len);
int ec_wshard_reader_read_block_at(
    const ec_wshard_reader_t *r, uint32_t idx, uint8_t **out_buf, size_t *out_len);

// O(1) range seek inside an uncompressed block (e.g. WVID enclosing GOP slice).
int ec_wshard_reader_read_range(
    const ec_wshard_reader_t *r, const char *name,
    uint64_t rel_offset, size_t len, void *out_buf);

// Re-hashes every block, checks canonical meta/identity byte-for-byte, and optionally
// asserts exact 64-hex expected_hex_or_null match. Fail-closed on any tamper!
int ec_wshard_reader_verify_identity(
    const ec_wshard_reader_t *r, const char *expected_hex_or_null,
    char out_identity_hex_65[65]);

int ec_wshard_reader_parse_overlay(
    const ec_wshard_reader_t *r, ec_wshard_overlay_t *out);

// Fail-closed: verifies base identity, verifies overlay identity, validates meta/overlay,
// and asserts overlay.parent_identity == base_identity.
int ec_wshard_reader_verify_overlay_link(
    const ec_wshard_reader_t *overlay_reader,
    const ec_wshard_reader_t *base_reader,
    char out_overlay_id_65[65],
    char out_base_id_65[65]);

// ===========================================================================
// 5. Cowrie v1.3.1 Twin Creative Take Cartridge Helper
// ===========================================================================
typedef struct {
  const char            *episode_id;         // required take/episode ID
  const char            *modality;           // "image" | "video" | "audio" | "3d" | "flow"
  const char            *media_block_name;   // optional (auto-derived from modality)
  uint16_t               media_content_type; // optional (auto-derived from modality)
  const uint8_t         *media_data;         // optional (NULL for overlay-only retake)
  size_t                 media_len;
  const ec_wvid_frame_t *wvid_frames;        // optional WVID v1 frame index -> index/video
  uint32_t               wvid_frame_count;
  const char            *prompt;             // optional prompt string
  uint32_t               seed;
  const char            *workflow_json;      // optional ComfyUI DAG JSON object
  uint8_t                authority;          // Cowrie authority/taint byte (0 -> MODEL_SYNTH)
  const char            *parent_identity;    // optional 64-hex -> emits meta/overlay retake
  const char            *parent_episode_id;  // optional parent episode id
  const char            *overlay_kind;       // optional (default "creative_retake")
  int                    width;
  int                    height;
  int                    fps;
  int                    gop_size;
  const char            *codec;              // optional e.g. "h264"
} ec_wshard_take_spec_t;

typedef struct {
  char     episode_identity[65]; // 64-hex SHA-256(meta/identity) == Cowrie CWSP doc_cid verbatim!
  char     parent_identity[65];  // empty for base take, 64-hex for overlay retake
  char     cowrie_cid[69];       // 68-hex COWR multihash of aux/workflow.cowr (or 64-hex fallback)
  uint64_t total_bytes;
  uint32_t block_count;
  uint32_t wvid_frames;
  uint32_t wvid_keyframes;
  uint8_t  authority;
  int      tainted;
  int      is_overlay;
} ec_wshard_take_receipt_t;

// Seals media + aux/workflow.cowr (CONTENT_TYPE_COWRIE) + optional index/video (WVID v1) +
// optional meta/overlay into a W-SHARD v0.3.0 Creative Take Cartridge and exposes
// episode_identity verbatim as Cowrie CWSP doc_cid.
int ec_wshard_seal_creative_take(
    const char *out_path,
    const ec_wshard_take_spec_t *spec,
    ec_wshard_take_receipt_t *out_receipt);

#ifdef __cplusplus
}
#endif
