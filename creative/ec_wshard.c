// ec_wshard.c — Lean Pure C11 W-SHARD v0.3.0 Creative Take Cartridges + WVID v1 + Cowrie v1.3.1 Twin
// Zero external build dependencies. Bit-for-bit compatible with W-SHARD Go, Python, and TypeScript.

#ifdef __linux__
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#else
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#endif

#include "ec_wshard.h"
#include "ec_cowrie.h"
#include "ec_json.h"

#include <dlfcn.h>
#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

// ===========================================================================
// 1. Little-Endian Wire Helpers & Dynamic Byte Buffer
// ===========================================================================
static inline uint16_t ws_get_le16(const uint8_t *p) {
  return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}
static inline uint32_t ws_get_le32(const uint8_t *p) {
  return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static inline uint64_t ws_get_le64(const uint8_t *p) {
  return (uint64_t)ws_get_le32(p) | ((uint64_t)ws_get_le32(p + 4) << 32);
}
static inline void ws_put_le16(uint8_t *p, uint16_t v) {
  p[0] = (uint8_t)(v & 0xFFu); p[1] = (uint8_t)((v >> 8) & 0xFFu);
}
static inline void ws_put_le32(uint8_t *p, uint32_t v) {
  p[0] = (uint8_t)(v & 0xFFu); p[1] = (uint8_t)((v >> 8) & 0xFFu);
  p[2] = (uint8_t)((v >> 16) & 0xFFu); p[3] = (uint8_t)((v >> 24) & 0xFFu);
}
static inline void ws_put_le64(uint8_t *p, uint64_t v) {
  ws_put_le32(p, (uint32_t)(v & 0xFFFFFFFFULL));
  ws_put_le32(p + 4, (uint32_t)(v >> 32));
}
static inline uint64_t ws_rotl64(uint64_t x, int r) {
  return (x << r) | (x >> (64 - r));
}

static int ws_is_hex64_lower(const char *s) {
  if (!s || strlen(s) != 64u) return 0;
  for (size_t i = 0; i < 64u; i++) {
    char c = s[i];
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return 0;
  }
  return 1;
}

static int ws_cmp_utf8_bytes(const char *a, const char *b) {
  const unsigned char *ua = (const unsigned char *)a;
  const unsigned char *ub = (const unsigned char *)b;
  while (*ua && *ua == *ub) { ua++; ub++; }
  return (int)*ua - (int)*ub;
}

typedef struct {
  char  *data;
  size_t len;
  size_t cap;
} ws_sbuf_t;

static int ws_sbuf_reserve(ws_sbuf_t *b, size_t extra) {
  if (extra > SIZE_MAX - b->len - 1u) return -1;
  size_t need = b->len + extra + 1u;
  if (need <= b->cap) return 0;
  size_t ncap = b->cap ? b->cap * 2u : 256u;
  while (ncap < need) {
    if (ncap > SIZE_MAX / 2u) { ncap = need; break; }
    ncap *= 2u;
  }
  char *nd = (char *)realloc(b->data, ncap);
  if (!nd) return -1;
  b->data = nd;
  b->cap = ncap;
  return 0;
}

static int ws_sbuf_append(ws_sbuf_t *b, const char *s, size_t n) {
  if (ws_sbuf_reserve(b, n) != 0) return -1;
  if (n > 0) memcpy(b->data + b->len, s, n);
  b->len += n;
  b->data[b->len] = '\0';
  return 0;
}

static int ws_sbuf_puts(ws_sbuf_t *b, const char *s) {
  return ws_sbuf_append(b, s, strlen(s));
}

// RFC 8785 §3.2.2.2 canonical JSON string literal (with surrounding quotes)
static int ws_sbuf_put_canon_str(ws_sbuf_t *b, const char *s) {
  static const char HEX[] = "0123456789abcdef";
  if (ws_sbuf_append(b, "\"", 1) != 0) return -1;
  for (const unsigned char *p = (const unsigned char *)(s ? s : ""); *p; p++) {
    unsigned char c = *p;
    if (c == '"')       { if (ws_sbuf_append(b, "\\\"", 2) != 0) return -1; }
    else if (c == '\\') { if (ws_sbuf_append(b, "\\\\", 2) != 0) return -1; }
    else if (c == '\b') { if (ws_sbuf_append(b, "\\b",  2) != 0) return -1; }
    else if (c == '\f') { if (ws_sbuf_append(b, "\\f",  2) != 0) return -1; }
    else if (c == '\n') { if (ws_sbuf_append(b, "\\n",  2) != 0) return -1; }
    else if (c == '\r') { if (ws_sbuf_append(b, "\\r",  2) != 0) return -1; }
    else if (c == '\t') { if (ws_sbuf_append(b, "\\t",  2) != 0) return -1; }
    else if (c < 0x20u) {
      char u[6] = { '\\', 'u', '0', '0', HEX[(c >> 4) & 0xFu], HEX[c & 0xFu] };
      if (ws_sbuf_append(b, u, 6) != 0) return -1;
    } else {
      char ch = (char)c;
      if (ws_sbuf_append(b, &ch, 1) != 0) return -1;
    }
  }
  return ws_sbuf_append(b, "\"", 1);
}

// ===========================================================================
// 2. CRC32C Castagnoli (0x82F63B78) & xxHash64 (seed=0)
// ===========================================================================
static uint32_t       g_crc32c_tbl[256];
static pthread_once_t g_crc32c_once = PTHREAD_ONCE_INIT;

static void ws_crc32c_init_once(void) {
  for (uint32_t i = 0; i < 256u; i++) {
    uint32_t c = i;
    for (int k = 0; k < 8; k++) {
      c = (c & 1u) ? (0x82F63B78u ^ (c >> 1)) : (c >> 1);
    }
    g_crc32c_tbl[i] = c;
  }
}

uint32_t ec_wshard_crc32c(const void *data, size_t len) {
  pthread_once(&g_crc32c_once, ws_crc32c_init_once);
  const uint8_t *p = (const uint8_t *)data;
  uint32_t crc = 0xFFFFFFFFu;
  for (size_t i = 0; i < len; i++) {
    crc = g_crc32c_tbl[(crc ^ p[i]) & 0xFFu] ^ (crc >> 8);
  }
  return crc ^ 0xFFFFFFFFu;
}

static inline uint64_t ws_xxh64_round(uint64_t acc, uint64_t inp) {
  acc += inp * 14029467366897019727ULL;
  acc = ws_rotl64(acc, 31);
  acc *= 11400714785074694791ULL;
  return acc;
}

static inline uint64_t ws_xxh64_merge(uint64_t acc, uint64_t val) {
  acc ^= ws_xxh64_round(0ULL, val);
  acc = acc * 11400714785074694791ULL + 9650029242287828579ULL;
  return acc;
}

uint64_t ec_wshard_xxhash64(const void *data, size_t len) {
  const uint64_t P1 = 11400714785074694791ULL;
  const uint64_t P2 = 14029467366897019727ULL;
  const uint64_t P3 =  1609587929392839161ULL;
  const uint64_t P4 =  9650029242287828579ULL;
  const uint64_t P5 =  2870177450012600261ULL;

  const uint8_t *p = (const uint8_t *)data;
  const uint8_t *end = p + len;
  uint64_t h;

  if (len >= 32u) {
    const uint8_t *lim = end - 32u;
    uint64_t v1 = P1 + P2;
    uint64_t v2 = P2;
    uint64_t v3 = 0ULL;
    uint64_t v4 = 0ULL - P1;
    do {
      v1 = ws_xxh64_round(v1, ws_get_le64(p));      p += 8;
      v2 = ws_xxh64_round(v2, ws_get_le64(p));      p += 8;
      v3 = ws_xxh64_round(v3, ws_get_le64(p));      p += 8;
      v4 = ws_xxh64_round(v4, ws_get_le64(p));      p += 8;
    } while (p <= lim);
    h = ws_rotl64(v1, 1) + ws_rotl64(v2, 7) + ws_rotl64(v3, 12) + ws_rotl64(v4, 18);
    h = ws_xxh64_merge(h, v1);
    h = ws_xxh64_merge(h, v2);
    h = ws_xxh64_merge(h, v3);
    h = ws_xxh64_merge(h, v4);
  } else {
    h = P5;
  }

  h += (uint64_t)len;
  while (p + 8 <= end) {
    h ^= ws_xxh64_round(0ULL, ws_get_le64(p));
    h = ws_rotl64(h, 27) * P1 + P4;
    p += 8;
  }
  if (p + 4 <= end) {
    h ^= (uint64_t)ws_get_le32(p) * P1;
    h = ws_rotl64(h, 23) * P2 + P3;
    p += 4;
  }
  while (p < end) {
    h ^= (uint64_t)(*p++) * P5;
    h = ws_rotl64(h, 11) * P1;
  }
  h ^= h >> 33; h *= P2;
  h ^= h >> 29; h *= P3;
  h ^= h >> 32;
  return h;
}

const char *ec_wshard_content_type_name(uint16_t ct) {
  switch (ct) {
    case EC_WSHARD_CT_TENSOR: return "tensor";
    case EC_WSHARD_CT_JSON:   return "json";
    case EC_WSHARD_CT_COWRIE: return "cowrie";
    case EC_WSHARD_CT_GLYPH:  return "glyph";
    case EC_WSHARD_CT_TEXT:   return "text";
    case EC_WSHARD_CT_IMAGE:  return "image";
    case EC_WSHARD_CT_AUDIO:  return "audio";
    case EC_WSHARD_CT_VIDEO:  return "video";
    case EC_WSHARD_CT_PROTO:  return "proto";
    case EC_WSHARD_CT_BLOB:   return "blob";
    default:                  return "unknown";
  }
}

// ===========================================================================
// 3. Optional Cowrie v1.3.1 COWR Frame Encoder (reuses loaded libcowrie_core)
// ===========================================================================
typedef struct { uint8_t *data; size_t len; size_t cap; } ws_cw_buf_t;
typedef void (*ws_cw_free_t)(ws_cw_buf_t);
typedef int  (*ws_cw_enc_t)(const uint8_t *, size_t, uint8_t, uint8_t, ws_cw_buf_t *);
typedef int  (*ws_cw_ver_t)(const uint8_t *, size_t, uint8_t *, uint8_t *, uint8_t *);

static struct {
  int          loaded;
  ws_cw_free_t buf_free;
  ws_cw_enc_t  encode_json;
  ws_cw_ver_t  frame_verify;
} g_ws_cw;
static pthread_once_t g_ws_cw_once = PTHREAD_ONCE_INIT;

static void ws_cowrie_probe_once(void) {
  if (!ec_cowrie_available()) return;
  char cands[8][512];
  int nc = 0;
  const char *env_lib = getenv("COWRIE_LIB");
  if (env_lib && env_lib[0]) snprintf(cands[nc++], sizeof cands[0], "%s", env_lib);
#ifdef __APPLE__
  snprintf(cands[nc++], sizeof cands[0], "@executable_path/libcowrie_core.dylib");
  snprintf(cands[nc++], sizeof cands[0], "libcowrie_core.dylib");
#elif defined(_WIN32)
  snprintf(cands[nc++], sizeof cands[0], "cowrie_core.dll");
  snprintf(cands[nc++], sizeof cands[0], "libcowrie_core.dll");
#else
  char exe[448] = {0};
  ssize_t rlen = readlink("/proc/self/exe", exe, sizeof exe - 1);
  if (rlen > 0) {
    exe[rlen] = '\0';
    char *sl = strrchr(exe, '/');
    if (sl) {
      *sl = '\0';
      snprintf(cands[nc++], sizeof cands[0], "%s/libcowrie_core.so", exe);
      snprintf(cands[nc++], sizeof cands[0], "%s/../lib/libcowrie_core.so", exe);
    }
  }
  snprintf(cands[nc++], sizeof cands[0], "libcowrie_core.so");
  snprintf(cands[nc++], sizeof cands[0], "/usr/local/lib/libcowrie_core.so");
#endif
  void *h = NULL;
  for (int i = 0; i < nc && !h; i++) h = dlopen(cands[i], RTLD_NOW | RTLD_LOCAL);
  if (!h) return;
  g_ws_cw.buf_free     = (ws_cw_free_t)dlsym(h, "cowrie_buf_free");
  g_ws_cw.encode_json  = (ws_cw_enc_t)dlsym(h, "cowrie_encode_json");
  g_ws_cw.frame_verify = (ws_cw_ver_t)dlsym(h, "cowrie_frame_verify");
  if (g_ws_cw.buf_free && g_ws_cw.encode_json && g_ws_cw.frame_verify) {
    g_ws_cw.loaded = 1;
  } else {
    dlclose(h);
    memset(&g_ws_cw, 0, sizeof g_ws_cw);
  }
}

static void ws_bytes_to_hex(const uint8_t *in, size_t n, char *out) {
  static const char H[] = "0123456789abcdef";
  for (size_t i = 0; i < n; i++) {
    out[2 * i] = H[(in[i] >> 4) & 0xFu];
    out[2 * i + 1] = H[in[i] & 0xFu];
  }
  out[2 * n] = '\0';
}

// ===========================================================================
// 4. WVID v1 Keyframe Index Encoder / Decoder / Enclosing GOP
// ===========================================================================
int ec_wvid_decode(
    const uint8_t *buf, size_t len, uint64_t bitstream_len_or_0, ec_wvid_index_t *out) {
  if (!buf || !out || len < EC_WVID_HEADER_SIZE) return -1;
  memset(out, 0, sizeof *out);
  if (memcmp(buf, "WVID", 4) != 0) return -2;

  uint16_t ver   = ws_get_le16(buf + 4);
  uint16_t esz   = ws_get_le16(buf + 6);
  uint32_t cnt   = ws_get_le32(buf + 8);
  uint32_t hflgs = ws_get_le32(buf + 12);
  if (ver != EC_WVID_VERSION || esz != EC_WVID_RECORD_SIZE || hflgs != 0u || cnt > EC_WVID_MAX_FRAMES) {
    return -3;
  }
  size_t expect = (size_t)EC_WVID_HEADER_SIZE + (size_t)cnt * (size_t)EC_WVID_RECORD_SIZE;
  if (len != expect) return -4;

  ec_wvid_frame_t *frames = NULL;
  if (cnt > 0u) {
    frames = (ec_wvid_frame_t *)calloc(cnt, sizeof *frames);
    if (!frames) return -5;
  }

  uint32_t kf_cnt = 0;
  int64_t  prev_pts = 0;
  uint64_t prev_end = 0;
  uint64_t gop_start = 0;

  for (uint32_t i = 0; i < cnt; i++) {
    const uint8_t *r = buf + EC_WVID_HEADER_SIZE + (size_t)i * EC_WVID_RECORD_SIZE;
    ec_wvid_frame_t f;
    f.frame_idx   = ws_get_le32(r + 0);
    f.flags       = ws_get_le32(r + 4);
    f.pts_ns      = (int64_t)ws_get_le64(r + 8);
    f.byte_offset = ws_get_le64(r + 16);
    f.byte_len    = ws_get_le32(r + 24);
    f.reserved    = ws_get_le32(r + 28);

    if (f.frame_idx != i || (f.flags & ~EC_WVID_FLAG_KEYFRAME) != 0u ||
        f.reserved != 0u || f.byte_len > EC_WVID_MAX_PACKET_BYTES) {
      free(frames);
      return -6;
    }
    int is_kf = (f.flags & EC_WVID_FLAG_KEYFRAME) != 0u;
    if (i == 0u && !is_kf) { free(frames); return -7; }
    if (f.byte_offset > UINT64_MAX - (uint64_t)f.byte_len) { free(frames); return -8; }

    if (i == 0u) {
      if (f.byte_offset > EC_WVID_MAX_PACKET_GAP_BYTES) { free(frames); return -9; }
    } else {
      if (f.pts_ns < prev_pts) { free(frames); return -10; }
      if (f.byte_offset < prev_end || (f.byte_offset - prev_end) > EC_WVID_MAX_PACKET_GAP_BYTES) {
        free(frames);
        return -11;
      }
    }
    if (is_kf) { gop_start = f.byte_offset; kf_cnt++; }
    uint64_t cur_end = f.byte_offset + (uint64_t)f.byte_len;
    if (cur_end - gop_start > EC_WVID_MAX_GOP_BYTES) { free(frames); return -12; }
    if (bitstream_len_or_0 > 0u && cur_end > bitstream_len_or_0) { free(frames); return -13; }

    frames[i] = f;
    prev_pts  = f.pts_ns;
    prev_end  = cur_end;
  }

  out->version        = ver;
  out->flags          = hflgs;
  out->frame_count    = cnt;
  out->keyframe_count = kf_cnt;
  out->frames         = frames;
  return 0;
}

int ec_wvid_encode(
    const ec_wvid_frame_t *frames, uint32_t frame_count,
    uint64_t bitstream_len_or_0, uint8_t **out_buf, size_t *out_len) {
  if (!out_buf || !out_len || frame_count > EC_WVID_MAX_FRAMES) return -1;
  if (frame_count > 0u && !frames) return -1;
  *out_buf = NULL;
  *out_len = 0;

  size_t total = (size_t)EC_WVID_HEADER_SIZE + (size_t)frame_count * (size_t)EC_WVID_RECORD_SIZE;
  uint8_t *buf = (uint8_t *)calloc(1, total);
  if (!buf) return -2;

  memcpy(buf, "WVID", 4);
  ws_put_le16(buf + 4, EC_WVID_VERSION);
  ws_put_le16(buf + 6, EC_WVID_RECORD_SIZE);
  ws_put_le32(buf + 8, frame_count);
  ws_put_le32(buf + 12, 0u);

  for (uint32_t i = 0; i < frame_count; i++) {
    uint8_t *r = buf + EC_WVID_HEADER_SIZE + (size_t)i * EC_WVID_RECORD_SIZE;
    ws_put_le32(r + 0,  frames[i].frame_idx);
    ws_put_le32(r + 4,  frames[i].flags);
    ws_put_le64(r + 8,  (uint64_t)frames[i].pts_ns);
    ws_put_le64(r + 16, frames[i].byte_offset);
    ws_put_le32(r + 24, frames[i].byte_len);
    ws_put_le32(r + 28, frames[i].reserved);
  }

  // Fail-closed round-trip validation on encode (matches js/src/video.ts)
  ec_wvid_index_t check;
  int rc = ec_wvid_decode(buf, total, bitstream_len_or_0, &check);
  if (rc != 0) {
    free(buf);
    return rc;
  }
  ec_wvid_free(&check);
  *out_buf = buf;
  *out_len = total;
  return 0;
}

void ec_wvid_free(ec_wvid_index_t *idx) {
  if (!idx) return;
  free(idx->frames);
  memset(idx, 0, sizeof *idx);
}

int ec_wvid_enclosing_gop(
    const ec_wvid_index_t *idx, uint32_t frame_idx, ec_wvid_gop_t *out_gop) {
  if (!idx || !out_gop || !idx->frames || frame_idx >= idx->frame_count) return -1;
  uint32_t kf = frame_idx;
  while (kf > 0u && (idx->frames[kf].flags & EC_WVID_FLAG_KEYFRAME) == 0u) kf--;
  if ((idx->frames[kf].flags & EC_WVID_FLAG_KEYFRAME) == 0u) return -2;

  uint64_t start = idx->frames[kf].byte_offset;
  uint64_t end   = idx->frames[frame_idx].byte_offset + (uint64_t)idx->frames[frame_idx].byte_len;
  if (end < start || (end - start) > EC_WVID_MAX_GOP_BYTES) return -3;

  out_gop->keyframe_idx = kf;
  out_gop->frame_idx    = frame_idx;
  out_gop->byte_offset  = start;
  out_gop->byte_len     = end - start;
  out_gop->packet_count = frame_idx - kf + 1u;
  return 0;
}

// ===========================================================================
// 5. Canonical meta/identity & meta/overlay Builders
// ===========================================================================
typedef struct {
  const char *name;
  const char *sha256;
} ws_leaf_t;

static int ws_leaf_cmp(const void *a, const void *b) {
  const ws_leaf_t *la = (const ws_leaf_t *)a;
  const ws_leaf_t *lb = (const ws_leaf_t *)b;
  return ws_cmp_utf8_bytes(la->name, lb->name);
}

static int ws_build_identity_json(const ws_leaf_t *leaves_in, size_t n, char **out_json, size_t *out_len) {
  ws_leaf_t *sorted = NULL;
  if (n > 0u) {
    sorted = (ws_leaf_t *)malloc(n * sizeof *sorted);
    if (!sorted) return -1;
    memcpy(sorted, leaves_in, n * sizeof *sorted);
    qsort(sorted, n, sizeof *sorted, ws_leaf_cmp);
  }

  ws_sbuf_t b = {0};
  int rc = ws_sbuf_puts(&b, "{\"entries\":{");
  for (size_t i = 0; rc == 0 && i < n; i++) {
    if (i > 0u) rc = ws_sbuf_append(&b, ",", 1);
    if (rc == 0) rc = ws_sbuf_put_canon_str(&b, sorted[i].name);
    if (rc == 0) rc = ws_sbuf_append(&b, ":", 1);
    if (rc == 0) rc = ws_sbuf_put_canon_str(&b, sorted[i].sha256);
  }
  if (rc == 0) rc = ws_sbuf_puts(&b, "},\"leaf\":\"sha256\",\"v\":1}");
  free(sorted);
  if (rc != 0) { free(b.data); return -1; }
  *out_json = b.data;
  *out_len  = b.len;
  return 0;
}

static int ws_build_overlay_json(
    const char *parent_id, const char *parent_ep, const char *kind, int allow_override,
    char **out_json, size_t *out_len) {
  ws_sbuf_t b = {0};
  int rc = ws_sbuf_puts(&b, "{\"allow_override\":");
  if (rc == 0) rc = ws_sbuf_puts(&b, allow_override ? "true" : "false");
  if (rc == 0) rc = ws_sbuf_puts(&b, ",\"overlay_kind\":");
  if (rc == 0) rc = ws_sbuf_put_canon_str(&b, (kind && kind[0]) ? kind : "creative_retake");
  if (rc == 0) rc = ws_sbuf_puts(&b, ",\"parent_episode_id\":");
  if (rc == 0) rc = ws_sbuf_put_canon_str(&b, (parent_ep && parent_ep[0]) ? parent_ep : "parent");
  if (rc == 0) rc = ws_sbuf_puts(&b, ",\"parent_identity\":");
  if (rc == 0) rc = ws_sbuf_put_canon_str(&b, parent_id);
  if (rc == 0) rc = ws_sbuf_puts(&b, ",\"schema\":\"wshard.overlay.v1\"}");
  if (rc != 0) { free(b.data); return -1; }
  *out_json = b.data;
  *out_len  = b.len;
  return 0;
}

// ===========================================================================
// 6. W-SHARD v2 Writer Implementation (Atomic temp+rename)
// ===========================================================================
static _Atomic uint64_t g_tmp_seq = 0;

void ec_wshard_writer_init(ec_wshard_writer_t *w) {
  if (!w) return;
  memset(w, 0, sizeof *w);
  w->alignment = EC_WSHARD_ALIGN_DEFAULT;
}

void ec_wshard_writer_free(ec_wshard_writer_t *w) {
  if (!w) return;
  for (size_t i = 0; i < w->count; i++) {
    free(w->blocks[i].name);
    free(w->blocks[i].data);
  }
  free(w->blocks);
  memset(w, 0, sizeof *w);
}

int ec_wshard_writer_add_block(
    ec_wshard_writer_t *w, const char *name, uint16_t content_type,
    const void *data, size_t len) {
  if (!w || !name || !name[0]) return -1;
  size_t nlen = strlen(name);
  if (nlen > 0xFFFFu) return -2;
  if (len > 0u && !data) return -3;
  for (size_t i = 0; i < w->count; i++) {
    if (strcmp(w->blocks[i].name, name) == 0) return -4; // reject duplicate name
  }
  if (w->count == w->cap) {
    size_t ncap = w->cap ? w->cap * 2u : 16u;
    ec_wshard_pending_t *nb = (ec_wshard_pending_t *)realloc(w->blocks, ncap * sizeof *nb);
    if (!nb) return -5;
    w->blocks = nb;
    w->cap = ncap;
  }
  char *ncopy = (char *)malloc(nlen + 1u);
  uint8_t *dcopy = (uint8_t *)malloc(len > 0u ? len : 1u);
  if (!ncopy || !dcopy) { free(ncopy); free(dcopy); return -5; }
  memcpy(ncopy, name, nlen + 1u);
  if (len > 0u) memcpy(dcopy, data, len);

  ec_wshard_pending_t *e = &w->blocks[w->count++];
  memset(e, 0, sizeof *e);
  e->name         = ncopy;
  e->data         = dcopy;
  e->len          = len;
  e->content_type = content_type;
  e->checksum     = ec_wshard_crc32c(dcopy, len);
  ec_cowrie_sha256_hex(dcopy, len, e->sha256_hex);
  return 0;
}

int ec_wshard_writer_add_json(
    ec_wshard_writer_t *w, const char *name, const char *json, size_t len) {
  if (!json) return -1;
  size_t use_len = (len > 0u) ? len : strlen(json);
  return ec_wshard_writer_add_block(w, name, EC_WSHARD_CT_JSON, json, use_len);
}

int ec_wshard_writer_add_cowrie(
    ec_wshard_writer_t *w, const char *name, const void *data, size_t len) {
  return ec_wshard_writer_add_block(w, name, EC_WSHARD_CT_COWRIE, data, len);
}

int ec_wshard_writer_set_overlay_ex(
    ec_wshard_writer_t *w, const char *parent_identity_64,
    const char *parent_episode_id, const char *overlay_kind, int allow_override) {
  if (!w || !ws_is_hex64_lower(parent_identity_64)) return -1;
  if (!parent_episode_id || !parent_episode_id[0]) return -2;
  w->has_overlay = 1;
  memcpy(w->parent_identity, parent_identity_64, 65u);
  snprintf(w->parent_episode_id, sizeof w->parent_episode_id, "%s", parent_episode_id);
  snprintf(w->overlay_kind, sizeof w->overlay_kind, "%s",
           (overlay_kind && overlay_kind[0]) ? overlay_kind : "creative_retake");
  w->allow_override = allow_override ? 1 : 0;
  return 0;
}

int ec_wshard_writer_set_overlay(
    ec_wshard_writer_t *w, const char *parent_identity_64, const char *parent_episode_id) {
  return ec_wshard_writer_set_overlay_ex(w, parent_identity_64, parent_episode_id, "creative_retake", 0);
}

static uint64_t ws_align_up(uint64_t v, uint8_t align) {
  if (align == 0u) return v;
  uint64_t a = (uint64_t)align;
  return (v + a - 1u) & ~(a - 1u);
}

int ec_wshard_writer_seal_to_file(
    ec_wshard_writer_t *w, const char *path, char out_identity_hex_65[65]) {
  if (!w || !path || !path[0]) return -1;
  if (out_identity_hex_65) out_identity_hex_65[0] = '\0';

  // Emit meta/overlay before meta/identity when overlay is configured
  if (w->has_overlay) {
    int have_ov = 0;
    for (size_t i = 0; i < w->count; i++) {
      if (strcmp(w->blocks[i].name, "meta/overlay") == 0) { have_ov = 1; break; }
    }
    if (!have_ov) {
      char *ov_json = NULL; size_t ov_len = 0;
      if (ws_build_overlay_json(w->parent_identity, w->parent_episode_id,
                                w->overlay_kind, w->allow_override, &ov_json, &ov_len) != 0) {
        return -2;
      }
      int rc = ec_wshard_writer_add_json(w, "meta/overlay", ov_json, ov_len);
      free(ov_json);
      if (rc != 0) return rc;
    }
  }

  // Build canonical meta/identity over every block except meta/identity itself
  ws_leaf_t *leaves = (ws_leaf_t *)calloc(w->count > 0u ? w->count : 1u, sizeof *leaves);
  if (!leaves) return -3;
  size_t n_leaves = 0;
  for (size_t i = 0; i < w->count; i++) {
    if (strcmp(w->blocks[i].name, "meta/identity") == 0) continue;
    leaves[n_leaves].name   = w->blocks[i].name;
    leaves[n_leaves].sha256 = w->blocks[i].sha256_hex;
    n_leaves++;
  }
  char *ident_json = NULL; size_t ident_len = 0;
  int id_rc = ws_build_identity_json(leaves, n_leaves, &ident_json, &ident_len);
  free(leaves);
  if (id_rc != 0) return -4;

  // Replace or append meta/identity last
  int rc_add = -1;
  for (size_t i = 0; i < w->count; i++) {
    if (strcmp(w->blocks[i].name, "meta/identity") == 0) {
      uint8_t *nd = (uint8_t *)malloc(ident_len > 0u ? ident_len : 1u);
      if (!nd) { free(ident_json); return -5; }
      memcpy(nd, ident_json, ident_len);
      free(w->blocks[i].data);
      w->blocks[i].data         = nd;
      w->blocks[i].len          = ident_len;
      w->blocks[i].content_type = EC_WSHARD_CT_JSON;
      w->blocks[i].checksum     = ec_wshard_crc32c(nd, ident_len);
      ec_cowrie_sha256_hex(nd, ident_len, w->blocks[i].sha256_hex);
      rc_add = 0;
      break;
    }
  }
  if (rc_add != 0) {
    rc_add = ec_wshard_writer_add_json(w, "meta/identity", ident_json, ident_len);
  }
  char ep_id[65];
  ec_cowrie_sha256_hex(ident_json, ident_len, ep_id);
  free(ident_json);
  if (rc_add != 0) return rc_add;

  // Compute exact Shard v2 file layout (matches go/shard/shard_format.go)
  uint8_t align = w->alignment;
  if (align != 0u && align != 16u && align != 32u && align != 64u) align = EC_WSHARD_ALIGN_DEFAULT;
  uint32_t n = (uint32_t)w->count;
  uint32_t *name_offs = (uint32_t *)calloc(n > 0u ? n : 1u, sizeof *name_offs);
  uint64_t *data_offs = (uint64_t *)calloc(n > 0u ? n : 1u, sizeof *data_offs);
  if (!name_offs || !data_offs) { free(name_offs); free(data_offs); return -5; }

  uint64_t strtab_len = 0;
  for (uint32_t i = 0; i < n; i++) {
    name_offs[i] = (uint32_t)strtab_len;
    strtab_len += (uint64_t)strlen(w->blocks[i].name) + 1u; // NUL-terminated (Go parity)
  }
  uint64_t strtab_off   = (uint64_t)EC_WSHARD_HEADER_SIZE + (uint64_t)n * (uint64_t)EC_WSHARD_INDEX_ENTRY_SIZE;
  uint64_t data_sec_off = ws_align_up(strtab_off + strtab_len, align);
  uint64_t cur_off      = data_sec_off;
  for (uint32_t i = 0; i < n; i++) {
    cur_off = ws_align_up(cur_off, align);
    data_offs[i] = cur_off;
    cur_off += (uint64_t)w->blocks[i].len;
  }
  uint64_t total_size = cur_off;

  // Atomic temp file in same directory + rename
  char tmp_path[1024];
  uint64_t seq = atomic_fetch_add(&g_tmp_seq, 1u) + 1u;
  int pn = snprintf(tmp_path, sizeof tmp_path, "%s.tmp.%ld.%llu",
                    path, (long)getpid(), (unsigned long long)seq);
  if (pn <= 0 || (size_t)pn >= sizeof tmp_path) {
    free(name_offs); free(data_offs);
    return -6;
  }

  FILE *fp = fopen(tmp_path, "wb");
  if (!fp) { free(name_offs); free(data_offs); return -7; }

  uint8_t hdr[EC_WSHARD_HEADER_SIZE];
  memset(hdr, 0, sizeof hdr);
  memcpy(hdr, "SHRD", 4);
  hdr[4] = EC_WSHARD_VERSION;
  hdr[5] = EC_WSHARD_ROLE_WSHARD;
  ws_put_le16(hdr + 6, (uint16_t)(EC_WSHARD_FLAG_LITTLE_ENDIAN |
                                  EC_WSHARD_FLAG_HAS_CHECKSUMS |
                                  EC_WSHARD_FLAG_HAS_CONTENT_TYPES));
  hdr[8] = align;
  hdr[9] = EC_WSHARD_COMP_NONE;
  ws_put_le16(hdr + 10, EC_WSHARD_INDEX_ENTRY_SIZE);
  ws_put_le32(hdr + 12, n);
  ws_put_le64(hdr + 16, strtab_off);
  ws_put_le64(hdr + 24, data_sec_off);
  ws_put_le64(hdr + 32, 0ULL);
  ws_put_le64(hdr + 40, total_size);

  int ok = (fwrite(hdr, 1, sizeof hdr, fp) == sizeof hdr);
  for (uint32_t i = 0; ok && i < n; i++) {
    uint8_t ent[EC_WSHARD_INDEX_ENTRY_SIZE];
    size_t nlen = strlen(w->blocks[i].name);
    memset(ent, 0, sizeof ent);
    ws_put_le64(ent + 0,  ec_wshard_xxhash64(w->blocks[i].name, nlen));
    ws_put_le32(ent + 8,  name_offs[i]);
    ws_put_le16(ent + 12, (uint16_t)nlen);
    ws_put_le16(ent + 14, 0u); // uncompressed
    ws_put_le64(ent + 16, data_offs[i]);
    ws_put_le64(ent + 24, (uint64_t)w->blocks[i].len);
    ws_put_le64(ent + 32, (uint64_t)w->blocks[i].len);
    ws_put_le32(ent + 40, w->blocks[i].checksum);
    ws_put_le32(ent + 44, (uint32_t)w->blocks[i].content_type);
    ok = (fwrite(ent, 1, sizeof ent, fp) == sizeof ent);
  }
  for (uint32_t i = 0; ok && i < n; i++) {
    size_t nlen = strlen(w->blocks[i].name) + 1u;
    ok = (fwrite(w->blocks[i].name, 1, nlen, fp) == nlen);
  }

  static const uint8_t ZEROS[64] = {0};
  uint64_t pos = strtab_off + strtab_len;
  for (uint32_t i = 0; ok && i < n; i++) {
    while (ok && pos < data_offs[i]) {
      size_t pad = (data_offs[i] - pos > sizeof ZEROS) ? sizeof ZEROS : (size_t)(data_offs[i] - pos);
      ok = (fwrite(ZEROS, 1, pad, fp) == pad);
      pos += pad;
    }
    if (ok && w->blocks[i].len > 0u) {
      ok = (fwrite(w->blocks[i].data, 1, w->blocks[i].len, fp) == w->blocks[i].len);
      pos += w->blocks[i].len;
    }
  }

  if (ok && fflush(fp) != 0) ok = 0;
#ifndef _WIN32
  if (ok) (void)fsync(fileno(fp));
#endif
  if (fclose(fp) != 0) ok = 0;
  free(name_offs);
  free(data_offs);

#ifdef _WIN32
  int ren_rc = (ok && MoveFileExA(tmp_path, path, MOVEFILE_REPLACE_EXISTING) != 0) ? 0 : -1;
#else
  int ren_rc = (ok && rename(tmp_path, path) == 0) ? 0 : -1;
#endif
  if (ren_rc != 0) {
    unlink(tmp_path);
    return -8;
  }
  if (out_identity_hex_65) memcpy(out_identity_hex_65, ep_id, 65u);
  return 0;
}

// ===========================================================================
// 7. W-SHARD v2 Reader & Fail-Closed Verifier
// ===========================================================================
typedef struct { uint64_t start, end; } ws_span_t;
static int ws_span_cmp(const void *a, const void *b) {
  const ws_span_t *sa = (const ws_span_t *)a, *sb = (const ws_span_t *)b;
  if (sa->start < sb->start) return -1;
  if (sa->start > sb->start) return 1;
  return (sa->end < sb->end) ? -1 : (sa->end > sb->end ? 1 : 0);
}

void ec_wshard_reader_close(ec_wshard_reader_t *r) {
  if (!r) return;
  if (r->fp) fclose(r->fp);
  for (uint32_t i = 0; i < r->entry_count; i++) free(r->entries ? r->entries[i].name : NULL);
  free(r->entries);
  memset(r, 0, sizeof *r);
}

int ec_wshard_reader_open_file(ec_wshard_reader_t *r, const char *path) {
  if (!r || !path || !path[0]) return -1;
  memset(r, 0, sizeof *r);

  struct stat st;
  if (stat(path, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < (off_t)EC_WSHARD_HEADER_SIZE) {
    return -2;
  }
  uint64_t fsz = (uint64_t)st.st_size;
  FILE *fp = fopen(path, "rb");
  if (!fp) return -2;

  uint8_t hdr[EC_WSHARD_HEADER_SIZE];
  if (fread(hdr, 1, sizeof hdr, fp) != sizeof hdr) { fclose(fp); return -3; }
  if (memcmp(hdr, "SHRD", 4) != 0 || hdr[4] != EC_WSHARD_VERSION) { fclose(fp); return -4; }

  uint8_t  role   = hdr[5];
  uint16_t flags  = ws_get_le16(hdr + 6);
  uint8_t  align  = hdr[8];
  uint8_t  comp   = hdr[9];
  uint16_t esz    = ws_get_le16(hdr + 10);
  uint32_t count  = ws_get_le32(hdr + 12);
  uint64_t st_off = ws_get_le64(hdr + 16);
  uint64_t ds_off = ws_get_le64(hdr + 24);
  uint64_t tot_sz = ws_get_le64(hdr + 40);

  if ((role != EC_WSHARD_ROLE_WSHARD && role != EC_WSHARD_ROLE_WPACK) ||
      esz != EC_WSHARD_INDEX_ENTRY_SIZE ||
      (align != 0u && align != 16u && align != 32u && align != 64u) ||
      comp > EC_WSHARD_COMP_LZ4 || count > 10000000u) {
    fclose(fp);
    return -5;
  }
  if (tot_sz != 0u && tot_sz != fsz) { fclose(fp); return -6; }

  uint64_t idx_bytes = (uint64_t)count * (uint64_t)EC_WSHARD_INDEX_ENTRY_SIZE;
  if (st_off != (uint64_t)EC_WSHARD_HEADER_SIZE + idx_bytes ||
      ds_off < st_off || ds_off > fsz || (ds_off - st_off) > (100ULL << 20)) {
    fclose(fp);
    return -7;
  }
  size_t strtab_len = (size_t)(ds_off - st_off);
  uint8_t *idx_buf = (count > 0u) ? (uint8_t *)malloc((size_t)idx_bytes) : NULL;
  uint8_t *strtab  = (strtab_len > 0u) ? (uint8_t *)malloc(strtab_len) : NULL;
  ec_wshard_entry_t *entries = (count > 0u) ? (ec_wshard_entry_t *)calloc(count, sizeof *entries) : NULL;
  ws_span_t *spans = (count > 0u) ? (ws_span_t *)malloc((size_t)count * sizeof *spans) : NULL;
  if ((count > 0u && (!idx_buf || !entries || !spans)) || (strtab_len > 0u && !strtab)) {
    free(idx_buf); free(strtab); free(entries); free(spans); fclose(fp);
    return -8;
  }
  if ((count > 0u && fread(idx_buf, 1, (size_t)idx_bytes, fp) != (size_t)idx_bytes) ||
      (strtab_len > 0u && fread(strtab, 1, strtab_len, fp) != strtab_len)) {
    free(idx_buf); free(strtab); free(entries); free(spans); fclose(fp);
    return -9;
  }

  r->fp                  = fp;
  r->version             = hdr[4];
  r->role                = role;
  r->flags               = flags;
  r->alignment           = align;
  r->compression_default = comp;
  r->entry_count         = count;
  r->string_table_offset = st_off;
  r->data_section_offset = ds_off;
  r->total_file_size     = fsz;
  r->entries             = entries;

  size_t n_spans = 0;
  int bad = 0;
  for (uint32_t i = 0; i < count && !bad; i++) {
    const uint8_t *eb = idx_buf + (size_t)i * EC_WSHARD_INDEX_ENTRY_SIZE;
    ec_wshard_entry_t *e = &entries[i];
    e->name_hash    = ws_get_le64(eb + 0);
    uint32_t noff   = ws_get_le32(eb + 8);
    uint16_t nlen   = ws_get_le16(eb + 12);
    e->flags        = ws_get_le16(eb + 14);
    e->data_offset  = ws_get_le64(eb + 16);
    e->disk_size    = ws_get_le64(eb + 24);
    e->orig_size    = ws_get_le64(eb + 32);
    e->checksum     = ws_get_le32(eb + 40);
    e->content_type = (uint16_t)(ws_get_le32(eb + 44) & 0xFFFFu);

    if (nlen == 0u || (uint64_t)noff + (uint64_t)nlen > (uint64_t)strtab_len) { bad = -10; break; }
    e->name = (char *)malloc((size_t)nlen + 1u);
    if (!e->name) { bad = -8; break; }
    memcpy(e->name, strtab + noff, nlen);
    e->name[nlen] = '\0';

    if ((e->flags & EC_WSHARD_ENTRY_COMPRESSED) == 0u) {
      if ((e->flags & (EC_WSHARD_ENTRY_ZSTD | EC_WSHARD_ENTRY_LZ4)) != 0u || e->disk_size != e->orig_size) {
        bad = -11; break;
      }
    } else {
      if ((e->flags & EC_WSHARD_ENTRY_ZSTD) && (e->flags & EC_WSHARD_ENTRY_LZ4)) { bad = -11; break; }
    }
    if (e->disk_size > 0u) {
      if (e->data_offset < ds_off || e->data_offset > fsz || e->disk_size > fsz - e->data_offset) {
        bad = -12; break;
      }
      spans[n_spans].start = e->data_offset;
      spans[n_spans].end   = e->data_offset + e->disk_size;
      n_spans++;
    }
    for (uint32_t j = 0; j < i; j++) {
      if (entries[j].name_hash == e->name_hash && strcmp(entries[j].name, e->name) == 0) {
        bad = -13; break;
      }
    }
  }

  if (!bad && n_spans > 1u) {
    qsort(spans, n_spans, sizeof *spans, ws_span_cmp);
    for (size_t k = 1u; k < n_spans; k++) {
      if (spans[k].start < spans[k - 1u].end) { bad = -14; break; }
    }
  }

  free(idx_buf);
  free(strtab);
  free(spans);
  if (bad) { ec_wshard_reader_close(r); return bad; }
  return 0;
}

uint32_t ec_wshard_reader_block_count(const ec_wshard_reader_t *r) {
  return r ? r->entry_count : 0u;
}

const ec_wshard_entry_t *ec_wshard_reader_entry(const ec_wshard_reader_t *r, uint32_t idx) {
  return (r && idx < r->entry_count) ? &r->entries[idx] : NULL;
}

int ec_wshard_reader_find_block(const ec_wshard_reader_t *r, const char *name) {
  if (!r || !name || !name[0]) return -1;
  uint64_t h = ec_wshard_xxhash64(name, strlen(name));
  for (uint32_t i = 0; i < r->entry_count; i++) {
    if (r->entries[i].name_hash == h && strcmp(r->entries[i].name, name) == 0) return (int)i;
  }
  // Fallback scan in case an external writer had different name_hash
  for (uint32_t i = 0; i < r->entry_count; i++) {
    if (strcmp(r->entries[i].name, name) == 0) return (int)i;
  }
  return -1;
}

int ec_wshard_reader_read_block_at(
    const ec_wshard_reader_t *r, uint32_t idx, uint8_t **out_buf, size_t *out_len) {
  if (!r || !r->fp || !out_buf || !out_len || idx >= r->entry_count) return -1;
  *out_buf = NULL; *out_len = 0;
  const ec_wshard_entry_t *e = &r->entries[idx];
  if ((e->flags & EC_WSHARD_ENTRY_COMPRESSED) != 0u) return -2; // fail closed on unsupported outer codec
  if (e->disk_size > (512ULL << 20)) return -3;

  size_t sz = (size_t)e->disk_size;
  uint8_t *buf = (uint8_t *)malloc(sz > 0u ? sz : 1u);
  if (!buf) return -4;
  if (sz > 0u) {
    if (fseeko(r->fp, (off_t)e->data_offset, SEEK_SET) != 0 || fread(buf, 1, sz, r->fp) != sz) {
      free(buf);
      return -5;
    }
  }
  if ((r->flags & EC_WSHARD_FLAG_HAS_CHECKSUMS) != 0u) {
    if (ec_wshard_crc32c(buf, sz) != e->checksum) {
      free(buf);
      return -6; // CRC32C tamper/bit-rot detected!
    }
  }
  *out_buf = buf;
  *out_len = sz;
  return 0;
}

int ec_wshard_reader_read_block(
    const ec_wshard_reader_t *r, const char *name, uint8_t **out_buf, size_t *out_len) {
  int idx = ec_wshard_reader_find_block(r, name);
  return (idx >= 0) ? ec_wshard_reader_read_block_at(r, (uint32_t)idx, out_buf, out_len) : -1;
}

int ec_wshard_reader_read_range(
    const ec_wshard_reader_t *r, const char *name, uint64_t rel_offset, size_t len, void *out_buf) {
  int idx = ec_wshard_reader_find_block(r, name);
  if (idx < 0 || !out_buf) return -1;
  const ec_wshard_entry_t *e = &r->entries[idx];
  if ((e->flags & EC_WSHARD_ENTRY_COMPRESSED) != 0u) return -2;
  if (rel_offset > e->disk_size || (uint64_t)len > e->disk_size - rel_offset) return -3;
  if (len == 0u) return 0;
  if (fseeko(r->fp, (off_t)(e->data_offset + rel_offset), SEEK_SET) != 0) return -4;
  return (fread(out_buf, 1, len, r->fp) == len) ? 0 : -5;
}

int ec_wshard_reader_verify_identity(
    const ec_wshard_reader_t *r, const char *expected_hex_or_null, char out_identity_hex_65[65]) {
  if (out_identity_hex_65) out_identity_hex_65[0] = '\0';
  if (!r || !r->fp || r->entry_count == 0u) return -1;
  if (expected_hex_or_null && expected_hex_or_null[0] && !ws_is_hex64_lower(expected_hex_or_null)) {
    return -2;
  }

  ws_leaf_t *leaves = (ws_leaf_t *)calloc(r->entry_count, sizeof *leaves);
  char (*hashes)[65] = (char (*)[65])calloc(r->entry_count, sizeof *hashes);
  if (!leaves || !hashes) { free(leaves); free(hashes); return -3; }

  uint8_t *stored_ident = NULL;
  size_t   stored_len   = 0;
  size_t   n_leaves     = 0;
  int      err          = 0;

  for (uint32_t i = 0; i < r->entry_count; i++) {
    uint8_t *blk = NULL; size_t blen = 0;
    int rc = ec_wshard_reader_read_block_at(r, i, &blk, &blen);
    if (rc != 0) { err = rc - 10; break; }
    if (strcmp(r->entries[i].name, "meta/identity") == 0) {
      stored_ident = blk;
      stored_len   = blen;
    } else {
      ec_cowrie_sha256_hex(blk, blen, hashes[n_leaves]);
      leaves[n_leaves].name   = r->entries[i].name;
      leaves[n_leaves].sha256 = hashes[n_leaves];
      n_leaves++;
      free(blk);
    }
  }

  if (err == 0 && !stored_ident) err = -20;
  char *want_ident = NULL; size_t want_len = 0;
  if (err == 0 && ws_build_identity_json(leaves, n_leaves, &want_ident, &want_len) != 0) err = -21;
  if (err == 0 && (want_len != stored_len || memcmp(want_ident, stored_ident, want_len) != 0)) {
    err = -22; // meta/identity mismatch or non-canonical!
  }

  char got_id[65] = {0};
  if (err == 0) {
    ec_cowrie_sha256_hex(stored_ident, stored_len, got_id);
    if (expected_hex_or_null && expected_hex_or_null[0] && strcmp(got_id, expected_hex_or_null) != 0) {
      err = -23; // expected identity mismatch!
    }
  }

  free(want_ident);
  free(stored_ident);
  free(leaves);
  free(hashes);
  if (err == 0 && out_identity_hex_65) memcpy(out_identity_hex_65, got_id, 65u);
  return err;
}

int ec_wshard_reader_parse_overlay(const ec_wshard_reader_t *r, ec_wshard_overlay_t *out) {
  if (!r || !out) return -1;
  memset(out, 0, sizeof *out);
  int idx = ec_wshard_reader_find_block(r, "meta/overlay");
  if (idx < 0) return 0; // not an overlay (out->present == 0)

  uint8_t *buf = NULL; size_t len = 0;
  int rc = ec_wshard_reader_read_block_at(r, (uint32_t)idx, &buf, &len);
  if (rc != 0) return rc;
  char *js = (char *)malloc(len + 1u);
  if (!js) { free(buf); return -2; }
  memcpy(js, buf, len);
  js[len] = '\0';
  free(buf);

  ec_json_get_str(js, "schema",            out->schema,            sizeof out->schema,            "");
  ec_json_get_str(js, "parent_identity",   out->parent_identity,   sizeof out->parent_identity,   "");
  ec_json_get_str(js, "parent_episode_id", out->parent_episode_id, sizeof out->parent_episode_id, "");
  ec_json_get_str(js, "overlay_kind",      out->overlay_kind,      sizeof out->overlay_kind,      "");
  out->allow_override = ec_json_get_bool(js, "allow_override", 0);
  free(js);

  if (strcmp(out->schema, "wshard.overlay.v1") != 0 ||
      !ws_is_hex64_lower(out->parent_identity) ||
      !out->parent_episode_id[0] || !out->overlay_kind[0]) {
    memset(out, 0, sizeof *out);
    return -3;
  }
  out->present = 1;
  return 0;
}

int ec_wshard_reader_verify_overlay_link(
    const ec_wshard_reader_t *overlay_reader,
    const ec_wshard_reader_t *base_reader,
    char out_overlay_id_65[65],
    char out_base_id_65[65]) {
  if (!overlay_reader || !base_reader) return -1;
  char base_id[65] = {0}, ov_id[65] = {0};
  int rc = ec_wshard_reader_verify_identity(base_reader, NULL, base_id);
  if (rc != 0) return -10;
  rc = ec_wshard_reader_verify_identity(overlay_reader, NULL, ov_id);
  if (rc != 0) return -11;

  ec_wshard_overlay_t ov;
  rc = ec_wshard_reader_parse_overlay(overlay_reader, &ov);
  if (rc != 0 || !ov.present) return -12;
  if (strcmp(ov.parent_identity, base_id) != 0) return -13; // parent_identity mismatch!

  if (out_overlay_id_65) memcpy(out_overlay_id_65, ov_id, 65u);
  if (out_base_id_65)    memcpy(out_base_id_65, base_id, 65u);
  return 0;
}

// ===========================================================================
// 8. Cowrie v1.3.1 Twin Creative Take Cartridge Helper
// ===========================================================================
static uint16_t ws_modality_ct(const char *mod) {
  if (!mod) return EC_WSHARD_CT_BLOB;
  if (strcmp(mod, "video") == 0) return EC_WSHARD_CT_VIDEO;
  if (strcmp(mod, "image") == 0) return EC_WSHARD_CT_IMAGE;
  if (strcmp(mod, "audio") == 0 || strcmp(mod, "music") == 0) return EC_WSHARD_CT_AUDIO;
  return EC_WSHARD_CT_BLOB;
}

static const char *ws_modality_block(const char *mod) {
  if (!mod) return "aux/media";
  if (strcmp(mod, "video") == 0) return "signal/video";
  if (strcmp(mod, "image") == 0) return "signal/image";
  if (strcmp(mod, "audio") == 0 || strcmp(mod, "music") == 0) return "signal/audio/master";
  if (strcmp(mod, "3d") == 0)    return "aux/mesh.glb";
  return "aux/media";
}

int ec_wshard_seal_creative_take(
    const char *out_path, const ec_wshard_take_spec_t *spec, ec_wshard_take_receipt_t *out_receipt) {
  if (!out_path || !spec || !spec->episode_id || !spec->episode_id[0]) return -1;
  if (out_receipt) memset(out_receipt, 0, sizeof *out_receipt);
  ec_cowrie_init();
  pthread_once(&g_ws_cw_once, ws_cowrie_probe_once);

  ec_wshard_writer_t w;
  ec_wshard_writer_init(&w);
  int rc = 0;

  // 1. Standard W-SHARD v0.2 structural metadata (interoperable with Go/Python/TS viewer)
  static const char *META_WSHARD =
      "{\"endianness\":\"little\",\"format\":\"W-SHARD\",\"residual_edges\":\"pad\",\"version\":\"0.2\"}";
  rc = ec_wshard_writer_add_json(&w, "meta/wshard", META_WSHARD, strlen(META_WSHARD));

  ws_sbuf_t epb = {0};
  if (rc == 0) {
    char numbuf[32];
    snprintf(numbuf, sizeof numbuf, "%u", spec->wvid_frame_count);
    rc = ws_sbuf_puts(&epb, "{\"episode_id\":");
    if (rc == 0) rc = ws_sbuf_put_canon_str(&epb, spec->episode_id);
    if (rc == 0) rc = ws_sbuf_puts(&epb, ",\"length_T\":");
    if (rc == 0) rc = ws_sbuf_puts(&epb, numbuf);
    if (rc == 0) rc = ws_sbuf_puts(&epb, ",\"source\":\"eureka-creative\"}");
    if (rc == 0) rc = ec_wshard_writer_add_json(&w, "meta/episode", epb.data, epb.len);
    free(epb.data);
  }

  // 2. meta/channels (declares video channel when WVID is present, else empty array)
  const char *mod = (spec->modality && spec->modality[0]) ? spec->modality : "image";
  const char *mblk = (spec->media_block_name && spec->media_block_name[0])
                     ? spec->media_block_name : ws_modality_block(mod);
  uint16_t mct = spec->media_content_type ? spec->media_content_type : ws_modality_ct(mod);
  int has_wvid = (spec->wvid_frames && spec->wvid_frame_count > 0u) ? 1 : 0;

  if (rc == 0) {
    if (has_wvid) {
      int vw = spec->width > 0 ? spec->width : 832;
      int vh = spec->height > 0 ? spec->height : 480;
      int fps = spec->fps > 0 ? spec->fps : 24;
      int gop = spec->gop_size > 0 ? spec->gop_size : 30;
      const char *codec = (spec->codec && spec->codec[0]) ? spec->codec : "h264";
      char ch_json[640];
      snprintf(ch_json, sizeof ch_json,
          "{\"channels\":[{\"content_type\":\"video/%s\",\"dtype\":\"u8\",\"id\":\"video\","
          "\"index_block\":\"index/video\",\"length\":%u,\"modality\":\"video\","
          "\"shape\":[%d,%d,3],\"signal_block\":\"%s\","
          "\"video\":{\"codec\":\"%s\",\"fps\":%d,\"gop_size\":%d,\"height\":%d,"
          "\"pix_fmt\":\"yuv420p\",\"width\":%d}}]}",
          codec, spec->wvid_frame_count, vh, vw, mblk, codec, fps, gop, vh, vw);
      rc = ec_wshard_writer_add_json(&w, "meta/channels", ch_json, strlen(ch_json));
    } else {
      static const char *EMPTY_CH = "{\"channels\":[]}";
      rc = ec_wshard_writer_add_json(&w, "meta/channels", EMPTY_CH, strlen(EMPTY_CH));
    }
  }

  // 3. Optional media payload + WVID v1 keyframe index
  if (rc == 0 && spec->media_data && spec->media_len > 0u) {
    rc = ec_wshard_writer_add_block(&w, mblk, mct, spec->media_data, spec->media_len);
  }
  uint32_t wvid_kf = 0;
  if (rc == 0 && has_wvid) {
    uint8_t *wbuf = NULL; size_t wlen = 0;
    rc = ec_wvid_encode(spec->wvid_frames, spec->wvid_frame_count,
                        spec->media_len, &wbuf, &wlen);
    if (rc == 0) {
      rc = ec_wshard_writer_add_block(&w, "index/video", EC_WSHARD_CT_BLOB, wbuf, wlen);
      for (uint32_t i = 0; i < spec->wvid_frame_count; i++) {
        if (spec->wvid_frames[i].flags & EC_WVID_FLAG_KEYFRAME) wvid_kf++;
      }
    }
    free(wbuf);
  }

  // 4. Cowrie v1.3.1 aux/workflow.cowr (CONTENT_TYPE_COWRIE = 0x0003)
  uint8_t auth = spec->authority ? spec->authority : EC_COWRIE_AUTH_MODEL_SYNTH;
  uint8_t eff_auth = ec_cowrie_propagate_authority(auth, NULL, 0);
  int tainted = ec_cowrie_is_tainted(eff_auth);
  char cowr_cid[69] = {0};
  if (rc == 0) {
    ws_sbuf_t wb = {0};
    char nbuf[64];
    snprintf(nbuf, sizeof nbuf, "%u", (unsigned)eff_auth);
    rc = ws_sbuf_puts(&wb, "{\"authority\":");
    if (rc == 0) rc = ws_sbuf_puts(&wb, nbuf);
    if (rc == 0) rc = ws_sbuf_puts(&wb, ",\"modality\":");
    if (rc == 0) rc = ws_sbuf_put_canon_str(&wb, mod);
    if (rc == 0) rc = ws_sbuf_puts(&wb, ",\"prompt\":");
    if (rc == 0) rc = ws_sbuf_put_canon_str(&wb, spec->prompt ? spec->prompt : "");
    snprintf(nbuf, sizeof nbuf, ",\"seed\":%u,\"tainted\":%s,\"workflow\":",
             spec->seed, tainted ? "true" : "false");
    if (rc == 0) rc = ws_sbuf_puts(&wb, nbuf);
    const char *wf = (spec->workflow_json && spec->workflow_json[0] == '{') ? spec->workflow_json : "{}";
    if (rc == 0) rc = ws_sbuf_puts(&wb, wf);
    if (rc == 0) rc = ws_sbuf_puts(&wb, "}");

    if (rc == 0) {
      int encoded_cowr = 0;
      if (g_ws_cw.loaded) {
        ws_cw_buf_t frame = {0};
        if (g_ws_cw.encode_json((const uint8_t *)wb.data, wb.len, eff_auth, EC_COWRIE_EPI_OBSERVED, &frame) == 0 &&
            frame.data && frame.len > 0u) {
          uint8_t va = 0, ve = 0, cid34[34] = {0};
          if (g_ws_cw.frame_verify(frame.data, frame.len, &va, &ve, cid34) == 0) {
            ws_bytes_to_hex(cid34, 34, cowr_cid);
            rc = ec_wshard_writer_add_cowrie(&w, "aux/workflow.cowr", frame.data, frame.len);
            encoded_cowr = 1;
          }
        }
        if (frame.data) g_ws_cw.buf_free(frame);
      }
      if (!encoded_cowr) {
        ec_cowrie_sha256_hex(wb.data, wb.len, cowr_cid);
        rc = ec_wshard_writer_add_cowrie(&w, "aux/workflow.cowr", wb.data, wb.len);
      }
    }
    free(wb.data);
  }

  // 5. Optional meta/overlay retake linkage
  int is_ov = (spec->parent_identity && spec->parent_identity[0]) ? 1 : 0;
  if (rc == 0 && is_ov) {
    rc = ec_wshard_writer_set_overlay_ex(
        &w, spec->parent_identity,
        (spec->parent_episode_id && spec->parent_episode_id[0]) ? spec->parent_episode_id : "parent",
        spec->overlay_kind, 0);
  }

  // 6. Seal atomically -> episode_identity == Cowrie CWSP doc_cid verbatim!
  char ep_id[65] = {0};
  if (rc == 0) {
    rc = ec_wshard_writer_seal_to_file(&w, out_path, ep_id);
  }
  uint32_t blk_cnt = (uint32_t)w.count;
  ec_wshard_writer_free(&w);
  if (rc != 0) return rc;

  if (out_receipt) {
    struct stat st;
    memcpy(out_receipt->episode_identity, ep_id, 65u);
    if (is_ov) memcpy(out_receipt->parent_identity, spec->parent_identity, 65u);
    snprintf(out_receipt->cowrie_cid, sizeof out_receipt->cowrie_cid, "%s", cowr_cid);
    out_receipt->total_bytes    = (stat(out_path, &st) == 0) ? (uint64_t)st.st_size : 0u;
    out_receipt->block_count    = blk_cnt;
    out_receipt->wvid_frames    = has_wvid ? spec->wvid_frame_count : 0u;
    out_receipt->wvid_keyframes = wvid_kf;
    out_receipt->authority      = eff_auth;
    out_receipt->tainted        = tainted;
    out_receipt->is_overlay     = is_ov;
  }
  return 0;
}
