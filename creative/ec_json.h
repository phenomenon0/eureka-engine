// ec_json.h — Shared Zero-Dependency RFC-8259 JSON Cursor & Extractor for Eureka Creative Engine
// Replaces bespoke ad-hoc JSON scanners across ec_flow.c, ec_serve.c, ec_storage.c,
// ec_recipes.c, and ec_cowrie.c (pure C11/C++17 header-only; CUDA/Vulkan/Metal/Win32 safe).

#pragma once

#include <ctype.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

// Escape UTF-8 string into JSON string body (without surrounding quotes).
static inline void ec_json_esc(const char *src, char *dst, size_t cap) {
  if (!dst || cap == 0) return;
  size_t j = 0;
  for (size_t i = 0; src && src[i] && j + 2 < cap; i++) {
    unsigned char c = (unsigned char)src[i];
    if (c == '"' || c == '\\') {
      dst[j++] = '\\';
      dst[j++] = (char)c;
    } else if (c == '\n') {
      dst[j++] = '\\';
      dst[j++] = 'n';
    } else if (c == '\r') {
      dst[j++] = '\\';
      dst[j++] = 'r';
    } else if (c == '\t') {
      dst[j++] = '\\';
      dst[j++] = 't';
    } else if (c >= 0x20u) {
      dst[j++] = (char)c;
    }
  }
  dst[j] = '\0';
}

static inline void ec_json_skip_ws(const char **pp, const char *end) {
  const char *p = *pp;
  while ((!end || p < end) && *p &&
         (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) {
    p++;
  }
  *pp = p;
}

static inline int ec_hex_val(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

static inline int ec_utf8_encode_cp(uint32_t cp, char out[4]) {
  if (cp < 0x80u) { out[0] = (char)cp; return 1; }
  if (cp < 0x800u) {
    out[0] = (char)(0xC0u | (cp >> 6));
    out[1] = (char)(0x80u | (cp & 0x3Fu));
    return 2;
  }
  if (cp < 0x10000u) {
    out[0] = (char)(0xE0u | (cp >> 12));
    out[1] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
    out[2] = (char)(0x80u | (cp & 0x3Fu));
    return 3;
  }
  out[0] = (char)(0xF0u | (cp >> 18));
  out[1] = (char)(0x80u | ((cp >> 12) & 0x3Fu));
  out[2] = (char)(0x80u | ((cp >> 6) & 0x3Fu));
  out[3] = (char)(0x80u | (cp & 0x3Fu));
  return 4;
}

// Read a JSON string literal starting at *pp (skipping leading whitespace).
// Unescapes standard RFC-8259 escapes including \uXXXX and UTF-16 surrogate pairs.
// If out == NULL or cap == 0, validates and skips without writing.
// If out_len != NULL, receives decoded byte length written to out.
// Returns 0 on success, -1 on syntax error.
static inline int ec_json_read_str_len(
    const char **pp, const char *end, char *out, size_t cap, size_t *out_len) {
  ec_json_skip_ws(pp, end);
  const char *p = *pp;
  if ((end && p >= end) || *p != '"') return -1;
  p++;
  size_t n = 0;
  while ((!end || p < end) && *p && *p != '"') {
    char ch = *p++;
    if (ch == '\\') {
      if ((end && p >= end) || !*p) return -1;
      char esc = *p++;
      if (esc == 'u') {
        uint32_t cp = 0;
        for (int i = 0; i < 4; i++) {
          if ((end && p >= end) || !*p) return -1;
          int hv = ec_hex_val(*p++);
          if (hv < 0) return -1;
          cp = (cp << 4) | (uint32_t)hv;
        }
        if (cp >= 0xD800u && cp <= 0xDBFFu &&
            (!end || p + 6 <= end) && p[0] == '\\' && p[1] == 'u') {
          uint32_t lo = 0;
          int ok = 1;
          for (int i = 0; i < 4; i++) {
            int hv = ec_hex_val(p[2 + i]);
            if (hv < 0) { ok = 0; break; }
            lo = (lo << 4) | (uint32_t)hv;
          }
          if (ok && lo >= 0xDC00u && lo <= 0xDFFFu) {
            cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
            p += 6;
          }
        }
        char u8[4];
        int ul = ec_utf8_encode_cp(cp, u8);
        if (out && n + (size_t)ul < cap) {
          memcpy(out + n, u8, (size_t)ul);
          n += (size_t)ul;
        }
        continue;
      }
      switch (esc) {
        case 'n':  ch = '\n'; break;
        case 'r':  ch = '\r'; break;
        case 't':  ch = '\t'; break;
        case 'b':  ch = '\b'; break;
        case 'f':  ch = '\f'; break;
        case '"':
        case '\\':
        case '/':  ch = esc;  break;
        default:   ch = esc;  break;
      }
    }
    if (out && n + 1 < cap) out[n++] = ch;
  }
  if ((end && p >= end) || *p != '"') return -1;
  p++;
  if (out && cap > 0) out[n] = '\0';
  if (out_len) *out_len = n;
  *pp = p;
  return 0;
}

static inline int ec_json_read_str(const char **pp, const char *end, char *out, size_t cap) {
  return ec_json_read_str_len(pp, end, out, cap, NULL);
}

static inline int ec_json_read_num(const char **pp, const char *end, double *out) {
  ec_json_skip_ws(pp, end);
  const char *p = *pp;
  if ((end && p >= end) || !*p) return -1;
  char *ep = NULL;
  double v = strtod(p, &ep);
  if (ep == p || (end && ep > end)) return -1;
  *pp = ep;
  if (out) *out = v;
  return 0;
}

// Skip any single JSON value (string, object, array, number, bool, null) with bounded depth.
// Returns 0 on success, -1 on malformed input or depth overflow.
static inline int ec_json_skip_val(const char **pp, const char *end, int depth) {
  if (depth > 64) return -1;
  ec_json_skip_ws(pp, end);
  const char *p = *pp;
  if ((end && p >= end) || !*p) return -1;
  if (*p == '"') {
    return ec_json_read_str(pp, end, NULL, 0);
  }
  if (*p == '{') {
    p++;
    *pp = p;
    ec_json_skip_ws(pp, end);
    if ((!end || *pp < end) && **pp == '}') {
      (*pp)++;
      return 0;
    }
    while ((!end || *pp < end) && **pp) {
      if (ec_json_read_str(pp, end, NULL, 0) != 0) return -1;
      ec_json_skip_ws(pp, end);
      if ((end && *pp >= end) || **pp != ':') return -1;
      (*pp)++;
      if (ec_json_skip_val(pp, end, depth + 1) != 0) return -1;
      ec_json_skip_ws(pp, end);
      if ((!end || *pp < end) && **pp == ',') {
        (*pp)++;
        continue;
      }
      if ((!end || *pp < end) && **pp == '}') {
        (*pp)++;
        return 0;
      }
      return -1;
    }
    return -1;
  }
  if (*p == '[') {
    p++;
    *pp = p;
    ec_json_skip_ws(pp, end);
    if ((!end || *pp < end) && **pp == ']') {
      (*pp)++;
      return 0;
    }
    while ((!end || *pp < end) && **pp) {
      if (ec_json_skip_val(pp, end, depth + 1) != 0) return -1;
      ec_json_skip_ws(pp, end);
      if ((!end || *pp < end) && **pp == ',') {
        (*pp)++;
        continue;
      }
      if ((!end || *pp < end) && **pp == ']') {
        (*pp)++;
        return 0;
      }
      return -1;
    }
    return -1;
  }
  while ((!end || p < end) && *p &&
         *p != ',' && *p != '}' && *p != ']' &&
         *p != ' ' && *p != '\n' && *p != '\r' && *p != '\t') {
    p++;
  }
  if (p == *pp) return -1;
  *pp = p;
  return 0;
}

// Find a direct child key of a JSON object `{ ... }` (immune to nested objects/arrays & string contents).
// Returns pointer to the start of the value, and optionally sets *val_end to one-past-end of the value.
static inline const char *ec_json_find_key(
    const char *obj_s, const char *obj_e, const char *target_key, const char **val_end) {
  if (val_end) *val_end = NULL;
  if (!obj_s || !target_key || !target_key[0]) return NULL;
  const char *p = obj_s;
  ec_json_skip_ws(&p, obj_e);
  if ((obj_e && p >= obj_e) || *p != '{') return NULL;
  p++;
  while ((!obj_e || p < obj_e) && *p) {
    ec_json_skip_ws(&p, obj_e);
    if ((obj_e && p >= obj_e) || *p == '}') break;
    if (*p == ',') {
      p++;
      continue;
    }
    char k[128] = {0};
    if (ec_json_read_str(&p, obj_e, k, sizeof k) != 0) break;
    ec_json_skip_ws(&p, obj_e);
    if ((obj_e && p >= obj_e) || *p != ':') break;
    p++;
    ec_json_skip_ws(&p, obj_e);
    const char *vs = p;
    if (strcmp(k, target_key) == 0) {
      if (val_end) {
        const char *ve = vs;
        if (ec_json_skip_val(&ve, obj_e, 0) != 0) return NULL;
        *val_end = ve;
      }
      return vs;
    }
    if (ec_json_skip_val(&p, obj_e, 0) != 0) break;
  }
  return NULL;
}

// Return raw JSON value slice [out_s, out_s + out_len) for a direct child key.
static inline int ec_json_get_raw_val(
    const char *json, const char *key, const char **out_s, size_t *out_len) {
  if (out_s) *out_s = NULL;
  if (out_len) *out_len = 0;
  const char *ve = NULL;
  const char *vs = ec_json_find_key(json, NULL, key, &ve);
  if (!vs || !ve || ve < vs) return -1;
  if (out_s) *out_s = vs;
  if (out_len) *out_len = (size_t)(ve - vs);
  return 0;
}

static inline void ec_json_get_str(
    const char *json, const char *key, char *out, size_t cap, const char *def) {
  if (!out || cap == 0) return;
  if (def) {
    size_t dl = strlen(def);
    if (dl >= cap) dl = cap - 1;
    memcpy(out, def, dl);
    out[dl] = '\0';
  } else {
    out[0] = '\0';
  }
  const char *vs = ec_json_find_key(json, NULL, key, NULL);
  if (!vs || *vs != '"') return;
  const char *p = vs;
  ec_json_read_str(&p, NULL, out, cap);
}

static inline double ec_json_get_num(const char *json, const char *key, double def) {
  const char *vs = ec_json_find_key(json, NULL, key, NULL);
  if (!vs) return def;
  const char *p = vs;
  double v = def;
  return (ec_json_read_num(&p, NULL, &v) == 0) ? v : def;
}

static inline uint64_t ec_json_get_u64(const char *json, const char *key, uint64_t def) {
  const char *vs = ec_json_find_key(json, NULL, key, NULL);
  if (!vs || *vs < '0' || *vs > '9') return def;
  char *ep = NULL;
  unsigned long long v = strtoull(vs, &ep, 10);
  return (ep != vs) ? (uint64_t)v : def;
}

static inline int ec_json_get_bool(const char *json, const char *key, int def) {
  const char *vs = ec_json_find_key(json, NULL, key, NULL);
  if (!vs) return def;
  if (strncmp(vs, "true", 4) == 0) return 1;
  if (strncmp(vs, "false", 5) == 0) return 0;
  return def;
}

// Extract a JSON array of strings into a flat [max_n][stride] char buffer.
static inline int ec_json_get_str_array(
    const char *json, const char *key, char *out_flat, size_t stride, int max_n) {
  if (!json || !key || !out_flat || stride == 0 || max_n <= 0) return 0;
  const char *ae = NULL;
  const char *as = ec_json_find_key(json, NULL, key, &ae);
  if (!as || *as != '[' || !ae) return 0;
  const char *p = as + 1;
  int cnt = 0;
  while (p < ae && *p != ']' && cnt < max_n) {
    ec_json_skip_ws(&p, ae);
    if (p >= ae || *p == ']') break;
    if (*p == ',') {
      p++;
      continue;
    }
    if (*p == '"') {
      char *dst = out_flat + (size_t)cnt * stride;
      dst[0] = '\0';
      if (ec_json_read_str(&p, ae, dst, stride) != 0) break;
      if (dst[0]) cnt++;
    } else {
      if (ec_json_skip_val(&p, ae, 0) != 0) break;
    }
  }
  return cnt;
}

#ifdef __cplusplus
}
#endif
