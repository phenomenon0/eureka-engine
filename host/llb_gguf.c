// llb_gguf.c: the engine reads its weights straight from a GGUF (LLB_GGUF=path).
//
// The engine still asks for pack bytes: one layer file (layers/blk.N.bin) or a
// range of the virtual pack.bin. This file derives the pack layout from the
// GGUF header alone (the layout tools/gguf2pack.c writes: tensors in file
// order, each at the next 64-aligned pack offset, zero gaps) and fills the
// asked range from the GGUF: pread for every type, plus the Q8_0 row-split
// ([f16 d][32 q] blocks -> [cols q][cols/32 d] rows, gguf2pack.c's loop) on N
// worker threads. Nothing is written to disk; no whole-model buffer.
//
// Two halves. The loader (gg_*) is C11 + POSIX + pthreads with no runtime
// dependency, so tools/gguf2/unit.c compiles this file alone. The effect glue
// (Gguf.read in gguf.bend) is under #ifdef CID_GGUF_READ: the Bend compiler
// splices this file after the runtime, which defines CID_GGUF_READ.
//
// Env: LLB_GGUF        the GGUF (required by the effect)
//      LLB_GGUF_THREADS worker threads (default 8)
//      LLB_GGUF_VERIFY  a manifest.json with sha256s (gguf2pack --sidecar-only
//                       --sha, or a pack's): after each region is in its block,
//                       read the block back (cuMemcpyDtoH on the GPU build),
//                       sha256 every whole tensor in it, print one line each,
//                       fail the load on a mismatch. Off the timed path.
//      LLB_LOAD_TRACE   each region's read and put times on stderr ("load: ...")

#ifndef _FILE_OFFSET_BITS
#define _FILE_OFFSET_BITS 64
#endif
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <sys/stat.h>
#include <unistd.h>

#define GG_ALIGN 64            // pack alignment (gguf2pack ALIGN)
#define GG_UNIT (16u << 20)    // work unit: bytes per worker read
#define GG_VIRT 0xFFFFFFFFu    // which = virtual pack.bin

// ---------------------------------------------------------------- sha256 (gguf2pack.c)

typedef struct {
  uint32_t h[8];
  uint64_t n;
  uint8_t b[64];
  size_t k;
} GgSha;

static const uint32_t GG_SK[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};

#define GG_ROR(x, r) ((x) >> (r) | (x) << (32 - (r)))

static void gg_sha_block(uint32_t *h, const uint8_t *p) {
  uint32_t w[64], a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], k = h[7];
  for (int i = 0; i < 16; i++)
    w[i] = (uint32_t)p[4 * i] << 24 | (uint32_t)p[4 * i + 1] << 16 | (uint32_t)p[4 * i + 2] << 8 | p[4 * i + 3];
  for (int i = 16; i < 64; i++) {
    uint32_t s0 = GG_ROR(w[i - 15], 7) ^ GG_ROR(w[i - 15], 18) ^ (w[i - 15] >> 3);
    uint32_t s1 = GG_ROR(w[i - 2], 17) ^ GG_ROR(w[i - 2], 19) ^ (w[i - 2] >> 10);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }
  for (int i = 0; i < 64; i++) {
    uint32_t t1 = k + (GG_ROR(e, 6) ^ GG_ROR(e, 11) ^ GG_ROR(e, 25)) + ((e & f) ^ (~e & g)) + GG_SK[i] + w[i];
    uint32_t t2 = (GG_ROR(a, 2) ^ GG_ROR(a, 13) ^ GG_ROR(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
    k = g, g = f, f = e, e = d + t1, d = c, c = b, b = a, a = t1 + t2;
  }
  h[0] += a, h[1] += b, h[2] += c, h[3] += d, h[4] += e, h[5] += f, h[6] += g, h[7] += k;
}

static void gg_sha_init(GgSha *s) {
  static const uint32_t h0[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                                 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  memcpy(s->h, h0, sizeof h0);
  s->n = 0, s->k = 0;
}

static void gg_sha_update(GgSha *s, const uint8_t *p, size_t n) {
  s->n += n;
  if (s->k) {
    while (n && s->k < 64) s->b[s->k++] = *p++, n--;
    if (s->k < 64) return;
    gg_sha_block(s->h, s->b), s->k = 0;
  }
  for (; n >= 64; p += 64, n -= 64) gg_sha_block(s->h, p);
  memcpy(s->b, p, n), s->k = n;
}

static void gg_sha_hex(GgSha *s, char out[65]) {
  uint64_t bits = s->n * 8;
  uint8_t pad = 0x80, z = 0, len[8];
  gg_sha_update(s, &pad, 1);
  while (s->k != 56) gg_sha_update(s, &z, 1);
  for (int i = 0; i < 8; i++) len[i] = (uint8_t)(bits >> (56 - 8 * i));
  gg_sha_update(s, len, 8);
  for (int i = 0; i < 8; i++) snprintf(out + 8 * i, 9, "%08x", s->h[i]);
}

// ---------------------------------------------------------------- the GGUF header

typedef struct {
  char *name;
  int q8;            // Q8_0: row-split on the way in
  uint64_t src;      // absolute GGUF offset
  uint64_t off;      // pack offset
  uint64_t bytes;    // same in both layouts
  uint64_t rb;       // row bytes (Q8_0 only)
  int layer;         // blk.N -> N, else -1
  uint32_t ty;       // the ggml type (tools/payload-moeany.patch: llb_gg_tensor)
  uint64_t ne0, ne1; // first two tensor dimensions (cols, rows) for draft loader
} GgT;

typedef struct {
  int fd;
  GgT *t;
  size_t nt;
  int nl;
  uint64_t *lo, *hi;  // layer N = pack [lo[N], hi[N])
  uint64_t pack_bytes;
} GgFile;

typedef struct {
  int fd, bad;
  uint64_t off;
  uint8_t *buf;
  size_t n, p;
} GgRd;

static void gg_rd_get(GgRd *r, void *dst, uint64_t k) {
  uint8_t *d = dst;
  while (k && !r->bad) {
    if (r->p == r->n) {
      r->off += r->n, r->p = 0;
      ssize_t got = pread(r->fd, r->buf, 1 << 20, (off_t)r->off);
      if (got <= 0) { r->bad = 1; r->n = 0; break; }
      r->n = (size_t)got;
    }
    size_t c = r->n - r->p < k ? r->n - r->p : (size_t)k;
    if (d) memcpy(d, r->buf + r->p, c), d += c;
    r->p += c, k -= c;
  }
}

static uint32_t gg_u32(GgRd *r) { uint32_t v = 0; gg_rd_get(r, &v, 4); return v; }
static uint64_t gg_u64(GgRd *r) { uint64_t v = 0; gg_rd_get(r, &v, 8); return v; }

// a GGUF string: kept (malloc, NUL-terminated) or skipped
static char *gg_str(GgRd *r, int keep) {
  uint64_t n = gg_u64(r);
  if (n > (1ull << 31)) { r->bad = 1; return NULL; }
  if (!keep) { gg_rd_get(r, NULL, n); return NULL; }
  char *s = malloc(n + 1);
  if (!s) { r->bad = 1; return NULL; }
  gg_rd_get(r, s, n), s[n] = 0;
  return s;
}

// GGUF metadata value types: size of the numeric ones (0 = string / array)
static const int GG_KV[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};

// skip one value of type t; the integer value if it is one of <= 8 bytes
static uint64_t gg_val(GgRd *r, uint32_t t) {
  if (t > 12) { r->bad = 1; return 0; }
  if (t == 8) { gg_str(r, 0); return 0; }
  if (t == 9) {
    uint32_t et = gg_u32(r);
    uint64_t n = gg_u64(r);
    if (et == 9 || et > 12) { r->bad = 1; return 0; }
    if (et == 8) for (uint64_t i = 0; i < n && !r->bad; i++) gg_str(r, 0);
    else {
      uint64_t esz = (uint64_t)GG_KV[et];
      if (esz == 0 || n > UINT64_MAX / esz) { r->bad = 1; return 0; }
      gg_rd_get(r, NULL, n * esz);
    }
    return 0;
  }
  uint64_t v = 0;
  gg_rd_get(r, &v, (uint64_t)GG_KV[t]);
  return v;
}

// ggml type id -> block bytes / elements (the types gguf2pack knows)
static int gg_type(uint32_t ty, int *bb, int *el) {
  static const struct { uint32_t id; int bb, el; } TY[] = {
      {0, 4, 1}, {1, 2, 1}, {8, 34, 32}, {11, 110, 256}, {12, 144, 256}, {13, 176, 256},
      {14, 210, 256}, {23, 136, 256}, {30, 2, 1}, {42, 18, 64}, {142, 34, 128}};
  for (size_t i = 0; i < sizeof TY / sizeof *TY; i++)
    if (TY[i].id == ty) { *bb = TY[i].bb, *el = TY[i].el; return 1; }
  return 0;
}

static int gg_fail(char *err, const char *fmt, ...) {
  va_list a;
  va_start(a, fmt);
  vsnprintf(err, 256, fmt, a);
  va_end(a);
  return -1;
}

// a routed-expert stack: "<...>_exps.weight" (gguf2pack.c is_exps)
static int gg_exps(const char *name) {
  size_t n = strlen(name);
  return n > 12 && !strcmp(name + n - 12, "_exps.weight");
}

// Parse the header of `path` into g: tensor table, pack offsets, layer
// ranges. Reads the header only. 0, or -1 with err (256 bytes) set.
static int gg_open(GgFile *g, const char *path, char *err) {
  memset(g, 0, sizeof *g);
  uint16_t one = 1;
  if (*(uint8_t *)&one != 1) return gg_fail(err, "big-endian host unsupported");
  g->fd = open(path, O_RDONLY);
  if (g->fd < 0) return gg_fail(err, "open %s: %s", path, strerror(errno));
  struct stat st;
  if (fstat(g->fd, &st)) return gg_fail(err, "stat %s: %s", path, strerror(errno));
  GgRd r = {g->fd, 0, 0, malloc(1 << 20), 0, 0};
  if (!r.buf) return gg_fail(err, "out of memory");
  char magic[4] = {0};
  gg_rd_get(&r, magic, 4);
  uint32_t ver = gg_u32(&r);
  if (memcmp(magic, "GGUF", 4) || (ver != 2 && ver != 3)) { free(r.buf); return gg_fail(err, "%s: not a GGUF v2/v3", path); }
  uint64_t nt = gg_u64(&r), nkv = gg_u64(&r), align = 32;
  if (nt > 1000000 || nkv > 1000000) { free(r.buf); return gg_fail(err, "%s: corrupt header counts", path); }
  for (uint64_t i = 0; i < nkv && !r.bad; i++) {
    char *key = gg_str(&r, 1);
    uint32_t t = gg_u32(&r);
    uint64_t v = gg_val(&r, t);
    if (key && !strcmp(key, "general.alignment") && t != 8 && t != 9) align = v;
    free(key);
  }
  g->nt = (size_t)nt;
  g->t = calloc(nt ? nt : 1, sizeof *g->t);
  if (!g->t) { free(r.buf); return gg_fail(err, "out of memory"); }
  for (size_t i = 0; i < g->nt && !r.bad; i++) {
    GgT *t = &g->t[i];
    t->name = gg_str(&r, 1);
    uint32_t nd = gg_u32(&r);
    if (r.bad || nd < 1 || nd > 4) { r.bad = 1; break; }
    // HARDEN E2: the element count is a product of file values; refuse one that does not fit (a wrapped product made a
    // small `bytes`, so the truncation check passed and a later read ran past the mapping)
    uint64_t ne[4], n = 1;
    for (uint32_t j = 0; j < nd; j++) {
      ne[j] = gg_u64(&r);
      if (ne[j] == 0 || ne[j] > ((uint64_t)1 << 40) || n > ((uint64_t)1 << 40) / ne[j]) { free(r.buf); return gg_fail(err, "%s: dimension %u out of range", t->name ? t->name : "?", j); }
      n *= ne[j];
    }
    uint32_t ty = gg_u32(&r);
    t->src = gg_u64(&r);
    int bb, el;
    if (!gg_type(ty, &bb, &el)) { free(r.buf); return gg_fail(err, "%s: ggml type %u unsupported", t->name, ty); }
    if (n % (uint64_t)el) { free(r.buf); return gg_fail(err, "%s: not a whole number of blocks", t->name); }
    t->bytes = n / (uint64_t)el * (uint64_t)bb;
    t->q8 = ty == 8;
    t->ty = ty;
    t->ne0 = ne[0];
    t->ne1 = nd >= 2 ? ne[1] : 1;
    if (t->q8) {
      // 2-D, or a 3-D expert stack (tools/payload-moeany.patch): row-split per ne[0]-wide row
      if (nd < 2 || nd > 3 || ne[0] % 32) { free(r.buf); return gg_fail(err, "%s: Q8_0 needs 2-D or 3-D, cols %% 32", t->name); }
      t->rb = ne[0] / 32 * 34;  // ne[0] = cols (GGUF ne is reversed)
    }
    unsigned L;
    int c = 0;
    t->layer = sscanf(t->name, "blk.%u.%n", &L, &c) == 1 && c > 0 && L <= 4096 ? (int)L : -1;
    // HARDEN E4: a layer number from the file sizes the lo/hi tables below
    if (c > 0 && t->layer < 0 && !strncmp(t->name, "blk.", 4)) { free(r.buf); return gg_fail(err, "%s: layer out of range", t->name); }
    if (t->layer >= g->nl) g->nl = t->layer + 1;
  }
  int bad = r.bad;
  uint64_t data = r.off + r.p;
  free(r.buf);
  if (bad) return gg_fail(err, "%s: header truncated or corrupt", path);
  // HARDEN E4: GGUF alignments are small powers of two; anything else is a corrupt header (and could wrap the rounding)
  if (!align || align > (1u << 20) || (align & (align - 1))) return gg_fail(err, "general.alignment %llu unsupported", (unsigned long long)align);
  data = (data + align - 1) / align * align;
  g->lo = malloc((size_t)(g->nl ? g->nl : 1) * 8), g->hi = malloc((size_t)(g->nl ? g->nl : 1) * 8);
  if (!g->lo || !g->hi) return gg_fail(err, "out of memory");
  for (int L = 0; L < g->nl; L++) g->lo[L] = UINT64_MAX, g->hi[L] = 0;
  uint64_t pos = 0;
  // A file with routed experts (a blk.N.*_exps.weight tensor, qwen35moe; tools/payload-moeany.patch)
  // takes gguf2pack.c moe_sidecar's virtual order: the non-layer tensors, each layer's trunk, then
  // every *_exps stack, file order within each group. A layer's range is its trunk only: the engine
  // never asks for the stacks (llb_host.c llb_moe_load reads them by name, llb_gg_tensor). Any
  // other file keeps file order, the layout before.
  size_t *ord = malloc((g->nt ? g->nt : 1) * sizeof *ord);
  if (!ord) return gg_fail(err, "out of memory");
  int moe = 0;
  for (size_t i = 0; i < g->nt; i++) {
    ord[i] = i;
    moe |= g->t[i].layer >= 0 && gg_exps(g->t[i].name);
  }
  if (moe) {
    for (size_t i = 1; i < g->nt; i++) {  // stable insertion sort by (layer, is_exps); -1 (heads) first
      size_t v = ord[i], j = i;
      int lv = g->t[v].layer, ev = lv >= 0 && gg_exps(g->t[v].name);
      while (j > 0) {
        const GgT *u = &g->t[ord[j - 1]];
        int lu = u->layer, eu = lu >= 0 && gg_exps(u->name);
        if (eu < ev || (eu == ev && lu <= lv)) break;
        ord[j] = ord[j - 1], j--;
      }
      ord[j] = v;
    }
  }
  for (size_t i = 0; i < g->nt; i++) {
    GgT *t = &g->t[i];
    // HARDEN E2: compare without sums that can wrap
    uint64_t size = (uint64_t)st.st_size;
    if (t->src > size || data > size - t->src || t->bytes > size - t->src - data) { free(ord); return gg_fail(err, "%s: data past the end of %s (truncated)", t->name, path); }
    t->src += data;
    if (t->src + t->bytes > size) { free(ord); return gg_fail(err, "%s: data past the end of %s (truncated)", t->name, path); }
  }
  for (size_t k = 0; k < g->nt; k++) {
    GgT *t = &g->t[ord[k]];
    pos += (GG_ALIGN - pos % GG_ALIGN) % GG_ALIGN;
    t->off = pos, pos += t->bytes;
    if (t->layer >= 0 && !(moe && gg_exps(t->name))) {
      if (t->off < g->lo[t->layer]) g->lo[t->layer] = t->off;
      if (t->off + t->bytes > g->hi[t->layer]) g->hi[t->layer] = t->off + t->bytes;
    }
  }
  if (moe) {  // the table in virtual order: gg_fill walks it with ascending offsets
    GgT *v = malloc((g->nt ? g->nt : 1) * sizeof *v);
    if (!v) { free(ord); return gg_fail(err, "out of memory"); }
    for (size_t k = 0; k < g->nt; k++) v[k] = g->t[ord[k]];
    free(g->t), g->t = v;
  }
  free(ord);
  g->pack_bytes = pos;
  for (int L = 0; L < g->nl; L++)
    if (g->lo[L] == UINT64_MAX) return gg_fail(err, "layer %d has no tensors", L);
  return 0;
}

// ---------------------------------------------------------------- filling a region

// one unit of work: pack bytes [a, b) of tensor t
typedef struct { const GgT *t; uint64_t a, b; } GgU;

typedef struct {
  int fd;
  uint64_t lo;
  uint8_t *dst;
  GgU *u;
  size_t nu;
  size_t next;  // shared, under mu
  pthread_mutex_t mu;
  int err;      // first errno
} GgJob;

static int gg_pread(int fd, uint8_t *p, size_t n, uint64_t at) {
  while (n) {
    ssize_t k = pread(fd, p, n, (off_t)at);
    if (k < 0 && errno == EINTR) continue;
    if (k <= 0) return k < 0 ? errno : EIO;
    p += k, n -= (size_t)k, at += (uint64_t)k;
  }
  return 0;
}

// Q8_0 row: [f16 d][32 q] x nb -> [32 q x nb][f16 d x nb] (gguf2pack.c)
static void gg_q8_row(uint8_t *o, const uint8_t *s, size_t rb) {
  size_t nb = rb / 34, cols = nb * 32;
  uint8_t *q = o, *d = o + cols;
  for (size_t j = 0; j < nb; j++) memcpy(q + 32 * j, s + 34 * j + 2, 32), memcpy(d + 2 * j, s + 34 * j, 2);
}

static int gg_unit(GgJob *J, const GgU *u, uint8_t *scr, uint8_t *row) {
  const GgT *t = u->t;
  uint8_t *out = J->dst + (u->a - J->lo);
  uint64_t a = u->a - t->off, b = u->b - t->off;  // tensor-relative
  if (!t->q8) return gg_pread(J->fd, out, (size_t)(b - a), t->src + a);
  // whole rows r0..r1 cover [a, b); rows are the same size in both layouts
  uint64_t rb = t->rb, r0 = a / rb, r1 = (b + rb - 1) / rb;
  int e = gg_pread(J->fd, scr, (size_t)((r1 - r0) * rb), t->src + r0 * rb);
  if (e) return e;
  for (uint64_t r = r0; r < r1; r++) {
    uint64_t ra = r * rb, rz = ra + rb;
    const uint8_t *s = scr + (r - r0) * rb;
    if (ra >= a && rz <= b) gg_q8_row(out + (ra - a), s, (size_t)rb);
    else {  // a partial row at either end of a virtual range
      gg_q8_row(row, s, (size_t)rb);
      uint64_t x = ra > a ? ra : a, y = rz < b ? rz : b;
      memcpy(out + (x - a), row + (x - ra), (size_t)(y - x));
    }
  }
  return 0;
}

static void *gg_worker(void *arg) {
  GgJob *J = arg;
  uint64_t maxrb = 0;
  for (size_t i = 0; i < J->nu; i++)
    if (J->u[i].t->q8 && J->u[i].t->rb > maxrb) maxrb = J->u[i].t->rb;
  uint8_t *scr = NULL, *row = NULL;
  if (maxrb && (!(scr = malloc(GG_UNIT + 2 * maxrb)) || !(row = malloc(maxrb)))) {
    pthread_mutex_lock(&J->mu);
    if (!J->err) J->err = ENOMEM;
    pthread_mutex_unlock(&J->mu);
  }
  for (;;) {
    pthread_mutex_lock(&J->mu);
    size_t i = J->err ? J->nu : J->next++;
    pthread_mutex_unlock(&J->mu);
    if (i >= J->nu) break;
    int e = gg_unit(J, &J->u[i], scr, row);
    if (e) {
      pthread_mutex_lock(&J->mu);
      if (!J->err) J->err = e;
      pthread_mutex_unlock(&J->mu);
    }
  }
  free(scr), free(row);
  return NULL;
}

// Pack bytes [lo, lo + n) into dst: tensors by pread (+ row-split for Q8_0)
// on `threads` workers, the alignment gaps zeroed. 0 or -1 with err.
static int gg_fill(const GgFile *g, uint64_t lo, uint64_t n, uint8_t *dst, int threads, char *err) {
  uint64_t hi = lo + n;
  if (hi > g->pack_bytes || hi < lo) return gg_fail(err, "range [%llu, +%llu) past the pack (%llu B)",
                                                    (unsigned long long)lo, (unsigned long long)n, (unsigned long long)g->pack_bytes);
  size_t cap = 0, nu = 0;
  GgU *u = NULL;
  uint64_t pos = lo;  // first byte not yet covered
  for (size_t i = 0; i < g->nt; i++) {
    const GgT *t = &g->t[i];
    uint64_t a = t->off > lo ? t->off : lo, b = t->off + t->bytes < hi ? t->off + t->bytes : hi;
    if (a >= b) continue;
    if (a > pos) memset(dst + (pos - lo), 0, (size_t)(a - pos));
    pos = b;
    // split into units of ~GG_UNIT; for Q8_0 at row boundaries
    uint64_t step = t->q8 ? (GG_UNIT / t->rb ? GG_UNIT / t->rb : 1) * t->rb : GG_UNIT;
    for (uint64_t x = a; x < b;) {
      uint64_t y = t->q8 ? t->off + ((x - t->off) / step + 1) * step : x + step;
      if (y > b) y = b;
      if (nu == cap) {
        GgU *v = realloc(u, (cap = cap ? cap * 2 : 256) * sizeof *u);
        if (!v) { free(u); return gg_fail(err, "out of memory"); }
        u = v;
      }
      u[nu++] = (GgU){t, x, y};
      x = y;
    }
  }
  if (hi > pos) memset(dst + (pos - lo), 0, (size_t)(hi - pos));
  GgJob J = {g->fd, lo, dst, u, nu, 0, PTHREAD_MUTEX_INITIALIZER, 0};
  if (threads < 1) threads = 1;
  if (threads > 64) threads = 64;
  pthread_t tid[64];
  int nt = 0;
  for (; nt < threads - 1; nt++)
    if (pthread_create(&tid[nt], NULL, gg_worker, &J)) break;
  gg_worker(&J);
  for (int i = 0; i < nt; i++) pthread_join(tid[i], NULL);
  free(u);
  if (J.err) return gg_fail(err, "read: %s", strerror(J.err));
  return 0;
}

// Resolve a request: layer `which` (its whole range; n must match, else the
// sidecar is for another GGUF), or GG_VIRT = virtual pack.bin [off, off + n).
static int gg_region(const GgFile *g, uint32_t which, uint64_t off, uint64_t n, uint64_t *lo, char *err) {
  if (which == GG_VIRT) {
    if (off > g->pack_bytes || n > g->pack_bytes - off) return gg_fail(err, "pack.bin [%llu, +%llu) past its %llu bytes: stale sidecar?",
                                                (unsigned long long)off, (unsigned long long)n, (unsigned long long)g->pack_bytes);
    *lo = off;
    return 0;
  }
  if (which >= (uint32_t)g->nl) return gg_fail(err, "layer %u: the GGUF has %d", which, g->nl);
  if (g->hi[which] - g->lo[which] != n)
    return gg_fail(err, "layer %u: %llu bytes asked, the GGUF has %llu: stale sidecar?", which, (unsigned long long)n,
                   (unsigned long long)(g->hi[which] - g->lo[which]));
  *lo = g->lo[which];
  return 0;
}

// The sha256 recorded for `name` in an indent=1 manifest (gguf2pack.c old_sha).
static int gg_manifest_sha(const char *m, const char *name, char out[65]) {
  char key[512];
  snprintf(key, sizeof key, "\n  \"%s\": {", name);
  const char *p = strstr(m, key), *s, *end;
  if (!p || !(s = strstr(p, "\"sha256\": \"")) || !(end = strchr(p + 1, '}')) || end < s) return 0;
  if (strlen(s + 11) < 64) return 0;
  memcpy(out, s + 11, 64), out[64] = 0;
  return out[0] != '"';  // an empty sha (sidecar without --sha) is no sha
}

static char *gg_slurp(const char *path) {
  FILE *f = fopen(path, "rb");
  if (!f) return NULL;
  size_t n = 0, cap = 1 << 16, k;
  char *p = malloc(cap);
  while (p && (k = fread(p + n, 1, cap - n - 1, f)) > 0)
    if ((n += k) + 1 == cap) p = realloc(p, cap *= 2);
  fclose(f);
  if (p) p[n] = 0;
  return p;
}

static int gg_threads(void) {
  const char *s = getenv("LLB_GGUF_THREADS");
  int n = s ? atoi(s) : 8;
  return n > 0 ? n : 8;
}

// ---------------------------------------------------------------- the effect

// ---------------------------------------------------------------- the mmproj (ENGINE-VISION V1)
//
// A second GGUF next to the backbone: the vision tower + merger (llama.cpp's "mmproj", clip.* keys, v.* / mm.*
// tensors). Unlike gg_open (the backbone's pack layout, metadata ignored), this one keeps the clip.* hparams and
// every tensor's shape, then validates the file against the exact tensor list clip.cpp loads for
// clip.projector_type = qwen3vl_merger (tools/mtmd/clip.cpp, PROJECTOR_TYPE_QWEN3VL; qwen3vl.cpp graph):
//   v.patch_embd.weight / .weight.1   [16,16,3,n_embd] F16  (conv3d split into its 2 temporal taps)
//   v.patch_embd.bias                 [n_embd]
//   v.position_embd.weight            [n_embd, (image_size/patch)^2]
//   v.blk.L.{ln1,ln2}.{weight,bias}   [n_embd]
//   v.blk.L.attn_qkv.{weight,bias}    [n_embd,3*n_embd] / [3*n_embd]
//   v.blk.L.attn_out.{weight,bias}    [n_embd,n_embd]   / [n_embd]
//   v.blk.L.ffn_up.{weight,bias}      [n_embd,n_ff]     / [n_ff]
//   v.blk.L.ffn_down.{weight,bias}    [n_ff,n_embd]     / [n_embd]
//   v.post_ln.{weight,bias}           [n_embd]
//   mm.0.{weight,bias}                [4*n_embd,4*n_embd] / [4*n_embd]
//   mm.2.{weight,bias}                [4*n_embd,proj_dim] / [proj_dim]      (proj_dim must == the backbone's n_embd)
// Anything else refuses: another projector type, DeepStack layers (Qwen3-VL/Omni; our Qwen3.5/3.8 targets have
// none), an extra or missing tensor, a shape off by one, a type other than F16/F32.
// Upload: F32 tensors are read as is; F16 is either kept raw (gg_mm_raw, for a GPU F16 path) or widened to F32
// exactly (gg_mm_f32; every F16 value is representable in F32).

#define GG_MM_MAXDIM 4

typedef struct {
  char *name;
  uint32_t ty;                // 0 = F32, 1 = F16
  uint32_t nd;
  uint64_t ne[GG_MM_MAXDIM];  // ggml order (ne[0] fastest), unused dims = 1
  uint64_t src;               // absolute file offset
  uint64_t rel;               // offset inside the data section (clip.cpp's "offset=")
  uint64_t bytes;
} GgMmT;

typedef struct {
  int fd;
  GgMmT *t;
  size_t nt;
  char proj[64], name[128];
  int has_vision, use_gelu, use_silu;
  uint32_t n_embd, n_ff, n_layer, n_head, proj_dim, image_size, patch, n_merge, min_px, max_px;
  float eps, mean[3], std[3];
  uint32_t n_deepstack;       // count of true in clip.vision.is_deepstack_layers
} GgMm;

static void gg_mm_close(GgMm *m) {
  if (m->t) for (size_t i = 0; i < m->nt; i++) free(m->t[i].name);
  free(m->t);
  if (m->fd > 0) close(m->fd);
  memset(m, 0, sizeof *m);
}

// one metadata value: numbers land in *u / *f, strings in str (truncated to cap), f32[3] arrays in a3,
// bool arrays counted into *ntrue
static void gg_mm_val(GgRd *r, uint32_t t, uint64_t *u, float *f, char *str, size_t cap, float *a3, uint32_t *ntrue) {
  if (t == 8) {
    char *s = gg_str(r, 1);
    if (s && str) snprintf(str, cap, "%s", s);
    free(s);
    return;
  }
  if (t == 9) {
    uint32_t et = gg_u32(r);
    uint64_t n = gg_u64(r);
    if (et == 9 || et > 12) { r->bad = 1; return; }
    for (uint64_t i = 0; i < n && !r->bad; i++) {
      if (et == 8) { gg_str(r, 0); continue; }
      uint64_t v = 0;
      gg_rd_get(r, &v, (uint64_t)GG_KV[et]);
      if (et == 6 && a3 && i < 3) { float x; uint32_t w = (uint32_t)v; memcpy(&x, &w, 4); a3[i] = x; }
      if (et == 7 && ntrue && v) (*ntrue)++;
    }
    return;
  }
  if (t > 12) { r->bad = 1; return; }
  uint64_t v = 0;
  gg_rd_get(r, &v, (uint64_t)GG_KV[t]);
  if (u) *u = v;
  if (f && t == 6) { uint32_t w = (uint32_t)v; memcpy(f, &w, 4); }
}

// Parse the header of an mmproj GGUF. 0, or -1 with err set. Validation is gg_mm_check's job.
static int gg_mm_open(GgMm *m, const char *path, char *err) {
  memset(m, 0, sizeof *m);
  m->fd = -1;
  uint16_t one = 1;
  if (*(uint8_t *)&one != 1) return gg_fail(err, "big-endian host unsupported");
  m->fd = open(path, O_RDONLY);
  if (m->fd < 0) return gg_fail(err, "open %s: %s", path, strerror(errno));
  struct stat st;
  if (fstat(m->fd, &st)) return gg_fail(err, "stat %s: %s", path, strerror(errno));
  GgRd r = {m->fd, 0, 0, malloc(1 << 20), 0, 0};
  if (!r.buf) return gg_fail(err, "out of memory");
  char magic[4] = {0};
  gg_rd_get(&r, magic, 4);
  uint32_t ver = gg_u32(&r);
  if (memcmp(magic, "GGUF", 4) || (ver != 2 && ver != 3)) { free(r.buf); return gg_fail(err, "%s: not a GGUF v2/v3", path); }
  uint64_t nt = gg_u64(&r), nkv = gg_u64(&r), align = 32;
  if (nt > 100000 || nkv > 100000) { free(r.buf); return gg_fail(err, "%s: corrupt header counts", path); }
  for (uint64_t i = 0; i < nkv && !r.bad; i++) {
    char *key = gg_str(&r, 1);
    uint32_t t = gg_u32(&r);
    uint64_t u = 0;
    float f = 0;
    const char *k = key ? key : "";
#define GG_MM_U(K, F) else if (!strcmp(k, K)) { gg_mm_val(&r, t, &u, NULL, NULL, 0, NULL, NULL); m->F = (uint32_t)u; }
    if (!strcmp(k, "clip.projector_type")) gg_mm_val(&r, t, NULL, NULL, m->proj, sizeof m->proj, NULL, NULL);
    else if (!strcmp(k, "general.name")) gg_mm_val(&r, t, NULL, NULL, m->name, sizeof m->name, NULL, NULL);
    else if (!strcmp(k, "general.alignment")) { gg_mm_val(&r, t, &u, NULL, NULL, 0, NULL, NULL); align = u; }
    else if (!strcmp(k, "clip.has_vision_encoder")) { gg_mm_val(&r, t, &u, NULL, NULL, 0, NULL, NULL); m->has_vision = (int)u; }
    else if (!strcmp(k, "clip.use_gelu")) { gg_mm_val(&r, t, &u, NULL, NULL, 0, NULL, NULL); m->use_gelu = (int)u; }
    else if (!strcmp(k, "clip.use_silu")) { gg_mm_val(&r, t, &u, NULL, NULL, 0, NULL, NULL); m->use_silu = (int)u; }
    GG_MM_U("clip.vision.embedding_length", n_embd)
    GG_MM_U("clip.vision.feed_forward_length", n_ff)
    GG_MM_U("clip.vision.block_count", n_layer)
    GG_MM_U("clip.vision.attention.head_count", n_head)
    GG_MM_U("clip.vision.projection_dim", proj_dim)
    GG_MM_U("clip.vision.image_size", image_size)
    GG_MM_U("clip.vision.patch_size", patch)
    GG_MM_U("clip.vision.spatial_merge_size", n_merge)
    GG_MM_U("clip.vision.image_min_pixels", min_px)
    GG_MM_U("clip.vision.image_max_pixels", max_px)
    else if (!strcmp(k, "clip.vision.attention.layer_norm_epsilon")) gg_mm_val(&r, t, NULL, &m->eps, NULL, 0, NULL, NULL);
    else if (!strcmp(k, "clip.vision.image_mean")) gg_mm_val(&r, t, NULL, NULL, NULL, 0, m->mean, NULL);
    else if (!strcmp(k, "clip.vision.image_std")) gg_mm_val(&r, t, NULL, NULL, NULL, 0, m->std, NULL);
    else if (!strcmp(k, "clip.vision.is_deepstack_layers")) gg_mm_val(&r, t, NULL, NULL, NULL, 0, NULL, &m->n_deepstack);
    else gg_val(&r, t);
#undef GG_MM_U
    (void)f;
    free(key);
  }
  m->nt = (size_t)nt;
  m->t = calloc(nt ? nt : 1, sizeof *m->t);
  if (!m->t) { free(r.buf); return gg_fail(err, "out of memory"); }
  for (size_t i = 0; i < m->nt && !r.bad; i++) {
    GgMmT *t = &m->t[i];
    t->name = gg_str(&r, 1);
    t->nd = gg_u32(&r);
    if (r.bad || t->nd < 1 || t->nd > GG_MM_MAXDIM) { r.bad = 1; break; }
    uint64_t n = 1;
    for (uint32_t j = 0; j < GG_MM_MAXDIM; j++) t->ne[j] = 1;
    // HARDEN E3: bounded dims, so n * 4 (and the F16 widening's n floats) cannot wrap
    for (uint32_t j = 0; j < t->nd; j++) {
      t->ne[j] = gg_u64(&r);
      if (t->ne[j] == 0 || t->ne[j] > ((uint64_t)1 << 36) || n > ((uint64_t)1 << 36) / t->ne[j]) { free(r.buf); return gg_fail(err, "mmproj: %s dimension %u out of range", t->name ? t->name : "?", j); }
      n *= t->ne[j];
    }
    t->ty = gg_u32(&r);
    t->rel = gg_u64(&r);
    t->bytes = t->ty == 0 ? n * 4 : t->ty == 1 ? n * 2 : 0;
#ifdef GG_MM_VISION_BF16
    if (t->ty == 30) t->bytes = n * 2;  // GGML_TYPE_BF16; vision loader converts to F16 on staging
#endif
  }
  int bad = r.bad;
  uint64_t data = r.off + r.p;
  free(r.buf);
  if (bad) return gg_fail(err, "%s: header truncated or corrupt", path);
  // HARDEN E4: GGUF alignments are small powers of two; anything else is a corrupt header (and could wrap the rounding)
  if (!align || align > (1u << 20) || (align & (align - 1))) return gg_fail(err, "general.alignment %llu unsupported", (unsigned long long)align);
  data = (data + align - 1) / align * align;
  for (size_t i = 0; i < m->nt; i++) {
    // HARDEN E3: every typed tensor (BF16 too, which the old check skipped), compared without sums that can wrap
    uint64_t size = (uint64_t)st.st_size, rel = m->t[i].rel, b = m->t[i].bytes;
    if (rel > size || data > size - rel || b > size - rel - data) return gg_fail(err, "%s: data past the end of %s", m->t[i].name, path);
    m->t[i].src = data + rel;
  }
  return 0;
}

static const GgMmT *gg_mm_find(const GgMm *m, const char *name) {
  for (size_t i = 0; i < m->nt; i++) if (!strcmp(m->t[i].name, name)) return &m->t[i];
  return NULL;
}

// one expected tensor: name, type rule (0 = F32, 1 = F16, 2 = F16 or F32), dims
static int gg_mm_want(const GgMm *m, char *err, int *seen, const char *name, int ty, uint32_t nd,
                      uint64_t a, uint64_t b, uint64_t c, uint64_t d) {
  const GgMmT *t = gg_mm_find(m, name);
  if (!t) return gg_fail(err, "mmproj: missing tensor %s", name);
  uint64_t want[4] = {a, b, c, d};
  int ok = t->nd == nd;
  for (int j = 0; j < 4; j++) ok &= t->ne[j] == want[j];
  if (!ok) return gg_fail(err, "mmproj: %s has shape [%llu,%llu,%llu,%llu] (nd %u), want [%llu,%llu,%llu,%llu] (nd %u)", name,
                          (unsigned long long)t->ne[0], (unsigned long long)t->ne[1], (unsigned long long)t->ne[2],
                          (unsigned long long)t->ne[3], t->nd, (unsigned long long)a, (unsigned long long)b,
                          (unsigned long long)c, (unsigned long long)d, nd);
  if (ty != 2 && (int)t->ty != ty) return gg_fail(err, "mmproj: %s is type %u, want %s", name, t->ty, ty ? "F16" : "F32");
  seen[t - m->t]++;
  return 0;
}

// Validate against clip.cpp's qwen3vl_merger list. n_embd_llm = the backbone's embedding width (0 = skip that
// check). 0, or -1 with err naming the first problem.
static int gg_mm_check(const GgMm *m, uint32_t n_embd_llm, char *err) {
  if (strcmp(m->proj, "qwen3vl_merger"))
    return gg_fail(err, "mmproj: clip.projector_type '%s' refused (this engine takes qwen3vl_merger only)", m->proj[0] ? m->proj : "(none)");
  for (size_t i = 0; i < m->nt; i++) {
#ifdef GG_MM_VISION_BF16
    if (m->t[i].ty != 0 && m->t[i].ty != 1 && m->t[i].ty != 30)
      return gg_fail(err, "mmproj: %s is unsupported ggml type %u", m->t[i].name, m->t[i].ty);
#else
    if (m->t[i].ty > 1) return gg_fail(err, "mmproj: %s is ggml type %u: the mmproj loader takes F32/F16 only", m->t[i].name, m->t[i].ty);
#endif
  }
  if (!m->has_vision) return gg_fail(err, "mmproj: clip.has_vision_encoder is false");
  if (m->n_deepstack) return gg_fail(err, "mmproj: %u DeepStack layers (Qwen3-VL/Omni tower) refused: F1 targets Qwen3.5/3.8 (no DeepStack)", m->n_deepstack);
  if (m->use_silu || !m->use_gelu) return gg_fail(err, "mmproj: ffn op is not GELU (use_gelu %d use_silu %d)", m->use_gelu, m->use_silu);
  if (!m->n_embd || !m->n_head || m->n_embd % m->n_head || !m->n_ff || !m->n_layer || !m->patch || !m->image_size ||
      m->image_size % m->patch)
    return gg_fail(err, "mmproj: incomplete or inconsistent clip.vision hparams");
  if (m->n_merge && m->n_merge != 2) return gg_fail(err, "mmproj: spatial_merge_size %u (want 2)", m->n_merge);
  if (n_embd_llm && m->proj_dim != n_embd_llm)
    return gg_fail(err, "mmproj: projection_dim %u != backbone n_embd %u (wrong mmproj for this model)", m->proj_dim, n_embd_llm);
  int *seen = calloc(m->nt ? m->nt : 1, sizeof *seen);
  if (!seen) return gg_fail(err, "out of memory");
  const uint64_t E = m->n_embd, F = m->n_ff, P = m->patch, G = (uint64_t)(m->image_size / m->patch);
  char nm[96];
  int rc = 0;
#define W(N, T, ND, A, B, C, D) if (!rc) rc = gg_mm_want(m, err, seen, N, T, ND, A, B, C, D)
#ifdef GG_MM_VISION_BF16
  W("v.patch_embd.weight", 2, 4, P, P, 3, E);
  W("v.patch_embd.weight.1", 2, 4, P, P, 3, E);
#else
  W("v.patch_embd.weight", 1, 4, P, P, 3, E);
  W("v.patch_embd.weight.1", 1, 4, P, P, 3, E);
#endif
  W("v.patch_embd.bias", 0, 1, E, 1, 1, 1);
  W("v.position_embd.weight", 2, 2, E, G * G, 1, 1);
  for (uint32_t L = 0; L < m->n_layer && !rc; L++) {
    static const char *nb[2] = {"ln1", "ln2"};
    for (int k = 0; k < 2; k++) {
      snprintf(nm, sizeof nm, "v.blk.%u.%s.weight", L, nb[k]); W(nm, 0, 1, E, 1, 1, 1);
      snprintf(nm, sizeof nm, "v.blk.%u.%s.bias", L, nb[k]);   W(nm, 0, 1, E, 1, 1, 1);
    }
    snprintf(nm, sizeof nm, "v.blk.%u.attn_qkv.weight", L); W(nm, 2, 2, E, 3 * E, 1, 1);
    snprintf(nm, sizeof nm, "v.blk.%u.attn_qkv.bias", L);   W(nm, 0, 1, 3 * E, 1, 1, 1);
    snprintf(nm, sizeof nm, "v.blk.%u.attn_out.weight", L); W(nm, 2, 2, E, E, 1, 1);
    snprintf(nm, sizeof nm, "v.blk.%u.attn_out.bias", L);   W(nm, 0, 1, E, 1, 1, 1);
    snprintf(nm, sizeof nm, "v.blk.%u.ffn_up.weight", L);   W(nm, 2, 2, E, F, 1, 1);
    snprintf(nm, sizeof nm, "v.blk.%u.ffn_up.bias", L);     W(nm, 0, 1, F, 1, 1, 1);
    snprintf(nm, sizeof nm, "v.blk.%u.ffn_down.weight", L); W(nm, 2, 2, F, E, 1, 1);
    snprintf(nm, sizeof nm, "v.blk.%u.ffn_down.bias", L);   W(nm, 0, 1, E, 1, 1, 1);
  }
  W("v.post_ln.weight", 0, 1, E, 1, 1, 1);
  W("v.post_ln.bias", 0, 1, E, 1, 1, 1);
  W("mm.0.weight", 2, 2, 4 * E, 4 * E, 1, 1);
  W("mm.0.bias", 0, 1, 4 * E, 1, 1, 1);
  W("mm.2.weight", 2, 2, 4 * E, m->proj_dim, 1, 1);
  W("mm.2.bias", 0, 1, m->proj_dim, 1, 1, 1);
#undef W
  for (size_t i = 0; i < m->nt && !rc; i++)
    if (seen[i] != 1) rc = gg_fail(err, "mmproj: unexpected tensor %s (not in clip.cpp's qwen3vl_merger list)", m->t[i].name);
  free(seen);
  return rc;
}

// IEEE half -> float, exact (subnormals, inf, nan included)
static float gg_h2f(uint16_t h) {
  uint32_t s = (uint32_t)(h >> 15) << 31, e = (h >> 10) & 31, f = h & 1023, w;
  if (e == 31) w = s | 0x7f800000u | (f << 13);
  else if (e) w = s | ((e + 112) << 23) | (f << 13);
  else if (!f) w = s;
  else {  // subnormal: normalize
    e = 113;
    while (!(f & 1024)) f <<= 1, e--;
    w = s | (e << 23) | ((f & 1023) << 13);
  }
  float x;
  memcpy(&x, &w, 4);
  return x;
}

// the tensor's bytes as stored (F16 stays F16), into dst (t->bytes)
static int gg_mm_raw(const GgMm *m, const GgMmT *t, void *dst, char *err) {
  if (gg_pread(m->fd, dst, (size_t)t->bytes, t->src)) return gg_fail(err, "%s: read failed", t->name);
  return 0;
}

// the tensor widened to F32, into dst (nelements floats)
static int gg_mm_f32(const GgMm *m, const GgMmT *t, float *dst, char *err) {
  uint64_t n = t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3];
  if (!t->ty) return gg_mm_raw(m, t, dst, err);
  uint16_t *h = malloc((size_t)t->bytes);
  if (!h) return gg_fail(err, "out of memory");
  if (gg_mm_raw(m, t, h, err)) { free(h); return -1; }
  for (uint64_t i = 0; i < n; i++) dst[i] = gg_h2f(h[i]);
  free(h);
  return 0;
}

#ifdef CID_GGUF_READ

// Gguf.read(which, off, n): one region into a Bytes. Like File.read_buf: the
// helper fills a malloc buffer, the loop puts it into the block (io_buf;
// cuMemcpyHtoD for a big one, so the CPU never writes the managed heap).

static GgFile gg_file;
static int gg_state;  // 0 unopened, 1 open, -1 failed
static char gg_err0[256];
static pthread_mutex_t gg_mu = PTHREAD_MUTEX_INITIALIZER;

// LLB_LOAD_TRACE: per-region load times on stderr (the read from the GGUF, then the put into the block)
static int gg_trace(void) {
  static int on = -1;
  if (on < 0) { const char* e = getenv("LLB_LOAD_TRACE"); on = e && *e && strcmp(e, "0"); }
  return on;
}
static double gg_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static void gguf_read_call(IoWork* w) {
  char err[256] = "";
  double t0 = gg_trace() ? gg_ms() : 0;
  uint32_t which = (uint32_t)w->hand;
  uint64_t n = w->size, lo = 0;
  pthread_mutex_lock(&gg_mu);
  if (!gg_state) {
    const char* path = getenv("LLB_GGUF");
    gg_state = !path || !*path ? (snprintf(gg_err0, sizeof gg_err0, "LLB_GGUF unset"), -1)
                               : gg_open(&gg_file, path, gg_err0) ? -1 : 1;
    if (gg_state > 0)
      fprintf(stderr, "gguf: weights from %s (%zu tensors, %d layers, pack_bytes %llu)\n", path, gg_file.nt,
              gg_file.nl, (unsigned long long)gg_file.pack_bytes);
  }
  int ok = gg_state > 0 ? !gg_region(&gg_file, which, (uint64_t)w->made, n, &lo, err)
                       : (snprintf(err, sizeof err, "%s", gg_err0), 0);
  pthread_mutex_unlock(&gg_mu);
  if (ok) ok = !gg_fill(&gg_file, lo, n, (uint8_t*)w->data, gg_threads(), err);
  if (gg_trace()) fprintf(stderr, "load: region %u %llu B read %.1f ms\n", which, (unsigned long long)n, gg_ms() - t0);
  w->made = (intptr_t)lo;
  if (!ok) {
    w->code = EIO;
    w->text = strdup(err);
  }
}

// tools/payload-moeany.patch: a tensor of the open LLB_GGUF by name, for llb_host.c's expert
// loader: its absolute file offset, bytes and ggml type, and the file's descriptor. 0 found.
int llb_gg_tensor(const char* name, uint64_t* src, uint64_t* bytes, uint32_t* ty, int* fd, const char** path) {
  if (gg_state <= 0) return -1;
  for (size_t i = 0; i < gg_file.nt; i++)
    if (!strcmp(gg_file.t[i].name, name)) {
      *src = gg_file.t[i].src, *bytes = gg_file.t[i].bytes, *ty = gg_file.t[i].ty, *fd = gg_file.fd;
      *path = getenv("LLB_GGUF");
      return 0;
    }
  return -1;
}

// Eureka v2 small-model draft loader (LLB_DRAFT_GGUF=<path>):
// Parses any dense Qwen3.5 GGUF (e.g. 0.8B Q4_K_M), builds the exact pack-order layer offset table,
// and fills a single host buffer (row-splitting Q8_0 on worker threads) ready for 1-shot GPU upload.
static void gg_close(GgFile* g) {
  if (g->fd >= 0) close(g->fd);
  if (g->t) {
    for (size_t i = 0; i < g->nt; i++) free(g->t[i].name);
    free(g->t);
  }
  free(g->lo);
  free(g->hi);
  memset(g, 0, sizeof *g);
  g->fd = -1;
}

static uint32_t gg_ty_to_fm(uint32_t ty) {
  switch (ty) {
    case 0: return 0;   // F32
    case 8: return 1;   // Q8_0
    case 1: return 2;   // F16
    case 12: return 3;  // Q4_K
    case 14: return 4;  // Q6_K
    case 13: return 9;  // Q5_K
    default: return 15;
  }
}

int llb_gg_load_draft(const char* path, uint32_t meta_out[16], uint64_t heads_out[4],
    uint64_t layer_base_out[64], uint32_t pt_out[64][20], uint8_t is_full_out[64],
    void** host_buf_out, size_t* bytes_out) {
  static const char* OFFS[20] = {
    "attn_norm.weight", "post_attention_norm.weight", "ffn_gate.weight", "ffn_up.weight",
    "ffn_down.weight", "attn_qkv.weight", "attn_gate.weight", "ssm_beta.weight",
    "ssm_alpha.weight", "ssm_a", "ssm_dt.bias", "ssm_conv1d.weight", "ssm_norm.weight",
    "ssm_out.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight",
    "attn_q_norm.weight", "attn_k_norm.weight", "attn_output.weight"
  };
  GgFile g;
  char err[256] = "";
  if (gg_open(&g, path, err) != 0) {
    fprintf(stderr, "LLB_DRAFT_GGUF: cannot open %s (%s)\n", path, err);
    return -1;
  }
  if (g.nl <= 0 || g.nl > 64 || g.pack_bytes == 0 || g.pack_bytes > (2ull << 30)) {
    fprintf(stderr, "LLB_DRAFT_GGUF: unsupported layer count (%d) or size (%llu)\n", g.nl, (unsigned long long)g.pack_bytes);
    gg_close(&g);
    return -1;
  }
  memset(meta_out, 0, 16 * sizeof(uint32_t));
  memset(heads_out, 0, 4 * sizeof(uint64_t));
  memset(layer_base_out, 0, 64 * sizeof(uint64_t));
  memset(pt_out, 0, 64 * 20 * sizeof(uint32_t));
  memset(is_full_out, 0, 64);
  for (int L = 0; L < g.nl; L++) layer_base_out[L] = g.lo[L];

  uint32_t d = 0, f = 0, nh = 0, nkv = 0, hd = 0, lkh = 0, lvh = 0, sd = 0, vocab = 0;
  uint32_t emb_fm = 15, out_fm = 15;
  uint64_t emb_off = 0, norm_off = 0, out_off = UINT64_MAX;
  uint64_t qkv_rows = 0, q_rows = 0, k_rows = 0;
  for (size_t i = 0; i < g.nt; i++) {
    const GgT* t = &g.t[i];
    uint32_t fm = gg_ty_to_fm(t->ty);
    if (!strcmp(t->name, "token_embd.weight")) {
      emb_off = t->off; emb_fm = fm; d = (uint32_t)t->ne0; vocab = (uint32_t)t->ne1;
    } else if (!strcmp(t->name, "output_norm.weight")) {
      norm_off = t->off;
    } else if (!strcmp(t->name, "output.weight")) {
      out_off = t->off; out_fm = fm;
    } else if (t->layer >= 0 && t->layer < g.nl) {
      int L = t->layer;
      const char* dot = strchr(t->name + 4, '.');
      if (!dot) continue;
      const char* suf = dot + 1;
      for (int s = 0; s < 20; s++) {
        if (!strcmp(suf, OFFS[s])) {
          uint64_t rel = t->off - g.lo[L];
          if (rel > 0x0fffffffull) { gg_close(&g); return -1; }
          pt_out[L][s] = (uint32_t)rel | (fm << 28);
          if (s == 2 && !f) f = (uint32_t)t->ne1;
          if (s == 17) { is_full_out[L] = 1; if (!hd) hd = (uint32_t)t->ne0; }
          if (s == 14 && !q_rows) q_rows = t->ne1;
          if (s == 15 && !k_rows) k_rows = t->ne1;
          if (s == 12 && !sd) sd = (uint32_t)t->ne0;
          if (s == 7 && !lvh) lvh = (uint32_t)t->ne1;
          if (s == 5 && !qkv_rows) qkv_rows = t->ne1;
          break;
        }
      }
    }
  }
  if (out_off == UINT64_MAX) { out_off = emb_off; out_fm = emb_fm; }  // tied embed/head (0.8B / 4B)
  if (hd > 0) { nh = (uint32_t)(q_rows / (2u * hd)); nkv = (uint32_t)(k_rows / hd); }
  if (sd > 0 && lvh > 0 && qkv_rows > (uint64_t)lvh * sd) {
    lkh = (uint32_t)((qkv_rows / sd - lvh) / 2u);
  }
  if (!d || !f || !nh || !nkv || hd != 256 || !lkh || !lvh || sd != 128 || !vocab) {
    fprintf(stderr, "LLB_DRAFT_GGUF: incomplete Qwen3.5 shape (d=%u f=%u nh=%u nkv=%u hd=%u lkh=%u lvh=%u sd=%u v=%u)\n",
      d, f, nh, nkv, hd, lkh, lvh, sd, vocab);
    gg_close(&g);
    return -1;
  }
  uint8_t* hbuf = malloc((size_t)g.pack_bytes);
  if (!hbuf) { gg_close(&g); return -1; }
  if (gg_fill(&g, 0, g.pack_bytes, hbuf, gg_threads(), err) != 0) {
    fprintf(stderr, "LLB_DRAFT_GGUF: load failed (%s)\n", err);
    free(hbuf);
    gg_close(&g);
    return -1;
  }
  meta_out[0] = (uint32_t)g.nl; meta_out[1] = d; meta_out[2] = f; meta_out[3] = nh;
  meta_out[4] = nkv; meta_out[5] = hd; meta_out[6] = lkh; meta_out[7] = lvh;
  meta_out[8] = sd; meta_out[9] = vocab; meta_out[10] = emb_fm; meta_out[11] = out_fm;
  heads_out[0] = emb_off; heads_out[1] = norm_off; heads_out[2] = out_off; heads_out[3] = g.pack_bytes;
  *host_buf_out = hbuf;
  *bytes_out = (size_t)g.pack_bytes;
  gg_close(&g);
  return 0;
}

// LLB_GGUF_VERIFY: the block read back, every whole tensor in [lo, lo + n)
// hashed and compared with the manifest's sha256. 0 ok, else mismatches.
static int gguf_verify(Env e, Term blk, uint64_t lo, uint64_t n, const char* man) {
  static char* m;
  if (!m && !(m = gg_slurp(man))) {
    fprintf(stderr, "gguf verify: cannot read %s\n", man);
    return 1;
  }
  const u8* p = (const u8*)(e.mem + term_peek(e, blk));
  size_t CH = 64u << 20;
  u8* tmp = malloc(CH);
  int bad = 0, seen = 0;
  for (size_t i = 0; i < gg_file.nt && tmp; i++) {
    const GgT* t = &gg_file.t[i];
    if (t->off < lo || t->off + t->bytes > lo + n) continue;
    GgSha s;
    gg_sha_init(&s);
    for (uint64_t k = 0; k < t->bytes; k += CH) {
      size_t c = t->bytes - k < CH ? (size_t)(t->bytes - k) : CH;
      const u8* at = p + (t->off - lo) + k;
#if BEND_CUDA
      if (io_gpu && cuMemcpyDtoH(tmp, (CUdeviceptr)(uintptr_t)at, c) == CUDA_SUCCESS) at = tmp;
#endif
      gg_sha_update(&s, at, c);
    }
    char got[65], want[65];
    gg_sha_hex(&s, got);
    int have = gg_manifest_sha(m, t->name, want), same = have && !strcmp(got, want);
    fprintf(stderr, "g1 %s %s %s\n", t->name, got, !have ? "NO-SHA" : same ? "ok" : "MISMATCH");
    bad += !same, seen++;
  }
  free(tmp);
  return bad + !tmp;
}

static Term gguf_read_pack(Env e, IoWork* w) {
  Term r;
  if (w->code) {
    r = io_fail(e, w->code, w->text);
  } else {
    StrParts out = str_alloc(e, w->size, 2);
    if (out.data && !err_seen(e.mem)) {
      double t0 = gg_trace() ? gg_ms() : 0;
      io_put((u8*)(e.mem + term_peek(e, out.data)), w->data, w->size);
      if (gg_trace()) fprintf(stderr, "load: put %llu B %.1f ms\n", (unsigned long long)w->size, gg_ms() - t0);
      const char* man = getenv("LLB_GGUF_VERIFY");
      if (man && *man && gguf_verify(e, out.data, (uint64_t)w->made, w->size, man)) {
        fprintf(stderr, "gguf verify: device bytes differ from %s\n", man);
        exit(1);
      }
    }
    r = io_done(e, str_view_owned(e, out));
  }
  free(w->data);
  free(w->text);
  w->text = NULL;
  return r;
}

Term gguf_read_run(Env e, Term* f, IoWork* w) {
  (void)e;
  w->hand = (intptr_t)(u32)f[0];
  w->made = (intptr_t)(u32)f[1];
  w->size = (u32)f[2];
  w->code = 0;
  w->text = NULL;
  if (w->size > (1ull << 31)) {
    return io_fail(e, EINVAL, "Gguf.read: region over 2^31 bytes");
  }
  w->data = io_mem(malloc(w->size ? w->size : 1));
  return io_work(w, gguf_read_call, gguf_read_pack);
}

static void __attribute__((constructor)) gguf_read_use(void) {
  io_eff(CID_GGUF_READ, gguf_read_run, 0);
}

#endif
