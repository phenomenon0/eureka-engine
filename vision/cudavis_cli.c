// cudavis-cli: image -> Qwen3.5 vision embedding rows on CUDA (vitc.cu). Driver shape = the Mac's vitm_run.c.
//   cudavis-cli IMAGE MMPROJ [--out EMBD.f32 [--stamp MMPROJ_SHA256|auto]] [--max-tokens N] [--dump DIR ...] [--repeat R]
//   cudavis-cli --pre PRE.f32 NX NY MMPROJ ...   (a golden's preprocessed planar tensor instead of an image)
//   cudavis-cli --batch MMPROJ OUTDIR [--gemm seg|streams|cat] [--repeat R] [--max-batch B] IMG...
//   cudavis-cli --daemon [--mmproj MMPROJ] [--preload] [--idle-timeout SEC]
// --daemon keeps mmproj resident in GPU VRAM across newline-delimited stdin->stdout requests, with automatic idle VRAM
// unload (default 90 s or LLB_VIS_IDLE_SEC) and explicit UNLOAD command for VRAM broker cooperation.
#include "vitc.h"
#include "vpre.h"
#include <ctype.h>
#include <errno.h>
#ifndef _WIN32
#include <poll.h>
#else
#include <io.h>
#include <fcntl.h>
__declspec(dllimport) void* __stdcall GetStdHandle(unsigned long nStdHandle);
__declspec(dllimport) int __stdcall PeekNamedPipe(void* h, void* buf, unsigned long sz, unsigned long* nread, unsigned long* avail, unsigned long* left);
__declspec(dllimport) void __stdcall Sleep(unsigned long ms);
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static int mkdir_p(const char *dir) {
  if (!dir || !*dir) return -1;
  size_t n = strlen(dir);
  char *tmp = malloc(n + 1);
  if (!tmp) return -1;
  memcpy(tmp, dir, n + 1);
  for (char *p = tmp + 1; *p; p++) {
    if (*p == '/' || *p == '\\') {
      char sep = *p;
      *p = 0;
      if (mkdir(tmp, 0755) != 0 && errno != EEXIST) { free(tmp); return -1; }
      *p = sep;
    }
  }
  int rc = (mkdir(tmp, 0755) != 0 && errno != EEXIST) ? -1 : 0;
  free(tmp);
  if (rc == 0) {
    struct stat st;
    if (stat(dir, &st) != 0 || !S_ISDIR(st.st_mode)) rc = -1;
  }
  return rc;
}

void vitc_mem_info(size_t *fr, size_t *tot);  // vitc.cu: cudaMemGetInfo

typedef struct { const char *dir; FILE *man; char **names; int nn; } Ctx;

static int want(void *ud, const char *name) {
  Ctx *c = ud;
  if (!strcmp(name, "embd") || !c->nn) return 1;
  for (int i = 0; i < c->nn; i++) if (!strcmp(c->names[i], name)) return 1;
  return 0;
}
static void dumpf(void *ud, const char *name, const float *x, int ne0, int rows) {
  Ctx *c = ud;
  char p[1024];
  snprintf(p, sizeof p, "%s/%s.f32", c->dir, name);
  FILE *f = fopen(p, "wb");
  if (f) fwrite(x, sizeof(float), (size_t)ne0 * rows, f), fclose(f);
  fprintf(c->man, "%s\t%d\t%d\t1\t1\n", name, ne0, rows), fflush(c->man);
}
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static int cmpd(const void *a, const void *b) { double x = *(const double *)a, y = *(const double *)b; return (x > y) - (x < y); }

// ---------------------------------------------------------------- SHA-256 (streaming FIPS 180-4)
typedef struct {
  unsigned h[8];
  unsigned char buf[64];
  size_t buflen;
  unsigned long long total_bytes;
} Sha256;

static void sha256_block(unsigned h[8], const unsigned char blk[64]) {
  static const unsigned K[64] = {
    0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,
    0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
    0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,
    0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
    0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,
    0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
  unsigned w[64], a[8];
  for (int i = 0; i < 16; i++)
    w[i] = (unsigned)blk[4 * i] << 24 | (unsigned)blk[4 * i + 1] << 16 | (unsigned)blk[4 * i + 2] << 8 | blk[4 * i + 3];
#define ROR(x, n) ((x) >> (n) | (x) << (32 - (n)))
  for (int i = 16; i < 64; i++) {
    const unsigned s0 = ROR(w[i - 15], 7) ^ ROR(w[i - 15], 18) ^ (w[i - 15] >> 3);
    const unsigned s1 = ROR(w[i - 2], 17) ^ ROR(w[i - 2], 19) ^ (w[i - 2] >> 10);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }
  memcpy(a, h, sizeof a);
  for (int i = 0; i < 64; i++) {
    const unsigned S1 = ROR(a[4], 6) ^ ROR(a[4], 11) ^ ROR(a[4], 25), ch = (a[4] & a[5]) ^ (~a[4] & a[6]);
    const unsigned t1 = a[7] + S1 + ch + K[i] + w[i];
    const unsigned S0 = ROR(a[0], 2) ^ ROR(a[0], 13) ^ ROR(a[0], 22), mj = (a[0] & a[1]) ^ (a[0] & a[2]) ^ (a[1] & a[2]);
    a[7] = a[6], a[6] = a[5], a[5] = a[4], a[4] = a[3] + t1, a[3] = a[2], a[2] = a[1], a[1] = a[0], a[0] = t1 + S0 + mj;
  }
#undef ROR
  for (int i = 0; i < 8; i++) h[i] += a[i];
}

static void sha256_init(Sha256 *s) {
  static const unsigned iv[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
  memcpy(s->h, iv, sizeof iv);
  s->buflen = 0, s->total_bytes = 0;
}

static void sha256_update(Sha256 *s, const void *data, size_t len) {
  const unsigned char *p = data;
  s->total_bytes += len;
  if (s->buflen) {
    size_t take = 64 - s->buflen;
    if (take > len) take = len;
    memcpy(s->buf + s->buflen, p, take);
    s->buflen += take, p += take, len -= take;
    if (s->buflen == 64) sha256_block(s->h, s->buf), s->buflen = 0;
  }
  while (len >= 64) sha256_block(s->h, p), p += 64, len -= 64;
  if (len) memcpy(s->buf, p, len), s->buflen = len;
}

static void sha256_final(Sha256 *s, char hex[65]) {
  const unsigned long long bits = s->total_bytes * 8ULL;
  s->buf[s->buflen++] = 0x80;
  if (s->buflen > 56) {
    memset(s->buf + s->buflen, 0, 64 - s->buflen);
    sha256_block(s->h, s->buf);
    s->buflen = 0;
  }
  memset(s->buf + s->buflen, 0, 56 - s->buflen);
  for (int i = 0; i < 8; i++) s->buf[56 + i] = (unsigned char)(bits >> (8 * (7 - i)));
  sha256_block(s->h, s->buf);
  for (int i = 0; i < 8; i++) snprintf(hex + 8 * i, 9, "%08x", s->h[i]);
}

static void sha256_hex(const void *data, size_t len, char hex[65]) {
  Sha256 s;
  sha256_init(&s);
  sha256_update(&s, data, len);
  sha256_final(&s, hex);
}

static int sha256_file_hex(const char *path, char hex[65]) {
  FILE *f = fopen(path, "rb");
  if (!f) return -1;
  unsigned char *buf = malloc(1 << 20);
  if (!buf) { fclose(f); return -1; }
  Sha256 s;
  sha256_init(&s);
  size_t got;
  while ((got = fread(buf, 1, 1 << 20, f)) > 0) sha256_update(&s, buf, got);
  const int ferr = ferror(f);
  fclose(f), free(buf);
  if (ferr) return -1;
  sha256_final(&s, hex);
  return 0;
}

static int write_rows_and_stamp(const char *out, const char *mm, const char *stamp, const float *embd,
                                int nx, int ny, int nt, int pd, int *gx_out, int *gy_out, char *err) {
  const size_t ne = (size_t)nt * pd;
  FILE *f = fopen(out, "wb");
  if (!f || fwrite(embd, sizeof(float), ne, f) != ne) {
    if (f) fclose(f);
    snprintf(err, 256, "write %s failed", out);
    return -1;
  }
  fclose(f);
  const int gx = nx / 32, gy = ny / 32;
  if (gx_out) *gx_out = gx;
  if (gy_out) *gy_out = gy;
  if (stamp && *stamp) {
    if (gx * gy != nt) { snprintf(err, 256, "--stamp: grid %dx%d is not %d tokens", gx, gy, nt); return -1; }
    char hex[65], sp[4096];
    sha256_hex(embd, sizeof(float) * ne, hex);
    const size_t L = strlen(out);
    if (L < 5 || strcmp(out + L - 4, ".f32")) { snprintf(err, 256, "--stamp: --out must end in .f32"); return -1; }
    snprintf(sp, sizeof sp, "%.*s.json", (int)(L - 4), out);
    const char *base = mm;
    for (const char *p = mm; *p; p++) if (*p == '/' || *p == '\\') base = p + 1;
    FILE *j = fopen(sp, "wb");
    if (!j) { snprintf(err, 256, "--stamp: cannot write %.200s", sp); return -1; }
    fprintf(j, "{\n \"kind\": \"llb-tower-rows-v1\",\n \"mmproj_sha256\": \"%s\",\n \"mmproj\": \"%s\",\n \"nx\": %d,\n \"ny\": %d,\n"
               " \"d\": %d,\n \"rows_sha256\": \"%s\"\n}\n", stamp, base, gx, gy, pd, hex);
    fclose(j);
  }
  return 0;
}

// ---------------------------------------------------------------- batch_main (CHAIN-2-1-3 Stage 2)
static int batch_main(int argc, char **argv) {
  if (argc < 5) { fprintf(stderr, "usage: cudavis-cli --batch MMPROJ OUTDIR [--gemm seg|streams|cat] [--repeat R] [--max-batch B] IMG...\n"); return 1; }
  const char *mm = argv[2], *dir = argv[3];
  int seg = 1, rep = 1, mb = 0, i = 4;
  for (; i < argc && !strncmp(argv[i], "--", 2); i++) {
    if (!strcmp(argv[i], "--gemm") && i + 1 < argc) i++, seg = !strcmp(argv[i], "cat") ? 0 : !strcmp(argv[i], "streams") ? 2 : 1;
    else if (!strcmp(argv[i], "--repeat") && i + 1 < argc) rep = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--max-batch") && i + 1 < argc) mb = atoi(argv[++i]);
    else { fprintf(stderr, "unknown argument %s\n", argv[i]); return 1; }
  }
  const int n = argc - i;
  if (n < 1) { fprintf(stderr, "--batch: no images\n"); return 1; }
  if (mb <= 0 || mb > n) mb = n;
  char err[256] = {0}, p[1200];
  if (mkdir_p(dir) != 0) return 2;
  VitcW *w = vitc_load(mm, 0, err);
  if (!w) { fprintf(stderr, "vitc_load: %s\n", err); return 2; }
  VImg *rs = calloc(n, sizeof *rs);
  const uint8_t **rgbs = calloc(n, sizeof *rgbs);
  float **es = calloc(n, sizeof *es), **eb = calloc(n, sizeof *eb);
  int *nx = calloc(n, sizeof *nx), *ny = calloc(n, sizeof *ny);
  size_t *ne = calloc(n, sizeof *ne);
  long tok = 0;
  VPreCfg pc;
  vpre_cfg_default(&pc);
  for (int k = 0; k < n; k++) {
    if (vpre_image_rgb(&pc, argv[i + k], &rs[k], err)) { fprintf(stderr, "%s: %s\n", argv[i + k], err); return 2; }
    rgbs[k] = rs[k].rgb, nx[k] = rs[k].nx, ny[k] = rs[k].ny;
    ne[k] = (size_t)vitc_n_tokens(w, nx[k], ny[k]) * vitc_proj_dim(w), tok += vitc_n_tokens(w, nx[k], ny[k]);
    es[k] = malloc(sizeof(float) * ne[k]), eb[k] = malloc(sizeof(float) * ne[k]);
  }
  VitOpt o = {1, 0, NULL, NULL, NULL};
  double *ts = malloc(sizeof(double) * rep), *tb = malloc(sizeof(double) * rep);
  size_t act_s = 0, act_b = 0, fr0, fr1, tot;
  int same = 0;
  for (int r = 0; r < rep; r++) {
    double a = now();
    for (int k = 0; k < n; k++)
      if (vitc_encode_rgb(w, rgbs[k], pc.mean, pc.std, nx[k], ny[k], &o, es[k], err)) {
        fprintf(stderr, "vitc_encode_rgb %d: %s\n", k, err);
        return 2;
      }
    ts[r] = now() - a;
    if (vitc_act_bytes(w) > act_s) act_s = vitc_act_bytes(w);
    a = now();
    for (int k0 = 0; k0 < n; k0 += mb) {
      const int m = n - k0 < mb ? n - k0 : mb;
      if (vitc_encode_rgb_batch(w, m, rgbs + k0, pc.mean, pc.std, nx + k0, ny + k0, seg, eb + k0, err)) {
        fprintf(stderr, "vitc_encode_rgb_batch: %s\n", err);
        return 2;
      }
    }
    tb[r] = now() - a;
    if (vitc_act_bytes(w) > act_b) act_b = vitc_act_bytes(w);
    if (r == 0) {
      vitc_mem_info(&fr0, &tot);
      for (int k = 0; k < n; k++) {
        const int eq = !memcmp(es[k], eb[k], sizeof(float) * ne[k]);
        same += eq;
        FILE *f;
        snprintf(p, sizeof p, "%s/single-%d.f32", dir, k);
        if ((f = fopen(p, "wb"))) fwrite(es[k], 4, ne[k], f), fclose(f);
        snprintf(p, sizeof p, "%s/batch-%d.f32", dir, k);
        if ((f = fopen(p, "wb"))) fwrite(eb[k], 4, ne[k], f), fclose(f);
        printf("img\t%d\t%s\t%dx%d\t%d tokens\t%s\n", k, argv[i + k], nx[k], ny[k], vitc_n_tokens(w, nx[k], ny[k]),
               eq ? "BYTE-IDENTICAL" : "DIFFER");
      }
    }
  }
  vitc_mem_info(&fr1, &tot);
  qsort(ts, rep, sizeof *ts, cmpd), qsort(tb, rep, sizeof *tb, cmpd);
  const double ms = ts[(rep - 1) / 2], mb_ = tb[(rep - 1) / 2];
  printf("verdict\t%d/%d BYTE-IDENTICAL\tgemm %s\tmax-batch %d\n", same, n, seg == 2 ? "streams" : seg ? "seg" : "cat", mb);
  printf("time\tserial %.2f ms (%.2f img/s)\tbatch %.2f ms (%.2f img/s)\tspeedup %.3fx\t(median of %d, %ld tokens)\n",
         ms * 1e3, n / ms, mb_ * 1e3, n / mb_, ms / mb_, rep, tok);
  printf("mem\tweights %.1f MiB\tact single-max %.1f MiB\tact after batch %.1f MiB\tdevice free %.1f MiB of %.1f\n",
         vitc_weight_bytes(w) / 1048576.0, act_s / 1048576.0, act_b / 1048576.0, fr1 / 1048576.0, tot / 1048576.0);
  (void)fr0;
  for (int k = 0; k < n; k++) vpre_free(&rs[k]), free(es[k]), free(eb[k]);
  free(rs), free(rgbs), free(es), free(eb), free(nx), free(ny), free(ne), free(ts), free(tb);
  vitc_free(w);
  return same == n ? 0 : 3;
}

// ---------------------------------------------------------------- Resident Daemon Mode (--daemon)
// Minimal self-contained JSON helpers for single-line daemon IPC:
static const char *j_skip_ws(const char *p) { while (p && *p && (unsigned char)*p <= ' ') p++; return p; }

static const char *j_parse_str(const char *p, char *out, size_t cap) {
  if (!p || *p != '"') return NULL;
  p++;
  size_t w = 0;
  while (*p && *p != '"') {
    unsigned char ch = (unsigned char)*p++;
    if (ch == '\\') {
      if (!*p) return NULL;
      char e = *p++;
      switch (e) {
        case '"': ch = '"'; break;
        case '\\': ch = '\\'; break;
        case '/': ch = '/'; break;
        case 'n': ch = '\n'; break;
        case 'r': ch = '\r'; break;
        case 't': ch = '\t'; break;
        default: ch = (unsigned char)e; break;
      }
    }
    if (w + 1 < cap) out[w++] = (char)ch;
  }
  if (*p != '"') return NULL;
  if (cap) out[w] = 0;
  return p + 1;
}

static const char *j_find_key(const char *json, const char *key) {
  const size_t klen = strlen(key);
  const char *p = json;
  while (p && *p) {
    p = strchr(p, '"');
    if (!p) return NULL;
    char kbuf[128];
    const char *after = j_parse_str(p, kbuf, sizeof kbuf);
    if (!after) return NULL;
    const char *c = j_skip_ws(after);
    if (c && *c == ':' && strlen(kbuf) == klen && !strcmp(kbuf, key)) return j_skip_ws(c + 1);
    p = after;
  }
  return NULL;
}

static int j_get_str(const char *json, const char *key, char *out, size_t cap) {
  const char *v = j_find_key(json, key);
  if (!v || *v != '"') return 0;
  return j_parse_str(v, out, cap) != NULL;
}

static int j_get_int(const char *json, const char *key, int defv) {
  const char *v = j_find_key(json, key);
  if (!v || (!isdigit((unsigned char)*v) && *v != '-')) return defv;
  return atoi(v);
}

static int j_get_str_array(const char *json, const char *key, char items[][4096], int max_items) {
  const char *v = j_find_key(json, key);
  if (!v || *v != '[') return 0;
  v = j_skip_ws(v + 1);
  int n = 0;
  while (v && *v && *v != ']') {
    if (*v != '"' || n >= max_items) return -1;
    v = j_parse_str(v, items[n], 4096);
    if (!v) return -1;
    n++;
    v = j_skip_ws(v);
    if (*v == ',') v = j_skip_ws(v + 1);
  }
  return (v && *v == ']') ? n : -1;
}

static void j_print_escaped(FILE *f, const char *s) {
  fputc('"', f);
  for (const unsigned char *p = (const unsigned char *)(s ? s : ""); *p; p++) {
    if (*p == '"' || *p == '\\') fputc('\\', f), fputc(*p, f);
    else if (*p == '\n') fputs("\\n", f);
    else if (*p == '\r') fputs("\\r", f);
    else if (*p == '\t') fputs("\\t", f);
    else if (*p >= 0x20) fputc(*p, f);
  }
  fputc('"', f);
}

typedef struct {
  VitcW *w;
  char mmproj[4096];
  char mmproj_sha[65];
  double last_used;
  double idle_sec;
  int cuda_touched;
} DaemonState;

static void daemon_unload(DaemonState *ds, const char *reason) {
  if (!ds->w) return;
  const double mb = vitc_weight_bytes(ds->w) / 1048576.0 + vitc_act_bytes(ds->w) / 1048576.0;
  vitc_free(ds->w);
  ds->w = NULL;
  fprintf(stderr, "cudavis-cli: daemon unloaded mmproj (%.1f MiB freed, reason=%s)\n", mb, reason ? reason : "manual");
}

static int daemon_ensure_loaded(DaemonState *ds, const char *req_mm, double *load_ms_out, int *reloaded_out, char *err) {
  const char *target = (req_mm && *req_mm) ? req_mm : ds->mmproj;
  if (!target || !*target) { snprintf(err, 256, "missing mmproj path"); return -1; }
  if (ds->w && !strcmp(ds->mmproj, target)) {
    if (load_ms_out) *load_ms_out = 0.0;
    if (reloaded_out) *reloaded_out = 0;
    return 0;
  }
  if (ds->w) daemon_unload(ds, "switch-mmproj");
  const double t0 = now();
  ds->w = vitc_load(target, 0, err);
  if (!ds->w) return -1;
  ds->cuda_touched = 1;
  if (strcmp(ds->mmproj, target) != 0 || !ds->mmproj_sha[0]) {
    if (target != ds->mmproj) snprintf(ds->mmproj, sizeof ds->mmproj, "%s", target);
    if (sha256_file_hex(ds->mmproj, ds->mmproj_sha) != 0) ds->mmproj_sha[0] = 0;
  }
  ds->last_used = now();
  if (load_ms_out) *load_ms_out = (ds->last_used - t0) * 1e3;
  if (reloaded_out) *reloaded_out = 1;
  fprintf(stderr, "cudavis-cli: daemon loaded %s (%.1f MiB) in %.1f ms\n",
          target, vitc_weight_bytes(ds->w) / 1048576.0, (ds->last_used - t0) * 1e3);
  return 0;
}

static int daemon_main(int argc, char **argv) {
  DaemonState ds;
  memset(&ds, 0, sizeof ds);
  const char *env_idle = getenv("LLB_VIS_IDLE_SEC");
  ds.idle_sec = (env_idle && *env_idle) ? atof(env_idle) : 90.0;
  int preload = 0;
  for (int i = 2; i < argc; i++) {
    if (!strcmp(argv[i], "--mmproj") && i + 1 < argc) snprintf(ds.mmproj, sizeof ds.mmproj, "%s", argv[++i]);
    else if (!strcmp(argv[i], "--idle-timeout") && i + 1 < argc) ds.idle_sec = atof(argv[++i]);
    else if (!strcmp(argv[i], "--preload")) preload = 1;
    else { fprintf(stderr, "cudavis-cli --daemon: unknown argument %s\n", argv[i]); return 1; }
  }
  if (preload && ds.mmproj[0]) {
    char err[256] = {0};
    double lms = 0;
    int rel = 0;
    if (daemon_ensure_loaded(&ds, ds.mmproj, &lms, &rel, err) != 0) {
      fprintf(stderr, "cudavis-cli --daemon preload failed: %s\n", err);
      return 2;
    }
  }

  size_t lcap = 65536, llen = 0;
  char *lbuf = malloc(lcap);
  if (!lbuf) return 2;

  for (;;) {
    int timeout_ms = -1;
    if (ds.w && ds.idle_sec > 0.0) {
      const double rem = ds.idle_sec - (now() - ds.last_used);
      if (rem <= 0.0) {
        daemon_unload(&ds, "idle-timeout");
        timeout_ms = -1;
      } else {
        timeout_ms = (int)(rem * 1000.0) + 10;
      }
    }
    int pr = 1;
#ifndef _WIN32
    struct pollfd pfd = {STDIN_FILENO, POLLIN, 0};
    pr = poll(&pfd, 1, timeout_ms);
    if (pr < 0) {
      if (errno == EINTR) continue;
      break;
    }
#else
    if (timeout_ms >= 0) {
      void *hin = GetStdHandle((unsigned long)-10);  // STD_INPUT_HANDLE
      double deadline = now() + (double)timeout_ms / 1000.0;
      pr = 0;
      for (;;) {
        unsigned long avail = 0;
        if (!PeekNamedPipe(hin, NULL, 0, NULL, &avail, NULL)) { pr = 1; break; }  // EOF or non-pipe -> let read() decide
        if (avail > 0) { pr = 1; break; }
        if (now() >= deadline) { pr = 0; break; }
        Sleep(10);
      }
    }
#endif
    if (pr == 0) {
      if (ds.w && ds.idle_sec > 0.0 && (now() - ds.last_used) >= ds.idle_sec) daemon_unload(&ds, "idle-timeout");
      continue;
    }
    char chunk[4096];
    ssize_t nr = read(STDIN_FILENO, chunk, sizeof chunk);
    if (nr < 0) {
      if (errno == EINTR) continue;
      break;
    }
    if (nr == 0) break;  // EOF on stdin -> parent exited, tear down cleanly

    if (llen + (size_t)nr + 1 > lcap) {
      while (llen + (size_t)nr + 1 > lcap) lcap *= 2;
      char *nb = realloc(lbuf, lcap);
      if (!nb) break;
      lbuf = nb;
    }
    memcpy(lbuf + llen, chunk, (size_t)nr);
    llen += (size_t)nr;
    lbuf[llen] = 0;

    char *nl;
    while ((nl = memchr(lbuf, '\n', llen)) != NULL) {
      *nl = 0;
      const char *line = j_skip_ws(lbuf);
      size_t linelen = strlen(line);
      while (linelen > 0 && (line[linelen - 1] == '\r' || line[linelen - 1] == ' ')) linelen--;
      char *cmd = malloc(linelen + 1);
      if (!cmd) goto out_done;
      memcpy(cmd, line, linelen);
      cmd[linelen] = 0;

      const size_t consumed = (size_t)(nl - lbuf) + 1;
      memmove(lbuf, nl + 1, llen - consumed);
      llen -= consumed;
      lbuf[llen] = 0;

      if (!*cmd) { free(cmd); continue; }

      char op[64] = {0};
      if (cmd[0] == '{') j_get_str(cmd, "op", op, sizeof op);
      else snprintf(op, sizeof op, "%s", cmd);

      if (!strcasecmp(op, "ping") || !strcasecmp(op, "status")) {
        if (ds.w) ds.last_used = now();
        const double wmb = ds.w ? vitc_weight_bytes(ds.w) / 1048576.0 : 0.0;
        const double amb = ds.w ? vitc_act_bytes(ds.w) / 1048576.0 : 0.0;
        fputs("{\"ok\":true,\"resident\":", stdout);
        fputs(ds.w ? "true" : "false", stdout);
        fprintf(stdout, ",\"weight_mb\":%.2f,\"act_mb\":%.2f,\"mmproj\":", wmb, amb);
        j_print_escaped(stdout, ds.mmproj);
        fputs(",\"mmproj_sha256\":", stdout);
        j_print_escaped(stdout, ds.mmproj_sha);
        fputs("}\n", stdout);
        fflush(stdout);
      } else if (!strcasecmp(op, "unload")) {
        const int had = (ds.w != NULL);
        daemon_unload(&ds, "UNLOAD");
        size_t fr = 0, tot = 0;
        if (ds.cuda_touched) vitc_mem_info(&fr, &tot);
        fprintf(stdout, "{\"ok\":true,\"resident\":false,\"unloaded\":%s,\"vram_free_mb\":%.1f}\n",
                had ? "true" : "false", fr / 1048576.0);
        fflush(stdout);
      } else if (!strcasecmp(op, "quit") || !strcasecmp(op, "exit")) {
        daemon_unload(&ds, "QUIT");
        fputs("{\"ok\":true,\"bye\":true}\n", stdout);
        fflush(stdout);
        free(cmd);
        goto out_done;
      } else if (!strcasecmp(op, "preload")) {
        char req_mm[4096] = {0}, err[256] = {0};
        j_get_str(cmd, "mmproj", req_mm, sizeof req_mm);
        double lms = 0.0;
        int rel = 0;
        if (daemon_ensure_loaded(&ds, req_mm, &lms, &rel, err) != 0) {
          fputs("{\"ok\":false,\"resident\":false,\"error\":", stdout);
          j_print_escaped(stdout, err);
          fputs("}\n", stdout);
        } else {
          fprintf(stdout, "{\"ok\":true,\"resident\":true,\"reloaded\":%s,\"load_ms\":%.2f,\"weight_mb\":%.2f,\"mmproj_sha256\":",
                  rel ? "true" : "false", lms, vitc_weight_bytes(ds.w) / 1048576.0);
          j_print_escaped(stdout, ds.mmproj_sha);
          fputs("}\n", stdout);
        }
        fflush(stdout);
      } else if (!strcasecmp(op, "encode")) {
        const double req_t0 = now();
        char req_mm[4096] = {0}, stamp[128] = {0}, out_single[4096] = {0}, out_prefix[4096] = {0}, err[256] = {0};
        char (*imgs)[4096] = calloc(16, sizeof *imgs);
        if (!imgs) { fputs("{\"ok\":false,\"error\":\"oom\"}\n", stdout); fflush(stdout); free(cmd); continue; }
        j_get_str(cmd, "mmproj", req_mm, sizeof req_mm);
        j_get_str(cmd, "stamp", stamp, sizeof stamp);
        j_get_str(cmd, "out", out_single, sizeof out_single);
        j_get_str(cmd, "out_prefix", out_prefix, sizeof out_prefix);
        const int maxtok = j_get_int(cmd, "max_tokens", 0);
        int m = j_get_str_array(cmd, "images", imgs, 16);
        if (m == 0 && j_get_str(cmd, "image", imgs[0], sizeof imgs[0])) m = 1;
        if (m < 1 || m > 16) {
          fputs("{\"ok\":false,\"error\":\"encode requires 1..16 images\"}\n", stdout);
          fflush(stdout), free(imgs), free(cmd);
          continue;
        }
        if (m == 1 && !out_single[0] && !out_prefix[0]) {
          fputs("{\"ok\":false,\"error\":\"encode requires out or out_prefix\"}\n", stdout);
          fflush(stdout), free(imgs), free(cmd);
          continue;
        }
        if (m > 1 && !out_prefix[0]) {
          fputs("{\"ok\":false,\"error\":\"multi-image encode requires out_prefix\"}\n", stdout);
          fflush(stdout), free(imgs), free(cmd);
          continue;
        }

        double load_ms = 0.0;
        int reloaded = 0;
        if (daemon_ensure_loaded(&ds, req_mm, &load_ms, &reloaded, err) != 0) {
          fputs("{\"ok\":false,\"resident\":false,\"error\":", stdout);
          j_print_escaped(stdout, err);
          fputs("}\n", stdout);
          fflush(stdout), free(imgs), free(cmd);
          continue;
        }
        const char *eff_stamp = (!strcmp(stamp, "auto") || !stamp[0]) ? ds.mmproj_sha : stamp;

        const double t_pre0 = now();
        VPreCfg pc;
        vpre_cfg_default(&pc);
        if (maxtok >= 8) pc.max_px = maxtok * 32 * 32;
        VImg rs[16];
        memset(rs, 0, sizeof rs);
        const uint8_t *rgbs[16];
        int nxs[16], nys[16], nts[16];
        float *embds[16];
        memset(embds, 0, sizeof embds);
        const int pd = vitc_proj_dim(ds.w);
        int failed = 0;
        for (int k = 0; k < m; k++) {
          if (vpre_image_rgb(&pc, imgs[k], &rs[k], err) != 0) { failed = 1; break; }
          rgbs[k] = rs[k].rgb, nxs[k] = rs[k].nx, nys[k] = rs[k].ny;
          nts[k] = vitc_n_tokens(ds.w, nxs[k], nys[k]);
          embds[k] = malloc(sizeof(float) * (size_t)nts[k] * pd);
          if (!embds[k]) { snprintf(err, sizeof err, "out of memory"); failed = 1; break; }
        }
        const double pre_ms = (now() - t_pre0) * 1e3;

        if (!failed) {
          VitOpt vo = {1, 0, NULL, NULL, NULL};
          if (m == 1) {
            if (vitc_encode_rgb(ds.w, rgbs[0], pc.mean, pc.std, nxs[0], nys[0], &vo, embds[0], err) != 0) failed = 1;
          } else {
            if (vitc_encode_rgb_batch(ds.w, m, rgbs, pc.mean, pc.std, nxs, nys, 1, embds, err) != 0) failed = 1;
          }
        }

        char out_paths[16][4128];
        int gxs[16], gys[16];
        if (!failed) {
          for (int k = 0; k < m; k++) {
            if (m == 1 && out_single[0]) snprintf(out_paths[k], sizeof out_paths[k], "%s", out_single);
            else snprintf(out_paths[k], sizeof out_paths[k], "%s-%d.f32", out_prefix, k);
            if (write_rows_and_stamp(out_paths[k], ds.mmproj, eff_stamp, embds[k], nxs[k], nys[k], nts[k], pd,
                                     &gxs[k], &gys[k], err) != 0) {
              failed = 1;
              break;
            }
          }
        }

        ds.last_used = now();
        const double total_ms = (ds.last_used - req_t0) * 1e3;
        if (failed) {
          fprintf(stdout, "{\"ok\":false,\"resident\":%s,\"error\":", ds.w ? "true" : "false");
          j_print_escaped(stdout, err);
          fputs("}\n", stdout);
        } else {
          fprintf(stdout,
                  "{\"ok\":true,\"resident\":true,\"reloaded\":%s,\"total_ms\":%.2f,\"load_ms\":%.2f,\"pre_ms\":%.2f,\"gpu_ms\":%.2f,\"images\":[",
                  reloaded ? "true" : "false", total_ms, load_ms, pre_ms, vitc_gpu_ms(ds.w));
          for (int k = 0; k < m; k++) {
            if (k) fputc(',', stdout);
            fputs("{\"rows\":", stdout);
            j_print_escaped(stdout, out_paths[k]);
            fprintf(stdout, ",\"nx\":%d,\"ny\":%d,\"tokens\":%d}", gxs[k], gys[k], nts[k]);
          }
          fputs("]}\n", stdout);
        }
        fflush(stdout);

        for (int k = 0; k < m; k++) vpre_free(&rs[k]), free(embds[k]);
        free(imgs);
      } else {
        fprintf(stdout, "{\"ok\":false,\"resident\":%s,\"error\":\"unknown op\"}\n", ds.w ? "true" : "false");
        fflush(stdout);
      }
      free(cmd);
    }
  }

out_done:
  daemon_unload(&ds, "shutdown");
  free(lbuf);
  return 0;
}

// ---------------------------------------------------------------- single-shot CLI
int main(int argc, char **argv) {
  if (argc > 1 && !strcmp(argv[1], "--batch")) return batch_main(argc, argv);
  if (argc > 1 && !strcmp(argv[1], "--daemon")) return daemon_main(argc, argv);
  const char *img = NULL, *pre = NULL, *mm = NULL, *out = NULL, *stamp = NULL;
  int nx = 0, ny = 0, rep = 1, i = 1, maxtok = 0;
  char *list = NULL;
  Ctx c = {NULL, NULL, NULL, 0};
  if (argc > 1 && !strcmp(argv[1], "--pre") && argc > 5) pre = argv[2], nx = atoi(argv[3]), ny = atoi(argv[4]), mm = argv[5], i = 6;
  else if (argc > 2) img = argv[1], mm = argv[2], i = 3;
  else {
    fprintf(stderr, "usage: cudavis-cli IMAGE MMPROJ [--out EMBD.f32 [--stamp MMPROJ_SHA256|auto]] [--max-tokens N] [--dump DIR [--nodes a,b | --nodes-from MANIFEST]] [--repeat R]\n"
                    "       cudavis-cli --pre PRE.f32 NX NY MMPROJ [same options]\n"
                    "       cudavis-cli --daemon [--mmproj MMPROJ] [--preload] [--idle-timeout SEC]\n");
    return 1;
  }
  for (; i < argc; i++) {
    if (!strcmp(argv[i], "--out") && i + 1 < argc) out = argv[++i];
    else if (!strcmp(argv[i], "--stamp") && i + 1 < argc) stamp = argv[++i];
    else if (!strcmp(argv[i], "--max-tokens") && i + 1 < argc) maxtok = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--dump") && i + 1 < argc) c.dir = argv[++i];
    else if (!strcmp(argv[i], "--repeat") && i + 1 < argc) rep = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--nodes") && i + 1 < argc) list = strdup(argv[++i]);
    else if (!strcmp(argv[i], "--nodes-from") && i + 1 < argc) {
      FILE *f = fopen(argv[++i], "r");
      char line[512];
      size_t lcap = 1 << 16, llen = 0;
      list = calloc(lcap, 1);
      if (!list) { if (f) fclose(f); return 2; }
      while (f && fgets(line, sizeof line, f)) {
        char *t = strchr(line, '\t');
        if (!t || !strncmp(line, "name\t", 5)) continue;
        *t = 0;
        size_t slen = (size_t)(t - line);
        if (llen + slen + 2 > lcap) {
          while (llen + slen + 2 > lcap) lcap *= 2;
          char *nl = realloc(list, lcap);
          if (!nl) { free(list); fclose(f); return 2; }
          list = nl;
        }
        memcpy(list + llen, line, slen);
        llen += slen;
        list[llen++] = ',';
        list[llen] = 0;
      }
      if (f) fclose(f);
    } else { fprintf(stderr, "unknown argument %s\n", argv[i]); return 1; }
  }
  if (list) for (char *s = strtok(list, ","); s; s = strtok(NULL, ",")) { c.names = realloc(c.names, sizeof(char *) * (c.nn + 1)); c.names[c.nn++] = s; }
  VitOpt o = {1, 0, NULL, &c, want};
  if (c.dir) {
    char mp[1100];
    if (mkdir_p(c.dir) != 0) return 2;
    snprintf(mp, sizeof mp, "%s/manifest.tsv", c.dir);
    c.man = fopen(mp, "w");
    if (!c.man) return 2;
    fprintf(c.man, "name\tne0\tne1\tne2\tne3\n");
    o.dump = dumpf;
  }
  char err[256] = {0};
  const double t0 = now();
  VitcW *w = vitc_load(mm, 0, err);
  if (!w) {
    fprintf(stderr, "vitc_load: %s\n", err);
    if (c.man) fclose(c.man);
    free(c.names);
    return 2;
  }
  const double t1 = now();

  VPreCfg pc;
  vpre_cfg_default(&pc);
  if (maxtok >= 8) pc.max_px = maxtok * 32 * 32;
  const int use_fast_rgb = (img != NULL) && !(c.dir && want(&c, "pre"));
  VImg rs = {0, 0, NULL};
  float *planar = NULL;
  if (use_fast_rgb) {
    if (vpre_image_rgb(&pc, img, &rs, err)) { fprintf(stderr, "%s\n", err); return 2; }
    nx = rs.nx, ny = rs.ny;
  } else if (img) {
    if (vpre_image(&pc, img, &planar, &nx, &ny, err)) { fprintf(stderr, "%s\n", err); return 2; }
  } else {
    const size_t n = 3 * (size_t)nx * ny;
    planar = malloc(sizeof(float) * n);
    FILE *f = fopen(pre, "rb");
    if (!f || fread(planar, sizeof(float), n, f) != n) { fprintf(stderr, "bad --pre\n"); return 2; }
    fclose(f);
  }
  const double t2 = now();
  if (c.dir && want(&c, "pre") && planar) dumpf(&c, "pre", planar, nx, 3 * ny);
  const int nt = vitc_n_tokens(w, nx, ny), pd = vitc_proj_dim(w);
  const size_t ne = (size_t)nt * pd;
  float *embd = malloc(sizeof(float) * ne);
  const int enc_rc = use_fast_rgb ? vitc_encode_rgb(w, rs.rgb, pc.mean, pc.std, nx, ny, &o, embd, err)
                                  : vitc_encode(w, planar, nx, ny, &o, embd, err);
  if (enc_rc) { fprintf(stderr, "vitc_encode: %s\n", err); return 2; }
  const double t3 = now();
  fprintf(stderr, "cudavis-cli: %dx%d -> %d tokens (%d patches) x %d | CUDA, f16act(gate) | load %.3f s, preprocess %.3f s, "
          "encode %.1f ms (GPU %.1f ms) | weights %.1f MiB, activations %.1f MiB\n", nx, ny, nt, nt * 4, pd, t1 - t0, t2 - t1,
          (t3 - t2) * 1e3, vitc_gpu_ms(w), vitc_weight_bytes(w) / 1048576.0, vitc_act_bytes(w) / 1048576.0);
  if (out) {
    char auto_sha[65] = {0};
    const char *eff_stamp = stamp;
    if (stamp && !strcmp(stamp, "auto")) {
      if (sha256_file_hex(mm, auto_sha) != 0) { fprintf(stderr, "--stamp auto: cannot hash %s\n", mm); return 2; }
      eff_stamp = auto_sha;
    }
    int gx = 0, gy = 0;
    if (write_rows_and_stamp(out, mm, eff_stamp, embd, nx, ny, nt, pd, &gx, &gy, err) != 0) {
      fprintf(stderr, "%s\n", err);
      return 2;
    }
    if (eff_stamp) printf("grid %d %d\n", gx, gy);
  }
  if (rep > 1) {
    float *e2 = malloc(sizeof(float) * ne);
    double *ms = malloc(sizeof(double) * rep), *gms = malloc(sizeof(double) * rep);
    int same = 1;
    VitOpt o2 = o;
    o2.dump = NULL;
    for (int r = 1; r < rep; r++) {
      const double a = now();
      const int rc2 = use_fast_rgb ? vitc_encode_rgb(w, rs.rgb, pc.mean, pc.std, nx, ny, &o2, e2, err)
                                   : vitc_encode(w, planar, nx, ny, &o2, e2, err);
      if (rc2) { fprintf(stderr, "vitc_encode: %s\n", err); return 2; }
      ms[r - 1] = (now() - a) * 1e3, gms[r - 1] = vitc_gpu_ms(w);
      same &= !memcmp(e2, embd, sizeof(float) * ne);
      fprintf(stderr, "cudavis-cli: repeat %d: encode %.2f ms (GPU %.2f ms)\n", r, ms[r - 1], gms[r - 1]);
    }
    qsort(ms, rep - 1, sizeof *ms, cmpd), qsort(gms, rep - 1, sizeof *gms, cmpd);
    fprintf(stderr, "cudavis-cli: warm median of %d: encode %.2f ms (GPU %.2f ms) | repeats vs first: embd %s\n", rep - 1,
            ms[(rep - 2) / 2], gms[(rep - 2) / 2], same ? "BYTE-IDENTICAL" : "DIFFER");
    free(e2), free(ms), free(gms);
  }
  vpre_free(&rs), free(planar), free(embd);
  if (c.man) fclose(c.man);
  vitc_free(w);
  return 0;
}
