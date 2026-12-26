// host/llb_world_stm.h — W3-2 Full-Stack Linux Copy-on-Write Workspace STM
// (`RevGuard` CAS + Btrfs `FICLONE` / Hardlink-CoW + Belnap/DDB Conflict Nogoods +
//  Anchored `O_NOFOLLOW` Typed Entry Validation + Durable Undo-Journal Atomic Publication).
//
// Standalone C11 header (zero external dependencies; built-in FIPS 180-4 SHA-256 Merkle tree).
// Couples GPU Minsky KV epochs with sub-millisecond transactional Linux filesystem forks:
//   - Sub-ms CoW fork: Linux Btrfs/XFS `ioctl(dst, FICLONE, src)` (0 B physical data copy)
//     or fast `tmpfs` hardlink-CoW (atomic temp+rename break-on-write/chmod -> 0 cross-branch bleed).
//   - Reserved `.wstm` / `.wstm.*` internal namespace rejected at every path component.
//   - Anchored `O_NOFOLLOW` parent-directory traversal (`openat(..., O_DIRECTORY | O_NOFOLLOW)`) +
//     complete typed entry identity `(entry_type, mode & 07777, size, content_or_link_or_dir_sha256)`.
//   - Recoverable multi-file commit publication via durable pre-image undo journal + automatic
//     on-lock crash recovery (`0` partial commits across mid-publication I/O errors or `SIGKILL`).
#ifndef LLB_WORLD_STM_H
#define LLB_WORLD_STM_H

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#ifdef __linux__
#include <linux/fs.h>
#include <sys/mount.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

#ifndef FICLONE
#define FICLONE _IOW(0x94, 9, int)
#endif

#define LLB_WSTM_MAX_PATH      256
#define LLB_WSTM_MAX_FULLPATH  512
#define LLB_WSTM_MAX_READS     256
#define LLB_WSTM_MAX_WRITES    256
#define LLB_WSTM_MAX_NEWDIRS   512
#define LLB_WSTM_JOURNAL_MAGIC 0x5753544d4a4e4c31ULL /* "WSTMJNL1" */
#define LLB_WSTM_STATE_MAGIC   0x5753544d53543032ULL /* "WSTMST02" */
#define LLB_WSTM_STATE_VERSION 2u

enum {
  LLB_WSTM_COW_AUTO     = 0,
  LLB_WSTM_COW_FICLONE  = 1,
  LLB_WSTM_COW_HARDLINK = 2
};

enum {
  LLB_WSTM_OP_WRITE_FILE  = 1,
  LLB_WSTM_OP_DELETE_FILE = 2,
  LLB_WSTM_OP_SYMLINK     = 3
};

enum {
  LLB_WSTM_ENTRY_ABSENT  = 0,
  LLB_WSTM_ENTRY_REGULAR = 1,
  LLB_WSTM_ENTRY_DIR     = 2,
  LLB_WSTM_ENTRY_SYMLINK = 3,
  LLB_WSTM_ENTRY_OTHER   = 4
};

enum {
  LLB_WSTM_COMMIT_FAST            =  0,
  LLB_WSTM_COMMIT_MERGED          =  1,
  LLB_WSTM_ABORT_RW_CONFLICT      = -1,
  LLB_WSTM_ABORT_WW_CONFLICT      = -2,
  LLB_WSTM_ABORT_PHANTOM_DIR      = -3,
  LLB_WSTM_ABORT_CORRUPT_STAGING  = -4,
  LLB_WSTM_ABORT_IO_ERROR         = -5
};

// ============================================================================
// 1. Built-In FIPS 180-4 SHA-256 (Zero External Library Dependencies)
// ============================================================================

typedef struct {
  uint32_t h[8];
  uint64_t total_len;
  uint8_t  buf[64];
  size_t   buf_len;
} LlbWstmSha256;

static inline uint32_t llb_wstm_rotr32(uint32_t x, unsigned n) {
  return (x >> n) | (x << (32u - n));
}

static inline void llb_wstm_sha256_init(LlbWstmSha256* ctx) {
  ctx->h[0] = 0x6a09e667u; ctx->h[1] = 0xbb67ae85u;
  ctx->h[2] = 0x3c6ef372u; ctx->h[3] = 0xa54ff53au;
  ctx->h[4] = 0x510e527fu; ctx->h[5] = 0x9b05688cu;
  ctx->h[6] = 0x1f83d9abu; ctx->h[7] = 0x5be0cd19u;
  ctx->total_len = 0;
  ctx->buf_len = 0;
}

static inline void llb_wstm_sha256_block(LlbWstmSha256* ctx, const uint8_t b[64]) {
  static const uint32_t K[64] = {
    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
    0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
    0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
    0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
    0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
    0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
  };
  uint32_t w[64];
  for (int i = 0; i < 16; i++) {
    w[i] = ((uint32_t)b[i * 4 + 0] << 24) | ((uint32_t)b[i * 4 + 1] << 16) |
           ((uint32_t)b[i * 4 + 2] << 8)  | ((uint32_t)b[i * 4 + 3]);
  }
  for (int i = 16; i < 64; i++) {
    uint32_t s0 = llb_wstm_rotr32(w[i - 15], 7) ^ llb_wstm_rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
    uint32_t s1 = llb_wstm_rotr32(w[i - 2], 17) ^ llb_wstm_rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }
  uint32_t a = ctx->h[0], b0 = ctx->h[1], c = ctx->h[2], d = ctx->h[3];
  uint32_t e = ctx->h[4], f = ctx->h[5], g = ctx->h[6], h = ctx->h[7];
  for (int i = 0; i < 64; i++) {
    uint32_t S1 = llb_wstm_rotr32(e, 6) ^ llb_wstm_rotr32(e, 11) ^ llb_wstm_rotr32(e, 25);
    uint32_t ch = (e & f) ^ ((~e) & g);
    uint32_t t1 = h + S1 + ch + K[i] + w[i];
    uint32_t S0 = llb_wstm_rotr32(a, 2) ^ llb_wstm_rotr32(a, 13) ^ llb_wstm_rotr32(a, 22);
    uint32_t maj = (a & b0) ^ (a & c) ^ (b0 & c);
    uint32_t t2 = S0 + maj;
    h = g; g = f; f = e; e = d + t1;
    d = c; c = b0; b0 = a; a = t1 + t2;
  }
  ctx->h[0] += a; ctx->h[1] += b0; ctx->h[2] += c; ctx->h[3] += d;
  ctx->h[4] += e; ctx->h[5] += f;  ctx->h[6] += g; ctx->h[7] += h;
}

static inline void llb_wstm_sha256_update(LlbWstmSha256* ctx, const void* data, size_t len) {
  const uint8_t* p = (const uint8_t*)data;
  ctx->total_len += (uint64_t)len;
  if (ctx->buf_len > 0) {
    size_t take = 64u - ctx->buf_len;
    if (take > len) take = len;
    memcpy(ctx->buf + ctx->buf_len, p, take);
    ctx->buf_len += take; p += take; len -= take;
    if (ctx->buf_len == 64u) { llb_wstm_sha256_block(ctx, ctx->buf); ctx->buf_len = 0; }
  }
  while (len >= 64u) { llb_wstm_sha256_block(ctx, p); p += 64u; len -= 64u; }
  if (len > 0) { memcpy(ctx->buf, p, len); ctx->buf_len = len; }
}

static inline void llb_wstm_sha256_final(LlbWstmSha256* ctx, uint8_t out[32]) {
  uint64_t bits = ctx->total_len * 8ULL;
  uint8_t pad = 0x80u;
  llb_wstm_sha256_update(ctx, &pad, 1);
  uint8_t zeros[64];
  memset(zeros, 0, sizeof zeros);
  if (ctx->buf_len > 56u) {
    llb_wstm_sha256_update(ctx, zeros, 64u - ctx->buf_len);
  }
  if (ctx->buf_len < 56u) {
    llb_wstm_sha256_update(ctx, zeros, 56u - ctx->buf_len);
  }
  uint8_t lbuf[8];
  for (int i = 0; i < 8; i++) lbuf[i] = (uint8_t)((bits >> (unsigned)((7 - i) * 8)) & 0xFFu);
  llb_wstm_sha256_update(ctx, lbuf, 8);
  for (int i = 0; i < 8; i++) {
    out[i * 4 + 0] = (uint8_t)((ctx->h[i] >> 24) & 0xFFu);
    out[i * 4 + 1] = (uint8_t)((ctx->h[i] >> 16) & 0xFFu);
    out[i * 4 + 2] = (uint8_t)((ctx->h[i] >> 8)  & 0xFFu);
    out[i * 4 + 3] = (uint8_t)(ctx->h[i] & 0xFFu);
  }
}

static inline void llb_wstm_sha256_bytes(const void* data, size_t len, uint8_t out[32]) {
  LlbWstmSha256 ctx;
  llb_wstm_sha256_init(&ctx);
  llb_wstm_sha256_update(&ctx, data, len);
  llb_wstm_sha256_final(&ctx, out);
}

static inline void llb_wstm_hex_encode(const uint8_t in[32], char out[65]) {
  static const char hx[] = "0123456789abcdef";
  for (int i = 0; i < 32; i++) {
    out[i * 2 + 0] = hx[(in[i] >> 4) & 0xFu];
    out[i * 2 + 1] = hx[in[i] & 0xFu];
  }
  out[64] = '\0';
}

static inline double llb_wstm_now_us(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec * 1e-3;
}

static inline uint64_t llb_wstm_next_seq(void) {
  static uint64_t g_seq = 0ULL;
  return __atomic_add_fetch(&g_seq, 1ULL, __ATOMIC_RELAXED);
}

// ============================================================================
// 2. Path Safety, Reserved `.wstm*` Namespace & Anchored `O_NOFOLLOW` Helpers
// ============================================================================

static inline int llb_wstm_is_reserved_component(const char* comp, size_t clen) {
  return (clen >= 5u && memcmp(comp, ".wstm", 5u) == 0) ? 1 : 0;
}

static inline int llb_wstm_is_reserved_name(const char* name) {
  if (!name) return 1;
  return llb_wstm_is_reserved_component(name, strlen(name));
}

// Astra Round 3A §4B Blocker 1: reserve `.wstm` and `.wstm.*` at EVERY path component!
static inline int llb_wstm_safe_relpath(const char* rel) {
  if (!rel || rel[0] == '\0' || rel[0] == '/') return -1;
  size_t len = strlen(rel);
  if (len >= LLB_WSTM_MAX_PATH) return -1;
  const char* p = rel;
  while (*p) {
    if (*p == '\\') return -1;
    const char* slash = strchr(p, '/');
    size_t clen = slash ? (size_t)(slash - p) : strlen(p);
    if (clen == 0u) return -1; // empty component ("a//b" or trailing "/")
    if ((clen == 1u && p[0] == '.') || (clen == 2u && p[0] == '.' && p[1] == '.')) return -1;
    if (llb_wstm_is_reserved_component(p, clen)) return -1;
    if (!slash) break;
    p = slash + 1;
  }
  return 0;
}

static inline int llb_wstm_cat_path(char* dst, size_t cap, const char* base, const char* suffix) {
  if (!dst || !base || !suffix) return -1;
  size_t bl = strlen(base), sl = strlen(suffix);
  if (bl + sl + 1u > cap) return -1;
  memcpy(dst, base, bl);
  memcpy(dst + bl, suffix, sl + 1u);
  return 0;
}

static inline int llb_wstm_join_path(char* dst, size_t cap, const char* base, const char* rel) {
  if (!dst || !base || !rel) return -1;
  if (rel[0] == '\0' || (rel[0] == '.' && rel[1] == '\0')) {
    return llb_wstm_cat_path(dst, cap, base, "");
  }
  if (llb_wstm_safe_relpath(rel) != 0) return -1;
  size_t bl = strlen(base), rl = strlen(rel);
  if (bl + 1u + rl + 1u > cap) return -1;
  memcpy(dst, base, bl);
  dst[bl] = '/';
  memcpy(dst + bl + 1u, rel, rl + 1u);
  return 0;
}

static inline int llb_wstm_fsync_dir(const char* dir_path) {
  if (!dir_path) { errno = EINVAL; return -1; }
  int dfd = open(dir_path, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  if (dfd < 0) return -1;
  int rc = fsync(dfd);
  int sv_err = errno;
  close(dfd);
  errno = sv_err;
  return rc;
}

static inline int llb_wstm_fsync_parent_of(const char* fullpath) {
  const char* slash = strrchr(fullpath, '/');
  char pdir[LLB_WSTM_MAX_FULLPATH];
  if (!slash) {
    memcpy(pdir, ".", 2u);
  } else if (slash == fullpath) {
    memcpy(pdir, "/", 2u);
  } else {
    size_t plen = (size_t)(slash - fullpath);
    if (plen >= sizeof pdir) return -1;
    memcpy(pdir, fullpath, plen);
    pdir[plen] = '\0';
  }
  return llb_wstm_fsync_dir(pdir);
}

static inline int llb_wstm_mkdir_p(const char* dir) {
  char tmp[LLB_WSTM_MAX_FULLPATH];
  size_t len = strlen(dir);
  if (len == 0 || len >= sizeof tmp) return -1;
  memcpy(tmp, dir, len + 1);
  for (size_t i = 1; i < len; i++) {
    if (tmp[i] == '/') {
      tmp[i] = '\0';
      if (mkdir(tmp, 0755) == 0) {
        if (llb_wstm_fsync_parent_of(tmp) != 0) return -1;
      } else if (errno != EEXIST) {
        return -1;
      }
      tmp[i] = '/';
    }
  }
  if (mkdir(tmp, 0755) == 0) {
    if (llb_wstm_fsync_parent_of(tmp) != 0) return -1;
  } else if (errno != EEXIST) {
    return -1;
  }
  return 0;
}

static inline int llb_wstm_ensure_parent_dir(const char* fullpath) {
  const char* slash = strrchr(fullpath, '/');
  if (!slash || slash == fullpath) return 0;
  char parent[LLB_WSTM_MAX_FULLPATH];
  size_t plen = (size_t)(slash - fullpath);
  if (plen >= sizeof parent) return -1;
  memcpy(parent, fullpath, plen);
  parent[plen] = '\0';
  return llb_wstm_mkdir_p(parent);
}

static inline int llb_wstm_open_root_dir(const char* root_path) {
  if (!root_path) { errno = EINVAL; return -1; }
  return open(root_path, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
}

// Anchored component-by-component parent directory resolution with strict O_NOFOLLOW!
// Any intermediate symbolic link or regular file fails closed with ELOOP / ENOTDIR.
static inline int llb_wstm_resolve_parent_at(
    int root_dfd, const char* rel_path, int create_dirs,
    int* out_parent_dfd, char out_leaf[LLB_WSTM_MAX_PATH]) {
  if (root_dfd < 0 || !rel_path || !out_parent_dfd || !out_leaf) {
    errno = EINVAL;
    return -1;
  }
  if (llb_wstm_safe_relpath(rel_path) != 0) {
    errno = EINVAL;
    return -1;
  }
  int cur_dfd = dup(root_dfd);
  if (cur_dfd < 0) return -1;

  const char* p = rel_path;
  for (;;) {
    const char* slash = strchr(p, '/');
    if (!slash) {
      size_t llen = strlen(p);
      if (llen == 0u || llen >= LLB_WSTM_MAX_PATH) {
        close(cur_dfd);
        errno = EINVAL;
        return -1;
      }
      memcpy(out_leaf, p, llen + 1u);
      *out_parent_dfd = cur_dfd;
      return 0;
    }
    size_t clen = (size_t)(slash - p);
    if (clen == 0u || clen >= LLB_WSTM_MAX_PATH) {
      close(cur_dfd);
      errno = EINVAL;
      return -1;
    }
    char comp[LLB_WSTM_MAX_PATH];
    memcpy(comp, p, clen);
    comp[clen] = '\0';

    int next_dfd = openat(cur_dfd, comp, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (next_dfd < 0 && create_dirs && errno == ENOENT) {
      int mrc = mkdirat(cur_dfd, comp, 0755);
      if (mrc == 0) {
        if (fsync(cur_dfd) != 0) {
          int sv = errno;
          close(cur_dfd);
          errno = sv;
          return -1;
        }
        next_dfd = openat(cur_dfd, comp, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
      } else if (errno == EEXIST) {
        next_dfd = openat(cur_dfd, comp, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
      }
    }
    int sv_err = errno;
    close(cur_dfd);
    if (next_dfd < 0) {
      errno = sv_err;
      return -1;
    }
    cur_dfd = next_dfd;
    p = slash + 1;
  }
}

static inline int llb_wstm_sha256_fd(int fd, uint8_t out[32], uint64_t* out_size, uint32_t* out_mode) {
  struct stat st;
  if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
    errno = EINVAL;
    return -1;
  }
  LlbWstmSha256 ctx;
  llb_wstm_sha256_init(&ctx);
  uint8_t buf[16384];
  ssize_t r;
  uint64_t total = 0ULL;
  for (;;) {
    r = read(fd, buf, sizeof buf);
    if (r < 0) {
      if (errno == EINTR) continue;
      return -1;
    }
    if (r == 0) break;
    llb_wstm_sha256_update(&ctx, buf, (size_t)r);
    total += (uint64_t)r;
  }
  llb_wstm_sha256_final(&ctx, out);
  if (out_size) *out_size = total;
  if (out_mode) *out_mode = (uint32_t)(st.st_mode & 07777u);
  return 0;
}

static inline int llb_wstm_sha256_file(const char* path, uint8_t out[32], uint64_t* out_size, uint32_t* out_mode) {
  int fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
  if (fd < 0) return -1;
  int rc = llb_wstm_sha256_fd(fd, out, out_size, out_mode);
  int sv_err = errno;
  close(fd);
  errno = sv_err;
  return rc;
}

static inline int llb_wstm_cmp_strptr(const void* a, const void* b) {
  const char* sa = *(const char* const*)a;
  const char* sb = *(const char* const*)b;
  return strcmp(sa, sb);
}

// Compute sorted directory membership SHA-256 on an anchored directory fd (O_NOFOLLOW!)
static inline int llb_wstm_dir_listing_sha256_fd(int dir_fd, uint8_t out[32]) {
  int dup_fd = dup(dir_fd);
  if (dup_fd < 0) return -1;
  if (lseek(dup_fd, 0, SEEK_SET) < 0) {
    // non-fatal on some filesystems, ignore errno
  }
  DIR* d = fdopendir(dup_fd);
  if (!d) { close(dup_fd); return -1; }
  rewinddir(d);

  size_t cap = 32u, cnt = 0u;
  char** names = (char**)malloc(cap * sizeof(char*));
  if (!names) { closedir(d); return -1; }

  struct dirent* de;
  while ((de = readdir(d)) != NULL) {
    if (!strcmp(de->d_name, ".") || !strcmp(de->d_name, "..")) continue;
    if (llb_wstm_is_reserved_name(de->d_name)) continue;
    if (cnt == cap) {
      cap *= 2u;
      char** nn = (char**)realloc(names, cap * sizeof(char*));
      if (!nn) {
        for (size_t i = 0u; i < cnt; i++) free(names[i]);
        free(names); closedir(d); return -1;
      }
      names = nn;
    }
    names[cnt] = strdup(de->d_name);
    if (!names[cnt]) {
      for (size_t i = 0u; i < cnt; i++) free(names[i]);
      free(names); closedir(d); return -1;
    }
    cnt++;
  }
  qsort(names, cnt, sizeof(char*), llb_wstm_cmp_strptr);

  LlbWstmSha256 ctx;
  llb_wstm_sha256_init(&ctx);
  llb_wstm_sha256_update(&ctx, "WSTM_DIRLIST_V2\0", 16);
  int dfd = dirfd(d);
  if (dfd < 0) {
    for (size_t i = 0u; i < cnt; i++) free(names[i]);
    free(names);
    closedir(d);
    return -1;
  }
  for (size_t i = 0u; i < cnt; i++) {
    struct stat st;
    if (fstatat(dfd, names[i], &st, AT_SYMLINK_NOFOLLOW) != 0) {
      for (size_t j = 0u; j < cnt; j++) free(names[j]);
      free(names); closedir(d); return -1;
    }
    uint8_t etype = S_ISDIR(st.st_mode) ? 'D'
                  : (S_ISREG(st.st_mode) ? 'F'
                  : (S_ISLNK(st.st_mode) ? 'L' : 'O'));
    llb_wstm_sha256_update(&ctx, &etype, 1);
    llb_wstm_sha256_update(&ctx, names[i], strlen(names[i]) + 1u);
  }
  for (size_t i = 0u; i < cnt; i++) free(names[i]);
  free(names);
  closedir(d);
  llb_wstm_sha256_final(&ctx, out);
  return 0;
}

static inline int llb_wstm_dir_listing_sha256(const char* dir_path, uint8_t out[32]) {
  int dfd = llb_wstm_open_root_dir(dir_path);
  if (dfd < 0) return -1;
  int rc = llb_wstm_dir_listing_sha256_fd(dfd, out);
  int sv_err = errno;
  close(dfd);
  errno = sv_err;
  return rc;
}

// Recursive Merkle tree SHA-256 over full directory contents via anchored O_NOFOLLOW descriptors!
static inline int llb_wstm_merkle_dir_fd(int dir_fd, uint8_t out[32]) {
  int dup_fd = dup(dir_fd);
  if (dup_fd < 0) return -1;
  DIR* d = fdopendir(dup_fd);
  if (!d) { close(dup_fd); return -1; }
  rewinddir(d);

  size_t cap = 32u, cnt = 0u;
  char** names = (char**)malloc(cap * sizeof(char*));
  if (!names) { closedir(d); return -1; }

  struct dirent* de;
  while ((de = readdir(d)) != NULL) {
    if (!strcmp(de->d_name, ".") || !strcmp(de->d_name, "..")) continue;
    if (llb_wstm_is_reserved_name(de->d_name)) continue;
    if (cnt == cap) {
      cap *= 2u;
      char** nn = (char**)realloc(names, cap * sizeof(char*));
      if (!nn) {
        for (size_t i = 0u; i < cnt; i++) free(names[i]);
        free(names); closedir(d); return -1;
      }
      names = nn;
    }
    names[cnt] = strdup(de->d_name);
    if (!names[cnt]) {
      for (size_t i = 0u; i < cnt; i++) free(names[i]);
      free(names); closedir(d); return -1;
    }
    cnt++;
  }
  qsort(names, cnt, sizeof(char*), llb_wstm_cmp_strptr);

  LlbWstmSha256 ctx;
  llb_wstm_sha256_init(&ctx);
  llb_wstm_sha256_update(&ctx, "WSTM_MERKLE_V2\0", 15);
  int dfd = dirfd(d);
  int rc = (dfd < 0) ? -1 : 0;
  for (size_t i = 0u; i < cnt && rc == 0; i++) {
    struct stat st;
    if (fstatat(dfd, names[i], &st, AT_SYMLINK_NOFOLLOW) != 0) { rc = -1; break; }

    uint8_t child_sha[32];
    memset(child_sha, 0, sizeof child_sha);
    uint64_t fsz = 0ULL;
    uint32_t fmode = S_ISLNK(st.st_mode) ? 0777u : (uint32_t)(st.st_mode & 07777u);
    uint8_t etype = 'O';
    if (S_ISDIR(st.st_mode)) {
      etype = 'D';
      int cfd = openat(dfd, names[i], O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
      if (cfd < 0) rc = -1;
      else { rc = llb_wstm_merkle_dir_fd(cfd, child_sha); close(cfd); }
    } else if (S_ISREG(st.st_mode)) {
      etype = 'F';
      int ffd = openat(dfd, names[i], O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
      if (ffd < 0) rc = -1;
      else { rc = llb_wstm_sha256_fd(ffd, child_sha, &fsz, &fmode); close(ffd); }
    } else if (S_ISLNK(st.st_mode)) {
      etype = 'L';
      char lbuf[LLB_WSTM_MAX_FULLPATH];
      ssize_t ll = readlinkat(dfd, names[i], lbuf, sizeof lbuf - 1u);
      if (ll < 0) rc = -1;
      else { fsz = (uint64_t)ll; llb_wstm_sha256_bytes(lbuf, (size_t)ll, child_sha); }
    }
    if (rc != 0) break;
    llb_wstm_sha256_update(&ctx, &etype, 1);
    llb_wstm_sha256_update(&ctx, names[i], strlen(names[i]) + 1u);
    llb_wstm_sha256_update(&ctx, &fmode, sizeof fmode);
    llb_wstm_sha256_update(&ctx, &fsz, sizeof fsz);
    llb_wstm_sha256_update(&ctx, child_sha, 32);
  }
  for (size_t i = 0u; i < cnt; i++) free(names[i]);
  free(names);
  closedir(d);
  if (rc == 0) llb_wstm_sha256_final(&ctx, out);
  return rc;
}

static inline int llb_wstm_merkle_dir(const char* dir_path, uint8_t out[32]) {
  int dfd = llb_wstm_open_root_dir(dir_path);
  if (dfd < 0) return -1;
  int rc = llb_wstm_merkle_dir_fd(dfd, out);
  int sv_err = errno;
  close(dfd);
  errno = sv_err;
  return rc;
}

static inline int llb_wstm_rm_rf(const char* path) {
  struct stat st;
  if (lstat(path, &st) != 0) return (errno == ENOENT) ? 0 : -1;
  if (!S_ISDIR(st.st_mode)) return unlink(path);
  DIR* d = opendir(path);
  if (!d) return -1;
  struct dirent* de;
  int rc = 0;
  while ((de = readdir(d)) != NULL) {
    if (!strcmp(de->d_name, ".") || !strcmp(de->d_name, "..")) continue;
    char child[LLB_WSTM_MAX_FULLPATH];
    int n = snprintf(child, sizeof child, "%s/%s", path, de->d_name);
    if (n <= 0 || (size_t)n >= sizeof child) { rc = -1; continue; }
    if (llb_wstm_rm_rf(child) != 0) rc = -1;
  }
  closedir(d);
  if (rmdir(path) != 0) rc = -1;
  return rc;
}

static inline int llb_wstm_retire_dir_durable(const char* meta_dir, const char* dir_path) {
  struct stat st;
  if (lstat(dir_path, &st) != 0) return (errno == ENOENT) ? 0 : -1;
  char detached[LLB_WSTM_MAX_FULLPATH];
  int n = snprintf(detached, sizeof detached, "%s/.wstm.retire.%ld.%llu",
                   meta_dir, (long)getpid(), (unsigned long long)llb_wstm_next_seq());
  if (n <= 0 || (size_t)n >= sizeof detached) return -1;
  if (rename(dir_path, detached) != 0) {
    if (errno == ENOENT) return 0;
    return -1;
  }
  if (llb_wstm_fsync_dir(meta_dir) != 0) return -1;
  int rc = llb_wstm_rm_rf(detached);
  if (llb_wstm_fsync_dir(meta_dir) != 0) rc = -1;
  return rc;
}

// Atomic temp-file write + explicit fchmod + fsync (immune to umask, power/SIGKILL crash, & shared hardlinks!)
static inline int llb_wstm_write_file_atomic_in_dfd(
    int pfd, const char* leaf, const void* data, size_t len, uint32_t mode) {
  struct stat st;
  if (fstatat(pfd, leaf, &st, AT_SYMLINK_NOFOLLOW) == 0 && S_ISDIR(st.st_mode)) {
    errno = EISDIR;
    return -1;
  }
  char tmp_leaf[LLB_WSTM_MAX_PATH];
  int n = snprintf(tmp_leaf, sizeof tmp_leaf, ".wstm.tmp.%ld.%llu",
                   (long)getpid(), (unsigned long long)llb_wstm_next_seq());
  if (n <= 0 || (size_t)n >= sizeof tmp_leaf) return -1;

  uint32_t eff_mode = (mode ? mode : 0644u) & 07777u;
  int fd = openat(pfd, tmp_leaf, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
  if (fd < 0) return -1;
  const uint8_t* p = (const uint8_t*)data;
  size_t left = len;
  while (left > 0u) {
    ssize_t w = write(fd, p, left);
    if (w < 0) {
      if (errno == EINTR) continue;
      close(fd);
      (void)unlinkat(pfd, tmp_leaf, 0);
      return -1;
    }
    p += (size_t)w;
    left -= (size_t)w;
  }
  if (fchmod(fd, (mode_t)eff_mode) != 0 || fsync(fd) != 0 || close(fd) != 0) {
    (void)close(fd);
    (void)unlinkat(pfd, tmp_leaf, 0);
    return -1;
  }
  if (renameat(pfd, tmp_leaf, pfd, leaf) != 0) {
    (void)unlinkat(pfd, tmp_leaf, 0);
    return -1;
  }
  if (fsync(pfd) != 0) return -1;
  return 0;
}

static inline int llb_wstm_write_file_atomic_at(
    int root_dfd, const char* rel_path, const void* data, size_t len, uint32_t mode) {
  int pfd = -1;
  char leaf[LLB_WSTM_MAX_PATH];
  if (llb_wstm_resolve_parent_at(root_dfd, rel_path, 1, &pfd, leaf) != 0) return -1;
  int rc = llb_wstm_write_file_atomic_in_dfd(pfd, leaf, data, len, mode);
  int sv_err = errno;
  close(pfd);
  errno = sv_err;
  return rc;
}

static inline int llb_wstm_symlink_atomic_in_dfd(int pfd, const char* leaf, const char* target) {
  if (!target || target[0] == '\0' || strlen(target) >= LLB_WSTM_MAX_PATH) {
    errno = EINVAL;
    return -1;
  }
  struct stat st;
  if (fstatat(pfd, leaf, &st, AT_SYMLINK_NOFOLLOW) == 0 && S_ISDIR(st.st_mode)) {
    errno = EISDIR;
    return -1;
  }
  char tmp_leaf[LLB_WSTM_MAX_PATH];
  int n = snprintf(tmp_leaf, sizeof tmp_leaf, ".wstm.tmp.lnk.%ld.%llu",
                   (long)getpid(), (unsigned long long)llb_wstm_next_seq());
  if (n <= 0 || (size_t)n >= sizeof tmp_leaf) return -1;
  if (symlinkat(target, pfd, tmp_leaf) != 0) return -1;
  if (renameat(pfd, tmp_leaf, pfd, leaf) != 0) {
    (void)unlinkat(pfd, tmp_leaf, 0);
    return -1;
  }
  if (fsync(pfd) != 0) return -1;
  return 0;
}

static inline int llb_wstm_symlink_atomic_at(int root_dfd, const char* rel_path, const char* target) {
  int pfd = -1;
  char leaf[LLB_WSTM_MAX_PATH];
  if (llb_wstm_resolve_parent_at(root_dfd, rel_path, 1, &pfd, leaf) != 0) return -1;
  int rc = llb_wstm_symlink_atomic_in_dfd(pfd, leaf, target);
  int sv_err = errno;
  close(pfd);
  errno = sv_err;
  return rc;
}

static inline int llb_wstm_write_file_atomic(
    const char* dst_path, const void* data, size_t len, uint32_t mode) {
  if (llb_wstm_ensure_parent_dir(dst_path) != 0) return -1;
  char tmp_path[LLB_WSTM_MAX_FULLPATH];
  const char* slash = strrchr(dst_path, '/');
  int n;
  if (slash) {
    size_t dlen = (size_t)(slash - dst_path);
    n = snprintf(tmp_path, sizeof tmp_path, "%.*s/.wstm.tmp.%ld.%llu",
                 (int)dlen, dst_path, (long)getpid(), (unsigned long long)llb_wstm_next_seq());
  } else {
    n = snprintf(tmp_path, sizeof tmp_path, ".wstm.tmp.%ld.%llu",
                 (long)getpid(), (unsigned long long)llb_wstm_next_seq());
  }
  if (n <= 0 || (size_t)n >= sizeof tmp_path) return -1;

  uint32_t eff_mode = (mode ? mode : 0644u) & 07777u;
  int fd = open(tmp_path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
  if (fd < 0) return -1;
  const uint8_t* p = (const uint8_t*)data;
  size_t left = len;
  while (left > 0u) {
    ssize_t w = write(fd, p, left);
    if (w < 0) {
      if (errno == EINTR) continue;
      close(fd); unlink(tmp_path); return -1;
    }
    p += (size_t)w;
    left -= (size_t)w;
  }
  if (fchmod(fd, (mode_t)eff_mode) != 0 || fsync(fd) != 0 || close(fd) != 0) {
    (void)close(fd); unlink(tmp_path); return -1;
  }
  if (rename(tmp_path, dst_path) != 0) { unlink(tmp_path); return -1; }
  if (llb_wstm_fsync_parent_of(dst_path) != 0) return -1;
  return 0;
}

// Copy single file via Btrfs FICLONE -> Hardlink -> Byte-Copy fallback, preserving exact 12-bit mode
static inline int llb_wstm_copy_file_cow(
    const char* src_path, const char* dst_path, uint32_t mode, int req_cow_mode, int* out_mode_used) {
  uint32_t eff_mode = (mode ? mode : 0644u) & 07777u;
  if (req_cow_mode == LLB_WSTM_COW_HARDLINK) {
    if (link(src_path, dst_path) == 0) {
      if (out_mode_used) *out_mode_used = LLB_WSTM_COW_HARDLINK;
      return 0;
    }
  }
  if (req_cow_mode == LLB_WSTM_COW_AUTO || req_cow_mode == LLB_WSTM_COW_FICLONE) {
    int sfd = open(src_path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (sfd >= 0) {
      int dfd = open(dst_path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
      if (dfd >= 0) {
        if (ioctl(dfd, FICLONE, sfd) == 0 && fchmod(dfd, (mode_t)eff_mode) == 0) {
          close(dfd); close(sfd);
          if (out_mode_used) *out_mode_used = LLB_WSTM_COW_FICLONE;
          return 0;
        }
        close(dfd);
        unlink(dst_path);
      }
      close(sfd);
    }
    if (req_cow_mode == LLB_WSTM_COW_AUTO && link(src_path, dst_path) == 0) {
      if (out_mode_used) *out_mode_used = LLB_WSTM_COW_HARDLINK;
      return 0;
    }
    if (req_cow_mode == LLB_WSTM_COW_FICLONE) return -1;
  }
  // Final fallback: streaming byte copy into newly created file + fchmod
  int sfd = open(src_path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
  if (sfd < 0) return -1;
  int dfd = open(dst_path, O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW | O_CLOEXEC, 0600);
  if (dfd < 0) { close(sfd); return -1; }
  uint8_t buf[32768];
  ssize_t r;
  int err = 0;
  while ((r = read(sfd, buf, sizeof buf)) > 0) {
    const uint8_t* p = buf;
    ssize_t left = r;
    while (left > 0) {
      ssize_t w = write(dfd, p, (size_t)left);
      if (w < 0) { if (errno == EINTR) continue; err = 1; break; }
      p += w; left -= w;
    }
    if (err) break;
  }
  if (fchmod(dfd, (mode_t)eff_mode) != 0 || fsync(dfd) != 0) err = 1;
  if (close(dfd) != 0) err = 1;
  close(sfd);
  if (r < 0 || err) { unlink(dst_path); return -1; }
  if (llb_wstm_fsync_parent_of(dst_path) != 0) return -1;
  return 0;
}

static inline int llb_wstm_clone_dir_cow(
    const char* src_dir, const char* dst_dir, int req_cow_mode, int* io_mode_used) {
  struct stat root_st;
  if (lstat(src_dir, &root_st) != 0 || !S_ISDIR(root_st.st_mode)) return -1;
  if (mkdir(dst_dir, 0755) != 0 && errno != EEXIST) return -1;
  (void)chmod(dst_dir, (mode_t)(root_st.st_mode & 07777u));
  DIR* d = opendir(src_dir);
  if (!d) return -1;
  struct dirent* de;
  int rc = 0;
  while ((de = readdir(d)) != NULL && rc == 0) {
    if (!strcmp(de->d_name, ".") || !strcmp(de->d_name, "..")) continue;
    if (llb_wstm_is_reserved_name(de->d_name)) continue;
    char sp[LLB_WSTM_MAX_FULLPATH], dp[LLB_WSTM_MAX_FULLPATH];
    int ns = snprintf(sp, sizeof sp, "%s/%s", src_dir, de->d_name);
    int nd = snprintf(dp, sizeof dp, "%s/%s", dst_dir, de->d_name);
    if (ns <= 0 || (size_t)ns >= sizeof sp || nd <= 0 || (size_t)nd >= sizeof dp) { rc = -1; break; }
    struct stat st;
    if (lstat(sp, &st) != 0) { rc = -1; break; }
    if (S_ISDIR(st.st_mode)) {
      rc = llb_wstm_clone_dir_cow(sp, dp, req_cow_mode, io_mode_used);
    } else if (S_ISREG(st.st_mode)) {
      int m = req_cow_mode;
      rc = llb_wstm_copy_file_cow(sp, dp, (uint32_t)(st.st_mode & 07777u), req_cow_mode, &m);
      if (rc == 0 && io_mode_used && *io_mode_used == 0) *io_mode_used = m;
    } else if (S_ISLNK(st.st_mode)) {
      char lbuf[LLB_WSTM_MAX_FULLPATH];
      ssize_t ll = readlink(sp, lbuf, sizeof lbuf - 1u);
      if (ll < 0) rc = -1;
      else { lbuf[ll] = '\0'; rc = symlink(lbuf, dp); }
    }
  }
  closedir(d);
  return rc;
}

// Non-privileged probe of rootless overlayfs (returns 0 if mount succeeds, -1 with errno if restricted)
static inline int llb_wstm_probe_overlayfs(const char* scratch_dir, int* out_errno) {
#ifdef __linux__
  char lo[LLB_WSTM_MAX_FULLPATH], up[LLB_WSTM_MAX_FULLPATH], wk[LLB_WSTM_MAX_FULLPATH], mg[LLB_WSTM_MAX_FULLPATH];
  char opts[2200];
  if (llb_wstm_cat_path(lo, sizeof lo, scratch_dir, "/ov_lo") != 0 ||
      llb_wstm_cat_path(up, sizeof up, scratch_dir, "/ov_up") != 0 ||
      llb_wstm_cat_path(wk, sizeof wk, scratch_dir, "/ov_wk") != 0 ||
      llb_wstm_cat_path(mg, sizeof mg, scratch_dir, "/ov_mg") != 0) {
    if (out_errno) *out_errno = ENAMETOOLONG;
    return -1;
  }
  if (llb_wstm_mkdir_p(lo) != 0 || llb_wstm_mkdir_p(up) != 0 ||
      llb_wstm_mkdir_p(wk) != 0 || llb_wstm_mkdir_p(mg) != 0) {
    if (out_errno) *out_errno = errno;
    return -1;
  }
  snprintf(opts, sizeof opts, "lowerdir=%s,upperdir=%s,workdir=%s", lo, up, wk);
  int rc = mount("overlay", mg, "overlay", 0, opts);
  int sv_err = errno;
  if (rc == 0) umount2(mg, MNT_DETACH);
  llb_wstm_rm_rf(lo); llb_wstm_rm_rf(up); llb_wstm_rm_rf(wk); llb_wstm_rm_rf(mg);
  if (out_errno) *out_errno = (rc == 0) ? 0 : sv_err;
  return rc;
#else
  (void)scratch_dir;
  if (out_errno) *out_errno = ENOSYS;
  return -1;
#endif
}

// ============================================================================
// 3. Complete Typed Entry Identity & Workspace STM Structures
// ============================================================================

typedef struct {
  int      entry_type; // LLB_WSTM_ENTRY_{ABSENT,REGULAR,DIR,SYMLINK,OTHER}
  uint32_t mode;       // 12-bit mode for REGULAR/DIR, 0777u for SYMLINK, 0 for ABSENT
  uint64_t size;       // byte size for REGULAR, link length for SYMLINK, 0 for DIR/ABSENT
  uint8_t  digest[32]; // content SHA-256 (REG), link-target SHA-256 (SYMLINK), dir-listing SHA-256 (DIR)
} LlbWstmEntryId;

static inline int llb_wstm_entry_id_eq(const LlbWstmEntryId* a, const LlbWstmEntryId* b) {
  if (a->entry_type != b->entry_type) return 0;
  if (a->entry_type == LLB_WSTM_ENTRY_ABSENT) return 1;
  if (a->mode != b->mode || a->size != b->size) return 0;
  return memcmp(a->digest, b->digest, 32u) == 0;
}

// Inspect any relative path (or ".") inside `root_dfd` using anchored O_NOFOLLOW traversal!
// Returns 0 on success (including `ENOENT` -> `LLB_WSTM_ENTRY_ABSENT`), -1 on symlink traversal / I/O error.
static inline int llb_wstm_inspect_entry_at(
    int root_dfd, const char* rel_path, LlbWstmEntryId* out_id) {
  if (root_dfd < 0 || !rel_path || !out_id) {
    errno = EINVAL;
    return -1;
  }
  memset(out_id, 0, sizeof *out_id);

  if (rel_path[0] == '\0' || (rel_path[0] == '.' && rel_path[1] == '\0')) {
    struct stat st;
    if (fstat(root_dfd, &st) != 0 || !S_ISDIR(st.st_mode)) return -1;
    out_id->entry_type = LLB_WSTM_ENTRY_DIR;
    out_id->mode       = (uint32_t)(st.st_mode & 07777u);
    out_id->size       = 0ULL;
    return llb_wstm_dir_listing_sha256_fd(root_dfd, out_id->digest);
  }

  int pfd = -1;
  char leaf[LLB_WSTM_MAX_PATH];
  if (llb_wstm_resolve_parent_at(root_dfd, rel_path, 0, &pfd, leaf) != 0) {
    if (errno == ENOENT) {
      out_id->entry_type = LLB_WSTM_ENTRY_ABSENT;
      return 0;
    }
    return -1;
  }

  struct stat st;
  if (fstatat(pfd, leaf, &st, AT_SYMLINK_NOFOLLOW) != 0) {
    int sv_err = errno;
    close(pfd);
    if (sv_err == ENOENT) {
      out_id->entry_type = LLB_WSTM_ENTRY_ABSENT;
      return 0;
    }
    errno = sv_err;
    return -1;
  }

  if (S_ISREG(st.st_mode)) {
    int fd = openat(pfd, leaf, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    int sv_err = errno;
    close(pfd);
    if (fd < 0) { errno = sv_err; return -1; }
    uint64_t fsz = 0ULL;
    uint32_t fmode = 0u;
    int rc = llb_wstm_sha256_fd(fd, out_id->digest, &fsz, &fmode);
    sv_err = errno;
    close(fd);
    if (rc != 0) { errno = sv_err; return -1; }
    out_id->entry_type = LLB_WSTM_ENTRY_REGULAR;
    out_id->mode       = fmode;
    out_id->size       = fsz;
    return 0;
  }

  if (S_ISLNK(st.st_mode)) {
    char lbuf[LLB_WSTM_MAX_FULLPATH];
    ssize_t ll = readlinkat(pfd, leaf, lbuf, sizeof lbuf - 1u);
    int sv_err = errno;
    close(pfd);
    if (ll < 0) { errno = sv_err; return -1; }
    out_id->entry_type = LLB_WSTM_ENTRY_SYMLINK;
    out_id->mode       = 0777u;
    out_id->size       = (uint64_t)ll;
    llb_wstm_sha256_bytes(lbuf, (size_t)ll, out_id->digest);
    return 0;
  }

  if (S_ISDIR(st.st_mode)) {
    int cfd = openat(pfd, leaf, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    int sv_err = errno;
    close(pfd);
    if (cfd < 0) { errno = sv_err; return -1; }
    int rc = llb_wstm_dir_listing_sha256_fd(cfd, out_id->digest);
    sv_err = errno;
    close(cfd);
    if (rc != 0) { errno = sv_err; return -1; }
    out_id->entry_type = LLB_WSTM_ENTRY_DIR;
    out_id->mode       = (uint32_t)(st.st_mode & 07777u);
    out_id->size       = 0ULL;
    return 0;
  }

  close(pfd);
  out_id->entry_type = LLB_WSTM_ENTRY_OTHER;
  out_id->mode       = (uint32_t)(st.st_mode & 07777u);
  out_id->size       = 0ULL;
  return 0;
}

typedef struct {
  uint64_t magic;
  uint32_t version;
  uint32_t reserved;
  uint64_t world_epoch;
  uint8_t  world_cid[32];
  uint64_t txn_counter;
  uint64_t commit_fast_count;
  uint64_t commit_merged_count;
  uint64_t abort_count;
  uint8_t  record_sha256[32];
} LlbWorldStateDisk;

typedef struct {
  char base_dir[LLB_WSTM_MAX_FULLPATH];
  char meta_dir[LLB_WSTM_MAX_FULLPATH];
  char lock_path[LLB_WSTM_MAX_FULLPATH];
  char state_path[LLB_WSTM_MAX_FULLPATH];
  char branches_dir[LLB_WSTM_MAX_FULLPATH];
  char journal_dir[LLB_WSTM_MAX_FULLPATH];
  char journal_path[LLB_WSTM_MAX_FULLPATH];
  char commits_dir[LLB_WSTM_MAX_FULLPATH];
  int  preferred_cow_mode;             // LLB_WSTM_COW_AUTO / FICLONE / HARDLINK
  int  coordinated_mode;               // 1 = yield journal recovery to LlbOmegaTx coordinator
  int  fail_at_publish_step;           // 0 = off; 1..K = after write i; K+1 = Merkle; K+2 = state-write
  int  sigkill_at_publish_step;        // 0 = off; 1..K+1 = raise(SIGKILL) mid-publication for crash test
  int  sigkill_during_undo_after_step; // 0 = off; N = raise(SIGKILL) after rolling back N entries
} LlbWorldStm;

typedef struct {
  char           rel_path[LLB_WSTM_MAX_PATH];
  int            is_dir_listing;
  LlbWstmEntryId expected_id;
} LlbWstmReadEntry;

typedef struct {
  char           rel_path[LLB_WSTM_MAX_PATH];
  int            op; // LLB_WSTM_OP_{WRITE_FILE, DELETE_FILE, SYMLINK}
  LlbWstmEntryId base_id;
  LlbWstmEntryId new_id;
  char           link_target[LLB_WSTM_MAX_PATH];
} LlbWstmWriteEntry;

typedef struct {
  uint64_t          txn_id;
  uint32_t          worker_id;
  uint64_t          premise_mask;
  uint64_t          base_epoch;
  uint8_t           base_world_cid[32];
  int               cow_mode_used;
  int               active;
  char              branch_dir[LLB_WSTM_MAX_FULLPATH];
  int               n_reads;
  LlbWstmReadEntry  reads[LLB_WSTM_MAX_READS];
  int               n_writes;
  LlbWstmWriteEntry writes[LLB_WSTM_MAX_WRITES];
} LlbWorldTxn;

typedef struct {
  int      status;                     // LLB_WSTM_COMMIT_* or LLB_WSTM_ABORT_*
  char     conflict_path[LLB_WSTM_MAX_PATH];
  uint64_t nogood_premise_mask;        // DDB Nogood bitmask emitted on conflict!
  uint64_t committed_epoch;
  uint8_t  committed_world_cid[32];
} LlbWorldConflict;

// Durable Undo Journal structures (Astra Round 3A §4B Blocker 3)
typedef struct {
  char     rel_path[LLB_WSTM_MAX_PATH];
  int      had_preimage;
  int      pre_type;
  uint32_t pre_mode;
  uint32_t reserved_pad;
} LlbWstmJournalEntry;

typedef struct {
  uint64_t            magic;
  LlbWorldStateDisk   prev_state;
  uint32_t            n_entries;
  uint32_t            n_created_dirs;
  LlbWstmJournalEntry entries[LLB_WSTM_MAX_WRITES];
  char                created_dirs[LLB_WSTM_MAX_NEWDIRS][LLB_WSTM_MAX_PATH];
} LlbWstmJournalDisk;

static inline void llb_wstm_put_u64_le(uint8_t dst[8], uint64_t v) {
  for (int i = 0; i < 8; i++) dst[i] = (uint8_t)((v >> (i * 8)) & 0xffu);
}

static inline void llb_wstm_put_u32_le(uint8_t dst[4], uint32_t v) {
  for (int i = 0; i < 4; i++) dst[i] = (uint8_t)((v >> (i * 8)) & 0xffu);
}

static inline void llb_wstm_state_compute_hash(const LlbWorldStateDisk* st, uint8_t out[32]) {
  LlbWstmSha256 ctx;
  llb_wstm_sha256_init(&ctx);
  uint8_t b8[8], b4[4];
  llb_wstm_sha256_update(&ctx, "WSTM-STATE-v2", 13u);
  llb_wstm_put_u64_le(b8, st->magic);               llb_wstm_sha256_update(&ctx, b8, 8u);
  llb_wstm_put_u32_le(b4, st->version);             llb_wstm_sha256_update(&ctx, b4, 4u);
  llb_wstm_put_u32_le(b4, st->reserved);            llb_wstm_sha256_update(&ctx, b4, 4u);
  llb_wstm_put_u64_le(b8, st->world_epoch);         llb_wstm_sha256_update(&ctx, b8, 8u);
  llb_wstm_sha256_update(&ctx, st->world_cid, 32u);
  llb_wstm_put_u64_le(b8, st->txn_counter);         llb_wstm_sha256_update(&ctx, b8, 8u);
  llb_wstm_put_u64_le(b8, st->commit_fast_count);   llb_wstm_sha256_update(&ctx, b8, 8u);
  llb_wstm_put_u64_le(b8, st->commit_merged_count); llb_wstm_sha256_update(&ctx, b8, 8u);
  llb_wstm_put_u64_le(b8, st->abort_count);         llb_wstm_sha256_update(&ctx, b8, 8u);
  llb_wstm_sha256_final(&ctx, out);
}

// Returns 0 on valid checksummed state, 1 if ENOENT (absent), -1 if corrupt/unreadable.
static inline int llb_wstm_state_read_ex(const LlbWorldStm* w, LlbWorldStateDisk* out) {
  if (!w || !out) return -1;
  int fd = open(w->state_path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
  if (fd < 0) return (errno == ENOENT) ? 1 : -1;
  struct stat fst;
  if (fstat(fd, &fst) != 0 || !S_ISREG(fst.st_mode) || fst.st_size != (off_t)sizeof(*out)) {
    close(fd);
    return -1;
  }
  size_t need = sizeof(*out), got = 0u;
  uint8_t* dst = (uint8_t*)out;
  while (got < need) {
    ssize_t r = read(fd, dst + got, need - got);
    if (r < 0) { if (errno == EINTR) continue; close(fd); return -1; }
    if (r == 0) break;
    got += (size_t)r;
  }
  close(fd);
  if (got != need || out->magic != LLB_WSTM_STATE_MAGIC ||
      out->version != LLB_WSTM_STATE_VERSION || out->world_epoch == 0ULL) {
    return -1;
  }
  uint8_t exp_hash[32];
  llb_wstm_state_compute_hash(out, exp_hash);
  if (memcmp(exp_hash, out->record_sha256, 32u) != 0) return -1;
  return 0;
}

static inline int llb_wstm_state_read(const LlbWorldStm* w, LlbWorldStateDisk* out) {
  return (llb_wstm_state_read_ex(w, out) == 0) ? 0 : -1;
}

static inline int llb_wstm_state_write(const LlbWorldStm* w, const LlbWorldStateDisk* st) {
  if (!w || !st || st->world_epoch == 0ULL) return -1;
  LlbWorldStateDisk sealed = *st;
  sealed.magic    = LLB_WSTM_STATE_MAGIC;
  sealed.version  = LLB_WSTM_STATE_VERSION;
  sealed.reserved = 0u;
  llb_wstm_state_compute_hash(&sealed, sealed.record_sha256);
  return llb_wstm_write_file_atomic(w->state_path, &sealed, sizeof sealed, 0644u);
}

// Replay undo journal in reverse order (`n_entries - 1 .. 0`, then `created_dirs` `n_created_dirs - 1 .. 0`)!
static inline int llb_wstm_journal_rollback_locked(
    const LlbWorldStm* w, const LlbWstmJournalDisk* jnl) {
  int base_dfd = llb_wstm_open_root_dir(w->base_dir);
  if (base_dfd < 0) return -1;
  int rc = 0;

  int rolled = 0;
  for (int i = (int)jnl->n_entries - 1; i >= 0; i--) {
    const LlbWstmJournalEntry* je = &jnl->entries[i];
    if (!je->had_preimage) {
      int pfd = -1;
      char leaf[LLB_WSTM_MAX_PATH];
      if (llb_wstm_resolve_parent_at(base_dfd, je->rel_path, 0, &pfd, leaf) == 0) {
        if (unlinkat(pfd, leaf, 0) == 0) {
          if (fsync(pfd) != 0) rc = -1;
        } else if (errno != ENOENT) {
          rc = -1;
        }
        close(pfd);
      } else if (errno != ENOENT) {
        rc = -1;
      }
    } else {
      char undo_path[LLB_WSTM_MAX_FULLPATH];
      int un = snprintf(undo_path, sizeof undo_path, "%s/undo_%d", w->journal_dir, i);
      if (un <= 0 || (size_t)un >= sizeof undo_path) { rc = -1; continue; }

      if (je->pre_type == LLB_WSTM_ENTRY_REGULAR) {
        int pfd = -1;
        char leaf[LLB_WSTM_MAX_PATH];
        if (llb_wstm_resolve_parent_at(base_dfd, je->rel_path, 1, &pfd, leaf) != 0) {
          rc = -1;
          continue;
        }
        // Astra Round 3B §6: NEVER consume/move `undo_path` during rollback!
        // Restore into `base_dir` via non-destructive copy/temp+fsync+rename so `undo_path`
        // remains intact on disk if a second crash interrupts recovery!
        int ufd = open(undo_path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
        if (ufd < 0) {
          rc = -1;
        } else {
          struct stat ust;
          if (fstat(ufd, &ust) != 0 || ust.st_size < 0) {
            close(ufd);
            rc = -1;
          } else {
            size_t usz = (size_t)ust.st_size;
            uint8_t* ubuf = (uint8_t*)malloc(usz > 0u ? usz : 1u);
            if (!ubuf) {
              close(ufd);
              rc = -1;
            } else {
              size_t got = 0u;
              while (got < usz) {
                ssize_t r = read(ufd, ubuf + got, usz - got);
                if (r < 0) { if (errno == EINTR) continue; break; }
                if (r == 0) break;
                got += (size_t)r;
              }
              close(ufd);
              if (got != usz ||
                  llb_wstm_write_file_atomic_in_dfd(pfd, leaf, ubuf, usz, je->pre_mode) != 0) {
                rc = -1;
              }
              free(ubuf);
            }
          }
        }
        close(pfd);
      } else if (je->pre_type == LLB_WSTM_ENTRY_SYMLINK) {
        char lbuf[LLB_WSTM_MAX_FULLPATH];
        ssize_t ll = readlink(undo_path, lbuf, sizeof lbuf - 1u);
        if (ll < 0) {
          rc = -1;
        } else {
          lbuf[ll] = '\0';
          if (llb_wstm_symlink_atomic_at(base_dfd, je->rel_path, lbuf) != 0) rc = -1;
        }
      }
    }
    rolled++;
    // Astra Round 2 §2.6: True mid-UNDO SIGKILL hook fires *after* N entries have actually rolled back!
    if (w->sigkill_during_undo_after_step > 0 && rolled == w->sigkill_during_undo_after_step) {
      raise(SIGKILL);
    }
  }

  // Remove any parent directories newly created during the aborted publication (deepest-first!)
  for (int d = (int)jnl->n_created_dirs - 1; d >= 0; d--) {
    int pfd = -1;
    char leaf[LLB_WSTM_MAX_PATH];
    if (llb_wstm_resolve_parent_at(base_dfd, jnl->created_dirs[d], 0, &pfd, leaf) == 0) {
      if (unlinkat(pfd, leaf, AT_REMOVEDIR) == 0) {
        if (fsync(pfd) != 0) rc = -1;
      } else if (errno != ENOENT && errno != ENOTEMPTY) {
        rc = -1;
      }
      close(pfd);
    } else if (errno != ENOENT) {
      rc = -1;
    }
  }

  close(base_dfd);
  return rc;
}

static inline int llb_wstm_has_commit_records(const LlbWorldStm* w) {
  if (!w || !w->commits_dir[0]) return 0;
  DIR* d = opendir(w->commits_dir);
  if (!d) return (errno == ENOENT) ? 0 : -1;
  struct dirent* de;
  int found = 0;
  while ((de = readdir(d)) != NULL) {
    size_t nl = strlen(de->d_name);
    if (nl > 7u && strcmp(de->d_name + nl - 7u, ".commit") == 0) {
      found = 1;
      break;
    }
  }
  closedir(d);
  return found;
}

// Check for & recover any interrupted mid-publication undo journal while holding `world.lock`!
static inline int llb_wstm_recover_locked(const LlbWorldStm* w) {
  if (!w) return -1;
  // Astra Ceiling 6.0 §5.1 / Round 2 §2.6: Coordinated recovery takes strict priority!
  // Never let standalone recovery independently undo a coordinator-managed workspace.
  if (w->coordinated_mode) return 0;
  if (llb_wstm_has_commit_records(w) != 0) return -1;

  struct stat jst;
  if (lstat(w->journal_path, &jst) != 0) {
    if (errno == ENOENT) {
      (void)llb_wstm_retire_dir_durable(w->meta_dir, w->journal_dir);
      return 0;
    }
    return -1;
  }

  LlbWstmJournalDisk* jnl = (LlbWstmJournalDisk*)calloc(1u, sizeof(LlbWstmJournalDisk));
  if (!jnl) return -1;

  int fd = open(w->journal_path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
  if (fd < 0) { free(jnl); return -1; }
  size_t need = sizeof(*jnl), got = 0u;
  uint8_t* dst = (uint8_t*)jnl;
  while (got < need) {
    ssize_t r = read(fd, dst + got, need - got);
    if (r < 0) { if (errno == EINTR) continue; break; }
    if (r == 0) break;
    got += (size_t)r;
  }
  close(fd);

  if (got != need || jnl->magic != LLB_WSTM_JOURNAL_MAGIC ||
      jnl->n_entries > LLB_WSTM_MAX_WRITES || jnl->n_created_dirs > LLB_WSTM_MAX_NEWDIRS) {
    free(jnl);
    return -1;
  }

  LlbWorldStateDisk cur_st;
  int have_st = (llb_wstm_state_read_ex(w, &cur_st) == 0);
  int rc = 0;

  // `world_state.bin` atomic rename (`epoch -> epoch + 1`) is the linearizable commit point:
  // if `world_epoch` has NOT advanced past `jnl->prev_state.world_epoch`, roll back completely!
  if (!have_st || cur_st.world_epoch <= jnl->prev_state.world_epoch) {
    if (llb_wstm_journal_rollback_locked(w, jnl) != 0) {
      rc = -1;
    } else {
      LlbWorldStateDisk restored = jnl->prev_state;
      restored.abort_count++;
      uint8_t check_cid[32];
      if (llb_wstm_merkle_dir(w->base_dir, check_cid) != 0 ||
          memcmp(check_cid, restored.world_cid, 32u) != 0 ||
          llb_wstm_state_write(w, &restored) != 0) {
        rc = -1;
      }
    }
  }

  free(jnl);
  if (rc == 0) {
    if (llb_wstm_retire_dir_durable(w->meta_dir, w->journal_dir) != 0) rc = -1;
  }
  return rc;
}

static inline int llb_wstm_lock_raw(const LlbWorldStm* w) {
  int fd = open(w->lock_path, O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0644);
  if (fd < 0) return -1;
  while (flock(fd, LOCK_EX) != 0) {
    if (errno != EINTR) { close(fd); return -1; }
  }
  return fd;
}

static inline void llb_wstm_unlock(int lock_fd) {
  if (lock_fd >= 0) {
    flock(lock_fd, LOCK_UN);
    close(lock_fd);
  }
}

static inline int llb_wstm_lock(const LlbWorldStm* w) {
  int fd = llb_wstm_lock_raw(w);
  if (fd < 0) return -1;
  if (llb_wstm_recover_locked(w) != 0) {
    llb_wstm_unlock(fd);
    return -1;
  }
  return fd;
}

static inline int llb_wstm_recover(const LlbWorldStm* w) {
  if (!w) return -1;
  int lfd = llb_wstm_lock(w);
  if (lfd < 0) return -1;
  llb_wstm_unlock(lfd);
  return 0;
}

static inline int llb_wstm_bind_paths(
    LlbWorldStm* w, const char* base_dir, const char* meta_dir, int preferred_cow_mode) {
  if (!w || !base_dir || !meta_dir) return -1;
  memset(w, 0, sizeof *w);
  w->preferred_cow_mode = preferred_cow_mode;
  if (llb_wstm_cat_path(w->base_dir,     sizeof w->base_dir,     base_dir, "") != 0 ||
      llb_wstm_cat_path(w->meta_dir,     sizeof w->meta_dir,     meta_dir, "") != 0 ||
      llb_wstm_cat_path(w->lock_path,    sizeof w->lock_path,    meta_dir, "/world.lock") != 0 ||
      llb_wstm_cat_path(w->state_path,   sizeof w->state_path,   meta_dir, "/world_state.bin") != 0 ||
      llb_wstm_cat_path(w->branches_dir, sizeof w->branches_dir, meta_dir, "/branches") != 0 ||
      llb_wstm_cat_path(w->journal_dir,  sizeof w->journal_dir,  meta_dir, "/journal") != 0 ||
      llb_wstm_cat_path(w->journal_path, sizeof w->journal_path, meta_dir, "/journal/journal.bin") != 0 ||
      llb_wstm_cat_path(w->commits_dir,  sizeof w->commits_dir,  meta_dir, "/commits") != 0) {
    return -1;
  }
  if (llb_wstm_mkdir_p(w->base_dir) != 0 ||
      llb_wstm_mkdir_p(w->meta_dir) != 0 ||
      llb_wstm_mkdir_p(w->branches_dir) != 0) return -1;
  return 0;
}

// Monotonic open-or-genesis initialization (Astra Ceiling 6.0 §5.2):
//   - Existing validated `world_state.bin` -> replays pending journal, verifies `base_dir` Merkle
//     CID, and PRESERVES persisted `world_epoch` + counters (never rewinds epoch to 1!).
//   - Absent `world_state.bin` -> refuses if coordinator commits exist; otherwise creates genesis
//     at `world_epoch = 1ULL`.
//   - Corrupt/unreadable `world_state.bin` -> fails closed (`-1`).
static inline int llb_wstm_open_or_init(
    LlbWorldStm* w, const char* base_dir, const char* meta_dir, int preferred_cow_mode) {
  if (llb_wstm_bind_paths(w, base_dir, meta_dir, preferred_cow_mode) != 0) return -1;

  int lfd = llb_wstm_lock_raw(w);
  if (lfd < 0) return -1;
  if (llb_wstm_recover_locked(w) != 0) {
    llb_wstm_unlock(lfd);
    return -1;
  }

  LlbWorldStateDisk st;
  int src = llb_wstm_state_read_ex(w, &st);
  if (src == 0) {
    uint8_t actual_cid[32];
    if (llb_wstm_merkle_dir(w->base_dir, actual_cid) != 0 ||
        memcmp(actual_cid, st.world_cid, 32u) != 0) {
      llb_wstm_unlock(lfd);
      return -1;
    }
    llb_wstm_unlock(lfd);
    return 0;
  }
  if (src < 0) {
    llb_wstm_unlock(lfd);
    return -1;
  }

  // `world_state.bin` is genuinely absent (`ENOENT`): refuse if coordinator commits already exist!
  if (llb_wstm_has_commit_records(w) != 0) {
    llb_wstm_unlock(lfd);
    return -1;
  }

  memset(&st, 0, sizeof st);
  if (llb_wstm_merkle_dir(w->base_dir, st.world_cid) != 0) {
    llb_wstm_unlock(lfd);
    return -1;
  }
  st.world_epoch = 1ULL;
  int rc = llb_wstm_state_write(w, &st);
  llb_wstm_unlock(lfd);
  return rc;
}

static inline int llb_wstm_init(
    LlbWorldStm* w, const char* base_dir, const char* meta_dir, int preferred_cow_mode) {
  return llb_wstm_open_or_init(w, base_dir, meta_dir, preferred_cow_mode);
}

static inline int llb_wstm_fork(
    const LlbWorldStm* w, uint32_t worker_id, uint64_t premise_mask, LlbWorldTxn* txn) {
  if (!w || !txn) return -1;
  memset(txn, 0, sizeof *txn);
  txn->worker_id = worker_id;
  txn->premise_mask = premise_mask;

  int lfd = llb_wstm_lock(w);
  if (lfd < 0) return -1;
  LlbWorldStateDisk st;
  if (llb_wstm_state_read(w, &st) != 0) { llb_wstm_unlock(lfd); return -1; }
  uint64_t tid = llb_wstm_next_seq();

  txn->txn_id = tid;
  txn->base_epoch = st.world_epoch;
  memcpy(txn->base_world_cid, st.world_cid, 32);

  int n = snprintf(txn->branch_dir, sizeof txn->branch_dir, "%s/txn_%llu_w%u_p%ld",
                   w->branches_dir, (unsigned long long)tid, worker_id, (long)getpid());
  if (n <= 0 || (size_t)n >= sizeof txn->branch_dir) { llb_wstm_unlock(lfd); return -1; }

  int used_mode = 0;
  int rc = llb_wstm_clone_dir_cow(w->base_dir, txn->branch_dir, w->preferred_cow_mode, &used_mode);
  llb_wstm_unlock(lfd);
  if (rc != 0) {
    llb_wstm_rm_rf(txn->branch_dir);
    return -1;
  }
  txn->cow_mode_used = used_mode ? used_mode : w->preferred_cow_mode;
  txn->active = 1;
  return 0;
}

// Track full typed entry identity `(entry_type, mode, size, content/link/dir digest)` via O_NOFOLLOW!
static inline int llb_wstm_read_track(LlbWorldTxn* txn, const char* rel_path) {
  if (!txn || !txn->active || !rel_path) return -1;
  if (llb_wstm_safe_relpath(rel_path) != 0) return -1;
  for (int i = 0; i < txn->n_reads; i++) {
    if (!txn->reads[i].is_dir_listing && strcmp(txn->reads[i].rel_path, rel_path) == 0) return 0;
  }
  if (txn->n_reads >= LLB_WSTM_MAX_READS) return -1;

  int bdfd = llb_wstm_open_root_dir(txn->branch_dir);
  if (bdfd < 0) return -1;
  LlbWstmEntryId eid;
  int irc = llb_wstm_inspect_entry_at(bdfd, rel_path, &eid);
  close(bdfd);
  if (irc != 0) return -1;

  LlbWstmReadEntry* re = &txn->reads[txn->n_reads];
  memset(re, 0, sizeof *re);
  snprintf(re->rel_path, sizeof re->rel_path, "%s", rel_path);
  re->is_dir_listing = 0;
  re->expected_id    = eid;
  txn->n_reads++;
  return 0;
}

// Track sorted directory membership (catches phantom file/symlink/dir creation, deletion, or type swap!)
static inline int llb_wstm_read_dir(LlbWorldTxn* txn, const char* rel_dir) {
  if (!txn || !txn->active || !rel_dir) return -1;
  const char* norm = (rel_dir[0] == '\0' || (rel_dir[0] == '.' && rel_dir[1] == '\0')) ? "." : rel_dir;
  if (strcmp(norm, ".") != 0 && llb_wstm_safe_relpath(norm) != 0) return -1;
  for (int i = 0; i < txn->n_reads; i++) {
    if (txn->reads[i].is_dir_listing && strcmp(txn->reads[i].rel_path, norm) == 0) return 0;
  }
  if (txn->n_reads >= LLB_WSTM_MAX_READS) return -1;

  int bdfd = llb_wstm_open_root_dir(txn->branch_dir);
  if (bdfd < 0) return -1;
  LlbWstmEntryId eid;
  int irc = llb_wstm_inspect_entry_at(bdfd, norm, &eid);
  close(bdfd);
  if (irc != 0) return -1;
  if (eid.entry_type != LLB_WSTM_ENTRY_DIR && eid.entry_type != LLB_WSTM_ENTRY_ABSENT) {
    errno = ENOTDIR;
    return -1;
  }

  LlbWstmReadEntry* re = &txn->reads[txn->n_reads];
  memset(re, 0, sizeof *re);
  snprintf(re->rel_path, sizeof re->rel_path, "%s", norm);
  re->is_dir_listing = 1;
  re->expected_id    = eid;
  txn->n_reads++;
  return 0;
}

static inline int llb_wstm_find_write_idx(const LlbWorldTxn* txn, const char* rel_path) {
  for (int i = 0; i < txn->n_writes; i++) {
    if (strcmp(txn->writes[i].rel_path, rel_path) == 0) return i;
  }
  return -1;
}

static inline int llb_wstm_find_or_add_write_at(
    LlbWorldTxn* txn, int branch_dfd, const char* rel_path, LlbWstmWriteEntry** out_we) {
  int idx = llb_wstm_find_write_idx(txn, rel_path);
  if (idx >= 0) {
    *out_we = &txn->writes[idx];
    return 0;
  }
  if (txn->n_writes >= LLB_WSTM_MAX_WRITES) return -1;

  // Snapshot full typed base identity BEFORE first branch mutation on `rel_path`!
  LlbWstmEntryId base_id;
  if (llb_wstm_inspect_entry_at(branch_dfd, rel_path, &base_id) != 0) return -1;
  if (base_id.entry_type == LLB_WSTM_ENTRY_DIR || base_id.entry_type == LLB_WSTM_ENTRY_OTHER) {
    errno = EISDIR;
    return -1;
  }

  LlbWstmWriteEntry* we = &txn->writes[txn->n_writes];
  memset(we, 0, sizeof *we);
  snprintf(we->rel_path, sizeof we->rel_path, "%s", rel_path);
  we->base_id = base_id;
  txn->n_writes++;
  *out_we = we;
  return 0;
}

static inline int llb_wstm_write_file(
    LlbWorldTxn* txn, const char* rel_path, const void* data, size_t len, uint32_t mode) {
  if (!txn || !txn->active || !rel_path || (!data && len > 0u)) return -1;
  if (llb_wstm_safe_relpath(rel_path) != 0) return -1;

  int bdfd = llb_wstm_open_root_dir(txn->branch_dir);
  if (bdfd < 0) return -1;

  LlbWstmWriteEntry* we = NULL;
  if (llb_wstm_find_or_add_write_at(txn, bdfd, rel_path, &we) != 0) {
    close(bdfd);
    return -1;
  }

  uint32_t eff_mode = (mode ? mode : 0644u) & 07777u;
  if (llb_wstm_write_file_atomic_at(bdfd, rel_path, data ? data : "", len, eff_mode) != 0) {
    close(bdfd);
    return -1;
  }
  close(bdfd);

  we->op                = LLB_WSTM_OP_WRITE_FILE;
  we->new_id.entry_type = LLB_WSTM_ENTRY_REGULAR;
  we->new_id.mode       = eff_mode;
  we->new_id.size       = (uint64_t)len;
  llb_wstm_sha256_bytes(data ? data : "", len, we->new_id.digest);
  we->link_target[0]    = '\0';
  return 0;
}

// CoW-safe permission change: breaks any shared hardlink via atomic temp+rename so base/siblings are untouched!
static inline int llb_wstm_chmod(LlbWorldTxn* txn, const char* rel_path, uint32_t new_mode) {
  if (!txn || !txn->active || !rel_path) return -1;
  if (llb_wstm_safe_relpath(rel_path) != 0) return -1;

  int bdfd = llb_wstm_open_root_dir(txn->branch_dir);
  if (bdfd < 0) return -1;

  LlbWstmEntryId cur_id;
  if (llb_wstm_inspect_entry_at(bdfd, rel_path, &cur_id) != 0 ||
      cur_id.entry_type != LLB_WSTM_ENTRY_REGULAR) {
    close(bdfd);
    return -1;
  }

  LlbWstmWriteEntry* we = NULL;
  if (llb_wstm_find_or_add_write_at(txn, bdfd, rel_path, &we) != 0) {
    close(bdfd);
    return -1;
  }

  int pfd = -1;
  char leaf[LLB_WSTM_MAX_PATH];
  if (llb_wstm_resolve_parent_at(bdfd, rel_path, 0, &pfd, leaf) != 0) {
    close(bdfd);
    return -1;
  }
  int sfd = openat(pfd, leaf, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
  if (sfd < 0) { close(pfd); close(bdfd); return -1; }
  size_t fsz = (size_t)cur_id.size;
  uint8_t* fbuf = (uint8_t*)malloc(fsz > 0u ? fsz : 1u);
  if (!fbuf) { close(sfd); close(pfd); close(bdfd); return -1; }
  size_t got = 0u;
  while (got < fsz) {
    ssize_t r = read(sfd, fbuf + got, fsz - got);
    if (r < 0) { if (errno == EINTR) continue; break; }
    if (r == 0) break;
    got += (size_t)r;
  }
  close(sfd);

  uint32_t eff_mode = new_mode & 07777u;
  int wrc = (got == fsz) ? llb_wstm_write_file_atomic_in_dfd(pfd, leaf, fbuf, fsz, eff_mode) : -1;
  free(fbuf);
  close(pfd);
  close(bdfd);
  if (wrc != 0) return -1;

  we->op          = LLB_WSTM_OP_WRITE_FILE;
  we->new_id      = cur_id;
  we->new_id.mode = eff_mode;
  we->link_target[0] = '\0';
  return 0;
}

static inline int llb_wstm_symlink(LlbWorldTxn* txn, const char* rel_path, const char* target) {
  if (!txn || !txn->active || !rel_path || !target || target[0] == '\0') return -1;
  size_t tlen = strlen(target);
  if (tlen >= LLB_WSTM_MAX_PATH || llb_wstm_safe_relpath(rel_path) != 0) return -1;

  int bdfd = llb_wstm_open_root_dir(txn->branch_dir);
  if (bdfd < 0) return -1;

  LlbWstmWriteEntry* we = NULL;
  if (llb_wstm_find_or_add_write_at(txn, bdfd, rel_path, &we) != 0) {
    close(bdfd);
    return -1;
  }
  if (llb_wstm_symlink_atomic_at(bdfd, rel_path, target) != 0) {
    close(bdfd);
    return -1;
  }
  close(bdfd);

  we->op                = LLB_WSTM_OP_SYMLINK;
  we->new_id.entry_type = LLB_WSTM_ENTRY_SYMLINK;
  we->new_id.mode       = 0777u;
  we->new_id.size       = (uint64_t)tlen;
  llb_wstm_sha256_bytes(target, tlen, we->new_id.digest);
  memcpy(we->link_target, target, tlen + 1u);
  return 0;
}

static inline int llb_wstm_delete_file(LlbWorldTxn* txn, const char* rel_path) {
  if (!txn || !txn->active || !rel_path) return -1;
  if (llb_wstm_safe_relpath(rel_path) != 0) return -1;

  int bdfd = llb_wstm_open_root_dir(txn->branch_dir);
  if (bdfd < 0) return -1;

  LlbWstmWriteEntry* we = NULL;
  if (llb_wstm_find_or_add_write_at(txn, bdfd, rel_path, &we) != 0) {
    close(bdfd);
    return -1;
  }

  int pfd = -1;
  char leaf[LLB_WSTM_MAX_PATH];
  if (llb_wstm_resolve_parent_at(bdfd, rel_path, 0, &pfd, leaf) == 0) {
    struct stat st;
    if (fstatat(pfd, leaf, &st, AT_SYMLINK_NOFOLLOW) == 0 && S_ISDIR(st.st_mode)) {
      close(pfd);
      close(bdfd);
      errno = EISDIR;
      return -1;
    }
    int urc = unlinkat(pfd, leaf, 0);
    int sv_err = errno;
    close(pfd);
    if (urc != 0 && sv_err != ENOENT) {
      close(bdfd);
      errno = sv_err;
      return -1;
    }
  } else if (errno != ENOENT) {
    close(bdfd);
    return -1;
  }
  close(bdfd);

  we->op = LLB_WSTM_OP_DELETE_FILE;
  memset(&we->new_id, 0, sizeof we->new_id);
  we->new_id.entry_type = LLB_WSTM_ENTRY_ABSENT;
  we->link_target[0]    = '\0';
  return 0;
}

// Explicit dual-endpoint transactional rename: tracks `src_rel` in R_set & W_set (DELETE)
// AND `dst_rel` in W_set (WRITE_FILE or SYMLINK), resolving both via anchored O_NOFOLLOW!
static inline int llb_wstm_rename(LlbWorldTxn* txn, const char* src_rel, const char* dst_rel) {
  if (!txn || !txn->active || !src_rel || !dst_rel) return -1;
  if (llb_wstm_safe_relpath(src_rel) != 0 || llb_wstm_safe_relpath(dst_rel) != 0) return -1;

  int bdfd = llb_wstm_open_root_dir(txn->branch_dir);
  if (bdfd < 0) return -1;

  LlbWstmEntryId src_cur, dst_cur;
  if (llb_wstm_inspect_entry_at(bdfd, src_rel, &src_cur) != 0 ||
      (src_cur.entry_type != LLB_WSTM_ENTRY_REGULAR && src_cur.entry_type != LLB_WSTM_ENTRY_SYMLINK)) {
    close(bdfd);
    return -1;
  }
  if (llb_wstm_inspect_entry_at(bdfd, dst_rel, &dst_cur) != 0 ||
      dst_cur.entry_type == LLB_WSTM_ENTRY_DIR || dst_cur.entry_type == LLB_WSTM_ENTRY_OTHER) {
    close(bdfd);
    return -1;
  }
  if (strcmp(src_rel, dst_rel) == 0) {
    close(bdfd);
    return 0;
  }

  // If `src_rel` was not previously modified in this transaction, record its base identity in R_set!
  if (llb_wstm_find_write_idx(txn, src_rel) < 0) {
    if (llb_wstm_read_track(txn, src_rel) != 0) {
      close(bdfd);
      return -1;
    }
  }

  LlbWstmWriteEntry* we_src = NULL;
  LlbWstmWriteEntry* we_dst = NULL;
  if (llb_wstm_find_or_add_write_at(txn, bdfd, src_rel, &we_src) != 0 ||
      llb_wstm_find_or_add_write_at(txn, bdfd, dst_rel, &we_dst) != 0) {
    close(bdfd);
    return -1;
  }

  int spfd = -1, dpfd = -1;
  char sleaf[LLB_WSTM_MAX_PATH], dleaf[LLB_WSTM_MAX_PATH];
  if (llb_wstm_resolve_parent_at(bdfd, src_rel, 0, &spfd, sleaf) != 0) {
    close(bdfd);
    return -1;
  }
  char link_buf[LLB_WSTM_MAX_PATH];
  link_buf[0] = '\0';
  if (src_cur.entry_type == LLB_WSTM_ENTRY_SYMLINK) {
    ssize_t ll = readlinkat(spfd, sleaf, link_buf, sizeof link_buf - 1u);
    if (ll < 0 || (size_t)ll >= sizeof link_buf) { close(spfd); close(bdfd); return -1; }
    link_buf[ll] = '\0';
  }
  if (llb_wstm_resolve_parent_at(bdfd, dst_rel, 1, &dpfd, dleaf) != 0) {
    close(spfd);
    close(bdfd);
    return -1;
  }
  int rrc = renameat(spfd, sleaf, dpfd, dleaf);
  close(dpfd);
  close(spfd);
  close(bdfd);
  if (rrc != 0) return -1;

  we_src->op = LLB_WSTM_OP_DELETE_FILE;
  memset(&we_src->new_id, 0, sizeof we_src->new_id);
  we_src->new_id.entry_type = LLB_WSTM_ENTRY_ABSENT;
  we_src->link_target[0]    = '\0';

  if (src_cur.entry_type == LLB_WSTM_ENTRY_SYMLINK) {
    we_dst->op     = LLB_WSTM_OP_SYMLINK;
    we_dst->new_id = src_cur;
    snprintf(we_dst->link_target, sizeof we_dst->link_target, "%s", link_buf);
  } else {
    we_dst->op            = LLB_WSTM_OP_WRITE_FILE;
    we_dst->new_id        = src_cur;
    we_dst->link_target[0] = '\0';
  }
  return 0;
}

static inline int llb_wstm_abort(LlbWorldTxn* txn) {
  if (!txn) return -1;
  int rc = 0;
  if (txn->branch_dir[0] != '\0') rc = llb_wstm_rm_rf(txn->branch_dir);
  txn->active = 0;
  txn->branch_dir[0] = '\0';
  return rc;
}

// Record missing ancestor directories of `rel_path` in `jnl->created_dirs` (shallow-to-deep, deduplicated)
static inline int llb_wstm_journal_plan_new_dirs(
    int base_dfd, const char* rel_path, LlbWstmJournalDisk* jnl) {
  const char* p = rel_path;
  for (;;) {
    const char* slash = strchr(p, '/');
    if (!slash) break;
    size_t plen = (size_t)(slash - rel_path);
    if (plen == 0u || plen >= LLB_WSTM_MAX_PATH) return -1;
    char prefix[LLB_WSTM_MAX_PATH];
    memcpy(prefix, rel_path, plen);
    prefix[plen] = '\0';

    LlbWstmEntryId pid;
    if (llb_wstm_inspect_entry_at(base_dfd, prefix, &pid) != 0) return -1;
    if (pid.entry_type == LLB_WSTM_ENTRY_ABSENT) {
      int dup_found = 0;
      for (uint32_t k = 0u; k < jnl->n_created_dirs; k++) {
        if (strcmp(jnl->created_dirs[k], prefix) == 0) { dup_found = 1; break; }
      }
      if (!dup_found) {
        if (jnl->n_created_dirs >= LLB_WSTM_MAX_NEWDIRS) return -1;
        memcpy(jnl->created_dirs[jnl->n_created_dirs], prefix, plen + 1u);
        jnl->n_created_dirs++;
      }
    } else if (pid.entry_type != LLB_WSTM_ENTRY_DIR) {
      // Cannot create directory through an existing regular file or symlink!
      errno = ENOTDIR;
      return -1;
    }
    p = slash + 1;
  }
  return 0;
}

// ============================================================================
// Two-Phase Locked WorldSTM Operations (Astra Ceiling 6.0 §§5.1-5.7)
//   Separates validation + durable undo-journal staging (`llb_wstm_prepare_locked`),
//   anchored filesystem application (`llb_wstm_apply_prepared_locked`),
//   state-install & durable journal retirement (`llb_wstm_commit_prepared_locked`),
//   and non-destructive undo rollback (`llb_wstm_rollback_prepared_locked`),
//   allowing `LlbOmegaTx` to place the single global commit decision record
//   between `apply` and `commit_prepared` while keeping standalone
//   `llb_wstm_validate_and_commit()` 100% compatible!
// ============================================================================

typedef struct {
  int                 base_dfd;
  int                 branch_dfd;
  int                 is_fast;
  int                 journal_activated;
  LlbWorldStateDisk   prev_state;
  uint8_t             applied_world_cid[32];
  LlbWstmJournalDisk* jnl;
} LlbWstmPrepared;

static inline void llb_wstm_prepared_init(LlbWstmPrepared* p) {
  if (!p) return;
  memset(p, 0, sizeof *p);
  p->base_dfd   = -1;
  p->branch_dfd = -1;
}

static inline void llb_wstm_prepared_release(LlbWstmPrepared* p) {
  if (!p) return;
  free(p->jnl);
  p->jnl = NULL;
  if (p->branch_dfd >= 0) { close(p->branch_dfd); p->branch_dfd = -1; }
  if (p->base_dfd >= 0)   { close(p->base_dfd);   p->base_dfd   = -1; }
}

// Phase 1 (caller holds `world.lock`): validate staging, R_set/W_set (with ABA-safe epoch+CID
// `is_fast`), stage durable non-destructive `undo_*` preimages + `fsync(journal_dir)`, and
// atomically activate `journal.bin` BEFORE any mutation of `base_dir`!
static inline int llb_wstm_prepare_locked(
    const LlbWorldStm* w, const LlbWorldTxn* txn, const LlbWorldStateDisk* st,
    LlbWstmPrepared* p, LlbWorldConflict* out_res) {
  if (!w || !txn || !txn->active || !st || !p) return LLB_WSTM_ABORT_IO_ERROR;
  llb_wstm_prepared_init(p);
  p->prev_state = *st;

  LlbWorldConflict res;
  memset(&res, 0, sizeof res);
  res.committed_epoch = st->world_epoch;
  memcpy(res.committed_world_cid, st->world_cid, 32u);
  res.nogood_premise_mask = txn->premise_mask;

  if (st->world_epoch == 0ULL || st->world_epoch == UINT64_MAX) {
    res.status = LLB_WSTM_ABORT_IO_ERROR;
    if (out_res) *out_res = res;
    return res.status;
  }

  p->branch_dfd = llb_wstm_open_root_dir(txn->branch_dir);
  p->base_dfd   = llb_wstm_open_root_dir(w->base_dir);
  if (p->branch_dfd < 0 || p->base_dfd < 0) {
    res.status = LLB_WSTM_ABORT_IO_ERROR;
    goto fail_prepare;
  }

  // 1. Comprehensively re-establish staging integrity (type, mode, size, digest, & expected absence!)
  for (int i = 0; i < txn->n_writes; i++) {
    const LlbWstmWriteEntry* we = &txn->writes[i];
    LlbWstmEntryId staged_actual;
    if (llb_wstm_inspect_entry_at(p->branch_dfd, we->rel_path, &staged_actual) != 0 ||
        !llb_wstm_entry_id_eq(&staged_actual, &we->new_id)) {
      res.status = LLB_WSTM_ABORT_CORRUPT_STAGING;
      snprintf(res.conflict_path, sizeof res.conflict_path, "%s", we->rel_path);
      goto fail_prepare;
    }
    if (we->op == LLB_WSTM_OP_SYMLINK) {
      int spfd = -1;
      char sleaf[LLB_WSTM_MAX_PATH], lbuf[LLB_WSTM_MAX_FULLPATH];
      if (llb_wstm_resolve_parent_at(p->branch_dfd, we->rel_path, 0, &spfd, sleaf) != 0) {
        res.status = LLB_WSTM_ABORT_CORRUPT_STAGING;
        snprintf(res.conflict_path, sizeof res.conflict_path, "%s", we->rel_path);
        goto fail_prepare;
      }
      ssize_t ll = readlinkat(spfd, sleaf, lbuf, sizeof lbuf - 1u);
      close(spfd);
      if (ll < 0 || (size_t)ll != strlen(we->link_target) ||
          memcmp(lbuf, we->link_target, (size_t)ll) != 0) {
        res.status = LLB_WSTM_ABORT_CORRUPT_STAGING;
        snprintf(res.conflict_path, sizeof res.conflict_path, "%s", we->rel_path);
        goto fail_prepare;
      }
    }
  }

  // 2. ABA-safe Fast Path check (requires BOTH `world_epoch` AND `world_cid` match!)
  p->is_fast = (st->world_epoch == txn->base_epoch &&
                memcmp(st->world_cid, txn->base_world_cid, 32u) == 0);
  if (!p->is_fast) {
    // 2a. Validate ALL R_set entries
    for (int i = 0; i < txn->n_reads; i++) {
      const LlbWstmReadEntry* re = &txn->reads[i];
      LlbWstmEntryId cur_id;
      int irc = llb_wstm_inspect_entry_at(p->base_dfd, re->rel_path, &cur_id);
      if (irc != 0) {
        if (errno == ELOOP || errno == ENOTDIR) {
          res.status = re->is_dir_listing ? LLB_WSTM_ABORT_PHANTOM_DIR : LLB_WSTM_ABORT_RW_CONFLICT;
          snprintf(res.conflict_path, sizeof res.conflict_path, "%s", re->rel_path);
          goto fail_prepare;
        }
        res.status = LLB_WSTM_ABORT_IO_ERROR;
        goto fail_prepare;
      }
      if (re->is_dir_listing) {
        int was_dir = (re->expected_id.entry_type == LLB_WSTM_ENTRY_DIR);
        int now_dir = (cur_id.entry_type == LLB_WSTM_ENTRY_DIR);
        if (was_dir != now_dir ||
            (now_dir && memcmp(cur_id.digest, re->expected_id.digest, 32u) != 0)) {
          res.status = LLB_WSTM_ABORT_PHANTOM_DIR;
          snprintf(res.conflict_path, sizeof res.conflict_path, "%s", re->rel_path);
          goto fail_prepare;
        }
      } else {
        if (!llb_wstm_entry_id_eq(&cur_id, &re->expected_id)) {
          res.status = LLB_WSTM_ABORT_RW_CONFLICT;
          snprintf(res.conflict_path, sizeof res.conflict_path, "%s", re->rel_path);
          goto fail_prepare;
        }
      }
    }

    // 2b. Validate ALL W_set entries against concurrent Write-Write races
    for (int i = 0; i < txn->n_writes; i++) {
      const LlbWstmWriteEntry* we = &txn->writes[i];
      LlbWstmEntryId cur_id;
      int irc = llb_wstm_inspect_entry_at(p->base_dfd, we->rel_path, &cur_id);
      if (irc != 0) {
        if (errno == ELOOP || errno == ENOTDIR) {
          res.status = LLB_WSTM_ABORT_WW_CONFLICT;
          snprintf(res.conflict_path, sizeof res.conflict_path, "%s", we->rel_path);
          goto fail_prepare;
        }
        res.status = LLB_WSTM_ABORT_IO_ERROR;
        goto fail_prepare;
      }
      if (!llb_wstm_entry_id_eq(&cur_id, &we->base_id)) {
        res.status = LLB_WSTM_ABORT_WW_CONFLICT;
        snprintf(res.conflict_path, sizeof res.conflict_path, "%s", we->rel_path);
        goto fail_prepare;
      }
    }
  }

  // 3. Stage Durable Pre-Image Undo Journal BEFORE touching a single entry in `base_dir`!
  p->jnl = (LlbWstmJournalDisk*)calloc(1u, sizeof(LlbWstmJournalDisk));
  if (!p->jnl) {
    res.status = LLB_WSTM_ABORT_IO_ERROR;
    goto fail_prepare;
  }
  p->jnl->magic      = LLB_WSTM_JOURNAL_MAGIC;
  p->jnl->prev_state = *st;
  p->jnl->n_entries  = (uint32_t)txn->n_writes;

  if (llb_wstm_retire_dir_durable(w->meta_dir, w->journal_dir) != 0 ||
      llb_wstm_mkdir_p(w->journal_dir) != 0) {
    res.status = LLB_WSTM_ABORT_IO_ERROR;
    goto fail_prepare;
  }

  for (int i = 0; i < txn->n_writes; i++) {
    const LlbWstmWriteEntry* we = &txn->writes[i];
    LlbWstmJournalEntry* je = &p->jnl->entries[i];
    snprintf(je->rel_path, sizeof je->rel_path, "%s", we->rel_path);

    if (we->op != LLB_WSTM_OP_DELETE_FILE) {
      if (llb_wstm_journal_plan_new_dirs(p->base_dfd, we->rel_path, p->jnl) != 0) {
        res.status = (errno == ENOTDIR || errno == ELOOP) ? LLB_WSTM_ABORT_WW_CONFLICT : LLB_WSTM_ABORT_IO_ERROR;
        if (res.status == LLB_WSTM_ABORT_WW_CONFLICT) {
          snprintf(res.conflict_path, sizeof res.conflict_path, "%s", we->rel_path);
        }
        goto fail_prepare;
      }
    }

    LlbWstmEntryId base_cur;
    if (llb_wstm_inspect_entry_at(p->base_dfd, we->rel_path, &base_cur) != 0 ||
        !llb_wstm_entry_id_eq(&base_cur, &we->base_id)) {
      res.status = LLB_WSTM_ABORT_WW_CONFLICT;
      snprintf(res.conflict_path, sizeof res.conflict_path, "%s", we->rel_path);
      goto fail_prepare;
    }

    if (base_cur.entry_type == LLB_WSTM_ENTRY_ABSENT) {
      je->had_preimage = 0;
    } else {
      je->had_preimage = 1;
      je->pre_type     = base_cur.entry_type;
      je->pre_mode     = base_cur.mode;

      char undo_path[LLB_WSTM_MAX_FULLPATH];
      int un = snprintf(undo_path, sizeof undo_path, "%s/undo_%d", w->journal_dir, i);
      if (un <= 0 || (size_t)un >= sizeof undo_path) {
        res.status = LLB_WSTM_ABORT_IO_ERROR;
        goto fail_prepare;
      }

      int bpfd = -1;
      char bleaf[LLB_WSTM_MAX_PATH];
      if (llb_wstm_resolve_parent_at(p->base_dfd, we->rel_path, 0, &bpfd, bleaf) != 0) {
        res.status = LLB_WSTM_ABORT_IO_ERROR;
        goto fail_prepare;
      }

      if (base_cur.entry_type == LLB_WSTM_ENTRY_REGULAR) {
        // Hardlink backup when on same filesystem; else copy + fsync fallback
        if (linkat(bpfd, bleaf, AT_FDCWD, undo_path, 0) != 0) {
          char bp_full[LLB_WSTM_MAX_FULLPATH];
          close(bpfd);
          bpfd = -1;
          if (llb_wstm_join_path(bp_full, sizeof bp_full, w->base_dir, we->rel_path) != 0 ||
              llb_wstm_copy_file_cow(bp_full, undo_path, base_cur.mode, LLB_WSTM_COW_AUTO, NULL) != 0) {
            res.status = LLB_WSTM_ABORT_IO_ERROR;
            goto fail_prepare;
          }
        }
      } else if (base_cur.entry_type == LLB_WSTM_ENTRY_SYMLINK) {
        char lbuf[LLB_WSTM_MAX_FULLPATH];
        ssize_t ll = readlinkat(bpfd, bleaf, lbuf, sizeof lbuf - 1u);
        close(bpfd);
        bpfd = -1;
        if (ll < 0) { res.status = LLB_WSTM_ABORT_IO_ERROR; goto fail_prepare; }
        lbuf[ll] = '\0';
        if (symlink(lbuf, undo_path) != 0) { res.status = LLB_WSTM_ABORT_IO_ERROR; goto fail_prepare; }
      } else {
        close(bpfd);
        res.status = LLB_WSTM_ABORT_IO_ERROR;
        goto fail_prepare;
      }
      if (bpfd >= 0) close(bpfd);
    }
  }

  // Astra Ceiling 6.0 §5.7: fsync `journal_dir` (all preimages durable) BEFORE activating `journal.bin`!
  if (llb_wstm_fsync_dir(w->journal_dir) != 0 ||
      llb_wstm_write_file_atomic(w->journal_path, p->jnl, sizeof(*p->jnl), 0600u) != 0) {
    res.status = LLB_WSTM_ABORT_IO_ERROR;
    goto fail_prepare;
  }
  p->journal_activated = 1;
  res.status = p->is_fast ? LLB_WSTM_COMMIT_FAST : LLB_WSTM_COMMIT_MERGED;
  if (out_res) *out_res = res;
  return 0;

fail_prepare:
  (void)llb_wstm_retire_dir_durable(w->meta_dir, w->journal_dir);
  llb_wstm_prepared_release(p);
  if (out_res) *out_res = res;
  return res.status;
}

// Phase 2a (caller holds `world.lock`): apply staged `W_set` into `base_dir` via anchored O_NOFOLLOW
// and recompute `p->applied_world_cid`. Does NOT bump `world_state.bin` or retire `journal_dir`!
static inline int llb_wstm_apply_prepared_locked(
    const LlbWorldStm* w, const LlbWorldTxn* txn, LlbWstmPrepared* p) {
  if (!w || !txn || !p || !p->journal_activated || p->base_dfd < 0 || p->branch_dfd < 0) {
    return LLB_WSTM_ABORT_IO_ERROR;
  }

  for (int i = 0; i < txn->n_writes; i++) {
    const LlbWstmWriteEntry* we = &txn->writes[i];
    if (we->op == LLB_WSTM_OP_WRITE_FILE) {
      int spfd = -1, bpfd = -1;
      char sleaf[LLB_WSTM_MAX_PATH], bleaf[LLB_WSTM_MAX_PATH];
      if (llb_wstm_resolve_parent_at(p->branch_dfd, we->rel_path, 0, &spfd, sleaf) != 0 ||
          llb_wstm_resolve_parent_at(p->base_dfd,   we->rel_path, 1, &bpfd, bleaf) != 0) {
        if (spfd >= 0) close(spfd);
        if (bpfd >= 0) close(bpfd);
        return LLB_WSTM_ABORT_IO_ERROR;
      }
      if (renameat(spfd, sleaf, bpfd, bleaf) != 0) {
        int sfd = openat(spfd, sleaf, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
        if (sfd < 0) {
          close(spfd); close(bpfd);
          return LLB_WSTM_ABORT_IO_ERROR;
        }
        size_t fsz = (size_t)we->new_id.size;
        uint8_t* fbuf = (uint8_t*)malloc(fsz > 0u ? fsz : 1u);
        if (!fbuf) {
          close(sfd); close(spfd); close(bpfd);
          return LLB_WSTM_ABORT_IO_ERROR;
        }
        size_t got = 0u;
        while (got < fsz) {
          ssize_t r = read(sfd, fbuf + got, fsz - got);
          if (r < 0) { if (errno == EINTR) continue; break; }
          if (r == 0) break;
          got += (size_t)r;
        }
        close(sfd);
        int wrc = (got == fsz)
                      ? llb_wstm_write_file_atomic_in_dfd(bpfd, bleaf, fbuf, fsz, we->new_id.mode)
                      : -1;
        free(fbuf);
        if (wrc != 0) {
          close(spfd); close(bpfd);
          return LLB_WSTM_ABORT_IO_ERROR;
        }
      } else if (fsync(bpfd) != 0) {
        close(spfd); close(bpfd);
        return LLB_WSTM_ABORT_IO_ERROR;
      }
      close(spfd);
      close(bpfd);
    } else if (we->op == LLB_WSTM_OP_SYMLINK) {
      if (llb_wstm_symlink_atomic_at(p->base_dfd, we->rel_path, we->link_target) != 0) {
        return LLB_WSTM_ABORT_IO_ERROR;
      }
    } else if (we->op == LLB_WSTM_OP_DELETE_FILE) {
      int bpfd = -1;
      char bleaf[LLB_WSTM_MAX_PATH];
      if (llb_wstm_resolve_parent_at(p->base_dfd, we->rel_path, 0, &bpfd, bleaf) == 0) {
        int urc = unlinkat(bpfd, bleaf, 0);
        int sv_err = errno;
        int sync_rc = (urc == 0) ? fsync(bpfd) : 0;
        close(bpfd);
        if ((urc != 0 && sv_err != ENOENT) || sync_rc != 0) {
          return LLB_WSTM_ABORT_IO_ERROR;
        }
      } else if (errno != ENOENT) {
        return LLB_WSTM_ABORT_IO_ERROR;
      }
    }

    // Deterministic mid-publication fault / SIGKILL injection hooks (after op `i + 1`!)
    if (w->sigkill_at_publish_step == i + 1) {
      raise(SIGKILL);
    }
    if (w->fail_at_publish_step == i + 1) {
      errno = EIO;
      return LLB_WSTM_ABORT_IO_ERROR;
    }
  }

  if (w->sigkill_at_publish_step == txn->n_writes + 1) {
    raise(SIGKILL);
  }
  if (w->fail_at_publish_step == txn->n_writes + 1 ||
      llb_wstm_merkle_dir_fd(p->base_dfd, p->applied_world_cid) != 0) {
    errno = EIO;
    return LLB_WSTM_ABORT_IO_ERROR;
  }
  return 0;
}

// Phase 2b (caller holds `world.lock`): persist `world_state.bin` and retire journal durably.
static inline int llb_wstm_commit_prepared_locked(
    const LlbWorldStm* w, LlbWstmPrepared* p, const LlbWorldStateDisk* new_st) {
  if (!w || !p || !new_st) return LLB_WSTM_ABORT_IO_ERROR;
  if (w->fail_at_publish_step == (p->jnl ? (int)p->jnl->n_entries + 2 : 2) ||
      llb_wstm_state_write(w, new_st) != 0) {
    return LLB_WSTM_ABORT_IO_ERROR;
  }
  if (llb_wstm_retire_dir_durable(w->meta_dir, w->journal_dir) != 0) {
    return LLB_WSTM_ABORT_IO_ERROR;
  }
  p->journal_activated = 0;
  llb_wstm_prepared_release(p);
  return 0;
}

// Rollback an activated prepared journal cleanly; retains `journal_dir` if verification fails!
// Returns 0 if rollback verified bit-exact against `prev_state.world_cid`, -1 otherwise.
static inline int llb_wstm_abort_prepared_locked(
    const LlbWorldStm* w, LlbWstmPrepared* p, int update_abort_state) {
  if (!w || !p) return -1;
  int rollback_ok = 1;
  if (p->journal_activated) {
    rollback_ok = 0;
    if (p->jnl && llb_wstm_journal_rollback_locked(w, p->jnl) == 0) {
      uint8_t verify_cid[32];
      if (p->base_dfd >= 0 && llb_wstm_merkle_dir_fd(p->base_dfd, verify_cid) == 0 &&
          memcmp(verify_cid, p->prev_state.world_cid, 32u) == 0) {
        rollback_ok = 1;
      }
    }
  }
  int retire_ok = 1;
  if (!p->journal_activated || rollback_ok) {
    if (llb_wstm_retire_dir_durable(w->meta_dir, w->journal_dir) != 0) {
      retire_ok = 0;
    } else {
      p->journal_activated = 0;
      if (update_abort_state) {
        LlbWorldStateDisk st_ab = p->prev_state;
        st_ab.abort_count++;
        if (llb_wstm_state_write(w, &st_ab) != 0) retire_ok = 0;
      }
    }
  }
  llb_wstm_prepared_release(p);
  return (rollback_ok && retire_ok) ? 0 : -1;
}

// Standalone single-resource wrapper: validates R_set + W_set, journals pre-images, & publishes!
static inline int llb_wstm_validate_and_commit(
    const LlbWorldStm* w, LlbWorldTxn* txn, LlbWorldConflict* out_res) {
  if (!w || !txn || !txn->active) return LLB_WSTM_ABORT_IO_ERROR;
  LlbWorldConflict res;
  memset(&res, 0, sizeof res);

  int lfd = llb_wstm_lock(w);
  if (lfd < 0) return LLB_WSTM_ABORT_IO_ERROR;

  LlbWorldStateDisk st;
  if (llb_wstm_state_read(w, &st) != 0) {
    llb_wstm_unlock(lfd);
    return LLB_WSTM_ABORT_IO_ERROR;
  }

  LlbWstmPrepared prep;
  llb_wstm_prepared_init(&prep);
  int prc = llb_wstm_prepare_locked(w, txn, &st, &prep, &res);
  if (prc != 0) {
    st.abort_count++;
    (void)llb_wstm_state_write(w, &st);
    llb_wstm_unlock(lfd);
    llb_wstm_abort(txn);
    if (out_res) *out_res = res;
    return res.status;
  }

  if (llb_wstm_apply_prepared_locked(w, txn, &prep) != 0) {
    res.status = LLB_WSTM_ABORT_IO_ERROR;
    (void)llb_wstm_abort_prepared_locked(w, &prep, 1);
    llb_wstm_unlock(lfd);
    llb_wstm_abort(txn);
    if (out_res) *out_res = res;
    return res.status;
  }

  LlbWorldStateDisk new_st = st;
  memcpy(new_st.world_cid, prep.applied_world_cid, 32u);
  new_st.world_epoch++;
  if (prep.is_fast) new_st.commit_fast_count++;
  else              new_st.commit_merged_count++;

  int is_fast = prep.is_fast;
  if (llb_wstm_commit_prepared_locked(w, &prep, &new_st) != 0) {
    res.status = LLB_WSTM_ABORT_IO_ERROR;
    (void)llb_wstm_abort_prepared_locked(w, &prep, 1);
    llb_wstm_unlock(lfd);
    llb_wstm_abort(txn);
    if (out_res) *out_res = res;
    return res.status;
  }

  llb_wstm_unlock(lfd);
  llb_wstm_abort(txn);

  res.status = is_fast ? LLB_WSTM_COMMIT_FAST : LLB_WSTM_COMMIT_MERGED;
  res.committed_epoch = new_st.world_epoch;
  memcpy(res.committed_world_cid, new_st.world_cid, 32u);
  if (out_res) *out_res = res;
  return res.status;
}

#ifdef __cplusplus
}
#endif

#endif // LLB_WORLD_STM_H
