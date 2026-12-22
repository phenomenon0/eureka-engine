// host/llb_cowrie.h — Native Cowrie v1.3.1 16 KB-aligned SHA-NI / ARMv8 SHA2 Merkle StatePage
// persistence & zero-copy mmap restore for Eureka Engine (hybrid GDN SSM + KV).
//
// v1.3.1 Upgrades over v1.2:
//   - Layered cleanly on shared host/eureka_cowrie.h (zero duplicate dlopen, $ORIGIN-first)
//   - Strict fail-closed C-ABI pins: cowrie_statepage_probe_header (O(1) Page 0 + 94B footer)
//     followed by cowrie_statepage_open_strict (model_sha + doc_cid + runtime_id + kv_quant + ssm_dtype)
//   - Async non-blocking writer thread calling cowrie_statepage_save_ext_opts(..., durable=0 default,
//     LLB_COWRIE_DURABLE=1 opt-in for Profile E fsync), bounded <=1 scratch buffer freed immediately
//     after write completion, and explicit cowrie_pfx_flush_async() before shutdown
//   - Explicit prefix_boundary_tokens / LLB_PREFIX_BOUNDARY support + O(1) directory-indexed lookup
#ifndef LLB_COWRIE_H
#define LLB_COWRIE_H
#define LLB_COWRIE_INCLUDED 1

#include "eureka_cowrie.h"
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <sys/stat.h>
#include <time.h>

static const char* LLB_COWRIE_RUNTIME_ID = "eureka-llm";
static const EurekaCowrieApi* cowrie_api;
static int cowrie_api_checked;
static const char* cowrie_dir_cached;
static int cowrie_dir_checked;
static char cowrie_model_sha[65];
static int cowrie_model_sha_ok;
static u32 cowrie_nl;

// Armed restore handle across layers 0..cowrie_nl-1 at pos == cowrie_arm_K
static CowrieStatePageHandle* cowrie_arm_h;
static u32 cowrie_arm_K;
static size_t cowrie_arm_layer_off;
static double cowrie_arm_t0;
static char cowrie_arm_path[1024];

// Active save accumulator across layers 0..cowrie_nl-1 at pos == cowrie_save_K
// Ownership transfers to async writer job once all layers are copied; never retained permanently.
static u32 cowrie_save_K;
static uint8_t* cowrie_save_buf;
static size_t cowrie_save_len;
static size_t cowrie_save_meta_off;
static u32 cowrie_save_layers_done;
static char cowrie_save_prefix_sha[65];
static double cowrie_save_t0;

// Bounded single-slot async writer state (at most 1 scratch buffer in flight -> bounded host RSS)
typedef struct {
  char     path[1024];
  char     model_sha[65];
  char     doc_cid[65];
  u32      K;
  uint8_t  kv_quant;
  uint8_t  durable;
  uint8_t* buf;
  size_t   len;
  double   t0_ms;
} CowrieSaveJob;

static pthread_mutex_t cowrie_wr_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_t cowrie_wr_tid;
static int cowrie_wr_active;
static int cowrie_wr_joinable;
static u32 cowrie_wr_K;
static char cowrie_wr_sha[65];
static int cowrie_atexit_armed;

// In-memory O(1) StatePage directory index (refreshed lazily when dir mtime changes)
#define COWRIE_IDX_MAX_FILES 512
#define COWRIE_IDX_MAX_KS    256
#define COWRIE_MAX_PROBES    16
typedef struct {
  u32  K;
  char pfx16[17];
} CowrieIdxEntry;

static pthread_mutex_t cowrie_idx_mu = PTHREAD_MUTEX_INITIALIZER;
static CowrieIdxEntry cowrie_idx_entries[COWRIE_IDX_MAX_FILES];
static u32 cowrie_idx_n;
static u32 cowrie_idx_ks[COWRIE_IDX_MAX_KS]; // sorted descending
static u32 cowrie_idx_nk;
static struct timespec cowrie_idx_mtim;
static int cowrie_idx_loaded;

static inline struct timespec cowrie_stat_mtim(const struct stat* st) {
#if defined(__APPLE__)
  return st->st_mtimespec;
#else
  return st->st_mtim;
#endif
}

static inline int cowrie_timespec_eq(struct timespec a, struct timespec b) {
  return a.tv_sec == b.tv_sec && a.tv_nsec == b.tv_nsec;
}

typedef struct {
  char magic[4];      // "EUSP"
  u32  version;       // 1
  u32  nl;
  u32  pos;
  u32  kv_type;       // Eureka llb_kv_type (0=f32, 1=f16, 2=q8)
  u32  d, nh, nkv, hd;
  u32  lkh, lvh, sd;
} EurekaStateHdr;

static double cowrie_now_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

void cowrie_pfx_flush_async(void);

static bool cowrie_init_api(void) {
  if (cowrie_api_checked) {
    return cowrie_api != NULL;
  }
  cowrie_api_checked = 1;
  const EurekaCowrieApi* a = eureka_cowrie_get();
  if (!a) {
    fprintf(stderr, "cowrie: libcowrie_core not found (set COWRIE_LIB or bundle beside engine); StatePages off\n");
    return false;
  }
  if (!a->sp_ready) {
    fprintf(stderr, "cowrie: %s lacks v1.3.1 strict StatePage ABI (open_strict/probe_header/save_ext_opts); StatePages off\n",
      a->loaded_path[0] ? a->loaded_path : "libcowrie_core");
    return false;
  }
  cowrie_api = a;
  if (!cowrie_atexit_armed) {
    cowrie_atexit_armed = 1;
    atexit(cowrie_pfx_flush_async);
  }
  const char* sd = getenv("LLB_COWRIE_STATE_DIR");
  fprintf(stderr, "cowrie: loaded v1.3.1 (%s, HW-SHA256=%u, state_dir=%s)\n",
    a->loaded_path[0] ? a->loaded_path : "libcowrie_core",
    a->has_shani ? (unsigned)a->has_shani() : 0u,
    (sd && sd[0]) ? sd : "");
  return true;
}

static const char* cowrie_state_dir(void) {
  if (!cowrie_dir_checked) {
    cowrie_dir_checked = 1;
    const char* d = getenv("LLB_COWRIE_STATE_DIR");
    if (d && d[0] != 0) {
      if (cowrie_init_api()) {
        mkdir(d, 0700);
#ifndef _WIN32
        chmod(d, 0700);
#endif
        cowrie_dir_cached = d;
      } else {
        const char* req = getenv("COWRIE_REQUIRE");
        if (req && strcmp(req, "1") == 0) {
          err_fail("cowrie: COWRIE_REQUIRE=1 but Cowrie v1.3.1 StatePage library could not be loaded");
        }
      }
    }
  }
  return cowrie_dir_cached;
}

static uint8_t cowrie_env_kv_quant(void) {
  const char* kve = getenv("LLB_KV_TYPE");
  if (!kve || !kve[0]) return llb_exact_mode() ? COWRIE_KV_F32 : COWRIE_KV_FP16;
  if (strcmp(kve, "f32") == 0) return COWRIE_KV_F32;
  if (strcmp(kve, "f16") == 0 || strcmp(kve, "auto") == 0) return COWRIE_KV_FP16;
  if (strcmp(kve, "q8") == 0 || strcmp(kve, "q8_0") == 0) return COWRIE_KV_Q8_0;
  return COWRIE_KV_F32;
}

static uint8_t cowrie_live_kv_quant(void) {
  return llb_kv_type == 1 ? COWRIE_KV_FP16 : llb_kv_type == 2 ? COWRIE_KV_Q8_0 : COWRIE_KV_F32;
}

static const char* cowrie_get_model_sha(void) {
  if (cowrie_model_sha_ok) return cowrie_model_sha;
  const char* gp = getenv("LLB_GGUF");
  if (!gp || !gp[0]) {
    memset(cowrie_model_sha, '0', 64);
    cowrie_model_sha[64] = 0;
    cowrie_model_sha_ok = 1;
    return cowrie_model_sha;
  }
  if (cowrie_api->model_fingerprint && cowrie_api->model_fingerprint(gp, cowrie_model_sha) == 0) {
    cowrie_model_sha_ok = 1;
    return cowrie_model_sha;
  }
  cowrie_api->sha256_hex((const uint8_t*)gp, strlen(gp), cowrie_model_sha);
  cowrie_model_sha_ok = 1;
  return cowrie_model_sha;
}

static u32 cowrie_effective_boundary(u32 n) {
  u32 b = pfx_boundary;
  if (b == 0) {
    const char* eb = getenv("LLB_PREFIX_BOUNDARY");
    if (eb && eb[0]) {
      long v = strtol(eb, NULL, 10);
      if (v > 0 && v < 1048576L) b = (u32)v;
    }
  }
  return (b >= 16 && b < n) ? b : 0;
}

// ---- O(1) StatePage Directory Index ----------------------------------------

static void cowrie_idx_insert_locked(u32 K, const char* pfx16) {
  if (K == 0 || !pfx16) return;
  for (u32 i = 0; i < cowrie_idx_n; i += 1) {
    if (cowrie_idx_entries[i].K == K && memcmp(cowrie_idx_entries[i].pfx16, pfx16, 16) == 0) {
      return;
    }
  }
  if (cowrie_idx_n < COWRIE_IDX_MAX_FILES) {
    cowrie_idx_entries[cowrie_idx_n].K = K;
    memcpy(cowrie_idx_entries[cowrie_idx_n].pfx16, pfx16, 16);
    cowrie_idx_entries[cowrie_idx_n].pfx16[16] = 0;
    cowrie_idx_n += 1;
  }
  // Keep distinct K values sorted descending
  for (u32 i = 0; i < cowrie_idx_nk; i += 1) {
    if (cowrie_idx_ks[i] == K) return;
  }
  if (cowrie_idx_nk < COWRIE_IDX_MAX_KS) {
    u32 pos = cowrie_idx_nk;
    while (pos > 0 && cowrie_idx_ks[pos - 1] < K) {
      cowrie_idx_ks[pos] = cowrie_idx_ks[pos - 1];
      pos -= 1;
    }
    cowrie_idx_ks[pos] = K;
    cowrie_idx_nk += 1;
  }
}

static bool cowrie_parse_sp_filename(const char* name, char out_pfx16[17], u32* out_K) {
  // Format: <16-lower-hex>_k<digits>.state.cowrie
  size_t len = strlen(name);
  static const char suf[] = ".state.cowrie";
  size_t suflen = sizeof(suf) - 1;
  if (len <= 18 + suflen) return false;
  if (memcmp(name + len - suflen, suf, suflen) != 0) return false;
  if (name[16] != '_' || name[17] != 'k') return false;
  for (int i = 0; i < 16; i += 1) {
    char c = name[i];
    bool hx = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
    if (!hx) return false;
  }
  char* end = NULL;
  unsigned long kv = strtoul(name + 18, &end, 10);
  if (end != name + len - suflen || kv == 0 || kv > 0x7fffffffUL) return false;
  memcpy(out_pfx16, name, 16);
  out_pfx16[16] = 0;
  *out_K = (u32)kv;
  return true;
}

static void cowrie_idx_refresh(const char* dir) {
  struct stat dst;
  if (stat(dir, &dst) != 0) return;
  struct timespec cur_mtim = cowrie_stat_mtim(&dst);
  pthread_mutex_lock(&cowrie_idx_mu);
  if (cowrie_idx_loaded && cowrie_timespec_eq(cur_mtim, cowrie_idx_mtim)) {
    pthread_mutex_unlock(&cowrie_idx_mu);
    return;
  }
  cowrie_idx_n = 0;
  cowrie_idx_nk = 0;
  DIR* dp = opendir(dir);
  if (dp) {
    struct dirent* de;
    while ((de = readdir(dp)) != NULL) {
      char p16[17];
      u32 K = 0;
      if (cowrie_parse_sp_filename(de->d_name, p16, &K)) {
        cowrie_idx_insert_locked(K, p16);
      }
    }
    closedir(dp);
  }
  cowrie_idx_mtim = cur_mtim;
  cowrie_idx_loaded = 1;
  pthread_mutex_unlock(&cowrie_idx_mu);
}

static void cowrie_idx_record(const char* dir, u32 K, const char* doc_cid) {
  struct stat dst;
  int have_st = (stat(dir, &dst) == 0);
  pthread_mutex_lock(&cowrie_idx_mu);
  cowrie_idx_insert_locked(K, doc_cid);
  if (have_st) cowrie_idx_mtim = cowrie_stat_mtim(&dst);
  cowrie_idx_loaded = 1;
  pthread_mutex_unlock(&cowrie_idx_mu);
}

static bool cowrie_idx_has_entry(u32 K, const char* doc_cid) {
  bool hit = false;
  pthread_mutex_lock(&cowrie_idx_mu);
  for (u32 i = 0; i < cowrie_idx_n; i += 1) {
    if (cowrie_idx_entries[i].K == K && memcmp(cowrie_idx_entries[i].pfx16, doc_cid, 16) == 0) {
      hit = true;
      break;
    }
  }
  pthread_mutex_unlock(&cowrie_idx_mu);
  return hit;
}

// ---- Strict v1.3.1 StatePage Probe + Open ----------------------------------

static bool cowrie_try_arm_candidate(
    const char* dir,
    const char* msha,
    int kvq,
    const u32* ids,
    u32 K,
    const char psha[65]) {
  char path[1024];
  snprintf(path, sizeof path, "%s/%.16s_k%u.state.cowrie", dir, psha, K);
  double t0 = cowrie_now_ms();

  // O(1) header + HMAC + strict pin probe BEFORE mmapping payload bytes
  uint32_t probe_ctx = 0;
  uint64_t probe_len = 0;
  int prc = cowrie_api->sp_probe_header(
      path, msha, psha, LLB_COWRIE_RUNTIME_ID, kvq, (int)COWRIE_SSM_FP32, &probe_ctx, &probe_len);
  if (prc != 0) {
    if (prc != EUREKA_COWRIE_ERR_IO) {
      fprintf(stderr, "cowrie: probe rejected %s: %s (rc=%d)\n", path, eureka_cowrie_err_str(cowrie_api, prc), prc);
    }
    return false;
  }
  if (probe_ctx != K || probe_len < sizeof(EurekaStateHdr) + (size_t)K * sizeof(u32)) {
    return false;
  }

  // Full strict open: verifies model_sha, doc_cid, runtime_id, kv_quant, ssm_dtype, ownership, HMAC & SHA-NI Merkle
  CowrieStatePageHandle* h = NULL;
  int rc = cowrie_api->sp_open_strict(
      path, msha, psha, LLB_COWRIE_RUNTIME_ID, kvq, (int)COWRIE_SSM_FP32, 1, &h);
  if (rc != 0 || !h) {
    fprintf(stderr, "cowrie: rejected %s: %s (rc=%d)\n", path, eureka_cowrie_err_str(cowrie_api, rc), rc);
    return false;
  }
  const uint8_t* data = cowrie_api->sp_data(h);
  size_t dlen = cowrie_api->sp_len(h);
  if (!data || dlen < sizeof(EurekaStateHdr) + (size_t)K * sizeof(u32)) {
    cowrie_api->sp_close(h);
    return false;
  }
  EurekaStateHdr hdr;
  memcpy(&hdr, data, sizeof hdr);
  if (memcmp(hdr.magic, "EUSP", 4) != 0 || hdr.version != 1 || hdr.pos != K
      || hdr.nl != cowrie_nl || hdr.kv_type != llb_kv_type) {
    cowrie_api->sp_close(h);
    return false;
  }
  size_t meta_min = sizeof(EurekaStateHdr) + (size_t)K * sizeof(u32)
      + (size_t)hdr.nl + (size_t)hdr.nl * sizeof(u32);
  if (dlen < meta_min) {
    cowrie_api->sp_close(h);
    return false;
  }
  const uint8_t* stored_ids = data + sizeof(EurekaStateHdr);
  if (memcmp(stored_ids, ids, (size_t)K * sizeof(u32)) != 0) {
    cowrie_api->sp_close(h);
    return false;
  }

  cowrie_arm_h = h;
  cowrie_arm_K = K;
  cowrie_arm_t0 = t0;
  cowrie_arm_layer_off = meta_min;
  snprintf(cowrie_arm_path, sizeof cowrie_arm_path, "%s", path);
  return true;
}

// Probe disk StatePages that strictly beat min_start (e.g. shallow RAM hit on shared system prompt).
static unsigned cowrie_pfx_try_load_longer(const u32* ids, u32 n, u32 min_start) {
  const char* dir = cowrie_state_dir();
  if (cowrie_arm_h != NULL) {
    cowrie_api->sp_close(cowrie_arm_h);
    cowrie_arm_h = NULL;
    cowrie_arm_K = 0;
  }
  if (!dir || n <= 16) return min_start;

  cowrie_idx_refresh(dir);

  // Snapshot distinct known K values > min_start and < n (already sorted descending)
  u32 cand_ks[COWRIE_IDX_MAX_KS];
  u32 n_cand = 0;
  pthread_mutex_lock(&cowrie_idx_mu);
  for (u32 i = 0; i < cowrie_idx_nk; i += 1) {
    u32 k = cowrie_idx_ks[i];
    if (k < n && k > min_start) {
      cand_ks[n_cand++] = k;
    }
  }
  pthread_mutex_unlock(&cowrie_idx_mu);

  if (n_cand == 0) {
    return min_start;
  }

  const char* msha = cowrie_get_model_sha();
  int kvq = (int)cowrie_env_kv_quant();
  u32 explicit_b = cowrie_effective_boundary(n);

  // Priority 1: Direct O(1) lookup at explicit A2-Split prefix boundary if present on disk
  if (explicit_b > min_start && explicit_b < n) {
    bool b_present = false;
    for (u32 i = 0; i < n_cand; i += 1) {
      if (cand_ks[i] == explicit_b) { b_present = true; break; }
    }
    if (b_present) {
      char psha[65];
      if (cowrie_api->sha256_hex((const uint8_t*)ids, (size_t)explicit_b * sizeof(u32), psha) == 0
          && cowrie_idx_has_entry(explicit_b, psha)
          && cowrie_try_arm_candidate(dir, msha, kvq, ids, explicit_b, psha)) {
        return explicit_b;
      }
    }
  }

  // Priority 2: Bounded descending scan over distinct K lengths actually present on disk
  u32 probes = 0;
  for (u32 i = 0; i < n_cand && probes < COWRIE_MAX_PROBES; i += 1) {
    u32 K = cand_ks[i];
    if (K == explicit_b) continue;
    probes += 1;
    char psha[65];
    if (cowrie_api->sha256_hex((const uint8_t*)ids, (size_t)K * sizeof(u32), psha) != 0) continue;
    if (!cowrie_idx_has_entry(K, psha)) continue;
    if (cowrie_try_arm_candidate(dir, msha, kvq, ids, K, psha)) {
      return K;
    }
  }
  return min_start;
}

static unsigned cowrie_pfx_try_load(const u32* ids, u32 n) {
  return cowrie_pfx_try_load_longer(ids, n, 0);
}

// ---- Async Non-Blocking Save Worker + Bounded Host Scratch RAM -------------

static void* cowrie_save_worker(void* arg) {
  CowrieSaveJob* job = (CowrieSaveJob*)arg;
  int rc = cowrie_api->sp_save_ext_opts(
      job->path, job->model_sha, job->doc_cid,
      LLB_COWRIE_RUNTIME_ID, 1,
      job->K, job->kv_quant, COWRIE_SSM_FP32,
      job->buf, job->len, job->durable);
  size_t saved_len = job->len;
  // Release host scratch buffer immediately once written (zero permanent RSS retention)
  free(job->buf);
  job->buf = NULL;
  double ms = cowrie_now_ms() - job->t0_ms;
  if (rc != 0) {
    fprintf(stderr, "cowrie: save failed for %s: %s (rc=%d)\n",
      job->path, eureka_cowrie_err_str(cowrie_api, rc), rc);
  } else {
    const char* dir = cowrie_dir_cached;
    if (dir) cowrie_idx_record(dir, job->K, job->doc_cid);
    fprintf(stderr, "cowrie: saved K=%u (%.2f MB, kv=%u, durable=%u, async) in %.2f ms -> %s (16KB SHA-NI + HMAC)\n",
      job->K, (double)saved_len / 1e6, (unsigned)job->kv_quant, (unsigned)job->durable, ms, job->path);
  }
  free(job);
  pthread_mutex_lock(&cowrie_wr_mu);
  cowrie_wr_active = 0;
  cowrie_wr_K = 0;
  cowrie_wr_sha[0] = 0;
  pthread_mutex_unlock(&cowrie_wr_mu);
  return NULL;
}

void cowrie_pfx_flush_async(void) {
  pthread_t tid;
  int need_join = 0;
  pthread_mutex_lock(&cowrie_wr_mu);
  if (cowrie_wr_joinable) {
    tid = cowrie_wr_tid;
    cowrie_wr_joinable = 0;
    need_join = 1;
  }
  pthread_mutex_unlock(&cowrie_wr_mu);
  if (need_join) {
    pthread_join(tid, NULL);
  }
  if (cowrie_save_buf) {
    free(cowrie_save_buf);
    cowrie_save_buf = NULL;
    cowrie_save_len = 0;
    cowrie_save_K = 0;
  }
  if (cowrie_arm_h && cowrie_api) {
    cowrie_api->sp_close(cowrie_arm_h);
    cowrie_arm_h = NULL;
    cowrie_arm_K = 0;
  }
}

static bool cowrie_wr_is_inflight(u32 K, const char psha[65]) {
  bool same = false;
  pthread_mutex_lock(&cowrie_wr_mu);
  if (cowrie_wr_active && cowrie_wr_K == K && memcmp(cowrie_wr_sha, psha, 64) == 0) {
    same = true;
  }
  pthread_mutex_unlock(&cowrie_wr_mu);
  return same;
}

static void cowrie_pfx_plan_save(const u32* ids, u32 n, u32 restored_start) {
  // Release any partial scratch buffer left over from an aborted earlier prefill
  if (cowrie_save_buf) {
    free(cowrie_save_buf);
    cowrie_save_buf = NULL;
    cowrie_save_len = 0;
  }
  cowrie_save_K = 0;
  cowrie_save_layers_done = 0;

  const char* dir = cowrie_state_dir();
  if (!dir || n <= 16) return;

  u32 K = 0;
  u32 explicit_b = cowrie_effective_boundary(n);
  if (explicit_b >= 16 && explicit_b < n && explicit_b > restored_start) {
    K = explicit_b;
  } else if (n > pfx_C) {
    u32 kc = ((n - 1) / pfx_C) * pfx_C;
    if (kc >= pfx_C && kc > restored_start) K = kc;
  }
  if (K == 0) return;

  if (cowrie_api->sha256_hex((const uint8_t*)ids, (size_t)K * sizeof(u32), cowrie_save_prefix_sha) != 0) {
    return;
  }
  if (cowrie_wr_is_inflight(K, cowrie_save_prefix_sha)) return;
  if (cowrie_idx_has_entry(K, cowrie_save_prefix_sha)) return;

  char path[1024];
  snprintf(path, sizeof path, "%s/%.16s_k%u.state.cowrie", dir, cowrie_save_prefix_sha, K);
  struct stat st;
  if (stat(path, &st) == 0) {
    cowrie_idx_record(dir, K, cowrie_save_prefix_sha);
    return;
  }
  cowrie_save_K = K;
}

static void cowrie_disarm_restore(const char* reason) {
  fprintf(stderr, "cowrie: %s — disarming StatePage restore and falling back cleanly\n",
          reason ? reason : "invalid StatePage");
  if (cowrie_arm_h) {
    if (cowrie_api && cowrie_api->sp_close) {
      cowrie_api->sp_close(cowrie_arm_h);
    }
    cowrie_arm_h = NULL;
  }
  cowrie_arm_K = 0;
  cowrie_arm_layer_off = 0;
}

// Disarm any armed restore handle and abort any partial multi-layer save accumulator
// when Minsky stack rewinding (POP / RESET) invalidates in-flight layer positions.
static inline void cowrie_on_minsky_rewind(void) {
  if (cowrie_arm_h) {
    if (cowrie_api && cowrie_api->sp_close) {
      cowrie_api->sp_close(cowrie_arm_h);
    }
    cowrie_arm_h = NULL;
  }
  cowrie_arm_K = 0;
  cowrie_arm_layer_off = 0;
  if (cowrie_save_buf) {
    free(cowrie_save_buf);
    cowrie_save_buf = NULL;
  }
  cowrie_save_len = 0;
  cowrie_save_K = 0;
  cowrie_save_layers_done = 0;
}

static void cowrie_restore_layer(u32 i, bool full, u32 pos, LlbShape sh) {
  if (!cowrie_arm_h || pos != cowrie_arm_K) return;
  const uint8_t* data = cowrie_api->sp_data(cowrie_arm_h);
  size_t dlen = cowrie_api->sp_len(cowrie_arm_h);
  if (!data || dlen < sizeof(EurekaStateHdr)) {
    cowrie_disarm_restore("StatePage truncated (header)");
    return;
  }
  EurekaStateHdr hdr;
  memcpy(&hdr, data, sizeof hdr);
  if (hdr.nl != cowrie_nl || i >= hdr.nl || hdr.kv_type != llb_kv_type
      || hdr.d != sh.d || hdr.nh != sh.nh || hdr.nkv != sh.nkv || hdr.hd != sh.hd
      || hdr.lkh != sh.lkh || hdr.lvh != sh.lvh || hdr.sd != sh.sd) {
    cowrie_disarm_restore("StatePage shape or kv_type mismatch");
    return;
  }
  size_t meta_min = sizeof(EurekaStateHdr) + (size_t)hdr.pos * sizeof(u32)
      + (size_t)hdr.nl + (size_t)hdr.nl * sizeof(u32);
  if (dlen < meta_min) {
    cowrie_disarm_restore("StatePage truncated (metadata)");
    return;
  }
  const uint8_t* is_full_arr = data + sizeof(EurekaStateHdr) + (size_t)hdr.pos * sizeof(u32);
  const uint8_t* r_arr_bytes = is_full_arr + hdr.nl;
  if ((is_full_arr[i] != 0) != full) {
    cowrie_disarm_restore("StatePage layer type mismatch");
    return;
  }

  if (full) {
    pass_kv(i, pos, sh);
    size_t rbytes = llb_kv_row_bytes((size_t)sh.nkv * sh.hd);
    size_t kv_bytes = (size_t)hdr.pos * rbytes;
    if (kv_bytes > dlen / 2u || cowrie_arm_layer_off > dlen - 2u * kv_bytes) {
      cowrie_disarm_restore("StatePage truncated (KV)");
      return;
    }
    if (!llb_write(pass_kc[i], data + cowrie_arm_layer_off, kv_bytes)
        || !llb_write(pass_vc[i], data + cowrie_arm_layer_off + kv_bytes, kv_bytes)) {
      cowrie_disarm_restore("StatePage DMA restore failed (KV)");
      return;
    }
    cowrie_arm_layer_off += 2u * kv_bytes;
  } else {
    u32 cv = 2 * sh.lkh * sh.sd + sh.lvh * sh.sd;
    size_t nb = 4 * (size_t)cv * 4;
    size_t ns = (size_t)sh.lvh * sh.sd * sh.sd * 4;
    if (!pass_on[i]) {
      pass_b[i] = pass_zero(4 * (size_t)cv);
      pass_S[i] = pass_zero((size_t)sh.lvh * sh.sd * sh.sd);
    }
    if (nb > dlen || ns > dlen - nb || cowrie_arm_layer_off > dlen - (nb + ns)) {
      cowrie_disarm_restore("StatePage truncated (GDN)");
      return;
    }
    if (!llb_write(pass_b[i], data + cowrie_arm_layer_off, nb)
        || !llb_write(pass_S[i], data + cowrie_arm_layer_off + nb, ns)) {
      cowrie_disarm_restore("StatePage DMA restore failed (GDN)");
      return;
    }
    u32 r_val = 0;
    memcpy(&r_val, r_arr_bytes + (size_t)i * sizeof(u32), sizeof(u32));
    pass_r[i] = r_val;
    cowrie_arm_layer_off += nb + ns;
  }
  pass_on[i] = true;
  pass_pos[i] = pos - 1;

  if (i + 1 == cowrie_nl) {
    llb_sync();
    double ms = cowrie_now_ms() - cowrie_arm_t0;
    fprintf(stderr, "cowrie: restored K=%u (%.2f MB, kv=%u) in %.2f ms from %s (SHA-NI + HMAC verified)\n",
      cowrie_arm_K, (double)dlen / 1e6, (unsigned)cowrie_live_kv_quant(), ms, cowrie_arm_path);
    cowrie_api->sp_close(cowrie_arm_h);
    cowrie_arm_h = NULL;
    cowrie_arm_K = 0;
    cowrie_arm_layer_off = 0;
  }
}

static void cowrie_save_layer(u32 i, bool full, u32 pos, LlbShape sh) {
  if (cowrie_save_K == 0 || pos != cowrie_save_K || !pass_on[i]) return;
  if (i == 0) {
    // Non-blocking bounded-RAM check: if a prior async write is still in flight, skip this save
    // so host scratch memory stays strictly <= 1 buffer and prefill/decode never blocks on NVMe.
    pthread_t reap_tid;
    int need_reap = 0;
    pthread_mutex_lock(&cowrie_wr_mu);
    if (cowrie_wr_active) {
      pthread_mutex_unlock(&cowrie_wr_mu);
      cowrie_save_K = 0;
      return;
    }
    if (cowrie_wr_joinable) {
      reap_tid = cowrie_wr_tid;
      cowrie_wr_joinable = 0;
      need_reap = 1;
    }
    pthread_mutex_unlock(&cowrie_wr_mu);
    if (need_reap) {
      pthread_join(reap_tid, NULL);
    }

    cowrie_save_t0 = cowrie_now_ms();
    u32 cv = 2 * sh.lkh * sh.sd + sh.lvh * sh.sd;
    size_t nb = 4 * (size_t)cv * 4;
    size_t ns = (size_t)sh.lvh * sh.sd * sh.sd * 4;
    size_t kv_bytes = (size_t)pos * llb_kv_row_bytes((size_t)sh.nkv * sh.hd);
    size_t hdr_and_meta = sizeof(EurekaStateHdr) + (size_t)pos * sizeof(u32) + cowrie_nl + (size_t)cowrie_nl * sizeof(u32);
    size_t total = hdr_and_meta;
    for (u32 l = 0; l < cowrie_nl; l += 1) {
      total += llb_full(l) ? (2 * kv_bytes) : (nb + ns);
    }

    size_t max_save_mb = 2048;
    const char* max_env = getenv("LLB_COWRIE_MAX_SAVE_MB");
    if (max_env && max_env[0]) {
      long mv = strtol(max_env, NULL, 10);
      if (mv >= 32 && mv <= 32768) max_save_mb = (size_t)mv;
    }
    if (total > max_save_mb * 1024ull * 1024ull) {
      fprintf(stderr, "cowrie: skipping save K=%u (%.1f MiB > cap %zu MiB)\n",
        pos, (double)total / 1048576.0, max_save_mb);
      cowrie_save_K = 0;
      return;
    }

    if (cowrie_save_buf) {
      free(cowrie_save_buf);
      cowrie_save_buf = NULL;
    }
    cowrie_save_buf = (uint8_t*)malloc(total);
    if (!cowrie_save_buf) {
      fprintf(stderr, "cowrie: OOM allocating %.1f MiB StatePage save buffer; skipping save\n", (double)total / 1048576.0);
      cowrie_save_K = 0;
      return;
    }

    EurekaStateHdr hdr;
    memcpy(hdr.magic, "EUSP", 4);
    hdr.version = 1;
    hdr.nl = cowrie_nl;
    hdr.pos = pos;
    hdr.kv_type = llb_kv_type;
    hdr.d = sh.d; hdr.nh = sh.nh; hdr.nkv = sh.nkv; hdr.hd = sh.hd;
    hdr.lkh = sh.lkh; hdr.lvh = sh.lvh; hdr.sd = sh.sd;
    memcpy(cowrie_save_buf, &hdr, sizeof hdr);
    memcpy(cowrie_save_buf + sizeof hdr, pfx_ids, (size_t)pos * sizeof(u32));
    cowrie_save_meta_off = sizeof hdr + (size_t)pos * sizeof(u32);
    memset(cowrie_save_buf + cowrie_save_meta_off, 0, cowrie_nl + (size_t)cowrie_nl * sizeof(u32));
    cowrie_save_len = hdr_and_meta;
    cowrie_save_layers_done = 0;
  }

  if (!cowrie_save_buf) return;

  uint8_t* is_full_arr = cowrie_save_buf + cowrie_save_meta_off;
  uint8_t* r_arr_bytes = is_full_arr + cowrie_nl;
  is_full_arr[i] = full ? 1 : 0;
  u32 r_val = full ? 0u : pass_r[i];
  memcpy(r_arr_bytes + (size_t)i * sizeof(u32), &r_val, sizeof(u32));

  if (full) {
    size_t kv_bytes = (size_t)pos * llb_kv_row_bytes((size_t)sh.nkv * sh.hd);
    if (!llb_read(cowrie_save_buf + cowrie_save_len, pass_kc[i], kv_bytes)
        || !llb_read(cowrie_save_buf + cowrie_save_len + kv_bytes, pass_vc[i], kv_bytes)) {
      free(cowrie_save_buf);
      cowrie_save_buf = NULL;
      cowrie_save_K = 0;
      err_fail("cowrie: StatePage VRAM read failed (KV)");
    }
    cowrie_save_len += 2 * kv_bytes;
  } else {
    u32 cv = 2 * sh.lkh * sh.sd + sh.lvh * sh.sd;
    size_t nb = 4 * (size_t)cv * 4;
    size_t ns = (size_t)sh.lvh * sh.sd * sh.sd * 4;
    if (!llb_read(cowrie_save_buf + cowrie_save_len, pass_b[i], nb)
        || !llb_read(cowrie_save_buf + cowrie_save_len + nb, pass_S[i], ns)) {
      free(cowrie_save_buf);
      cowrie_save_buf = NULL;
      cowrie_save_K = 0;
      err_fail("cowrie: StatePage VRAM read failed (GDN)");
    }
    cowrie_save_len += nb + ns;
  }
  cowrie_save_layers_done += 1;

  if (i + 1 == cowrie_nl && cowrie_save_layers_done == cowrie_nl) {
    const char* dir = cowrie_state_dir();
    CowrieSaveJob* job = dir ? (CowrieSaveJob*)calloc(1, sizeof *job) : NULL;
    if (!job) {
      free(cowrie_save_buf);
      cowrie_save_buf = NULL;
      cowrie_save_len = 0;
      cowrie_save_K = 0;
      return;
    }
    snprintf(job->path, sizeof job->path, "%s/%.16s_k%u.state.cowrie", dir, cowrie_save_prefix_sha, cowrie_save_K);
    memcpy(job->model_sha, cowrie_get_model_sha(), 65);
    memcpy(job->doc_cid, cowrie_save_prefix_sha, 65);
    job->K = cowrie_save_K;
    job->kv_quant = cowrie_live_kv_quant();
    const char* dur_env = getenv("LLB_COWRIE_DURABLE");
    job->durable = (dur_env && strcmp(dur_env, "1") == 0) ? 1 : 0;
    // Exclusive ownership handoff to async writer thread (zero aliasing / zero UAF)
    job->buf = cowrie_save_buf;
    job->len = cowrie_save_len;
    job->t0_ms = cowrie_save_t0;
    cowrie_save_buf = NULL;
    cowrie_save_len = 0;
    cowrie_save_K = 0;

    pthread_mutex_lock(&cowrie_wr_mu);
    cowrie_wr_active = 1;
    cowrie_wr_K = job->K;
    memcpy(cowrie_wr_sha, job->doc_cid, 65);
    if (pthread_create(&cowrie_wr_tid, NULL, cowrie_save_worker, job) == 0) {
      cowrie_wr_joinable = 1;
      pthread_mutex_unlock(&cowrie_wr_mu);
    } else {
      cowrie_wr_active = 0;
      cowrie_wr_K = 0;
      cowrie_wr_sha[0] = 0;
      pthread_mutex_unlock(&cowrie_wr_mu);
      fprintf(stderr, "cowrie: failed to spawn async save thread; dropping save K=%u\n", job->K);
      free(job->buf);
      free(job);
    }
  }
}

#endif // LLB_COWRIE_H
