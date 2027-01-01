// serve.c: Unified cross-platform OpenAI-compatible HTTP/SSE front for Eureka (CUDA / Metal / Vulkan / CPU).
// Owns engine slot worker(s) (`LLB_SYS1=1`), resident `cudavis-cli --daemon` CUDA vision worker, optional TTS/ear/glue/senses
// sidecars, <20 ms eventfd+SIGUSR1 cancellation, streaming stop-strings, grammar-masked tool calling, per-request
// fast/exact mode routing, and live `/v1/telemetry` + `/health` HUD metrics.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#ifdef __APPLE__
#ifndef _DARWIN_C_SOURCE
#define _DARWIN_C_SOURCE
#endif
#endif

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../clef3/json.h"
#ifdef LLB_HAS_SPEAK_ROUTE
#include "../../backends/metal/server/src/speak_route.h"
#endif

#ifndef LLB_SERVE_METAL_STANDALONE
#include "../../host/llb_toolcall.h"
#include "serve_structured.h"
#include "mm.h"
#else
#define ST_EOG_A 248044
#define ST_EOG_B 248046
typedef struct { int on, reasoning, tools, forced; char *gbnf, *tools_json, *prompt; } StReq;
typedef void LlbTcParser;
typedef struct { int type, index, len; const char *text, *name, *args; } LlbTcEvent;
enum { LLB_TCE_CONTENT = 1, LLB_TCE_REASONING = 2, LLB_TCE_TOOL_CALL = 3, LLB_TCE_ERROR = 4 };
static inline LlbTcParser *llb_tcp_new(const char *tj) { (void)tj; return NULL; }
static inline void llb_tcp_set_reasoning(LlbTcParser *p, int r) { (void)p; (void)r; }
static inline void llb_tcp_feed(LlbTcParser *p, const char *s, int n) { (void)p; (void)s; (void)n; }
static inline void llb_tcp_finish(LlbTcParser *p) { (void)p; }
static inline int llb_tcp_next(LlbTcParser *p, LlbTcEvent *e) { (void)p; (void)e; return 0; }
static inline void llb_tcp_free(LlbTcParser *p) { (void)p; }
static inline void st_free(StReq *s) { free(s->gbnf), free(s->tools_json), free(s->prompt); *s = (StReq){0}; }
static inline const char *st_request(const jv *body, int chat, int thinking, int agp, int flag_on, StReq *s) {
    (void)chat; (void)thinking; (void)agp; (void)flag_on;
    *s = (StReq){0};
    if (json_get(body, "tools") || json_get(body, "functions")) return "tools/function calling is not supported yet";
    if (json_get(body, "response_format") || json_get(body, "json_schema") || json_get(body, "grammar"))
        return "structured output requires --structured or --engine-grammar";
    return NULL;
}
typedef enum { MM_IMAGE = 1, MM_AUDIO = 2 } mm_kind;
typedef struct { mm_kind kind; char mime[24], detail[8], sha256[65], *url; unsigned char *bytes; size_t n; unsigned w, h; } mm_item;
typedef struct { size_t image_bytes, total_bytes; int max_images, allow_remote, allow_private, images, audio; } mm_caps;
typedef struct { mm_item *v; size_t n; int images, audio; } mm_list;
typedef struct { int status; char param[48], msg[256]; } mm_err;
static inline void mm_caps_default(mm_caps *c) { *c = (mm_caps){.image_bytes = 20u << 20, .max_images = 8}; }
static inline void mm_list_free(mm_list *L) { free(L->v); *L = (mm_list){0}; }
static inline int mm_check_engine(const mm_list *L, const mm_caps *c, mm_err *e) { (void)L; (void)c; (void)e; return 0; }
static inline int mm_fetch_all(mm_list *L, const mm_caps *c, mm_err *e) { (void)L; (void)c; (void)e; return 0; }
static inline int mm_audio_item(const jv *ia, const char *p, const mm_caps *c, mm_list *L, mm_err *e) {
    (void)ia; (void)p; (void)c; (void)L; e->status = 400; snprintf(e->msg, sizeof e->msg, "audio not enabled"); return -1;
}
static inline int mm_replace_audio(const char *s, const char *const *tx, size_t na, sb *o, mm_err *e) {
    (void)s; (void)tx; (void)na; (void)o; (void)e; return 0;
}
static inline int mm_render_content(const jv *c, int msg, int is_sys, const mm_caps *mc, mm_list *L, sb *out, mm_err *e) {
    (void)msg; (void)is_sys; (void)mc; (void)L;
    if (!c || c->type == J_NULL) return 0;
    if (c->type == J_STR) { sb_add(out, c->str); return 0; }
    if (c->type != J_ARR) { e->status = 400; snprintf(e->msg, sizeof e->msg, "Unexpected content type."); return -1; }
    for (size_t i = 0; i < c->n; i++) {
        const jv *t = json_get(c->items[i], "text"), *ty = json_get(c->items[i], "type");
        if (!t || t->type != J_STR || (ty && (ty->type != J_STR || strcmp(ty->str, "text")))) {
            e->status = 400;
            snprintf(e->msg, sizeof e->msg, "only text content parts are supported on this server");
            return -1;
        }
        sb_add(out, t->str);
    }
    return 0;
}
#endif

#include <arpa/inet.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#if defined(__linux__)
#include <dlfcn.h>
#include <sys/eventfd.h>
#endif
#include "eureka_cowrie.h"

#ifndef MSG_NOSIGNAL
#define MSG_NOSIGNAL 0
#endif
#define MAX_HEAD (64 * 1024)
#define IO_TIMEOUT_MS 30000
#ifndef LLB_SERVE_VERSION
#define LLB_SERVE_VERSION "2.0.0"
#endif
#ifndef LLB_GIT
#define LLB_GIT "unknown"
#endif

static size_t MAX_BODY = 8 * 1024 * 1024;
static int max_conns = 256, send_timeout_s = 30, engine_timeout_s = 180;
static const char *host = "127.0.0.1", *alias, *api_key, *cors = NULL;
static int port = 8080, chat_default_n = 256, drain_s = 120, keepalive_s = 30, keepalive_max = 1000;
static int structured_on, engine_grammar_req, think_default = 1, metrics_base, parent_fd = -1;
static int qwen4_mode; // auto-detected from GGUF general.architecture == "qwen4exp" or --qwen4
static int inkling_mode; // auto-detected from .strata magic/extension, GGUF inkling arch, --inkling, or --template inkling
static int gemma4_mode; // auto-detected from GGUF general.architecture == "gemma4" or --gemma4 / --template gemma4
static const char *backend_kind = "cpu"; // detected from --engine path: cuda | vulkan | metal | cpu
static int dspark_mode = -1; // -1=auto (ON in fast, OFF in exact), 0=--no-dspark, 1=--dspark (Block-8), 2=--dspark-tree (Tree-16)

static const char *arch_name(void) {
    if (inkling_mode) return "inkling";
    if (qwen4_mode) return "qwen4";
    if (gemma4_mode) return "gemma4";
    return "qwen35";
}
static int decide_path = -1, prefill_fast, prefix_cache, exact_forced; // decide_path -1 = auto-fast when GGUF supports it
static int n_slots = 1, n_banks = 1, native_batch, native_cont;
static long affinity_min = 256;

#ifdef LLB_HAS_SPEAK_ROUTE
static const char *speak_cmd = SPEAK_P3_CMD_DEFAULT;
static int speak_cpu = 1, speak_timeout_ms = 180000;
#endif

typedef struct Bank { long n_req; double t_last; char *last; } Bank;
typedef struct {
    int idx, busy;
    pid_t pid;
    FILE *in, *out;
    atomic_int ready, dead, has_sigusr1;
    long n_req;
    int status;
    pthread_t err_thread;
    double t_last;
    char *last;
    Bank *bk;
} Slot;

static Slot *slots;
static pthread_mutex_t q_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t q_cond = PTHREAD_COND_INITIALIZER;
static unsigned long q_tail;
static atomic_int ready, engine_dead, inflight, queued, stopping, closing;
static atomic_long req_seq, mm_seq, vis_seq;
static time_t t_start;
static int wake[2];
static char **engine_argv;
static mm_caps mmc;

// Optional sidecars: TTS (--tts), Ear (--ear), Glue (--glue-pack), Resident CUDA Vision (--mmproj / --vis-tower)
static const char *tts_dir, *ear_dir, *glue_pack, *glue_rows, *glue_py = "python3", *glue_cache;
static pid_t tts_pid, ear_pid, glue_pid;
static FILE *tts_in, *tts_out, *ear_in, *ear_out, *glue_in, *glue_out;
static atomic_int tts_ready, tts_dead, ear_ready, ear_dead, glue_ready, glue_dead;
static int ear_llm_cpu;
static pthread_mutex_t tts_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t ear_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t glue_lock = PTHREAD_MUTEX_INITIALIZER;

static const char *vis_tower, *vis_mmproj;
static char vis_mmsha[65];
static int vis_idle_s = 90, vis_max_tokens = 0, vis_preload = 0;
static pid_t vis_pid = -1;
static FILE *vis_in, *vis_out;
static pthread_mutex_t vis_lock = PTHREAD_MUTEX_INITIALIZER;

// Live Telemetry State (guarded by tel_lock)
static pthread_mutex_t tel_lock = PTHREAD_MUTEX_INITIALIZER;
static struct {
    double tok_per_sec, ttft_ms, prompt_tok_per_sec, spec_accept_rate, vision_last_ms, vis_last_t;
    int kv_used, kv_cap, vis_resident, last_exact, decide_ok, nohead_seen;
    int dspark_enabled, dspark_tree, mtp_enabled, mtp_k;
    double dspark_alpha;
    long dspark_drafted, dspark_accepted;
    char kv_dtype[24];
    long pfx_hits, pfx_misses;
    double vram_mb, vram_t;
    int cowrie_enabled, cowrie_shani;
    long cowrie_sp_hits, cowrie_sp_saves;
    char cowrie_state_dir[512];
} tel = {.kv_cap = 4096, .kv_dtype = "f16"};

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static int pipe_cloexec(int fd[2]) {
    if (pipe(fd)) return -1;
    fcntl(fd[0], F_SETFD, FD_CLOEXEC);
    fcntl(fd[1], F_SETFD, FD_CLOEXEC);
    return 0;
}

static void close_extra_fds(void) {
    long m = sysconf(_SC_OPEN_MAX);
    if (m < 0 || m > 65536) m = 65536;
    for (int fd = 3; fd < (int)m; fd++) close(fd);
}

static void logf_(const char *fmt, ...) {
    char ts[32];
    struct timespec t;
    clock_gettime(CLOCK_REALTIME, &t);
    struct tm tm;
    localtime_r(&t.tv_sec, &tm);
    strftime(ts, sizeof ts, "%Y-%m-%dT%H:%M:%S", &tm);
    va_list a;
    va_start(a, fmt);
    flockfile(stderr);
    fprintf(stderr, "%s.%03ld serve: ", ts, t.tv_nsec / 1000000);
    vfprintf(stderr, fmt, a);
    fputc('\n', stderr);
    funlockfile(stderr);
    va_end(a);
}

// ---- In-process streaming SHA-256 (for --mmproj / --vis-mmproj, zero fork) ---
static int sha256_file_c(const char *path, char hex[65]) {
    static const unsigned K[64] = {
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,
        0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,
        0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,
        0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
    FILE *f = path ? fopen(path, "rb") : NULL;
    if (!f) return -1;
    unsigned char *buf = malloc(1 << 20), blk[64];
    if (!buf) return fclose(f), -1;
    unsigned h[8] = {0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    size_t bl = 0, got;
    unsigned long long tot = 0;
#define S256_BLK(p) do { \
    unsigned w[64], a[8]; \
    for (int i = 0; i < 16; i++) w[i] = (unsigned)(p)[4*i]<<24 | (unsigned)(p)[4*i+1]<<16 | (unsigned)(p)[4*i+2]<<8 | (p)[4*i+3]; \
    for (int i = 16; i < 64; i++) { \
        unsigned s0 = ((w[i-15]>>7)|(w[i-15]<<25)) ^ ((w[i-15]>>18)|(w[i-15]<<14)) ^ (w[i-15]>>3); \
        unsigned s1 = ((w[i-2]>>17)|(w[i-2]<<15)) ^ ((w[i-2]>>19)|(w[i-2]<<13)) ^ (w[i-2]>>10); \
        w[i] = w[i-16] + s0 + w[i-7] + s1; \
    } \
    memcpy(a, h, sizeof a); \
    for (int i = 0; i < 64; i++) { \
        unsigned S1 = ((a[4]>>6)|(a[4]<<26)) ^ ((a[4]>>11)|(a[4]<<21)) ^ ((a[4]>>25)|(a[4]<<7)); \
        unsigned ch = (a[4]&a[5]) ^ (~a[4]&a[6]), t1 = a[7] + S1 + ch + K[i] + w[i]; \
        unsigned S0 = ((a[0]>>2)|(a[0]<<30)) ^ ((a[0]>>13)|(a[0]<<19)) ^ ((a[0]>>22)|(a[0]<<10)); \
        unsigned mj = (a[0]&a[1]) ^ (a[0]&a[2]) ^ (a[1]&a[2]); \
        a[7]=a[6], a[6]=a[5], a[5]=a[4], a[4]=a[3]+t1, a[3]=a[2], a[2]=a[1], a[1]=a[0], a[0]=t1+S0+mj; \
    } \
    for (int i = 0; i < 8; i++) h[i] += a[i]; \
} while (0)
    while ((got = fread(buf, 1, 1 << 20, f)) > 0) {
        const unsigned char *p = buf;
        tot += got;
        if (bl) {
            size_t t = 64 - bl < got ? 64 - bl : got;
            memcpy(blk + bl, p, t), bl += t, p += t, got -= t;
            if (bl == 64) { S256_BLK(blk); bl = 0; }
        }
        while (got >= 64) { S256_BLK(p); p += 64, got -= 64; }
        if (got) memcpy(blk, p, got), bl = got;
    }
    int ferr = ferror(f);
    fclose(f), free(buf);
    if (ferr) return -1;
    unsigned long long bits = tot * 8ULL;
    blk[bl++] = 0x80;
    if (bl > 56) { memset(blk + bl, 0, 64 - bl); S256_BLK(blk); bl = 0; }
    memset(blk + bl, 0, 56 - bl);
    for (int i = 0; i < 8; i++) blk[56 + i] = (unsigned char)(bits >> (8 * (7 - i)));
    S256_BLK(blk);
#undef S256_BLK
    for (int i = 0; i < 8; i++) snprintf(hex + 8 * i, 9, "%08x", h[i]);
    return 0;
}

// ---- Zero-VRAM NVML GPU memory probe (cached 500 ms, 0 MiB CUDA context) ----
static double query_vram_used_mb(void) {
#if defined(__linux__)
    static int nvml_state = 0; // 0=uninit, 1=ok, -1=unavailable
    typedef int (*fn_init)(void);
    typedef int (*fn_get)(unsigned int, void **);
    typedef struct { unsigned long long total, free, used; } nvml_mem_t;
    typedef int (*fn_mem)(void *, nvml_mem_t *);
    static void *nvml_dev = NULL;
    static fn_mem p_mem = NULL;

    double t = now();
    if (t - tel.vram_t < 0.5 && tel.vram_t > 0) return tel.vram_mb;
    if (nvml_state == 0) {
        void *lib = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
        fn_init p_init = lib ? (fn_init)dlsym(lib, "nvmlInit_v2") : NULL;
        fn_get p_get = lib ? (fn_get)dlsym(lib, "nvmlDeviceGetHandleByIndex_v2") : NULL;
        p_mem = lib ? (fn_mem)dlsym(lib, "nvmlDeviceGetMemoryInfo") : NULL;
        const char *cvd = getenv("CUDA_VISIBLE_DEVICES");
        unsigned int idx = (cvd && *cvd >= '0' && *cvd <= '9') ? (unsigned int)atoi(cvd) : 0;
        if (p_init && p_get && p_mem && p_init() == 0 && p_get(idx, &nvml_dev) == 0) nvml_state = 1;
        else nvml_state = -1;
    }
    if (nvml_state == 1) {
        nvml_mem_t m = {0};
        if (p_mem(nvml_dev, &m) == 0) tel.vram_mb = (double)m.used / 1048576.0;
    }
    tel.vram_t = t;
    return tel.vram_mb;
#else
    return 0.0;
#endif
}

// ---- Engine child & stderr telemetry parser ---------------------------------
typedef struct { Slot *s; FILE *f; } ErrArg;

static void ready_check(void) {
    int all = 1;
    for (int i = 0; i < n_slots; i++) all &= slots[i].ready || slots[i].dead;
    if (all) ready = 1;
}

static void *engine_err(void *p) {
    ErrArg a = *(ErrArg *)p;
    free(p);
    char *line = NULL, tag[32] = "engine: ";
    if (n_slots > 1) snprintf(tag, sizeof tag, "engine[%d]: ", a.s->idx);
    size_t cap = 0;
    while (getline(&line, &cap, a.f) > 0) {
        if (strstr(line, "shape d_model ")) {
            a.s->has_sigusr1 = 1; // real Bend CUDA engine with SIGUSR1 cancel handler
            const char *kc = strstr(line, "kv_cap "), *kv = strstr(line, "kv=");
            pthread_mutex_lock(&tel_lock);
            if (kc) { int c = atoi(kc + 7); if (c > 0) tel.kv_cap = c; }
            if (kv) {
                kv += 3;
                size_t k = 0;
                while (kv[k] && kv[k] != '(' && kv[k] != ' ' && kv[k] != '\n' && k + 1 < sizeof tel.kv_dtype)
                    tel.kv_dtype[k] = kv[k], k++;
                tel.kv_dtype[k] = 0;
            }
            pthread_mutex_unlock(&tel_lock);
        } else if (strstr(line, "engine_gpu --inkling:") || strstr(line, "engine_vulkan --inkling:") || strstr(line, "engine_cpu --inkling:") ||
                   strstr(line, "engine_gpu --gemma4:") || strstr(line, "engine_vulkan --gemma4:") || strstr(line, "engine_cpu --gemma4:")) {
            a.s->has_sigusr1 = 1; // unified Inkling / Gemma-4 runtime installs SIGUSR1 cancel handler
            if (strstr(line, "dspark=1") || strstr(line, "dspark=on")) {
                pthread_mutex_lock(&tel_lock);
                tel.dspark_enabled = 1;
                if (strstr(line, "tree=1") || strstr(line, "tree16")) tel.dspark_tree = 1;
                pthread_mutex_unlock(&tel_lock);
            }
        } else if (!strncmp(line, "spec_auto:", 10)) {
            const char *dr = strstr(line, "drafted="), *ac = strstr(line, "accepted=");
            if (dr && ac) {
                unsigned long long d = strtoull(dr + 8, NULL, 10), acc = strtoull(ac + 9, NULL, 10);
                pthread_mutex_lock(&tel_lock);
                tel.spec_accept_rate = d > 0 ? (double)acc / (double)d : 0.0;
                pthread_mutex_unlock(&tel_lock);
            }
        } else if (strstr(line, "dspark:") || strstr(line, "dspark_alpha=")) {
            const char *dr = strstr(line, "drafted="), *ac = strstr(line, "accepted=");
            const char *al = strstr(line, "dspark_alpha=");
            if (!al) al = strstr(line, "alpha=");
            pthread_mutex_lock(&tel_lock);
            if (dr && ac) {
                unsigned long long d = strtoull(dr + 8, NULL, 10), acc = strtoull(ac + 9, NULL, 10);
                tel.dspark_drafted = (long)d;
                tel.dspark_accepted = (long)acc;
                if (d > 0) tel.spec_accept_rate = (double)acc / (double)d;
            }
            if (al) {
                const char *v = strchr(al, '=');
                if (v) {
                    double av = strtod(v + 1, NULL);
                    if (isfinite(av) && av >= 0.0) tel.dspark_alpha = av;
                }
            }
            pthread_mutex_unlock(&tel_lock);
        } else if (strstr(line, "cowrie: loaded ")) {
            const char *sh = strstr(line, "HW-SHA256=");
            const char *sd = strstr(line, "state_dir=");
            pthread_mutex_lock(&tel_lock);
            tel.cowrie_enabled = 1;
            if (sh) tel.cowrie_shani = atoi(sh + 10) != 0;
            if (sd) {
                sd += 10;
                size_t k = 0;
                while (sd[k] && sd[k] != ')' && sd[k] != '\n' && sd[k] != '\r' && k + 1 < sizeof tel.cowrie_state_dir)
                    tel.cowrie_state_dir[k] = sd[k], k++;
                tel.cowrie_state_dir[k] = 0;
            }
            pthread_mutex_unlock(&tel_lock);
        } else if (strstr(line, "cowrie: restored K=")) {
            pthread_mutex_lock(&tel_lock);
            tel.cowrie_sp_hits++;
            pthread_mutex_unlock(&tel_lock);
        } else if (strstr(line, "cowrie: saved K=")) {
            pthread_mutex_lock(&tel_lock);
            tel.cowrie_sp_saves++;
            pthread_mutex_unlock(&tel_lock);
        }
        if (strstr(line, "sys1: NOHEAD")) {
            pthread_mutex_lock(&tel_lock);
            tel.nohead_seen = 1, tel.decide_ok = 0;
            pthread_mutex_unlock(&tel_lock);
        }
        if (strstr(line, "tokenizer ready")) {
            pthread_mutex_lock(&tel_lock);
            if (!tel.nohead_seen && !strstr(line, "headless")) tel.decide_ok = 1;
            pthread_mutex_unlock(&tel_lock);
            a.s->ready = 1;
            ready_check();
            pthread_mutex_lock(&q_lock);
            pthread_cond_broadcast(&q_cond);
            pthread_mutex_unlock(&q_lock);
        }
        flockfile(stderr);
        fputs(tag, stderr);
        fputs(line, stderr);
        funlockfile(stderr);
    }
    free(line);
    fclose(a.f);
    return NULL;
}

// S6-GUARD: load-time GGUF tensor table pre-check for fast prefill compatibility
static int gg_rd(FILE *f, void *p, size_t n) { return fread(p, 1, n, f) == n ? 0 : -1; }
static int gg_skip(FILE *f, uint64_t n) { return fseeko(f, (off_t)n, SEEK_CUR); }
static int gg_skip_val(FILE *f, uint32_t t) {
    static const uint8_t sz[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
    uint64_t n;
    if (t == 8) return gg_rd(f, &n, 8) || gg_skip(f, n);
    if (t == 9) {
        uint32_t et;
        if (gg_rd(f, &et, 4) || gg_rd(f, &n, 8) || et > 12) return -1;
        if (et != 8 && et != 9) return gg_skip(f, n * sz[et]);
        for (uint64_t i = 0; i < n; i++) if (gg_skip_val(f, et)) return -1;
        return 0;
    }
    return t > 12 ? -1 : gg_skip(f, sz[t]);
}
static int gg_is_qwen4exp(const char *path) {
    FILE *f = path ? fopen(path, "rb") : NULL;
    if (!f) return 0;
    char hdr8[8] = {0};
    if (fread(hdr8, 1, 8, f) == 8 && memcmp(hdr8, "EM4C", 4) == 0) {
        fclose(f);
        return 1; // Eureka Metal 4 native .em4c cartridge (qwen4exp)
    }
    fseek(f, 0, SEEK_SET);
    uint32_t magic = 0, ver;
    uint64_t nt, nkv, n;
    if (gg_rd(f, &magic, 4) || magic != 0x46554747u || gg_rd(f, &ver, 4) || gg_rd(f, &nt, 8) || gg_rd(f, &nkv, 8)) {
        fclose(f);
        return 0;
    }
    int hit = 0;
    for (uint64_t i = 0; i < nkv && i < 128; i++) {
        char k[64];
        uint32_t t;
        if (gg_rd(f, &n, 8)) break;
        if (n < sizeof k) {
            if (gg_rd(f, k, n)) break;
            k[n] = 0;
        } else {
            if (gg_skip(f, n)) break;
            k[0] = 0;
        }
        if (gg_rd(f, &t, 4)) break;
        if (!strcmp(k, "general.architecture") && t == 8) {
            char v[32];
            uint64_t vn = 0;
            if (!gg_rd(f, &vn, 8) && vn < sizeof v && !gg_rd(f, v, vn)) {
                v[vn] = 0;
                hit = !strcmp(v, "qwen4exp");
            }
            break;
        }
        if (gg_skip_val(f, t)) break;
    }
    fclose(f);
    return hit;
}
static int path_ends_with_ci(const char *path, const char *suf) {
    if (!path || !suf) return 0;
    size_t pl = strlen(path), sl = strlen(suf);
    return pl >= sl && !strcasecmp(path + pl - sl, suf);
}
static int gg_is_inkling(const char *path) {
    if (!path || !*path) return 0;
    if (path_ends_with_ci(path, ".strata")) return 1;
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    char hdr8[8] = {0};
    size_t nr = fread(hdr8, 1, 8, f);
    if (nr >= 6 && memcmp(hdr8, "STRATA", 6) == 0) {
        fclose(f);
        return 1; // Strata .strata v1.1 container
    }
    if (nr >= 4 && memcmp(hdr8, "EUKC", 4) == 0) {
        // Check EUQ header arch field at offset 128 (64 bytes, after source_sha256) for "inkling"
        char arch[64] = {0};
        int hit_eukc = 0;
        if (fseek(f, 128, SEEK_SET) == 0 && fread(arch, 1, sizeof arch, f) == sizeof arch) {
            arch[sizeof arch - 1] = 0;
            hit_eukc = (strstr(arch, "inkling") != NULL);
        }
        fclose(f);
        return hit_eukc;
    }
    fseek(f, 0, SEEK_SET);
    uint32_t magic = 0, ver = 0;
    uint64_t nt = 0, nkv = 0, n = 0;
    if (gg_rd(f, &magic, 4) || magic != 0x46554747u || gg_rd(f, &ver, 4) || gg_rd(f, &nt, 8) || gg_rd(f, &nkv, 8)) {
        fclose(f);
        return 0;
    }
    int hit = 0;
    for (uint64_t i = 0; i < nkv && i < 128; i++) {
        char k[64];
        uint32_t t = 0;
        if (gg_rd(f, &n, 8)) break;
        if (n < sizeof k) {
            if (gg_rd(f, k, n)) break;
            k[n] = 0;
        } else {
            if (gg_skip(f, n)) break;
            k[0] = 0;
        }
        if (gg_rd(f, &t, 4)) break;
        if (!strcmp(k, "general.architecture") && t == 8) {
            char v[32];
            uint64_t vn = 0;
            if (!gg_rd(f, &vn, 8) && vn < sizeof v && !gg_rd(f, v, vn)) {
                v[vn] = 0;
                hit = !strcmp(v, "inkling") || !strcmp(v, "inkling2") || !strcmp(v, "inkling2_loop");
            }
            break;
        }
        if (gg_skip_val(f, t)) break;
    }
    fclose(f);
    return hit;
}
static int gg_is_gemma4(const char *path) {
    FILE *f = path ? fopen(path, "rb") : NULL;
    if (!f) return 0;
    uint32_t magic = 0, ver = 0;
    uint64_t nt = 0, nkv = 0, n = 0;
    if (gg_rd(f, &magic, 4) || magic != 0x46554747u || gg_rd(f, &ver, 4) || gg_rd(f, &nt, 8) || gg_rd(f, &nkv, 8)) {
        fclose(f);
        return 0;
    }
    int hit = 0;
    for (uint64_t i = 0; i < nkv && i < 128; i++) {
        char k[64];
        uint32_t t = 0;
        if (gg_rd(f, &n, 8)) break;
        if (n < sizeof k) {
            if (gg_rd(f, k, n)) break;
            k[n] = 0;
        } else {
            if (gg_skip(f, n)) break;
            k[0] = 0;
        }
        if (gg_rd(f, &t, 4)) break;
        if (!strcmp(k, "general.architecture") && t == 8) {
            char v[32];
            uint64_t vn = 0;
            if (!gg_rd(f, &vn, 8) && vn < sizeof v && !gg_rd(f, v, vn)) {
                v[vn] = 0;
                hit = !strncmp(v, "gemma4", 6);
            }
            break;
        }
        if (gg_skip_val(f, t)) break;
    }
    fclose(f);
    return hit;
}
static int fast_unsupported(const char *path, char *why, size_t wn) {
    if (gg_is_qwen4exp(path)) return 0; // native Eureka qwen4exp CUDA runtime handles fast & exact natively
    if (inkling_mode || gg_is_inkling(path)) return 0; // native Eureka Inkling 2 Mini (.strata/GGUF) handles fast & exact natively
    if (gemma4_mode || gg_is_gemma4(path)) return 0; // native Eureka Gemma-4 CUDA runtime handles fast & exact natively
    static const char *gemm[] = {"ffn_gate", "ffn_up", "ffn_down", "attn_qkv", "attn_gate", "ssm_alpha",
                                 "ssm_beta", "ssm_out", "attn_q", "attn_k", "attn_v", "attn_output"};
    FILE *f = path ? fopen(path, "rb") : NULL;
    uint32_t magic = 0, ver;
    uint64_t nt, nkv, n;
    if (!f || gg_rd(f, &magic, 4) || magic != 0x46554747u || gg_rd(f, &ver, 4) || gg_rd(f, &nt, 8) || gg_rd(f, &nkv, 8)) {
        snprintf(why, wn, "cannot read the GGUF tensor table");
        if (f) fclose(f);
        return 1;
    }
    for (uint64_t i = 0; i < nkv; i++) {
        uint32_t t;
        if (gg_rd(f, &n, 8) || gg_skip(f, n) || gg_rd(f, &t, 4) || gg_skip_val(f, t)) goto bad;
    }
    for (uint64_t i = 0; i < nt; i++) {
        char name[256];
        uint32_t nd, ty;
        uint64_t ne[4] = {0}, off;
        if (gg_rd(f, &n, 8) || n >= sizeof name || gg_rd(f, name, n) || gg_rd(f, &nd, 4) || nd < 1 || nd > 4 ||
            gg_rd(f, ne, 8 * nd) || gg_rd(f, &ty, 4) || gg_rd(f, &off, 8)) goto bad;
        name[n] = 0;
        char *s = strncmp(name, "blk.", 4) ? NULL : strchr(name + 4, '.');
        if (!s) continue;
        s++;
        size_t sl = strlen(s);
        if (sl < 8 || strcmp(s + sl - 7, ".weight")) continue;
        int hit = 0;
        for (size_t g = 0; g < sizeof gemm / sizeof *gemm; g++)
            hit |= strlen(gemm[g]) == sl - 7 && !strncmp(s, gemm[g], sl - 7);
        if (!hit) continue;
        const char *sq = getenv("LLB_PF_SSMQ8");
        int sq8 = ty == 0 && sq && atoi(sq) == 1 && (!strncmp(s, "ssm_alpha.", 10) || !strncmp(s, "ssm_beta.", 9));
        int ok = (ty == 12 || ty == 13 || ty == 14 || ((ty == 8 || sq8) && ne[0] % 128 == 0)) && ne[0] % 256 == 0;
        if (!ok) {
            snprintf(why, wn, "%s is ggml type %u (width %llu)%s", name, ty, (unsigned long long)ne[0],
                     ty == 0 ? " = F32" : ty == 1 ? " = F16" : ty == 30 ? " = BF16" : "");
            fclose(f);
            return 1;
        }
    }
    fclose(f);
    return 0;
bad:
    snprintf(why, wn, "cannot read the GGUF tensor table");
    fclose(f);
    return 1;
}

/* the engine child's env: LLB_SYS1 selects the JSON-line server mode, the EOG ids
 * end a reply early, the spec/MTP vars must not leak from the caller. */
static void engine_child_env(Slot *s) {
#ifdef _WIN32
    /* XPLAT-WIN: dual.c requires TMPDIR for its hidden-state scratch; Windows only
     * sets TMP/TEMP. */
    if (!getenv("TMPDIR") || !*getenv("TMPDIR")) {
        const char *t = getenv("TEMP");
        if (!t || !*t) t = getenv("TMP");
        if (t && *t) setenv("TMPDIR", t, 1);
    }
#endif
    setenv("LLB_SYS1", "1", 1);
    setenv("LLB_SYS1_STREAM", "1", 1);
    setenv("LLB_GEN_EOG", inkling_mode ? "200006,199999" : (gemma4_mode ? "106,1" : "248046,248044"), 0);
    unsetenv("LLB_SPEC"), unsetenv("LLB_MTP"), unsetenv("LLB_DUMP_HIDDEN");
    if (decide_path > 0) {
        setenv("LLB_PREFILL", "fast", 1), setenv("LLB_PREFIX_CACHE", "1", 1);
        setenv("LLB_SAMPLE", "preset=greedy", 0);
    } else {
        if (prefill_fast) setenv("LLB_PREFILL", "fast", 1);
        else unsetenv("LLB_PREFILL");
        const char *csd = getenv("LLB_COWRIE_STATE_DIR");
        if (prefix_cache || (csd && *csd && (!getenv("LLB_PREFIX_CACHE") || strcmp(getenv("LLB_PREFIX_CACHE"), "0") != 0)))
            setenv("LLB_PREFIX_CACHE", "1", 1);
        else unsetenv("LLB_PREFIX_CACHE");
    }
    if (metrics_base) {
        char mp[16];
        snprintf(mp, sizeof mp, "%d", metrics_base + s->idx);
        setenv("LLB_METRICS_PORT", mp, 1);
    }
}

static void engine_start(Slot *s, char **argv) {
    int in[2], out[2], err[2];
    if (pipe_cloexec(in) || pipe_cloexec(out) || pipe_cloexec(err)) perror("pipe"), exit(1);
    s->has_sigusr1 = 0;
#ifdef _WIN32
    /* XPLAT-WIN: no fork. The child env is applied in the parent — only engine
     * spawns run this code and each respawn rewrites it — and llbw_spawn_process
     * does CreateProcess with the pipe ends as the child's std handles. */
    engine_child_env(s);
    pid_t engine_pid = s->pid = llbw_spawn_process(argv[0], argv, in[0], out[1], err[1]);
    if (engine_pid < 0) perror("spawn engine"), exit(1);
#else
    pid_t engine_pid = s->pid = fork();
    if (engine_pid < 0) perror("fork"), exit(1);
    if (!engine_pid) {
        dup2(in[0], 0), dup2(out[1], 1), dup2(err[1], 2);
        close_extra_fds();
        engine_child_env(s);
        execv(argv[0], argv);
        perror("execv engine");
        _exit(127);
    }
#endif
    close(in[0]), close(out[1]), close(err[1]);
    s->in = fdopen(in[1], "w");
    s->out = fdopen(out[0], "r");
    setvbuf(s->out, NULL, _IONBF, 0);
    ErrArg *a = malloc(sizeof *a);
    if (!a) perror("malloc"), exit(1);
    *a = (ErrArg){s, fdopen(err[0], "r")};
    pthread_create(&s->err_thread, NULL, engine_err, a);
}

// ---- Resident CUDA Vision Worker (cudavis-cli --daemon) ---------------------
static void *vis_err_loop(void *p) {
    FILE *f = p;
    char *line = NULL;
    size_t cap = 0;
    while (getline(&line, &cap, f) > 0) {
        if (strstr(line, "daemon loaded ")) {
            pthread_mutex_lock(&tel_lock);
            tel.vis_resident = 1, tel.vis_last_t = now(), tel.vram_t = 0;
            pthread_mutex_unlock(&tel_lock);
        } else if (strstr(line, "unloaded mmproj")) {
            pthread_mutex_lock(&tel_lock);
            tel.vis_resident = 0, tel.vram_t = 0;
            pthread_mutex_unlock(&tel_lock);
        }
        flockfile(stderr);
        fputs("vis: ", stderr);
        fputs(line, stderr);
        funlockfile(stderr);
    }
    free(line), fclose(f);
    return NULL;
}

static void vis_daemon_stop_locked(void) {
    if (vis_in) {
        fputs("QUIT\n", vis_in), fflush(vis_in);
        fclose(vis_in), vis_in = NULL;
    }
    if (vis_out) fclose(vis_out), vis_out = NULL;
    if (vis_pid > 0) {
        int st = 0, rc = -1;
        for (int i = 0; i < 40; i++) {
            if ((rc = waitpid(vis_pid, &st, WNOHANG)) == vis_pid) break;
            usleep(25000);
        }
        if (rc != vis_pid) kill(vis_pid, SIGKILL), waitpid(vis_pid, &st, 0);
        vis_pid = -1;
    }
    pthread_mutex_lock(&tel_lock);
    tel.vis_resident = 0;
    pthread_mutex_unlock(&tel_lock);
}

static int vis_daemon_start_locked(void) {
    if (vis_pid > 0 && vis_in && vis_out) {
        int st = 0;
        if (waitpid(vis_pid, &st, WNOHANG) == 0) return 0;
        vis_pid = -1;
        if (vis_in) fclose(vis_in), vis_in = NULL;
        if (vis_out) fclose(vis_out), vis_out = NULL;
    }
    int in[2], out[2], err[2];
    if (pipe_cloexec(in) || pipe_cloexec(out) || pipe_cloexec(err)) return -1;
    char idle_s[32];
    snprintf(idle_s, sizeof idle_s, "%d", vis_idle_s);
    pid_t pid = fork();
    if (pid < 0) {
        close(in[0]), close(in[1]), close(out[0]), close(out[1]), close(err[0]), close(err[1]);
        return -1;
    }
    if (!pid) {
        dup2(in[0], 0), dup2(out[1], 1), dup2(err[1], 2);
        close_extra_fds();
        if (vis_preload)
            execl(vis_tower, vis_tower, "--daemon", "--mmproj", vis_mmproj, "--idle-timeout", idle_s, "--preload", (char *)NULL);
        else
            execl(vis_tower, vis_tower, "--daemon", "--mmproj", vis_mmproj, "--idle-timeout", idle_s, (char *)NULL);
        _exit(127);
    }
    close(in[0]), close(out[1]), close(err[1]);
    vis_pid = pid;
    vis_in = fdopen(in[1], "w");
    vis_out = fdopen(out[0], "r");
    setvbuf(vis_out, NULL, _IONBF, 0);
    pthread_t t;
    if (!pthread_create(&t, NULL, vis_err_loop, fdopen(err[0], "r"))) pthread_detach(t);
    logf_("vision daemon started: %s --daemon --mmproj %s --idle-timeout %s pid=%d", vis_tower, vis_mmproj, idle_s, (int)pid);
    return 0;
}

// Send one JSON command line to cudavis-cli --daemon; auto-restarts once on crash/EOF.
static jv *vis_daemon_call(const char *cmd_json, const char **err_out) {
    pthread_mutex_lock(&vis_lock);
    jv *resp = NULL;
    for (int attempt = 0; attempt < 2; attempt++) {
        if (vis_daemon_start_locked() != 0) {
            *err_out = "cannot start cudavis-cli --daemon";
            break;
        }
        char *line = NULL;
        size_t cap = 0;
        if (fputs(cmd_json, vis_in) >= 0 && fputc('\n', vis_in) >= 0 && !fflush(vis_in) && getline(&line, &cap, vis_out) > 0) {
            const char *perr = NULL;
            resp = json_parse(line, &perr);
            free(line);
            if (resp && resp->type == J_OBJ) break;
            json_free(resp), resp = NULL;
            *err_out = "cudavis-cli --daemon returned invalid JSON";
            break;
        }
        free(line);
        logf_("vision daemon pipe EOF/error (attempt %d); restarting worker", attempt + 1);
        vis_daemon_stop_locked();
        *err_out = "vision daemon crashed during request";
    }
    pthread_mutex_unlock(&vis_lock);
    return resp;
}

// ---- TTS / Ear / Glue sidecars ----------------------------------------------
static void self_sibling(const char *name, char *dst, size_t cap, const char *fallback_bin) {
    dst[0] = 0;
#if defined(__linux__) || defined(_WIN32)
    ssize_t n = readlink("/proc/self/exe", dst, cap - 64);
    if (n > 0) {
        dst[n] = 0;
        char *sl = strrchr(dst, '/');
        char *bs = strrchr(dst, '\\');
        if (bs && (!sl || bs > sl)) sl = bs;
        if (sl) {
            snprintf(sl + 1, cap - (size_t)(sl + 1 - dst), "%s", name);
            if (!access(dst, R_OK)) return;
#ifdef _WIN32
            /* XPLAT-WIN: sibling executables carry .exe; script siblings don't. */
            snprintf(sl + 1, cap - (size_t)(sl + 1 - dst), "%s.exe", name);
            if (!access(dst, R_OK)) return;
#endif
        }
    }
#endif
    if (fallback_bin) {
        const char *sl = strrchr(fallback_bin, '/');
        if (sl) snprintf(dst, cap, "%.*s/%s", (int)(sl - fallback_bin), fallback_bin, name);
    }
}

static void *sidecar_err(void *p) {
    void ** args = p;
    FILE *f = args[0];
    const char *pfx = args[1], *rdy_needle = args[2];
    atomic_int *rdy = args[3], *dead = args[4];
    free(args);
    char *line = NULL;
    size_t cap = 0;
    while (getline(&line, &cap, f) > 0) {
        if (rdy_needle && strstr(line, rdy_needle)) *rdy = 1;
        flockfile(stderr);
        fputs(pfx, stderr), fputs(line, stderr);
        funlockfile(stderr);
    }
    free(line), fclose(f);
    if (dead) *dead = 1;
    return NULL;
}

static void spawn_err_reader(int err_fd, const char *pfx, const char *needle, atomic_int *rdy, atomic_int *dead) {
    void **a = malloc(5 * sizeof *a);
    if (!a) { close(err_fd); return; }
    a[0] = fdopen(err_fd, "r");
    a[1] = (void *)pfx;
    a[2] = (void *)needle;
    a[3] = rdy;
    a[4] = dead;
    pthread_t t;
    if (pthread_create(&t, NULL, sidecar_err, a)) {
        if (a[0]) fclose((FILE *)a[0]);
        free(a);
        return;
    }
    pthread_detach(t);
}

/* first file in dir whose name starts with prefix and ends with ext, or NULL */
static const char *dir_match(char *out, size_t outn, const char *dir,
                             const char *prefix, const char *ext) {
    DIR *d = opendir(dir ? dir : ".");
    if (!d) return NULL;
    struct dirent *e;
    size_t pl = strlen(prefix), el = strlen(ext);
    const char *hit = NULL;
    while ((e = readdir(d))) {
        size_t nl = strlen(e->d_name);
        if (nl > pl + el && !strncmp(e->d_name, prefix, pl) &&
            !strcmp(e->d_name + nl - el, ext)) { hit = e->d_name; break; }
    }
    if (hit) snprintf(out, outn, "%s/%s", dir, hit);
    closedir(d);
    return hit ? out : NULL;
}

static void tts_start(int listen_fd) {
    (void)listen_fd;
    static char script[4096], bin[4096], model[4096], codec[4096];
    const char *b  = getenv("LLB_TTS_BIN");
    const char *sc = getenv("LLB_TTS_SCRIPT");
    if (!b && !sc) self_sibling("llb-speak", bin, sizeof bin, engine_argv[0]),
                   b = access(bin, R_OK) ? NULL : bin;
    const char *m = NULL, *co = NULL, *needle = "kokoro: ready";
    if (b) {
        needle = "llb-speak] ready";
        if (!(m = getenv("LLB_TTS_MODEL"))) m = dir_match(model, sizeof model, tts_dir, "qwen-talker-", ".gguf");
        if (!(co = getenv("LLB_TTS_CODEC"))) co = dir_match(codec, sizeof codec, tts_dir, "qwen-tokenizer-", ".gguf");
        if (!m || !co)
            fprintf(stderr, "serve: --tts: no qwen-talker-*.gguf/qwen-tokenizer-*.gguf in %s (set LLB_TTS_MODEL/LLB_TTS_CODEC)\n",
                    tts_dir), exit(2);
    } else {
        if (!sc) self_sibling("kokoro_tts.py", script, sizeof script, engine_argv[0]), sc = script;
        if (!*sc || access(sc, R_OK)) fprintf(stderr, "serve: --tts: %s: %s (set LLB_TTS_SCRIPT)\n", sc, strerror(errno)), exit(2);
    }
    const char *py = getenv("LLB_TTS_PYTHON") ? getenv("LLB_TTS_PYTHON") : "python3";
    int in[2], out[2], err[2];
    if (pipe_cloexec(in) || pipe_cloexec(out) || pipe_cloexec(err)) perror("pipe"), exit(1);
#ifdef _WIN32
    /* XPLAT-WIN: no fork — same argv, spawned via CreateProcess. */
    char *wargv[8];
    int wi = 0;
    if (b) {
        wargv[wi++] = (char *)b;
        wargv[wi++] = "--model"; wargv[wi++] = (char *)m;
        wargv[wi++] = "--codec"; wargv[wi++] = (char *)co;
        wargv[wi++] = "--dir";   wargv[wi++] = (char *)tts_dir;
    } else {
        wargv[wi++] = (char *)py;
        wargv[wi++] = (char *)sc;
        wargv[wi++] = "worker";
        wargv[wi++] = "--dir";   wargv[wi++] = (char *)tts_dir;
    }
    wargv[wi] = NULL;
    if ((tts_pid = llbw_spawn_process(wargv[0], wargv, in[0], out[1], err[1])) < 0)
        perror("spawn tts"), exit(1);
#else
    if ((tts_pid = fork()) < 0) perror("fork"), exit(1);
    if (!tts_pid) {
        dup2(in[0], 0), dup2(out[1], 1), dup2(err[1], 2);
        close_extra_fds();
        if (b) execlp(b, b, "--model", m, "--codec", co, "--dir", tts_dir, (char *)NULL);
        else   execlp(py, py, sc, "worker", "--dir", tts_dir, (char *)NULL);
        _exit(127);
    }
#endif
    close(in[0]), close(out[1]), close(err[1]);
    tts_in = fdopen(in[1], "w"), tts_out = fdopen(out[0], "r");
    spawn_err_reader(err[0], "tts: ", needle, &tts_ready, &tts_dead);
}

static jv *tts_call(const char *req, char **payload, size_t *n, const char **err) {
    *payload = NULL, *n = 0;
    if (tts_dead) return *err = "the speech worker is not running", NULL;
    if (!tts_ready) return *err = "Loading voice", NULL;
    pthread_mutex_lock(&tts_lock);
    jv *h = NULL;
    char *line = NULL;
    size_t cap = 0;
    if (fputs(req, tts_in) < 0 || fputc('\n', tts_in) < 0 || fflush(tts_in) || getline(&line, &cap, tts_out) <= 0) {
        tts_dead = 1; *err = "the speech worker went away";
    } else if (!(h = json_parse(line, err))) *err = "the speech worker sent a bad reply";
    else {
        const jv *b = json_get(h, "bytes");
        size_t want = b && b->type == J_NUM && b->num > 0 ? (size_t)b->num : 0;
        if (want) {
            *payload = malloc(want);
            if (!*payload || fread(*payload, 1, want, tts_out) != want) {
                tts_dead = 1; *err = "the speech worker went away mid-reply";
                free(*payload), *payload = NULL, json_free(h), h = NULL;
            } else *n = want;
        }
    }
    pthread_mutex_unlock(&tts_lock);
    free(line);
    return h;
}

static void ear_start(int listen_fd) {
    (void)listen_fd;
    static char bin[4096], llm[4096], mmp[4096];
    const char *b = getenv("LLB_EAR_BIN");
    if (!b) self_sibling("llb-ear", bin, sizeof bin, engine_argv[0]), b = bin;
    const char *l = getenv("LLB_EAR_LLM"), *m = getenv("LLB_EAR_MMPROJ");
    if (!l) snprintf(llm, sizeof llm, "%s/Qwen3-ASR-0.6B-Q8_0.gguf", ear_dir), l = llm;
    if (!m) snprintf(mmp, sizeof mmp, "%s/mmproj-Qwen3-ASR-0.6B-bf16.gguf", ear_dir), m = mmp;
    if (!*b || access(b, R_OK) || access(l, R_OK) || access(m, R_OK))
        fprintf(stderr, "serve: --ear: missing llb-ear or model files in %s\n", ear_dir), exit(2);
    int in[2], out[2], err[2];
    if (pipe_cloexec(in) || pipe_cloexec(out) || pipe_cloexec(err)) perror("pipe"), exit(1);
#ifdef _WIN32
    char *earv[7];
    int ei = 0;
    earv[ei++] = (char *)b;
    earv[ei++] = "worker";
    earv[ei++] = "--llm";    earv[ei++] = (char *)l;
    earv[ei++] = "--mmproj"; earv[ei++] = (char *)m;
    if (ear_llm_cpu) earv[ei++] = "--llm-cpu";
    earv[ei] = NULL;
    if ((ear_pid = llbw_spawn_process(earv[0], earv, in[0], out[1], err[1])) < 0)
        perror("spawn ear"), exit(1);
#else
    if ((ear_pid = fork()) < 0) perror("fork"), exit(1);
    if (!ear_pid) {
        dup2(in[0], 0), dup2(out[1], 1), dup2(err[1], 2);
        close_extra_fds();
        if (ear_llm_cpu) execl(b, b, "worker", "--llm", l, "--mmproj", m, "--llm-cpu", (char *)NULL);
        else execl(b, b, "worker", "--llm", l, "--mmproj", m, (char *)NULL);
        _exit(127);
    }
#endif
    close(in[0]), close(out[1]), close(err[1]);
    ear_in = fdopen(in[1], "w"), ear_out = fdopen(out[0], "r");
    spawn_err_reader(err[0], "ear: ", "ear: ready", &ear_ready, &ear_dead);
}

static jv *ear_call(const char *path, const char *sha, int n, const char **err, int *status) {
    *status = 503;
    if (ear_dead) return *err = "the ear is not running", NULL;
    if (!ear_ready) return *err = "Loading ear", NULL;
    sb q = {0};
    sb_add(&q, "{\"op\":\"transcribe\",\"path\":");
    json_quote(&q, path);
    sb_add(&q, ",\"sha256\":");
    json_quote(&q, sha);
    if (n > 0) sb_fmt(&q, ",\"n\":%d", n);
    sb_addc(&q, '}');
    pthread_mutex_lock(&ear_lock);
    jv *h = NULL;
    char *line = NULL;
    size_t cap = 0;
    if (fputs(q.p, ear_in) < 0 || fputc('\n', ear_in) < 0 || fflush(ear_in) || getline(&line, &cap, ear_out) <= 0) {
        ear_dead = 1; *err = "the ear went away";
    } else if (!(h = json_parse(line, err))) { *status = 502; *err = "the ear sent a bad reply"; }
    pthread_mutex_unlock(&ear_lock);
    free(line), free(q.p);
    return h;
}

static void glue_start(void) {
    int in[2], out[2], err[2];
    if (pipe_cloexec(in) || pipe_cloexec(out) || pipe_cloexec(err)) perror("pipe"), exit(1);
#ifdef _WIN32
    char *gv[] = {(char *)glue_py, "-I", (char *)glue_rows, "worker", "--pack", (char *)glue_pack,
                  "--gguf", getenv("LLB_GGUF"), "--cache", (char *)glue_cache, NULL};
    if ((glue_pid = llbw_spawn_process(gv[0], gv, in[0], out[1], err[1])) < 0)
        perror("spawn glue"), exit(1);
#else
    if ((glue_pid = fork()) < 0) perror("fork"), exit(1);
    if (!glue_pid) {
        dup2(in[0], 0), dup2(out[1], 1), dup2(err[1], 2);
        close_extra_fds();
        char *av[] = {(char *)glue_py, "-I", (char *)glue_rows, "worker", "--pack", (char *)glue_pack,
                      "--gguf", getenv("LLB_GGUF"), "--cache", (char *)glue_cache, NULL};
        execvp(av[0], av);
        _exit(127);
    }
#endif
    close(in[0]), close(out[1]), close(err[1]);
    glue_in = fdopen(in[1], "w"), glue_out = fdopen(out[0], "r");
    spawn_err_reader(err[0], "glue: ", "glue worker ready", &glue_ready, &glue_dead);
}

// ---- Fast eventfd/pipe FIFO Slot Queue & <20 ms SIGUSR1 Cancellation --------
static int all_dead(void) {
    for (int i = 0; i < n_slots; i++) if (!slots[i].dead) return 0;
    return 1;
}

static size_t lcp(const char *a, const char *b) {
    size_t n = 0;
    if (a && b) while (a[n] && a[n] == b[n]) n++;
    return n;
}

typedef struct Waiter { struct Waiter *next; int wfd; } Waiter;
static Waiter *wait_first, *wait_last;

static void notify_waiters_locked(void) {
    pthread_cond_broadcast(&q_cond);
    for (Waiter *w = wait_first; w; w = w->next) {
        if (w->wfd >= 0) { uint64_t u = 1; if (write(w->wfd, &u, sizeof u) < 0) {} }
    }
}

static int client_gone(int fd) {
    if (fd < 0) return 0;
    char ch;
    ssize_t n = recv(fd, &ch, 1, MSG_PEEK | MSG_DONTWAIT);
    return n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR);
}

static Slot *slot_acquire(const char *prompt, unsigned long *ticket, int *bank, int fd) {
    int wfd = -1, wpipe[2] = {-1, -1};
#if defined(__linux__)
    wfd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
#endif
    if (wfd < 0 && !pipe_cloexec(wpipe)) {
        fcntl(wpipe[0], F_SETFL, O_NONBLOCK);
        fcntl(wpipe[1], F_SETFL, O_NONBLOCK);
        wfd = wpipe[1];
    }
    int rfd = wpipe[0] >= 0 ? wpipe[0] : wfd;

    pthread_mutex_lock(&q_lock);
    *ticket = q_tail++;
    Waiter me = {.next = NULL, .wfd = wfd};
    if (wait_last) wait_last->next = &me; else wait_first = &me;
    wait_last = &me;
    Slot *s = NULL;
    double t_best = 0;
    *bank = 0;
    for (;;) {
        if (all_dead() || closing || client_gone(fd)) break;
        if (wait_first == &me) {
            long best = -1;
            for (int i = 0; i < n_slots; i++) {
                Slot *x = &slots[i];
                if (x->busy || x->dead || !x->ready) continue;
                for (int b = 0; b < n_banks; b++) {
                    const char *last = n_banks > 1 ? x->bk[b].last : x->last;
                    double tl = n_banks > 1 ? x->bk[b].t_last : x->t_last;
                    long k = (long)lcp(last, prompt);
                    if (n_banks > 1 && k < affinity_min) k = 0;
                    if (!s || k > best || (k == best && tl < t_best)) s = x, best = k, t_best = tl, *bank = b;
                }
            }
            if (s) break;
        }
        if (rfd >= 0 && fd >= 0) {
            pthread_mutex_unlock(&q_lock);
            struct pollfd pf[2] = {{.fd = fd, .events = POLLIN}, {.fd = rfd, .events = POLLIN}};
            poll(pf, 2, 50);
            uint64_t drain[4];
            while (read(rfd, drain, sizeof drain) > 0) {}
            pthread_mutex_lock(&q_lock);
        } else {
            struct timespec until;
            clock_gettime(CLOCK_REALTIME, &until);
            until.tv_nsec += 50000000;
            if (until.tv_nsec >= 1000000000) until.tv_sec++, until.tv_nsec -= 1000000000;
            pthread_cond_timedwait(&q_cond, &q_lock, &until);
        }
    }
    Waiter **p = &wait_first;
    while (*p && *p != &me) p = &(*p)->next;
    if (*p) *p = me.next;
    if (wait_last == &me) { wait_last = wait_first; while (wait_last && wait_last->next) wait_last = wait_last->next; }
    if (s) s->busy = 1, s->t_last = now();
    notify_waiters_locked();
    pthread_mutex_unlock(&q_lock);

    if (wpipe[0] >= 0) close(wpipe[0]), close(wpipe[1]);
    else if (wfd >= 0) close(wfd);
    return s;
}

// Acquire a specific engine slot index in FIFO order (used by stateful /v1/minsky/* sessions
// so push/pop/generate never split across multiple engine processes when --parallel > 1).
static Slot *slot_acquire_index(int target_idx, unsigned long *ticket, int fd) {
    if (target_idx < 0 || target_idx >= n_slots) return NULL;
    int wfd = -1, wpipe[2] = {-1, -1};
#if defined(__linux__)
    wfd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
#endif
    if (wfd < 0 && !pipe_cloexec(wpipe)) {
        fcntl(wpipe[0], F_SETFL, O_NONBLOCK);
        fcntl(wpipe[1], F_SETFL, O_NONBLOCK);
        wfd = wpipe[1];
    }
    int rfd = wpipe[0] >= 0 ? wpipe[0] : wfd;

    pthread_mutex_lock(&q_lock);
    *ticket = q_tail++;
    Waiter me = {.next = NULL, .wfd = wfd};
    if (wait_last) wait_last->next = &me; else wait_first = &me;
    wait_last = &me;
    Slot *s = NULL;
    for (;;) {
        if (slots[target_idx].dead || all_dead() || closing || client_gone(fd)) break;
        if (wait_first == &me) {
            Slot *x = &slots[target_idx];
            if (!x->busy && !x->dead && x->ready) { s = x; break; }
        }
        if (rfd >= 0 && fd >= 0) {
            pthread_mutex_unlock(&q_lock);
            struct pollfd pf[2] = {{.fd = fd, .events = POLLIN}, {.fd = rfd, .events = POLLIN}};
            poll(pf, 2, 50);
            uint64_t drain[4];
            while (read(rfd, drain, sizeof drain) > 0) {}
            pthread_mutex_lock(&q_lock);
        } else {
            struct timespec until;
            clock_gettime(CLOCK_REALTIME, &until);
            until.tv_nsec += 50000000;
            if (until.tv_nsec >= 1000000000) until.tv_sec++, until.tv_nsec -= 1000000000;
            pthread_cond_timedwait(&q_cond, &q_lock, &until);
        }
    }
    Waiter **p = &wait_first;
    while (*p && *p != &me) p = &(*p)->next;
    if (*p) *p = me.next;
    if (wait_last == &me) { wait_last = wait_first; while (wait_last && wait_last->next) wait_last = wait_last->next; }
    if (s) s->busy = 1, s->t_last = now();
    notify_waiters_locked();
    pthread_mutex_unlock(&q_lock);

    if (wpipe[0] >= 0) close(wpipe[0]), close(wpipe[1]);
    else if (wfd >= 0) close(wfd);
    return s;
}

static void slot_restart(Slot *s) {
    pthread_mutex_lock(&q_lock);
    pid_t pid = s->pid;
    s->ready = 0;
    if (pid > 0) {
        kill(pid, SIGKILL);
        int status;
        while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
        s->pid = -pid;
    }
    pthread_mutex_unlock(&q_lock);
    pthread_join(s->err_thread, NULL);
    s->ready = 0;
    fclose(s->in), fclose(s->out);
    pthread_mutex_lock(&q_lock);
    free(s->last), s->last = NULL;
    if (s->bk) for (int b = 0; b < n_banks; b++) free(s->bk[b].last), s->bk[b].last = NULL;
    s->dead = 0;
    engine_start(s, engine_argv);
    engine_dead = 0;
    notify_waiters_locked();
    pthread_mutex_unlock(&q_lock);
}

// Fast <20 ms cancel on SIGUSR1-capable CUDA engines without model reload; falls back to slot_restart if child exits or wedges.
static void slot_cancel(Slot *s) {
#if defined(__linux__)
    if (s->has_sigusr1 && s->pid > 0) {
        kill(s->pid, SIGUSR1);
        int efd = fileno(s->out);
        double deadline = now() + 0.45;
        char *l = NULL;
        size_t cap = 0;
        int drained = 0;
        while (now() < deadline) {
            int rem = (int)((deadline - now()) * 1000.0) + 1;
            struct pollfd pf = {.fd = efd, .events = POLLIN};
            int pr = poll(&pf, 1, rem > 50 ? 50 : rem);
            if (pr < 0 && errno == EINTR) continue;
            if (pr <= 0) break;
            if (getline(&l, &cap, s->out) <= 0) break;
            const char *perr = NULL;
            jv *v = json_parse(l, &perr);
            int is_fin = v && v->type == J_OBJ && !json_get(v, "token");
            json_free(v);
            if (is_fin) { drained = 1; break; }
        }
        free(l);
        if (drained) {
            s->t_last = now();
            return; // engine stayed warm in VRAM and is ready for the next request immediately!
        }
    }
#endif
    slot_restart(s);
}

static int wait_engine_line(Slot *s, int fd) {
    struct pollfd fds[2] = {{.fd = fileno(s->out), .events = POLLIN}, {.fd = fd, .events = POLLIN}};
    while (!client_gone(fd)) {
        int n = poll(fds, 2, 50);
        if (n < 0 && errno != EINTR) return 0;
        if (n > 0 && (fds[0].revents & (POLLIN | POLLHUP | POLLERR))) return 1;
    }
    return 0;
}

static void slot_release(Slot *s, int bank, const char *prompt) {
    pthread_mutex_lock(&q_lock);
    s->busy = 0, s->n_req++, s->t_last = now();
    free(s->last), s->last = strdup(prompt ? prompt : "");
    if (n_banks > 1) {
        Bank *b = &s->bk[bank];
        b->n_req++, b->t_last = s->t_last;
        free(b->last), b->last = strdup(prompt ? prompt : "");
    }
    notify_waiters_locked();
    pthread_mutex_unlock(&q_lock);
}

// ---- HTTP / SSE / OpenAI JSON helpers ---------------------------------------
static int send_all(int fd, const char *p, size_t n) {
    while (n) {
        ssize_t w = send(fd, p, n, MSG_NOSIGNAL);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            return -1;
        }
        p += w, n -= (size_t)w;
    }
    return 0;
}

typedef struct {
    int fd, status, stream, prompt_n, gen_n;
    long bytes, id;
    char ip[64], method[16], path[256];
    int broken, cancelled, slot, authed, close;
    char xh[192], cors[320], acrh[256];
    sb *cap;
    int cap_status;
} Conn;

static const char *reason(int s) {
    switch (s) {
    case 200: return "OK";
    case 204: return "No Content";
    case 400: return "Bad Request";
    case 401: return "Unauthorized";
    case 403: return "Forbidden";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 408: return "Request Timeout";
    case 409: return "Conflict";
    case 411: return "Length Required";
    case 413: return "Payload Too Large";
    case 415: return "Unsupported Media Type";
    case 500: return "Internal Server Error";
    case 501: return "Not Implemented";
    case 502: return "Bad Gateway";
    case 503: return "Service Unavailable";
    default: return "Error";
    }
}

static void respond_n(Conn *c, int status, const char *ctype, const char *body, size_t n, const char *extra) {
    char h[1024], ka[48];
    if (c->cap) { sb_addn(c->cap, body, n); c->cap_status = status; return; }
    if (stopping || c->broken) c->close = 1;
    snprintf(ka, sizeof ka, "keep-alive\r\nKeep-Alive: timeout=%d", keepalive_s);
    snprintf(h, sizeof h,
        "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\nConnection: %s\r\nServer: llb-serve\r\n%s%s%s\r\n",
        status, reason(status), ctype, n, c->close ? "close" : ka, extra ? extra : "", c->xh, c->cors);
    c->status = status;
    sb o = {0};
    sb_add(&o, h), sb_addn(&o, body, n);
    if (send_all(c->fd, o.p, o.n)) c->broken = 1;
    c->bytes += (long)o.n;
    free(o.p);
}

static void respond(Conn *c, int status, const char *ctype, const char *body, const char *extra) {
    respond_n(c, status, ctype, body, strlen(body), extra);
}
static void json_reply(Conn *c, int status, const char *body) { respond(c, status, "application/json; charset=utf-8", body, NULL); }

static void err_json_p(sb *e, int status, const char *type, const char *msg, const char *param) {
    sb_add(e, "{\"error\":{\"message\":");
    json_quote(e, msg);
    sb_fmt(e, ",\"type\":\"%s\",\"param\":", type);
    if (param && *param) json_quote(e, param); else sb_add(e, "null");
    sb_fmt(e, ",\"code\":%d}}", status);
}
static void err_json(sb *e, int status, const char *type, const char *msg) { err_json_p(e, status, type, msg, NULL); }
static void err_reply_p(Conn *c, int status, const char *type, const char *msg, const char *param) {
    sb e = {0}; err_json_p(&e, status, type, msg, param); json_reply(c, status, e.p); free(e.p);
}
static void err_reply(Conn *c, int status, const char *type, const char *msg) { err_reply_p(c, status, type, msg, NULL); }

static int req_is_fast(int exact_req) { return !exact_req && (decide_path > 0 || prefill_fast); }

static const char *dspark_header_str(int exact_req) {
    if (!inkling_mode) return "";
    pthread_mutex_lock(&tel_lock);
    int de = tel.dspark_enabled, dt = tel.dspark_tree;
    pthread_mutex_unlock(&tel_lock);
    if (exact_req || !de) return "X-LLB-DSpark: off\r\n";
    return dt ? "X-LLB-DSpark: tree16\r\n" : "X-LLB-DSpark: block8\r\n";
}

static void sse_open(Conn *c, int exact_req, int has_gram) {
    char h[1024];
    const char *m = req_is_fast(exact_req) ? "fast" : "exact";
    snprintf(h, sizeof h,
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
        "Connection: close\r\nX-Accel-Buffering: no\r\nX-LLB-Sampler: w1-sampler\r\nServer: llb-serve\r\n"
        "X-LLB-Prefill: %s\r\nX-LLB-Mode: %s\r\n%s%s%s%s\r\n",
        m, m, dspark_header_str(exact_req), has_gram ? "X-LLB-Tool-Grammar: on\r\n" : "", c->xh, c->cors);
    c->status = 200, c->close = 1;
    if (send_all(c->fd, h, strlen(h))) c->broken = 1;
    c->bytes += (long)strlen(h);
}

static void sse(Conn *c, const char *data) {
    if (c->broken) return;
    sb e = {0};
    sb_add(&e, "data: "), sb_add(&e, data), sb_add(&e, "\n\n");
    if (send_all(c->fd, e.p, e.n)) c->broken = 1;
    c->bytes += (long)e.n;
    free(e.p);
}

// ---- Request parsing, Stop strings, Multimodal & Generate -------------------
static const char *sampling_keys[] = {
    "temperature", "top_p", "top_k", "min_p", "seed", "stop", "presence_penalty", "frequency_penalty",
    "repeat_penalty", "repetition_penalty", "logit_bias", "logprobs", "top_logprobs", "n_probs", "typical_p", NULL};

typedef struct {
    int chat, stream, n, usage_chunk, ret_tokens, special, exact_req, n_stops, prefix_boundary_tokens, ink_init_thinking;
    char *prompt, *ids, *stops[16];
    StReq st;
    int status;
    mm_err mme;
    mm_list media;
    char **paths, *img, *glue, *vis, *visdir;
} Req;

static char *trim(const char *s) {
    while (*s == ' ' || *s == '\t' || *s == '\n' || *s == '\r') s++;
    size_t n = strlen(s);
    while (n && (s[n - 1] == ' ' || s[n - 1] == '\t' || s[n - 1] == '\n' || s[n - 1] == '\r')) n--;
    return strndup(s, n);
}

static const char *render_chat(const jv *body, sb *o, Req *rq) {
    const jv *ms = json_get(body, "messages");
    if (!ms || ms->type != J_ARR || !ms->n) return "messages must be a non-empty array";
    const jv *tl = json_get(body, "tools");
    if ((tl && !(structured_on && tl->type == J_ARR && !tl->n)) || json_get(body, "functions"))
        return "tools/function calling is not supported yet";
    int thinking = think_default;
    const jv *kw = json_get(body, "chat_template_kwargs"), *et = kw ? json_get(kw, "enable_thinking") : NULL;
    const jv *re = json_get(body, "reasoning_effort");
    const char *q4_effort = NULL;
    if (et && et->type == J_BOOL) thinking = et->b;
    else if (re && re->type == J_STR && (!strcmp(re->str, "none") || !strcmp(re->str, "off"))) thinking = 0;
    if (re && re->type == J_STR && (!strcmp(re->str, "xhigh") || !strcmp(re->str, "high") || !strcmp(re->str, "low") || !strcmp(re->str, "off")))
        q4_effort = re->str;
    if (!q4_effort) q4_effort = thinking ? "high" : "off";
    long last_user = -1;
    for (size_t i = 0; i < ms->n; i++) {
        const jv *r = json_get(ms->items[i], "role");
        if (!r || r->type != J_STR) return "every message needs a string role";
        if (!strcmp(r->str, "user")) last_user = (long)i;
        else if (strcmp(r->str, "system") && strcmp(r->str, "assistant"))
            return "role must be system, user or assistant (tool messages are not supported yet)";
        if (!strcmp(r->str, "system") && i) return "System message must be at the beginning.";
    }
    if (last_user < 0) return "No user query found in messages.";
    if (inkling_mode) {
        // Official Inkling 2 Mini (.strata v1.1) chat template:
        //   <|message_system|><|content_text|>...<|end_message|>
        //   <|message_system|><|content_text|>Thinking effort level: {num}<|end_message|>
        //   <|message_user|><|content_text|>...<|end_message|>
        //   <|message_model|>[<|content_thinking|>...<|end_message|>]<|content_text|>...<|end_message|><|content_model_end_sampling|>
        const char *ink_eff = thinking ? "0.9" : "0";
        if (re && re->type == J_STR) {
            if (!strcmp(re->str, "none") || !strcmp(re->str, "off")) ink_eff = "0";
            else if (!strcmp(re->str, "minimal")) ink_eff = "0.1";
            else if (!strcmp(re->str, "low")) ink_eff = "0.2";
            else if (!strcmp(re->str, "medium")) ink_eff = "0.7";
            else if (!strcmp(re->str, "high")) ink_eff = "0.9";
            else if (!strcmp(re->str, "xhigh") || !strcmp(re->str, "max")) ink_eff = "0.99";
        }
        int effort_emitted = 0;
        for (size_t i = 0; i < ms->n; i++) {
            const char *role = json_get(ms->items[i], "role")->str;
            if (!effort_emitted && strcmp(role, "system") != 0) {
                sb_fmt(o, "<|message_system|><|content_text|>Thinking effort level: %s<|end_message|>", ink_eff);
                effort_emitted = 1;
            }
            sb tmp = {0};
            if (mm_render_content(json_get(ms->items[i], "content"), (int)i, !strcmp(role, "system"), &mmc, &rq->media, &tmp, &rq->mme))
                return free(tmp.p), rq->status = rq->mme.status, rq->mme.msg;
            char *content = trim(tmp.p ? tmp.p : "");
            if (!strcmp(role, "system")) {
                sb_add(o, "<|message_system|><|content_text|>"), sb_add(o, content), sb_add(o, "<|end_message|>");
            } else if (!strcmp(role, "user")) {
                sb_add(o, "<|message_user|><|content_text|>"), sb_add(o, content), sb_add(o, "<|end_message|>");
            } else {
                const jv *rc = json_get(ms->items[i], "reasoning_content");
                if (rc && rc->type == J_STR && *rc->str) {
                    sb_add(o, "<|message_model|><|content_thinking|>"), sb_add(o, rc->str), sb_add(o, "<|end_message|>");
                }
                sb_add(o, "<|message_model|><|content_text|>"), sb_add(o, content), sb_add(o, "<|end_message|><|content_model_end_sampling|>");
            }
            free(content), free(tmp.p);
        }
        if (!effort_emitted)
            sb_fmt(o, "<|message_system|><|content_text|>Thinking effort level: %s<|end_message|>", ink_eff);
        const jv *agp = json_get(body, "add_generation_prompt");
        if (!agp || agp->type != J_BOOL || agp->b) {
            if (!strcmp(ink_eff, "0")) {
                sb_add(o, "<|message_model|><|content_text|>");
                rq->ink_init_thinking = 0;
            } else {
                sb_add(o, "<|message_model|><|content_thinking|>");
                rq->ink_init_thinking = 1;
            }
        } else {
            rq->ink_init_thinking = 0;
        }
        return NULL;
    }
    if (gemma4_mode) {
        // Official Gemma-4 chat template:
        //   [<|turn>system\n[<|think|>\n]...<turn|>\n]
        //   <|turn>user\n...<turn|>\n
        //   <|turn>model\n[<|channel>thought\n...<channel|>]...<turn|>\n
        size_t start_i = 0;
        int has_sys = (ms->n > 0 && !strcmp(json_get(ms->items[0], "role")->str, "system"));
        if (thinking || has_sys) {
            sb_add(o, "<|turn>system\n");
            if (thinking) sb_add(o, "<|think|>\n");
            if (has_sys) {
                sb tmp = {0};
                if (mm_render_content(json_get(ms->items[0], "content"), 0, 1, &mmc, &rq->media, &tmp, &rq->mme))
                    return free(tmp.p), rq->status = rq->mme.status, rq->mme.msg;
                char *content = trim(tmp.p ? tmp.p : "");
                sb_add(o, content);
                free(content), free(tmp.p);
                start_i = 1;
            }
            sb_add(o, "<turn|>\n");
        }
        for (size_t i = start_i; i < ms->n; i++) {
            const char *role = json_get(ms->items[i], "role")->str;
            sb tmp = {0};
            if (mm_render_content(json_get(ms->items[i], "content"), (int)i, !strcmp(role, "system"), &mmc, &rq->media, &tmp, &rq->mme))
                return free(tmp.p), rq->status = rq->mme.status, rq->mme.msg;
            char *content = trim(tmp.p ? tmp.p : "");
            if (!strcmp(role, "assistant")) {
                const jv *rc = json_get(ms->items[i], "reasoning_content");
                sb_add(o, "<|turn>model\n");
                if (rc && rc->type == J_STR && *rc->str) {
                    sb_add(o, "<|channel>thought\n"), sb_add(o, rc->str), sb_add(o, "<channel|>");
                }
                sb_add(o, content), sb_add(o, "<turn|>\n");
            } else {
                sb_add(o, "<|turn>user\n"), sb_add(o, content), sb_add(o, "<turn|>\n");
            }
            free(content), free(tmp.p);
        }
        const jv *agp = json_get(body, "add_generation_prompt");
        if (!agp || agp->type != J_BOOL || agp->b) {
            sb_add(o, "<|turn>model\n");
            if (!thinking) sb_add(o, "<|channel>thought\n<channel|>");
        }
        return NULL;
    }
    if (qwen4_mode) {
        // Official Qwen4 encoding_qwen4.py protocol: reasoning effort system turn + tight <think>...</think>
        sb_fmt(o, "<|im_start|>system\nReasoning effort is set to %s.<|im_end|>\n", q4_effort);
    }
    for (size_t i = 0; i < ms->n; i++) {
        const char *role = json_get(ms->items[i], "role")->str;
        sb tmp = {0};
        if (mm_render_content(json_get(ms->items[i], "content"), (int)i, !strcmp(role, "system"), &mmc, &rq->media, &tmp, &rq->mme))
            return free(tmp.p), rq->status = rq->mme.status, rq->mme.msg;
        char *content = trim(tmp.p ? tmp.p : "");
        if (!strcmp(role, "assistant")) {
            char *reasoning = strdup("");
            const jv *rc = json_get(ms->items[i], "reasoning_content");
            char *end = strstr(content, "</think>");
            if (rc && rc->type == J_STR) free(reasoning), reasoning = strdup(rc->str);
            else if (end) {
                char *head = strndup(content, (size_t)(end - content)), *b = head, *t;
                while ((t = strstr(b, "<think>"))) b = t + 7;
                size_t n = strlen(b);
                while (n && b[n - 1] == '\n') n--;
                while (n && *b == '\n') b++, n--;
                free(reasoning), reasoning = strndup(b, n), free(head);
                char *last = end, *t2;
                while ((t2 = strstr(last + 8, "</think>"))) last = t2;
                char *after = last + 8;
                while (*after == '\n') after++;
                char *nc = strdup(after);
                free(content), content = nc;
            }
            char *r2 = trim(reasoning);
            free(reasoning);
            if (qwen4_mode)
                sb_add(o, "<|im_start|>assistant\n<think>"), sb_add(o, r2), sb_add(o, "</think>"), sb_add(o, content);
            else if ((long)i > last_user)
                sb_add(o, "<|im_start|>assistant\n<think>\n"), sb_add(o, r2), sb_add(o, "\n</think>\n\n"), sb_add(o, content);
            else
                sb_add(o, "<|im_start|>assistant\n"), sb_add(o, content);
            sb_add(o, "<|im_end|>\n"), free(r2);
        } else {
            sb_fmt(o, "<|im_start|>%s\n", role), sb_add(o, content), sb_add(o, "<|im_end|>\n");
        }
        free(content), free(tmp.p);
    }
    const jv *agp = json_get(body, "add_generation_prompt");
    if (!agp || agp->type != J_BOOL || agp->b) {
        if (qwen4_mode)
            sb_add(o, "<|im_start|>assistant\n"), sb_add(o, thinking ? "<think>" : "<think></think>");
        else
            sb_add(o, "<|im_start|>assistant\n"), sb_add(o, thinking ? "<think>\n" : "<think>\n\n</think>\n\n");
    }
    return NULL;
}

static int num_field(const jv *body, const char *k, int *v, const char **err) {
    const jv *x = json_get(body, k);
    if (!x || x->type == J_NULL) return 0;
    if (x->type != J_NUM || !isfinite(x->num) || x->num < 1 || x->num > 65536 || x->num != (double)(long)x->num)
        return *err = "max_tokens must be an integer 1..65536", -1;
    *v = (int)x->num;
    return 1;
}

static int glue_run(const jv *body, Req *r, const char **msg) {
    static __thread char m[512];
    const jv *im = json_get(body, "llb_image");
    if (!im || im->type != J_OBJ || (!json_get(im, "image") && !json_get(im, "image_b64"))) return 0;
    if (!glue_pack) return *msg = "llb_image.image needs the server's --glue-pack", 400;
    if (glue_dead) return *msg = "the glue worker is not running", 503;
    if (!glue_ready) return *msg = "Loading glue worker", 503;
    sb o = {0};
    json_dump(&o, im);
    char *line = NULL;
    size_t cap = 0;
    pthread_mutex_lock(&glue_lock);
    int ok = fprintf(glue_in, "%s\n", o.p) > 0 && !fflush(glue_in) && getline(&line, &cap, glue_out) > 0;
    pthread_mutex_unlock(&glue_lock);
    free(o.p);
    if (!ok) { free(line); glue_dead = 1; *msg = "the glue worker died"; return 503; }
    const char *err = NULL;
    jv *rep = json_parse(line, &err);
    const jv *e = rep ? json_get(rep, "error") : NULL, *img = rep ? json_get(rep, "image") : NULL;
    int st = 0;
    if (!rep || (!e && (!img || img->type != J_OBJ))) { *msg = "the glue worker replied garbage"; st = 502; }
    else if (e) { snprintf(m, sizeof m, "glue: %s", e->type == J_STR ? e->str : "refused"); *msg = m; st = 400; }
    else { sb a = {0}, b = {0}; json_dump(&a, img); json_dump(&b, rep); r->img = a.p; r->glue = b.p; }
    json_free(rep), free(line);
    return st;
}

static void req_stops_free(Req *r) {
    for (int i = 0; i < r->n_stops; i++) free(r->stops[i]), r->stops[i] = NULL;
    r->n_stops = 0;
}

static const char *parse_stops(const jv *body, Req *r) {
    const jv *st = json_get(body, "stop");
    if (!st || st->type == J_NULL) return NULL;
    if (st->type == J_STR) {
        if (*st->str) r->stops[r->n_stops++] = strdup(st->str);
        return NULL;
    }
    if (st->type != J_ARR || st->n > 16) return "stop must be a string or an array of up to 16 strings";
    for (size_t i = 0; i < st->n; i++) {
        if (!st->items[i] || st->items[i]->type != J_STR) return "stop array items must be strings";
        if (*st->items[i]->str) r->stops[r->n_stops++] = strdup(st->items[i]->str);
    }
    return NULL;
}

static const char *parse_req(const jv *body, int chat, Req *r) {
    if (!body || body->type != J_OBJ) return "request body must be a JSON object";
    const jv *x;
    if ((x = json_get(body, "n")) && !(x->type == J_NUM && x->num == 1)) return "only n=1 is supported";
    if ((x = json_get(body, "stream")) && x->type == J_BOOL) r->stream = x->b;
    if ((x = json_get(body, "stream_options")) && (x = json_get(x, "include_usage")) && x->type == J_BOOL)
        r->usage_chunk = x->b;
    if ((x = json_get(body, "return_tokens")) && x->type == J_BOOL) r->ret_tokens = x->b;
    if ((x = json_get(body, "prefix_boundary_tokens")) && x->type != J_NULL) {
        if (x->type != J_NUM || !isfinite(x->num) || x->num < 0 || x->num > 1048576 || x->num != (double)(long)x->num)
            return "prefix_boundary_tokens must be a non-negative integer";
        r->prefix_boundary_tokens = (int)x->num;
    }
    if ((x = json_get(body, "mode")) && x->type != J_NULL) {
        if (x->type != J_STR || (strcmp(x->str, "fast") && strcmp(x->str, "exact")))
            return "mode must be \"fast\" or \"exact\"";
        r->exact_req = !strcmp(x->str, "exact");
    }
    for (int i = 0; sampling_keys[i]; i++) {
        if (!strcmp(sampling_keys[i], "stop") || !strcmp(sampling_keys[i], "logit_bias") || !strcmp(sampling_keys[i], "logprobs"))
            continue;
        const jv *sv = json_get(body, sampling_keys[i]);
        if (sv && sv->type == J_NUM && !isfinite(sv->num)) return "sampling values must be finite numbers";
    }
    const char *err = NULL;
    if ((err = parse_stops(body, r))) return req_stops_free(r), err;
    r->n = chat ? chat_default_n : 16;
    const char *ks[] = {"n_predict", "max_tokens", "max_completion_tokens"};
    for (int i = 0; i < 3; i++) if (num_field(body, ks[i], &r->n, &err) < 0) return req_stops_free(r), err;
    sb p = {0};
    int thinking = think_default, agp = 1;
    const jv *kw = json_get(body, "chat_template_kwargs");
    if ((x = kw ? json_get(kw, "enable_thinking") : NULL) && x->type == J_BOOL) thinking = x->b;
    else if ((x = json_get(body, "reasoning_effort")) && x->type == J_STR && !strcmp(x->str, "none")) thinking = 0;
    if ((x = json_get(body, "add_generation_prompt")) && x->type == J_BOOL) agp = x->b;
    if ((err = st_request(body, chat, thinking, agp, structured_on, &r->st))) return req_stops_free(r), err;
    if (chat && r->st.prompt) {
        r->chat = 1, r->special = 1;
        sb_add(&p, r->st.prompt);
    } else if (chat) {
        r->chat = 1, r->special = 1;
        if ((err = render_chat(body, &p, r))) return free(p.p), req_stops_free(r), err;
        if (mm_check_engine(&r->media, &mmc, &r->mme)) return free(p.p), req_stops_free(r), r->status = r->mme.status, r->mme.msg;
    } else {
        x = json_get(body, "prompt");
        if (x && x->type == J_ARR && x->n >= 1 && x->items[0]->type == J_NUM) {
            sb ib = {0};
            for (size_t i = 0; i < x->n; i++) {
                if (x->items[i]->type != J_NUM || x->items[i]->num < 0 || x->items[i]->num >= 248320)
                    return free(ib.p), req_stops_free(r), "prompt ids must be integers in [0, 248320)";
                sb_fmt(&ib, i ? ",%d" : "%d", (int)x->items[i]->num);
            }
            r->ids = ib.p, r->prompt = strdup(ib.p);
            return NULL;
        }
        if (x && x->type == J_ARR && x->n == 1) x = x->items[0];
        if (!x || x->type != J_STR) return req_stops_free(r), "prompt must be a string (or a one-element array of strings)";
        if (!*x->str) return req_stops_free(r), "prompt must not be empty";
        sb_add(&p, x->str);
    }
    r->prompt = p.p;
    return NULL;
}

static char *engine_line(const jv *body, const Req *r, int bank) {
    sb o = {0};
    sb_add(&o, "{\"mode\":\"generate\",");
    if (r->ids) sb_fmt(&o, "\"prompt_ids\":[%s]", r->ids);
    else sb_add(&o, "\"prompt\":"), json_quote(&o, r->prompt);
    sb_fmt(&o, ",\"n\":%d", r->n);
    if (n_banks > 1) sb_fmt(&o, ",\"bank\":%d", bank);
    if (r->special) sb_add(&o, ",\"special\":true");
    if (r->exact_req) sb_add(&o, ",\"tier\":\"exact\"");
    if (r->prefix_boundary_tokens > 0) sb_fmt(&o, ",\"prefix_boundary_tokens\":%d", r->prefix_boundary_tokens);
    if (r->st.gbnf) sb_add(&o, ",\"grammar\":"), json_quote(&o, r->st.gbnf);
    if (r->media.n) {
        sb_add(&o, ",\"media\":[");
        for (size_t i = 0; i < r->media.n; i++) {
            const mm_item *m = &r->media.v[i];
            sb_fmt(&o, "%s{\"kind\":\"%s\",\"path\":", i ? "," : "", m->kind == MM_IMAGE ? "image" : "audio");
            json_quote(&o, r->paths && r->paths[i] ? r->paths[i] : "");
            sb_fmt(&o, ",\"mime\":\"%s\",\"bytes\":%zu,\"sha256\":\"%s\"", m->mime, m->n, m->sha256);
            if (m->kind == MM_IMAGE) sb_fmt(&o, ",\"w\":%u,\"h\":%u,\"detail\":\"%s\"", m->w, m->h, m->detail);
            sb_addc(&o, '}');
        }
        sb_addc(&o, ']');
    }
    const jv *x;
    if (r->vis) sb_add(&o, ",\"images\":"), sb_add(&o, r->vis);
    if (r->img) sb_add(&o, ",\"image\":"), sb_add(&o, r->img);
    else if ((x = json_get(body, "llb_image"))) sb_add(&o, ",\"image\":"), json_dump(&o, x);
    if ((x = json_get(body, "llb_readout"))) sb_add(&o, ",\"readout\":"), json_dump(&o, x);
    int any = 0;
    for (int i = 0; sampling_keys[i]; i++) {
        const jv *v = json_get(body, sampling_keys[i]);
        if (!v) continue;
        sb_add(&o, any++ ? "," : ",\"sampling\":{");
        json_quote(&o, sampling_keys[i]), sb_addc(&o, ':'), json_dump(&o, v);
    }
    if (any) sb_addc(&o, '}');
    sb_addc(&o, '}');
    return o.p;
}

typedef struct {
    Conn *c;
    const Req *r;
    char id[48];
    time_t created;
    int nchunks, stopped, ncalls, n_eog, sig_sent, ink_state;
    int gemma4_ch, gemma4_hdr_n, gemma4_tag_n;
    char gemma4_hdr[32], gemma4_tag[16];
    double t_eog;
    sb text, hold, content, reasoning, calls;
    LlbTcParser *tp;
} Gen;

static void chunk_head(Gen *g, sb *o) {
    sb_fmt(o, "{\"id\":\"%s\",\"object\":\"%s\",\"created\":%ld,\"model\":", g->id,
        g->r->chat ? "chat.completion.chunk" : "text_completion", (long)g->created);
    json_quote(o, alias);
    sb_add(o, ",\"system_fingerprint\":\"llb-sys1\",\"choices\":[");
}

static void stream_piece(Gen *g, const char *piece) {
    if (!piece || !*piece) return;
    sb o = {0};
    chunk_head(g, &o);
    if (g->r->chat) {
        sb_add(&o, "{\"index\":0,\"delta\":{");
        if (!g->nchunks) sb_add(&o, "\"role\":\"assistant\",");
        sb_add(&o, "\"content\":"), json_quote(&o, piece);
        sb_add(&o, "},\"logprobs\":null,\"finish_reason\":null}]}");
    } else {
        sb_add(&o, "{\"index\":0,\"text\":"), json_quote(&o, piece);
        sb_add(&o, ",\"logprobs\":null,\"finish_reason\":null}]}");
    }
    sse(g->c, o.p);
    g->nchunks++;
    free(o.p);
}

static void stream_reasoning_piece(Gen *g, const char *piece) {
    if (!piece || !*piece || !g->r->chat) return;
    sb o = {0};
    chunk_head(g, &o);
    sb_add(&o, "{\"index\":0,\"delta\":{");
    if (!g->nchunks) sb_add(&o, "\"role\":\"assistant\",");
    sb_add(&o, "\"reasoning_content\":"), json_quote(&o, piece);
    sb_add(&o, "},\"logprobs\":null,\"finish_reason\":null}]}");
    sse(g->c, o.p);
    g->nchunks++;
    free(o.p);
}

static void usage_timings(sb *o, int pn, int gn, double t0, double t1, double t2) {
    double pm = (t1 - t0) * 1000, gm = (t2 - t1) * 1000;
    sb_fmt(o, "\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d},", pn, gn, pn + gn);
    sb_fmt(o,
        "\"timings\":{\"prompt_n\":%d,\"prompt_ms\":%.3f,\"prompt_per_token_ms\":%.3f,\"prompt_per_second\":%.3f,"
        "\"predicted_n\":%d,\"predicted_ms\":%.3f,\"predicted_per_token_ms\":%.3f,\"predicted_per_second\":%.3f",
        pn, pm, pn ? pm / pn : 0, pm > 0 ? pn * 1000 / pm : 0, gn, gm, gn > 1 ? gm / (gn - 1) : 0,
        gn > 1 && gm > 0 ? (gn - 1) * 1000 / gm : 0);
    if (inkling_mode) {
        pthread_mutex_lock(&tel_lock);
        int de = tel.dspark_enabled, dt = tel.dspark_tree;
        double da = tel.dspark_alpha, ar = tel.spec_accept_rate;
        long dacc = tel.dspark_accepted, ddr = tel.dspark_drafted;
        pthread_mutex_unlock(&tel_lock);
        sb_fmt(o,
            ",\"dspark_enabled\":%s,\"dspark_tree\":%s,\"dspark_alpha\":%.3f,"
            "\"dspark_accept_rate\":%.4f,\"dspark_accepted\":%ld,\"dspark_drafted\":%ld",
            de ? "true" : "false", dt ? "true" : "false", da, ar, dacc, ddr);
    }
    sb_addc(o, '}');
}

static void record_gen_telemetry(int pn, int gn, double t0, double t1, double t2, const jv *fin, int exact_req) {
    double pm = (t1 - t0) * 1000.0, gm = (t2 - t1) * 1000.0;
    const jv *ct = fin ? json_get(fin, "cached_tokens") : NULL;
    const jv *da = fin ? json_get(fin, "dspark_alpha") : NULL;
    const jv *dd = fin ? json_get(fin, "dspark_drafted") : NULL;
    const jv *dac = fin ? json_get(fin, "dspark_accepted") : NULL;
    const jv *sar = fin ? json_get(fin, "spec_accept_rate") : NULL;
    int cached = (ct && ct->type == J_NUM) ? (int)ct->num : 0;
    pthread_mutex_lock(&tel_lock);
    tel.ttft_ms = pm > 0 ? pm : 0.0;
    if (pm > 0 && pn > 0) tel.prompt_tok_per_sec = pn * 1000.0 / pm;
    if (gn > 1 && gm > 0) tel.tok_per_sec = (gn - 1) * 1000.0 / gm;
    else if (gn == 1 && pm > 0) tel.tok_per_sec = 1000.0 / pm;
    tel.kv_used = pn + gn;
    tel.last_exact = !req_is_fast(exact_req);
    if (cached > 0) tel.pfx_hits++; else tel.pfx_misses++;
    if (da && da->type == J_NUM && isfinite(da->num) && da->num >= 0.0) tel.dspark_alpha = da->num;
    if (dd && dd->type == J_NUM && isfinite(dd->num) && dd->num >= 0.0) tel.dspark_drafted = (long)dd->num;
    if (dac && dac->type == J_NUM && isfinite(dac->num) && dac->num >= 0.0) tel.dspark_accepted = (long)dac->num;
    if (sar && sar->type == J_NUM && isfinite(sar->num) && sar->num >= 0.0) tel.spec_accept_rate = sar->num;
    else if (tel.dspark_drafted > 0) tel.spec_accept_rate = (double)tel.dspark_accepted / (double)tel.dspark_drafted;
    pthread_mutex_unlock(&tel_lock);
}

static void int_array_n(sb *o, const jv *a, size_t lim) {
    sb_addc(o, '[');
    for (size_t i = 0; a && i < a->n && i < lim; i++) sb_fmt(o, i ? ",%s" : "%s", a->items[i]->raw);
    sb_addc(o, ']');
}

static void stream_delta(Gen *g, const char *inner) {
    sb o = {0};
    chunk_head(g, &o);
    sb_add(&o, "{\"index\":0,\"delta\":{");
    if (!g->nchunks) sb_add(&o, "\"role\":\"assistant\",");
    sb_add(&o, inner), sb_add(&o, "},\"logprobs\":null,\"finish_reason\":null}]}");
    sse(g->c, o.p);
    g->nchunks++;
    free(o.p);
}

static void st_events(Gen *g) {
    LlbTcEvent ev;
    while (llb_tcp_next(g->tp, &ev)) {
        sb d = {0};
        if ((ev.type == LLB_TCE_CONTENT || ev.type == LLB_TCE_REASONING) && ev.len) {
            int rs = ev.type == LLB_TCE_REASONING;
            sb_addn(rs ? &g->reasoning : &g->content, ev.text, (size_t)ev.len);
            sb_add(&d, rs ? "\"reasoning_content\":" : "\"content\":"), json_quote(&d, ev.text);
        } else if (ev.type == LLB_TCE_TOOL_CALL) {
            sb call = {0};
            sb_fmt(&call, "{\"id\":\"call_%s_%d\",\"type\":\"function\",\"function\":{\"name\":", g->id, ev.index);
            json_quote(&call, ev.name), sb_add(&call, ",\"arguments\":"), json_quote(&call, ev.args), sb_add(&call, "}}");
            if (g->ncalls++) sb_addc(&g->calls, ',');
            sb_add(&g->calls, call.p);
            sb_fmt(&d, "\"tool_calls\":[{\"index\":%d,", ev.index), sb_add(&d, call.p + 1), sb_addc(&d, ']');
            free(call.p);
        } else if (ev.type == LLB_TCE_ERROR) logf_("#%ld tool-call parse: %s", g->c->id, ev.text);
        if (d.p && g->r->stream) stream_delta(g, d.p);
        free(d.p);
    }
}

static void emit_piece(Gen *g, const char *piece, size_t n) {
    if (!n) return;
    char *tmp = strndup(piece, n);
    if (g->r->st.on) {
        if (g->tp) llb_tcp_feed(g->tp, tmp, (int)n), st_events(g);
        else { sb_addn(&g->content, tmp, n); if (g->r->stream && !g->c->cancelled) stream_piece(g, tmp); }
    } else {
        sb_addn(&g->text, tmp, n);
        if (g->r->stream && !g->c->cancelled) stream_piece(g, tmp);
    }
    free(tmp);
}

// Streaming-safe stop-string filter: holds back partial stop prefixes, truncates on match, and signals SIGUSR1 on CUDA.
static void feed_with_stops(Slot *s, Gen *g, const char *piece) {
    if (!piece || !*piece || g->stopped) return;
    if (!g->r->n_stops) { emit_piece(g, piece, strlen(piece)); return; }
    sb_add(&g->hold, piece);
    const char *buf = g->hold.p ? g->hold.p : "";
    size_t blen = g->hold.n, best_pos = (size_t)-1;
    for (int i = 0; i < g->r->n_stops; i++) {
        const char *m = strstr(buf, g->r->stops[i]);
        if (m && (size_t)(m - buf) < best_pos) best_pos = (size_t)(m - buf);
    }
    if (best_pos != (size_t)-1) {
        emit_piece(g, buf, best_pos);
        g->hold.n = 0;
        if (g->hold.p) g->hold.p[0] = 0;
        g->stopped = 1, g->t_eog = now(), g->n_eog = g->c->gen_n;
#if defined(__linux__)
        if (s && s->has_sigusr1 && s->pid > 0 && !g->sig_sent) kill(s->pid, SIGUSR1), g->sig_sent = 1;
#else
        (void)s;
#endif
        return;
    }
    size_t keep = 0;
    for (int i = 0; i < g->r->n_stops; i++) {
        const char *st = g->r->stops[i];
        size_t sl = strlen(st), maxk = sl - 1 < blen ? sl - 1 : blen;
        for (size_t k = maxk; k > keep; k--) {
            if (!memcmp(buf + blen - k, st, k)) { keep = k; break; }
        }
    }
    if (blen > keep) {
        emit_piece(g, buf, blen - keep);
        memmove(g->hold.p, g->hold.p + (blen - keep), keep);
        g->hold.n = keep;
        g->hold.p[keep] = 0;
    }
}

static void flush_stops_hold(Gen *g) {
    if (!g->stopped && g->hold.n) {
        emit_piece(g, g->hold.p, g->hold.n);
        g->hold.n = 0, g->hold.p[0] = 0;
    }
}

static void gen_headers(const Req *r, char *hdr, size_t cap) {
    const char *m = req_is_fast(r->exact_req) ? "fast" : "exact";
    snprintf(hdr, cap, "X-LLB-Sampler: w1-sampler\r\nX-LLB-Prefill: %s\r\nX-LLB-Mode: %s\r\n%s%s",
             m, m, dspark_header_str(r->exact_req), r->st.gbnf ? "X-LLB-Tool-Grammar: on\r\n" : "");
}

static void st_finish(Gen *g, const jv *fin, double t0, double t1, double t2) {
    Conn *c = g->c;
    const Req *r = g->r;
    const jv *pids = json_get(fin, "prompt_ids"), *ids = json_get(fin, "ids");
    int pn = pids ? (int)pids->n : 0, gn = g->stopped ? g->n_eog : c->gen_n;
    c->prompt_n = pn;
    flush_stops_hold(g);
    if (g->tp) llb_tcp_finish(g->tp), st_events(g);
    record_gen_telemetry(pn, gn, t0, t1, t2, fin, r->exact_req);
    const char *fr = g->ncalls ? "tool_calls" : g->stopped ? "stop" : "length";
    sb o = {0};
    if (r->stream) {
        chunk_head(g, &o);
        if (r->chat) sb_fmt(&o, "{\"index\":0,\"delta\":{},\"logprobs\":null,\"finish_reason\":\"%s\"}],", fr);
        else sb_fmt(&o, "{\"index\":0,\"text\":\"\",\"logprobs\":null,\"finish_reason\":\"%s\"}],", fr);
        usage_timings(&o, pn, gn, t0, t1, t2);
        sb_addc(&o, '}'), sse(c, o.p);
        if (r->usage_chunk) {
            sb u = {0};
            chunk_head(g, &u);
            sb_fmt(&u, "],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}", pn, gn, pn + gn);
            sse(c, u.p);
            free(u.p);
        }
        sse(c, "[DONE]");
    } else {
        sb_fmt(&o, "{\"id\":\"%s\",\"object\":\"%s\",\"created\":%ld,\"model\":", g->id,
            r->chat ? "chat.completion" : "text_completion", (long)g->created);
        json_quote(&o, alias);
        sb_add(&o, ",\"system_fingerprint\":\"llb-sys1\",\"choices\":[{\"index\":0,");
        if (r->chat) {
            sb_add(&o, "\"message\":{\"role\":\"assistant\",\"content\":");
            if (g->ncalls && !g->content.n) sb_add(&o, "null");
            else json_quote(&o, g->content.p ? g->content.p : "");
            if (g->reasoning.n) sb_add(&o, ",\"reasoning_content\":"), json_quote(&o, g->reasoning.p);
            if (g->ncalls) sb_add(&o, ",\"tool_calls\":["), sb_add(&o, g->calls.p), sb_addc(&o, ']');
            sb_add(&o, "},");
        } else {
            sb_add(&o, "\"text\":"), json_quote(&o, g->content.p ? g->content.p : ""), sb_addc(&o, ',');
        }
        sb_fmt(&o, "\"logprobs\":null,\"finish_reason\":\"%s\"}],", fr);
        usage_timings(&o, pn, gn, t0, t1, t2);
        if (r->ret_tokens) {
            sb_add(&o, ",\"llb\":{\"prompt_ids\":"), int_array_n(&o, pids, (size_t)-1);
            sb_add(&o, ",\"ids\":"), int_array_n(&o, ids, (size_t)gn), sb_addc(&o, '}');
        }
        sb_addc(&o, '}');
        char xh[192];
        gen_headers(r, xh, sizeof xh);
        respond(c, 200, "application/json; charset=utf-8", o.p, xh);
    }
    free(o.p);
}

static void gen_free(Gen *g) {
    free(g->text.p), free(g->hold.p), free(g->content.p), free(g->reasoning.p), free(g->calls.p);
    if (g->tp) llb_tcp_free(g->tp);
}

static size_t gemma4_tail_prefix_len(const char *p, size_t plen, const char *tag, size_t tlen) {
    size_t maxk = (tlen - 1u < plen) ? (tlen - 1u) : plen;
    for (size_t k = maxk; k > 0u; k--) {
        if (!memcmp(p + plen - k, tag, k)) return k;
    }
    return 0u;
}

static void gemma4_emit_reasoning(Gen *g, const char *p, size_t n) {
    if (!p || !n) return;
    sb_addn(&g->reasoning, p, n);
    if (g->r->stream && !g->c->cancelled) {
        char *seg = strndup(p, n);
        if (seg) {
            stream_reasoning_piece(g, seg);
            free(seg);
        }
    }
}

static void gemma4_flush_tag(Slot *s, Gen *g) {
    if (g->gemma4_tag_n <= 0) return;
    g->gemma4_tag[g->gemma4_tag_n] = 0;
    if (g->gemma4_ch == 2) gemma4_emit_reasoning(g, g->gemma4_tag, (size_t)g->gemma4_tag_n);
    else feed_with_stops(s, g, g->gemma4_tag);
    g->gemma4_tag_n = 0;
    g->gemma4_tag[0] = 0;
}

static void gemma4_flush(Slot *s, Gen *g) {
    gemma4_flush_tag(s, g);
    if (g->gemma4_ch == 1 && g->gemma4_hdr_n > 0) {
        g->gemma4_hdr[g->gemma4_hdr_n] = 0;
        feed_with_stops(s, g, g->gemma4_hdr);
        g->gemma4_hdr_n = 0;
        g->gemma4_hdr[0] = 0;
        g->gemma4_ch = 0;
    }
}

// Gemma-4 streaming-safe channel parser: splits `<|channel>thought\n...<channel|>` across arbitrary token boundaries.
static void gemma4_feed_token(Slot *s, Gen *g, int id, const char *piece) {
    if (id == 100) { // <|channel>
        gemma4_flush_tag(s, g);
        g->gemma4_ch = 1;
        g->gemma4_hdr_n = 0;
        g->gemma4_hdr[0] = 0;
        return;
    }
    if (id == 101) { // <channel|>
        gemma4_flush_tag(s, g);
        g->gemma4_ch = 0;
        g->gemma4_hdr_n = 0;
        g->gemma4_hdr[0] = 0;
        return;
    }
    if (id == 105) return; // <|turn>
    const char *in = piece ? piece : "";
    size_t in_len = strlen(in);
    if (in_len == 0u && g->gemma4_tag_n == 0) return;

    char *work = NULL;
    const char *p = in;
    if (g->gemma4_tag_n > 0) {
        size_t tlen = (size_t)g->gemma4_tag_n;
        work = malloc(tlen + in_len + 1u);
        if (!work) {
            gemma4_flush_tag(s, g);
        } else {
            memcpy(work, g->gemma4_tag, tlen);
            if (in_len > 0u) memcpy(work + tlen, in, in_len);
            work[tlen + in_len] = 0;
            g->gemma4_tag_n = 0;
            g->gemma4_tag[0] = 0;
            p = work;
        }
    }

    while (*p && !g->stopped) {
        if (g->gemma4_ch == 0) {
            const char *m = strstr(p, "<|channel>");
            if (m) {
                if (m > p) {
                    char *seg = strndup(p, (size_t)(m - p));
                    if (seg) { feed_with_stops(s, g, seg); free(seg); }
                }
                g->gemma4_ch = 1;
                g->gemma4_hdr_n = 0;
                g->gemma4_hdr[0] = 0;
                p = m + 10;
            } else {
                size_t plen = strlen(p);
                size_t keep = gemma4_tail_prefix_len(p, plen, "<|channel>", 10u);
                if (plen > keep) {
                    char *seg = strndup(p, plen - keep);
                    if (seg) { feed_with_stops(s, g, seg); free(seg); }
                }
                if (keep > 0u && keep < sizeof g->gemma4_tag) {
                    memcpy(g->gemma4_tag, p + (plen - keep), keep);
                    g->gemma4_tag_n = (int)keep;
                    g->gemma4_tag[keep] = 0;
                }
                break;
            }
        } else if (g->gemma4_ch == 1) {
            const char *nl = strchr(p, '\n');
            if (nl) {
                size_t seg_n = (size_t)(nl - p);
                size_t avail = (sizeof g->gemma4_hdr - 1u) - (size_t)g->gemma4_hdr_n;
                if (seg_n > avail) seg_n = avail;
                if (seg_n > 0u) {
                    memcpy(g->gemma4_hdr + g->gemma4_hdr_n, p, seg_n);
                    g->gemma4_hdr_n += (int)seg_n;
                    g->gemma4_hdr[g->gemma4_hdr_n] = 0;
                }
                const char *ec = strstr(g->gemma4_hdr, "<channel|>");
                if (ec) {
                    const char *after_ec = ec + 10;
                    g->gemma4_ch = 0;
                    if (*after_ec) feed_with_stops(s, g, after_ec);
                    g->gemma4_hdr_n = 0;
                    g->gemma4_hdr[0] = 0;
                    p = nl; // keep '\n' as normal content after abrupt <channel|>
                } else {
                    g->gemma4_ch = !strcmp(g->gemma4_hdr, "thought") ? 2 : 0;
                    g->gemma4_hdr_n = 0;
                    g->gemma4_hdr[0] = 0;
                    p = nl + 1;
                }
            } else {
                size_t plen = strlen(p);
                size_t avail = (sizeof g->gemma4_hdr - 1u) - (size_t)g->gemma4_hdr_n;
                if (plen > avail) {
                    if (g->gemma4_hdr_n > 0) feed_with_stops(s, g, g->gemma4_hdr);
                    g->gemma4_ch = 0;
                    g->gemma4_hdr_n = 0;
                    g->gemma4_hdr[0] = 0;
                    // Re-process p in content state so any embedded <|channel> is still parsed
                    continue;
                }
                memcpy(g->gemma4_hdr + g->gemma4_hdr_n, p, plen);
                g->gemma4_hdr_n += (int)plen;
                g->gemma4_hdr[g->gemma4_hdr_n] = 0;
                const char *ec = strstr(g->gemma4_hdr, "<channel|>");
                if (ec) {
                    char tail[32];
                    snprintf(tail, sizeof tail, "%s", ec + 10);
                    g->gemma4_ch = 0;
                    g->gemma4_hdr_n = 0;
                    g->gemma4_hdr[0] = 0;
                    if (tail[0]) {
                        gemma4_feed_token(s, g, -1, tail);
                    }
                }
                break;
            }
        } else {
            const char *ec = strstr(p, "<channel|>");
            if (ec) {
                if (ec > p) gemma4_emit_reasoning(g, p, (size_t)(ec - p));
                g->gemma4_ch = 0;
                p = ec + 10;
            } else {
                size_t plen = strlen(p);
                size_t keep = gemma4_tail_prefix_len(p, plen, "<channel|>", 10u);
                if (plen > keep) gemma4_emit_reasoning(g, p, plen - keep);
                if (keep > 0u && keep < sizeof g->gemma4_tag) {
                    memcpy(g->gemma4_tag, p + (plen - keep), keep);
                    g->gemma4_tag_n = (int)keep;
                    g->gemma4_tag[keep] = 0;
                }
                break;
            }
        }
    }
    free(work);
}

static void run_generate(Slot *s, int bank, Conn *c, const jv *body, const Req *r) {
    Gen g = {.c = c, .r = r, .created = time(NULL), .ink_state = (inkling_mode && r->chat) ? r->ink_init_thinking : 0};
    snprintf(g.id, sizeof g.id, "%s-%lx%04lx", r->chat ? "chatcmpl" : "cmpl", (long)g.created, c->id & 0xffff);
    char *line = engine_line(body, r, bank);
    double t0 = now(), t1 = 0;
    fputs(line, s->in), fputc('\n', s->in), free(line);
    if (fflush(s->in)) { s->dead = 1; err_reply(c, 503, "unavailable_error", "engine is not running"); return; }
    if (r->st.on && r->chat) g.tp = llb_tcp_new(r->st.tools_json), llb_tcp_set_reasoning(g.tp, r->st.reasoning);
    if (r->stream) sse_open(c, r->exact_req, r->st.gbnf != NULL);
    char *l = NULL;
    size_t cap = 0;
    jv *fin = NULL;
    for (;;) {
        if (c->broken || !wait_engine_line(s, c->fd)) {
            c->cancelled = 1, c->broken = 1;
            free(l), gen_free(&g);
            slot_cancel(s);
            return;
        }
        if (getline(&l, &cap, s->out) <= 0) {
            s->dead = 1;
            if (!r->stream) err_reply(c, 503, "unavailable_error", "engine exited");
            else { sb o = {0}; err_json(&o, 503, "unavailable_error", "engine exited"); sse(c, o.p), sse(c, "[DONE]"), free(o.p); }
            free(l), gen_free(&g);
            return;
        }
        s->t_last = now();
        const char *err = NULL;
        jv *v = json_parse(l, &err);
        if (!v || v->type != J_OBJ) { logf_("engine: unparsable line: %s", l); json_free(v); continue; }
        const jv *tk = json_get(v, "token"), *e = json_get(v, "error");
        if (tk) {
            if (!t1) t1 = now();
            if (!g.stopped) {
                c->gen_n++;
                int id = (int)tk->num;
                const jv *tx = json_get(v, "text");
                const char *piece = tx && tx->type == J_STR ? tx->str : "";
                int is_eog = inkling_mode ? (id == 200006 || id == 199999)
                           : gemma4_mode  ? (id == 106 || id == 1)
                                          : (id == ST_EOG_A || id == ST_EOG_B);
                if (is_eog) {
                    if (gemma4_mode && r->chat) gemma4_flush(s, &g);
                    g.stopped = 1, g.t_eog = now(), g.n_eog = r->st.on ? c->gen_n : c->gen_n - 1;
#if defined(__linux__)
                    if (s->has_sigusr1 && s->pid > 0 && !g.sig_sent) kill(s->pid, SIGUSR1), g.sig_sent = 1;
#endif
                } else if (gemma4_mode && r->chat) {
                    gemma4_feed_token(s, &g, id, piece);
                } else if (inkling_mode && r->chat &&
                           (id == 200000 || id == 200001 || id == 200002 || id == 200003 ||
                            id == 200004 || id == 200008 || id == 200010 || id == 200028)) {
                    // Inkling 2 Mini structural control tokens: switch channel cleanly without leaking raw tags.
                    if (id == 200008) g.ink_state = 1;
                    else if (id == 200004 || id == 200010) g.ink_state = 0;
                } else if (inkling_mode && r->chat && g.ink_state == 1) {
                    if (*piece) {
                        sb_add(&g.reasoning, piece);
                        if (r->stream && !c->cancelled) stream_reasoning_piece(&g, piece);
                    }
                } else {
                    feed_with_stops(s, &g, piece);
                }
            }
            json_free(v);
            continue;
        }
        if (e) {
            const char *m = e->type == J_STR ? e->str : "engine refused the request";
            if (r->stream) { sb o = {0}; err_json(&o, 400, "invalid_request_error", m); sse(c, o.p), sse(c, "[DONE]"), free(o.p); }
            else err_reply(c, 400, "invalid_request_error", m);
            json_free(v), free(l), gen_free(&g);
            return;
        }
        fin = v;
        break;
    }
    free(l);
    double t2 = now();
    if (!t1) t1 = t2;
    if (engine_grammar_req && r->st.gbnf) {
        const jv *gm = json_get(fin, "grammar");
        if (!gm || gm->type != J_STR || strcmp(gm->str, "on")) {
            const char *m = "the engine did not apply the tool grammar";
            if (r->stream) { sb o = {0}; err_json(&o, 502, "server_error", m); sse(c, o.p), sse(c, "[DONE]"), free(o.p); }
            else err_reply(c, 502, "server_error", m);
            gen_free(&g), json_free(fin);
            return;
        }
    }
    if (gemma4_mode && r->chat && !g.stopped) gemma4_flush(s, &g);
    if (r->st.on) {
        st_finish(&g, fin, t0, t1, g.stopped ? g.t_eog : t2);
        gen_free(&g), json_free(fin);
        return;
    }
    flush_stops_hold(&g);
    const jv *pids = json_get(fin, "prompt_ids"), *ids = json_get(fin, "ids"), *txt = json_get(fin, "text"), *fj = json_get(fin, "finish");
    int pn = pids ? (int)pids->n : 0, gn = ids ? (int)ids->n : 0;
    c->prompt_n = pn;
    const char *full = txt && txt->type == J_STR ? txt->str : "";
    const char *fr = (fj && fj->type == J_STR) ? fj->str : "length";
    if ((inkling_mode || gemma4_mode) && r->chat) {
        full = g.text.p ? g.text.p : "";
        if (g.stopped) gn = g.n_eog, t2 = g.t_eog, fr = "stop";
    } else if (!g.stopped && !r->n_stops) {
        size_t have = g.text.p ? g.text.n : 0;
        if (r->stream && strlen(full) > have && !strncmp(full, g.text.p ? g.text.p : "", have))
            stream_piece(&g, full + have);
    } else if (g.stopped) {
        full = g.text.p ? g.text.p : "", gn = g.n_eog, t2 = g.t_eog, fr = "stop";
    } else if (r->n_stops) {
        full = g.text.p ? g.text.p : "";
    }
    record_gen_telemetry(pn, gn, t0, t1, t2, fin, r->exact_req);
    sb o = {0};
    if (r->stream) {
        chunk_head(&g, &o);
        if (r->chat) sb_fmt(&o, "{\"index\":0,\"delta\":{},\"logprobs\":null,\"finish_reason\":\"%s\"}],", fr);
        else sb_fmt(&o, "{\"index\":0,\"text\":\"\",\"logprobs\":null,\"finish_reason\":\"%s\"}],", fr);
        usage_timings(&o, pn, gn, t0, t1, t2);
        sb_addc(&o, '}'), sse(c, o.p);
        if (r->usage_chunk) {
            sb u = {0};
            chunk_head(&g, &u);
            sb_fmt(&u, "],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,\"total_tokens\":%d}}", pn, gn, pn + gn);
            sse(c, u.p);
            free(u.p);
        }
        sse(c, "[DONE]");
    } else {
        sb_fmt(&o, "{\"id\":\"%s\",\"object\":\"%s\",\"created\":%ld,\"model\":", g.id,
            r->chat ? "chat.completion" : "text_completion", (long)g.created);
        json_quote(&o, alias);
        sb_add(&o, ",\"system_fingerprint\":\"llb-sys1\",\"choices\":[{\"index\":0,");
        if (r->chat) {
            sb_add(&o, "\"message\":{\"role\":\"assistant\",\"content\":"), json_quote(&o, full);
            if (g.reasoning.n) sb_add(&o, ",\"reasoning_content\":"), json_quote(&o, g.reasoning.p);
            sb_add(&o, "},");
        } else sb_add(&o, "\"text\":"), json_quote(&o, full), sb_addc(&o, ',');
        sb_fmt(&o, "\"logprobs\":null,\"finish_reason\":\"%s\"}],", fr);
        usage_timings(&o, pn, gn, t0, t1, t2);
        const jv *ro = json_get(fin, "readout");
        if (r->ret_tokens || ro || r->glue) {
            sb_add(&o, ",\"llb\":{");
            if (r->ret_tokens)
                sb_add(&o, "\"prompt_ids\":"), int_array_n(&o, pids, (size_t)-1), sb_add(&o, ",\"ids\":"), int_array_n(&o, ids, (size_t)gn);
            if (ro) sb_add(&o, r->ret_tokens ? ",\"readout\":" : "\"readout\":"), json_dump(&o, ro);
            if (r->glue) sb_add(&o, r->ret_tokens || ro ? ",\"glue\":" : "\"glue\":"), sb_add(&o, r->glue);
            sb_addc(&o, '}');
        }
        sb_addc(&o, '}');
        char xh[192];
        gen_headers(r, xh, sizeof xh);
        respond(c, 200, "application/json; charset=utf-8", o.p, xh);
    }
    free(o.p), gen_free(&g), json_free(fin);
}

// ---- Multimodal staging + Resident CUDA Vision attach -----------------------
static const char *media_stage(Req *r) {
    if (mm_fetch_all(&r->media, &mmc, &r->mme)) return r->status = r->mme.status, r->mme.msg;
    const char *td = getenv("TMPDIR");
    char dir[512];
    snprintf(dir, sizeof dir, "%s/llb-serve-mm", td && *td ? td : "/tmp");
    mkdir(dir, 0700);
    r->paths = calloc(r->media.n, sizeof *r->paths);
    for (size_t i = 0; i < r->media.n; i++) {
        const mm_item *m = &r->media.v[i];
        const char *ext = strchr(m->mime, '/') ? strchr(m->mime, '/') + 1 : "bin";
        if (asprintf(&r->paths[i], "%s/%s-%ld.%s", dir, m->sha256, (long)++mm_seq, ext) < 0)
            return r->paths[i] = NULL, "out of memory";
        int fd = open(r->paths[i], O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
        size_t k = 0;
        while (fd >= 0 && k < m->n) {
            ssize_t w = write(fd, m->bytes + k, m->n - k);
            if (w <= 0) break;
            k += (size_t)w;
        }
        if (fd < 0 || close(fd) || k != m->n) return r->status = 503, "cannot stage the media in TMPDIR";
    }
    return NULL;
}

static void rm_rf_dir(const char *path) {
    if (!path || !*path) return;
    DIR *d = opendir(path);
    if (!d) { unlink(path); return; }
    struct dirent *e;
    while ((e = readdir(d)) != NULL) {
        if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, "..")) continue;
        char *sub = NULL;
        if (asprintf(&sub, "%s/%s", path, e->d_name) < 0 || !sub) continue;
        struct stat st;
        if (lstat(sub, &st) == 0 && S_ISDIR(st.st_mode)) rm_rf_dir(sub);
        else unlink(sub);
        free(sub);
    }
    closedir(d), rmdir(path);
}

static void media_done(Req *r) {
    if (r->visdir) rm_rf_dir(r->visdir), free(r->visdir), r->visdir = NULL;
    free(r->vis), r->vis = NULL;
    for (size_t i = 0; r->paths && i < r->media.n; i++)
        if (r->paths[i]) unlink(r->paths[i]), free(r->paths[i]);
    free(r->paths), r->paths = NULL;
    req_stops_free(r);
    mm_list_free(&r->media);
}

static int ear_attach(Req *r, const char **msg) {
    static __thread char m[512];
    if (!ear_dir || !r->media.audio) return 0;
    size_t na = 0;
    char **tx = calloc(r->media.n, sizeof *tx);
    int st = 0;
    for (size_t i = 0; i < r->media.n && !st; i++) {
        const mm_item *it = &r->media.v[i];
        if (it->kind != MM_AUDIO) continue;
        const char *err = NULL;
        jv *h = ear_call(r->paths[i], it->sha256, 0, &err, &st);
        const jv *ok = h ? json_get(h, "ok") : NULL, *t = h ? json_get(h, "text") : NULL;
        if (ok && ok->type == J_BOOL && ok->b && t && t->type == J_STR) tx[na++] = strdup(t->str), st = 0;
        else if (h) {
            const jv *s = json_get(h, "status"), *e = json_get(h, "error");
            st = s && s->type == J_NUM ? (int)s->num : 502;
            snprintf(m, sizeof m, "ear: %s", e && e->type == J_STR ? e->str : "transcription failed");
            *msg = m;
        } else *msg = err;
        json_free(h);
    }
    if (!st) {
        sb o = {0};
        if (mm_replace_audio(r->prompt, (const char *const *)tx, na, &o, &r->mme)) st = r->mme.status, *msg = r->mme.msg, free(o.p);
        else free(r->prompt), r->prompt = o.p;
    }
    for (size_t i = 0; i < na; i++) free(tx[i]);
    free(tx);
    if (st) return st;
    size_t k = 0;
    for (size_t i = 0; i < r->media.n; i++) {
        if (r->media.v[i].kind == MM_AUDIO) {
            if (r->paths[i]) unlink(r->paths[i]), free(r->paths[i]);
            free(r->media.v[i].bytes), free(r->media.v[i].url);
            continue;
        }
        r->media.v[k] = r->media.v[i], r->paths[k] = r->paths[i], k++;
    }
    r->media.n = k, r->media.audio = 0;
    return 0;
}

static int vis_attach(Req *r, const char **msg) {
    static __thread char m[512];
    size_t ni = 0;
    for (size_t i = 0; i < r->media.n; i++) ni += r->media.v[i].kind == MM_IMAGE;
    if (!vis_tower || !ni) return 0;
    if (ni > 16) return *msg = "at most 16 images per request with --vis-tower", 400;
    size_t np = 0;
    for (const char *q = r->prompt; (q = strstr(q, "<|image_pad|>")); q += 13) np++;
    if (np != ni) return *msg = "the prompt's <|image_pad|> count differs from its images (literal <|image_pad|> in text?)", 400;
    const char *td = getenv("TMPDIR");
    if (asprintf(&r->visdir, "%s/llb-serve-vis-%d-%ld", td && *td ? td : "/tmp", (int)getpid(), (long)++vis_seq) < 0)
        return r->visdir = NULL, *msg = "out of memory", 503;
    mkdir(r->visdir, 0700);

    int cap_tok = vis_max_tokens;
    if (cap_tok <= 0) {
        const char *vt = getenv("LLB_VIS_MAX_TOKENS");
        pthread_mutex_lock(&tel_lock);
        int kvc = tel.kv_cap;
        pthread_mutex_unlock(&tel_lock);
        cap_tok = (vt && *vt) ? atoi(vt) : (kvc >= 512 ? kvc / 2 : 1024);
    }
    char out_pfx[1024];
    snprintf(out_pfx, sizeof out_pfx, "%s/img", r->visdir);
    sb cmd = {0};
    sb_add(&cmd, "{\"op\":\"encode\",\"mmproj\":");
    json_quote(&cmd, vis_mmproj);
    sb_add(&cmd, ",\"stamp\":");
    json_quote(&cmd, vis_mmsha);
    if (cap_tok >= 8) sb_fmt(&cmd, ",\"max_tokens\":%d", cap_tok);
    sb_add(&cmd, ",\"out_prefix\":");
    json_quote(&cmd, out_pfx);
    sb_add(&cmd, ",\"images\":[");
    size_t idx = 0;
    for (size_t i = 0; i < r->media.n; i++) {
        if (r->media.v[i].kind != MM_IMAGE) continue;
        if (idx++) sb_addc(&cmd, ',');
        json_quote(&cmd, r->paths[i]);
    }
    sb_add(&cmd, "]}");

    const char *derr = NULL;
    double vt0 = now();
    jv *resp = vis_daemon_call(cmd.p, &derr);
    double wall_ms = (now() - vt0) * 1000.0;
    free(cmd.p);
    if (!resp) return *msg = derr ? derr : "vision daemon failed", 503;
    const jv *ok = json_get(resp, "ok"), *ims = json_get(resp, "images"), *er = json_get(resp, "error"), *tms = json_get(resp, "total_ms");
    if (!ok || ok->type != J_BOOL || !ok->b || !ims || ims->type != J_ARR || ims->n != ni) {
        snprintf(m, sizeof m, "vision tower: %s", er && er->type == J_STR ? er->str : "encode failed");
        json_free(resp);
        return *msg = m, 502;
    }

    pthread_mutex_lock(&tel_lock);
    tel.vis_resident = 1;
    tel.vis_last_t = now();
    tel.vision_last_ms = (tms && tms->type == J_NUM) ? tms->num : wall_ms;
    pthread_mutex_unlock(&tel_lock);

    unsigned gx[16] = {0}, gy[16] = {0};
    sb js = {0}, pr = {0};
    sb_addc(&js, '[');
    for (unsigned i = 0; i < ni; i++) {
        const jv *it = ims->items[i], *rw = json_get(it, "rows"), *jx = json_get(it, "nx"), *jy = json_get(it, "ny");
        gx[i] = jx && jx->type == J_NUM ? (unsigned)jx->num : 0;
        gy[i] = jy && jy->type == J_NUM ? (unsigned)jy->num : 0;
        sb_fmt(&js, "%s{\"rows\":", i ? "," : "");
        json_quote(&js, rw && rw->type == J_STR ? rw->str : "");
        sb_fmt(&js, ",\"nx\":%u,\"ny\":%u}", gx[i], gy[i]);
    }
    sb_addc(&js, ']');
    json_free(resp);

    unsigned ii = 0;
    for (const char *q = r->prompt, *e; ; q = e + 13, ii++) {
        if (!(e = strstr(q, "<|image_pad|>"))) { sb_add(&pr, q); break; }
        sb_fmt(&pr, "%.*s", (int)(e - q), q);
        for (unsigned t = 0; t < gx[ii] * gy[ii]; t++) sb_add(&pr, "<|image_pad|>");
    }
    free(r->prompt), r->prompt = pr.p, r->vis = js.p;
    size_t kk = 0;
    for (size_t j = 0; j < r->media.n; j++) {
        if (r->media.v[j].kind == MM_IMAGE) {
            if (r->paths[j]) unlink(r->paths[j]), free(r->paths[j]);
            free(r->media.v[j].bytes), free(r->media.v[j].url);
            continue;
        }
        r->media.v[kk] = r->media.v[j], r->paths[kk] = r->paths[j], kk++;
    }
    r->media.n = kk;
    return 0;
}

// ---- /v1/decide & Batch Execution -------------------------------------------
#define BATCH_MAX 4096
enum { K_COMP, K_CHAT, K_DECIDE };

typedef struct {
    char *body, *line;
    jv *jb;
    const jv *cid;
    Req r;
    int status, sent;
    sb out;
} Item;

static char *batch_merge(const jv *top, const jv *it) {
    sb o = {0};
    int k = 0;
    sb_addc(&o, '{');
    for (size_t i = 0; i < it->n; i++) {
        if (!strcmp(it->keys[i], "custom_id")) continue;
        if (k++) sb_addc(&o, ',');
        json_quote(&o, it->keys[i]), sb_addc(&o, ':'), json_dump(&o, it->items[i]);
    }
    for (size_t i = 0; top && i < top->n; i++) {
        const char *key = top->keys[i];
        if (!strcmp(key, "batch") || !strcmp(key, "stream") || !strcmp(key, "custom_id") || json_get(it, key)) continue;
        if (k++) sb_addc(&o, ',');
        json_quote(&o, key), sb_addc(&o, ':'), json_dump(&o, top->items[i]);
    }
    sb_addc(&o, '}');
    return o.p;
}

static char *decide_line(const jv *b, int bank, const char **err) {
    const jv *m;
    if (!b || b->type != J_OBJ) return *err = "request body must be a JSON object", NULL;
    if ((m = json_get(b, "mode")) && m->type == J_STR && !strcmp(m->str, "generate"))
        return *err = "generate requests go to /v1/completions", NULL;
    if (json_get(b, "bank")) return *err = "bank is chosen by the server", NULL;
    const jv *qs = json_get(b, "questions");
    if (!qs || qs->type != J_OBJ) return *err = "questions must be an object", NULL;
    sb o = {0};
    if (json_get(b, "model")) json_dump(&o, b);
    else {
        sb_add(&o, "{\"model\":"), json_quote(&o, alias);
        for (size_t i = 0; i < b->n; i++)
            sb_addc(&o, ','), json_quote(&o, b->keys[i]), sb_addc(&o, ':'), json_dump(&o, b->items[i]);
        sb_addc(&o, '}');
    }
    if (n_banks > 1) o.p[--o.n] = 0, sb_fmt(&o, "%s\"bank\":%d}", o.n > 1 ? "," : "", bank);
    return o.p;
}

static int bx_item_read(Slot *s, Conn *c) {
    char *l = NULL;
    size_t cap = 0;
    int k = -1;
    for (;;) {
        if (c->broken || !wait_engine_line(s, c->fd)) { c->cancelled = 1; slot_restart(s); break; }
        if (getline(&l, &cap, s->out) <= 0) break;
        const char *err = NULL;
        jv *v = json_parse(l, &err);
        const jv *b = v && v->type == J_OBJ ? json_get(v, "bx_item") : NULL;
        if (b && b->type == J_NUM) k = (int)b->num;
        int skip = !b && (!v || v->type != J_OBJ || json_get(v, "token"));
        json_free(v);
        if (!skip) break;
    }
    free(l);
    return k;
}

static void decide_read(Slot *s, Conn *c) {
    char *l = NULL;
    size_t cap = 0;
    for (;;) {
        if (!wait_engine_line(s, c->fd)) { c->cancelled = 1; slot_restart(s); break; }
        ssize_t k = getline(&l, &cap, s->out);
        if (k <= 0) { s->dead = 1; err_reply(c, 503, "unavailable_error", "engine exited"); break; }
        const char *err = NULL;
        jv *v = json_parse(l, &err);
        if (!v || v->type != J_OBJ || json_get(v, "token")) { json_free(v); continue; }
        const jv *e = json_get(v, "error"), *u = json_get(v, "usage"), *it = u ? json_get(u, "input_tokens") : NULL;
        if (it && it->type == J_NUM) c->prompt_n = (int)it->num;
        if (e && e->type == J_STR) err_reply(c, 400, "invalid_request_error", e->str);
        else {
            while (k && (l[k - 1] == '\n' || l[k - 1] == '\r')) l[--k] = 0;
            respond(c, 200, "application/json; charset=utf-8", l, "X-LLB-Prefill: exact\r\nX-LLB-Mode: exact\r\n");
        }
        json_free(v);
        break;
    }
    free(l);
}

static void run_decide(Slot *s, Conn *c, const char *line) {
    fputs(line, s->in), fputc('\n', s->in);
    if (fflush(s->in)) { s->dead = 1; err_reply(c, 503, "unavailable_error", "engine is not running"); return; }
    decide_read(s, c);
}

static int serve_gate(Conn *c) {
    if (engine_dead || all_dead()) return err_reply(c, 503, "unavailable_error", "engine is not running"), 1;
    if (!ready) return err_reply(c, 503, "unavailable_error", "Loading model"), 1;
    return 0;
}

static void item_err(Item *t, int status, const char *msg, const char *param) {
    t->status = status;
    err_json_p(&t->out, status, status == 503 ? "unavailable_error" : "invalid_request_error", msg, param);
}

static void item_prep(Item *t, int kind) {
    const char *err = NULL;
    t->jb = json_parse(t->body, &err);
    if (!t->jb) return item_err(t, 400, err ? err : "invalid JSON", NULL);
    if (kind == K_DECIDE) {
        if (!(t->line = decide_line(t->jb, 0, &err))) item_err(t, 400, err, NULL);
        return;
    }
    const jv *x = json_get(t->jb, "stream");
    if (x && x->type == J_BOOL && x->b) return item_err(t, 400, "stream is set on the batch request, not per item", NULL);
    if (!(err = parse_req(t->jb, kind == K_CHAT, &t->r)) && t->r.media.n) err = media_stage(&t->r);
    if (err) return item_err(t, t->r.status ? t->r.status : 400, err, t->r.status ? t->r.mme.param : NULL);
    int est = ear_attach(&t->r, &err);
    if (!est) est = vis_attach(&t->r, &err);
    if (est) return item_err(t, est, err, NULL);
    int gst = glue_run(t->jb, &t->r, &err);
    if (gst) item_err(t, gst, err, NULL);
}

static void item_free(Item *t) {
    json_free(t->jb);
    free(t->body), free(t->line), free(t->out.p), free(t->r.prompt), free(t->r.ids);
    st_free(&t->r.st), media_done(&t->r);
    free(t->r.img), free(t->r.glue);
}

static void item_json(sb *o, const Item *t, int i) {
    sb_fmt(o, "{\"index\":%d,\"custom_id\":", i);
    if (t->cid) json_dump(o, t->cid); else sb_add(o, "null");
    sb_fmt(o, ",\"response\":{\"status_code\":%d,\"body\":", t->status);
    sb_add(o, t->out.p ? t->out.p : "null"), sb_add(o, "}}");
}

static int batch_run(Conn *c, Item *it, int n, int kind, int stream, long *pn) {
    int first = -1, last = -1;
    for (int i = 0; i < n; i++) if (!it[i].status) last = i, first = first < 0 ? i : first;
    Slot *s = NULL;
    int bank = 0;
    unsigned long ticket = 0;
    if (first >= 0) {
        if (serve_gate(c)) return -1;
        queued++;
        double tq = now();
        s = slot_acquire(kind == K_DECIDE ? "" : it[first].r.prompt, &ticket, &bank, c->fd);
        queued--;
        if (!s) return err_reply(c, 503, "unavailable_error", closing ? "server is shutting down" : "engine is not running"), -1;
        c->slot = s->idx * n_banks + bank;
        if (n_slots * n_banks > 1)
            snprintf(c->xh, sizeof c->xh, "X-LLB-Slot: %d\r\nX-LLB-Ticket: %lu\r\nX-LLB-Queue-Ms: %.3f\r\nX-LLB-Run-Start: %.6f\r\n",
                     c->slot, ticket, (now() - tq) * 1000, now());
    }
    if (stream) sse_open(c, kind == K_DECIDE, 0);
    int grp_end = 0;
    for (int i = 0; i < n; i++) {
        Item *t = &it[i];
        if (s && (c->broken || client_gone(c->fd))) { c->cancelled = 1; slot_restart(s); break; }
        if (!t->status && s->dead) item_err(t, 503, "engine exited", NULL);
        if (!t->status) {
            Conn ic = *c;
            ic.cap = &t->out, ic.id = ++req_seq, ic.gen_n = 0, ic.prompt_n = 0;
            if (kind == K_DECIDE && native_batch > 1 && n_banks == 1) {
                if (i >= grp_end) {
                    sb g = {0};
                    sb_add(&g, "{\"decide_batch\":[");
                    int k = 0, *gi = calloc(256, sizeof *gi);
                    if (!gi) { free(g.p); s->dead = 1; break; }
                    for (grp_end = i; grp_end < n && k < (native_cont ? 256 : native_batch); grp_end++) {
                        if (it[grp_end].status) continue;
                        gi[k] = grp_end;
                        if (k++) sb_addc(&g, ',');
                        sb_add(&g, it[grp_end].line);
                    }
                    sb_add(&g, "]}");
                    fputs(g.p, s->in), fputc('\n', s->in), free(g.p);
                    if (fflush(s->in)) s->dead = 1;
                    for (int r = 0; native_cont && r < k; r++) {
                        int m = s->dead ? -1 : bx_item_read(s, c);
                        if (c->cancelled) break;
                        if (m < 0 || m >= k || it[gi[m]].status) { s->dead = 1; break; }
                        Item *u = &it[gi[m]];
                        Conn uc = *c;
                        uc.cap = &u->out, uc.id = ++req_seq, uc.gen_n = 0, uc.prompt_n = 0;
                        decide_read(s, &uc);
                        if (uc.cancelled) { c->cancelled = 1; break; }
                        u->status = uc.cap_status ? uc.cap_status : 500;
                        if (stream) { sb o = {0}; item_json(&o, u, gi[m]); sse(c, o.p), free(o.p); u->sent = 1; }
                    }
                    free(gi);
                    if (c->cancelled) break;
                }
                if (native_cont) {
                    if (!t->status) item_err(t, 503, "engine exited", NULL);
                    if (stream && !t->sent) { sb o = {0}; item_json(&o, t, i); sse(c, o.p), free(o.p); t->sent = 1; }
                    continue;
                }
                if (s->dead) err_reply(&ic, 503, "unavailable_error", "engine is not running");
                else decide_read(s, &ic);
            } else if (kind == K_DECIDE) {
                if (n_banks > 1) { const char *e = NULL; free(t->line); t->line = decide_line(t->jb, bank, &e); }
                run_decide(s, &ic, t->line);
            } else run_generate(s, bank, &ic, t->jb, &t->r);
            if (ic.cancelled) { c->cancelled = 1; break; }
            t->status = ic.cap_status ? ic.cap_status : 500;
            c->gen_n += ic.gen_n, *pn += ic.prompt_n;
        }
        if (stream && !t->sent) { sb o = {0}; item_json(&o, t, i); sse(c, o.p), free(o.p); }
    }
    if (s) slot_release(s, bank, kind == K_DECIDE ? "" : it[last].r.prompt);
    return 0;
}

static Item *items_from(const jv *top, const jv *arr, const char *key, int kind) {
    Item *it = calloc(arr->n, sizeof *it);
    for (size_t i = 0; i < arr->n; i++) {
        const jv *x = arr->items[i];
        if (key) {
            sb o = {0};
            sb_add(&o, "{\"prompt\":"), json_dump(&o, x), sb_addc(&o, '}');
            const char *pe = NULL;
            jv *one = json_parse(o.p, &pe);
            it[i].body = batch_merge(top, one);
            json_free(one), free(o.p);
        } else if (x->type != J_OBJ) {
            it[i].body = strdup("{}"), item_err(&it[i], 400, "every batch item must be a JSON object", NULL);
            continue;
        } else it[i].body = batch_merge(top, x), it[i].cid = json_get(x, "custom_id");
        item_prep(&it[i], kind);
    }
    return it;
}

static void batch_items(Conn *c, Item *it, int n, int kind, int stream) {
    double t0 = now();
    long pn = 0;
    if (batch_run(c, it, n, kind, stream, &pn)) return;
    int ok = 0;
    for (int i = 0; i < n; i++) ok += it[i].status == 200;
    sb o = {0};
    sb_add(&o, stream ? "{\"object\":\"batch.done\",\"model\":" : "{\"object\":\"batch\",\"model\":");
    json_quote(&o, alias);
    if (!stream) {
        sb_add(&o, ",\"data\":[");
        for (int i = 0; i < n; i++) { if (i) sb_addc(&o, ','); item_json(&o, &it[i], i); }
        sb_addc(&o, ']');
    }
    if (kind != K_DECIDE)
        sb_fmt(&o, ",\"usage\":{\"prompt_tokens\":%ld,\"completion_tokens\":%d,\"total_tokens\":%ld}", pn, c->gen_n, pn + c->gen_n);
    sb_fmt(&o, ",\"llb\":{\"items\":%d,\"ok\":%d,\"failed\":%d,\"wall_ms\":%.3f}}", n, ok, n - ok, (now() - t0) * 1000);
    c->prompt_n = (int)pn;
    if (stream) sse(c, o.p), sse(c, "[DONE]");
    else respond(c, 200, "application/json; charset=utf-8", o.p,
                 kind == K_DECIDE ? "X-LLB-Prefill: exact\r\n"
                 : req_is_fast(0) ? "X-LLB-Sampler: w1-sampler\r\nX-LLB-Prefill: fast\r\n"
                                  : "X-LLB-Sampler: w1-sampler\r\nX-LLB-Prefill: exact\r\n");
    free(o.p);
}

static void handle_batch(Conn *c, const jv *body, int kind) {
    const jv *b = json_get(body, "batch"), *x;
    if (b->type != J_ARR || !b->n || b->n > BATCH_MAX)
        return err_reply_p(c, 400, "invalid_request_error", "batch must be an array of 1..4096 request objects", "batch");
    int stream = (x = json_get(body, "stream")) && x->type == J_BOOL && x->b, n = (int)b->n;
    Item *it = items_from(body, b, NULL, kind);
    batch_items(c, it, n, kind, stream);
    for (int i = 0; i < n; i++) item_free(&it[i]);
    free(it);
}

static void handle_prompt_array(Conn *c, const jv *body) {
    const jv *p = json_get(body, "prompt"), *x;
    if (p->n > BATCH_MAX) return err_reply_p(c, 400, "invalid_request_error", "at most 4096 prompts", "prompt");
    if ((x = json_get(body, "stream")) && x->type == J_BOOL && x->b)
        return err_reply(c, 400, "invalid_request_error", "stream is not supported with an array of prompts; use {\"batch\":[...],\"stream\":true}");
    for (size_t i = 0; i < p->n; i++)
        if (p->items[i]->type != J_STR) return err_reply(c, 400, "invalid_request_error", "prompt must be a string or an array of strings");
    int n = (int)p->n, bad = -1;
    Item *it = items_from(body, p, "prompt", K_COMP);
    long pn = 0;
    for (int i = 0; i < n && bad < 0; i++) if (it[i].status) bad = i;
    if (bad < 0 && !batch_run(c, it, n, K_COMP, 0, &pn))
        for (int i = 0; i < n && bad < 0; i++) if (it[i].status != 200) bad = i;
    if (bad >= 0) json_reply(c, it[bad].status, it[bad].out.p);
    else if (!c->status) {
        time_t created = time(NULL);
        sb o = {0}, llb = {0};
        sb_fmt(&o, "{\"id\":\"cmpl-%lx%04lx\",\"object\":\"text_completion\",\"created\":%ld,\"model\":",
               (long)created, c->id & 0xffff, (long)created);
        json_quote(&o, alias), sb_add(&o, ",\"system_fingerprint\":\"llb-sys1\",\"choices\":[");
        long cn = 0;
        for (int i = 0; i < n; i++) {
            const char *pe = NULL;
            jv *r = json_parse(it[i].out.p, &pe);
            const jv *ch = r ? json_get(r, "choices") : NULL, *u = r ? json_get(r, "usage") : NULL;
            const jv *c0 = ch && ch->n ? ch->items[0] : NULL, *t = c0 ? json_get(c0, "text") : NULL;
            const jv *fr = c0 ? json_get(c0, "finish_reason") : NULL, *ct = u ? json_get(u, "completion_tokens") : NULL;
            const jv *l = r ? json_get(r, "llb") : NULL;
            sb_fmt(&o, "%s{\"index\":%d,\"text\":", i ? "," : "", i);
            json_quote(&o, t && t->type == J_STR ? t->str : ""), sb_add(&o, ",\"logprobs\":null,\"finish_reason\":");
            if (fr) json_dump(&o, fr); else sb_add(&o, "null");
            sb_addc(&o, '}');
            cn += ct ? (long)ct->num : 0;
            if (l) sb_add(&llb, llb.n ? "," : ""), json_dump(&llb, l);
            json_free(r);
        }
        sb_fmt(&o, "],\"usage\":{\"prompt_tokens\":%ld,\"completion_tokens\":%ld,\"total_tokens\":%ld}", pn, cn, pn + cn);
        if (llb.n) sb_add(&o, ",\"llb\":{\"items\":["), sb_add(&o, llb.p), sb_add(&o, "]}");
        sb_addc(&o, '}');
        c->prompt_n = (int)pn;
        respond(c, 200, "application/json; charset=utf-8", o.p,
                req_is_fast(0) ? "X-LLB-Sampler: w1-sampler\r\nX-LLB-Prefill: fast\r\n"
                               : "X-LLB-Sampler: w1-sampler\r\nX-LLB-Prefill: exact\r\n");
        free(o.p), free(llb.p);
    }
    for (int i = 0; i < n; i++) item_free(&it[i]);
    free(it);
}

static void handle_decide(Conn *c, const char *body_s) {
    const char *err = NULL;
    jv *body = json_parse(body_s, &err);
    if (!body) return err_reply(c, 400, "invalid_request_error", err ? err : "invalid JSON");
    if (body->type == J_OBJ && json_get(body, "batch")) { handle_batch(c, body, K_DECIDE); json_free(body); return; }
    char *line = decide_line(body, 0, &err);
    if (!line) err_reply(c, 400, "invalid_request_error", err);
    else if (!serve_gate(c)) {
        queued++;
        unsigned long ticket;
        int bank;
        double tq = now();
        Slot *s = slot_acquire("", &ticket, &bank, c->fd);
        queued--;
        if (!s) err_reply(c, 503, "unavailable_error", closing ? "server is shutting down" : "engine is not running");
        else {
            c->slot = s->idx * n_banks + bank;
            if (n_slots * n_banks > 1)
                snprintf(c->xh, sizeof c->xh, "X-LLB-Slot: %d\r\nX-LLB-Ticket: %lu\r\nX-LLB-Queue-Ms: %.3f\r\nX-LLB-Run-Start: %.6f\r\n",
                         c->slot, ticket, (now() - tq) * 1000, now());
            if (n_banks > 1) free(line), line = decide_line(body, bank, &err);
            run_decide(s, c, line);
            slot_release(s, bank, "");
        }
    }
    free(line), json_free(body);
}

// ---- Minsky Register Runtime Stateful HTTP Routes (/v1/minsky/*) ------------
// Parses client JSON strictly and re-serializes a single-line JSON command with route-enforced
// "minsky_op" so untrusted request bodies can NEVER inject raw newlines or spoof opcodes.
static char *minsky_build_cmd(const char *op, const char *body_s, int allow_empty, int add_hb,
                              int *out_slot, const char **err) {
    *out_slot = 0;
    const char *p = body_s ? body_s : "";
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;

    jv *b = NULL;
    if (!*p) {
        if (!allow_empty) { *err = "request body must be a JSON object"; return NULL; }
    } else {
        b = json_parse(p, err);
        if (!b || b->type != J_OBJ) {
            if (b) json_free(b);
            if (!*err) *err = "request body must be a JSON object";
            return NULL;
        }
        const jv *jsl = json_get(b, "slot");
        if (jsl && jsl->type != J_NULL) {
            if (jsl->type != J_NUM || !isfinite(jsl->num) || jsl->num < 0 || jsl->num >= n_slots ||
                jsl->num != (double)(long)jsl->num) {
                json_free(b);
                *err = "slot must be an integer in [0, slots-1]";
                return NULL;
            }
            *out_slot = (int)jsl->num;
        }
    }

    sb o = {0};
    sb_add(&o, "{\"minsky_op\":");
    json_quote(&o, op);
    if (add_hb) sb_add(&o, ",\"_hb\":true");
    if (b) {
        for (size_t i = 0; i < b->n; i++) {
            const char *k = b->keys[i];
            if (!strcmp(k, "minsky_op") || !strcmp(k, "_hb") || !strcmp(k, "slot")) continue;
            sb_addc(&o, ',');
            json_quote(&o, k);
            sb_addc(&o, ':');
            json_dump(&o, b->items[i]);
        }
        json_free(b);
    }
    sb_addc(&o, '}');
    if (!o.p || memchr(o.p, '\n', o.n) || memchr(o.p, '\r', o.n)) {
        free(o.p);
        *err = "failed serializing single-line Minsky command";
        return NULL;
    }
    return o.p;
}

static void run_minsky(Slot *s, Conn *c, const char *line) {
    if (fputs(line, s->in) < 0 || fputc('\n', s->in) < 0 || fflush(s->in)) {
        s->dead = 1;
        err_reply(c, 503, "unavailable_error", "engine is not running");
        return;
    }
    char *l = NULL;
    size_t cap = 0;
    for (;;) {
        if (c->broken || !wait_engine_line(s, c->fd)) {
            c->cancelled = 1, c->broken = 1;
            free(l);
            slot_cancel(s);
            return;
        }
        ssize_t k = getline(&l, &cap, s->out);
        if (k <= 0) {
            s->dead = 1;
            err_reply(c, 503, "unavailable_error", "engine exited");
            free(l);
            return;
        }
        s->t_last = now();
        const char *perr = NULL;
        jv *v = json_parse(l, &perr);
        if (!v || v->type != J_OBJ) {
            logf_("minsky: unparsable engine line; restarting slot %d", s->idx);
            json_free(v), free(l);
            slot_restart(s);
            err_reply(c, 502, "server_error", "engine returned invalid JSON");
            return;
        }
        // Skip engine heartbeat / token lines while refreshing watchdog s->t_last
        if (json_get(v, "token")) {
            json_free(v);
            continue;
        }
        while (k > 0 && (l[k - 1] == '\n' || l[k - 1] == '\r')) l[--k] = 0;

        const jv *ok = json_get(v, "ok");
        const jv *st = json_get(v, "status");
        const jv *er = json_get(v, "error");
        if (!ok) {
            const char *m = (er && er->type == J_STR) ? er->str : "engine does not support /v1/minsky/*";
            err_reply(c, 501, "not_implemented_error", m);
            json_free(v), free(l);
            return;
        }
        int http_status = 200;
        if (ok->type != J_BOOL || !ok->b) {
            http_status = 400;
            if (st && st->type == J_NUM && isfinite(st->num)) {
                int sv = (int)st->num;
                if (sv >= 400 && sv <= 599) http_status = sv;
            }
        } else {
            const jv *jpos = json_get(v, "pos");
            const jv *jadd = json_get(v, "added_tokens");
            const jv *jtok = json_get(v, "tokens");
            if (jadd && jadd->type == J_NUM && isfinite(jadd->num)) c->prompt_n = (int)jadd->num;
            if (jtok && jtok->type == J_NUM && isfinite(jtok->num)) c->gen_n = (int)jtok->num;
            if (jpos && jpos->type == J_NUM && isfinite(jpos->num)) {
                pthread_mutex_lock(&tel_lock);
                tel.kv_used = (int)jpos->num;
                pthread_mutex_unlock(&tel_lock);
            }
        }
        respond(c, http_status, "application/json; charset=utf-8", l, "X-LLB-Minsky: 1\r\n");
        json_free(v);
        free(l);
        return;
    }
}

static void handle_minsky(Conn *c, const char *op, const char *body_s, int allow_empty, int add_hb) {
    const char *err = NULL;
    int target_slot = 0;
    char *line = minsky_build_cmd(op, body_s, allow_empty, add_hb, &target_slot, &err);
    if (!line) {
        err_reply(c, 400, "invalid_request_error", err ? err : "invalid JSON");
        return;
    }
    if (!serve_gate(c)) {
        queued++;
        unsigned long ticket = 0;
        double tq = now();
        Slot *s = slot_acquire_index(target_slot, &ticket, c->fd);
        queued--;
        if (!s) {
            err_reply(c, 503, "unavailable_error", closing ? "server is shutting down" : "engine is not running");
        } else {
            c->slot = s->idx * n_banks;
            if (n_slots * n_banks > 1)
                snprintf(c->xh, sizeof c->xh, "X-LLB-Slot: %d\r\nX-LLB-Ticket: %lu\r\nX-LLB-Queue-Ms: %.3f\r\nX-LLB-Run-Start: %.6f\r\n",
                         c->slot, ticket, (now() - tq) * 1000, now());
            run_minsky(s, c, line);
            slot_release(s, 0, "");
        }
    }
    free(line);
}

static void handle_generate(Conn *c, const char *body_s, int chat) {
    const char *err = NULL;
    jv *body = json_parse(body_s, &err);
    Req r = {0};
    if (!body) return err_reply(c, 400, "invalid_request_error", err ? err : "invalid JSON");
    const jv *bx = body->type == J_OBJ ? json_get(body, "batch") : NULL, *pa;
    if (bx || (!chat && body->type == J_OBJ && (pa = json_get(body, "prompt")) && pa->type == J_ARR && pa->n > 1 && pa->items[0]->type != J_NUM)) {
        if (bx) handle_batch(c, body, chat ? K_CHAT : K_COMP);
        else handle_prompt_array(c, body);
        json_free(body);
        return;
    }
    if (!(err = parse_req(body, chat, &r)) && r.media.n) err = media_stage(&r);
    if (err) {
        err_reply_p(c, r.status ? r.status : 400, "invalid_request_error", err, r.status ? r.mme.param : NULL);
        json_free(body), free(r.prompt), free(r.ids), st_free(&r.st), media_done(&r);
        return;
    }
    int gst = ear_attach(&r, &err);
    if (!gst) gst = vis_attach(&r, &err);
    if (!gst) gst = glue_run(body, &r, &err);
    if (gst) {
        err_reply(c, gst, gst == 400 ? "invalid_request_error" : "unavailable_error", err);
        json_free(body), free(r.prompt), free(r.ids), free(r.img), free(r.glue), st_free(&r.st), media_done(&r);
        return;
    }
    c->stream = r.stream;
    if (!serve_gate(c)) {
        queued++;
        unsigned long ticket;
        int bank;
        double tq = now();
        Slot *s = slot_acquire(r.prompt, &ticket, &bank, c->fd);
        queued--;
        if (!s) err_reply(c, 503, "unavailable_error", closing ? "server is shutting down" : "engine is not running");
        else {
            c->slot = s->idx * n_banks + bank;
            if (n_slots * n_banks > 1)
                snprintf(c->xh, sizeof c->xh, "X-LLB-Slot: %d\r\nX-LLB-Ticket: %lu\r\nX-LLB-Queue-Ms: %.3f\r\nX-LLB-Run-Start: %.6f\r\n",
                         c->slot, ticket, (now() - tq) * 1000, now());
            run_generate(s, bank, c, body, &r);
            slot_release(s, bank, r.prompt);
        }
    }
    json_free(body), free(r.prompt), free(r.ids), st_free(&r.st), media_done(&r), free(r.img), free(r.glue);
}

// ---- Speech & Audio Transcription Routes ------------------------------------
static const char *tts_type(int st) { return st == 400 ? "invalid_request_error" : st == 503 ? "unavailable_error" : "server_error"; }
static int tts_failed(Conn *c, jv *h, const char *err) {
    if (!h) return err_reply(c, 503, tts_type(503), err), 1;
    const jv *ok = json_get(h, "ok");
    if (ok && ok->type == J_BOOL && ok->b) return 0;
    const jv *st = json_get(h, "status"), *m = json_get(h, "error");
    int s = st && st->type == J_NUM ? (int)st->num : 500;
    err_reply(c, s, tts_type(s), m && m->type == J_STR ? m->str : "speech failed");
    json_free(h);
    return 1;
}

static void handle_speech(Conn *c, const char *body_s) {
    const char *err = NULL;
    jv *body = json_parse(body_s, &err);
    if (!body || body->type != J_OBJ) return err_reply(c, 400, "invalid_request_error", err ? err : "body must be a JSON object"), json_free(body);
    const jv *in = json_get(body, "input"), *v = json_get(body, "voice"), *sp = json_get(body, "speed"), *f = json_get(body, "response_format");
    if (!in || in->type != J_STR) err = "input must be a string";
    else if (v && v->type != J_STR && v->type != J_NULL) err = "voice must be a string";
    else if (sp && sp->type != J_NUM && sp->type != J_NULL) err = "speed must be a number";
    else if (f && f->type != J_STR && f->type != J_NULL) err = "response_format must be a string";
    if (err) return err_reply(c, 400, "invalid_request_error", err), json_free(body);
    sb r = {0};
    sb_add(&r, "{\"op\":\"speak\",\"text\":"), json_quote(&r, in->str);
    if (v && v->type == J_STR) sb_add(&r, ",\"voice\":"), json_quote(&r, v->str);
    if (sp && sp->type == J_NUM) sb_fmt(&r, ",\"speed\":%.17g", sp->num);
    if (f && f->type == J_STR) sb_add(&r, ",\"format\":"), json_quote(&r, f->str);
    sb_addc(&r, '}');
    char *audio;
    size_t n;
    double t0 = now();
    jv *h = tts_call(r.p, &audio, &n, &err);
    free(r.p), json_free(body);
    if (tts_failed(c, h, err)) return free(audio);
    const jv *fmt = json_get(h, "format"), *vo = json_get(h, "voice"), *sha = json_get(h, "sha256"), *sy = json_get(h, "synth_ms"), *as = json_get(h, "audio_s");
    int pcm = fmt && fmt->type == J_STR && !strcmp(fmt->str, "pcm");
    char xh[512];
    snprintf(xh, sizeof xh, "X-LLB-TTS-Voice: %s\r\nX-LLB-TTS-Synth-Ms: %.1f\r\nX-LLB-TTS-Ms: %.1f\r\nX-LLB-Audio-Seconds: %.3f\r\nX-LLB-Audio-Sha256: %s\r\n",
        vo && vo->type == J_STR ? vo->str : "?", sy && sy->type == J_NUM ? sy->num : -1, (now() - t0) * 1000,
        as && as->type == J_NUM ? as->num : -1, sha && sha->type == J_STR ? sha->str : "?");
    respond_n(c, 200, pcm ? "audio/pcm; rate=24000; channels=1; encoding=s16le" : "audio/wav", audio ? audio : "", n, xh);
    free(audio), json_free(h);
}

static void handle_transcription(Conn *c, const char *body_s) {
    const char *err = NULL;
    jv *body = json_parse(body_s, &err);
    if (!body || body->type != J_OBJ) return err_reply(c, 400, "invalid_request_error", err ? err : "body must be a JSON object"), json_free(body);
    const jv *f = json_get(body, "response_format");
    char fmt[16];
    snprintf(fmt, sizeof fmt, "%s", f && f->type == J_STR ? f->str : "json");
    int n = 0;
    Req r = {0};
    if (f && (f->type != J_STR || (strcmp(fmt, "json") && strcmp(fmt, "text") && strcmp(fmt, "verbose_json"))))
        err = "response_format must be json, text or verbose_json";
    else if (num_field(body, "max_tokens", &n, &err) < 0) {}
    else if (mm_audio_item(json_get(body, "input_audio"), "input_audio", &mmc, &r.media, &r.mme)) r.status = r.mme.status, err = r.mme.msg;
    else err = media_stage(&r);
    if (err) { err_reply_p(c, r.status ? r.status : 400, "invalid_request_error", err, r.status ? r.mme.param : NULL); media_done(&r), json_free(body); return; }
    double t0 = now();
    int st;
    jv *h = ear_call(r.paths[0], r.media.v[0].sha256, n, &err, &st);
    char sha[65];
    memcpy(sha, r.media.v[0].sha256, sizeof sha);
    media_done(&r), json_free(body);
    const jv *ok = h ? json_get(h, "ok") : NULL;
    if (!ok || ok->type != J_BOOL || !ok->b) {
        const jv *s = h ? json_get(h, "status") : NULL, *e = h ? json_get(h, "error") : NULL;
        if (h) st = s && s->type == J_NUM ? (int)s->num : 502;
        err_reply(c, st, st == 400 ? "invalid_request_error" : st == 503 ? "unavailable_error" : "server_error",
                  h ? (e && e->type == J_STR ? e->str : "transcription failed") : err);
        json_free(h);
        return;
    }
    const jv *tx = json_get(h, "text"), *as = json_get(h, "audio_s");
    if (!tx || tx->type != J_STR) { err_reply(c, 502, "server_error", "transcription returned no text"); json_free(h); return; }
    char xh[256];
    snprintf(xh, sizeof xh, "X-LLB-Ear-Ms: %.1f\r\nX-LLB-Audio-Seconds: %.3f\r\nX-LLB-Audio-Sha256: %s\r\n",
             (now() - t0) * 1000, as && as->type == J_NUM ? as->num : -1, sha);
    sb o = {0};
    if (!strcmp(fmt, "text")) sb_add(&o, tx->str), sb_addc(&o, '\n'), respond_n(c, 200, "text/plain; charset=utf-8", o.p, o.n, xh);
    else {
        sb_add(&o, "{\"text\":"), json_quote(&o, tx->str);
        if (!strcmp(fmt, "verbose_json")) {
            sb_add(&o, ",\"task\":\"transcribe\",\"language\":"), json_dump(&o, json_get(h, "language"));
            sb_fmt(&o, ",\"duration\":%.4f,\"llb\":{", as && as->type == J_NUM ? as->num : -1);
            int first = 1;
            for (size_t i = 0; i < h->n; i++) {
                if (!strcmp(h->keys[i], "ok") || !strcmp(h->keys[i], "text") || !strcmp(h->keys[i], "language")) continue;
                if (!first) sb_addc(&o, ',');
                first = 0, json_quote(&o, h->keys[i]), sb_addc(&o, ':'), json_dump(&o, h->items[i]);
            }
            sb_addc(&o, '}');
        }
        sb_addc(&o, '}'), respond_n(c, 200, "application/json", o.p, o.n, xh);
    }
    free(o.p), json_free(h);
}

static void handle_voice(Conn *c, const char *req) {
    const char *err = NULL;
    char *payload;
    size_t n;
    jv *h = tts_call(req, &payload, &n, &err);
    free(payload);
    if (tts_failed(c, h, err)) return;
    sb o = {0};
    sb_addc(&o, '{');
    int first = 1;
    for (size_t i = 0; i < h->n; i++) {
        if (!strcmp(h->keys[i], "ok") || !strcmp(h->keys[i], "bytes")) continue;
        if (!first) sb_addc(&o, ',');
        first = 0, json_quote(&o, h->keys[i]), sb_addc(&o, ':'), json_dump(&o, h->items[i]);
    }
    sb_addc(&o, '}'), json_reply(c, 200, o.p), free(o.p), json_free(h);
}

static void handle_speak_kokoro(Conn *c, const char *body_s) {
    const char *err = NULL;
    jv *body = json_parse(body_s, &err);
    const jv *t = body && body->type == J_OBJ ? json_get(body, "text") : NULL;
    if (!t || t->type != J_STR) return err_reply(c, 400, "invalid_request_error", err ? err : "text must be a string"), json_free(body);
    const jv *v = json_get(body, "voice"), *sp = json_get(body, "speed");
    sb r = {0};
    sb_add(&r, "{\"input\":"), json_quote(&r, t->str);
    if (v) sb_add(&r, ",\"voice\":"), json_dump(&r, v);
    if (sp) sb_add(&r, ",\"speed\":"), json_dump(&r, sp);
    sb_add(&r, ",\"response_format\":\"wav\"}");
    json_free(body), handle_speech(c, r.p), free(r.p);
}

#ifdef LLB_HAS_SPEAK_ROUTE
static int speak_send_cb(void *ctx, const void *buf, size_t n) {
    Conn *c = ctx;
    if (send_all(c->fd, buf, n)) return c->broken = 1, -1;
    return c->bytes += (long)n, 0;
}
static void speak_head_cb(void *ctx, int status, const char *ctype, size_t len, const char *extra) {
    Conn *c = ctx;
    char h[640];
    int k = snprintf(h, sizeof h, "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\nConnection: close\r\nServer: llb-serve\r\n%s%s\r\n",
                     status, reason(status), ctype, len, extra ? extra : "", c->xh);
    c->status = status, c->close = 1;
    if (send_all(c->fd, h, (size_t)k)) c->broken = 1;
    c->bytes += k;
}
#endif

#include "see_route.c"
#include "hear_route.c"

// ---- Live Telemetry & Health JSON Builder -----------------------------------
static void build_telemetry_json(sb *o, const char *status_str) {
    pthread_mutex_lock(&tel_lock);
    double vram = query_vram_used_mb();
    int vres = tel.vis_resident && (vis_idle_s <= 0 || (now() - tel.vis_last_t) < vis_idle_s + 0.5);
    const char *m = (!tel.last_exact && (decide_path > 0 || prefill_fast)) ? "fast" : "exact";
    sb_fmt(o, "{\"status\":\"%s\",\"backend\":\"%s\",\"architecture\":\"%s\",\"model\":",
           status_str, backend_kind, arch_name());
    json_quote(o, alias ? alias : "");
    sb_fmt(o, ",\"mode\":\"%s\",\"tok_per_sec\":%.2f,\"ttft_ms\":%.2f,\"prompt_tok_per_sec\":%.2f,"
              "\"kv_used\":%d,\"kv_cap\":%d,\"kv_dtype\":",
           m, tel.tok_per_sec, tel.ttft_ms, tel.prompt_tok_per_sec, tel.kv_used, tel.kv_cap);
    json_quote(o, tel.kv_dtype);
    sb_fmt(o, ",\"prefix_cache_hits\":%ld,\"prefix_cache_misses\":%ld,\"spec_accept_rate\":%.4f,"
              "\"dspark_enabled\":%s,\"dspark_tree\":%s,\"dspark_alpha\":%.3f,"
              "\"dspark_accepted\":%ld,\"dspark_drafted\":%ld,"
              "\"mtp_enabled\":%s,\"mtp_k\":%d,"
              "\"decide\":%s,\"vision_resident\":%s,\"vision_last_ms\":%.2f,\"vram_used_mb\":%.1f,"
              "\"cowrie_enabled\":%s,\"cowrie_shani\":%s,\"cowrie_state_dir\":",
           tel.pfx_hits, tel.pfx_misses, tel.spec_accept_rate,
           tel.dspark_enabled ? "true" : "false", tel.dspark_tree ? "true" : "false", tel.dspark_alpha,
           tel.dspark_accepted, tel.dspark_drafted,
           tel.mtp_enabled ? "true" : "false", tel.mtp_k,
           tel.decide_ok ? "true" : "false",
           vres ? "true" : "false", tel.vision_last_ms, vram,
           tel.cowrie_enabled ? "true" : "false", tel.cowrie_shani ? "true" : "false");
    json_quote(o, tel.cowrie_state_dir);
    sb_fmt(o, ",\"cowrie_sp_hits\":%ld,\"cowrie_sp_saves\":%ld}",
           tel.cowrie_sp_hits, tel.cowrie_sp_saves);
    pthread_mutex_unlock(&tel_lock);
}

static void route(Conn *c, const char *body) {
    char *q = strchr(c->path, '?');
    if (q) *q = 0;
    const char *p = c->path;
    int get = !strcmp(c->method, "GET"), post = !strcmp(c->method, "POST");
    if (!strcmp(c->method, "OPTIONS")) {
        char h[1024];
        int k = snprintf(h, sizeof h, "HTTP/1.1 204 No Content\r\nConnection: %s\r\nServer: llb-serve\r\nAllow: GET, POST, OPTIONS\r\n%s",
                         c->close || stopping ? "close" : "keep-alive", c->cors);
        if (*c->cors)
            k += snprintf(h + k, sizeof h - (size_t)k,
                          "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: %s\r\nAccess-Control-Max-Age: 600\r\n",
                          *c->acrh ? c->acrh : "Content-Type, Authorization, X-Api-Key");
        k += snprintf(h + k, sizeof h - (size_t)k, "\r\n");
        c->status = 204;
        if (stopping) c->close = 1;
        if (send_all(c->fd, h, (size_t)k)) c->broken = 1;
        c->bytes += k;
        return;
    }
    int is_health = !strcmp(p, "/health") || !strcmp(p, "/v1/health");
    int is_telem = !strcmp(p, "/v1/telemetry") || !strcmp(p, "/telemetry") || !strcmp(p, "/v1/status") || !strcmp(p, "/status");
    if (api_key && !is_health && !c->authed)
        return err_reply(c, 401, "authentication_error", "Invalid API Key");
    if (is_health) {
        if (!get) return err_reply(c, 405, "invalid_request_error", "use GET");
        if (engine_dead || all_dead()) return err_reply(c, 503, "unavailable_error", "engine is not running");
        if (!ready) return err_reply(c, 503, "unavailable_error", "Loading model");
        sb o = {0};
        build_telemetry_json(&o, "ok");
        json_reply(c, 200, o.p), free(o.p);
        return;
    }
    if (is_telem) {
        if (!get) return err_reply(c, 405, "invalid_request_error", "use GET");
        sb o = {0};
        build_telemetry_json(&o, (engine_dead || all_dead()) ? "error" : (!ready ? "loading" : "ok"));
        json_reply(c, 200, o.p), free(o.p);
        return;
    }
    if (!strcmp(p, "/v1/vision/unload") || !strcmp(p, "/vision/unload")) {
        if (!post) return err_reply(c, 405, "invalid_request_error", "use POST");
        pthread_mutex_lock(&vis_lock);
        if (vis_pid > 0 && vis_in && vis_out) {
            char *ln = NULL;
            size_t lc = 0;
            if (fputs("UNLOAD\n", vis_in) >= 0 && !fflush(vis_in)) { if (getline(&ln, &lc, vis_out) <= 0) {} }
            free(ln);
        }
        pthread_mutex_unlock(&vis_lock);
        pthread_mutex_lock(&tel_lock);
        tel.vis_resident = 0, tel.vram_t = 0;
        pthread_mutex_unlock(&tel_lock);
        return json_reply(c, 200, "{\"ok\":true,\"vision_resident\":false}");
    }
    if (!strcmp(p, "/version") || !strcmp(p, "/v1/version")) {
        if (!get) return err_reply(c, 405, "invalid_request_error", "use GET");
        sb o = {0};
        sb_add(&o, "{\"name\":\"llb-serve\",\"version\":\"" LLB_SERVE_VERSION "\",\"git\":\"" LLB_GIT "\",\"model\":");
        json_quote(&o, alias);
        sb_fmt(&o, ",\"slots\":%d,\"keepalive_s\":%d,\"cors\":", n_slots, keepalive_s);
        json_quote(&o, cors ? cors : "local"), sb_add(&o, ",\"api\":\"openai-v1\"}");
        json_reply(c, 200, o.p), free(o.p);
        return;
    }
    if (n_slots * n_banks > 1 && !strcmp(p, "/slots")) {
        if (!get) return err_reply(c, 405, "invalid_request_error", "use GET");
        sb o = {0};
        sb_addc(&o, '[');
        pthread_mutex_lock(&q_lock);
        for (int i = 0; i < n_slots; i++) {
            Slot *x = &slots[i];
            if (n_banks == 1) {
                sb_fmt(&o, "%s{\"id\":%d,\"state\":\"%s\",\"is_processing\":%s,\"n_requests\":%ld,\"pid\":%d", i ? "," : "",
                       i, x->dead ? "dead" : !x->ready ? "loading" : x->busy ? "processing" : "idle", x->busy ? "true" : "false", x->n_req, (int)x->pid);
                if (metrics_base) sb_fmt(&o, ",\"metrics_port\":%d", metrics_base + i);
                sb_addc(&o, '}');
            } else {
                for (int b = 0; b < n_banks; b++) {
                    sb_fmt(&o, "%s{\"id\":%d,\"engine\":%d,\"bank\":%d,\"state\":\"%s\",\"n_requests\":%ld,\"pid\":%d",
                           i + b ? "," : "", i * n_banks + b, i, b,
                           x->dead ? "dead" : !x->ready ? "loading" : x->busy ? "engine_busy" : "idle", x->bk[b].n_req, (int)x->pid);
                    if (metrics_base) sb_fmt(&o, ",\"metrics_port\":%d", metrics_base + i);
                    sb_addc(&o, '}');
                }
            }
        }
        sb_addc(&o, ']');
        pthread_mutex_unlock(&q_lock);
        json_reply(c, 200, o.p), free(o.p);
        return;
    }
    if (!strcmp(p, "/v1/models") || !strcmp(p, "/models")) {
        if (!get) return err_reply(c, 405, "invalid_request_error", "use GET");
        pthread_mutex_lock(&tel_lock);
        int ds_en = tel.dspark_enabled, ds_tr = tel.dspark_tree;
        int mtp_en = tel.mtp_enabled, mtp_k = tel.mtp_k;
        pthread_mutex_unlock(&tel_lock);
        sb o = {0};
        sb_add(&o, "{\"object\":\"list\",\"data\":[{\"id\":"), json_quote(&o, alias);
        sb_fmt(&o,
               ",\"object\":\"model\",\"created\":%ld,\"owned_by\":\"eureka\","
               "\"backend\":\"%s\",\"architecture\":\"%s\","
               "\"dspark_enabled\":%s,\"dspark_tree\":%s,"
               "\"mtp_enabled\":%s,\"mtp_k\":%d}]}",
               (long)t_start, backend_kind, arch_name(),
               ds_en ? "true" : "false", ds_tr ? "true" : "false",
               mtp_en ? "true" : "false", mtp_k);
        json_reply(c, 200, o.p), free(o.p);
        return;
    }
    if (ear_dir && !strcmp(p, "/v1/audio/transcriptions")) {
        if (!post) return err_reply(c, 405, "invalid_request_error", "use POST");
        return handle_transcription(c, body);
    }
    if (tts_dir && !strcmp(p, "/v1/audio/speech")) {
        if (!post) return err_reply(c, 405, "invalid_request_error", "use POST");
        return handle_speech(c, body);
    }
    if (tts_dir && (!strcmp(p, "/v1/audio/voices") || !strcmp(p, "/voice/voices"))) {
        if (!get) return err_reply(c, 405, "invalid_request_error", "use GET");
        return handle_voice(c, "{\"op\":\"voices\"}");
    }
    if (tts_dir && !strcmp(p, "/voice/select")) {
        if (!post) return err_reply(c, 405, "invalid_request_error", "use POST");
        const char *err = NULL;
        jv *b = json_parse(body, &err);
        const jv *id = b ? json_get(b, "id") : NULL;
        if (!id || id->type != J_STR) return json_free(b), err_reply(c, 400, "invalid_request_error", "body must be {\"id\": \"<voice id>\"}");
        sb r = {0};
        sb_add(&r, "{\"op\":\"select\",\"id\":"), json_quote(&r, id->str), sb_addc(&r, '}');
        json_free(b), handle_voice(c, r.p), free(r.p);
        return;
    }
    if (!strcmp(p, "/v1/speak") || !strcmp(p, "/speak")) {
        if (!post) return err_reply(c, 405, "invalid_request_error", "use POST");
        if (tts_dir) return handle_speak_kokoro(c, body);
#ifdef LLB_HAS_SPEAK_ROUTE
        const char *const av[] = {speak_cmd, NULL};
        speak_cfg cfg = {.argv = av, .cpu = speak_cpu, .timeout_ms = speak_timeout_ms, .tmpdir = getenv("TMPDIR")};
        speak_sink sink = {.ctx = c, .send = speak_send_cb, .head = speak_head_cb};
        speak_route_handle(&cfg, &sink, body, strlen(body));
        return;
#else
        return err_reply(c, 503, "unavailable_error", "speech is not enabled on this backend");
#endif
    }
    if (!strcmp(p, "/v1/see") || !strcmp(p, "/see")) {
        if (!post) return err_reply(c, 405, "invalid_request_error", "use POST");
        return handle_see(c, body);
    }
    if (!strcmp(p, "/v1/hear") || !strcmp(p, "/hear")) {
        if (!post) return err_reply(c, 405, "invalid_request_error", "use POST");
        return handle_hear(c, body);
    }
    int comp = !strcmp(p, "/v1/completions") || !strcmp(p, "/completions");
    int chat = !strcmp(p, "/v1/chat/completions") || !strcmp(p, "/chat/completions");
    if (comp || chat) {
        if (!post) return err_reply(c, 405, "invalid_request_error", "use POST");
        return handle_generate(c, body, chat);
    }
    if (!strcmp(p, "/v1/decide") || !strcmp(p, "/decide")) {
        if (!post) return err_reply(c, 405, "invalid_request_error", "use POST");
        return handle_decide(c, body);
    }
    if (!strcmp(p, "/v1/minsky/status") || !strcmp(p, "/v1/minsky/session/status")) {
        if (!get) return err_reply(c, 405, "invalid_request_error", "use GET");
        return handle_minsky(c, "status", "{}", 1, 0);
    }
    if (!strcmp(p, "/v1/minsky/reset") || !strcmp(p, "/v1/minsky/session/reset")) {
        if (!post) return err_reply(c, 405, "invalid_request_error", "use POST");
        return handle_minsky(c, "reset", body, 1, 0);
    }
    if (!strcmp(p, "/v1/minsky/prefill")) {
        if (!post) return err_reply(c, 405, "invalid_request_error", "use POST");
        return handle_minsky(c, "prefill", body, 0, 1);
    }
    if (!strcmp(p, "/v1/minsky/frames/push") || !strcmp(p, "/v1/minsky/push")) {
        if (!post) return err_reply(c, 405, "invalid_request_error", "use POST");
        return handle_minsky(c, "push", body, 1, 0);
    }
    if (!strcmp(p, "/v1/minsky/frames/pop") || !strcmp(p, "/v1/minsky/pop")) {
        if (!post) return err_reply(c, 405, "invalid_request_error", "use POST");
        return handle_minsky(c, "pop", body, 1, 0);
    }
    if (!strcmp(p, "/v1/minsky/spill/load")) {
        if (!post) return err_reply(c, 405, "invalid_request_error", "use POST");
        return handle_minsky(c, "spill_load", body, 0, 0);
    }
    if (!strcmp(p, "/v1/minsky/registers") || !strcmp(p, "/v1/minsky/reg")) {
        if (!post) return err_reply(c, 405, "invalid_request_error", "use POST");
        return handle_minsky(c, "reg", body, 0, 0);
    }
    if (!strcmp(p, "/v1/minsky/generate")) {
        if (!post) return err_reply(c, 405, "invalid_request_error", "use POST");
        return handle_minsky(c, "generate", body, 1, 1);
    }
    err_reply(c, 404, "not_found_error", "File Not Found");
}

// ---- HTTP/1.1 Keep-Alive Connection Loop & CORS -----------------------------
static char *find_header(char *head, const char *name) {
    size_t n = strlen(name);
    for (char *l = strstr(head, "\r\n"); l; l = strstr(l + 2, "\r\n"))
        if (!strncasecmp(l + 2, name, n) && l[2 + n] == ':') {
            char *v = l + 3 + n;
            while (*v == ' ' || *v == '\t') v++;
            return v;
        }
    return NULL;
}

static int parse_content_length(const char *head, long *out) {
    int n = 0;
    for (const char *q = head; *q;) {
        const char *e = strchr(q, '\n');
        size_t L = e ? (size_t)(e - q) : strlen(q);
        if (L > 15 && !strncasecmp(q, "content-length:", 15)) n++;
        if (!e) break;
        q = e + 1;
    }
    *out = 0;
    if (n == 0) return 0;
    if (n > 1) return 1;
    char *cl = find_header((char *)head, "Content-Length");
    if (!cl) return 1;
    while (*cl == ' ' || *cl == '\t') cl++;
    errno = 0;
    char *end = NULL;
    long v = strtol(cl, &end, 10);
    if (errno || end == cl) return 1;
    while (*end == ' ' || *end == '\t') end++;
    if (*end != '\r' && *end != '\n' && *end != '\0') return 1;
    if (v < 0) return 1;
    if ((size_t)v > MAX_BODY) return 2;
    *out = v;
    return 0;
}

static int wait_in(int fd, int ms, int idle, int fresh) {
    double t_end = now() + ms / 1000.0, t_stop = 0;
    for (;;) {
        if (idle && stopping) {
            if (!fresh) return -1;
            if (!t_stop) t_stop = now() + 0.5;
            if (now() >= t_stop) return -1;
        }
        double left = t_end - now();
        if (left <= 0) return 0;
        struct pollfd pf = {.fd = fd, .events = POLLIN};
        int r = poll(&pf, 1, left > 0.1 ? 100 : (int)(left * 1000) + 1);
        if (r > 0 || (r < 0 && errno != EINTR)) return 1;
    }
}

static int count_header(const char *head, const char *name) {
    size_t n = strlen(name);
    int count = 0;
    for (const char *l = strstr(head, "\r\n"); l; l = strstr(l + 2, "\r\n")) {
        if (!strncasecmp(l + 2, name, n) && l[2 + n] == ':') count++;
    }
    return count;
}

static int header_val_checked(char *head, const char *name, char *out, size_t cap, int *truncated) {
    char *v = find_header(head, name);
    size_t n = 0;
    if (truncated) *truncated = 0;
    if (v) while (v[n] && v[n] != '\r' && v[n] != '\n') n++;
    while (n && (v[n - 1] == ' ' || v[n - 1] == '\t')) n--;
    if (n >= cap) {
        if (truncated) *truncated = 1;
        n = cap - 1;
    }
    if (n) memcpy(out, v, n);
    out[n] = 0;
    return v != NULL;
}

static int header_val(char *head, const char *name, char *out, size_t cap) {
    return header_val_checked(head, name, out, cap, NULL);
}

static int origin_ok(const char *o) {
    if (cors && !strcmp(cors, "*")) return 1;
    if (!strncasecmp(o, "tauri://", 8) || !strncasecmp(o, "file://", 7) || !strcmp(o, "null")) return 1;
    const char *h = !strncmp(o, "http://", 7) ? o + 7 : !strncmp(o, "https://", 8) ? o + 8 : NULL;
    static const char *locals[] = {"localhost", "127.0.0.1", "[::1]"};
    for (int i = 0; h && i < 3; i++) {
        size_t n = strlen(locals[i]);
        if (strncasecmp(h, locals[i], n)) continue;
        const char *r = h + n;
        if (*r == ':' && r[1]) for (r++; *r >= '0' && *r <= '9';) r++;
        if (!*r) return 1;
    }
    size_t n = strlen(o);
    for (const char *p = cors; p && *p;) {
        const char *e = strchr(p, ',');
        size_t k = e ? (size_t)(e - p) : strlen(p);
        if (k == n && !strncmp(p, o, n)) return 1;
        p += k + (e != NULL);
    }
    return 0;
}

static void *conn_main(void *arg) {
    Conn *c = arg;
    char *buf = malloc(MAX_HEAD + 1), *body = NULL;
    if (!buf) { close(c->fd), free(c), inflight--; return NULL; }
    size_t got = 0;
    for (int nreq = 1;; nreq++) {
        if (nreq > 1) {
            Conn n = {.fd = c->fd, .slot = -1, .id = ++req_seq};
            memcpy(n.ip, c->ip, sizeof n.ip);
            *c = n;
        }
        double t0 = now();
        int seen = got > 0, ka = keepalive_s > 0 && nreq < keepalive_max, forbid = 0;
        buf[got] = 0;
        char *end = strstr(buf, "\r\n\r\n");
        while (!end && got < MAX_HEAD) {
            int w = wait_in(c->fd, got || nreq == 1 ? IO_TIMEOUT_MS : keepalive_s * 1000, !got, nreq == 1);
            if (w <= 0) {
                c->close = 1;
                if (got && !w) err_reply(c, 408, "invalid_request_error", "timed out reading the request headers");
                goto done;
            }
            ssize_t k = recv(c->fd, buf + got, MAX_HEAD - got, 0);
            if (k <= 0) { c->close = 1; goto done; }
            seen = 1, got += (size_t)k, buf[got] = 0;
            end = strstr(buf, "\r\n\r\n");
        }
        c->close = 1;
        if (!end) { err_reply(c, 413, "invalid_request_error", "headers too large"); goto done; }
        *end = 0;
        char ver[16] = "", v[256];
        if (sscanf(buf, "%15s %255s %15s", c->method, c->path, ver) < 2) {
            err_reply(c, 400, "invalid_request_error", "bad request line");
            goto done;
        }
        if (strcmp(ver, "HTTP/1.1")) ka = 0;
        if (header_val(buf, "Connection", v, sizeof v) && strcasestr(v, "close")) ka = 0;
        if (api_key) {
            size_t kl = strlen(api_key);
            char *a = find_header(buf, "Authorization"), *x = find_header(buf, "X-Api-Key");
            if (a && !strncasecmp(a, "Bearer ", 7) && !strncmp(a + 7, api_key, kl) &&
                (a[7 + kl] == '\r' || a[7 + kl] == '\n' || a[7 + kl] == 0)) c->authed = 1;
            if (x && !strncmp(x, api_key, kl) && (x[kl] == '\r' || x[kl] == '\n' || x[kl] == 0)) c->authed = 1;
        }
        char *te = find_header(buf, "Transfer-Encoding");
        if (te && !strncasecmp(te, "chunked", 7)) {
            err_reply(c, 411, "invalid_request_error", "chunked request bodies are not supported; send Content-Length");
            goto done;
        }
        long len = 0;
        int clr = parse_content_length(buf, &len);
        if (clr == 1) { err_reply(c, 400, "invalid_request_error", "invalid Content-Length (duplicate, non-numeric, or trailing garbage)"); goto done; }
        if (clr == 2) { err_reply(c, 413, "invalid_request_error", "body too large"); goto done; }
        if (!cors || strcmp(cors, "none")) {
            int n_orig = count_header(buf, "Origin");
            if (n_orig > 1) {
                forbid = 1;
            } else if (n_orig == 1) {
                int orig_trunc = 0;
                header_val_checked(buf, "Origin", v, sizeof v, &orig_trunc);
                if (orig_trunc || !origin_ok(v)) forbid = 1;
                else if (!cors || !strcmp(cors, "*")) snprintf(c->cors, sizeof c->cors, "Access-Control-Allow-Origin: *\r\n");
                else snprintf(c->cors, sizeof c->cors, "Access-Control-Allow-Origin: %s\r\nVary: Origin\r\n", v);
            } else if (!cors || !strcmp(cors, "*")) {
                snprintf(c->cors, sizeof c->cors, "Access-Control-Allow-Origin: *\r\n");
            }
            header_val(buf, "Access-Control-Request-Headers", c->acrh, sizeof c->acrh);
            for (char *q = c->acrh; *q; q++)
                if (!(*q == '-' || *q == ',' || *q == ' ' || (*q >= '0' && *q <= '9') || ((*q | 32) >= 'a' && (*q | 32) <= 'z'))) *q = '_';
        }
        size_t hn = (size_t)(end + 4 - buf), have = got - hn;
        if (have > (size_t)len) have = (size_t)len;
        if (have < (size_t)len && header_val(buf, "Expect", v, sizeof v) && !strcasecmp(v, "100-continue") &&
            send_all(c->fd, "HTTP/1.1 100 Continue\r\n\r\n", 25)) {
            c->broken = 1;
            goto done;
        }
        body = malloc((size_t)len + 1);
        if (!body) {
            err_reply(c, 503, "server_error", "out of memory reading request body");
            goto done;
        }
        memcpy(body, buf + hn, have);
        got -= hn + have;
        memmove(buf, buf + hn + have, got);
        while (have < (size_t)len) {
            int w = wait_in(c->fd, IO_TIMEOUT_MS, 0, 0);
            ssize_t k = w > 0 ? recv(c->fd, body + have, (size_t)len - have, 0) : 0;
            if (k <= 0) {
                if (!w) err_reply(c, 408, "invalid_request_error", "timed out reading the request body");
                goto done;
            }
            have += (size_t)k;
        }
        body[len] = 0, c->close = !ka;
        if (forbid) err_reply(c, 403, "permission_error", "cross-origin request refused: llb-serve allows local origins only (see --cors)");
        else route(c, body);
    done:
        if (seen) {
            char sl[24] = "";
            if (n_slots * n_banks > 1 && c->slot >= 0) snprintf(sl, sizeof sl, " slot=%d", c->slot);
            logf_("#%ld %s \"%s %s\" %d %ldB %.1fms prompt=%d gen=%d%s%s%s%s", c->id, c->ip, c->method, c->path,
                  c->status, c->bytes, (now() - t0) * 1000, c->prompt_n, c->gen_n, c->stream ? " stream" : "",
                  c->broken ? " client-gone" : "", sl, nreq > 1 ? " reused" : "");
        }
        free(body), body = NULL;
        if (c->close || c->broken || stopping) break;
    }
    shutdown(c->fd, SHUT_WR), close(c->fd), free(buf), free(c);
    inflight--;
    return NULL;
}

static void on_signal(int s) {
    (void)s;
    stopping++;
    if (write(wake[1], "x", 1) < 0) {}
}

static void *parent_watch_main(void *arg) {
    int pfd = *(int *)arg;
    free(arg);
    struct pollfd pf = {.fd = pfd, .events = POLLIN};
    while (!stopping) {
        int r = poll(&pf, 1, 1000);
        if (r > 0 && (pf.revents & (POLLHUP | POLLERR | POLLNVAL | POLLIN))) {
            char b[16];
            if (read(pfd, b, sizeof b) <= 0) {
                logf_("supervisor parent-fd %d closed; initiating clean shutdown", pfd);
                on_signal(SIGTERM);
                break;
            }
        }
    }
    return NULL;
}

static void *watchdog_main(void *arg) {
    (void)arg;
    while (!stopping) {
        usleep(500000);
        for (int i = 0; i < n_slots; i++) {
            Slot *x = &slots[i];
            pthread_mutex_lock(&q_lock);
            if (!x->busy || x->dead || x->pid <= 0) { pthread_mutex_unlock(&q_lock); continue; }
            double idle = now() - x->t_last;
            if (engine_timeout_s > 0 && idle > engine_timeout_s) {
                logf_("watchdog: engine[%d] silent %.0fs (limit %ds) — killing pid %d", i, idle, engine_timeout_s, (int)x->pid);
                kill(x->pid, SIGKILL), x->dead = 1;
                notify_waiters_locked();
            }
            pthread_mutex_unlock(&q_lock);
        }
    }
    return NULL;
}

static void usage(const char *a0) {
    fprintf(stderr,
        "usage: %s [--decide-path | --exact | --canon] [--prefill exact|fast] [--prefix-cache] [--host H] [--port P] [--alias NAME]\n"
        "          [--api-key KEY | --api-key-env VAR] [--reasoning on|off] [--engine-grammar | --structured TOK.BIN]\n"
        "          [--inkling] [--dspark | --no-dspark | --dspark-tree] [--qwen4] [--gemma4] [--template NAME]\n"
        "          [--parent-fd FD] [--mmproj PATH | --vis-tower CUDAVIS_CLI --vis-mmproj PATH] [--vis-idle-seconds S]\n"
        "          [--parallel N] [--banks B] [--native-batch N [--native-cont]] [--head PATH] [--heads SPEC] [--discipline strict|normal]\n"
        "          [--tts DIR] [--ear DIR [--ear-llm-cpu]] [--whisper BIN --whisper-model PATH] --engine PATH [-- ENGINE ARGS...]\n", a0);
    exit(2);
}

int main(int argc, char **argv) {
    const char *engine = NULL;
    char **eargs = NULL;
    int ean = 0, explicit_mm_max = 0, explicit_body_mb = 0;
    mm_caps_default(&mmc);
    for (int i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (!strcmp(a, "--version")) return printf("llb-serve %s (git %s)\n", LLB_SERVE_VERSION, LLB_GIT), 0;
        if (!strcmp(a, "--")) { eargs = argv + i + 1, ean = argc - i - 1; break; }
        if (!strcmp(a, "--decide-path")) { decide_path = 1, exact_forced = 0; continue; }
        if (!strcmp(a, "--exact") || !strcmp(a, "--canon")) { decide_path = 0, exact_forced = 1; continue; }
        if (!strcmp(a, "--prefix-cache")) { prefix_cache = 1; continue; }
        if (!strcmp(a, "--engine-grammar")) { structured_on = 1, engine_grammar_req = 1; continue; }
        if (!strcmp(a, "--native-cont")) { native_cont = 1; continue; }
        if (!strcmp(a, "--ear-llm-cpu")) { ear_llm_cpu = 1; continue; }
        if (!strcmp(a, "--vis-preload")) { vis_preload = 1; continue; }
        if (!strcmp(a, "--qwen4")) { qwen4_mode = 1; continue; }
        if (!strcmp(a, "--gemma4")) { gemma4_mode = 1; continue; }
        if (!strcmp(a, "--inkling")) { inkling_mode = 1; continue; }
        if (!strcmp(a, "--dspark")) { dspark_mode = 1; continue; }
        if (!strcmp(a, "--no-dspark")) { dspark_mode = 0; continue; }
        if (!strcmp(a, "--dspark-tree")) { dspark_mode = 2; continue; }
#ifdef LLB_HAS_SPEAK_ROUTE
        if (!strcmp(a, "--speak-gpu")) { speak_cpu = 0; continue; }
#endif
        if (!strcmp(a, "--prefill")) {
            if (i + 1 >= argc || (strcmp(argv[i + 1], "exact") && strcmp(argv[i + 1], "fast")))
                fprintf(stderr, "serve: --prefill takes exact|fast\n"), exit(2);
            prefill_fast = !strcmp(argv[++i], "fast");
            if (!prefill_fast) exact_forced = 1, decide_path = 0;
            continue;
        }
        if (i + 1 >= argc) usage(argv[0]);
        if (!strcmp(a, "--host")) host = argv[++i];
        else if (!strcmp(a, "--port")) port = atoi(argv[++i]);
        else if (!strcmp(a, "--alias")) alias = argv[++i];
        else if (!strcmp(a, "--engine")) engine = argv[++i];
        else if (!strcmp(a, "--api-key")) api_key = argv[++i];
        else if (!strcmp(a, "--api-key-env")) api_key = getenv(argv[++i]);
        else if (!strcmp(a, "--parent-fd")) parent_fd = atoi(argv[++i]);
        else if (!strcmp(a, "--reasoning")) think_default = strcmp(argv[++i], "off") != 0;
        else if (!strcmp(a, "--template")) {
            const char *tv = argv[++i];
            if (!strcmp(tv, "inkling")) inkling_mode = 1;
            else if (!strcmp(tv, "gemma4")) gemma4_mode = 1;
            else if (!strcmp(tv, "qwen4")) qwen4_mode = 1;
        } // qwen3.5 / qwen4 / inkling / gemma4 template selector
        else if (!strcmp(a, "--chat-max-tokens")) chat_default_n = atoi(argv[++i]);
        else if (!strcmp(a, "--drain-seconds")) drain_s = atoi(argv[++i]);
        else if (!strcmp(a, "--parallel") || !strcmp(a, "-np")) n_slots = atoi(argv[++i]);
        else if (!strcmp(a, "--native-batch")) native_batch = atoi(argv[++i]);
        else if (!strcmp(a, "--head") || !strcmp(a, "--head-gguf")) setenv("LLB_HEAD_GGUF", argv[++i], 1);
        else if (!strcmp(a, "--heads")) setenv("LLB_HEADS", argv[++i], 1);
        else if (!strcmp(a, "--discipline")) {
            const char *v = argv[++i];
            if (strcmp(v, "strict") && strcmp(v, "normal")) usage(argv[0]);
            setenv("LLB_DISCIPLINE", v, 1);
        } else if (!strcmp(a, "--structured")) structured_on = 1, setenv("LLB_TOKENIZER", argv[++i], 1);
        else if (!strcmp(a, "--max-body-mb")) MAX_BODY = (size_t)atoi(argv[++i]) << 20, explicit_body_mb = 1;
        else if (!strcmp(a, "--max-conns")) max_conns = atoi(argv[++i]);
        else if (!strcmp(a, "--send-timeout")) send_timeout_s = atoi(argv[++i]);
        else if (!strcmp(a, "--engine-timeout")) engine_timeout_s = atoi(argv[++i]);
        else if (!strcmp(a, "--mm")) { const char *v = argv[++i]; mmc.images = !!strstr(v, "image"), mmc.audio = !!strstr(v, "audio"); }
        else if (!strcmp(a, "--mm-remote")) { const char *v = argv[++i]; mmc.allow_remote = !strcmp(v, "on") || !strcmp(v, "private"); mmc.allow_private = !strcmp(v, "private"); }
        else if (!strcmp(a, "--mm-max-image-mb")) mmc.image_bytes = (size_t)atoi(argv[++i]) << 20;
        else if (!strcmp(a, "--mm-max-images")) mmc.max_images = atoi(argv[++i]), explicit_mm_max = 1;
        else if (!strcmp(a, "--banks")) n_banks = atoi(argv[++i]);
        else if (!strcmp(a, "--affinity-min")) affinity_min = atol(argv[++i]);
        else if (!strcmp(a, "--glue-pack")) glue_pack = argv[++i];
        else if (!strcmp(a, "--glue-rows")) glue_rows = argv[++i];
        else if (!strcmp(a, "--glue-python")) glue_py = argv[++i];
        else if (!strcmp(a, "--glue-cache")) glue_cache = argv[++i];
        else if (!strcmp(a, "--keepalive-seconds")) keepalive_s = atoi(argv[++i]);
        else if (!strcmp(a, "--cors")) cors = argv[++i];
        else if (!strcmp(a, "--tts")) tts_dir = argv[++i];
        else if (!strcmp(a, "--ear")) ear_dir = argv[++i];
        else if (!strcmp(a, "--mmproj")) vis_mmproj = argv[++i];
        else if (!strcmp(a, "--vis-tower")) vis_tower = argv[++i];
        else if (!strcmp(a, "--vis-mmproj")) vis_mmproj = argv[++i];
        else if (!strcmp(a, "--vis-idle-seconds") || !strcmp(a, "--vis-idle-s")) vis_idle_s = atoi(argv[++i]);
        else if (!strcmp(a, "--vis-max-tokens")) vis_max_tokens = atoi(argv[++i]);
        else if (!strcmp(a, "--whisper")) whisper_bin = argv[++i];
        else if (!strcmp(a, "--whisper-model")) whisper_model = argv[++i];
        else if (!strcmp(a, "--whisper-port")) whisper_port = atoi(argv[++i]);
        else if (!strcmp(a, "--hear-model")) hear_model_override = argv[++i];
        else if (!strcmp(a, "--cowrie-state-dir")) setenv("LLB_COWRIE_STATE_DIR", argv[++i], 1);
        else if (!strcmp(a, "--cowrie-lib")) setenv("COWRIE_LIB", argv[++i], 1);
        else if (!strcmp(a, "--mtp")) setenv("LLB_Q4_MTP", argv[++i], 1);
        else if (!strcmp(a, "--mtp-k")) setenv("LLB_Q4_MTP_K", argv[++i], 1);
        else if (!strcmp(a, "--mtp-margin")) setenv("LLB_Q4_MTP_MARGIN", argv[++i], 1);
        else if (!strcmp(a, "--moe-k")) setenv("LLB_Q4_MOE_K", argv[++i], 1);
        else if (!strcmp(a, "--ple")) setenv("LLB_Q4_PLE", argv[++i], 1);
#ifdef LLB_HAS_SPEAK_ROUTE
        else if (!strcmp(a, "--speak-cmd")) speak_cmd = argv[++i];
        else if (!strcmp(a, "--speak-timeout")) speak_timeout_ms = atoi(argv[++i]);
#endif
        else usage(argv[0]);
    }

    if (!engine || port <= 0 || port > 65535 || chat_default_n < 1 || n_slots < 1 || n_slots > 64 ||
        n_banks < 1 || n_banks > 16 || keepalive_s < 0 || keepalive_s > 3600 || (cors && !*cors))
        usage(argv[0]);
    if (glue_pack && (!glue_rows || !glue_cache)) fprintf(stderr, "serve: --glue-pack needs --glue-rows and --glue-cache\n"), exit(2);
    if (vis_tower && !vis_mmproj) fprintf(stderr, "serve: --vis-tower and --vis-mmproj go together\n"), exit(2);

    static char auto_vis_bin[4096];
    if (vis_mmproj && !vis_tower) {
        const char *env_vt = getenv("LLB_VIS_TOWER");
        if (env_vt && *env_vt && !access(env_vt, X_OK)) vis_tower = env_vt;
        else {
            self_sibling("cudavis-cli", auto_vis_bin, sizeof auto_vis_bin, engine);
            if (!*auto_vis_bin || access(auto_vis_bin, X_OK))
                fprintf(stderr, "serve: --mmproj %s given, but cudavis-cli not found beside %s\n", vis_mmproj, engine), exit(2);
            vis_tower = auto_vis_bin;
        }
    }
    if (vis_tower) {
        mmc.images = 1;
        if (mmc.image_bytes < (20u << 20)) mmc.image_bytes = 20u << 20;
        if (mmc.total_bytes < (48u << 20)) mmc.total_bytes = 48u << 20;
        if (!explicit_mm_max && mmc.max_images < 16) mmc.max_images = 16;
        if (!explicit_body_mb && MAX_BODY < (64u << 20)) MAX_BODY = 64u << 20;
        if (sha256_file_c(vis_mmproj, vis_mmsha) != 0) fprintf(stderr, "serve: cannot hash --vis-mmproj %s\n", vis_mmproj), exit(2);
        setenv("LLB_VIS_MMPROJ_SHA256", vis_mmsha, 1);
        fprintf(stderr, "serve: resident vision tower %s, mmproj %s (sha256 %.12s..., idle %ds)\n", vis_tower, vis_mmproj, vis_mmsha, vis_idle_s);
    } else unsetenv("LLB_VIS_MMPROJ_SHA256");

    if (ear_dir) {
        mmc.audio = 1;
        if (!explicit_body_mb && MAX_BODY < (16u << 20)) MAX_BODY = 16u << 20;
    }
    if (!explicit_body_mb && getenv("LLB_HEAR_SCRIPT") && MAX_BODY < (26u << 20)) MAX_BODY = 26u << 20;
    if (n_banks > 1) { char nb[16]; snprintf(nb, sizeof nb, "%d", n_banks); setenv("LLB_BANKS", nb, 1); }
    else unsetenv("LLB_BANKS");
    if (native_batch < 0 || native_batch > 8 || (native_batch > 1 && n_banks > 1))
        fprintf(stderr, "serve: --native-batch takes 0..8 and no --banks\n"), exit(2);
    if (native_cont && native_batch < 2) fprintf(stderr, "serve: --native-cont needs --native-batch N\n"), exit(2);
    if (native_cont) setenv("LLB_BATCH_OOO", "1", 1); else unsetenv("LLB_BATCH_OOO");
    if (native_batch > 1) { char nb[16]; snprintf(nb, sizeof nb, "%d", native_batch); setenv("LLB_BATCH", nb, 1); }
    else unsetenv("LLB_BATCH");
    if (!getenv("LLB_GGUF")) {
        for (int i = 0; i < ean; i++) {
            if (!strcmp(eargs[i], "--inkling") && i + 1 < ean && eargs[i + 1][0] != '-') {
                setenv("LLB_GGUF", eargs[i + 1], 1);
                inkling_mode = 1;
                break;
            }
            if (eargs[i][0] != '-' && (path_ends_with_ci(eargs[i], ".strata") || gg_is_inkling(eargs[i]))) {
                setenv("LLB_GGUF", eargs[i], 1);
                inkling_mode = 1;
                break;
            }
        }
    }
    if (!getenv("LLB_GGUF")) fprintf(stderr, "serve: LLB_GGUF is unset (the engine will refuse)\n"), exit(2);
    for (int i = 0; i < ean; i++) {
        if (!strcmp(eargs[i], "--inkling") || path_ends_with_ci(eargs[i], ".strata") ||
            (eargs[i][0] != '-' && path_ends_with_ci(eargs[i], ".eukc") && gg_is_inkling(eargs[i]))) inkling_mode = 1;
        if (!strcmp(eargs[i], "--gemma4")) gemma4_mode = 1;
        if (!strcmp(eargs[i], "--qwen4")) qwen4_mode = 1;
    }
    if (!inkling_mode && gg_is_inkling(getenv("LLB_GGUF"))) inkling_mode = 1;
    if (!qwen4_mode && !inkling_mode && gg_is_qwen4exp(getenv("LLB_GGUF"))) qwen4_mode = 1;
    if (!gemma4_mode && !qwen4_mode && !inkling_mode && gg_is_gemma4(getenv("LLB_GGUF"))) gemma4_mode = 1;

    const char *ebase = strrchr(engine, '/');
    ebase = ebase ? ebase + 1 : engine;
    if (strstr(ebase, "vulkan")) backend_kind = "vulkan";
    else if (strstr(ebase, "metal") || strstr(ebase, "sys1mac")) backend_kind = "metal";
    else if (strstr(ebase, "gpu") || strstr(ebase, "cuda") || strstr(ebase, "llb-engine") || strstr(ebase, "qwen4")) backend_kind = "cuda";
    else backend_kind = "cpu";

    int is_vk_or_cpu = (!strcmp(backend_kind, "vulkan") || !strcmp(backend_kind, "cpu"));
    if (inkling_mode || dspark_mode >= 0) {
        if (dspark_mode == 0) {
            setenv("LLB_INKLING_DSPARK", "0", 1);
            setenv("LLB_INKLING_DSPARK_TREE", "0", 1);
        } else if (dspark_mode == 1) {
            setenv("LLB_INKLING_DSPARK", "1", 1);
            setenv("LLB_INKLING_DSPARK_TREE", "0", 1);
        } else if (dspark_mode == 2) {
            setenv("LLB_INKLING_DSPARK", "1", 1);
            setenv("LLB_INKLING_DSPARK_TREE", "1", 1);
        } else if (exact_forced || is_vk_or_cpu) {
            if (exact_forced) setenv("LLB_EXACT", "1", 1);
            setenv("LLB_INKLING_DSPARK", "0", 1);
            setenv("LLB_INKLING_DSPARK_TREE", "0", 1);
        } else {
            // Default lossless on-GPU DSpark ON in fast mode on CUDA (overrideable via --no-dspark or LLB_INKLING_DSPARK=0).
            setenv("LLB_INKLING_DSPARK", "1", 0);
            setenv("LLB_INKLING_DSPARK_TREE", "0", 0);
        }
        const char *ds_env = getenv("LLB_INKLING_DSPARK");
        const char *dt_env = getenv("LLB_INKLING_DSPARK_TREE");
        tel.dspark_enabled = (ds_env && strcmp(ds_env, "0") != 0 && strcmp(ds_env, "off") != 0);
        tel.dspark_tree = tel.dspark_enabled && (dt_env && strcmp(dt_env, "0") != 0 && strcmp(dt_env, "off") != 0);
    }
    if (qwen4_mode) {
        if (exact_forced) {
            setenv("LLB_EXACT", "1", 1);
            setenv("LLB_Q4_MTP_K", "0", 0);
        } else {
            // Default lossless Top-8 Native MTP K=4 in fast mode (overrideable via --mtp-k 0 or LLB_Q4_MTP_K=0).
            setenv("LLB_Q4_MTP_K", "4", 0);
        }
        const char *mk = getenv("LLB_Q4_MTP_K");
        int kv = (mk && *mk) ? atoi(mk) : 0;
        tel.mtp_k = kv > 0 ? kv : 0;
        tel.mtp_enabled = (!is_vk_or_cpu && tel.mtp_k > 0) ? 1 : 0;
    }

    const char *mpe = getenv("LLB_METRICS_PORT");
    if (mpe && *mpe && n_slots > 1) {
        metrics_base = atoi(mpe);
        if (metrics_base <= 0 || metrics_base + n_slots - 1 > 65535 || (port >= metrics_base && port < metrics_base + n_slots))
            fprintf(stderr, "serve: LLB_METRICS_PORT=%s with --parallel %d conflicts with --port %d\n", mpe, n_slots, port), exit(2);
    }

    // Default to fast mode (Tolerance Doctrine) when GGUF supports fast prefill, unless --exact/--canon was requested.
    char why[320];
    if (!exact_forced) setenv("LLB_PF_SSMQ8", "1", 0);
    if (prefill_fast && fast_unsupported(getenv("LLB_GGUF"), why, sizeof why))
        fprintf(stderr, "serve: --prefill fast refused for this model (%s)\n", why), exit(2);
    if (decide_path < 0) decide_path = !exact_forced && !fast_unsupported(getenv("LLB_GGUF"), why, sizeof why);
    else if (decide_path > 0 && fast_unsupported(getenv("LLB_GGUF"), why, sizeof why)) {
        fprintf(stderr, "serve: --decide-path refused for this model (%s): serving --exact\n", why);
        decide_path = 0;
    }

    if (!alias) {
        const char *g = getenv("LLB_GGUF"), *s = strrchr(g, '/');
        alias = s ? s + 1 : g;
    }
    char *defargs[] = {"--threads", "16", "--", getenv("SYS1_SIDECAR"), "0", "--steps", "4096"};
    char *inkargs[] = {"--inkling", (char *)getenv("LLB_GGUF"), "--ctx", "8192", "--serve-stdio"};
    char *g4args[]  = {"--gemma4", "--ctx", "8192"};
#ifdef __APPLE__
    char *q4args[]  = {"--serve", "--ctx", "8192"};
    char q4_metal_path[512];
    if (qwen4_mode && !strstr(engine, "eureka-qwen4-metal")) {
        // Auto-resolve native Metal 4 Qwen4 engine beside llb-serve or in build_metal/
        const char *sl = strrchr(engine, '/');
        if (sl && (size_t)(sl - engine) + 32 < sizeof q4_metal_path) {
            snprintf(q4_metal_path, sizeof q4_metal_path, "%.*s/eureka-qwen4-metal", (int)(sl - engine), engine);
            if (access(q4_metal_path, X_OK) == 0) engine = q4_metal_path;
        }
        if (engine != q4_metal_path && access("build_metal/eureka-qwen4-metal", X_OK) == 0)
            engine = "build_metal/eureka-qwen4-metal";
    }
#else
    char *q4args[]  = {"--qwen4", "--ctx", "8192"};
#endif
    if (!eargs) {
        if (inkling_mode) { eargs = inkargs; ean = 5; }
        else if (qwen4_mode) { eargs = q4args; ean = 3; }
        else if (gemma4_mode) { eargs = g4args; ean = 3; }
        else {
            if (!defargs[3]) fprintf(stderr, "serve: no engine args and SYS1_SIDECAR unset\n"), exit(2);
            eargs = defargs, ean = 7;
        }
    }
    for (int i = 0; i + 1 < ean; i++)
        if ((!strcmp(eargs[i], "--steps") || !strcmp(eargs[i], "--ctx")) && atoi(eargs[i + 1]) > 0) tel.kv_cap = atoi(eargs[i + 1]);
    const char *kvt = getenv("LLB_KV_TYPE");
    if (kvt && *kvt) snprintf(tel.kv_dtype, sizeof tel.kv_dtype, "%s", kvt);
    else if (getenv("LLB_KV_Q8") && atoi(getenv("LLB_KV_Q8")) == 1) snprintf(tel.kv_dtype, sizeof tel.kv_dtype, "q8_0");
    else if (getenv("LLB_KV_F16") && atoi(getenv("LLB_KV_F16")) == 1) snprintf(tel.kv_dtype, sizeof tel.kv_dtype, "f16");

    const char *pc_env = getenv("LLB_PREFIX_CACHE");
    if (pc_env && !strcmp(pc_env, "1")) prefix_cache = 1;
    const char *csd_env = getenv("LLB_COWRIE_STATE_DIR");
    if (csd_env && *csd_env) {
        snprintf(tel.cowrie_state_dir, sizeof tel.cowrie_state_dir, "%s", csd_env);
        if (!pc_env || strcmp(pc_env, "0") != 0) prefix_cache = 1;
    }
    const EurekaCowrieApi *cw = eureka_cowrie_get();
    if (cw && cw->sp_ready) {
        tel.cowrie_shani = cw->has_shani ? (cw->has_shani() != 0) : 0;
        if (tel.cowrie_state_dir[0]) tel.cowrie_enabled = 1;
    }

    char **ev = calloc((size_t)ean + 2, sizeof *ev);
    ev[0] = (char *)engine;
    memcpy(ev + 1, eargs, sizeof *ev * (size_t)ean);

    signal(SIGPIPE, SIG_IGN);
    if (pipe_cloexec(wake)) perror("pipe"), exit(1);
    struct sigaction sa = {.sa_handler = on_signal};
    sigaction(SIGINT, &sa, NULL), sigaction(SIGTERM, &sa, NULL);

    if (parent_fd >= 0) {
        fcntl(parent_fd, F_SETFD, FD_CLOEXEC);
        int *parg = malloc(sizeof *parg);
        *parg = parent_fd;
        pthread_t pt;
        if (!pthread_create(&pt, NULL, parent_watch_main, parg)) pthread_detach(pt);
    }

    struct addrinfo hints = {.ai_family = AF_UNSPEC, .ai_socktype = SOCK_STREAM, .ai_flags = AI_PASSIVE}, *ai;
    char ps[16];
    snprintf(ps, sizeof ps, "%d", port);
    if (getaddrinfo(host, ps, &hints, &ai)) fprintf(stderr, "serve: cannot resolve %s\n", host), exit(2);
    int ls = socket(ai->ai_family, SOCK_STREAM, 0), one = 1;
    if (ls >= 0) fcntl(ls, F_SETFD, FD_CLOEXEC);
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    if (ls < 0 || bind(ls, ai->ai_addr, ai->ai_addrlen) || listen(ls, 64))
        fprintf(stderr, "serve: cannot listen on %s:%d: %s\n", host, port, strerror(errno)), exit(2);
    freeaddrinfo(ai);

    t_start = time(NULL);
    engine_argv = ev;
    slots = calloc((size_t)n_slots, sizeof *slots);
    for (int i = 0; i < n_slots; i++) {
        slots[i].idx = i;
        slots[i].bk = calloc((size_t)n_banks, sizeof(Bank));
        engine_start(&slots[i], ev);
    }
    pthread_t wd;
    if (!pthread_create(&wd, NULL, watchdog_main, NULL)) pthread_detach(wd);
    if (tts_dir) tts_start(ls);
    if (ear_dir) ear_start(ls);
    if (glue_pack) glue_start();
    if (vis_tower && vis_preload) { pthread_mutex_lock(&vis_lock); vis_daemon_start_locked(); pthread_mutex_unlock(&vis_lock); }
    whisper_start();
    see_cfg_init(), hear_cfg_init();
    logf_("listening on http://%s:%d model=%s backend=%s arch=%s engine=%s slots=%d mode=%s%s%s",
          host, port, alias, backend_kind, arch_name(), engine, n_slots, (decide_path > 0 || prefill_fast) ? "fast" : "exact",
          structured_on ? " structured=on" : "",
          inkling_mode ? (tel.dspark_enabled ? (tel.dspark_tree ? " dspark=tree16" : " dspark=block8") : " dspark=off") : "");

    while (!stopping) {
        struct pollfd pf[2] = {{.fd = ls, .events = POLLIN}, {.fd = wake[0], .events = POLLIN}};
        if (poll(pf, 2, 1000) < 0 && errno != EINTR) break;
        for (int i = 0; i < n_slots; i++) {
            Slot *x = &slots[i];
            int st;
            pthread_mutex_lock(&q_lock);
            if (x->pid > 0 && waitpid(x->pid, &st, WNOHANG) == x->pid) {
                x->pid = -x->pid, x->status = st, x->dead = 1;
                ready_check();
                logf_("engine[%d] exited (status %d)%s", i, st, all_dead() ? " — serving 503" : "");
                notify_waiters_locked();
            }
            pthread_mutex_unlock(&q_lock);
        }
        pthread_mutex_lock(&q_lock);
        if (all_dead()) engine_dead = 1;
        pthread_mutex_unlock(&q_lock);
        if (whisper_pid > 0) {
            int st;
            if (waitpid(whisper_pid, &st, WNOHANG) == whisper_pid) whisper_pid = -1, logf_("whisper-server exited (%d)", st);
        }
        if (!(pf[0].revents & POLLIN)) continue;
        struct sockaddr_storage sa2;
        socklen_t sl = sizeof sa2;
        int fd = accept(ls, (struct sockaddr *)&sa2, &sl);
        if (fd < 0) continue;
        fcntl(fd, F_SETFD, FD_CLOEXEC);
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        struct timeval stv = {.tv_sec = send_timeout_s, .tv_usec = 0};
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &stv, sizeof stv);
        if (max_conns > 0 && atomic_load(&inflight) >= max_conns) {
            static const char busy_body[] = "{\"error\":{\"message\":\"server is at its connection limit\",\"type\":\"unavailable_error\"}}";
            char b[320];
            int n = snprintf(b, sizeof b, "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n%s",
                             strlen(busy_body), busy_body);
            send(fd, b, (size_t)n, MSG_NOSIGNAL), close(fd);
            continue;
        }
        Conn *c = calloc(1, sizeof *c);
        c->fd = fd, c->slot = -1, c->id = ++req_seq;
        if (sa2.ss_family == AF_INET) inet_ntop(AF_INET, &((struct sockaddr_in *)&sa2)->sin_addr, c->ip, sizeof c->ip);
        else inet_ntop(AF_INET6, &((struct sockaddr_in6 *)&sa2)->sin6_addr, c->ip, sizeof c->ip);
        inflight++;
        pthread_t t;
        pthread_attr_t at;
        pthread_attr_init(&at), pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
        if (pthread_create(&t, &at, conn_main, c)) close(fd), free(c), inflight--;
        pthread_attr_destroy(&at);
    }

    close(ls);
    logf_("shutdown: draining %d in-flight (%d queued)", (int)inflight, (int)queued);
    double td = now();
    while (inflight > 0 && now() - td < drain_s && stopping < 2) usleep(20000);
    closing = 1;
    pthread_mutex_lock(&q_lock);
    notify_waiters_locked();
    pthread_mutex_unlock(&q_lock);
    for (int round = 0; round < 2; round++) {
        int sig = round ? SIGKILL : SIGTERM, n = 0;
        pthread_mutex_lock(&q_lock);
        for (int i = 0; i < n_slots; i++) if (slots[i].busy && slots[i].pid > 0) kill(slots[i].pid, sig), n++;
        pthread_mutex_unlock(&q_lock);
        if (!n) break;
        for (double tw = now(); now() - tw < 10; usleep(20000)) {
            int busy = 0;
            pthread_mutex_lock(&q_lock);
            for (int i = 0; i < n_slots; i++) busy |= slots[i].busy;
            pthread_mutex_unlock(&q_lock);
            if (!busy) break;
        }
    }
    pthread_mutex_lock(&q_lock);
    for (int i = 0; i < n_slots; i++) slots[i].busy = 1;
    pthread_mutex_unlock(&q_lock);
    if (inflight == 0) for (int i = 0; i < n_slots; i++) fclose(slots[i].in);
    if (glue_pid > 0) fclose(glue_in), waitpid(glue_pid, NULL, 0);
    pthread_mutex_lock(&vis_lock);
    vis_daemon_stop_locked();
    pthread_mutex_unlock(&vis_lock);
    for (int i = 0; i < n_slots; i++) {
        pid_t pid = slots[i].pid < 0 ? -slots[i].pid : slots[i].pid;
        int st = slots[i].status, rc = slots[i].pid < 0 ? pid : -1;
        double eof_s = !slots[i].ready || stopping >= 2 ? 0 : 30;
        for (double tw = now(); rc != pid && now() - tw < eof_s; usleep(50000))
            if ((rc = waitpid(pid, &st, WNOHANG)) == pid) break;
        if (rc != pid && (rc = waitpid(pid, &st, WNOHANG)) != pid) {
            kill(pid, SIGTERM);
            for (double tw = now(); rc != pid && now() - tw < 10; usleep(50000)) rc = waitpid(pid, &st, WNOHANG);
            if (rc != pid) kill(pid, SIGKILL), waitpid(pid, &st, 0);
        }
        logf_("shutdown complete: drained in %.1f ms, engine[%d] exit %s %d",
              (now() - td) * 1000, i, WIFEXITED(st) ? "rc" : "signal", WIFEXITED(st) ? WEXITSTATUS(st) : WTERMSIG(st));
    }
    if (tts_dir && tts_pid > 0) {
        pthread_mutex_lock(&tts_lock);
        fclose(tts_in);
        int st = 0, rc = -1;
        for (double tw = now(); now() - tw < 10; usleep(50000)) if ((rc = waitpid(tts_pid, &st, WNOHANG)) == tts_pid) break;
        if (rc != tts_pid) kill(tts_pid, SIGTERM), waitpid(tts_pid, &st, 0);
        pthread_mutex_unlock(&tts_lock);
    }
    if (ear_dir && ear_pid > 0) {
        pthread_mutex_lock(&ear_lock);
        fclose(ear_in);
        int st = 0, rc = -1;
        for (double tw = now(); now() - tw < 10; usleep(50000)) if ((rc = waitpid(ear_pid, &st, WNOHANG)) == ear_pid) break;
        if (rc != ear_pid) kill(ear_pid, SIGTERM), waitpid(ear_pid, &st, 0);
        pthread_mutex_unlock(&ear_lock);
    }
    if (see_w.pid > 0) { pthread_mutex_lock(&see_lock); see_worker_stop(); pthread_mutex_unlock(&see_lock); }
    if (whisper_pid > 0) kill(whisper_pid, SIGTERM), waitpid(whisper_pid, NULL, 0);
    return 0;
}
