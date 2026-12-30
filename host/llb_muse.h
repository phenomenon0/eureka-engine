// host/llb_muse.h — Native C11 Single-Engine CUDA Runtime for Muse-Glimmer-1.5-30B (`muse-glimmer`)
// Zero CMake, zero cuBLAS; lazy NVRTC compilation of Effortless-Eureka-generated `host/llb_muse_ee.cuh`
// cached at ~/.cache/eureka/nvrtc/muse-<hash>-smXY.cubin (with LLB_MUSE_CUH_PATH & LLB_EE_DISPATCH_TABLE override).
// Features:
//  - Offset-sorted streaming GGUF upload (64 MiB staging + posix_fadvise DONTNEED -> zero host OOM!)
//  - Hybrid 3:1 Local SWA+NORM-RoPE / Global NoPE FP16 KV Cache (only 2 KV heads -> < 280 MB at 8K ctx!)
//  - Device-step (`*d_pos`) zero-param-update CUDA Graph B=1 decode
//  - Fused 4-way Q+K+V+Gate Q4_K GEMV, Split-K FlashDecode+SigmoidGate+Q8_1, Mega-Fused Sandwich Norm,
//    Mega-Fused Q4_K FFN Gate+Up+SiLU+Q8_1, and Ampere INT8 TensorCore IMMA Q4_K prefill GEMM!
#ifndef LLB_MUSE_H
#define LLB_MUSE_H

#include <cuda.h>
#include <nvrtc.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "llb_muse_fmt.h"
#include "llb_ee_dispatch_v2.h"

#ifndef LLB_MUSE_DEV_EXTERNAL_CUH
#ifdef __CPPCHECK__
static const char muse_ee_cuh_embedded[] = "";
#else
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"
#endif
static const char muse_ee_cuh_embedded[] = {
#embed "llb_muse_ee.cuh"
  , 0
};
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
#endif
#endif

#define MUSE_M_MAX     256
#define MUSE_SPLIT_K   16
#define MUSE_AM_PARTS  64

typedef struct {
  CUdeviceptr ptr;
  uint32_t    ty;
  uint64_t    bytes;
} MuseDevTensor;

typedef struct {
  MuseDevTensor attn_norm;
  MuseDevTensor attn_post_norm;
  MuseDevTensor wq;
  MuseDevTensor wk;
  MuseDevTensor wv;
  MuseDevTensor wgate;
  MuseDevTensor wo;
  MuseDevTensor attn_q_norm;
  MuseDevTensor attn_k_norm;
  MuseDevTensor ffn_norm;
  MuseDevTensor ffn_post_norm;
  MuseDevTensor ffn_gate;
  MuseDevTensor ffn_up;
  MuseDevTensor ffn_down;

  CUdeviceptr kv_k;
  CUdeviceptr kv_v;
  int         kv_cap;
  int         is_swa;
  int         use_rope;
} MuseLayerDev;

typedef struct {
  CUdevice   dev;
  CUcontext  ctx;
  CUstream   stream;
  CUmodule   mod;
  int        sm_maj;
  int        sm_min;

  // All 21 Effortless-Eureka synthesized CUDA kernels (`host/llb_muse_ee.cuh`)
  CUfunction fn_inc_pos;
  CUfunction fn_embed_lookup;
  CUfunction fn_rmsnorm_q8;
  CUfunction fn_q8_1_quant;
  CUfunction fn_linear_f32;
  CUfunction fn_linear_q8_0;
  CUfunction fn_linear_q4_k;
  CUfunction fn_linear_q5_k;
  CUfunction fn_linear_q6_k;
  CUfunction fn_qkvg_proj_q4k_m1;
  CUfunction fn_qk_norm_rope_kv_dpos;
  CUfunction fn_flash_decode_128_dpos;
  CUfunction fn_flash_reduce_gate_q8;
  CUfunction fn_flash_prefill_128;
  CUfunction fn_sigmoid_mul_q8;
  CUfunction fn_post_norm_res_prenorm_q8;
  CUfunction fn_ffn_act_q8;
  CUfunction fn_ffn_gu_silu_q4k_m1;
  CUfunction fn_gemm_q4k_imma;
  CUfunction fn_scale_softcap_argmax_part;
  CUfunction fn_argmax_merge;

  MuseModelMeta meta;
  MuseDevTensor tok_embd;
  MuseDevTensor output_norm;
  MuseDevTensor output;
  MuseLayerDev  layers[MUSE_MAX_LAYERS];

  // Device scratch buffers
  CUdeviceptr d_tok;
  CUdeviceptr d_pos;
  CUdeviceptr d_emb_tmp;
  CUdeviceptr d_res;
  CUdeviceptr d_x_f32;
  CUdeviceptr d_x_q8;
  CUdeviceptr d_q;
  CUdeviceptr d_k;
  CUdeviceptr d_v;
  CUdeviceptr d_gate;
  CUdeviceptr d_attn_out;
  CUdeviceptr d_attn_f32;
  CUdeviceptr d_attn_q8;
  CUdeviceptr d_sub_out;
  CUdeviceptr d_ffn_g;
  CUdeviceptr d_ffn_u;
  CUdeviceptr d_ffn_f32;
  CUdeviceptr d_ffn_q8;
  CUdeviceptr d_part_o;
  CUdeviceptr d_part_m;
  CUdeviceptr d_part_l;
  CUdeviceptr d_logits;
  CUdeviceptr d_am_v;
  CUdeviceptr d_am_i;
  CUdeviceptr d_next_tok;
  CUdeviceptr d_next_val;

  int         ctx_cap;
  int         pos;
  int         has_f32_weights;
  int         exact_mode;
  int         no_graph;
  int         use_graph;
  CUgraph     m1_graph;
  CUgraphExec m1_exec;
  int         m1_graph_valid;
  uint64_t    vram_weights_bytes;
  uint64_t    vram_kv_bytes;
} MuseRuntime;

static inline double muse_now_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static inline uint64_t muse_fnv1a64(const void* p, size_t n) {
  const uint8_t* s = (const uint8_t*)p;
  uint64_t h = 14695981039346656037ull;
  for (size_t i = 0; i < n; i++) { h ^= s[i]; h *= 1099511628211ull; }
  return h;
}

static inline int muse_next_pow2(int v) {
  int p = 1;
  while (p < v && p < (1 << 24)) p <<= 1;
  return p;
}

static inline int muse_cu_ok(CUresult r, const char* what, char* err, size_t cap) {
  if (r == CUDA_SUCCESS) return 0;
  const char* msg = "unknown";
  cuGetErrorString(r, &msg);
  snprintf(err, cap, "%s failed: %s (%d)", what, msg ? msg : "?", (int)r);
  return -1;
}

static inline int muse_nvrtc_load(MuseRuntime* rt, char* err, size_t err_cap) {
  char* ext_src = NULL;
  const char* src = NULL;
  const char* env_cuh = getenv("LLB_MUSE_CUH_PATH");
  if (env_cuh && *env_cuh) {
    FILE* fp = fopen(env_cuh, "rb");
    if (!fp) { snprintf(err, err_cap, "LLB_MUSE_CUH_PATH open(%s) failed", env_cuh); return -1; }
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    ext_src = (char*)malloc((size_t)sz + 1);
    if (!ext_src || fread(ext_src, 1, (size_t)sz, fp) != (size_t)sz) {
      fclose(fp); free(ext_src); snprintf(err, err_cap, "LLB_MUSE_CUH_PATH read failed"); return -1;
    }
    ext_src[sz] = 0;
    fclose(fp);
    src = ext_src;
    fprintf(stderr, "[muse] using LLB_MUSE_CUH_PATH=%s (%ld bytes)\n", env_cuh, sz);
  } else {
#ifndef LLB_MUSE_DEV_EXTERNAL_CUH
    src = muse_ee_cuh_embedded;
#else
    snprintf(err, err_cap, "no embedded llb_muse_ee.cuh");
    return -1;
#endif
  }

  uint64_t h = muse_fnv1a64(src, strlen(src));
  const char* home = getenv("HOME");
  char cache_dir[512] = {0}, cache_path[768] = {0};
  if (home && *home) {
    snprintf(cache_dir, sizeof cache_dir, "%s/.cache", home);
    mkdir(cache_dir, 0755);
    snprintf(cache_dir, sizeof cache_dir, "%s/.cache/eureka", home);
    mkdir(cache_dir, 0755);
    snprintf(cache_dir, sizeof cache_dir, "%s/.cache/eureka/nvrtc", home);
    mkdir(cache_dir, 0755);
    snprintf(cache_path, sizeof cache_path, "%s/muse-%016llx-sm%d%d-%s.cubin",
             cache_dir, (unsigned long long)h, rt->sm_maj, rt->sm_min, rt->exact_mode ? "exact" : "fast");
  }

  char* ptx = NULL;
  size_t ptx_sz = 0;
  if (cache_path[0]) {
    FILE* cf = fopen(cache_path, "rb");
    if (cf) {
      fseek(cf, 0, SEEK_END);
      long sz = ftell(cf);
      fseek(cf, 0, SEEK_SET);
      if (sz > 64) {
        ptx = (char*)malloc((size_t)sz + 1);
        if (ptx && fread(ptx, 1, (size_t)sz, cf) == (size_t)sz) {
          ptx[sz] = 0;
          ptx_sz = (size_t)sz;
        } else { free(ptx); ptx = NULL; }
      }
      fclose(cf);
    }
  }

  if (!ptx) {
    double t0 = muse_now_ms();
    nvrtcProgram prog;
    if (nvrtcCreateProgram(&prog, src, "llb_muse_ee.cuh", 0, NULL, NULL) != NVRTC_SUCCESS) {
      free(ext_src); snprintf(err, err_cap, "nvrtcCreateProgram failed"); return -1;
    }
    char arch_opt[64];
    snprintf(arch_opt, sizeof arch_opt, "--gpu-architecture=sm_%d%d", rt->sm_maj, rt->sm_min);
    const char* opts[3] = {arch_opt, "--std=c++17", "--use_fast_math"};
    int n_opts = rt->exact_mode ? 2 : 3;
    nvrtcResult nr = nvrtcCompileProgram(prog, n_opts, opts);
    if (nr != NVRTC_SUCCESS) {
      size_t log_sz = 0;
      nvrtcGetProgramLogSize(prog, &log_sz);
      char* log = (char*)malloc(log_sz + 1);
      if (log) {
        nvrtcGetProgramLog(prog, log);
        log[log_sz] = 0;
        fprintf(stderr, "NVRTC compile error:\n%s\n", log);
        free(log);
      }
      nvrtcDestroyProgram(&prog);
      free(ext_src);
      snprintf(err, err_cap, "NVRTC compile failed (%d)", (int)nr);
      return -1;
    }
    int use_cubin = (nvrtcGetCUBINSize(prog, &ptx_sz) == NVRTC_SUCCESS && ptx_sz > 0);
    if (!use_cubin) nvrtcGetPTXSize(prog, &ptx_sz);
    ptx = (char*)malloc(ptx_sz + 1);
    if (use_cubin) nvrtcGetCUBIN(prog, ptx);
    else nvrtcGetPTX(prog, ptx);
    ptx[ptx_sz] = 0;
    nvrtcDestroyProgram(&prog);
    fprintf(stderr, "[muse] NVRTC compiled Effortless Eureka kernels (sm_%d%d %s) in %.1f ms\n",
            rt->sm_maj, rt->sm_min, use_cubin ? "CUBIN" : "PTX", muse_now_ms() - t0);
    if (cache_path[0]) {
      FILE* cf = fopen(cache_path, "wb");
      if (cf) { fwrite(ptx, 1, ptx_sz, cf); fclose(cf); }
    }
  }
  free(ext_src);

  CUresult cr = cuModuleLoadData(&rt->mod, ptx);
  free(ptx);
  if (muse_cu_ok(cr, "cuModuleLoadData", err, err_cap) != 0) return -1;

  #define MUSE_GETFN(field, sym) do { \
    if (muse_cu_ok(cuModuleGetFunction(&rt->field, rt->mod, sym), "GetFunction(" sym ")", err, err_cap) != 0) return -1; \
  } while (0)
  MUSE_GETFN(fn_inc_pos,                   "ee_muse_inc_pos");
  MUSE_GETFN(fn_embed_lookup,              "ee_muse_embed_lookup");
  MUSE_GETFN(fn_rmsnorm_q8,                "ee_muse_rmsnorm_q8");
  MUSE_GETFN(fn_q8_1_quant,                "ee_muse_q8_1_quant");
  MUSE_GETFN(fn_linear_f32,                "ee_muse_linear_f32");
  MUSE_GETFN(fn_linear_q8_0,               "ee_muse_linear_q8_0");
  MUSE_GETFN(fn_linear_q4_k,               "ee_muse_linear_q4_k");
  MUSE_GETFN(fn_linear_q5_k,               "ee_muse_linear_q5_k");
  MUSE_GETFN(fn_linear_q6_k,               "ee_muse_linear_q6_k");
  MUSE_GETFN(fn_qkvg_proj_q4k_m1,          "ee_muse_qkvg_proj_q4k_m1");
  MUSE_GETFN(fn_qk_norm_rope_kv_dpos,      "ee_muse_qk_norm_rope_kv_dpos");
  MUSE_GETFN(fn_flash_decode_128_dpos,     "ee_muse_flash_decode_128_dpos");
  MUSE_GETFN(fn_flash_reduce_gate_q8,      "ee_muse_flash_reduce_gate_q8");
  MUSE_GETFN(fn_flash_prefill_128,         "ee_muse_flash_prefill_128");
  MUSE_GETFN(fn_sigmoid_mul_q8,            "ee_muse_sigmoid_mul_q8");
  MUSE_GETFN(fn_post_norm_res_prenorm_q8,  "ee_muse_post_norm_res_prenorm_q8");
  MUSE_GETFN(fn_ffn_act_q8,                "ee_muse_ffn_act_q8");
  MUSE_GETFN(fn_ffn_gu_silu_q4k_m1,        "ee_muse_ffn_gu_silu_q4k_m1");
  MUSE_GETFN(fn_gemm_q4k_imma,             "ee_muse_gemm_q4k_imma");
  MUSE_GETFN(fn_scale_softcap_argmax_part, "ee_muse_scale_softcap_argmax_part");
  MUSE_GETFN(fn_argmax_merge,              "ee_muse_argmax_merge");
  #undef MUSE_GETFN
  return 0;
}

typedef struct {
  const MuseGgufTensor* src;
  MuseDevTensor*        dst;
} MuseUploadJob;

static int muse_cmp_upload(const void* a, const void* b) {
  const MuseUploadJob* x = (const MuseUploadJob*)a;
  const MuseUploadJob* y = (const MuseUploadJob*)b;
  if (x->src->abs_off < y->src->abs_off) return -1;
  if (x->src->abs_off > y->src->abs_off) return 1;
  return 0;
}

static inline int muse_rt_init(MuseRuntime* rt, const char* gguf_path, int ctx_cap, int exact_mode, int no_graph, char* err, size_t err_cap) {
  memset(rt, 0, sizeof(*rt));
  rt->exact_mode = exact_mode;
  rt->no_graph = no_graph;
  rt->use_graph = (!no_graph && !exact_mode);

  if (muse_open_gguf(&rt->meta, gguf_path, err, err_cap) != 0) return -1;
  const MuseHParams* hp = &rt->meta.hp;
  rt->ctx_cap = ctx_cap > 0 ? ctx_cap : 4096;
  if (hp->n_ctx > 0 && rt->ctx_cap > hp->n_ctx) rt->ctx_cap = hp->n_ctx;

  if (muse_cu_ok(cuInit(0), "cuInit", err, err_cap) != 0) return -1;
  if (muse_cu_ok(cuDeviceGet(&rt->dev, 0), "cuDeviceGet", err, err_cap) != 0) return -1;
#if defined(CUDA_VERSION) && (CUDA_VERSION >= 13000)
  if (muse_cu_ok(cuCtxCreate(&rt->ctx, NULL, 0, rt->dev), "cuCtxCreate", err, err_cap) != 0) return -1;
#else
  if (muse_cu_ok(cuCtxCreate(&rt->ctx, 0, rt->dev), "cuCtxCreate", err, err_cap) != 0) return -1;
#endif
  if (muse_cu_ok(cuStreamCreate(&rt->stream, CU_STREAM_NON_BLOCKING), "cuStreamCreate", err, err_cap) != 0) return -1;
  cuDeviceGetAttribute(&rt->sm_maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, rt->dev);
  cuDeviceGetAttribute(&rt->sm_min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, rt->dev);

  if (muse_nvrtc_load(rt, err, err_cap) != 0) return -1;

  // Bind all required Muse-Glimmer tensors
  MuseUploadJob* jobs = (MuseUploadJob*)calloc((size_t)(hp->n_layer * 14 + 4), sizeof(MuseUploadJob));
  int nj = 0;
  #define MUSE_BIND(name_str, dst_ptr) do { \
    const MuseGgufTensor* _t = muse_find_tensor(&rt->meta, name_str); \
    if (!_t) { free(jobs); snprintf(err, err_cap, "missing tensor: %s", name_str); return -1; } \
    jobs[nj].src = _t; jobs[nj].dst = (dst_ptr); nj++; \
    if (_t->ty == MUSE_TY_F32 || _t->ty == MUSE_TY_F16 || _t->ty == MUSE_TY_BF16) { \
      if (strstr(name_str, "norm") == NULL && strcmp(name_str, "token_embd.weight") != 0) rt->has_f32_weights = 1; \
    } \
  } while (0)

  MUSE_BIND("token_embd.weight",  &rt->tok_embd);
  MUSE_BIND("output_norm.weight", &rt->output_norm);
  MUSE_BIND("output.weight",      &rt->output);
  for (int il = 0; il < hp->n_layer; il++) {
    char nm[128];
    MuseLayerDev* L = &rt->layers[il];
    L->is_swa = hp->is_swa[il] ? 1 : 0;
    L->use_rope = L->is_swa; // Muse-Glimmer: RoPE on local SWA layers, NoPE on global layers!
    snprintf(nm, sizeof nm, "blk.%d.attn_norm.weight", il);           MUSE_BIND(nm, &L->attn_norm);
    snprintf(nm, sizeof nm, "blk.%d.post_attention_norm.weight", il); MUSE_BIND(nm, &L->attn_post_norm);
    snprintf(nm, sizeof nm, "blk.%d.attn_q.weight", il);              MUSE_BIND(nm, &L->wq);
    snprintf(nm, sizeof nm, "blk.%d.attn_k.weight", il);              MUSE_BIND(nm, &L->wk);
    snprintf(nm, sizeof nm, "blk.%d.attn_v.weight", il);              MUSE_BIND(nm, &L->wv);
    snprintf(nm, sizeof nm, "blk.%d.attn_gate.weight", il);           MUSE_BIND(nm, &L->wgate);
    snprintf(nm, sizeof nm, "blk.%d.attn_output.weight", il);         MUSE_BIND(nm, &L->wo);
    snprintf(nm, sizeof nm, "blk.%d.attn_q_norm.weight", il);         MUSE_BIND(nm, &L->attn_q_norm);
    snprintf(nm, sizeof nm, "blk.%d.attn_k_norm.weight", il);         MUSE_BIND(nm, &L->attn_k_norm);
    snprintf(nm, sizeof nm, "blk.%d.ffn_norm.weight", il);            MUSE_BIND(nm, &L->ffn_norm);
    snprintf(nm, sizeof nm, "blk.%d.post_ffw_norm.weight", il);       MUSE_BIND(nm, &L->ffn_post_norm);
    snprintf(nm, sizeof nm, "blk.%d.ffn_gate.weight", il);            MUSE_BIND(nm, &L->ffn_gate);
    snprintf(nm, sizeof nm, "blk.%d.ffn_up.weight", il);              MUSE_BIND(nm, &L->ffn_up);
    snprintf(nm, sizeof nm, "blk.%d.ffn_down.weight", il);            MUSE_BIND(nm, &L->ffn_down);
  }
  #undef MUSE_BIND

  // Offset-sorted streaming upload (<= 64 MiB pinned staging)
  qsort(jobs, (size_t)nj, sizeof(MuseUploadJob), muse_cmp_upload);
  size_t stage_cap = 64u << 20;
  uint8_t* stage = (uint8_t*)malloc(stage_cap);
  if (!stage) { free(jobs); snprintf(err, err_cap, "oom staging"); return -1; }
  double t_up = muse_now_ms();
  for (int i = 0; i < nj; i++) {
    const MuseGgufTensor* src = jobs[i].src;
    MuseDevTensor* dst = jobs[i].dst;
    uint64_t sz = src->bytes;
    dst->ty = src->ty;
    dst->bytes = sz;
    if (muse_cu_ok(cuMemAlloc(&dst->ptr, sz ? sz : 16), "cuMemAlloc(weight)", err, err_cap) != 0) {
      free(stage); free(jobs); return -1;
    }
    rt->vram_weights_bytes += sz;
    uint64_t done = 0;
    while (done < sz) {
      size_t chunk = (sz - done) < stage_cap ? (size_t)(sz - done) : stage_cap;
      if (muse_pread_exact(rt->meta.fds[src->file_idx], stage, chunk, src->abs_off + done) != 0) {
        free(stage); free(jobs); snprintf(err, err_cap, "pread failed on %s", src->name); return -1;
      }
      if (muse_cu_ok(cuMemcpyHtoD(dst->ptr + done, stage, chunk), "cuMemcpyHtoD", err, err_cap) != 0) {
        free(stage); free(jobs); return -1;
      }
      done += (uint64_t)chunk;
    }
#if defined(POSIX_FADV_DONTNEED)
    (void)posix_fadvise(rt->meta.fds[src->file_idx], (off_t)src->abs_off, (off_t)sz, POSIX_FADV_DONTNEED);
#endif
  }
  free(stage);
  free(jobs);
  fprintf(stderr, "[muse] uploaded %d tensors (%.2f GiB) to VRAM in %.1f ms\n",
          nj, (double)rt->vram_weights_bytes / (1024.0 * 1024.0 * 1024.0), muse_now_ms() - t_up);

  // Allocate FP16 KV Cache (ring buffer >= swa + MUSE_M_MAX on local layers, linear ctx_cap on global)
  for (int il = 0; il < hp->n_layer; il++) {
    MuseLayerDev* L = &rt->layers[il];
    L->kv_cap = L->is_swa ? muse_next_pow2(hp->sliding_window + MUSE_M_MAX) : rt->ctx_cap;
    size_t kv_bytes = (size_t)L->kv_cap * (size_t)hp->n_head_kv * (size_t)hp->head_dim * sizeof(uint16_t);
    if (muse_cu_ok(cuMemAlloc(&L->kv_k, kv_bytes), "cuMemAlloc(kv_k)", err, err_cap) != 0) return -1;
    if (muse_cu_ok(cuMemAlloc(&L->kv_v, kv_bytes), "cuMemAlloc(kv_v)", err, err_cap) != 0) return -1;
    cuMemsetD8(L->kv_k, 0, kv_bytes);
    cuMemsetD8(L->kv_v, 0, kv_bytes);
    rt->vram_kv_bytes += 2ull * (uint64_t)kv_bytes;
  }

  // Allocate device scratch buffers
  size_t D = (size_t)hp->n_embd;
  size_t FF = (size_t)hp->n_ff;
  size_t NQ = (size_t)hp->n_head * (size_t)hp->head_dim;
  size_t NKV = (size_t)hp->n_head_kv * (size_t)hp->head_dim;
  size_t V = (size_t)hp->n_vocab;
  #define MUSE_ALLOC(ptr, bytes) do { \
    if (muse_cu_ok(cuMemAlloc(&(ptr), (bytes) ? (bytes) : 16), "cuMemAlloc(scratch)", err, err_cap) != 0) return -1; \
  } while (0)
  MUSE_ALLOC(rt->d_tok,      MUSE_M_MAX * sizeof(int32_t));
  MUSE_ALLOC(rt->d_pos,      sizeof(int32_t));
  MUSE_ALLOC(rt->d_emb_tmp,  MUSE_M_MAX * D * sizeof(float));
  MUSE_ALLOC(rt->d_res,      MUSE_M_MAX * D * sizeof(float));
  MUSE_ALLOC(rt->d_x_f32,    MUSE_M_MAX * D * sizeof(float));
  MUSE_ALLOC(rt->d_x_q8,     MUSE_M_MAX * (D / 32) * 40);
  MUSE_ALLOC(rt->d_q,        MUSE_M_MAX * NQ * sizeof(float));
  MUSE_ALLOC(rt->d_k,        MUSE_M_MAX * NKV * sizeof(float));
  MUSE_ALLOC(rt->d_v,        MUSE_M_MAX * NKV * sizeof(float));
  MUSE_ALLOC(rt->d_gate,     MUSE_M_MAX * NQ * sizeof(float));
  MUSE_ALLOC(rt->d_attn_out, MUSE_M_MAX * NQ * sizeof(float));
  MUSE_ALLOC(rt->d_attn_f32, MUSE_M_MAX * NQ * sizeof(float));
  MUSE_ALLOC(rt->d_attn_q8,  MUSE_M_MAX * (NQ / 32) * 40);
  MUSE_ALLOC(rt->d_sub_out,  MUSE_M_MAX * D * sizeof(float));
  MUSE_ALLOC(rt->d_ffn_g,    MUSE_M_MAX * FF * sizeof(float));
  MUSE_ALLOC(rt->d_ffn_u,    MUSE_M_MAX * FF * sizeof(float));
  MUSE_ALLOC(rt->d_ffn_f32,  MUSE_M_MAX * FF * sizeof(float));
  MUSE_ALLOC(rt->d_ffn_q8,   MUSE_M_MAX * (FF / 32) * 40);
  MUSE_ALLOC(rt->d_part_o,   (size_t)hp->n_head * MUSE_SPLIT_K * (size_t)hp->head_dim * sizeof(float));
  MUSE_ALLOC(rt->d_part_m,   (size_t)hp->n_head * MUSE_SPLIT_K * sizeof(float));
  MUSE_ALLOC(rt->d_part_l,   (size_t)hp->n_head * MUSE_SPLIT_K * sizeof(float));
  MUSE_ALLOC(rt->d_logits,   V * sizeof(float));
  MUSE_ALLOC(rt->d_am_v,     MUSE_AM_PARTS * sizeof(float));
  MUSE_ALLOC(rt->d_am_i,     MUSE_AM_PARTS * sizeof(int32_t));
  MUSE_ALLOC(rt->d_next_tok, sizeof(int32_t));
  MUSE_ALLOC(rt->d_next_val, sizeof(float));
  #undef MUSE_ALLOC

  int32_t zero = 0;
  cuMemcpyHtoD(rt->d_pos, &zero, sizeof(int32_t));
  return 0;
}

static inline void muse_rt_free(MuseRuntime* rt) {
  if (!rt) return;
  if (rt->m1_graph_valid) { cuGraphExecDestroy(rt->m1_exec); cuGraphDestroy(rt->m1_graph); }
  if (rt->tok_embd.ptr) cuMemFree(rt->tok_embd.ptr);
  if (rt->output_norm.ptr) cuMemFree(rt->output_norm.ptr);
  if (rt->output.ptr) cuMemFree(rt->output.ptr);
  for (int il = 0; il < rt->meta.hp.n_layer; il++) {
    MuseLayerDev* L = &rt->layers[il];
    CUdeviceptr* ps[] = {
      &L->attn_norm.ptr, &L->attn_post_norm.ptr, &L->wq.ptr, &L->wk.ptr, &L->wv.ptr,
      &L->wgate.ptr, &L->wo.ptr, &L->attn_q_norm.ptr, &L->attn_k_norm.ptr,
      &L->ffn_norm.ptr, &L->ffn_post_norm.ptr, &L->ffn_gate.ptr, &L->ffn_up.ptr, &L->ffn_down.ptr,
      &L->kv_k, &L->kv_v
    };
    for (size_t i = 0; i < sizeof(ps) / sizeof(ps[0]); i++) if (*ps[i]) cuMemFree(*ps[i]);
  }
  CUdeviceptr* sc[] = {
    &rt->d_tok, &rt->d_pos, &rt->d_emb_tmp, &rt->d_res, &rt->d_x_f32, &rt->d_x_q8,
    &rt->d_q, &rt->d_k, &rt->d_v, &rt->d_gate, &rt->d_attn_out, &rt->d_attn_f32, &rt->d_attn_q8,
    &rt->d_sub_out, &rt->d_ffn_g, &rt->d_ffn_u, &rt->d_ffn_f32, &rt->d_ffn_q8,
    &rt->d_part_o, &rt->d_part_m, &rt->d_part_l, &rt->d_logits, &rt->d_am_v, &rt->d_am_i,
    &rt->d_next_tok, &rt->d_next_val
  };
  for (size_t i = 0; i < sizeof(sc) / sizeof(sc[0]); i++) if (*sc[i]) cuMemFree(*sc[i]);
  if (rt->mod) cuModuleUnload(rt->mod);
  if (rt->stream) cuStreamDestroy(rt->stream);
  if (rt->ctx) cuCtxDestroy(rt->ctx);
  muse_meta_free(&rt->meta);
}

static inline void muse_rt_reset(MuseRuntime* rt) {
  rt->pos = 0;
  int32_t zero = 0;
  cuMemcpyHtoDAsync(rt->d_pos, &zero, sizeof(int32_t), rt->stream);
}

// ---- Kernel Dispatch Helpers ------------------------------------------------
static inline CUresult muse_launch_linear(
    MuseRuntime* rt, const MuseDevTensor* W,
    CUdeviceptr X_f32, CUdeviceptr X_q8, CUdeviceptr Y,
    int M, int N, int K) {
  if (W->ty == MUSE_TY_Q4_K && M >= 8 && rt->sm_maj >= 8 && !rt->exact_mode) {
    void* args[] = {(void*)&W->ptr, &X_q8, &Y, &M, &N, &K};
    return cuLaunchKernel(rt->fn_gemm_q4k_imma,
                          (unsigned)((N + 63) / 64), (unsigned)((M + 31) / 32), 1,
                          128, 1, 1, 0, rt->stream, args, NULL);
  }
  if (W->ty == MUSE_TY_F32 || W->ty == MUSE_TY_F16 || W->ty == MUSE_TY_BF16) {
    int fmt = (int)W->ty;
    void* args[] = {(void*)&W->ptr, &X_f32, &Y, &M, &N, &K, &fmt};
    return cuLaunchKernel(rt->fn_linear_f32,
                          (unsigned)((N + 3) / 4), (unsigned)M, 1,
                          128, 1, 1, 0, rt->stream, args, NULL);
  }
  CUfunction fn = rt->fn_linear_q4_k;
  unsigned grid_x = (unsigned)((N + 3) / 4);
  if (W->ty == MUSE_TY_Q4_K)      grid_x = (unsigned)((N + 7) / 8); // 2-rows/warp pair MLP!
  else if (W->ty == MUSE_TY_Q8_0) fn = rt->fn_linear_q8_0;
  else if (W->ty == MUSE_TY_Q5_K) fn = rt->fn_linear_q5_k;
  else if (W->ty == MUSE_TY_Q6_K) fn = rt->fn_linear_q6_k;
  void* args[] = {(void*)&W->ptr, &X_q8, &Y, &M, &N, &K};
  return cuLaunchKernel(fn,
                        grid_x, (unsigned)M, 1,
                        128, 1, 1, 0, rt->stream, args, NULL);
}

// Record full Muse-Glimmer forward pass on rt->stream (graph_mode=1 uses *d_pos + inc_pos for M=1!)
static inline CUresult muse_emit_forward(MuseRuntime* rt, int M, int pos_fixed, int graph_mode) {
  const MuseHParams* hp = &rt->meta.hp;
  int D = hp->n_embd;
  int FF = hp->n_ff;
  int H = hp->n_head;
  int NKV_H = hp->n_head_kv;
  int HD = hp->head_dim;
  int NQ = H * HD;
  int NKV = NKV_H * HD;
  int V = hp->n_vocab;
  float eps = hp->rms_eps;
  float post_eps = hp->post_norm_eps;
  float rope_theta = hp->rope_theta;
  CUdeviceptr null_ptr = 0;
  CUdeviceptr xf_opt = rt->has_f32_weights ? rt->d_x_f32 : 0;
  CUdeviceptr af_opt = rt->has_f32_weights ? rt->d_attn_f32 : 0;
  CUdeviceptr ff_opt = rt->has_f32_weights ? rt->d_ffn_f32 : 0;
  CUdeviceptr dpos_arg = graph_mode ? rt->d_pos : 0;
  CUresult cr = CUDA_SUCCESS;

  // 1. Token embedding lookup
  {
    int emb_fmt = (int)rt->tok_embd.ty;
    void* args[] = {&rt->tok_embd.ptr, &rt->d_tok, &rt->d_emb_tmp, &M, &D, &emb_fmt};
    cr = cuLaunchKernel(rt->fn_embed_lookup, (unsigned)((D + 255) / 256), (unsigned)M, 1, 256, 1, 1, 0, rt->stream, args, NULL);
    if (cr != CUDA_SUCCESS) return cr;
  }
  // 2. Weightless embd_norm: inpL = rms_norm(tok_embd, eps=1e-5)
  {
    void* args[] = {&rt->d_emb_tmp, &null_ptr, &rt->d_res, &null_ptr, &M, &D, &eps};
    cr = cuLaunchKernel(rt->fn_rmsnorm_q8, (unsigned)M, 1, 1, 256, 1, 1, 0, rt->stream, args, NULL);
    if (cr != CUDA_SUCCESS) return cr;
  }
  // 3. Layer 0 pre-attention norm (+ Q8_1)
  {
    void* args[] = {&rt->d_res, &rt->layers[0].attn_norm.ptr, &xf_opt, &rt->d_x_q8, &M, &D, &eps};
    cr = cuLaunchKernel(rt->fn_rmsnorm_q8, (unsigned)M, 1, 1, 256, 1, 1, 0, rt->stream, args, NULL);
    if (cr != CUDA_SUCCESS) return cr;
  }

  // 4. All 52 transformer blocks
  for (int il = 0; il < hp->n_layer; il++) {
    MuseLayerDev* L = &rt->layers[il];

    // 4a. Q, K, V, Gate projections
    if (M == 1 && !rt->has_f32_weights &&
        L->wq.ty == MUSE_TY_Q4_K && L->wk.ty == MUSE_TY_Q4_K &&
        L->wv.ty == MUSE_TY_Q4_K && L->wgate.ty == MUSE_TY_Q4_K) {
      int total_rows = NQ + NKV + NKV + NQ;
      void* args[] = {
        &L->wq.ptr, &L->wk.ptr, &L->wv.ptr, &L->wgate.ptr,
        &rt->d_x_q8, &rt->d_q, &rt->d_k, &rt->d_v, &rt->d_gate,
        &NQ, &NKV, &D
      };
      cr = cuLaunchKernel(rt->fn_qkvg_proj_q4k_m1, (unsigned)((total_rows + 3) / 4), 1, 1, 128, 1, 1, 0, rt->stream, args, NULL);
      if (cr != CUDA_SUCCESS) return cr;
    } else {
      cr = muse_launch_linear(rt, &L->wq,    rt->d_x_f32, rt->d_x_q8, rt->d_q,    M, NQ,  D); if (cr != CUDA_SUCCESS) return cr;
      cr = muse_launch_linear(rt, &L->wk,    rt->d_x_f32, rt->d_x_q8, rt->d_k,    M, NKV, D); if (cr != CUDA_SUCCESS) return cr;
      cr = muse_launch_linear(rt, &L->wv,    rt->d_x_f32, rt->d_x_q8, rt->d_v,    M, NKV, D); if (cr != CUDA_SUCCESS) return cr;
      cr = muse_launch_linear(rt, &L->wgate, rt->d_x_f32, rt->d_x_q8, rt->d_gate, M, NQ,  D); if (cr != CUDA_SUCCESS) return cr;
    }

    // 4b. QK-norm + NORM RoPE (or NoPE on global layers) + FP16 KV Cache Write
    {
      int kv_cap = L->kv_cap, is_swa = L->is_swa, use_rope = L->use_rope;
      void* args[] = {
        &rt->d_q, &rt->d_k, &rt->d_v, &L->attn_q_norm.ptr, &L->attn_k_norm.ptr,
        &L->kv_k, &L->kv_v, &dpos_arg, &pos_fixed,
        &M, &H, &NKV_H, &HD, &kv_cap, &is_swa, &use_rope, &rope_theta, &eps
      };
      cr = cuLaunchKernel(rt->fn_qk_norm_rope_kv_dpos, (unsigned)(H + NKV_H), (unsigned)M, 1, 128, 1, 1, 0, rt->stream, args, NULL);
      if (cr != CUDA_SUCCESS) return cr;
    }

    // 4c. Attention + Sigmoid Output Gate + Inline Q8_1
    if (M == 1) {
      int swa = hp->sliding_window, kv_cap = L->kv_cap, is_swa = L->is_swa, split_k = MUSE_SPLIT_K;
      void* args1[] = {
        &rt->d_q, &L->kv_k, &L->kv_v,
        &rt->d_part_o, &rt->d_part_m, &rt->d_part_l,
        &dpos_arg, &pos_fixed, &H, &NKV_H, &HD, &swa, &kv_cap, &is_swa, &split_k
      };
      cr = cuLaunchKernel(rt->fn_flash_decode_128_dpos, (unsigned)H, (unsigned)split_k, 1, 32, 1, 1, 0, rt->stream, args1, NULL);
      if (cr != CUDA_SUCCESS) return cr;

      void* args2[] = {
        &rt->d_part_o, &rt->d_part_m, &rt->d_part_l, &rt->d_gate,
        &af_opt, &rt->d_attn_q8, &H, &HD, &split_k
      };
      cr = cuLaunchKernel(rt->fn_flash_reduce_gate_q8, (unsigned)H, 1, 1, 128, 1, 1, 0, rt->stream, args2, NULL);
      if (cr != CUDA_SUCCESS) return cr;
    } else {
      int swa = hp->sliding_window, kv_cap = L->kv_cap, is_swa = L->is_swa;
      void* args1[] = {
        &rt->d_q, &L->kv_k, &L->kv_v, &rt->d_attn_out,
        &M, &pos_fixed, &H, &NKV_H, &HD, &swa, &kv_cap, &is_swa
      };
      cr = cuLaunchKernel(rt->fn_flash_prefill_128, (unsigned)((H + 3) / 4), (unsigned)M, 1, 128, 1, 1, 0, rt->stream, args1, NULL);
      if (cr != CUDA_SUCCESS) return cr;

      int nblk_q = M * (NQ / 32);
      void* args2[] = {&rt->d_attn_out, &rt->d_gate, &af_opt, &rt->d_attn_q8, &M, &NQ};
      cr = cuLaunchKernel(rt->fn_sigmoid_mul_q8, (unsigned)((nblk_q + 7) / 8), 1, 1, 256, 1, 1, 0, rt->stream, args2, NULL);
      if (cr != CUDA_SUCCESS) return cr;
    }

    // 4d. O projection
    cr = muse_launch_linear(rt, &L->wo, rt->d_attn_f32, rt->d_attn_q8, rt->d_sub_out, M, D, NQ);
    if (cr != CUDA_SUCCESS) return cr;

    // 4e. Mega-fused Post-Attn Norm (eps=1e-8) + Residual Add + Pre-FFN Norm (eps=1e-5) + Q8_1
    {
      void* args[] = {
        &rt->d_sub_out, &L->attn_post_norm.ptr, &rt->d_res, &L->ffn_norm.ptr,
        &xf_opt, &rt->d_x_q8, &M, &D, &post_eps, &eps
      };
      cr = cuLaunchKernel(rt->fn_post_norm_res_prenorm_q8, (unsigned)M, 1, 1, 256, 1, 1, 0, rt->stream, args, NULL);
      if (cr != CUDA_SUCCESS) return cr;
    }

    // 4f. Dense SwiGLU FFN
    if (M == 1 && !rt->has_f32_weights && L->ffn_gate.ty == MUSE_TY_Q4_K && L->ffn_up.ty == MUSE_TY_Q4_K) {
      void* args[] = {&L->ffn_gate.ptr, &L->ffn_up.ptr, &rt->d_x_q8, &rt->d_ffn_q8, &FF, &D};
      cr = cuLaunchKernel(rt->fn_ffn_gu_silu_q4k_m1, (unsigned)(FF / 32), 1, 1, 256, 1, 1, 0, rt->stream, args, NULL);
      if (cr != CUDA_SUCCESS) return cr;
    } else {
      cr = muse_launch_linear(rt, &L->ffn_gate, rt->d_x_f32, rt->d_x_q8, rt->d_ffn_g, M, FF, D); if (cr != CUDA_SUCCESS) return cr;
      cr = muse_launch_linear(rt, &L->ffn_up,   rt->d_x_f32, rt->d_x_q8, rt->d_ffn_u, M, FF, D); if (cr != CUDA_SUCCESS) return cr;
      int nblk_f = M * (FF / 32);
      void* args[] = {&rt->d_ffn_g, &rt->d_ffn_u, &ff_opt, &rt->d_ffn_q8, &M, &FF};
      cr = cuLaunchKernel(rt->fn_ffn_act_q8, (unsigned)((nblk_f + 7) / 8), 1, 1, 256, 1, 1, 0, rt->stream, args, NULL);
      if (cr != CUDA_SUCCESS) return cr;
    }
    cr = muse_launch_linear(rt, &L->ffn_down, rt->d_ffn_f32, rt->d_ffn_q8, rt->d_sub_out, M, D, FF);
    if (cr != CUDA_SUCCESS) return cr;

    // 4g. Mega-fused Post-FFN Norm (eps=1e-8) + Residual Add + Next Layer Pre-Attn Norm (or Final output_norm!) + Q8_1
    {
      CUdeviceptr next_w = (il + 1 < hp->n_layer) ? rt->layers[il + 1].attn_norm.ptr : rt->output_norm.ptr;
      void* args[] = {
        &rt->d_sub_out, &L->ffn_post_norm.ptr, &rt->d_res, &next_w,
        &xf_opt, &rt->d_x_q8, &M, &D, &post_eps, &eps
      };
      cr = cuLaunchKernel(rt->fn_post_norm_res_prenorm_q8, (unsigned)M, 1, 1, 256, 1, 1, 0, rt->stream, args, NULL);
      if (cr != CUDA_SUCCESS) return cr;
    }
  }

  // 5. LM Head on the LAST token (index M - 1) + logit_scale + tanh softcap + deterministic argmax
  {
    CUdeviceptr last_xf = rt->d_x_f32 + (CUdeviceptr)((size_t)(M - 1) * (size_t)D * sizeof(float));
    CUdeviceptr last_xq = rt->d_x_q8  + (CUdeviceptr)((size_t)(M - 1) * (size_t)(D / 32) * 40ull);
    cr = muse_launch_linear(rt, &rt->output, last_xf, last_xq, rt->d_logits, 1, V, D);
    if (cr != CUDA_SUCCESS) return cr;

    int one = 1, n_parts = MUSE_AM_PARTS;
    float lscale = hp->logit_scale;
    float scap = hp->final_logit_softcapping;
    void* args1[] = {&rt->d_logits, &rt->d_am_v, &rt->d_am_i, &one, &V, &lscale, &scap};
    cr = cuLaunchKernel(rt->fn_scale_softcap_argmax_part, (unsigned)n_parts, 1, 1, 256, 1, 1, 0, rt->stream, args1, NULL);
    if (cr != CUDA_SUCCESS) return cr;

    void* args2[] = {&rt->d_am_v, &rt->d_am_i, &rt->d_next_tok, &rt->d_next_val, &one, &n_parts};
    cr = cuLaunchKernel(rt->fn_argmax_merge, 1, 1, 1, 64, 1, 1, 0, rt->stream, args2, NULL);
    if (cr != CUDA_SUCCESS) return cr;
  }

  // 6. Device-side position increment inside CUDA Graph
  if (graph_mode) {
    int delta = 1;
    void* args[] = {&rt->d_pos, &delta};
    cr = cuLaunchKernel(rt->fn_inc_pos, 1, 1, 1, 32, 1, 1, 0, rt->stream, args, NULL);
    if (cr != CUDA_SUCCESS) return cr;
  }
  return CUDA_SUCCESS;
}

static inline int muse_forward_chunk(MuseRuntime* rt, const int32_t* toks, int M, int32_t* out_next_tok, float* out_logits_host, char* err, size_t err_cap) {
  if (M <= 0 || M > MUSE_M_MAX) { snprintf(err, err_cap, "invalid chunk M=%d", M); return -1; }
  if (rt->pos + M > rt->ctx_cap) { snprintf(err, err_cap, "context overflow pos=%d M=%d cap=%d", rt->pos, M, rt->ctx_cap); return -1; }

  if (muse_cu_ok(cuMemcpyHtoDAsync(rt->d_tok, toks, (size_t)M * sizeof(int32_t), rt->stream), "HtoD(tok)", err, err_cap) != 0) return -1;

  if (M == 1 && rt->use_graph) {
    if (!rt->m1_graph_valid) {
      int32_t cur_pos = rt->pos;
      cuMemcpyHtoDAsync(rt->d_pos, &cur_pos, sizeof(int32_t), rt->stream);
      if (muse_cu_ok(cuStreamBeginCapture(rt->stream, CU_STREAM_CAPTURE_MODE_GLOBAL), "BeginCapture", err, err_cap) != 0) return -1;
      CUresult cr = muse_emit_forward(rt, 1, 0, 1);
      CUresult end_r = cuStreamEndCapture(rt->stream, &rt->m1_graph);
      if (cr != CUDA_SUCCESS || end_r != CUDA_SUCCESS) {
        snprintf(err, err_cap, "CUDA Graph capture failed (emit=%d end=%d)", (int)cr, (int)end_r);
        return -1;
      }
      if (muse_cu_ok(cuGraphInstantiate(&rt->m1_exec, rt->m1_graph, 0), "GraphInstantiate", err, err_cap) != 0) return -1;
      rt->m1_graph_valid = 1;
    }
    if (muse_cu_ok(cuGraphLaunch(rt->m1_exec, rt->stream), "GraphLaunch", err, err_cap) != 0) return -1;
  } else {
    CUresult cr = muse_emit_forward(rt, M, rt->pos, 0);
    if (muse_cu_ok(cr, "muse_emit_forward", err, err_cap) != 0) return -1;
    int32_t new_pos = rt->pos + M;
    cuMemcpyHtoDAsync(rt->d_pos, &new_pos, sizeof(int32_t), rt->stream);
  }
  rt->pos += M;

  if (out_next_tok) {
    if (muse_cu_ok(cuMemcpyDtoHAsync(out_next_tok, rt->d_next_tok, sizeof(int32_t), rt->stream), "DtoH(next_tok)", err, err_cap) != 0) return -1;
  }
  if (out_logits_host) {
    if (muse_cu_ok(cuMemcpyDtoHAsync(out_logits_host, rt->d_logits, (size_t)rt->meta.hp.n_vocab * sizeof(float), rt->stream), "DtoH(logits)", err, err_cap) != 0) return -1;
  }
  if (muse_cu_ok(cuStreamSynchronize(rt->stream), "StreamSync", err, err_cap) != 0) return -1;
  return 0;
}

static inline int muse_prefill_ids(MuseRuntime* rt, const int32_t* ids, int n, int32_t* out_next_tok, float* out_logits_host, char* err, size_t err_cap) {
  int off = 0;
  while (off < n) {
    int take = (n - off) > MUSE_M_MAX ? MUSE_M_MAX : (n - off);
    int is_last = (off + take == n);
    if (muse_forward_chunk(rt, ids + off, take, is_last ? out_next_tok : NULL, is_last ? out_logits_host : NULL, err, err_cap) != 0) {
      return -1;
    }
    off += take;
  }
  return 0;
}

// ---- CLI Entrypoint (`llb_muse_main`) ---------------------------------------
static inline int llb_muse_main(int argc, char** argv) {
  const char* gguf_path = getenv("LLB_GGUF");
  const char* prompt = NULL;
  const char* raw_tokens_str = NULL;
  const char* logits_out_path = NULL;
  int max_tokens = 64;
  int ctx_cap = 4096;
  int bench_pp = 0, bench_tg = 0;
  int exact_mode = 0, no_graph = 0, raw_prompt = 0, chat_mode = 0;

  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--muse") || !strcmp(argv[i], "--muse-glimmer")) continue;
    else if ((!strcmp(argv[i], "-m") || !strcmp(argv[i], "--model")) && i + 1 < argc) gguf_path = argv[++i];
    else if ((!strcmp(argv[i], "-p") || !strcmp(argv[i], "--prompt")) && i + 1 < argc) prompt = argv[++i];
    else if (!strcmp(argv[i], "--raw-tokens") && i + 1 < argc) raw_tokens_str = argv[++i];
    else if (!strcmp(argv[i], "--logits-out") && i + 1 < argc) logits_out_path = argv[++i];
    else if ((!strcmp(argv[i], "-n") || !strcmp(argv[i], "--max-tokens")) && i + 1 < argc) max_tokens = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) ctx_cap = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--bench-pp") && i + 1 < argc) bench_pp = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--bench-tg") && i + 1 < argc) bench_tg = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--exact")) exact_mode = 1;
    else if (!strcmp(argv[i], "--no-graph")) no_graph = 1;
    else if (!strcmp(argv[i], "--raw")) raw_prompt = 1;
    else if (!strcmp(argv[i], "--chat")) chat_mode = 1;
    else if (argv[i][0] != '-' && strstr(argv[i], ".gguf") != NULL) gguf_path = argv[i];
  }

  if (!gguf_path) {
    fprintf(stderr, "usage: llb-muse -m <Muse-Glimmer.gguf> [-p <prompt> | --raw-tokens 1,2,3] [-n 64] [--chat] [--bench-pp 128 --bench-tg 128] [--exact] [--logits-out file.f32]\n");
    return 2;
  }

  MuseRuntime* rt = (MuseRuntime*)calloc(1, sizeof(MuseRuntime));
  char err[512] = {0};
  if (muse_rt_init(rt, gguf_path, ctx_cap, exact_mode, no_graph, err, sizeof err) != 0) {
    fprintf(stderr, "[muse] init error: %s\n", err);
    muse_rt_free(rt); free(rt);
    return 1;
  }

  const MuseHParams* hp = &rt->meta.hp;
  fprintf(stderr, "[muse] loaded '%s' arch=%s L=%d D=%d FF=%d H=%d KV=%d HD=%d SWA=%d V=%d ctx=%d graph=%d exact=%d (weights=%.2f GiB kv=%.1f MiB)\n",
          hp->name[0] ? hp->name : gguf_path, hp->arch,
          hp->n_layer, hp->n_embd, hp->n_ff, hp->n_head, hp->n_head_kv, hp->head_dim,
          hp->sliding_window, hp->n_vocab, rt->ctx_cap, rt->use_graph, rt->exact_mode,
          (double)rt->vram_weights_bytes / (1024.0 * 1024.0 * 1024.0),
          (double)rt->vram_kv_bytes / (1024.0 * 1024.0));

  if (bench_pp > 0 || bench_tg > 0) {
    int pp = bench_pp > 0 ? bench_pp : 128;
    int tg = bench_tg > 0 ? bench_tg : 64;
    int32_t* ptoks = (int32_t*)malloc((size_t)pp * sizeof(int32_t));
    for (int i = 0; i < pp; i++) ptoks[i] = (i == 0 && hp->bos_token_id >= 0) ? hp->bos_token_id : (100 + (i % 1000));
    int32_t tok = 0;
    // Warmup 1 step + capture graph
    muse_rt_reset(rt);
    if (muse_prefill_ids(rt, ptoks, 1, &tok, NULL, err, sizeof err) != 0) { fprintf(stderr, "warmup err: %s\n", err); return 1; }
    if (muse_forward_chunk(rt, &tok, 1, &tok, NULL, err, sizeof err) != 0) { fprintf(stderr, "warmup m1 err: %s\n", err); return 1; }

    // Measure prefill
    muse_rt_reset(rt);
    double t0 = muse_now_ms();
    if (muse_prefill_ids(rt, ptoks, pp, &tok, NULL, err, sizeof err) != 0) { fprintf(stderr, "pp err: %s\n", err); return 1; }
    double pp_ms = muse_now_ms() - t0;

    // Measure decode
    double t1 = muse_now_ms();
    for (int i = 0; i < tg; i++) {
      if (muse_forward_chunk(rt, &tok, 1, &tok, NULL, err, sizeof err) != 0) { fprintf(stderr, "tg err: %s\n", err); return 1; }
    }
    double tg_ms = muse_now_ms() - t1;
    printf("{\"bench\":true,\"pp_tokens\":%d,\"pp_ms\":%.2f,\"pp_tok_s\":%.2f,\"tg_tokens\":%d,\"tg_ms\":%.2f,\"tg_tok_s\":%.2f,\"graph\":%d,\"exact\":%d}\n",
           pp, pp_ms, (double)pp * 1000.0 / pp_ms, tg, tg_ms, (double)tg * 1000.0 / tg_ms, rt->use_graph, rt->exact_mode);
    free(ptoks);
    muse_rt_free(rt); free(rt);
    return 0;
  }

  int32_t* pids = (int32_t*)malloc(65536 * sizeof(int32_t));
  int pn = 0;
  if (raw_tokens_str) {
    const char* s = raw_tokens_str;
    while (*s && pn < 65535) {
      while (*s == ',' || *s == ' ') s++;
      if (!*s) break;
      char* end = NULL;
      long v = strtol(s, &end, 10);
      if (end == s) break;
      pids[pn++] = (int32_t)v;
      s = end;
    }
  } else {
    const char* ptext = prompt ? prompt : "What is 2 + 2?";
    char* full = NULL;
    if (chat_mode) {
      size_t sz = strlen(ptext) + 256;
      full = (char*)malloc(sz);
      snprintf(full, sz, "<|begin_of_text|><|start|>user<|message|>%s<|eot|><|start|>assistant to=user<|message|>", ptext);
      pn = muse_tok_encode(&rt->meta.tok, full, 1, pids, 65535);
      free(full);
    } else {
      if (hp->add_bos_token && hp->bos_token_id >= 0 && !raw_prompt) pids[pn++] = hp->bos_token_id;
      pn += muse_tok_encode(&rt->meta.tok, ptext, 1, pids + pn, 65535 - pn);
    }
  }

  fprintf(stderr, "[muse] prompt_tokens=%d:", pn);
  for (int i = 0; i < pn && i < 24; i++) fprintf(stderr, " %d", pids[i]);
  if (pn > 24) fprintf(stderr, " ...");
  fprintf(stderr, "\n");

  float* h_logits = logits_out_path ? (float*)malloc((size_t)hp->n_vocab * sizeof(float)) : NULL;
  int32_t next_tok = 0;
  double t0 = muse_now_ms();
  if (muse_prefill_ids(rt, pids, pn, &next_tok, h_logits, err, sizeof err) != 0) {
    fprintf(stderr, "[muse] prefill error: %s\n", err);
    free(h_logits); free(pids); muse_rt_free(rt); free(rt);
    return 1;
  }
  double pp_ms = muse_now_ms() - t0;

  if (logits_out_path && h_logits) {
    FILE* lf = fopen(logits_out_path, "wb");
    if (lf) { fwrite(h_logits, sizeof(float), (size_t)hp->n_vocab, lf); fclose(lf); }
  }

  int32_t* gen = (int32_t*)malloc((size_t)(max_tokens + 4) * sizeof(int32_t));
  int gn = 0;
  double t_dec = muse_now_ms();
  for (int step = 0; step < max_tokens; step++) {
    gen[gn++] = next_tok;
    if (rt->meta.tok.loaded) {
      if (muse_tok_is_eog(&rt->meta.tok, next_tok)) break;
      char piece[512] = {0};
      int pl = muse_tok_piece(&rt->meta.tok, next_tok, piece, sizeof piece);
      if (pl > 0) { fwrite(piece, 1, (size_t)pl, stdout); fflush(stdout); }
    }
    if (step + 1 >= max_tokens || rt->pos >= rt->ctx_cap) break;
    int32_t nxt = 0;
    if (muse_forward_chunk(rt, &next_tok, 1, &nxt, NULL, err, sizeof err) != 0) {
      fprintf(stderr, "\n[muse] decode error: %s\n", err);
      break;
    }
    next_tok = nxt;
  }
  double dec_ms = muse_now_ms() - t_dec;
  fputc('\n', stdout);
  fprintf(stderr, "[muse] gen_ids(%d):", gn);
  for (int i = 0; i < gn && i < 32; i++) fprintf(stderr, " %d", gen[i]);
  fprintf(stderr, "\n[muse] timing: prefill=%d tok in %.1f ms (%.1f tok/s), decode=%d tok in %.1f ms (%.1f tok/s)\n",
          pn, pp_ms, pp_ms > 0 ? (double)pn * 1000.0 / pp_ms : 0.0,
          gn > 1 ? gn - 1 : 0, dec_ms, (gn > 1 && dec_ms > 0) ? (double)(gn - 1) * 1000.0 / dec_ms : 0.0);

  free(gen); free(h_logits); free(pids);
  muse_rt_free(rt); free(rt);
  return 0;
}

#endif // LLB_MUSE_H
