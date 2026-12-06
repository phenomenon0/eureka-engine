// host/llb_inkling.h — Native C11 CUDA Turbo Runtime for Inkling 2 Mini (`inkling2_loop`)
// Compiled directly inside Eureka's ONE `engine_gpu` binary (TRUE SINGLE-ENGINE PURITY:
// zero CMake, zero cuBLAS, zero vendored Strata binary!).
// Cross-platform (Linux / Windows CUDA), lazy NVRTC compilation of embedded `host/llb_inkling.cuh`
// cached at ~/.cache/eureka/nvrtc/inkling-<hash>-smXY.gpu (zero cost for Qwen!).
#ifndef LLB_INKLING_H
#define LLB_INKLING_H

#include <cuda.h>
#include <nvrtc.h>
#include <math.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <direct.h>
#include <process.h>
#define INK_MKDIR(p) _mkdir(p)
#define INK_GETPID() ((long)_getpid())
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#define INK_MKDIR(p) mkdir((p), 0755)
#define INK_GETPID() ((long)getpid())
#endif

#include "llb_inkling_fmt.h"
#include "llb_inkling_cpu.h"

static const char ink_cuh_src[] = {
#embed "llb_inkling.cuh"
  , 0
};

#define INK_Q8_1_BYTES 48

typedef struct {
  CUdevice   dev;
  CUcontext  ctx;
  CUstream   stream;
  CUmodule   mod;
  int        sm_maj, sm_min;
  // Core + sm_86 Turbo Kernels (0 B stack spills across all kernels!)
  CUfunction fn_embed_norm;
  CUfunction fn_rms_norm;
  CUfunction fn_rms_norm_q8;
  CUfunction fn_quantize_q8_1;
  CUfunction fn_attn_res_mix;
  CUfunction fn_ctrl_cat_rms;
  CUfunction fn_ctrl_down;
  CUfunction fn_ctrl_apply;
  CUfunction fn_linear_m;
  CUfunction fn_linear_q8_m;
  CUfunction fn_qkvrg_s_fused;
  CUfunction fn_linear_fast_m;
  CUfunction fn_qkvrg_s_fast;
  CUfunction fn_post_qkv_fused;
  CUfunction fn_rel_table;
  CUfunction fn_flash_gqa;
  CUfunction fn_flash_gqa_splitk;
  CUfunction fn_flash_gqa_reduce;
  CUfunction fn_flash_gqa_prefill;
  CUfunction fn_sconv4_seq;
  CUfunction fn_moe_route_topk8;
  CUfunction fn_moe_route_part;
  CUfunction fn_moe_route_select;
  CUfunction fn_moe_gu_situ;
  CUfunction fn_moe_dn_reduce;
  CUfunction fn_moe_gu_situ_fast;
  CUfunction fn_moe_dn_reduce_fast;
  CUfunction fn_moe_bucket_m;
  CUfunction fn_moe_gu_situ_batched;
  CUfunction fn_moe_dn_batched;
  CUfunction fn_gemm_bf16_hmma;
  CUfunction fn_gemm_q8row_imma;
  CUfunction fn_gemm_sk_imma;
  CUfunction fn_softcap_argmax;
  CUfunction fn_scr_build_bf16;
  CUfunction fn_scr_pass1_i8;
  CUfunction fn_scr_pass2_bf16_part;
  CUfunction fn_unembed_argmax_part;
  CUfunction fn_unembed_argmax_sk;
  CUfunction fn_argmax_merge;
  CUfunction fn_graph_step_prep;
  CUfunction fn_inc_pos;
} InkCuda;

#define INK_Q8_1_BYTES 48

typedef struct {
  uint64_t ptr;
  uint32_t dn_off;
  uint8_t  gu_code;
  uint8_t  dn_code;
  uint16_t pad;
} InkExpDevHost;

#define INK_Q8_1_BYTES 48

typedef struct {
  const float* p[8];
  int count;
} InkDepthPtrsHost;

#define INK_Q8_1_BYTES 48

typedef struct {
  uint64_t w;
  uint64_t out;
  int      n_total;
  int      n_rows;
  int      row_off;
  int      pad;
} InkProjDescHost;

#define INK_Q8_1_BYTES 48

typedef struct {
  InkProjDescHost d[6];
  int             n_proj;
  int             total_rows;
} InkProj6Host;

static inline double ink_now_ms(void) {
#ifdef _WIN32
  static LARGE_INTEGER freq = {0};
  LARGE_INTEGER c;
  if (!freq.QuadPart) QueryPerformanceFrequency(&freq);
  QueryPerformanceCounter(&c);
  return (double)c.QuadPart * 1000.0 / (double)freq.QuadPart;
#else
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
#endif
}

static uint64_t ink_fnv64(const char* s, size_t n) {
  uint64_t h = 14695981039346656037ull;
  for (size_t i = 0; i < n; i++) h = (h ^ (uint8_t)s[i]) * 1099511628211ull;
  return h;
}

static void ink_mkdirs(const char* dir) {
  char tmp[4096];
  size_t n = strlen(dir);
  if (n == 0 || n >= sizeof tmp) return;
  memcpy(tmp, dir, n + 1);
  for (size_t k = 1; k < n; k++) {
    if (tmp[k] == '/' || tmp[k] == '\\') {
      if (k == 2 && tmp[1] == ':') continue;
      char sep = tmp[k];
      tmp[k] = 0; (void)INK_MKDIR(tmp); tmp[k] = sep;
    }
  }
  (void)INK_MKDIR(tmp);
}

static int ink_cuda_init(InkCuda* ic, char* err, size_t err_cap) {
  memset(ic, 0, sizeof *ic);
  if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&ic->dev, 0) != CUDA_SUCCESS) {
    snprintf(err, err_cap, "cuInit/cuDeviceGet failed");
    return -1;
  }
  if (cuCtxGetCurrent(&ic->ctx) != CUDA_SUCCESS || ic->ctx == NULL) {
    if (cuDevicePrimaryCtxRetain(&ic->ctx, ic->dev) != CUDA_SUCCESS || cuCtxSetCurrent(ic->ctx) != CUDA_SUCCESS) {
      snprintf(err, err_cap, "cuDevicePrimaryCtxRetain failed");
      return -1;
    }
  }
  if (cuStreamCreate(&ic->stream, CU_STREAM_DEFAULT) != CUDA_SUCCESS) {
    snprintf(err, err_cap, "cuStreamCreate failed");
    return -1;
  }
  int maj = 0, min = 0;
  cuDeviceGetAttribute(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, ic->dev);
  cuDeviceGetAttribute(&min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, ic->dev);
  ic->sm_maj = maj; ic->sm_min = min;

  size_t src_len = sizeof(ink_cuh_src) - 1;
  uint64_t h = ink_fnv64(ink_cuh_src, src_len);

  // Check XDG / Win32 NVRTC cache first (portable stdio read!)
  char cache_dir[3800] = {0}, cache_path[4096] = {0};
  const char* ex = getenv("BEND_GPU_CACHE_DIR");
  const char* xdg = getenv("XDG_CACHE_HOME");
  const char* home = getenv("HOME");
  const char* la = getenv("LOCALAPPDATA");
  const char* td = getenv("TEMP");
  if (!td || !*td) td = getenv("TMP");
  if (ex && *ex) snprintf(cache_dir, sizeof cache_dir, "%s", ex);
  else if (xdg && xdg[0] == '/') snprintf(cache_dir, sizeof cache_dir, "%s/eureka/nvrtc", xdg);
  else if (home && home[0] == '/') snprintf(cache_dir, sizeof cache_dir, "%s/.cache/eureka/nvrtc", home);
  else if (la && *la) snprintf(cache_dir, sizeof cache_dir, "%s/Eureka/nvrtc", la);
  else if (td && *td) snprintf(cache_dir, sizeof cache_dir, "%s/eureka-nvrtc-cache", td);
  if (cache_dir[0]) {
    ink_mkdirs(cache_dir);
    snprintf(cache_path, sizeof cache_path, "%s/inkling-%016llx-sm%d%d.gpu",
      cache_dir, (unsigned long long)h, maj, min);
    FILE* cfp = fopen(cache_path, "rb");
    if (cfp) {
      if (fseek(cfp, 0, SEEK_END) == 0) {
        long csz = ftell(cfp);
        if (csz > 8 && csz < (64L << 20) && fseek(cfp, 0, SEEK_SET) == 0) {
          char* cbuf = (char*)malloc((size_t)csz + 1);
          if (cbuf && fread(cbuf, 1, (size_t)csz, cfp) == (size_t)csz) {
            cbuf[csz] = 0;
            uint64_t key = 0;
            memcpy(&key, cbuf, 8);
            if (key == h && cuModuleLoadData(&ic->mod, cbuf + 8) == CUDA_SUCCESS) {
              free(cbuf); fclose(cfp);
              goto load_fns;
            }
          }
          free(cbuf);
        }
      }
      fclose(cfp);
    }
  }

  // Compile lazily via NVRTC (zero CMake / zero nvcc at runtime)
  {
    nvrtcProgram prog;
    if (nvrtcCreateProgram(&prog, ink_cuh_src, "llb_inkling.cuh", 0, NULL, NULL) != NVRTC_SUCCESS) {
      snprintf(err, err_cap, "nvrtcCreateProgram failed");
      return -1;
    }
    char arch[32];
    snprintf(arch, sizeof arch, "--gpu-architecture=sm_%d%d", maj, min);
    const char* opts[] = { arch, "--use_fast_math" };
    nvrtcResult rc = nvrtcCompileProgram(prog, 2, opts);
    if (rc != NVRTC_SUCCESS) {
      size_t log_sz = 0;
      nvrtcGetProgramLogSize(prog, &log_sz);
      char* log = (char*)calloc(log_sz + 1, 1);
      if (log) { nvrtcGetProgramLog(prog, log); fprintf(stderr, "inkling NVRTC log:\n%s\n", log); free(log); }
      nvrtcDestroyProgram(&prog);
      snprintf(err, err_cap, "NVRTC compile failed for sm_%d%d", maj, min);
      return -1;
    }
    size_t bin_sz = 0;
    int use_cubin = (nvrtcGetCUBINSize(prog, &bin_sz) == NVRTC_SUCCESS && bin_sz > 0);
    if (!use_cubin) nvrtcGetPTXSize(prog, &bin_sz);
    char* bin = (char*)malloc(bin_sz + 1);
    if (!bin) { nvrtcDestroyProgram(&prog); snprintf(err, err_cap, "OOM for NVRTC binary"); return -1; }
    if (use_cubin) nvrtcGetCUBIN(prog, bin);
    else nvrtcGetPTX(prog, bin);
    bin[bin_sz] = 0;
    nvrtcDestroyProgram(&prog);

    if (cuModuleLoadData(&ic->mod, bin) != CUDA_SUCCESS) {
      free(bin);
      snprintf(err, err_cap, "cuModuleLoadData failed");
      return -1;
    }
    if (cache_path[0]) {
      char tmp_p[4128];
      snprintf(tmp_p, sizeof tmp_p, "%s.tmp.%ld", cache_path, INK_GETPID());
      FILE* wfp = fopen(tmp_p, "wb");
      if (wfp) {
        size_t w1 = fwrite(&h, 1, 8, wfp);
        size_t w2 = fwrite(bin, 1, bin_sz, wfp);
        fclose(wfp);
        if (w1 == 8 && w2 == bin_sz) rename(tmp_p, cache_path);
        else remove(tmp_p);
      }
    }
    free(bin);
  }

load_fns:
  {
    struct { CUfunction* fn; const char* name; } syms[] = {
      { &ic->fn_embed_norm,          "ink_embed_norm" },
      { &ic->fn_rms_norm,            "ink_rms_norm" },
      { &ic->fn_rms_norm_q8,         "ink_rms_norm_q8" },
      { &ic->fn_quantize_q8_1,       "ink_quantize_q8_1" },
      { &ic->fn_attn_res_mix,        "ink_attn_res_mix" },
      { &ic->fn_ctrl_cat_rms,        "ink_ctrl_cat_rms" },
      { &ic->fn_ctrl_down,           "ink_ctrl_down" },
      { &ic->fn_ctrl_apply,          "ink_ctrl_apply" },
      { &ic->fn_linear_m,            "ink_linear_m" },
      { &ic->fn_linear_q8_m,         "ink_linear_q8_m" },
      { &ic->fn_qkvrg_s_fused,       "ink_qkvrg_s_fused" },
      { &ic->fn_linear_fast_m,       "ink_linear_fast_m" },
      { &ic->fn_qkvrg_s_fast,        "ink_qkvrg_s_fast" },
      { &ic->fn_post_qkv_fused,      "ink_post_qkv_fused" },
      { &ic->fn_rel_table,           "ink_rel_table" },
      { &ic->fn_flash_gqa,           "ink_flash_gqa" },
      { &ic->fn_flash_gqa_splitk,    "ink_flash_gqa_splitk" },
      { &ic->fn_flash_gqa_reduce,    "ink_flash_gqa_reduce" },
      { &ic->fn_flash_gqa_prefill,   "ink_flash_gqa_prefill" },
      { &ic->fn_sconv4_seq,          "ink_sconv4_seq" },
      { &ic->fn_moe_route_topk8,     "ink_moe_route_topk8" },
      { &ic->fn_moe_route_part,      "ink_moe_route_part" },
      { &ic->fn_moe_route_select,    "ink_moe_route_select" },
      { &ic->fn_moe_gu_situ,         "ink_moe_gu_situ" },
      { &ic->fn_moe_dn_reduce,       "ink_moe_dn_reduce" },
      { &ic->fn_moe_gu_situ_fast,    "ink_moe_gu_situ_fast" },
      { &ic->fn_moe_dn_reduce_fast,  "ink_moe_dn_reduce_fast" },
      { &ic->fn_moe_bucket_m,        "ink_moe_bucket_m" },
      { &ic->fn_moe_gu_situ_batched, "ink_moe_gu_situ_batched" },
      { &ic->fn_moe_dn_batched,      "ink_moe_dn_batched" },
      { &ic->fn_gemm_bf16_hmma,      "ink_gemm_bf16_hmma" },
      { &ic->fn_gemm_q8row_imma,     "ink_gemm_q8row_imma" },
      { &ic->fn_gemm_sk_imma,        "ink_gemm_sk_imma" },
      { &ic->fn_softcap_argmax,      "ink_softcap_argmax" },
      { &ic->fn_scr_build_bf16,      "ink_scr_build_bf16" },
      { &ic->fn_scr_pass1_i8,        "ink_scr_pass1_i8" },
      { &ic->fn_scr_pass2_bf16_part, "ink_scr_pass2_bf16_part" },
      { &ic->fn_unembed_argmax_part, "ink_unembed_argmax_part" },
      { &ic->fn_unembed_argmax_sk,   "ink_unembed_argmax_sk" },
      { &ic->fn_argmax_merge,        "ink_argmax_merge" },
      { &ic->fn_graph_step_prep,     "ink_graph_step_prep" },
      { &ic->fn_inc_pos,             "ink_inc_pos" },
    };
    for (size_t i = 0; i < sizeof(syms) / sizeof(syms[0]); i++) {
      if (cuModuleGetFunction(syms[i].fn, ic->mod, syms[i].name) != CUDA_SUCCESS) {
        snprintf(err, err_cap, "missing inkling kernel %s", syms[i].name);
        return -1;
      }
    }
  }
  return 0;
}

static inline CUdeviceptr ink_dalloc(size_t n) {
  CUdeviceptr p = 0;
  if (n == 0) n = 16;
  if (cuMemAlloc(&p, n) != CUDA_SUCCESS) return 0;
  cuMemsetD8(p, 0, n);
  return p;
}

static inline float ink_max_abs_diff(const float* a, const float* b, size_t n) {
  float mx = 0.0f;
  for (size_t i = 0; i < n; i++) {
    float d = fabsf(a[i] - b[i]);
    if (d > mx) mx = d;
  }
  return mx;
}

static inline float ink_cosine_sim(const float* a, const float* b, size_t n) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < n; i++) {
    dot += (double)a[i] * b[i];
    na  += (double)a[i] * a[i];
    nb  += (double)b[i] * b[i];
  }
  if (na <= 0.0 || nb <= 0.0) return 0.0f;
  return (float)(dot / sqrt(na * nb));
}

// ============================================================================
// Full 15/15 CPU-vs-GPU Numerical Oracle + Turbo Kernel + CUDA Graph Self-Check
// Verifies EVERY Inkling 2 Mini CUDA kernel against FP32 CPU reference on GPU!
// ============================================================================
static int ink_gpu_selfcheck(void) {
  InkCuda ic;
  char err[256] = {0};
  if (ink_cuda_init(&ic, err, sizeof err) != 0) {
    fprintf(stderr, "inkling selfcheck: cuda init failed: %s\n", err);
    return 1;
  }
  int fails = 0;
  const int M = 3, D = 2304;
  float *h_x = (float*)malloc((size_t)M * D * 4), *h_y_cpu = (float*)malloc((size_t)M * D * 4), *h_y_gpu = (float*)malloc((size_t)M * D * 4);
  float *h_w = (float*)malloc((size_t)D * 4);
  for (int i = 0; i < M * D; i++) h_x[i] = 0.35f * sinf((float)(i + 1) * 0.017f);
  for (int i = 0; i < D; i++) h_w[i] = 1.0f + 0.15f * cosf((float)i * 0.031f);

  // 1. RMSNorm + EmbedNorm (BF16)
  {
    int V = 32, fmt = INK_F_BF16;
    uint16_t* h_emb = (uint16_t*)malloc((size_t)V * D * 2);
    for (int i = 0; i < V * D; i++) {
      float f = 0.4f * sinf((float)(i + 3) * 0.011f);
      uint32_t u; memcpy(&u, &f, 4); h_emb[i] = (uint16_t)(u >> 16);
    }
    int32_t ids[3] = { 2, 17, 31 };
    ink_cpu_embed_norm((const uint8_t*)h_emb, fmt, V, h_w, ids, h_y_cpu, M, D);
    CUdeviceptr d_emb = ink_dalloc((size_t)V * D * 2), d_w = ink_dalloc((size_t)D * 4);
    CUdeviceptr d_ids = ink_dalloc(sizeof ids), d_out = ink_dalloc((size_t)M * D * 4);
    cuMemcpyHtoD(d_emb, h_emb, (size_t)V * D * 2); cuMemcpyHtoD(d_w, h_w, (size_t)D * 4); cuMemcpyHtoD(d_ids, ids, sizeof ids);
    int m_a = M, d_a = D;
    void* args[] = { &d_emb, &fmt, &V, &d_w, &d_ids, &d_out, &m_a, &d_a };
    cuLaunchKernel(ic.fn_embed_norm, (unsigned)M, 1, 1, 256, 1, 1, 0, ic.stream, args, NULL);
    cuStreamSynchronize(ic.stream);
    cuMemcpyDtoH(h_y_gpu, d_out, (size_t)M * D * 4);
    float diff = ink_max_abs_diff(h_y_cpu, h_y_gpu, (size_t)M * D);
    fprintf(stderr, "  [1/15] ink_embed_norm (BF16, M=%d, D=%d): max_abs_err=%.2e %s\n", M, D, diff, diff < 1e-5f ? "PASS" : "FAIL");
    if (diff >= 1e-5f) fails++;
    cuMemFree(d_emb); cuMemFree(d_w); cuMemFree(d_ids); cuMemFree(d_out); free(h_emb);
  }

  // 2. Zero-Spill Kimi AttnRes Depth Mix (S=4 sources, n_q=3 fused queries + RMSNorm)
  {
    int S = 4, nq = 3;
    float* srcs[4];
    CUdeviceptr d_srcs[4];
    for (int s = 0; s < S; s++) {
      srcs[s] = (float*)malloc((size_t)M * D * 4);
      for (int i = 0; i < M * D; i++) srcs[s][i] = 0.25f * sinf((float)(i + 7 * s + 1) * 0.019f);
      d_srcs[s] = ink_dalloc((size_t)M * D * 4);
      cuMemcpyHtoD(d_srcs[s], srcs[s], (size_t)M * D * 4);
    }
    float* h_q = (float*)malloc((size_t)nq * D * 4);
    for (int i = 0; i < nq * D; i++) h_q[i] = 0.1f * cosf((float)(i + 1) * 0.029f);
    float* h_out_cpu = (float*)malloc((size_t)nq * M * D * 4);
    float* h_out_gpu = (float*)malloc((size_t)nq * M * D * 4);
    ink_cpu_attn_res_mix((const float* const*)srcs, S, h_q, h_out_cpu, nq, M, D, h_w, h_w, NULL);
    InkDepthPtrsHost st; memset(&st, 0, sizeof st); st.count = S;
    for (int s = 0; s < S; s++) st.p[s] = (const float*)d_srcs[s];
    CUdeviceptr d_q = ink_dalloc((size_t)nq * D * 4), d_out = ink_dalloc((size_t)nq * M * D * 4);
    CUdeviceptr d_w = ink_dalloc((size_t)D * 4), d_nul = 0;
    cuMemcpyHtoD(d_q, h_q, (size_t)nq * D * 4); cuMemcpyHtoD(d_w, h_w, (size_t)D * 4);
    int m_a = M, d_a = D;
    void* args[] = { &st, &d_q, &d_out, &nq, &m_a, &d_a, &d_w, &d_w, &d_nul };
    cuLaunchKernel(ic.fn_attn_res_mix, (unsigned)M, 1, 1, 256, 1, 1, 0, ic.stream, args, NULL);
    cuStreamSynchronize(ic.stream);
    cuMemcpyDtoH(h_out_gpu, d_out, (size_t)nq * M * D * 4);
    float diff = ink_max_abs_diff(h_out_cpu, h_out_gpu, (size_t)nq * M * D);
    fprintf(stderr, "  [2/15] ink_attn_res_mix (0B-spill, S=%d, n_q=%d, M=%d): max_abs_err=%.2e %s\n", S, nq, M, diff, diff < 1e-5f ? "PASS" : "FAIL");
    if (diff >= 1e-5f) fails++;
    for (int s = 0; s < S; s++) { free(srcs[s]); cuMemFree(d_srcs[s]); }
    free(h_q); free(h_out_cpu); free(h_out_gpu); cuMemFree(d_q); cuMemFree(d_out); cuMemFree(d_w);
  }

  // 3. Rank-64 tanh LoopControl (cat_rms + down + apply)
  {
    int rank = 64, D2 = 2 * D;
    float* h_msg = (float*)malloc((size_t)M * D * 4);
    float* h_wd = (float*)malloc((size_t)rank * D2 * 4);
    float* h_wg = (float*)malloc((size_t)D * rank * 4);
    float* h_wf = (float*)malloc((size_t)D * rank * 4);
    for (int i = 0; i < M * D; i++) h_msg[i] = 0.3f * cosf((float)(i + 5) * 0.023f);
    for (int i = 0; i < rank * D2; i++) h_wd[i] = 0.01f * sinf((float)(i + 1) * 0.013f);
    for (int i = 0; i < D * rank; i++) { h_wg[i] = 0.02f * cosf((float)i * 0.017f); h_wf[i] = 0.02f * sinf((float)i * 0.019f); }
    ink_cpu_loop_ctrl(h_x, h_msg, h_wd, h_wg, h_wf, h_y_cpu, M, D, rank);
    CUdeviceptr d_x = ink_dalloc((size_t)M * D * 4), d_msg = ink_dalloc((size_t)M * D * 4);
    CUdeviceptr d_cat = ink_dalloc((size_t)M * D2 * 4), d_gate = ink_dalloc((size_t)M * rank * 4);
    CUdeviceptr d_wd = ink_dalloc((size_t)rank * D2 * 4), d_wg = ink_dalloc((size_t)D * rank * 4), d_wf = ink_dalloc((size_t)D * rank * 4);
    CUdeviceptr d_out = ink_dalloc((size_t)M * D * 4);
    cuMemcpyHtoD(d_x, h_x, (size_t)M * D * 4); cuMemcpyHtoD(d_msg, h_msg, (size_t)M * D * 4);
    cuMemcpyHtoD(d_wd, h_wd, (size_t)rank * D2 * 4); cuMemcpyHtoD(d_wg, h_wg, (size_t)D * rank * 4); cuMemcpyHtoD(d_wf, h_wf, (size_t)D * rank * 4);
    int m_a = M, d_a = D;
    void* a1[] = { &d_x, &d_msg, &d_cat, &m_a, &d_a };
    void* a2[] = { &d_cat, &d_wd, &d_gate, &m_a, &D2, &rank };
    void* a3[] = { &d_x, &d_msg, &d_gate, &d_wg, &d_wf, &d_out, &m_a, &d_a, &rank };
    cuLaunchKernel(ic.fn_ctrl_cat_rms, (unsigned)M, 1, 1, 256, 1, 1, 0, ic.stream, a1, NULL);
    cuLaunchKernel(ic.fn_ctrl_down, (unsigned)rank, (unsigned)M, 1, 256, 1, 1, 0, ic.stream, a2, NULL);
    cuLaunchKernel(ic.fn_ctrl_apply, (unsigned)((D + 255) / 256), (unsigned)M, 1, 256, 1, 1, 0, ic.stream, a3, NULL);
    cuStreamSynchronize(ic.stream);
    cuMemcpyDtoH(h_y_gpu, d_out, (size_t)M * D * 4);
    float diff = ink_max_abs_diff(h_y_cpu, h_y_gpu, (size_t)M * D);
    fprintf(stderr, "  [3/15] ink_loop_ctrl (vec4+smem, rank=%d, M=%d, D=%d): max_abs_err=%.2e %s\n", rank, M, D, diff, diff < 1e-5f ? "PASS" : "FAIL");
    if (diff >= 1e-5f) fails++;
    free(h_msg); free(h_wd); free(h_wg); free(h_wf);
    cuMemFree(d_x); cuMemFree(d_msg); cuMemFree(d_cat); cuMemFree(d_gate); cuMemFree(d_wd); cuMemFree(d_wg); cuMemFree(d_wf); cuMemFree(d_out);
  }

  // 4. Unified Multi-Token Linear GEMV (Q8_ROW exact FP32)
  {
    int N = 256, K = 2304, fmt = INK_F_Q8ROW;
    size_t wb = (size_t)N * 4 + (size_t)N * K;
    uint8_t* h_W = (uint8_t*)malloc(wb);
    float* scs = (float*)h_W;
    int8_t* q8 = (int8_t*)(h_W + (size_t)N * 4);
    for (int r = 0; r < N; r++) {
      scs[r] = 0.004f * (1.0f + 0.1f * (float)(r & 7));
      for (int k = 0; k < K; k++) q8[(size_t)r * K + k] = (int8_t)(((r * 31 + k * 17) % 241) - 120);
    }
    float* yc = (float*)malloc((size_t)M * N * 4);
    float* yg = (float*)malloc((size_t)M * N * 4);
    ink_cpu_linear_m(h_W, fmt, N, N, K, h_x, yc, M);
    CUdeviceptr d_W = ink_dalloc(wb), d_X = ink_dalloc((size_t)M * K * 4), d_Y = ink_dalloc((size_t)M * N * 4);
    cuMemcpyHtoD(d_W, h_W, wb); cuMemcpyHtoD(d_X, h_x, (size_t)M * K * 4);
    int m_a = M;
    void* args[] = { &d_W, &fmt, &N, &N, &K, &d_X, &d_Y, &m_a };
    cuLaunchKernel(ic.fn_linear_m, (unsigned)((N + 3) / 4), 1, 1, 128, 1, 1, 0, ic.stream, args, NULL);
    cuStreamSynchronize(ic.stream);
    cuMemcpyDtoH(yg, d_Y, (size_t)M * N * 4);
    float diff = ink_max_abs_diff(yc, yg, (size_t)M * N);
    fprintf(stderr, "  [4/15] ink_linear_m (Q8_ROW LDG128, N=%d, K=%d, M=%d): max_abs_err=%.2e %s\n", N, K, M, diff, diff < 1e-4f ? "PASS" : "FAIL");
    if (diff >= 1e-4f) fails++;
    free(h_W); free(yc); free(yg); cuMemFree(d_W); cuMemFree(d_X); cuMemFree(d_Y);
  }

  // 5. Fused Post-QKV (+ Inline RelPos!) + Zero-Sync Split-K Flash-GQA
  {
    int kv_cap = 32, is_swa = 0, pos0 = 0, q_sc_n = 128, r_sc_n = 16;
    float* q_c = (float*)malloc((size_t)M * 24 * 128 * 4);
    float* q_g = (float*)malloc((size_t)M * 24 * 128 * 4);
    float* k_r = (float*)malloc((size_t)M * 1024 * 4);
    float* v_r = (float*)malloc((size_t)M * 1024 * 4);
    float* sw_k = (float*)malloc(1024 * 4 * 4);
    float* sw_v = (float*)malloc(1024 * 4 * 4);
    float* k_dyn = (float*)malloc((size_t)M * 32 * 4);
    float* v_dyn = (float*)malloc((size_t)M * 32 * 4);
    float* hk_c = (float*)calloc(3 * 1024, 4);
    float* hv_c = (float*)calloc(3 * 1024, 4);
    float* r_c = (float*)malloc((size_t)M * 24 * 16 * 4);
    float* r_g = (float*)malloc((size_t)M * 24 * 16 * 4);
    float* q_sc = (float*)malloc(128 * 4);
    float* r_sc = (float*)malloc(16 * 4);
    float* rel_p = (float*)malloc(16 * 1024 * 4);
    float* sinks = (float*)malloc((size_t)M * 24 * 4);
    float* gate = (float*)malloc((size_t)M * 24 * 128 * 4);
    uint16_t* kvk_c = (uint16_t*)calloc((size_t)kv_cap * 1024, 2);
    uint16_t* kvv_c = (uint16_t*)calloc((size_t)kv_cap * 1024, 2);
    float* out_c = (float*)malloc((size_t)M * 24 * 128 * 4);
    float* out_g = (float*)malloc((size_t)M * 24 * 128 * 4);
    float* out_sk = (float*)malloc((size_t)M * 24 * 128 * 4);
    for (int i = 0; i < M * 24 * 128; i++) { q_c[i] = q_g[i] = 0.5f * sinf((float)i * 0.013f); gate[i] = 0.2f * cosf((float)i * 0.011f); }
    for (int i = 0; i < M * 1024; i++) { k_r[i] = 0.4f * cosf((float)i * 0.017f); v_r[i] = 0.3f * sinf((float)i * 0.021f); }
    for (int i = 0; i < 4096; i++) { sw_k[i] = 0.25f * sinf((float)i * 0.07f); sw_v[i] = 0.25f * cosf((float)i * 0.05f); }
    for (int i = 0; i < M * 32; i++) { k_dyn[i] = 0.1f * sinf((float)i); v_dyn[i] = 0.1f * cosf((float)i); }
    for (int i = 0; i < M * 24 * 16; i++) r_c[i] = r_g[i] = 0.3f * sinf((float)i * 0.03f);
    for (int i = 0; i < 128; i++) q_sc[i] = 0.9f + 0.002f * (float)i;
    for (int i = 0; i < 16; i++) r_sc[i] = 0.8f + 0.02f * (float)i;
    for (int i = 0; i < 16 * 1024; i++) rel_p[i] = 0.05f * cosf((float)i * 0.01f);
    for (int i = 0; i < M * 24; i++) sinks[i] = -0.3f + 0.05f * (float)(i & 7);

    ink_cpu_post_qkv_and_flash_gqa(q_c, q_sc, q_sc_n, k_r, v_r, sw_k, sw_v, k_dyn, v_dyn,
      hk_c, hv_c, r_c, r_sc, r_sc_n, rel_p, sinks, gate, kvk_c, kvv_c, kv_cap, is_swa, pos0, M, out_c);

    CUdeviceptr dq = ink_dalloc((size_t)M * 24 * 128 * 4), dqsc = ink_dalloc(128 * 4);
    CUdeviceptr dkr = ink_dalloc((size_t)M * 1024 * 4), dvr = ink_dalloc((size_t)M * 1024 * 4);
    CUdeviceptr dswk = ink_dalloc(4096 * 4), dswv = ink_dalloc(4096 * 4);
    CUdeviceptr dkd = ink_dalloc((size_t)M * 32 * 4), dvd = ink_dalloc((size_t)M * 32 * 4);
    CUdeviceptr dhk = ink_dalloc(3 * 1024 * 4), dhv = ink_dalloc(3 * 1024 * 4);
    CUdeviceptr dr = ink_dalloc((size_t)M * 24 * 16 * 4), drsc = ink_dalloc(16 * 4);
    CUdeviceptr dkvk = ink_dalloc((size_t)kv_cap * 1024 * 2), dkvv = ink_dalloc((size_t)kv_cap * 1024 * 2);
    CUdeviceptr drelp = ink_dalloc(16 * 1024 * 4), drelt = ink_dalloc((size_t)M * 24 * 1025 * 4);
    CUdeviceptr dsink = ink_dalloc((size_t)M * 24 * 4), dgate = ink_dalloc((size_t)M * 24 * 128 * 4);
    CUdeviceptr dout = ink_dalloc((size_t)M * 24 * 128 * 4), dout_sk = ink_dalloc((size_t)M * 24 * 128 * 4);
    CUdeviceptr dpo = ink_dalloc((size_t)M * 24 * 8 * 128 * 4), dpm = ink_dalloc((size_t)M * 24 * 8 * 4), dpl = ink_dalloc((size_t)M * 24 * 8 * 4);
    CUdeviceptr nul = 0;
    cuMemcpyHtoD(dq, q_g, (size_t)M * 24 * 128 * 4); cuMemcpyHtoD(dqsc, q_sc, 128 * 4);
    cuMemcpyHtoD(dkr, k_r, (size_t)M * 1024 * 4); cuMemcpyHtoD(dvr, v_r, (size_t)M * 1024 * 4);
    cuMemcpyHtoD(dswk, sw_k, 4096 * 4); cuMemcpyHtoD(dswv, sw_v, 4096 * 4);
    cuMemcpyHtoD(dkd, k_dyn, (size_t)M * 32 * 4); cuMemcpyHtoD(dvd, v_dyn, (size_t)M * 32 * 4);
    cuMemcpyHtoD(dr, r_g, (size_t)M * 24 * 16 * 4); cuMemcpyHtoD(drsc, r_sc, 16 * 4);
    cuMemcpyHtoD(drelp, rel_p, 16 * 1024 * 4); cuMemcpyHtoD(dsink, sinks, (size_t)M * 24 * 4); cuMemcpyHtoD(dgate, gate, (size_t)M * 24 * 128 * 4);
    int m_a = M, nsp = 4;
    void* apq[] = { &dq, &dqsc, &q_sc_n, &dkr, &dvr, &dswk, &dswv, &dkd, &dvd, &dhk, &dhv, &dr, &drsc, &r_sc_n, &dkvk, &dkvv, &kv_cap, &is_swa, &pos0, &m_a, &nul, &drelp, &drelt };
    void* afg[] = { &dq, &drelt, &dsink, &dgate, &dkvk, &dkvv, &kv_cap, &is_swa, &pos0, &dout, &m_a };
    void* ask[] = { &dq, &drelt, &dsink, &dkvk, &dkvv, &kv_cap, &is_swa, &pos0, &nul, &dpo, &dpm, &dpl, &nsp, &m_a };
    void* are[] = { &dpo, &dpm, &dpl, &dgate, &dout_sk, &nul, &nsp, &m_a };
    cuLaunchKernel(ic.fn_post_qkv_fused, 112, 1, 1, 128, 1, 1, 0, ic.stream, apq, NULL);
    cuLaunchKernel(ic.fn_flash_gqa, 24, (unsigned)M, 1, 32, 1, 1, 0, ic.stream, afg, NULL);
    cuLaunchKernel(ic.fn_flash_gqa_splitk, (unsigned)(8 * nsp), (unsigned)M, 1, 128, 1, 1, 0, ic.stream, ask, NULL);
    cuLaunchKernel(ic.fn_flash_gqa_reduce, 24, (unsigned)M, 1, 32, 1, 1, 0, ic.stream, are, NULL);
    cuStreamSynchronize(ic.stream);
    cuMemcpyDtoH(out_g, dout, (size_t)M * 24 * 128 * 4);
    cuMemcpyDtoH(out_sk, dout_sk, (size_t)M * 24 * 128 * 4);
    float diff = ink_max_abs_diff(out_c, out_g, (size_t)M * 24 * 128);
    float diff_sk = ink_max_abs_diff(out_c, out_sk, (size_t)M * 24 * 128);
    fprintf(stderr, "  [5/15] ink_post_qkv(+rel) + flash_gqa & splitk (24:8, M=%d): err=%.2e splitk_err=%.2e %s\n",
      M, diff, diff_sk, (diff < 1e-5f && diff_sk < 1e-5f) ? "PASS" : "FAIL");
    if (diff >= 1e-5f || diff_sk >= 1e-5f) fails++;
    free(q_c); free(q_g); free(k_r); free(v_r); free(sw_k); free(sw_v); free(k_dyn); free(v_dyn);
    free(hk_c); free(hv_c); free(r_c); free(r_g); free(q_sc); free(r_sc); free(rel_p); free(sinks); free(gate);
    free(kvk_c); free(kvv_c); free(out_c); free(out_g); free(out_sk);
    cuMemFree(dq); cuMemFree(dqsc); cuMemFree(dkr); cuMemFree(dvr); cuMemFree(dswk); cuMemFree(dswv);
    cuMemFree(dkd); cuMemFree(dvd); cuMemFree(dhk); cuMemFree(dhv); cuMemFree(dr); cuMemFree(drsc);
    cuMemFree(dkvk); cuMemFree(dkvv); cuMemFree(drelp); cuMemFree(drelt); cuMemFree(dsink); cuMemFree(dgate);
    cuMemFree(dout); cuMemFree(dout_sk); cuMemFree(dpo); cuMemFree(dpm); cuMemFree(dpl);
  }

  // 6. Post-Attn / Post-MLP ShortConv4 + residual add
  {
    float* sw = (float*)malloc((size_t)D * 4 * 4);
    float* h_c = (float*)calloc((size_t)3 * D, 4);
    for (int i = 0; i < D * 4; i++) sw[i] = 0.2f * sinf((float)i * 0.03f);
    memcpy(h_y_cpu, h_x, (size_t)M * D * 4);
    ink_cpu_sconv4_seq(h_x, sw, h_c, h_y_cpu, M, D, 1);
    CUdeviceptr dx = ink_dalloc((size_t)M * D * 4), dsw = ink_dalloc((size_t)D * 4 * 4);
    CUdeviceptr dh = ink_dalloc((size_t)3 * D * 4), dd = ink_dalloc((size_t)M * D * 4);
    cuMemcpyHtoD(dx, h_x, (size_t)M * D * 4); cuMemcpyHtoD(dsw, sw, (size_t)D * 4 * 4); cuMemcpyHtoD(dd, h_x, (size_t)M * D * 4);
    int m_a = M, c_a = D, add = 1;
    void* args[] = { &dx, &dsw, &dh, &dd, &m_a, &c_a, &add };
    cuLaunchKernel(ic.fn_sconv4_seq, (unsigned)((D + 255) / 256), 1, 1, 256, 1, 1, 0, ic.stream, args, NULL);
    cuStreamSynchronize(ic.stream);
    cuMemcpyDtoH(h_y_gpu, dd, (size_t)M * D * 4);
    float diff = ink_max_abs_diff(h_y_cpu, h_y_gpu, (size_t)M * D);
    fprintf(stderr, "  [6/15] ink_sconv4_seq (M=%d, C=%d, add_res=1): max_abs_err=%.2e %s\n", M, D, diff, diff < 1e-5f ? "PASS" : "FAIL");
    if (diff >= 1e-5f) fails++;
    free(sw); free(h_c); cuMemFree(dx); cuMemFree(dsw); cuMemFree(dh); cuMemFree(dd);
  }

  // 7. MoE Router (Coalesced Top-8/128) + SiTU(4,25) Gate+Up + Down Reduce (SF4 + MX8!)
  {
    float* rw = (float*)malloc(128 * D * 4);
    float* rb = (float*)malloc(128 * 4);
    for (int i = 0; i < 128 * D; i++) rw[i] = 0.02f * sinf((float)(i + 1) * 0.011f);
    for (int i = 0; i < 128; i++) rb[i] = 0.05f * cosf((float)i * 0.37f);
    int32_t idx_c[3 * 8], idx_g[3 * 8];
    float wt_c[3 * 8], wt_g[3 * 8];
    float rsc = 8.0f;
    ink_cpu_moe_route_topk8(h_x, rw, rb, idx_c, wt_c, rsc, M, D);
    CUdeviceptr dx = ink_dalloc((size_t)M * D * 4), drw = ink_dalloc(128 * D * 4), drb = ink_dalloc(128 * 4);
    CUdeviceptr didx = ink_dalloc(sizeof idx_g), dwt = ink_dalloc(sizeof wt_g), drsc_buf = ink_dalloc((size_t)M * 256 * 4), nul = 0;
    cuMemcpyHtoD(dx, h_x, (size_t)M * D * 4); cuMemcpyHtoD(drw, rw, 128 * D * 4); cuMemcpyHtoD(drb, rb, 128 * 4);
    int m_a = M, d_a = D;
    void* arp[] = { &dx, &drw, &drb, &drsc_buf, &m_a, &d_a };
    void* ars[] = { &drsc_buf, &didx, &dwt, &rsc, &m_a };
    cuLaunchKernel(ic.fn_moe_route_part, 64, (unsigned)M, 1, 64, 1, 1, 0, ic.stream, arp, NULL);
    cuLaunchKernel(ic.fn_moe_route_select, (unsigned)M, 1, 1, 32, 1, 1, 0, ic.stream, ars, NULL);
    cuStreamSynchronize(ic.stream);
    cuMemcpyDtoH(idx_g, didx, sizeof idx_g); cuMemcpyDtoH(wt_g, dwt, sizeof wt_g);
    int idx_eq = memcmp(idx_c, idx_g, sizeof idx_c) == 0;
    float wdiff = ink_max_abs_diff(wt_c, wt_g, (size_t)M * 8);
    void* ar[] = { &dx, &drw, &drb, &didx, &dwt, &rsc, &m_a, &d_a };
    cuLaunchKernel(ic.fn_moe_route_topk8, (unsigned)M, 1, 1, 256, 1, 1, 0, ic.stream, ar, NULL);
    cuStreamSynchronize(ic.stream);
    cuMemcpyDtoH(idx_g, didx, sizeof idx_g); cuMemcpyDtoH(wt_g, dwt, sizeof wt_g);
    idx_eq = idx_eq && (memcmp(idx_c, idx_g, sizeof idx_c) == 0);
    float wdiff2 = ink_max_abs_diff(wt_c, wt_g, (size_t)M * 8);
    if (wdiff2 > wdiff) wdiff = wdiff2;
    cuMemFree(drsc_buf);

    size_t sf4_gu_b = 16 + (size_t)2304 * 1152 + (size_t)2304 * 144;
    size_t sf4_dn_b = (size_t)2304 * 576 + (size_t)2304 * 72;
    size_t sf4_tot = sf4_gu_b + sf4_dn_b;
    uint8_t* h_sf4 = (uint8_t*)calloc(sf4_tot, 1);
    float hdr[4] = { 0.05f, 1.0f, 0.04f, 1.0f };
    memcpy(h_sf4, hdr, 16);
    for (size_t i = 16; i < sf4_tot; i++) h_sf4[i] = (uint8_t)((i * 73 + 19) & 0x37);
    size_t mx8_gu_b = (size_t)2304 * 2304 + (size_t)2304 * 72;
    size_t mx8_dn_b = (size_t)2304 * 1152 + (size_t)2304 * 36;
    size_t mx8_tot = mx8_gu_b + mx8_dn_b;
    uint8_t* h_mx8 = (uint8_t*)calloc(mx8_tot, 1);
    for (size_t i = 0; i < (size_t)2304 * 2304; i++) h_mx8[i] = (uint8_t)((i * 37) & 0x3F);
    for (size_t i = 0; i < (size_t)2304 * 72; i++) h_mx8[(size_t)2304 * 2304 + i] = 123;
    for (size_t i = 0; i < (size_t)2304 * 1152; i++) h_mx8[mx8_gu_b + i] = (uint8_t)((i * 53) & 0x3F);
    for (size_t i = 0; i < (size_t)2304 * 36; i++) h_mx8[mx8_gu_b + (size_t)2304 * 1152 + i] = 123;

    CUdeviceptr d_sf4 = ink_dalloc(sf4_tot), d_mx8 = ink_dalloc(mx8_tot);
    cuMemcpyHtoD(d_sf4, h_sf4, sf4_tot); cuMemcpyHtoD(d_mx8, h_mx8, mx8_tot);
    InkCpuExp cexps[128]; InkExpDevHost dexps_h[128];
    for (int e = 0; e < 128; e++) {
      if ((e & 1) == 0) {
        cexps[e] = (InkCpuExp){ h_sf4, (uint32_t)sf4_gu_b, INK_F_SF4, INK_F_SF4 };
        dexps_h[e] = (InkExpDevHost){ (uint64_t)d_sf4, (uint32_t)sf4_gu_b, INK_F_SF4, INK_F_SF4, 0 };
      } else {
        cexps[e] = (InkCpuExp){ h_mx8, (uint32_t)mx8_gu_b, INK_F_MX8, INK_F_MX8 };
        dexps_h[e] = (InkExpDevHost){ (uint64_t)d_mx8, (uint32_t)mx8_gu_b, INK_F_MX8, INK_F_MX8, 0 };
      }
    }
    ink_cpu_moe_exec(cexps, idx_c, wt_c, h_x, h_y_cpu, M);
    CUdeviceptr dexps = ink_dalloc(sizeof dexps_h), dact = ink_dalloc((size_t)M * 8 * 1152 * 4), dout = ink_dalloc((size_t)M * D * 4);
    CUdeviceptr dxq = ink_dalloc((size_t)M * (D / 32) * INK_Q8_1_BYTES), dactq = ink_dalloc((size_t)M * 8 * 36 * INK_Q8_1_BYTES), dout_dp = ink_dalloc((size_t)M * D * 4);
    cuMemcpyHtoD(dexps, dexps_h, sizeof dexps_h);
    void* agu[] = { &dexps, &didx, &dx, &nul, &dact, &m_a };
    void* adn[] = { &dexps, &didx, &dwt, &dact, &nul, &dout, &m_a, &nul, &nul, &nul };
    cuLaunchKernel(ic.fn_moe_gu_situ, 1152 / 8, (unsigned)(M * 8), 1, 128, 1, 1, 0, ic.stream, agu, NULL);
    cuLaunchKernel(ic.fn_moe_dn_reduce, 2304 / 4, (unsigned)M, 1, 128, 1, 1, 0, ic.stream, adn, NULL);
    // Also verify pure-ALU PRMT+LOP3+DP4A SF4 path (with x_q8 & act_q8)!
    int inter_a = 1152, m8 = M * 8;
    void* aqx[] = { &dx, &dxq, &m_a, &d_a };
    cuLaunchKernel(ic.fn_quantize_q8_1, (unsigned)((M * 72 + 7) / 8), 1, 1, 256, 1, 1, 0, ic.stream, aqx, NULL);
    void* agu_dp[] = { &dexps, &didx, &dx, &dxq, &dact, &m_a };
    cuLaunchKernel(ic.fn_moe_gu_situ, 1152 / 8, (unsigned)m8, 1, 128, 1, 1, 0, ic.stream, agu_dp, NULL);
    void* aqa[] = { &dact, &dactq, &m8, &inter_a };
    cuLaunchKernel(ic.fn_quantize_q8_1, (unsigned)((m8 * 36 + 7) / 8), 1, 1, 256, 1, 1, 0, ic.stream, aqa, NULL);
    void* adn_dp[] = { &dexps, &didx, &dwt, &dact, &dactq, &dout_dp, &m_a, &nul, &nul, &nul };
    cuLaunchKernel(ic.fn_moe_dn_reduce, 2304 / 4, (unsigned)M, 1, 128, 1, 1, 0, ic.stream, adn_dp, NULL);
    cuStreamSynchronize(ic.stream);
    float* h_y_dp = (float*)malloc((size_t)M * D * 4);
    cuMemcpyDtoH(h_y_gpu, dout, (size_t)M * D * 4);
    cuMemcpyDtoH(h_y_dp, dout_dp, (size_t)M * D * 4);
    float mdiff = ink_max_abs_diff(h_y_cpu, h_y_gpu, (size_t)M * D);
    float dp_cos = ink_cosine_sim(h_y_cpu, h_y_dp, (size_t)M * D);
    int ok7 = (idx_eq && wdiff < 1e-5f && mdiff < 1e-3f && dp_cos > 0.998f);
    fprintf(stderr, "  [7/15] ink_moe (EF128+DP4A SF4+MX8, M=%d): idx_eq=%d w_err=%.2e fp32_err=%.2e sf4_dp4a_cos=%.6f %s\n",
      M, idx_eq, wdiff, mdiff, dp_cos, ok7 ? "PASS" : "FAIL");
    if (!ok7) fails++;
    free(h_y_dp); cuMemFree(dxq); cuMemFree(dactq); cuMemFree(dout_dp);
    free(rw); free(rb); free(h_sf4); free(h_mx8);
    cuMemFree(dx); cuMemFree(drw); cuMemFree(drb); cuMemFree(didx); cuMemFree(dwt);
    cuMemFree(d_sf4); cuMemFree(d_mx8); cuMemFree(dexps); cuMemFree(dact); cuMemFree(dout);
  }

  // 8. Active 100% ON-GPU Exact BF16 -> INT8 Cauchy-Schwarz Screened Unembed + Softcap(30) Argmax
  {
    int V = 4096;
    uint16_t* h_W = (uint16_t*)malloc((size_t)V * D * 2);
    for (int i = 0; i < V * D; i++) {
      float f = 0.08f * sinf((float)(i + 11) * 0.0137f);
      uint32_t u; memcpy(&u, &f, 4); h_W[i] = (uint16_t)(u >> 16);
    }
    float* lg_c = (float*)malloc((size_t)V * 4);
    ink_cpu_linear_m((const uint8_t*)h_W, INK_F_BF16, V, V, D, h_x, lg_c, 1);
    float bv_c = 0; int32_t bi_c = ink_cpu_softcap_argmax(lg_c, V, 30.0f, &bv_c);
    CUdeviceptr dW = ink_dalloc((size_t)V * D * 2), dX = ink_dalloc((size_t)D * 4);
    CUdeviceptr dq8 = ink_dalloc((size_t)V * D), dsc = ink_dalloc((size_t)V * 4), deps = ink_dalloc((size_t)V * 4);
    CUdeviceptr dhat = ink_dalloc((size_t)V * 4), dlmax = ink_dalloc(4), did = ink_dalloc(4), dval = ink_dalloc(4);
    CUdeviceptr dpv = ink_dalloc(64 * 4), dpi = ink_dalloc(64 * 4), nul = 0;
    cuMemcpyHtoD(dW, h_W, (size_t)V * D * 2); cuMemcpyHtoD(dX, h_x, (size_t)D * 4);
    int d_a = D, nparts = 64; float cap = 30.0f;
    void* ab[] = { &dW, &dq8, &dsc, &deps, &V, &d_a };
    cuLaunchKernel(ic.fn_scr_build_bf16, (unsigned)((V + 7) / 8), 1, 1, 256, 1, 1, 0, ic.stream, ab, NULL);
    double hn2 = 0.0; for (int i = 0; i < D; i++) hn2 += (double)h_x[i] * h_x[i];
    float h_norm = sqrtf((float)hn2);
    void* aprep[] = { &dlmax };
    cuLaunchKernel(ic.fn_graph_step_prep, 1, 1, 1, 32, 1, 1, 0, ic.stream, aprep, NULL);
    void* ap1[] = { &dq8, &dsc, &deps, &dX, &h_norm, &nul, &dhat, &dlmax, &V, &d_a };
    cuLaunchKernel(ic.fn_scr_pass1_i8, (unsigned)((V + 7) / 8), 1, 1, 256, 1, 1, 0, ic.stream, ap1, NULL);
    void* ap2[] = { &dW, &dhat, &deps, &dX, &nul, &h_norm, &dlmax, &cap, &V, &d_a, &dpv, &dpi };
    cuLaunchKernel(ic.fn_scr_pass2_bf16_part, (unsigned)nparts, 1, 1, 256, 1, 1, 0, ic.stream, ap2, NULL);
    void* amg[] = { &dpv, &dpi, &nparts, &did, &dval };
    cuLaunchKernel(ic.fn_argmax_merge, 1, 1, 1, 256, 1, 1, 0, ic.stream, amg, NULL);
    cuStreamSynchronize(ic.stream);
    int32_t bi_g = -1; float bv_g = 0;
    cuMemcpyDtoH(&bi_g, did, 4); cuMemcpyDtoH(&bv_g, dval, 4);
    int ok = (bi_c == bi_g && fabsf(bv_c - bv_g) < 1e-4f);
    fprintf(stderr, "  [8/15] ink_bf16_screen (ON-GPU pass1+pass2+merge, V=%d): argmax=%d==%d val=%.5f==%.5f %s\n",
      V, bi_g, bi_c, bv_g, bv_c, ok ? "PASS" : "FAIL");
    if (!ok) fails++;
    free(h_W); free(lg_c);
    cuMemFree(dW); cuMemFree(dX); cuMemFree(dq8); cuMemFree(dsc); cuMemFree(deps);
    cuMemFree(dhat); cuMemFree(dlmax); cuMemFree(did); cuMemFree(dval); cuMemFree(dpv); cuMemFree(dpi);
  }

  // 9. Zero-Update d_pos CUDA Graph Capture + Multi-Step Replay
  {
    CUdeviceptr dx = ink_dalloc((size_t)D * 4), dw = ink_dalloc((size_t)D * 4), dy1 = ink_dalloc((size_t)D * 4), dy2 = ink_dalloc((size_t)D * 4);
    CUdeviceptr dpos = ink_dalloc(4);
    cuMemcpyHtoD(dx, h_x, (size_t)D * 4); cuMemcpyHtoD(dw, h_w, (size_t)D * 4);
    int one = 1, d_a = D;
    void* a1[] = { &dx, &dw, &dy1, &one, &d_a };
    cuLaunchKernel(ic.fn_rms_norm, 1, 1, 1, 256, 1, 1, 0, ic.stream, a1, NULL);
    cuStreamSynchronize(ic.stream);
    CUgraph gr = NULL; CUgraphExec ge = NULL;
    void* a2[] = { &dx, &dw, &dy2, &one, &d_a };
    void* ainc[] = { &dpos, &one };
    cuStreamBeginCapture(ic.stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL);
    cuLaunchKernel(ic.fn_rms_norm, 1, 1, 1, 256, 1, 1, 0, ic.stream, a2, NULL);
    cuLaunchKernel(ic.fn_inc_pos, 1, 1, 1, 32, 1, 1, 0, ic.stream, ainc, NULL);
    cuStreamEndCapture(ic.stream, &gr);
    cuGraphInstantiate(&ge, gr, 0);
    for (int s = 0; s < 5; s++) cuGraphLaunch(ge, ic.stream);
    cuStreamSynchronize(ic.stream);
    cuMemcpyDtoH(h_y_cpu, dy1, (size_t)D * 4);
    cuMemcpyDtoH(h_y_gpu, dy2, (size_t)D * 4);
    int32_t pos_end = 0; cuMemcpyDtoH(&pos_end, dpos, 4);
    int ok = (memcmp(h_y_cpu, h_y_gpu, (size_t)D * 4) == 0 && pos_end == 5);
    fprintf(stderr, "  [9/15] ink_cuda_graph (zero-update d_pos x5): bit_exact=%d d_pos=%d %s\n", ok, pos_end, ok ? "PASS" : "FAIL");
    if (!ok) fails++;
    cuGraphExecDestroy(ge); cuGraphDestroy(gr);
    cuMemFree(dx); cuMemFree(dw); cuMemFree(dy1); cuMemFree(dy2); cuMemFree(dpos);
  }

  // 10. Fused RMSNorm+Q8_1 + DP4A Linear across S5_K, S6_K, S8_K, Q8_ROW!
  {
    int N = 128, K = 2304;
    CUdeviceptr dx = ink_dalloc((size_t)D * 4), dw = ink_dalloc((size_t)D * 4);
    CUdeviceptr dxn = ink_dalloc((size_t)D * 4), dxq = ink_dalloc((size_t)(D / 32) * INK_Q8_1_BYTES), dhn = ink_dalloc(4);
    cuMemcpyHtoD(dx, h_x, (size_t)D * 4); cuMemcpyHtoD(dw, h_w, (size_t)D * 4);
    int one = 1, d_a = D;
    void* arnq[] = { &dx, &dw, &dxn, &dxq, &dhn, &one, &d_a };
    cuLaunchKernel(ic.fn_rms_norm_q8, 1, 1, 1, 256, 1, 1, 0, ic.stream, arnq, NULL);
    cuStreamSynchronize(ic.stream);
    cuMemcpyDtoH(h_y_gpu, dxn, (size_t)D * 4);
    ink_cpu_rms_norm(h_x, h_w, h_y_cpu, 1, D);
    float rn_err = ink_max_abs_diff(h_y_cpu, h_y_gpu, (size_t)D);
    int fmts[4] = { INK_F_S5, INK_F_S6, INK_F_S8, INK_F_Q8ROW };
    float worst_cos = 1.0f;
    for (int fi = 0; fi < 4; fi++) {
      int f = fmts[fi];
      size_t wb = (f == INK_F_Q8ROW) ? ((size_t)N * 4 + (size_t)N * K) : ((size_t)N * (K >> 8) * ink_cpu_sk_sb(f));
      uint8_t* hW = (uint8_t*)malloc(wb);
      if (f == INK_F_Q8ROW) {
        float* sc = (float*)hW; int8_t* q = (int8_t*)(hW + (size_t)N * 4);
        for (int r = 0; r < N; r++) { sc[r] = 0.005f; for (int k = 0; k < K; k++) q[(size_t)r * K + k] = (int8_t)(((r * 19 + k * 7) % 199) - 99); }
      } else {
        int sb = ink_cpu_sk_sb(f);
        for (int r = 0; r < N; r++) {
          for (int s = 0; s < (K >> 8); s++) {
            uint8_t* blk = hW + ((size_t)r * (K >> 8) + s) * sb;
            uint16_t dh = ink_cpu_f2h(0.02f * (1.0f + 0.1f * (float)(s & 3)));
            blk[0] = (uint8_t)(dh & 0xff); blk[1] = (uint8_t)(dh >> 8);
            for (int g = 0; g < 4; g++) blk[2 + g] = (uint8_t)(120 + ((r + s + g) & 63));
            for (int b = 6; b < sb; b++) blk[b] = (uint8_t)((r * 37 + s * 13 + b * 29) & 0xff);
          }
        }
      }
      float yc[128], yg[128];
      ink_cpu_linear_m(hW, f, N, N, K, h_y_cpu, yc, 1);
      CUdeviceptr dW = ink_dalloc(wb), dY = ink_dalloc((size_t)N * 4), nul = 0;
      cuMemcpyHtoD(dW, hW, wb);
      void* al[] = { &dW, &f, &N, &N, &K, &dxn, &dxq, &dY, &one, &nul, &nul, &nul };
      cuLaunchKernel(ic.fn_linear_q8_m, (unsigned)((N + 3) / 4), 1, 1, 128, 1, 1, 0, ic.stream, al, NULL);
      cuStreamSynchronize(ic.stream);
      cuMemcpyDtoH(yg, dY, (size_t)N * 4);
      float c = ink_cosine_sim(yc, yg, (size_t)N);
      if (c < worst_cos) worst_cos = c;
      free(hW); cuMemFree(dW); cuMemFree(dY);
    }
    int ok = (rn_err < 1e-5f && worst_cos > 0.9995f);
    fprintf(stderr, "  [10/15] ink_rms_norm_q8 + DP4A linear (S5/S6/S8/Q8_ROW): rn_err=%.2e min_cos=%.6f %s\n", rn_err, worst_cos, ok ? "PASS" : "FAIL");
    if (!ok) fails++;
    cuMemFree(dx); cuMemFree(dw); cuMemFree(dxn); cuMemFree(dxq); cuMemFree(dhn);
  }

  // 11. Fused 6-Way QKVRGS Projection (S5_K DP4A)
  {
    int K = 2304, fmt = INK_F_S5, sb = ink_cpu_sk_sb(fmt);
    int ns[6] = { 128, 64, 64, 32, 128, 24 };
    int tot = 0;
    CUdeviceptr dw[6], dy[6];
    uint8_t* hw[6];
    InkProj6Host p6; memset(&p6, 0, sizeof p6); p6.n_proj = 6;
    CUdeviceptr dx = ink_dalloc((size_t)K * 4), dxq = ink_dalloc((size_t)(K / 32) * INK_Q8_1_BYTES);
    cuMemcpyHtoD(dx, h_x, (size_t)K * 4);
    int one = 1;
    void* aq8[] = { &dx, &dxq, &one, &K };
    cuLaunchKernel(ic.fn_quantize_q8_1, (unsigned)(((K / 32) + 7) / 8), 1, 1, 256, 1, 1, 0, ic.stream, aq8, NULL);
    for (int i = 0; i < 6; i++) {
      size_t nb = (size_t)ns[i] * 9 * sb;
      hw[i] = (uint8_t*)malloc(nb);
      for (int r = 0; r < ns[i]; r++) {
        for (int s = 0; s < 9; s++) {
          uint8_t* blk = hw[i] + ((size_t)r * 9 + s) * sb;
          uint16_t dh = ink_cpu_f2h(0.03f);
          blk[0] = (uint8_t)(dh & 0xff); blk[1] = (uint8_t)(dh >> 8);
          for (int g = 0; g < 4; g++) blk[2 + g] = (uint8_t)(160 + g * 10);
          for (int b = 6; b < sb; b++) blk[b] = (uint8_t)((i * 71 + r * 19 + s * 11 + b * 7) & 0xff);
        }
      }
      dw[i] = ink_dalloc(nb); cuMemcpyHtoD(dw[i], hw[i], nb);
      dy[i] = ink_dalloc((size_t)ns[i] * 4);
      p6.d[i] = (InkProjDescHost){ (uint64_t)dw[i], (uint64_t)dy[i], ns[i], ns[i], tot, 0 };
      tot += ns[i];
    }
    p6.total_rows = tot;
    void* af6[] = { &p6, &fmt, &K, &dx, &dxq, &one };
    cuLaunchKernel(ic.fn_qkvrg_s_fast, (unsigned)((tot + 3) / 4), 1, 1, 128, 1, 1, 0, ic.stream, af6, NULL);
    cuStreamSynchronize(ic.stream);
    float min_cos = 1.0f;
    for (int i = 0; i < 6; i++) {
      float yc[128], yg[128];
      ink_cpu_linear_m(hw[i], fmt, ns[i], ns[i], K, h_x, yc, 1);
      cuMemcpyDtoH(yg, dy[i], (size_t)ns[i] * 4);
      float c = ink_cosine_sim(yc, yg, (size_t)ns[i]);
      if (c < min_cos) min_cos = c;
      free(hw[i]); cuMemFree(dw[i]); cuMemFree(dy[i]);
    }
    cuMemFree(dx); cuMemFree(dxq);
    fprintf(stderr, "  [11/15] ink_qkvrg_s_fused (6-way S5_K DP4A): min_cos=%.6f %s\n", min_cos, min_cos > 0.9995f ? "PASS" : "FAIL");
    if (min_cos <= 0.9995f) fails++;
  }

  // 12. Tiled Flash-GQA Prefill (M=32, causal + RelPos + Sink + gate vs CPU)
  {
    int Mp = 32, kv_cap = 64, is_swa = 0, pos0 = 0;
    float* qp = (float*)malloc((size_t)Mp * 24 * 128 * 4);
    float* kr = (float*)malloc((size_t)Mp * 1024 * 4);
    float* vr = (float*)malloc((size_t)Mp * 1024 * 4);
    float* swk = (float*)calloc(4096, 4), *swv = (float*)calloc(4096, 4);
    float* hkc = (float*)calloc(3072, 4), *hvc = (float*)calloc(3072, 4);
    float* rp = (float*)malloc((size_t)Mp * 24 * 16 * 4);
    float* relp = (float*)malloc(16 * 1024 * 4);
    float* sinks = (float*)malloc((size_t)Mp * 24 * 4);
    float* gate = (float*)malloc((size_t)Mp * 24 * 128 * 4);
    uint16_t* kvk = (uint16_t*)calloc((size_t)kv_cap * 1024, 2);
    uint16_t* kvv = (uint16_t*)calloc((size_t)kv_cap * 1024, 2);
    float* out_c = (float*)malloc((size_t)Mp * 24 * 128 * 4);
    float* out_g = (float*)malloc((size_t)Mp * 24 * 128 * 4);
    for (int i = 0; i < Mp * 24 * 128; i++) { qp[i] = 0.4f * sinf((float)i * 0.019f); gate[i] = 0.25f * cosf((float)i * 0.013f); }
    for (int i = 0; i < Mp * 1024; i++) { kr[i] = 0.35f * cosf((float)i * 0.011f); vr[i] = 0.3f * sinf((float)i * 0.017f); }
    for (int i = 0; i < Mp * 24 * 16; i++) rp[i] = 0.2f * sinf((float)i * 0.03f);
    for (int i = 0; i < 16 * 1024; i++) relp[i] = 0.04f * cosf((float)i * 0.01f);
    for (int i = 0; i < Mp * 24; i++) sinks[i] = -0.2f;
    ink_cpu_post_qkv_and_flash_gqa(qp, NULL, 0, kr, vr, swk, swv, NULL, NULL, hkc, hvc, rp, NULL, 0, relp, sinks, gate, kvk, kvv, kv_cap, is_swa, pos0, Mp, out_c);
    CUdeviceptr dq = ink_dalloc((size_t)Mp * 24 * 128 * 4), dr = ink_dalloc((size_t)Mp * 24 * 16 * 4);
    CUdeviceptr drelp = ink_dalloc(16 * 1024 * 4), drelt = ink_dalloc((size_t)Mp * 24 * 1025 * 4);
    CUdeviceptr dsink = ink_dalloc((size_t)Mp * 24 * 4), dgate = ink_dalloc((size_t)Mp * 24 * 128 * 4);
    CUdeviceptr dkvk = ink_dalloc((size_t)kv_cap * 1024 * 2), dkvv = ink_dalloc((size_t)kv_cap * 1024 * 2);
    CUdeviceptr dout = ink_dalloc((size_t)Mp * 24 * 128 * 4);
    cuMemcpyHtoD(dq, qp, (size_t)Mp * 24 * 128 * 4); cuMemcpyHtoD(dr, rp, (size_t)Mp * 24 * 16 * 4);
    cuMemcpyHtoD(drelp, relp, 16 * 1024 * 4); cuMemcpyHtoD(dsink, sinks, (size_t)Mp * 24 * 4);
    cuMemcpyHtoD(dgate, gate, (size_t)Mp * 24 * 128 * 4);
    cuMemcpyHtoD(dkvk, kvk, (size_t)kv_cap * 1024 * 2); cuMemcpyHtoD(dkvv, kvv, (size_t)kv_cap * 1024 * 2);
    void* art[] = { &dr, &drelp, &drelt, &Mp };
    void* afp[] = { &dq, &drelt, &dsink, &dgate, &dkvk, &dkvv, &kv_cap, &is_swa, &pos0, &dout, &Mp };
    cuLaunchKernel(ic.fn_rel_table, 24, (unsigned)Mp, 1, 256, 1, 1, 0, ic.stream, art, NULL);
    cuLaunchKernel(ic.fn_flash_gqa_prefill, 24, (unsigned)((Mp + 15) / 16), 1, 128, 1, 1, 0, ic.stream, afp, NULL);
    cuStreamSynchronize(ic.stream);
    cuMemcpyDtoH(out_g, dout, (size_t)Mp * 24 * 128 * 4);
    float diff = ink_max_abs_diff(out_c, out_g, (size_t)Mp * 24 * 128);
    fprintf(stderr, "  [12/15] ink_flash_gqa_prefill (tiled M=%d): max_abs_err=%.2e %s\n", Mp, diff, diff < 1e-5f ? "PASS" : "FAIL");
    if (diff >= 1e-5f) fails++;
    free(qp); free(kr); free(vr); free(swk); free(swv); free(hkc); free(hvc); free(rp); free(relp);
    free(sinks); free(gate); free(kvk); free(kvv); free(out_c); free(out_g);
    cuMemFree(dq); cuMemFree(dr); cuMemFree(drelp); cuMemFree(drelt); cuMemFree(dsink); cuMemFree(dgate);
    cuMemFree(dkvk); cuMemFree(dkvv); cuMemFree(dout);
  }

  // 13. Paired-2-Row S6_K MoE (Decode DP4A + Grouped Batched Prefill M=16 vs CPU!)
  {
    int Mb = 16, sb = ink_cpu_sk_sb(INK_F_S6);
    size_t gu_b = 1152 * 2 + (size_t)2304 * 9 * sb;
    size_t dn_b = (size_t)1152 * 9 * sb;
    size_t tot = gu_b + dn_b;
    uint8_t* h_sk = (uint8_t*)malloc(tot);
    uint16_t one_h = ink_cpu_f2h(1.0f);
    for (int j = 0; j < 1152; j++) memcpy(h_sk + 2 * j, &one_h, 2);
    for (size_t s = 0; s < (size_t)2304 * 9; s++) {
      uint8_t* blk = h_sk + 1152 * 2 + s * sb;
      uint16_t dh = ink_cpu_f2h(0.015f);
      blk[0] = (uint8_t)(dh & 0xff); blk[1] = (uint8_t)(dh >> 8);
      for (int g = 0; g < 4; g++) blk[2 + g] = 140;
      for (int b = 6; b < sb; b++) blk[b] = (uint8_t)((s * 17 + b * 23) & 0xff);
    }
    for (size_t s = 0; s < (size_t)1152 * 9; s++) {
      uint8_t* blk = h_sk + gu_b + s * sb;
      uint16_t dh = ink_cpu_f2h(0.015f);
      blk[0] = (uint8_t)(dh & 0xff); blk[1] = (uint8_t)(dh >> 8);
      for (int g = 0; g < 4; g++) blk[2 + g] = 150;
      for (int b = 6; b < sb; b++) blk[b] = (uint8_t)((s * 31 + b * 13) & 0xff);
    }
    float* xb = (float*)malloc((size_t)Mb * D * 4);
    float* yc = (float*)malloc((size_t)Mb * D * 4);
    float* yg_dec = (float*)malloc((size_t)Mb * D * 4);
    float* yg_bat = (float*)malloc((size_t)Mb * D * 4);
    int32_t tidx[16 * 8]; float tw[16 * 8];
    for (int i = 0; i < Mb * D; i++) xb[i] = 0.25f * sinf((float)(i + 1) * 0.013f);
    for (int m = 0; m < Mb; m++) {
      for (int k = 0; k < 8; k++) { tidx[m * 8 + k] = (m * 3 + k * 7) & 15; tw[m * 8 + k] = 1.0f; }
    }
    CUdeviceptr d_sk = ink_dalloc(tot); cuMemcpyHtoD(d_sk, h_sk, tot);
    InkCpuExp cexps[128]; InkExpDevHost dexps_h[128];
    for (int e = 0; e < 128; e++) {
      cexps[e] = (InkCpuExp){ h_sk, (uint32_t)gu_b, INK_F_S6, INK_F_S6 };
      dexps_h[e] = (InkExpDevHost){ (uint64_t)d_sk, (uint32_t)gu_b, INK_F_S6, INK_F_S6, 0 };
    }
    ink_cpu_moe_exec(cexps, tidx, tw, xb, yc, Mb);
    CUdeviceptr dexps = ink_dalloc(sizeof dexps_h), dx = ink_dalloc((size_t)Mb * D * 4);
    CUdeviceptr dxq = ink_dalloc((size_t)Mb * (D / 32) * INK_Q8_1_BYTES), didx = ink_dalloc(sizeof tidx), dwt = ink_dalloc(sizeof tw);
    CUdeviceptr dact = ink_dalloc((size_t)Mb * 8 * 1152 * 4), dactq = ink_dalloc((size_t)Mb * 8 * 36 * INK_Q8_1_BYTES);
    CUdeviceptr dout1 = ink_dalloc((size_t)Mb * D * 4), dout2 = ink_dalloc((size_t)Mb * D * 4), nul = 0;
    CUdeviceptr deoff = ink_dalloc(129 * 4), dsl = ink_dalloc((size_t)Mb * 8 * 4);
    CUdeviceptr dte = ink_dalloc((size_t)(Mb * 8 + 128) * 4), dtb = ink_dalloc((size_t)(Mb * 8 + 128) * 4);
    CUdeviceptr dtc = ink_dalloc((size_t)(Mb * 8 + 128) * 4), dnt = ink_dalloc(4);
    cuMemcpyHtoD(dexps, dexps_h, sizeof dexps_h); cuMemcpyHtoD(dx, xb, (size_t)Mb * D * 4);
    cuMemcpyHtoD(didx, tidx, sizeof tidx); cuMemcpyHtoD(dwt, tw, sizeof tw);
    int d_a = D, inter_a = 1152, m8 = Mb * 8;
    void* aqx[] = { &dx, &dxq, &Mb, &d_a };
    cuLaunchKernel(ic.fn_quantize_q8_1, (unsigned)((Mb * 72 + 7) / 8), 1, 1, 256, 1, 1, 0, ic.stream, aqx, NULL);
    // Exact FP32 paired-2-row check (act_q8=NULL, x_q8=NULL) + DP4A decode + Grouped Batched Prefill
    CUdeviceptr dout0 = ink_dalloc((size_t)Mb * D * 4);
    void* agu0[] = { &dexps, &didx, &dx, &nul, &dact, &Mb };
    void* adn0[] = { &dexps, &didx, &dwt, &dact, &nul, &dout0, &Mb, &nul, &nul, &nul };
    cuLaunchKernel(ic.fn_moe_gu_situ, 1152 / 8, (unsigned)m8, 1, 128, 1, 1, 0, ic.stream, agu0, NULL);
    cuLaunchKernel(ic.fn_moe_dn_reduce, 2304 / 4, (unsigned)Mb, 1, 128, 1, 1, 0, ic.stream, adn0, NULL);
    // Direct DP4A decode path (exercising lean high-occupancy ink_moe_*_fast!)
    void* agu[] = { &dexps, &didx, &dx, &dxq, &dact, &Mb };
    cuLaunchKernel(ic.fn_moe_gu_situ_fast, 1152 / 8, (unsigned)m8, 1, 128, 1, 1, 0, ic.stream, agu, NULL);
    void* aqa[] = { &dact, &dactq, &m8, &inter_a };
    cuLaunchKernel(ic.fn_quantize_q8_1, (unsigned)((m8 * 36 + 7) / 8), 1, 1, 256, 1, 1, 0, ic.stream, aqa, NULL);
    void* adn[] = { &dexps, &didx, &dwt, &dact, &dactq, &dout1, &Mb, &nul, &nul, &nul };
    cuLaunchKernel(ic.fn_moe_dn_reduce_fast, 2304 / 4, (unsigned)Mb, 1, 128, 1, 1, 0, ic.stream, adn, NULL);
    // Grouped Batched Prefill path (Ampere BF16 HMMA TensorCore 16-token tiles!)
    void* abk[] = { &didx, &deoff, &dsl, &dte, &dtb, &dtc, &dnt, &Mb };
    cuLaunchKernel(ic.fn_moe_bucket_m, 1, 1, 1, 256, 1, 1, 0, ic.stream, abk, NULL);
    int max_tiles = (m8 < 128 + (m8 >> 4)) ? m8 : (128 + (m8 >> 4));
    void* agub[] = { &dexps, &dsl, &dte, &dtb, &dtc, &dnt, &dx, &dxq, &dact };
    cuLaunchKernel(ic.fn_moe_gu_situ_batched, 1152 / 32, (unsigned)max_tiles, 1, 128, 1, 1, 0, ic.stream, agub, NULL);
    void* adnb[] = { &dexps, &dsl, &dte, &dtb, &dtc, &dnt, &dwt, &dact, &nul, &dout2 };
    cuLaunchKernel(ic.fn_moe_dn_batched, 2304 / 64, (unsigned)max_tiles, 1, 128, 1, 1, 0, ic.stream, adnb, NULL);
    cuStreamSynchronize(ic.stream);
    float* yg_ex = (float*)malloc((size_t)Mb * D * 4);
    cuMemcpyDtoH(yg_ex, dout0, (size_t)Mb * D * 4);
    cuMemcpyDtoH(yg_dec, dout1, (size_t)Mb * D * 4);
    cuMemcpyDtoH(yg_bat, dout2, (size_t)Mb * D * 4);
    float c0 = ink_cosine_sim(yc, yg_ex, (size_t)Mb * D);
    float c1 = ink_cosine_sim(yc, yg_dec, (size_t)Mb * D);
    float c2 = ink_cosine_sim(yc, yg_bat, (size_t)Mb * D);
    float c12 = ink_cosine_sim(yg_dec, yg_bat, (size_t)Mb * D);
    int ok = (c0 > 0.99999f && c1 > 0.998f && c2 > 0.9995f && c12 > 0.998f);
    fprintf(stderr, "  [13/15] ink_moe paired2 S6_K (M=%d): exact=%.6f dp4a_dec=%.6f tc_hmma_bat=%.6f dec~bat=%.6f %s\n", Mb, c0, c1, c2, c12, ok ? "PASS" : "FAIL");
    if (!ok) fails++;
    free(yg_ex); cuMemFree(dout0);
    free(h_sk); free(xb); free(yc); free(yg_dec); free(yg_bat);
    cuMemFree(d_sk); cuMemFree(dexps); cuMemFree(dx); cuMemFree(dxq); cuMemFree(didx); cuMemFree(dwt);
    cuMemFree(dact); cuMemFree(dactq); cuMemFree(dout1); cuMemFree(dout2);
    cuMemFree(deoff); cuMemFree(dsl); cuMemFree(dte); cuMemFree(dtb); cuMemFree(dtc); cuMemFree(dnt);
  }

  // 14. Ampere TensorCore Prefill GEMMs (BF16 HMMA + Q8_ROW IMMA + S5_K IMMA, M=64, N=128, K=2304)
  {
    int Mt = 64, Nt = 128, Kt = 2304;
    float* xt = (float*)malloc((size_t)Mt * Kt * 4);
    for (int i = 0; i < Mt * Kt; i++) xt[i] = 0.25f * sinf((float)(i + 1) * 0.011f);
    CUdeviceptr dX = ink_dalloc((size_t)Mt * Kt * 4), dXq = ink_dalloc((size_t)Mt * (Kt / 32) * INK_Q8_1_BYTES), dY = ink_dalloc((size_t)Mt * Nt * 4);
    cuMemcpyHtoD(dX, xt, (size_t)Mt * Kt * 4);
    void* aq8[] = { &dX, &dXq, &Mt, &Kt };
    cuLaunchKernel(ic.fn_quantize_q8_1, (unsigned)((Mt * 72 + 7) / 8), 1, 1, 256, 1, 1, 0, ic.stream, aq8, NULL);
    float* yc = (float*)malloc((size_t)Mt * Nt * 4), *yg = (float*)malloc((size_t)Mt * Nt * 4);
    float c_bf16 = 0, c_q8 = 0, c_s5 = 0;

    // BF16 HMMA
    {
      uint16_t* hW = (uint16_t*)malloc((size_t)Nt * Kt * 2);
      for (int i = 0; i < Nt * Kt; i++) { float f = 0.1f * cosf((float)(i + 3) * 0.017f); uint32_t u; memcpy(&u, &f, 4); hW[i] = (uint16_t)(u >> 16); }
      ink_cpu_linear_m((const uint8_t*)hW, INK_F_BF16, Nt, Nt, Kt, xt, yc, Mt);
      CUdeviceptr dW = ink_dalloc((size_t)Nt * Kt * 2); cuMemcpyHtoD(dW, hW, (size_t)Nt * Kt * 2);
      void* a[] = { &dW, &dX, &dY, &Mt, &Nt, &Kt };
      cuLaunchKernel(ic.fn_gemm_bf16_hmma, (unsigned)((Nt + 63) / 64), (unsigned)((Mt + 63) / 64), 1, 128, 1, 1, 0, ic.stream, a, NULL);
      cuStreamSynchronize(ic.stream);
      cuMemcpyDtoH(yg, dY, (size_t)Mt * Nt * 4);
      c_bf16 = ink_cosine_sim(yc, yg, (size_t)Mt * Nt);
      free(hW); cuMemFree(dW);
    }
    // Q8_ROW IMMA (verify both vs FP32 CPU and exact parity vs DP4A linear on same Q8_1 input!)
    float c_q8_dp4a = 0;
    {
      size_t wb = (size_t)Nt * 4 + (size_t)Nt * Kt;
      uint8_t* hW = (uint8_t*)malloc(wb);
      float* sc = (float*)hW; int8_t* q = (int8_t*)(hW + (size_t)Nt * 4);
      for (int r = 0; r < Nt; r++) { sc[r] = 0.005f; for (int k = 0; k < Kt; k++) q[(size_t)r * Kt + k] = (int8_t)(((r * 23 + k * 13) % 211) - 105); }
      ink_cpu_linear_m(hW, INK_F_Q8ROW, Nt, Nt, Kt, xt, yc, Mt);
      CUdeviceptr dW = ink_dalloc(wb), dYref = ink_dalloc((size_t)Mt * Nt * 4), nul = 0;
      cuMemcpyHtoD(dW, hW, wb);
      void* a[] = { &dW, &Nt, &dXq, &dY, &Mt, &Nt, &Kt };
      cuLaunchKernel(ic.fn_gemm_q8row_imma, (unsigned)((Nt + 63) / 64), (unsigned)((Mt + 63) / 64), 1, 128, 1, 1, 0, ic.stream, a, NULL);
      int f_q8 = INK_F_Q8ROW;
      void* ar[] = { &dW, &f_q8, &Nt, &Nt, &Kt, &dX, &dXq, &dYref, &Mt, &nul, &nul, &nul };
      cuLaunchKernel(ic.fn_linear_q8_m, (unsigned)((Nt + 3) / 4), (unsigned)Mt, 1, 128, 1, 1, 0, ic.stream, ar, NULL);
      cuStreamSynchronize(ic.stream);
      float* yref = (float*)malloc((size_t)Mt * Nt * 4);
      cuMemcpyDtoH(yg, dY, (size_t)Mt * Nt * 4);
      cuMemcpyDtoH(yref, dYref, (size_t)Mt * Nt * 4);
      c_q8 = ink_cosine_sim(yc, yg, (size_t)Mt * Nt);
      c_q8_dp4a = ink_cosine_sim(yref, yg, (size_t)Mt * Nt);
      free(yref); free(hW); cuMemFree(dW); cuMemFree(dYref);
    }
    // S5_K IMMA
    {
      int fmt = INK_F_S5, sb = ink_cpu_sk_sb(fmt);
      size_t wb = (size_t)Nt * 9 * sb;
      uint8_t* hW = (uint8_t*)malloc(wb);
      for (int r = 0; r < Nt; r++) {
        for (int s = 0; s < 9; s++) {
          uint8_t* blk = hW + ((size_t)r * 9 + s) * sb;
          uint16_t dh = ink_cpu_f2h(0.025f);
          blk[0] = (uint8_t)(dh & 0xff); blk[1] = (uint8_t)(dh >> 8);
          for (int g = 0; g < 4; g++) blk[2 + g] = 180;
          for (int b = 6; b < sb; b++) blk[b] = (uint8_t)((r * 29 + s * 19 + b * 11) & 0xff);
        }
      }
      ink_cpu_linear_m(hW, fmt, Nt, Nt, Kt, xt, yc, Mt);
      CUdeviceptr dW = ink_dalloc(wb); cuMemcpyHtoD(dW, hW, wb);
      void* a[] = { &dW, &fmt, &dXq, &dY, &Mt, &Nt, &Kt };
      cuLaunchKernel(ic.fn_gemm_sk_imma, (unsigned)((Nt + 63) / 64), (unsigned)((Mt + 63) / 64), 1, 128, 1, 1, 0, ic.stream, a, NULL);
      cuStreamSynchronize(ic.stream);
      cuMemcpyDtoH(yg, dY, (size_t)Mt * Nt * 4);
      c_s5 = ink_cosine_sim(yc, yg, (size_t)Mt * Nt);
      free(hW); cuMemFree(dW);
    }
    int ok = (c_bf16 > 0.9999f && c_q8_dp4a > 0.99999f && c_q8 > 0.995f && c_s5 > 0.9995f);
    fprintf(stderr, "  [14/15] Ampere TC GEMMs (M=%d, N=%d, K=%d): bf16_hmma=%.6f q8_imma=%.6f(==dp4a:%.6f) s5_imma=%.6f %s\n",
      Mt, Nt, Kt, c_bf16, c_q8, c_q8_dp4a, c_s5, ok ? "PASS" : "FAIL");
    if (!ok) fails++;
    free(xt); free(yc); free(yg); cuMemFree(dX); cuMemFree(dXq); cuMemFree(dY);
  }

  // 15. Fused Unembed + Softcap(30) Partial Argmax + Merge (Q8_ROW DP4A, zero logits buffer!)
  {
    int V = 4096, fmt = INK_F_Q8ROW, nparts = 64, roff = 0, one = 1, d_a = D;
    float cap = 30.0f;
    size_t wb = (size_t)V * 4 + (size_t)V * D;
    uint8_t* hW = (uint8_t*)malloc(wb);
    float* sc = (float*)hW; int8_t* q = (int8_t*)(hW + (size_t)V * 4);
    for (int r = 0; r < V; r++) {
      sc[r] = 0.004f;
      for (int k = 0; k < D; k++) q[(size_t)r * D + k] = (int8_t)(((r * 41 + k * 13) % 239) - 119);
    }
    float* lg = (float*)malloc((size_t)V * 4);
    ink_cpu_linear_m(hW, fmt, V, V, D, h_x, lg, 1);
    float bv_c = 0; int32_t bi_c = ink_cpu_softcap_argmax(lg, V, cap, &bv_c);
    CUdeviceptr dW = ink_dalloc(wb), dX = ink_dalloc((size_t)D * 4), dXq = ink_dalloc((size_t)(D / 32) * INK_Q8_1_BYTES);
    CUdeviceptr dpv = ink_dalloc((size_t)nparts * 4), dpi = ink_dalloc((size_t)nparts * 4), did = ink_dalloc(4), dval = ink_dalloc(4);
    cuMemcpyHtoD(dW, hW, wb); cuMemcpyHtoD(dX, h_x, (size_t)D * 4);
    void* aq8[] = { &dX, &dXq, &one, &d_a };
    cuLaunchKernel(ic.fn_quantize_q8_1, (unsigned)((72 + 7) / 8), 1, 1, 256, 1, 1, 0, ic.stream, aq8, NULL);
    void* au[] = { &dW, &fmt, &V, &V, &d_a, &dX, &dXq, &cap, &dpv, &dpi, &roff };
    cuLaunchKernel(ic.fn_unembed_argmax_part, (unsigned)nparts, 1, 1, 128, 1, 1, 0, ic.stream, au, NULL);
    void* am[] = { &dpv, &dpi, &nparts, &did, &dval };
    cuLaunchKernel(ic.fn_argmax_merge, 1, 1, 1, 256, 1, 1, 0, ic.stream, am, NULL);
    cuStreamSynchronize(ic.stream);
    int32_t bi_g = -1; float bv_g = 0;
    cuMemcpyDtoH(&bi_g, did, 4); cuMemcpyDtoH(&bv_g, dval, 4);
    int ok = (bi_c == bi_g && fabsf(bv_c - bv_g) < 0.05f);
    fprintf(stderr, "  [15/15] ink_unembed_argmax_part+merge (Q8_ROW DP4A, V=%d): argmax=%d==%d val=%.4f~=%.4f %s\n",
      V, bi_g, bi_c, bv_g, bv_c, ok ? "PASS" : "FAIL");
    if (!ok) fails++;
    free(hW); free(lg); cuMemFree(dW); cuMemFree(dX); cuMemFree(dXq); cuMemFree(dpv); cuMemFree(dpi); cuMemFree(did); cuMemFree(dval);
  }

  free(h_x); free(h_y_cpu); free(h_y_gpu); free(h_w);
  fprintf(stderr, "inkling-gpu selfcheck: %s (%d failures)\n", fails == 0 ? "ALL 15/15 PASS" : "FAILED", fails);
  return fails == 0 ? 0 : 1;
}

// ============================================================================
// Full Native GPU Inkling 2 Mini Turbo Engine (`--inkling MODEL.strata`)
//   - Pre-cached per-layer tensor pointers (ZERO snprintf/strcmp per token!)
//   - Loop-Weighted Tiered VRAM + Pinned-Host MoE Residency
//   - Zero-Update d_pos CUDA Graph Capture for M=1 Decode (48 visits in 1 launch!)
//   - Ampere HMMA/IMMA TensorCore + Grouped Batched MoE Prefill (M up to 128)
//   - Active 2-Stage Cauchy-Schwarz BF16 Screened Unembed + Fused Argmax!
// ============================================================================
#define INK_Q8_1_BYTES 48

typedef struct {
  CUdeviceptr ptr;
  int         fmt;
  int64_t     rows;
  int64_t     cols;
  int         is_host;
} InkDevTensor;

#define INK_Q8_1_BYTES 48

typedef struct {
  const InkDevTensor *in_ln, *pa_ln;
  const InkDevTensor *wq, *wk, *wv, *wr, *wg, *ws, *wo;
  const InkDevTensor *qsc, *rsc, *swk, *swv, *relp, *pac, *pmc;
  const InkDevTensor *rw, *rb;
  const InkDevTensor *ctrl_wd, *ctrl_wg, *ctrl_wf;
  int                 qkv_same_fmt;
} InkLayerPtrs;

#define INK_Q8_1_BYTES 48

typedef struct {
  InkModelMeta  meta;
  InkCuda       ic;
  InkDevTensor  trunk[INK_MAX_TRUNK_T];
  InkLayerPtrs  layers[INK_N_PHYS];
  const InkDevTensor *t_emb, *t_enw, *t_fn, *t_lm;
  CUdeviceptr   d_exp_tab[INK_N_PHYS];
  uint8_t       exp_fast_ok[INK_N_PHYS];
  void**        host_exp_ptrs;
  int           n_host_exp_alloc;
  uint64_t      vram_exp_bytes;
  uint64_t      host_exp_bytes;
  int           n_exp_vram;
  int           n_exp_host;
  // KV caches + ShortConv4 histories + AttnRes depth checkpoints
  CUdeviceptr   kv_k[INK_N_VISITS];
  CUdeviceptr   kv_v[INK_N_VISITS];
  CUdeviceptr   conv_k[INK_N_VISITS], conv_v[INK_N_VISITS];
  CUdeviceptr   conv_a[INK_N_VISITS], conv_m[INK_N_VISITS];
  int           kv_global_cap;
  int           max_batch;
  // Activation scratch (supports M = 1..max_batch)
  CUdeviceptr   d_pos, d_hnorm;
  CUdeviceptr   d_ids, d_x, d_x_norm, d_x_q8, d_blk_hist[8];
  CUdeviceptr   d_q, d_k, d_v, d_r, d_gate, d_sinks, d_rel_tbl, d_attn_out, d_o_out;
  CUdeviceptr   d_part_o, d_part_m, d_part_l;
  CUdeviceptr   d_ctrl_cat, d_ctrl_gate;
  CUdeviceptr   d_top_idx, d_top_w, d_route_scores, d_moe_act, d_moe_act_q8, d_moe_out;
  CUdeviceptr   d_exp_off, d_slot_ids, d_tile_exp, d_tile_beg, d_tile_cnt, d_n_tiles;
  CUdeviceptr   d_logits, d_part_v, d_part_i, d_argmax_id, d_argmax_val;
  // Optional BF16 -> INT8 Screened Unembed plane
  CUdeviceptr   d_scr_q8, d_scr_sc, d_scr_eps, d_scr_hat, d_scr_lmax;
  int           has_bf16_screen;
  // Zero-update d_pos CUDA Graph for M=1 decode
  CUgraph       dec_graph;
  CUgraphExec   dec_exec;
  int           dec_graph_ready;
} InkGpuRuntime;

static const InkDevTensor* ink_rt_tensor(const InkGpuRuntime* rt, const char* name) {
  for (int i = 0; i < rt->meta.n_trunk; i++) {
    if (!strcmp(rt->meta.trunk[i].name, name)) return &rt->trunk[i];
  }
  return NULL;
}

static const InkDevTensor* ink_rt_tensor_alt(const InkGpuRuntime* rt, const char* n1, const char* n2) {
  const InkDevTensor* t = ink_rt_tensor(rt, n1);
  return t ? t : ink_rt_tensor(rt, n2);
}

static void ink_rt_free(InkGpuRuntime* rt) {
  if (!rt) return;
  if (rt->dec_exec) { cuGraphExecDestroy(rt->dec_exec); rt->dec_exec = NULL; }
  if (rt->dec_graph) { cuGraphDestroy(rt->dec_graph); rt->dec_graph = NULL; }
  for (int i = 0; i < rt->meta.n_trunk; i++) if (rt->trunk[i].ptr) cuMemFree(rt->trunk[i].ptr);
  for (int l = 0; l < INK_N_PHYS; l++) if (rt->d_exp_tab[l]) cuMemFree(rt->d_exp_tab[l]);
  for (int i = 0; i < rt->n_host_exp_alloc; i++) if (rt->host_exp_ptrs[i]) cuMemFreeHost(rt->host_exp_ptrs[i]);
  free(rt->host_exp_ptrs);
  for (int v = 0; v < INK_N_VISITS; v++) {
    if (rt->kv_k[v]) cuMemFree(rt->kv_k[v]);
    if (rt->kv_v[v]) cuMemFree(rt->kv_v[v]);
    if (rt->conv_k[v]) cuMemFree(rt->conv_k[v]);
    if (rt->conv_v[v]) cuMemFree(rt->conv_v[v]);
    if (rt->conv_a[v]) cuMemFree(rt->conv_a[v]);
    if (rt->conv_m[v]) cuMemFree(rt->conv_m[v]);
  }
  CUdeviceptr* ptrs[] = {
    &rt->d_pos, &rt->d_hnorm, &rt->d_ids, &rt->d_x, &rt->d_x_norm, &rt->d_x_q8,
    &rt->d_q, &rt->d_k, &rt->d_v, &rt->d_r, &rt->d_gate, &rt->d_sinks, &rt->d_rel_tbl,
    &rt->d_attn_out, &rt->d_o_out, &rt->d_part_o, &rt->d_part_m, &rt->d_part_l,
    &rt->d_ctrl_cat, &rt->d_ctrl_gate, &rt->d_top_idx, &rt->d_top_w, &rt->d_route_scores, &rt->d_moe_act,
    &rt->d_moe_act_q8, &rt->d_moe_out, &rt->d_exp_off, &rt->d_slot_ids, &rt->d_tile_exp,
    &rt->d_tile_beg, &rt->d_tile_cnt, &rt->d_n_tiles, &rt->d_logits, &rt->d_part_v,
    &rt->d_part_i, &rt->d_argmax_id, &rt->d_argmax_val, &rt->d_scr_q8, &rt->d_scr_sc,
    &rt->d_scr_eps, &rt->d_scr_hat, &rt->d_scr_lmax
  };
  for (size_t i = 0; i < sizeof(ptrs) / sizeof(ptrs[0]); i++) if (*ptrs[i]) cuMemFree(*ptrs[i]);
  for (int b = 0; b < 8; b++) if (rt->d_blk_hist[b]) cuMemFree(rt->d_blk_hist[b]);
  ink_meta_free(&rt->meta);
}

static int ink_rt_load(InkGpuRuntime* rt, const char* path, int ctx_cap, char* err, size_t err_cap) {
  memset(rt, 0, sizeof *rt);
  if (ink_open_strata(&rt->meta, path, err, err_cap) != 0) return -1;
  if (ink_cuda_init(&rt->ic, err, err_cap) != 0) { ink_meta_free(&rt->meta); return -1; }
  rt->kv_global_cap = ctx_cap > 0 ? ctx_cap : 8192;
  rt->max_batch = 128;

  // 1. Upload all trunk tensors to VRAM (Section 1 base)
  uint64_t s1_off = rt->meta.sections[1].file_offset;
  for (int i = 0; i < rt->meta.n_trunk; i++) {
    const InkTensor* t = &rt->meta.trunk[i];
    size_t nb = (size_t)t->bytes;
    void* buf = malloc(nb > 0 ? nb : 16);
    if (!buf || (nb > 0 && ink_read_at(&rt->meta, s1_off + t->off, buf, nb) != 0)) {
      free(buf); snprintf(err, err_cap, "failed reading trunk tensor %s", t->name);
      ink_rt_free(rt); return -1;
    }
    CUdeviceptr dp = ink_dalloc(nb);
    if (!dp || (nb > 0 && cuMemcpyHtoD(dp, buf, nb) != CUDA_SUCCESS)) {
      free(buf); snprintf(err, err_cap, "OOM uploading trunk tensor %s (%zu B)", t->name, nb);
      ink_rt_free(rt); return -1;
    }
    free(buf);
    rt->trunk[i] = (InkDevTensor){ dp, t->fmt, t->rows, t->cols, 0 };
  }

  // Pre-resolve ALL layer & global tensor pointers ONCE (supports both .strata & HF names!)
  rt->t_emb = ink_rt_tensor_alt(rt, "model.llm.embed.weight", "model.embed_tokens.weight");
  rt->t_enw = ink_rt_tensor_alt(rt, "model.llm.embed_norm.weight", "model.embed_norm.weight");
  rt->t_fn  = ink_rt_tensor_alt(rt, "model.llm.norm.weight", "model.norm.weight");
  rt->t_lm  = ink_rt_tensor_alt(rt, "model.llm.unembed.weight", "lm_head.weight");
  if (!rt->t_lm) rt->t_lm = rt->t_emb;
  for (int ip = 0; ip < rt->meta.cfg.n_phys && ip < INK_N_PHYS; ip++) {
    InkLayerPtrs* L = &rt->layers[ip];
    char a[128], b[128];
    snprintf(a, sizeof a, "model.llm.layers.%d.attn_norm.weight", ip);
    snprintf(b, sizeof b, "model.layers.%d.input_layernorm.weight", ip);
    L->in_ln = ink_rt_tensor_alt(rt, a, b);
    snprintf(a, sizeof a, "model.llm.layers.%d.mlp_norm.weight", ip);
    snprintf(b, sizeof b, "model.layers.%d.post_attention_layernorm.weight", ip);
    L->pa_ln = ink_rt_tensor_alt(rt, a, b);
    snprintf(a, sizeof a, "model.llm.layers.%d.attn.wq_du.weight", ip);
    snprintf(b, sizeof b, "model.layers.%d.self_attn.q_proj.weight", ip);
    L->wq = ink_rt_tensor_alt(rt, a, b);
    snprintf(a, sizeof a, "model.llm.layers.%d.attn.wk_dv.weight", ip);
    snprintf(b, sizeof b, "model.layers.%d.self_attn.k_proj.weight", ip);
    L->wk = ink_rt_tensor_alt(rt, a, b);
    snprintf(a, sizeof a, "model.llm.layers.%d.attn.wv_dv.weight", ip);
    snprintf(b, sizeof b, "model.layers.%d.self_attn.v_proj.weight", ip);
    L->wv = ink_rt_tensor_alt(rt, a, b);
    snprintf(a, sizeof a, "model.llm.layers.%d.attn.wr_du.weight", ip);
    snprintf(b, sizeof b, "model.layers.%d.self_attn.r_proj.weight", ip);
    L->wr = ink_rt_tensor_alt(rt, a, b);
    snprintf(a, sizeof a, "model.llm.layers.%d.attn.gate_attn.weight", ip);
    snprintf(b, sizeof b, "model.layers.%d.self_attn.g_proj.weight", ip);
    L->wg = ink_rt_tensor_alt(rt, a, b);
    snprintf(a, sizeof a, "model.llm.layers.%d.attn.sink_proj.weight", ip);
    snprintf(b, sizeof b, "model.layers.%d.self_attn.s_proj.weight", ip);
    L->ws = ink_rt_tensor_alt(rt, a, b);
    snprintf(a, sizeof a, "model.llm.layers.%d.attn.wo_ud.weight", ip);
    snprintf(b, sizeof b, "model.layers.%d.self_attn.o_proj.weight", ip);
    L->wo = ink_rt_tensor_alt(rt, a, b);
    snprintf(a, sizeof a, "model.llm.layers.%d.attn.q_scale", ip);
    snprintf(b, sizeof b, "model.layers.%d.self_attn.q_scale", ip);
    L->qsc = ink_rt_tensor_alt(rt, a, b);
    snprintf(a, sizeof a, "model.llm.layers.%d.attn.r_scale", ip);
    snprintf(b, sizeof b, "model.layers.%d.self_attn.r_scale", ip);
    L->rsc = ink_rt_tensor_alt(rt, a, b);
    snprintf(a, sizeof a, "model.llm.layers.%d.attn.k_conv.weight", ip);
    snprintf(b, sizeof b, "model.layers.%d.self_attn.k_conv.weight", ip);
    L->swk = ink_rt_tensor_alt(rt, a, b);
    snprintf(a, sizeof a, "model.llm.layers.%d.attn.v_conv.weight", ip);
    snprintf(b, sizeof b, "model.layers.%d.self_attn.v_conv.weight", ip);
    L->swv = ink_rt_tensor_alt(rt, a, b);
    snprintf(a, sizeof a, "model.llm.layers.%d.attn.rel_proj.weight", ip);
    snprintf(b, sizeof b, "model.layers.%d.self_attn.rel_proj.weight", ip);
    L->relp = ink_rt_tensor_alt(rt, a, b);
    snprintf(a, sizeof a, "model.llm.layers.%d.post_attn_conv.weight", ip);
    snprintf(b, sizeof b, "model.layers.%d.post_attn_conv.weight", ip);
    L->pac = ink_rt_tensor_alt(rt, a, b);
    snprintf(a, sizeof a, "model.llm.layers.%d.post_mlp_conv.weight", ip);
    snprintf(b, sizeof b, "model.layers.%d.post_mlp_conv.weight", ip);
    L->pmc = ink_rt_tensor_alt(rt, a, b);
    snprintf(a, sizeof a, "model.llm.layers.%d.mlp.gate.weight", ip);
    snprintf(b, sizeof b, "model.layers.%d.mlp.gate.weight", ip);
    L->rw = ink_rt_tensor_alt(rt, a, b);
    snprintf(a, sizeof a, "model.llm.layers.%d.mlp.gate.e_score_correction_bias", ip);
    snprintf(b, sizeof b, "model.layers.%d.mlp.gate.e_score_correction_bias", ip);
    L->rb = ink_rt_tensor_alt(rt, a, b);
    snprintf(a, sizeof a, "model.llm.layers.%d.loop_ctrl.w_down.weight", ip);
    snprintf(b, sizeof b, "model.layers.%d.loop_ctrl.w_down.weight", ip);
    L->ctrl_wd = ink_rt_tensor_alt(rt, a, b);
    snprintf(a, sizeof a, "model.llm.layers.%d.loop_ctrl.w_gain.weight", ip);
    snprintf(b, sizeof b, "model.layers.%d.loop_ctrl.w_gain.weight", ip);
    L->ctrl_wg = ink_rt_tensor_alt(rt, a, b);
    snprintf(a, sizeof a, "model.llm.layers.%d.loop_ctrl.w_forget.weight", ip);
    snprintf(b, sizeof b, "model.layers.%d.loop_ctrl.w_forget.weight", ip);
    L->ctrl_wf = ink_rt_tensor_alt(rt, a, b);
    if (L->wq && L->wk && L->wv && L->wr && L->wg && L->ws) {
      int f = L->wq->fmt;
      L->qkv_same_fmt = (L->wk->fmt == f && L->wv->fmt == f && L->wr->fmt == f && L->wg->fmt == f && L->ws->fmt == f);
    }
  }

  // 2. Loop-Weighted Tiered VRAM + Pinned-Host MoE Residency (Section 3 vram_load_order!)
  size_t free_vram = 0, total_vram = 0;
  cuMemGetInfo(&free_vram, &total_vram);
  size_t reserve = (size_t)rt->meta.cfg.n_global_visits * rt->kv_global_cap * 1024 * 4
                 + (size_t)rt->meta.cfg.n_swa_visits * 1024 * 1024 * 4 + (768ull << 20);
  size_t vram_budget = free_vram > reserve ? (free_vram - reserve) : 0;

  uint64_t s4_off = rt->meta.sections[4].file_offset;
  int n_phys = rt->meta.cfg.n_phys, n_exp = rt->meta.cfg.n_experts;
  InkExpDevHost* host_tab = (InkExpDevHost*)calloc((size_t)n_phys * n_exp, sizeof(InkExpDevHost));
  rt->host_exp_ptrs = (void**)calloc((size_t)(rt->meta.n_experts_dir > 0 ? rt->meta.n_experts_dir : 1), sizeof(void*));
  if (!host_tab || !rt->host_exp_ptrs) {
    free(host_tab); snprintf(err, err_cap, "OOM for expert table"); ink_rt_free(rt); return -1;
  }
  for (int k = 0; k < rt->meta.n_experts_dir; k++) {
    int idx = (int)rt->meta.vram_order[k];
    if (idx < 0 || idx >= rt->meta.n_experts_dir) continue;
    const InkExpertDirEntry* e = &rt->meta.experts[idx];
    size_t nb = (size_t)e->body_bytes;
    CUdeviceptr dp = 0;
    if (rt->vram_exp_bytes + nb <= vram_budget && cuMemAlloc(&dp, nb) == CUDA_SUCCESS) {
      void* tmp = malloc(nb);
      if (!tmp || ink_read_at(&rt->meta, s4_off + e->body_offset, tmp, nb) != 0) {
        free(tmp); snprintf(err, err_cap, "failed reading expert %d", idx); free(host_tab); ink_rt_free(rt); return -1;
      }
      cuMemcpyHtoD(dp, tmp, nb);
      free(tmp);
      rt->vram_exp_bytes += nb;
      rt->n_exp_vram++;
    } else {
      void* hp = NULL;
      if (cuMemHostAlloc(&hp, nb, CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_PORTABLE) != CUDA_SUCCESS
        || cuMemHostGetDevicePointer(&dp, hp, 0) != CUDA_SUCCESS
        || ink_read_at(&rt->meta, s4_off + e->body_offset, hp, nb) != 0) {
        if (hp) cuMemFreeHost(hp);
        snprintf(err, err_cap, "failed pinning overflow expert %d (%zu B)", idx, nb);
        free(host_tab); ink_rt_free(rt); return -1;
      }
      rt->host_exp_ptrs[rt->n_host_exp_alloc++] = hp;
      rt->host_exp_bytes += nb;
      rt->n_exp_host++;
    }
    host_tab[idx] = (InkExpDevHost){ (uint64_t)dp, e->dn_offset, e->gu_code_id, e->dn_code_id, 0 };
  }
  for (int l = 0; l < n_phys; l++) {
    rt->d_exp_tab[l] = ink_dalloc((size_t)n_exp * sizeof(InkExpDevHost));
    cuMemcpyHtoD(rt->d_exp_tab[l], host_tab + (size_t)l * n_exp, (size_t)n_exp * sizeof(InkExpDevHost));
    uint8_t c0 = host_tab[(size_t)l * n_exp].dn_code;
    int ok_fast = (c0 == INK_F_SF4 || c0 == INK_F_MX8 || (c0 >= INK_F_S2 && c0 <= INK_F_S8));
    for (int e = 0; ok_fast && e < n_exp; e++) {
      const InkExpDevHost* eh = &host_tab[(size_t)l * n_exp + e];
      if (eh->dn_code != c0 || !(eh->gu_code == INK_F_SF4 || eh->gu_code == INK_F_MX8 || (eh->gu_code >= INK_F_S2 && eh->gu_code <= INK_F_S8))) ok_fast = 0;
    }
    rt->exp_fast_ok[l] = (uint8_t)ok_fast;
  }
  free(host_tab);

  // 3. Allocate 48-visit KV caches + ShortConv4 states + scratch buffers
  for (int v = 0; v < rt->meta.cfg.n_visits; v++) {
    int cap = rt->meta.cfg.visit_is_swa[v] ? INK_SWA_WIN : rt->kv_global_cap;
    rt->kv_k[v] = ink_dalloc((size_t)cap * 1024 * 2);
    rt->kv_v[v] = ink_dalloc((size_t)cap * 1024 * 2);
    rt->conv_k[v] = ink_dalloc(3 * 1024 * 4);
    rt->conv_v[v] = ink_dalloc(3 * 1024 * 4);
    rt->conv_a[v] = ink_dalloc(3 * INK_HIDDEN * 4);
    rt->conv_m[v] = ink_dalloc(3 * INK_HIDDEN * 4);
  }
  const int MMAX = rt->max_batch;
  rt->d_pos = ink_dalloc(4);
  rt->d_hnorm = ink_dalloc((size_t)MMAX * 4);
  rt->d_ids = ink_dalloc((size_t)MMAX * 4);
  rt->d_x = ink_dalloc((size_t)MMAX * INK_HIDDEN * 4);
  rt->d_x_norm = ink_dalloc((size_t)MMAX * INK_HIDDEN * 4);
  rt->d_x_q8 = ink_dalloc((size_t)MMAX * (3072 / 32) * INK_Q8_1_BYTES);
  for (int b = 0; b < 8; b++) rt->d_blk_hist[b] = ink_dalloc((size_t)MMAX * INK_HIDDEN * 4);
  rt->d_q = ink_dalloc((size_t)MMAX * 24 * 128 * 4);
  rt->d_k = ink_dalloc((size_t)MMAX * 1024 * 4);
  rt->d_v = ink_dalloc((size_t)MMAX * 1024 * 4);
  rt->d_r = ink_dalloc((size_t)MMAX * 24 * 16 * 4);
  rt->d_gate = ink_dalloc((size_t)MMAX * 24 * 128 * 4);
  rt->d_sinks = ink_dalloc((size_t)MMAX * 24 * 4);
  rt->d_rel_tbl = ink_dalloc((size_t)MMAX * 24 * 1025 * 4);
  rt->d_attn_out = ink_dalloc((size_t)MMAX * 24 * 128 * 4);
  rt->d_o_out = ink_dalloc((size_t)MMAX * INK_HIDDEN * 4);
  rt->d_part_o = ink_dalloc(8 * 24 * 16 * 128 * 4);
  rt->d_part_m = ink_dalloc(8 * 24 * 16 * 4);
  rt->d_part_l = ink_dalloc(8 * 24 * 16 * 4);
  rt->d_ctrl_cat = ink_dalloc((size_t)MMAX * 2 * INK_HIDDEN * 4);
  rt->d_ctrl_gate = ink_dalloc((size_t)MMAX * INK_GATE_RANK * 4);
  rt->d_top_idx = ink_dalloc((size_t)MMAX * 8 * 4);
  rt->d_top_w = ink_dalloc((size_t)MMAX * 8 * 4);
  rt->d_route_scores = ink_dalloc((size_t)MMAX * 256 * 4);
  rt->d_moe_act = ink_dalloc((size_t)MMAX * 8 * INK_INTER * 4);
  rt->d_moe_act_q8 = ink_dalloc((size_t)MMAX * 8 * 36 * INK_Q8_1_BYTES);
  rt->d_moe_out = ink_dalloc((size_t)MMAX * INK_HIDDEN * 4);
  rt->d_exp_off = ink_dalloc(129 * 4);
  rt->d_slot_ids = ink_dalloc((size_t)MMAX * 8 * 4);
  rt->d_tile_exp = ink_dalloc((size_t)(MMAX * 8 + 128) * 4);
  rt->d_tile_beg = ink_dalloc((size_t)(MMAX * 8 + 128) * 4);
  rt->d_tile_cnt = ink_dalloc((size_t)(MMAX * 8 + 128) * 4);
  rt->d_n_tiles = ink_dalloc(4);
  rt->d_logits = ink_dalloc((size_t)MMAX * rt->meta.cfg.vocab_padded * 4);
  rt->d_part_v = ink_dalloc(256 * 4);
  rt->d_part_i = ink_dalloc(256 * 4);
  rt->d_argmax_id = ink_dalloc((size_t)MMAX * 4);
  rt->d_argmax_val = ink_dalloc((size_t)MMAX * 4);

  // Build Active BF16 -> INT8 Cauchy-Schwarz Screened Unembed index (SQ-20!)
  if (rt->t_lm && rt->t_lm->fmt == INK_F_BF16) {
    int V = rt->meta.cfg.vocab_unpadded, D = INK_HIDDEN;
    rt->d_scr_q8 = ink_dalloc((size_t)V * D);
    rt->d_scr_sc = ink_dalloc((size_t)V * 4);
    rt->d_scr_eps = ink_dalloc((size_t)V * 4);
    rt->d_scr_hat = ink_dalloc((size_t)V * 4);
    rt->d_scr_lmax = ink_dalloc(4);
    if (rt->d_scr_q8 && rt->d_scr_sc && rt->d_scr_eps && rt->d_scr_hat && rt->d_scr_lmax) {
      void* ab[] = { (void*)&rt->t_lm->ptr, &rt->d_scr_q8, &rt->d_scr_sc, &rt->d_scr_eps, &V, &D };
      cuLaunchKernel(rt->ic.fn_scr_build_bf16, (unsigned)((V + 7) / 8), 1, 1, 256, 1, 1, 0, rt->ic.stream, ab, NULL);
      cuStreamSynchronize(rt->ic.stream);
      rt->has_bf16_screen = 1;
    }
  }
  fprintf(stderr, "engine_gpu --inkling: loaded %s (%s, sm_%d%d turbo) | experts: %d VRAM (%.2f GiB) + %d pinned RAM (%.2f GiB) | bf16_screen=%d\n",
    path, rt->meta.build, rt->ic.sm_maj, rt->ic.sm_min, rt->n_exp_vram, rt->vram_exp_bytes / 1073741824.0,
    rt->n_exp_host, rt->host_exp_bytes / 1073741824.0, rt->has_bf16_screen);
  return 0;
}

static void ink_rt_reset(InkGpuRuntime* rt) {
  cuMemsetD8Async(rt->d_pos, 0, 4, rt->ic.stream);
  for (int v = 0; v < rt->meta.cfg.n_visits; v++) {
    cuMemsetD8Async(rt->conv_k[v], 0, 3 * 1024 * 4, rt->ic.stream);
    cuMemsetD8Async(rt->conv_v[v], 0, 3 * 1024 * 4, rt->ic.stream);
    cuMemsetD8Async(rt->conv_a[v], 0, 3 * INK_HIDDEN * 4, rt->ic.stream);
    cuMemsetD8Async(rt->conv_m[v], 0, 3 * INK_HIDDEN * 4, rt->ic.stream);
  }
}

static inline int ink_fmt_uses_q8(int fmt) {
  return (fmt == INK_F_Q8ROW || fmt == INK_F_Q8_0 || fmt == INK_F_Q4K || fmt == INK_F_Q5K
       || fmt == INK_F_Q6K || (fmt >= INK_F_S2 && fmt <= INK_F_S8));
}

static inline void ink_launch_lin_fast(
    InkGpuRuntime* rt, const InkDevTensor* w, CUdeviceptr x, CUdeviceptr xq, CUdeviceptr y, int M,
    CUdeviceptr swp, CUdeviceptr hist, CUdeviceptr res_dst) {
  if (!w) return;
  int N = (int)w->rows, K = (int)w->cols, fmt = w->fmt;
  if (M >= 16 && rt->ic.sm_maj >= 8 && !swp) {
    if (fmt == INK_F_BF16) {
      void* a[] = { (void*)&w->ptr, &x, &y, &M, &N, &K };
      cuLaunchKernel(rt->ic.fn_gemm_bf16_hmma, (unsigned)((N + 63) / 64), (unsigned)((M + 63) / 64), 1, 128, 1, 1, 0, rt->ic.stream, a, NULL);
      return;
    }
    if (fmt == INK_F_Q8ROW && xq) {
      void* a[] = { (void*)&w->ptr, &N, &xq, &y, &M, &N, &K };
      cuLaunchKernel(rt->ic.fn_gemm_q8row_imma, (unsigned)((N + 63) / 64), (unsigned)((M + 63) / 64), 1, 128, 1, 1, 0, rt->ic.stream, a, NULL);
      return;
    }
    if (fmt >= INK_F_S2 && fmt <= INK_F_S8 && xq) {
      void* a[] = { (void*)&w->ptr, &fmt, &xq, &y, &M, &N, &K };
      cuLaunchKernel(rt->ic.fn_gemm_sk_imma, (unsigned)((N + 63) / 64), (unsigned)((M + 63) / 64), 1, 128, 1, 1, 0, rt->ic.stream, a, NULL);
      return;
    }
  }
  CUdeviceptr xq_use = ink_fmt_uses_q8(fmt) ? xq : 0;
  int use_fast = (fmt == INK_F_BF16 || ((fmt == INK_F_Q8ROW || fmt == INK_F_S5 || fmt == INK_F_S6) && xq_use));
  void* args[] = { (void*)&w->ptr, &fmt, &N, &N, &K, &x, &xq_use, &y, &M, &swp, &hist, &res_dst };
  cuLaunchKernel(use_fast ? rt->ic.fn_linear_fast_m : rt->ic.fn_linear_q8_m, (unsigned)((N + 3) / 4), (unsigned)M, 1, 128, 1, 1, 0, rt->ic.stream, args, NULL);
}

// Emit all 48 visits + unembed + argmax into rt->ic.stream (works BOTH inside CUDA Graph capture & eager!)
static int ink_rt_emit_forward(InkGpuRuntime* rt, int M, int pos0, int use_dpos) {
  const InkCfg* c = &rt->meta.cfg;
  int D = c->hidden;
  if (!rt->t_emb || !rt->t_enw) return -1;
  CUdeviceptr nul = 0, dpos_ptr = use_dpos ? rt->d_pos : 0;
  {
    int fmt = rt->t_emb->fmt, vp = c->vocab_padded;
    void* ae[] = { (void*)&rt->t_emb->ptr, &fmt, &vp, (void*)&rt->t_enw->ptr, &rt->d_ids, &rt->d_x, &M, &D };
    cuLaunchKernel(rt->ic.fn_embed_norm, (unsigned)M, 1, 1, 256, 1, 1, 0, rt->ic.stream, ae, NULL);
  }
  cuMemcpyDtoDAsync(rt->d_blk_hist[0], rt->d_x, (size_t)M * D * 4, rt->ic.stream);
  int n_blk = 1;

  for (int v = 0; v < c->n_visits; v++) {
    int ip = c->visit_to_phys[v], pass = c->visit_to_pass[v];
    int is_swa = (int)c->visit_is_swa[v];
    int kv_cap = is_swa ? INK_SWA_WIN : rt->kv_global_cap;
    const InkLayerPtrs* L = &rt->layers[ip];

    // 0. LoopController at pass boundaries when present
    if (pass > 0 && L->ctrl_wd && L->ctrl_wg && L->ctrl_wf) {
      int D2 = 2 * D, rk = c->gate_rank;
      void* ac1[] = { &rt->d_x, &rt->d_blk_hist[0], &rt->d_ctrl_cat, &M, &D };
      void* ac2[] = { &rt->d_ctrl_cat, (void*)&L->ctrl_wd->ptr, &rt->d_ctrl_gate, &M, &D2, &rk };
      void* ac3[] = { &rt->d_x, &rt->d_blk_hist[0], &rt->d_ctrl_gate, (void*)&L->ctrl_wg->ptr, (void*)&L->ctrl_wf->ptr, &rt->d_x, &M, &D, &rk };
      cuLaunchKernel(rt->ic.fn_ctrl_cat_rms, (unsigned)M, 1, 1, 256, 1, 1, 0, rt->ic.stream, ac1, NULL);
      cuLaunchKernel(rt->ic.fn_ctrl_down, (unsigned)rk, (unsigned)M, 1, 256, 1, 1, 0, rt->ic.stream, ac2, NULL);
      cuLaunchKernel(rt->ic.fn_ctrl_apply, (unsigned)((D + 255) / 256), (unsigned)M, 1, 256, 1, 1, 0, rt->ic.stream, ac3, NULL);
    }

    // 1. Fused Pre-Attn RMSNorm + Q8_1 Quantize (1 launch!)
    CUdeviceptr ln_ptr = L->in_ln ? L->in_ln->ptr : 0;
    int need_q8 = L->wq && ink_fmt_uses_q8(L->wq->fmt);
    CUdeviceptr xq_dst = need_q8 ? rt->d_x_q8 : 0;
    void* arn[] = { &rt->d_x, &ln_ptr, &rt->d_x_norm, &xq_dst, &nul, &M, &D };
    cuLaunchKernel(rt->ic.fn_rms_norm_q8, (unsigned)M, 1, 1, 256, 1, 1, 0, rt->ic.stream, arn, NULL);

    // 2. Q / K / V / R / Gate / Sinks: 1 fused 6-way launch for M<=8, or TC HMMA/IMMA for M>=16!
    if (M <= 8 && L->qkv_same_fmt) {
      InkProj6Host p6; memset(&p6, 0, sizeof p6); p6.n_proj = 6;
      const InkDevTensor* ws[6] = { L->wq, L->wk, L->wv, L->wr, L->wg, L->ws };
      CUdeviceptr os[6] = { rt->d_q, rt->d_k, rt->d_v, rt->d_r, rt->d_gate, rt->d_sinks };
      int off = 0;
      for (int i = 0; i < 6; i++) {
        int nr = (int)ws[i]->rows;
        p6.d[i] = (InkProjDescHost){ (uint64_t)ws[i]->ptr, (uint64_t)os[i], nr, nr, off, 0 };
        off += nr;
      }
      p6.total_rows = off;
      int fmt = L->wq->fmt;
      int use_fast = (fmt == INK_F_BF16 || ((fmt == INK_F_Q8ROW || fmt == INK_F_S5 || fmt == INK_F_S6) && xq_dst));
      void* af6[] = { &p6, &fmt, &D, &rt->d_x_norm, &xq_dst, &M };
      cuLaunchKernel(use_fast ? rt->ic.fn_qkvrg_s_fast : rt->ic.fn_qkvrg_s_fused, (unsigned)((off + 3) / 4), (unsigned)M, 1, 128, 1, 1, 0, rt->ic.stream, af6, NULL);
    } else {
      ink_launch_lin_fast(rt, L->wq, rt->d_x_norm, xq_dst, rt->d_q, M, 0, 0, 0);
      ink_launch_lin_fast(rt, L->wk, rt->d_x_norm, xq_dst, rt->d_k, M, 0, 0, 0);
      ink_launch_lin_fast(rt, L->wv, rt->d_x_norm, xq_dst, rt->d_v, M, 0, 0, 0);
      ink_launch_lin_fast(rt, L->wr, rt->d_x_norm, xq_dst, rt->d_r, M, 0, 0, 0);
      ink_launch_lin_fast(rt, L->wg, rt->d_x_norm, xq_dst, rt->d_gate, M, 0, 0, 0);
      ink_launch_lin_fast(rt, L->ws, rt->d_x_norm, xq_dst, rt->d_sinks, M, 0, 0, 0);
    }

    // 3. Fused Post-QKV (+ Inline RelPos Table!) + Zero-Sync Split-K / Tiled Prefill Flash-GQA
    if (L->swk && L->swv && L->relp) {
      CUdeviceptr qsc_p = L->qsc ? L->qsc->ptr : 0, rsc_p = L->rsc ? L->rsc->ptr : 0;
      int qsc_n = L->qsc ? (int)L->qsc->cols : 0, rsc_n = L->rsc ? (int)L->rsc->cols : 0;
      CUdeviceptr rp_in = (M <= 8) ? L->relp->ptr : 0;
      CUdeviceptr rt_in = (M <= 8) ? rt->d_rel_tbl : 0;
      void* apq[] = { &rt->d_q, &qsc_p, &qsc_n, &rt->d_k, &rt->d_v, (void*)&L->swk->ptr, (void*)&L->swv->ptr,
        &nul, &nul, &rt->conv_k[v], &rt->conv_v[v], &rt->d_r, &rsc_p, &rsc_n,
        &rt->kv_k[v], &rt->kv_v[v], &kv_cap, &is_swa, &pos0, &M, &dpos_ptr, &rp_in, &rt_in };
      cuLaunchKernel(rt->ic.fn_post_qkv_fused, 112, 1, 1, 128, 1, 1, 0, rt->ic.stream, apq, NULL);
      int wo_q8_red = (M < 16 && L->wo && ink_fmt_uses_q8(L->wo->fmt));
      if (M >= 16) {
        void* art[] = { &rt->d_r, (void*)&L->relp->ptr, &rt->d_rel_tbl, &M };
        cuLaunchKernel(rt->ic.fn_rel_table, 24, (unsigned)M, 1, 256, 1, 1, 0, rt->ic.stream, art, NULL);
        void* afp[] = { &rt->d_q, &rt->d_rel_tbl, &rt->d_sinks, &rt->d_gate, &rt->kv_k[v], &rt->kv_v[v],
          &kv_cap, &is_swa, &pos0, &rt->d_attn_out, &M };
        cuLaunchKernel(rt->ic.fn_flash_gqa_prefill, 24, (unsigned)((M + 15) / 16), 1, 128, 1, 1, 0, rt->ic.stream, afp, NULL);
      } else {
        int nsp = 10;
        CUdeviceptr aq_red = wo_q8_red ? rt->d_x_q8 : 0;
        void* ask[] = { &rt->d_q, &rt->d_rel_tbl, &rt->d_sinks, &rt->kv_k[v], &rt->kv_v[v],
          &kv_cap, &is_swa, &pos0, &dpos_ptr, &rt->d_part_o, &rt->d_part_m, &rt->d_part_l, &nsp, &M };
        void* are[] = { &rt->d_part_o, &rt->d_part_m, &rt->d_part_l, &rt->d_gate, &rt->d_attn_out, &aq_red, &nsp, &M };
        cuLaunchKernel(rt->ic.fn_flash_gqa_splitk, (unsigned)(8 * nsp), (unsigned)M, 1, 128, 1, 1, 0, rt->ic.stream, ask, NULL);
        cuLaunchKernel(rt->ic.fn_flash_gqa_reduce, 24, (unsigned)M, 1, 32, 1, 1, 0, rt->ic.stream, are, NULL);
      }
    }

    // 4. O-proj (+ FUSED Post-Attn ShortConv4 + Residual Add for M==1!)
    int wo_q8 = L->wo && ink_fmt_uses_q8(L->wo->fmt);
    if (wo_q8 && M >= 16) {
      int k_ao = 3072;
      void* aqo[] = { &rt->d_attn_out, &rt->d_x_q8, &M, &k_ao };
      cuLaunchKernel(rt->ic.fn_quantize_q8_1, (unsigned)((M * 96 + 7) / 8), 1, 1, 256, 1, 1, 0, rt->ic.stream, aqo, NULL);
    }
    if (M == 1 && L->pac) {
      ink_launch_lin_fast(rt, L->wo, rt->d_attn_out, wo_q8 ? rt->d_x_q8 : 0, rt->d_o_out, 1, L->pac->ptr, rt->conv_a[v], rt->d_x);
    } else {
      ink_launch_lin_fast(rt, L->wo, rt->d_attn_out, wo_q8 ? rt->d_x_q8 : 0, rt->d_o_out, M, 0, 0, 0);
      if (L->pac) {
        int add1 = 1;
        void* asc[] = { &rt->d_o_out, (void*)&L->pac->ptr, &rt->conv_a[v], &rt->d_x, &M, &D, &add1 };
        cuLaunchKernel(rt->ic.fn_sconv4_seq, (unsigned)((D + 255) / 256), 1, 1, 256, 1, 1, 0, rt->ic.stream, asc, NULL);
      }
    }

    // 5. Fused Post-Attn RMSNorm+Q8_1 + Coalesced Router + Top-8/128 SiTU MoE (+ FUSED Post-MLP ShortConv4+Res!)
    CUdeviceptr paln_p = L->pa_ln ? L->pa_ln->ptr : 0;
    void* arn2[] = { &rt->d_x, &paln_p, &rt->d_x_norm, &rt->d_x_q8, &nul, &M, &D };
    cuLaunchKernel(rt->ic.fn_rms_norm_q8, (unsigned)M, 1, 1, 256, 1, 1, 0, rt->ic.stream, arn2, NULL);

    if (L->rw && L->rb) {
      float rsc_f = c->route_scale;
      if (M <= 8) {
        void* arp[] = { &rt->d_x_norm, (void*)&L->rw->ptr, (void*)&L->rb->ptr, &rt->d_route_scores, &M, &D };
        void* ars[] = { &rt->d_route_scores, &rt->d_top_idx, &rt->d_top_w, &rsc_f, &M };
        cuLaunchKernel(rt->ic.fn_moe_route_part, 64, (unsigned)M, 1, 64, 1, 1, 0, rt->ic.stream, arp, NULL);
        cuLaunchKernel(rt->ic.fn_moe_route_select, (unsigned)M, 1, 1, 32, 1, 1, 0, rt->ic.stream, ars, NULL);
      } else {
        void* ar[] = { &rt->d_x_norm, (void*)&L->rw->ptr, (void*)&L->rb->ptr, &rt->d_top_idx, &rt->d_top_w, &rsc_f, &M, &D };
        cuLaunchKernel(rt->ic.fn_moe_route_topk8, (unsigned)M, 1, 1, 256, 1, 1, 0, rt->ic.stream, ar, NULL);
      }
      int inter_a = INK_INTER, m8 = M * 8;
      if (M >= 16) {
        void* abk[] = { &rt->d_top_idx, &rt->d_exp_off, &rt->d_slot_ids, &rt->d_tile_exp, &rt->d_tile_beg, &rt->d_tile_cnt, &rt->d_n_tiles, &M };
        cuLaunchKernel(rt->ic.fn_moe_bucket_m, 1, 1, 1, 256, 1, 1, 0, rt->ic.stream, abk, NULL);
        int max_tiles = (m8 < 128 + (m8 >> 4)) ? m8 : (128 + (m8 >> 4));
        void* agub[] = { &rt->d_exp_tab[ip], &rt->d_slot_ids, &rt->d_tile_exp, &rt->d_tile_beg, &rt->d_tile_cnt, &rt->d_n_tiles, &rt->d_x_norm, &rt->d_x_q8, &rt->d_moe_act };
        cuLaunchKernel(rt->ic.fn_moe_gu_situ_batched, 1152 / 32, (unsigned)max_tiles, 1, 128, 1, 1, 0, rt->ic.stream, agub, NULL);
        cuMemsetD8Async(rt->d_moe_out, 0, (size_t)M * D * 4, rt->ic.stream);
        void* adnb[] = { &rt->d_exp_tab[ip], &rt->d_slot_ids, &rt->d_tile_exp, &rt->d_tile_beg, &rt->d_tile_cnt, &rt->d_n_tiles, &rt->d_top_w, &rt->d_moe_act, &nul, &rt->d_moe_out };
        cuLaunchKernel(rt->ic.fn_moe_dn_batched, 2304 / 64, (unsigned)max_tiles, 1, 128, 1, 1, 0, rt->ic.stream, adnb, NULL);
        if (L->pmc) {
          int add1 = 1;
          void* asc2[] = { &rt->d_moe_out, (void*)&L->pmc->ptr, &rt->conv_m[v], &rt->d_x, &M, &D, &add1 };
          cuLaunchKernel(rt->ic.fn_sconv4_seq, (unsigned)((D + 255) / 256), 1, 1, 256, 1, 1, 0, rt->ic.stream, asc2, NULL);
        }
      } else {
        CUfunction fn_gu = rt->exp_fast_ok[ip] ? rt->ic.fn_moe_gu_situ_fast : rt->ic.fn_moe_gu_situ;
        CUfunction fn_dn = rt->exp_fast_ok[ip] ? rt->ic.fn_moe_dn_reduce_fast : rt->ic.fn_moe_dn_reduce;
        void* agu[] = { &rt->d_exp_tab[ip], &rt->d_top_idx, &rt->d_x_norm, &rt->d_x_q8, &rt->d_moe_act, &M };
        cuLaunchKernel(fn_gu, 1152 / 8, (unsigned)m8, 1, 128, 1, 1, 0, rt->ic.stream, agu, NULL);
        void* aqa[] = { &rt->d_moe_act, &rt->d_moe_act_q8, &m8, &inter_a };
        cuLaunchKernel(rt->ic.fn_quantize_q8_1, (unsigned)((m8 * 36 + 7) / 8), 1, 1, 256, 1, 1, 0, rt->ic.stream, aqa, NULL);
        CUdeviceptr pmc_p = (M == 1 && L->pmc) ? L->pmc->ptr : 0;
        CUdeviceptr cm_p  = (M == 1 && L->pmc) ? rt->conv_m[v] : 0;
        CUdeviceptr rx_p  = (M == 1 && L->pmc) ? rt->d_x : 0;
        void* adn[] = { &rt->d_exp_tab[ip], &rt->d_top_idx, &rt->d_top_w, &rt->d_moe_act, &rt->d_moe_act_q8, &rt->d_moe_out, &M, &pmc_p, &cm_p, &rx_p };
        cuLaunchKernel(fn_dn, 2304 / 4, (unsigned)M, 1, 128, 1, 1, 0, rt->ic.stream, adn, NULL);
        if (M > 1 && L->pmc) {
          int add1 = 1;
          void* asc2[] = { &rt->d_moe_out, (void*)&L->pmc->ptr, &rt->conv_m[v], &rt->d_x, &M, &D, &add1 };
          cuLaunchKernel(rt->ic.fn_sconv4_seq, (unsigned)((D + 255) / 256), 1, 1, 256, 1, 1, 0, rt->ic.stream, asc2, NULL);
        }
      }
    }

    if ((v + 1) % 6 == 0 && n_blk < 8) {
      cuMemcpyDtoDAsync(rt->d_blk_hist[n_blk++], rt->d_x, (size_t)M * D * 4, rt->ic.stream);
    }
  }

  // Final RMSNorm (+ Q8_1 + GPU h_norm) + Screened / Fused Unembed + Softcap(30) Argmax
  CUdeviceptr fn_p = rt->t_fn ? rt->t_fn->ptr : 0;
  int lm_q8 = rt->t_lm && ink_fmt_uses_q8(rt->t_lm->fmt);
  CUdeviceptr lmq_dst = lm_q8 ? rt->d_x_q8 : 0;
  CUdeviceptr hn_dst = (M == 1 && rt->has_bf16_screen) ? rt->d_hnorm : 0;
  void* arnf[] = { &rt->d_x, &fn_p, &rt->d_x_norm, &lmq_dst, &hn_dst, &M, &D };
  cuLaunchKernel(rt->ic.fn_rms_norm_q8, (unsigned)M, 1, 1, 256, 1, 1, 0, rt->ic.stream, arnf, NULL);

  int V = c->vocab_unpadded;
  float cap = c->logit_softcap;
  if (M == 1 && rt->has_bf16_screen && rt->t_lm && rt->t_lm->fmt == INK_F_BF16) {
    // Active 2-Stage Cauchy-Schwarz BF16 Screened Unembed (100% ON-GPU, 2x faster, bit-exact!)
    int nparts = 256; float zero_f = 0.0f;
    void* aprep[] = { &rt->d_scr_lmax };
    cuLaunchKernel(rt->ic.fn_graph_step_prep, 1, 1, 1, 32, 1, 1, 0, rt->ic.stream, aprep, NULL);
    void* ap1[] = { &rt->d_scr_q8, &rt->d_scr_sc, &rt->d_scr_eps, &rt->d_x_norm, &zero_f, &rt->d_hnorm, &rt->d_scr_hat, &rt->d_scr_lmax, &V, &D };
    cuLaunchKernel(rt->ic.fn_scr_pass1_i8, (unsigned)((V + 7) / 8), 1, 1, 256, 1, 1, 0, rt->ic.stream, ap1, NULL);
    void* ap2[] = { (void*)&rt->t_lm->ptr, &rt->d_scr_hat, &rt->d_scr_eps, &rt->d_x_norm, &rt->d_hnorm, &zero_f, &rt->d_scr_lmax, &cap, &V, &D, &rt->d_part_v, &rt->d_part_i };
    cuLaunchKernel(rt->ic.fn_scr_pass2_bf16_part, (unsigned)nparts, 1, 1, 256, 1, 1, 0, rt->ic.stream, ap2, NULL);
    void* amg[] = { &rt->d_part_v, &rt->d_part_i, &nparts, &rt->d_argmax_id, &rt->d_argmax_val };
    cuLaunchKernel(rt->ic.fn_argmax_merge, 1, 1, 1, 256, 1, 1, 0, rt->ic.stream, amg, NULL);
  } else if (M == 1 && rt->t_lm) {
    // Fused Unembed + Softcap(30) Partial Argmax + Merge (zero d_logits global write/read!)
    int nparts = 246, roff = 0, ntot = (int)rt->t_lm->rows, lfmt = rt->t_lm->fmt;
    if (lfmt >= INK_F_S2 && lfmt <= INK_F_S8 && lmq_dst) {
      void* au[] = { (void*)&rt->t_lm->ptr, &lfmt, &V, &D, &lmq_dst, &cap, &rt->d_part_v, &rt->d_part_i, &roff };
      cuLaunchKernel(rt->ic.fn_unembed_argmax_sk, (unsigned)nparts, 1, 1, 128, 1, 1, 0, rt->ic.stream, au, NULL);
    } else {
      void* au[] = { (void*)&rt->t_lm->ptr, &lfmt, &ntot, &V, &D, &rt->d_x_norm, &lmq_dst, &cap, &rt->d_part_v, &rt->d_part_i, &roff };
      cuLaunchKernel(rt->ic.fn_unembed_argmax_part, (unsigned)nparts, 1, 1, 128, 1, 1, 0, rt->ic.stream, au, NULL);
    }
    void* amg[] = { &rt->d_part_v, &rt->d_part_i, &nparts, &rt->d_argmax_id, &rt->d_argmax_val };
    cuLaunchKernel(rt->ic.fn_argmax_merge, 1, 1, 1, 256, 1, 1, 0, rt->ic.stream, amg, NULL);
  } else if (rt->t_lm) {
    ink_launch_lin_fast(rt, rt->t_lm, rt->d_x_norm, lmq_dst, rt->d_logits, M, 0, 0, 0);
    void* aam[] = { &rt->d_logits, &V, &cap, &rt->d_argmax_id, &rt->d_argmax_val };
    cuLaunchKernel(rt->ic.fn_softcap_argmax, (unsigned)M, 1, 1, 256, 1, 1, 0, rt->ic.stream, aam, NULL);
  }

  if (use_dpos) {
    void* ainc[] = { &rt->d_pos, &M };
    cuLaunchKernel(rt->ic.fn_inc_pos, 1, 1, 1, 32, 1, 1, 0, rt->ic.stream, ainc, NULL);
  }
  return 0;
}

// Forward M tokens (1..max_batch) starting at position pos0 -> argmax_ids[0..M-1]
// Uses Zero-Update d_pos CUDA Graph automatically for M == 1 decode!
static int ink_rt_forward(InkGpuRuntime* rt, const int32_t* ids, int M, int pos0, int32_t* out_ids) {
  if (M <= 0 || M > rt->max_batch) return -1;
  cuMemcpyHtoDAsync(rt->d_ids, ids, (size_t)M * 4, rt->ic.stream);
  if (M == 1) {
    int32_t p32 = (int32_t)pos0;
    cuMemcpyHtoDAsync(rt->d_pos, &p32, 4, rt->ic.stream);
    if (!rt->dec_graph_ready) {
      if (cuStreamBeginCapture(rt->ic.stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) == CUDA_SUCCESS) {
        if (ink_rt_emit_forward(rt, 1, 0, 1) == 0
          && cuStreamEndCapture(rt->ic.stream, &rt->dec_graph) == CUDA_SUCCESS
          && cuGraphInstantiate(&rt->dec_exec, rt->dec_graph, 0) == CUDA_SUCCESS) {
          rt->dec_graph_ready = 1;
        } else {
          if (rt->dec_graph) { cuGraphDestroy(rt->dec_graph); rt->dec_graph = NULL; }
        }
      }
    }
    if (rt->dec_graph_ready) {
      cuGraphLaunch(rt->dec_exec, rt->ic.stream);
    } else {
      if (ink_rt_emit_forward(rt, 1, pos0, 0) != 0) return -1;
    }
  } else {
    if (ink_rt_emit_forward(rt, M, pos0, 0) != 0) return -1;
  }
  cuMemcpyDtoHAsync(out_ids, rt->d_argmax_id, (size_t)M * 4, rt->ic.stream);
  return cuStreamSynchronize(rt->ic.stream) == CUDA_SUCCESS ? 0 : -1;
}

static volatile sig_atomic_t ink_gpu_cancelled;
#ifndef _WIN32
static void ink_gpu_sigusr1(int s) { (void)s; ink_gpu_cancelled = 1; }
#endif

static void ink_json_escape_print(FILE* f, const char* s) {
  fputc('"', f);
  for (; *s; s++) {
    unsigned char c = (unsigned char)*s;
    if (c == '"') fputs("\\\"", f);
    else if (c == '\\') fputs("\\\\", f);
    else if (c == '\n') fputs("\\n", f);
    else if (c == '\r') fputs("\\r", f);
    else if (c == '\t') fputs("\\t", f);
    else if (c < 0x20) fprintf(f, "\\u%04x", c);
    else fputc(c, f);
  }
  fputc('"', f);
}

// Entry point called from `engine_gpu`'s `main()` whenever `--inkling` or a `.strata` model is passed!
static inline int llb_inkling_main(int argc, char** argv) {
  const char* model_path = NULL;
  int do_selfcheck = 0, do_info = 0, do_bench = 0, ctx_cap = 8192, steps = 64;
  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--selfcheck")) do_selfcheck = 1;
    else if (!strcmp(argv[i], "--info")) do_info = 1;
    else if (!strcmp(argv[i], "--bench")) do_bench = 1;
    else if (!strcmp(argv[i], "--inkling")) {
      if (i + 1 < argc && argv[i + 1][0] != '-') model_path = argv[++i];
    } else if (!strcmp(argv[i], "--steps") && i + 1 < argc) {
      steps = atoi(argv[++i]);
      if (steps > ctx_cap) ctx_cap = steps;
    } else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) {
      ctx_cap = atoi(argv[++i]);
    } else if (!strcmp(argv[i], "--threads") || !strcmp(argv[i], "--gpu")) {
      if (i + 1 < argc) i++;
    } else if (!strcmp(argv[i], "--")) {
      continue;
    } else if (argv[i][0] != '-' && !model_path && strstr(argv[i], ".strata")) {
      model_path = argv[i];
    }
  }
  if (do_selfcheck) return ink_gpu_selfcheck();
  if (!model_path) model_path = getenv("LLB_GGUF");
  if (!model_path || !*model_path) {
    fprintf(stderr, "engine_gpu --inkling: usage: engine_gpu --inkling MODEL.strata [--info | --bench | --selfcheck]\n");
    return 2;
  }
  if (do_info) {
    InkModelMeta m; char err[256] = {0};
    if (ink_open_strata(&m, model_path, err, sizeof err) != 0) {
      fprintf(stderr, "engine_gpu --inkling: %s\n", err);
      return 1;
    }
    printf("Inkling 2 Mini (.strata v1.1, native Eureka single-engine CUDA turbo)\n");
    printf("  build: %s | visits=%d (%d SWA + %d Global) | phys=%d | experts=%d (top-%d) | vocab=%d | dspark=%d\n",
      m.build, m.cfg.n_visits, m.cfg.n_swa_visits, m.cfg.n_global_visits,
      m.cfg.n_phys, m.cfg.n_experts, m.cfg.top_k, m.cfg.vocab_unpadded, m.has_dspark);
    ink_meta_free(&m);
    return 0;
  }

  InkGpuRuntime rt;
  char err[256] = {0};
  if (ink_rt_load(&rt, model_path, ctx_cap, err, sizeof err) != 0) {
    fprintf(stderr, "engine_gpu --inkling: load failed: %s\n", err);
    return 1;
  }
  if (do_bench) {
    int32_t tok = 1, nxt = 1;
    ink_rt_reset(&rt);
    ink_rt_forward(&rt, &tok, 1, 0, &nxt); // warmup + CUDA Graph capture
    double t0 = ink_now_ms();
    int n_run = steps > 128 ? 64 : (steps > 0 ? steps : 32);
    for (int s = 0; s < n_run; s++) {
      ink_rt_forward(&rt, &tok, 1, s + 1, &nxt);
      tok = nxt;
    }
    double ms = ink_now_ms() - t0;
    printf("inkling bench: %d steps in %.1f ms (%.2f tok/s, %.2f ms/tok, cuda_graph=%d)\n",
      n_run, ms, n_run * 1000.0 / ms, ms / n_run, rt.dec_graph_ready);
    ink_rt_free(&rt);
    return 0;
  }

  // SYS1 JSON-line server (speaks llb-serve's exact dual.c protocol + SIGUSR1 cancel!)
#if !defined(_WIN32) && defined(SA_RESTART)
  struct sigaction sa;
  memset(&sa, 0, sizeof sa);
  sa.sa_handler = ink_gpu_sigusr1;
  sa.sa_flags = SA_RESTART;
  sigaction(SIGUSR1, &sa, NULL);
#elif !defined(_WIN32) && defined(SIGUSR1)
  signal(SIGUSR1, ink_gpu_sigusr1);
#endif
  fprintf(stderr, "tokenizer ready\n");
  fflush(stderr);

  char* line = NULL; size_t cap = 0;
  int32_t* pids = (int32_t*)malloc(65536 * sizeof(int32_t));
  int32_t* gids = (int32_t*)malloc(65536 * sizeof(int32_t));
  if (!pids || !gids) { free(pids); free(gids); ink_rt_free(&rt); return 1; }
  while (ink_cpu_readline(&line, &cap, stdin) > 0) {
    ink_gpu_cancelled = 0;
    const char* jerr = NULL;
    jv* req = json_parse(line, &jerr);
    if (!req || req->type != J_OBJ) { json_free(req); continue; }
    const jv* pr = json_get(req, "prompt");
    const jv* nv = json_get(req, "n");
    int max_n = (nv && nv->type == J_NUM && nv->num > 0) ? (int)nv->num : 256;
    if (max_n > 65535) max_n = 65535;
    int pn = (pr && pr->type == J_STR) ? ink_bpe_encode(&rt.meta.bpe, pr->str, pids, 65535) : 0;
    if (pn <= 0) {
      fputs("{\"error\":\"empty prompt\"}\n", stdout);
      fflush(stdout);
      json_free(req);
      continue;
    }
    ink_rt_reset(&rt);
    int32_t next_tok = 0, out_tmp[128];
    for (int p = 0; p < pn; p += rt.max_batch) {
      int ch = (pn - p > rt.max_batch) ? rt.max_batch : (pn - p);
      ink_rt_forward(&rt, pids + p, ch, p, out_tmp);
      next_tok = out_tmp[ch - 1];
    }
    int gn = 0;
    const char* finish = "length";
    size_t full_cap = 4096, full_n = 0;
    char* full = (char*)malloc(full_cap);
    if (!full) { json_free(req); break; }
    full[0] = 0;
    for (int s = 0; s < max_n; s++) {
      if (ink_gpu_cancelled) { finish = "stop"; break; }
      gids[gn++] = next_tok;
      char piece[256];
      size_t pl = ink_bpe_decode_id(&rt.meta.bpe, next_tok, piece, sizeof piece);
      if (next_tok == rt.meta.cfg.eos_token_id || next_tok == rt.meta.cfg.eot_token_id) {
        fprintf(stdout, "{\"token\":%d,\"text\":\"\"}\n", next_tok);
        fflush(stdout);
        finish = "stop";
        break;
      }
      if (full_n + pl + 1 >= full_cap) {
        while (full_n + pl + 1 >= full_cap) full_cap *= 2;
        char* nf = (char*)realloc(full, full_cap);
        if (!nf) break;
        full = nf;
      }
      memcpy(full + full_n, piece, pl); full_n += pl; full[full_n] = 0;
      fprintf(stdout, "{\"token\":%d,\"text\":", next_tok);
      ink_json_escape_print(stdout, piece);
      fputs("}\n", stdout);
      fflush(stdout);
      if (s + 1 < max_n) {
        ink_rt_forward(&rt, &next_tok, 1, pn + s, &next_tok);
      }
    }
    fputs("{\"prompt_ids\":[", stdout);
    for (int i = 0; i < pn; i++) fprintf(stdout, i ? ",%d" : "%d", pids[i]);
    fputs("],\"ids\":[", stdout);
    for (int i = 0; i < gn; i++) fprintf(stdout, i ? ",%d" : "%d", gids[i]);
    fputs("],\"text\":", stdout);
    ink_json_escape_print(stdout, full);
    fprintf(stdout, ",\"finish\":\"%s\"}\n", finish);
    fflush(stdout);
    free(full);
    json_free(req);
  }
  free(pids); free(gids); free(line);
  ink_rt_free(&rt);
  return 0;
}

#endif // LLB_INKLING_H
