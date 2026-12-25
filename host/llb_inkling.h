// host/llb_inkling.h — Native C11/C23 CUDA Roofline Runtime for Inkling 2 Mini (`inkling2_loop`)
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
#include "llb_inkling_dspark.h"
#include "../quant/euq_cartridge.h"
#include "llb_inkling_minsky.h"
#include "llb_inkling_4l_spec.h"

#ifdef __CPPCHECK__
static const char ink_cuh_src[] = "";
static const char ink_ptc_cuh_src[] = "";
static const char ink_euq_cuh_src[] = "";
#else
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"
#endif
static const char ink_cuh_src[] = {
#embed "llb_inkling.cuh"
  , 0
};
static const char ink_ptc_cuh_src[] = {
#embed "llb_inkling_prefill.cuh"
  , 0
};
static const char ink_euq_cuh_src[] = {
#embed "llb_inkling_euq.cuh"
  , 0
};
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
#endif

#define INK_Q8_1_BYTES 48

// MoE per-layer specialization tier (auto-classified from Section 3 expert directory)
enum InkMoeTier {
  INK_MOE_TIER_GENERIC = 0, // Fallback (mixed/GGUF/etc.)
  INK_MOE_TIER_S23_SF4 = 1, // SQ-10: S2_K, S3_K, SF4 -> ink_moe_*_s23_sf4 (4-lane fused Q8_1)
  INK_MOE_TIER_SK_HI   = 2, // SQ-15: S4_K, S5_K, S6_K, S8_K, SF4 -> ink_moe_*_sk_hi
  INK_MOE_TIER_MX8_SF4 = 3, // SQ-20: MX8, SF4 -> ink_moe_*_mx8_sf4 (smem reuse + 8-exp parallel)
};

// Exact 2-stage Cauchy-Schwarz unembed screening modes
enum InkScreenMode {
  INK_SCR_OFF     = 0, // Direct full unembed argmax
  INK_SCR_I4_DP4A = 1, // Universal INT4-g32 DP4A exact Cauchy-Schwarz (261 MB, BF16/S6_K/S5_K/Q8_ROW)
  INK_SCR_I8_DP4A = 2, // Universal INT8-row DP4A exact Cauchy-Schwarz (463 MB, BF16/S6_K/S5_K/Q8_ROW)
  INK_SCR_BF16_I8 = 3, // Legacy BF16->INT8 FP32 exact Cauchy-Schwarz
};

typedef struct {
  CUdevice   dev;
  CUcontext  ctx;
  CUstream   stream;
  CUstream   stream_aux;
  CUevent    ev_fork;
  CUevent    ev_join;
  CUmodule   mod;
  int        sm_maj, sm_min;
  // Core + Roofline Decode/Prefill Kernels (0 B stack spills across sm_75..sm_120!)
  CUfunction fn_embed_norm;
  CUfunction fn_rms_norm;
  CUfunction fn_rms_norm_q8;
  CUfunction fn_rms_norm_3x_q8;
  CUfunction fn_quantize_q8_1;
  CUfunction fn_attn_res_mix;
  CUfunction fn_attn_res_mix_q8;
  CUfunction fn_attn_res_3x_cat_rms;
  CUfunction fn_mlp_res_cat_rms;
  CUfunction fn_ctrl_cat_rms;
  CUfunction fn_ctrl_down;
  CUfunction fn_ctrl_apply;
  CUfunction fn_ctrl_apply_fast;
  CUfunction fn_ctrl_3x_down;
  CUfunction fn_ctrl_3x_apply;
  CUfunction fn_ctrl_apply_rms_q8_m1;
  CUfunction fn_linear_m;
  CUfunction fn_linear_q8_m;
  CUfunction fn_qkvrg_s_fused;
  CUfunction fn_linear_fast_m;
  CUfunction fn_qkvrg_s_fast;
  CUfunction fn_proj_mega_m1;
  CUfunction fn_proj_mega_q8_m1;
  CUfunction fn_linear_wo_m1;
  CUfunction fn_post_qkv_fused;
  CUfunction fn_rel_table;
  CUfunction fn_flash_gqa;
  CUfunction fn_flash_gqa_m1_fast;
  CUfunction fn_flash_gqa_splitk;
  CUfunction fn_flash_gqa_reduce;
  CUfunction fn_flash_gqa_prefill;
  CUfunction fn_sconv4_seq;
  CUfunction fn_moe_route_topk8;
  CUfunction fn_moe_route_part;
  CUfunction fn_moe_route_select;
  CUfunction fn_moe_route_m1_fused;
  CUfunction fn_moe_gu_situ;
  CUfunction fn_moe_dn_reduce;
  CUfunction fn_moe_gu_situ_fast;
  CUfunction fn_moe_dn_reduce_fast;
  CUfunction fn_moe_gu_s23_sf4;
  CUfunction fn_moe_dn_s23_sf4;
  CUfunction fn_moe_gu_sk_hi;
  CUfunction fn_moe_dn_sk_hi;
  CUfunction fn_moe_gu_mx8_sf4;
  CUfunction fn_moe_dn_mx8_sf4;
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
  CUfunction fn_scr_build_i4;
  CUfunction fn_scr_pass1_i4_dp4a;
  CUfunction fn_scr_build_i8_any;
  CUfunction fn_scr_pass1_i8_dp4a;
  CUfunction fn_scr_pass2_exact;
  CUfunction fn_unembed_argmax_part;
  CUfunction fn_unembed_argmax_sk;
  CUfunction fn_argmax_merge;
  CUfunction fn_graph_step_prep;
  CUfunction fn_inc_pos;
  // Tree-safe speculative verify kernels (Block-8 & Tree-16, zero KV/ShortConv mutation)
  CUfunction fn_copy_tree_toks;
  CUfunction fn_post_qkv_tree;
  CUfunction fn_sconv4_tree;
  CUfunction fn_flash_gqa_tree_splitk;
  // Low-M (M=2..16) 1.00x-weight-read deterministic verify roofline kernels
  CUfunction fn_proj_mega_lowm;
  CUfunction fn_linear_wo_lowm;
  CUfunction fn_moe_sort_lowm;
  CUfunction fn_moe_gu_lowm_s23_sf4;
  CUfunction fn_moe_dn_lowm_s23_sf4;
  CUfunction fn_moe_gu_lowm_mx8_sf4;
  CUfunction fn_moe_dn_lowm_mx8_sf4;
  CUfunction fn_moe_reduce8_lowm;
  CUfunction fn_unembed_argmax_sk_lowm;
  CUfunction fn_unembed_argmax_bf16_lowm;
  CUfunction fn_argmax_merge_m;
  // Wave 2 TensorCore Prefill & Low-M Verify module (llb_inkling_prefill.cuh)
  CUmodule   mod_ptc;
  int        ptc_ready;
  CUfunction fn_ptc_quantize_q8_64;
  CUfunction fn_ptc_f32_to_f16;
  CUfunction fn_ptc_rms_norm_prep;
  CUfunction fn_ptc_gemm_q8row_128;
  CUfunction fn_ptc_gemm_q8row_64;
  CUfunction fn_ptc_gemm_sk_128;
  CUfunction fn_ptc_gemm_sk_64;
  CUfunction fn_ptc_gemm_bf16_128;
  CUfunction fn_ptc_gemm_bf16_64;
  CUfunction fn_ptc_moe_sort;
  CUfunction fn_ptc_moe_gu_situ_64;
  CUfunction fn_ptc_moe_dn_64;
  CUfunction fn_ptc_moe_gu_situ_32;
  CUfunction fn_ptc_moe_dn_32;
  CUfunction fn_ptc_qkv_lowm;
  CUfunction fn_ptc_moe_gu_lowm;
  CUfunction fn_ptc_moe_dn_lowm;
  CUfunction fn_ptc_unembed_argmax_lowm;
  CUfunction fn_ptc_argmax_merge_m;
  CUfunction fn_ptc_flash_gqa;
  CUfunction fn_ptc_flash_gqa_lowm;
  CUfunction fn_ptc_flash_gqa_lowm_reduce;
  CUfunction fn_ptc_sconv4_par;
  CUfunction fn_ptc_sconv4_hist_update;
  CUfunction fn_ptc_post_qkv_par;
  CUfunction fn_ptc_post_qkv_hist_update;
  CUfunction fn_ptc_moe_route_tc;
  CUfunction fn_ptc_linear_lowm_stream;
  CUfunction fn_ptc_moe_gu_lowm_q8;
  CUfunction fn_ptc_moe_route_f32;
  CUfunction fn_ptc_moe_route_f32_part;
  CUfunction fn_ptc_moe_route_f32_select;
  // Wave 2 EUQ-LoopMix Zero-Spill NVRTC module (llb_inkling_euq.cuh)
  CUmodule   mod_euq;
  int        euq_ready;
  CUfunction fn_euq_rms_fwht64_q8_1;
  CUfunction fn_euq_rms_fwht128_q8_1;
  CUfunction fn_euq_fwht64_q8_1;
  CUfunction fn_euq_fwht128_q8_1;
  CUfunction fn_euq_gemv_m1;
  CUfunction fn_euq_moe_gu_situ_m1;
  CUfunction fn_euq_moe_dn_reduce_m1;
  CUfunction fn_euq_h4_imma_m;
  CUfunction fn_euq_lm4_imma_m;
  CUfunction fn_euq_q3h_imma_m;
  CUfunction fn_euq_q25h_imma_m;
  CUfunction fn_euq_moe_bucket_m;
  CUfunction fn_euq_moe_gu_imma_m;
  CUfunction fn_euq_moe_dn_imma_m;
  CUfunction fn_euq_unembed_argmax;
  CUfunction fn_euq_argmax_merge_m;
  CUfunction fn_euq_f32_to_f16;
  CUfunction fn_euq_qkvrg8_m1;
  CUfunction fn_euq_qkvrg8_imma_m;
  CUfunction fn_euq_attn_res_mix_fwht_q8;
  CUfunction fn_euq_ctrl_down_f16;
  CUfunction fn_euq_moe_route_f16_m1;
  CUfunction fn_euq_flash_gqa_m1_fwht;
  CUfunction fn_euq_flash_gqa_reduce_fwht;
  CUfunction fn_euq_gemv_m1_fast;
  CUfunction fn_euq_moe_gu_m1_fast;
  CUfunction fn_euq_moe_dn_m1_fast;
  CUfunction fn_euq_ctrl_apply_f16;
  CUfunction fn_euq_rms_nch_fwht_q8;
  CUfunction fn_euq_moe_route_f16_part;
  CUfunction fn_euq_moe_dn_imma_det_m;
  CUfunction fn_euq_small_f16_m;
  CUfunction fn_euq_moe_reduce8_m;
  CUfunction fn_euq_flash_gqa_tree_fwht;
  CUfunction fn_euq_moe_route_select_bucket_m;
  CUfunction fn_euq_moe_gu_dp4a_m;
  CUfunction fn_euq_moe_dn_dp4a_m;
  CUfunction fn_euq_moe_reduce8_sconv4_tree;
  CUfunction fn_euq_moe_gu_imma_q8_m;
  CUfunction fn_euq_wo_imma_sconv4_tree;
  CUfunction fn_euq_qkvrg5_m1_fast;
} InkCuda;

typedef struct {
  uint64_t w[3];
  uint64_t x[3];
  uint64_t out[3];
  int      n_rows[3];
  int      row_off[3];
  int      is_f16[3];
  int      n_proj;
  int      total_rows;
} InkEuqSmall3Host;

typedef struct {
  uint64_t p0;
  uint64_t p1;
  uint64_t p2;
  uint64_t out;
  uint64_t xq;
  uint64_t x_f32;
  int      n_rows;
  int      row_off;
  int      fmt;
  int      codebook_id;
  int      group_size;
  int      pad;
} InkEuqMatDescHost;

typedef struct {
  InkEuqMatDescHost d[8];
  int               n_proj;
  int               total_rows;
} InkEuqProj8Host;

typedef struct {
  uint64_t p0;
  uint64_t p1;
  uint64_t p2;
  uint64_t p0_stride;
  uint64_t p1_stride;
  uint64_t p2_stride;
  int      fmt;
  int      codebook_id;
  int      group_size;
  int      n_out;
  int      k_in;
  int      pad;
} InkEuqLayerMoeDescHost;

typedef struct {
  uint64_t ptr;
  uint32_t dn_off;
  uint8_t  gu_code;
  uint8_t  dn_code;
  uint16_t pad;
} InkExpDevHost;

typedef struct {
  const float* p[8];
  int count;
} InkDepthPtrsHost;

typedef struct {
  uint64_t w;
  uint64_t out;
  int      n_total;
  int      n_rows;
  int      row_off;
  int      pad;
} InkProjDescHost;

typedef struct {
  InkProjDescHost d[6];
  int             tile_off[7];
  int             n_proj;
  int             total_tiles;
} InkPtcProjTilesHost;

typedef struct {
  InkProjDescHost d[6];
  int             n_proj;
  int             total_rows;
} InkProj6Host;

typedef struct {
  uint64_t w;
  uint64_t out;
  uint64_t x;
  uint64_t xq;
  int      n_total;
  int      n_rows;
  int      row_off;
  int      fmt;
} InkProjExtHost;

typedef struct {
  InkProjExtHost d[8];
  int            n_proj;
  int            total_rows;
} InkProj8Host;

static inline double ink_now_ms(void) {
#ifdef _WIN32
  static LARGE_INTEGER freq = {0};
  LARGE_INTEGER c;
  if (!freq.QuadPart) QueryPerformanceFrequency(&freq);
  QueryPerformanceCounter(&c);
  return (double)c.QuadPart * 1000.0 / (double)freq.QuadPart;
#else
  struct timespec ts;
  timespec_get(&ts, TIME_UTC);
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
  if (cuStreamCreate(&ic->stream_aux, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS) ic->stream_aux = NULL;
  if (cuEventCreate(&ic->ev_fork, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS) ic->ev_fork = NULL;
  if (cuEventCreate(&ic->ev_join, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS) ic->ev_join = NULL;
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
        if (w1 == 8 && w2 == bin_sz) {
#ifdef _WIN32
          (void)remove(cache_path);
#endif
          (void)rename(tmp_p, cache_path);
        } else {
          (void)remove(tmp_p);
        }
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
      { &ic->fn_rms_norm_3x_q8,      "ink_rms_norm_3x_q8" },
      { &ic->fn_quantize_q8_1,       "ink_quantize_q8_1" },
      { &ic->fn_attn_res_mix,        "ink_attn_res_mix" },
      { &ic->fn_attn_res_mix_q8,     "ink_attn_res_mix_q8" },
      { &ic->fn_attn_res_3x_cat_rms, "ink_attn_res_3x_cat_rms" },
      { &ic->fn_mlp_res_cat_rms,     "ink_mlp_res_cat_rms" },
      { &ic->fn_ctrl_cat_rms,        "ink_ctrl_cat_rms" },
      { &ic->fn_ctrl_down,           "ink_ctrl_down" },
      { &ic->fn_ctrl_apply,          "ink_ctrl_apply" },
      { &ic->fn_ctrl_apply_fast,     "ink_ctrl_apply_fast" },
      { &ic->fn_ctrl_3x_down,        "ink_ctrl_3x_down" },
      { &ic->fn_ctrl_3x_apply,       "ink_ctrl_3x_apply" },
      { &ic->fn_ctrl_apply_rms_q8_m1,"ink_ctrl_apply_rms_q8_m1" },
      { &ic->fn_linear_m,            "ink_linear_m" },
      { &ic->fn_linear_q8_m,         "ink_linear_q8_m" },
      { &ic->fn_qkvrg_s_fused,       "ink_qkvrg_s_fused" },
      { &ic->fn_linear_fast_m,       "ink_linear_fast_m" },
      { &ic->fn_qkvrg_s_fast,        "ink_qkvrg_s_fast" },
      { &ic->fn_proj_mega_m1,        "ink_proj_mega_m1" },
      { &ic->fn_proj_mega_q8_m1,     "ink_proj_mega_q8_m1" },
      { &ic->fn_linear_wo_m1,        "ink_linear_wo_m1" },
      { &ic->fn_post_qkv_fused,      "ink_post_qkv_fused" },
      { &ic->fn_rel_table,           "ink_rel_table" },
      { &ic->fn_flash_gqa,           "ink_flash_gqa" },
      { &ic->fn_flash_gqa_m1_fast,   "ink_flash_gqa_m1_fast" },
      { &ic->fn_flash_gqa_splitk,    "ink_flash_gqa_splitk" },
      { &ic->fn_flash_gqa_reduce,    "ink_flash_gqa_reduce" },
      { &ic->fn_flash_gqa_prefill,   "ink_flash_gqa_prefill" },
      { &ic->fn_sconv4_seq,          "ink_sconv4_seq" },
      { &ic->fn_moe_route_topk8,     "ink_moe_route_topk8" },
      { &ic->fn_moe_route_part,      "ink_moe_route_part" },
      { &ic->fn_moe_route_select,    "ink_moe_route_select" },
      { &ic->fn_moe_route_m1_fused,  "ink_moe_route_m1_fused" },
      { &ic->fn_moe_gu_situ,         "ink_moe_gu_situ" },
      { &ic->fn_moe_dn_reduce,       "ink_moe_dn_reduce" },
      { &ic->fn_moe_gu_situ_fast,    "ink_moe_gu_situ_fast" },
      { &ic->fn_moe_dn_reduce_fast,  "ink_moe_dn_reduce_fast" },
      { &ic->fn_moe_gu_s23_sf4,      "ink_moe_gu_s23_sf4" },
      { &ic->fn_moe_dn_s23_sf4,      "ink_moe_dn_s23_sf4" },
      { &ic->fn_moe_gu_sk_hi,        "ink_moe_gu_sk_hi" },
      { &ic->fn_moe_dn_sk_hi,        "ink_moe_dn_sk_hi" },
      { &ic->fn_moe_gu_mx8_sf4,      "ink_moe_gu_mx8_sf4" },
      { &ic->fn_moe_dn_mx8_sf4,      "ink_moe_dn_mx8_sf4" },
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
      { &ic->fn_scr_build_i4,        "ink_scr_build_i4" },
      { &ic->fn_scr_pass1_i4_dp4a,   "ink_scr_pass1_i4_dp4a" },
      { &ic->fn_scr_build_i8_any,    "ink_scr_build_i8_any" },
      { &ic->fn_scr_pass1_i8_dp4a,   "ink_scr_pass1_i8_dp4a" },
      { &ic->fn_scr_pass2_exact,     "ink_scr_pass2_exact" },
      { &ic->fn_unembed_argmax_part, "ink_unembed_argmax_part" },
      { &ic->fn_unembed_argmax_sk,   "ink_unembed_argmax_sk" },
      { &ic->fn_argmax_merge,        "ink_argmax_merge" },
      { &ic->fn_graph_step_prep,     "ink_graph_step_prep" },
      { &ic->fn_inc_pos,             "ink_inc_pos" },
      { &ic->fn_copy_tree_toks,      "ink_copy_tree_toks" },
      { &ic->fn_post_qkv_tree,       "ink_post_qkv_tree" },
      { &ic->fn_sconv4_tree,         "ink_sconv4_tree" },
      { &ic->fn_flash_gqa_tree_splitk,"ink_flash_gqa_tree_splitk" },
      { &ic->fn_proj_mega_lowm,      "ink_proj_mega_lowm" },
      { &ic->fn_linear_wo_lowm,      "ink_linear_wo_lowm" },
      { &ic->fn_moe_sort_lowm,       "ink_moe_sort_lowm" },
      { &ic->fn_moe_gu_lowm_s23_sf4, "ink_moe_gu_lowm_s23_sf4" },
      { &ic->fn_moe_dn_lowm_s23_sf4, "ink_moe_dn_lowm_s23_sf4" },
      { &ic->fn_moe_gu_lowm_mx8_sf4, "ink_moe_gu_lowm_mx8_sf4" },
      { &ic->fn_moe_dn_lowm_mx8_sf4, "ink_moe_dn_lowm_mx8_sf4" },
      { &ic->fn_moe_reduce8_lowm,    "ink_moe_reduce8_lowm" },
      { &ic->fn_unembed_argmax_sk_lowm,   "ink_unembed_argmax_sk_lowm" },
      { &ic->fn_unembed_argmax_bf16_lowm, "ink_unembed_argmax_bf16_lowm" },
      { &ic->fn_argmax_merge_m,      "ink_argmax_merge_m" },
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

// Lazily compile/load Wave 2 TensorCore Prefill & Low-M Verify module (llb_inkling_prefill.cuh)
static int ink_cuda_init_ptc(InkCuda* ic) {
  if (!ic || !ic->ctx || ic->sm_maj < 8) return -1;
  if (ic->ptc_ready) return 0;
  size_t src_len = sizeof(ink_ptc_cuh_src) - 1;
  if (src_len == 0) return -1;
  uint64_t h = ink_fnv64(ink_ptc_cuh_src, src_len);
  char cache_dir[3840] = {0}, cache_path[4096] = {0};
  const char* ov = getenv("LLB_NVRTC_CACHE");
  const char* xdg = getenv("XDG_CACHE_HOME");
  const char* home = getenv("HOME");
  const char* la = getenv("LOCALAPPDATA");
  const char* td = getenv("TMPDIR");
  if (!td) td = getenv("TEMP");
  if (ov && *ov) snprintf(cache_dir, sizeof cache_dir, "%s", ov);
  else if (xdg && xdg[0] == '/') snprintf(cache_dir, sizeof cache_dir, "%s/eureka/nvrtc", xdg);
  else if (home && home[0] == '/') snprintf(cache_dir, sizeof cache_dir, "%s/.cache/eureka/nvrtc", home);
  else if (la && *la) snprintf(cache_dir, sizeof cache_dir, "%s/Eureka/nvrtc", la);
  else if (td && *td) snprintf(cache_dir, sizeof cache_dir, "%s/eureka-nvrtc-cache", td);
  if (cache_dir[0]) {
    ink_mkdirs(cache_dir);
    snprintf(cache_path, sizeof cache_path, "%s/inkling-ptc-%016llx-sm%d%d.gpu",
      cache_dir, (unsigned long long)h, ic->sm_maj, ic->sm_min);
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
            if (key == h && cuModuleLoadData(&ic->mod_ptc, cbuf + 8) == CUDA_SUCCESS) {
              free(cbuf); fclose(cfp);
              goto load_ptc_fns;
            }
          }
          free(cbuf);
        }
      }
      fclose(cfp);
    }
  }
  {
    nvrtcProgram prog;
    if (nvrtcCreateProgram(&prog, ink_ptc_cuh_src, "llb_inkling_prefill.cuh", 0, NULL, NULL) != NVRTC_SUCCESS) return -1;
    char arch[32];
    snprintf(arch, sizeof arch, "--gpu-architecture=sm_%d%d", ic->sm_maj, ic->sm_min);
    const char* opts[] = { arch, "--use_fast_math" };
    if (nvrtcCompileProgram(prog, 2, opts) != NVRTC_SUCCESS) {
      size_t log_sz = 0;
      nvrtcGetProgramLogSize(prog, &log_sz);
      char* log = (char*)calloc(log_sz + 1, 1);
      if (log) { nvrtcGetProgramLog(prog, log); fprintf(stderr, "inkling-ptc NVRTC log:\n%s\n", log); free(log); }
      nvrtcDestroyProgram(&prog);
      return -1;
    }
    size_t bin_sz = 0;
    int use_cubin = (nvrtcGetCUBINSize(prog, &bin_sz) == NVRTC_SUCCESS && bin_sz > 0);
    if (!use_cubin) nvrtcGetPTXSize(prog, &bin_sz);
    char* bin = (char*)malloc(bin_sz + 1);
    if (!bin) { nvrtcDestroyProgram(&prog); return -1; }
    if (use_cubin) nvrtcGetCUBIN(prog, bin);
    else nvrtcGetPTX(prog, bin);
    bin[bin_sz] = 0;
    nvrtcDestroyProgram(&prog);
    if (cuModuleLoadData(&ic->mod_ptc, bin) != CUDA_SUCCESS) { free(bin); return -1; }
    if (cache_path[0]) {
      char tmp_p[4128];
      snprintf(tmp_p, sizeof tmp_p, "%s.tmp.%ld", cache_path, INK_GETPID());
      FILE* wfp = fopen(tmp_p, "wb");
      if (wfp) {
        size_t w1 = fwrite(&h, 1, 8, wfp);
        size_t w2 = fwrite(bin, 1, bin_sz, wfp);
        fclose(wfp);
        if (w1 == 8 && w2 == bin_sz) {
#ifdef _WIN32
          (void)remove(cache_path);
#endif
          (void)rename(tmp_p, cache_path);
        } else {
          (void)remove(tmp_p);
        }
      }
    }
    free(bin);
  }
load_ptc_fns:
  {
    struct { CUfunction* fn; const char* name; } syms[] = {
      { &ic->fn_ptc_quantize_q8_64,         "ink_prefill_tc_quantize_q8_64" },
      { &ic->fn_ptc_f32_to_f16,             "ink_prefill_tc_f32_to_f16" },
      { &ic->fn_ptc_rms_norm_prep,          "ink_prefill_tc_rms_norm_prep" },
      { &ic->fn_ptc_gemm_q8row_128,         "ink_prefill_tc_gemm_q8row_128" },
      { &ic->fn_ptc_gemm_q8row_64,          "ink_prefill_tc_gemm_q8row_64" },
      { &ic->fn_ptc_gemm_sk_128,            "ink_prefill_tc_gemm_sk_128" },
      { &ic->fn_ptc_gemm_sk_64,             "ink_prefill_tc_gemm_sk_64" },
      { &ic->fn_ptc_gemm_bf16_128,          "ink_prefill_tc_gemm_bf16_128" },
      { &ic->fn_ptc_gemm_bf16_64,           "ink_prefill_tc_gemm_bf16_64" },
      { &ic->fn_ptc_moe_sort,               "ink_prefill_tc_moe_sort" },
      { &ic->fn_ptc_moe_gu_situ_64,         "ink_prefill_tc_moe_gu_situ_64" },
      { &ic->fn_ptc_moe_dn_64,              "ink_prefill_tc_moe_dn_64" },
      { &ic->fn_ptc_moe_gu_situ_32,         "ink_prefill_tc_moe_gu_situ_32" },
      { &ic->fn_ptc_moe_dn_32,              "ink_prefill_tc_moe_dn_32" },
      { &ic->fn_ptc_qkv_lowm,               "ink_prefill_tc_qkv_lowm" },
      { &ic->fn_ptc_moe_gu_lowm,            "ink_prefill_tc_moe_gu_lowm" },
      { &ic->fn_ptc_moe_dn_lowm,            "ink_prefill_tc_moe_dn_lowm" },
      { &ic->fn_ptc_unembed_argmax_lowm,    "ink_prefill_tc_unembed_argmax_lowm" },
      { &ic->fn_ptc_argmax_merge_m,         "ink_prefill_tc_argmax_merge_m" },
      { &ic->fn_ptc_flash_gqa,              "ink_prefill_tc_flash_gqa" },
      { &ic->fn_ptc_flash_gqa_lowm,         "ink_prefill_tc_flash_gqa_lowm" },
      { &ic->fn_ptc_flash_gqa_lowm_reduce,  "ink_prefill_tc_flash_gqa_lowm_reduce" },
      { &ic->fn_ptc_sconv4_par,             "ink_prefill_tc_sconv4_par" },
      { &ic->fn_ptc_sconv4_hist_update,     "ink_prefill_tc_sconv4_hist_update" },
      { &ic->fn_ptc_post_qkv_par,           "ink_prefill_tc_post_qkv_par" },
      { &ic->fn_ptc_post_qkv_hist_update,   "ink_prefill_tc_post_qkv_hist_update" },
      { &ic->fn_ptc_moe_route_tc,           "ink_prefill_tc_moe_route_tc" },
      { &ic->fn_ptc_linear_lowm_stream,     "ink_prefill_tc_linear_lowm_stream" },
      { &ic->fn_ptc_moe_gu_lowm_q8,         "ink_prefill_tc_moe_gu_lowm_q8" },
      { &ic->fn_ptc_moe_route_f32,          "ink_prefill_tc_moe_route_f32" },
      { &ic->fn_ptc_moe_route_f32_part,     "ink_prefill_tc_moe_route_f32_part" },
      { &ic->fn_ptc_moe_route_f32_select,   "ink_prefill_tc_moe_route_f32_select" },
    };
    for (size_t i = 0; i < sizeof(syms) / sizeof(syms[0]); i++) {
      if (cuModuleGetFunction(syms[i].fn, ic->mod_ptc, syms[i].name) != CUDA_SUCCESS) {
        cuModuleUnload(ic->mod_ptc); ic->mod_ptc = NULL;
        return -1;
      }
    }
  }
  ic->ptc_ready = 1;
  return 0;
}

static int ink_cuda_init_euq(InkCuda* ic) {
  if (!ic || !ic->ctx) return -1;
  if (ic->euq_ready) return 0;
  size_t src_len = sizeof(ink_euq_cuh_src) - 1;
  if (src_len == 0) return -1;
  uint64_t h = ink_fnv64(ink_euq_cuh_src, src_len);
  char cache_dir[3840] = {0}, cache_path[4096] = {0};
  const char* ov = getenv("LLB_NVRTC_CACHE");
  const char* xdg = getenv("XDG_CACHE_HOME");
  const char* home = getenv("HOME");
  const char* la = getenv("LOCALAPPDATA");
  const char* td = getenv("TMPDIR");
  if (!td) td = getenv("TEMP");
  if (ov && *ov) snprintf(cache_dir, sizeof cache_dir, "%s", ov);
  else if (xdg && xdg[0] == '/') snprintf(cache_dir, sizeof cache_dir, "%s/eureka/nvrtc", xdg);
  else if (home && home[0] == '/') snprintf(cache_dir, sizeof cache_dir, "%s/.cache/eureka/nvrtc", home);
  else if (la && *la) snprintf(cache_dir, sizeof cache_dir, "%s/Eureka/nvrtc", la);
  else if (td && *td) snprintf(cache_dir, sizeof cache_dir, "%s/eureka-nvrtc-cache", td);
  if (cache_dir[0]) {
    ink_mkdirs(cache_dir);
    snprintf(cache_path, sizeof cache_path, "%s/inkling-euq-%016llx-sm%d%d.gpu",
      cache_dir, (unsigned long long)h, ic->sm_maj, ic->sm_min);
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
            if (key == h && cuModuleLoadData(&ic->mod_euq, cbuf + 8) == CUDA_SUCCESS) {
              free(cbuf); fclose(cfp);
              goto load_euq_fns;
            }
          }
          free(cbuf);
        }
      }
      fclose(cfp);
    }
  }
  {
    nvrtcProgram prog;
    if (nvrtcCreateProgram(&prog, ink_euq_cuh_src, "llb_inkling_euq.cuh", 0, NULL, NULL) != NVRTC_SUCCESS) return -1;
    char arch[32];
    snprintf(arch, sizeof arch, "--gpu-architecture=sm_%d%d", ic->sm_maj, ic->sm_min);
    const char* opts[] = { arch, "--use_fast_math" };
    if (nvrtcCompileProgram(prog, 2, opts) != NVRTC_SUCCESS) {
      size_t log_sz = 0;
      nvrtcGetProgramLogSize(prog, &log_sz);
      char* log = (char*)calloc(log_sz + 1, 1);
      if (log) { nvrtcGetProgramLog(prog, log); fprintf(stderr, "inkling-euq NVRTC log:\n%s\n", log); free(log); }
      nvrtcDestroyProgram(&prog);
      return -1;
    }
    size_t bin_sz = 0;
    int use_cubin = (nvrtcGetCUBINSize(prog, &bin_sz) == NVRTC_SUCCESS && bin_sz > 0);
    if (!use_cubin) nvrtcGetPTXSize(prog, &bin_sz);
    char* bin = (char*)malloc(bin_sz + 1);
    if (!bin) { nvrtcDestroyProgram(&prog); return -1; }
    if (use_cubin) nvrtcGetCUBIN(prog, bin);
    else nvrtcGetPTX(prog, bin);
    bin[bin_sz] = 0;
    nvrtcDestroyProgram(&prog);
    if (cuModuleLoadData(&ic->mod_euq, bin) != CUDA_SUCCESS) { free(bin); return -1; }
    if (cache_path[0]) {
      char tmp_p[4128];
      snprintf(tmp_p, sizeof tmp_p, "%s.tmp.%ld", cache_path, INK_GETPID());
      FILE* wfp = fopen(tmp_p, "wb");
      if (wfp) {
        size_t w1 = fwrite(&h, 1, 8, wfp);
        size_t w2 = fwrite(bin, 1, bin_sz, wfp);
        fclose(wfp);
        if (w1 == 8 && w2 == bin_sz) {
#ifdef _WIN32
          (void)remove(cache_path);
#endif
          (void)rename(tmp_p, cache_path);
        } else {
          (void)remove(tmp_p);
        }
      }
    }
    free(bin);
  }
load_euq_fns:
  {
    struct { CUfunction* fn; const char* name; } syms[] = {
      { &ic->fn_euq_rms_fwht64_q8_1,         "ink_euq_rms_fwht64_q8_1_kernel" },
      { &ic->fn_euq_rms_fwht128_q8_1,        "ink_euq_rms_fwht128_q8_1_kernel" },
      { &ic->fn_euq_fwht64_q8_1,             "ink_euq_fwht64_q8_1_kernel" },
      { &ic->fn_euq_fwht128_q8_1,            "ink_euq_fwht128_q8_1_kernel" },
      { &ic->fn_euq_gemv_m1,                 "ink_euq_gemv_m1_kernel" },
      { &ic->fn_euq_moe_gu_situ_m1,          "ink_euq_moe_gu_situ_m1_kernel" },
      { &ic->fn_euq_moe_dn_reduce_m1,        "ink_euq_moe_dn_reduce_m1_kernel" },
      { &ic->fn_euq_h4_imma_m,               "ink_euq_h4_imma_m_kernel" },
      { &ic->fn_euq_lm4_imma_m,              "ink_euq_lm4_imma_m_kernel" },
      { &ic->fn_euq_q3h_imma_m,              "ink_euq_q3h_imma_m_kernel" },
      { &ic->fn_euq_q25h_imma_m,             "ink_euq_q25h_imma_m_kernel" },
      { &ic->fn_euq_moe_bucket_m,            "ink_euq_moe_bucket_m_kernel" },
      { &ic->fn_euq_moe_gu_imma_m,           "ink_euq_moe_gu_imma_m_kernel" },
      { &ic->fn_euq_moe_dn_imma_m,           "ink_euq_moe_dn_imma_m_kernel" },
      { &ic->fn_euq_unembed_argmax,          "ink_euq_unembed_argmax_kernel" },
      { &ic->fn_euq_argmax_merge_m,          "ink_euq_argmax_merge_m_kernel" },
      { &ic->fn_euq_f32_to_f16,              "ink_euq_f32_to_f16_kernel" },
      { &ic->fn_euq_qkvrg8_m1,               "ink_euq_qkvrg8_m1_kernel" },
      { &ic->fn_euq_qkvrg8_imma_m,           "ink_euq_qkvrg8_imma_m_kernel" },
      { &ic->fn_euq_attn_res_mix_fwht_q8,    "ink_euq_attn_res_mix_fwht_q8_kernel" },
      { &ic->fn_euq_ctrl_down_f16,           "ink_euq_ctrl_down_f16_kernel" },
      { &ic->fn_euq_moe_route_f16_m1,        "ink_euq_moe_route_f16_m1_kernel" },
      { &ic->fn_euq_flash_gqa_m1_fwht,       "ink_euq_flash_gqa_m1_fwht_kernel" },
      { &ic->fn_euq_flash_gqa_reduce_fwht,   "ink_euq_flash_gqa_reduce_fwht_kernel" },
      { &ic->fn_euq_gemv_m1_fast,            "ink_euq_gemv_m1_fast_kernel" },
      { &ic->fn_euq_moe_gu_m1_fast,          "ink_euq_moe_gu_m1_fast_kernel" },
      { &ic->fn_euq_moe_dn_m1_fast,          "ink_euq_moe_dn_m1_fast_kernel" },
      { &ic->fn_euq_ctrl_apply_f16,          "ink_euq_ctrl_apply_f16_kernel" },
      { &ic->fn_euq_rms_nch_fwht_q8,         "ink_euq_rms_nch_fwht_q8_kernel" },
      { &ic->fn_euq_moe_route_f16_part,      "ink_euq_moe_route_f16_part_kernel" },
      { &ic->fn_euq_moe_dn_imma_det_m,       "ink_euq_moe_dn_imma_det_m_kernel" },
      { &ic->fn_euq_small_f16_m,             "ink_euq_small_f16_m_kernel" },
      { &ic->fn_euq_moe_reduce8_m,           "ink_euq_moe_reduce8_m_kernel" },
      { &ic->fn_euq_flash_gqa_tree_fwht,     "ink_euq_flash_gqa_tree_fwht_kernel" },
      { &ic->fn_euq_moe_route_select_bucket_m, "ink_euq_moe_route_select_bucket_m_kernel" },
      { &ic->fn_euq_moe_gu_dp4a_m,           "ink_euq_moe_gu_dp4a_m_kernel" },
      { &ic->fn_euq_moe_dn_dp4a_m,           "ink_euq_moe_dn_dp4a_m_kernel" },
      { &ic->fn_euq_moe_reduce8_sconv4_tree, "ink_euq_moe_reduce8_sconv4_tree_kernel" },
      { &ic->fn_euq_moe_gu_imma_q8_m,        "ink_euq_moe_gu_imma_q8_m_kernel" },
      { &ic->fn_euq_wo_imma_sconv4_tree,     "ink_euq_wo_imma_sconv4_tree_kernel" },
      { &ic->fn_euq_qkvrg5_m1_fast,          "ink_euq_qkvrg5_m1_fast_kernel" },
    };
    for (size_t i = 0; i < sizeof(syms) / sizeof(syms[0]); i++) {
      if (cuModuleGetFunction(syms[i].fn, ic->mod_euq, syms[i].name) != CUDA_SUCCESS) {
        fprintf(stderr, "inkling-euq: missing symbol %s\n", syms[i].name);
        cuModuleUnload(ic->mod_euq); ic->mod_euq = NULL;
        return -1;
      }
    }
  }
  ic->euq_ready = 1;
  return 0;
}

static void ink_cuda_destroy(InkCuda* ic) {
  if (!ic) return;
  if (ic->mod_euq) { cuModuleUnload(ic->mod_euq); ic->mod_euq = NULL; ic->euq_ready = 0; }
  if (ic->mod_ptc) { cuModuleUnload(ic->mod_ptc); ic->mod_ptc = NULL; ic->ptc_ready = 0; }
  if (ic->mod) { cuModuleUnload(ic->mod); ic->mod = NULL; }
  if (ic->ev_fork) { cuEventDestroy(ic->ev_fork); ic->ev_fork = NULL; }
  if (ic->ev_join) { cuEventDestroy(ic->ev_join); ic->ev_join = NULL; }
  if (ic->stream_aux) { cuStreamDestroy(ic->stream_aux); ic->stream_aux = NULL; }
  if (ic->stream) { cuStreamDestroy(ic->stream); ic->stream = NULL; }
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
// Full 20/20 CPU-vs-GPU Numerical Oracle + Roofline Kernel + CUDA Graph Self-Check
// Verifies EVERY Inkling 2 Mini CUDA kernel against FP32 CPU reference on GPU!
// ============================================================================
static void* ink_sc_alloc(size_t n) {
  void* p = malloc(n ? n : 1);
  if (!p) abort();
  return p;
}
static void* ink_sc_calloc(size_t n, size_t sz) {
  void* p = calloc(n ? n : 1, sz ? sz : 1);
  if (!p) abort();
  return p;
}

static int ink_gpu_selfcheck(void) {
  InkCuda ic;
  char err[256] = {0};
  if (ink_cuda_init(&ic, err, sizeof err) != 0) {
    fprintf(stderr, "inkling selfcheck: cuda init failed: %s\n", err);
    return 1;
  }
  int fails = 0;
  const int M = 3, D = 2304;
  float *h_x = (float*)ink_sc_alloc((size_t)M * D * 4), *h_y_cpu = (float*)ink_sc_alloc((size_t)M * D * 4), *h_y_gpu = (float*)ink_sc_alloc((size_t)M * D * 4);
  float *h_w = (float*)ink_sc_alloc((size_t)D * 4);
  for (int i = 0; i < M * D; i++) h_x[i] = 0.35f * sinf((float)(i + 1) * 0.017f);
  for (int i = 0; i < D; i++) h_w[i] = 1.0f + 0.15f * cosf((float)i * 0.031f);

  // 1. RMSNorm + EmbedNorm (BF16)
  {
    int V = 32, fmt = INK_F_BF16;
    uint16_t* h_emb = (uint16_t*)ink_sc_alloc((size_t)V * D * 2);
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
    fprintf(stderr, "  [1/20] ink_embed_norm (BF16, M=%d, D=%d): max_abs_err=%.2e %s\n", M, D, diff, diff < 1e-5f ? "PASS" : "FAIL");
    if (diff >= 1e-5f) fails++;
    cuMemFree(d_emb); cuMemFree(d_w); cuMemFree(d_ids); cuMemFree(d_out); free(h_emb);
  }

  // 2. Zero-Spill Kimi AttnRes Depth Mix (S=4 sources, n_q=3 fused queries + RMSNorm)
  {
    int S = 4, nq = 3;
    float* srcs[4];
    CUdeviceptr d_srcs[4];
    for (int s = 0; s < S; s++) {
      srcs[s] = (float*)ink_sc_alloc((size_t)M * D * 4);
      for (int i = 0; i < M * D; i++) srcs[s][i] = 0.25f * sinf((float)(i + 7 * s + 1) * 0.019f);
      d_srcs[s] = ink_dalloc((size_t)M * D * 4);
      cuMemcpyHtoD(d_srcs[s], srcs[s], (size_t)M * D * 4);
    }
    float* h_q = (float*)ink_sc_alloc((size_t)nq * D * 4);
    for (int i = 0; i < nq * D; i++) h_q[i] = 0.1f * cosf((float)(i + 1) * 0.029f);
    float* h_out_cpu = (float*)ink_sc_alloc((size_t)nq * M * D * 4);
    float* h_out_gpu = (float*)ink_sc_alloc((size_t)nq * M * D * 4);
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
    fprintf(stderr, "  [2/20] ink_attn_res_mix (0B-spill, S=%d, n_q=%d, M=%d): max_abs_err=%.2e %s\n", S, nq, M, diff, diff < 1e-5f ? "PASS" : "FAIL");
    if (diff >= 1e-5f) fails++;
    for (int s = 0; s < S; s++) { free(srcs[s]); cuMemFree(d_srcs[s]); }
    free(h_q); free(h_out_cpu); free(h_out_gpu); cuMemFree(d_q); cuMemFree(d_out); cuMemFree(d_w);
  }

  // 3. Rank-64 tanh LoopControl (cat_rms + down + apply + fast 16-lane apply)
  {
    int rank = 64, D2 = 2 * D;
    float* h_msg = (float*)ink_sc_alloc((size_t)M * D * 4);
    float* h_wd = (float*)ink_sc_alloc((size_t)rank * D2 * 4);
    float* h_wg = (float*)ink_sc_alloc((size_t)D * rank * 4);
    float* h_wf = (float*)ink_sc_alloc((size_t)D * rank * 4);
    for (int i = 0; i < M * D; i++) h_msg[i] = 0.3f * cosf((float)(i + 5) * 0.023f);
    for (int i = 0; i < rank * D2; i++) h_wd[i] = 0.01f * sinf((float)(i + 1) * 0.013f);
    for (int i = 0; i < D * rank; i++) { h_wg[i] = 0.02f * cosf((float)i * 0.017f); h_wf[i] = 0.02f * sinf((float)i * 0.019f); }
    ink_cpu_loop_ctrl(h_x, h_msg, h_wd, h_wg, h_wf, h_y_cpu, M, D, rank);
    CUdeviceptr d_x = ink_dalloc((size_t)M * D * 4), d_msg = ink_dalloc((size_t)M * D * 4);
    CUdeviceptr d_cat = ink_dalloc((size_t)M * D2 * 4), d_gate = ink_dalloc((size_t)M * rank * 4);
    CUdeviceptr d_wd = ink_dalloc((size_t)rank * D2 * 4), d_wg = ink_dalloc((size_t)D * rank * 4), d_wf = ink_dalloc((size_t)D * rank * 4);
    CUdeviceptr d_out = ink_dalloc((size_t)M * D * 4), d_outf = ink_dalloc((size_t)M * D * 4);
    cuMemcpyHtoD(d_x, h_x, (size_t)M * D * 4); cuMemcpyHtoD(d_msg, h_msg, (size_t)M * D * 4);
    cuMemcpyHtoD(d_wd, h_wd, (size_t)rank * D2 * 4); cuMemcpyHtoD(d_wg, h_wg, (size_t)D * rank * 4); cuMemcpyHtoD(d_wf, h_wf, (size_t)D * rank * 4);
    int m_a = M, d_a = D;
    void* a1[] = { &d_x, &d_msg, &d_cat, &m_a, &d_a };
    void* a2[] = { &d_cat, &d_wd, &d_gate, &m_a, &D2, &rank };
    void* a3[] = { &d_x, &d_msg, &d_gate, &d_wg, &d_wf, &d_out, &m_a, &d_a, &rank };
    void* a3f[] = { &d_x, &d_msg, &d_gate, &d_wg, &d_wf, &d_outf, &m_a, &d_a };
    cuLaunchKernel(ic.fn_ctrl_cat_rms, (unsigned)M, 1, 1, 256, 1, 1, 0, ic.stream, a1, NULL);
    cuLaunchKernel(ic.fn_ctrl_down, (unsigned)rank, (unsigned)M, 1, 128, 1, 1, 0, ic.stream, a2, NULL);
    cuLaunchKernel(ic.fn_ctrl_apply, (unsigned)((D + 255) / 256), (unsigned)M, 1, 256, 1, 1, 0, ic.stream, a3, NULL);
    cuLaunchKernel(ic.fn_ctrl_apply_fast, (unsigned)((D + 31) / 32), (unsigned)M, 1, 128, 1, 1, 0, ic.stream, a3f, NULL);
    cuStreamSynchronize(ic.stream);
    cuMemcpyDtoH(h_y_gpu, d_out, (size_t)M * D * 4);
    float diff = ink_max_abs_diff(h_y_cpu, h_y_gpu, (size_t)M * D);
    cuMemcpyDtoH(h_y_gpu, d_outf, (size_t)M * D * 4);
    float diff_f = ink_max_abs_diff(h_y_cpu, h_y_gpu, (size_t)M * D);
    int ok = (diff < 1e-5f && diff_f < 1e-5f);
    fprintf(stderr, "  [3/20] ink_loop_ctrl (+apply_fast, rank=%d, M=%d): err=%.2e fast_err=%.2e %s\n", rank, M, diff, diff_f, ok ? "PASS" : "FAIL");
    if (!ok) fails++;
    free(h_msg); free(h_wd); free(h_wg); free(h_wf);
    cuMemFree(d_x); cuMemFree(d_msg); cuMemFree(d_cat); cuMemFree(d_gate); cuMemFree(d_wd); cuMemFree(d_wg); cuMemFree(d_wf); cuMemFree(d_out); cuMemFree(d_outf);
  }

  // 4. Unified Multi-Token Linear GEMV (Q8_ROW exact FP32)
  {
    int N = 256, K = 2304, fmt = INK_F_Q8ROW;
    size_t wb = (size_t)N * 4 + (size_t)N * K;
    uint8_t* h_W = (uint8_t*)ink_sc_alloc(wb);
    int8_t* q8 = (int8_t*)(h_W + (size_t)N * 4);
    for (int r = 0; r < N; r++) {
      float sf = 0.004f * (1.0f + 0.1f * (float)(r & 7));
      memcpy(h_W + (size_t)r * 4, &sf, 4);
      for (int k = 0; k < K; k++) q8[(size_t)r * K + k] = (int8_t)(((r * 31 + k * 17) % 241) - 120);
    }
    float* yc = (float*)ink_sc_alloc((size_t)M * N * 4);
    float* yg = (float*)ink_sc_alloc((size_t)M * N * 4);
    ink_cpu_linear_m(h_W, fmt, N, N, K, h_x, yc, M);
    CUdeviceptr d_W = ink_dalloc(wb), d_X = ink_dalloc((size_t)M * K * 4), d_Y = ink_dalloc((size_t)M * N * 4);
    cuMemcpyHtoD(d_W, h_W, wb); cuMemcpyHtoD(d_X, h_x, (size_t)M * K * 4);
    int m_a = M;
    void* args[] = { &d_W, &fmt, &N, &N, &K, &d_X, &d_Y, &m_a };
    cuLaunchKernel(ic.fn_linear_m, (unsigned)((N + 3) / 4), 1, 1, 128, 1, 1, 0, ic.stream, args, NULL);
    cuStreamSynchronize(ic.stream);
    cuMemcpyDtoH(yg, d_Y, (size_t)M * N * 4);
    float diff = ink_max_abs_diff(yc, yg, (size_t)M * N);
    fprintf(stderr, "  [4/20] ink_linear_m (Q8_ROW LDG128, N=%d, K=%d, M=%d): max_abs_err=%.2e %s\n", N, K, M, diff, diff < 1e-4f ? "PASS" : "FAIL");
    if (diff >= 1e-4f) fails++;
    free(h_W); free(yc); free(yg); cuMemFree(d_W); cuMemFree(d_X); cuMemFree(d_Y);
  }

  // 5. Fused Post-QKV (+ Inline RelPos!) + Zero-Sync Split-K Flash-GQA
  {
    int kv_cap = 32, is_swa = 0, pos0 = 0, q_sc_n = 128, r_sc_n = 16;
    float* q_c = (float*)ink_sc_alloc((size_t)M * 24 * 128 * 4);
    float* q_g = (float*)ink_sc_alloc((size_t)M * 24 * 128 * 4);
    float* k_r = (float*)ink_sc_alloc((size_t)M * 1024 * 4);
    float* v_r = (float*)ink_sc_alloc((size_t)M * 1024 * 4);
    float* sw_k = (float*)ink_sc_alloc(1024 * 4 * 4);
    float* sw_v = (float*)ink_sc_alloc(1024 * 4 * 4);
    float* k_dyn = (float*)ink_sc_alloc((size_t)M * 32 * 4);
    float* v_dyn = (float*)ink_sc_alloc((size_t)M * 32 * 4);
    float* hk_c = (float*)ink_sc_calloc(3 * 1024, 4);
    float* hv_c = (float*)ink_sc_calloc(3 * 1024, 4);
    float* r_c = (float*)ink_sc_alloc((size_t)M * 24 * 16 * 4);
    float* r_g = (float*)ink_sc_alloc((size_t)M * 24 * 16 * 4);
    float* q_sc = (float*)ink_sc_alloc(128 * 4);
    float* r_sc = (float*)ink_sc_alloc(16 * 4);
    float* rel_p = (float*)ink_sc_alloc(16 * 1024 * 4);
    float* sinks = (float*)ink_sc_alloc((size_t)M * 24 * 4);
    float* gate = (float*)ink_sc_alloc((size_t)M * 24 * 128 * 4);
    uint16_t* kvk_c = (uint16_t*)ink_sc_calloc((size_t)kv_cap * 1024, 2);
    uint16_t* kvv_c = (uint16_t*)ink_sc_calloc((size_t)kv_cap * 1024, 2);
    float* out_c = (float*)ink_sc_alloc((size_t)M * 24 * 128 * 4);
    float* out_g = (float*)ink_sc_alloc((size_t)M * 24 * 128 * 4);
    float* out_sk = (float*)ink_sc_alloc((size_t)M * 24 * 128 * 4);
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
    fprintf(stderr, "  [5/20] ink_post_qkv(+rel) + flash_gqa & splitk (24:8, M=%d): err=%.2e splitk_err=%.2e %s\n",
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
    float* sw = (float*)ink_sc_alloc((size_t)D * 4 * 4);
    float* h_c = (float*)ink_sc_calloc((size_t)3 * D, 4);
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
    fprintf(stderr, "  [6/20] ink_sconv4_seq (M=%d, C=%d, add_res=1): max_abs_err=%.2e %s\n", M, D, diff, diff < 1e-5f ? "PASS" : "FAIL");
    if (diff >= 1e-5f) fails++;
    free(sw); free(h_c); cuMemFree(dx); cuMemFree(dsw); cuMemFree(dh); cuMemFree(dd);
  }

  // 7. MoE Router (Coalesced Top-8/128) + SiTU(4,25) Gate+Up + Down Reduce (SF4 + MX8!)
  {
    float* rw = (float*)ink_sc_alloc(128 * D * 4);
    float* rb = (float*)ink_sc_alloc(128 * 4);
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
    cuLaunchKernel(ic.fn_moe_route_part, 128, (unsigned)M, 1, 192, 1, 1, 0, ic.stream, arp, NULL);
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
    // Also verify single-launch M=1 fused router (ink_moe_route_m1_fused)!
    CUdeviceptr drsync = ink_dalloc(4); cuMemsetD8(drsync, 0, 4);
    cuMemsetD8(didx, 0, 8 * 4); cuMemsetD8(dwt, 0, 8 * 4);
    void* arf[] = { &dx, &drw, &drb, &drsc_buf, &didx, &dwt, &drsync, &rsc, &d_a };
    cuLaunchKernel(ic.fn_moe_route_m1_fused, 128, 1, 1, 192, 1, 1, 0, ic.stream, arf, NULL);
    cuStreamSynchronize(ic.stream);
    int32_t idx_f[8]; float wt_f[8];
    cuMemcpyDtoH(idx_f, didx, sizeof idx_f); cuMemcpyDtoH(wt_f, dwt, sizeof wt_f);
    idx_eq = idx_eq && (memcmp(idx_c, idx_f, sizeof idx_f) == 0);
    float wdiff3 = ink_max_abs_diff(wt_c, wt_f, 8);
    if (wdiff3 > wdiff) wdiff = wdiff3;
    cuMemFree(drsync);
    cuMemFree(drsc_buf);

    size_t sf4_gu_b = 16 + (size_t)2304 * 1152 + (size_t)2304 * 144;
    size_t sf4_dn_b = (size_t)2304 * 576 + (size_t)2304 * 72;
    size_t sf4_tot = sf4_gu_b + sf4_dn_b;
    uint8_t* h_sf4 = (uint8_t*)ink_sc_calloc(sf4_tot, 1);
    float hdr[4] = { 0.05f, 1.0f, 0.04f, 1.0f };
    memcpy(h_sf4, hdr, 16);
    for (size_t i = 16; i < sf4_tot; i++) h_sf4[i] = (uint8_t)((i * 73 + 19) & 0x37);
    size_t mx8_gu_b = (size_t)2304 * 2304 + (size_t)2304 * 72;
    size_t mx8_dn_b = (size_t)2304 * 1152 + (size_t)2304 * 36;
    size_t mx8_tot = mx8_gu_b + mx8_dn_b;
    uint8_t* h_mx8 = (uint8_t*)ink_sc_calloc(mx8_tot, 1);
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
    // Also test Roofline specialized ink_moe_gu_mx8_sf4 (fused Q8_1) + ink_moe_dn_mx8_sf4!
    int m8 = M * 8;
    void* aqx[] = { &dx, &dxq, &m_a, &d_a };
    cuLaunchKernel(ic.fn_quantize_q8_1, (unsigned)((M * 72 + 7) / 8), 1, 1, 256, 1, 1, 0, ic.stream, aqx, NULL);
    void* agu_sp[] = { &dexps, &didx, &dx, &dxq, &dact, &dactq, &m_a };
    cuLaunchKernel(ic.fn_moe_gu_mx8_sf4, 36, (unsigned)m8, 1, 256, 1, 1, 0, ic.stream, agu_sp, NULL);
    void* adn_sp[] = { &dexps, &didx, &dwt, &dact, &dactq, &dout_dp, &m_a, &nul, &nul, &nul };
    cuLaunchKernel(ic.fn_moe_dn_mx8_sf4, 288, (unsigned)M, 1, 256, 1, 1, 0, ic.stream, adn_sp, NULL);
    cuStreamSynchronize(ic.stream);
    float* h_y_dp = (float*)ink_sc_alloc((size_t)M * D * 4);
    cuMemcpyDtoH(h_y_gpu, dout, (size_t)M * D * 4);
    cuMemcpyDtoH(h_y_dp, dout_dp, (size_t)M * D * 4);
    float mdiff = ink_max_abs_diff(h_y_cpu, h_y_gpu, (size_t)M * D);
    float dp_cos = ink_cosine_sim(h_y_cpu, h_y_dp, (size_t)M * D);
    int ok7 = (idx_eq && wdiff < 1e-5f && mdiff < 1e-3f && dp_cos > 0.998f);
    fprintf(stderr, "  [7/20] ink_moe (EF128+mx8_sf4 fused Q8_1, M=%d): idx_eq=%d w_err=%.2e fp32_err=%.2e fused_cos=%.6f %s\n",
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
    uint16_t* h_W = (uint16_t*)ink_sc_alloc((size_t)V * D * 2);
    for (int i = 0; i < V * D; i++) {
      float f = 0.08f * sinf((float)(i + 11) * 0.0137f);
      uint32_t u; memcpy(&u, &f, 4); h_W[i] = (uint16_t)(u >> 16);
    }
    float* lg_c = (float*)ink_sc_alloc((size_t)V * 4);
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
    fprintf(stderr, "  [8/20] ink_bf16_screen (ON-GPU pass1+pass2+merge, V=%d): argmax=%d==%d val=%.5f==%.5f %s\n",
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
    fprintf(stderr, "  [9/20] ink_cuda_graph (zero-update d_pos x5): bit_exact=%d d_pos=%d %s\n", ok, pos_end, ok ? "PASS" : "FAIL");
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
      uint8_t* hW = (uint8_t*)ink_sc_alloc(wb);
      if (f == INK_F_Q8ROW) {
        float sf = 0.005f; int8_t* q = (int8_t*)(hW + (size_t)N * 4);
        for (int r = 0; r < N; r++) { memcpy(hW + (size_t)r * 4, &sf, 4); for (int k = 0; k < K; k++) q[(size_t)r * K + k] = (int8_t)(((r * 19 + k * 7) % 199) - 99); }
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
    fprintf(stderr, "  [10/20] ink_rms_norm_q8 + DP4A linear (S5/S6/S8/Q8_ROW): rn_err=%.2e min_cos=%.6f %s\n", rn_err, worst_cos, ok ? "PASS" : "FAIL");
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
      hw[i] = (uint8_t*)ink_sc_alloc(nb);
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
    fprintf(stderr, "  [11/20] ink_qkvrg_s_fused (6-way S5_K DP4A): min_cos=%.6f %s\n", min_cos, min_cos > 0.9995f ? "PASS" : "FAIL");
    if (min_cos <= 0.9995f) fails++;
  }

  // 12. Tiled Flash-GQA Prefill (M=32, causal + RelPos + Sink + gate vs CPU)
  {
    int Mp = 32, kv_cap = 64, is_swa = 0, pos0 = 0;
    float* qp = (float*)ink_sc_alloc((size_t)Mp * 24 * 128 * 4);
    float* kr = (float*)ink_sc_alloc((size_t)Mp * 1024 * 4);
    float* vr = (float*)ink_sc_alloc((size_t)Mp * 1024 * 4);
    float* swk = (float*)ink_sc_calloc(4096, 4), *swv = (float*)ink_sc_calloc(4096, 4);
    float* hkc = (float*)ink_sc_calloc(3072, 4), *hvc = (float*)ink_sc_calloc(3072, 4);
    float* rp = (float*)ink_sc_alloc((size_t)Mp * 24 * 16 * 4);
    float* relp = (float*)ink_sc_alloc(16 * 1024 * 4);
    float* sinks = (float*)ink_sc_alloc((size_t)Mp * 24 * 4);
    float* gate = (float*)ink_sc_alloc((size_t)Mp * 24 * 128 * 4);
    uint16_t* kvk = (uint16_t*)ink_sc_calloc((size_t)kv_cap * 1024, 2);
    uint16_t* kvv = (uint16_t*)ink_sc_calloc((size_t)kv_cap * 1024, 2);
    float* out_c = (float*)ink_sc_alloc((size_t)Mp * 24 * 128 * 4);
    float* out_g = (float*)ink_sc_alloc((size_t)Mp * 24 * 128 * 4);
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
    // Regression check for non-multiple-of-16 M=14 (P0-1: M in 9..15 prefill path!)
    int Mp14 = 14;
    void* art14[] = { &dr, &drelp, &drelt, &Mp14 };
    void* afp14[] = { &dq, &drelt, &dsink, &dgate, &dkvk, &dkvv, &kv_cap, &is_swa, &pos0, &dout, &Mp14 };
    cuLaunchKernel(ic.fn_rel_table, 24, (unsigned)Mp14, 1, 256, 1, 1, 0, ic.stream, art14, NULL);
    cuLaunchKernel(ic.fn_flash_gqa_prefill, 24, (unsigned)((Mp14 + 15) / 16), 1, 128, 1, 1, 0, ic.stream, afp14, NULL);
    cuStreamSynchronize(ic.stream);
    cuMemcpyDtoH(out_g, dout, (size_t)Mp14 * 24 * 128 * 4);
    float diff14 = ink_max_abs_diff(out_c, out_g, (size_t)Mp14 * 24 * 128);
    int ok12 = (diff < 1e-5f && diff14 < 1e-5f);
    fprintf(stderr, "  [12/20] ink_flash_gqa_prefill (tiled M=%d & M=%d): err32=%.2e err14=%.2e %s\n", Mp, Mp14, diff, diff14, ok12 ? "PASS" : "FAIL");
    if (!ok12) fails++;
    free(qp); free(kr); free(vr); free(swk); free(swv); free(hkc); free(hvc); free(rp); free(relp);
    free(sinks); free(gate); free(kvk); free(kvv); free(out_c); free(out_g);
    cuMemFree(dq); cuMemFree(dr); cuMemFree(drelp); cuMemFree(drelt); cuMemFree(dsink); cuMemFree(dgate);
    cuMemFree(dkvk); cuMemFree(dkvv); cuMemFree(dout);
  }

  // 13. Paired-2-Row S6_K MoE (Decode DP4A + sk_hi Fused Q8_1 + Grouped Batched Prefill M=16 vs CPU!)
  {
    int Mb = 16, sb = ink_cpu_sk_sb(INK_F_S6);
    size_t gu_b = 1152 * 2 + (size_t)2304 * 9 * sb;
    size_t dn_b = (size_t)1152 * 9 * sb;
    size_t tot = gu_b + dn_b;
    uint8_t* h_sk = (uint8_t*)ink_sc_alloc(tot);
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
    float* xb = (float*)ink_sc_alloc((size_t)Mb * D * 4);
    float* yc = (float*)ink_sc_alloc((size_t)Mb * D * 4);
    float* yg_dec = (float*)ink_sc_alloc((size_t)Mb * D * 4);
    float* yg_bat = (float*)ink_sc_alloc((size_t)Mb * D * 4);
    int32_t tidx[16 * 8] = {0}; float tw[16 * 8] = {0};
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
    int d_a = D, m8 = Mb * 8;
    void* aqx[] = { &dx, &dxq, &Mb, &d_a };
    cuLaunchKernel(ic.fn_quantize_q8_1, (unsigned)((Mb * 72 + 7) / 8), 1, 1, 256, 1, 1, 0, ic.stream, aqx, NULL);
    CUdeviceptr dout0 = ink_dalloc((size_t)Mb * D * 4);
    void* agu0[] = { &dexps, &didx, &dx, &nul, &dact, &Mb };
    void* adn0[] = { &dexps, &didx, &dwt, &dact, &nul, &dout0, &Mb, &nul, &nul, &nul };
    cuLaunchKernel(ic.fn_moe_gu_situ, 1152 / 8, (unsigned)m8, 1, 128, 1, 1, 0, ic.stream, agu0, NULL);
    cuLaunchKernel(ic.fn_moe_dn_reduce, 2304 / 4, (unsigned)Mb, 1, 128, 1, 1, 0, ic.stream, adn0, NULL);
    // Roofline specialized ink_moe_gu_sk_hi (fused Q8_1) + ink_moe_dn_sk_hi (8-exp parallel)!
    void* agu[] = { &dexps, &didx, &dxq, &nul, &dactq, &Mb };
    cuLaunchKernel(ic.fn_moe_gu_sk_hi, 36, (unsigned)m8, 1, 128, 1, 1, 0, ic.stream, agu, NULL);
    void* adn[] = { &dexps, &didx, &dwt, &dactq, &dout1, &Mb, &nul, &nul, &nul };
    cuLaunchKernel(ic.fn_moe_dn_sk_hi, 288, (unsigned)Mb, 1, 128, 1, 1, 0, ic.stream, adn, NULL);
    // Grouped Batched Prefill path
    void* abk[] = { &didx, &deoff, &dsl, &dte, &dtb, &dtc, &dnt, &Mb };
    cuLaunchKernel(ic.fn_moe_bucket_m, 1, 1, 1, 256, 1, 1, 0, ic.stream, abk, NULL);
    int max_tiles = (m8 < 128 + (m8 >> 4)) ? m8 : (128 + (m8 >> 4));
    void* agub[] = { &dexps, &dsl, &dte, &dtb, &dtc, &dnt, &dx, &dxq, &dact };
    cuLaunchKernel(ic.fn_moe_gu_situ_batched, 1152 / 32, (unsigned)max_tiles, 1, 128, 1, 1, 0, ic.stream, agub, NULL);
    void* adnb[] = { &dexps, &dsl, &dte, &dtb, &dtc, &dnt, &dwt, &dact, &nul, &dout2 };
    cuLaunchKernel(ic.fn_moe_dn_batched, 2304 / 64, (unsigned)max_tiles, 1, 128, 1, 1, 0, ic.stream, adnb, NULL);
    cuStreamSynchronize(ic.stream);
    float* yg_ex = (float*)ink_sc_alloc((size_t)Mb * D * 4);
    cuMemcpyDtoH(yg_ex, dout0, (size_t)Mb * D * 4);
    cuMemcpyDtoH(yg_dec, dout1, (size_t)Mb * D * 4);
    cuMemcpyDtoH(yg_bat, dout2, (size_t)Mb * D * 4);
    float c0 = ink_cosine_sim(yc, yg_ex, (size_t)Mb * D);
    float c1 = ink_cosine_sim(yc, yg_dec, (size_t)Mb * D);
    float c2 = ink_cosine_sim(yc, yg_bat, (size_t)Mb * D);
    float c12 = ink_cosine_sim(yg_dec, yg_bat, (size_t)Mb * D);
    int ok = (c0 > 0.99999f && c1 > 0.998f && c2 > 0.9995f && c12 > 0.998f);
    fprintf(stderr, "  [13/20] ink_moe paired2 S6_K (+sk_hi fused Q8_1, M=%d): exact=%.6f sk_hi=%.6f tc_bat=%.6f %s\n", Mb, c0, c1, c2, ok ? "PASS" : "FAIL");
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
    float* xt = (float*)ink_sc_alloc((size_t)Mt * Kt * 4);
    for (int i = 0; i < Mt * Kt; i++) xt[i] = 0.25f * sinf((float)(i + 1) * 0.011f);
    CUdeviceptr dX = ink_dalloc((size_t)Mt * Kt * 4), dXq = ink_dalloc((size_t)Mt * (Kt / 32) * INK_Q8_1_BYTES), dY = ink_dalloc((size_t)Mt * Nt * 4);
    cuMemcpyHtoD(dX, xt, (size_t)Mt * Kt * 4);
    void* aq8[] = { &dX, &dXq, &Mt, &Kt };
    cuLaunchKernel(ic.fn_quantize_q8_1, (unsigned)((Mt * 72 + 7) / 8), 1, 1, 256, 1, 1, 0, ic.stream, aq8, NULL);
    float* yc = (float*)ink_sc_alloc((size_t)Mt * Nt * 4), *yg = (float*)ink_sc_alloc((size_t)Mt * Nt * 4);
    float c_bf16 = 0, c_q8 = 0, c_s5 = 0, c_q8_dp4a = 0;

    {
      uint16_t* hW = (uint16_t*)ink_sc_alloc((size_t)Nt * Kt * 2);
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
    {
      size_t wb = (size_t)Nt * 4 + (size_t)Nt * Kt;
      uint8_t* hW = (uint8_t*)ink_sc_alloc(wb);
      float sf = 0.005f; int8_t* q = (int8_t*)(hW + (size_t)Nt * 4);
      for (int r = 0; r < Nt; r++) { memcpy(hW + (size_t)r * 4, &sf, 4); for (int k = 0; k < Kt; k++) q[(size_t)r * Kt + k] = (int8_t)(((r * 23 + k * 13) % 211) - 105); }
      ink_cpu_linear_m(hW, INK_F_Q8ROW, Nt, Nt, Kt, xt, yc, Mt);
      CUdeviceptr dW = ink_dalloc(wb), dYref = ink_dalloc((size_t)Mt * Nt * 4), nul = 0;
      cuMemcpyHtoD(dW, hW, wb);
      void* a[] = { &dW, &Nt, &dXq, &dY, &Mt, &Nt, &Kt };
      cuLaunchKernel(ic.fn_gemm_q8row_imma, (unsigned)((Nt + 63) / 64), (unsigned)((Mt + 63) / 64), 1, 128, 1, 1, 0, ic.stream, a, NULL);
      int f_q8 = INK_F_Q8ROW;
      void* ar[] = { &dW, &f_q8, &Nt, &Nt, &Kt, &dX, &dXq, &dYref, &Mt, &nul, &nul, &nul };
      cuLaunchKernel(ic.fn_linear_q8_m, (unsigned)((Nt + 3) / 4), (unsigned)Mt, 1, 128, 1, 1, 0, ic.stream, ar, NULL);
      cuStreamSynchronize(ic.stream);
      float* yref = (float*)ink_sc_alloc((size_t)Mt * Nt * 4);
      cuMemcpyDtoH(yg, dY, (size_t)Mt * Nt * 4);
      cuMemcpyDtoH(yref, dYref, (size_t)Mt * Nt * 4);
      c_q8 = ink_cosine_sim(yc, yg, (size_t)Mt * Nt);
      c_q8_dp4a = ink_cosine_sim(yref, yg, (size_t)Mt * Nt);
      free(yref); free(hW); cuMemFree(dW); cuMemFree(dYref);
    }
    {
      int fmt = INK_F_S5, sb = ink_cpu_sk_sb(fmt);
      size_t wb = (size_t)Nt * 9 * sb;
      uint8_t* hW = (uint8_t*)ink_sc_alloc(wb);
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
    fprintf(stderr, "  [14/20] Ampere TC GEMMs (M=%d, N=%d, K=%d): bf16=%.6f q8=%.6f(==dp4a:%.6f) s5=%.6f %s\n",
      Mt, Nt, Kt, c_bf16, c_q8, c_q8_dp4a, c_s5, ok ? "PASS" : "FAIL");
    if (!ok) fails++;
    free(xt); free(yc); free(yg); cuMemFree(dX); cuMemFree(dXq); cuMemFree(dY);
  }

  // 15. Fused Unembed + Softcap(30) Partial Argmax + Merge (Q8_ROW DP4A)
  {
    int V = 4096, fmt = INK_F_Q8ROW, nparts = 64, roff = 0, one = 1, d_a = D;
    float cap = 30.0f;
    size_t wb = (size_t)V * 4 + (size_t)V * D;
    uint8_t* hW = (uint8_t*)ink_sc_alloc(wb);
    float sf = 0.004f; int8_t* q = (int8_t*)(hW + (size_t)V * 4);
    for (int r = 0; r < V; r++) {
      memcpy(hW + (size_t)r * 4, &sf, 4);
      for (int k = 0; k < D; k++) q[(size_t)r * D + k] = (int8_t)(((r * 41 + k * 13) % 239) - 119);
    }
    float* lg = (float*)ink_sc_alloc((size_t)V * 4);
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
    fprintf(stderr, "  [15/20] ink_unembed_argmax_part+merge (Q8_ROW DP4A, V=%d): argmax=%d==%d %s\n",
      V, bi_g, bi_c, ok ? "PASS" : "FAIL");
    if (!ok) fails++;
    free(hW); free(lg); cuMemFree(dW); cuMemFree(dX); cuMemFree(dXq); cuMemFree(dpv); cuMemFree(dpi); cuMemFree(did); cuMemFree(dval);
  }

  // 16. Roofline SQ-10 S2_K + S3_K Mixed MoE (ink_moe_gu_s23_sf4 + ink_moe_dn_s23_sf4, 4-lane fused Q8_1!)
  {
    int sb2 = ink_cpu_sk_sb(INK_F_S2), sb3 = ink_cpu_sk_sb(INK_F_S3);
    size_t gu2 = 1152 * 2 + (size_t)2304 * 9 * sb2, dn2 = (size_t)1152 * 9 * sb2;
    size_t gu3 = 1152 * 2 + (size_t)2304 * 9 * sb3, dn3 = (size_t)1152 * 9 * sb3;
    uint8_t* h_e2 = (uint8_t*)ink_sc_alloc(gu2 + dn2);
    uint8_t* h_e3 = (uint8_t*)ink_sc_alloc(gu3 + dn3);
    uint16_t one_h = ink_cpu_f2h(1.0f);
    for (int j = 0; j < 1152; j++) { memcpy(h_e2 + 2 * j, &one_h, 2); memcpy(h_e3 + 2 * j, &one_h, 2); }
    for (size_t s = 0; s < (size_t)2304 * 9; s++) {
      uint8_t* b2 = h_e2 + 1152 * 2 + s * sb2;
      uint8_t* b3 = h_e3 + 1152 * 2 + s * sb3;
      uint16_t dh = ink_cpu_f2h(0.03f);
      memcpy(b2, &dh, 2); memcpy(b3, &dh, 2);
      for (int g = 0; g < 4; g++) { b2[2 + g] = 180; b3[2 + g] = 170; }
      for (int b = 6; b < sb2; b++) b2[b] = (uint8_t)((s * 29 + b * 43 + 7) & 0xff);
      for (int b = 6; b < sb3; b++) b3[b] = (uint8_t)((s * 31 + b * 37 + 11) & 0xff);
    }
    for (size_t s = 0; s < (size_t)1152 * 9; s++) {
      uint8_t* b2 = h_e2 + gu2 + s * sb2;
      uint8_t* b3 = h_e3 + gu3 + s * sb3;
      uint16_t dh = ink_cpu_f2h(0.03f);
      memcpy(b2, &dh, 2); memcpy(b3, &dh, 2);
      for (int g = 0; g < 4; g++) { b2[2 + g] = 160; b3[2 + g] = 190; }
      for (int b = 6; b < sb2; b++) b2[b] = (uint8_t)((s * 17 + b * 53 + 3) & 0xff);
      for (int b = 6; b < sb3; b++) b3[b] = (uint8_t)((s * 19 + b * 47 + 5) & 0xff);
    }
    int32_t tidx[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };
    float tw[8] = { 1.1f, 0.9f, 1.0f, 1.2f, 0.8f, 1.05f, 0.95f, 1.0f };
    CUdeviceptr de2 = ink_dalloc(gu2 + dn2), de3 = ink_dalloc(gu3 + dn3);
    cuMemcpyHtoD(de2, h_e2, gu2 + dn2); cuMemcpyHtoD(de3, h_e3, gu3 + dn3);
    InkCpuExp cexps[128]; InkExpDevHost dexps_h[128];
    for (int e = 0; e < 128; e++) {
      if ((e & 1) == 0) {
        cexps[e] = (InkCpuExp){ h_e2, (uint32_t)gu2, INK_F_S2, INK_F_S2 };
        dexps_h[e] = (InkExpDevHost){ (uint64_t)de2, (uint32_t)gu2, INK_F_S2, INK_F_S2, 0 };
      } else {
        cexps[e] = (InkCpuExp){ h_e3, (uint32_t)gu3, INK_F_S3, INK_F_S3 };
        dexps_h[e] = (InkExpDevHost){ (uint64_t)de3, (uint32_t)gu3, INK_F_S3, INK_F_S3, 0 };
      }
    }
    ink_cpu_moe_exec(cexps, tidx, tw, h_x, h_y_cpu, 1);
    CUdeviceptr dexps = ink_dalloc(sizeof dexps_h), dx = ink_dalloc((size_t)D * 4), dxq = ink_dalloc(72 * INK_Q8_1_BYTES);
    CUdeviceptr didx = ink_dalloc(sizeof tidx), dwt = ink_dalloc(sizeof tw);
    CUdeviceptr dactq = ink_dalloc(8 * 36 * INK_Q8_1_BYTES), dout = ink_dalloc((size_t)D * 4), nul = 0;
    cuMemcpyHtoD(dexps, dexps_h, sizeof dexps_h); cuMemcpyHtoD(dx, h_x, (size_t)D * 4);
    cuMemcpyHtoD(didx, tidx, sizeof tidx); cuMemcpyHtoD(dwt, tw, sizeof tw);
    int one = 1, d_a = D;
    void* aqx[] = { &dx, &dxq, &one, &d_a };
    cuLaunchKernel(ic.fn_quantize_q8_1, 9, 1, 1, 256, 1, 1, 0, ic.stream, aqx, NULL);
    void* agu[] = { &dexps, &didx, &dxq, &nul, &dactq, &one };
    cuLaunchKernel(ic.fn_moe_gu_s23_sf4, 36, 8, 1, 256, 1, 1, 0, ic.stream, agu, NULL);
    void* adn[] = { &dexps, &didx, &dwt, &dactq, &dout, &one, &nul, &nul, &nul };
    cuLaunchKernel(ic.fn_moe_dn_s23_sf4, 288, 1, 1, 256, 1, 1, 0, ic.stream, adn, NULL);
    cuStreamSynchronize(ic.stream);
    cuMemcpyDtoH(h_y_gpu, dout, (size_t)D * 4);
    float c = ink_cosine_sim(h_y_cpu, h_y_gpu, (size_t)D);
    int ok = (c > 0.9985f);
    fprintf(stderr, "  [16/20] ink_moe_s23_sf4 (SQ-10 S2_K+S3_K PRMT+LOP3+DP4A fused Q8_1): cos=%.6f %s\n", c, ok ? "PASS" : "FAIL");
    if (!ok) fails++;
    free(h_e2); free(h_e3); cuMemFree(de2); cuMemFree(de3); cuMemFree(dexps);
    cuMemFree(dx); cuMemFree(dxq); cuMemFree(didx); cuMemFree(dwt); cuMemFree(dactq); cuMemFree(dout);
  }

  // 17. Mega-Fused 8-Way Multi-Format Multi-Input 16-Lane GEMV (ink_proj_mega_m1: Q8_ROW + BF16 + F32!)
  {
    int K = 2304, n0 = 128, n1 = 64, n2 = 32;
    size_t b0 = (size_t)n0 * 4 + (size_t)n0 * K, b1 = (size_t)n1 * K * 2, b2 = (size_t)n2 * K * 4;
    uint8_t* w0 = (uint8_t*)ink_sc_alloc(b0); uint16_t* w1 = (uint16_t*)ink_sc_alloc(b1); float* w2 = (float*)ink_sc_alloc(b2);
    float sf0 = 0.004f; int8_t* q0 = (int8_t*)(w0 + (size_t)n0 * 4);
    for (int r = 0; r < n0; r++) { memcpy(w0 + (size_t)r * 4, &sf0, 4); for (int k = 0; k < K; k++) q0[(size_t)r * K + k] = (int8_t)(((r * 17 + k * 23) % 199) - 99); }
    for (int i = 0; i < n1 * K; i++) { float f = 0.07f * sinf((float)(i + 5) * 0.013f); uint32_t u; memcpy(&u, &f, 4); w1[i] = (uint16_t)(u >> 16); }
    for (int i = 0; i < n2 * K; i++) w2[i] = 0.03f * cosf((float)(i + 2) * 0.019f);
    CUdeviceptr dw0 = ink_dalloc(b0), dw1 = ink_dalloc(b1), dw2 = ink_dalloc(b2);
    CUdeviceptr dy0 = ink_dalloc((size_t)n0 * 4), dy1 = ink_dalloc((size_t)n1 * 4), dy2 = ink_dalloc((size_t)n2 * 4);
    CUdeviceptr dx0 = ink_dalloc((size_t)K * 4), dx1 = ink_dalloc((size_t)K * 4), dxq0 = ink_dalloc(72 * INK_Q8_1_BYTES);
    cuMemcpyHtoD(dw0, w0, b0); cuMemcpyHtoD(dw1, w1, b1); cuMemcpyHtoD(dw2, w2, b2);
    cuMemcpyHtoD(dx0, h_x, (size_t)K * 4); cuMemcpyHtoD(dx1, h_x + K, (size_t)K * 4);
    int one = 1;
    void* aq8[] = { &dx0, &dxq0, &one, &K };
    cuLaunchKernel(ic.fn_quantize_q8_1, 9, 1, 1, 256, 1, 1, 0, ic.stream, aq8, NULL);
    InkProj8Host p8; memset(&p8, 0, sizeof p8); p8.n_proj = 3; p8.total_rows = n0 + n1 + n2;
    p8.d[0] = (InkProjExtHost){ (uint64_t)dw0, (uint64_t)dy0, (uint64_t)dx0, (uint64_t)dxq0, n0, n0, 0,       INK_F_Q8ROW };
    p8.d[1] = (InkProjExtHost){ (uint64_t)dw1, (uint64_t)dy1, (uint64_t)dx1, 0,              n1, n1, n0,      INK_F_BF16 };
    p8.d[2] = (InkProjExtHost){ (uint64_t)dw2, (uint64_t)dy2, (uint64_t)dx1, 0,              n2, n2, n0 + n1, INK_F_F32 };
    void* am[] = { &p8, &K };
    cuLaunchKernel(ic.fn_proj_mega_m1, (unsigned)((p8.total_rows + 15) / 16), 1, 1, 128, 1, 1, 0, ic.stream, am, NULL);
    cuStreamSynchronize(ic.stream);
    float yc0[128], yg0[128], yc1[64], yg1[64], yc2[32], yg2[32];
    ink_cpu_linear_m(w0, INK_F_Q8ROW, n0, n0, K, h_x, yc0, 1);
    ink_cpu_linear_m((const uint8_t*)w1, INK_F_BF16, n1, n1, K, h_x + K, yc1, 1);
    ink_cpu_linear_m((const uint8_t*)w2, INK_F_F32, n2, n2, K, h_x + K, yc2, 1);
    cuMemcpyDtoH(yg0, dy0, sizeof yg0); cuMemcpyDtoH(yg1, dy1, sizeof yg1); cuMemcpyDtoH(yg2, dy2, sizeof yg2);
    float c0 = ink_cosine_sim(yc0, yg0, (size_t)n0), e1 = ink_max_abs_diff(yc1, yg1, (size_t)n1), e2 = ink_max_abs_diff(yc2, yg2, (size_t)n2);
    // Also verify dedicated 3.45KB-smem Q8_ROW+F32 ink_proj_mega_q8_m1!
    InkProj8Host pq8; memset(&pq8, 0, sizeof pq8); pq8.n_proj = 2; pq8.total_rows = n0 + n2;
    pq8.d[0] = (InkProjExtHost){ (uint64_t)dw0, (uint64_t)dy0, (uint64_t)dx0, (uint64_t)dxq0, n0, n0, 0,  INK_F_Q8ROW };
    pq8.d[1] = (InkProjExtHost){ (uint64_t)dw2, (uint64_t)dy2, (uint64_t)dx1, 0,              n2, n2, n0, INK_F_F32 };
    void* amq[] = { &pq8, &K };
    cuLaunchKernel(ic.fn_proj_mega_q8_m1, (unsigned)((pq8.total_rows + 15) / 16), 1, 1, 128, 1, 1, 0, ic.stream, amq, NULL);
    cuStreamSynchronize(ic.stream);
    cuMemcpyDtoH(yg0, dy0, sizeof yg0); cuMemcpyDtoH(yg2, dy2, sizeof yg2);
    float cq0 = ink_cosine_sim(yc0, yg0, (size_t)n0), eq2 = ink_max_abs_diff(yc2, yg2, (size_t)n2);
    int ok = (c0 > 0.998f && e1 < 1e-4f && e2 < 1e-4f && cq0 > 0.998f && eq2 < 1e-4f);
    fprintf(stderr, "  [17/20] ink_proj_mega_m1+q8 (Q8+BF16+F32): q8=%.6f q8_fast=%.6f bf16=%.2e f32=%.2e %s\n", c0, cq0, e1, eq2, ok ? "PASS" : "FAIL");
    if (!ok) fails++;
    free(w0); free(w1); free(w2);
    cuMemFree(dw0); cuMemFree(dw1); cuMemFree(dw2); cuMemFree(dy0); cuMemFree(dy1); cuMemFree(dy2);
    cuMemFree(dx0); cuMemFree(dx1); cuMemFree(dxq0);
  }

  // 18. Universal Exact INT4-g32 Cauchy-Schwarz Screened Unembed + 8-lane S6_K Unembed (odd V=4099!)
  {
    int V = 4099, d_a = D, nparts = 64, one = 1, zero_off = 0;
    float cap = 30.0f;
    // Test on S6_K (SQ-10 unembed format!)
    int fmt = INK_F_S6, sb = ink_cpu_sk_sb(fmt);
    size_t wb = (size_t)V * 9 * sb;
    uint8_t* hW = (uint8_t*)ink_sc_alloc(wb);
    for (int r = 0; r < V; r++) {
      for (int s = 0; s < 9; s++) {
        uint8_t* blk = hW + ((size_t)r * 9 + s) * sb;
        uint16_t dh = ink_cpu_f2h(0.02f * (1.0f + 0.3f * (float)(r == 1337)));
        memcpy(blk, &dh, 2);
        for (int g = 0; g < 4; g++) blk[2 + g] = (uint8_t)(120 + ((r + s + g) & 63));
        for (int b = 6; b < sb; b++) blk[b] = (uint8_t)((r * 41 + s * 17 + b * 23) & 0xff);
      }
    }
    float* lg_c = (float*)ink_sc_alloc((size_t)V * 4);
    ink_cpu_linear_m(hW, fmt, V, V, D, h_x, lg_c, 1);
    float bv_c = 0; int32_t bi_c = ink_cpu_softcap_argmax(lg_c, V, cap, &bv_c);
    CUdeviceptr dW = ink_dalloc(wb), dX = ink_dalloc((size_t)D * 4), dW1 = ink_dalloc((size_t)D * 4);
    CUdeviceptr dXout = ink_dalloc((size_t)D * 4), dXq = ink_dalloc(72 * INK_Q8_1_BYTES);
    CUdeviceptr dhn = ink_dalloc(4), dhe = ink_dalloc(4);
    CUdeviceptr dq4 = ink_dalloc((size_t)V * 72 * 16), dsc16 = ink_dalloc((size_t)V * 72 * 2);
    CUdeviceptr deps = ink_dalloc((size_t)V * 4), dwn = ink_dalloc((size_t)V * 4), dhat = ink_dalloc((size_t)V * 4);
    CUdeviceptr dlmax = ink_dalloc(4), dpv = ink_dalloc((size_t)nparts * 4), dpi = ink_dalloc((size_t)nparts * 4);
    CUdeviceptr did = ink_dalloc(4), dval = ink_dalloc(4), nul = 0;
    cuMemcpyHtoD(dW, hW, wb); cuMemcpyHtoD(dX, h_x, (size_t)D * 4);
    // Use h_x directly via attn_res_mix_q8 (576T fast path!) with S=1 and identity norm weight -> exact d_hnorm + d_herr + dXq!
    float* ones = (float*)ink_sc_alloc((size_t)D * 4);
    for (int i = 0; i < D; i++) ones[i] = 1.0f;
    cuMemcpyHtoD(dW1, ones, (size_t)D * 4);
    InkDepthPtrsHost st; memset(&st, 0, sizeof st); st.count = 1; st.p[0] = (const float*)dX;
    void* amix[] = { &st, &dW1, &dXout, &one, &one, &d_a, &dW1, &nul, &nul, &dXq, &nul, &nul, &dhn, &dhe };
    cuLaunchKernel(ic.fn_attn_res_mix_q8, 1, 1, 1, 576, 1, 1, 0, ic.stream, amix, NULL);
    cuStreamSynchronize(ic.stream);
    // Recompute exact CPU argmax on normalized dXout!
    float* h_xn = (float*)ink_sc_alloc((size_t)D * 4);
    cuMemcpyDtoH(h_xn, dXout, (size_t)D * 4);
    ink_cpu_linear_m(hW, fmt, V, V, D, h_xn, lg_c, 1);
    bi_c = ink_cpu_softcap_argmax(lg_c, V, cap, &bv_c);
    void* ab[] = { &dW, &fmt, &V, &dq4, &dsc16, &deps, &dwn, &V, &d_a };
    cuLaunchKernel(ic.fn_scr_build_i4, (unsigned)((V + 7) / 8), 1, 1, 256, 1, 1, 0, ic.stream, ab, NULL);
    void* aprep[] = { &dlmax };
    cuLaunchKernel(ic.fn_graph_step_prep, 1, 1, 1, 32, 1, 1, 0, ic.stream, aprep, NULL);
    void* ap1[] = { &dq4, &dsc16, &deps, &dwn, &dXq, &dhn, &dhe, &dhat, &dlmax, &V, &d_a };
    cuLaunchKernel(ic.fn_scr_pass1_i4_dp4a, (unsigned)((V + 15) / 16), 1, 1, 128, 1, 1, 0, ic.stream, ap1, NULL);
    void* ap2[] = { &dW, &fmt, &V, &dhat, &deps, &dwn, &dXout, &dhn, &dhe, &dlmax, &cap, &V, &d_a, &dpv, &dpi };
    cuLaunchKernel(ic.fn_scr_pass2_exact, (unsigned)nparts, 1, 1, 256, 1, 1, 0, ic.stream, ap2, NULL);
    void* amg[] = { &dpv, &dpi, &nparts, &did, &dval };
    cuLaunchKernel(ic.fn_argmax_merge, 1, 1, 1, 256, 1, 1, 0, ic.stream, amg, NULL);
    cuStreamSynchronize(ic.stream);
    int32_t bi_g = -1, bi_sk = -1; float bv_g = 0, bv_sk = 0;
    cuMemcpyDtoH(&bi_g, did, 4); cuMemcpyDtoH(&bv_g, dval, 4);
    void* ask[] = { &dW, &fmt, &V, &d_a, &dXq, &cap, &dpv, &dpi, &zero_off };
    cuLaunchKernel(ic.fn_unembed_argmax_sk, (unsigned)nparts, 1, 1, 128, 1, 1, 0, ic.stream, ask, NULL);
    cuLaunchKernel(ic.fn_argmax_merge, 1, 1, 1, 256, 1, 1, 0, ic.stream, amg, NULL);
    cuStreamSynchronize(ic.stream);
    cuMemcpyDtoH(&bi_sk, did, 4); cuMemcpyDtoH(&bv_sk, dval, 4);
    int ok = (bi_c == bi_g && fabsf(bv_c - bv_g) < 1e-4f && bi_c == bi_sk && fabsf(bv_c - bv_sk) < 5e-2f);
    fprintf(stderr, "  [18/20] ink_scr_i4_dp4a + unembed_sk (S6_K odd V=%d): scr=%d sk=%d ref=%d val=%.5f==%.5f %s\n",
      V, bi_g, bi_sk, bi_c, bv_g, bv_c, ok ? "PASS" : "FAIL");
    if (!ok) fails++;
    free(hW); free(lg_c); free(ones); free(h_xn);
    cuMemFree(dW); cuMemFree(dX); cuMemFree(dW1); cuMemFree(dXout); cuMemFree(dXq);
    cuMemFree(dhn); cuMemFree(dhe); cuMemFree(dq4); cuMemFree(dsc16); cuMemFree(deps); cuMemFree(dwn);
    cuMemFree(dhat); cuMemFree(dlmax); cuMemFree(dpv); cuMemFree(dpi); cuMemFree(did); cuMemFree(dval);
  }

  // 19. Universal Exact INT8-row DP4A Cauchy-Schwarz Screened Unembed on BF16 (odd V=4099, 100% bit-exact argmax!)
  {
    int V = 4099, d_a = D, nparts = 64, one = 1, fmt = INK_F_BF16;
    float cap = 30.0f;
    uint16_t* hW = (uint16_t*)ink_sc_alloc((size_t)V * D * 2);
    for (int i = 0; i < V * D; i++) {
      float f = 0.08f * cosf((float)(i + 17) * 0.0131f);
      uint32_t u; memcpy(&u, &f, 4); hW[i] = (uint16_t)(u >> 16);
    }
    CUdeviceptr dW = ink_dalloc((size_t)V * D * 2), dX = ink_dalloc((size_t)D * 4), dW1 = ink_dalloc((size_t)D * 4);
    CUdeviceptr dXout = ink_dalloc((size_t)D * 4), dXq = ink_dalloc(72 * INK_Q8_1_BYTES);
    CUdeviceptr dhn = ink_dalloc(4), dhe = ink_dalloc(4);
    CUdeviceptr dq8 = ink_dalloc((size_t)V * D), dsc = ink_dalloc((size_t)V * 4);
    CUdeviceptr deps = ink_dalloc((size_t)V * 4), dwn = ink_dalloc((size_t)V * 4), dhat = ink_dalloc((size_t)V * 4);
    CUdeviceptr dlmax = ink_dalloc(4), dpv = ink_dalloc((size_t)nparts * 4), dpi = ink_dalloc((size_t)nparts * 4);
    CUdeviceptr did = ink_dalloc(4), dval = ink_dalloc(4), nul = 0;
    cuMemcpyHtoD(dW, hW, (size_t)V * D * 2); cuMemcpyHtoD(dX, h_x, (size_t)D * 4);
    float* ones = (float*)ink_sc_alloc((size_t)D * 4);
    for (int i = 0; i < D; i++) ones[i] = 1.0f;
    cuMemcpyHtoD(dW1, ones, (size_t)D * 4);
    InkDepthPtrsHost st; memset(&st, 0, sizeof st); st.count = 1; st.p[0] = (const float*)dX;
    void* amix[] = { &st, &dW1, &dXout, &one, &one, &d_a, &dW1, &nul, &nul, &dXq, &nul, &nul, &dhn, &dhe };
    cuLaunchKernel(ic.fn_attn_res_mix_q8, 1, 1, 1, 256, 1, 1, 0, ic.stream, amix, NULL);
    cuStreamSynchronize(ic.stream);
    float* h_xn = (float*)ink_sc_alloc((size_t)D * 4);
    float* lg_c = (float*)ink_sc_alloc((size_t)V * 4);
    cuMemcpyDtoH(h_xn, dXout, (size_t)D * 4);
    ink_cpu_linear_m((const uint8_t*)hW, fmt, V, V, D, h_xn, lg_c, 1);
    float bv_c = 0; int32_t bi_c = ink_cpu_softcap_argmax(lg_c, V, cap, &bv_c);
    void* ab[] = { &dW, &fmt, &V, &dq8, &dsc, &deps, &dwn, &V, &d_a };
    cuLaunchKernel(ic.fn_scr_build_i8_any, (unsigned)((V + 7) / 8), 1, 1, 256, 1, 1, 0, ic.stream, ab, NULL);
    void* aprep[] = { &dlmax };
    cuLaunchKernel(ic.fn_graph_step_prep, 1, 1, 1, 32, 1, 1, 0, ic.stream, aprep, NULL);
    void* ap1[] = { &dq8, &dsc, &deps, &dwn, &dXq, &dhn, &dhe, &dhat, &dlmax, &V, &d_a };
    cuLaunchKernel(ic.fn_scr_pass1_i8_dp4a, (unsigned)((V + 15) / 16), 1, 1, 128, 1, 1, 0, ic.stream, ap1, NULL);
    void* ap2[] = { &dW, &fmt, &V, &dhat, &deps, &dwn, &dXout, &dhn, &dhe, &dlmax, &cap, &V, &d_a, &dpv, &dpi };
    cuLaunchKernel(ic.fn_scr_pass2_exact, (unsigned)nparts, 1, 1, 256, 1, 1, 0, ic.stream, ap2, NULL);
    void* amg[] = { &dpv, &dpi, &nparts, &did, &dval };
    cuLaunchKernel(ic.fn_argmax_merge, 1, 1, 1, 256, 1, 1, 0, ic.stream, amg, NULL);
    cuStreamSynchronize(ic.stream);
    int32_t bi_g = -1; float bv_g = 0;
    cuMemcpyDtoH(&bi_g, did, 4); cuMemcpyDtoH(&bv_g, dval, 4);
    int ok = (bi_c == bi_g && fabsf(bv_c - bv_g) < 1e-4f);
    fprintf(stderr, "  [19/20] ink_scr_i8_dp4a + pass2_exact (BF16 V=%d): argmax=%d==%d val=%.5f==%.5f %s\n",
      V, bi_g, bi_c, bv_g, bv_c, ok ? "PASS" : "FAIL");
    if (!ok) fails++;
    free(hW); free(lg_c); free(ones); free(h_xn);
    cuMemFree(dW); cuMemFree(dX); cuMemFree(dW1); cuMemFree(dXout); cuMemFree(dXq);
    cuMemFree(dhn); cuMemFree(dhe); cuMemFree(dq8); cuMemFree(dsc); cuMemFree(deps); cuMemFree(dwn);
    cuMemFree(dhat); cuMemFree(dlmax); cuMemFree(dpv); cuMemFree(dpi); cuMemFree(did); cuMemFree(dval);
  }

  // 20. Fused Looped Core Pipeline (ink_attn_res_3x_cat_rms + ink_ctrl_3x_down + ink_ctrl_3x_apply + ink_rms_norm_3x_q8)
  {
    int S = 2, SB = 2, is_swa = 0, one = 1, d_a = D, d2 = 2 * D;
    float *s0 = h_x, *s1 = h_x + D, *b0 = h_x + 2 * D, *b1 = h_x;
    float* qr = (float*)ink_sc_alloc(3 * (size_t)D * 4);
    float* qm = (float*)ink_sc_alloc(4 * (size_t)D * 4);
    float* wd = (float*)ink_sc_alloc(64 * (size_t)d2 * 4);
    float* wg = (float*)ink_sc_alloc((size_t)D * 64 * 4);
    float* wf = (float*)ink_sc_alloc((size_t)D * 64 * 4);
    for (int i = 0; i < 3 * D; i++) qr[i] = 0.12f * sinf((float)(i + 1) * 0.017f);
    for (int i = 0; i < 4 * D; i++) qm[i] = 0.11f * cosf((float)(i + 3) * 0.019f);
    for (int i = 0; i < 64 * d2; i++) wd[i] = 0.01f * sinf((float)(i + 7) * 0.011f);
    for (int i = 0; i < D * 64; i++) { wg[i] = 0.02f * cosf((float)i * 0.013f); wf[i] = 0.02f * sinf((float)i * 0.015f); }
    const float* srcs_s[2] = { s0, s1 };
    const float* srcs_b[2] = { b0, b1 };
    float* mix_c = (float*)ink_sc_alloc(3 * (size_t)D * 4);
    float* msg_c = (float*)ink_sc_alloc(4 * (size_t)D * 4);
    float* ctrl_c = (float*)ink_sc_alloc((size_t)D * 4);
    ink_cpu_attn_res_mix(srcs_s, S, qr, mix_c, 3, 1, D, NULL, NULL, NULL);
    ink_cpu_attn_res_mix(srcs_b, SB, qm, msg_c, 4, 1, D, NULL, NULL, NULL);
    ink_cpu_loop_ctrl(mix_c + D, msg_c + D, wd, wg, wf, ctrl_c, 1, D, 64);
    ink_cpu_rms_norm(ctrl_c, h_w, h_y_cpu, 1, D);

    CUdeviceptr ds0 = ink_dalloc((size_t)D * 4), ds1 = ink_dalloc((size_t)D * 4), db0 = ink_dalloc((size_t)D * 4);
    CUdeviceptr dqr = ink_dalloc(3 * (size_t)D * 4), dqm = ink_dalloc(4 * (size_t)D * 4);
    CUdeviceptr dwd = ink_dalloc(64 * (size_t)d2 * 4), dwg = ink_dalloc((size_t)D * 64 * 4), dwf = ink_dalloc((size_t)D * 64 * 4);
    CUdeviceptr dnw = ink_dalloc((size_t)D * 4);
    CUdeviceptr dmix = ink_dalloc(3 * (size_t)D * 4), dmsg = ink_dalloc(4 * (size_t)D * 4);
    CUdeviceptr dcat3 = ink_dalloc(3 * (size_t)d2 * 4), dg3 = ink_dalloc(3 * 64 * 4);
    CUdeviceptr di0 = ink_dalloc((size_t)D * 4), di1 = ink_dalloc((size_t)D * 4), di2 = ink_dalloc((size_t)D * 4);
    CUdeviceptr dq0 = ink_dalloc(72 * INK_Q8_1_BYTES), dq1 = ink_dalloc(72 * INK_Q8_1_BYTES), dq2 = ink_dalloc(72 * INK_Q8_1_BYTES);
    CUdeviceptr dsync = ink_dalloc(16); cuMemsetD8(dsync, 0, 16);
    cuMemcpyHtoD(ds0, s0, (size_t)D * 4); cuMemcpyHtoD(ds1, s1, (size_t)D * 4); cuMemcpyHtoD(db0, b0, (size_t)D * 4);
    cuMemcpyHtoD(dqr, qr, 3 * (size_t)D * 4); cuMemcpyHtoD(dqm, qm, 4 * (size_t)D * 4);
    cuMemcpyHtoD(dwd, wd, 64 * (size_t)d2 * 4); cuMemcpyHtoD(dwg, wg, (size_t)D * 64 * 4); cuMemcpyHtoD(dwf, wf, (size_t)D * 64 * 4);
    cuMemcpyHtoD(dnw, h_w, (size_t)D * 4);
    InkDepthPtrsHost stp, bst; memset(&stp, 0, sizeof stp); memset(&bst, 0, sizeof bst);
    stp.count = 2; stp.p[0] = (const float*)ds0; stp.p[1] = (const float*)ds1;
    bst.count = 2; bst.p[0] = (const float*)db0; bst.p[1] = (const float*)ds0;
    int nch3 = 3;
    void* a0[] = { &stp, &dqr, &is_swa, &bst, &dqm, &dmix, &dmsg, &dcat3, &one, &d_a };
    void* a1[] = { &dcat3, &dwd, &dwd, &dwd, &dg3, &one, &d2 };
    void* a2[] = { &dmix, &dmsg, &dg3, &dwg, &dwg, &dwg, &dwf, &dwf, &dwf, &di0, &di1, &di2, &one, &d_a };
    void* a3[] = { &di0, &di1, &di2, &dnw, &dnw, &dnw, &dq0, &dq1, &dq2, &one, &d_a };
    void* a2f[] = { &dmix, &dmsg, &dg3, &dwg, &dwg, &dwg, &dwf, &dwf, &dwf,
                    &di0, &di1, &di2, &dnw, &dnw, &dnw, &dq0, &dq1, &dq2, &dsync, &nch3, &d_a };
    cuLaunchKernel(ic.fn_attn_res_3x_cat_rms, 1, 4, 1, 256, 1, 1, 0, ic.stream, a0, NULL);
    cuLaunchKernel(ic.fn_ctrl_3x_down, 64, 3, 1, 128, 1, 1, 0, ic.stream, a1, NULL);
    cuLaunchKernel(ic.fn_ctrl_3x_apply, (unsigned)((D + 31) / 32), 3, 1, 128, 1, 1, 0, ic.stream, a2, NULL);
    cuLaunchKernel(ic.fn_rms_norm_3x_q8, 1, 3, 1, 256, 1, 1, 0, ic.stream, a3, NULL);
    cuStreamSynchronize(ic.stream);
    cuMemcpyDtoH(h_y_gpu, di1, (size_t)D * 4);
    float diff_prod = ink_max_abs_diff(h_y_cpu, h_y_gpu, (size_t)D);
    cuLaunchKernel(ic.fn_ctrl_apply_rms_q8_m1, (unsigned)((D + 31) / 32), 3, 1, 128, 1, 1, 0, ic.stream, a2f, NULL);
    cuStreamSynchronize(ic.stream);
    cuMemcpyDtoH(h_y_gpu, di1, (size_t)D * 4);
    float diff = ink_max_abs_diff(h_y_cpu, h_y_gpu, (size_t)D);
    int ok20 = (diff_prod < 1e-5f && diff < 1e-5f);
    fprintf(stderr, "  [20/21] ink_looped_3x_pipeline (256T attn_res_3x+3x_apply+rms_3x_q8): prod=%.2e fused=%.2e %s\n", diff_prod, diff, ok20 ? "PASS" : "FAIL");
    if (!ok20) fails++;
    free(qr); free(qm); free(wd); free(wg); free(wf); free(mix_c); free(msg_c); free(ctrl_c);
    cuMemFree(ds0); cuMemFree(ds1); cuMemFree(db0); cuMemFree(dqr); cuMemFree(dqm);
    cuMemFree(dwd); cuMemFree(dwg); cuMemFree(dwf); cuMemFree(dnw);
    cuMemFree(dmix); cuMemFree(dmsg); cuMemFree(dcat3); cuMemFree(dg3);
    cuMemFree(di0); cuMemFree(di1); cuMemFree(di2); cuMemFree(dq0); cuMemFree(dq1); cuMemFree(dq2); cuMemFree(dsync);
  }

  // 21. Wave 2 Low-M Verify + Branching Tree Zero-Mutation + Odd-Shape (N=65, K=67, V=4099, M=6 & M=12)
  {
    int ok21 = 1;
    // 21a. ink_proj_mega_lowm & ink_linear_wo_lowm (M=6 & M=12, odd N=65/33/17, Q8_ROW+BF16+F32 + odd K=67)
    const int K1 = 128, Nq = 65, Nb = 33, Nf = 17, Mmax = 12;
    float* x12 = (float*)ink_sc_alloc((size_t)Mmax * K1 * 4);
    for (int i = 0; i < Mmax * K1; i++) x12[i] = 0.25f * sinf((float)(i + 5) * 0.037f);
    // Q8_ROW weights [Nq, K1]: float sc[Nq] + int8 wq[Nq * K1]
    size_t q8_bytes = (size_t)Nq * 4 + (size_t)Nq * K1;
    uint8_t* w_q8 = (uint8_t*)ink_sc_alloc(q8_bytes);
    float* w_q8_sc = (float*)ink_sc_alloc((size_t)Nq * 4);
    int8_t* w_q8_q = (int8_t*)(w_q8 + (size_t)Nq * 4);
    for (int r = 0; r < Nq; r++) {
      w_q8_sc[r] = 0.01f * (1.0f + (float)(r % 7));
      for (int k = 0; k < K1; k++) w_q8_q[r * K1 + k] = (int8_t)(((r * 13 + k * 7) % 121) - 60);
    }
    memcpy(w_q8, w_q8_sc, (size_t)Nq * 4);
    uint16_t* w_bf = (uint16_t*)ink_sc_alloc((size_t)Nb * K1 * 2);
    for (int i = 0; i < Nb * K1; i++) {
      float f = 0.15f * cosf((float)(i + 3) * 0.029f);
      uint32_t u; memcpy(&u, &f, 4); w_bf[i] = (uint16_t)(u >> 16);
    }
    float* w_f32 = (float*)ink_sc_alloc((size_t)Nf * K1 * 4);
    for (int i = 0; i < Nf * K1; i++) w_f32[i] = 0.12f * sinf((float)(i + 11) * 0.041f);

    CUdeviceptr dX = ink_dalloc((size_t)Mmax * K1 * 4);
    CUdeviceptr dXq = ink_dalloc((size_t)Mmax * (K1 / 32) * INK_Q8_1_BYTES);
    CUdeviceptr dW1 = ink_dalloc((size_t)K1 * 4);
    CUdeviceptr dXn = ink_dalloc((size_t)Mmax * K1 * 4);
    CUdeviceptr dWq = ink_dalloc(q8_bytes), dWb = ink_dalloc((size_t)Nb * K1 * 2), dWf = ink_dalloc((size_t)Nf * K1 * 4);
    CUdeviceptr dOq = ink_dalloc((size_t)Mmax * Nq * 4), dOb = ink_dalloc((size_t)Mmax * Nb * 4), dOf = ink_dalloc((size_t)Mmax * Nf * 4);
    CUdeviceptr dWo = ink_dalloc((size_t)Mmax * Nq * 4), nul = 0;
    cuMemcpyHtoD(dX, x12, (size_t)Mmax * K1 * 4);
    float* ones_k = (float*)ink_sc_alloc((size_t)K1 * 4);
    for (int k = 0; k < K1; k++) ones_k[k] = 1.0f;
    cuMemcpyHtoD(dW1, ones_k, (size_t)K1 * 4);
    cuMemcpyHtoD(dWq, w_q8, q8_bytes); cuMemcpyHtoD(dWb, w_bf, (size_t)Nb * K1 * 2); cuMemcpyHtoD(dWf, w_f32, (size_t)Nf * K1 * 4);
    int k1_a = K1, mm_a = Mmax;
    void* arn[] = { &dX, &dW1, &dXn, &dXq, &nul, &mm_a, &k1_a };
    cuLaunchKernel(ic.fn_rms_norm_q8, (unsigned)Mmax, 1, 1, 256, 1, 1, 0, ic.stream, arn, NULL);
    cuStreamSynchronize(ic.stream);
    float* xn_h = (float*)ink_sc_alloc((size_t)Mmax * K1 * 4);
    cuMemcpyDtoH(xn_h, dXn, (size_t)Mmax * K1 * 4);

    float max_e_mega = 0.0f, max_e_wo = 0.0f, min_q8_cos = 1.0f;
    int ms_test[2] = { 6, 12 };
    for (int mi = 0; mi < 2; mi++) {
      int mt = ms_test[mi];
      InkProj8Host p8; memset(&p8, 0, sizeof p8);
      p8.n_proj = 3; p8.total_rows = Nq + Nb + Nf;
      p8.d[0] = (InkProjExtHost){ (uint64_t)dWq, (uint64_t)dOq, (uint64_t)dXn, (uint64_t)dXq, Nq, Nq, 0,       INK_F_Q8ROW };
      p8.d[1] = (InkProjExtHost){ (uint64_t)dWb, (uint64_t)dOb, (uint64_t)dXn, 0,             Nb, Nb, Nq,      INK_F_BF16  };
      p8.d[2] = (InkProjExtHost){ (uint64_t)dWf, (uint64_t)dOf, (uint64_t)dXn, 0,             Nf, Nf, Nq + Nb, INK_F_F32   };
      void* am[] = { &p8, &k1_a, &mt };
      cuLaunchKernel(ic.fn_proj_mega_lowm, (unsigned)((p8.total_rows + 3) / 4), 1, 1, 128, 1, 1, 0, ic.stream, am, NULL);
      int fmt_bf = INK_F_BF16, nb_a = Nb;
      void* awo[] = { &dWb, &fmt_bf, &nb_a, &nb_a, &k1_a, &dXn, &nul, &dWo, &mt };
      cuLaunchKernel(ic.fn_linear_wo_lowm, (unsigned)((Nb + 7) / 8), 1, 1, 128, 1, 1, 0, ic.stream, awo, NULL);
      cuStreamSynchronize(ic.stream);
      float* go_b = (float*)ink_sc_alloc((size_t)mt * Nb * 4);
      float* go_f = (float*)ink_sc_alloc((size_t)mt * Nf * 4);
      float* go_w = (float*)ink_sc_alloc((size_t)mt * Nb * 4);
      float* go_q = (float*)ink_sc_alloc((size_t)mt * Nq * 4);
      float* ref_q = (float*)ink_sc_alloc((size_t)mt * Nq * 4);
      cuMemcpyDtoH(go_b, dOb, (size_t)mt * Nb * 4);
      cuMemcpyDtoH(go_f, dOf, (size_t)mt * Nf * 4);
      cuMemcpyDtoH(go_w, dWo, (size_t)mt * Nb * 4);
      cuMemcpyDtoH(go_q, dOq, (size_t)mt * Nq * 4);
      for (int m = 0; m < mt; m++) {
        for (int r = 0; r < Nb; r++) {
          float ref = 0.0f;
          for (int k = 0; k < K1; k++) {
            uint32_t u = (uint32_t)w_bf[r * K1 + k] << 16; float wf; memcpy(&wf, &u, 4);
            ref += wf * xn_h[m * K1 + k];
          }
          float e1 = fabsf(go_b[m * Nb + r] - ref), e2 = fabsf(go_w[m * Nb + r] - ref);
          if (e1 > max_e_mega) max_e_mega = e1;
          if (e2 > max_e_wo)   max_e_wo   = e2;
        }
        for (int r = 0; r < Nf; r++) {
          float ref = 0.0f;
          for (int k = 0; k < K1; k++) ref += w_f32[r * K1 + k] * xn_h[m * K1 + k];
          float e1 = fabsf(go_f[m * Nf + r] - ref);
          if (e1 > max_e_mega) max_e_mega = e1;
        }
        for (int r = 0; r < Nq; r++) {
          float ref = 0.0f;
          for (int k = 0; k < K1; k++) ref += (float)w_q8_q[r * K1 + k] * w_q8_sc[r] * xn_h[m * K1 + k];
          ref_q[m * Nq + r] = ref;
        }
      }
      float qc = ink_cosine_sim(go_q, ref_q, (size_t)mt * Nq);
      if (qc < min_q8_cos) min_q8_cos = qc;
      free(go_b); free(go_f); free(go_w); free(go_q); free(ref_q);
    }
    // 21b. Odd K=67 unaligned fallback + ink_unembed_argmax_bf16_lowm (odd V=4099, M=6 & M=12) + ink_argmax_merge_m
    int Vodd = 4099, Dodd = 67, nparts = 64, roff = 0, m12 = 12;
    float cap = 30.0f;
    uint16_t* uW = (uint16_t*)ink_sc_alloc((size_t)Vodd * Dodd * 2);
    float* uX = (float*)ink_sc_alloc((size_t)m12 * Dodd * 4);
    for (int i = 0; i < Vodd * Dodd; i++) {
      float f = 0.09f * sinf((float)(i + 19) * 0.0173f);
      uint32_t u; memcpy(&u, &f, 4); uW[i] = (uint16_t)(u >> 16);
    }
    for (int i = 0; i < m12 * Dodd; i++) uX[i] = 0.3f * cosf((float)(i + 7) * 0.053f);
    CUdeviceptr dUW = ink_dalloc((size_t)Vodd * Dodd * 2), dUX = ink_dalloc((size_t)m12 * Dodd * 4);
    CUdeviceptr dPV = ink_dalloc((size_t)m12 * nparts * 4), dPI = ink_dalloc((size_t)m12 * nparts * 4);
    CUdeviceptr dOID = ink_dalloc((size_t)m12 * 4), dOVL = ink_dalloc((size_t)m12 * 4);
    cuMemcpyHtoD(dUW, uW, (size_t)Vodd * Dodd * 2); cuMemcpyHtoD(dUX, uX, (size_t)m12 * Dodd * 4);
    void* aub[] = { &dUW, &Vodd, &Dodd, &dUX, &m12, &cap, &dPV, &dPI, &roff };
    cuLaunchKernel(ic.fn_unembed_argmax_bf16_lowm, (unsigned)nparts, 1, 1, 128, 1, 1, 0, ic.stream, aub, NULL);
    void* amg[] = { &dPV, &dPI, &nparts, &m12, &dOID, &dOVL };
    cuLaunchKernel(ic.fn_argmax_merge_m, (unsigned)m12, 1, 1, 256, 1, 1, 0, ic.stream, amg, NULL);
    cuStreamSynchronize(ic.stream);
    int32_t gid_u[12]; float gvl_u[12];
    cuMemcpyDtoH(gid_u, dOID, sizeof gid_u); cuMemcpyDtoH(gvl_u, dOVL, sizeof gvl_u);
    int unembed_ok = 1;
    for (int m = 0; m < m12; m++) {
      float bv = -1e30f; int bi = 0;
      for (int v = 0; v < Vodd; v++) {
        float s = 0.0f;
        for (int k = 0; k < Dodd; k++) {
          uint32_t u = (uint32_t)uW[v * Dodd + k] << 16; float wf; memcpy(&wf, &u, 4);
          s += wf * uX[m * Dodd + k];
        }
        if (s > bv) { bv = s; bi = v; }
      }
      if (gid_u[m] != bi) unembed_ok = 0;
    }
    // 21c. Branching 6-node tree ShortConv4 zero-mutation check (0->1->2, 0->3->4->5)
    int Csc = 256, Mtr = 6, add1 = 1, choff = 0;
    InkDsparkTree tr; memset(&tr, 0, sizeof tr);
    tr.M = Mtr;
    int8_t par6[6] = { -1, 0, 1, 0, 3, 4 };
    int8_t lag6[6][3] = { {-1,-2,-3}, {0,-1,-2}, {1,0,-1}, {0,-1,-2}, {3,0,-1}, {4,3,0} };
    for (int m = 0; m < Mtr; m++) {
      tr.parent[m] = par6[m];
      for (int j = 0; j < 3; j++) tr.sconv_lag[m * 3 + j] = lag6[m][j];
    }
    float* sc_src = (float*)ink_sc_alloc((size_t)Mtr * Csc * 4);
    float* sc_w   = (float*)ink_sc_alloc((size_t)Csc * 4 * 4);
    float* sc_h0  = (float*)ink_sc_alloc(3u * Csc * 4);
    float* sc_h1  = (float*)ink_sc_alloc(3u * Csc * 4);
    float* sc_dst = (float*)ink_sc_alloc((size_t)Mtr * Csc * 4);
    float* sc_out = (float*)ink_sc_alloc((size_t)Mtr * Csc * 4);
    for (int i = 0; i < Mtr * Csc; i++) { sc_src[i] = 0.2f * sinf((float)(i + 1) * 0.05f); sc_dst[i] = 0.1f * cosf((float)i * 0.03f); }
    for (int i = 0; i < Csc * 4; i++) sc_w[i] = 0.25f * sinf((float)(i + 2) * 0.07f);
    for (int i = 0; i < 3 * Csc; i++) sc_h0[i] = 0.15f * cosf((float)(i + 3) * 0.09f);
    CUdeviceptr dTr = ink_dalloc(sizeof tr), dSS = ink_dalloc((size_t)Mtr * Csc * 4), dSW = ink_dalloc((size_t)Csc * 16);
    CUdeviceptr dSH = ink_dalloc(3u * Csc * 4), dSD = ink_dalloc((size_t)Mtr * Csc * 4), dStg = ink_dalloc((size_t)Mtr * 6656 * 4);
    cuMemcpyHtoD(dTr, &tr, sizeof tr); cuMemcpyHtoD(dSS, sc_src, (size_t)Mtr * Csc * 4);
    cuMemcpyHtoD(dSW, sc_w, (size_t)Csc * 16); cuMemcpyHtoD(dSH, sc_h0, 3u * Csc * 4); cuMemcpyHtoD(dSD, sc_dst, (size_t)Mtr * Csc * 4);
    void* asct[] = { &dSS, &dSW, &dSH, &dSD, &dStg, &choff, &dTr, &Mtr, &Csc, &add1 };
    cuLaunchKernel(ic.fn_sconv4_tree, (unsigned)((Csc + 255) / 256), (unsigned)Mtr, 1, 256, 1, 1, 0, ic.stream, asct, NULL);
    cuStreamSynchronize(ic.stream);
    cuMemcpyDtoH(sc_out, dSD, (size_t)Mtr * Csc * 4);
    cuMemcpyDtoH(sc_h1, dSH, 3u * Csc * 4);
    float max_e_tr = 0.0f;
    int hist_zero_mut = (memcmp(sc_h0, sc_h1, 3u * Csc * 4) == 0);
    for (int m = 0; m < Mtr; m++) {
      for (int c = 0; c < Csc; c++) {
        float t3 = sc_src[m * Csc + c];
        float taps[3];
        for (int j = 0; j < 3; j++) {
          int lg = lag6[m][j];
          taps[j] = (lg >= 0) ? sc_src[lg * Csc + c] : sc_h0[(3 + lg) * Csc + c];
        }
        float y = (t3 + taps[2] * sc_w[c * 4 + 0] + taps[1] * sc_w[c * 4 + 1] + taps[0] * sc_w[c * 4 + 2] + t3 * sc_w[c * 4 + 3]) * 0.44721359549995793f;
        float ref = sc_dst[m * Csc + c] + y;
        float e = fabsf(sc_out[m * Csc + c] - ref);
        if (e > max_e_tr) max_e_tr = e;
      }
    }
    ok21 = ok21 && (min_q8_cos > 0.999f) && (max_e_mega < 1e-5f) && (max_e_wo < 1e-5f) && unembed_ok && (max_e_tr < 1e-5f) && hist_zero_mut;
    fprintf(stderr, "  [21/21] ink_lowm_tree_verify (M=6/12, N=65, K=67, V=4099, 6-node tree): q8=%.6f mega=%.2e wo=%.2e unemb=%d tree=%.2e nomut=%d %s\n",
      min_q8_cos, max_e_mega, max_e_wo, unembed_ok, max_e_tr, hist_zero_mut, ok21 ? "PASS" : "FAIL");
    if (!ok21) fails++;
    free(x12); free(w_q8); free(w_q8_sc); free(w_bf); free(w_f32); free(ones_k); free(xn_h);
    free(uW); free(uX); free(sc_src); free(sc_w); free(sc_h0); free(sc_h1); free(sc_dst); free(sc_out);
    cuMemFree(dX); cuMemFree(dXq); cuMemFree(dW1); cuMemFree(dXn);
    cuMemFree(dWq); cuMemFree(dWb); cuMemFree(dWf); cuMemFree(dOq); cuMemFree(dOb); cuMemFree(dOf); cuMemFree(dWo);
    cuMemFree(dUW); cuMemFree(dUX); cuMemFree(dPV); cuMemFree(dPI); cuMemFree(dOID); cuMemFree(dOVL);
    cuMemFree(dTr); cuMemFree(dSS); cuMemFree(dSW); cuMemFree(dSH); cuMemFree(dSD); cuMemFree(dStg);
  }

  free(h_x); free(h_y_cpu); free(h_y_gpu); free(h_w);
  ink_cuda_destroy(&ic);
  fprintf(stderr, "inkling-gpu selfcheck: %s (%d failures)\n", fails == 0 ? "ALL 21/21 PASS" : "FAILED", fails);
  return fails == 0 ? 0 : 1;
}

// ============================================================================
// Full Native GPU Inkling 2 Mini Roofline Engine (`--inkling MODEL.strata`)
//   - Real 48-visit architecture: Prelude(0..5) + Core(6..17 x3 + 4-way controllers + AttnRes) + Coda(18..23)
//   - Contiguous Section 1 & Section 4 streaming upload (0 leaks, 100% VRAM on 24 GiB RTX 3090!)
//   - Per-layer specialized MoE (S2/S3/SF4, S4/S5/S6/S8/SF4, MX8/SF4) with fused Q8_1 & 8-exp parallel reduce
//   - Mega-fused 8-way 16-lane QKVRGS+DynTap projection + 16-lane WO + block-boundary ShortConv4
//   - Universal Exact 2-Stage Cauchy-Schwarz Screened Unembed (INT4-g32 & INT8-row DP4A)
//   - Zero-Update d_pos CUDA Graph Capture (keyed on want_taps) + Wave 2 hooks (Prefill TC & DSpark!)
// ============================================================================
typedef struct {
  CUdeviceptr ptr;
  CUdeviceptr ptr1;        // EUQ plane 1 (scales)
  CUdeviceptr ptr2;        // EUQ plane 2 (q1 / qm for Q3H / Q25H)
  int         fmt;
  int64_t     rows;
  int64_t     cols;
  uint64_t    bytes;
  int         is_host;
  int         is_euq;
  int         euq_fmt;
  int         codebook_id;
  int         group_size;
  int         hadamard_blk;
  uint32_t    rht_seed;
} InkDevTensor;

typedef struct {
  const InkDevTensor *in_ln;               // SWA attn_norm
  const InkDevTensor *q_ln, *k_ln, *v_ln;  // Global q/k/v_input_norm
  const InkDevTensor *pa_ln;               // mlp_norm
  const InkDevTensor *wq, *wk, *wv, *wr, *wg, *ws, *wo;
  const InkDevTensor *qsc, *rsc;           // q_l2_clip.scale [24,128], rel_l2_clip.scale [24,16]
  const InkDevTensor *relp;                // rel_logits_proj.proj [16,1024]
  const InkDevTensor *kd_proj, *vd_proj;   // Global k/v_sconv.weight_proj [32,2304]
  CUdeviceptr         d_swk, d_swv;        // SWA k/v_sconv.weight OR Global flipped [1024,4] static_w
  CUdeviceptr         d_pac, d_pmc;        // attn_sconv.weight [2304,4], mlp_sconv.weight [2304,4]
  const InkDevTensor *rw, *rb;             // mlp.gate.weight, mlp.gate.bias
  CUdeviceptr         rw_f16;              // Optional FP16 fast copy of router weight [128, 2304]
  CUdeviceptr         ws_f16, kd_proj_f16, vd_proj_f16; // Optional FP16 fast copies of small F32 attn projs
  // 4-way Loop Controllers (physical layers 6..17)
  const InkDevTensor *c_attn_wd, *c_attn_wg, *c_attn_wf;
  const InkDevTensor *c_k_wd,    *c_k_wg,    *c_k_wf;
  const InkDevTensor *c_v_wd,    *c_v_wg,    *c_v_wf;
  const InkDevTensor *c_mlp_wd,  *c_mlp_wg,  *c_mlp_wf;
  // Optional FP16 fast copies of loop controllers (2x less HBM traffic, disabled in --exact)
  CUdeviceptr         c_attn_wd_f16, c_attn_wg_f16, c_attn_wf_f16;
  CUdeviceptr         c_k_wd_f16,    c_k_wg_f16,    c_k_wf_f16;
  CUdeviceptr         c_v_wd_f16,    c_v_wg_f16,    c_v_wf_f16;
  CUdeviceptr         c_mlp_wd_f16,  c_mlp_wg_f16,  c_mlp_wf_f16;
  // AttnRes depth queries
  const InkDevTensor *q_attn_res;          // model.llm.attn_res.attn_queries.(ip-1) (ip > 0)
  const InkDevTensor *q_mlp_res;           // model.llm.attn_res.mlp_queries.(ip)
  int                 qsc_elems, rsc_elems;
  int                 mega_proj_ok;        // 1 if all attn projs are Q8_ROW/BF16/F32
  int                 wo_m1_ok;            // 1 if wo is Q8_ROW/BF16/F32
} InkLayerPtrs;

typedef struct {
  InkModelMeta  meta;
  InkCuda       ic;
  InkDevTensor  trunk[INK_MAX_TRUNK_T];
  InkLayerPtrs  layers[INK_N_PHYS];
  const InkDevTensor *t_emb, *t_enw, *t_fn, *t_lm, *t_out_q;
  CUdeviceptr   d_trunk_blob;              // Single contiguous Section 1 allocation (.strata)
  CUdeviceptr   d_sec4_blob;               // Single contiguous Section 4 allocation (.strata)
  // Wave 2 EUQ-LoopMix single-file .eukc v1 arena + per-layer descriptors + FP16 fast ctrl/router blob
  int           is_eukc;
  CUdeviceptr   d_eukc_arena;
  char          eukc_profile[64];
  double        load_ms;
  InkEuqLayerMoeDescHost euq_moe_gu[INK_N_PHYS];
  InkEuqLayerMoeDescHost euq_moe_dn[INK_N_PHYS];
  int           euq_attn_hblk[INK_N_PHYS];
  int           euq_wo_hblk[INK_N_PHYS];
  int           euq_moe_gu_hblk[INK_N_PHYS];
  int           euq_moe_dn_hblk[INK_N_PHYS];
  uint32_t      euq_rht_seed;
  CUdeviceptr   d_ctrl_f16_blob;
  CUdeviceptr   d_sconv_k_flip[INK_N_PHYS];
  CUdeviceptr   d_sconv_v_flip[INK_N_PHYS];
  CUdeviceptr   d_msg_queries[12];         // [4, 2304] cross-pass queries for core layers 6..17
  CUdeviceptr   d_exp_tab[INK_N_PHYS];
  uint8_t       exp_tier[INK_N_PHYS];      // enum InkMoeTier
  uint8_t       exp_fast_ok[INK_N_PHYS];
  CUdeviceptr*  vram_exp_ptrs;             // Only used if tiered fallback (d_sec4_blob == 0)
  int           n_vram_exp_alloc;
  void**        host_exp_ptrs;
  int           n_host_exp_alloc;
  uint64_t      vram_exp_bytes;
  uint64_t      host_exp_bytes;
  int           n_exp_vram;
  int           n_exp_host;
  // KV caches + ShortConv4 histories
  CUdeviceptr   kv_k[INK_N_VISITS];
  CUdeviceptr   kv_v[INK_N_VISITS];
  CUdeviceptr   conv_k[INK_N_VISITS], conv_v[INK_N_VISITS];
  CUdeviceptr   conv_a[INK_N_VISITS], conv_m[INK_N_VISITS];
  int           kv_global_cap;
  int           max_batch;
  int           cur_pos;
  int           exact_mode;
  // Activation scratch (supports M = 1..max_batch)
  CUdeviceptr   d_pos, d_hnorm, d_herr, d_sync_cnt;
  CUdeviceptr   d_ids, d_x, d_h_norm, d_prelude;
  CUdeviceptr   d_blocks[8], d_pre_blocks[2], d_bank[4], d_bank_out;
  CUdeviceptr   d_mixed, d_msgs;           // [4, MMAX, D]
  CUdeviceptr   d_inp0, d_inp1, d_inp2;    // [MMAX, D]
  CUdeviceptr   d_xq0, d_xq1, d_xq2;       // [MMAX, 96] Q8_1 (covers D=2304 & K=3072!)
  CUdeviceptr   d_taps[4];                 // Wave 2 DSpark taps at visits [5, 23, 41, 48] ([MMAX, D])
  CUdeviceptr   d_q, d_k, d_v, d_r, d_gate, d_sinks, d_k_dyn, d_v_dyn;
  CUdeviceptr   d_rel_tbl, d_attn_out, d_o_out;
  CUdeviceptr   d_part_o, d_part_m, d_part_l;
  CUdeviceptr   d_ctrl_cat, d_ctrl_gate;   // [3, MMAX, 2*D], [3, MMAX, 64]
  CUdeviceptr   d_top_idx, d_top_w, d_route_scores, d_moe_in, d_moe_act, d_moe_act_q8, d_moe_out, d_moe_slot_out;
  CUdeviceptr   d_exp_off, d_slot_ids, d_tile_exp, d_tile_beg, d_tile_cnt, d_n_tiles;
  CUdeviceptr   d_ltile_exp, d_ltile_beg, d_ltile_cnt, d_n_large;
  CUdeviceptr   d_logits, d_part_v, d_part_i, d_argmax_id, d_argmax_val;
  // Universal Exact 2-Stage Cauchy-Schwarz Screened Unembed plane
  CUdeviceptr   d_scr_q, d_scr_sc, d_scr_eps, d_scr_wn, d_scr_hat, d_scr_lmax;
  int           screen_mode;               // enum InkScreenMode
  // Wave 2 TensorCore Prefill & Low-M Verify scratch
  CUdeviceptr   d_ptc_x16[3];              // [MMAX, 3072] FP16/BF16
  CUdeviceptr   d_ptc_xq[3];               // [MMAX, 3072] int8 Q8_64
  CUdeviceptr   d_ptc_xd[3], d_ptc_xs[3];  // [MMAX, 48] float Q8_64 scales/sums
  CUdeviceptr   d_ptc_act16;               // [MMAX*8, 1152] FP16
  CUdeviceptr   d_ptc_actq, d_ptc_actd, d_ptc_acts; // [MMAX*8, 1152] Q8_64
  CUdeviceptr   d_ptc_part_v, d_ptc_part_i;// [16, 656] low-M argmax partials
  int           rel_tbl_cap;               // max M for d_rel_tbl (128)
  // Wave 2 Zero-Sync On-GPU DSpark (Q8 + EUQ) & 4L KV-Borrowing Self-Drafter
  InkDsparkState           dspark;
  InkDseCuda               dse_cuda;
  InkDsparkEuqState        dspark_euq;
  InkSpecController        spec_ctrl;
  int                      dspark_mode;       // 0=off, 1=Block-8, 2=Tree-16
  int                      dspark_backend;    // 0=DSpark-Q8, 1=DSpark-EUQ
  int                      dspark_screen_bits;// 1 (Q1H) or 2 (Q2H) for DSpark-EUQ
  int                      dspark_k_cand;     // 128 or 256 (0=auto)
  int                      dspark_tree_max_n; // 8, 12, or 16
  int                      dspark_beam_width; // 1..4 (default 4; configurable via LLB_INK_DSPARK_BEAM)
  float                    dspark_adaptive_ratio; // 0.0f..1.0f (default 0.0f; LLB_INK_DSPARK_RATIO)
  int                      moe_split_thr;     // Hybrid MoE DP4A/IMMA cutoff (default 3; LLB_INK_MOE_SPLIT_THR)
  int                      draft_4l_mode;     // 1 = 4-visit KV-borrowing self-drafter (0 B extra KV)
  int                      draft_4l_k;        // K draft tokens per round (default 4, range 2..7)
  CUdeviceptr              d_4l_pos;
  CUdeviceptr              d_4l_ids;          // [8] anchor + K drafted tokens
  CUgraph                  draft_4l_graph;
  CUgraphExec              draft_4l_exec;
  int                      draft_4l_graph_k;
  int                      verify_exact;      // 1 = match plain M=1 kernels 100% bit-exact during verify
  int                      tap_pre_visit;     // 0 = capture AFTER visit 5/23/41, 1 = BEFORE
  CUdeviceptr              d_b8_tree;         // Static linear Block-8 InkDsparkTree on GPU
  CUdeviceptr              d_stage_k;         // [48, 16, 1024] F32 staged K
  CUdeviceptr              d_stage_v;         // [48, 16, 1024] F32 staged V
  CUdeviceptr              d_stage_sconv;     // [48, 16, 6656] F32 staged ShortConv4 raw
  InkDsparkCommitKvTable   kv_commit_tbl;
  InkDsparkCommitSconvTable sconv_commit_tbl;
  InkDseCommitKvTable      dse_kv_commit_tbl;
  InkDseCommitSconvTable   dse_sconv_commit_tbl;
  int64_t                  ds_steps, ds_drafted, ds_accepted, ds_emitted;
  double                   ds_draft_ms, ds_verify_ms, ds_commit_ms;
  int                      ds_time_phases;    // 1 = collect per-phase event timings (draft/verify/commit)
  CUevent                  ds_ev[4];
  int                      ds_ev_init;
  // Wave 2 Minsky 48-Visit Paged-SWA-CoW Runtime
  InkMinskyPool            minsky;
  int                      minsky_enabled;
  int                      minsky_slot;
  // Zero-update d_pos CUDA Graph cache for M=1 decode (bit0=want_taps, bit1=exact_mode) & M=2..16 verify (0=B8/4L, 1=Tree)
  CUgraph       dec_graph[4];
  CUgraphExec   dec_exec[4];
  int           dec_graph_ready[4];
  CUgraph       ver_graph[2];
  CUgraphExec   ver_exec[2];
  int           ver_graph_ready[2];
  int           ver_graph_m[2];
  CUdeviceptr   ver_graph_tree[2];
  int           ver_graph_taps[2];
  int           ver_graph_vexact[2];
  int           ver_graph_exact[2];
  // Optional zero-sync profiling accumulators (pre-allocated CUevents, synced ONCE at end of token!)
  int           prof_enable;
  double        prof_ms[10]; // 0:res_ctrl, 1:qkv, 2:post_qkv, 3:attn, 4:wo, 5:router, 6:moe_gu, 7:moe_dn, 8:unembed, 9:embed
  CUevent       prof_ev[640];
  int           prof_bkt[640];
  int           prof_n;
  int           prof_ev_init;
} InkGpuRuntime;

// Companion tokenizer.json fallback (only if embedded BPE was not in Section 2; follows symlinks/relative paths!)
static void ink_rt_load_companion_tokenizer(InkModelMeta* m, const char* path) {
  if (!m || m->bpe.vocab_n > 0 || !path || !*path) return;
  const char* cands[2] = { path, NULL };
#ifdef _WIN32
  char* resolved = _fullpath(NULL, path, 0);
#else
  char* resolved = realpath(path, NULL);
#endif
  if (resolved && strcmp(resolved, path) != 0) cands[1] = resolved;
  for (int ci = 0; ci < 2 && m->bpe.vocab_n == 0; ci++) {
    const char* cp = cands[ci];
    if (!cp) continue;
    char tok_path[4096];
    const char* sl1 = strrchr(cp, '/');
    const char* sl2 = strrchr(cp, '\\');
    const char* sl = (sl1 && sl2) ? (sl1 > sl2 ? sl1 : sl2) : (sl1 ? sl1 : sl2);
    if (sl) {
      size_t dlen = (size_t)(sl - cp + 1);
      if (dlen + 20 < sizeof tok_path) {
        memcpy(tok_path, cp, dlen);
        snprintf(tok_path + dlen, sizeof tok_path - dlen, "tokenizer.json");
      } else {
        tok_path[0] = 0;
      }
    } else {
      snprintf(tok_path, sizeof tok_path, "tokenizer.json");
    }
    if (!tok_path[0]) continue;
    FILE* tfp = fopen(tok_path, "rb");
    if (!tfp) continue;
    if (fseek(tfp, 0, SEEK_END) == 0) {
      long tsz = ftell(tfp);
      if (tsz > 128 && tsz < (128L << 20) && fseek(tfp, 0, SEEK_SET) == 0) {
        char* tbuf = (char*)malloc((size_t)tsz + 1);
        if (tbuf) {
          if (fread(tbuf, 1, (size_t)tsz, tfp) == (size_t)tsz) {
            tbuf[tsz] = 0;
            (void)ink_bpe_load_json(&m->bpe, tbuf);
          }
          free(tbuf);
        }
      }
    }
    fclose(tfp);
  }
  free(resolved);
}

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

// Stream `nb` bytes from `fp` at `file_off` directly into GPU buffer `dst` in 64 MB chunks!
static int ink_stream_file_to_gpu(FILE* fp, uint64_t file_off, CUdeviceptr dst, uint64_t nb) {
  if (nb == 0) return 0;
  if (ink_fseek64(fp, file_off) != 0) return -1;
  const size_t k_chunk_bytes = 64u << 20;
  size_t csz = (nb < k_chunk_bytes) ? (size_t)nb : k_chunk_bytes;
  void* buf = NULL;
  int pinned = (cuMemHostAlloc(&buf, csz, 0) == CUDA_SUCCESS);
  if (!pinned) buf = malloc(csz);
  if (!buf) return -1;
  uint64_t done = 0;
  int rc = 0;
  while (done < nb) {
    size_t want = (nb - done < csz) ? (size_t)(nb - done) : csz;
    if (fread(buf, 1, want, fp) != want) { rc = -1; break; }
    if (cuMemcpyHtoD(dst + done, buf, want) != CUDA_SUCCESS) { rc = -1; break; }
    done += want;
  }
  if (pinned) cuMemFreeHost(buf); else free(buf);
  return rc;
}

// Fast hardware-accelerated Castagnoli CRC32C (bit-identical to euq_crc32c, ~25 GB/s on SSE4.2!)
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CPPCHECK__) && !defined(_WIN32)
static __attribute__((target("sse4.2"))) uint32_t ink_crc32c_sse42(uint32_t crc, const uint8_t* p, size_t len) {
  uint64_t c = (uint64_t)(~crc);
  while (len >= 8u) {
    uint64_t v = 0;
    memcpy(&v, p, 8u);
    c = __builtin_ia32_crc32di(c, v);
    p += 8u;
    len -= 8u;
  }
  uint32_t c32 = (uint32_t)c;
  while (len > 0u) {
    c32 = __builtin_ia32_crc32qi(c32, *p++);
    len--;
  }
  return ~c32;
}
#endif

static inline void ink_crc32c_init_lut(uint32_t tab[256]) {
  for (uint32_t i = 0; i < 256u; i++) {
    uint32_t c = i;
    for (int b = 0; b < 8; b++) c = (c >> 1) ^ ((c & 1u) ? 0x82F63B78u : 0u);
    tab[i] = c;
  }
}

static inline uint32_t ink_crc32c_fast(
    uint32_t crc, const void* data, size_t len, int use_sse42, const uint32_t tab[256]) {
  const uint8_t* p = (const uint8_t*)data;
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CPPCHECK__) && !defined(_WIN32)
  if (use_sse42) return ink_crc32c_sse42(crc, p, len);
#else
  (void)use_sse42;
#endif
  uint32_t c = ~crc;
  for (size_t i = 0; i < len; i++) c = tab[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
  return ~c;
}

typedef struct {
  uint64_t off;
  uint32_t idx;
} InkEukcSpan;

static int ink_eukc_span_cmp(const void* a, const void* b) {
  const InkEukcSpan* sa = (const InkEukcSpan*)a;
  const InkEukcSpan* sb = (const InkEukcSpan*)b;
  if (sa->off < sb->off) return -1;
  if (sa->off > sb->off) return 1;
  return (sa->idx < sb->idx) ? -1 : ((sa->idx > sb->idx) ? 1 : 0);
}

static inline int ink_eukc_plane_ok(const euq_tensor_desc_t* d, int p, uint64_t a_len) {
  if (!d || p < 0 || p >= (int)EUQ_MAX_PLANES) return 0;
  if (!euq_range_valid(d->byte_offset, d->byte_size, a_len)) return 0;
  if (d->plane_size[p] == 0u) return 0;
  return euq_range_valid((uint64_t)d->plane_off[p], (uint64_t)d->plane_size[p], d->byte_size);
}

static int ink_eukc_euq_planes_ok(
    const euq_tensor_desc_t* d, uint64_t rows, uint64_t cols, uint64_t slices, uint64_t a_len) {
  if (!d || rows == 0ull || rows > 1048576ull || cols == 0ull || cols > 32768ull
      || (cols & 63ull) != 0ull || slices == 0ull || slices > 256ull) return 0;
  uint64_t gs = d->group_size ? (uint64_t)d->group_size : 64ull;
  if ((gs != 32ull && gs != 64ull && gs != 128ull) || (cols % gs) != 0ull) return 0;
  if (d->hadamard_blk != 0u && d->hadamard_blk != 64u && d->hadamard_blk != 128u) return 0;
  if (d->hadamard_blk > 0u && (cols % (uint64_t)d->hadamard_blk) != 0ull) return 0;
  uint64_t total_rows = slices * rows;
  uint64_t need1 = total_rows * (cols / gs) * 2ull;
  if (d->fmt == EUQ_FMT_H4_SWIZZLE || d->fmt == EUQ_FMT_NF4_PRMT) {
    uint64_t need0 = total_rows * (cols >> 1);
    return ink_eukc_plane_ok(d, 0, a_len) && ink_eukc_plane_ok(d, 1, a_len)
        && (uint64_t)d->plane_size[0] >= need0 && (uint64_t)d->plane_size[1] >= need1;
  }
  if (d->fmt == EUQ_FMT_Q3H) {
    uint64_t need0 = total_rows * (cols >> 2);
    uint64_t need2 = total_rows * (cols >> 3);
    return ink_eukc_plane_ok(d, 0, a_len) && ink_eukc_plane_ok(d, 1, a_len) && ink_eukc_plane_ok(d, 2, a_len)
        && (uint64_t)d->plane_size[0] >= need0 && (uint64_t)d->plane_size[1] >= need1 && (uint64_t)d->plane_size[2] >= need2;
  }
  if (d->fmt == EUQ_FMT_Q25H) {
    uint64_t need0 = total_rows * (cols >> 2);
    uint64_t need2 = total_rows * (cols >> 4);
    return ink_eukc_plane_ok(d, 0, a_len) && ink_eukc_plane_ok(d, 1, a_len) && ink_eukc_plane_ok(d, 2, a_len)
        && (uint64_t)d->plane_size[0] >= need0 && (uint64_t)d->plane_size[1] >= need1 && (uint64_t)d->plane_size[2] >= need2;
  }
  if (d->fmt == EUQ_FMT_Q8_SPLIT) {
    uint64_t need0 = total_rows * cols;
    return ink_eukc_plane_ok(d, 0, a_len) && ink_eukc_plane_ok(d, 1, a_len)
        && (uint64_t)d->plane_size[0] >= need0 && (uint64_t)d->plane_size[1] >= need1;
  }
  return 0;
}

// Double-buffered pinned async NVMe -> GPU streamer with ZERO-EXTRA-IO in-flight payload CRC32C verification!
// When dst == 0, verifies every tensor's payload CRC32C on CPU without GPU transfer (used by `--info --verify`).
static int ink_stream_eukc_to_gpu_verified(
    const char* path, const euq_file_t* ef, CUdeviceptr dst, CUstream st, char* err, size_t err_cap) {
  if (!path || !ef) return -1;
  uint64_t file_off = ef->hdr.arena_offset;
  uint64_t nb = ef->hdr.arena_bytes;
  if (nb == 0ull) return 0;

  uint32_t nt = ef->hdr.n_tensors;
  int verify_any = ((ef->hdr.flags & EUQ_HFLAG_HAS_DATA_CRC) != 0u);
  for (uint32_t i = 0; !verify_any && i < nt; i++) {
    if (ef->toc[i].data_crc32c != 0u) verify_any = 1;
  }

  InkEukcSpan* spans = NULL;
  uint32_t* tcrc = NULL;
  uint32_t crc_tab[256];
  int use_sse42 = 0;
  if (verify_any && nt > 0u) {
    spans = (InkEukcSpan*)malloc((size_t)nt * sizeof(InkEukcSpan));
    tcrc  = (uint32_t*)calloc((size_t)nt, sizeof(uint32_t));
    if (!spans || !tcrc) {
      free(spans); free(tcrc);
      if (err && err_cap) snprintf(err, err_cap, "OOM allocating .eukc CRC verification state");
      return -1;
    }
    for (uint32_t i = 0; i < nt; i++) { spans[i].off = ef->toc[i].byte_offset; spans[i].idx = i; }
    qsort(spans, (size_t)nt, sizeof(InkEukcSpan), ink_eukc_span_cmp);
    ink_crc32c_init_lut(crc_tab);
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__)) && !defined(__CPPCHECK__) && !defined(_WIN32)
    if (__builtin_cpu_supports("sse4.2")) use_sse42 = 1;
#endif
  }

  const size_t k_chunk = 32u << 20;
  size_t csz = (nb < k_chunk) ? (size_t)nb : k_chunk;
  void* hbuf[2] = { NULL, NULL };
  CUevent ev[2] = { NULL, NULL };
  int pinned = 0;
  if (dst != 0) {
    pinned = (cuMemHostAlloc(&hbuf[0], csz, 0) == CUDA_SUCCESS &&
              cuMemHostAlloc(&hbuf[1], csz, 0) == CUDA_SUCCESS);
    if (!pinned && hbuf[0]) { cuMemFreeHost(hbuf[0]); hbuf[0] = NULL; }
  }
  if (!pinned) {
    hbuf[0] = malloc(csz);
    if (!hbuf[0]) {
      free(spans); free(tcrc);
      if (err && err_cap) snprintf(err, err_cap, "OOM allocating .eukc stream buffer");
      return -1;
    }
  } else {
    cuEventCreate(&ev[0], CU_EVENT_DISABLE_TIMING);
    cuEventCreate(&ev[1], CU_EVENT_DISABLE_TIMING);
  }

  int rc = 0;
  size_t first_active = 0;
#ifndef _WIN32
  int fd = open(path, O_RDONLY);
  if (fd < 0) rc = -1;
#else
  FILE* fp = fopen(path, "rb");
  if (!fp || ink_fseek64(fp, file_off) != 0) rc = -1;
#endif

  uint64_t done = 0;
  int slot = 0;
  while (rc == 0 && done < nb) {
    if (pinned && done >= 2ull * csz) cuEventSynchronize(ev[slot]);
    size_t want = (nb - done < csz) ? (size_t)(nb - done) : csz;
    uint8_t* buf = (uint8_t*)hbuf[pinned ? slot : 0];
#ifndef _WIN32
    size_t got = 0;
    while (got < want) {
      ssize_t r = pread(fd, buf + got, want - got, (off_t)(file_off + done + got));
      if (r <= 0) { rc = -1; break; }
      got += (size_t)r;
    }
#else
    if (fread(buf, 1, want, fp) != want) rc = -1;
#endif
    if (rc != 0) break;

    // Kick off async H2D DMA FIRST, then overlap CPU SSE4.2 CRC32C while PCIe transfers the same read-only buffer!
    if (dst != 0) {
      CUresult cr = pinned ? cuMemcpyHtoDAsync(dst + done, buf, want, st) : cuMemcpyHtoD(dst + done, buf, want);
      if (cr != CUDA_SUCCESS) { rc = -1; break; }
      if (pinned) cuEventRecord(ev[slot], st);
    }

    if (verify_any && nt > 0u) {
      uint64_t ch_end = done + (uint64_t)want;
      for (size_t k = first_active; k < (size_t)nt; k++) {
        uint32_t idx = spans[k].idx;
        const euq_tensor_desc_t* d = &ef->toc[idx];
        uint64_t t_lo = d->byte_offset;
        uint64_t t_hi = t_lo + d->byte_size;
        if (t_lo >= ch_end) break;
        if (t_hi <= done) {
          if (k == first_active) first_active++;
          continue;
        }
        uint64_t ov_lo = (t_lo > done) ? t_lo : done;
        uint64_t ov_hi = (t_hi < ch_end) ? t_hi : ch_end;
        if (ov_hi > ov_lo) {
          tcrc[idx] = ink_crc32c_fast(tcrc[idx], buf + (size_t)(ov_lo - done), (size_t)(ov_hi - ov_lo), use_sse42, crc_tab);
        }
      }
    }

    done += (uint64_t)want;
    if (pinned) slot ^= 1;
  }

#ifndef _WIN32
  if (fd >= 0) close(fd);
#else
  if (fp) fclose(fp);
#endif
  if (pinned) {
    cuStreamSynchronize(st);
    if (ev[0]) cuEventDestroy(ev[0]);
    if (ev[1]) cuEventDestroy(ev[1]);
    cuMemFreeHost(hbuf[0]);
    cuMemFreeHost(hbuf[1]);
  } else {
    free(hbuf[0]);
  }

  if (rc != 0) {
    if (err && err_cap) snprintf(err, err_cap, "failed streaming .eukc arena (%.2f GiB)", nb / 1073741824.0);
  } else if (verify_any && nt > 0u) {
    int want_all = ((ef->hdr.flags & EUQ_HFLAG_HAS_DATA_CRC) != 0u);
    for (uint32_t i = 0; i < nt; i++) {
      if ((want_all || ef->toc[i].data_crc32c != 0u) && tcrc[i] != ef->toc[i].data_crc32c) {
        if (err && err_cap) {
          snprintf(err, err_cap, ".eukc payload CRC32C mismatch on tensor %u (%s): got 0x%08x expected 0x%08x",
            i, ef->toc[i].name, tcrc[i], ef->toc[i].data_crc32c);
        }
        rc = -1;
        break;
      }
    }
  }
  free(spans);
  free(tcrc);
  return rc;
}

static int ink_file_is_eukc(const char* path) {
  if (!path || !*path) return 0;
  FILE* fp = fopen(path, "rb");
  if (!fp) return 0;
  uint32_t m = 0;
  size_t nr = fread(&m, 1, 4, fp);
  fclose(fp);
  return (nr == 4 && m == EUQ_MAGIC) ? 1 : 0;
}

static int ink_parse_eukc_meta_json(InkModelMeta* m, const char* json_str, size_t json_len) {
  if (!m || !json_str || json_len == 0) return -1;
  char* copy = (char*)malloc(json_len + 1);
  if (!copy) return -1;
  memcpy(copy, json_str, json_len);
  copy[json_len] = 0;
  const char* jerr = NULL;
  jv* root = json_parse(copy, &jerr);
  free(copy);
  if (!root || root->type != J_OBJ) { json_free(root); return -1; }
  const jv* tier = json_get(root, "tier");
  if (tier && tier->type == J_STR) snprintf(m->build, sizeof m->build, "EUQ-%s", tier->str);
  const jv* cfg = json_get(root, "config");
  if (cfg && cfg->type == J_OBJ) {
    const jv* ve = json_get(cfg, "eos_token_id");
    if (ve && ve->type == J_NUM) m->cfg.eos_token_id = (int)ve->num;
  }
  const jv* tc = (cfg && cfg->type == J_OBJ) ? json_get(cfg, "text_config") : NULL;
  if (!tc && cfg && cfg->type == J_OBJ) tc = cfg;
  if (tc && tc->type == J_OBJ) {
    const jv* v;
    if ((v = json_get(tc, "num_hidden_layers")) && v->type == J_NUM) m->cfg.n_phys = (int)v->num;
    if ((v = json_get(tc, "hidden_size")) && v->type == J_NUM) m->cfg.hidden = (int)v->num;
    if ((v = json_get(tc, "intermediate_size")) && v->type == J_NUM) m->cfg.inter = (int)v->num;
    if ((v = json_get(tc, "num_attention_heads")) && v->type == J_NUM) m->cfg.n_head = (int)v->num;
    if ((v = json_get(tc, "num_key_value_heads")) && v->type == J_NUM) m->cfg.n_kv = (int)v->num;
    if ((v = json_get(tc, "head_dim")) && v->type == J_NUM) m->cfg.head_dim = (int)v->num;
    if ((v = json_get(tc, "d_rel")) && v->type == J_NUM) m->cfg.d_rel = (int)v->num;
    if ((v = json_get(tc, "rel_extent")) && v->type == J_NUM) m->cfg.rel_extent = (int)v->num;
    if ((v = json_get(tc, "sliding_window_size")) && v->type == J_NUM) m->cfg.swa_win = (int)v->num;
    if ((v = json_get(tc, "n_layers_per_attn_res_block")) && v->type == J_NUM) m->cfg.block_size = (int)v->num;
    if ((v = json_get(tc, "n_routed_experts")) && v->type == J_NUM) m->cfg.n_experts = (int)v->num;
    if ((v = json_get(tc, "num_experts_per_tok")) && v->type == J_NUM) m->cfg.top_k = (int)v->num;
    if ((v = json_get(tc, "vocab_size")) && v->type == J_NUM) m->cfg.vocab_padded = (int)v->num;
    if ((v = json_get(tc, "unpadded_vocab_size")) && v->type == J_NUM) m->cfg.vocab_unpadded = (int)v->num;
    if ((v = json_get(tc, "eos_token_id")) && v->type == J_NUM) m->cfg.eos_token_id = (int)v->num;
    if ((v = json_get(tc, "rms_norm_eps")) && v->type == J_NUM) m->cfg.rms_eps = (float)v->num;
    if ((v = json_get(tc, "qk_l2_clip_threshold")) && v->type == J_NUM) m->cfg.qk_l2_clip = (float)v->num;
    if ((v = json_get(tc, "rel_l2_clip_threshold")) && v->type == J_NUM) m->cfg.rel_l2_clip = (float)v->num;
    if ((v = json_get(tc, "log_scaling_n_floor")) && v->type == J_NUM) m->cfg.log_scale_floor = (int)v->num;
    if ((v = json_get(tc, "log_scaling_alpha")) && v->type == J_NUM) m->cfg.log_scale_alpha = (float)v->num;
    if ((v = json_get(tc, "mlp_gate_softcap")) && v->type == J_NUM) m->cfg.situ_beta = (float)v->num;
    if ((v = json_get(tc, "mlp_up_softcap")) && v->type == J_NUM) m->cfg.situ_lb = (float)v->num;
    if ((v = json_get(tc, "route_scale")) && v->type == J_NUM) m->cfg.route_scale = (float)v->num;
    if ((v = json_get(tc, "final_logit_softcapping")) && v->type == J_NUM) m->cfg.logit_softcap = (float)v->num;
    const jv* lli = json_get(tc, "local_layer_ids");
    if (lli && lli->type == J_ARR) {
      memset(m->cfg.is_swa, 0, sizeof m->cfg.is_swa);
      for (size_t i = 0; i < lli->n; i++) {
        int64_t id64 = -1;
        if (ink_json_num_i64(lli->items[i], &id64) && id64 >= 0 && id64 < INK_N_PHYS) m->cfg.is_swa[id64] = 1;
      }
    }
    const jv* lp = json_get(tc, "loop_config");
    if (lp && lp->type == J_OBJ) {
      if ((v = json_get(lp, "core_start")) && v->type == J_NUM) m->cfg.core_start = (int)v->num;
      if ((v = json_get(lp, "core_end")) && v->type == J_NUM) m->cfg.core_end = (int)v->num;
      if ((v = json_get(lp, "num_passes")) && v->type == J_NUM) m->cfg.num_passes = (int)v->num;
      if ((v = json_get(lp, "gate_rank")) && v->type == J_NUM) m->cfg.gate_rank = (int)v->num;
    }
  }
  const jv* mc = (cfg && cfg->type == J_OBJ) ? json_get(cfg, "mtp_config") : NULL;
  if (mc && mc->type == J_OBJ) {
    InkDsparkMeta* d = &m->dspark_cfg;
    const jv* v;
    if ((v = json_get(mc, "num_hidden_layers")) && v->type == J_NUM && v->num >= 1 && v->num <= INK_DSPARK_MAX_L) d->n_layers = (int)v->num;
    if ((v = json_get(mc, "hidden_size")) && v->type == J_NUM && v->num > 0) d->hidden = (int)v->num;
    if ((v = json_get(mc, "intermediate_size")) && v->type == J_NUM && v->num > 0) d->inter = (int)v->num;
    if ((v = json_get(mc, "num_attention_heads")) && v->type == J_NUM && v->num > 0) d->n_head = (int)v->num;
    if ((v = json_get(mc, "num_key_value_heads")) && v->type == J_NUM && v->num > 0) d->n_kv = (int)v->num;
    if ((v = json_get(mc, "head_dim")) && v->type == J_NUM && v->num > 0) d->head_dim = (int)v->num;
    if ((v = json_get(mc, "block_size")) && v->type == J_NUM && v->num >= 2 && v->num <= 32) d->block_size = (int)v->num;
    if ((v = json_get(mc, "markov_rank")) && v->type == J_NUM && v->num > 0) d->markov_rank = (int)v->num;
    if ((v = json_get(mc, "sliding_window_size")) && v->type == J_NUM && v->num > 0) {
      d->sliding_window_size = (int)v->num;
      d->swa_win = d->sliding_window_size + 1;
    }
    if ((v = json_get(mc, "rms_norm_eps")) && v->type == J_NUM && v->num > 0) d->rms_eps = (float)v->num;
    if ((v = json_get(mc, "rope_theta")) && v->type == J_NUM && v->num > 0) d->rope_theta = (float)v->num;
    if ((v = json_get(mc, "markov_head_type")) && v->type == J_STR) snprintf(d->markov_head_type, sizeof d->markov_head_type, "%s", v->str);
    const jv* dlli = json_get(mc, "local_layer_ids");
    if (dlli && dlli->type == J_ARR) {
      memset(d->is_swa, 0, sizeof d->is_swa);
      for (size_t i = 0; i < dlli->n; i++) {
        int64_t id64 = -1;
        if (ink_json_num_i64(dlli->items[i], &id64) && id64 >= 0 && id64 < INK_DSPARK_MAX_L) d->is_swa[id64] = 1;
      }
    }
    const jv* tids = json_get(mc, "target_layer_ids");
    if (tids && tids->type == J_ARR && tids->n > 0) {
      d->n_taps = 0;
      for (size_t i = 0; i < tids->n && d->n_taps < INK_DSPARK_MAX_TAPS; i++) {
        int64_t tid64 = -1;
        if (ink_json_num_i64(tids->items[i], &tid64) && tid64 >= 0) d->taps[d->n_taps++] = (int)tid64;
      }
    }
  }
  // Fail-closed validation of all parsed .eukc model & DSpark dimensions (zero SIGFPE / OOB!)
  {
    const InkCfg* c = &m->cfg;
    if (c->block_size <= 0 || c->block_size > 64
        || c->n_phys <= 0 || c->n_phys > INK_N_PHYS
        || c->core_start < 0 || c->core_end < c->core_start || c->core_end > c->n_phys
        || c->num_passes < 1 || c->num_passes > 8
        || c->hidden <= 0 || c->hidden > 16384 || (c->hidden & 63) != 0
        || c->inter <= 0 || c->inter > 32768 || (c->inter & 63) != 0
        || c->n_head <= 0 || c->n_head > 128
        || c->n_kv <= 0 || c->n_kv > c->n_head || (c->n_head % c->n_kv) != 0
        || c->head_dim <= 0 || c->head_dim > 256
        || c->n_experts <= 0 || c->n_experts > 256
        || c->top_k <= 0 || c->top_k > c->n_experts || c->top_k > 16
        || c->vocab_unpadded <= 0 || c->vocab_padded < c->vocab_unpadded || c->vocab_padded > 1048576
        || c->gate_rank <= 0 || c->gate_rank > 512
        || c->swa_win <= 0 || c->swa_win > 65536
        || !(c->rms_eps > 0.0f) || !isfinite(c->rms_eps)) {
      json_free(root);
      return -1;
    }
    int est_visits = c->core_start + c->num_passes * (c->core_end - c->core_start) + (c->n_phys - c->core_end);
    if (est_visits <= 0 || est_visits > INK_N_VISITS) {
      json_free(root);
      return -1;
    }
    const InkDsparkMeta* dm = &m->dspark_cfg;
    if (dm->n_layers < 1 || dm->n_layers > INK_DSPARK_MAX_L
        || dm->hidden <= 0 || dm->hidden > 16384
        || dm->inter <= 0 || dm->inter > 32768
        || dm->n_head <= 0 || dm->n_head > 128
        || dm->n_kv <= 0 || dm->n_kv > dm->n_head || (dm->n_head % dm->n_kv) != 0
        || dm->head_dim <= 0 || dm->head_dim > 256
        || dm->markov_rank <= 0 || dm->markov_rank > 2048) {
      json_free(root);
      return -1;
    }
  }
  ink_cfg_build_visits(&m->cfg);
  if (m->cfg.n_visits <= 0 || m->cfg.n_visits > INK_N_VISITS) {
    json_free(root);
    return -1;
  }
  json_free(root);
  return 0;
}

static void ink_rt_free(InkGpuRuntime* rt) {
  if (!rt) return;
  if (rt->minsky_enabled) { ink_minsky_pool_free(&rt->minsky); rt->minsky_enabled = 0; rt->minsky_slot = -1; }
  if (rt->dspark.ready) ink_dspark_free(&rt->dspark);
  if (rt->dspark_euq.ready) ink_dspark_euq_free(&rt->dspark_euq);
  if (rt->spec_ctrl.ready) ink_spec_ctrl_free(&rt->spec_ctrl);
  if (rt->dse_cuda.ready) ink_dse_cuda_free(&rt->dse_cuda);
  if (rt->draft_4l_exec) { cuGraphExecDestroy(rt->draft_4l_exec); rt->draft_4l_exec = NULL; }
  if (rt->draft_4l_graph) { cuGraphDestroy(rt->draft_4l_graph); rt->draft_4l_graph = NULL; }
  rt->draft_4l_graph_k = 0;
  for (int g = 0; g < 4; g++) {
    if (rt->dec_exec[g]) { cuGraphExecDestroy(rt->dec_exec[g]); rt->dec_exec[g] = NULL; }
    if (rt->dec_graph[g]) { cuGraphDestroy(rt->dec_graph[g]); rt->dec_graph[g] = NULL; }
    rt->dec_graph_ready[g] = 0;
  }
  for (int g = 0; g < 2; g++) {
    if (rt->ver_exec[g]) { cuGraphExecDestroy(rt->ver_exec[g]); rt->ver_exec[g] = NULL; }
    if (rt->ver_graph[g]) { cuGraphDestroy(rt->ver_graph[g]); rt->ver_graph[g] = NULL; }
    rt->ver_graph_ready[g] = 0;
    rt->ver_graph_m[g] = 0;
    rt->ver_graph_tree[g] = 0;
    rt->ver_graph_taps[g] = 0;
    rt->ver_graph_vexact[g] = 0;
    rt->ver_graph_exact[g] = 0;
  }
  if (rt->d_eukc_arena) {
    cuMemFree(rt->d_eukc_arena);
    rt->d_eukc_arena = 0;
  } else if (rt->d_trunk_blob) {
    cuMemFree(rt->d_trunk_blob);
    rt->d_trunk_blob = 0;
  } else {
    for (int i = 0; i < rt->meta.n_trunk; i++) if (rt->trunk[i].ptr) cuMemFree(rt->trunk[i].ptr);
  }
  if (rt->d_ctrl_f16_blob) { cuMemFree(rt->d_ctrl_f16_blob); rt->d_ctrl_f16_blob = 0; }
  if (rt->d_sec4_blob) {
    cuMemFree(rt->d_sec4_blob);
    rt->d_sec4_blob = 0;
  }
  for (int i = 0; i < rt->n_vram_exp_alloc; i++) if (rt->vram_exp_ptrs[i]) cuMemFree(rt->vram_exp_ptrs[i]);
  free(rt->vram_exp_ptrs); rt->vram_exp_ptrs = NULL; rt->n_vram_exp_alloc = 0;
  for (int i = 0; i < rt->n_host_exp_alloc; i++) if (rt->host_exp_ptrs[i]) cuMemFreeHost(rt->host_exp_ptrs[i]);
  free(rt->host_exp_ptrs); rt->host_exp_ptrs = NULL; rt->n_host_exp_alloc = 0;
  for (int l = 0; l < INK_N_PHYS; l++) {
    if (rt->d_exp_tab[l]) cuMemFree(rt->d_exp_tab[l]);
    if (rt->d_sconv_k_flip[l]) cuMemFree(rt->d_sconv_k_flip[l]);
    if (rt->d_sconv_v_flip[l]) cuMemFree(rt->d_sconv_v_flip[l]);
  }
  for (int i = 0; i < 12; i++) if (rt->d_msg_queries[i]) cuMemFree(rt->d_msg_queries[i]);
  for (int v = 0; v < INK_N_VISITS; v++) {
    if (rt->kv_k[v]) cuMemFree(rt->kv_k[v]);
    if (rt->kv_v[v]) cuMemFree(rt->kv_v[v]);
    if (rt->conv_k[v]) cuMemFree(rt->conv_k[v]);
    if (rt->conv_v[v]) cuMemFree(rt->conv_v[v]);
    if (rt->conv_a[v]) cuMemFree(rt->conv_a[v]);
    if (rt->conv_m[v]) cuMemFree(rt->conv_m[v]);
  }
  for (int b = 0; b < 8; b++) if (rt->d_blocks[b]) cuMemFree(rt->d_blocks[b]);
  for (int b = 0; b < 2; b++) if (rt->d_pre_blocks[b]) cuMemFree(rt->d_pre_blocks[b]);
  for (int b = 0; b < 4; b++) {
    if (rt->d_bank[b]) cuMemFree(rt->d_bank[b]);
    if (rt->d_taps[b]) cuMemFree(rt->d_taps[b]);
  }
  CUdeviceptr* ptrs[] = {
    &rt->d_pos, &rt->d_hnorm, &rt->d_herr, &rt->d_sync_cnt, &rt->d_ids, &rt->d_x, &rt->d_h_norm,
    &rt->d_prelude, &rt->d_bank_out, &rt->d_mixed, &rt->d_msgs,
    &rt->d_inp0, &rt->d_inp1, &rt->d_inp2, &rt->d_xq0, &rt->d_xq1, &rt->d_xq2,
    &rt->d_q, &rt->d_k, &rt->d_v, &rt->d_r, &rt->d_gate, &rt->d_sinks, &rt->d_k_dyn, &rt->d_v_dyn,
    &rt->d_rel_tbl, &rt->d_attn_out, &rt->d_o_out, &rt->d_part_o, &rt->d_part_m, &rt->d_part_l,
    &rt->d_ctrl_cat, &rt->d_ctrl_gate, &rt->d_top_idx, &rt->d_top_w, &rt->d_route_scores,
    &rt->d_moe_in, &rt->d_moe_act, &rt->d_moe_act_q8, &rt->d_moe_out, &rt->d_moe_slot_out,
    &rt->d_exp_off, &rt->d_slot_ids, &rt->d_tile_exp, &rt->d_tile_beg, &rt->d_tile_cnt, &rt->d_n_tiles,
    &rt->d_ltile_exp, &rt->d_ltile_beg, &rt->d_ltile_cnt, &rt->d_n_large,
    &rt->d_logits, &rt->d_part_v, &rt->d_part_i, &rt->d_argmax_id, &rt->d_argmax_val,
    &rt->d_scr_q, &rt->d_scr_sc, &rt->d_scr_eps, &rt->d_scr_wn, &rt->d_scr_hat, &rt->d_scr_lmax,
    &rt->d_ptc_x16[0], &rt->d_ptc_x16[1], &rt->d_ptc_x16[2],
    &rt->d_ptc_xq[0], &rt->d_ptc_xq[1], &rt->d_ptc_xq[2],
    &rt->d_ptc_xd[0], &rt->d_ptc_xd[1], &rt->d_ptc_xd[2],
    &rt->d_ptc_xs[0], &rt->d_ptc_xs[1], &rt->d_ptc_xs[2],
    &rt->d_ptc_act16, &rt->d_ptc_actq, &rt->d_ptc_actd, &rt->d_ptc_acts,
    &rt->d_ptc_part_v, &rt->d_ptc_part_i,
    &rt->d_b8_tree, &rt->d_stage_k, &rt->d_stage_v, &rt->d_stage_sconv,
    &rt->d_4l_pos, &rt->d_4l_ids
  };
  for (size_t i = 0; i < sizeof(ptrs) / sizeof(ptrs[0]); i++) if (*ptrs[i]) { cuMemFree(*ptrs[i]); *ptrs[i] = 0; }
  if (rt->ds_ev_init) {
    for (int i = 0; i < 4; i++) if (rt->ds_ev[i]) { cuEventDestroy(rt->ds_ev[i]); rt->ds_ev[i] = NULL; }
    rt->ds_ev_init = 0;
  }
  if (rt->prof_ev_init) {
    for (int i = 0; i < 640; i++) if (rt->prof_ev[i]) { cuEventDestroy(rt->prof_ev[i]); rt->prof_ev[i] = NULL; }
    rt->prof_ev_init = 0;
  }
  ink_cuda_destroy(&rt->ic);
  ink_meta_free(&rt->meta);
}

static inline int ink_fmt_mega_ok(int fmt) {
  return (fmt == INK_F_Q8ROW || fmt == INK_F_BF16 || fmt == INK_F_F32);
}

static int ink_rt_load(InkGpuRuntime* rt, const char* path, int ctx_cap, char* err, size_t err_cap) {
  memset(rt, 0, sizeof *rt);
  rt->minsky_slot = -1;
  rt->euq_rht_seed = EUQ_DEFAULT_RHT_SEED;
  rt->draft_4l_k = 4;
  rt->dspark_screen_bits = 2;
  double t_load0 = ink_now_ms();
  int is_eukc = ink_file_is_eukc(path);
  rt->is_eukc = is_eukc;

  euq_file_t ef;
  memset(&ef, 0, sizeof ef);
  if (is_eukc) {
    if (euq_open(&ef, path, EUQ_OPEN_DEFAULT, err, err_cap) != 0) return -1;
    ink_cfg_defaults(&rt->meta.cfg);
    ink_dspark_meta_defaults(&rt->meta.dspark_cfg);
    snprintf(rt->eukc_profile, sizeof rt->eukc_profile, "%s", ef.hdr.profile);
    snprintf(rt->meta.build, sizeof rt->meta.build, "%s", ef.hdr.profile);
    if (ef.meta_json && ef.hdr.meta_bytes > 0) {
      if (ink_parse_eukc_meta_json(&rt->meta, ef.meta_json, (size_t)ef.hdr.meta_bytes) != 0) {
        snprintf(err, err_cap, "failed parsing .eukc meta_json in %s", path);
        euq_close(&ef); ink_meta_free(&rt->meta); return -1;
      }
    }
    if (ink_cuda_init(&rt->ic, err, err_cap) != 0) { euq_close(&ef); ink_meta_free(&rt->meta); return -1; }
    (void)ink_cuda_init_ptc(&rt->ic);
    if (ink_cuda_init_euq(&rt->ic) != 0) {
      snprintf(err, err_cap, "failed initializing EUQ NVRTC module");
      euq_close(&ef); ink_rt_free(rt); return -1;
    }
  } else {
    if (ink_open_strata(&rt->meta, path, err, err_cap) != 0) return -1;
    ink_rt_load_companion_tokenizer(&rt->meta, path);
    if (rt->meta.n_trunk == 0) {
      snprintf(err, err_cap, "no trunk tensors found in %s", path);
      ink_meta_free(&rt->meta); return -1;
    }
    if (ink_cuda_init(&rt->ic, err, err_cap) != 0) { ink_meta_free(&rt->meta); return -1; }
    (void)ink_cuda_init_ptc(&rt->ic);
  }
  rt->kv_global_cap = ctx_cap > 0 ? ctx_cap : 8192;
  rt->max_batch = 512;
  rt->rel_tbl_cap = 128;
  const char* ex_env = getenv("LLB_EXACT");
  if (ex_env && atoi(ex_env) > 0) rt->exact_mode = 1;
  const char* ve_env = getenv("LLB_INK_VERIFY_EXACT");
  if (ve_env && atoi(ve_env) > 0) rt->verify_exact = 1;
  rt->tap_pre_visit = 1; // target_layer_ids=[5,23,41,48] = 1-indexed visit outputs (before 0-indexed visit 5,23,41)
  const char* tp_env = getenv("LLB_INK_TAP_PRE");
  if (tp_env && *tp_env) rt->tap_pre_visit = atoi(tp_env);

  // 1. Stream weights into GPU VRAM (single-file .eukc double-buffered async arena OR .strata Section 1 trunk)
  if (is_eukc) {
    uint64_t a_len = ef.hdr.arena_bytes;
    if (a_len == 0 || cuMemAlloc(&rt->d_eukc_arena, (size_t)a_len) != CUDA_SUCCESS) {
      snprintf(err, err_cap, "OOM allocating .eukc GPU arena (%.2f GiB)", a_len / 1073741824.0);
      euq_close(&ef); ink_rt_free(rt); return -1;
    }
    if (ink_stream_eukc_to_gpu_verified(path, &ef, rt->d_eukc_arena, rt->ic.stream, err, err_cap) != 0) {
      euq_close(&ef); ink_rt_free(rt); return -1;
    }
    for (uint32_t ti = 0; ti < ef.hdr.n_tensors; ti++) {
      const euq_tensor_desc_t* d = &ef.toc[ti];
      if (!euq_range_valid(d->byte_offset, d->byte_size, a_len)) {
        snprintf(err, err_cap, "OOB tensor %u (%s) in .eukc", ti, d->name);
        euq_close(&ef); ink_rt_free(rt); return -1;
      }
      if (!strcmp(d->name, "meta.tokenizer_json")) {
        uint64_t tlen64 = d->shape[0] ? d->shape[0] : (uint64_t)d->plane_size[0];
        if (tlen64 == 0ull || tlen64 > d->byte_size
            || (d->plane_size[0] > 0u && tlen64 > (uint64_t)d->plane_size[0])
            || (d->plane_size[0] > 0u && !ink_eukc_plane_ok(d, 0, a_len))
            || tlen64 > (64ull << 20)) {
          snprintf(err, err_cap, "invalid meta.tokenizer_json bounds in %s", path);
          euq_close(&ef); ink_rt_free(rt); return -1;
        }
        const void* tsrc = euq_tensor_data(&ef, d);
        if (!tsrc) {
          snprintf(err, err_cap, "null meta.tokenizer_json payload in %s", path);
          euq_close(&ef); ink_rt_free(rt); return -1;
        }
        if (tlen64 > 64ull) {
          char* tbuf = (char*)malloc((size_t)tlen64 + 1u);
          if (!tbuf) {
            snprintf(err, err_cap, "OOM allocating meta.tokenizer_json (%llu B)", (unsigned long long)tlen64);
            euq_close(&ef); ink_rt_free(rt); return -1;
          }
          memcpy(tbuf, tsrc, (size_t)tlen64);
          tbuf[tlen64] = 0;
          (void)ink_bpe_load_json(&rt->meta.bpe, tbuf);
          free(tbuf);
        }
        continue;
      }
      if (strncmp(d->name, "dspark.", 7) == 0) {
        if (d->plane_size[0] > 0u && !ink_eukc_plane_ok(d, 0, a_len)) {
          snprintf(err, err_cap, "invalid dspark tensor %s plane 0 in %s", d->name, path);
          euq_close(&ef); ink_rt_free(rt); return -1;
        }
        if (d->shape[0] > (1ull << 24) || d->shape[1] > (1ull << 24)) {
          snprintf(err, err_cap, "invalid dspark tensor %s shape in %s", d->name, path);
          euq_close(&ef); ink_rt_free(rt); return -1;
        }
        if (rt->meta.n_dspark < INK_MAX_DSPARK_T) {
          InkTensor* dt = &rt->meta.dspark[rt->meta.n_dspark++];
          memset(dt, 0, sizeof *dt);
          snprintf(dt->name, sizeof dt->name, "%s", d->name);
          dt->off   = d->byte_offset + (d->plane_size[0] ? (uint64_t)d->plane_off[0] : 0ull);
          dt->bytes = d->plane_size[0] ? (uint64_t)d->plane_size[0] : d->byte_size;
          dt->fmt   = (d->aux_param2 > 0) ? (int)d->aux_param2
                    : ((d->fmt == EUQ_FMT_Q8_SPLIT) ? INK_F_Q8ROW : (d->fmt == EUQ_FMT_BF16 ? INK_F_BF16 : INK_F_F32));
          if (d->ndim == 1) { dt->rows = 1; dt->cols = (int64_t)d->shape[0]; }
          else { dt->rows = (int64_t)d->shape[0]; dt->cols = (int64_t)d->shape[1]; }
        }
        continue;
      }
      int moe_il = -1;
      char moe_kind[8] = {0};
      if (sscanf(d->name, "model.llm.layers.%d.moe.%2s", &moe_il, moe_kind) == 2
          && moe_il >= 0 && moe_il < INK_N_PHYS
          && (!strcmp(moe_kind, "gu") || !strcmp(moe_kind, "dn"))) {
        int is_gu = !strcmp(moe_kind, "gu");
        uint64_t n_exp64 = d->shape[2] ? d->shape[2] : (uint64_t)rt->meta.cfg.n_experts;
        if (n_exp64 == 0ull || n_exp64 > 256ull
            || (is_gu && (d->shape[0] < 2ull || (d->shape[0] & 1ull) != 0ull))
            || !ink_eukc_euq_planes_ok(d, d->shape[0], d->shape[1], n_exp64, a_len)) {
          snprintf(err, err_cap, "invalid MoE EUQ tensor %s shape/planes in %s", d->name, path);
          euq_close(&ef); ink_rt_free(rt); return -1;
        }
        int n_exp = (int)n_exp64;
        InkEuqLayerMoeDescHost md;
        memset(&md, 0, sizeof md);
        md.p0        = (uint64_t)(rt->d_eukc_arena + d->byte_offset + (uint64_t)d->plane_off[0]);
        md.p1        = (uint64_t)(rt->d_eukc_arena + d->byte_offset + (uint64_t)d->plane_off[1]);
        md.p2        = d->plane_size[2] ? (uint64_t)(rt->d_eukc_arena + d->byte_offset + (uint64_t)d->plane_off[2]) : 0ull;
        md.p0_stride = (uint64_t)d->plane_size[0] / n_exp64;
        md.p1_stride = (uint64_t)d->plane_size[1] / n_exp64;
        md.p2_stride = d->plane_size[2] ? ((uint64_t)d->plane_size[2] / n_exp64) : 0ull;
        md.fmt         = (int)d->fmt;
        md.codebook_id = (int)d->aux_param0;
        md.group_size  = (int)(d->group_size ? d->group_size : 64);
        md.n_out       = is_gu ? (int)(d->shape[0] / 2ull) : (int)d->shape[0];
        md.k_in        = (int)d->shape[1];
        if (is_gu) {
          rt->euq_moe_gu[moe_il] = md;
          rt->euq_moe_gu_hblk[moe_il] = (int)(d->hadamard_blk ? d->hadamard_blk : 64);
          rt->n_exp_vram += n_exp;
        } else {
          rt->euq_moe_dn[moe_il] = md;
          rt->euq_moe_dn_hblk[moe_il] = (int)(d->hadamard_blk ? d->hadamard_blk : 64);
        }
        rt->vram_exp_bytes += d->byte_size;
        continue;
      }
      if (rt->meta.n_trunk < INK_MAX_TRUNK_T) {
        int t_euq = ((d->flags & EUQ_TFLAG_HADAMARD) != 0 && d->hadamard_blk > 0) || (d->fmt >= 20);
        if (d->shape[0] > (1ull << 24) || d->shape[1] > (1ull << 24)) {
          snprintf(err, err_cap, "invalid trunk tensor %s shape in %s", d->name, path);
          euq_close(&ef); ink_rt_free(rt); return -1;
        }
        if (t_euq) {
          if (!ink_eukc_euq_planes_ok(d, d->shape[0], d->shape[1], 1ull, a_len)) {
            snprintf(err, err_cap, "invalid EUQ trunk tensor %s planes/shape in %s", d->name, path);
            euq_close(&ef); ink_rt_free(rt); return -1;
          }
        } else {
          if (d->plane_size[0] > 0u && !ink_eukc_plane_ok(d, 0, a_len)) {
            snprintf(err, err_cap, "invalid trunk tensor %s plane 0 in %s", d->name, path);
            euq_close(&ef); ink_rt_free(rt); return -1;
          }
          if (d->plane_size[1] > 0u && !ink_eukc_plane_ok(d, 1, a_len)) {
            snprintf(err, err_cap, "invalid trunk tensor %s plane 1 in %s", d->name, path);
            euq_close(&ef); ink_rt_free(rt); return -1;
          }
          if (d->plane_size[2] > 0u && !ink_eukc_plane_ok(d, 2, a_len)) {
            snprintf(err, err_cap, "invalid trunk tensor %s plane 2 in %s", d->name, path);
            euq_close(&ef); ink_rt_free(rt); return -1;
          }
        }
        int idx = rt->meta.n_trunk++;
        InkTensor* mt = &rt->meta.trunk[idx];
        memset(mt, 0, sizeof *mt);
        snprintf(mt->name, sizeof mt->name, "%s", d->name);
        int t_fmt = t_euq ? (int)d->fmt
                  : ((d->aux_param2 > 0) ? (int)d->aux_param2
                     : ((d->fmt == EUQ_FMT_Q8_SPLIT) ? INK_F_Q8ROW : (d->fmt == EUQ_FMT_BF16 ? INK_F_BF16 : INK_F_F32)));
        uint64_t p0_off = d->plane_size[0] ? (uint64_t)d->plane_off[0] : 0ull;
        mt->off   = d->byte_offset + p0_off;
        mt->bytes = d->plane_size[0] ? (uint64_t)d->plane_size[0] : d->byte_size;
        mt->fmt   = t_fmt;
        if (d->ndim == 1) { mt->rows = 1; mt->cols = (int64_t)d->shape[0]; }
        else { mt->rows = (int64_t)d->shape[0]; mt->cols = (int64_t)d->shape[1]; }
        InkDevTensor* devt = &rt->trunk[idx];
        memset(devt, 0, sizeof *devt);
        devt->ptr          = rt->d_eukc_arena + d->byte_offset + p0_off;
        devt->ptr1         = d->plane_size[1] ? (rt->d_eukc_arena + d->byte_offset + (uint64_t)d->plane_off[1]) : 0;
        devt->ptr2         = d->plane_size[2] ? (rt->d_eukc_arena + d->byte_offset + (uint64_t)d->plane_off[2]) : 0;
        devt->fmt          = t_fmt;
        devt->rows         = mt->rows;
        devt->cols         = mt->cols;
        devt->bytes        = mt->bytes;
        devt->is_euq       = t_euq;
        devt->euq_fmt      = (int)d->fmt;
        devt->codebook_id  = (int)d->aux_param0;
        devt->group_size   = (int)(d->group_size ? d->group_size : 64);
        devt->hadamard_blk = (int)d->hadamard_blk;
        devt->rht_seed     = d->rht_seed ? d->rht_seed : EUQ_DEFAULT_RHT_SEED;
      }
    }
    if (rt->meta.n_dspark > 0) {
      rt->meta.has_dspark = 1;
      rt->meta.dspark_rank = rt->meta.dspark_cfg.markov_rank;
      ink_dspark_resolve(&rt->meta);
    }
    euq_close(&ef);
    ink_rt_load_companion_tokenizer(&rt->meta, path);
  } else {
  uint64_t s1_off = rt->meta.sections[1].file_offset;
  uint64_t s1_len = rt->meta.sections[1].byte_length;
  if (s1_len > 0 && cuMemAlloc(&rt->d_trunk_blob, (size_t)s1_len) == CUDA_SUCCESS) {
    if (ink_stream_file_to_gpu(rt->meta.fp, s1_off, rt->d_trunk_blob, s1_len) != 0) {
      snprintf(err, err_cap, "failed streaming Section 1 trunk (%llu B)", (unsigned long long)s1_len);
      ink_rt_free(rt); return -1;
    }
    for (int i = 0; i < rt->meta.n_trunk; i++) {
      const InkTensor* t = &rt->meta.trunk[i];
      if (t->off + t->bytes > s1_len) {
        snprintf(err, err_cap, "trunk tensor %s OOB in Section 1", t->name);
        ink_rt_free(rt); return -1;
      }
      memset(&rt->trunk[i], 0, sizeof rt->trunk[i]);
      rt->trunk[i].ptr   = rt->d_trunk_blob + t->off;
      rt->trunk[i].fmt   = t->fmt;
      rt->trunk[i].rows  = t->rows;
      rt->trunk[i].cols  = t->cols;
      rt->trunk[i].bytes = t->bytes;
    }
  } else {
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
      memset(&rt->trunk[i], 0, sizeof rt->trunk[i]);
      rt->trunk[i].ptr   = dp;
      rt->trunk[i].fmt   = t->fmt;
      rt->trunk[i].rows  = t->rows;
      rt->trunk[i].cols  = t->cols;
      rt->trunk[i].bytes = t->bytes;
    }
  }
  }

  // 2. Pre-resolve ALL global + per-layer tensor pointers ONCE!
  rt->t_emb   = ink_rt_tensor_alt(rt, "model.llm.embed.weight", "model.embed_tokens.weight");
  rt->t_enw   = ink_rt_tensor_alt(rt, "model.llm.embed_norm.weight", "model.embed_norm.weight");
  rt->t_fn    = ink_rt_tensor_alt(rt, "model.llm.norm.weight", "model.norm.weight");
  rt->t_lm    = ink_rt_tensor_alt(rt, "model.llm.unembed.weight", "lm_head.weight");
  rt->t_out_q = ink_rt_tensor(rt, "model.llm.attn_res.output_query");
  if (!rt->t_lm) rt->t_lm = rt->t_emb;

  // Preprocess middle-cycle cross-pass queries -> d_msg_queries[0..11] ([4, 2304] each)
  {
    const InkDevTensor* tq  = ink_rt_tensor(rt, "model.llm.middle_cycle_cross_pass_queries");
    const InkDevTensor* tkv = ink_rt_tensor(rt, "model.llm.middle_cycle_cross_pass_kv_queries");
    if (tq && tkv) {
      size_t qn = 24u * INK_HIDDEN;
      if (tq->bytes < (uint64_t)qn * 4ull || tkv->bytes < (uint64_t)qn * 4ull) {
        snprintf(err, err_cap, "truncated middle_cycle_cross_pass_queries tensor");
        ink_rt_free(rt); return -1;
      }
      float* hq  = (float*)malloc(qn * 4);
      float* hkv = (float*)malloc(qn * 4);
      float* mq  = (float*)malloc(4u * INK_HIDDEN * 4);
      if (!hq || !hkv || !mq) { free(hq); free(hkv); free(mq); snprintf(err, err_cap, "OOM msg_queries"); ink_rt_free(rt); return -1; }
      cuMemcpyDtoH(hq, tq->ptr, qn * 4);
      cuMemcpyDtoH(hkv, tkv->ptr, qn * 4);
      for (int i = 0; i < 12; i++) {
        memcpy(mq + 0 * INK_HIDDEN, hq  + (size_t)(2 * i)     * INK_HIDDEN, INK_HIDDEN * 4);
        memcpy(mq + 1 * INK_HIDDEN, hkv + (size_t)(2 * i)     * INK_HIDDEN, INK_HIDDEN * 4);
        memcpy(mq + 2 * INK_HIDDEN, hkv + (size_t)(2 * i + 1) * INK_HIDDEN, INK_HIDDEN * 4);
        memcpy(mq + 3 * INK_HIDDEN, hq  + (size_t)(2 * i + 1) * INK_HIDDEN, INK_HIDDEN * 4);
        rt->d_msg_queries[i] = ink_dalloc(4u * INK_HIDDEN * 4);
        if (!rt->d_msg_queries[i]) { free(hq); free(hkv); free(mq); snprintf(err, err_cap, "OOM d_msg_queries"); ink_rt_free(rt); return -1; }
        cuMemcpyHtoD(rt->d_msg_queries[i], mq, 4u * INK_HIDDEN * 4);
      }
      free(hq); free(hkv); free(mq);
    }
  }

  for (int ip = 0; ip < rt->meta.cfg.n_phys && ip < INK_N_PHYS; ip++) {
    InkLayerPtrs* L = &rt->layers[ip];
    int is_swa = (int)rt->meta.cfg.is_swa[ip];
    char a[160], b[160];

    snprintf(a, sizeof a, "model.llm.layers.%d.attn_norm.weight", ip);
    snprintf(b, sizeof b, "model.layers.%d.input_layernorm.weight", ip);
    L->in_ln = ink_rt_tensor_alt(rt, a, b);
    snprintf(a, sizeof a, "model.llm.layers.%d.q_input_norm.weight", ip); L->q_ln = ink_rt_tensor(rt, a);
    snprintf(a, sizeof a, "model.llm.layers.%d.k_input_norm.weight", ip); L->k_ln = ink_rt_tensor(rt, a);
    snprintf(a, sizeof a, "model.llm.layers.%d.v_input_norm.weight", ip); L->v_ln = ink_rt_tensor(rt, a);
    if (!L->q_ln) L->q_ln = L->in_ln;
    if (!L->k_ln) L->k_ln = L->in_ln;
    if (!L->v_ln) L->v_ln = L->in_ln;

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
    snprintf(a, sizeof a, "model.llm.layers.%d.attn.attn_sink_proj.weight", ip);
    snprintf(b, sizeof b, "model.llm.layers.%d.attn.sink_proj.weight", ip);
    L->ws = ink_rt_tensor_alt(rt, a, b);
    snprintf(a, sizeof a, "model.llm.layers.%d.attn.wo_ud.weight", ip);
    snprintf(b, sizeof b, "model.layers.%d.self_attn.o_proj.weight", ip);
    L->wo = ink_rt_tensor_alt(rt, a, b);

    snprintf(a, sizeof a, "model.llm.layers.%d.attn.q_l2_clip.scale", ip);
    snprintf(b, sizeof b, "model.llm.layers.%d.attn.q_scale", ip);
    L->qsc = ink_rt_tensor_alt(rt, a, b);
    L->qsc_elems = L->qsc ? (int)(L->qsc->bytes / 4) : 0;

    snprintf(a, sizeof a, "model.llm.layers.%d.attn.rel_l2_clip.scale", ip);
    snprintf(b, sizeof b, "model.llm.layers.%d.attn.r_scale", ip);
    L->rsc = ink_rt_tensor_alt(rt, a, b);
    L->rsc_elems = L->rsc ? (int)(L->rsc->bytes / 4) : 0;

    snprintf(a, sizeof a, "model.llm.layers.%d.attn.rel_logits_proj.proj", ip);
    snprintf(b, sizeof b, "model.llm.layers.%d.attn.rel_proj.weight", ip);
    L->relp = ink_rt_tensor_alt(rt, a, b);

    // K/V ShortConv static weights (+ Global [4,1024] -> flip(0).T -> [1024,4] & weight_proj!)
    if (is_swa) {
      snprintf(a, sizeof a, "model.llm.layers.%d.attn.k_sconv.weight", ip);
      snprintf(b, sizeof b, "model.llm.layers.%d.attn.k_conv.weight", ip);
      const InkDevTensor* tk = ink_rt_tensor_alt(rt, a, b);
      L->d_swk = tk ? tk->ptr : 0;
      snprintf(a, sizeof a, "model.llm.layers.%d.attn.v_sconv.weight", ip);
      snprintf(b, sizeof b, "model.llm.layers.%d.attn.v_conv.weight", ip);
      const InkDevTensor* tv = ink_rt_tensor_alt(rt, a, b);
      L->d_swv = tv ? tv->ptr : 0;
    } else {
      snprintf(a, sizeof a, "model.llm.layers.%d.attn.k_sconv.static_w", ip);
      const InkDevTensor* tk = ink_rt_tensor(rt, a);
      snprintf(a, sizeof a, "model.llm.layers.%d.attn.v_sconv.static_w", ip);
      const InkDevTensor* tv = ink_rt_tensor(rt, a);
      if (tk && tv) {
        float src[4 * 1024], dst[1024 * 4];
        if (tk->bytes < (uint64_t)sizeof(src) || tv->bytes < (uint64_t)sizeof(src)) {
          snprintf(err, err_cap, "truncated layer %d sconv static_w tensor", ip);
          ink_rt_free(rt); return -1;
        }
        cuMemcpyDtoH(src, tk->ptr, sizeof src);
        for (int c = 0; c < 1024; c++) for (int lg = 0; lg < 4; lg++) dst[c * 4 + lg] = src[(3 - lg) * 1024 + c];
        rt->d_sconv_k_flip[ip] = ink_dalloc(sizeof dst);
        cuMemcpyHtoD(rt->d_sconv_k_flip[ip], dst, sizeof dst);
        L->d_swk = rt->d_sconv_k_flip[ip];

        cuMemcpyDtoH(src, tv->ptr, sizeof src);
        for (int c = 0; c < 1024; c++) for (int lg = 0; lg < 4; lg++) dst[c * 4 + lg] = src[(3 - lg) * 1024 + c];
        rt->d_sconv_v_flip[ip] = ink_dalloc(sizeof dst);
        cuMemcpyHtoD(rt->d_sconv_v_flip[ip], dst, sizeof dst);
        L->d_swv = rt->d_sconv_v_flip[ip];
      }
      snprintf(a, sizeof a, "model.llm.layers.%d.attn.k_sconv.weight_proj", ip); L->kd_proj = ink_rt_tensor(rt, a);
      snprintf(a, sizeof a, "model.llm.layers.%d.attn.v_sconv.weight_proj", ip); L->vd_proj = ink_rt_tensor(rt, a);
    }

    snprintf(a, sizeof a, "model.llm.layers.%d.attn_sconv.weight", ip);
    snprintf(b, sizeof b, "model.llm.layers.%d.post_attn_conv.weight", ip);
    const InkDevTensor* tpa = ink_rt_tensor_alt(rt, a, b);
    L->d_pac = tpa ? tpa->ptr : 0;

    snprintf(a, sizeof a, "model.llm.layers.%d.mlp_sconv.weight", ip);
    snprintf(b, sizeof b, "model.llm.layers.%d.post_mlp_conv.weight", ip);
    const InkDevTensor* tpm = ink_rt_tensor_alt(rt, a, b);
    L->d_pmc = tpm ? tpm->ptr : 0;

    snprintf(a, sizeof a, "model.llm.layers.%d.mlp.gate.weight", ip);
    snprintf(b, sizeof b, "model.layers.%d.mlp.gate.weight", ip);
    L->rw = ink_rt_tensor_alt(rt, a, b);
    snprintf(a, sizeof a, "model.llm.layers.%d.mlp.gate.bias", ip);
    snprintf(b, sizeof b, "model.llm.layers.%d.mlp.gate.e_score_correction_bias", ip);
    L->rb = ink_rt_tensor_alt(rt, a, b);

    // 4-way loop controllers (layers 6..17)
    snprintf(a, sizeof a, "model.llm.layers.%d.controllers.attn.down_weight", ip);   L->c_attn_wd = ink_rt_tensor(rt, a);
    snprintf(a, sizeof a, "model.llm.layers.%d.controllers.attn.gain_weight", ip);   L->c_attn_wg = ink_rt_tensor(rt, a);
    snprintf(a, sizeof a, "model.llm.layers.%d.controllers.attn.forget_weight", ip); L->c_attn_wf = ink_rt_tensor(rt, a);
    snprintf(a, sizeof a, "model.llm.layers.%d.controllers.k.down_weight", ip);      L->c_k_wd    = ink_rt_tensor(rt, a);
    snprintf(a, sizeof a, "model.llm.layers.%d.controllers.k.gain_weight", ip);      L->c_k_wg    = ink_rt_tensor(rt, a);
    snprintf(a, sizeof a, "model.llm.layers.%d.controllers.k.forget_weight", ip);    L->c_k_wf    = ink_rt_tensor(rt, a);
    snprintf(a, sizeof a, "model.llm.layers.%d.controllers.v.down_weight", ip);      L->c_v_wd    = ink_rt_tensor(rt, a);
    snprintf(a, sizeof a, "model.llm.layers.%d.controllers.v.gain_weight", ip);      L->c_v_wg    = ink_rt_tensor(rt, a);
    snprintf(a, sizeof a, "model.llm.layers.%d.controllers.v.forget_weight", ip);    L->c_v_wf    = ink_rt_tensor(rt, a);
    snprintf(a, sizeof a, "model.llm.layers.%d.controllers.mlp.down_weight", ip);    L->c_mlp_wd  = ink_rt_tensor(rt, a);
    snprintf(a, sizeof a, "model.llm.layers.%d.controllers.mlp.gain_weight", ip);    L->c_mlp_wg  = ink_rt_tensor(rt, a);
    snprintf(a, sizeof a, "model.llm.layers.%d.controllers.mlp.forget_weight", ip);  L->c_mlp_wf  = ink_rt_tensor(rt, a);

    if (ip > 0) {
      snprintf(a, sizeof a, "model.llm.attn_res.attn_queries.%d", ip - 1);
      L->q_attn_res = ink_rt_tensor(rt, a);
    }
    snprintf(a, sizeof a, "model.llm.attn_res.mlp_queries.%d", ip);
    L->q_mlp_res = ink_rt_tensor(rt, a);

    L->mega_proj_ok = (L->wq && L->wk && L->wv && L->wr && L->wg && L->ws
      && ink_fmt_mega_ok(L->wq->fmt) && ink_fmt_mega_ok(L->wk->fmt) && ink_fmt_mega_ok(L->wv->fmt)
      && ink_fmt_mega_ok(L->wr->fmt) && ink_fmt_mega_ok(L->wg->fmt) && ink_fmt_mega_ok(L->ws->fmt)
      && (!L->kd_proj || ink_fmt_mega_ok(L->kd_proj->fmt))
      && (!L->vd_proj || ink_fmt_mega_ok(L->vd_proj->fmt)));
    L->wo_m1_ok = (L->wo && ink_fmt_mega_ok(L->wo->fmt));
  }

  // 3. Upload Section 4 MoE experts (.strata) OR bind EUQ-LoopMix per-layer hblk + pack FP16 controllers/routers (.eukc)!
  size_t free_vram = 0, total_vram = 0;
  cuMemGetInfo(&free_vram, &total_vram);
  if (is_eukc) {
    uint64_t f16_elems = 0;
    for (int ip = 0; ip < rt->meta.cfg.n_phys && ip < INK_N_PHYS; ip++) {
      InkLayerPtrs* L = &rt->layers[ip];
      rt->euq_attn_hblk[ip] = (L->wq && L->wq->hadamard_blk > 0) ? L->wq->hadamard_blk : 64;
      rt->euq_wo_hblk[ip]   = (L->wo && L->wo->hadamard_blk > 0) ? L->wo->hadamard_blk : 64;
      if (L->wq && L->wq->rht_seed) rt->euq_rht_seed = L->wq->rht_seed;
      const InkDevTensor* cs[16] = {
        L->rw, L->ws, L->kd_proj, L->vd_proj,
        L->c_attn_wd, L->c_attn_wg, L->c_attn_wf,
        L->c_k_wd,    L->c_k_wg,    L->c_k_wf,
        L->c_v_wd,    L->c_v_wg,    L->c_v_wf,
        L->c_mlp_wd,  L->c_mlp_wg,  L->c_mlp_wf
      };
      for (int k = 0; k < 16; k++) {
        if (!cs[k] || cs[k]->fmt != INK_F_F32) continue;
        if (cs[k]->rows <= 0 || cs[k]->cols <= 0 || cs[k]->rows > 65536 || cs[k]->cols > 65536) {
          snprintf(err, err_cap, "invalid F32 aux tensor shape at layer %d", ip);
          ink_rt_free(rt); return -1;
        }
        uint64_t nel = (uint64_t)cs[k]->rows * (uint64_t)cs[k]->cols;
        if (nel > (uint64_t)INT32_MAX || cs[k]->bytes < nel * 4ull || f16_elems > (256ull << 20) - nel) {
          snprintf(err, err_cap, "truncated/overflowed F32 aux tensor at layer %d", ip);
          ink_rt_free(rt); return -1;
        }
        f16_elems += nel;
      }
    }
    if (f16_elems > 0 && rt->ic.euq_ready && cuMemAlloc(&rt->d_ctrl_f16_blob, (size_t)(f16_elems * 2ull)) == CUDA_SUCCESS) {
      size_t off_e = 0;
      for (int ip = 0; ip < rt->meta.cfg.n_phys && ip < INK_N_PHYS; ip++) {
        InkLayerPtrs* L = &rt->layers[ip];
        const InkDevTensor* src_t[16] = {
          L->rw, L->ws, L->kd_proj, L->vd_proj,
          L->c_attn_wd, L->c_attn_wg, L->c_attn_wf,
          L->c_k_wd,    L->c_k_wg,    L->c_k_wf,
          L->c_v_wd,    L->c_v_wg,    L->c_v_wf,
          L->c_mlp_wd,  L->c_mlp_wg,  L->c_mlp_wf
        };
        CUdeviceptr* dst_p[16] = {
          &L->rw_f16, &L->ws_f16, &L->kd_proj_f16, &L->vd_proj_f16,
          &L->c_attn_wd_f16, &L->c_attn_wg_f16, &L->c_attn_wf_f16,
          &L->c_k_wd_f16,    &L->c_k_wg_f16,    &L->c_k_wf_f16,
          &L->c_v_wd_f16,    &L->c_v_wg_f16,    &L->c_v_wf_f16,
          &L->c_mlp_wd_f16,  &L->c_mlp_wg_f16,  &L->c_mlp_wf_f16
        };
        for (int k = 0; k < 16; k++) {
          if (!src_t[k] || src_t[k]->fmt != INK_F_F32) continue;
          int nel = (int)((uint64_t)src_t[k]->rows * (uint64_t)src_t[k]->cols);
          CUdeviceptr dp = rt->d_ctrl_f16_blob + off_e * 2u;
          *dst_p[k] = dp;
          void* acv[] = { (void*)&src_t[k]->ptr, &dp, &nel };
          cuLaunchKernel(rt->ic.fn_euq_f32_to_f16, (unsigned)((nel + 255) / 256), 1, 1, 256, 1, 1, 0, rt->ic.stream, acv, NULL);
          off_e += (size_t)nel;
        }
      }
      cuStreamSynchronize(rt->ic.stream);
    }
  } else {
  //    CRITICAL: Section 3 directory is NOT sorted by expert_id -> index by (il * n_exp + e->expert_id)!
  size_t kv_bytes = (size_t)rt->meta.cfg.n_global_visits * rt->kv_global_cap * 1024 * 4
                  + (size_t)rt->meta.cfg.n_swa_visits * 1024 * 1024 * 4;
  size_t reserve = kv_bytes + (900ull << 20); // KV + activations + screening plane + CUDA overhead
  size_t vram_budget = free_vram > reserve ? (free_vram - reserve) : 0;

  uint64_t s4_off = rt->meta.sections[4].file_offset;
  uint64_t s4_len = rt->meta.sections[4].byte_length;
  int n_phys = rt->meta.cfg.n_phys, n_exp = rt->meta.cfg.n_experts;
  InkExpDevHost* host_tab = (InkExpDevHost*)calloc((size_t)n_phys * n_exp, sizeof(InkExpDevHost));
  if (!host_tab) { snprintf(err, err_cap, "OOM for expert table"); ink_rt_free(rt); return -1; }

  if (s4_len > 0 && s4_len <= vram_budget && cuMemAlloc(&rt->d_sec4_blob, (size_t)s4_len) == CUDA_SUCCESS) {
    if (ink_stream_file_to_gpu(rt->meta.fp, s4_off, rt->d_sec4_blob, s4_len) != 0) {
      free(host_tab); snprintf(err, err_cap, "failed streaming Section 4 experts (%llu B)", (unsigned long long)s4_len);
      ink_rt_free(rt); return -1;
    }
    for (int idx = 0; idx < rt->meta.n_experts_dir; idx++) {
      const InkExpertDirEntry* e = &rt->meta.experts[idx];
      int il = idx / n_exp;
      int eid = (int)e->expert_id;
      if (il < 0 || il >= n_phys || eid < 0 || eid >= n_exp) continue;
      if (e->body_offset + e->body_bytes > s4_len) {
        free(host_tab); snprintf(err, err_cap, "expert %d OOB in Section 4", idx);
        ink_rt_free(rt); return -1;
      }
      host_tab[(size_t)il * n_exp + eid] = (InkExpDevHost){
        (uint64_t)(rt->d_sec4_blob + e->body_offset), e->dn_offset, e->gu_code_id, e->dn_code_id, 0
      };
      rt->vram_exp_bytes += e->body_bytes;
      rt->n_exp_vram++;
    }
  } else {
    rt->vram_exp_ptrs = (CUdeviceptr*)calloc((size_t)(rt->meta.n_experts_dir > 0 ? rt->meta.n_experts_dir : 1), sizeof(CUdeviceptr));
    rt->host_exp_ptrs = (void**)calloc((size_t)(rt->meta.n_experts_dir > 0 ? rt->meta.n_experts_dir : 1), sizeof(void*));
    if (!rt->vram_exp_ptrs || !rt->host_exp_ptrs) {
      free(host_tab); snprintf(err, err_cap, "OOM for tiered expert ptrs"); ink_rt_free(rt); return -1;
    }
    for (int k = 0; k < rt->meta.n_experts_dir; k++) {
      int idx = rt->meta.vram_order ? (int)rt->meta.vram_order[k] : k;
      if (idx < 0 || idx >= rt->meta.n_experts_dir) continue;
      const InkExpertDirEntry* e = &rt->meta.experts[idx];
      int il = idx / n_exp, eid = (int)e->expert_id;
      if (il < 0 || il >= n_phys || eid < 0 || eid >= n_exp) continue;
      size_t nb = (size_t)e->body_bytes;
      CUdeviceptr dp = 0;
      if (rt->vram_exp_bytes + nb <= vram_budget && cuMemAlloc(&dp, nb) == CUDA_SUCCESS) {
        void* tmp = malloc(nb);
        if (!tmp || ink_read_at(&rt->meta, s4_off + e->body_offset, tmp, nb) != 0) {
          free(tmp); cuMemFree(dp); snprintf(err, err_cap, "failed reading expert %d", idx);
          free(host_tab); ink_rt_free(rt); return -1;
        }
        cuMemcpyHtoD(dp, tmp, nb);
        free(tmp);
        rt->vram_exp_ptrs[rt->n_vram_exp_alloc++] = dp;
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
      host_tab[(size_t)il * n_exp + eid] = (InkExpDevHost){ (uint64_t)dp, e->dn_offset, e->gu_code_id, e->dn_code_id, 0 };
    }
  }

  for (int l = 0; l < n_phys; l++) {
    rt->d_exp_tab[l] = ink_dalloc((size_t)n_exp * sizeof(InkExpDevHost));
    cuMemcpyHtoD(rt->d_exp_tab[l], host_tab + (size_t)l * n_exp, (size_t)n_exp * sizeof(InkExpDevHost));
    int all_s23_sf4 = 1, all_sk_hi = 1, all_mx8_sf4 = 1;
    uint8_t c0 = host_tab[(size_t)l * n_exp].dn_code;
    int ok_fast = (c0 == INK_F_SF4 || c0 == INK_F_MX8 || (c0 >= INK_F_S2 && c0 <= INK_F_S8));
    for (int e = 0; e < n_exp; e++) {
      const InkExpDevHost* eh = &host_tab[(size_t)l * n_exp + e];
      uint8_t g = eh->gu_code, d = eh->dn_code;
      if (!(g == 2 || g == 3 || g == 15) || !(d == 2 || d == 3 || d == 15)) all_s23_sf4 = 0;
      if (!(g == 4 || g == 5 || g == 6 || g == 8 || g == 15) || !(d == 4 || d == 5 || d == 6 || d == 8 || d == 15)) all_sk_hi = 0;
      if (!(g == 15 || g == 16) || !(d == 15 || d == 16)) all_mx8_sf4 = 0;
      if (d != c0 || !(g == INK_F_SF4 || g == INK_F_MX8 || (g >= INK_F_S2 && g <= INK_F_S8))) ok_fast = 0;
    }
    if (all_mx8_sf4)      rt->exp_tier[l] = INK_MOE_TIER_MX8_SF4;
    else if (all_s23_sf4) rt->exp_tier[l] = INK_MOE_TIER_S23_SF4;
    else if (all_sk_hi)   rt->exp_tier[l] = INK_MOE_TIER_SK_HI;
    else                  rt->exp_tier[l] = INK_MOE_TIER_GENERIC;
    rt->exp_fast_ok[l] = (uint8_t)ok_fast;
  }
  free(host_tab);
  }

  // 4. Allocate 48-visit KV caches + ShortConv4 states + activation scratch + Wave 2 tap/PTC/staging buffers
  size_t free_pre_scr = 0, tot_pre_scr = 0;
  cuMemGetInfo(&free_pre_scr, &tot_pre_scr);
  if (free_pre_scr < (1500ull << 20)) rt->max_batch = 128;
  for (int v = 0; v < rt->meta.cfg.n_visits; v++) {
    int cap = rt->meta.cfg.visit_is_swa[v] ? INK_SWA_WIN : rt->kv_global_cap;
    rt->kv_k[v] = ink_dalloc((size_t)cap * 1024 * 2);
    rt->kv_v[v] = ink_dalloc((size_t)cap * 1024 * 2);
    rt->conv_k[v] = ink_dalloc(3 * 1024 * 4);
    rt->conv_v[v] = ink_dalloc(3 * 1024 * 4);
    rt->conv_a[v] = ink_dalloc(3 * INK_HIDDEN * 4);
    rt->conv_m[v] = ink_dalloc(3 * INK_HIDDEN * 4);
    rt->kv_commit_tbl.k_ptr[v]  = (uint64_t)rt->kv_k[v];
    rt->kv_commit_tbl.v_ptr[v]  = (uint64_t)rt->kv_v[v];
    rt->kv_commit_tbl.cap[v]    = cap;
    rt->kv_commit_tbl.is_swa[v] = (uint8_t)rt->meta.cfg.visit_is_swa[v];
    rt->sconv_commit_tbl.ck[v]  = (uint64_t)rt->conv_k[v];
    rt->sconv_commit_tbl.cv[v]  = (uint64_t)rt->conv_v[v];
    rt->sconv_commit_tbl.ca[v]  = (uint64_t)rt->conv_a[v];
    rt->sconv_commit_tbl.cm[v]  = (uint64_t)rt->conv_m[v];
    rt->dse_kv_commit_tbl.k_ptr[v]  = (uint64_t)rt->kv_k[v];
    rt->dse_kv_commit_tbl.v_ptr[v]  = (uint64_t)rt->kv_v[v];
    rt->dse_kv_commit_tbl.cap[v]    = cap;
    rt->dse_kv_commit_tbl.is_swa[v] = (uint8_t)rt->meta.cfg.visit_is_swa[v];
    rt->dse_sconv_commit_tbl.ck[v]  = (uint64_t)rt->conv_k[v];
    rt->dse_sconv_commit_tbl.cv[v]  = (uint64_t)rt->conv_v[v];
    rt->dse_sconv_commit_tbl.ca[v]  = (uint64_t)rt->conv_a[v];
    rt->dse_sconv_commit_tbl.cm[v]  = (uint64_t)rt->conv_m[v];
  }
  const int MMAX = rt->max_batch;
  rt->d_pos      = ink_dalloc(4);
  rt->d_hnorm    = ink_dalloc((size_t)MMAX * 4);
  rt->d_herr     = ink_dalloc((size_t)MMAX * 4);
  rt->d_sync_cnt = ink_dalloc(256);
  if (rt->d_sync_cnt) cuMemsetD8(rt->d_sync_cnt, 0, 256);
  rt->d_4l_pos   = ink_dalloc(4);
  rt->d_4l_ids   = ink_dalloc(16 * 4);
  rt->d_ids      = ink_dalloc((size_t)MMAX * 4);
  rt->d_x        = ink_dalloc((size_t)MMAX * INK_HIDDEN * 4);
  rt->d_h_norm   = ink_dalloc((size_t)MMAX * INK_HIDDEN * 4);
  rt->d_prelude  = ink_dalloc((size_t)MMAX * INK_HIDDEN * 4);
  rt->d_bank_out = ink_dalloc((size_t)MMAX * INK_HIDDEN * 4);
  for (int b = 0; b < 8; b++) rt->d_blocks[b]     = ink_dalloc((size_t)MMAX * INK_HIDDEN * 4);
  for (int b = 0; b < 2; b++) rt->d_pre_blocks[b] = ink_dalloc((size_t)MMAX * INK_HIDDEN * 4);
  for (int b = 0; b < 4; b++) {
    rt->d_bank[b] = ink_dalloc((size_t)MMAX * INK_HIDDEN * 4);
    rt->d_taps[b] = ink_dalloc((size_t)MMAX * INK_HIDDEN * 4);
  }
  rt->d_mixed    = ink_dalloc(4ull * MMAX * INK_HIDDEN * 4);
  rt->d_msgs     = ink_dalloc(4ull * MMAX * INK_HIDDEN * 4);
  rt->d_inp0     = ink_dalloc((size_t)MMAX * INK_HIDDEN * 4);
  rt->d_inp1     = ink_dalloc((size_t)MMAX * INK_HIDDEN * 4);
  rt->d_inp2     = ink_dalloc((size_t)MMAX * INK_HIDDEN * 4);
  rt->d_xq0      = ink_dalloc((size_t)MMAX * (3072 / 32) * INK_Q8_1_BYTES);
  rt->d_xq1      = ink_dalloc((size_t)MMAX * (3072 / 32) * INK_Q8_1_BYTES);
  rt->d_xq2      = ink_dalloc((size_t)MMAX * (3072 / 32) * INK_Q8_1_BYTES);
  rt->d_q        = ink_dalloc((size_t)MMAX * 24 * 128 * 4);
  rt->d_k        = ink_dalloc((size_t)MMAX * 1024 * 4);
  rt->d_v        = ink_dalloc((size_t)MMAX * 1024 * 4);
  rt->d_r        = ink_dalloc((size_t)MMAX * 24 * 16 * 4);
  rt->d_gate     = ink_dalloc((size_t)MMAX * 24 * 128 * 4);
  rt->d_sinks    = ink_dalloc((size_t)MMAX * 24 * 4);
  rt->d_k_dyn    = ink_dalloc((size_t)MMAX * 32 * 4);
  rt->d_v_dyn    = ink_dalloc((size_t)MMAX * 32 * 4);
  rt->d_rel_tbl  = ink_dalloc((size_t)rt->rel_tbl_cap * 24 * 1025 * 4);
  rt->d_attn_out = ink_dalloc((size_t)MMAX * 24 * 128 * 4);
  rt->d_o_out    = ink_dalloc((size_t)MMAX * INK_HIDDEN * 4);
  rt->d_part_o   = ink_dalloc(16 * 24 * 16 * 128 * 4);
  rt->d_part_m   = ink_dalloc(16 * 24 * 16 * 4);
  rt->d_part_l   = ink_dalloc(16 * 24 * 16 * 4);
  rt->d_ctrl_cat = ink_dalloc(3ull * MMAX * 2 * INK_HIDDEN * 4);
  rt->d_ctrl_gate= ink_dalloc(3ull * MMAX * INK_GATE_RANK * 4);
  rt->d_top_idx  = ink_dalloc((size_t)MMAX * 8 * 4);
  rt->d_top_w    = ink_dalloc((size_t)MMAX * 8 * 4);
  rt->d_route_scores = ink_dalloc((size_t)MMAX * 256 * 4);
  rt->d_moe_in   = ink_dalloc((size_t)MMAX * INK_HIDDEN * 4);
  rt->d_moe_act  = ink_dalloc((size_t)MMAX * 8 * INK_INTER * 4);
  rt->d_moe_act_q8 = ink_dalloc((size_t)MMAX * 8 * 36 * INK_Q8_1_BYTES);
  rt->d_moe_out      = ink_dalloc((size_t)MMAX * INK_HIDDEN * 4);
  rt->d_moe_slot_out = ink_dalloc(128ull * 8 * INK_HIDDEN * 4);
  rt->d_exp_off  = ink_dalloc(129 * 4);
  rt->d_slot_ids = ink_dalloc((size_t)MMAX * 8 * 4);
  rt->d_tile_exp  = ink_dalloc((size_t)(MMAX * 8 + 128) * 4);
  rt->d_tile_beg  = ink_dalloc((size_t)(MMAX * 8 + 128) * 4);
  rt->d_tile_cnt  = ink_dalloc((size_t)(MMAX * 8 + 128) * 4);
  rt->d_n_tiles   = ink_dalloc(4);
  rt->d_ltile_exp = ink_dalloc((size_t)(MMAX * 8 + 128) * 4);
  rt->d_ltile_beg = ink_dalloc((size_t)(MMAX * 8 + 128) * 4);
  rt->d_ltile_cnt = ink_dalloc((size_t)(MMAX * 8 + 128) * 4);
  rt->d_n_large   = ink_dalloc(4);
  rt->dspark_beam_width = 4;
  rt->dspark_adaptive_ratio = 0.0f;
  rt->moe_split_thr = 3;
  {
    const char* b_env = getenv("LLB_INK_DSPARK_BEAM");
    if (b_env && atoi(b_env) >= 1 && atoi(b_env) <= 4) rt->dspark_beam_width = atoi(b_env);
    const char* r_env = getenv("LLB_INK_DSPARK_RATIO");
    if (r_env && *r_env) rt->dspark_adaptive_ratio = (float)atof(r_env);
    const char* s_env = getenv("LLB_INK_MOE_SPLIT_THR");
    if (s_env && *s_env) rt->moe_split_thr = atoi(s_env);
  }
  // Only allocate 16 rows of logits (12.8 MB instead of 103 MB!) unless larger batch requests full logits
  rt->d_logits   = ink_dalloc(16ull * rt->meta.cfg.vocab_padded * 4);
  rt->d_part_v   = ink_dalloc(1024 * 4);
  rt->d_part_i   = ink_dalloc(1024 * 4);
  rt->d_argmax_id  = ink_dalloc((size_t)MMAX * 4);
  rt->d_argmax_val = ink_dalloc((size_t)MMAX * 4);
  rt->d_ptc_part_v = ink_dalloc(16ull * 656 * 4);
  rt->d_ptc_part_i = ink_dalloc(16ull * 656 * 4);
  // Wave 2 TensorCore Prefill & Low-M scratch
  if (rt->ic.ptc_ready) {
    for (int s = 0; s < 3; s++) {
      rt->d_ptc_x16[s] = ink_dalloc((size_t)MMAX * 3072 * 2);
      rt->d_ptc_xq[s]  = ink_dalloc((size_t)MMAX * 3072);
      rt->d_ptc_xd[s]  = ink_dalloc((size_t)MMAX * 48 * 4);
      rt->d_ptc_xs[s]  = ink_dalloc((size_t)MMAX * 48 * 4);
    }
    rt->d_ptc_act16  = ink_dalloc((size_t)MMAX * 8 * INK_INTER * 2);
    rt->d_ptc_actq   = ink_dalloc((size_t)MMAX * 8 * INK_INTER);
    rt->d_ptc_actd   = ink_dalloc((size_t)MMAX * 8 * 18 * 4);
    rt->d_ptc_acts   = ink_dalloc((size_t)MMAX * 8 * 18 * 4);
  }
  // Static 16-node tree descriptor: nodes 0..7 = exact linear Block-8 chain;
  // nodes 8..14 = valid second depth-1..7 branch off root 0; node 15 = depth-1 branch off root 0
  // (safe for ALL M in 2..16 including `--prof-verify 16`!).
  {
    InkDsparkTree b8;
    memset(&b8, 0, sizeof b8);
    b8.M = INK_DS_MAX_TREE;
    for (int m = 0; m < 8; m++) {
      b8.parent[m] = (int8_t)(m - 1);
      b8.depth[m]  = (uint8_t)m;
      for (int d = 0; d <= m; d++) b8.anc[m * 8 + d] = (uint8_t)d;
    }
    for (int m = 8; m < 15; m++) {
      b8.parent[m] = (int8_t)((m == 8) ? 0 : (m - 1));
      b8.depth[m]  = (uint8_t)(m - 7);
      b8.anc[m * 8 + 0] = 0u;
      for (int d = 1; d <= (int)b8.depth[m]; d++) b8.anc[m * 8 + d] = (uint8_t)(7 + d);
    }
    b8.parent[15] = 0;
    b8.depth[15]  = 1u;
    b8.anc[15 * 8 + 0] = 0u;
    b8.anc[15 * 8 + 1] = 15u;
    for (int m = 0; m < INK_DS_MAX_TREE; m++) {
      for (int lg = 0; lg < 3; lg++) {
        int dk = (int)b8.depth[m] - 1 - lg;
        b8.sconv_lag[m * 3 + lg] = (dk >= 0) ? (int8_t)b8.anc[m * 8 + dk] : (int8_t)dk;
      }
    }
    rt->d_b8_tree = ink_dalloc(sizeof b8);
    if (rt->d_b8_tree) cuMemcpyHtoD(rt->d_b8_tree, &b8, sizeof b8);
  }

  // 5. Build Universal Exact 2-Stage Cauchy-Schwarz Screened Unembed Index (only for non-EUQ .strata!)
  if (!is_eukc && rt->t_lm && (rt->t_lm->fmt == INK_F_BF16 || rt->t_lm->fmt == INK_F_Q8ROW
                   || (rt->t_lm->fmt >= INK_F_S4 && rt->t_lm->fmt <= INK_F_S8))) {
    int want_scr = (rt->t_lm->fmt == INK_F_BF16) ? INK_SCR_I8_DP4A : INK_SCR_OFF;
    const char* senv = getenv("LLB_INK_SCREEN");
    if (senv) {
      if (!strcmp(senv, "off") || !strcmp(senv, "0")) want_scr = INK_SCR_OFF;
      else if (!strcmp(senv, "i8")) want_scr = INK_SCR_I8_DP4A;
      else if (!strcmp(senv, "bf16i8") && rt->t_lm->fmt == INK_F_BF16) want_scr = INK_SCR_BF16_I8;
      else if (!strcmp(senv, "i4")) want_scr = INK_SCR_I4_DP4A;
    }
    int V = rt->meta.cfg.vocab_unpadded, D = INK_HIDDEN, lfmt = rt->t_lm->fmt, ntot = (int)rt->t_lm->rows;
    if (want_scr == INK_SCR_I4_DP4A) {
      rt->d_scr_q    = ink_dalloc((size_t)V * (D >> 5) * 16);
      rt->d_scr_sc   = ink_dalloc((size_t)V * (D >> 5) * 2);
      rt->d_scr_eps  = ink_dalloc((size_t)V * 4);
      rt->d_scr_wn   = ink_dalloc((size_t)V * 4);
      rt->d_scr_hat  = ink_dalloc((size_t)V * 4);
      rt->d_scr_lmax = ink_dalloc(4);
      if (rt->d_scr_q && rt->d_scr_sc && rt->d_scr_eps && rt->d_scr_wn && rt->d_scr_hat && rt->d_scr_lmax) {
        void* ab[] = { (void*)&rt->t_lm->ptr, &lfmt, &ntot, &rt->d_scr_q, &rt->d_scr_sc, &rt->d_scr_eps, &rt->d_scr_wn, &V, &D };
        cuLaunchKernel(rt->ic.fn_scr_build_i4, (unsigned)((V + 7) / 8), 1, 1, 256, 1, 1, 0, rt->ic.stream, ab, NULL);
        cuStreamSynchronize(rt->ic.stream);
        rt->screen_mode = INK_SCR_I4_DP4A;
      }
    } else if (want_scr == INK_SCR_I8_DP4A) {
      rt->d_scr_q    = ink_dalloc((size_t)V * D);
      rt->d_scr_sc   = ink_dalloc((size_t)V * 4);
      rt->d_scr_eps  = ink_dalloc((size_t)V * 4);
      rt->d_scr_wn   = ink_dalloc((size_t)V * 4);
      rt->d_scr_hat  = ink_dalloc((size_t)V * 4);
      rt->d_scr_lmax = ink_dalloc(4);
      if (rt->d_scr_q && rt->d_scr_sc && rt->d_scr_eps && rt->d_scr_wn && rt->d_scr_hat && rt->d_scr_lmax) {
        void* ab[] = { (void*)&rt->t_lm->ptr, &lfmt, &ntot, &rt->d_scr_q, &rt->d_scr_sc, &rt->d_scr_eps, &rt->d_scr_wn, &V, &D };
        cuLaunchKernel(rt->ic.fn_scr_build_i8_any, (unsigned)((V + 7) / 8), 1, 1, 256, 1, 1, 0, rt->ic.stream, ab, NULL);
        cuStreamSynchronize(rt->ic.stream);
        rt->screen_mode = INK_SCR_I8_DP4A;
      }
    } else if (want_scr == INK_SCR_BF16_I8 && lfmt == INK_F_BF16) {
      rt->d_scr_q    = ink_dalloc((size_t)V * D);
      rt->d_scr_sc   = ink_dalloc((size_t)V * 4);
      rt->d_scr_eps  = ink_dalloc((size_t)V * 4);
      rt->d_scr_hat  = ink_dalloc((size_t)V * 4);
      rt->d_scr_lmax = ink_dalloc(4);
      if (rt->d_scr_q && rt->d_scr_sc && rt->d_scr_eps && rt->d_scr_hat && rt->d_scr_lmax) {
        void* ab[] = { (void*)&rt->t_lm->ptr, &rt->d_scr_q, &rt->d_scr_sc, &rt->d_scr_eps, &V, &D };
        cuLaunchKernel(rt->ic.fn_scr_build_bf16, (unsigned)((V + 7) / 8), 1, 1, 256, 1, 1, 0, rt->ic.stream, ab, NULL);
        cuStreamSynchronize(rt->ic.stream);
        rt->screen_mode = INK_SCR_BF16_I8;
      }
    }
  }

  size_t free_after = 0;
  cuMemGetInfo(&free_after, &total_vram);
  rt->load_ms = ink_now_ms() - t_load0;
  static const char* scr_names[4] = { "off", "i4-dp4a", "i8-dp4a", "bf16-i8" };
  fprintf(stderr, "engine_gpu --inkling: loaded %s in %.2fs (sm_%d%d %s) | trunk=%d | experts=%d VRAM (%.2f GiB) + %d host (%.2f GiB) | screen=%s | VRAM free=%.2f/%.2f GiB\n",
    path, rt->load_ms * 1e-3, rt->ic.sm_maj, rt->ic.sm_min, is_eukc ? rt->eukc_profile : "roofline", rt->meta.n_trunk,
    rt->n_exp_vram, rt->vram_exp_bytes / 1073741824.0,
    rt->n_exp_host, rt->host_exp_bytes / 1073741824.0,
    is_eukc ? "euq-lm4" : scr_names[rt->screen_mode & 3], free_after / 1073741824.0, total_vram / 1073741824.0);
  return 0;
}

static int ink_rt_ensure_spec_staging(InkGpuRuntime* rt, char* err, size_t err_cap) {
  if (!rt->d_stage_k) {
    rt->d_stage_k     = ink_dalloc((size_t)INK_N_VISITS * INK_DS_MAX_TREE * 1024 * 4);
    rt->d_stage_v     = ink_dalloc((size_t)INK_N_VISITS * INK_DS_MAX_TREE * 1024 * 4);
    rt->d_stage_sconv = ink_dalloc((size_t)INK_N_VISITS * INK_DS_MAX_TREE * 6656 * 4);
    if (!rt->d_stage_k || !rt->d_stage_v || !rt->d_stage_sconv) {
      snprintf(err, err_cap, "spec: OOM allocating zero-mutation staging buffers (25.5 MiB)");
      return -1;
    }
  }
  return 0;
}

static int ink_rt_ensure_dse_cuda(InkGpuRuntime* rt, char* err, size_t err_cap) {
  if (rt->dse_cuda.ready) return 0;
  return ink_dse_cuda_init(&rt->dse_cuda, rt->ic.ctx, rt->ic.stream, err, err_cap);
}

static void ink_rt_invalidate_ver_graphs(InkGpuRuntime* rt) {
  if (!rt) return;
  for (int g = 0; g < 2; g++) {
    if (rt->ver_exec[g]) { cuGraphExecDestroy(rt->ver_exec[g]); rt->ver_exec[g] = NULL; }
    if (rt->ver_graph[g]) { cuGraphDestroy(rt->ver_graph[g]); rt->ver_graph[g] = NULL; }
    rt->ver_graph_ready[g] = 0;
    rt->ver_graph_m[g] = 0;
    rt->ver_graph_tree[g] = 0;
    rt->ver_graph_taps[g] = 0;
    rt->ver_graph_vexact[g] = 0;
    rt->ver_graph_exact[g] = 0;
  }
}

static int ink_rt_init_dspark_ex(
    InkGpuRuntime* rt, int mode, int tree_max_n, int backend, int screen_bits, int k_cand,
    char* err, size_t err_cap) {
  if (!rt) return -1;
  ink_rt_invalidate_ver_graphs(rt);
  if (mode <= 0 || rt->exact_mode || !rt->meta.has_dspark) {
    rt->dspark_mode = 0;
    return 0;
  }
  if (!rt->t_emb || !rt->t_enw || !rt->t_lm) {
    snprintf(err, err_cap, "dspark: missing target embed/unembed tensors");
    rt->dspark_mode = 0;
    return -1;
  }
  if (tree_max_n < 2) tree_max_n = 16;
  if (tree_max_n > INK_DS_MAX_TREE) tree_max_n = INK_DS_MAX_TREE;
  if (ink_rt_ensure_spec_staging(rt, err, err_cap) != 0) { rt->dspark_mode = 0; return -1; }

  CUdeviceptr sec1_base = rt->is_eukc ? rt->d_eukc_arena : rt->d_trunk_blob;
  int lm_fmt = rt->t_lm->is_euq ? rt->t_lm->euq_fmt : rt->t_lm->fmt;

  if (backend == 1) {
    // Sub-0.46ms EUQ-H4 DSpark + Zero-Sync InkSpecController!
    if (screen_bits != 1 && screen_bits != 2) screen_bits = 2;
    if (k_cand <= 0) k_cand = (screen_bits == 1) ? 256 : 128;
    if (rt->dspark_euq.ready && (rt->dspark_euq.cfg.screen_bits != screen_bits || rt->dspark_euq.cfg.k_cand != k_cand)) {
      ink_dspark_euq_free(&rt->dspark_euq);
    }
    if (ink_rt_ensure_dse_cuda(rt, err, err_cap) != 0) { rt->dspark_mode = 0; return -1; }
    if (!rt->dspark_euq.ready) {
      InkDsparkEuqConfig ecfg;
      ink_dspark_euq_config_defaults(&ecfg);
      int dctx = rt->kv_global_cap;
      if (dctx > 8192) dctx = 8192;
      if (dctx < 64) dctx = 64;
      ecfg.max_ctx = dctx;
      ecfg.max_batch = (rt->max_batch < 128) ? rt->max_batch : 128;
      ecfg.screen_bits = screen_bits;
      ecfg.k_cand = k_cand;
      ecfg.max_tree_nodes = tree_max_n;
      ecfg.rht_seed = rt->euq_rht_seed ? rt->euq_rht_seed : INK_DSE_RHT_SEED;
      if (ink_dspark_euq_init_ex(&rt->dspark_euq, &rt->meta, &rt->dse_cuda, rt->ic.ctx, rt->ic.stream,
          sec1_base, rt->t_emb->ptr, rt->t_emb->fmt, (int)rt->t_emb->rows, rt->t_enw->ptr,
          rt->t_lm->ptr, lm_fmt, (int)rt->t_lm->rows, &ecfg, err, err_cap) != 0) {
        rt->dspark_mode = 0;
        return -1;
      }
    }
    if (!rt->spec_ctrl.ready) {
      if (ink_spec_ctrl_init(&rt->spec_ctrl, &rt->dse_cuda, rt->ic.ctx, rt->ic.stream,
          INK_SPEC_MODE_DSPARK_EUQ, 0, err, err_cap) != 0) {
        rt->dspark_mode = 0;
        return -1;
      }
    }
    rt->spec_ctrl.adaptive_enabled = 0;
    rt->dspark_backend = 1;
    rt->dspark_screen_bits = screen_bits;
    rt->dspark_k_cand = k_cand;
    rt->dspark_mode = mode;
    rt->dspark_tree_max_n = tree_max_n;
    rt->draft_4l_mode = 0;
    fprintf(stderr, "engine_gpu --inkling: dspark=1 backend=euq screen=q%dh k_cand=%d tree=%d max_nodes=%d ctx=%d\n",
      screen_bits, k_cand, (mode == 2) ? 1 : 0, tree_max_n, rt->dspark_euq.cfg.max_ctx);
    return 0;
  }

  // Classic DSpark-Q8 (with native EUQ-LM4/H4 unembed scoring!)
  if (!rt->dspark.ready) {
    size_t free_v = 0, tot_v = 0;
    (void)cuMemGetInfo(&free_v, &tot_v);
    InkDsparkConfig dcfg;
    ink_dspark_config_defaults(&dcfg);
    int dctx = rt->kv_global_cap;
    if (dctx > 8192) dctx = 8192;
    if (dctx < 64) dctx = 64;
    if (free_v < (900ull << 20) && dctx > 4096) dctx = 4096;
    if (free_v < (550ull << 20) && dctx > 2048) dctx = 2048;
    dcfg.max_ctx = dctx;
    dcfg.max_batch = (rt->max_batch < 128) ? rt->max_batch : 128;
    dcfg.max_tree_nodes = tree_max_n;
    const char* q4e = getenv("LLB_INK_DSPARK_Q4");
    if (q4e && *q4e) dcfg.use_q4_backbone = atoi(q4e);
    if (k_cand >= 64 && k_cand <= 1024) dcfg.k_cand = k_cand;
    const char* kce = getenv("LLB_INK_DSPARK_KCAND");
    if (kce && atoi(kce) >= 64 && atoi(kce) <= 1024) dcfg.k_cand = atoi(kce);
    if (ink_dspark_init_ex(&rt->dspark, &rt->meta, rt->ic.ctx, rt->ic.stream, sec1_base,
        rt->t_emb->ptr, rt->t_emb->fmt, (int)rt->t_emb->rows, rt->t_enw->ptr,
        rt->t_lm->ptr, lm_fmt, (int)rt->t_lm->rows, &dcfg, err, err_cap) != 0) {
      rt->dspark_mode = 0;
      return -1;
    }
  }
  rt->dspark_backend = 0;
  rt->dspark_mode = mode;
  rt->dspark_tree_max_n = tree_max_n;
  rt->draft_4l_mode = 0;
  fprintf(stderr, "engine_gpu --inkling: dspark=1 backend=q8 tree=%d max_nodes=%d ctx=%d q4_backbone=%d k_cand=%d\n",
    (mode == 2) ? 1 : 0, tree_max_n, rt->dspark.cfg.max_ctx, rt->dspark.cfg.use_q4_backbone, rt->dspark.cfg.k_cand);
  return 0;
}

static inline int ink_rt_init_dspark(InkGpuRuntime* rt, int mode, int tree_max_n, char* err, size_t err_cap) {
  return ink_rt_init_dspark_ex(rt, mode, tree_max_n, rt ? rt->dspark_backend : 0,
                               rt ? rt->dspark_screen_bits : 2, rt ? rt->dspark_k_cand : 0, err, err_cap);
}

static int ink_rt_init_draft_4l(InkGpuRuntime* rt, int draft_k, char* err, size_t err_cap) {
  if (!rt) return -1;
  ink_rt_invalidate_ver_graphs(rt);
  if (rt->exact_mode) { rt->draft_4l_mode = 0; return 0; }
  if (draft_k < 2) draft_k = 2;
  if (draft_k > 7) draft_k = 7;
  if (ink_rt_ensure_spec_staging(rt, err, err_cap) != 0) return -1;
  if (ink_rt_ensure_dse_cuda(rt, err, err_cap) != 0) return -1;
  if (!rt->spec_ctrl.ready) {
    if (ink_spec_ctrl_init(&rt->spec_ctrl, &rt->dse_cuda, rt->ic.ctx, rt->ic.stream,
        INK_SPEC_MODE_4L_SELF_DRAFT, 0, err, err_cap) != 0) return -1;
  }
  rt->spec_ctrl.adaptive_enabled = 0;
  rt->dspark_mode = 0;
  rt->draft_4l_mode = 1;
  rt->draft_4l_k = draft_k;
  fprintf(stderr, "engine_gpu --inkling: draft_4l=1 k=%d extra_kv=0B extra_weights=0B\n", draft_k);
  return 0;
}

static int ink_rt_init_minsky(InkGpuRuntime* rt, int max_slots, char* err, size_t err_cap) {
  if (!rt) return -1;
  if (rt->minsky_enabled) return 0;
  InkMinskyConfig mcfg;
  ink_minsky_config_defaults(&mcfg);
  mcfg.max_slots = (max_slots > 0 && max_slots <= INK_MK_MAX_SLOTS) ? max_slots : 64;
  mcfg.max_ctx   = rt->kv_global_cap;
  mcfg.kv_dtype  = INK_MK_KV_F16;
  mcfg.use_cuda  = 1;
  mcfg.cu_ctx    = rt->ic.ctx;
  mcfg.cu_stream = rt->ic.stream;
  mcfg.use_custom_swa_map = 1;
  for (int v = 0; v < INK_MK_N_VISITS; v++) mcfg.visit_is_swa[v] = (uint8_t)rt->meta.cfg.visit_is_swa[v];
  int rc = ink_minsky_pool_init(&rt->minsky, &mcfg);
  if (rc != INK_MK_OK) {
    snprintf(err, err_cap, "minsky: pool_init failed (rc=%d)", rc);
    return -1;
  }
  int slot = -1;
  rc = ink_minsky_alloc_slot(&rt->minsky, &slot);
  if (rc != INK_MK_OK) {
    ink_minsky_pool_free(&rt->minsky);
    snprintf(err, err_cap, "minsky: alloc_slot failed (rc=%d)", rc);
    return -1;
  }
  rt->minsky_enabled = 1;
  rt->minsky_slot = slot;
  fprintf(stderr, "engine_gpu --inkling: minsky=1 max_slots=%d active_slot=%d visits=48 (40 SWA + 8 Global)\n",
    mcfg.max_slots, slot);
  return 0;
}

static void ink_rt_reset(InkGpuRuntime* rt) {
  rt->cur_pos = 0;
  cuMemsetD8Async(rt->d_pos, 0, 4, rt->ic.stream);
  if (rt->d_sync_cnt) cuMemsetD8Async(rt->d_sync_cnt, 0, 256, rt->ic.stream);
  for (int v = 0; v < rt->meta.cfg.n_visits; v++) {
    cuMemsetD8Async(rt->conv_k[v], 0, 3 * 1024 * 4, rt->ic.stream);
    cuMemsetD8Async(rt->conv_v[v], 0, 3 * 1024 * 4, rt->ic.stream);
    cuMemsetD8Async(rt->conv_a[v], 0, 3 * INK_HIDDEN * 4, rt->ic.stream);
    cuMemsetD8Async(rt->conv_m[v], 0, 3 * INK_HIDDEN * 4, rt->ic.stream);
  }
  if (rt->dspark.ready) (void)ink_dspark_reset(&rt->dspark);
  if (rt->dspark_euq.ready) (void)ink_dspark_euq_reset(&rt->dspark_euq);
  if (rt->minsky_enabled && rt->minsky_slot >= 0) (void)ink_minsky_reset_slot(&rt->minsky, rt->minsky_slot);
}

// Wave 2 Hook: O(1) KV position rollback (for DSpark speculation reject / tree commit)
static inline int ink_gpu_rollback_pos(InkGpuRuntime* rt, int new_pos) {
  if (!rt || new_pos < 0 || new_pos >= rt->kv_global_cap) return -1;
  rt->cur_pos = new_pos;
  int32_t p32 = (int32_t)new_pos;
  cuMemcpyHtoDAsync(rt->d_pos, &p32, 4, rt->ic.stream);
  return 0;
}

static inline int ink_fmt_uses_q8(int fmt) {
  return (fmt == INK_F_Q8ROW || fmt == INK_F_Q8_0 || fmt == INK_F_Q4K || fmt == INK_F_Q5K
       || fmt == INK_F_Q6K || (fmt >= INK_F_S2 && fmt <= INK_F_S8));
}

static inline void ink_launch_lin_fast(
    InkGpuRuntime* rt, const InkDevTensor* w, CUdeviceptr x, CUdeviceptr xq, CUdeviceptr y, int M,
    CUdeviceptr swp, CUdeviceptr hist, CUdeviceptr res_dst, int add_res) {
  if (!w) return;
  int N = (int)w->rows, K = (int)w->cols, fmt = w->fmt;
  if (rt->exact_mode) xq = 0;
  if (M == 1 && !rt->exact_mode && ink_fmt_mega_ok(fmt) && (fmt != INK_F_Q8ROW || xq)) {
    CUdeviceptr xq_use = (fmt == INK_F_Q8ROW) ? xq : 0;
    void* args[] = { (void*)&w->ptr, &fmt, &N, &N, &K, &x, &xq_use, &y, &swp, &hist, &res_dst, &add_res };
    cuLaunchKernel(rt->ic.fn_linear_wo_m1, (unsigned)((N + 3) / 4), 1, 1, 128, 1, 1, 0, rt->ic.stream, args, NULL);
    return;
  }
  if (M >= 16 && rt->ic.sm_maj >= 8 && !swp && !rt->exact_mode) {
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
  CUdeviceptr swp_use = (M == 1 && add_res) ? swp : 0;
  CUdeviceptr hist_use = (M == 1 && add_res) ? hist : 0;
  CUdeviceptr res_use = (M == 1 && add_res) ? res_dst : 0;
  void* args[] = { (void*)&w->ptr, &fmt, &N, &N, &K, &x, &xq_use, &y, &M, &swp_use, &hist_use, &res_use };
  cuLaunchKernel(use_fast ? rt->ic.fn_linear_fast_m : rt->ic.fn_linear_q8_m, (unsigned)((N + 3) / 4), (unsigned)M, 1, 128, 1, 1, 0, rt->ic.stream, args, NULL);
  if (M == 1 && swp && !add_res) {
    int zero_add = 0;
    void* asc[] = { &y, &swp, &hist, &res_dst, &M, &N, &zero_add };
    cuLaunchKernel(rt->ic.fn_sconv4_seq, (unsigned)((N + 255) / 256), 1, 1, 256, 1, 1, 0, rt->ic.stream, asc, NULL);
  }
}

static inline void ink_prof_mark(InkGpuRuntime* rt, int bucket) {
  if (!rt->prof_enable || !rt->prof_ev_init || rt->prof_n >= 640) return;
  rt->prof_bkt[rt->prof_n] = bucket;
  cuEventRecord(rt->prof_ev[rt->prof_n++], rt->ic.stream);
}

static inline int ink_ptc_fmt_ok(int fmt) {
  return (fmt == INK_F_BF16 || fmt == INK_F_Q8ROW || (fmt >= INK_F_S2 && fmt <= INK_F_S8));
}

static inline void ink_ptc_prep_x(
    InkGpuRuntime* rt, int slot, CUdeviceptr d_src, int M, int K,
    int need_bf16, int need_fp16, int need_q8) {
  if ((need_bf16 || need_fp16) && rt->d_ptc_x16[slot]) {
    int ne = M * K, is_bf = need_bf16 ? 1 : 0;
    void* af[] = { &d_src, &rt->d_ptc_x16[slot], &ne, &is_bf };
    cuLaunchKernel(rt->ic.fn_ptc_f32_to_f16, (unsigned)((ne + 1023) / 1024), 1, 1, 256, 1, 1, 0, rt->ic.stream, af, NULL);
  }
  if (need_q8 && rt->d_ptc_xq[slot]) {
    int ng = M * (K >> 6);
    void* aq[] = { &d_src, &rt->d_ptc_xq[slot], &rt->d_ptc_xd[slot], &rt->d_ptc_xs[slot], &M, &K };
    cuLaunchKernel(rt->ic.fn_ptc_quantize_q8_64, (unsigned)((ng + 7) / 8), 1, 1, 256, 1, 1, 0, rt->ic.stream, aq, NULL);
  }
}

static void ink_ptc_launch_projs(
    InkGpuRuntime* rt, const InkDevTensor* const* ws, const CUdeviceptr* os, int n,
    int x_slot, CUdeviceptr x_f32, CUdeviceptr x_q8, int M, int K, int lowm) {
  int done[8] = {0};
  int bn = lowm ? 16 : ((M >= 128) ? 128 : 64);
  for (int i = 0; i < n; i++) {
    if (done[i] || !ws[i]) continue;
    int fmt = ws[i]->fmt;
    if (!ink_ptc_fmt_ok(fmt) || (K & 63) != 0) {
      done[i] = 1;
      ink_launch_lin_fast(rt, ws[i], x_f32, x_q8, os[i], M, 0, 0, 0, 0);
      continue;
    }
    InkPtcProjTilesHost pt;
    memset(&pt, 0, sizeof pt);
    int tiles = 0;
    for (int j = i; j < n && pt.n_proj < 6; j++) {
      if (done[j] || !ws[j] || ws[j]->fmt != fmt) continue;
      int nr = (int)ws[j]->rows;
      pt.d[pt.n_proj].w       = (uint64_t)ws[j]->ptr;
      pt.d[pt.n_proj].out     = (uint64_t)os[j];
      pt.d[pt.n_proj].n_rows  = nr;
      pt.d[pt.n_proj].n_total = nr;
      pt.tile_off[pt.n_proj]  = tiles;
      tiles += (nr + bn - 1) / bn;
      pt.n_proj++;
      done[j] = 1;
    }
    pt.total_tiles = tiles;
    if (tiles <= 0) continue;
    if (lowm) {
      CUdeviceptr z0 = 0;
      void* al[] = { &pt, &fmt, &K, &rt->d_ptc_x16[x_slot],
        &rt->d_ptc_xq[x_slot], &rt->d_ptc_xd[x_slot], &rt->d_ptc_xs[x_slot],
        &z0, &z0, &z0, &M };
      cuLaunchKernel(rt->ic.fn_ptc_linear_lowm_stream, (unsigned)tiles, 1, 1, 128, 1, 1, 0, rt->ic.stream, al, NULL);
    } else if (fmt == INK_F_Q8ROW) {
      void* aq[] = { &pt, &rt->d_ptc_xq[x_slot], &rt->d_ptc_xd[x_slot], &M, &K };
      if (bn == 128) cuLaunchKernel(rt->ic.fn_ptc_gemm_q8row_128, (unsigned)tiles, (unsigned)((M + 127) / 128), 1, 256, 1, 1, 0, rt->ic.stream, aq, NULL);
      else           cuLaunchKernel(rt->ic.fn_ptc_gemm_q8row_64,  (unsigned)tiles, (unsigned)((M + 63) / 64),   1, 128, 1, 1, 0, rt->ic.stream, aq, NULL);
    } else if (fmt == INK_F_BF16) {
      void* ab[] = { &pt, &rt->d_ptc_x16[x_slot], &M, &K };
      if (bn == 128) cuLaunchKernel(rt->ic.fn_ptc_gemm_bf16_128, (unsigned)tiles, (unsigned)((M + 127) / 128), 1, 256, 1, 1, 0, rt->ic.stream, ab, NULL);
      else           cuLaunchKernel(rt->ic.fn_ptc_gemm_bf16_64,  (unsigned)tiles, (unsigned)((M + 63) / 64),   1, 128, 1, 1, 0, rt->ic.stream, ab, NULL);
    } else {
      void* as[] = { &pt, &fmt, &rt->d_ptc_xq[x_slot], &rt->d_ptc_xd[x_slot], &rt->d_ptc_xs[x_slot], &M, &K };
      if (bn == 128) cuLaunchKernel(rt->ic.fn_ptc_gemm_sk_128, (unsigned)tiles, (unsigned)((M + 127) / 128), 1, 256, 1, 1, 0, rt->ic.stream, as, NULL);
      else           cuLaunchKernel(rt->ic.fn_ptc_gemm_sk_64,  (unsigned)tiles, (unsigned)((M + 63) / 64),   1, 128, 1, 1, 0, rt->ic.stream, as, NULL);
    }
  }
}

// Execute ONE virtual visit (visit 0..47, physical layer ip 0..23)
// tree_ptr != 0 -> Zero-Mutation Speculative Verify (stages KV & ShortConv4 without touching live caches!)
static inline void ink_euq_launch_mat_m(
    InkGpuRuntime* rt, const InkDevTensor* t, CUdeviceptr x_q8, CUdeviceptr y,
    int M, int add_res, CUdeviceptr swp, CUdeviceptr hist, CUdeviceptr res_dst) {
  if (!rt || !t || !t->is_euq) return;
  int N = (int)t->rows, K = (int)t->cols;
  int fmt = t->euq_fmt, cb = t->codebook_id, gs = t->group_size > 0 ? t->group_size : 64;
  CUdeviceptr p0 = t->ptr, p1 = t->ptr1, p2 = t->ptr2;
  if (M == 1 || rt->ic.sm_maj < 8 || (fmt != 20 && fmt != 21 && fmt != 22 && fmt != 23)) {
    void* a[] = { &p0, &p1, &p2, &fmt, &cb, &gs, &x_q8, &y, &M, &N, &K, &add_res, &swp, &hist, &res_dst };
    cuLaunchKernel(rt->ic.fn_euq_gemv_m1, (unsigned)((N + 63) / 64), (unsigned)M, 1, 256, 1, 1, 0, rt->ic.stream, a, NULL);
    return;
  }
  unsigned gx = (unsigned)((N + 15) / 16), gy = (unsigned)((M + 15) / 16);
  if (fmt == 20) {
    void* a[] = { &p0, &p1, &x_q8, &y, &M, &N, &K, &gs, &add_res };
    cuLaunchKernel(rt->ic.fn_euq_h4_imma_m, gx, gy, 1, 128, 1, 1, 0, rt->ic.stream, a, NULL);
  } else if (fmt == 22 && cb == 2) {
    void* a[] = { &p0, &p1, &x_q8, &y, &M, &N, &K, &gs, &add_res };
    cuLaunchKernel(rt->ic.fn_euq_lm4_imma_m, gx, gy, 1, 128, 1, 1, 0, rt->ic.stream, a, NULL);
  } else if (fmt == 21) {
    void* a[] = { &p0, &p1, &p2, &x_q8, &y, &M, &N, &K, &gs, &add_res };
    cuLaunchKernel(rt->ic.fn_euq_q3h_imma_m, gx, gy, 1, 128, 1, 1, 0, rt->ic.stream, a, NULL);
  } else if (fmt == 23) {
    void* a[] = { &p0, &p1, &p2, &x_q8, &y, &M, &N, &K, &gs, &add_res };
    cuLaunchKernel(rt->ic.fn_euq_q25h_imma_m, gx, gy, 1, 128, 1, 1, 0, rt->ic.stream, a, NULL);
  } else {
    void* a[] = { &p0, &p1, &p2, &fmt, &cb, &gs, &x_q8, &y, &M, &N, &K, &add_res, &swp, &hist, &res_dst };
    cuLaunchKernel(rt->ic.fn_euq_gemv_m1, (unsigned)((N + 63) / 64), (unsigned)M, 1, 256, 1, 1, 0, rt->ic.stream, a, NULL);
  }
}

static inline void ink_euq_launch_fwht_q8(
    InkGpuRuntime* rt, CUdeviceptr x_f32, CUdeviceptr out_q8, int M, int K, int hblk) {
  uint32_t seed = rt->euq_rht_seed ? rt->euq_rht_seed : EUQ_DEFAULT_RHT_SEED;
  if (hblk == 128) {
    int nb = K >> 7;
    void* a[] = { &x_f32, &out_q8, &M, &K, &seed };
    cuLaunchKernel(rt->ic.fn_euq_fwht128_q8_1, (unsigned)((nb + 3) / 4), (unsigned)M, 1, 128, 1, 1, 0, rt->ic.stream, a, NULL);
  } else {
    int nb = K >> 6;
    void* a[] = { &x_f32, &out_q8, &M, &K, &seed };
    cuLaunchKernel(rt->ic.fn_euq_fwht64_q8_1, (unsigned)((nb + 3) / 4), (unsigned)M, 1, 128, 1, 1, 0, rt->ic.stream, a, NULL);
  }
}

static inline void ink_euq_launch_rms_fwht_q8(
    InkGpuRuntime* rt, CUdeviceptr x, CUdeviceptr w, CUdeviceptr y_f32, CUdeviceptr y_q8,
    int M, int D, float eps, int hblk) {
  CUdeviceptr nul = 0;
  uint32_t seed = rt->euq_rht_seed ? rt->euq_rht_seed : EUQ_DEFAULT_RHT_SEED;
  void* a[] = { &x, &w, &y_f32, &y_q8, &nul, &M, &D, &eps, &seed };
  CUfunction fn = (hblk == 128) ? rt->ic.fn_euq_rms_fwht128_q8_1 : rt->ic.fn_euq_rms_fwht64_q8_1;
  cuLaunchKernel(fn, (unsigned)M, 1, 1, 256, 1, 1, 0, rt->ic.stream, a, NULL);
}

// Wave 2 Peak EUQ-LoopMix Visit Emitter (M=1 CUDA-Graph Decode, M=2..16 IMMA Verify, M>16 Prefill!)
static void ink_rt_emit_visit_euq(
    InkGpuRuntime* rt, int v, int ip, const InkDepthPtrsHost* bank_stp,
    int M, int pos0, int use_dpos, CUdeviceptr tree_ptr,
    int* n_blocks, CUdeviceptr block_ptrs[8]) {
  const InkCfg* c = &rt->meta.cfg;
  const InkLayerPtrs* L = &rt->layers[ip];
  const int D = c->hidden;
  const int is_swa = (int)c->is_swa[ip];
  const int kv_cap = is_swa ? INK_SWA_WIN : rt->kv_global_cap;
  const int has_msg = (bank_stp != NULL && L->c_attn_wd && L->c_k_wd && L->c_v_wd && L->c_mlp_wd && ip >= c->core_start && ip < c->core_end);
  const int use_ptc_pf = (!tree_ptr && M >= 16 && !rt->exact_mode && rt->ic.ptc_ready && rt->ic.sm_maj >= 8);
  const size_t n_hid = (size_t)M * D;
  const int attn_hblk = rt->euq_attn_hblk[ip] ? rt->euq_attn_hblk[ip] : 64;
  const int wo_hblk   = rt->euq_wo_hblk[ip]   ? rt->euq_wo_hblk[ip]   : 64;
  const int gu_hblk   = rt->euq_moe_gu_hblk[ip] ? rt->euq_moe_gu_hblk[ip] : 64;
  const int dn_hblk   = rt->euq_moe_dn_hblk[ip] ? rt->euq_moe_dn_hblk[ip] : 64;
  uint32_t seed = rt->euq_rht_seed ? rt->euq_rht_seed : EUQ_DEFAULT_RHT_SEED;
  float eps = c->rms_eps;
  CUdeviceptr nul = 0, dpos_ptr = use_dpos ? rt->d_pos : 0;

  // ---- 1. Pre-Attn Depth Mix + Optional 3x Loop Controller + Fused RMSNorm + FWHT-{64|128} + Q8_1 ----
  CUdeviceptr nw_q = L->q_ln ? L->q_ln->ptr : 0;
  CUdeviceptr nw_k = L->k_ln ? L->k_ln->ptr : 0;
  CUdeviceptr nw_v = L->v_ln ? L->v_ln->ptr : 0;
  CUdeviceptr in_q = rt->d_inp0, in_k = rt->d_inp0, in_v = rt->d_inp0;
  CUdeviceptr xq_q = rt->d_xq0,  xq_k = rt->d_xq0,  xq_v = rt->d_xq0;

  if (ip > 0 && L->q_attn_res) {
    InkDepthPtrsHost stp; memset(&stp, 0, sizeof stp);
    for (int b = 0; b < *n_blocks; b++) stp.p[b] = (const float*)block_ptrs[b];
    stp.p[*n_blocks] = (const float*)rt->d_x;
    stp.count = *n_blocks + 1;
    if (!has_msg) {
      int nq = is_swa ? 1 : 3, d_a = D, hb = attn_hblk;
      CUdeviceptr nw1 = is_swa ? 0 : nw_k, nw2 = is_swa ? 0 : nw_v;
      CUdeviceptr q0 = rt->d_xq0, q1 = is_swa ? 0 : rt->d_xq1, q2 = is_swa ? 0 : rt->d_xq2;
      unsigned b_res = (D == 2304) ? 576u : 256u;
      void* am[] = { &stp, (void*)&L->q_attn_res->ptr, &rt->d_mixed, &nq, &M, &d_a,
        &nw_q, &nw1, &nw2, &q0, &q1, &q2, &hb, &seed };
      cuLaunchKernel(rt->ic.fn_euq_attn_res_mix_fwht_q8, (unsigned)M, 1, 1, b_res, 1, 1, 0, rt->ic.stream, am, NULL);
      in_q = rt->d_mixed;
      in_k = is_swa ? rt->d_mixed : (rt->d_mixed + 1 * n_hid * 4);
      in_v = is_swa ? rt->d_mixed : (rt->d_mixed + 2 * n_hid * 4);
      xq_q = q0;
      xq_k = is_swa ? q0 : q1;
      xq_v = is_swa ? q0 : q2;
    } else {
      int swa_a = is_swa, d_a = D, d2 = 2 * D, n_ch3 = 3, hb = attn_hblk;
      unsigned b_res = (D == 2304) ? 576u : 256u;
      InkDepthPtrsHost bst_copy = *bank_stp;
      CUdeviceptr mq_p = rt->d_msg_queries[ip - c->core_start];
      void* a0[] = { &stp, (void*)&L->q_attn_res->ptr, &swa_a, &bst_copy, &mq_p,
        &rt->d_mixed, &rt->d_msgs, &rt->d_ctrl_cat, &M, &d_a };
      cuLaunchKernel(rt->ic.fn_attn_res_3x_cat_rms, (unsigned)M, 4, 1, b_res, 1, 1, 0, rt->ic.stream, a0, NULL);
      int use_f16 = (!rt->exact_mode && L->c_attn_wd_f16 && L->c_attn_wg_f16 && L->c_attn_wf_f16) ? 1 : 0;
      if (use_f16) {
        void* a1[] = { &rt->d_ctrl_cat, (void*)&L->c_attn_wd_f16, (void*)&L->c_k_wd_f16, (void*)&L->c_v_wd_f16,
          &rt->d_ctrl_gate, &M, &n_ch3, &d2 };
        cuLaunchKernel(rt->ic.fn_euq_ctrl_down_f16, 64, (unsigned)(3 * M), 1, 128, 1, 1, 0, rt->ic.stream, a1, NULL);
      } else {
        void* a1[] = { &rt->d_ctrl_cat, (void*)&L->c_attn_wd->ptr, (void*)&L->c_k_wd->ptr, (void*)&L->c_v_wd->ptr,
          &rt->d_ctrl_gate, &M, &d2 };
        cuLaunchKernel(rt->ic.fn_ctrl_3x_down, 64, (unsigned)(3 * M), 1, 128, 1, 1, 0, rt->ic.stream, a1, NULL);
      }
      CUdeviceptr wg0 = use_f16 ? L->c_attn_wg_f16 : L->c_attn_wg->ptr;
      CUdeviceptr wg1 = use_f16 ? L->c_k_wg_f16    : L->c_k_wg->ptr;
      CUdeviceptr wg2 = use_f16 ? L->c_v_wg_f16    : L->c_v_wg->ptr;
      CUdeviceptr wf0 = use_f16 ? L->c_attn_wf_f16 : L->c_attn_wf->ptr;
      CUdeviceptr wf1 = use_f16 ? L->c_k_wf_f16    : L->c_k_wf->ptr;
      CUdeviceptr wf2 = use_f16 ? L->c_v_wf_f16    : L->c_v_wf->ptr;
      void* a2[] = { &rt->d_mixed, &rt->d_msgs, &rt->d_ctrl_gate,
        &wg0, &wg1, &wg2, &wf0, &wf1, &wf2,
        &rt->d_inp0, &rt->d_inp1, &rt->d_inp2,
        &M, &n_ch3, &d_a, &use_f16 };
      cuLaunchKernel(rt->ic.fn_euq_ctrl_apply_f16, (unsigned)((D + 31) / 32), 3, 1, 256, 1, 1, 0, rt->ic.stream, a2, NULL);
      void* a3[] = { &rt->d_inp0, &rt->d_inp1, &rt->d_inp2, &nw_q, &nw_k, &nw_v,
        &rt->d_xq0, &rt->d_xq1, &rt->d_xq2, &M, &d_a, &eps, &hb, &seed };
      cuLaunchKernel(rt->ic.fn_euq_rms_nch_fwht_q8, (unsigned)M, 3, 1, b_res, 1, 1, 0, rt->ic.stream, a3, NULL);
      in_q = rt->d_inp0; in_k = rt->d_inp1; in_v = rt->d_inp2;
      xq_q = rt->d_xq0;  xq_k = rt->d_xq1;  xq_v = rt->d_xq2;
    }
  } else {
    ink_euq_launch_rms_fwht_q8(rt, rt->d_x, nw_q, rt->d_inp0, rt->d_xq0, M, D, eps, attn_hblk);
    in_q = in_k = in_v = rt->d_inp0;
    xq_q = xq_k = xq_v = rt->d_xq0;
  }
  ink_prof_mark(rt, 0);

  // ---- 2. Fused EUQ Q/K/V/R/G + Fast FP16 ws/kd/vd (M=1 / verify_exact fused 32-row/CTA; M>=2 pure IMMA + 256T/row small!) ----
  CUdeviceptr k_dyn_p = (!is_swa && L->kd_proj) ? rt->d_k_dyn : 0;
  CUdeviceptr v_dyn_p = (!is_swa && L->vd_proj) ? rt->d_v_dyn : 0;
  const int v_exact = (rt->verify_exact && tree_ptr != 0);
  {
    int d_a = D;
    const int can_fork = (rt->ic.stream_aux && rt->ic.ev_fork && rt->ic.ev_join);
    int all_euq4_qkv = (L->wq && L->wk && L->wv && L->wr && L->wg
      && (L->wq->euq_fmt == 20 || L->wq->euq_fmt == 22)
      && (L->wk->euq_fmt == 20 || L->wk->euq_fmt == 22)
      && (L->wv->euq_fmt == 20 || L->wv->euq_fmt == 22)
      && (L->wr->euq_fmt == 20 || L->wr->euq_fmt == 22)
      && (L->wg->euq_fmt == 20 || L->wg->euq_fmt == 22));
    if (M == 1 && !rt->exact_mode && !v_exact && all_euq4_qkv) {
      // M=1 2x-Occupancy 536-CTA pure-EUQ Q/K/V/R/G on stream || ws/kd/vd small_f16 on stream_aux!
      InkEuqProj8Host p8; memset(&p8, 0, sizeof p8);
      const InkDevTensor* ws5[5] = { L->wq, L->wk, L->wv, L->wr, L->wg };
      CUdeviceptr os5[5]  = { rt->d_q, rt->d_k, rt->d_v, rt->d_r, rt->d_gate };
      CUdeviceptr xqs5[5] = { xq_q, xq_k, xq_v, xq_q, xq_q };
      int np = 0, off = 0;
      for (int i = 0; i < 5; i++) {
        int nr = (int)ws5[i]->rows;
        InkEuqMatDescHost md; memset(&md, 0, sizeof md);
        md.p0 = (uint64_t)ws5[i]->ptr; md.p1 = (uint64_t)ws5[i]->ptr1; md.p2 = (uint64_t)ws5[i]->ptr2;
        md.out = (uint64_t)os5[i]; md.xq = (uint64_t)xqs5[i]; md.x_f32 = 0ull;
        md.n_rows = nr; md.row_off = off;
        md.fmt = ws5[i]->euq_fmt; md.codebook_id = ws5[i]->codebook_id;
        md.group_size = ws5[i]->group_size > 0 ? ws5[i]->group_size : 64;
        p8.d[np++] = md;
        off += (nr + 15) & ~15;
      }
      p8.n_proj = np; p8.total_rows = off;

      InkEuqSmall3Host sm3; memset(&sm3, 0, sizeof sm3);
      int ns = 0, soff = 0;
      const InkDevTensor* sm_t[3] = { L->ws, (!is_swa ? L->kd_proj : NULL), (!is_swa ? L->vd_proj : NULL) };
      CUdeviceptr sm_f16[3] = { L->ws_f16, L->kd_proj_f16, L->vd_proj_f16 };
      CUdeviceptr sm_x[3]   = { in_q, in_k, in_v };
      CUdeviceptr sm_o[3]   = { rt->d_sinks, rt->d_k_dyn, rt->d_v_dyn };
      for (int i = 0; i < 3; i++) {
        if (!sm_t[i]) continue;
        int uf = (sm_f16[i] != 0) ? 1 : 0;
        int nr = (int)sm_t[i]->rows;
        sm3.w[ns] = uf ? (uint64_t)sm_f16[i] : (uint64_t)sm_t[i]->ptr;
        sm3.x[ns] = (uint64_t)sm_x[i]; sm3.out[ns] = (uint64_t)sm_o[i];
        sm3.n_rows[ns] = nr; sm3.row_off[ns] = soff; sm3.is_f16[ns] = uf;
        soff += nr; ns++;
      }
      sm3.n_proj = ns; sm3.total_rows = soff;

      if (soff > 0 && can_fork) {
        cuEventRecord(rt->ic.ev_fork, rt->ic.stream);
        cuStreamWaitEvent(rt->ic.stream_aux, rt->ic.ev_fork, 0);
        void* asm3[] = { &sm3, &M, &d_a };
        cuLaunchKernel(rt->ic.fn_euq_small_f16_m, (unsigned)soff, (unsigned)M, 1, 128, 1, 1, 0, rt->ic.stream_aux, asm3, NULL);
        cuEventRecord(rt->ic.ev_join, rt->ic.stream_aux);
      }
      void* am[] = { &p8, &xq_q, &M, &d_a };
      cuLaunchKernel(rt->ic.fn_euq_qkvrg5_m1_fast, (unsigned)((off + 15) / 16), (unsigned)M, 1, 128, 1, 1, 0, rt->ic.stream, am, NULL);
      if (soff > 0) {
        if (can_fork) cuStreamWaitEvent(rt->ic.stream, rt->ic.ev_join, 0);
        else {
          void* asm3[] = { &sm3, &M, &d_a };
          cuLaunchKernel(rt->ic.fn_euq_small_f16_m, (unsigned)soff, (unsigned)M, 1, 128, 1, 1, 0, rt->ic.stream, asm3, NULL);
        }
      }
    } else if (M == 1 || rt->ic.sm_maj < 8 || v_exact) {
      InkEuqProj8Host p8; memset(&p8, 0, sizeof p8);
      // Put small FP16 projections FIRST (Wave 0!) so their 36-iter loop hides behind EUQ Waves 0..3!
      const InkDevTensor* ws[8] = {
        L->ws, (!is_swa ? L->kd_proj : NULL), (!is_swa ? L->vd_proj : NULL),
        L->wq, L->wk, L->wv, L->wr, L->wg
      };
      CUdeviceptr f16s[8] = { L->ws_f16, L->kd_proj_f16, L->vd_proj_f16, 0, 0, 0, 0, 0 };
      CUdeviceptr os[8]   = { rt->d_sinks, rt->d_k_dyn, rt->d_v_dyn, rt->d_q, rt->d_k, rt->d_v, rt->d_r, rt->d_gate };
      CUdeviceptr xs[8]   = { in_q, in_k, in_v, in_q, in_k, in_v, in_q, in_q };
      CUdeviceptr xqs[8]  = { xq_q, xq_k, xq_v, xq_q, xq_k, xq_v, xq_q, xq_q };
      int np = 0, off = 0;
      for (int i = 0; i < 8; i++) {
        if (!ws[i]) continue;
        int nr = (int)ws[i]->rows;
        int use_f16 = (!ws[i]->is_euq && !rt->exact_mode && f16s[i] != 0);
        InkEuqMatDescHost md; memset(&md, 0, sizeof md);
        md.p0          = use_f16 ? (uint64_t)f16s[i] : (uint64_t)ws[i]->ptr;
        md.p1          = (uint64_t)ws[i]->ptr1;
        md.p2          = (uint64_t)ws[i]->ptr2;
        md.out         = (uint64_t)os[i];
        md.xq          = ws[i]->is_euq ? (uint64_t)xqs[i] : 0ull;
        md.x_f32       = ws[i]->is_euq ? 0ull : (uint64_t)xs[i];
        md.n_rows      = nr;
        md.row_off     = off;
        md.fmt         = ws[i]->is_euq ? ws[i]->euq_fmt : (use_f16 ? 1 : 0);
        md.codebook_id = ws[i]->codebook_id;
        md.group_size  = ws[i]->group_size > 0 ? ws[i]->group_size : 64;
        p8.d[np++] = md;
        off += (nr + 1) & ~1; // keep every row_off even for 2-row sub-warps
      }
      p8.n_proj = np; p8.total_rows = off;
      void* am[] = { &p8, &xq_q, &in_q, &M, &d_a };
      cuLaunchKernel(rt->ic.fn_euq_qkvrg8_m1, (unsigned)((off + 31) / 32), (unsigned)M, 1, 128, 1, 1, 0, rt->ic.stream, am, NULL);
    } else {
      // M >= 2: pure 5-proj EUQ IMMA on stream || 128T/row FP16 small-proj on stream_aux (0.000 ms hidden!)
      InkEuqProj8Host p8; memset(&p8, 0, sizeof p8);
      const InkDevTensor* ws5[5] = { L->wq, L->wk, L->wv, L->wr, L->wg };
      CUdeviceptr os5[5]  = { rt->d_q, rt->d_k, rt->d_v, rt->d_r, rt->d_gate };
      CUdeviceptr xqs5[5] = { xq_q, xq_k, xq_v, xq_q, xq_q };
      int np = 0, off = 0;
      for (int i = 0; i < 5; i++) {
        if (!ws5[i]) continue;
        int nr = (int)ws5[i]->rows;
        InkEuqMatDescHost md; memset(&md, 0, sizeof md);
        md.p0 = (uint64_t)ws5[i]->ptr; md.p1 = (uint64_t)ws5[i]->ptr1; md.p2 = (uint64_t)ws5[i]->ptr2;
        md.out = (uint64_t)os5[i]; md.xq = (uint64_t)xqs5[i]; md.x_f32 = 0ull;
        md.n_rows = nr; md.row_off = off;
        md.fmt = ws5[i]->euq_fmt; md.codebook_id = ws5[i]->codebook_id;
        md.group_size = ws5[i]->group_size > 0 ? ws5[i]->group_size : 64;
        p8.d[np++] = md;
        off += (nr + 15) & ~15; // keep every row_off 16-aligned for 16-row IMMA tiles
      }
      p8.n_proj = np; p8.total_rows = off;

      InkEuqSmall3Host sm3; memset(&sm3, 0, sizeof sm3);
      int ns = 0, soff = 0;
      const InkDevTensor* sm_t[3] = { L->ws, (!is_swa ? L->kd_proj : NULL), (!is_swa ? L->vd_proj : NULL) };
      CUdeviceptr sm_f16[3] = { L->ws_f16, L->kd_proj_f16, L->vd_proj_f16 };
      CUdeviceptr sm_x[3]   = { in_q, in_k, in_v };
      CUdeviceptr sm_o[3]   = { rt->d_sinks, rt->d_k_dyn, rt->d_v_dyn };
      for (int i = 0; i < 3; i++) {
        if (!sm_t[i]) continue;
        int uf = (!rt->exact_mode && sm_f16[i] != 0) ? 1 : 0;
        int nr = (int)sm_t[i]->rows;
        sm3.w[ns] = uf ? (uint64_t)sm_f16[i] : (uint64_t)sm_t[i]->ptr;
        sm3.x[ns] = (uint64_t)sm_x[i];
        sm3.out[ns] = (uint64_t)sm_o[i];
        sm3.n_rows[ns] = nr;
        sm3.row_off[ns] = soff;
        sm3.is_f16[ns] = uf;
        soff += nr;
        ns++;
      }
      sm3.n_proj = ns; sm3.total_rows = soff;
      if (soff > 0 && can_fork) {
        cuEventRecord(rt->ic.ev_fork, rt->ic.stream);
        cuStreamWaitEvent(rt->ic.stream_aux, rt->ic.ev_fork, 0);
        void* asm3[] = { &sm3, &M, &d_a };
        cuLaunchKernel(rt->ic.fn_euq_small_f16_m, (unsigned)soff, (unsigned)M, 1, 128, 1, 1, 0, rt->ic.stream_aux, asm3, NULL);
        cuEventRecord(rt->ic.ev_join, rt->ic.stream_aux);
      }
      void* am[] = { &p8, &xq_q, &in_q, &M, &d_a };
      cuLaunchKernel(rt->ic.fn_euq_qkvrg8_imma_m, (unsigned)((off + 15) / 16), (unsigned)((M + 15) / 16), 1, 64, 1, 1, 0, rt->ic.stream, am, NULL);
      if (soff > 0) {
        if (can_fork) cuStreamWaitEvent(rt->ic.stream, rt->ic.ev_join, 0);
        else {
          void* asm3[] = { &sm3, &M, &d_a };
          cuLaunchKernel(rt->ic.fn_euq_small_f16_m, (unsigned)soff, (unsigned)M, 1, 128, 1, 1, 0, rt->ic.stream, asm3, NULL);
        }
      }
    }
  }
  ink_prof_mark(rt, 1);

  // ---- 3. Post-QKV + Flash-GQA with FUSED inline wo FWHT-{64|128} + Q8_1! ----
  if (L->d_swk && L->d_swv && L->relp) {
    CUdeviceptr qsc_p = L->qsc ? L->qsc->ptr : 0, rsc_p = L->rsc ? L->rsc->ptr : 0;
    int qsc_n = L->qsc_elems, rsc_n = L->rsc_elems;
    int swa_a = is_swa, kvc_a = kv_cap, whb = wo_hblk;

    if (tree_ptr) {
      CUdeviceptr sk_v = rt->d_stage_k + (size_t)v * INK_DS_MAX_TREE * 1024 * 4;
      CUdeviceptr sv_v = rt->d_stage_v + (size_t)v * INK_DS_MAX_TREE * 1024 * 4;
      CUdeviceptr sc_v = rt->d_stage_sconv + (size_t)v * INK_DS_MAX_TREE * 6656 * 4;
      void* apqt[] = { &rt->d_q, &qsc_p, &qsc_n, &rt->d_k, &rt->d_v, (void*)&L->d_swk, (void*)&L->d_swv,
        &k_dyn_p, &v_dyn_p, &rt->conv_k[v], &rt->conv_v[v], &rt->d_r, &rsc_p, &rsc_n,
        &sk_v, &sv_v, &sc_v, &tree_ptr, &swa_a, &pos0, &dpos_ptr, &M,
        (void*)&L->relp->ptr, &rt->d_rel_tbl };
      cuLaunchKernel(rt->ic.fn_post_qkv_tree, 64, (unsigned)M, 1, 128, 1, 1, 0, rt->ic.stream, apqt, NULL);
      ink_prof_mark(rt, 2);

      void* aft[] = { &rt->d_q, &rt->d_rel_tbl, &rt->d_sinks, &rt->d_gate, &rt->kv_k[v], &rt->kv_v[v],
        &sk_v, &sv_v, &tree_ptr, &kvc_a, &swa_a, &pos0, &dpos_ptr, &rt->d_xq0, &M, &whb, &seed };
      cuLaunchKernel(rt->ic.fn_euq_flash_gqa_tree_fwht, 24, (unsigned)M, 1, 256, 1, 1, 0, rt->ic.stream, aft, NULL);
      ink_prof_mark(rt, 3);
    } else if (use_ptc_pf) {
      if (is_swa || (pos0 + M <= 8192)) {
        void* apqp[] = { &rt->d_q, &qsc_p, &qsc_n, &rt->d_k, &rt->d_v, (void*)&L->d_swk, (void*)&L->d_swv,
          &k_dyn_p, &v_dyn_p, &rt->conv_k[v], &rt->conv_v[v], &rt->d_r, &rsc_p, &rsc_n,
          &rt->kv_k[v], &rt->kv_v[v], &kvc_a, &swa_a, &pos0, &M };
        cuLaunchKernel(rt->ic.fn_ptc_post_qkv_par, 64, (unsigned)((M + 7) / 8), 1, 128, 1, 1, 0, rt->ic.stream, apqp, NULL);
        void* ahup[] = { &rt->d_k, &rt->d_v, &rt->conv_k[v], &rt->conv_v[v], &M };
        cuLaunchKernel(rt->ic.fn_ptc_post_qkv_hist_update, 4, 1, 1, 256, 1, 1, 0, rt->ic.stream, ahup, NULL);
      } else {
        CUdeviceptr rp0 = 0, rt0 = 0;
        void* apq[] = { &rt->d_q, &qsc_p, &qsc_n, &rt->d_k, &rt->d_v, (void*)&L->d_swk, (void*)&L->d_swv,
          &k_dyn_p, &v_dyn_p, &rt->conv_k[v], &rt->conv_v[v], &rt->d_r, &rsc_p, &rsc_n,
          &rt->kv_k[v], &rt->kv_v[v], &kvc_a, &swa_a, &pos0, &M, &dpos_ptr, &rp0, &rt0 };
        cuLaunchKernel(rt->ic.fn_post_qkv_fused, 112, 1, 1, 128, 1, 1, 0, rt->ic.stream, apq, NULL);
      }
      ink_prof_mark(rt, 2);

      CUdeviceptr rel_null = 0, tmask_null = 0;
      void* afg[] = { &rt->d_q, &rel_null, &rt->d_r, (void*)&L->relp->ptr, &rt->d_sinks, &rt->d_gate,
        &rt->kv_k[v], &rt->kv_v[v], &kvc_a, &swa_a, &pos0, &tmask_null, &rt->d_attn_out, &M };
      cuLaunchKernel(rt->ic.fn_ptc_flash_gqa, 24, (unsigned)((M + 63) / 64), 1, 128, 1, 1, 0, rt->ic.stream, afg, NULL);
      ink_euq_launch_fwht_q8(rt, rt->d_attn_out, rt->d_xq0, M, 3072, wo_hblk);
      ink_prof_mark(rt, 3);
    } else {
      CUdeviceptr rp_in = (M <= 8) ? L->relp->ptr : 0;
      CUdeviceptr rt_in = (M <= 8) ? rt->d_rel_tbl : 0;
      void* apq[] = { &rt->d_q, &qsc_p, &qsc_n, &rt->d_k, &rt->d_v, (void*)&L->d_swk, (void*)&L->d_swv,
        &k_dyn_p, &v_dyn_p, &rt->conv_k[v], &rt->conv_v[v], &rt->d_r, &rsc_p, &rsc_n,
        &rt->kv_k[v], &rt->kv_v[v], &kvc_a, &swa_a, &pos0, &M, &dpos_ptr, &rp_in, &rt_in };
      cuLaunchKernel(rt->ic.fn_post_qkv_fused, 112, 1, 1, 128, 1, 1, 0, rt->ic.stream, apq, NULL);
      ink_prof_mark(rt, 2);

      if (M >= 9) {
        void* art[] = { &rt->d_r, (void*)&L->relp->ptr, &rt->d_rel_tbl, &M };
        cuLaunchKernel(rt->ic.fn_rel_table, 24, (unsigned)M, 1, 256, 1, 1, 0, rt->ic.stream, art, NULL);
        void* afp[] = { &rt->d_q, &rt->d_rel_tbl, &rt->d_sinks, &rt->d_gate, &rt->kv_k[v], &rt->kv_v[v],
          &kvc_a, &swa_a, &pos0, &rt->d_attn_out, &M };
        cuLaunchKernel(rt->ic.fn_flash_gqa_prefill, 24, (unsigned)((M + 15) / 16), 1, 128, 1, 1, 0, rt->ic.stream, afp, NULL);
        ink_euq_launch_fwht_q8(rt, rt->d_attn_out, rt->d_xq0, M, 3072, wo_hblk);
      } else if (M == 1) {
        void* af1[] = { &rt->d_q, &rt->d_rel_tbl, &rt->d_sinks, &rt->d_gate, &rt->kv_k[v], &rt->kv_v[v],
          &kvc_a, &swa_a, &pos0, &dpos_ptr, &nul, &rt->d_xq0, &whb, &seed };
        cuLaunchKernel(rt->ic.fn_euq_flash_gqa_m1_fwht, 24, 1, 1, 256, 1, 1, 0, rt->ic.stream, af1, NULL);
      } else {
        int nsp = 8;
        void* ask[] = { &rt->d_q, &rt->d_rel_tbl, &rt->d_sinks, &rt->kv_k[v], &rt->kv_v[v],
          &kvc_a, &swa_a, &pos0, &dpos_ptr, &rt->d_part_o, &rt->d_part_m, &rt->d_part_l, &nsp, &M };
        void* are[] = { &rt->d_part_o, &rt->d_part_m, &rt->d_part_l, &rt->d_gate, &nul, &rt->d_xq0, &nsp, &M, &whb, &seed };
        cuLaunchKernel(rt->ic.fn_flash_gqa_splitk, (unsigned)(8 * nsp), (unsigned)M, 1, 128, 1, 1, 0, rt->ic.stream, ask, NULL);
        cuLaunchKernel(rt->ic.fn_euq_flash_gqa_reduce_fwht, 24, (unsigned)M, 1, 32, 1, 1, 0, rt->ic.stream, are, NULL);
      }
      ink_prof_mark(rt, 3);
    }
  }

  // ---- 4. O-proj (EUQ GEMV M=1 w/ fused ShortConv4+res OR EUQ IMMA M>=2 + ShortConv4!) ----
  int is_blk_boundary = (ip % c->block_size == 0);
  if (is_blk_boundary && *n_blocks < 8) {
    cuMemcpyDtoDAsync(rt->d_blocks[*n_blocks], rt->d_x, n_hid * 4, rt->ic.stream);
    block_ptrs[*n_blocks] = rt->d_blocks[*n_blocks];
    (*n_blocks)++;
  }
  int add_res = is_blk_boundary ? 0 : 1;
  if (M == 1 && !tree_ptr && L->d_pac && L->wo && (L->wo->euq_fmt == 20 || L->wo->euq_fmt == 22)) {
    int n_wo = (int)L->wo->rows, k_wo = (int)L->wo->cols;
    int f_wo = L->wo->euq_fmt, cb_wo = L->wo->codebook_id;
    int gs_wo = L->wo->group_size > 0 ? L->wo->group_size : 64;
    void* awo[] = { (void*)&L->wo->ptr, (void*)&L->wo->ptr1, &f_wo, &cb_wo, &gs_wo,
      &rt->d_xq0, &rt->d_o_out, &M, &n_wo, &k_wo, &add_res, (void*)&L->d_pac, &rt->conv_a[v], &rt->d_x };
    cuLaunchKernel(rt->ic.fn_euq_gemv_m1_fast, (unsigned)((n_wo + 7) / 8), 1, 1, 128, 1, 1, 0, rt->ic.stream, awo, NULL);
  } else if (M == 1 && !tree_ptr && L->d_pac) {
    ink_euq_launch_mat_m(rt, L->wo, rt->d_xq0, rt->d_o_out, 1, add_res, L->d_pac, rt->conv_a[v], rt->d_x);
  } else if (tree_ptr != 0 && M >= 2 && M <= 16 && rt->ic.sm_maj >= 8 && !rt->exact_mode && !v_exact
             && L->wo && (L->wo->euq_fmt == 20 || L->wo->euq_fmt == 22)) {
    int n_wo = (int)L->wo->rows, k_wo = (int)L->wo->cols;
    int f_wo = L->wo->euq_fmt, cb_wo = L->wo->codebook_id;
    int gs_wo = L->wo->group_size > 0 ? L->wo->group_size : 64;
    CUdeviceptr sc_v   = L->d_pac ? (rt->d_stage_sconv + (size_t)v * INK_DS_MAX_TREE * 6656 * 4) : 0;
    CUdeviceptr swp_p  = L->d_pac ? L->d_pac : 0;
    CUdeviceptr hist_p = L->d_pac ? rt->conv_a[v] : 0;
    int ch_off = 2048;
    void* awo[] = { (void*)&L->wo->ptr, (void*)&L->wo->ptr1, &f_wo, &cb_wo, &gs_wo,
      &rt->d_xq0, &swp_p, &hist_p, &rt->d_x, &sc_v, &ch_off, &tree_ptr, &M, &n_wo, &k_wo, &add_res };
    cuLaunchKernel(rt->ic.fn_euq_wo_imma_sconv4_tree, (unsigned)((n_wo + 15) / 16), 1, 1, 128, 1, 1, 0, rt->ic.stream, awo, NULL);
  } else {
    if (v_exact && L->wo && L->wo->is_euq) {
      int n_wo = (int)L->wo->rows, k_wo = (int)L->wo->cols, add0 = 0;
      int f_wo = L->wo->euq_fmt, cb_wo = L->wo->codebook_id;
      int gs_wo = L->wo->group_size > 0 ? L->wo->group_size : 64;
      if (f_wo == 20 || f_wo == 22) {
        void* awo[] = { (void*)&L->wo->ptr, (void*)&L->wo->ptr1, &f_wo, &cb_wo, &gs_wo,
          &rt->d_xq0, &rt->d_o_out, &M, &n_wo, &k_wo, &add0, &nul, &nul, &nul };
        cuLaunchKernel(rt->ic.fn_euq_gemv_m1_fast, (unsigned)((n_wo + 7) / 8), (unsigned)M, 1, 128, 1, 1, 0, rt->ic.stream, awo, NULL);
      } else {
        void* awo[] = { (void*)&L->wo->ptr, (void*)&L->wo->ptr1, (void*)&L->wo->ptr2, &f_wo, &cb_wo, &gs_wo,
          &rt->d_xq0, &rt->d_o_out, &M, &n_wo, &k_wo, &add0, &nul, &nul, &nul };
        cuLaunchKernel(rt->ic.fn_euq_gemv_m1, (unsigned)((n_wo + 63) / 64), (unsigned)M, 1, 256, 1, 1, 0, rt->ic.stream, awo, NULL);
      }
    } else {
      ink_euq_launch_mat_m(rt, L->wo, rt->d_xq0, rt->d_o_out, M, 0, 0, 0, 0);
    }
    if (L->d_pac) {
      int d_a = D;
      if (tree_ptr) {
        CUdeviceptr sc_v = rt->d_stage_sconv + (size_t)v * INK_DS_MAX_TREE * 6656 * 4;
        int ch_off = 2048;
        void* asct[] = { &rt->d_o_out, (void*)&L->d_pac, &rt->conv_a[v], &rt->d_x, &sc_v, &ch_off, &tree_ptr, &M, &d_a, &add_res };
        cuLaunchKernel(rt->ic.fn_sconv4_tree, (unsigned)((D + 255) / 256), (unsigned)M, 1, 256, 1, 1, 0, rt->ic.stream, asct, NULL);
      } else if (use_ptc_pf) {
        void* ascp[] = { &rt->d_o_out, (void*)&L->d_pac, &rt->conv_a[v], &rt->d_x, &M, &d_a, &add_res };
        cuLaunchKernel(rt->ic.fn_ptc_sconv4_par, (unsigned)((D + 255) / 256), (unsigned)((M + 15) / 16), 1, 256, 1, 1, 0, rt->ic.stream, ascp, NULL);
        if (M > 16) {
          void* ashu[] = { &rt->d_o_out, &rt->conv_a[v], &M, &d_a };
          cuLaunchKernel(rt->ic.fn_ptc_sconv4_hist_update, (unsigned)((D + 255) / 256), 1, 1, 256, 1, 1, 0, rt->ic.stream, ashu, NULL);
        }
      } else {
        void* asc[] = { &rt->d_o_out, (void*)&L->d_pac, &rt->conv_a[v], &rt->d_x, &M, &d_a, &add_res };
        cuLaunchKernel(rt->ic.fn_sconv4_seq, (unsigned)((D + 255) / 256), 1, 1, 256, 1, 1, 0, rt->ic.stream, asc, NULL);
      }
    }
  }
  ink_prof_mark(rt, 4);

  // ---- 5. Pre-MLP Depth Mix + Optional MLP Loop Controller + Fused RMSNorm + FWHT-64 + Q8_1 ----
  CUdeviceptr paln_p = L->pa_ln ? L->pa_ln->ptr : 0;
  if (L->q_mlp_res) {
    InkDepthPtrsHost stp; memset(&stp, 0, sizeof stp);
    for (int b = 0; b < *n_blocks; b++) stp.p[b] = (const float*)block_ptrs[b];
    stp.p[*n_blocks] = (const float*)rt->d_x;
    stp.count = *n_blocks + 1;
    if (has_msg) {
      CUdeviceptr msg_m = rt->d_msgs + 3 * n_hid * 4;
      int d_a = D, d2 = 2 * D, rk = c->gate_rank, n_ch1 = 1, hb = gu_hblk;
      unsigned b_res = (D == 2304) ? 576u : 256u;
      void* a0[] = { &stp, (void*)&L->q_mlp_res->ptr, &msg_m, &rt->d_moe_in, &rt->d_ctrl_cat, &M, &d_a };
      cuLaunchKernel(rt->ic.fn_mlp_res_cat_rms, (unsigned)M, 1, 1, b_res, 1, 1, 0, rt->ic.stream, a0, NULL);
      int use_f16 = (!rt->exact_mode && L->c_mlp_wd_f16 && L->c_mlp_wg_f16 && L->c_mlp_wf_f16) ? 1 : 0;
      if (use_f16) {
        void* a1[] = { &rt->d_ctrl_cat, (void*)&L->c_mlp_wd_f16, &nul, &nul, &rt->d_ctrl_gate, &M, &n_ch1, &d2 };
        cuLaunchKernel(rt->ic.fn_euq_ctrl_down_f16, 64, (unsigned)M, 1, 128, 1, 1, 0, rt->ic.stream, a1, NULL);
      } else {
        void* a1[] = { &rt->d_ctrl_cat, (void*)&L->c_mlp_wd->ptr, &rt->d_ctrl_gate, &M, &d2, &rk };
        cuLaunchKernel(rt->ic.fn_ctrl_down, (unsigned)rk, (unsigned)M, 1, 256, 1, 1, 0, rt->ic.stream, a1, NULL);
      }
      CUdeviceptr wg0 = use_f16 ? L->c_mlp_wg_f16 : L->c_mlp_wg->ptr;
      CUdeviceptr wf0 = use_f16 ? L->c_mlp_wf_f16 : L->c_mlp_wf->ptr;
      void* a2[] = { &rt->d_moe_in, &msg_m, &rt->d_ctrl_gate,
        &wg0, &nul, &nul, &wf0, &nul, &nul,
        &rt->d_moe_in, &nul, &nul,
        &M, &n_ch1, &d_a, &use_f16 };
      cuLaunchKernel(rt->ic.fn_euq_ctrl_apply_f16, (unsigned)((D + 31) / 32), 1, 1, 256, 1, 1, 0, rt->ic.stream, a2, NULL);
      void* a3[] = { &rt->d_moe_in, &nul, &nul, &paln_p, &nul, &nul,
        &rt->d_xq0, &nul, &nul, &M, &d_a, &eps, &hb, &seed };
      cuLaunchKernel(rt->ic.fn_euq_rms_nch_fwht_q8, (unsigned)M, 1, 1, b_res, 1, 1, 0, rt->ic.stream, a3, NULL);
    } else {
      int one_q = 1, d_a = D, hb = gu_hblk;
      unsigned b_res = (D == 2304) ? 576u : 256u;
      void* am[] = { &stp, (void*)&L->q_mlp_res->ptr, &rt->d_moe_in, &one_q, &M, &d_a,
        &paln_p, &nul, &nul, &rt->d_xq0, &nul, &nul, &hb, &seed };
      cuLaunchKernel(rt->ic.fn_euq_attn_res_mix_fwht_q8, (unsigned)M, 1, 1, b_res, 1, 1, 0, rt->ic.stream, am, NULL);
    }
  } else {
    ink_euq_launch_rms_fwht_q8(rt, rt->d_x, paln_p, rt->d_moe_in, rt->d_xq0, M, D, eps, gu_hblk);
  }
  ink_prof_mark(rt, 0);

  // ---- 6. Router + EUQ Top-8 MoE (82-SM Roofline M=1 | 128B DP4A M=2..16 | IMMA Prefill M>16) ----
  if (L->rw && L->rb) {
    float rsc_f = c->route_scale;
    int d_a = D;
    int bucket_done = 0;
    int want_bucket = (!((M == 1 && !tree_ptr) || v_exact) && M >= 2 && M <= 16 && !rt->exact_mode && c->n_experts <= 128);
    int split_thr = (rt->ic.sm_maj >= 8 && rt->moe_split_thr > 0) ? rt->moe_split_thr : 0;
    if (M <= 16 && !rt->exact_mode && L->rw_f16 && rt->ic.ptc_ready) {
      void* arp[] = { &rt->d_moe_in, (void*)&L->rw_f16, &rt->d_route_scores, &M, &d_a };
      cuLaunchKernel(rt->ic.fn_euq_moe_route_f16_part, 128, (unsigned)M, 1, 128, 1, 1, 0, rt->ic.stream, arp, NULL);
      if (want_bucket) {
        void* arsb[] = { &rt->d_route_scores, (void*)&L->rb->ptr, &rt->d_top_idx, &rt->d_top_w,
          &rt->d_slot_ids, &rt->d_tile_exp, &rt->d_tile_beg, &rt->d_tile_cnt, &rt->d_n_tiles,
          &rt->d_ltile_exp, &rt->d_ltile_beg, &rt->d_ltile_cnt, &rt->d_n_large, &rsc_f, &M, &split_thr };
        cuLaunchKernel(rt->ic.fn_euq_moe_route_select_bucket_m, 1, 1, 1, 256, 1, 1, 0, rt->ic.stream, arsb, NULL);
        bucket_done = 1;
      } else {
        void* ars[] = { &rt->d_route_scores, (void*)&L->rb->ptr, &rt->d_top_idx, &rt->d_top_w, &rsc_f, &M };
        cuLaunchKernel(rt->ic.fn_ptc_moe_route_f32_select, (unsigned)M, 1, 1, 32, 1, 1, 0, rt->ic.stream, ars, NULL);
      }
    } else if (M == 1) {
      void* arf[] = { &rt->d_moe_in, (void*)&L->rw->ptr, (void*)&L->rb->ptr, &rt->d_route_scores,
        &rt->d_top_idx, &rt->d_top_w, &rt->d_sync_cnt, &rsc_f, &d_a };
      cuLaunchKernel(rt->ic.fn_moe_route_m1_fused, 128, 1, 1, 192, 1, 1, 0, rt->ic.stream, arf, NULL);
    } else if (M <= 16 && rt->ic.ptc_ready) {
      void* arp[] = { &rt->d_moe_in, (void*)&L->rw->ptr, &rt->d_route_scores, &M, &d_a };
      cuLaunchKernel(rt->ic.fn_ptc_moe_route_f32_part, 128, 1, 1, 128, 1, 1, 0, rt->ic.stream, arp, NULL);
      if (want_bucket) {
        void* arsb[] = { &rt->d_route_scores, (void*)&L->rb->ptr, &rt->d_top_idx, &rt->d_top_w,
          &rt->d_slot_ids, &rt->d_tile_exp, &rt->d_tile_beg, &rt->d_tile_cnt, &rt->d_n_tiles,
          &rt->d_ltile_exp, &rt->d_ltile_beg, &rt->d_ltile_cnt, &rt->d_n_large, &rsc_f, &M, &split_thr };
        cuLaunchKernel(rt->ic.fn_euq_moe_route_select_bucket_m, 1, 1, 1, 256, 1, 1, 0, rt->ic.stream, arsb, NULL);
        bucket_done = 1;
      } else {
        void* ars[] = { &rt->d_route_scores, (void*)&L->rb->ptr, &rt->d_top_idx, &rt->d_top_w, &rsc_f, &M };
        cuLaunchKernel(rt->ic.fn_ptc_moe_route_f32_select, (unsigned)M, 1, 1, 32, 1, 1, 0, rt->ic.stream, ars, NULL);
      }
    } else if (use_ptc_pf && M >= 128) {
      void* artc[] = { &rt->d_moe_in, (void*)&L->rw->ptr, (void*)&L->rb->ptr, &rt->d_top_idx, &rt->d_top_w, &rsc_f, &M, &d_a };
      cuLaunchKernel(rt->ic.fn_ptc_moe_route_tc, (unsigned)((M + 63) / 64), 1, 1, 256, 1, 1, 0, rt->ic.stream, artc, NULL);
    } else {
      void* ar[] = { &rt->d_moe_in, (void*)&L->rw->ptr, (void*)&L->rb->ptr, &rt->d_top_idx, &rt->d_top_w, &rsc_f, &M, &d_a };
      cuLaunchKernel(rt->ic.fn_moe_route_topk8, (unsigned)M, 1, 1, 256, 1, 1, 0, rt->ic.stream, ar, NULL);
    }
    ink_prof_mark(rt, 5);

    InkEuqLayerMoeDescHost gu_d = rt->euq_moe_gu[ip];
    InkEuqLayerMoeDescHost dn_d = rt->euq_moe_dn[ip];
    int m8 = M * 8, n_exp = c->n_experts;

    if ((M == 1 && !tree_ptr) || v_exact) {
      int dh = dn_hblk;
      if (dn_hblk == 128) {
        void* agu[] = { &gu_d, &rt->d_top_idx, &rt->d_xq0, &rt->d_moe_act, &nul, &M, &dh, &seed };
        cuLaunchKernel(rt->ic.fn_euq_moe_gu_situ_m1, (unsigned)((gu_d.n_out + 63) / 64), (unsigned)m8, 1, 256, 1, 1, 0, rt->ic.stream, agu, NULL);
        ink_euq_launch_fwht_q8(rt, rt->d_moe_act, rt->d_moe_act_q8, m8, gu_d.n_out, dn_hblk);
      } else {
        void* agu[] = { &gu_d, &rt->d_top_idx, &rt->d_xq0, &rt->d_moe_act_q8, &M, &dh, &seed };
        cuLaunchKernel(rt->ic.fn_euq_moe_gu_m1_fast, (unsigned)((gu_d.n_out + 63) / 64), (unsigned)m8, 1, 256, 1, 1, 0, rt->ic.stream, agu, NULL);
      }
      ink_prof_mark(rt, 6);
      if (M == 1 && !tree_ptr) {
        int add1 = 1;
        CUdeviceptr pmc_p = L->d_pmc ? L->d_pmc : 0;
        CUdeviceptr cm_p  = L->d_pmc ? rt->conv_m[v] : 0;
        CUdeviceptr rx_p  = L->d_pmc ? rt->d_x : 0;
        void* adn[] = { &dn_d, &rt->d_top_idx, &rt->d_top_w, &rt->d_moe_act_q8, &rt->d_moe_out, &M, &add1, &pmc_p, &cm_p, &rx_p };
        cuLaunchKernel(rt->ic.fn_euq_moe_dn_m1_fast, (unsigned)((dn_d.n_out + 7) / 8), 1, 1, 256, 1, 1, 0, rt->ic.stream, adn, NULL);
      } else {
        int add0 = 0;
        void* adn[] = { &dn_d, &rt->d_top_idx, &rt->d_top_w, &rt->d_moe_act_q8, &rt->d_moe_out, &M, &add0, &nul, &nul, &nul };
        cuLaunchKernel(rt->ic.fn_euq_moe_dn_m1_fast, (unsigned)((dn_d.n_out + 7) / 8), (unsigned)M, 1, 256, 1, 1, 0, rt->ic.stream, adn, NULL);
        if (L->d_pmc) {
          int add1 = 1;
          CUdeviceptr sc_v = rt->d_stage_sconv + (size_t)v * INK_DS_MAX_TREE * 6656 * 4;
          int ch_off = 4352;
          void* asct[] = { &rt->d_moe_out, (void*)&L->d_pmc, &rt->conv_m[v], &rt->d_x, &sc_v, &ch_off, &tree_ptr, &M, &d_a, &add1 };
          cuLaunchKernel(rt->ic.fn_sconv4_tree, (unsigned)((D + 255) / 256), (unsigned)M, 1, 256, 1, 1, 0, rt->ic.stream, asct, NULL);
        }
      }
      ink_prof_mark(rt, 7);
    } else if (M >= 2 && M <= 16 && !rt->exact_mode && dn_hblk == 64 && c->n_experts <= 128) {
      if (!bucket_done) {
        void* abk[] = { &rt->d_top_idx, &rt->d_slot_ids, &rt->d_tile_exp, &rt->d_tile_beg, &rt->d_tile_cnt, &rt->d_n_tiles, &M, &n_exp };
        cuLaunchKernel(rt->ic.fn_euq_moe_bucket_m, 1, 1, 1, 256, 1, 1, 0, rt->ic.stream, abk, NULL);
      }
      int max_tiles = (m8 < 128) ? m8 : 128;
      int use_split = (bucket_done && split_thr > 0 && rt->ic.sm_maj >= 8);
      int max_large = use_split ? (m8 / split_thr) : 0;
      if (max_large > 128) max_large = 128;
      int dh = dn_hblk;
      int do_fork_moe = (use_split && max_large > 0 && split_thr > 1 && rt->ic.stream_aux && rt->ic.ev_fork && rt->ic.ev_join && !rt->prof_enable);
      if (do_fork_moe) {
        // 2-Stream Parallel CUDA Graph Fork-Join: small DP4A (GU->DN) || large IMMA (GU->DN)!
        // Disjoint expert slots => ZERO race, overlaps IMMA wave-tails with DP4A across 82 SMs!
        cuEventRecord(rt->ic.ev_fork, rt->ic.stream);
        cuStreamWaitEvent(rt->ic.stream_aux, rt->ic.ev_fork, 0);
        void* agul[] = { &gu_d, &rt->d_slot_ids, &rt->d_ltile_exp, &rt->d_ltile_beg, &rt->d_ltile_cnt, &rt->d_n_large,
          &rt->d_xq0, &rt->d_moe_act_q8, &dh, &seed };
        cuLaunchKernel(rt->ic.fn_euq_moe_gu_imma_q8_m, (unsigned)((gu_d.n_out + 63) / 64), (unsigned)max_large, 1, 256, 1, 1, 0, rt->ic.stream_aux, agul, NULL);
        void* adnl[] = { &dn_d, &rt->d_slot_ids, &rt->d_ltile_exp, &rt->d_ltile_beg, &rt->d_ltile_cnt, &rt->d_n_large,
          &rt->d_top_w, &rt->d_moe_act_q8, &rt->d_moe_slot_out };
        cuLaunchKernel(rt->ic.fn_euq_moe_dn_imma_det_m, (unsigned)((dn_d.n_out + 63) / 64), (unsigned)max_large, 1, 128, 1, 1, 0, rt->ic.stream_aux, adnl, NULL);
        cuEventRecord(rt->ic.ev_join, rt->ic.stream_aux);

        void* agu[] = { &gu_d, &rt->d_slot_ids, &rt->d_tile_exp, &rt->d_tile_beg, &rt->d_tile_cnt, &rt->d_n_tiles,
          &rt->d_xq0, &rt->d_moe_act_q8, &dh, &seed };
        cuLaunchKernel(rt->ic.fn_euq_moe_gu_dp4a_m, (unsigned)((gu_d.n_out + 63) / 64), (unsigned)max_tiles, 1, 256, 1, 1, 0, rt->ic.stream, agu, NULL);
        void* adn[] = { &dn_d, &rt->d_slot_ids, &rt->d_tile_exp, &rt->d_tile_beg, &rt->d_tile_cnt, &rt->d_n_tiles,
          &rt->d_top_w, &rt->d_moe_act_q8, &rt->d_moe_slot_out };
        cuLaunchKernel(rt->ic.fn_euq_moe_dn_dp4a_m, (unsigned)((dn_d.n_out + 31) / 32), (unsigned)max_tiles, 1, 256, 1, 1, 0, rt->ic.stream, adn, NULL);
        cuStreamWaitEvent(rt->ic.stream, rt->ic.ev_join, 0);
      } else {
        if (!use_split || split_thr > 1) {
          void* agu[] = { &gu_d, &rt->d_slot_ids, &rt->d_tile_exp, &rt->d_tile_beg, &rt->d_tile_cnt, &rt->d_n_tiles,
            &rt->d_xq0, &rt->d_moe_act_q8, &dh, &seed };
          cuLaunchKernel(rt->ic.fn_euq_moe_gu_dp4a_m, (unsigned)((gu_d.n_out + 63) / 64), (unsigned)max_tiles, 1, 256, 1, 1, 0, rt->ic.stream, agu, NULL);
        }
        if (use_split && max_large > 0) {
          void* agul[] = { &gu_d, &rt->d_slot_ids, &rt->d_ltile_exp, &rt->d_ltile_beg, &rt->d_ltile_cnt, &rt->d_n_large,
            &rt->d_xq0, &rt->d_moe_act_q8, &dh, &seed };
          cuLaunchKernel(rt->ic.fn_euq_moe_gu_imma_q8_m, (unsigned)((gu_d.n_out + 63) / 64), (unsigned)max_large, 1, 256, 1, 1, 0, rt->ic.stream, agul, NULL);
        }
        ink_prof_mark(rt, 6);
        if (!use_split || split_thr > 1) {
          void* adn[] = { &dn_d, &rt->d_slot_ids, &rt->d_tile_exp, &rt->d_tile_beg, &rt->d_tile_cnt, &rt->d_n_tiles,
            &rt->d_top_w, &rt->d_moe_act_q8, &rt->d_moe_slot_out };
          cuLaunchKernel(rt->ic.fn_euq_moe_dn_dp4a_m, (unsigned)((dn_d.n_out + 31) / 32), (unsigned)max_tiles, 1, 256, 1, 1, 0, rt->ic.stream, adn, NULL);
        }
        if (use_split && max_large > 0) {
          void* adnl[] = { &dn_d, &rt->d_slot_ids, &rt->d_ltile_exp, &rt->d_ltile_beg, &rt->d_ltile_cnt, &rt->d_n_large,
            &rt->d_top_w, &rt->d_moe_act_q8, &rt->d_moe_slot_out };
          cuLaunchKernel(rt->ic.fn_euq_moe_dn_imma_det_m, (unsigned)((dn_d.n_out + 63) / 64), (unsigned)max_large, 1, 128, 1, 1, 0, rt->ic.stream, adnl, NULL);
        }
      }
      if (L->d_pmc && tree_ptr) {
        int add1 = 1, ch_off = 4352;
        CUdeviceptr sc_v = rt->d_stage_sconv + (size_t)v * INK_DS_MAX_TREE * 6656 * 4;
        void* ars[] = { &rt->d_moe_slot_out, (void*)&L->d_pmc, &rt->conv_m[v], &rt->d_x,
          &sc_v, &ch_off, &tree_ptr, &M, &d_a, &add1 };
        cuLaunchKernel(rt->ic.fn_euq_moe_reduce8_sconv4_tree, (unsigned)((D + 31) / 32), 1, 1, 256, 1, 1, 0, rt->ic.stream, ars, NULL);
      } else {
        void* ared[] = { &rt->d_moe_slot_out, &rt->d_moe_out, &M, &d_a };
        cuLaunchKernel(rt->ic.fn_euq_moe_reduce8_m, (unsigned)((D + 255) / 256), (unsigned)M, 1, 256, 1, 1, 0, rt->ic.stream, ared, NULL);
        if (L->d_pmc) {
          int add1 = 1;
          void* asc2[] = { &rt->d_moe_out, (void*)&L->d_pmc, &rt->conv_m[v], &rt->d_x, &M, &d_a, &add1 };
          cuLaunchKernel(rt->ic.fn_sconv4_seq, (unsigned)((D + 255) / 256), 1, 1, 256, 1, 1, 0, rt->ic.stream, asc2, NULL);
        }
      }
      ink_prof_mark(rt, 7);
    } else if (rt->ic.sm_maj >= 8 && !rt->exact_mode) {
      if (!bucket_done) {
        void* abk[] = { &rt->d_top_idx, &rt->d_slot_ids, &rt->d_tile_exp, &rt->d_tile_beg, &rt->d_tile_cnt, &rt->d_n_tiles, &M, &n_exp };
        cuLaunchKernel(rt->ic.fn_euq_moe_bucket_m, 1, 1, 1, 256, 1, 1, 0, rt->ic.stream, abk, NULL);
      }
      int max_tiles = (m8 < 128 + (m8 >> 4)) ? m8 : (128 + (m8 >> 4));
      void* agu[] = { &gu_d, &rt->d_slot_ids, &rt->d_tile_exp, &rt->d_tile_beg, &rt->d_tile_cnt, &rt->d_n_tiles, &rt->d_xq0, &rt->d_moe_act };
      cuLaunchKernel(rt->ic.fn_euq_moe_gu_imma_m, (unsigned)((gu_d.n_out + 31) / 32), (unsigned)max_tiles, 1, 128, 1, 1, 0, rt->ic.stream, agu, NULL);
      ink_euq_launch_fwht_q8(rt, rt->d_moe_act, rt->d_moe_act_q8, m8, gu_d.n_out, dn_hblk);
      ink_prof_mark(rt, 6);
      if (M <= 128) {
        // 100% deterministic ZERO-atomicAdd MoE Down IMMA + 8-way reduce (covers Verify M<=16 & Prefill M<=128!)
        void* adn[] = { &dn_d, &rt->d_slot_ids, &rt->d_tile_exp, &rt->d_tile_beg, &rt->d_tile_cnt, &rt->d_n_tiles,
          &rt->d_top_w, &rt->d_moe_act_q8, &rt->d_moe_slot_out };
        cuLaunchKernel(rt->ic.fn_euq_moe_dn_imma_det_m, (unsigned)((dn_d.n_out + 63) / 64), (unsigned)max_tiles, 1, 128, 1, 1, 0, rt->ic.stream, adn, NULL);
        void* ared[] = { &rt->d_moe_slot_out, &rt->d_moe_out, &M, &d_a };
        cuLaunchKernel(rt->ic.fn_euq_moe_reduce8_m, (unsigned)((D + 255) / 256), (unsigned)M, 1, 256, 1, 1, 0, rt->ic.stream, ared, NULL);
      } else {
        cuMemsetD8Async(rt->d_moe_out, 0, n_hid * 4, rt->ic.stream);
        void* adn[] = { &dn_d, &rt->d_slot_ids, &rt->d_tile_exp, &rt->d_tile_beg, &rt->d_tile_cnt, &rt->d_n_tiles,
          &rt->d_top_w, &rt->d_moe_act_q8, &rt->d_moe_out };
        cuLaunchKernel(rt->ic.fn_euq_moe_dn_imma_m, (unsigned)((dn_d.n_out + 63) / 64), (unsigned)max_tiles, 1, 128, 1, 1, 0, rt->ic.stream, adn, NULL);
      }
      if (L->d_pmc) {
        int add1 = 1;
        if (tree_ptr) {
          CUdeviceptr sc_v = rt->d_stage_sconv + (size_t)v * INK_DS_MAX_TREE * 6656 * 4;
          int ch_off = 4352;
          void* asct[] = { &rt->d_moe_out, (void*)&L->d_pmc, &rt->conv_m[v], &rt->d_x, &sc_v, &ch_off, &tree_ptr, &M, &d_a, &add1 };
          cuLaunchKernel(rt->ic.fn_sconv4_tree, (unsigned)((D + 255) / 256), (unsigned)M, 1, 256, 1, 1, 0, rt->ic.stream, asct, NULL);
        } else if (use_ptc_pf) {
          void* ascp[] = { &rt->d_moe_out, (void*)&L->d_pmc, &rt->conv_m[v], &rt->d_x, &M, &d_a, &add1 };
          cuLaunchKernel(rt->ic.fn_ptc_sconv4_par, (unsigned)((D + 255) / 256), (unsigned)((M + 15) / 16), 1, 256, 1, 1, 0, rt->ic.stream, ascp, NULL);
          if (M > 16) {
            void* ashu[] = { &rt->d_moe_out, &rt->conv_m[v], &M, &d_a };
            cuLaunchKernel(rt->ic.fn_ptc_sconv4_hist_update, (unsigned)((D + 255) / 256), 1, 1, 256, 1, 1, 0, rt->ic.stream, ashu, NULL);
          }
        } else {
          void* asc2[] = { &rt->d_moe_out, (void*)&L->d_pmc, &rt->conv_m[v], &rt->d_x, &M, &d_a, &add1 };
          cuLaunchKernel(rt->ic.fn_sconv4_seq, (unsigned)((D + 255) / 256), 1, 1, 256, 1, 1, 0, rt->ic.stream, asc2, NULL);
        }
      }
      ink_prof_mark(rt, 7);
    } else {
      // Deterministic exact fallback (zero atomicAdd, M>=1)
      int dh = dn_hblk, add0 = 0;
      if (dn_hblk == 128) {
        void* agu[] = { &gu_d, &rt->d_top_idx, &rt->d_xq0, &rt->d_moe_act, &nul, &M, &dh, &seed };
        cuLaunchKernel(rt->ic.fn_euq_moe_gu_situ_m1, (unsigned)((gu_d.n_out + 63) / 64), (unsigned)m8, 1, 256, 1, 1, 0, rt->ic.stream, agu, NULL);
        ink_euq_launch_fwht_q8(rt, rt->d_moe_act, rt->d_moe_act_q8, m8, gu_d.n_out, dn_hblk);
      } else {
        void* agu[] = { &gu_d, &rt->d_top_idx, &rt->d_xq0, &nul, &rt->d_moe_act_q8, &M, &dh, &seed };
        cuLaunchKernel(rt->ic.fn_euq_moe_gu_situ_m1, (unsigned)((gu_d.n_out + 63) / 64), (unsigned)m8, 1, 256, 1, 1, 0, rt->ic.stream, agu, NULL);
      }
      ink_prof_mark(rt, 6);
      void* adn[] = { &dn_d, &rt->d_top_idx, &rt->d_top_w, &rt->d_moe_act_q8, &rt->d_moe_out, &M, &add0, &nul, &nul, &nul };
      cuLaunchKernel(rt->ic.fn_euq_moe_dn_reduce_m1, (unsigned)((dn_d.n_out + 7) / 8), (unsigned)M, 1, 128, 1, 1, 0, rt->ic.stream, adn, NULL);
      if (L->d_pmc) {
        int add1 = 1;
        if (tree_ptr) {
          CUdeviceptr sc_v = rt->d_stage_sconv + (size_t)v * INK_DS_MAX_TREE * 6656 * 4;
          int ch_off = 4352;
          void* asct[] = { &rt->d_moe_out, (void*)&L->d_pmc, &rt->conv_m[v], &rt->d_x, &sc_v, &ch_off, &tree_ptr, &M, &d_a, &add1 };
          cuLaunchKernel(rt->ic.fn_sconv4_tree, (unsigned)((D + 255) / 256), (unsigned)M, 1, 256, 1, 1, 0, rt->ic.stream, asct, NULL);
        } else {
          void* asc2[] = { &rt->d_moe_out, (void*)&L->d_pmc, &rt->conv_m[v], &rt->d_x, &M, &d_a, &add1 };
          cuLaunchKernel(rt->ic.fn_sconv4_seq, (unsigned)((D + 255) / 256), 1, 1, 256, 1, 1, 0, rt->ic.stream, asc2, NULL);
        }
      }
      ink_prof_mark(rt, 7);
    }
  }
}

static void ink_rt_emit_visit(
    InkGpuRuntime* rt, int v, int ip, const InkDepthPtrsHost* bank_stp,
    int M, int pos0, int use_dpos, CUdeviceptr tree_ptr,
    int* n_blocks, CUdeviceptr block_ptrs[8]) {
  if (rt->is_eukc && rt->ic.euq_ready) {
    ink_rt_emit_visit_euq(rt, v, ip, bank_stp, M, pos0, use_dpos, tree_ptr, n_blocks, block_ptrs);
    return;
  }
  const InkCfg* c = &rt->meta.cfg;
  const InkLayerPtrs* L = &rt->layers[ip];
  const int D = c->hidden;
  const int is_swa = (int)c->is_swa[ip];
  const int kv_cap = is_swa ? INK_SWA_WIN : rt->kv_global_cap;
  const int has_msg = (bank_stp != NULL && L->c_attn_wd && L->c_k_wd && L->c_v_wd && L->c_mlp_wd && ip >= c->core_start && ip < c->core_end);
  const int use_ptc_pf = (!tree_ptr && M >= 16 && !rt->exact_mode && rt->ic.ptc_ready && rt->ic.sm_maj >= 8);
  const int use_ptc_lm = (tree_ptr != 0 && M >= 2 && M <= 16 && !rt->exact_mode && !rt->verify_exact && rt->ic.ptc_ready && rt->ic.sm_maj >= 8);
  const size_t n_hid = (size_t)M * D;
  CUdeviceptr nul = 0, dpos_ptr = use_dpos ? rt->d_pos : 0;

  // ---- 1. Pre-Attn Depth Mix (AttnRes) + Optional 3x Loop Controller + RMSNorm + Q8_1 ----
  CUdeviceptr nw_q = L->q_ln ? L->q_ln->ptr : 0;
  CUdeviceptr nw_k = L->k_ln ? L->k_ln->ptr : 0;
  CUdeviceptr nw_v = L->v_ln ? L->v_ln->ptr : 0;
  int need_q8_q = !(use_ptc_lm || use_ptc_pf) && ((L->wq && ink_fmt_uses_q8(L->wq->fmt)) || (L->wr && ink_fmt_uses_q8(L->wr->fmt)) || (L->wg && ink_fmt_uses_q8(L->wg->fmt)));
  int need_q8_k = !(use_ptc_lm || use_ptc_pf) && (L->wk && ink_fmt_uses_q8(L->wk->fmt));
  int need_q8_v = !(use_ptc_lm || use_ptc_pf) && (L->wv && ink_fmt_uses_q8(L->wv->fmt));

  CUdeviceptr in_q = rt->d_inp0, in_k = rt->d_inp0, in_v = rt->d_inp0;
  CUdeviceptr xq_q = need_q8_q ? rt->d_xq0 : 0;
  CUdeviceptr xq_k = need_q8_k ? rt->d_xq0 : 0;
  CUdeviceptr xq_v = need_q8_v ? rt->d_xq0 : 0;

  if (ip > 0 && L->q_attn_res) {
    InkDepthPtrsHost stp; memset(&stp, 0, sizeof stp);
    for (int b = 0; b < *n_blocks; b++) stp.p[b] = (const float*)block_ptrs[b];
    stp.p[*n_blocks] = (const float*)rt->d_x;
    stp.count = *n_blocks + 1;
    if (!has_msg) {
      int nq = is_swa ? 1 : 3;
      CUdeviceptr nw1 = is_swa ? 0 : nw_k, nw2 = is_swa ? 0 : nw_v;
      CUdeviceptr q0 = (need_q8_q || (is_swa && (need_q8_k || need_q8_v))) ? rt->d_xq0 : 0;
      CUdeviceptr q1 = (!is_swa && need_q8_k) ? rt->d_xq1 : 0;
      CUdeviceptr q2 = (!is_swa && need_q8_v) ? rt->d_xq2 : 0;
      int d_a = D;
      unsigned b_res = (D == 2304) ? 576u : 256u;
      void* am[] = { &stp, (void*)&L->q_attn_res->ptr, &rt->d_mixed, &nq, &M, &d_a,
        &nw_q, &nw1, &nw2, &q0, &q1, &q2, &nul, &nul };
      cuLaunchKernel(rt->ic.fn_attn_res_mix_q8, (unsigned)M, 1, 1, b_res, 1, 1, 0, rt->ic.stream, am, NULL);
      in_q = rt->d_mixed;
      in_k = is_swa ? rt->d_mixed : (rt->d_mixed + 1 * n_hid * 4);
      in_v = is_swa ? rt->d_mixed : (rt->d_mixed + 2 * n_hid * 4);
      xq_q = q0;
      xq_k = is_swa ? q0 : q1;
      xq_v = is_swa ? q0 : q2;
    } else {
      // Looped Core pass > 0: 4 fused kernels (256T attn_res_3x -> ctrl_3x_down -> ctrl_3x_apply -> rms_norm_3x_q8)
      int swa_a = is_swa, d_a = D, d2 = 2 * D;
      InkDepthPtrsHost bst_copy = *bank_stp;
      CUdeviceptr mq_p = rt->d_msg_queries[ip - c->core_start];
      void* a0[] = { &stp, (void*)&L->q_attn_res->ptr, &swa_a, &bst_copy, &mq_p,
        &rt->d_mixed, &rt->d_msgs, &rt->d_ctrl_cat, &M, &d_a };
      cuLaunchKernel(rt->ic.fn_attn_res_3x_cat_rms, (unsigned)M, 4, 1, 256, 1, 1, 0, rt->ic.stream, a0, NULL);
      void* a1[] = { &rt->d_ctrl_cat, (void*)&L->c_attn_wd->ptr, (void*)&L->c_k_wd->ptr, (void*)&L->c_v_wd->ptr,
        &rt->d_ctrl_gate, &M, &d2 };
      cuLaunchKernel(rt->ic.fn_ctrl_3x_down, 64, (unsigned)(3 * M), 1, 128, 1, 1, 0, rt->ic.stream, a1, NULL);
      CUdeviceptr q0 = need_q8_q ? rt->d_xq0 : 0;
      CUdeviceptr q1 = need_q8_k ? rt->d_xq1 : 0;
      CUdeviceptr q2 = need_q8_v ? rt->d_xq2 : 0;
      void* a2[] = { &rt->d_mixed, &rt->d_msgs, &rt->d_ctrl_gate,
        (void*)&L->c_attn_wg->ptr, (void*)&L->c_k_wg->ptr, (void*)&L->c_v_wg->ptr,
        (void*)&L->c_attn_wf->ptr, (void*)&L->c_k_wf->ptr, (void*)&L->c_v_wf->ptr,
        &rt->d_inp0, &rt->d_inp1, &rt->d_inp2, &M, &d_a };
      cuLaunchKernel(rt->ic.fn_ctrl_3x_apply, (unsigned)((D + 31) / 32), (unsigned)(3 * M), 1, 128, 1, 1, 0, rt->ic.stream, a2, NULL);
      void* a3[] = { &rt->d_inp0, &rt->d_inp1, &rt->d_inp2, &nw_q, &nw_k, &nw_v, &q0, &q1, &q2, &M, &d_a };
      cuLaunchKernel(rt->ic.fn_rms_norm_3x_q8, (unsigned)M, 3, 1, 256, 1, 1, 0, rt->ic.stream, a3, NULL);
      in_q = rt->d_inp0; in_k = rt->d_inp1; in_v = rt->d_inp2;
      xq_q = q0; xq_k = q1; xq_v = q2;
    }
  } else {
    CUdeviceptr q0 = (need_q8_q || need_q8_k || need_q8_v) ? rt->d_xq0 : 0;
    int d_a = D;
    void* arn[] = { &rt->d_x, &nw_q, &rt->d_inp0, &q0, &nul, &M, &d_a };
    cuLaunchKernel(rt->ic.fn_rms_norm_q8, (unsigned)M, 1, 1, 256, 1, 1, 0, rt->ic.stream, arn, NULL);
    in_q = in_k = in_v = rt->d_inp0;
    xq_q = xq_k = xq_v = q0;
  }
  ink_prof_mark(rt, 0);

  // ---- 2. Q / K / V / R / Gate / Sinks (+ Global K/V Dynamic ShortConv Taps!) ----
  CUdeviceptr k_dyn_p = (!is_swa && L->kd_proj) ? rt->d_k_dyn : 0;
  CUdeviceptr v_dyn_p = (!is_swa && L->vd_proj) ? rt->d_v_dyn : 0;
  if (((M == 1 && !tree_ptr) || (tree_ptr != 0 && M >= 2 && M <= 16 && !use_ptc_lm)) && L->mega_proj_ok && !rt->exact_mode) {
    InkProj8Host p8; memset(&p8, 0, sizeof p8);
    int np = 0, off = 0;
    const InkDevTensor* ws[8] = { L->wq, L->wk, L->wv, L->wr, L->wg, L->ws, (!is_swa ? L->kd_proj : NULL), (!is_swa ? L->vd_proj : NULL) };
    CUdeviceptr os[8]  = { rt->d_q, rt->d_k, rt->d_v, rt->d_r, rt->d_gate, rt->d_sinks, rt->d_k_dyn, rt->d_v_dyn };
    CUdeviceptr xs[8]  = { in_q, in_k, in_v, in_q, in_q, in_q, in_k, in_v };
    CUdeviceptr xqs[8] = { xq_q, xq_k, xq_v, xq_q, xq_q, xq_q, xq_k, xq_v };
    int all_q8_f32_even = 1;
    for (int i = 0; i < 8; i++) {
      if (!ws[i]) continue;
      int nr = (int)ws[i]->rows;
      if ((nr & 1) != 0 || (ws[i]->fmt != INK_F_Q8ROW && ws[i]->fmt != INK_F_F32)) all_q8_f32_even = 0;
      if (ws[i]->fmt == INK_F_Q8ROW && (((ws[i]->ptr + (uint64_t)nr * 4) | (uint64_t)D) & 15ull) != 0) all_q8_f32_even = 0;
      p8.d[np++] = (InkProjExtHost){
        (uint64_t)ws[i]->ptr, (uint64_t)os[i], (uint64_t)xs[i],
        (uint64_t)(ws[i]->fmt == INK_F_Q8ROW ? xqs[i] : 0),
        nr, nr, off, ws[i]->fmt
      };
      off += nr;
    }
    p8.n_proj = np;
    p8.total_rows = off;
    int d_a = D;
    if (M == 1) {
      void* am[] = { &p8, &d_a };
      cuLaunchKernel(all_q8_f32_even ? rt->ic.fn_proj_mega_q8_m1 : rt->ic.fn_proj_mega_m1,
        (unsigned)((off + 15) / 16), 1, 1, 128, 1, 1, 0, rt->ic.stream, am, NULL);
    } else {
      void* am[] = { &p8, &d_a, &M };
      cuLaunchKernel(rt->ic.fn_proj_mega_lowm,
        (unsigned)((off + 3) / 4), 1, 1, 128, 1, 1, 0, rt->ic.stream, am, NULL);
    }
  } else if (use_ptc_pf || use_ptc_lm) {
    int shared_kv = (in_k == in_q && in_v == in_q);
    if (shared_kv) {
      const InkDevTensor* ws[8] = { L->wq, L->wk, L->wv, L->wr, L->wg, L->ws,
        k_dyn_p ? L->kd_proj : NULL, v_dyn_p ? L->vd_proj : NULL };
      CUdeviceptr os[8] = { rt->d_q, rt->d_k, rt->d_v, rt->d_r, rt->d_gate, rt->d_sinks, rt->d_k_dyn, rt->d_v_dyn };
      int nbf = 0, nq8 = 0;
      for (int i = 0; i < 8; i++) {
        if (!ws[i]) continue;
        if (ws[i]->fmt == INK_F_BF16) nbf = 1;
        else if (ink_ptc_fmt_ok(ws[i]->fmt)) nq8 = 1;
      }
      ink_ptc_prep_x(rt, 0, in_q, M, D, nbf, 0, nq8);
      ink_ptc_launch_projs(rt, ws, os, 8, 0, in_q, xq_q, M, D, use_ptc_lm);
    } else {
      const InkDevTensor* w0[4] = { L->wq, L->wr, L->wg, L->ws };
      CUdeviceptr o0[4] = { rt->d_q, rt->d_r, rt->d_gate, rt->d_sinks };
      int nbf0 = 0, nq80 = 0;
      for (int i = 0; i < 4; i++) {
        if (!w0[i]) continue;
        if (w0[i]->fmt == INK_F_BF16) nbf0 = 1;
        else if (ink_ptc_fmt_ok(w0[i]->fmt)) nq80 = 1;
      }
      ink_ptc_prep_x(rt, 0, in_q, M, D, nbf0, 0, nq80);
      ink_ptc_launch_projs(rt, w0, o0, 4, 0, in_q, xq_q, M, D, use_ptc_lm);

      const InkDevTensor* w1[2] = { L->wk, k_dyn_p ? L->kd_proj : NULL };
      CUdeviceptr o1[2] = { rt->d_k, rt->d_k_dyn };
      int nbf1 = 0, nq81 = 0;
      for (int i = 0; i < 2; i++) {
        if (!w1[i]) continue;
        if (w1[i]->fmt == INK_F_BF16) nbf1 = 1;
        else if (ink_ptc_fmt_ok(w1[i]->fmt)) nq81 = 1;
      }
      ink_ptc_prep_x(rt, 1, in_k, M, D, nbf1, 0, nq81);
      ink_ptc_launch_projs(rt, w1, o1, 2, 1, in_k, xq_k, M, D, use_ptc_lm);

      const InkDevTensor* w2[2] = { L->wv, v_dyn_p ? L->vd_proj : NULL };
      CUdeviceptr o2[2] = { rt->d_v, rt->d_v_dyn };
      int nbf2 = 0, nq82 = 0;
      for (int i = 0; i < 2; i++) {
        if (!w2[i]) continue;
        if (w2[i]->fmt == INK_F_BF16) nbf2 = 1;
        else if (ink_ptc_fmt_ok(w2[i]->fmt)) nq82 = 1;
      }
      ink_ptc_prep_x(rt, 2, in_v, M, D, nbf2, 0, nq82);
      ink_ptc_launch_projs(rt, w2, o2, 2, 2, in_v, xq_v, M, D, use_ptc_lm);
    }
  } else {
    ink_launch_lin_fast(rt, L->wq, in_q, xq_q, rt->d_q, M, 0, 0, 0, 0);
    ink_launch_lin_fast(rt, L->wk, in_k, xq_k, rt->d_k, M, 0, 0, 0, 0);
    ink_launch_lin_fast(rt, L->wv, in_v, xq_v, rt->d_v, M, 0, 0, 0, 0);
    ink_launch_lin_fast(rt, L->wr, in_q, xq_q, rt->d_r, M, 0, 0, 0, 0);
    ink_launch_lin_fast(rt, L->wg, in_q, xq_q, rt->d_gate, M, 0, 0, 0, 0);
    ink_launch_lin_fast(rt, L->ws, in_q, xq_q, rt->d_sinks, M, 0, 0, 0, 0);
    if (k_dyn_p) ink_launch_lin_fast(rt, L->kd_proj, in_k, xq_k, rt->d_k_dyn, M, 0, 0, 0, 0);
    if (v_dyn_p) ink_launch_lin_fast(rt, L->vd_proj, in_v, xq_v, rt->d_v_dyn, M, 0, 0, 0, 0);
  }
  ink_prof_mark(rt, 1);

  // ---- 3. Post-QKV + Flash-GQA (Tree Zero-Mutation Verify | TC Prefill | M=1 Decode) ----
  if (L->d_swk && L->d_swv && L->relp) {
    CUdeviceptr qsc_p = L->qsc ? L->qsc->ptr : 0, rsc_p = L->rsc ? L->rsc->ptr : 0;
    int qsc_n = L->qsc_elems, rsc_n = L->rsc_elems;
    int swa_a = is_swa, kvc_a = kv_cap;
    int wo_q8 = (L->wo && ink_fmt_uses_q8(L->wo->fmt));

    if (tree_ptr) {
      CUdeviceptr sk_v = rt->d_stage_k + (size_t)v * INK_DS_MAX_TREE * 1024 * 4;
      CUdeviceptr sv_v = rt->d_stage_v + (size_t)v * INK_DS_MAX_TREE * 1024 * 4;
      CUdeviceptr sc_v = rt->d_stage_sconv + (size_t)v * INK_DS_MAX_TREE * 6656 * 4;
      void* apqt[] = { &rt->d_q, &qsc_p, &qsc_n, &rt->d_k, &rt->d_v, (void*)&L->d_swk, (void*)&L->d_swv,
        &k_dyn_p, &v_dyn_p, &rt->conv_k[v], &rt->conv_v[v], &rt->d_r, &rsc_p, &rsc_n,
        &sk_v, &sv_v, &sc_v, &tree_ptr, &swa_a, &pos0, &dpos_ptr, &M,
        (void*)&L->relp->ptr, &rt->d_rel_tbl };
      cuLaunchKernel(rt->ic.fn_post_qkv_tree, 64, (unsigned)M, 1, 128, 1, 1, 0, rt->ic.stream, apqt, NULL);
      ink_prof_mark(rt, 2);

      int nsp = use_dpos ? 4 : ((pos0 < 128) ? 2 : ((pos0 < 512) ? 4 : 8));
      CUdeviceptr aq_red = wo_q8 ? rt->d_xq0 : 0;
      void* askt[] = { &rt->d_q, &rt->d_rel_tbl, &rt->d_sinks, &rt->kv_k[v], &rt->kv_v[v],
        &sk_v, &sv_v, &tree_ptr, &kvc_a, &swa_a, &pos0, &dpos_ptr, &rt->d_part_o, &rt->d_part_m, &rt->d_part_l, &nsp, &M };
      void* are[]  = { &rt->d_part_o, &rt->d_part_m, &rt->d_part_l, &rt->d_gate, &rt->d_attn_out, &aq_red, &nsp, &M };
      cuLaunchKernel(rt->ic.fn_flash_gqa_tree_splitk, (unsigned)(8 * nsp), (unsigned)M, 1, 128, 1, 1, 0, rt->ic.stream, askt, NULL);
      cuLaunchKernel(rt->ic.fn_flash_gqa_reduce, 24, (unsigned)M, 1, 32, 1, 1, 0, rt->ic.stream, are, NULL);
      ink_prof_mark(rt, 3);
    } else if (use_ptc_pf) {
      if (is_swa || (pos0 + M <= 8192)) {
        void* apqp[] = { &rt->d_q, &qsc_p, &qsc_n, &rt->d_k, &rt->d_v, (void*)&L->d_swk, (void*)&L->d_swv,
          &k_dyn_p, &v_dyn_p, &rt->conv_k[v], &rt->conv_v[v], &rt->d_r, &rsc_p, &rsc_n,
          &rt->kv_k[v], &rt->kv_v[v], &kvc_a, &swa_a, &pos0, &M };
        cuLaunchKernel(rt->ic.fn_ptc_post_qkv_par, 64, (unsigned)((M + 7) / 8), 1, 128, 1, 1, 0, rt->ic.stream, apqp, NULL);
        void* ahup[] = { &rt->d_k, &rt->d_v, &rt->conv_k[v], &rt->conv_v[v], &M };
        cuLaunchKernel(rt->ic.fn_ptc_post_qkv_hist_update, 4, 1, 1, 256, 1, 1, 0, rt->ic.stream, ahup, NULL);
      } else {
        CUdeviceptr rp0 = 0, rt0 = 0;
        void* apq[] = { &rt->d_q, &qsc_p, &qsc_n, &rt->d_k, &rt->d_v, (void*)&L->d_swk, (void*)&L->d_swv,
          &k_dyn_p, &v_dyn_p, &rt->conv_k[v], &rt->conv_v[v], &rt->d_r, &rsc_p, &rsc_n,
          &rt->kv_k[v], &rt->kv_v[v], &kvc_a, &swa_a, &pos0, &M, &dpos_ptr, &rp0, &rt0 };
        cuLaunchKernel(rt->ic.fn_post_qkv_fused, 112, 1, 1, 128, 1, 1, 0, rt->ic.stream, apq, NULL);
      }
      ink_prof_mark(rt, 2);

      CUdeviceptr rel_null = 0, tmask_null = 0;
      void* afg[] = { &rt->d_q, &rel_null, &rt->d_r, (void*)&L->relp->ptr, &rt->d_sinks, &rt->d_gate,
        &rt->kv_k[v], &rt->kv_v[v], &kvc_a, &swa_a, &pos0, &tmask_null, &rt->d_attn_out, &M };
      cuLaunchKernel(rt->ic.fn_ptc_flash_gqa, 24, (unsigned)((M + 63) / 64), 1, 128, 1, 1, 0, rt->ic.stream, afg, NULL);
      ink_prof_mark(rt, 3);
    } else {
      CUdeviceptr rp_in = (M <= 8) ? L->relp->ptr : 0;
      CUdeviceptr rt_in = (M <= 8) ? rt->d_rel_tbl : 0;
      void* apq[] = { &rt->d_q, &qsc_p, &qsc_n, &rt->d_k, &rt->d_v, (void*)&L->d_swk, (void*)&L->d_swv,
        &k_dyn_p, &v_dyn_p, &rt->conv_k[v], &rt->conv_v[v], &rt->d_r, &rsc_p, &rsc_n,
        &rt->kv_k[v], &rt->kv_v[v], &kvc_a, &swa_a, &pos0, &M, &dpos_ptr, &rp_in, &rt_in };
      cuLaunchKernel(rt->ic.fn_post_qkv_fused, 112, 1, 1, 128, 1, 1, 0, rt->ic.stream, apq, NULL);
      ink_prof_mark(rt, 2);

      if (M >= 9) {
        void* art[] = { &rt->d_r, (void*)&L->relp->ptr, &rt->d_rel_tbl, &M };
        cuLaunchKernel(rt->ic.fn_rel_table, 24, (unsigned)M, 1, 256, 1, 1, 0, rt->ic.stream, art, NULL);
        void* afp[] = { &rt->d_q, &rt->d_rel_tbl, &rt->d_sinks, &rt->d_gate, &rt->kv_k[v], &rt->kv_v[v],
          &kvc_a, &swa_a, &pos0, &rt->d_attn_out, &M };
        cuLaunchKernel(rt->ic.fn_flash_gqa_prefill, 24, (unsigned)((M + 15) / 16), 1, 128, 1, 1, 0, rt->ic.stream, afp, NULL);
      } else if (M == 1) {
        CUdeviceptr aq_red = wo_q8 ? rt->d_xq0 : 0;
        void* af1[] = { &rt->d_q, &rt->d_rel_tbl, &rt->d_sinks, &rt->d_gate, &rt->kv_k[v], &rt->kv_v[v],
          &kvc_a, &swa_a, &pos0, &dpos_ptr, &rt->d_attn_out, &aq_red };
        cuLaunchKernel(rt->ic.fn_flash_gqa_m1_fast, 24, 1, 1, 256, 1, 1, 0, rt->ic.stream, af1, NULL);
      } else {
        int nsp = 10;
        CUdeviceptr aq_red = wo_q8 ? rt->d_xq0 : 0;
        void* ask[] = { &rt->d_q, &rt->d_rel_tbl, &rt->d_sinks, &rt->kv_k[v], &rt->kv_v[v],
          &kvc_a, &swa_a, &pos0, &dpos_ptr, &rt->d_part_o, &rt->d_part_m, &rt->d_part_l, &nsp, &M };
        void* are[] = { &rt->d_part_o, &rt->d_part_m, &rt->d_part_l, &rt->d_gate, &rt->d_attn_out, &aq_red, &nsp, &M };
        cuLaunchKernel(rt->ic.fn_flash_gqa_splitk, (unsigned)(8 * nsp), (unsigned)M, 1, 128, 1, 1, 0, rt->ic.stream, ask, NULL);
        cuLaunchKernel(rt->ic.fn_flash_gqa_reduce, 24, (unsigned)M, 1, 32, 1, 1, 0, rt->ic.stream, are, NULL);
      }
      ink_prof_mark(rt, 3);
    }
  }

  // ---- 4. O-proj + Post-Attn ShortConv4 + Block Boundary (`ip % block_size == 0` -> add_res = 0!) ----
  int wo_q8 = (L->wo && ink_fmt_uses_q8(L->wo->fmt));
  int is_blk_boundary = (ip % c->block_size == 0);
  if (is_blk_boundary && *n_blocks < 8) {
    cuMemcpyDtoDAsync(rt->d_blocks[*n_blocks], rt->d_x, n_hid * 4, rt->ic.stream);
    block_ptrs[*n_blocks] = rt->d_blocks[*n_blocks];
    (*n_blocks)++;
  }
  int add_res = is_blk_boundary ? 0 : 1;
  if (tree_ptr != 0 && M >= 2 && M <= 16 && L->wo_m1_ok && !rt->exact_mode) {
    int n_wo = (int)L->wo->rows, k_wo = (int)L->wo->cols, fmt_wo = L->wo->fmt;
    CUdeviceptr xq_wo = (fmt_wo == INK_F_Q8ROW) ? rt->d_xq0 : 0;
    void* awo[] = { (void*)&L->wo->ptr, &fmt_wo, &n_wo, &n_wo, &k_wo, &rt->d_attn_out, &xq_wo, &rt->d_o_out, &M };
    cuLaunchKernel(rt->ic.fn_linear_wo_lowm, (unsigned)((n_wo + 7) / 8), 1, 1, 128, 1, 1, 0, rt->ic.stream, awo, NULL);
  } else if ((use_ptc_pf || use_ptc_lm) && L->wo && ink_ptc_fmt_ok(L->wo->fmt)) {
    int nbf = (L->wo->fmt == INK_F_BF16);
    ink_ptc_prep_x(rt, 0, rt->d_attn_out, M, 3072, nbf, 0, !nbf);
    const InkDevTensor* wwo[1] = { L->wo };
    CUdeviceptr owo[1] = { rt->d_o_out };
    ink_ptc_launch_projs(rt, wwo, owo, 1, 0, rt->d_attn_out, wo_q8 ? rt->d_xq0 : 0, M, 3072, use_ptc_lm);
  } else if (M == 1 && !tree_ptr && L->d_pac) {
    ink_launch_lin_fast(rt, L->wo, rt->d_attn_out, wo_q8 ? rt->d_xq0 : 0, rt->d_o_out, 1,
      L->d_pac, rt->conv_a[v], rt->d_x, add_res);
  } else {
    if (wo_q8 && !tree_ptr && M >= 9 && !rt->exact_mode) {
      int k_ao = 3072;
      void* aqo[] = { &rt->d_attn_out, &rt->d_xq0, &M, &k_ao };
      cuLaunchKernel(rt->ic.fn_quantize_q8_1, (unsigned)((M * 96 + 7) / 8), 1, 1, 256, 1, 1, 0, rt->ic.stream, aqo, NULL);
    }
    ink_launch_lin_fast(rt, L->wo, rt->d_attn_out, wo_q8 ? rt->d_xq0 : 0, rt->d_o_out, M, 0, 0, 0, 0);
  }
  if (L->d_pac && (M > 1 || tree_ptr != 0)) {
    int d_a = D;
    if (tree_ptr) {
      CUdeviceptr sc_v = rt->d_stage_sconv + (size_t)v * INK_DS_MAX_TREE * 6656 * 4;
      int ch_off = 2048;
      void* asct[] = { &rt->d_o_out, (void*)&L->d_pac, &rt->conv_a[v], &rt->d_x, &sc_v, &ch_off, &tree_ptr, &M, &d_a, &add_res };
      cuLaunchKernel(rt->ic.fn_sconv4_tree, (unsigned)((D + 255) / 256), (unsigned)M, 1, 256, 1, 1, 0, rt->ic.stream, asct, NULL);
    } else if (use_ptc_pf) {
      void* ascp[] = { &rt->d_o_out, (void*)&L->d_pac, &rt->conv_a[v], &rt->d_x, &M, &d_a, &add_res };
      cuLaunchKernel(rt->ic.fn_ptc_sconv4_par, (unsigned)((D + 255) / 256), (unsigned)((M + 15) / 16), 1, 256, 1, 1, 0, rt->ic.stream, ascp, NULL);
      if (M > 16) {
        void* ashu[] = { &rt->d_o_out, &rt->conv_a[v], &M, &d_a };
        cuLaunchKernel(rt->ic.fn_ptc_sconv4_hist_update, (unsigned)((D + 255) / 256), 1, 1, 256, 1, 1, 0, rt->ic.stream, ashu, NULL);
      }
    } else {
      void* asc[] = { &rt->d_o_out, (void*)&L->d_pac, &rt->conv_a[v], &rt->d_x, &M, &d_a, &add_res };
      cuLaunchKernel(rt->ic.fn_sconv4_seq, (unsigned)((D + 255) / 256), 1, 1, 256, 1, 1, 0, rt->ic.stream, asc, NULL);
    }
  }
  ink_prof_mark(rt, 4);

  // ---- 5. Pre-MLP Depth Mix (AttnRes) + Optional MLP Loop Controller + RMSNorm + Q8_1 ----
  CUdeviceptr paln_p = L->pa_ln ? L->pa_ln->ptr : 0;
  CUdeviceptr moe_xq = (use_ptc_pf && M >= 64) ? 0 : rt->d_xq0;
  if (L->q_mlp_res) {
    InkDepthPtrsHost stp; memset(&stp, 0, sizeof stp);
    for (int b = 0; b < *n_blocks; b++) stp.p[b] = (const float*)block_ptrs[b];
    stp.p[*n_blocks] = (const float*)rt->d_x;
    stp.count = *n_blocks + 1;
    if (has_msg) {
      CUdeviceptr msg_m = rt->d_msgs + 3 * n_hid * 4;
      int d_a = D, d2 = 2 * D, rk = c->gate_rank;
      unsigned b_res = (D == 2304) ? 576u : 256u;
      void* a0[] = { &stp, (void*)&L->q_mlp_res->ptr, &msg_m, &rt->d_moe_in, &rt->d_ctrl_cat, &M, &d_a };
      cuLaunchKernel(rt->ic.fn_mlp_res_cat_rms, (unsigned)M, 1, 1, b_res, 1, 1, 0, rt->ic.stream, a0, NULL);
      void* a1[] = { &rt->d_ctrl_cat, (void*)&L->c_mlp_wd->ptr, &rt->d_ctrl_gate, &M, &d2, &rk };
      cuLaunchKernel(rt->ic.fn_ctrl_down, (unsigned)rk, (unsigned)M, 1, 256, 1, 1, 0, rt->ic.stream, a1, NULL);
      void* a2[] = { &rt->d_moe_in, &msg_m, &rt->d_ctrl_gate, (void*)&L->c_mlp_wg->ptr, (void*)&L->c_mlp_wf->ptr, &rt->d_moe_in, &M, &d_a };
      cuLaunchKernel(rt->ic.fn_ctrl_apply_fast, (unsigned)((D + 31) / 32), (unsigned)M, 1, 128, 1, 1, 0, rt->ic.stream, a2, NULL);
      void* a3[] = { &rt->d_moe_in, &paln_p, &rt->d_moe_in, &moe_xq, &nul, &M, &d_a };
      cuLaunchKernel(rt->ic.fn_rms_norm_q8, (unsigned)M, 1, 1, 256, 1, 1, 0, rt->ic.stream, a3, NULL);
    } else {
      int one_q = 1, d_a = D;
      unsigned b_res = (D == 2304) ? 576u : 256u;
      void* am[] = { &stp, (void*)&L->q_mlp_res->ptr, &rt->d_moe_in, &one_q, &M, &d_a,
        &paln_p, &nul, &nul, &moe_xq, &nul, &nul, &nul, &nul };
      cuLaunchKernel(rt->ic.fn_attn_res_mix_q8, (unsigned)M, 1, 1, b_res, 1, 1, 0, rt->ic.stream, am, NULL);
    }
  } else {
    int d_a = D;
    void* arn2[] = { &rt->d_x, &paln_p, &rt->d_moe_in, &moe_xq, &nul, &M, &d_a };
    cuLaunchKernel(rt->ic.fn_rms_norm_q8, (unsigned)M, 1, 1, 256, 1, 1, 0, rt->ic.stream, arn2, NULL);
  }
  ink_prof_mark(rt, 0);

  // ---- 6. Coalesced Top-8/128 Router + Roofline / TC Grouped-GEMM MoE + Post-MLP ShortConv4 ----
  if (L->rw && L->rb) {
    float rsc_f = c->route_scale;
    int d_a = D;
    if (M == 1) {
      void* arf[] = { &rt->d_moe_in, (void*)&L->rw->ptr, (void*)&L->rb->ptr, &rt->d_route_scores,
        &rt->d_top_idx, &rt->d_top_w, &rt->d_sync_cnt, &rsc_f, &d_a };
      cuLaunchKernel(rt->ic.fn_moe_route_m1_fused, 128, 1, 1, 192, 1, 1, 0, rt->ic.stream, arf, NULL);
    } else if (M <= 16 && rt->ic.ptc_ready) {
      void* arp[] = { &rt->d_moe_in, (void*)&L->rw->ptr, &rt->d_route_scores, &M, &d_a };
      void* ars[] = { &rt->d_route_scores, (void*)&L->rb->ptr, &rt->d_top_idx, &rt->d_top_w, &rsc_f, &M };
      cuLaunchKernel(rt->ic.fn_ptc_moe_route_f32_part, 128, 1, 1, 128, 1, 1, 0, rt->ic.stream, arp, NULL);
      cuLaunchKernel(rt->ic.fn_ptc_moe_route_f32_select, (unsigned)M, 1, 1, 32, 1, 1, 0, rt->ic.stream, ars, NULL);
    } else if (M <= 16) {
      void* arp[] = { &rt->d_moe_in, (void*)&L->rw->ptr, (void*)&L->rb->ptr, &rt->d_route_scores, &M, &d_a };
      void* ars[] = { &rt->d_route_scores, &rt->d_top_idx, &rt->d_top_w, &rsc_f, &M };
      cuLaunchKernel(rt->ic.fn_moe_route_part, 128, 1, 1, 192, 1, 1, 0, rt->ic.stream, arp, NULL);
      cuLaunchKernel(rt->ic.fn_moe_route_select, (unsigned)M, 1, 1, 32, 1, 1, 0, rt->ic.stream, ars, NULL);
    } else if (use_ptc_pf && M >= 128) {
      void* artc[] = { &rt->d_moe_in, (void*)&L->rw->ptr, (void*)&L->rb->ptr, &rt->d_top_idx, &rt->d_top_w, &rsc_f, &M, &d_a };
      cuLaunchKernel(rt->ic.fn_ptc_moe_route_tc, (unsigned)((M + 63) / 64), 1, 1, 256, 1, 1, 0, rt->ic.stream, artc, NULL);
    } else {
      void* ar[] = { &rt->d_moe_in, (void*)&L->rw->ptr, (void*)&L->rb->ptr, &rt->d_top_idx, &rt->d_top_w, &rsc_f, &M, &d_a };
      cuLaunchKernel(rt->ic.fn_moe_route_topk8, (unsigned)M, 1, 1, 256, 1, 1, 0, rt->ic.stream, ar, NULL);
    }
    ink_prof_mark(rt, 5);

    int m8 = M * 8, inter_a = INK_INTER;
    if (tree_ptr != 0 && M >= 2 && M <= 16 && !rt->exact_mode
      && (rt->exp_tier[ip] == INK_MOE_TIER_S23_SF4 || rt->exp_tier[ip] == INK_MOE_TIER_MX8_SF4)) {
      // Zero-atomicAdd 1.00x Unique-Expert Roofline Low-M MoE (100% deterministic & bit-exact with M=1!)
      void* asrt[] = { &rt->d_top_idx, &rt->d_exp_off, &rt->d_slot_ids,
        &rt->d_tile_exp, &rt->d_tile_beg, &rt->d_tile_cnt, &rt->d_n_tiles, &M };
      cuLaunchKernel(rt->ic.fn_moe_sort_lowm, 1, 1, 1, 256, 1, 1, 0, rt->ic.stream, asrt, NULL);
      int max_tiles = (m8 < 128) ? m8 : 128;
      if (rt->exp_tier[ip] == INK_MOE_TIER_S23_SF4) {
        void* agu[] = { &rt->d_exp_tab[ip], &rt->d_slot_ids, &rt->d_tile_exp, &rt->d_tile_beg,
          &rt->d_tile_cnt, &rt->d_n_tiles, &rt->d_xq0, &nul, &rt->d_moe_act_q8 };
        cuLaunchKernel(rt->ic.fn_moe_gu_lowm_s23_sf4, 36, (unsigned)max_tiles, 1, 256, 1, 1, 0, rt->ic.stream, agu, NULL);
        ink_prof_mark(rt, 6);
        void* adn[] = { &rt->d_exp_tab[ip], &rt->d_slot_ids, &rt->d_tile_exp, &rt->d_tile_beg,
          &rt->d_tile_cnt, &rt->d_n_tiles, &rt->d_top_w, &rt->d_moe_act_q8, &rt->d_moe_slot_out };
        cuLaunchKernel(rt->ic.fn_moe_dn_lowm_s23_sf4, 36, (unsigned)max_tiles, 1, 256, 1, 1, 0, rt->ic.stream, adn, NULL);
      } else {
        void* agu[] = { &rt->d_exp_tab[ip], &rt->d_slot_ids, &rt->d_tile_exp, &rt->d_tile_beg,
          &rt->d_tile_cnt, &rt->d_n_tiles, &rt->d_moe_in, &rt->d_xq0, &rt->d_moe_act, &rt->d_moe_act_q8 };
        cuLaunchKernel(rt->ic.fn_moe_gu_lowm_mx8_sf4, 36, (unsigned)max_tiles, 1, 256, 1, 1, 0, rt->ic.stream, agu, NULL);
        ink_prof_mark(rt, 6);
        void* adn[] = { &rt->d_exp_tab[ip], &rt->d_slot_ids, &rt->d_tile_exp, &rt->d_tile_beg,
          &rt->d_tile_cnt, &rt->d_n_tiles, &rt->d_top_w, &rt->d_moe_act, &rt->d_moe_act_q8, &rt->d_moe_slot_out };
        cuLaunchKernel(rt->ic.fn_moe_dn_lowm_mx8_sf4, 36, (unsigned)max_tiles, 1, 256, 1, 1, 0, rt->ic.stream, adn, NULL);
      }
      void* ared[] = { &rt->d_moe_slot_out, &rt->d_moe_out, &M, &d_a };
      cuLaunchKernel(rt->ic.fn_moe_reduce8_lowm, (unsigned)((D + 255) / 256), (unsigned)M, 1, 256, 1, 1, 0, rt->ic.stream, ared, NULL);
      if (L->d_pmc) {
        int add1 = 1, ch_off = 4352;
        CUdeviceptr sc_v = rt->d_stage_sconv + (size_t)v * INK_DS_MAX_TREE * 6656 * 4;
        void* asct[] = { &rt->d_moe_out, (void*)&L->d_pmc, &rt->conv_m[v], &rt->d_x, &sc_v, &ch_off, &tree_ptr, &M, &d_a, &add1 };
        cuLaunchKernel(rt->ic.fn_sconv4_tree, (unsigned)((D + 255) / 256), (unsigned)M, 1, 256, 1, 1, 0, rt->ic.stream, asct, NULL);
      }
      ink_prof_mark(rt, 7);
    } else if ((use_ptc_pf && M >= 64) || use_ptc_lm) {
      uint8_t tier = rt->exp_tier[ip];
      int need_q8 = (tier != INK_MOE_TIER_MX8_SF4);
      ink_ptc_prep_x(rt, 0, rt->d_moe_in, M, D, 0, 1, need_q8);
      int bm_tile = (use_ptc_pf && M >= 64) ? 32 : 16;
      void* asrt[] = { &rt->d_top_idx, &rt->d_exp_off, &rt->d_slot_ids,
        &rt->d_tile_exp, &rt->d_tile_beg, &rt->d_tile_cnt, &rt->d_n_tiles, &M, &bm_tile };
      cuLaunchKernel(rt->ic.fn_ptc_moe_sort, 1, 1, 1, 256, 1, 1, 0, rt->ic.stream, asrt, NULL);
      int max_tiles = (m8 < 128 + (m8 / bm_tile)) ? m8 : (128 + (m8 / bm_tile));
      if (bm_tile == 32) {
        void* agu[] = { &rt->d_exp_tab[ip], &rt->d_slot_ids, &rt->d_tile_exp, &rt->d_tile_beg,
          &rt->d_tile_cnt, &rt->d_n_tiles, &rt->d_ptc_x16[0],
          &rt->d_ptc_xq[0], &rt->d_ptc_xd[0], &rt->d_ptc_xs[0], &rt->d_moe_act, &rt->d_ptc_act16 };
        cuLaunchKernel(rt->ic.fn_ptc_moe_gu_situ_32, 18, (unsigned)max_tiles, 1, 256, 1, 1, 0, rt->ic.stream, agu, NULL);
        if (need_q8) {
          int ng = m8 * (inter_a >> 6);
          void* aqa[] = { &rt->d_moe_act, &rt->d_ptc_actq, &rt->d_ptc_actd, &rt->d_ptc_acts, &m8, &inter_a };
          cuLaunchKernel(rt->ic.fn_ptc_quantize_q8_64, (unsigned)((ng + 7) / 8), 1, 1, 256, 1, 1, 0, rt->ic.stream, aqa, NULL);
        }
      } else {
        // Wave 2 Turbo: contiguous cp.async16 + 284-TOPS IMMA / 142-TFLOPS HMMA + fused in-SMEM Q8_64!
        void* agu[] = { &rt->d_exp_tab[ip], &rt->d_slot_ids, &rt->d_tile_exp, &rt->d_tile_beg,
          &rt->d_tile_cnt, &rt->d_n_tiles, &rt->d_ptc_x16[0],
          &rt->d_ptc_xq[0], &rt->d_ptc_xd[0], &rt->d_ptc_xs[0],
          &rt->d_ptc_actq, &rt->d_ptc_actd, &rt->d_ptc_acts, &rt->d_ptc_act16, &nul };
        cuLaunchKernel(rt->ic.fn_ptc_moe_gu_lowm_q8, 18, (unsigned)max_tiles, 1, 256, 1, 1, 0, rt->ic.stream, agu, NULL);
      }
      ink_prof_mark(rt, 6);
      cuMemsetD8Async(rt->d_moe_out, 0, n_hid * 4, rt->ic.stream);
      if (bm_tile == 32) {
        void* adn[] = { &rt->d_exp_tab[ip], &rt->d_slot_ids, &rt->d_tile_exp, &rt->d_tile_beg,
          &rt->d_tile_cnt, &rt->d_n_tiles, &rt->d_top_w, &rt->d_ptc_act16,
          &rt->d_ptc_actq, &rt->d_ptc_actd, &rt->d_ptc_acts, &rt->d_moe_out };
        cuLaunchKernel(rt->ic.fn_ptc_moe_dn_32, 18, (unsigned)max_tiles, 1, 256, 1, 1, 0, rt->ic.stream, adn, NULL);
      } else {
        void* adn[] = { &rt->d_exp_tab[ip], &rt->d_slot_ids, &rt->d_tile_exp, &rt->d_tile_beg,
          &rt->d_tile_cnt, &rt->d_n_tiles, &rt->d_top_w, &rt->d_ptc_act16,
          &rt->d_ptc_actq, &rt->d_ptc_actd, &rt->d_ptc_acts, &rt->d_moe_out };
        cuLaunchKernel(rt->ic.fn_ptc_moe_dn_lowm, 36, (unsigned)max_tiles, 1, 128, 1, 1, 0, rt->ic.stream, adn, NULL);
      }
      if (L->d_pmc) {
        int add1 = 1;
        if (tree_ptr) {
          CUdeviceptr sc_v = rt->d_stage_sconv + (size_t)v * INK_DS_MAX_TREE * 6656 * 4;
          int ch_off = 4352;
          void* asct[] = { &rt->d_moe_out, (void*)&L->d_pmc, &rt->conv_m[v], &rt->d_x, &sc_v, &ch_off, &tree_ptr, &M, &d_a, &add1 };
          cuLaunchKernel(rt->ic.fn_sconv4_tree, (unsigned)((D + 255) / 256), (unsigned)M, 1, 256, 1, 1, 0, rt->ic.stream, asct, NULL);
        } else {
          void* ascp[] = { &rt->d_moe_out, (void*)&L->d_pmc, &rt->conv_m[v], &rt->d_x, &M, &d_a, &add1 };
          cuLaunchKernel(rt->ic.fn_ptc_sconv4_par, (unsigned)((D + 255) / 256), (unsigned)((M + 15) / 16), 1, 256, 1, 1, 0, rt->ic.stream, ascp, NULL);
          if (M > 16) {
            void* ashu[] = { &rt->d_moe_out, &rt->conv_m[v], &M, &d_a };
            cuLaunchKernel(rt->ic.fn_ptc_sconv4_hist_update, (unsigned)((D + 255) / 256), 1, 1, 256, 1, 1, 0, rt->ic.stream, ashu, NULL);
          }
        }
      }
      ink_prof_mark(rt, 7);
    } else if (M >= 64 && !rt->exact_mode) {
      void* abk[] = { &rt->d_top_idx, &rt->d_exp_off, &rt->d_slot_ids, &rt->d_tile_exp, &rt->d_tile_beg, &rt->d_tile_cnt, &rt->d_n_tiles, &M };
      cuLaunchKernel(rt->ic.fn_moe_bucket_m, 1, 1, 1, 256, 1, 1, 0, rt->ic.stream, abk, NULL);
      int max_tiles = (m8 < 128 + (m8 >> 4)) ? m8 : (128 + (m8 >> 4));
      void* agub[] = { &rt->d_exp_tab[ip], &rt->d_slot_ids, &rt->d_tile_exp, &rt->d_tile_beg, &rt->d_tile_cnt, &rt->d_n_tiles, &rt->d_moe_in, &rt->d_xq0, &rt->d_moe_act };
      cuLaunchKernel(rt->ic.fn_moe_gu_situ_batched, 1152 / 32, (unsigned)max_tiles, 1, 128, 1, 1, 0, rt->ic.stream, agub, NULL);
      ink_prof_mark(rt, 6);
      cuMemsetD8Async(rt->d_moe_out, 0, n_hid * 4, rt->ic.stream);
      void* adnb[] = { &rt->d_exp_tab[ip], &rt->d_slot_ids, &rt->d_tile_exp, &rt->d_tile_beg, &rt->d_tile_cnt, &rt->d_n_tiles, &rt->d_top_w, &rt->d_moe_act, &nul, &rt->d_moe_out };
      cuLaunchKernel(rt->ic.fn_moe_dn_batched, 2304 / 64, (unsigned)max_tiles, 1, 128, 1, 1, 0, rt->ic.stream, adnb, NULL);
      if (L->d_pmc) {
        int add1 = 1;
        void* asc2[] = { &rt->d_moe_out, (void*)&L->d_pmc, &rt->conv_m[v], &rt->d_x, &M, &d_a, &add1 };
        cuLaunchKernel(rt->ic.fn_sconv4_seq, (unsigned)((D + 255) / 256), 1, 1, 256, 1, 1, 0, rt->ic.stream, asc2, NULL);
      }
      ink_prof_mark(rt, 7);
    } else {
      CUdeviceptr pmc_p = (M == 1 && !tree_ptr && L->d_pmc) ? L->d_pmc : 0;
      CUdeviceptr cm_p  = (M == 1 && !tree_ptr && L->d_pmc) ? rt->conv_m[v] : 0;
      CUdeviceptr rx_p  = (M == 1 && !tree_ptr && L->d_pmc) ? rt->d_x : 0;
      uint8_t tier = rt->exp_tier[ip];
      if (rt->exact_mode) {
        // 100% Exact Deterministic FP32 MoE (zero atomicAdd, zero Q8_1 quantization)
        void* agu[] = { &rt->d_exp_tab[ip], &rt->d_top_idx, &rt->d_moe_in, &nul, &rt->d_moe_act, &M };
        cuLaunchKernel(rt->ic.fn_moe_gu_situ, 1152 / 8, (unsigned)m8, 1, 128, 1, 1, 0, rt->ic.stream, agu, NULL);
        ink_prof_mark(rt, 6);
        void* adn[] = { &rt->d_exp_tab[ip], &rt->d_top_idx, &rt->d_top_w, &rt->d_moe_act, &nul, &rt->d_moe_out, &M, &pmc_p, &cm_p, &rx_p };
        cuLaunchKernel(rt->ic.fn_moe_dn_reduce, 2304 / 4, (unsigned)M, 1, 128, 1, 1, 0, rt->ic.stream, adn, NULL);
        ink_prof_mark(rt, 7);
      } else if (tier == INK_MOE_TIER_S23_SF4) {
        void* agu[] = { &rt->d_exp_tab[ip], &rt->d_top_idx, &rt->d_xq0, &nul, &rt->d_moe_act_q8, &M };
        cuLaunchKernel(rt->ic.fn_moe_gu_s23_sf4, 36, (unsigned)m8, 1, 256, 1, 1, 0, rt->ic.stream, agu, NULL);
        ink_prof_mark(rt, 6);
        void* adn[] = { &rt->d_exp_tab[ip], &rt->d_top_idx, &rt->d_top_w, &rt->d_moe_act_q8, &rt->d_moe_out, &M, &pmc_p, &cm_p, &rx_p };
        cuLaunchKernel(rt->ic.fn_moe_dn_s23_sf4, 288, (unsigned)M, 1, 256, 1, 1, 0, rt->ic.stream, adn, NULL);
        ink_prof_mark(rt, 7);
      } else if (tier == INK_MOE_TIER_MX8_SF4) {
        void* agu[] = { &rt->d_exp_tab[ip], &rt->d_top_idx, &rt->d_moe_in, &rt->d_xq0, &rt->d_moe_act, &rt->d_moe_act_q8, &M };
        cuLaunchKernel(rt->ic.fn_moe_gu_mx8_sf4, 36, (unsigned)m8, 1, 256, 1, 1, 0, rt->ic.stream, agu, NULL);
        ink_prof_mark(rt, 6);
        void* adn[] = { &rt->d_exp_tab[ip], &rt->d_top_idx, &rt->d_top_w, &rt->d_moe_act, &rt->d_moe_act_q8, &rt->d_moe_out, &M, &pmc_p, &cm_p, &rx_p };
        cuLaunchKernel(rt->ic.fn_moe_dn_mx8_sf4, 288, (unsigned)M, 1, 256, 1, 1, 0, rt->ic.stream, adn, NULL);
        ink_prof_mark(rt, 7);
      } else if (tier == INK_MOE_TIER_SK_HI) {
        void* agu[] = { &rt->d_exp_tab[ip], &rt->d_top_idx, &rt->d_xq0, &nul, &rt->d_moe_act_q8, &M };
        cuLaunchKernel(rt->ic.fn_moe_gu_sk_hi, 36, (unsigned)m8, 1, 128, 1, 1, 0, rt->ic.stream, agu, NULL);
        ink_prof_mark(rt, 6);
        void* adn[] = { &rt->d_exp_tab[ip], &rt->d_top_idx, &rt->d_top_w, &rt->d_moe_act_q8, &rt->d_moe_out, &M, &pmc_p, &cm_p, &rx_p };
        cuLaunchKernel(rt->ic.fn_moe_dn_sk_hi, 288, (unsigned)M, 1, 128, 1, 1, 0, rt->ic.stream, adn, NULL);
        ink_prof_mark(rt, 7);
      } else {
        CUfunction fn_gu = rt->exp_fast_ok[ip] ? rt->ic.fn_moe_gu_situ_fast : rt->ic.fn_moe_gu_situ;
        CUfunction fn_dn = rt->exp_fast_ok[ip] ? rt->ic.fn_moe_dn_reduce_fast : rt->ic.fn_moe_dn_reduce;
        void* agu[] = { &rt->d_exp_tab[ip], &rt->d_top_idx, &rt->d_moe_in, &rt->d_xq0, &rt->d_moe_act, &M };
        cuLaunchKernel(fn_gu, 1152 / 8, (unsigned)m8, 1, 128, 1, 1, 0, rt->ic.stream, agu, NULL);
        void* aqa[] = { &rt->d_moe_act, &rt->d_moe_act_q8, &m8, &inter_a };
        cuLaunchKernel(rt->ic.fn_quantize_q8_1, (unsigned)((m8 * 36 + 7) / 8), 1, 1, 256, 1, 1, 0, rt->ic.stream, aqa, NULL);
        ink_prof_mark(rt, 6);
        void* adn[] = { &rt->d_exp_tab[ip], &rt->d_top_idx, &rt->d_top_w, &rt->d_moe_act, &rt->d_moe_act_q8, &rt->d_moe_out, &M, &pmc_p, &cm_p, &rx_p };
        cuLaunchKernel(fn_dn, 2304 / 4, (unsigned)M, 1, 128, 1, 1, 0, rt->ic.stream, adn, NULL);
        ink_prof_mark(rt, 7);
      }
      if ((M > 1 || tree_ptr != 0) && L->d_pmc) {
        int add1 = 1;
        if (tree_ptr) {
          CUdeviceptr sc_v = rt->d_stage_sconv + (size_t)v * INK_DS_MAX_TREE * 6656 * 4;
          int ch_off = 4352;
          void* asct[] = { &rt->d_moe_out, (void*)&L->d_pmc, &rt->conv_m[v], &rt->d_x, &sc_v, &ch_off, &tree_ptr, &M, &d_a, &add1 };
          cuLaunchKernel(rt->ic.fn_sconv4_tree, (unsigned)((D + 255) / 256), (unsigned)M, 1, 256, 1, 1, 0, rt->ic.stream, asct, NULL);
        } else {
          void* asc2[] = { &rt->d_moe_out, (void*)&L->d_pmc, &rt->conv_m[v], &rt->d_x, &M, &d_a, &add1 };
          cuLaunchKernel(rt->ic.fn_sconv4_seq, (unsigned)((D + 255) / 256), 1, 1, 256, 1, 1, 0, rt->ic.stream, asc2, NULL);
        }
      }
    }
  }
}

// Emit FULL 48-Visit Inkling 2 Mini Forward + Tap Captures + Screened/Fused/Low-M Unembed into rt->ic.stream
// tree_ptr != 0 -> Zero-Mutation Speculative Verify (Block-8 or Tree-16) computing argmax for ALL M tokens!
static int ink_rt_emit_forward(
    InkGpuRuntime* rt, int M, int pos0, int use_dpos, int want_taps, int want_full_logits, CUdeviceptr tree_ptr) {
  const InkCfg* c = &rt->meta.cfg;
  const int D = c->hidden;
  const size_t n_hid = (size_t)M * D;
  if (!rt->t_emb || !rt->t_enw) return -1;

  if (rt->prof_enable && !use_dpos) {
    if (!rt->prof_ev_init) {
      for (int i = 0; i < 640; i++) cuEventCreate(&rt->prof_ev[i], CU_EVENT_DEFAULT);
      rt->prof_ev_init = 1;
    }
    rt->prof_n = 0;
    ink_prof_mark(rt, -1); // start timestamp (index 0)
  }

  // 0. Token Embed + Embed RMSNorm -> d_x
  {
    int fmt = rt->t_emb->fmt, vp = c->vocab_padded, d_a = D;
    void* ae[] = { (void*)&rt->t_emb->ptr, &fmt, &vp, (void*)&rt->t_enw->ptr, &rt->d_ids, &rt->d_x, &M, &d_a };
    cuLaunchKernel(rt->ic.fn_embed_norm, (unsigned)M, 1, 1, 256, 1, 1, 0, rt->ic.stream, ae, NULL);
  }
  ink_prof_mark(rt, 9);

  CUdeviceptr block_ptrs[8] = {0};
  int n_blocks = 0;
  int visit = 0;

  // 1. Prelude: physical layers 0..5 (visits 0..5)
  for (int ip = 0; ip < c->core_start; ip++) {
    if (want_taps && rt->tap_pre_visit && visit == 5) cuMemcpyDtoDAsync(rt->d_taps[0], rt->d_x, n_hid * 4, rt->ic.stream);
    ink_rt_emit_visit(rt, visit, ip, NULL, M, pos0, use_dpos, tree_ptr, &n_blocks, block_ptrs);
    if (want_taps && !rt->tap_pre_visit && visit == 5) cuMemcpyDtoDAsync(rt->d_taps[0], rt->d_x, n_hid * 4, rt->ic.stream);
    visit++;
  }

  // Save prelude state & prelude_blocks (n_blocks == 1!)
  cuMemcpyDtoDAsync(rt->d_prelude, rt->d_x, n_hid * 4, rt->ic.stream);
  int n_pre_blk = n_blocks;
  for (int b = 0; b < n_pre_blk && b < 2; b++) {
    cuMemcpyDtoDAsync(rt->d_pre_blocks[b], block_ptrs[b], n_hid * 4, rt->ic.stream);
  }

  // 2. Looped Core: physical layers 6..17 x 3 passes (visits 6..41)
  int n_bank = 0;
  for (int pass = 0; pass < c->num_passes; pass++) {
    if (pass > 0) {
      n_bank = n_blocks - (n_pre_blk + 1);
      if (n_bank < 0) n_bank = 0;
      if (n_bank > 4) n_bank = 4;
      for (int b = 0; b < n_bank; b++) {
        cuMemcpyDtoDAsync(rt->d_bank[b], block_ptrs[n_pre_blk + 1 + b], n_hid * 4, rt->ic.stream);
      }
      cuMemcpyDtoDAsync(rt->d_bank_out, rt->d_x, n_hid * 4, rt->ic.stream);
      cuMemcpyDtoDAsync(rt->d_x, rt->d_prelude, n_hid * 4, rt->ic.stream);
      n_blocks = n_pre_blk;
      for (int b = 0; b < n_pre_blk && b < 2; b++) {
        cuMemcpyDtoDAsync(rt->d_blocks[b], rt->d_pre_blocks[b], n_hid * 4, rt->ic.stream);
        block_ptrs[b] = rt->d_blocks[b];
      }
    }
    InkDepthPtrsHost bst; memset(&bst, 0, sizeof bst);
    if (pass > 0) {
      for (int b = 0; b < n_bank; b++) bst.p[b] = (const float*)rt->d_bank[b];
      bst.p[n_bank] = (const float*)rt->d_bank_out;
      bst.count = n_bank + 1;
    }
    for (int ip = c->core_start; ip < c->core_end; ip++) {
      if (want_taps && rt->tap_pre_visit) {
        if (visit == 23) cuMemcpyDtoDAsync(rt->d_taps[1], rt->d_x, n_hid * 4, rt->ic.stream);
        else if (visit == 41) cuMemcpyDtoDAsync(rt->d_taps[2], rt->d_x, n_hid * 4, rt->ic.stream);
      }
      ink_rt_emit_visit(rt, visit, ip, (pass > 0) ? &bst : NULL, M, pos0, use_dpos, tree_ptr, &n_blocks, block_ptrs);
      if (want_taps && !rt->tap_pre_visit) {
        if (visit == 23) cuMemcpyDtoDAsync(rt->d_taps[1], rt->d_x, n_hid * 4, rt->ic.stream);
        else if (visit == 41) cuMemcpyDtoDAsync(rt->d_taps[2], rt->d_x, n_hid * 4, rt->ic.stream);
      }
      visit++;
    }
  }

  // 3. Coda: physical layers 18..23 (visits 42..47)
  for (int ip = c->core_end; ip < c->n_phys; ip++) {
    ink_rt_emit_visit(rt, visit, ip, NULL, M, pos0, use_dpos, tree_ptr, &n_blocks, block_ptrs);
    visit++;
  }

  // 4. Final Output AttnRes Depth Mix + Output RMSNorm + Q8_1 + Exact (||h||_2, ||h - h_hat||_2) + Tap 48!
  CUdeviceptr nul = 0;
  CUdeviceptr fn_p = rt->t_fn ? rt->t_fn->ptr : 0;
  int euq_lm = (rt->is_eukc && rt->ic.euq_ready && rt->t_lm && rt->t_lm->is_euq);
  int use_scr_m1 = (!euq_lm && M == 1 && !tree_ptr && !want_full_logits && !rt->exact_mode && rt->screen_mode != INK_SCR_OFF && rt->t_lm != NULL);
  int lm_need_q8 = euq_lm || (!rt->exact_mode && ((rt->t_lm && ink_fmt_uses_q8(rt->t_lm->fmt))
                || (use_scr_m1 && (rt->screen_mode == INK_SCR_I4_DP4A || rt->screen_mode == INK_SCR_I8_DP4A))));
  CUdeviceptr lmq_dst = lm_need_q8 ? rt->d_xq0 : 0;
  CUdeviceptr hn_dst  = use_scr_m1 ? rt->d_hnorm : 0;
  CUdeviceptr he_dst  = (use_scr_m1 && (rt->screen_mode == INK_SCR_I4_DP4A || rt->screen_mode == INK_SCR_I8_DP4A)) ? rt->d_herr : 0;

  if (euq_lm) {
    int lm_hblk = rt->t_lm->hadamard_blk > 0 ? rt->t_lm->hadamard_blk : 64;
    uint32_t lm_seed = rt->t_lm->rht_seed ? rt->t_lm->rht_seed : (rt->euq_rht_seed ? rt->euq_rht_seed : EUQ_DEFAULT_RHT_SEED);
    if (rt->t_out_q) {
      InkDepthPtrsHost stp; memset(&stp, 0, sizeof stp);
      for (int b = 0; b < n_blocks; b++) stp.p[b] = (const float*)block_ptrs[b];
      stp.p[n_blocks] = (const float*)rt->d_x;
      stp.count = n_blocks + 1;
      int one_q = 1, d_a = D;
      unsigned b_res = (D == 2304) ? 576u : 256u;
      void* am[] = { &stp, (void*)&rt->t_out_q->ptr, &rt->d_h_norm, &one_q, &M, &d_a,
        &fn_p, &nul, &nul, &rt->d_xq0, &nul, &nul, &lm_hblk, &lm_seed };
      cuLaunchKernel(rt->ic.fn_euq_attn_res_mix_fwht_q8, (unsigned)M, 1, 1, b_res, 1, 1, 0, rt->ic.stream, am, NULL);
    } else {
      ink_euq_launch_rms_fwht_q8(rt, rt->d_x, fn_p, rt->d_h_norm, rt->d_xq0, M, D, c->rms_eps, lm_hblk);
    }
  } else if (rt->t_out_q) {
    InkDepthPtrsHost stp; memset(&stp, 0, sizeof stp);
    for (int b = 0; b < n_blocks; b++) stp.p[b] = (const float*)block_ptrs[b];
    stp.p[n_blocks] = (const float*)rt->d_x;
    stp.count = n_blocks + 1;
    int one_q = 1, d_a = D;
    unsigned b_res = (D == 2304) ? 576u : 256u;
    void* am[] = { &stp, (void*)&rt->t_out_q->ptr, &rt->d_h_norm, &one_q, &M, &d_a,
      &fn_p, &nul, &nul, &lmq_dst, &nul, &nul, &hn_dst, &he_dst };
    cuLaunchKernel(rt->ic.fn_attn_res_mix_q8, (unsigned)M, 1, 1, b_res, 1, 1, 0, rt->ic.stream, am, NULL);
  } else {
    int d_a = D;
    void* arnf[] = { &rt->d_x, &fn_p, &rt->d_h_norm, &lmq_dst, &hn_dst, &M, &d_a };
    cuLaunchKernel(rt->ic.fn_rms_norm_q8, (unsigned)M, 1, 1, 256, 1, 1, 0, rt->ic.stream, arnf, NULL);
  }
  if (want_taps) cuMemcpyDtoDAsync(rt->d_taps[3], rt->d_h_norm, n_hid * 4, rt->ic.stream);
  ink_prof_mark(rt, 0);

  // 5. Unembed + Softcap(30) Argmax (EUQ-LM4/H4 | Exact 2-Stage Screened | Low-M Verify | Prefill | Full Logits)
  int V = c->vocab_unpadded;
  float cap = c->logit_softcap;
  int d_a = D;
  if (euq_lm) {
    int lfmt = rt->t_lm->euq_fmt, lcb = rt->t_lm->codebook_id;
    int lgs = rt->t_lm->group_size > 0 ? rt->t_lm->group_size : 64;
    if (want_full_logits) {
      int m_lg = (M <= 16) ? M : 16;
      int v_stride = (int)rt->t_lm->rows;
      ink_euq_launch_mat_m(rt, rt->t_lm, rt->d_xq0, rt->d_logits, m_lg, 0, 0, 0, 0);
      void* aam[] = { &rt->d_logits, &V, &v_stride, &cap, &rt->d_argmax_id, &rt->d_argmax_val };
      cuLaunchKernel(rt->ic.fn_softcap_argmax, (unsigned)m_lg, 1, 1, 256, 1, 1, 0, rt->ic.stream, aam, NULL);
    } else if (M == 1 || tree_ptr != 0) {
      int nparts = 328, roff = 0;
      if (rt->verify_exact && tree_ptr != 0 && M > 1) {
        // Bit-exact M=1 DP4A unembed per verified token (eliminates IMMA vs DP4A 1-ULP tie flips!)
        int one_m = 1;
        size_t xq_row = (size_t)(D >> 5) * INK_Q8_1_BYTES;
        for (int mi = 0; mi < M; mi++) {
          CUdeviceptr xq_m = rt->d_xq0 + (size_t)mi * xq_row;
          CUdeviceptr id_m = rt->d_argmax_id + (size_t)mi * 4u;
          CUdeviceptr vl_m = rt->d_argmax_val + (size_t)mi * 4u;
          void* au[] = { (void*)&rt->t_lm->ptr, (void*)&rt->t_lm->ptr1, &lfmt, &lcb, &lgs,
            &V, &d_a, &xq_m, &one_m, &cap, &rt->d_ptc_part_v, &rt->d_ptc_part_i, &roff };
          cuLaunchKernel(rt->ic.fn_euq_unembed_argmax, (unsigned)nparts, 1, 1, 128, 1, 1, 0, rt->ic.stream, au, NULL);
          void* amg[] = { &rt->d_ptc_part_v, &rt->d_ptc_part_i, &nparts, &one_m, &id_m, &vl_m };
          cuLaunchKernel(rt->ic.fn_euq_argmax_merge_m, 1, 1, 1, 256, 1, 1, 0, rt->ic.stream, amg, NULL);
        }
      } else {
        void* au[] = { (void*)&rt->t_lm->ptr, (void*)&rt->t_lm->ptr1, &lfmt, &lcb, &lgs,
          &V, &d_a, &rt->d_xq0, &M, &cap, &rt->d_ptc_part_v, &rt->d_ptc_part_i, &roff };
        cuLaunchKernel(rt->ic.fn_euq_unembed_argmax, (unsigned)nparts, (unsigned)((M + 15) / 16), 1, 128, 1, 1, 0, rt->ic.stream, au, NULL);
        void* amg[] = { &rt->d_ptc_part_v, &rt->d_ptc_part_i, &nparts, &M, &rt->d_argmax_id, &rt->d_argmax_val };
        cuLaunchKernel(rt->ic.fn_euq_argmax_merge_m, (unsigned)M, 1, 1, 256, 1, 1, 0, rt->ic.stream, amg, NULL);
      }
    } else {
      // Prefill M > 1 without full logits: unembed ONLY the last token!
      int nparts = 328, roff = 0, one_m = 1;
      CUdeviceptr last_xq = rt->d_xq0 + (size_t)(M - 1) * (D >> 5) * INK_Q8_1_BYTES;
      CUdeviceptr last_id = rt->d_argmax_id + (size_t)(M - 1) * 4;
      CUdeviceptr last_vl = rt->d_argmax_val + (size_t)(M - 1) * 4;
      void* au[] = { (void*)&rt->t_lm->ptr, (void*)&rt->t_lm->ptr1, &lfmt, &lcb, &lgs,
        &V, &d_a, &last_xq, &one_m, &cap, &rt->d_ptc_part_v, &rt->d_ptc_part_i, &roff };
      cuLaunchKernel(rt->ic.fn_euq_unembed_argmax, (unsigned)nparts, 1, 1, 128, 1, 1, 0, rt->ic.stream, au, NULL);
      void* amg[] = { &rt->d_ptc_part_v, &rt->d_ptc_part_i, &nparts, &one_m, &last_id, &last_vl };
      cuLaunchKernel(rt->ic.fn_euq_argmax_merge_m, 1, 1, 1, 256, 1, 1, 0, rt->ic.stream, amg, NULL);
    }
  } else if (use_scr_m1 && rt->screen_mode == INK_SCR_I4_DP4A) {
    int nparts = 256, lfmt = rt->t_lm->fmt, ntot = (int)rt->t_lm->rows;
    void* aprep[] = { &rt->d_scr_lmax };
    cuLaunchKernel(rt->ic.fn_graph_step_prep, 1, 1, 1, 32, 1, 1, 0, rt->ic.stream, aprep, NULL);
    void* ap1[] = { &rt->d_scr_q, &rt->d_scr_sc, &rt->d_scr_eps, &rt->d_scr_wn,
      &rt->d_xq0, &rt->d_hnorm, &rt->d_herr, &rt->d_scr_hat, &rt->d_scr_lmax, &V, &d_a };
    cuLaunchKernel(rt->ic.fn_scr_pass1_i4_dp4a, (unsigned)((V + 15) / 16), 1, 1, 128, 1, 1, 0, rt->ic.stream, ap1, NULL);
    void* ap2[] = { (void*)&rt->t_lm->ptr, &lfmt, &ntot, &rt->d_scr_hat, &rt->d_scr_eps, &rt->d_scr_wn,
      &rt->d_h_norm, &rt->d_hnorm, &rt->d_herr, &rt->d_scr_lmax, &cap, &V, &d_a, &rt->d_part_v, &rt->d_part_i };
    cuLaunchKernel(rt->ic.fn_scr_pass2_exact, (unsigned)nparts, 1, 1, 256, 1, 1, 0, rt->ic.stream, ap2, NULL);
    void* amg[] = { &rt->d_part_v, &rt->d_part_i, &nparts, &rt->d_argmax_id, &rt->d_argmax_val };
    cuLaunchKernel(rt->ic.fn_argmax_merge, 1, 1, 1, 256, 1, 1, 0, rt->ic.stream, amg, NULL);
  } else if (use_scr_m1 && rt->screen_mode == INK_SCR_I8_DP4A) {
    int nparts = 256, lfmt = rt->t_lm->fmt, ntot = (int)rt->t_lm->rows;
    void* aprep[] = { &rt->d_scr_lmax };
    cuLaunchKernel(rt->ic.fn_graph_step_prep, 1, 1, 1, 32, 1, 1, 0, rt->ic.stream, aprep, NULL);
    void* ap1[] = { &rt->d_scr_q, &rt->d_scr_sc, &rt->d_scr_eps, &rt->d_scr_wn,
      &rt->d_xq0, &rt->d_hnorm, &rt->d_herr, &rt->d_scr_hat, &rt->d_scr_lmax, &V, &d_a };
    cuLaunchKernel(rt->ic.fn_scr_pass1_i8_dp4a, (unsigned)((V + 15) / 16), 1, 1, 128, 1, 1, 0, rt->ic.stream, ap1, NULL);
    void* ap2[] = { (void*)&rt->t_lm->ptr, &lfmt, &ntot, &rt->d_scr_hat, &rt->d_scr_eps, &rt->d_scr_wn,
      &rt->d_h_norm, &rt->d_hnorm, &rt->d_herr, &rt->d_scr_lmax, &cap, &V, &d_a, &rt->d_part_v, &rt->d_part_i };
    cuLaunchKernel(rt->ic.fn_scr_pass2_exact, (unsigned)nparts, 1, 1, 256, 1, 1, 0, rt->ic.stream, ap2, NULL);
    void* amg[] = { &rt->d_part_v, &rt->d_part_i, &nparts, &rt->d_argmax_id, &rt->d_argmax_val };
    cuLaunchKernel(rt->ic.fn_argmax_merge, 1, 1, 1, 256, 1, 1, 0, rt->ic.stream, amg, NULL);
  } else if (use_scr_m1 && rt->screen_mode == INK_SCR_BF16_I8 && rt->t_lm->fmt == INK_F_BF16) {
    int nparts = 256; float zero_f = 0.0f;
    void* aprep[] = { &rt->d_scr_lmax };
    cuLaunchKernel(rt->ic.fn_graph_step_prep, 1, 1, 1, 32, 1, 1, 0, rt->ic.stream, aprep, NULL);
    void* ap1[] = { &rt->d_scr_q, &rt->d_scr_sc, &rt->d_scr_eps, &rt->d_h_norm, &zero_f, &rt->d_hnorm, &rt->d_scr_hat, &rt->d_scr_lmax, &V, &d_a };
    cuLaunchKernel(rt->ic.fn_scr_pass1_i8, (unsigned)((V + 7) / 8), 1, 1, 256, 1, 1, 0, rt->ic.stream, ap1, NULL);
    void* ap2[] = { (void*)&rt->t_lm->ptr, &rt->d_scr_hat, &rt->d_scr_eps, &rt->d_h_norm, &rt->d_hnorm, &zero_f, &rt->d_scr_lmax, &cap, &V, &d_a, &rt->d_part_v, &rt->d_part_i };
    cuLaunchKernel(rt->ic.fn_scr_pass2_bf16_part, (unsigned)nparts, 1, 1, 256, 1, 1, 0, rt->ic.stream, ap2, NULL);
    void* amg[] = { &rt->d_part_v, &rt->d_part_i, &nparts, &rt->d_argmax_id, &rt->d_argmax_val };
    cuLaunchKernel(rt->ic.fn_argmax_merge, 1, 1, 1, 256, 1, 1, 0, rt->ic.stream, amg, NULL);
  } else if (tree_ptr != 0 && !want_full_logits && rt->t_lm) {
    // Speculative Verify (M <= 16): Wave 2 TensorCore cp.async16 BN=16 1.00x vocab scan (or deterministic Low-M fallback!)
    int lfmt = rt->t_lm->fmt, ntot = (int)rt->t_lm->rows;
    if (!rt->exact_mode && !rt->verify_exact && rt->ic.ptc_ready && rt->ic.sm_maj >= 8 && ink_ptc_fmt_ok(lfmt)) {
      int nbf = (lfmt == INK_F_BF16);
      ink_ptc_prep_x(rt, 0, rt->d_h_norm, M, D, nbf, 0, !nbf);
      int nparts = 328, roff = 0;
      void* au[] = { (void*)&rt->t_lm->ptr, &lfmt, &ntot, &V, &d_a, &rt->d_ptc_x16[0],
        &rt->d_ptc_xq[0], &rt->d_ptc_xd[0], &rt->d_ptc_xs[0],
        &M, &cap, &rt->d_ptc_part_v, &rt->d_ptc_part_i, &roff };
      cuLaunchKernel(rt->ic.fn_ptc_unembed_argmax_lowm, (unsigned)nparts, 1, 1, 128, 1, 1, 0, rt->ic.stream, au, NULL);
      void* amg[] = { &rt->d_ptc_part_v, &rt->d_ptc_part_i, &nparts, &M, &rt->d_argmax_id, &rt->d_argmax_val };
      cuLaunchKernel(rt->ic.fn_argmax_merge_m, (unsigned)M, 1, 1, 256, 1, 1, 0, rt->ic.stream, amg, NULL);
    } else if (!rt->exact_mode && (lfmt == INK_F_S6 || lfmt == INK_F_S5) && lmq_dst) {
      int nparts = 492, roff = 0;
      void* au[] = { (void*)&rt->t_lm->ptr, &lfmt, &V, &d_a, &lmq_dst, &M, &cap, &rt->d_ptc_part_v, &rt->d_ptc_part_i, &roff };
      cuLaunchKernel(rt->ic.fn_unembed_argmax_sk_lowm, (unsigned)nparts, 1, 1, 128, 1, 1, 0, rt->ic.stream, au, NULL);
      void* amg[] = { &rt->d_ptc_part_v, &rt->d_ptc_part_i, &nparts, &M, &rt->d_argmax_id, &rt->d_argmax_val };
      cuLaunchKernel(rt->ic.fn_argmax_merge_m, (unsigned)M, 1, 1, 256, 1, 1, 0, rt->ic.stream, amg, NULL);
    } else if (!rt->exact_mode && lfmt == INK_F_BF16) {
      int nparts = 492, roff = 0;
      void* au[] = { (void*)&rt->t_lm->ptr, &V, &d_a, &rt->d_h_norm, &M, &cap, &rt->d_ptc_part_v, &rt->d_ptc_part_i, &roff };
      cuLaunchKernel(rt->ic.fn_unembed_argmax_bf16_lowm, (unsigned)nparts, 1, 1, 128, 1, 1, 0, rt->ic.stream, au, NULL);
      void* amg[] = { &rt->d_ptc_part_v, &rt->d_ptc_part_i, &nparts, &M, &rt->d_argmax_id, &rt->d_argmax_val };
      cuLaunchKernel(rt->ic.fn_argmax_merge_m, (unsigned)M, 1, 1, 256, 1, 1, 0, rt->ic.stream, amg, NULL);
    } else {
      int m_lg = (M <= 16) ? M : 16;
      int v_stride = (int)rt->t_lm->rows;
      ink_launch_lin_fast(rt, rt->t_lm, rt->d_h_norm, lmq_dst, rt->d_logits, m_lg, 0, 0, 0, 0);
      void* aam[] = { &rt->d_logits, &V, &v_stride, &cap, &rt->d_argmax_id, &rt->d_argmax_val };
      cuLaunchKernel(rt->ic.fn_softcap_argmax, (unsigned)m_lg, 1, 1, 256, 1, 1, 0, rt->ic.stream, aam, NULL);
    }
  } else if (M == 1 && !want_full_logits && rt->t_lm) {
    int nparts = 656, roff = 0, ntot = (int)rt->t_lm->rows, lfmt = rt->t_lm->fmt;
    if (lfmt >= INK_F_S2 && lfmt <= INK_F_S8 && lmq_dst) {
      void* au[] = { (void*)&rt->t_lm->ptr, &lfmt, &V, &d_a, &lmq_dst, &cap, &rt->d_part_v, &rt->d_part_i, &roff };
      cuLaunchKernel(rt->ic.fn_unembed_argmax_sk, (unsigned)nparts, 1, 1, 128, 1, 1, 0, rt->ic.stream, au, NULL);
    } else {
      nparts = 246;
      void* au[] = { (void*)&rt->t_lm->ptr, &lfmt, &ntot, &V, &d_a, &rt->d_h_norm, &lmq_dst, &cap, &rt->d_part_v, &rt->d_part_i, &roff };
      cuLaunchKernel(rt->ic.fn_unembed_argmax_part, (unsigned)nparts, 1, 1, 128, 1, 1, 0, rt->ic.stream, au, NULL);
    }
    void* amg[] = { &rt->d_part_v, &rt->d_part_i, &nparts, &rt->d_argmax_id, &rt->d_argmax_val };
    cuLaunchKernel(rt->ic.fn_argmax_merge, 1, 1, 1, 256, 1, 1, 0, rt->ic.stream, amg, NULL);
  } else if (rt->t_lm) {
    // Prefill M > 1 (or explicit full logits for M <= 16): if !want_full_logits, only unembed the LAST token!
    if (!want_full_logits && M > 1) {
      int nparts = 656, roff = 0, ntot = (int)rt->t_lm->rows, lfmt = rt->t_lm->fmt;
      CUdeviceptr last_h  = rt->d_h_norm + (size_t)(M - 1) * D * 4;
      CUdeviceptr last_xq = lmq_dst ? (lmq_dst + (size_t)(M - 1) * (D >> 5) * INK_Q8_1_BYTES) : 0;
      CUdeviceptr last_id = rt->d_argmax_id + (size_t)(M - 1) * 4;
      CUdeviceptr last_vl = rt->d_argmax_val + (size_t)(M - 1) * 4;
      if (lfmt >= INK_F_S2 && lfmt <= INK_F_S8 && last_xq) {
        void* au[] = { (void*)&rt->t_lm->ptr, &lfmt, &V, &d_a, &last_xq, &cap, &rt->d_part_v, &rt->d_part_i, &roff };
        cuLaunchKernel(rt->ic.fn_unembed_argmax_sk, (unsigned)nparts, 1, 1, 128, 1, 1, 0, rt->ic.stream, au, NULL);
      } else {
        nparts = 246;
        void* au[] = { (void*)&rt->t_lm->ptr, &lfmt, &ntot, &V, &d_a, &last_h, &last_xq, &cap, &rt->d_part_v, &rt->d_part_i, &roff };
        cuLaunchKernel(rt->ic.fn_unembed_argmax_part, (unsigned)nparts, 1, 1, 128, 1, 1, 0, rt->ic.stream, au, NULL);
      }
      void* amg[] = { &rt->d_part_v, &rt->d_part_i, &nparts, &last_id, &last_vl };
      cuLaunchKernel(rt->ic.fn_argmax_merge, 1, 1, 1, 256, 1, 1, 0, rt->ic.stream, amg, NULL);
    } else {
      int m_lg = (M <= 16) ? M : 16;
      int v_stride = (int)rt->t_lm->rows;
      ink_launch_lin_fast(rt, rt->t_lm, rt->d_h_norm, lmq_dst, rt->d_logits, m_lg, 0, 0, 0, 0);
      void* aam[] = { &rt->d_logits, &V, &v_stride, &cap, &rt->d_argmax_id, &rt->d_argmax_val };
      cuLaunchKernel(rt->ic.fn_softcap_argmax, (unsigned)m_lg, 1, 1, 256, 1, 1, 0, rt->ic.stream, aam, NULL);
    }
  }
  ink_prof_mark(rt, 8);

  if (use_dpos && !tree_ptr) {
    void* ainc[] = { &rt->d_pos, &M };
    cuLaunchKernel(rt->ic.fn_inc_pos, 1, 1, 1, 32, 1, 1, 0, rt->ic.stream, ainc, NULL);
  }
  if (rt->prof_enable && !use_dpos && rt->prof_n > 1) {
    cuEventSynchronize(rt->prof_ev[rt->prof_n - 1]);
    for (int i = 1; i < rt->prof_n; i++) {
      float dt = 0.0f;
      cuEventElapsedTime(&dt, rt->prof_ev[i - 1], rt->prof_ev[i]);
      int bk = rt->prof_bkt[i];
      if (bk >= 0 && bk < 10) rt->prof_ms[bk] += (double)dt;
    }
  }
  return 0;
}

// ============================================================================
// Wave 2 Unified Public API:
//   - ink_gpu_forward_batch(rt, tokens, M, pos0, want_taps, out_logits, out_ids)
//   - ink_gpu_rollback_pos(rt, new_pos)
//   - ink_gpu_generate_stream(rt, prompt_ids, pn, max_n, want_taps, cb, user, out_ids, out_n)
//   - ink_gpu_generate_dspark_stream(rt, prompt_ids, pn, max_n, cb, user, out_ids, out_n, pf_ms, dec_ms)
// ============================================================================
static int ink_gpu_forward_batch(
    InkGpuRuntime* rt, const int32_t* tokens, int M, int pos0,
    int want_taps, float* out_logits, int32_t* out_ids) {
  if (!rt || !tokens || M <= 0 || M > rt->max_batch || pos0 < 0 || pos0 + M > rt->kv_global_cap) return -1;
  int want_full_logits = (out_logits != NULL && M <= 16);
  cuMemcpyHtoDAsync(rt->d_ids, tokens, (size_t)M * 4, rt->ic.stream);
  int gidx = (want_taps ? 1 : 0) | (rt->exact_mode ? 2 : 0);
  if (M == 1 && !want_full_logits && !rt->prof_enable) {
    int32_t p32 = (int32_t)pos0;
    cuMemcpyHtoDAsync(rt->d_pos, &p32, 4, rt->ic.stream);
    if (!rt->dec_graph_ready[gidx]) {
      if (cuStreamBeginCapture(rt->ic.stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) == CUDA_SUCCESS) {
        if (ink_rt_emit_forward(rt, 1, 0, 1, want_taps, 0, 0) == 0
          && cuStreamEndCapture(rt->ic.stream, &rt->dec_graph[gidx]) == CUDA_SUCCESS
          && cuGraphInstantiate(&rt->dec_exec[gidx], rt->dec_graph[gidx], 0) == CUDA_SUCCESS) {
          rt->dec_graph_ready[gidx] = 1;
        } else {
          if (rt->dec_graph[gidx]) { cuGraphDestroy(rt->dec_graph[gidx]); rt->dec_graph[gidx] = NULL; }
        }
      }
    }
    if (rt->dec_graph_ready[gidx]) {
      cuGraphLaunch(rt->dec_exec[gidx], rt->ic.stream);
    } else {
      if (ink_rt_emit_forward(rt, 1, pos0, 0, want_taps, 0, 0) != 0) return -1;
    }
  } else {
    if (ink_rt_emit_forward(rt, M, pos0, 0, want_taps, want_full_logits, 0) != 0) return -1;
  }
  rt->cur_pos = pos0 + M;
  if (out_logits && want_full_logits) {
    cuMemcpyDtoHAsync(out_logits, rt->d_logits, (size_t)M * rt->meta.cfg.vocab_padded * 4, rt->ic.stream);
  }
  if (out_ids) {
    cuMemcpyDtoHAsync(out_ids, rt->d_argmax_id, (size_t)M * 4, rt->ic.stream);
  }
  return cuStreamSynchronize(rt->ic.stream) == CUDA_SUCCESS ? 0 : -1;
}

static int ink_rt_forward(InkGpuRuntime* rt, const int32_t* ids, int M, int pos0, int32_t* out_ids) {
  return ink_gpu_forward_batch(rt, ids, M, pos0, 0, NULL, out_ids);
}

// Mode B2: 4-Visit KV-Borrowing Zero-Extra-KV Self-Drafter (visits {0, 5, 17, 47}, 0 B extra KV, 0 B extra weights!)
static int ink_rt_emit_4l_draft_step(InkGpuRuntime* rt, int step_idx) {
  static const int v_4l[4]  = { 0, 5, 17, 47 };
  static const int ip_4l[4] = { 0, 5, 17, 23 };
  if (!rt || !rt->t_emb || !rt->t_enw || !rt->t_lm || !rt->t_lm->is_euq) return -1;
  const InkCfg* c = &rt->meta.cfg;
  const int D = c->hidden;
  int one = 1, fmt_e = rt->t_emb->fmt, vp = c->vocab_padded, d_a = D;
  uint32_t seed = rt->euq_rht_seed ? rt->euq_rht_seed : EUQ_DEFAULT_RHT_SEED;
  float eps = c->rms_eps;
  CUdeviceptr nul = 0;

  CUdeviceptr in_tok_ptr  = rt->d_4l_ids + (size_t)step_idx * 4u;
  CUdeviceptr out_tok_ptr = rt->d_4l_ids + (size_t)(step_idx + 1) * 4u;
  void* ae[] = { (void*)&rt->t_emb->ptr, &fmt_e, &vp, (void*)&rt->t_enw->ptr, &in_tok_ptr, &rt->d_x, &one, &d_a };
  if (cuLaunchKernel(rt->ic.fn_embed_norm, 1, 1, 1, 256, 1, 1, 0, rt->ic.stream, ae, NULL) != CUDA_SUCCESS) return -1;

  for (int il = 0; il < 4; il++) {
    int v = v_4l[il], ip = ip_4l[il];
    const InkLayerPtrs* L = &rt->layers[ip];
    if (!L->wq || !L->wo || !L->wo->is_euq) return -1;
    int is_swa = (int)c->is_swa[ip];
    int kv_cap = is_swa ? INK_SWA_WIN : rt->kv_global_cap;
    int attn_hblk = rt->euq_attn_hblk[ip] ? rt->euq_attn_hblk[ip] : 64;
    int wo_hblk   = rt->euq_wo_hblk[ip]   ? rt->euq_wo_hblk[ip]   : 64;
    int gu_hblk   = rt->euq_moe_gu_hblk[ip] ? rt->euq_moe_gu_hblk[ip] : 64;
    int dn_hblk   = rt->euq_moe_dn_hblk[ip] ? rt->euq_moe_dn_hblk[ip] : 64;

    CUdeviceptr nw_q = L->q_ln ? L->q_ln->ptr : 0;
    ink_euq_launch_rms_fwht_q8(rt, rt->d_x, nw_q, rt->d_inp0, rt->d_xq0, 1, D, eps, attn_hblk);

    InkEuqProj8Host p8; memset(&p8, 0, sizeof p8);
    const InkDevTensor* ws[6] = { L->wq, L->wk, L->wv, L->wr, L->wg, L->ws };
    CUdeviceptr os[6] = { rt->d_q, rt->d_k, rt->d_v, rt->d_r, rt->d_gate, rt->d_sinks };
    int np = 0, off = 0;
    for (int i = 0; i < 6; i++) {
      if (!ws[i]) continue;
      int nr = (int)ws[i]->rows;
      InkEuqMatDescHost md; memset(&md, 0, sizeof md);
      md.p0 = (uint64_t)ws[i]->ptr; md.p1 = (uint64_t)ws[i]->ptr1; md.p2 = (uint64_t)ws[i]->ptr2;
      md.out = (uint64_t)os[i];
      md.xq = ws[i]->is_euq ? (uint64_t)rt->d_xq0 : 0ull;
      md.x_f32 = ws[i]->is_euq ? 0ull : (uint64_t)rt->d_inp0;
      md.n_rows = nr; md.row_off = off;
      md.fmt = ws[i]->is_euq ? ws[i]->euq_fmt : 0;
      md.codebook_id = ws[i]->codebook_id;
      md.group_size = ws[i]->group_size > 0 ? ws[i]->group_size : 64;
      p8.d[np++] = md;
      off += (nr + 1) & ~1;
    }
    p8.n_proj = np; p8.total_rows = off;
    void* aq[] = { &p8, &rt->d_xq0, &rt->d_inp0, &one, &d_a };
    cuLaunchKernel(rt->ic.fn_euq_qkvrg8_m1, (unsigned)((off + 31) / 32), 1, 1, 128, 1, 1, 0, rt->ic.stream, aq, NULL);

    if (L->d_swk && L->d_swv && L->relp) {
      CUdeviceptr qsc_p = L->qsc ? L->qsc->ptr : 0, rsc_p = L->rsc ? L->rsc->ptr : 0;
      int qsc_n = L->qsc_elems, rsc_n = L->rsc_elems;
      int swa_a = is_swa, kvc_a = kv_cap, whb = wo_hblk, pos0 = 0;
      CUdeviceptr sk_v = rt->d_stage_k + (size_t)v * INK_DS_MAX_TREE * 1024 * 4;
      CUdeviceptr sv_v = rt->d_stage_v + (size_t)v * INK_DS_MAX_TREE * 1024 * 4;
      CUdeviceptr sc_v = rt->d_stage_sconv + (size_t)v * INK_DS_MAX_TREE * 6656 * 4;
      void* apqt[] = { &rt->d_q, &qsc_p, &qsc_n, &rt->d_k, &rt->d_v, (void*)&L->d_swk, (void*)&L->d_swv,
        &nul, &nul, &rt->conv_k[v], &rt->conv_v[v], &rt->d_r, &rsc_p, &rsc_n,
        &sk_v, &sv_v, &sc_v, &rt->d_b8_tree, &swa_a, &pos0, &rt->d_4l_pos, &one,
        (void*)&L->relp->ptr, &rt->d_rel_tbl };
      cuLaunchKernel(rt->ic.fn_post_qkv_tree, 64, 1, 1, 128, 1, 1, 0, rt->ic.stream, apqt, NULL);

      // Borrow target KV read-only at d_4l_pos (pos - 1): ZERO extra KV bytes, ZERO KV mutation!
      void* af1[] = { &rt->d_q, &rt->d_rel_tbl, &rt->d_sinks, &rt->d_gate, &rt->kv_k[v], &rt->kv_v[v],
        &kvc_a, &swa_a, &pos0, &rt->d_4l_pos, &nul, &rt->d_xq0, &whb, &seed };
      cuLaunchKernel(rt->ic.fn_euq_flash_gqa_m1_fwht, 24, 1, 1, 256, 1, 1, 0, rt->ic.stream, af1, NULL);
    }

    // O-proj + Read-Only ShortConv4 (format-aware dispatch, ZERO target conv_a mutation!)
    {
      int add1 = 1;
      if (L->wo->euq_fmt == 20 || L->wo->euq_fmt == 22) {
        int n_wo = (int)L->wo->rows, k_wo = (int)L->wo->cols, add0 = 0;
        int f_wo = L->wo->euq_fmt, cb_wo = L->wo->codebook_id, gs_wo = L->wo->group_size > 0 ? L->wo->group_size : 64;
        void* awo[] = { (void*)&L->wo->ptr, (void*)&L->wo->ptr1, &f_wo, &cb_wo, &gs_wo,
          &rt->d_xq0, &rt->d_o_out, &one, &n_wo, &k_wo, &add0, &nul, &nul, &nul };
        cuLaunchKernel(rt->ic.fn_euq_gemv_m1_fast, (unsigned)((n_wo + 7) / 8), 1, 1, 128, 1, 1, 0, rt->ic.stream, awo, NULL);
      } else {
        ink_euq_launch_mat_m(rt, L->wo, rt->d_xq0, rt->d_o_out, 1, 0, 0, 0, 0);
      }
      if (L->d_pac) {
        CUdeviceptr sc_v = rt->d_stage_sconv + (size_t)v * INK_DS_MAX_TREE * 6656 * 4;
        int ch_off = 2048;
        void* asct[] = { &rt->d_o_out, (void*)&L->d_pac, &rt->conv_a[v], &rt->d_x, &sc_v, &ch_off, &rt->d_b8_tree, &one, &d_a, &add1 };
        cuLaunchKernel(rt->ic.fn_sconv4_tree, (unsigned)((D + 255) / 256), 1, 1, 256, 1, 1, 0, rt->ic.stream, asct, NULL);
      }
    }

    CUdeviceptr paln_p = L->pa_ln ? L->pa_ln->ptr : 0;
    ink_euq_launch_rms_fwht_q8(rt, rt->d_x, paln_p, rt->d_moe_in, rt->d_xq0, 1, D, eps, gu_hblk);

    if (L->rw && L->rb) {
      float rsc_f = c->route_scale;
      if (L->rw_f16) {
        void* arf[] = { &rt->d_moe_in, (void*)&L->rw_f16, (void*)&L->rb->ptr, &rt->d_route_scores,
          &rt->d_top_idx, &rt->d_top_w, &rt->d_sync_cnt, &rsc_f, &d_a };
        cuLaunchKernel(rt->ic.fn_euq_moe_route_f16_m1, 64, 1, 1, 128, 1, 1, 0, rt->ic.stream, arf, NULL);
      } else {
        void* arf[] = { &rt->d_moe_in, (void*)&L->rw->ptr, (void*)&L->rb->ptr, &rt->d_route_scores,
          &rt->d_top_idx, &rt->d_top_w, &rt->d_sync_cnt, &rsc_f, &d_a };
        cuLaunchKernel(rt->ic.fn_moe_route_m1_fused, 128, 1, 1, 192, 1, 1, 0, rt->ic.stream, arf, NULL);
      }
      InkEuqLayerMoeDescHost gu_d = rt->euq_moe_gu[ip];
      InkEuqLayerMoeDescHost dn_d = rt->euq_moe_dn[ip];
      int add0 = 0, add1 = 1, dh = dn_hblk;
      if (dn_hblk == 128) {
        void* agu[] = { &gu_d, &rt->d_top_idx, &rt->d_xq0, &rt->d_moe_act, &nul, &one, &dh, &seed };
        cuLaunchKernel(rt->ic.fn_euq_moe_gu_situ_m1, (unsigned)((gu_d.n_out + 63) / 64), 8, 1, 256, 1, 1, 0, rt->ic.stream, agu, NULL);
        ink_euq_launch_fwht_q8(rt, rt->d_moe_act, rt->d_moe_act_q8, 8, gu_d.n_out, dn_hblk);
      } else {
        void* agu[] = { &gu_d, &rt->d_top_idx, &rt->d_xq0, &rt->d_moe_act_q8, &one, &dh, &seed };
        cuLaunchKernel(rt->ic.fn_euq_moe_gu_m1_fast, (unsigned)((gu_d.n_out + 63) / 64), 8, 1, 256, 1, 1, 0, rt->ic.stream, agu, NULL);
      }
      void* adn[] = { &dn_d, &rt->d_top_idx, &rt->d_top_w, &rt->d_moe_act_q8, &rt->d_moe_out, &one, &add0, &nul, &nul, &nul };
      cuLaunchKernel(rt->ic.fn_euq_moe_dn_m1_fast, (unsigned)((dn_d.n_out + 7) / 8), 1, 1, 256, 1, 1, 0, rt->ic.stream, adn, NULL);
      if (L->d_pmc) {
        CUdeviceptr sc_v = rt->d_stage_sconv + (size_t)v * INK_DS_MAX_TREE * 6656 * 4;
        int ch_off = 4352;
        void* asct[] = { &rt->d_moe_out, (void*)&L->d_pmc, &rt->conv_m[v], &rt->d_x, &sc_v, &ch_off, &rt->d_b8_tree, &one, &d_a, &add1 };
        cuLaunchKernel(rt->ic.fn_sconv4_tree, (unsigned)((D + 255) / 256), 1, 1, 256, 1, 1, 0, rt->ic.stream, asct, NULL);
      }
    }
  }

  int lm_hblk = (rt->t_lm && rt->t_lm->hadamard_blk > 0) ? rt->t_lm->hadamard_blk : 64;
  CUdeviceptr fn_p = rt->t_fn ? rt->t_fn->ptr : 0;
  ink_euq_launch_rms_fwht_q8(rt, rt->d_x, fn_p, rt->d_h_norm, rt->d_xq0, 1, D, eps, lm_hblk);

  int V = c->vocab_unpadded, nparts = 328, roff = 0;
  int lfmt = rt->t_lm->euq_fmt, lcb = rt->t_lm->codebook_id;
  int lgs = rt->t_lm->group_size > 0 ? rt->t_lm->group_size : 64;
  float cap = c->logit_softcap;
  void* au[] = { (void*)&rt->t_lm->ptr, (void*)&rt->t_lm->ptr1, &lfmt, &lcb, &lgs,
    &V, &d_a, &rt->d_xq0, &one, &cap, &rt->d_ptc_part_v, &rt->d_ptc_part_i, &roff };
  cuLaunchKernel(rt->ic.fn_euq_unembed_argmax, (unsigned)nparts, 1, 1, 128, 1, 1, 0, rt->ic.stream, au, NULL);
  void* amg[] = { &rt->d_ptc_part_v, &rt->d_ptc_part_i, &nparts, &one, &out_tok_ptr, &rt->d_argmax_val };
  cuLaunchKernel(rt->ic.fn_euq_argmax_merge_m, 1, 1, 1, 256, 1, 1, 0, rt->ic.stream, amg, NULL);
  return 0;
}

static int ink_rt_draft_4l_k(InkGpuRuntime* rt, int32_t anchor_tok, int pos, int K) {
  if (!rt || !rt->is_eukc || !rt->ic.euq_ready || K < 1 || K > 7) return -1;
  int32_t kv_last = (pos > 0) ? (pos - 1) : 0;
  if (cuMemcpyHtoDAsync(rt->d_4l_ids, &anchor_tok, 4, rt->ic.stream) != CUDA_SUCCESS) return -1;
  if (cuMemcpyHtoDAsync(rt->d_4l_pos, &kv_last, 4, rt->ic.stream) != CUDA_SUCCESS) return -1;
  if (!rt->draft_4l_exec || rt->draft_4l_graph_k != K) {
    if (rt->draft_4l_exec) { cuGraphExecDestroy(rt->draft_4l_exec); rt->draft_4l_exec = NULL; }
    if (rt->draft_4l_graph) { cuGraphDestroy(rt->draft_4l_graph); rt->draft_4l_graph = NULL; }
    rt->draft_4l_graph_k = 0;
    if (cuStreamBeginCapture(rt->ic.stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) == CUDA_SUCCESS) {
      int rc = 0;
      for (int s = 0; s < K && rc == 0; s++) rc = ink_rt_emit_4l_draft_step(rt, s);
      if (rc == 0 && cuStreamEndCapture(rt->ic.stream, &rt->draft_4l_graph) == CUDA_SUCCESS
          && cuGraphInstantiate(&rt->draft_4l_exec, rt->draft_4l_graph, 0) == CUDA_SUCCESS) {
        rt->draft_4l_graph_k = K;
      } else {
        if (rt->draft_4l_graph) { cuGraphDestroy(rt->draft_4l_graph); rt->draft_4l_graph = NULL; }
      }
    }
  }
  if (rt->draft_4l_exec) {
    return cuGraphLaunch(rt->draft_4l_exec, rt->ic.stream) == CUDA_SUCCESS ? 0 : -1;
  }
  for (int s = 0; s < K; s++) if (ink_rt_emit_4l_draft_step(rt, s) != 0) return -1;
  return 0;
}

static int ink_rt_ingest_prefill_taps(InkGpuRuntime* rt, int p0, int ch) {
  if (!rt || ch <= 0) return 0;
  if (rt->dspark_backend == 1 && rt->dspark_euq.ready) {
    int max_ctx = rt->dspark_euq.cfg.max_ctx;
    if (p0 >= max_ctx) return 0;
    int n_fit = (p0 + ch > max_ctx) ? (max_ctx - p0) : ch;
    int mb = rt->dspark_euq.cfg.max_batch;
    if (mb <= 0) mb = 128;
    for (int off = 0; off < n_fit; off += mb) {
      int sub = (n_fit - off > mb) ? mb : (n_fit - off);
      CUdeviceptr tp[4];
      for (int t = 0; t < 4; t++) tp[t] = rt->d_taps[t] + (CUdeviceptr)((size_t)off * INK_HIDDEN * 4);
      if (ink_dspark_euq_ingest_taps(&rt->dspark_euq, tp, p0 + off, sub) != 0) return -1;
    }
    return 0;
  }
  if (!rt->dspark.ready) return 0;
  int max_ctx = rt->dspark.cfg.max_ctx;
  if (p0 >= max_ctx) return 0;
  int n_fit = (p0 + ch > max_ctx) ? (max_ctx - p0) : ch;
  int mb = rt->dspark.cfg.max_batch;
  if (mb <= 0) mb = 128;
  for (int off = 0; off < n_fit; off += mb) {
    int sub = (n_fit - off > mb) ? mb : (n_fit - off);
    CUdeviceptr tp[4];
    for (int t = 0; t < 4; t++) tp[t] = rt->d_taps[t] + (CUdeviceptr)((size_t)off * INK_HIDDEN * 4);
    if (ink_dspark_ingest_taps(&rt->dspark, tp, p0 + off, sub) != 0) return -1;
  }
  return 0;
}

typedef int (*InkStreamCb)(int32_t tok, const char* piece, int step, void* user);

static volatile sig_atomic_t ink_gpu_cancelled;
#ifndef _WIN32
static void ink_gpu_sigusr1(int s) { (void)s; ink_gpu_cancelled = 1; }
#endif

static inline int ink_gpu_generate_dspark_stream(
    InkGpuRuntime* rt, const int32_t* prompt_ids, int pn, int max_n,
    InkStreamCb cb, void* user, int32_t* out_ids, int* out_n,
    double* out_pf_ms, double* out_dec_ms) {
  if (!rt || !prompt_ids || pn <= 0 || pn > rt->kv_global_cap || max_n <= 0) return -1;
  ink_rt_reset(rt);
  rt->ds_steps = rt->ds_drafted = rt->ds_accepted = rt->ds_emitted = 0;
  rt->ds_draft_ms = rt->ds_verify_ms = rt->ds_commit_ms = 0.0;

  int use_4l   = (rt->draft_4l_mode > 0 && rt->is_eukc && rt->ic.euq_ready && rt->spec_ctrl.ready && !rt->exact_mode);
  int use_euq  = (!use_4l && rt->dspark_mode > 0 && rt->dspark_backend == 1 && rt->dspark_euq.ready && rt->spec_ctrl.ready && !rt->exact_mode);
  int use_q8   = (!use_4l && !use_euq && rt->dspark_mode > 0 && rt->dspark.ready && !rt->exact_mode);
  int use_taps = (use_euq || use_q8);
  int use_spec = (use_4l || use_euq || use_q8);

  if (rt->ds_time_phases && !rt->ds_ev_init) {
    for (int i = 0; i < 4; i++) cuEventCreate(&rt->ds_ev[i], CU_EVENT_DEFAULT);
    rt->ds_ev_init = 1;
  }

  int pf_ch_max = rt->exact_mode ? rt->rel_tbl_cap : rt->max_batch;
  if (pf_ch_max > 512) pf_ch_max = 512;
  if (pf_ch_max < 1) pf_ch_max = 1;

  double tp0 = ink_now_ms();
  int32_t next_tok = 0, out_tmp[512];
  for (int p = 0; p < pn; p += pf_ch_max) {
    int ch = (pn - p > pf_ch_max) ? pf_ch_max : (pn - p);
    if (ink_gpu_forward_batch(rt, prompt_ids + p, ch, p, use_taps, NULL, out_tmp) != 0) return -1;
    if (use_taps && ink_rt_ingest_prefill_taps(rt, p, ch) != 0) return -1;
    next_tok = out_tmp[ch - 1];
  }
  if (use_taps && cuStreamSynchronize(rt->ic.stream) != CUDA_SUCCESS) return -1;
  if (out_pf_ms) *out_pf_ms = ink_now_ms() - tp0;

  double td0 = ink_now_ms();
  int gn = 0;
  int pos = pn;

  // Emit first token produced by prefill (token at sequence position `pn`)
  if (!ink_gpu_cancelled) {
    if (out_ids) out_ids[gn] = next_tok;
    gn++;
    char piece[256]; piece[0] = 0;
    if (rt->meta.bpe.vocab_n > 0) (void)ink_bpe_decode_id(&rt->meta.bpe, next_tok, piece, sizeof piece);
    int stop_cb = (cb && cb(next_tok, piece, 0, user) != 0);
    if (stop_cb || next_tok == rt->meta.cfg.eos_token_id || next_tok == rt->meta.cfg.eot_token_id) {
      if (out_dec_ms) *out_dec_ms = ink_now_ms() - td0;
      if (out_n) *out_n = gn;
      return 0;
    }
  }

  InkDsparkCommitTargets ctargets;
  ctargets.kv_tbl        = &rt->kv_commit_tbl;
  ctargets.sconv_tbl     = &rt->sconv_commit_tbl;
  ctargets.d_stage_k     = rt->d_stage_k;
  ctargets.d_stage_v     = rt->d_stage_v;
  ctargets.d_stage_sconv = rt->d_stage_sconv;
  ctargets.tree_cap      = INK_DS_MAX_TREE;

  int is_tree = (!use_4l && rt->dspark_mode == 2);
  int m_ver_cfg = use_4l ? (rt->draft_4l_k + 1) : (is_tree ? rt->dspark_tree_max_n : INK_DS_BLOCK);
  if (m_ver_cfg < 2) m_ver_cfg = 2;
  if (m_ver_cfg > INK_DS_MAX_TREE) m_ver_cfg = INK_DS_MAX_TREE;
  int ds_max_ctx = use_euq ? rt->dspark_euq.cfg.max_ctx : (use_q8 ? rt->dspark.cfg.max_ctx : rt->kv_global_cap);

  while (gn < max_n && !ink_gpu_cancelled) {
    if (pos >= rt->kv_global_cap) break;
    int rem_gen = max_n - gn;
    int can_spec = (use_spec && rem_gen >= 2 && pos > 0
                 && pos + INK_DS_BLOCK <= rt->kv_global_cap
                 && pos + INK_DS_BLOCK <= ds_max_ctx);
    if (!can_spec) {
      int32_t nxt = 0;
      if (ink_gpu_forward_batch(rt, &next_tok, 1, pos, 0, NULL, &nxt) != 0) return -1;
      pos++;
      next_tok = nxt;
      if (out_ids) out_ids[gn] = next_tok;
      char piece[256]; piece[0] = 0;
      if (rt->meta.bpe.vocab_n > 0) (void)ink_bpe_decode_id(&rt->meta.bpe, next_tok, piece, sizeof piece);
      int stop_cb = (cb && cb(next_tok, piece, gn, user) != 0);
      gn++;
      if (stop_cb || next_tok == rt->meta.cfg.eos_token_id || next_tok == rt->meta.cfg.eot_token_id) break;
      continue;
    }

    int m_ver = m_ver_cfg;
    CUdeviceptr tree_ptr = 0;
    CUdeviceptr d_draft_tok = 0, d_parent_opt = 0;

    if (rt->ds_time_phases) cuEventRecord(rt->ds_ev[0], rt->ic.stream);

    if (use_4l) {
      if (rem_gen < m_ver) m_ver = rem_gen;
      if (m_ver < 2) m_ver = 2;
      if (ink_rt_draft_4l_k(rt, next_tok, pos, m_ver - 1) != 0) return -1;
      if (cuMemcpyDtoDAsync(rt->d_ids, rt->d_4l_ids, (size_t)m_ver * 4u, rt->ic.stream) != CUDA_SUCCESS) return -1;
      tree_ptr    = rt->d_b8_tree;
      d_draft_tok = rt->d_4l_ids;
      d_parent_opt = 0;
    } else if (use_euq) {
      if (!is_tree) {
        if (rem_gen < m_ver) m_ver = rem_gen;
        if (m_ver < 2) m_ver = 2;
        if (ink_dspark_euq_draft_block8(&rt->dspark_euq, next_tok, pos, NULL, NULL) != 0) return -1;
        if (cuMemcpyDtoDAsync(rt->d_ids, rt->dspark_euq.d_draft_ids, (size_t)m_ver * 4u, rt->ic.stream) != CUDA_SUCCESS) return -1;
        tree_ptr     = rt->d_b8_tree;
        d_draft_tok  = rt->dspark_euq.d_draft_ids;
        d_parent_opt = 0;
      } else {
        int bw = (rt->dspark_beam_width >= 1 && rt->dspark_beam_width <= 4) ? rt->dspark_beam_width : 4;
        if (ink_dspark_euq_draft_tree(&rt->dspark_euq, next_tok, pos, bw, m_ver, rt->dspark_adaptive_ratio, NULL) != 0) return -1;
        void* acp[] = { &rt->dspark_euq.d_tree, &rt->d_ids, &m_ver };
        if (cuLaunchKernel(rt->ic.fn_copy_tree_toks, 1, 1, 1, 32, 1, 1, 0, rt->ic.stream, acp, NULL) != CUDA_SUCCESS) return -1;
        tree_ptr     = rt->dspark_euq.d_tree;
        d_draft_tok  = rt->dspark_euq.d_tree + (CUdeviceptr)offsetof(InkDseTree, tok);
        d_parent_opt = rt->dspark_euq.d_tree + (CUdeviceptr)offsetof(InkDseTree, parent);
      }
    } else {
      if (!is_tree) {
        if (rem_gen < m_ver) m_ver = rem_gen;
        if (m_ver < 2) m_ver = 2;
        if (ink_dspark_draft_block8(&rt->dspark, next_tok, pos, NULL, NULL) != 0) return -1;
        if (cuMemcpyDtoDAsync(rt->d_ids, rt->dspark.d_draft_ids, (size_t)m_ver * 4u, rt->ic.stream) != CUDA_SUCCESS) return -1;
        tree_ptr = rt->d_b8_tree;
      } else {
        if (ink_dspark_draft_tree16(&rt->dspark, next_tok, pos, 4, m_ver, 0.0f, NULL) != 0) return -1;
        void* acp[] = { &rt->dspark.d_tree, &rt->d_ids, &m_ver };
        if (cuLaunchKernel(rt->ic.fn_copy_tree_toks, 1, 1, 1, 32, 1, 1, 0, rt->ic.stream, acp, NULL) != CUDA_SUCCESS) return -1;
        tree_ptr = rt->dspark.d_tree;
      }
    }

    if (rt->ds_time_phases) cuEventRecord(rt->ds_ev[1], rt->ic.stream);

    if (m_ver == m_ver_cfg && !rt->prof_enable) {
      int vidx = is_tree ? 1 : 0;
      int32_t p32 = (int32_t)pos;
      if (cuMemcpyHtoDAsync(rt->d_pos, &p32, 4, rt->ic.stream) != CUDA_SUCCESS) return -1;
      if (!rt->ver_graph_ready[vidx] || rt->ver_graph_m[vidx] != m_ver
          || rt->ver_graph_tree[vidx] != tree_ptr || rt->ver_graph_taps[vidx] != use_taps
          || rt->ver_graph_vexact[vidx] != rt->verify_exact || rt->ver_graph_exact[vidx] != rt->exact_mode) {
        if (rt->ver_exec[vidx]) { cuGraphExecDestroy(rt->ver_exec[vidx]); rt->ver_exec[vidx] = NULL; }
        if (rt->ver_graph[vidx]) { cuGraphDestroy(rt->ver_graph[vidx]); rt->ver_graph[vidx] = NULL; }
        rt->ver_graph_ready[vidx] = 0;
        if (cuStreamBeginCapture(rt->ic.stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) == CUDA_SUCCESS) {
          if (ink_rt_emit_forward(rt, m_ver, 0, 1, use_taps, 0, tree_ptr) == 0
            && cuStreamEndCapture(rt->ic.stream, &rt->ver_graph[vidx]) == CUDA_SUCCESS
            && cuGraphInstantiate(&rt->ver_exec[vidx], rt->ver_graph[vidx], 0) == CUDA_SUCCESS) {
            rt->ver_graph_ready[vidx]  = 1;
            rt->ver_graph_m[vidx]      = m_ver;
            rt->ver_graph_tree[vidx]   = tree_ptr;
            rt->ver_graph_taps[vidx]   = use_taps;
            rt->ver_graph_vexact[vidx] = rt->verify_exact;
            rt->ver_graph_exact[vidx]  = rt->exact_mode;
          } else {
            if (rt->ver_graph[vidx]) { cuGraphDestroy(rt->ver_graph[vidx]); rt->ver_graph[vidx] = NULL; }
          }
        }
      }
      if (rt->ver_graph_ready[vidx]) {
        if (cuGraphLaunch(rt->ver_exec[vidx], rt->ic.stream) != CUDA_SUCCESS) return -1;
      } else {
        if (ink_rt_emit_forward(rt, m_ver, pos, 0, use_taps, 0, tree_ptr) != 0) return -1;
      }
    } else {
      if (ink_rt_emit_forward(rt, m_ver, pos, 0, use_taps, 0, tree_ptr) != 0) return -1;
    }

    if (rt->ds_time_phases) cuEventRecord(rt->ds_ev[2], rt->ic.stream);

    int n_acc = 0;
    int32_t emitted[INK_DS_MAX_TREE];
    int32_t next_anc = 0;

    if (use_euq || use_4l) {
      if (ink_spec_ctrl_verify_accept_async(&rt->spec_ctrl, m_ver, pos,
            d_draft_tok, d_parent_opt, rt->d_argmax_id, 0, 0, 0, 0, 0, 0) != 0) return -1;
      if (ink_spec_ctrl_commit_target_async(&rt->spec_ctrl, pos, INK_DS_MAX_TREE,
            &rt->dse_kv_commit_tbl, rt->d_stage_k, rt->d_stage_v,
            &rt->dse_sconv_commit_tbl, rt->d_stage_sconv) != 0) return -1;
      if (use_euq) {
        void* act[] = {
          &rt->d_taps[0], &rt->d_taps[1], &rt->d_taps[2], &rt->d_taps[3],
          &rt->dspark_euq.d_taps_compact[0], &rt->dspark_euq.d_taps_compact[1],
          &rt->dspark_euq.d_taps_compact[2], &rt->dspark_euq.d_taps_compact[3],
          &rt->spec_ctrl.d_accept_out
        };
        if (cuLaunchKernel(rt->spec_ctrl.dc.fn_compact_taps, (unsigned)m_ver, 4, 1,
                           256, 1, 1, 0, rt->ic.stream, act, NULL) != CUDA_SUCCESS) return -1;
      }
      InkSpecAcceptResult ares;
      int dk = is_tree ? (INK_DS_BLOCK - 1) : (m_ver - 1);
      if (ink_spec_ctrl_finish_round(&rt->spec_ctrl, dk, &ares, NULL) != 0) return -1;
      if (use_euq && ares.n_acc > 0) {
        if (ink_dspark_euq_ingest_taps(&rt->dspark_euq, rt->dspark_euq.d_taps_compact, pos, ares.n_acc) != 0) return -1;
      }
      n_acc = ares.n_acc;
      next_anc = ares.next_anchor;
      for (int k = 0; k < n_acc && k < INK_DS_MAX_TREE; k++) emitted[k] = ares.emitted[k];
    } else {
      InkDsparkVerifyOut vout;
      if (ink_dspark_verify(&rt->dspark, is_tree, m_ver, rt->d_argmax_id, pos, &ctargets, rt->d_taps, &vout) != 0) return -1;
      n_acc = vout.n_acc;
      next_anc = vout.next_anchor;
      for (int k = 0; k < n_acc && k < INK_DS_MAX_TREE; k++) emitted[k] = vout.emitted[k];
    }

    if (rt->ds_time_phases) {
      cuEventRecord(rt->ds_ev[3], rt->ic.stream);
      cuEventSynchronize(rt->ds_ev[3]);
      float td = 0.0f, tv = 0.0f, tc = 0.0f;
      cuEventElapsedTime(&td, rt->ds_ev[0], rt->ds_ev[1]);
      cuEventElapsedTime(&tv, rt->ds_ev[1], rt->ds_ev[2]);
      cuEventElapsedTime(&tc, rt->ds_ev[2], rt->ds_ev[3]);
      rt->ds_draft_ms  += (double)td;
      rt->ds_verify_ms += (double)tv;
      rt->ds_commit_ms += (double)tc;
    }

    pos += n_acc;
    rt->cur_pos = pos;
    next_tok = next_anc;

    int eff_acc = n_acc;
    if (eff_acc > rem_gen) eff_acc = rem_gen;
    rt->ds_steps += 1;
    rt->ds_drafted += (is_tree ? (INK_DS_BLOCK - 1) : (m_ver - 1));
    rt->ds_accepted += (eff_acc > 0 ? (eff_acc - 1) : 0);
    rt->ds_emitted += eff_acc;

    int stopped = 0;
    for (int k = 0; k < n_acc && gn < max_n; k++) {
      int32_t tk = emitted[k];
      if (out_ids) out_ids[gn] = tk;
      char piece[256]; piece[0] = 0;
      if (rt->meta.bpe.vocab_n > 0) (void)ink_bpe_decode_id(&rt->meta.bpe, tk, piece, sizeof piece);
      int stop_cb = (cb && cb(tk, piece, gn, user) != 0);
      gn++;
      if (stop_cb || tk == rt->meta.cfg.eos_token_id || tk == rt->meta.cfg.eot_token_id) {
        stopped = 1;
        break;
      }
    }
    if (stopped) break;
  }

  if (out_dec_ms) *out_dec_ms = ink_now_ms() - td0;
  if (out_n) *out_n = gn;
  return 0;
}

static inline int ink_gpu_generate_stream(
    InkGpuRuntime* rt, const int32_t* prompt_ids, int pn, int max_n,
    int want_taps, InkStreamCb cb, void* user, int32_t* out_ids, int* out_n) {
  if (!rt || !prompt_ids || pn <= 0 || pn > rt->kv_global_cap || max_n <= 0) return -1;
  if (!rt->exact_mode && ((rt->dspark_mode > 0 && (rt->dspark.ready || rt->dspark_euq.ready))
                          || (rt->draft_4l_mode > 0 && rt->spec_ctrl.ready))) {
    return ink_gpu_generate_dspark_stream(rt, prompt_ids, pn, max_n, cb, user, out_ids, out_n, NULL, NULL);
  }
  ink_rt_reset(rt);
  int pf_ch_max = rt->exact_mode ? rt->rel_tbl_cap : rt->max_batch;
  if (pf_ch_max > 512) pf_ch_max = 512;
  int32_t next_tok = 0, out_tmp[512];
  for (int p = 0; p < pn; p += pf_ch_max) {
    int ch = (pn - p > pf_ch_max) ? pf_ch_max : (pn - p);
    if (ink_gpu_forward_batch(rt, prompt_ids + p, ch, p, want_taps, NULL, out_tmp) != 0) return -1;
    next_tok = out_tmp[ch - 1];
  }
  int gn = 0;
  for (int s = 0; s < max_n; s++) {
    if (ink_gpu_cancelled) break;
    if (out_ids) out_ids[gn] = next_tok;
    gn++;
    char piece[256];
    piece[0] = 0;
    if (rt->meta.bpe.vocab_n > 0) (void)ink_bpe_decode_id(&rt->meta.bpe, next_tok, piece, sizeof piece);
    if (cb && cb(next_tok, piece, s, user) != 0) break;
    if (next_tok == rt->meta.cfg.eos_token_id || next_tok == rt->meta.cfg.eot_token_id) break;
    if (s + 1 < max_n) {
      if (pn + s >= rt->kv_global_cap) break;
      if (ink_gpu_forward_batch(rt, &next_tok, 1, pn + s, want_taps, NULL, &next_tok) != 0) return -1;
    }
  }
  if (out_n) *out_n = gn;
  return 0;
}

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

static int ink_parse_csv_ids(const char* s, int32_t* out, int cap) {
  int n = 0;
  while (s && *s && n < cap) {
    while (*s == ' ' || *s == ',' || *s == '\t') s++;
    if (!*s) break;
    char* ep = NULL;
    long v = strtol(s, &ep, 10);
    if (ep == s) break;
    out[n++] = (int32_t)v;
    s = ep;
  }
  return n;
}

typedef struct {
  InkGpuRuntime* rt;
  char*          full;
  size_t         full_n;
  size_t         full_cap;
  const char*    finish;
} InkServeCbCtx;

static int ink_serve_stream_cb(int32_t tok, const char* piece, int step, void* user) {
  (void)step;
  InkServeCbCtx* sc = (InkServeCbCtx*)user;
  if (ink_gpu_cancelled) { sc->finish = "stop"; return 1; }
  if (tok == sc->rt->meta.cfg.eos_token_id || tok == sc->rt->meta.cfg.eot_token_id) {
    fprintf(stdout, "{\"token\":%d,\"text\":\"\"}\n", tok);
    fflush(stdout);
    sc->finish = "stop";
    return 1;
  }
  size_t pl = strlen(piece);
  if (sc->full_n + pl + 1 >= sc->full_cap) {
    while (sc->full_n + pl + 1 >= sc->full_cap) sc->full_cap *= 2;
    char* nf = (char*)realloc(sc->full, sc->full_cap);
    if (!nf) return 1;
    sc->full = nf;
  }
  memcpy(sc->full + sc->full_n, piece, pl);
  sc->full_n += pl;
  sc->full[sc->full_n] = 0;
  fprintf(stdout, "{\"token\":%d,\"text\":", tok);
  ink_json_escape_print(stdout, piece);
  fputs("}\n", stdout);
  fflush(stdout);
  return 0;
}

// Entry point called from `engine_gpu`'s `main()` whenever `--inkling` or a `.strata`/`.eukc` model is passed!
static inline int llb_inkling_main(int argc, char** argv) {
  const char* model_path = NULL;
  const char* prompt_str = NULL;
  const char* prompt_ids_str = NULL;
  int do_selfcheck = 0, do_info = 0, do_verify_crc = 0, do_bench = 0, do_prof = 0, do_prof_verify = 0, do_exact = 0, do_verify_exact = 0;
  int bench_prefill_n = 0;
  int req_dspark = -1; // -1 = auto (ON when has_dspark && !exact), 0 = off, 1 = block8, 2 = tree
  int req_ds_backend = -1; // -1 = auto (1=euq on .eukc, 0=q8 on .strata), 0 = q8, 1 = euq
  int req_ds_screen = 2;   // 1 = Q1H, 2 = Q2H
  int req_ds_k = 0;        // 0 = auto (128 for Q2H, 256 for Q1H)
  int req_draft_4l = 0, req_draft_4l_k = 4;
  int req_minsky = 0, minsky_bench_slots = 0;
  int tree_max_n = 8;
  int ctx_cap = 8192, steps = 64, max_tokens = 64;

  const char* e_ex = getenv("LLB_EXACT");
  if (e_ex && atoi(e_ex) > 0) do_exact = 1;
  const char* e_ds = getenv("LLB_INKLING_DSPARK");
  if (e_ds && *e_ds) req_dspark = (atoi(e_ds) > 0) ? 1 : 0;
  const char* e_tr = getenv("LLB_INKLING_DSPARK_TREE");
  if (e_tr && atoi(e_tr) > 0) req_dspark = 2;
  const char* e_tn = getenv("LLB_INKLING_DSPARK_TREE_N");
  if (e_tn && atoi(e_tn) >= 2 && atoi(e_tn) <= INK_DS_MAX_TREE) tree_max_n = atoi(e_tn);
  const char* e_bk = getenv("LLB_INKLING_DSPARK_EUQ");
  if (e_bk && *e_bk) req_ds_backend = atoi(e_bk) > 0 ? 1 : 0;
  const char* e_sc = getenv("LLB_INKLING_DSPARK_SCREEN");
  if (e_sc && (atoi(e_sc) == 1 || atoi(e_sc) == 2)) req_ds_screen = atoi(e_sc);
  const char* e_kc = getenv("LLB_INKLING_DSPARK_K");
  if (e_kc && atoi(e_kc) >= 64) req_ds_k = atoi(e_kc);
  const char* e_4l = getenv("LLB_INKLING_DRAFT_4L");
  if (e_4l && atoi(e_4l) > 0) req_draft_4l = 1;
  const char* e_mk = getenv("LLB_INKLING_MINSKY");
  if (e_mk && atoi(e_mk) > 0) req_minsky = 1;

  for (int i = 1; i < argc; i++) {
    if (!strcmp(argv[i], "--selfcheck")) do_selfcheck = 1;
    else if (!strcmp(argv[i], "--info")) do_info = 1;
    else if (!strcmp(argv[i], "--verify")) do_verify_crc = 1;
    else if (!strcmp(argv[i], "--bench")) do_bench = 1;
    else if (!strcmp(argv[i], "--prof")) do_prof = 1;
    else if (!strcmp(argv[i], "--prof-verify") && i + 1 < argc) {
      do_prof_verify = atoi(argv[++i]);
      if (do_prof_verify < 2) do_prof_verify = 2;
      if (do_prof_verify > 16) do_prof_verify = 16;
    } else if (!strcmp(argv[i], "--exact")) do_exact = 1;
    else if (!strcmp(argv[i], "--verify-exact")) do_verify_exact = 1;
    else if (!strcmp(argv[i], "--dspark")) req_dspark = 1;
    else if (!strcmp(argv[i], "--dspark-tree")) req_dspark = 2;
    else if (!strcmp(argv[i], "--no-dspark")) req_dspark = 0;
    else if (!strcmp(argv[i], "--dspark-euq")) { req_ds_backend = 1; if (req_dspark <= 0) req_dspark = 1; }
    else if (!strcmp(argv[i], "--dspark-q8")) { req_ds_backend = 0; if (req_dspark <= 0) req_dspark = 1; }
    else if (!strcmp(argv[i], "--dspark-screen") && i + 1 < argc) {
      req_ds_screen = atoi(argv[++i]);
      if (req_ds_screen != 1 && req_ds_screen != 2) req_ds_screen = 2;
    } else if (!strcmp(argv[i], "--dspark-k") && i + 1 < argc) {
      req_ds_k = atoi(argv[++i]);
    } else if (!strcmp(argv[i], "--dspark-tree-n") && i + 1 < argc) {
      tree_max_n = atoi(argv[++i]);
      if (tree_max_n < 2) tree_max_n = 2;
      if (tree_max_n > INK_DS_MAX_TREE) tree_max_n = INK_DS_MAX_TREE;
    } else if (!strcmp(argv[i], "--draft-4l")) {
      req_draft_4l = 1;
      req_dspark = 0;
    } else if (!strcmp(argv[i], "--draft-4l-k") && i + 1 < argc) {
      req_draft_4l = 1;
      req_dspark = 0;
      req_draft_4l_k = atoi(argv[++i]);
    } else if (!strcmp(argv[i], "--minsky")) {
      req_minsky = 1;
    } else if (!strcmp(argv[i], "--minsky-bench-slots") && i + 1 < argc) {
      req_minsky = 1;
      minsky_bench_slots = atoi(argv[++i]);
    } else if (!strcmp(argv[i], "--bench-prefill") && i + 1 < argc) {
      bench_prefill_n = atoi(argv[++i]);
      if (bench_prefill_n > ctx_cap) ctx_cap = bench_prefill_n + 16;
    } else if (!strcmp(argv[i], "--serve-stdio")) { /* default interactive line-JSON mode */ }
    else if (!strcmp(argv[i], "--inkling")) {
      if (i + 1 < argc && argv[i + 1][0] != '-') model_path = argv[++i];
    } else if (!strcmp(argv[i], "--prompt") && i + 1 < argc) {
      prompt_str = argv[++i];
    } else if (!strcmp(argv[i], "--prompt-ids") && i + 1 < argc) {
      prompt_ids_str = argv[++i];
    } else if ((!strcmp(argv[i], "--tokens") || !strcmp(argv[i], "--gen") || !strcmp(argv[i], "-n")) && i + 1 < argc) {
      max_tokens = atoi(argv[++i]);
      if (max_tokens > 0) steps = max_tokens;
    } else if (!strcmp(argv[i], "--steps") && i + 1 < argc) {
      steps = atoi(argv[++i]);
      if (steps + 2 > ctx_cap) ctx_cap = steps + 2;
    } else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) {
      ctx_cap = atoi(argv[++i]);
      if (ctx_cap < 1) ctx_cap = 1;
    } else if (!strcmp(argv[i], "--threads") || !strcmp(argv[i], "--gpu")) {
      if (i + 1 < argc) i++;
    } else if (!strcmp(argv[i], "--")) {
      continue;
    } else if (argv[i][0] != '-' && !model_path && (strstr(argv[i], ".strata") || strstr(argv[i], ".eukc"))) {
      model_path = argv[i];
    }
  }
  if (do_selfcheck) return ink_gpu_selfcheck();
  if (!model_path) model_path = getenv("LLB_GGUF");
  if (!model_path || !*model_path) {
    fprintf(stderr, "engine_gpu --inkling: usage: engine_gpu --inkling MODEL.{strata,eukc} [--info | --bench | --bench-prefill N | --prof | --prof-verify M | --prompt STR | --prompt-ids CSV | --dspark | --dspark-euq | --dspark-q8 | --dspark-tree | --dspark-tree-n N | --dspark-screen 1|2 | --dspark-k N | --draft-4l | --minsky | --minsky-bench-slots N | --no-dspark | --exact | --selfcheck | --serve-stdio]\n");
    return 2;
  }
  if (do_info) {
    if (ink_file_is_eukc(model_path)) {
      euq_file_t ef; char err[256] = {0};
      if (euq_open(&ef, model_path, EUQ_OPEN_DEFAULT, err, sizeof err) != 0) {
        fprintf(stderr, "engine_gpu --inkling: %s\n", err);
        return 1;
      }
      if (do_verify_crc) {
        if (ink_stream_eukc_to_gpu_verified(model_path, &ef, 0, NULL, err, sizeof err) != 0) {
          fprintf(stderr, "engine_gpu --inkling: %s\n", err);
          euq_close(&ef);
          return 1;
        }
      }
      printf("Inkling 2 Mini (.eukc v%u.%u EUQ-LoopMix, native Eureka single-engine CUDA)\n",
        ef.hdr.version_major, ef.hdr.version_minor);
      printf("  arch: %s | profile: %s | tensors=%u | size=%.2f GiB | mean_sqnr=%.3f dB | min_sqnr=%.3f dB | mean_cos=%.6f%s\n",
        ef.hdr.arch, ef.hdr.profile, ef.hdr.n_tensors, ef.hdr.file_bytes / 1073741824.0,
        ef.hdr.quality.mean_sqnr_db, ef.hdr.quality.min_sqnr_db, ef.hdr.quality.mean_cosine,
        do_verify_crc ? " | data_crc32c=VERIFIED" : "");
      euq_close(&ef);
      return 0;
    }
    InkModelMeta m; char err[256] = {0};
    if (ink_open_strata(&m, model_path, err, sizeof err) != 0) {
      fprintf(stderr, "engine_gpu --inkling: %s\n", err);
      return 1;
    }
    ink_rt_load_companion_tokenizer(&m, model_path);
    printf("Inkling 2 Mini (.strata v1.1, native Eureka single-engine CUDA roofline)\n");
    printf("  build: %s | trunk=%d | visits=%d (%d SWA + %d Global) | phys=%d | experts=%d (top-%d) | vocab=%d (bpe=%d) | dspark=%d\n",
      m.build, m.n_trunk, m.cfg.n_visits, m.cfg.n_swa_visits, m.cfg.n_global_visits,
      m.cfg.n_phys, m.cfg.n_experts, m.cfg.top_k, m.cfg.vocab_unpadded, m.bpe.vocab_n, m.has_dspark);
    ink_meta_free(&m);
    return 0;
  }

  InkGpuRuntime rt;
  char err[256] = {0};
  if (ink_rt_load(&rt, model_path, ctx_cap, err, sizeof err) != 0) {
    fprintf(stderr, "engine_gpu --inkling: load failed: %s\n", err);
    return 1;
  }
  if (do_exact) {
    rt.exact_mode = 1;
    req_dspark = 0;
    req_draft_4l = 0;
  }
  if (do_verify_exact) rt.verify_exact = 1;

  if (req_minsky) {
    char merr[256] = {0};
    int ms = (minsky_bench_slots > 0) ? minsky_bench_slots : 64;
    if (ink_rt_init_minsky(&rt, ms, merr, sizeof merr) != 0) {
      fprintf(stderr, "engine_gpu --inkling: minsky init failed: %s\n", merr);
    }
  }

  if (minsky_bench_slots > 0 && rt.minsky_enabled) {
    int ns = minsky_bench_slots;
    if (ns > INK_MK_MAX_SLOTS) ns = INK_MK_MAX_SLOTS;
    int* slots = (int*)calloc((size_t)ns, sizeof(int));
    if (slots) {
      slots[0] = rt.minsky_slot;
      (void)ink_minsky_prepare_write(&rt.minsky, slots[0], 0, 512);
      (void)ink_minsky_advance_pos(&rt.minsky, slots[0], 512);
      double tf0 = ink_now_ms();
      int ok_s = 1;
      for (int i = 1; i < ns; i++) {
        if (ink_minsky_fork_slot(&rt.minsky, slots[0], &slots[i]) == INK_MK_OK) ok_s++;
      }
      double fork_us = (ok_s > 1) ? ((ink_now_ms() - tf0) * 1000.0 / (double)(ok_s - 1)) : 0.0;
      double tp0 = ink_now_ms();
      InkMinskyFrame fr;
      for (int r = 0; r < 20; r++) {
        (void)ink_minsky_push_frame(&rt.minsky, slots[0], &fr);
        (void)ink_minsky_prepare_write(&rt.minsky, slots[0], 512, 8);
        (void)ink_minsky_advance_pos(&rt.minsky, slots[0], 520);
        (void)ink_minsky_pop_rollback(&rt.minsky, slots[0]);
      }
      double rb_us = (ink_now_ms() - tp0) * 1000.0 / 20.0;
      InkMinskyStats st;
      ink_minsky_get_stats(&rt.minsky, &st);
      printf("minsky bench (slots=%d/%d): cow_savings=%.2f%% | kv_live=%.2f MiB vs virtual=%.2f MiB | fork=%.2f us | push+rb=%.2f us | invariants=%s\n",
        ok_s, ns, st.cow_savings_pct, st.kv_live_bytes / 1048576.0, st.kv_virtual_bytes / 1048576.0,
        fork_us, rb_us, ink_minsky_verify_invariants(&rt.minsky) == INK_MK_OK ? "PASS" : "FAIL");
      for (int i = 1; i < ok_s; i++) (void)ink_minsky_destroy_slot(&rt.minsky, slots[i]);
      free(slots);
    }
    ink_rt_free(&rt);
    return 0;
  }

  int ds_mode = 0;
  if (!rt.exact_mode && !do_prof && !do_prof_verify && bench_prefill_n <= 0) {
    if (req_draft_4l) {
      char lerr[256] = {0};
      if (ink_rt_init_draft_4l(&rt, req_draft_4l_k, lerr, sizeof lerr) != 0) {
        fprintf(stderr, "engine_gpu --inkling: draft_4l=0 (fallback: %s)\n", lerr);
      }
    } else if (rt.meta.has_dspark) {
      if (req_dspark == -1) ds_mode = 1; // Default ON in fast mode!
      else if (req_dspark > 0) ds_mode = req_dspark;
      if (ds_mode > 0) {
        int bk = (req_ds_backend >= 0) ? req_ds_backend : (rt.is_eukc ? 1 : 0);
        char derr[256] = {0};
        if (ink_rt_init_dspark_ex(&rt, ds_mode, tree_max_n, bk, req_ds_screen, req_ds_k, derr, sizeof derr) != 0) {
          fprintf(stderr, "engine_gpu --inkling: dspark=0 (fallback: %s)\n", derr);
          rt.dspark_mode = 0;
        }
      } else {
        fprintf(stderr, "engine_gpu --inkling: dspark=0 tree=0\n");
      }
    }
  } else {
    fprintf(stderr, "engine_gpu --inkling: dspark=0 tree=0\n");
  }

  if (do_prof_verify > 0) {
    char serr[256] = {0};
    if (ink_rt_ensure_spec_staging(&rt, serr, sizeof serr) != 0) {
      fprintf(stderr, "engine_gpu --inkling: %s\n", serr);
      ink_rt_free(&rt); return 1;
    }
    int Mv = do_prof_verify;
    int32_t toks[16];
    for (int i = 0; i < Mv; i++) toks[i] = 200000 + i;
    ink_rt_reset(&rt);
    int32_t nxt = 0;
    ink_rt_forward(&rt, toks, 1, 0, &nxt);
    // Warmup M=Mv verify
    cuMemcpyHtoDAsync(rt.d_ids, toks, (size_t)Mv * 4u, rt.ic.stream);
    ink_rt_emit_forward(&rt, Mv, 1, 0, 1, 0, rt.d_b8_tree);
    cuStreamSynchronize(rt.ic.stream);
    // Profile eager M=Mv verify
    rt.prof_enable = 1;
    memset(rt.prof_ms, 0, sizeof rt.prof_ms);
    int n_prof = 8;
    for (int r = 0; r < n_prof; r++) {
      cuMemcpyHtoDAsync(rt.d_ids, toks, (size_t)Mv * 4u, rt.ic.stream);
      ink_rt_emit_forward(&rt, Mv, 1, 0, 1, 0, rt.d_b8_tree);
    }
    double inv = 1.0 / (double)n_prof, tot = 0.0;
    for (int i = 0; i < 10; i++) tot += rt.prof_ms[i] * inv;
    printf("inkling prof-verify M=%d (%d eager steps, avg ms/verify): total=%.3f\n", Mv, n_prof, tot);
    printf("  res_ctrl=%.3f qkv=%.3f post_qkv=%.3f attn=%.3f wo=%.3f router=%.3f moe_gu=%.3f moe_dn=%.3f unembed=%.3f embed=%.3f\n",
      rt.prof_ms[0] * inv, rt.prof_ms[1] * inv, rt.prof_ms[2] * inv, rt.prof_ms[3] * inv,
      rt.prof_ms[4] * inv, rt.prof_ms[5] * inv, rt.prof_ms[6] * inv, rt.prof_ms[7] * inv,
      rt.prof_ms[8] * inv, rt.prof_ms[9] * inv);
    // Also time CUDA-Graph captured M=Mv verify!
    rt.prof_enable = 0;
    int32_t p32 = 1;
    cuMemcpyHtoDAsync(rt.d_pos, &p32, 4, rt.ic.stream);
    CUgraph vg = NULL; CUgraphExec vexec = NULL;
    if (cuStreamBeginCapture(rt.ic.stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) == CUDA_SUCCESS
        && ink_rt_emit_forward(&rt, Mv, 0, 1, 1, 0, rt.d_b8_tree) == 0
        && cuStreamEndCapture(rt.ic.stream, &vg) == CUDA_SUCCESS
        && cuGraphInstantiate(&vexec, vg, 0) == CUDA_SUCCESS) {
      cuGraphLaunch(vexec, rt.ic.stream);
      cuStreamSynchronize(rt.ic.stream);
      double tg0 = ink_now_ms();
      for (int r = 0; r < 20; r++) cuGraphLaunch(vexec, rt.ic.stream);
      cuStreamSynchronize(rt.ic.stream);
      double gms = (ink_now_ms() - tg0) / 20.0;
      printf("inkling prof-verify M=%d CUDA-Graph: %.3f ms/verify (%.2f tok/s @ alpha=3.5)\n", Mv, gms, 3500.0 / gms);
      cuGraphExecDestroy(vexec);
      cuGraphDestroy(vg);
    }
    ink_rt_free(&rt);
    return 0;
  }

  if (bench_prefill_n > 0) {
    int N = bench_prefill_n;
    if (N > rt.kv_global_cap) {
      fprintf(stderr, "engine_gpu --inkling: prefill N=%d exceeds ctx=%d\n", N, rt.kv_global_cap);
      ink_rt_free(&rt); return 1;
    }
    int32_t* pids = (int32_t*)malloc((size_t)N * sizeof(int32_t));
    if (!pids) { ink_rt_free(&rt); return 1; }
    for (int i = 0; i < N; i++) pids[i] = 100 + (i % 1000);
    int pf_ch_max = rt.exact_mode ? rt.rel_tbl_cap : rt.max_batch;
    if (pf_ch_max > 512) pf_ch_max = 512;
    int32_t out_tmp[512], next_tok = 0;
    // Warmup run (1x)
    ink_rt_reset(&rt);
    for (int p = 0; p < N; p += pf_ch_max) {
      int ch = (N - p > pf_ch_max) ? pf_ch_max : (N - p);
      if (ink_rt_forward(&rt, pids + p, ch, p, out_tmp) != 0) { free(pids); ink_rt_free(&rt); return 1; }
      next_tok = out_tmp[ch - 1];
    }
    // Timed run (median of 3)
    double times[3];
    for (int r = 0; r < 3; r++) {
      ink_rt_reset(&rt);
      double t0 = ink_now_ms();
      for (int p = 0; p < N; p += pf_ch_max) {
        int ch = (N - p > pf_ch_max) ? pf_ch_max : (N - p);
        if (ink_rt_forward(&rt, pids + p, ch, p, out_tmp) != 0) { free(pids); ink_rt_free(&rt); return 1; }
        next_tok = out_tmp[ch - 1];
      }
      times[r] = ink_now_ms() - t0;
    }
    double med = times[0];
    if ((times[1] >= times[0] && times[1] <= times[2]) || (times[1] <= times[0] && times[1] >= times[2])) med = times[1];
    else if ((times[2] >= times[0] && times[2] <= times[1]) || (times[2] <= times[0] && times[2] >= times[1])) med = times[2];
    printf("inkling prefill pp%d: %.2f ms (%.1f tok/s, next_tok=%d, ptc=%d, chunk=%d)\n",
      N, med, N * 1000.0 / (med > 0.001 ? med : 0.001), next_tok, rt.ic.ptc_ready, pf_ch_max);
    free(pids);
    ink_rt_free(&rt);
    return 0;
  }

  if (do_prof) {
    int32_t tok = 200000, nxt = 0;
    ink_rt_reset(&rt);
    ink_rt_forward(&rt, &tok, 1, 0, &nxt); // warmup
    rt.prof_enable = 1;
    memset(rt.prof_ms, 0, sizeof rt.prof_ms);
    int n_prof = (steps > 0 && steps <= 64) ? steps : 16;
    if (n_prof + 1 > rt.kv_global_cap) n_prof = rt.kv_global_cap - 1;
    if (n_prof < 1) { ink_rt_free(&rt); return 1; }
    for (int s = 0; s < n_prof; s++) {
      if (ink_rt_forward(&rt, &tok, 1, s + 1, &nxt) != 0) break;
      tok = nxt;
    }
    double inv = 1.0 / (double)n_prof;
    double tot = 0.0;
    for (int i = 0; i < 10; i++) tot += rt.prof_ms[i] * inv;
    printf("inkling prof (%d eager steps, avg ms/tok): total=%.3f (%.2f tok/s)\n", n_prof, tot, 1000.0 / tot);
    printf("  res_ctrl=%.3f qkv=%.3f post_qkv=%.3f attn=%.3f wo=%.3f router=%.3f moe_gu=%.3f moe_dn=%.3f unembed=%.3f embed=%.3f\n",
      rt.prof_ms[0] * inv, rt.prof_ms[1] * inv, rt.prof_ms[2] * inv, rt.prof_ms[3] * inv,
      rt.prof_ms[4] * inv, rt.prof_ms[5] * inv, rt.prof_ms[6] * inv, rt.prof_ms[7] * inv,
      rt.prof_ms[8] * inv, rt.prof_ms[9] * inv);
    ink_rt_free(&rt);
    return 0;
  }

  if (do_bench) {
    if ((rt.dspark_mode > 0 && (rt.dspark.ready || rt.dspark_euq.ready)) || (rt.draft_4l_mode > 0 && rt.spec_ctrl.ready)) {
      static const int32_t seed_ids[16] = {
        200002, 200004, 34182, 279, 154554, 150628, 25, 220,
        15, 200010, 200000, 200004, 3711, 149878, 154603, 152743
      };
      int n_run = steps > 512 ? 128 : (steps > 0 ? steps : 64);
      int32_t* gids = (int32_t*)malloc((size_t)(n_run + 16) * sizeof(int32_t));
      if (!gids) { ink_rt_free(&rt); return 1; }
      int gn_w = 0, gn = 0;
      double pf_ms = 0.0, dec_ms = 0.0;
      (void)ink_gpu_generate_dspark_stream(&rt, seed_ids, 16, 16, NULL, NULL, gids, &gn_w, NULL, NULL); // warmup + graph capture
      rt.ds_time_phases = 1;
      if (ink_gpu_generate_dspark_stream(&rt, seed_ids, 16, n_run, NULL, NULL, gids, &gn, &pf_ms, &dec_ms) != 0) {
        free(gids); ink_rt_free(&rt); return 1;
      }
      double alpha = rt.ds_steps > 0 ? ((double)rt.ds_emitted / (double)rt.ds_steps) : 1.0;
      double inv_st = rt.ds_steps > 0 ? (1.0 / (double)rt.ds_steps) : 0.0;
      int dec_toks = (gn > 1) ? (gn - 1) : 1;
      const char* mname = rt.draft_4l_mode ? "4l-self"
        : ((rt.dspark_backend == 1) ? ((rt.dspark_mode == 2) ? "euq-tree" : "euq-block8")
                                    : ((rt.dspark_mode == 2) ? "q8-tree" : "q8-block8"));
      printf("inkling bench (spec=%s): %d toks in %.2f ms (%.2f tok/s, %.3f ms/tok, alpha=%.3f, draft=%.3fms, verify=%.3fms, commit=%.3fms, drafted=%lld, accepted=%lld, steps=%lld)\n",
        mname, gn, dec_ms,
        dec_toks * 1000.0 / (dec_ms > 0.001 ? dec_ms : 0.001), dec_ms / dec_toks,
        alpha, rt.ds_draft_ms * inv_st, rt.ds_verify_ms * inv_st, rt.ds_commit_ms * inv_st,
        (long long)rt.ds_drafted, (long long)rt.ds_accepted, (long long)rt.ds_steps);
      fprintf(stderr, "dspark: drafted=%lld accepted=%lld dspark_alpha=%.3f\n",
        (long long)rt.ds_drafted, (long long)rt.ds_accepted, alpha);
      free(gids);
      ink_rt_free(&rt);
      return 0;
    }
    int32_t tok = 200000, nxt = 0;
    ink_rt_reset(&rt);
    ink_rt_forward(&rt, &tok, 1, 0, &nxt); // warmup + CUDA Graph capture
    ink_rt_forward(&rt, &nxt, 1, 1, &tok); // 2nd warmup (graph replay)
    double t0 = ink_now_ms();
    int n_run = steps > 512 ? 128 : (steps > 0 ? steps : 64);
    if (n_run + 2 > rt.kv_global_cap) n_run = rt.kv_global_cap - 2;
    if (n_run < 1) { ink_rt_free(&rt); return 1; }
    for (int s = 0; s < n_run; s++) {
      if (ink_rt_forward(&rt, &tok, 1, s + 2, &nxt) != 0) break;
      tok = nxt;
    }
    double ms = ink_now_ms() - t0;
    static const char* scr_names[4] = { "off", "i4-dp4a", "i8-dp4a", "bf16-i8" };
    printf("inkling bench: %d steps in %.2f ms (%.2f tok/s, %.3f ms/tok, cuda_graph=%d, screen=%s)\n",
      n_run, ms, n_run * 1000.0 / ms, ms / n_run, rt.dec_graph_ready[rt.exact_mode ? 2 : 0], scr_names[rt.screen_mode & 3]);
    ink_rt_free(&rt);
    return 0;
  }

  if (prompt_str || prompt_ids_str) {
    int32_t* pids = (int32_t*)malloc(65536 * sizeof(int32_t));
    int32_t* gids = (int32_t*)malloc(65536 * sizeof(int32_t));
    if (!pids || !gids) { free(pids); free(gids); ink_rt_free(&rt); return 1; }
    int pn = prompt_ids_str
      ? ink_parse_csv_ids(prompt_ids_str, pids, 65535)
      : ink_bpe_encode(&rt.meta.bpe, prompt_str, pids, 65535);
    if (pn <= 0) {
      fprintf(stderr, "engine_gpu --inkling: empty prompt (vocab_n=%d)\n", rt.meta.bpe.vocab_n);
      free(pids); free(gids); ink_rt_free(&rt); return 1;
    }
    if (pn > rt.kv_global_cap) {
      fprintf(stderr, "engine_gpu --inkling: prompt length %d exceeds ctx %d\n", pn, rt.kv_global_cap);
      free(pids); free(gids); ink_rt_free(&rt); return 1;
    }
    int gn = 0;
    double tp_ms = 0.0, td_ms = 0.0;
    rt.ds_time_phases = 1;
    if (ink_gpu_generate_dspark_stream(&rt, pids, pn, max_tokens, NULL, NULL, gids, &gn, &tp_ms, &td_ms) != 0) {
      fprintf(stderr, "engine_gpu --inkling: generation failed\n");
      free(pids); free(gids); ink_rt_free(&rt); return 1;
    }
    int dec_toks = (gn > 1) ? (gn - 1) : 1;
    if ((rt.dspark_mode > 0 || rt.draft_4l_mode > 0) && rt.ds_steps > 0) {
      double alpha = (double)rt.ds_emitted / (double)rt.ds_steps;
      double inv_st = 1.0 / (double)rt.ds_steps;
      const char* mname = rt.draft_4l_mode ? "4l-self"
        : ((rt.dspark_backend == 1) ? ((rt.dspark_mode == 2) ? "euq-tree" : "euq-block8")
                                    : ((rt.dspark_mode == 2) ? "q8-tree" : "q8-block8"));
      printf("prompt_n=%d prefill=%.2fms (%.1f tok/s) | gen_n=%d decode=%.2fms (%.2f tok/s, %.3f ms/tok, spec=%s, alpha=%.3f, draft=%.3fms, verify=%.3fms, commit=%.3fms, drafted=%lld, accepted=%lld)\n",
        pn, tp_ms, pn * 1000.0 / (tp_ms > 0.001 ? tp_ms : 0.001),
        gn, td_ms, dec_toks * 1000.0 / (td_ms > 0.001 ? td_ms : 0.001), td_ms / dec_toks,
        mname, alpha, rt.ds_draft_ms * inv_st, rt.ds_verify_ms * inv_st, rt.ds_commit_ms * inv_st,
        (long long)rt.ds_drafted, (long long)rt.ds_accepted);
      fprintf(stderr, "dspark: drafted=%lld accepted=%lld dspark_alpha=%.3f\n",
        (long long)rt.ds_drafted, (long long)rt.ds_accepted, alpha);
    } else {
      printf("prompt_n=%d prefill=%.2fms (%.1f tok/s) | gen_n=%d decode=%.2fms (%.2f tok/s, %.3f ms/tok, graph=%d)\n",
        pn, tp_ms, pn * 1000.0 / (tp_ms > 0.001 ? tp_ms : 0.001),
        gn, td_ms, dec_toks * 1000.0 / (td_ms > 0.001 ? td_ms : 0.001), td_ms / dec_toks,
        rt.dec_graph_ready[rt.exact_mode ? 2 : 0]);
    }
    printf("ids:");
    for (int i = 0; i < gn; i++) printf("%c%d", i ? ',' : ' ', gids[i]);
    printf("\ntext: ");
    for (int i = 0; i < gn; i++) {
      char piece[256];
      if (rt.meta.bpe.vocab_n > 0) {
        size_t pl = ink_bpe_decode_id(&rt.meta.bpe, gids[i], piece, sizeof piece);
        fwrite(piece, 1, pl, stdout);
      }
    }
    printf("\n");
    free(pids); free(gids);
    ink_rt_free(&rt);
    return 0;
  }

  // SYS1 JSON-line server (speaks llb-serve's exact dual.c protocol + SIGUSR1 cancel + DSpark telemetry!)
#if !defined(_WIN32) && defined(SA_RESTART)
  struct sigaction sa;
  memset(&sa, 0, sizeof sa);
  sa.sa_handler = ink_gpu_sigusr1;
  sa.sa_flags = SA_RESTART;
  sigaction(SIGUSR1, &sa, NULL);
#elif !defined(_WIN32) && defined(SIGUSR1)
  signal(SIGUSR1, ink_gpu_sigusr1);
#endif
  if (rt.meta.bpe.vocab_n <= 0) {
    fprintf(stderr, "engine_gpu --inkling: missing tokenizer (no embedded BPE and no companion tokenizer.json beside %s)\n",
            model_path ? model_path : "(null)");
    fflush(stderr);
    ink_rt_free(&rt);
    return 1;
  }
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
    const jv* pids_j = json_get(req, "prompt_ids");
    const jv* tier_j = json_get(req, "tier");
    const jv* nv = json_get(req, "n");
    int max_n = (nv && nv->type == J_NUM && nv->num > 0) ? (int)nv->num : 256;
    if (max_n > 65535) max_n = 65535;
    int pn = 0;
    if (pids_j && pids_j->type == J_ARR) {
      for (size_t i = 0; i < pids_j->n && pn < 65535; i++) {
        if (pids_j->items[i] && pids_j->items[i]->type == J_NUM) pids[pn++] = (int32_t)pids_j->items[i]->num;
      }
    } else if (pr && pr->type == J_STR) {
      pn = ink_bpe_encode(&rt.meta.bpe, pr->str, pids, 65535);
    }
    if (pn <= 0) {
      fputs("{\"error\":\"empty prompt\"}\n", stdout);
      fflush(stdout);
      json_free(req);
      continue;
    }
    if (pn > rt.kv_global_cap) {
      fputs("{\"error\":\"prompt exceeds context capacity\"}\n", stdout);
      fflush(stdout);
      json_free(req);
      continue;
    }
    int saved_exact = rt.exact_mode;
    if (tier_j && tier_j->type == J_STR && !strcmp(tier_j->str, "exact")) rt.exact_mode = 1;
    InkServeCbCtx sc;
    sc.rt = &rt;
    sc.full_cap = 4096;
    sc.full_n = 0;
    sc.full = (char*)malloc(sc.full_cap);
    sc.finish = "length";
    if (!sc.full) { rt.exact_mode = saved_exact; json_free(req); break; }
    sc.full[0] = 0;

    int gn = 0;
    if (ink_gpu_generate_dspark_stream(&rt, pids, pn, max_n, ink_serve_stream_cb, &sc, gids, &gn, NULL, NULL) != 0) {
      rt.exact_mode = saved_exact;
      fputs("{\"error\":\"generation failed\"}\n", stdout);
      fflush(stdout);
      free(sc.full);
      json_free(req);
      continue;
    }
    int used_dspark_req = (!rt.exact_mode && rt.dspark_mode > 0 && rt.ds_steps > 0);
    rt.exact_mode = saved_exact;
    fputs("{\"prompt_ids\":[", stdout);
    for (int i = 0; i < pn; i++) fprintf(stdout, i ? ",%d" : "%d", pids[i]);
    fputs("],\"ids\":[", stdout);
    for (int i = 0; i < gn; i++) fprintf(stdout, i ? ",%d" : "%d", gids[i]);
    fputs("],\"text\":", stdout);
    ink_json_escape_print(stdout, sc.full);
    if (used_dspark_req) {
      double alpha = (double)rt.ds_emitted / (double)rt.ds_steps;
      double srate = (rt.ds_drafted > 0) ? ((double)rt.ds_accepted / (double)rt.ds_drafted) : 0.0;
      fprintf(stdout, ",\"finish\":\"%s\",\"dspark_alpha\":%.3f,\"dspark_drafted\":%lld,\"dspark_accepted\":%lld,\"spec_accept_rate\":%.4f}\n",
        sc.finish, alpha, (long long)rt.ds_drafted, (long long)rt.ds_accepted, srate);
      fprintf(stderr, "dspark: drafted=%lld accepted=%lld dspark_alpha=%.3f\n",
        (long long)rt.ds_drafted, (long long)rt.ds_accepted, alpha);
      fflush(stderr);
    } else {
      fprintf(stdout, ",\"finish\":\"%s\"}\n", sc.finish);
    }
    fflush(stdout);
    free(sc.full);
    json_free(req);
  }
  free(pids); free(gids); free(line);
  ink_rt_free(&rt);
  return 0;
}

#endif // LLB_INKLING_H
