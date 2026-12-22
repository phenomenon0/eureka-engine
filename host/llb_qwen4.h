// host/llb_qwen4.h — Native C11 Single-Engine CUDA Runtime for Qwen4-35B-A3B (`qwen4exp`)
// Compiled directly inside Eureka's ONE `engine_gpu` binary (zero CMake, zero cuBLAS, zero sidecar!)
// AND as fast-compile standalone `/tmp/eureka-qwen4-build/qwen4_dev`.
// Features:
//  - Lazy NVRTC compilation of embedded `host/llb_qwen4.cuh` cached in ~/.cache/eureka/nvrtc/
//  - Three-tier RTX 3090 residency:
//      1) Full-VRAM (all 40 layers + CUDA Graph)
//      2) Hybrid Optimal Q6_K-First Resident + GPU Dynamic Hot-Expert LRU Cache + Async Copy-Stream Prefetch
//         (mmap MADV_RANDOM + bounded 64 MB pinned staging ring — ZERO host RAM OOM!)
//      3) Optional 1-Layer MTP Speculative Decoding (blk.40 sharing token_embd + output.weight, exact GDN/PLE rollback!)
//  - Zero-VRAM Layer-1 PLE/Engram n-gram loader (host RAM 4-way LRU + NVMe pread overlapped with Layer 0!)
//  - `--exact` (BF16 HC, FP32 act, FP16 KV) and `--fast` (DP4A Q8_1, optional `--fast-hc` Q8_0 HC, optional `--kv-q8`)
//  - Native SYS1 JSON-line streaming server (matching serve.c / dual.c + SIGUSR1 instant cancel!)
#ifndef LLB_QWEN4_H
#define LLB_QWEN4_H

#include <cuda.h>
#include <nvrtc.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "llb_qwen4_fmt.h"
#include "llb_ee_dispatch_v2.h"
#include "../tools/clef3/json.h"

#ifndef LLB_Q4_DEV_EXTERNAL_CUH
static const char q4_cuh_embedded[] = {
#embed "llb_qwen4.cuh"
  , 0
};
#endif

// ---- CUDA Module + Kernel Handles -------------------------------------------
typedef struct {
  CUdevice   dev;
  CUcontext  ctx;
  CUstream   stream;       // main compute stream
  CUstream   copy_stream;  // dedicated HtoD async prefetch stream (experts + PLE)
  CUmodule   mod;
  int        sm_maj, sm_min;

  // Core 29 ABI kernels (host/llb_qwen4_abi.h)
  CUfunction fn_embed_hc_init;
  CUfunction fn_quantize_q8_1;
  CUfunction fn_linear;
  CUfunction fn_linear_q8;
  CUfunction fn_bf16_to_q8_0;
  CUfunction fn_grouped_rmsnorm;
  CUfunction fn_hc_scale_silu_split;
  CUfunction fn_hc_pre_mix;
  CUfunction fn_hc_combine;
  CUfunction fn_ple_gate_value;
  CUfunction fn_ple_conv1d_add;
  CUfunction fn_gdn_conv_silu;
  CUfunction fn_gdn_prep_beta_decay;
  CUfunction fn_gdn_l2_norm_qk;
  CUfunction fn_gdn_recurrence;
  CUfunction fn_gdn_gated_rmsnorm;
  CUfunction fn_qsa_qkg_norm_rope_kv;
  CUfunction fn_idx_store_raw;
  CUfunction fn_idx_pool_blocks;
  CUfunction fn_idx_q_norm_rope;
  CUfunction fn_idx_score_topk;
  CUfunction fn_qsa_flash_attn;
  CUfunction fn_moe_router_topk8;
  CUfunction fn_moe_gu_silu;
  CUfunction fn_moe_dn_reduce;
  CUfunction fn_silu_mul;
  CUfunction fn_shexp_gate_add;
  CUfunction fn_mtp_prep_eh;
  CUfunction fn_argmax;

  // Wave-2 RTX 3090 (sm_86) Turbo Kernels (#30..#45, host/llb_qwen4.cuh)
  CUfunction fn_bf16_to_q8_split;
  CUfunction fn_hc_down_fused;
  CUfunction fn_hc_down_fused_m4;
  CUfunction fn_hc_up_pre_mix;
  CUfunction fn_linear_tallk;
  CUfunction fn_linear_m4;
  CUfunction fn_linear_q8_m4;
  CUfunction fn_qsa_flash_splitk;
  CUfunction fn_qsa_flash_reduce;
  CUfunction fn_moe_gu_silu_q8;
  CUfunction fn_gemm_bf16_hmma;
  CUfunction fn_gemm_bf16_hmma32;
  CUfunction fn_gemm_q4k_imma;
  CUfunction fn_gemm_q6k_imma;
  CUfunction fn_gdn_recurrence_ring;
  CUfunction fn_linear_q8_indexed;

  // Wave-3 RTX 3090 (sm_86) Turbo Kernels (#46..#59, host/llb_qwen4.cuh)
  CUfunction fn_gemm_q8_0_imma;
  CUfunction fn_gemm_q8_split_imma;
  CUfunction fn_gemm_q5k_imma;
  CUfunction fn_lru_gpu_lookup;
  CUfunction fn_inc_pos;
  CUfunction fn_ple_conv1d_add_dpos;
  CUfunction fn_gdn_conv_silu_dpos;
  CUfunction fn_qsa_qkg_norm_rope_kv_dpos;
  CUfunction fn_idx_store_raw_dpos;
  CUfunction fn_idx_pool_blocks_dpos;
  CUfunction fn_idx_q_norm_rope_dpos;
  CUfunction fn_idx_score_topk_dpos;
  CUfunction fn_qsa_flash_attn_dpos;
  CUfunction fn_qsa_flash_splitk_dpos;

  // Wave-4 Ampere IMMA Grouped MoE + Prefill Turbo Kernels (#60..#66, host/llb_qwen4.cuh)
  CUfunction fn_moe_build_tiles;
  CUfunction fn_moe_gu_silu_imma_grouped;
  CUfunction fn_moe_dn_imma_grouped;
  CUfunction fn_qsa_flash_prefill_hmma;
  CUfunction fn_qsa_flash_gqa8_sparse;
  CUfunction fn_router_gemm_f32;
  CUfunction fn_router_softmax_topk8;
  CUfunction fn_gdn_conv_silu_prefill;
  CUfunction fn_gdn_conv_hist_save;

  // Wave-5 RTX 3090 (sm_86) Ultra-Low-Latency Decode & M=5 MTP Kernels (#68..#86)
  CUfunction fn_router_gemv_f32;
  CUfunction fn_hc_combine_norm;
  CUfunction fn_grouped_rmsnorm_q8;
  CUfunction fn_hc_down_fused_q8_m5;
  CUfunction fn_hc_up_pre_mix_q8_m5;
  CUfunction fn_shexp_gu_silu_m5;
  CUfunction fn_shexp_down_scaled_m5;
  CUfunction fn_moe_dn_reduce_add;
  CUfunction fn_linear_q8_m5;
  CUfunction fn_gdn_gated_rmsnorm_q8;
  CUfunction fn_argmax_part;
  CUfunction fn_argmax_merge;
  CUfunction fn_hc_down_m1_q8;
  CUfunction fn_hc_up_pre_mix_q8_m1;
  CUfunction fn_router_topk8_w32;
  CUfunction fn_linear_q8_fast;
  CUfunction fn_linear_q8_m3_q6k;
  CUfunction fn_linear_q8_m3;
  CUfunction fn_shexp_gu_silu_m1;
  CUfunction fn_shexp_down_scaled_m1;
  CUfunction fn_moe_gu_silu_q8_iq4xs;
  // Wave-5.5 Launch-Killing Mega-Fusion Kernels (#87..#92)
  CUfunction fn_hc_up_pre_mix_q8_inline;
  CUfunction fn_gdn_prep_all;
  CUfunction fn_gdn_prep_all_dpos;
  CUfunction fn_moe_router_shexp_gu;
  CUfunction fn_moe_router_shexp_gu_m5;
  CUfunction fn_shexp_dn_router_topk8;
  CUfunction fn_gdn_qkvz_ba_proj;
  CUfunction fn_qsa_qkv_idx_proj;
  // Wave-6A Real Code/Prose MTP Surge Kernels (#93..#98c)
  CUfunction fn_moe_dedup_m5;
  CUfunction fn_moe_gu_silu_q8_iq4xs_dedup;
  CUfunction fn_moe_dn_reduce_add_dedup;
  CUfunction fn_hc_up_pre_mix_q8_inline_m5;
  CUfunction fn_mtp_bak_conv_all;
  CUfunction fn_mtp_rollback_gdn_all;
  CUfunction fn_argmax_part2;
  CUfunction fn_argmax_merge2;
  // Wave-6B/6C Repacks, Cooperative HC, HMMA Sparse QSA, TF32 Router, C=32 WY GDN, & Inline Q8 Pre-Mix (#99..#108)
  CUfunction fn_repack_iq4xs_to_split;
  CUfunction fn_gemm_q6k_split_imma;
  CUfunction fn_hc_super_m1;
  CUfunction fn_gdn_qkvz_ba_proj_m1;
  CUfunction fn_qsa_qkv_idx_proj_m1;
  CUfunction fn_qsa_flash_gqa8_sparse_hmma;
  CUfunction fn_router_gemm_tf32;
  CUfunction fn_gdn_chunk_prep_hmma;
  CUfunction fn_gdn_chunk_scan_hmma;
  CUfunction fn_hc_pre_mix_q8;
  CUfunction fn_mtp_remap_id;
  // Wave-7 RTX 3090 Roofline Kernels (#110..#119)
  CUfunction fn_repack_q6k_to_bp3;
  CUfunction fn_lm_bp3_screen_m1;
  CUfunction fn_lm_bp3_screen_m;
  CUfunction fn_lm_bp3_tau;
  CUfunction fn_lm_bp3_refine;
  CUfunction fn_argmax_merge_256;
  CUfunction fn_lm_bp3_dense;
  CUfunction fn_linear_q8_indexed_bp3;
  CUfunction fn_moe_gu_silu_f32_iq4xs_m1;
  CUfunction fn_moe_dn_reduce_add_m1_q4k;
  CUfunction fn_linear_q8_m1_q8split;
  // Wave-8 Lossless MTP K=4..6 Rocket Kernels (#120..#139)
  CUfunction fn_qsa_flash_reduce_q8;
  CUfunction fn_linear_q8_m7_q8split;
  CUfunction fn_linear_q8_m7_q5k;
  CUfunction fn_linear_q8_m7_q4k;
  CUfunction fn_linear_q8_m7_q6k;
  CUfunction fn_gdn_qkvz_ba_proj_m7;
  CUfunction fn_qsa_qkv_idx_proj_m7;
  CUfunction fn_moe_router_shexp_gu_m7;
  CUfunction fn_moe_dedup_m7;
  CUfunction fn_moe_gu_silu_q8_iq4xs_dedup_m7;
  CUfunction fn_moe_dn_reduce_add_dedup_m7;
  CUfunction fn_moe_gu_silu_f32_q5k_m1;
  CUfunction fn_moe_dn_reduce_add_m1_q5k;
  CUfunction fn_linear_bf16_m7;
  CUfunction fn_hc_down_m7_wb;
  CUfunction fn_gdn_qkvz_ba_proj_m7_q5k;
  CUfunction fn_qsa_qkv_idx_proj_m7_q8;
  // Wave-10 Ampere Prefill Rocket & Deterministic Non-Atomic MoE Kernels (#140..#144)
  CUfunction fn_moe_gu_silu_imma_iq4xs_64;
  CUfunction fn_moe_dn_imma_q4k_64_det;
  CUfunction fn_moe_dn_reduce_slots_shexp;
  CUfunction fn_moe_build_tiles64;
  CUfunction fn_gemm_q8_split_imma_32x32;
  // Minsky Stack-Frame Compressed GDN Snapshot Kernels (Leg 1: #143..#146)
  CUfunction fn_gdn_snap_pack_f16;
  CUfunction fn_gdn_snap_unpack_f16;
  CUfunction fn_gdn_snap_pack_q8_0;
  CUfunction fn_gdn_snap_unpack_q8_0;
  int        coop_hc_ok;
  int        prefer_hc_m1;
} Q4Cuda;

static inline double q4_now_ms(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec * 1000.0 + t.tv_nsec * 1e-6;
}

static inline uint64_t q4_fnv64(const char* s, size_t n) {
  uint64_t h = 14695981039346656037ull;
  for (size_t i = 0; i < n; i++) h = (h ^ (uint8_t)s[i]) * 1099511628211ull;
  return h;
}

static inline void q4_mkdirs(const char* dir) {
  char tmp[4096];
  size_t n = strlen(dir);
  if (n == 0 || n >= sizeof tmp) return;
  memcpy(tmp, dir, n + 1);
  for (size_t k = 1; k < n; k++) {
    if (tmp[k] == '/' || tmp[k] == '\\') {
      if (k == 2 && tmp[1] == ':') continue;
      char sep = tmp[k];
      tmp[k] = 0; mkdir(tmp, 0755); tmp[k] = sep;
    }
  }
  mkdir(tmp, 0700);
}

static inline CUdeviceptr q4_dalloc(size_t n) {
  CUdeviceptr p = 0;
  if (n == 0) n = 16;
  CUresult rc = cuMemAlloc(&p, n);
  if (rc != CUDA_SUCCESS || p == 0) {
    size_t fv = 0, tv = 0;
    cuMemGetInfo(&fv, &tv);
    fprintf(stderr, "qwen4 FATAL: cuMemAlloc(%zu bytes / %.2f MiB) failed (rc=%d, vram_free=%.2f MiB)\n",
      n, n / 1048576.0, (int)rc, fv / 1048576.0);
    fflush(stderr);
    exit(1);
  }
  cuMemsetD8(p, 0, n);
  return p;
}

static inline int q4_cuda_init(Q4Cuda* qc, int fast_math, char* err, size_t err_cap) {
  memset(qc, 0, sizeof *qc);
  if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&qc->dev, 0) != CUDA_SUCCESS) {
    snprintf(err, err_cap, "cuInit/cuDeviceGet failed"); return -1;
  }
  if (cuCtxGetCurrent(&qc->ctx) != CUDA_SUCCESS || qc->ctx == NULL) {
    if (cuDevicePrimaryCtxRetain(&qc->ctx, qc->dev) != CUDA_SUCCESS || cuCtxSetCurrent(qc->ctx) != CUDA_SUCCESS) {
      snprintf(err, err_cap, "cuDevicePrimaryCtxRetain failed"); return -1;
    }
  }
  if (cuStreamCreate(&qc->stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS ||
      cuStreamCreate(&qc->copy_stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS) {
    snprintf(err, err_cap, "cuStreamCreate failed"); return -1;
  }
  cuDeviceGetAttribute(&qc->sm_maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, qc->dev);
  cuDeviceGetAttribute(&qc->sm_min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, qc->dev);

  const char* src = NULL;
  size_t src_len = 0;
  char* ext_buf = NULL;
  int ee_overlay_active = 0;
  const char* cuh_env = getenv("LLB_Q4_CUH_PATH");
  if (!cuh_env || !*cuh_env) {
    const char* ee_dt = getenv(LLB_EE_D2_ENV_VAR);
    if (ee_dt && *ee_dt) {
      LlbEeDispatchV2 ee_d2;
      if (llb_ee_d2_load(&ee_d2, ee_dt) == EE_D2_OK && ee_d2.active_is_candidate) {
        const char* exp_lean = getenv("EC_EE_EXPECTED_LEAN_HASH");
        int lean_ok = (!exp_lean || !*exp_lean) ||
                      (llb_ee_is_lower_hex64(exp_lean) &&
                       llb_ee_ct_eq_hex64(ee_d2.lean_proof_hash, exp_lean));
        if (lean_ok) {
          uint8_t* ee_bytes = NULL;
          size_t ee_len = 0u;
          if (llb_ee_d2_read_verified_slot(&ee_d2, "qwen4_cuda_overlay", 1, &ee_bytes, &ee_len)) {
            if (ee_len > 0u && memchr(ee_bytes, '\0', ee_len) == NULL) {
              ext_buf = (char*)ee_bytes;
              src = ext_buf;
              src_len = ee_len;
              ee_overlay_active = 1;
            } else {
              free(ee_bytes);
            }
          }
        }
      }
      llb_ee_d2_destroy(&ee_d2);
    }
  }
#ifdef LLB_Q4_DEV_EXTERNAL_CUH
  if (!src && (!cuh_env || !*cuh_env)) cuh_env = LLB_Q4_DEV_EXTERNAL_CUH;
#endif
  if (!src && cuh_env && *cuh_env) {
    FILE* fp = fopen(cuh_env, "rb");
    if (!fp) { snprintf(err, err_cap, "cannot open cuh %s", cuh_env); return -1; }
    fseek(fp, 0, SEEK_END); long sz = ftell(fp); fseek(fp, 0, SEEK_SET);
    if (sz <= 0) { fclose(fp); snprintf(err, err_cap, "empty cuh %s", cuh_env); return -1; }
    ext_buf = (char*)malloc((size_t)sz + 1);
    if (!ext_buf) { fclose(fp); snprintf(err, err_cap, "OOM reading cuh %s", cuh_env); return -1; }
    size_t got = fread(ext_buf, 1, (size_t)sz, fp); ext_buf[got] = 0; fclose(fp);
    src = ext_buf; src_len = got;
  } else if (!src) {
#ifndef LLB_Q4_DEV_EXTERNAL_CUH
    src = q4_cuh_embedded; src_len = sizeof(q4_cuh_embedded) - 1;
#else
    snprintf(err, err_cap, "no llb_qwen4.cuh source"); return -1;
#endif
  }

compile_src:
  {
  uint64_t h = q4_fnv64(src, src_len) ^ (fast_math ? 0x9e3779b97f4a7c15ull : 0ull);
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
    q4_mkdirs(cache_dir);
    snprintf(cache_path, sizeof cache_path, "%s/qwen4-%016llx-sm%d%d%s.gpu",
      cache_dir, (unsigned long long)h, qc->sm_maj, qc->sm_min, fast_math ? "-fm" : "-ex");
    int fd = open(cache_path, O_RDONLY);
    struct stat st;
    if (fd >= 0 && fstat(fd, &st) == 0 && st.st_size > 8) {
      void* mp = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
      close(fd);
      if (mp && mp != MAP_FAILED) {
        uint64_t key = 0; memcpy(&key, mp, 8);
        if (key == h && cuModuleLoadData(&qc->mod, (const char*)mp + 8) == CUDA_SUCCESS) {
          munmap(mp, (size_t)st.st_size);
          free(ext_buf);
          ext_buf = NULL;
          goto load_fns;
        }
        munmap(mp, (size_t)st.st_size);
      }
    } else if (fd >= 0) close(fd);
  }

  {
    double t0 = q4_now_ms();
    nvrtcProgram prog;
    if (nvrtcCreateProgram(&prog, src, "llb_qwen4.cuh", 0, NULL, NULL) != NVRTC_SUCCESS) {
#ifndef LLB_Q4_DEV_EXTERNAL_CUH
      if (ee_overlay_active) {
        fprintf(stderr, "[ee-qwen4-cuda] nvrtcCreateProgram failed on EE overlay -> fail-closed stock .cuh fallback\n");
        free(ext_buf); ext_buf = NULL;
        src = q4_cuh_embedded; src_len = sizeof(q4_cuh_embedded) - 1;
        ee_overlay_active = 0;
        goto compile_src;
      }
#endif
      free(ext_buf); snprintf(err, err_cap, "nvrtcCreateProgram failed"); return -1;
    }
    char arch[32];
    snprintf(arch, sizeof arch, "--gpu-architecture=sm_%d%d", qc->sm_maj, qc->sm_min);
    const char* opts[4];
    int n_opts = 0;
    opts[n_opts++] = arch;
    if (fast_math) opts[n_opts++] = "--use_fast_math";
    nvrtcResult rc = nvrtcCompileProgram(prog, n_opts, opts);
    if (rc != NVRTC_SUCCESS) {
      size_t log_sz = 0; nvrtcGetProgramLogSize(prog, &log_sz);
      char* log = (char*)calloc(log_sz + 1, 1);
      if (log) { nvrtcGetProgramLog(prog, log); fprintf(stderr, "qwen4 NVRTC log:\n%s\n", log); free(log); }
      nvrtcDestroyProgram(&prog);
#ifndef LLB_Q4_DEV_EXTERNAL_CUH
      if (ee_overlay_active) {
        fprintf(stderr, "[ee-qwen4-cuda] NVRTC compile failed on EE overlay -> fail-closed stock .cuh fallback\n");
        free(ext_buf); ext_buf = NULL;
        src = q4_cuh_embedded; src_len = sizeof(q4_cuh_embedded) - 1;
        ee_overlay_active = 0;
        goto compile_src;
      }
#endif
      free(ext_buf);
      snprintf(err, err_cap, "NVRTC compile failed for sm_%d%d", qc->sm_maj, qc->sm_min); return -1;
    }
    size_t bin_sz = 0;
    int use_cubin = (nvrtcGetCUBINSize(prog, &bin_sz) == NVRTC_SUCCESS && bin_sz > 0);
    if (!use_cubin) nvrtcGetPTXSize(prog, &bin_sz);
    char* bin = (char*)malloc(bin_sz + 1);
    if (!bin) { nvrtcDestroyProgram(&prog); free(ext_buf); snprintf(err, err_cap, "OOM cubin"); return -1; }
    if (use_cubin) nvrtcGetCUBIN(prog, bin);
    else nvrtcGetPTX(prog, bin);
    nvrtcDestroyProgram(&prog);
    free(ext_buf);
    ext_buf = NULL;
    if (cuModuleLoadData(&qc->mod, bin) != CUDA_SUCCESS) {
      free(bin);
#ifndef LLB_Q4_DEV_EXTERNAL_CUH
      if (ee_overlay_active) {
        fprintf(stderr, "[ee-qwen4-cuda] cuModuleLoadData failed on EE overlay -> fail-closed stock .cuh fallback\n");
        src = q4_cuh_embedded; src_len = sizeof(q4_cuh_embedded) - 1;
        ee_overlay_active = 0;
        goto compile_src;
      }
#endif
      snprintf(err, err_cap, "cuModuleLoadData failed"); return -1;
    }
    if (cache_path[0]) {
      char tmp_p[4128];
      snprintf(tmp_p, sizeof tmp_p, "%s.tmp.%ld", cache_path, (long)getpid());
      int fd = open(tmp_p, O_WRONLY | O_CREAT | O_TRUNC, 0600);
      if (fd >= 0) {
        ssize_t w1 = write(fd, &h, 8);
        ssize_t w2 = write(fd, bin, bin_sz);
        close(fd);
        if (w1 == 8 && w2 == (ssize_t)bin_sz) {
#ifdef _WIN32
          unlink(cache_path);
#endif
          rename(tmp_p, cache_path);
        }
        else unlink(tmp_p);
      }
    }
    free(bin);
    fprintf(stderr, "qwen4: NVRTC compiled sm_%d%d (%s) in %.0f ms\n",
      qc->sm_maj, qc->sm_min, use_cubin ? "cubin" : "ptx", q4_now_ms() - t0);
  }
  }

load_fns:
  {
    struct { CUfunction* fn; const char* name; } syms[] = {
      { &qc->fn_embed_hc_init,        "q4_embed_hc_init" },
      { &qc->fn_quantize_q8_1,        "q4_quantize_q8_1" },
      { &qc->fn_linear,               "q4_linear" },
      { &qc->fn_linear_q8,            "q4_linear_q8" },
      { &qc->fn_bf16_to_q8_0,         "q4_bf16_to_q8_0" },
      { &qc->fn_grouped_rmsnorm,      "q4_grouped_rmsnorm" },
      { &qc->fn_hc_scale_silu_split,  "q4_hc_scale_silu_split" },
      { &qc->fn_hc_pre_mix,           "q4_hc_pre_mix" },
      { &qc->fn_hc_combine,           "q4_hc_combine" },
      { &qc->fn_ple_gate_value,       "q4_ple_gate_value" },
      { &qc->fn_ple_conv1d_add,       "q4_ple_conv1d_add" },
      { &qc->fn_gdn_conv_silu,        "q4_gdn_conv_silu" },
      { &qc->fn_gdn_prep_beta_decay,  "q4_gdn_prep_beta_decay" },
      { &qc->fn_gdn_l2_norm_qk,       "q4_gdn_l2_norm_qk" },
      { &qc->fn_gdn_recurrence,       "q4_gdn_recurrence" },
      { &qc->fn_gdn_gated_rmsnorm,    "q4_gdn_gated_rmsnorm" },
      { &qc->fn_qsa_qkg_norm_rope_kv, "q4_qsa_qkg_norm_rope_kv" },
      { &qc->fn_idx_store_raw,        "q4_idx_store_raw" },
      { &qc->fn_idx_pool_blocks,      "q4_idx_pool_blocks" },
      { &qc->fn_idx_q_norm_rope,      "q4_idx_q_norm_rope" },
      { &qc->fn_idx_score_topk,       "q4_idx_score_topk" },
      { &qc->fn_qsa_flash_attn,       "q4_qsa_flash_attn" },
      { &qc->fn_moe_router_topk8,     "q4_moe_router_topk8" },
      { &qc->fn_moe_gu_silu,          "q4_moe_gu_silu" },
      { &qc->fn_moe_dn_reduce,        "q4_moe_dn_reduce" },
      { &qc->fn_silu_mul,             "q4_silu_mul" },
      { &qc->fn_shexp_gate_add,       "q4_shexp_gate_add" },
      { &qc->fn_mtp_prep_eh,          "q4_mtp_prep_eh" },
      { &qc->fn_argmax,               "q4_argmax" },
    };
    for (size_t i = 0; i < sizeof(syms) / sizeof(syms[0]); i++) {
      if (cuModuleGetFunction(syms[i].fn, qc->mod, syms[i].name) != CUDA_SUCCESS) {
#ifndef LLB_Q4_DEV_EXTERNAL_CUH
        if (ee_overlay_active) {
          fprintf(stderr, "[ee-qwen4-cuda] missing kernel '%s' in EE overlay -> fail-closed stock .cuh fallback\n",
                  syms[i].name);
          cuModuleUnload(qc->mod);
          qc->mod = NULL;
          src = q4_cuh_embedded;
          src_len = sizeof(q4_cuh_embedded) - 1;
          ee_overlay_active = 0;
          goto compile_src;
        }
#endif
        snprintf(err, err_cap, "missing qwen4 kernel: %s", syms[i].name);
        return -1;
      }
    }
    // Soft-load Wave-2 Turbo kernels (#30..#45; gracefully NULL if compiled against Wave-1 .cuh)
    struct { CUfunction* fn; const char* name; } w2[] = {
      { &qc->fn_bf16_to_q8_split,     "q4_bf16_to_q8_split" },
      { &qc->fn_hc_down_fused,        "q4_hc_down_fused" },
      { &qc->fn_hc_down_fused_m4,     "q4_hc_down_fused_m4" },
      { &qc->fn_hc_up_pre_mix,        "q4_hc_up_pre_mix" },
      { &qc->fn_linear_tallk,         "q4_linear_tallk" },
      { &qc->fn_linear_m4,            "q4_linear_m4" },
      { &qc->fn_linear_q8_m4,         "q4_linear_q8_m4" },
      { &qc->fn_qsa_flash_splitk,     "q4_qsa_flash_splitk" },
      { &qc->fn_qsa_flash_reduce,     "q4_qsa_flash_reduce" },
      { &qc->fn_moe_gu_silu_q8,       "q4_moe_gu_silu_q8" },
      { &qc->fn_gemm_bf16_hmma,       "q4_gemm_bf16_hmma" },
      { &qc->fn_gemm_bf16_hmma32,     "q4_gemm_bf16_hmma32" },
      { &qc->fn_gemm_q4k_imma,        "q4_gemm_q4k_imma" },
      { &qc->fn_gemm_q6k_imma,        "q4_gemm_q6k_imma" },
      { &qc->fn_gdn_recurrence_ring,  "q4_gdn_recurrence_ring" },
      { &qc->fn_linear_q8_indexed,    "q4_linear_q8_indexed" },
      { &qc->fn_gemm_q8_0_imma,       "q4_gemm_q8_0_imma" },
      { &qc->fn_gemm_q8_split_imma,   "q4_gemm_q8_split_imma" },
      { &qc->fn_gemm_q5k_imma,        "q4_gemm_q5k_imma" },
      { &qc->fn_lru_gpu_lookup,       "q4_lru_gpu_lookup" },
      { &qc->fn_inc_pos,              "q4_inc_pos" },
      { &qc->fn_ple_conv1d_add_dpos,  "q4_ple_conv1d_add_dpos" },
      { &qc->fn_gdn_conv_silu_dpos,   "q4_gdn_conv_silu_dpos" },
      { &qc->fn_qsa_qkg_norm_rope_kv_dpos, "q4_qsa_qkg_norm_rope_kv_dpos" },
      { &qc->fn_idx_store_raw_dpos,   "q4_idx_store_raw_dpos" },
      { &qc->fn_idx_pool_blocks_dpos, "q4_idx_pool_blocks_dpos" },
      { &qc->fn_idx_q_norm_rope_dpos, "q4_idx_q_norm_rope_dpos" },
      { &qc->fn_idx_score_topk_dpos,  "q4_idx_score_topk_dpos" },
      { &qc->fn_qsa_flash_attn_dpos,  "q4_qsa_flash_attn_dpos" },
      { &qc->fn_qsa_flash_splitk_dpos,"q4_qsa_flash_splitk_dpos" },
      { &qc->fn_moe_build_tiles,      "q4_moe_build_tiles" },
      { &qc->fn_moe_gu_silu_imma_grouped, "q4_moe_gu_silu_imma_grouped" },
      { &qc->fn_moe_dn_imma_grouped,  "q4_moe_dn_imma_grouped" },
      { &qc->fn_qsa_flash_prefill_hmma, "q4_qsa_flash_prefill_hmma" },
      { &qc->fn_qsa_flash_gqa8_sparse,  "q4_qsa_flash_gqa8_sparse" },
      { &qc->fn_router_gemm_f32,      "q4_router_gemm_f32" },
      { &qc->fn_router_softmax_topk8, "q4_router_softmax_topk8" },
      { &qc->fn_gdn_conv_silu_prefill,  "q4_gdn_conv_silu_prefill" },
      { &qc->fn_gdn_conv_hist_save,     "q4_gdn_conv_hist_save" },
      { &qc->fn_router_gemv_f32,        "q4_router_gemv_f32" },
      { &qc->fn_hc_combine_norm,        "q4_hc_combine_norm" },
      { &qc->fn_grouped_rmsnorm_q8,     "q4_grouped_rmsnorm_q8" },
      { &qc->fn_hc_down_fused_q8_m5,    "q4_hc_down_fused_q8_m5" },
      { &qc->fn_hc_up_pre_mix_q8_m5,    "q4_hc_up_pre_mix_q8_m5" },
      { &qc->fn_shexp_gu_silu_m5,       "q4_shexp_gu_silu_m5" },
      { &qc->fn_shexp_down_scaled_m5,   "q4_shexp_down_scaled_m5" },
      { &qc->fn_moe_dn_reduce_add,      "q4_moe_dn_reduce_add" },
      { &qc->fn_linear_q8_m5,           "q4_linear_q8_m5" },
      { &qc->fn_gdn_gated_rmsnorm_q8,   "q4_gdn_gated_rmsnorm_q8" },
      { &qc->fn_argmax_part,            "q4_argmax_part" },
      { &qc->fn_argmax_merge,           "q4_argmax_merge" },
      { &qc->fn_hc_down_m1_q8,          "q4_hc_down_m1_q8" },
      { &qc->fn_hc_up_pre_mix_q8_m1,    "q4_hc_up_pre_mix_q8_m1" },
      { &qc->fn_router_topk8_w32,       "q4_router_topk8_w32" },
      { &qc->fn_linear_q8_fast,         "q4_linear_q8_fast" },
      { &qc->fn_linear_q8_m3_q6k,       "q4_linear_q8_m3_q6k" },
      { &qc->fn_linear_q8_m3,           "q4_linear_q8_m3" },
      { &qc->fn_shexp_gu_silu_m1,       "q4_shexp_gu_silu_m1" },
      { &qc->fn_shexp_down_scaled_m1,   "q4_shexp_down_scaled_m1" },
      { &qc->fn_moe_gu_silu_q8_iq4xs,   "q4_moe_gu_silu_q8_iq4xs" },
      { &qc->fn_hc_up_pre_mix_q8_inline,"q4_hc_up_pre_mix_q8_inline" },
      { &qc->fn_gdn_prep_all,           "q4_gdn_prep_all" },
      { &qc->fn_gdn_prep_all_dpos,      "q4_gdn_prep_all_dpos" },
      { &qc->fn_moe_router_shexp_gu,    "q4_moe_router_shexp_gu" },
      { &qc->fn_moe_router_shexp_gu_m5, "q4_moe_router_shexp_gu_m5" },
      { &qc->fn_shexp_dn_router_topk8,  "q4_shexp_dn_router_topk8" },
      { &qc->fn_gdn_qkvz_ba_proj,       "q4_gdn_qkvz_ba_proj" },
      { &qc->fn_qsa_qkv_idx_proj,       "q4_qsa_qkv_idx_proj" },
      { &qc->fn_moe_dedup_m5,           "q4_moe_dedup_m5" },
      { &qc->fn_moe_gu_silu_q8_iq4xs_dedup, "q4_moe_gu_silu_q8_iq4xs_dedup" },
      { &qc->fn_moe_dn_reduce_add_dedup,"q4_moe_dn_reduce_add_dedup" },
      { &qc->fn_hc_up_pre_mix_q8_inline_m5, "q4_hc_up_pre_mix_q8_inline_m5" },
      { &qc->fn_mtp_bak_conv_all,       "q4_mtp_bak_conv_all" },
      { &qc->fn_mtp_rollback_gdn_all,   "q4_mtp_rollback_gdn_all" },
      { &qc->fn_argmax_part2,           "q4_argmax_part2" },
      { &qc->fn_argmax_merge2,          "q4_argmax_merge2" },
      { &qc->fn_repack_iq4xs_to_split,  "q4_repack_iq4xs_to_split" },
      { &qc->fn_gemm_q6k_split_imma,    "q4_gemm_q6k_split_imma" },
      { &qc->fn_hc_super_m1,            "q4_hc_super_m1" },
      { &qc->fn_gdn_qkvz_ba_proj_m1,    "q4_gdn_qkvz_ba_proj_m1" },
      { &qc->fn_qsa_qkv_idx_proj_m1,    "q4_qsa_qkv_idx_proj_m1" },
      { &qc->fn_qsa_flash_gqa8_sparse_hmma, "q4_qsa_flash_gqa8_sparse_hmma" },
      { &qc->fn_router_gemm_tf32,       "q4_router_gemm_tf32" },
      { &qc->fn_gdn_chunk_prep_hmma,    "q4_gdn_chunk_prep_hmma" },
      { &qc->fn_gdn_chunk_scan_hmma,    "q4_gdn_chunk_scan_hmma" },
      { &qc->fn_hc_pre_mix_q8,          "q4_hc_pre_mix_q8" },
      { &qc->fn_mtp_remap_id,           "q4_mtp_remap_id" },
      { &qc->fn_repack_q6k_to_bp3,      "q4_repack_q6k_to_bp3" },
      { &qc->fn_lm_bp3_screen_m1,       "q4_lm_bp3_screen_m1" },
      { &qc->fn_lm_bp3_screen_m,        "q4_lm_bp3_screen_m" },
      { &qc->fn_lm_bp3_tau,             "q4_lm_bp3_tau" },
      { &qc->fn_lm_bp3_refine,          "q4_lm_bp3_refine" },
      { &qc->fn_argmax_merge_256,       "q4_argmax_merge_256" },
      { &qc->fn_lm_bp3_dense,           "q4_lm_bp3_dense" },
      { &qc->fn_linear_q8_indexed_bp3,  "q4_linear_q8_indexed_bp3" },
      { &qc->fn_moe_gu_silu_f32_iq4xs_m1, "q4_moe_gu_silu_f32_iq4xs_m1" },
      { &qc->fn_moe_dn_reduce_add_m1_q4k, "q4_moe_dn_reduce_add_m1_q4k" },
      { &qc->fn_linear_q8_m1_q8split,   "q4_linear_q8_m1_q8split" },
      { &qc->fn_qsa_flash_reduce_q8,    "q4_qsa_flash_reduce_q8" },
      { &qc->fn_linear_q8_m7_q8split,   "q4_linear_q8_m7_q8split" },
      { &qc->fn_linear_q8_m7_q5k,       "q4_linear_q8_m7_q5k" },
      { &qc->fn_linear_q8_m7_q4k,       "q4_linear_q8_m7_q4k" },
      { &qc->fn_linear_q8_m7_q6k,       "q4_linear_q8_m7_q6k" },
      { &qc->fn_gdn_qkvz_ba_proj_m7,    "q4_gdn_qkvz_ba_proj_m7" },
      { &qc->fn_qsa_qkv_idx_proj_m7,    "q4_qsa_qkv_idx_proj_m7" },
      { &qc->fn_moe_router_shexp_gu_m7, "q4_moe_router_shexp_gu_m7" },
      { &qc->fn_moe_dedup_m7,           "q4_moe_dedup_m7" },
      { &qc->fn_moe_gu_silu_q8_iq4xs_dedup_m7, "q4_moe_gu_silu_q8_iq4xs_dedup_m7" },
      { &qc->fn_moe_dn_reduce_add_dedup_m7,    "q4_moe_dn_reduce_add_dedup_m7" },
      { &qc->fn_moe_gu_silu_f32_q5k_m1, "q4_moe_gu_silu_f32_q5k_m1" },
      { &qc->fn_moe_dn_reduce_add_m1_q5k, "q4_moe_dn_reduce_add_m1_q5k" },
      { &qc->fn_linear_bf16_m7,         "q4_linear_bf16_m7" },
      { &qc->fn_hc_down_m7_wb,          "q4_hc_down_m7_wb" },
      { &qc->fn_gdn_qkvz_ba_proj_m7_q5k,"q4_gdn_qkvz_ba_proj_m7_q5k" },
      { &qc->fn_qsa_qkv_idx_proj_m7_q8, "q4_qsa_qkv_idx_proj_m7_q8" },
      { &qc->fn_moe_gu_silu_imma_iq4xs_64, "q4_moe_gu_silu_imma_iq4xs_64" },
      { &qc->fn_moe_dn_imma_q4k_64_det,    "q4_moe_dn_imma_q4k_64_det" },
      { &qc->fn_moe_dn_reduce_slots_shexp, "q4_moe_dn_reduce_slots_shexp" },
      { &qc->fn_moe_build_tiles64,         "q4_moe_build_tiles64" },
      { &qc->fn_gemm_q8_split_imma_32x32,  "q4_gemm_q8_split_imma_32x32" },
      { &qc->fn_gdn_snap_pack_f16,         "q4_gdn_snap_pack_f16" },
      { &qc->fn_gdn_snap_unpack_f16,       "q4_gdn_snap_unpack_f16" },
      { &qc->fn_gdn_snap_pack_q8_0,        "q4_gdn_snap_pack_q8_0" },
      { &qc->fn_gdn_snap_unpack_q8_0,      "q4_gdn_snap_unpack_q8_0" },
    };
    for (size_t i = 0; i < sizeof(w2) / sizeof(w2[0]); i++) {
      *w2[i].fn = NULL;
      cuModuleGetFunction(w2[i].fn, qc->mod, w2[i].name);
    }
    // Request full 100KB SMEM/SM carveout on Ampere+ for high-SMEM TensorCore & BP3 kernels!
    {
      CUfunction hi_smem[] = {
        qc->fn_gemm_q8_split_imma, qc->fn_gemm_q8_split_imma_32x32, qc->fn_gemm_q5k_imma,
        qc->fn_moe_gu_silu_imma_iq4xs_64, qc->fn_moe_dn_imma_q4k_64_det,
        qc->fn_qsa_flash_gqa8_sparse_hmma,
        qc->fn_lm_bp3_screen_m, qc->fn_moe_gu_silu_q8_iq4xs_dedup_m7
      };
      for (size_t i = 0; i < sizeof(hi_smem) / sizeof(hi_smem[0]); i++) {
        if (hi_smem[i]) cuFuncSetAttribute(hi_smem[i], CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, 100);
      }
    }
    // Opt-in only (Verdict Gates v2 drop receipt: 170.2 vs 187.4 tok/s vs CUDA-graphed separate HC kernels!)
    if (qc->fn_hc_super_m1 && (getenv("LLB_Q4_COOP") && atoi(getenv("LLB_Q4_COOP")) != 0)) {
      int coop_attr = 0, sm_cnt = 0, max_blk = 0;
      cuDeviceGetAttribute(&coop_attr, CU_DEVICE_ATTRIBUTE_COOPERATIVE_LAUNCH, qc->dev);
      cuDeviceGetAttribute(&sm_cnt, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, qc->dev);
      if (coop_attr == 1 &&
          cuOccupancyMaxActiveBlocksPerMultiprocessor(&max_blk, qc->fn_hc_super_m1, 1024, 0) == CUDA_SUCCESS &&
          sm_cnt * max_blk >= 65) {
        qc->coop_hc_ok = 1;
      }
    }
    if (getenv("LLB_Q4_HC_M1") && atoi(getenv("LLB_Q4_HC_M1")) != 0) qc->prefer_hc_m1 = 1;
  }
  return 0;
}

// ---- Device Tensor Descriptor -----------------------------------------------
typedef struct {
  CUdeviceptr ptr;
  uint32_t    ty;
  int64_t     K;   // ne[0] (input dim)
  int64_t     N;   // ne[1] (output rows)
  uint64_t    bytes;
} Q4DevMat;

// ---- GPU Dynamic Hot-Expert LRU Cache (O(1) hash + doubly-linked LRU) -------
typedef struct {
  int32_t  key;       // (layer << 16) | expert_id, -1 if empty
  int32_t  prev, next;// doubly linked LRU list (head = MRU, tail = LRU)
  uint32_t pin_epoch; // prevents evicting an expert needed in current batch!
  uint64_t up_off;    // byte offset inside slot for up_ptr
  uint64_t dn_off;    // byte offset inside slot for down_ptr
} Q4LruMeta;

typedef struct {
  CUdeviceptr d_pool;
  size_t      slot_bytes;
  int         n_slots;
  Q4LruMeta*  meta;
  int32_t*    ht_keys;
  int32_t*    ht_vals;
  uint32_t    ht_mask;
  int32_t     head, tail;
  uint32_t    epoch;

  // Bounded pinned host staging ring (<= 64 MB — ZERO host OOM!)
  uint8_t*    h_stage;
  int         n_stage;
  int         stage_cursor;
  CUevent*    stage_ev;

  // Telemetry & LFU-Decay tracking (#14/#33: score = score * 0.995 + 1.0, -18.7% cold misses at B=4!)
  float*      score;        // [Q4_MAX_LAYERS * 256] decayed frequency score (O(1) lazy decay!)
  float       decay_inv;    // 1.0 / (0.995^steps), rescaled periodically
  uint32_t*   last_use;     // [n_slots] timestamp
  uint64_t    touch_count;
  int         use_lfu;      // 1 = LFU_Decay (default), 0 = pure LRU
  uint64_t    hits;
  uint64_t    misses;
  uint64_t    pcie_bytes;

  // Wave-3 Zero-Sync 1-Warp GPU LRU Hit Fast-Path mirror (#47/#53: skips HtoD+copy_stream on 84% of layers!)
  CUdeviceptr d_layer_slot; // [Q4_MAX_LAYERS * 256] int32 -> lru slot or -1
  CUdeviceptr d_slot_ptrs;  // [n_slots] Q4ExpPtr
  int32_t*    h_layer_slot; // pinned host mirror
  Q4ExpPtr*   h_slot_ptrs;  // pinned host mirror
  int32_t*    h_miss_flag;  // host-mapped 4B zero-copy miss flag (CU_MEMHOSTALLOC_DEVICEMAP)
  CUdeviceptr d_miss_flag;
} Q4ExpLruCache;

static inline int q4_lru_init(Q4ExpLruCache* c, size_t slot_bytes, int n_slots, int stage_mb) {
  memset(c, 0, sizeof *c);
  if (n_slots <= 0 || slot_bytes == 0) return 0;
  // Align slot_bytes to 256B
  slot_bytes = (slot_bytes + 255u) & ~255ull;
  c->slot_bytes = slot_bytes;
  c->n_slots = n_slots;
  if (cuMemAlloc(&c->d_pool, (size_t)n_slots * slot_bytes) != CUDA_SUCCESS) return -1;
  c->meta = (Q4LruMeta*)calloc((size_t)n_slots, sizeof(Q4LruMeta));
  uint32_t hsz = 64;
  while (hsz < (uint32_t)n_slots * 4) hsz <<= 1;
  c->ht_mask = hsz - 1;
  c->ht_keys = (int32_t*)malloc((size_t)hsz * 4);
  c->ht_vals = (int32_t*)malloc((size_t)hsz * 4);
  for (uint32_t i = 0; i < hsz; i++) { c->ht_keys[i] = -1; c->ht_vals[i] = -1; }
  for (int i = 0; i < n_slots; i++) {
    c->meta[i].key = -1;
    c->meta[i].prev = i - 1;
    c->meta[i].next = (i + 1 < n_slots) ? i + 1 : -1;
  }
  c->head = 0;
  c->tail = n_slots - 1;
  c->epoch = 1;
  c->score = (float*)calloc((size_t)Q4_MAX_LAYERS * 256u, sizeof(float));
  c->decay_inv = 1.0f;
  c->last_use = (uint32_t*)calloc((size_t)n_slots, sizeof(uint32_t));
  const char* pol = getenv("LLB_Q4_CACHE_POLICY");
  c->use_lfu = (pol && !strcmp(pol, "lru")) ? 0 : 1;

  // Bounded pinned host staging ring (default 64 MB -> ~32 slots)
  size_t s_budget = (size_t)(stage_mb > 0 ? stage_mb : 64) << 20;
  int n_st = (int)(s_budget / slot_bytes);
  if (n_st < 16) n_st = 16;
  if (n_st > 64) n_st = 64;
  c->n_stage = n_st;
  if (cuMemHostAlloc((void**)&c->h_stage, (size_t)n_st * slot_bytes, CU_MEMHOSTALLOC_PORTABLE) != CUDA_SUCCESS) {
    // Fallback smaller staging ring (16 slots = ~28 MB)
    n_st = 16; c->n_stage = n_st;
    if (cuMemHostAlloc((void**)&c->h_stage, (size_t)n_st * slot_bytes, CU_MEMHOSTALLOC_PORTABLE) != CUDA_SUCCESS)
      return -1;
  }
  c->stage_ev = (CUevent*)calloc((size_t)n_st, sizeof(CUevent));
  for (int i = 0; i < n_st; i++) cuEventCreate(&c->stage_ev[i], CU_EVENT_DISABLE_TIMING);

  // Wave-3 GPU LRU lookup mirror (42 KB layer_slot + ~32 KB slot_ptrs + 4 B mapped miss_flag)
  size_t ls_sz = (size_t)Q4_MAX_LAYERS * 256u * 4u;
  size_t sp_sz = (size_t)n_slots * sizeof(Q4ExpPtr);
  if (cuMemAlloc(&c->d_layer_slot, ls_sz) == CUDA_SUCCESS &&
      cuMemAlloc(&c->d_slot_ptrs, sp_sz) == CUDA_SUCCESS &&
      cuMemHostAlloc((void**)&c->h_layer_slot, ls_sz, CU_MEMHOSTALLOC_PORTABLE) == CUDA_SUCCESS &&
      cuMemHostAlloc((void**)&c->h_slot_ptrs, sp_sz, CU_MEMHOSTALLOC_PORTABLE) == CUDA_SUCCESS &&
      cuMemHostAlloc((void**)&c->h_miss_flag, 64, CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP) == CUDA_SUCCESS &&
      cuMemHostGetDevicePointer(&c->d_miss_flag, c->h_miss_flag, 0) == CUDA_SUCCESS) {
    for (size_t i = 0; i < (size_t)Q4_MAX_LAYERS * 256u; i++) c->h_layer_slot[i] = -1;
    memset(c->h_slot_ptrs, 0, sp_sz);
    *c->h_miss_flag = 0;
    cuMemsetD32(c->d_layer_slot, 0xFFFFFFFFu, (size_t)Q4_MAX_LAYERS * 256u);
    cuMemsetD8(c->d_slot_ptrs, 0, sp_sz);
  }
  return 0;
}

static inline void q4_lru_touch(Q4ExpLruCache* c, int32_t s) {
  if (s == c->head) return;
  int32_t p = c->meta[s].prev, n = c->meta[s].next;
  if (p >= 0) c->meta[p].next = n;
  if (n >= 0) c->meta[n].prev = p;
  else c->tail = p;
  c->meta[s].prev = -1;
  c->meta[s].next = c->head;
  if (c->head >= 0) c->meta[c->head].prev = s;
  c->head = s;
  if (c->tail < 0) c->tail = s;
}

static inline int32_t q4_lru_ht_find(const Q4ExpLruCache* c, int32_t key) {
  uint32_t h = ((uint32_t)key * 2654435761u) & c->ht_mask;
  for (;;) {
    int32_t k = c->ht_keys[h];
    if (k == key) return c->ht_vals[h];
    if (k == -1) return -1;
    h = (h + 1) & c->ht_mask;
  }
}

static inline void q4_lru_ht_erase(Q4ExpLruCache* c, int32_t key) {
  uint32_t h = ((uint32_t)key * 2654435761u) & c->ht_mask;
  while (c->ht_keys[h] != -1) {
    if (c->ht_keys[h] == key) {
      // Exact Knuth Algorithm R backshift delete (scans entire probe cluster until empty slot!)
      uint32_t hole = h;
      uint32_t nxt = (hole + 1) & c->ht_mask;
      while (c->ht_keys[nxt] != -1) {
        uint32_t home = ((uint32_t)c->ht_keys[nxt] * 2654435761u) & c->ht_mask;
        int can_move = (hole < nxt) ? (home <= hole || home > nxt) : (home <= hole && home > nxt);
        if (can_move) {
          c->ht_keys[hole] = c->ht_keys[nxt];
          c->ht_vals[hole] = c->ht_vals[nxt];
          hole = nxt;
        }
        nxt = (nxt + 1) & c->ht_mask;
      }
      c->ht_keys[hole] = -1; c->ht_vals[hole] = -1;
      return;
    }
    h = (h + 1) & c->ht_mask;
  }
}

static inline void q4_lru_ht_insert(Q4ExpLruCache* c, int32_t key, int32_t slot) {
  uint32_t h = ((uint32_t)key * 2654435761u) & c->ht_mask;
  while (c->ht_keys[h] != -1) {
    if (c->ht_keys[h] == key) { c->ht_vals[h] = slot; return; }
    h = (h + 1) & c->ht_mask;
  }
  c->ht_keys[h] = key;
  c->ht_vals[h] = slot;
}

static inline int32_t q4_lru_pick_victim(Q4ExpLruCache* c) {
  int32_t s = c->tail;
  if (!c->use_lfu) {
    while (s >= 0 && c->meta[s].pin_epoch == c->epoch) s = c->meta[s].prev;
    if (s < 0) s = c->tail;
    if (c->meta[s].key >= 0) q4_lru_ht_erase(c, c->meta[s].key);
    return s;
  }
  // LFU_Decay: free slot first, else scan tail window (128 LRU candidates) for lowest (score, last_use)
  int32_t best = -1;
  float best_f = 1e38f;
  uint32_t best_t = 0xFFFFFFFFu;
  int scanned = 0;
  while (s >= 0 && scanned < 128) {
    if (c->meta[s].pin_epoch != c->epoch) {
      int32_t k = c->meta[s].key;
      if (k < 0) return s; // empty slot!
      int fi = ((k >> 16) * 256) + (k & 0xFF);
      float f = (fi >= 0 && fi < Q4_MAX_LAYERS * 256) ? c->score[fi] : 0.0f;
      uint32_t t = c->last_use[s];
      if (f < best_f || (f == best_f && t < best_t)) {
        best_f = f; best_t = t; best = s;
        if (f == 0.0f) break;
      }
      scanned++;
    }
    s = c->meta[s].prev;
  }
  if (best < 0) {
    best = c->tail;
    while (best >= 0 && c->meta[best].pin_epoch == c->epoch) best = c->meta[best].prev;
    if (best < 0) best = c->tail;
  }
  if (c->meta[best].key >= 0) q4_lru_ht_erase(c, c->meta[best].key);
  return best;
}

// ---- Per-Layer GPU Weights & Hybrid Expert Backing --------------------------
typedef struct {
  int is_recr;
  int is_ple;

  // HC pre-attn & pre-ffn
  CUdeviceptr hc_attn_norm;   // F32 [8192]
  Q4DevMat    hc_attn_di;     // merged [8192->260] (or NULL if separate)
  Q4DevMat    hc_attn_down;   // separate fallback [8192->256]
  Q4DevMat    hc_attn_inject; // separate fallback [8192->4]
  Q4DevMat    hc_attn_up;     // [256->8192]

  CUdeviceptr hc_ffn_norm;    // F32 [8192]
  Q4DevMat    hc_ffn_di;
  Q4DevMat    hc_ffn_down;
  Q4DevMat    hc_ffn_inject;
  Q4DevMat    hc_ffn_up;

  // PLE (layer 1 only)
  Q4DevMat    ple_key;        // [2048->8192]
  Q4DevMat    ple_value;      // [2048->2048]
  CUdeviceptr ple_norm_key;   // F32 [8192]
  CUdeviceptr ple_norm_query; // F32 [8192]
  CUdeviceptr ple_norm_conv;  // F32 [8192]
  CUdeviceptr ple_conv1d;     // F32 [4, 8192] (upcast from BF16 on load!)

  // GDN (30 linear layers)
  Q4DevMat    wqkv_z;         // merged [2048->12288]
  Q4DevMat    wqkv;           // fallback [2048->8192]
  Q4DevMat    wgate;          // fallback [2048->4096]
  Q4DevMat    ssm_ba;         // merged [2048->64]
  Q4DevMat    ssm_beta;       // fallback [2048->32]
  Q4DevMat    ssm_alpha;      // fallback [2048->32]
  CUdeviceptr ssm_conv1d;     // F32 [4, 8192]
  CUdeviceptr ssm_dt;         // F32 [32]
  CUdeviceptr ssm_a;          // F32 [32]
  CUdeviceptr ssm_norm;       // F32 [128]
  Q4DevMat    ssm_out;        // [4096->2048]

  // QSA (10 full-attn layers + MTP blk.40)
  Q4DevMat    wq;             // [2048->8192] ([q|gate] interleaved per head)
  Q4DevMat    wk;             // [2048->512]
  Q4DevMat    wv;             // [2048->512]
  Q4DevMat    wo;             // [4096->2048]
  CUdeviceptr attn_q_norm;    // F32 [256]
  CUdeviceptr attn_k_norm;    // F32 [256]
  Q4DevMat    idx_q_proj;     // [2048->512]
  Q4DevMat    idx_k_proj;     // [2048->128]
  CUdeviceptr idx_q_norm;     // F32 [128]
  CUdeviceptr idx_k_norm;     // F32 [128]

  // MoE Router + Shared Expert (always in VRAM)
  CUdeviceptr router_w;       // F32 [256, 2048]
  CUdeviceptr shexp_gate_inp; // F32 [2048]
  Q4DevMat    shexp_gate;     // [2048->512]
  Q4DevMat    shexp_up;       // [2048->512]
  Q4DevMat    shexp_down;     // [512->2048]

  // Routed Experts (Resident in VRAM OR Overflow backed by mmap/pread + GPU LRU Cache!)
  int         exps_resident;
  uint32_t    gate_ty, up_ty, down_ty;
  uint64_t    exp_gate_bytes, exp_up_bytes, exp_down_bytes;
  CUdeviceptr d_gate_exps, d_up_exps, d_down_exps; // resident bulk buffers
  CUdeviceptr d_exp_tab;      // Q4ExpPtr[256] (for resident layers!)
  // Overflow file backing (zero locked host RAM!)
  int         gate_fd, up_fd, down_fd;
  uint64_t    gate_off, up_off, down_off;
  const uint8_t* gate_mm;
  const uint8_t* up_mm;
  const uint8_t* down_mm;

  // MTP NextN extra weights (layer == n_layer only)
  Q4DevMat    nextn_eh_proj;      // [4096->2048]
  CUdeviceptr nextn_enorm;        // F32 [2048]
  CUdeviceptr nextn_hnorm;        // F32 [8192]
  CUdeviceptr nextn_hc_head_norm; // F32 [8192]
  Q4DevMat    nextn_hc_head_down; // [8192->256]
  Q4DevMat    nextn_hc_head_up;   // [256->8192]

  // Recurrent / KV State buffers
  CUdeviceptr gdn_S;          // F32 [32, 128, 128]
  CUdeviceptr gdn_conv_hist;  // F32 [4, 8192]
  CUdeviceptr ple_conv_hist;  // F32 [16, 8192] (layer 1 only)
  CUdeviceptr kv_k, kv_v;     // [kv_cap, 2, 256] in kv_ty (F16 or Q8_0)
  CUdeviceptr idx_raw_cache;  // F32 [kv_cap, 128]
  CUdeviceptr idx_pool_cache; // F32 [kv_cap/4, 128]
} Q4LayerDev;

// ---- Runtime Configuration Options ------------------------------------------
typedef struct {
  int ctx_cap;         // KV cache capacity (default 8192)
  int exact_mode;      // 1 = strict --exact (FP32 act, BF16 HC, F16 KV, no fast_math)
  int fast_hc_q8;      // 1 = quantize BF16 hc_* weights to Q8_0 on load (--fast-hc)
  int use_dp4a_q8;     // 1 = use Q8_1 DP4A path on Q4_K/Q6_K/Q8_0 (default 1 in --fast, 0 in --exact)
  int kv_q8;           // 1 = Q8_0 KV cache, 0 = F16 KV cache
  int no_ple;          // 1 = disable PLE/Engram (ablation test)
  int vram_mb;         // 0 = auto from live cuMemGetInfo() - reserve
  int resident_layers; // -1 = auto
  int lru_mb;          // -1 = auto (~2560 MB when overflow exists)
  int ple_cache_mb;    // host RAM PLE LRU cache MB (default 64)
  int mtp_k;           // MTP draft length (0 = off, 1..4)
  float mtp_conf;      // Confidence-gated Auto-K logit margin threshold (0 = off)
  float mtp_margin;    // Wave-7B opt-in soft-margin MTP accept (1.0 = exact lossless greedy, e.g. 0.40)
  int moe_k;           // Wave-7A opt-in active MoE experts (0 = exact model default 8, e.g. 6)
  int dump_trace;      // 1 = print layer-by-layer L2 norms & samples
} Q4RunOpts;

// ---- Full-VRAM M=1 CUDA Graph Position-Patch Descriptor ---------------------
typedef struct {
  CUgraphNode             node;
  CUDA_KERNEL_NODE_PARAMS kp;
  void*                   arg_ptrs[20];
  uint8_t                 arg_vals[20][8];
  int                     kind; // 1=ple_conv, 2=gdn_conv, 3=qsa_qkg, 4=idx_raw, 5=idx_pool, 6=qsa_attn
} Q4GraphPosNode;

// ---- Persistent 12-Thread Expert + PLE pread Pool (ZERO per-layer pthread_create!) ----
#define Q4_PREAD_WORKERS 11
typedef struct {
  pthread_t         th[Q4_PREAD_WORKERS];
  pthread_mutex_t   mu;
  pthread_cond_t    cv_work;
  pthread_cond_t    cv_done;
  int               started;
  int               shutdown;
  uint64_t          gen;
  int               active_workers;
  // Persistent 4-Thread Expert + PLE pread Pool (ZERO per-layer pthread_create!)
  const Q4LayerDev* L;
  const int32_t*    miss_eids;
  uint8_t**         dst_ptrs;
  int               n_miss;
  int               n_thr;
  int               mode; // 0 = overflow experts, 1 = parallel PLE misses
  Q4PleTable*       ple;
  const int32_t*    ple_rids;
  uint8_t*          ple_raw_buf;
  float**           ple_dsts;
} Q4PreadPool;

typedef struct {
  Q4PreadPool* pool;
  int          tid;
} Q4PreadPoolArg;

// ---- Main Qwen4 GPU Runtime Struct ------------------------------------------
#define Q4_M_MAX        1024
#define Q4_LOGITS_MAX   8
#define Q4_MTP_MAX_K    6

typedef struct {
  Q4ModelMeta   meta;
  Q4Cuda        qc;
  Q4RunOpts     opts;
  int           kv_ty;

  // Read-only mmap of GGUF files (MAP_SHARED + MADV_RANDOM, zero RSS lock!)
  void*         file_mm[Q4_MAX_FILES];
  size_t        file_mm_sz[Q4_MAX_FILES];

  // Global weights (always in VRAM)
  Q4DevMat      tok_embd;
  Q4DevMat      output_w;
  CUdeviceptr   out_hc_norm;
  Q4DevMat      out_hc_down;
  Q4DevMat      out_hc_up;

  Q4LayerDev    layers[Q4_MAX_LAYERS]; // 0..n_layer-1 trunk, n_layer = optional MTP
  int           n_resident_layers;
  int           n_overflow_layers;
  Q4ExpLruCache exp_lru;

  // Sequence state
  int           pos;
  int           mtp_pos;
  int32_t       ple_prev_hist[Q4_MAX_PLE_NGRAM];

  // Activation scratch (all in VRAM)
  CUdeviceptr   d_ids;
  CUdeviceptr   d_res_hc, d_xn, d_hc_lo_inj, d_hc_lo_silu, d_hc_inj, d_hc_gate, d_cur;
  CUdeviceptr   d_x_q8;
  CUdeviceptr   d_ple_emb, d_ple_key, d_ple_val, d_ple_gated, d_ple_normed;
  CUdeviceptr   d_qkvz, d_gdn_ba, d_gdn_beta, d_gdn_decay, d_gdn_conv, d_gdn_out, d_gdn_normed;
  CUdeviceptr   d_qsa_k, d_qsa_v, d_idx_k_raw, d_idx_q, d_idx_scores, d_idx_top_blocks;
  CUdeviceptr   d_fa_part_o, d_fa_part_ml; // Split-K FlashDecoding scratch (M<=8, split_k=32 -> 4.03 MB!)
  CUdeviceptr   d_block_out;
  CUdeviceptr   d_top_ids, d_top_w, d_moe_act, d_moe_act_q8;
  CUdeviceptr   d_sh_g, d_sh_u, d_sh_act, d_sh_out;
  CUdeviceptr   d_active_exp;
  CUdeviceptr   d_logits, d_argmax_id, d_argmax_val;
  CUdeviceptr   d_h_nextn, d_mtp_tok_emb, d_eh_cat;

  // Pinned host tiny scratch (<= 2 MB total) for PLE emb, router top_ids, active_exp, argmax
  float*        h_ple_emb;
  int32_t*      h_top_ids;
  Q4ExpPtr*     h_active_exp;
  CUevent       ev_ple;
  CUevent       ev_exp;
  CUevent       ev_router;

  // MTP rollback snapshots (allocated ONLY if has_mtp && mtp_k > 0)
  int           mtp_ready;
  int           use_gdn_ring;                   // 1 = zero-copy B-slot S_ring (eliminates 60 MB backup + replay!)
  int           gdn_ring_slots;
  CUdeviceptr   d_gdn_S_ring[Q4_MAX_LAYERS];    // [gdn_ring_slots, 32, 128, 128]
  CUdeviceptr   d_gdn_S_bak[Q4_MAX_LAYERS];
  CUdeviceptr   d_gdn_conv_bak[Q4_MAX_LAYERS];
  CUdeviceptr   d_gdn_qkv_sav[Q4_MAX_LAYERS];   // [B, 8192] raw qkv for conv_hist replay
  CUdeviceptr   d_gdn_cout_sav[Q4_MAX_LAYERS];  // [B, 8192] l2-normed conv_out for recurrence replay
  CUdeviceptr   d_gdn_dec_sav[Q4_MAX_LAYERS];   // [B, 32]
  CUdeviceptr   d_gdn_bet_sav[Q4_MAX_LAYERS];   // [B, 32]
  CUdeviceptr   d_ple_conv_bak;                 // [16, 8192]
  CUdeviceptr   d_ple_normed_sav;               // [B, 8192]
  CUdeviceptr   d_mtp_h_cur;                    // [1, 8192]
  CUdeviceptr   d_mtp_h_prev_last;              // [1, 8192] saved across prefill chunks
  // Zero-VRAM Top-41K Indexed MTP Draft LM Head (+1024 dynamic prompt slots -> 0.16 MB VRAM, 696 GB/s!)
  CUdeviceptr   d_mtp_draft_ids;                // [mtp_draft_cap] int32 row IDs into shared output_w!
  int32_t*      h_mtp_draft_ids;                // [mtp_draft_cap] row -> vocab_id
  uint8_t*      h_mtp_draft_bm;                 // [n_vocab] membership bitmask for O(1) dynamic prompt append
  int           mtp_draft_base_n;               // base 40960
  int           mtp_draft_n;                    // current active rows (base + prompt extra)
  int           mtp_draft_cap;                  // base + 1024
  uint64_t      mtp_drafted, mtp_accepted, mtp_steps;
  double        mtp_draft_ms, mtp_verify_ms;
  FILE*         router_dump_fp;
  int32_t       router_dump_step;

  // Wave-3 Zero-Param-Update d_pos CUDA Graphs (M=1 decode & M=2..5 MTP verify; bucket 0: pos<256, 1: 256..2047!)
  int            graph_disabled;
  int            in_graph_capture;
  int            use_dpos_graph;
  CUdeviceptr    d_pos;
  CUgraph        g_m1[3];
  CUgraphExec    ge_m1[3];
  int            g_m1_ok[3];
  CUgraph        g_ver[Q4_MTP_MAX_K + 2][3];
  CUgraphExec    ge_ver[Q4_MTP_MAX_K + 2][3];
  int            g_ver_ok[Q4_MTP_MAX_K + 2][3];
  int            graph_captured;
  CUgraph        m1_graph;
  CUgraphExec    m1_exec;
  Q4GraphPosNode m1_pos_nodes[96];
  int            n_m1_pos_nodes;
  int            g_pos0, g_bfirst, g_nblks;
  Q4PreadPool    pread_pool;
  Q4PreadPoolArg pread_args[Q4_PREAD_WORKERS];
  // Wave-4 Expert-Grouped Batched MoE Prefill Scratch
  int            m_max;
  CUdeviceptr    d_moe_tile_eid;
  CUdeviceptr    d_moe_tile_meta;
  CUdeviceptr    d_moe_tile_items;
  CUdeviceptr    d_moe_n_tiles;
  CUdeviceptr    d_moe_dn_slots; // Wave-10 deterministic non-atomic per-slot FP32 buffer [MMAX, ku, D]
  // Wave-5 Decode Scratch (< 90 KB total) + MTP Draft d_pos CUDA Graph
  CUdeviceptr    d_xn_q8;
  CUdeviceptr    d_shexp_scale;
  CUdeviceptr    d_argmax_pv;
  CUdeviceptr    d_argmax_pi;
  CUgraph        g_mtp[3];
  CUgraphExec    ge_mtp[3];
  int            g_mtp_ok[3];
  int            g_mtp_vuse[3];
  // Wave-6A MTP Dedup + 1-Kernel GDN Rollback + Graphed KV-Only Prefill + Auto-K Scratch
  CUdeviceptr    d_dedup_eid;
  CUdeviceptr    d_dedup_cnt;
  CUdeviceptr    d_dedup_slots;
  CUdeviceptr    d_dedup_n;
  CUdeviceptr    d_argmax_pv2;
  CUdeviceptr    d_gdn_rb;
  int            n_gdn_layers;
  CUgraph        g_mtp_kv[Q4_MTP_MAX_K + 1];
  CUgraphExec    ge_mtp_kv[Q4_MTP_MAX_K + 1];
  int            g_mtp_kv_ok[Q4_MTP_MAX_K + 1];
  // Wave-6B/6C Cooperative Barrier, C=32 WY GDN Prefill Scratch, & Zero-Sync GPU MTP Batch IDs
  CUdeviceptr    d_coop_bar;
  CUdeviceptr    d_gdn_wy_w, d_gdn_wy_u0, d_gdn_wy_qdec, d_gdn_wy_kend, d_gdn_wy_p, d_gdn_wy_gend;
  CUdeviceptr    d_mtp_batch;
  // Wave-7 Q6_K_BP3 Exact 3+3 Bit-Plane Screened LM Head (Plane H in output_w.ptr, Plane L + erow here!)
  CUdeviceptr    d_lm_bp3_lo, d_lm_bp3_erow, d_lm_tau, d_lm_tau_val, d_lm_tau_id;
} Q4Runtime;

// ---- Helper: upload tensor to VRAM (with optional BF16->F32 upcast or BF16->Q8_0 quant) ----
static inline int q4_upload_mat(Q4Runtime* rt, const char* name, Q4DevMat* out, int allow_q8_hc, int required, char* err, size_t err_cap) {
  memset(out, 0, sizeof *out);
  const Q4GgufTensor* t = q4_find_tensor(&rt->meta, name);
  if (!t) {
    if (required) { snprintf(err, err_cap, "missing required tensor %s", name); return -1; }
    return 0;
  }
  void* tmp = malloc((size_t)t->bytes);
  if (!tmp || q4_read_tensor(&rt->meta, t, tmp) != 0) {
    free(tmp); snprintf(err, err_cap, "failed reading tensor %s", name); return -1;
  }
  // Lossless bit-exact repacks:
  //  1) Q8_0 (34 B/32) -> Q8_SPLIT (16B-aligned LDG.E.EF.128!)
  //  2) Q6_K (210 B/256) -> Q6_K_SPLIT (ql|qh|sc|align16(d), 16B-aligned, 0 al4/al2 branches!)
  uint32_t out_ty = t->ty;
  size_t out_bytes = (size_t)t->bytes;
  if (t->ty == Q4_TY_Q8_0 && t->nd == 2 && (t->ne[0] % 32) == 0 && strcmp(name, "token_embd.weight") != 0) {
    int64_t K_r = (int64_t)t->ne[0], N_r = (int64_t)t->ne[1], nb = K_r / 32;
    size_t rb = (size_t)nb * 34u;
    uint8_t* rep = (uint8_t*)malloc((size_t)t->bytes);
    if (rep) {
      const uint8_t* src = (const uint8_t*)tmp;
      for (int64_t r = 0; r < N_r; r++) {
        const uint8_t* srow = src + (size_t)r * rb;
        uint8_t* drow = rep + (size_t)r * rb;
        uint16_t* dsc = (uint16_t*)(drow + K_r);
        for (int64_t b = 0; b < nb; b++) {
          memcpy(&dsc[b], srow + (size_t)b * 34u, 2);
          memcpy(drow + (size_t)b * 32u, srow + (size_t)b * 34u + 2u, 32);
        }
      }
      free(tmp);
      tmp = rep;
      out_ty = Q4_TY_Q8_SPLIT;
    }
  } else if (!rt->opts.exact_mode && t->ty == Q4_TY_Q6_K && t->nd == 2 && (t->ne[0] % 256) == 0 &&
             strcmp(name, "token_embd.weight") != 0 &&
             !(strcmp(name, "output.weight") == 0 && t->ne[0] == 2048 && t->ne[1] >= 32768 &&
               rt->qc.fn_repack_q6k_to_bp3 && !(getenv("LLB_Q4_NO_BP3") && atoi(getenv("LLB_Q4_NO_BP3")) != 0)) &&
             !(getenv("LLB_Q4_NO_REPACK") && atoi(getenv("LLB_Q4_NO_REPACK")) != 0)) {
    int64_t K_r = (int64_t)t->ne[0], N_r = (int64_t)t->ne[1], nsb = K_r / 256;
    size_t src_rb = (size_t)nsb * 210u;
    size_t dst_rb = (size_t)nsb * 208u + (((size_t)nsb * 2u + 15u) & ~15u);
    size_t new_bytes = (size_t)N_r * dst_rb;
    uint8_t* rep = (uint8_t*)calloc(1, new_bytes);
    if (rep) {
      const uint8_t* src = (const uint8_t*)tmp;
      for (int64_t r = 0; r < N_r; r++) {
        const uint8_t* srow = src + (size_t)r * src_rb;
        uint8_t* drow = rep + (size_t)r * dst_rb;
        uint8_t* d_ql = drow;
        uint8_t* d_qh = drow + (size_t)nsb * 128u;
        uint8_t* d_sc = drow + (size_t)nsb * 192u;
        uint16_t* d_d = (uint16_t*)(drow + (size_t)nsb * 208u);
        for (int64_t sb = 0; sb < nsb; sb++) {
          const uint8_t* B = srow + (size_t)sb * 210u;
          memcpy(d_ql + (size_t)sb * 128u, B,       128);
          memcpy(d_qh + (size_t)sb * 64u,  B + 128, 64);
          memcpy(d_sc + (size_t)sb * 16u,  B + 192, 16);
          memcpy(&d_d[sb],                 B + 208, 2);
        }
      }
      free(tmp);
      tmp = rep;
      out_ty = Q4_TY_Q6_K_SPLIT;
      out_bytes = new_bytes;
    }
  }
  CUdeviceptr dp = 0;
  if (cuMemAlloc(&dp, out_bytes) != CUDA_SUCCESS || cuMemcpyHtoD(dp, tmp, out_bytes) != CUDA_SUCCESS) {
    free(tmp); if (dp) cuMemFree(dp);
    snprintf(err, err_cap, "VRAM OOM uploading %s (%.1f MB)", name, out_bytes / 1048576.0);
    return -1;
  }
  free(tmp);
  out->ptr = dp;
  out->ty = out_ty;
  out->K = (int64_t)t->ne[0];
  out->N = (t->nd >= 2) ? (int64_t)t->ne[1] : 1;
  out->bytes = (uint64_t)out_bytes;

  // Optional Class-3 fast tier: on-load GPU BF16 -> 16B-aligned Split-Plane Q8_0 (or Q8_0) for hc_*!
  if (allow_q8_hc && rt->opts.fast_hc_q8 && t->ty == Q4_TY_BF16 && (out->K % 32) == 0) {
    size_t q8_bytes = (size_t)out->N * (size_t)(out->K / 32) * 34u;
    CUdeviceptr dq8 = 0;
    if (cuMemAlloc(&dq8, q8_bytes) == CUDA_SUCCESS) {
      int n_a = (int)out->N, k_a = (int)out->K;
      void* args[] = { &dp, &dq8, &n_a, &k_a };
      if (rt->qc.fn_bf16_to_q8_split) {
        cuLaunchKernel(rt->qc.fn_bf16_to_q8_split, (unsigned)(k_a / 32), (unsigned)n_a, 1, 32, 1, 1, 0, rt->qc.stream, args, NULL);
        out->ty = Q4_TY_Q8_SPLIT;
      } else {
        cuLaunchKernel(rt->qc.fn_bf16_to_q8_0, (unsigned)(k_a / 32), (unsigned)n_a, 1, 32, 1, 1, 0, rt->qc.stream, args, NULL);
        out->ty = Q4_TY_Q8_0;
      }
      cuStreamSynchronize(rt->qc.stream);
      cuMemFree(dp);
      out->ptr = dq8;
      out->bytes = q8_bytes;
    }
  }
  return 0;
}

static inline int q4_upload_f32_vec(Q4Runtime* rt, const char* name, CUdeviceptr* out, int required, char* err, size_t err_cap) {
  *out = 0;
  const Q4GgufTensor* t = q4_find_tensor(&rt->meta, name);
  if (!t) {
    if (required) { snprintf(err, err_cap, "missing required vector %s", name); return -1; }
    return 0;
  }
  uint64_t nel = 1;
  for (uint32_t d = 0; d < t->nd; d++) nel *= t->ne[d];
  void* raw = malloc((size_t)t->bytes);
  if (!raw || q4_read_tensor(&rt->meta, t, raw) != 0) {
    free(raw); snprintf(err, err_cap, "failed reading vector %s", name); return -1;
  }
  float* fbuf = NULL;
  if (t->ty == Q4_TY_F32) {
    fbuf = (float*)raw;
  } else if (t->ty == Q4_TY_BF16) {
    fbuf = (float*)malloc((size_t)nel * 4);
    if (!fbuf) { free(raw); snprintf(err, err_cap, "OOM converting vector %s", name); return -1; }
    const uint16_t* b = (const uint16_t*)raw;
    for (uint64_t i = 0; i < nel; i++) fbuf[i] = q4_bf16_to_f32(b[i]);
    free(raw);
  } else if (t->ty == Q4_TY_F16) {
    fbuf = (float*)malloc((size_t)nel * 4);
    if (!fbuf) { free(raw); snprintf(err, err_cap, "OOM converting vector %s", name); return -1; }
    const uint16_t* h = (const uint16_t*)raw;
    for (uint64_t i = 0; i < nel; i++) fbuf[i] = q4_fp16_to_f32(h[i]);
    free(raw);
  } else {
    free(raw); snprintf(err, err_cap, "unsupported vector dtype %u for %s", t->ty, name); return -1;
  }
  CUdeviceptr dp = q4_dalloc((size_t)nel * 4);
  if (!dp || cuMemcpyHtoD(dp, fbuf, (size_t)nel * 4) != CUDA_SUCCESS) {
    free(fbuf); if (dp) cuMemFree(dp);
    snprintf(err, err_cap, "VRAM OOM uploading vector %s", name); return -1;
  }
  free(fbuf);
  *out = dp;
  return 0;
}

// ---- Load Model + Optimal Q6_K-First Hybrid VRAM Placement ------------------
static inline int q4_rt_load(Q4Runtime* rt, const char* gguf_path, const char* ple_path,
                             const char* mtp_path, const Q4RunOpts* opts, char* err, size_t err_cap) {
  memset(rt, 0, sizeof *rt);
  rt->opts = *opts;
  if (rt->opts.ctx_cap <= 0) rt->opts.ctx_cap = 8192;
  if (rt->opts.ple_cache_mb <= 0) rt->opts.ple_cache_mb = 64;
  if (rt->opts.exact_mode) {
    rt->opts.fast_hc_q8 = 0;
    rt->opts.kv_q8 = 0;
  }
  rt->kv_ty = rt->opts.kv_q8 ? Q4_TY_Q8_0 : Q4_TY_F16;

  if (q4_model_open(&rt->meta, gguf_path, ple_path, mtp_path, rt->opts.ple_cache_mb, err, err_cap) != 0)
    return -1;
  rt->meta.ple.disabled = rt->opts.no_ple;
  if (q4_cuda_init(&rt->qc, !rt->opts.exact_mode, err, err_cap) != 0)
    return -1;

  // Optional mmap only when LLB_Q4_USE_MMAP=1; default uses direct pread() to avoid MADV_RANDOM 4KB fault storms!
  if (getenv("LLB_Q4_USE_MMAP") && atoi(getenv("LLB_Q4_USE_MMAP")) != 0) {
    for (int i = 0; i < rt->meta.n_files; i++) {
      struct stat st;
      if (fstat(rt->meta.fds[i], &st) == 0 && st.st_size > 0) {
        void* mp = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_SHARED, rt->meta.fds[i], 0);
        if (mp && mp != MAP_FAILED) {
          madvise(mp, (size_t)st.st_size, MADV_RANDOM);
          rt->file_mm[i] = mp;
          rt->file_mm_sz[i] = (size_t)st.st_size;
        }
      }
    }
  }

  const Q4HParams* hp = &rt->meta.hp;
  int n_total_layers = hp->n_layer + (rt->meta.has_mtp && rt->opts.mtp_k > 0 ? 1 : 0);
  double t_load0 = q4_now_ms();

  // 1. Upload global embeddings, LM head, final HC head mixer
  if (q4_upload_mat(rt, "token_embd.weight", &rt->tok_embd, 0, 1, err, err_cap) != 0) return -1;
  if (q4_find_tensor(&rt->meta, "output.weight")) {
    if (q4_upload_mat(rt, "output.weight", &rt->output_w, 0, 1, err, err_cap) != 0) return -1;
    // Wave-7 Exact 3+3 Bit-Plane Split for output.weight (Q6_K K=2048 -> 912B Plane H + 768B Plane L, -27MB VRAM!)
    if (!rt->opts.exact_mode && rt->output_w.ty == Q4_TY_Q6_K && rt->output_w.K == 2048 &&
        rt->output_w.N >= 32768 && rt->qc.fn_repack_q6k_to_bp3 &&
        !(getenv("LLB_Q4_NO_REPACK") && atoi(getenv("LLB_Q4_NO_REPACK")) != 0) &&
        !(getenv("LLB_Q4_NO_BP3") && atoi(getenv("LLB_Q4_NO_BP3")) != 0)) {
      int V_lm = (int)rt->output_w.N;
      size_t hi_b = (size_t)V_lm * 912u, lo_b = (size_t)V_lm * 768u, er_b = (size_t)V_lm * 4u;
      CUdeviceptr d_hi = 0, d_lo = 0, d_er = 0;
      if (cuMemAlloc(&d_hi, hi_b) == CUDA_SUCCESS &&
          cuMemAlloc(&d_lo, lo_b) == CUDA_SUCCESS &&
          cuMemAlloc(&d_er, er_b) == CUDA_SUCCESS) {
        void* arp[] = { &rt->output_w.ptr, &d_hi, &d_lo, &d_er, &V_lm };
        cuLaunchKernel(rt->qc.fn_repack_q6k_to_bp3, (unsigned)((V_lm + 3) / 4), 1, 1,
                       128, 1, 1, 0, rt->qc.stream, arp, NULL);
        cuStreamSynchronize(rt->qc.stream);
        cuMemFree(rt->output_w.ptr);
        rt->output_w.ptr = d_hi;
        rt->output_w.ty = Q4_TY_Q6_K_BP3;
        rt->output_w.bytes = hi_b + lo_b + er_b;
        rt->d_lm_bp3_lo = d_lo;
        rt->d_lm_bp3_erow = d_er;
      } else {
        if (d_hi) cuMemFree(d_hi);
        if (d_lo) cuMemFree(d_lo);
        if (d_er) cuMemFree(d_er);
      }
    }
  } else {
    rt->output_w = rt->tok_embd; // tied fallback
  }
  if (q4_upload_f32_vec(rt, "output_hc_norm.weight", &rt->out_hc_norm, 1, err, err_cap) != 0) return -1;
  // Keep final output_hc_* in exact BF16 by default (#14: only 8.4 MB!), overridable via LLB_Q4_FAST_HC_HEAD=1
  int q8_head = (getenv("LLB_Q4_FAST_HC_HEAD") && atoi(getenv("LLB_Q4_FAST_HC_HEAD")) != 0) ? 1 : 0;
  if (q4_upload_mat(rt, "output_hc_down.weight", &rt->out_hc_down, q8_head, 1, err, err_cap) != 0) return -1;
  if (q4_upload_mat(rt, "output_hc_up.weight", &rt->out_hc_up, q8_head, 1, err, err_cap) != 0) return -1;

  // 2. Upload ALL non-expert trunk weights + router + shared experts for all layers (+ MTP blk.40)
  for (int il = 0; il < n_total_layers; il++) {
    Q4LayerDev* L = &rt->layers[il];
    L->is_recr = (il < hp->n_layer) ? hp->is_recr[il] : 0;
    L->is_ple = (il == hp->ple_layer && hp->ple_n_heads > 0);
    L->gate_fd = L->up_fd = L->down_fd = -1;
    char nm[96];

    // HC attn & ffn
    snprintf(nm, sizeof nm, "blk.%d.hc_attn_norm.weight", il); if (q4_upload_f32_vec(rt, nm, &L->hc_attn_norm, 1, err, err_cap)) return -1;
    snprintf(nm, sizeof nm, "blk.%d.hc_attn_down_inject.weight", il); q4_upload_mat(rt, nm, &L->hc_attn_di, 1, 0, err, err_cap);
    if (!L->hc_attn_di.ptr) {
      snprintf(nm, sizeof nm, "blk.%d.hc_attn_down.weight", il); if (q4_upload_mat(rt, nm, &L->hc_attn_down, 1, 1, err, err_cap)) return -1;
      snprintf(nm, sizeof nm, "blk.%d.hc_attn_inject.weight", il); if (q4_upload_mat(rt, nm, &L->hc_attn_inject, 1, 1, err, err_cap)) return -1;
    }
    snprintf(nm, sizeof nm, "blk.%d.hc_attn_up.weight", il); if (q4_upload_mat(rt, nm, &L->hc_attn_up, 1, 1, err, err_cap)) return -1;

    snprintf(nm, sizeof nm, "blk.%d.hc_ffn_norm.weight", il); if (q4_upload_f32_vec(rt, nm, &L->hc_ffn_norm, 1, err, err_cap)) return -1;
    snprintf(nm, sizeof nm, "blk.%d.hc_ffn_down_inject.weight", il); q4_upload_mat(rt, nm, &L->hc_ffn_di, 1, 0, err, err_cap);
    if (!L->hc_ffn_di.ptr) {
      snprintf(nm, sizeof nm, "blk.%d.hc_ffn_down.weight", il); if (q4_upload_mat(rt, nm, &L->hc_ffn_down, 1, 1, err, err_cap)) return -1;
      snprintf(nm, sizeof nm, "blk.%d.hc_ffn_inject.weight", il); if (q4_upload_mat(rt, nm, &L->hc_ffn_inject, 1, 1, err, err_cap)) return -1;
    }
    snprintf(nm, sizeof nm, "blk.%d.hc_ffn_up.weight", il); if (q4_upload_mat(rt, nm, &L->hc_ffn_up, 1, 1, err, err_cap)) return -1;

    if (L->is_ple) {
      snprintf(nm, sizeof nm, "blk.%d.ple_key.weight", il);        if (q4_upload_mat(rt, nm, &L->ple_key, 0, 1, err, err_cap)) return -1;
      snprintf(nm, sizeof nm, "blk.%d.ple_value.weight", il);      if (q4_upload_mat(rt, nm, &L->ple_value, 0, 1, err, err_cap)) return -1;
      snprintf(nm, sizeof nm, "blk.%d.ple_norm_key.weight", il);   if (q4_upload_f32_vec(rt, nm, &L->ple_norm_key, 1, err, err_cap)) return -1;
      snprintf(nm, sizeof nm, "blk.%d.ple_norm_query.weight", il); if (q4_upload_f32_vec(rt, nm, &L->ple_norm_query, 1, err, err_cap)) return -1;
      snprintf(nm, sizeof nm, "blk.%d.ple_norm_conv.weight", il);  if (q4_upload_f32_vec(rt, nm, &L->ple_norm_conv, 1, err, err_cap)) return -1;
      snprintf(nm, sizeof nm, "blk.%d.ple_conv1d.weight", il);     if (q4_upload_f32_vec(rt, nm, &L->ple_conv1d, 1, err, err_cap)) return -1;
    }

    if (L->is_recr) {
      snprintf(nm, sizeof nm, "blk.%d.attn_qkv_gate.weight", il); q4_upload_mat(rt, nm, &L->wqkv_z, 0, 0, err, err_cap);
      if (!L->wqkv_z.ptr) {
        snprintf(nm, sizeof nm, "blk.%d.attn_qkv.weight", il);  if (q4_upload_mat(rt, nm, &L->wqkv, 0, 1, err, err_cap)) return -1;
        snprintf(nm, sizeof nm, "blk.%d.attn_gate.weight", il); if (q4_upload_mat(rt, nm, &L->wgate, 0, 1, err, err_cap)) return -1;
      }
      snprintf(nm, sizeof nm, "blk.%d.ssm_beta_alpha.weight", il); q4_upload_mat(rt, nm, &L->ssm_ba, 0, 0, err, err_cap);
      if (!L->ssm_ba.ptr) { snprintf(nm, sizeof nm, "blk.%d.ssm_ba.weight", il); q4_upload_mat(rt, nm, &L->ssm_ba, 0, 0, err, err_cap); }
      if (!L->ssm_ba.ptr) {
        snprintf(nm, sizeof nm, "blk.%d.ssm_beta.weight", il);  if (q4_upload_mat(rt, nm, &L->ssm_beta, 0, 1, err, err_cap)) return -1;
        snprintf(nm, sizeof nm, "blk.%d.ssm_alpha.weight", il); if (q4_upload_mat(rt, nm, &L->ssm_alpha, 0, 1, err, err_cap)) return -1;
      }
      snprintf(nm, sizeof nm, "blk.%d.ssm_conv1d.weight", il); if (q4_upload_f32_vec(rt, nm, &L->ssm_conv1d, 1, err, err_cap)) return -1;
      snprintf(nm, sizeof nm, "blk.%d.ssm_dt.bias", il);       if (q4_upload_f32_vec(rt, nm, &L->ssm_dt, 1, err, err_cap)) return -1;
      snprintf(nm, sizeof nm, "blk.%d.ssm_a", il);             if (q4_upload_f32_vec(rt, nm, &L->ssm_a, 1, err, err_cap)) return -1;
      snprintf(nm, sizeof nm, "blk.%d.ssm_norm.weight", il);   if (q4_upload_f32_vec(rt, nm, &L->ssm_norm, 1, err, err_cap)) return -1;
      snprintf(nm, sizeof nm, "blk.%d.ssm_out.weight", il);    if (q4_upload_mat(rt, nm, &L->ssm_out, 0, 1, err, err_cap)) return -1;
    } else {
      snprintf(nm, sizeof nm, "blk.%d.attn_q.weight", il);         if (q4_upload_mat(rt, nm, &L->wq, 0, 1, err, err_cap)) return -1;
      snprintf(nm, sizeof nm, "blk.%d.attn_k.weight", il);         if (q4_upload_mat(rt, nm, &L->wk, 0, 1, err, err_cap)) return -1;
      snprintf(nm, sizeof nm, "blk.%d.attn_v.weight", il);         if (q4_upload_mat(rt, nm, &L->wv, 0, 1, err, err_cap)) return -1;
      snprintf(nm, sizeof nm, "blk.%d.attn_output.weight", il);    if (q4_upload_mat(rt, nm, &L->wo, 0, 1, err, err_cap)) return -1;
      snprintf(nm, sizeof nm, "blk.%d.attn_q_norm.weight", il);    if (q4_upload_f32_vec(rt, nm, &L->attn_q_norm, 1, err, err_cap)) return -1;
      snprintf(nm, sizeof nm, "blk.%d.attn_k_norm.weight", il);    if (q4_upload_f32_vec(rt, nm, &L->attn_k_norm, 1, err, err_cap)) return -1;
      snprintf(nm, sizeof nm, "blk.%d.indexer.q_proj.weight", il); if (q4_upload_mat(rt, nm, &L->idx_q_proj, 0, 0, err, err_cap)) return -1;
      snprintf(nm, sizeof nm, "blk.%d.indexer.k_proj.weight", il); if (q4_upload_mat(rt, nm, &L->idx_k_proj, 0, 0, err, err_cap)) return -1;
      snprintf(nm, sizeof nm, "blk.%d.indexer.q_norm.weight", il); if (q4_upload_f32_vec(rt, nm, &L->idx_q_norm, 0, err, err_cap)) return -1;
      snprintf(nm, sizeof nm, "blk.%d.indexer.k_norm.weight", il); if (q4_upload_f32_vec(rt, nm, &L->idx_k_norm, 0, err, err_cap)) return -1;
    }

    // Router + Shared expert
    snprintf(nm, sizeof nm, "blk.%d.ffn_gate_inp.weight", il);       if (q4_upload_f32_vec(rt, nm, &L->router_w, 1, err, err_cap)) return -1;
    snprintf(nm, sizeof nm, "blk.%d.ffn_gate_inp_shexp.weight", il); if (q4_upload_f32_vec(rt, nm, &L->shexp_gate_inp, 1, err, err_cap)) return -1;
    snprintf(nm, sizeof nm, "blk.%d.ffn_gate_shexp.weight", il);     if (q4_upload_mat(rt, nm, &L->shexp_gate, 0, 1, err, err_cap)) return -1;
    snprintf(nm, sizeof nm, "blk.%d.ffn_up_shexp.weight", il);       if (q4_upload_mat(rt, nm, &L->shexp_up, 0, 1, err, err_cap)) return -1;
    snprintf(nm, sizeof nm, "blk.%d.ffn_down_shexp.weight", il);     if (q4_upload_mat(rt, nm, &L->shexp_down, 0, 1, err, err_cap)) return -1;

    // MTP NextN weights
    if (il == hp->n_layer) {
      snprintf(nm, sizeof nm, "blk.%d.nextn.eh_proj.weight", il);      if (q4_upload_mat(rt, nm, &L->nextn_eh_proj, 0, 1, err, err_cap)) return -1;
      snprintf(nm, sizeof nm, "blk.%d.nextn.enorm.weight", il);        if (q4_upload_f32_vec(rt, nm, &L->nextn_enorm, 1, err, err_cap)) return -1;
      snprintf(nm, sizeof nm, "blk.%d.nextn.hnorm.weight", il);        if (q4_upload_f32_vec(rt, nm, &L->nextn_hnorm, 1, err, err_cap)) return -1;
      snprintf(nm, sizeof nm, "blk.%d.nextn.hc_head_norm.weight", il); if (q4_upload_f32_vec(rt, nm, &L->nextn_hc_head_norm, 1, err, err_cap)) return -1;
      snprintf(nm, sizeof nm, "blk.%d.nextn.hc_head_down.weight", il); if (q4_upload_mat(rt, nm, &L->nextn_hc_head_down, 1, 1, err, err_cap)) return -1;
      snprintf(nm, sizeof nm, "blk.%d.nextn.hc_head_up.weight", il);   if (q4_upload_mat(rt, nm, &L->nextn_hc_head_up, 1, 1, err, err_cap)) return -1;
    }
  }

  // 3. Allocate state caches (GDN S + conv, PLE conv, QSA KV + Indexer) + activation scratch BEFORE expert placement!
  int D = hp->n_embd, hc = hp->hc_count, hc_dim = hc * D, hc_lr = hp->hc_low_rank;
  int kv_cap = rt->opts.ctx_cap;
  size_t kv_row_b = (size_t)hp->n_head_kv * (size_t)q4_row_bytes((uint32_t)rt->kv_ty, (uint64_t)hp->head_dim);
  for (int il = 0; il < n_total_layers; il++) {
    Q4LayerDev* L = &rt->layers[il];
    if (L->is_recr) {
      L->gdn_S = q4_dalloc((size_t)hp->ssm_dt_rank * hp->ssm_d_state * hp->ssm_d_state * 4);
      L->gdn_conv_hist = q4_dalloc(4 * (size_t)(hp->ssm_n_group * hp->ssm_d_state * 2 + hp->ssm_d_inner) * 4);
      if (!L->gdn_S || !L->gdn_conv_hist) { snprintf(err, err_cap, "OOM GDN state layer %d", il); return -1; }
    } else {
      L->kv_k = q4_dalloc((size_t)kv_cap * kv_row_b);
      L->kv_v = q4_dalloc((size_t)kv_cap * kv_row_b);
      L->idx_raw_cache = q4_dalloc((size_t)kv_cap * hp->idx_head_dim * 4);
      L->idx_pool_cache = q4_dalloc((size_t)(kv_cap / hp->idx_kpool + 1) * hp->idx_head_dim * 4);
      if (!L->kv_k || !L->kv_v || !L->idx_raw_cache || !L->idx_pool_cache) {
        snprintf(err, err_cap, "OOM QSA KV/Indexer cache layer %d", il); return -1;
      }
    }
    if (L->is_ple) {
      L->ple_conv_hist = q4_dalloc(16 * (size_t)hc_dim * 4);
      if (!L->ple_conv_hist) { snprintf(err, err_cap, "OOM PLE conv hist"); return -1; }
    }
  }

  // Pre-scan total routed expert bytes to pick optimal prefill chunk size (MMAX=512 full-VRAM, 256 hybrid!)
  uint64_t est_exp_bytes = 0;
  for (int il = 0; il < n_total_layers; il++) {
    char ng[96], nu[96], nd[96], ngu[96];
    snprintf(ng, sizeof ng, "blk.%d.ffn_gate_exps.weight", il);
    snprintf(nu, sizeof nu, "blk.%d.ffn_up_exps.weight", il);
    snprintf(nd, sizeof nd, "blk.%d.ffn_down_exps.weight", il);
    snprintf(ngu, sizeof ngu, "blk.%d.ffn_gate_up_exps.weight", il);
    const Q4GgufTensor* tg = q4_find_tensor(&rt->meta, ng);
    const Q4GgufTensor* tu = q4_find_tensor(&rt->meta, nu);
    const Q4GgufTensor* td = q4_find_tensor(&rt->meta, nd);
    const Q4GgufTensor* tgu = q4_find_tensor(&rt->meta, ngu);
    if (tg) est_exp_bytes += tg->bytes;
    if (tu) est_exp_bytes += tu->bytes;
    if (!tg && !tu && tgu) est_exp_bytes += tgu->bytes;
    if (td) est_exp_bytes += td->bytes;
  }
  size_t fv_pre = 0, tv_pre = 0;
  cuMemGetInfo(&fv_pre, &tv_pre);
  int kpool_m = (hp->idx_kpool > 0) ? hp->idx_kpool : 4;
  int max_blks = kv_cap / kpool_m + 1;
  size_t idx_sc_1024 = (size_t)Q4_M_MAX * (size_t)max_blks * 4u;
  size_t idx_sc_512  = 512u * (size_t)max_blks * 4u;
  if (fv_pre > est_exp_bytes + idx_sc_1024 + (1024ull << 20) &&
      (rt->opts.resident_layers < 0 || rt->opts.resident_layers >= n_total_layers)) {
    rt->m_max = Q4_M_MAX; // 1024 -> halves MoE + dense weight reads on pp2048/pp4096 (even with MTP ON!)
  } else if (fv_pre > est_exp_bytes + idx_sc_512 + (700ull << 20) &&
             (rt->opts.resident_layers < 0 || rt->opts.resident_layers >= n_total_layers)) {
    rt->m_max = 512;
  } else {
    rt->m_max = 256;
  }
  int MMAX = rt->m_max;
  rt->d_ids            = q4_dalloc((size_t)MMAX * 4);
  rt->d_pos            = q4_dalloc(16);
  rt->use_dpos_graph   = (rt->qc.fn_ple_conv1d_add_dpos && rt->qc.fn_gdn_conv_silu_dpos &&
                          rt->qc.fn_qsa_qkg_norm_rope_kv_dpos && rt->qc.fn_idx_store_raw_dpos &&
                          rt->qc.fn_idx_pool_blocks_dpos && rt->qc.fn_qsa_flash_attn_dpos &&
                          rt->qc.fn_qsa_flash_splitk_dpos) ? 1 : 0;
  rt->d_res_hc         = q4_dalloc((size_t)MMAX * hc_dim * 4);
  rt->d_xn             = q4_dalloc((size_t)MMAX * hc_dim * 4);
  rt->d_hc_lo_inj      = q4_dalloc((size_t)MMAX * (hc_lr + hc) * 4);
  rt->d_hc_lo_silu     = q4_dalloc((size_t)MMAX * hc_lr * 4);
  rt->d_hc_inj         = q4_dalloc((size_t)MMAX * hc * 4);
  rt->d_hc_gate        = q4_dalloc((size_t)MMAX * hc_dim * 4);
  rt->d_cur            = q4_dalloc((size_t)MMAX * D * 4);
  rt->d_x_q8           = q4_dalloc((size_t)MMAX * 2u * (hc_dim / 32) * sizeof(Q4BlockQ8_1));
  rt->d_ple_emb        = q4_dalloc((size_t)MMAX * D * 4);
  rt->d_ple_key        = q4_dalloc((size_t)MMAX * hc_dim * 4);
  rt->d_ple_val        = q4_dalloc((size_t)MMAX * D * 4);
  rt->d_ple_gated      = q4_dalloc((size_t)MMAX * hc_dim * 4);
  rt->d_ple_normed     = q4_dalloc((size_t)MMAX * hc_dim * 4);
  rt->d_qkvz           = q4_dalloc((size_t)MMAX * 12288 * 4);
  rt->d_gdn_ba         = q4_dalloc((size_t)MMAX * 64 * 4);
  rt->d_gdn_beta       = q4_dalloc((size_t)MMAX * 32 * 4);
  rt->d_gdn_decay      = q4_dalloc((size_t)MMAX * 32 * 4);
  rt->d_gdn_conv       = q4_dalloc((size_t)MMAX * 8192 * 4);
  rt->d_gdn_out        = q4_dalloc((size_t)MMAX * 4096 * 4);
  rt->d_gdn_normed     = q4_dalloc((size_t)MMAX * 4096 * 4);
  rt->d_qsa_k          = q4_dalloc((size_t)MMAX * hp->n_head_kv * hp->head_dim * 4);
  rt->d_qsa_v          = q4_dalloc((size_t)MMAX * hp->n_head_kv * hp->head_dim * 4);
  rt->d_idx_k_raw      = q4_dalloc((size_t)MMAX * hp->idx_head_dim * 4);
  rt->d_idx_q          = q4_dalloc((size_t)MMAX * hp->idx_n_head * hp->idx_head_dim * 4);
  rt->d_idx_scores     = q4_dalloc((size_t)MMAX * max_blks * 4);
  rt->d_idx_top_blocks = q4_dalloc((size_t)MMAX * (hp->idx_top_k / hp->idx_kpool) * 4);
  rt->d_fa_part_o      = q4_dalloc(8u * (size_t)hp->n_head * 32u * (size_t)hp->head_dim * 4u);
  rt->d_fa_part_ml     = q4_dalloc(8u * (size_t)hp->n_head * 32u * 2u * 4u);
  rt->d_block_out      = q4_dalloc((size_t)MMAX * D * 4);
  rt->d_top_ids        = q4_dalloc((size_t)MMAX * hp->n_expert_used * 4);
  rt->d_top_w          = q4_dalloc((size_t)MMAX * hp->n_expert_used * 4);
  rt->d_moe_act        = q4_dalloc((size_t)MMAX * hp->n_expert_used * hp->n_ff_exp * 4);
  rt->d_moe_act_q8     = q4_dalloc((size_t)MMAX * hp->n_expert_used * (hp->n_ff_exp / 32) * sizeof(Q4BlockQ8_1));
  rt->d_sh_g           = q4_dalloc((size_t)MMAX * hp->n_ff_shexp * 4);
  rt->d_sh_u           = q4_dalloc((size_t)MMAX * hp->n_ff_shexp * 4);
  rt->d_sh_act         = q4_dalloc((size_t)MMAX * hp->n_ff_shexp * 4);
  rt->d_sh_out         = q4_dalloc((size_t)MMAX * D * 4);
  rt->d_active_exp     = q4_dalloc((size_t)MMAX * hp->n_expert_used * sizeof(Q4ExpPtr));
  rt->d_logits         = q4_dalloc((size_t)Q4_LOGITS_MAX * hp->n_vocab * 4);
  rt->d_argmax_id      = q4_dalloc((size_t)MMAX * 4);
  rt->d_argmax_val     = q4_dalloc((size_t)MMAX * 4);
  rt->d_h_nextn        = q4_dalloc((size_t)MMAX * hc_dim * 4);
  rt->d_mtp_tok_emb    = q4_dalloc(16u * (size_t)D * 4);
  rt->d_eh_cat         = q4_dalloc(16u * (size_t)hc * 2 * D * 4);
  rt->d_moe_tile_eid   = q4_dalloc((size_t)(MMAX * hp->n_expert_used + hp->n_expert + 8) * 4u);
  rt->d_moe_tile_meta  = q4_dalloc((size_t)(MMAX * hp->n_expert_used + hp->n_expert + 8) * 4u);
  rt->d_moe_tile_items = q4_dalloc((size_t)(MMAX * hp->n_expert_used + 8) * 4u);
  rt->d_moe_n_tiles    = q4_dalloc(16);
  rt->d_xn_q8          = q4_dalloc((size_t)MMAX * (size_t)(hc_dim / 32) * sizeof(Q4BlockQ8_1));
  rt->d_shexp_scale    = q4_dalloc((size_t)MMAX * 4u);
  rt->d_argmax_pv      = q4_dalloc((size_t)Q4_LOGITS_MAX * 512u * 4u);
  rt->d_argmax_pi      = q4_dalloc((size_t)Q4_LOGITS_MAX * 512u * 4u);
  rt->d_argmax_pv2     = q4_dalloc((size_t)Q4_LOGITS_MAX * 64u * 4u);
  rt->d_lm_tau         = q4_dalloc((size_t)Q4_LOGITS_MAX * 4u);
  rt->d_lm_tau_val     = q4_dalloc((size_t)Q4_LOGITS_MAX * 4u);
  rt->d_lm_tau_id      = q4_dalloc((size_t)Q4_LOGITS_MAX * 4u);
  rt->d_dedup_eid      = q4_dalloc(64u * 4u);
  rt->d_dedup_cnt      = q4_dalloc(64u * 4u);
  rt->d_dedup_slots    = q4_dalloc(64u * 7u * 4u);
  rt->d_dedup_n        = q4_dalloc(16u);
  rt->d_coop_bar       = q4_dalloc(16u);
  {
    size_t n_chunks_max = (size_t)((MMAX + 31) / 32);
    size_t nvh_sz = (size_t)(hp->ssm_dt_rank > 0 ? hp->ssm_dt_rank : 32);
    size_t sz128 = nvh_sz * n_chunks_max * 32u * 128u * 2u;
    size_t szP   = nvh_sz * n_chunks_max * 32u * 32u  * 2u;
    size_t szG   = nvh_sz * n_chunks_max * 4u;
    rt->d_gdn_wy_w    = q4_dalloc(sz128);
    rt->d_gdn_wy_u0   = q4_dalloc(sz128);
    rt->d_gdn_wy_qdec = q4_dalloc(sz128);
    rt->d_gdn_wy_kend = q4_dalloc(sz128);
    rt->d_gdn_wy_p    = q4_dalloc(szP);
    rt->d_gdn_wy_gend = q4_dalloc(szG);
  }
  rt->d_mtp_batch = q4_dalloc(16u * 4u);

  cuMemHostAlloc((void**)&rt->h_ple_emb, (size_t)MMAX * D * 4, CU_MEMHOSTALLOC_PORTABLE);
  cuMemHostAlloc((void**)&rt->h_top_ids, (size_t)MMAX * hp->n_expert_used * 4, CU_MEMHOSTALLOC_PORTABLE);
  cuMemHostAlloc((void**)&rt->h_active_exp, (size_t)MMAX * hp->n_expert_used * sizeof(Q4ExpPtr), CU_MEMHOSTALLOC_PORTABLE);
  cuEventCreate(&rt->ev_ple, CU_EVENT_DISABLE_TIMING);
  cuEventCreate(&rt->ev_exp, CU_EVENT_DISABLE_TIMING);
  cuEventCreate(&rt->ev_router, CU_EVENT_DISABLE_TIMING);

  // MTP rollback buffers (~72 MB total, ONLY when MTP is enabled!)
  if (rt->meta.has_mtp && rt->opts.mtp_k > 0) {
    int BMAX = Q4_MTP_MAX_K + 1;
    for (int il = 0; il < hp->n_layer; il++) {
      if (rt->layers[il].is_recr) {
        rt->d_gdn_S_bak[il]    = q4_dalloc((size_t)hp->ssm_dt_rank * hp->ssm_d_state * hp->ssm_d_state * 4);
        rt->d_gdn_conv_bak[il] = q4_dalloc(4 * 8192 * 4);
        rt->d_gdn_qkv_sav[il]  = q4_dalloc((size_t)BMAX * 8192 * 4);
        rt->d_gdn_cout_sav[il] = q4_dalloc((size_t)BMAX * 8192 * 4);
        rt->d_gdn_dec_sav[il]  = q4_dalloc((size_t)BMAX * 32 * 4);
        rt->d_gdn_bet_sav[il]  = q4_dalloc((size_t)BMAX * 32 * 4);
      }
    }
    rt->d_ple_conv_bak    = q4_dalloc(16 * (size_t)hc_dim * 4);
    rt->d_ple_normed_sav  = q4_dalloc((size_t)BMAX * hc_dim * 4);
    rt->d_mtp_h_cur       = q4_dalloc((size_t)hc_dim * 4);
    rt->d_mtp_h_prev_last = q4_dalloc((size_t)hc_dim * 4);
    rt->mtp_ready = 1;

    // Optional Top-41K Sliced MTP Draft Head (#14/#33: 68.8 MB Q6_K, 6x faster drafting, 100% Class-1 target-exact!)
    if (!(getenv("LLB_Q4_NO_DRAFT_SLICE") && atoi(getenv("LLB_Q4_NO_DRAFT_SLICE")) != 0)) {
      const char* dpaths[] = {
        getenv("LLB_Q4_DRAFT_IDS"),
        "/tmp/eureka-qwen4-bench/perf/draft_ids_40960.bin",
        "/var/tmp/eureka-qwen4-bench/perf/draft_ids_40960.bin",
        "/home/omen/worktrees/eureka-qwen4/tools/mtp27/draft_ids_40960.json",
        NULL
      };
      int32_t* base_ids = NULL;
      int base_n = 0;
      for (int dp_i = 0; dp_i < 4 && base_n == 0; dp_i++) {
        const char* p = dpaths[dp_i];
        if (!p || !*p || access(p, R_OK) != 0) continue;
        size_t plen = strlen(p);
        if (plen > 4 && !strcmp(p + plen - 4, ".bin")) {
          FILE* bf = fopen(p, "rb");
          if (bf) {
            fseek(bf, 0, SEEK_END); long bsz = ftell(bf); fseek(bf, 0, SEEK_SET);
            if (bsz >= 4096 && (bsz % 4) == 0) {
              base_n = (int)(bsz / 4);
              base_ids = (int32_t*)malloc((size_t)bsz);
              if (fread(base_ids, 4, (size_t)base_n, bf) != (size_t)base_n) { free(base_ids); base_ids = NULL; base_n = 0; }
            }
            fclose(bf);
          }
        } else if (plen > 5 && !strcmp(p + plen - 5, ".json")) {
          char* jtxt = json_read_file(p);
          if (jtxt) {
            const char* je = NULL; jv* jr = json_parse(jtxt, &je); free(jtxt);
            if (jr && jr->type == J_ARR && jr->n >= 1024) {
              base_n = (int)jr->n;
              base_ids = (int32_t*)malloc((size_t)base_n * 4);
              for (int k = 0; k < base_n; k++) base_ids[k] = (int32_t)jr->items[k]->num;
            }
            json_free(jr);
          }
        }
      }
      if (base_ids && base_n > 0 && rt->qc.fn_linear_q8_indexed) {
        int cap = base_n + 1024;
        CUdeviceptr d_ids = 0;
        if (cuMemAlloc(&d_ids, (size_t)cap * 4u) == CUDA_SUCCESS) {
          rt->h_mtp_draft_ids = (int32_t*)malloc((size_t)cap * 4u);
          rt->h_mtp_draft_bm  = (uint8_t*)calloc((size_t)hp->n_vocab, 1);
          int valid = 0;
          for (int k = 0; k < base_n; k++) {
            int32_t id = base_ids[k];
            if (id >= 0 && id < hp->n_vocab && !rt->h_mtp_draft_bm[id]) {
              rt->h_mtp_draft_bm[id] = 1;
              rt->h_mtp_draft_ids[valid++] = id;
            }
          }
          cuMemcpyHtoD(d_ids, rt->h_mtp_draft_ids, (size_t)valid * 4u);
          rt->d_mtp_draft_ids   = d_ids;
          rt->mtp_draft_base_n  = valid;
          rt->mtp_draft_n       = valid;
          rt->mtp_draft_cap     = cap;
          fprintf(stderr, "qwen4: MTP draft head indexed to %d (+1024 prompt) rows (0.16 MB VRAM, 0 weight copy, 6.0x faster!)\n", valid);
        }
        free(base_ids);
      } else {
        free(base_ids);
      }
    }
  }
  {
    const char* rdp = getenv("LLB_Q4_DUMP_ROUTER");
    if (rdp && *rdp) rt->router_dump_fp = fopen(rdp, "wb");
    if (getenv("LLB_Q4_NO_GRAPH") && atoi(getenv("LLB_Q4_NO_GRAPH")) != 0) rt->graph_disabled = 1;
  }

  // 4. Inspect routed experts & plan Optimal Q6_K-First VRAM Residency + GPU LRU Cache!
  uint64_t layer_exp_bytes[Q4_MAX_LAYERS] = {0};
  uint64_t total_exp_bytes = 0;
  for (int il = 0; il < n_total_layers; il++) {
    Q4LayerDev* L = &rt->layers[il];
    char ng[96], nu[96], nd[96], ngu[96];
    snprintf(ng, sizeof ng, "blk.%d.ffn_gate_exps.weight", il);
    snprintf(nu, sizeof nu, "blk.%d.ffn_up_exps.weight", il);
    snprintf(nd, sizeof nd, "blk.%d.ffn_down_exps.weight", il);
    snprintf(ngu, sizeof ngu, "blk.%d.ffn_gate_up_exps.weight", il);
    const Q4GgufTensor* tg = q4_find_tensor(&rt->meta, ng);
    const Q4GgufTensor* tu = q4_find_tensor(&rt->meta, nu);
    const Q4GgufTensor* td = q4_find_tensor(&rt->meta, nd);
    const Q4GgufTensor* tgu = q4_find_tensor(&rt->meta, ngu);
    if ((!tg || !tu) && !tgu) { snprintf(err, err_cap, "missing gate/up exps layer %d", il); return -1; }
    if (!td) { snprintf(err, err_cap, "missing down exps layer %d", il); return -1; }
    if (tg && tu) {
      L->gate_ty = tg->ty; L->up_ty = tu->ty;
      L->exp_gate_bytes = tg->bytes / (uint64_t)hp->n_expert;
      L->exp_up_bytes   = tu->bytes / (uint64_t)hp->n_expert;
      L->gate_fd = rt->meta.fds[tg->file_idx]; L->gate_off = tg->abs_off;
      L->up_fd   = rt->meta.fds[tu->file_idx]; L->up_off   = tu->abs_off;
      L->gate_mm = rt->file_mm[tg->file_idx] ? (const uint8_t*)rt->file_mm[tg->file_idx] + tg->abs_off : NULL;
      L->up_mm   = rt->file_mm[tu->file_idx] ? (const uint8_t*)rt->file_mm[tu->file_idx] + tu->abs_off : NULL;
    } else {
      // Merged [n_embd, 2*n_ff_exp, n_expert]: each expert holds gate[n_ff_exp] then up[n_ff_exp]
      L->gate_ty = L->up_ty = tgu->ty;
      uint64_t eb = tgu->bytes / (uint64_t)hp->n_expert;
      L->exp_gate_bytes = eb / 2; L->exp_up_bytes = eb / 2;
      L->gate_fd = L->up_fd = rt->meta.fds[tgu->file_idx];
      L->gate_off = tgu->abs_off; L->up_off = tgu->abs_off + eb / 2;
      L->gate_mm = rt->file_mm[tgu->file_idx] ? (const uint8_t*)rt->file_mm[tgu->file_idx] + tgu->abs_off : NULL;
      L->up_mm   = L->gate_mm ? L->gate_mm + eb / 2 : NULL;
    }
    L->down_ty = td->ty;
    L->exp_down_bytes = td->bytes / (uint64_t)hp->n_expert;
    L->down_fd = rt->meta.fds[td->file_idx]; L->down_off = td->abs_off;
    L->down_mm = rt->file_mm[td->file_idx] ? (const uint8_t*)rt->file_mm[td->file_idx] + td->abs_off : NULL;

    layer_exp_bytes[il] = (L->exp_gate_bytes + L->exp_up_bytes + L->exp_down_bytes) * (uint64_t)hp->n_expert;
    total_exp_bytes += layer_exp_bytes[il];
  }

  size_t free_vram = 0, total_vram = 0;
  cuMemGetInfo(&free_vram, &total_vram);
  size_t safety = 512ull << 20; // keep 512 MiB headroom for driver/cuGraph/co-resident procs
  size_t avail_exp_vram = (free_vram > safety) ? (free_vram - safety) : 0;
  if (rt->opts.vram_mb > 0) {
    size_t cap = (size_t)rt->opts.vram_mb << 20;
    if (cap < avail_exp_vram) avail_exp_vram = cap;
  }

  // Sort layer placement priority: MTP layer (if enabled) first, then LARGEST layer_exp_bytes FIRST!
  // Pins Q5_K (2.163 MB/exp) first on UD-Q4_K_XL & Q6_K-down (2.040 MB/exp) first on Q4_K_M -> smaller overflow experts!
  int order[Q4_MAX_LAYERS];
  for (int i = 0; i < n_total_layers; i++) order[i] = i;
  for (int i = 0; i < n_total_layers; i++) {
    for (int j = i + 1; j < n_total_layers; j++) {
      int a = order[i], b = order[j];
      if (a < 0 || b < 0) continue;
      int is_mtp_a = (a == hp->n_layer) ? 1 : 0;
      int is_mtp_b = (b == hp->n_layer) ? 1 : 0;
      if (is_mtp_b > is_mtp_a ||
          (is_mtp_b == is_mtp_a && (layer_exp_bytes[b] > layer_exp_bytes[a] ||
           (b < a && layer_exp_bytes[b] == layer_exp_bytes[a])))) {
        order[i] = b; order[j] = a;
      }
    }
  }

  // Decide how much VRAM to reserve for GPU Dynamic Hot-Expert LRU Cache when overflow occurs
  // Zipf s=1.544 Pareto optimum on 17 GiB 3090: ~1792 MiB LRU (~1080 slots) -> 24 VRAM + 16 overflow!
  int fits_all = (total_exp_bytes <= avail_exp_vram) && (rt->opts.resident_layers < 0 || rt->opts.resident_layers >= n_total_layers);
  size_t lru_budget = 0;
  if (!fits_all) {
    if (rt->opts.lru_mb >= 0) lru_budget = (size_t)rt->opts.lru_mb << 20;
    else lru_budget = (avail_exp_vram > (2560ull << 20)) ? (1792ull << 20) : (avail_exp_vram / 4);
  }
  size_t res_budget = (avail_exp_vram > lru_budget) ? (avail_exp_vram - lru_budget) : 0;

  // Upload resident layers' routed experts into VRAM (chunked read so host temp buffer is <= 64 MB!)
  size_t used_res = 0;
  int max_res_n = (rt->opts.resident_layers >= 0) ? rt->opts.resident_layers : n_total_layers;
  size_t max_ovf_exp_bytes = 0;
  uint8_t* xfer = (uint8_t*)malloc(64u << 20);
  for (int oi = 0; oi < n_total_layers; oi++) {
    int il = order[oi];
    Q4LayerDev* L = &rt->layers[il];
    uint64_t lbytes = layer_exp_bytes[il];
    if (rt->n_resident_layers < max_res_n && used_res + lbytes <= res_budget) {
      size_t gb = (size_t)L->exp_gate_bytes * hp->n_expert;
      size_t ub = (size_t)L->exp_up_bytes   * hp->n_expert;
      size_t db = (size_t)L->exp_down_bytes * hp->n_expert;
      CUdeviceptr dg = 0, du = 0, dd = 0;
      if (cuMemAlloc(&dg, gb) == CUDA_SUCCESS && cuMemAlloc(&du, ub) == CUDA_SUCCESS && cuMemAlloc(&dd, db) == CUDA_SUCCESS) {
        // Stream in 64 MiB chunks from GGUF fd -> GPU (tiny host RAM footprint!)
        struct { int fd; uint64_t off; size_t sz; CUdeviceptr dst; } parts[3] = {
          { L->gate_fd, L->gate_off, gb, dg },
          { L->up_fd,   L->up_off,   ub, du },
          { L->down_fd, L->down_off, db, dd },
        };
        int ok = 1;
        for (int p = 0; p < 3 && ok; p++) {
          size_t done = 0;
          while (done < parts[p].sz) {
            size_t ch = parts[p].sz - done; if (ch > (64u << 20)) ch = 64u << 20;
            if (q4_pread_exact(parts[p].fd, xfer, ch, parts[p].off + done) != 0 ||
                cuMemcpyHtoD(parts[p].dst + done, xfer, ch) != CUDA_SUCCESS) { ok = 0; break; }
            done += ch;
          }
        }
        if (ok) {
          L->d_gate_exps = dg; L->d_up_exps = du; L->d_down_exps = dd;
          L->exps_resident = 1;
          // Wave-6B In-Place GPU Repack IQ4_XS -> 16B-Aligned IQ4_XS_SPLIT (0 B extra VRAM, ~3 ms total!)
          if (!rt->opts.exact_mode && (D % 256) == 0 && (D >> 8) <= 32 && rt->qc.fn_repack_iq4xs_to_split &&
              !(getenv("LLB_Q4_NO_REPACK") && atoi(getenv("LLB_Q4_NO_REPACK")) != 0)) {
            uint64_t n_rows = (uint64_t)hp->n_expert * (uint64_t)hp->n_ff_exp;
            unsigned gx = (unsigned)(n_rows < 65535u ? n_rows : 65535u);
            unsigned gy = (unsigned)((n_rows + gx - 1u) / gx);
            if (L->gate_ty == Q4_TY_IQ4_XS) {
              void* ar[] = { &dg, &n_rows, &D };
              cuLaunchKernel(rt->qc.fn_repack_iq4xs_to_split, gx, gy, 1, 32, 1, 1, 0, rt->qc.stream, ar, NULL);
              L->gate_ty = Q4_TY_IQ4_XS_SPLIT;
            }
            if (L->up_ty == Q4_TY_IQ4_XS) {
              void* ar[] = { &du, &n_rows, &D };
              cuLaunchKernel(rt->qc.fn_repack_iq4xs_to_split, gx, gy, 1, 32, 1, 1, 0, rt->qc.stream, ar, NULL);
              L->up_ty = Q4_TY_IQ4_XS_SPLIT;
            }
          }
          Q4ExpPtr tab[256];
          for (int e = 0; e < hp->n_expert; e++) {
            tab[e].gate_ptr = (uint64_t)(dg + (uint64_t)e * L->exp_gate_bytes);
            tab[e].up_ptr   = (uint64_t)(du + (uint64_t)e * L->exp_up_bytes);
            tab[e].down_ptr = (uint64_t)(dd + (uint64_t)e * L->exp_down_bytes);
          }
          L->d_exp_tab = q4_dalloc((size_t)hp->n_expert * sizeof(Q4ExpPtr));
          cuMemcpyHtoD(L->d_exp_tab, tab, (size_t)hp->n_expert * sizeof(Q4ExpPtr));
          used_res += lbytes;
          rt->n_resident_layers++;
          continue;
        }
      }
      if (dg) cuMemFree(dg);
      if (du) cuMemFree(du);
      if (dd) cuMemFree(dd);
    }
    // Overflow layer: backed by zero-RAM-lock mmap/pread + GPU Dynamic Hot-Expert LRU Cache!
    L->exps_resident = 0;
    rt->n_overflow_layers++;
    size_t eb = (size_t)(L->exp_gate_bytes + L->exp_up_bytes + L->exp_down_bytes);
    if (eb > max_ovf_exp_bytes) max_ovf_exp_bytes = eb;
  }
  free(xfer);
  cuStreamSynchronize(rt->qc.stream);

  // Initialize GPU Dynamic Hot-Expert LRU Cache using remaining free VRAM!
  if (rt->n_overflow_layers > 0 && max_ovf_exp_bytes > 0) {
    size_t fv2 = 0, tv2 = 0;
    cuMemGetInfo(&fv2, &tv2);
    size_t cache_avail = (fv2 > safety) ? (fv2 - safety) : 0;
    if (rt->opts.lru_mb >= 0) {
      size_t cap = (size_t)rt->opts.lru_mb << 20;
      if (cap < cache_avail) cache_avail = cap;
    }
    size_t aligned_eb = (max_ovf_exp_bytes + 255u) & ~255ull;
    int n_slots = (int)(cache_avail / aligned_eb);
    int max_needed = rt->n_overflow_layers * hp->n_expert;
    if (n_slots > max_needed) n_slots = max_needed;
    if (n_slots < 32) n_slots = 32; // minimum working set for batch verify
    if (q4_lru_init(&rt->exp_lru, aligned_eb, n_slots, 64) != 0) {
      snprintf(err, err_cap, "failed allocating GPU Hot-Expert LRU Cache (%d slots x %.2f MB)",
        n_slots, aligned_eb / 1048576.0);
      return -1;
    }
  }

  // Optional Zero-Copy B-slot GDN State-Ring (#33/#41): eliminates 60 MB backup + recurrence replay on MTP rollback!
  // Auto-enabled in full-VRAM mode (e.g. UD-IQ2_M) when spare VRAM allows, or via LLB_Q4_GDN_RING=1.
  if (rt->mtp_ready && rt->qc.fn_gdn_recurrence_ring) {
    size_t fv_r = 0, tv_r = 0;
    cuMemGetInfo(&fv_r, &tv_r);
    int rslots = (rt->opts.mtp_k > 0 && rt->opts.mtp_k <= Q4_MTP_MAX_K) ? rt->opts.mtp_k : Q4_MTP_MAX_K;
    int n_gdn = 0;
    for (int il = 0; il < hp->n_layer; il++) if (rt->layers[il].is_recr) n_gdn++;
    size_t state_b = (size_t)hp->ssm_dt_rank * hp->ssm_d_state * hp->ssm_d_state * 4u;
    size_t ring_need = (size_t)n_gdn * (size_t)rslots * state_b;
    int force_ring = (getenv("LLB_Q4_GDN_RING") && atoi(getenv("LLB_Q4_GDN_RING")) != 0);
    if ((rt->n_overflow_layers == 0 && fv_r > ring_need + (256ull << 20)) ||
        (force_ring && fv_r > ring_need + (128ull << 20))) {
      int ok = 1;
      for (int il = 0; il < hp->n_layer; il++) {
        if (!rt->layers[il].is_recr) continue;
        if (cuMemAlloc(&rt->d_gdn_S_ring[il], (size_t)rslots * state_b) != CUDA_SUCCESS) { ok = 0; break; }
      }
      if (ok) {
        rt->use_gdn_ring = 1;
        rt->gdn_ring_slots = rslots;
        for (int il = 0; il < hp->n_layer; il++) {
          if (rt->d_gdn_S_bak[il]) { cuMemFree(rt->d_gdn_S_bak[il]); rt->d_gdn_S_bak[il] = 0; }
        }
        fprintf(stderr, "qwen4: enabled Zero-Copy %d-slot GDN State-Ring (%.1f MB, 0 pre-verify backup / 0 replay!)\n",
          rslots, (double)ring_need / 1048576.0);
      } else {
        for (int il = 0; il < hp->n_layer; il++) {
          if (rt->d_gdn_S_ring[il]) { cuMemFree(rt->d_gdn_S_ring[il]); rt->d_gdn_S_ring[il] = 0; }
        }
      }
    }
  }
  if (rt->mtp_ready) {
    Q4GdnRbDesc h_rb[Q4_MAX_LAYERS];
    int ng = 0;
    for (int il = 0; il < hp->n_layer; il++) {
      if (!rt->layers[il].is_recr) continue;
      h_rb[ng].gdn_S         = (uint64_t)rt->layers[il].gdn_S;
      h_rb[ng].gdn_S_ring    = (uint64_t)rt->d_gdn_S_ring[il];
      h_rb[ng].gdn_conv_hist = (uint64_t)rt->layers[il].gdn_conv_hist;
      h_rb[ng].gdn_conv_bak  = (uint64_t)rt->d_gdn_conv_bak[il];
      h_rb[ng].gdn_qkv_sav   = (uint64_t)rt->d_gdn_qkv_sav[il];
      ng++;
    }
    if (ng > 0) {
      rt->d_gdn_rb = q4_dalloc((size_t)ng * sizeof(Q4GdnRbDesc));
      cuMemcpyHtoD(rt->d_gdn_rb, h_rb, (size_t)ng * sizeof(Q4GdnRbDesc));
      rt->n_gdn_layers = ng;
    }
  }

  // Wave-10 Deterministic Non-Atomic MoE Down per-slot scratch [MMAX, k_used, D] FP32 (~67 MB when MMAX=1024)
  {
    size_t fv_s = 0, tv_s = 0;
    cuMemGetInfo(&fv_s, &tv_s);
    size_t slots_need = (size_t)MMAX * (size_t)hp->n_expert_used * (size_t)D * 4u;
    if (fv_s > slots_need + (256ull << 20)) {
      CUdeviceptr p = 0;
      if (cuMemAlloc(&p, slots_need) == CUDA_SUCCESS) rt->d_moe_dn_slots = p;
    }
  }

  size_t fv_end = 0, tv_end = 0;
  cuMemGetInfo(&fv_end, &tv_end);
  fprintf(stderr,
    "qwen4: loaded in %.1fs | mode=%s (dp4a=%d hc_q8=%d kv=%s) | layers=%d (%d VRAM + %d overflow) "
    "| gpu_lru=%d slots (%.2f GiB) | ple=%s (%u sets RAM LRU, 0 VRAM) | mtp=%s | vram_free=%.2f GiB\n",
    (q4_now_ms() - t_load0) / 1000.0,
    rt->opts.exact_mode ? "exact" : "fast", rt->opts.use_dp4a_q8, rt->opts.fast_hc_q8,
    rt->opts.kv_q8 ? "q8_0" : "f16",
    n_total_layers, rt->n_resident_layers, rt->n_overflow_layers,
    rt->exp_lru.n_slots, (double)rt->exp_lru.n_slots * rt->exp_lru.slot_bytes / 1073741824.0,
    rt->meta.ple.disabled ? "OFF" : (rt->meta.ple.fd >= 0 ? "NVMe+LRU" : "none"),
    rt->meta.ple.n_sets,
    rt->mtp_ready ? "ON" : "off",
    fv_end / 1073741824.0);
  // Emit Eureka serve.c SIGUSR1 handshake signature!
  fprintf(stderr, "shape d_model %d kv_cap %d kv=%s\n", hp->n_embd, kv_cap, rt->opts.kv_q8 ? "q8_0" : "f16");
  fflush(stderr);
  return 0;
}

static inline void q4_rt_reset(Q4Runtime* rt) {
  const Q4HParams* hp = &rt->meta.hp;
  rt->pos = 0;
  rt->mtp_pos = 0;
  for (int i = 0; i < Q4_MAX_PLE_NGRAM; i++) rt->ple_prev_hist[i] = -1;
  for (int il = 0; il < hp->n_layer; il++) {
    Q4LayerDev* L = &rt->layers[il];
    if (L->is_recr) {
      cuMemsetD8Async(L->gdn_S, 0, (size_t)hp->ssm_dt_rank * hp->ssm_d_state * hp->ssm_d_state * 4, rt->qc.stream);
      cuMemsetD8Async(L->gdn_conv_hist, 0, 4 * 8192 * 4, rt->qc.stream);
    }
    if (L->is_ple) {
      cuMemsetD8Async(L->ple_conv_hist, 0, 16 * (size_t)hp->hc_count * hp->n_embd * 4, rt->qc.stream);
    }
  }
}

// ---- Kernel Launch Wrappers (Wave-2 Multi-Regime SM86 Dispatch!) ------------
static inline int q4_type_supports_dp4a(int ty) {
  return (ty == Q4_TY_Q4_K || ty == Q4_TY_Q6_K || ty == Q4_TY_Q6_K_SPLIT || ty == Q4_TY_Q6_K_BP3 || ty == Q4_TY_Q8_0 || ty == Q4_TY_Q5_K ||
          ty == Q4_TY_Q4_0 || ty == Q4_TY_Q5_0 || ty == Q4_TY_IQ4_NL || ty == Q4_TY_IQ4_XS || ty == Q4_TY_IQ4_XS_SPLIT ||
          ty == Q4_TY_IQ3_XXS || ty == Q4_TY_IQ3_S || ty == Q4_TY_IQ2_S || ty == Q4_TY_Q8_SPLIT);
}

static inline void q4_launch_linear(Q4Runtime* rt, const Q4DevMat* w, CUdeviceptr x, CUdeviceptr x_q8,
                                    CUdeviceptr y, int M) {
  int ty = (int)w->ty, N = (int)w->N, K = (int)w->K;
  int can_dp4a = rt->opts.use_dp4a_q8 && x_q8 != 0 && q4_type_supports_dp4a(ty);
  if (can_dp4a) {
    // 0. Exact 6-bit Dense Q6_K_BP3 fallback (output.weight when full logits requested!)
    if (ty == Q4_TY_Q6_K_BP3 && rt->d_lm_bp3_lo && rt->qc.fn_lm_bp3_dense) {
      void* abp[] = { (void*)&w->ptr, &rt->d_lm_bp3_lo, &x_q8, &y, &M, &N };
      cuLaunchKernel(rt->qc.fn_lm_bp3_dense, (unsigned)((N + 3) / 4), (unsigned)M, 1,
                     128, 1, 1, 0, rt->qc.stream, abp, NULL);
      return;
    }
    // 1. Ampere INT8 TensorCore Prefill GEMM (M >= 16: 61.7 TFLOPS Q8_SPLIT / 43.0 Q4_K / 40.0 Q8_0 / 39.8 Q6_K / 39.0 Q5_K!)
    if (M >= 16) {
      if (ty == Q4_TY_Q8_SPLIT && (K & 255) == 0 && rt->qc.fn_gemm_q8_split_imma) {
        unsigned gx64 = (unsigned)((N + 63) / 64), gy64 = (unsigned)((M + 63) / 64);
        if (gx64 * gy64 <= 40u && rt->qc.fn_gemm_q8_split_imma_32x32) {
          void* args[] = { (void*)&w->ptr, &x_q8, &y, &M, &N, &K };
          cuLaunchKernel(rt->qc.fn_gemm_q8_split_imma_32x32, (unsigned)((N + 31) / 32), (unsigned)((M + 31) / 32), 1,
                         128, 1, 1, 0, rt->qc.stream, args, NULL);
          return;
        }
        void* args[] = { (void*)&w->ptr, &x_q8, &y, &M, &N, &K };
        cuLaunchKernel(rt->qc.fn_gemm_q8_split_imma, gx64, gy64, 1,
                       256, 1, 1, 0, rt->qc.stream, args, NULL);
        return;
      }
      if (ty == Q4_TY_Q8_0 && (K & 127) == 0 && rt->qc.fn_gemm_q8_0_imma) {
        void* args[] = { (void*)&w->ptr, &x_q8, &y, &M, &N, &K };
        cuLaunchKernel(rt->qc.fn_gemm_q8_0_imma, (unsigned)((N + 63) / 64), (unsigned)((M + 63) / 64), 1,
                       256, 1, 1, 0, rt->qc.stream, args, NULL);
        return;
      }
      if ((K & 255) == 0) {
        if (ty == Q4_TY_Q4_K && rt->qc.fn_gemm_q4k_imma) {
          void* args[] = { (void*)&w->ptr, &x_q8, &y, &M, &N, &K };
          cuLaunchKernel(rt->qc.fn_gemm_q4k_imma, (unsigned)((N + 63) / 64), (unsigned)((M + 31) / 32), 1,
                         128, 1, 1, 0, rt->qc.stream, args, NULL);
          return;
        }
        if (ty == Q4_TY_Q6_K_SPLIT && rt->qc.fn_gemm_q6k_split_imma) {
          void* args[] = { (void*)&w->ptr, &x_q8, &y, &M, &N, &K };
          cuLaunchKernel(rt->qc.fn_gemm_q6k_split_imma, (unsigned)((N + 63) / 64), (unsigned)((M + 63) / 64), 1,
                         256, 1, 1, 0, rt->qc.stream, args, NULL);
          return;
        }
        if (ty == Q4_TY_Q6_K && rt->qc.fn_gemm_q6k_imma) {
          void* args[] = { (void*)&w->ptr, &x_q8, &y, &M, &N, &K };
          cuLaunchKernel(rt->qc.fn_gemm_q6k_imma, (unsigned)((N + 63) / 64), (unsigned)((M + 63) / 64), 1,
                         256, 1, 1, 0, rt->qc.stream, args, NULL);
          return;
        }
        if (ty == Q4_TY_Q5_K && rt->qc.fn_gemm_q5k_imma) {
          void* args[] = { (void*)&w->ptr, &x_q8, &y, &M, &N, &K };
          cuLaunchKernel(rt->qc.fn_gemm_q5k_imma, (unsigned)((N + 63) / 64), (unsigned)((M + 63) / 64), 1,
                         256, 1, 1, 0, rt->qc.stream, args, NULL);
          return;
        }
      }
    }
    // 2. Wave-8 Zero-Stack Low-Reg Weight-Broadcast M=2..7 DP4A GEMV!
    if (M >= 2 && M <= 7 && !rt->opts.exact_mode) {
      if (ty == Q4_TY_Q8_SPLIT && rt->qc.fn_linear_q8_m7_q8split) {
        void* args[] = { (void*)&w->ptr, &x_q8, &y, &M, &N, &K };
        cuLaunchKernel(rt->qc.fn_linear_q8_m7_q8split, (unsigned)((N + 1) / 2), 1, 1,
                       64, 1, 1, 0, rt->qc.stream, args, NULL);
        return;
      }
      if (ty == Q4_TY_Q5_K && rt->qc.fn_linear_q8_m7_q5k) {
        void* args[] = { (void*)&w->ptr, &x_q8, &y, &M, &N, &K };
        cuLaunchKernel(rt->qc.fn_linear_q8_m7_q5k, (unsigned)((N + 1) / 2), 1, 1,
                       64, 1, 1, 0, rt->qc.stream, args, NULL);
        return;
      }
      if (ty == Q4_TY_Q4_K && rt->qc.fn_linear_q8_m7_q4k) {
        void* args[] = { (void*)&w->ptr, &x_q8, &y, &M, &N, &K };
        cuLaunchKernel(rt->qc.fn_linear_q8_m7_q4k, (unsigned)((N + 1) / 2), 1, 1,
                       64, 1, 1, 0, rt->qc.stream, args, NULL);
        return;
      }
      if ((ty == Q4_TY_Q6_K || ty == Q4_TY_Q6_K_SPLIT) && rt->qc.fn_linear_q8_m7_q6k) {
        int is_split = (ty == Q4_TY_Q6_K_SPLIT);
        void* args[] = { (void*)&w->ptr, &is_split, &x_q8, &y, &M, &N, &K };
        cuLaunchKernel(rt->qc.fn_linear_q8_m7_q6k, (unsigned)((N + 1) / 2), 1, 1,
                       64, 1, 1, 0, rt->qc.stream, args, NULL);
        return;
      }
    }
    // 2a. Zero-Stack Low-Reg M=2..3 Weight-Broadcast DP4A GEMV (<=53..64 regs vs 128 -> 2x occupancy on K=1/K=2 MTP!)
    if ((M == 2 || M == 3) && (ty == Q4_TY_Q6_K || ty == Q4_TY_Q6_K_SPLIT) && rt->qc.fn_linear_q8_m3_q6k) {
      int is_split = (ty == Q4_TY_Q6_K_SPLIT);
      void* args[] = { (void*)&w->ptr, &is_split, &x_q8, &y, &M, &N, &K };
      cuLaunchKernel(rt->qc.fn_linear_q8_m3_q6k, (unsigned)((N + 3) / 4), 1, 1,
                     128, 1, 1, 0, rt->qc.stream, args, NULL);
      return;
    }
    if ((M == 2 || M == 3) && (ty == Q4_TY_Q8_SPLIT || ty == Q4_TY_Q5_K || ty == Q4_TY_Q4_K) && rt->qc.fn_linear_q8_m3) {
      void* args[] = { (void*)&w->ptr, &ty, &x_q8, &y, &M, &N, &K };
      cuLaunchKernel(rt->qc.fn_linear_q8_m3, (unsigned)((N + 3) / 4), 1, 1,
                     128, 1, 1, 0, rt->qc.stream, args, NULL);
      return;
    }
    // 2b. M_TILE=5 Single-Pass Weight-Broadcast DP4A GEMV (eliminates 2x trunk reads on K=3/K=4 MTP verify!)
    if (M >= 2 && (ty == Q4_TY_Q4_K || ty == Q4_TY_Q6_K || ty == Q4_TY_Q6_K_SPLIT || ty == Q4_TY_Q8_0 || ty == Q4_TY_Q8_SPLIT || ty == Q4_TY_Q5_K || ty == Q4_TY_IQ4_XS || ty == Q4_TY_IQ4_XS_SPLIT) &&
        rt->qc.fn_linear_q8_m5) {
      void* args[] = { (void*)&w->ptr, &ty, &x_q8, &y, &M, &N, &K };
      cuLaunchKernel(rt->qc.fn_linear_q8_m5, (unsigned)((N + 3) / 4), (unsigned)((M + 4) / 5), 1,
                     128, 1, 1, 0, rt->qc.stream, args, NULL);
      return;
    }
    if (M >= 2 && (ty == Q4_TY_Q4_K || ty == Q4_TY_Q6_K || ty == Q4_TY_Q8_0 || ty == Q4_TY_Q8_SPLIT || ty == Q4_TY_Q5_K) &&
        rt->qc.fn_linear_q8_m4) {
      void* args[] = { (void*)&w->ptr, &ty, &x_q8, &y, &M, &N, &K };
      cuLaunchKernel(rt->qc.fn_linear_q8_m4, (unsigned)((N + 3) / 4), (unsigned)((M + 3) / 4), 1,
                     128, 1, 1, 0, rt->qc.stream, args, NULL);
      return;
    }
    // 3. Skinny-N Tall-K 8-warp/row GEMV (saturates all 82 SMs!)
    if (M == 1 && N <= 256 && K >= 2048 && (ty == Q4_TY_Q4_K || ty == Q4_TY_Q6_K || ty == Q4_TY_Q8_SPLIT) && rt->qc.fn_linear_tallk) {
      void* args[] = { (void*)&w->ptr, &ty, &x, &x_q8, &y, &M, &N, &K };
      cuLaunchKernel(rt->qc.fn_linear_tallk, (unsigned)N, 1, 1, 256, 1, 1, 0, rt->qc.stream, args, NULL);
      return;
    }
    // 4. Wave-7 1024-CTA Zero-Tail M=1 Q8_SPLIT GEMV (ssm_out & wo: 4% tail vs 17%!)
    if (M == 1 && ty == Q4_TY_Q8_SPLIT && N >= 1024 && K >= 2048 && !rt->opts.exact_mode && rt->qc.fn_linear_q8_m1_q8split) {
      void* args[] = { (void*)&w->ptr, &x_q8, &y, &N, &K };
      cuLaunchKernel(rt->qc.fn_linear_q8_m1_q8split, (unsigned)((N + 1) / 2), 1, 1, 64, 1, 1, 0, rt->qc.stream, args, NULL);
      return;
    }
    // 4b. 1-Wave 512-CTA M=1 DP4A Fast GEMV (4 rows/CTA -> 8 CTAs/SM = 656 capacity >= 512 + Q6_K_SPLIT!)
    if (M == 1 && (ty == Q4_TY_Q8_SPLIT || ty == Q4_TY_Q5_K || ty == Q4_TY_Q6_K || ty == Q4_TY_Q6_K_SPLIT || ty == Q4_TY_Q4_K) && rt->qc.fn_linear_q8_fast) {
      void* args[] = { (void*)&w->ptr, &ty, &x_q8, &y, &N, &K };
      cuLaunchKernel(rt->qc.fn_linear_q8_fast, (unsigned)((N + 3) / 4), 1, 1, 128, 1, 1, 0, rt->qc.stream, args, NULL);
      return;
    }
    void* args[] = { (void*)&w->ptr, &ty, &x_q8, &y, &M, &N, &K };
    cuLaunchKernel(rt->qc.fn_linear_q8, (unsigned)((N + 3) / 4), (unsigned)M, 1, 128, 1, 1, 0, rt->qc.stream, args, NULL);
  } else {
    // 1. Ampere BF16 TensorCore Prefill GEMM (M >= 16, non-exact fast mode: 37.2 TFLOPS!)
    if (M >= 16 && ty == Q4_TY_BF16 && !rt->opts.exact_mode && (K & 31) == 0) {
      if (N >= 512 && rt->qc.fn_gemm_bf16_hmma) {
        void* args[] = { (void*)&w->ptr, &x, &y, &M, &N, &K };
        cuLaunchKernel(rt->qc.fn_gemm_bf16_hmma, (unsigned)((N + 63) / 64), (unsigned)((M + 63) / 64), 1,
                       128, 1, 1, 0, rt->qc.stream, args, NULL);
        return;
      }
      if (rt->qc.fn_gemm_bf16_hmma32) {
        void* args[] = { (void*)&w->ptr, &x, &y, &M, &N, &K };
        cuLaunchKernel(rt->qc.fn_gemm_bf16_hmma32, (unsigned)((N + 31) / 32), (unsigned)((M + 31) / 32), 1,
                       128, 1, 1, 0, rt->qc.stream, args, NULL);
        return;
      }
    }
    // 2. Wave-8 M=2..7 Weight-Broadcast BF16 GEMV (Layer-1 PLE key/value reads 42MB ONCE!)
    if (M >= 2 && M <= 7 && ty == Q4_TY_BF16 && !rt->opts.exact_mode && rt->qc.fn_linear_bf16_m7) {
      void* args[] = { (void*)&w->ptr, &x, &y, &M, &N, &K };
      cuLaunchKernel(rt->qc.fn_linear_bf16_m7, (unsigned)((N + 1) / 2), 1, 1,
                     64, 1, 1, 0, rt->qc.stream, args, NULL);
      return;
    }
    // 2b. M_TILE=4 Weight-Broadcast FP32-activation GEMV (BF16 / Q8_SPLIT / Q8_0)
    if (M >= 2 && (ty == Q4_TY_BF16 || ty == Q4_TY_Q8_SPLIT || ty == Q4_TY_Q8_0) && rt->qc.fn_linear_m4) {
      void* args[] = { (void*)&w->ptr, &ty, &x, &y, &M, &N, &K };
      cuLaunchKernel(rt->qc.fn_linear_m4, (unsigned)((N + 3) / 4), (unsigned)((M + 3) / 4), 1,
                     128, 1, 1, 0, rt->qc.stream, args, NULL);
      return;
    }
    // 3. Skinny-N Tall-K 8-warp/row GEMV (ssm_beta_alpha N=64, index_k_proj N=128)
    if (M == 1 && N <= 256 && K >= 2048 &&
        (ty == Q4_TY_BF16 || ty == Q4_TY_Q8_SPLIT || ty == Q4_TY_Q8_0 || ty == Q4_TY_F32) && rt->qc.fn_linear_tallk) {
      CUdeviceptr null_q8 = 0;
      void* args[] = { (void*)&w->ptr, &ty, &x, &null_q8, &y, &M, &N, &K };
      cuLaunchKernel(rt->qc.fn_linear_tallk, (unsigned)N, 1, 1, 256, 1, 1, 0, rt->qc.stream, args, NULL);
      return;
    }
    void* args[] = { (void*)&w->ptr, &ty, &x, &y, &M, &N, &K };
    cuLaunchKernel(rt->qc.fn_linear, (unsigned)((N + 3) / 4), (unsigned)M, 1, 128, 1, 1, 0, rt->qc.stream, args, NULL);
  }
}

static inline void q4_launch_quant_q8(Q4Runtime* rt, CUdeviceptr x, CUdeviceptr x_q8, int M, int K) {
  if (!rt->opts.use_dp4a_q8) return;
  void* args[] = { &x, &x_q8, &M, &K };
  unsigned nblk = (unsigned)(K / 32);
  if (M <= 8 && nblk <= 256u) {
    // 1 warp/CTA -> 64..256 CTAs across all 82 SMs (~1.3 us vs 3.5 us on 8..16 CTAs!)
    cuLaunchKernel(rt->qc.fn_quantize_q8_1, nblk, (unsigned)M, 1, 32, 1, 1, 0, rt->qc.stream, args, NULL);
  } else {
    cuLaunchKernel(rt->qc.fn_quantize_q8_1, (nblk + 7u) / 8u, (unsigned)M, 1, 256, 1, 1, 0, rt->qc.stream, args, NULL);
  }
}

static inline const Q4DevMat* q4_hc_super_wd(Q4Runtime* rt, const Q4DevMat* w_di, const Q4DevMat* w_down,
                                             const Q4DevMat* w_inj, const Q4DevMat* w_up, CUdeviceptr out_inj) {
  const Q4HParams* hp = &rt->meta.hp;
  if (!rt->qc.coop_hc_ok || !rt->qc.fn_hc_super_m1 || !rt->d_coop_bar || !rt->d_xn_q8) return NULL;
  if (rt->opts.exact_mode || rt->opts.dump_trace || !rt->opts.use_dp4a_q8) return NULL;
  if (hp->hc_count != 4 || hp->n_embd != 2048 || hp->hc_low_rank != 256) return NULL;
  const Q4DevMat* wd = (w_di && w_di->ptr) ? w_di : ((w_down && w_down->ptr && !(w_inj && w_inj->ptr && out_inj)) ? w_down : NULL);
  if (!wd || !w_up || !w_up->ptr) return NULL;
  if (wd->ty != Q4_TY_Q8_SPLIT && wd->ty != Q4_TY_Q5_K) return NULL;
  if (w_up->ty != Q4_TY_Q6_K_SPLIT && w_up->ty != Q4_TY_Q6_K &&
      w_up->ty != Q4_TY_Q8_SPLIT && w_up->ty != Q4_TY_Q5_K) return NULL;
  return wd;
}

static inline int q4_launch_hc_super_m1(Q4Runtime* rt, CUdeviceptr res_hc, CUdeviceptr block_out,
                                        CUdeviceptr inj_prev, CUdeviceptr w_norm,
                                        const Q4DevMat* wd, const Q4DevMat* w_up,
                                        CUdeviceptr out_mixed, CUdeviceptr out_inj,
                                        CUdeviceptr out_q8, int do_combine) {
  int wd_ty = (int)wd->ty, wu_ty = (int)w_up->ty;
  float eps = rt->meta.hp.rms_eps;
  CUdeviceptr inj_o = (wd->N > rt->meta.hp.hc_low_rank) ? out_inj : 0;
  void* args[] = { &res_hc, &block_out, &inj_prev, &w_norm, &rt->d_xn, &rt->d_xn_q8,
                   (void*)&wd->ptr, &wd_ty, &rt->d_hc_lo_silu, &inj_o,
                   (void*)&w_up->ptr, &wu_ty, &out_mixed, &out_q8,
                   &rt->d_coop_bar, &do_combine, &eps };
  CUresult rc = cuLaunchCooperativeKernel(rt->qc.fn_hc_super_m1, 65, 1, 1, 1024, 1, 1, 0, rt->qc.stream, args);
  if (rc != CUDA_SUCCESS) {
    rt->qc.coop_hc_ok = 0;
    return -1;
  }
  return out_q8 != 0 ? 1 : 0;
}

static inline int q4_run_hc_mix_ex2(Q4Runtime* rt, CUdeviceptr res_hc, CUdeviceptr w_norm,
                                    const Q4DevMat* w_di, const Q4DevMat* w_down, const Q4DevMat* w_inj,
                                    const Q4DevMat* w_up, CUdeviceptr out_mixed, CUdeviceptr out_inj,
                                    CUdeviceptr out_q8, int M, int skip_norm) {
  const Q4HParams* hp = &rt->meta.hp;
  int D = hp->n_embd, hc = hp->hc_count, hc_lr = hp->hc_low_rank, hc_dim = hc * D;
  float eps = hp->rms_eps;
  const Q4DevMat* wd_use = (w_di && w_di->ptr) ? w_di : ((w_down && w_down->ptr && !(w_inj && w_inj->ptr && out_inj)) ? w_down : NULL);
  int use_w5_down = (M <= 7 && !rt->opts.exact_mode && wd_use && rt->qc.fn_hc_down_fused_q8_m5 &&
                     (wd_use->ty == Q4_TY_Q8_SPLIT || wd_use->ty == Q4_TY_BF16 ||
                      (wd_use->ty == Q4_TY_Q5_K && rt->opts.use_dp4a_q8 && rt->d_xn_q8 != 0)));

  // 1. Grouped RMSNorm -> d_xn [M, hc, D] (skip_norm==1: d_xn ready; skip_norm==2: BOTH d_xn & d_xn_q8 ready!)
  if (skip_norm == 0) {
    void* a[] = { &res_hc, &w_norm, &rt->d_xn, &M, &hc, &D, &eps };
    cuLaunchKernel(rt->qc.fn_grouped_rmsnorm, (unsigned)(M * hc), 1, 1, 256, 1, 1, 0, rt->qc.stream, a, NULL);
  }

  // 2. Down (+ inject) projection + scale(1/hc) + SiLU
  //    Wave-8: L2-Broadcast M=2..7 Grid=(M, N) keeps 2.26MB W hot in L2 across all 82 SMs!
  if (use_w5_down) {
    int ty = (int)wd_use->ty, K_di = hc_dim;
    CUdeviceptr inj_arg = (w_di && w_di->ptr) ? out_inj : 0;
    CUdeviceptr xnq_arg = 0;
    if (rt->opts.use_dp4a_q8 && ty != Q4_TY_BF16 && rt->d_xn_q8) {
      if (skip_norm < 2) q4_launch_quant_q8(rt, rt->d_xn, rt->d_xn_q8, M, hc_dim);
      xnq_arg = rt->d_xn_q8;
    }
    unsigned gx = (unsigned)(hc_lr + (inj_arg ? hc : 0));
    if (M == 1 && rt->qc.fn_hc_down_m1_q8) {
      void* a[] = { (void*)&wd_use->ptr, &ty, &rt->d_xn, &xnq_arg, &rt->d_hc_lo_silu, &inj_arg, &hc_lr, &hc, &K_di };
      cuLaunchKernel(rt->qc.fn_hc_down_m1_q8, gx, 1, 1, 256, 1, 1, 0, rt->qc.stream, a, NULL);
    } else if (M >= 2 && M <= 7 && rt->qc.fn_hc_down_m7_wb) {
      void* a[] = { (void*)&wd_use->ptr, &ty, &rt->d_xn, &xnq_arg, &rt->d_hc_lo_silu, &inj_arg, &M, &hc_lr, &hc, &K_di };
      cuLaunchKernel(rt->qc.fn_hc_down_m7_wb, gx, 1, 1, 256, 1, 1, 0, rt->qc.stream, a, NULL);
    } else {
      void* a[] = { (void*)&wd_use->ptr, &ty, &rt->d_xn, &xnq_arg, &rt->d_hc_lo_silu, &inj_arg, &M, &hc_lr, &hc, &K_di };
      cuLaunchKernel(rt->qc.fn_hc_down_fused_q8_m5, gx, (unsigned)((M + 4) / 5), 1,
                     256, 1, 1, 0, rt->qc.stream, a, NULL);
    }
  } else if (w_di && w_di->ptr) {
    if (M >= 16 && rt->opts.use_dp4a_q8 && !rt->opts.exact_mode &&
        ((w_di->ty == Q4_TY_Q8_SPLIT && rt->qc.fn_gemm_q8_split_imma) ||
         (w_di->ty == Q4_TY_Q8_0 && rt->qc.fn_gemm_q8_0_imma) ||
         (w_di->ty == Q4_TY_Q5_K && rt->qc.fn_gemm_q5k_imma))) {
      CUdeviceptr xq_di = rt->d_x_q8;
      if (skip_norm >= 2 && rt->d_xn_q8) {
        xq_di = rt->d_xn_q8;
      } else {
        q4_launch_quant_q8(rt, rt->d_xn, rt->d_x_q8, M, hc_dim);
      }
      q4_launch_linear(rt, w_di, rt->d_xn, xq_di, rt->d_hc_lo_inj, M);
      int stride = hc_lr + hc;
      CUdeviceptr inj_in = rt->d_hc_lo_inj + (size_t)hc_lr * 4;
      void* a[] = { &rt->d_hc_lo_inj, &stride, &rt->d_hc_lo_silu, &inj_in, &stride, &out_inj, &M, &hc_lr, &hc };
      cuLaunchKernel(rt->qc.fn_hc_scale_silu_split, (unsigned)M, 1, 1, 256, 1, 1, 0, rt->qc.stream, a, NULL);
    } else if (M >= 16 && w_di->ty == Q4_TY_BF16 && !rt->opts.exact_mode && rt->qc.fn_gemm_bf16_hmma32) {
      int N_di = (int)w_di->N, K_di = (int)w_di->K;
      void* am[] = { (void*)&w_di->ptr, &rt->d_xn, &rt->d_hc_lo_inj, &M, &N_di, &K_di };
      cuLaunchKernel(rt->qc.fn_gemm_bf16_hmma32, (unsigned)((N_di + 31) / 32), (unsigned)((M + 31) / 32), 1,
                     128, 1, 1, 0, rt->qc.stream, am, NULL);
      int stride = hc_lr + hc;
      CUdeviceptr inj_in = rt->d_hc_lo_inj + (size_t)hc_lr * 4;
      void* a[] = { &rt->d_hc_lo_inj, &stride, &rt->d_hc_lo_silu, &inj_in, &stride, &out_inj, &M, &hc_lr, &hc };
      cuLaunchKernel(rt->qc.fn_hc_scale_silu_split, (unsigned)M, 1, 1, 256, 1, 1, 0, rt->qc.stream, a, NULL);
    } else if (M >= 2 && rt->qc.fn_hc_down_fused_m4) {
      int ty = (int)w_di->ty, K_di = hc_dim;
      void* a[] = { (void*)&w_di->ptr, &ty, &rt->d_xn, &rt->d_hc_lo_silu, &out_inj, &M, &hc_lr, &hc, &K_di };
      cuLaunchKernel(rt->qc.fn_hc_down_fused_m4, (unsigned)(hc_lr + (out_inj ? hc : 0)), (unsigned)((M + 3) / 4), 1,
                     256, 1, 1, 0, rt->qc.stream, a, NULL);
    } else if (rt->qc.fn_hc_down_fused) {
      int ty = (int)w_di->ty, K_di = hc_dim;
      void* a[] = { (void*)&w_di->ptr, &ty, &rt->d_xn, &rt->d_hc_lo_silu, &out_inj, &M, &hc_lr, &hc, &K_di };
      cuLaunchKernel(rt->qc.fn_hc_down_fused, (unsigned)(hc_lr + (out_inj ? hc : 0)), (unsigned)M, 1,
                     256, 1, 1, 0, rt->qc.stream, a, NULL);
    } else {
      q4_launch_linear(rt, w_di, rt->d_xn, 0, rt->d_hc_lo_inj, M);
      int stride = hc_lr + hc;
      CUdeviceptr inj_in = rt->d_hc_lo_inj + (size_t)hc_lr * 4;
      void* a[] = { &rt->d_hc_lo_inj, &stride, &rt->d_hc_lo_silu, &inj_in, &stride, &out_inj, &M, &hc_lr, &hc };
      cuLaunchKernel(rt->qc.fn_hc_scale_silu_split, (unsigned)M, 1, 1, 256, 1, 1, 0, rt->qc.stream, a, NULL);
    }
  } else if (w_down && w_down->ptr && !(w_inj && w_inj->ptr && out_inj)) {
    CUdeviceptr null_inj = 0;
    if (M >= 16 && w_down->ty == Q4_TY_BF16 && !rt->opts.exact_mode && rt->qc.fn_gemm_bf16_hmma32) {
      int N_dn = (int)w_down->N, K_dn = (int)w_down->K;
      void* am[] = { (void*)&w_down->ptr, &rt->d_xn, &rt->d_hc_lo_inj, &M, &N_dn, &K_dn };
      cuLaunchKernel(rt->qc.fn_gemm_bf16_hmma32, (unsigned)((N_dn + 31) / 32), (unsigned)((M + 31) / 32), 1,
                     128, 1, 1, 0, rt->qc.stream, am, NULL);
      int s_lo = hc_lr, s_inj = hc;
      void* a[] = { &rt->d_hc_lo_inj, &s_lo, &rt->d_hc_lo_silu, &null_inj, &s_inj, &null_inj, &M, &hc_lr, &hc };
      cuLaunchKernel(rt->qc.fn_hc_scale_silu_split, (unsigned)M, 1, 1, 256, 1, 1, 0, rt->qc.stream, a, NULL);
    } else if (M >= 2 && rt->qc.fn_hc_down_fused_m4) {
      int ty = (int)w_down->ty, K_dn = hc_dim;
      void* a[] = { (void*)&w_down->ptr, &ty, &rt->d_xn, &rt->d_hc_lo_silu, &null_inj, &M, &hc_lr, &hc, &K_dn };
      cuLaunchKernel(rt->qc.fn_hc_down_fused_m4, (unsigned)hc_lr, (unsigned)((M + 3) / 4), 1,
                     256, 1, 1, 0, rt->qc.stream, a, NULL);
    } else if (rt->qc.fn_hc_down_fused) {
      int ty = (int)w_down->ty, K_dn = hc_dim;
      void* a[] = { (void*)&w_down->ptr, &ty, &rt->d_xn, &rt->d_hc_lo_silu, &null_inj, &M, &hc_lr, &hc, &K_dn };
      cuLaunchKernel(rt->qc.fn_hc_down_fused, (unsigned)hc_lr, (unsigned)M, 1,
                     256, 1, 1, 0, rt->qc.stream, a, NULL);
    } else {
      q4_launch_linear(rt, w_down, rt->d_xn, 0, rt->d_hc_lo_inj, M);
      int s_lo = hc_lr, s_inj = hc;
      void* a[] = { &rt->d_hc_lo_inj, &s_lo, &rt->d_hc_lo_silu, &null_inj, &s_inj, &null_inj, &M, &hc_lr, &hc };
      cuLaunchKernel(rt->qc.fn_hc_scale_silu_split, (unsigned)M, 1, 1, 256, 1, 1, 0, rt->qc.stream, a, NULL);
    }
  } else {
    if (w_down && w_down->ptr) q4_launch_linear(rt, w_down, rt->d_xn, 0, rt->d_hc_lo_inj, M);
    CUdeviceptr inj_src = 0;
    if (w_inj && w_inj->ptr && out_inj) {
      q4_launch_linear(rt, w_inj, rt->d_xn, 0, out_inj, M);
      inj_src = out_inj;
    }
    int s_lo = hc_lr, s_inj = hc;
    void* a[] = { &rt->d_hc_lo_inj, &s_lo, &rt->d_hc_lo_silu, &inj_src, &s_inj, &out_inj, &M, &hc_lr, &hc };
    cuLaunchKernel(rt->qc.fn_hc_scale_silu_split, (unsigned)M, 1, 1, 256, 1, 1, 0, rt->qc.stream, a, NULL);
  }

  // 3+4. Wave-9B 32-Warp/CTA Weight-Broadcast M=2..7 HC_UP + Pre-Mix + Inline Q8_1 (9.4us, 0 extra quant launch!)
  if (M >= 2 && M <= 7 && !rt->opts.exact_mode && hc == 4 && hc_lr == 256 && (D & 31) == 0 &&
      rt->qc.fn_hc_up_pre_mix_q8_inline_m5 &&
      (w_up->ty == Q4_TY_Q6_K || w_up->ty == Q4_TY_Q6_K_SPLIT || w_up->ty == Q4_TY_Q8_SPLIT || w_up->ty == Q4_TY_Q5_K)) {
    int ty = (int)w_up->ty;
    void* a[] = { (void*)&w_up->ptr, &ty, &rt->d_hc_lo_silu, &rt->d_xn, &out_mixed, &out_q8, &M, &hc, &D };
    cuLaunchKernel(rt->qc.fn_hc_up_pre_mix_q8_inline_m5, (unsigned)(D / 32), 1, 1,
                   1024, 1, 1, 0, rt->qc.stream, a, NULL);
    return out_q8 != 0 ? 1 : 0;
  }
  // Wave-6B 32-Warp/CTA ZERO-LOOP Fused HC_UP + Pre-Mix + INLINE Q8_1 Quantize (or opt-in 512-CTA HC_M1 A/B!)
  if (M == 1 && rt->qc.prefer_hc_m1 && !rt->opts.exact_mode && hc == 4 && hc_lr == 256 && rt->qc.fn_hc_up_pre_mix_q8_m1 &&
      (w_up->ty == Q4_TY_Q6_K || w_up->ty == Q4_TY_Q6_K_SPLIT || w_up->ty == Q4_TY_Q8_SPLIT || w_up->ty == Q4_TY_Q5_K || w_up->ty == Q4_TY_BF16)) {
    int ty = (int)w_up->ty;
    void* a[] = { (void*)&w_up->ptr, &ty, &rt->d_hc_lo_silu, &rt->d_xn, &out_mixed, &hc, &D };
    cuLaunchKernel(rt->qc.fn_hc_up_pre_mix_q8_m1, (unsigned)((D + 3) / 4), 1, 1,
                   128, 1, 1, 0, rt->qc.stream, a, NULL);
    if (out_q8) { q4_launch_quant_q8(rt, out_mixed, out_q8, 1, D); return 1; }
    return 0;
  }
  if (M <= 5 && !rt->opts.exact_mode && hc == 4 && hc_lr == 256 && (D & 31) == 0 && out_q8 != 0 &&
      rt->qc.fn_hc_up_pre_mix_q8_inline &&
      (w_up->ty == Q4_TY_Q6_K || w_up->ty == Q4_TY_Q6_K_SPLIT || w_up->ty == Q4_TY_Q8_SPLIT || w_up->ty == Q4_TY_Q5_K || w_up->ty == Q4_TY_BF16)) {
    int ty = (int)w_up->ty;
    void* a[] = { (void*)&w_up->ptr, &ty, &rt->d_hc_lo_silu, &rt->d_xn, &out_mixed, &out_q8, &M, &hc, &D };
    cuLaunchKernel(rt->qc.fn_hc_up_pre_mix_q8_inline, (unsigned)(D / 32), (unsigned)M, 1,
                   1024, 1, 1, 0, rt->qc.stream, a, NULL);
    return 1;
  }
  // Wave-5.4 Zero-Stack 512-CTA High-Occupancy Single-Pass HC_UP + Pre-Mix (when out_q8 == 0)!
  if (M == 1 && !rt->opts.exact_mode && hc == 4 && hc_lr == 256 && rt->qc.fn_hc_up_pre_mix_q8_m1 &&
      (w_up->ty == Q4_TY_Q6_K || w_up->ty == Q4_TY_Q6_K_SPLIT || w_up->ty == Q4_TY_Q8_SPLIT || w_up->ty == Q4_TY_Q5_K || w_up->ty == Q4_TY_BF16)) {
    int ty = (int)w_up->ty;
    void* a[] = { (void*)&w_up->ptr, &ty, &rt->d_hc_lo_silu, &rt->d_xn, &out_mixed, &hc, &D };
    cuLaunchKernel(rt->qc.fn_hc_up_pre_mix_q8_m1, (unsigned)((D + 3) / 4), 1, 1,
                   128, 1, 1, 0, rt->qc.stream, a, NULL);
    if (out_q8) { q4_launch_quant_q8(rt, out_mixed, out_q8, 1, D); return 1; }
    return 0;
  }
  if (M <= 5 && !rt->opts.exact_mode && hc == 4 && hc_lr == 256 && rt->qc.fn_hc_up_pre_mix_q8_m5 &&
      (w_up->ty == Q4_TY_Q6_K || w_up->ty == Q4_TY_Q8_SPLIT || w_up->ty == Q4_TY_Q5_K || w_up->ty == Q4_TY_BF16)) {
    int ty = (int)w_up->ty;
    CUdeviceptr null_q8 = 0;
    void* a[] = { (void*)&w_up->ptr, &ty, &rt->d_hc_lo_silu, &rt->d_xn, &out_mixed, &null_q8, &M, &hc, &D, &hc_lr };
    cuLaunchKernel(rt->qc.fn_hc_up_pre_mix_q8_m5, (unsigned)((D + 3) / 4), (unsigned)((M + 4) / 5), 1,
                   128, 1, 1, 0, rt->qc.stream, a, NULL);
    if (out_q8) { q4_launch_quant_q8(rt, out_mixed, out_q8, M, D); return 1; }
    return 0;
  }
  if (M == 1 && rt->qc.fn_hc_up_pre_mix) {
    int ty = (int)w_up->ty;
    void* a[] = { (void*)&w_up->ptr, &ty, &rt->d_hc_lo_silu, &rt->d_xn, &out_mixed, &M, &hc, &D, &hc_lr };
    cuLaunchKernel(rt->qc.fn_hc_up_pre_mix, (unsigned)((D + 3) / 4), 1, 1, 128, 1, 1, 0, rt->qc.stream, a, NULL);
    return 0;
  }
  {
    CUdeviceptr lo_q8 = 0;
    if (M >= 16 && rt->opts.use_dp4a_q8 && !rt->opts.exact_mode &&
        (w_up->ty == Q4_TY_Q8_SPLIT || w_up->ty == Q4_TY_Q8_0 || w_up->ty == Q4_TY_Q6_K || w_up->ty == Q4_TY_Q6_K_SPLIT || w_up->ty == Q4_TY_Q4_K)) {
      q4_launch_quant_q8(rt, rt->d_hc_lo_silu, rt->d_x_q8, M, hc_lr);
      lo_q8 = rt->d_x_q8;
    }
    q4_launch_linear(rt, w_up, rt->d_hc_lo_silu, lo_q8, rt->d_hc_gate, M);
    if (out_q8 != 0 && !rt->opts.exact_mode && (D & 255) == 0 && rt->qc.fn_hc_pre_mix_q8) {
      void* a[] = { &rt->d_xn, &rt->d_hc_gate, &out_mixed, &out_q8, &M, &hc, &D };
      cuLaunchKernel(rt->qc.fn_hc_pre_mix_q8, (unsigned)(D / 256), (unsigned)M, 1, 256, 1, 1, 0, rt->qc.stream, a, NULL);
      return 1;
    }
    void* a[] = { &rt->d_xn, &rt->d_hc_gate, &out_mixed, &M, &hc, &D };
    cuLaunchKernel(rt->qc.fn_hc_pre_mix, (unsigned)((D + 255) / 256), (unsigned)M, 1, 256, 1, 1, 0, rt->qc.stream, a, NULL);
    return 0;
  }
}

static inline int q4_run_hc_mix_ex(Q4Runtime* rt, CUdeviceptr res_hc, CUdeviceptr w_norm,
                                   const Q4DevMat* w_di, const Q4DevMat* w_down, const Q4DevMat* w_inj,
                                   const Q4DevMat* w_up, CUdeviceptr out_mixed, CUdeviceptr out_inj,
                                   CUdeviceptr out_q8, int M) {
  return q4_run_hc_mix_ex2(rt, res_hc, w_norm, w_di, w_down, w_inj, w_up, out_mixed, out_inj, out_q8, M, 0);
}

static inline void q4_run_hc_mix(Q4Runtime* rt, CUdeviceptr res_hc, CUdeviceptr w_norm,
                                 const Q4DevMat* w_di, const Q4DevMat* w_down, const Q4DevMat* w_inj,
                                 const Q4DevMat* w_up, CUdeviceptr out_mixed, CUdeviceptr out_inj, int M) {
  (void)q4_run_hc_mix_ex(rt, res_hc, w_norm, w_di, w_down, w_inj, w_up, out_mixed, out_inj, 0, M);
}

static inline void q4_run_hc_combine(Q4Runtime* rt, CUdeviceptr res_hc, CUdeviceptr block_out, CUdeviceptr inj, int M) {
  const Q4HParams* hp = &rt->meta.hp;
  int D = hp->n_embd, hc = hp->hc_count;
  void* a[] = { &res_hc, &block_out, &inj, &M, &hc, &D };
  cuLaunchKernel(rt->qc.fn_hc_combine, (unsigned)((D + 255) / 256), (unsigned)(M * hc), 1, 256, 1, 1, 0, rt->qc.stream, a, NULL);
}

// Wave-2.5: stripe across ALL 3*n_miss (gate, up, down) slices so even single-miss (n_miss==1) runs 3-way parallel!
static inline void q4_pread_do_slice(const Q4LayerDev* L, const int32_t* miss_eids,
                                     uint8_t** dst_ptrs, int n_miss, int tid, int n_thr) {
  size_t gb = (size_t)L->exp_gate_bytes, ub = (size_t)L->exp_up_bytes, db = (size_t)L->exp_down_bytes;
  int total_jobs = n_miss * 3;
  for (int j = tid; j < total_jobs; j += n_thr) {
    int u = j / 3, part = j % 3;
    int32_t eid = miss_eids[u];
    uint8_t* dst_h = dst_ptrs[u];
    if (part == 0) {
      if (L->gate_mm) memcpy(dst_h, L->gate_mm + (size_t)eid * gb, gb);
      else q4_pread_exact(L->gate_fd, dst_h, gb, L->gate_off + (uint64_t)eid * gb);
    } else if (part == 1) {
      if (L->up_mm) memcpy(dst_h + gb, L->up_mm + (size_t)eid * ub, ub);
      else q4_pread_exact(L->up_fd, dst_h + gb, ub, L->up_off + (uint64_t)eid * ub);
    } else {
      if (L->down_mm) memcpy(dst_h + gb + ub, L->down_mm + (size_t)eid * db, db);
      else q4_pread_exact(L->down_fd, dst_h + gb + ub, db, L->down_off + (uint64_t)eid * db);
    }
  }
}

static void* q4_pread_pool_thread(void* arg) {
  Q4PreadPoolArg* a = (Q4PreadPoolArg*)arg;
  Q4PreadPool* p = a->pool;
  int tid = a->tid;
  uint64_t my_gen = 0;
  for (;;) {
    pthread_mutex_lock(&p->mu);
    while (!p->shutdown && p->gen == my_gen) pthread_cond_wait(&p->cv_work, &p->mu);
    if (p->shutdown) { pthread_mutex_unlock(&p->mu); break; }
    my_gen = p->gen;
    const Q4LayerDev* L = p->L;
    const int32_t* eids = p->miss_eids;
    uint8_t** dsts = p->dst_ptrs;
    int nm = p->n_miss, nt = p->n_thr, mode = p->mode;
    Q4PleTable* ple = p->ple;
    const int32_t* ple_rids = p->ple_rids;
    uint8_t* ple_raw_buf = p->ple_raw_buf;
    float** ple_dsts = p->ple_dsts;
    pthread_mutex_unlock(&p->mu);

    if (tid < nt) {
      if (mode == 0) {
        q4_pread_do_slice(L, eids, dsts, nm, tid, nt);
      } else {
        size_t rb = ple->row_bytes;
        int hd = (int)ple->head_dim;
        for (int j = tid; j < nm; j += nt) {
          uint8_t* raw = ple_raw_buf + (size_t)j * rb;
          q4_pread_exact(ple->fd, raw, rb, ple->base_off + (uint64_t)ple_rids[j] * rb);
          q4_ple_dequant_row(raw, ple->ty, hd, ple->scale, ple_dsts[j]);
        }
      }
    }

    pthread_mutex_lock(&p->mu);
    if (tid < nt) {
      p->active_workers--;
      if (p->active_workers == 0) pthread_cond_signal(&p->cv_done);
    }
    pthread_mutex_unlock(&p->mu);
  }
  return NULL;
}

static inline void q4_pread_pool_run(Q4Runtime* rt, const Q4LayerDev* L, const int32_t* eids, uint8_t** dsts, int n_miss) {
  if (n_miss <= 0) return;
  // Submit parallel kernel readahead for all 3*n_miss slices upfront (#47)!
#ifdef POSIX_FADV_WILLNEED
  if (!L->gate_mm) {
    size_t gb = (size_t)L->exp_gate_bytes, ub = (size_t)L->exp_up_bytes, db = (size_t)L->exp_down_bytes;
    for (int u = 0; u < n_miss; u++) {
      int32_t eid = eids[u];
      posix_fadvise(L->gate_fd, (off_t)(L->gate_off + (uint64_t)eid * gb), (off_t)gb, POSIX_FADV_WILLNEED);
      posix_fadvise(L->up_fd,   (off_t)(L->up_off   + (uint64_t)eid * ub), (off_t)ub, POSIX_FADV_WILLNEED);
      posix_fadvise(L->down_fd, (off_t)(L->down_off + (uint64_t)eid * db), (off_t)db, POSIX_FADV_WILLNEED);
    }
  }
#endif
  Q4PreadPool* p = &rt->pread_pool;
  if (!p->started) {
    pthread_mutex_init(&p->mu, NULL);
    pthread_cond_init(&p->cv_work, NULL);
    pthread_cond_init(&p->cv_done, NULL);
    p->started = 1;
    for (int i = 0; i < Q4_PREAD_WORKERS; i++) {
      rt->pread_args[i].pool = p;
      rt->pread_args[i].tid = i + 1;
      pthread_create(&p->th[i], NULL, q4_pread_pool_thread, &rt->pread_args[i]);
    }
  }
  int total_jobs = n_miss * 3;
  int n_thr = total_jobs < (Q4_PREAD_WORKERS + 1) ? total_jobs : (Q4_PREAD_WORKERS + 1);
  pthread_mutex_lock(&p->mu);
  p->mode = 0;
  p->L = L; p->miss_eids = eids; p->dst_ptrs = dsts; p->n_miss = n_miss; p->n_thr = n_thr;
  p->active_workers = n_thr - 1;
  p->gen++;
  pthread_cond_broadcast(&p->cv_work);
  pthread_mutex_unlock(&p->mu);

  q4_pread_do_slice(L, eids, dsts, n_miss, 0, n_thr);

  pthread_mutex_lock(&p->mu);
  while (p->active_workers > 0) pthread_cond_wait(&p->cv_done, &p->mu);
  pthread_mutex_unlock(&p->mu);
}

// 4-thread parallel PLE/Engram batch gather for prefill (4x NVMe QD + 4x CPU IQ4_NL dequant!)
static inline int q4_ple_gather_batch_par(Q4Runtime* rt, const int32_t* tokens, int M,
                                          int32_t* prev_hist, float* out_f32) {
  Q4PleTable* ple = &rt->meta.ple;
  const Q4HParams* hp = &rt->meta.hp;
  if (M < 16 || ple->disabled || ple->fd < 0 || !ple->slots || ple->n_sets == 0) {
    return q4_ple_gather_batch(ple, hp, tokens, M, prev_hist, out_f32);
  }
  int n_heads = hp->ple_n_heads, hd = hp->ple_head_dim, n_prev = hp->ple_ngram_size - 1;
  int max_jobs = M * n_heads;
  int32_t* miss_rids = (int32_t*)malloc((size_t)max_jobs * sizeof(int32_t));
  float**  miss_dsts = (float**)malloc((size_t)max_jobs * sizeof(float*));
  uint8_t* miss_raw  = (uint8_t*)malloc((size_t)max_jobs * ple->row_bytes);
  int n_miss = 0;
  int32_t rows[Q4_MAX_PLE_HEADS];
  for (int m = 0; m < M; m++) {
    int32_t tok = tokens[m];
    q4_ple_hash_rows(hp, tok, prev_hist, rows);
    float* base_dst = out_f32 + (size_t)m * (size_t)n_heads * (size_t)hd;
    for (int h = 0; h < n_heads; h++) {
      int32_t rid = rows[h];
      float* dst = base_dst + (size_t)h * (size_t)hd;
      if (rid < 0 || (uint64_t)rid >= ple->n_rows) { memset(dst, 0, (size_t)hd * 4); continue; }
      uint32_t hs = ((uint32_t)rid * 2654435761u) & ple->set_mask;
      Q4PleSlot* set = &ple->slots[hs * 4];
      int hit = -1;
      for (int w = 0; w < 4; w++) if (set[w].row_id == rid) { hit = w; break; }
      if (hit >= 0) {
        set[hit].stamp = ++ple->clock;
        ple->hits++;
        q4_ple_dequant_row(set[hit].raw, ple->ty, hd, ple->scale, dst);
      } else {
        miss_rids[n_miss] = rid;
        miss_dsts[n_miss] = dst;
        n_miss++;
      }
    }
    for (int s = n_prev - 1; s > 0; s--) prev_hist[s] = prev_hist[s - 1];
    if (n_prev > 0) prev_hist[0] = tok;
  }
  if (n_miss > 0) {
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
#ifdef POSIX_FADV_WILLNEED
    for (int i = 0; i < n_miss; i++) {
      posix_fadvise(ple->fd, (off_t)(ple->base_off + (uint64_t)miss_rids[i] * ple->row_bytes),
                    (off_t)ple->row_bytes, POSIX_FADV_WILLNEED);
    }
#endif
    Q4PreadPool* p = &rt->pread_pool;
    if (!p->started) {
      pthread_mutex_init(&p->mu, NULL);
      pthread_cond_init(&p->cv_work, NULL);
      pthread_cond_init(&p->cv_done, NULL);
      p->started = 1;
      for (int i = 0; i < Q4_PREAD_WORKERS; i++) {
        rt->pread_args[i].pool = p;
        rt->pread_args[i].tid = i + 1;
        pthread_create(&p->th[i], NULL, q4_pread_pool_thread, &rt->pread_args[i]);
      }
    }
    int n_thr = n_miss < (Q4_PREAD_WORKERS + 1) ? n_miss : (Q4_PREAD_WORKERS + 1);
    pthread_mutex_lock(&p->mu);
    p->mode = 1; p->ple = ple; p->ple_rids = miss_rids; p->ple_raw_buf = miss_raw;
    p->ple_dsts = miss_dsts; p->n_miss = n_miss; p->n_thr = n_thr;
    p->active_workers = n_thr - 1;
    p->gen++;
    pthread_cond_broadcast(&p->cv_work);
    pthread_mutex_unlock(&p->mu);
    for (int j = 0; j < n_miss; j += n_thr) {
      uint8_t* raw = miss_raw + (size_t)j * ple->row_bytes;
      q4_pread_exact(ple->fd, raw, ple->row_bytes, ple->base_off + (uint64_t)miss_rids[j] * ple->row_bytes);
      q4_ple_dequant_row(raw, ple->ty, hd, ple->scale, miss_dsts[j]);
    }
    pthread_mutex_lock(&p->mu);
    while (p->active_workers > 0) pthread_cond_wait(&p->cv_done, &p->mu);
    pthread_mutex_unlock(&p->mu);
    // Commit fetched rows into 4-way RAM LRU (single-threaded, zero race!)
    for (int i = 0; i < n_miss; i++) {
      int32_t rid = miss_rids[i];
      uint32_t hs = ((uint32_t)rid * 2654435761u) & ple->set_mask;
      Q4PleSlot* set = &ple->slots[hs * 4];
      int lru_i = 0;
      uint32_t min_st = set[0].stamp;
      for (int w = 0; w < 4; w++) {
        if (set[w].row_id == rid) { lru_i = w; break; }
        if (set[w].row_id < 0) { lru_i = w; break; }
        if (set[w].stamp < min_st) { min_st = set[w].stamp; lru_i = w; }
      }
      memcpy(set[lru_i].raw, miss_raw + (size_t)i * ple->row_bytes, ple->row_bytes);
      set[lru_i].row_id = rid;
      set[lru_i].stamp = ++ple->clock;
      ple->misses++;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    ple->nvme_read_ms += (t1.tv_sec - t0.tv_sec) * 1000.0 + (t1.tv_nsec - t0.tv_nsec) * 1e-6;
  }
  free(miss_rids); free(miss_dsts); free(miss_raw);
  return 0;
}

// ---- Resolve overflow layer experts through GPU LRU Cache + Async Copy Stream ----
static inline int q4_resolve_overflow_experts(Q4Runtime* rt, int il, int M) {
  Q4LayerDev* L = &rt->layers[il];
  Q4ExpLruCache* c = &rt->exp_lru;
  int K_used = rt->meta.hp.n_expert_used;
  int total = M * K_used;
  c->epoch++;
  if (c->epoch == 0) {
    for (int i = 0; i < c->n_slots; i++) c->meta[i].pin_epoch = 0;
    c->epoch = 1;
  }

  // First pass: update smooth exponential LFU-Decay score (0.995^t) & pin hits!
  c->touch_count += (uint64_t)M;
  if (c->use_lfu) {
    for (int m_i = 0; m_i < M; m_i++) c->decay_inv *= 1.0050251256f; // 1.0 / 0.995
    if (c->decay_inv > 1e12f) {
      float inv = 1.0f / c->decay_inv;
      for (int f = 0; f < Q4_MAX_LAYERS * 256; f++) c->score[f] *= inv;
      c->decay_inv = 1.0f;
    }
  }
  int32_t slot_map[Q4_M_MAX * 8];
  int32_t miss_eids[Q4_M_MAX * 8];
  int n_miss_uniq = 0;
  for (int i = 0; i < total; i++) {
    int32_t eid = rt->h_top_ids[i];
    int32_t key = (il << 16) | eid;
    int fi = il * 256 + (eid & 0xFF);
    if (c->score) c->score[fi] += c->decay_inv;
    int32_t s = q4_lru_ht_find(c, key);
    if (s >= 0) {
      c->meta[s].pin_epoch = c->epoch;
      if (c->last_use) c->last_use[s] = c->epoch;
      q4_lru_touch(c, s);
      c->hits++;
      slot_map[i] = s;
    } else {
      slot_map[i] = -1;
      int seen = 0;
      for (int j = 0; j < n_miss_uniq; j++) if (miss_eids[j] == eid) { seen = 1; break; }
      if (!seen) miss_eids[n_miss_uniq++] = eid;
    }
  }

  // Second pass: transfer each unique missed expert once via pinned staging ring + copy_stream!
  // Chunk into batches <= c->n_stage so multi-miss NVMe reads run in parallel across 4 threads!
  int any_copy = 0;
  size_t gb = (size_t)L->exp_gate_bytes, ub = (size_t)L->exp_up_bytes, db = (size_t)L->exp_down_bytes;
  size_t tot_b = gb + ub + db;
  int32_t miss_victims[Q4_M_MAX * 8];
  for (int u = 0; u < n_miss_uniq; u++) {
    int32_t eid = miss_eids[u];
    int32_t key = (il << 16) | eid;
    int32_t victim = q4_lru_pick_victim(c);
    int32_t old_key = c->meta[victim].key;
    c->meta[victim].key = key;
    c->meta[victim].pin_epoch = c->epoch;
    if (c->last_use) c->last_use[victim] = c->epoch;
    c->meta[victim].up_off = L->exp_gate_bytes;
    c->meta[victim].dn_off = L->exp_gate_bytes + L->exp_up_bytes;
    q4_lru_ht_insert(c, key, victim);
    q4_lru_touch(c, victim);
    c->misses++;
    miss_victims[u] = victim;
    // Mirror eviction & insertion to tiny GPU LRU lookup tables on copy_stream!
    if (c->d_layer_slot && c->h_layer_slot) {
      if (old_key >= 0) {
        int old_fi = ((old_key >> 16) * 256) + (old_key & 0xFF);
        if (old_fi >= 0 && old_fi < Q4_MAX_LAYERS * 256) {
          c->h_layer_slot[old_fi] = -1;
          cuMemcpyHtoDAsync(c->d_layer_slot + (size_t)old_fi * 4u, &c->h_layer_slot[old_fi], 4, rt->qc.copy_stream);
        }
      }
      int new_fi = il * 256 + (eid & 0xFF);
      c->h_layer_slot[new_fi] = victim;
      cuMemcpyHtoDAsync(c->d_layer_slot + (size_t)new_fi * 4u, &c->h_layer_slot[new_fi], 4, rt->qc.copy_stream);
      CUdeviceptr vbase = c->d_pool + (size_t)victim * c->slot_bytes;
      c->h_slot_ptrs[victim].gate_ptr = (uint64_t)vbase;
      c->h_slot_ptrs[victim].up_ptr   = (uint64_t)(vbase + c->meta[victim].up_off);
      c->h_slot_ptrs[victim].down_ptr = (uint64_t)(vbase + c->meta[victim].dn_off);
      cuMemcpyHtoDAsync(c->d_slot_ptrs + (size_t)victim * sizeof(Q4ExpPtr), &c->h_slot_ptrs[victim], sizeof(Q4ExpPtr), rt->qc.copy_stream);
    }
  }

  int off = 0;
  while (off < n_miss_uniq) {
    int chunk = n_miss_uniq - off;
    if (chunk > c->n_stage) chunk = c->n_stage;
    uint8_t* dst_ptrs[64];
    int st_ids[64];
    for (int k = 0; k < chunk; k++) {
      int st_i = c->stage_cursor;
      c->stage_cursor = (c->stage_cursor + 1) % c->n_stage;
      cuEventSynchronize(c->stage_ev[st_i]);
      st_ids[k] = st_i;
      dst_ptrs[k] = c->h_stage + (size_t)st_i * c->slot_bytes;
    }
    q4_pread_pool_run(rt, L, miss_eids + off, dst_ptrs, chunk);
    for (int k = 0; k < chunk; k++) {
      CUdeviceptr dst_d = c->d_pool + (size_t)miss_victims[off + k] * c->slot_bytes;
      cuMemcpyHtoDAsync(dst_d, dst_ptrs[k], tot_b, rt->qc.copy_stream);
      cuEventRecord(c->stage_ev[st_ids[k]], rt->qc.copy_stream);
      c->pcie_bytes += tot_b;
      any_copy = 1;
    }
    off += chunk;
  }

  // Fill active expert table [M * 8]
  for (int i = 0; i < total; i++) {
    int32_t s = slot_map[i];
    if (s < 0) s = q4_lru_ht_find(c, (il << 16) | rt->h_top_ids[i]);
    CUdeviceptr base = c->d_pool + (size_t)s * c->slot_bytes;
    rt->h_active_exp[i].gate_ptr = (uint64_t)base;
    rt->h_active_exp[i].up_ptr   = (uint64_t)(base + c->meta[s].up_off);
    rt->h_active_exp[i].down_ptr = (uint64_t)(base + c->meta[s].dn_off);
  }
  if (any_copy) {
    cuMemcpyHtoDAsync(rt->d_active_exp, rt->h_active_exp, (size_t)total * sizeof(Q4ExpPtr), rt->qc.copy_stream);
    cuEventRecord(rt->ev_exp, rt->qc.copy_stream);
  } else {
    // 84% hit fast-path: zero misses -> avoid copy_stream + event cross-stream sync completely!
    cuMemcpyHtoDAsync(rt->d_active_exp, rt->h_active_exp, (size_t)total * sizeof(Q4ExpPtr), rt->qc.stream);
  }
  return any_copy;
}

// ---- Debug trace helper (--dump-trace) --------------------------------------
static inline void q4_trace_tensor(Q4Runtime* rt, const char* tag, CUdeviceptr dp, int n) {
  if (!rt->opts.dump_trace) return;
  cuStreamSynchronize(rt->qc.stream);
  float* b = (float*)malloc((size_t)n * 4);
  cuMemcpyDtoH(b, dp, (size_t)n * 4);
  double ss = 0.0, sm = 0.0;
  for (int i = 0; i < n; i++) { ss += (double)b[i] * (double)b[i]; sm += (double)b[i]; }
  fprintf(stderr, "  TRACE %-22s sum=%12.6f l2=%9.5f | [%.4f, %.4f, %.4f, %.4f]\n",
    tag, sm, sqrt(ss), b[0], b[1], b[2], b[3]);
  free(b);
}

static inline int q4_trace_layer_match(int il) {
  static int init = 0, target = -99;
  if (!init) {
    init = 1;
    const char* s = getenv("LLB_Q4_TRACE_LAYER");
    if (s && *s) target = atoi(s);
    else if (getenv("LLB_Q4_TRACE_BLK0")) target = -2; // layers 0..1
  }
  if (target == -2) return (il <= 1);
  return (il == target);
}

// ---- Run Single QSA Attention + Indexer Block (trunk QSA or MTP blk.40) -----
static inline void q4_run_qsa_layer_ex2(Q4Runtime* rt, int il, int pos0, int M, int cur_q8_ready, int kv_only) {
  const Q4HParams* hp = &rt->meta.hp;
  Q4LayerDev* L = &rt->layers[il];
  int D = hp->n_embd;
  CUdeviceptr x_q8 = 0;
  if (rt->opts.use_dp4a_q8) {
    if (!cur_q8_ready) q4_launch_quant_q8(rt, rt->d_cur, rt->d_x_q8, M, D);
    x_q8 = rt->d_x_q8;
  }
  // 1. Q [M, 8192] (skipped in kv_only!), K [M, 512], V [M, 512], Indexer K raw [M, 128]
  if (kv_only) {
    q4_launch_linear(rt, &L->wk, rt->d_cur, x_q8, rt->d_qsa_k, M);
    q4_launch_linear(rt, &L->wv, rt->d_cur, x_q8, rt->d_qsa_v, M);
    if (L->idx_k_proj.ptr) {
      q4_launch_linear(rt, &L->idx_k_proj, rt->d_cur, 0, rt->d_idx_k_raw, M);
    }
  } else if (M == 1 && x_q8 != 0 && !rt->opts.exact_mode && rt->qc.fn_qsa_qkv_idx_proj_m1 &&
      L->wq.ty == L->wk.ty && L->wq.ty == L->wv.ty &&
      (L->wq.ty == Q4_TY_Q8_SPLIT || L->wq.ty == Q4_TY_Q5_K || L->wq.ty == Q4_TY_Q4_K) &&
      (!L->idx_k_proj.ptr || L->idx_k_proj.ty == Q4_TY_F32 || L->idx_k_proj.ty == Q4_TY_BF16 || L->idx_k_proj.ty == Q4_TY_Q8_SPLIT)) {
    int ty_qkv = (int)L->wq.ty;
    int ty_i   = L->idx_k_proj.ptr ? (int)L->idx_k_proj.ty : 0;
    int Nq = (int)L->wq.N, Nk = (int)L->wk.N, Nv = (int)L->wv.N;
    int Ni = L->idx_k_proj.ptr ? (int)L->idx_k_proj.N : 0;
    CUdeviceptr wi_ptr = L->idx_k_proj.ptr;
    CUdeviceptr yi_ptr = L->idx_k_proj.ptr ? rt->d_idx_k_raw : 0;
    unsigned gx = (unsigned)((Nq + 3) / 4 + (Nk + 3) / 4 + (Nv + 3) / 4 + (Ni > 0 ? (Ni + 3) / 4 : 0));
    void* aq[] = { &L->wq.ptr, &L->wk.ptr, &L->wv.ptr, &ty_qkv, &wi_ptr, &ty_i,
                   &rt->d_cur, &x_q8, &rt->d_qkvz, &rt->d_qsa_k, &rt->d_qsa_v, &yi_ptr,
                   &Nq, &Nk, &Nv, &Ni, &D };
    cuLaunchKernel(rt->qc.fn_qsa_qkv_idx_proj_m1, gx, 1, 1, 128, 1, 1, 0, rt->qc.stream, aq, NULL);
  } else if (M >= 2 && M <= 7 && x_q8 != 0 && !rt->opts.exact_mode && rt->qc.fn_qsa_qkv_idx_proj_m7_q8 &&
      L->wq.ty == Q4_TY_Q8_SPLIT && L->wk.ty == Q4_TY_Q8_SPLIT && L->wv.ty == Q4_TY_Q8_SPLIT &&
      (!L->idx_k_proj.ptr || L->idx_k_proj.ty == Q4_TY_BF16)) {
    int Nq = (int)L->wq.N, Nk = (int)L->wk.N, Nv = (int)L->wv.N;
    int Ni = L->idx_k_proj.ptr ? (int)L->idx_k_proj.N : 0;
    CUdeviceptr wi_ptr = L->idx_k_proj.ptr;
    CUdeviceptr yi_ptr = L->idx_k_proj.ptr ? rt->d_idx_k_raw : 0;
    unsigned gx = (unsigned)((Nq + 3) / 4 + (Nk + 3) / 4 + (Nv + 3) / 4 + (Ni > 0 ? (Ni + 3) / 4 : 0));
    void* aq[] = { &L->wq.ptr, &L->wk.ptr, &L->wv.ptr, &wi_ptr,
                   &rt->d_cur, &x_q8, &rt->d_qkvz, &rt->d_qsa_k, &rt->d_qsa_v, &yi_ptr,
                   &M, &Nq, &Nk, &Nv, &Ni, &D };
    cuLaunchKernel(rt->qc.fn_qsa_qkv_idx_proj_m7_q8, gx, 1, 1, 128, 1, 1, 0, rt->qc.stream, aq, NULL);
  } else if (M >= 2 && M <= 7 && x_q8 != 0 && !rt->opts.exact_mode && rt->qc.fn_qsa_qkv_idx_proj_m7 &&
      L->wq.ty == L->wk.ty && L->wq.ty == L->wv.ty &&
      (L->wq.ty == Q4_TY_Q8_SPLIT || L->wq.ty == Q4_TY_Q5_K || L->wq.ty == Q4_TY_Q4_K) &&
      (!L->idx_k_proj.ptr || L->idx_k_proj.ty == Q4_TY_F32 || L->idx_k_proj.ty == Q4_TY_BF16 || L->idx_k_proj.ty == Q4_TY_Q8_SPLIT)) {
    int ty_qkv = (int)L->wq.ty;
    int ty_i   = L->idx_k_proj.ptr ? (int)L->idx_k_proj.ty : 0;
    int Nq = (int)L->wq.N, Nk = (int)L->wk.N, Nv = (int)L->wv.N;
    int Ni = L->idx_k_proj.ptr ? (int)L->idx_k_proj.N : 0;
    CUdeviceptr wi_ptr = L->idx_k_proj.ptr;
    CUdeviceptr yi_ptr = L->idx_k_proj.ptr ? rt->d_idx_k_raw : 0;
    unsigned gx = (unsigned)((Nq + 1) / 2 + (Nk + 1) / 2 + (Nv + 1) / 2 + (Ni > 0 ? (Ni + 1) / 2 : 0));
    void* aq[] = { &L->wq.ptr, &L->wk.ptr, &L->wv.ptr, &ty_qkv, &wi_ptr, &ty_i,
                   &rt->d_cur, &x_q8, &rt->d_qkvz, &rt->d_qsa_k, &rt->d_qsa_v, &yi_ptr,
                   &M, &Nq, &Nk, &Nv, &Ni, &D };
    cuLaunchKernel(rt->qc.fn_qsa_qkv_idx_proj_m7, gx, 1, 1, 64, 1, 1, 0, rt->qc.stream, aq, NULL);
  } else if (M >= 1 && M <= 3 && x_q8 != 0 && !rt->opts.exact_mode && rt->qc.fn_qsa_qkv_idx_proj &&
      L->wq.ty == L->wk.ty && L->wq.ty == L->wv.ty &&
      (L->wq.ty == Q4_TY_Q8_SPLIT || L->wq.ty == Q4_TY_Q4_K) &&
      (!L->idx_k_proj.ptr || L->idx_k_proj.ty == Q4_TY_F32 || L->idx_k_proj.ty == Q4_TY_BF16 || L->idx_k_proj.ty == Q4_TY_Q8_SPLIT)) {
    int ty_qkv = (int)L->wq.ty;
    int ty_i   = L->idx_k_proj.ptr ? (int)L->idx_k_proj.ty : 0;
    int Nq = (int)L->wq.N, Nk = (int)L->wk.N, Nv = (int)L->wv.N;
    int Ni = L->idx_k_proj.ptr ? (int)L->idx_k_proj.N : 0;
    CUdeviceptr wi_ptr = L->idx_k_proj.ptr;
    CUdeviceptr yi_ptr = L->idx_k_proj.ptr ? rt->d_idx_k_raw : 0;
    unsigned gx = (unsigned)((Nq + 3) / 4 + (Nk + 3) / 4 + (Nv + 3) / 4 + (Ni > 0 ? (Ni + 3) / 4 : 0));
    void* aq[] = { &L->wq.ptr, &L->wk.ptr, &L->wv.ptr, &ty_qkv, &wi_ptr, &ty_i,
                   &rt->d_cur, &x_q8, &rt->d_qkvz, &rt->d_qsa_k, &rt->d_qsa_v, &yi_ptr,
                   &M, &Nq, &Nk, &Nv, &Ni, &D };
    cuLaunchKernel(rt->qc.fn_qsa_qkv_idx_proj, gx, 1, 1, 128, 1, 1, 0, rt->qc.stream, aq, NULL);
  } else {
    q4_launch_linear(rt, &L->wq, rt->d_cur, x_q8, rt->d_qkvz, M);
    q4_launch_linear(rt, &L->wk, rt->d_cur, x_q8, rt->d_qsa_k, M);
    q4_launch_linear(rt, &L->wv, rt->d_cur, x_q8, rt->d_qsa_v, M);
    if (L->idx_k_proj.ptr) {
      q4_launch_linear(rt, &L->idx_k_proj, rt->d_cur, 0, rt->d_idx_k_raw, M);
    }
  }
  // 2. Fused Q/gate split + Q/K RMSNorm + partial NeoX IMRoPE + KV cache write
  int dpos_mode = (rt->in_graph_capture && rt->use_dpos_graph);
  CUdeviceptr d_q = rt->d_gdn_conv;
  CUdeviceptr d_gate = rt->d_gdn_conv + (size_t)M * hp->n_head * hp->head_dim * 4;
  {
    int nh = kv_only ? 0 : hp->n_head, nkv = hp->n_head_kv, hd = hp->head_dim, rd = hp->n_rot;
    float th = hp->rope_theta, eps = hp->rms_eps;
    int kv_ty = rt->kv_ty;
    if (dpos_mode) {
      void* a[] = { &rt->d_qkvz, &rt->d_qsa_k, &rt->d_qsa_v, &L->attn_q_norm, &L->attn_k_norm,
                    &d_q, &d_gate, &L->kv_k, &L->kv_v, &kv_ty, &rt->d_pos, &M, &nh, &nkv, &hd, &rd, &th, &eps };
      cuLaunchKernel(rt->qc.fn_qsa_qkg_norm_rope_kv_dpos, (unsigned)(nh + nkv), (unsigned)M, 1, 256, 1, 1, 0, rt->qc.stream, a, NULL);
    } else {
      void* a[] = { &rt->d_qkvz, &rt->d_qsa_k, &rt->d_qsa_v, &L->attn_q_norm, &L->attn_k_norm,
                    &d_q, &d_gate, &L->kv_k, &L->kv_v, &kv_ty, &pos0, &M, &nh, &nkv, &hd, &rd, &th, &eps };
      cuLaunchKernel(rt->qc.fn_qsa_qkg_norm_rope_kv, (unsigned)(nh + nkv), (unsigned)M, 1, 256, 1, 1, 0, rt->qc.stream, a, NULL);
    }
  }
  // 3. QSA Indexer raw key cache + completed block-4 pooling
  int kpool = hp->idx_kpool > 0 ? hp->idx_kpool : 4;
  int top_k_blocks = hp->idx_top_k / kpool;
  int use_sparse = 0;
  if (L->idx_k_proj.ptr && hp->compress_ratios[il] > 0) {
    int id = hp->idx_head_dim, rd = hp->n_rot;
    float th = hp->rope_theta, eps = hp->rms_eps;
    if (dpos_mode) {
      void* as[] = { &rt->d_idx_k_raw, &L->idx_raw_cache, &rt->d_pos, &M, &id };
      cuLaunchKernel(rt->qc.fn_idx_store_raw_dpos, (unsigned)M, 1, 1, 128, 1, 1, 0, rt->qc.stream, as, NULL);
      unsigned grid_b = (unsigned)((M + kpool) / kpool);
      void* ap[] = { &L->idx_raw_cache, &L->idx_pool_cache, &L->idx_k_norm,
                     &rt->d_pos, &M, &id, &rd, &th, &eps, &kpool };
      cuLaunchKernel(rt->qc.fn_idx_pool_blocks_dpos, grid_b, 1, 1, 128, 1, 1, 0, rt->qc.stream, ap, NULL);
      if (!kv_only && (pos0 + M) / kpool > top_k_blocks && rt->qc.fn_idx_q_norm_rope_dpos && rt->qc.fn_idx_score_topk_dpos) {
        use_sparse = 1;
        q4_launch_linear(rt, &L->idx_q_proj, rt->d_cur, 0, rt->d_idx_q, M);
        int inh = hp->idx_n_head;
        void* aq[] = { &rt->d_idx_q, &L->idx_q_norm, &rt->d_pos, &M, &inh, &id, &rd, &th, &eps };
        cuLaunchKernel(rt->qc.fn_idx_q_norm_rope_dpos, (unsigned)inh, (unsigned)M, 1, 128, 1, 1, 0, rt->qc.stream, aq, NULL);
        int max_blks = rt->opts.ctx_cap / kpool + 1;
        void* at[] = { &rt->d_idx_q, &L->idx_pool_cache, &rt->d_idx_scores, &rt->d_idx_top_blocks,
                       &rt->d_pos, &M, &inh, &id, &kpool, &top_k_blocks, &max_blks };
        cuLaunchKernel(rt->qc.fn_idx_score_topk_dpos, (unsigned)M, 1, 1, 256, 1, 1, 0, rt->qc.stream, at, NULL);
      }
    } else {
      void* as[] = { &rt->d_idx_k_raw, &L->idx_raw_cache, &pos0, &M, &id };
      cuLaunchKernel(rt->qc.fn_idx_store_raw, (unsigned)M, 1, 1, 128, 1, 1, 0, rt->qc.stream, as, NULL);
      int b_first = pos0 / kpool;
      int b_last  = (pos0 + M) / kpool; // exclusive count of complete blocks after this batch
      int n_new_blks = b_last - b_first;
      if (n_new_blks > 0 || rt->in_graph_capture) {
        int grid_b = n_new_blks > 0 ? n_new_blks : 1;
        void* ap[] = { &L->idx_raw_cache, &L->idx_pool_cache, &L->idx_k_norm,
                       &b_first, &n_new_blks, &id, &rd, &th, &eps, &kpool };
        cuLaunchKernel(rt->qc.fn_idx_pool_blocks, (unsigned)grid_b, 1, 1, 128, 1, 1, 0, rt->qc.stream, ap, NULL);
      }
      if (!kv_only && b_last > top_k_blocks) {
        use_sparse = 1;
        q4_launch_linear(rt, &L->idx_q_proj, rt->d_cur, 0, rt->d_idx_q, M);
        int inh = hp->idx_n_head;
        void* aq[] = { &rt->d_idx_q, &L->idx_q_norm, &pos0, &M, &inh, &id, &rd, &th, &eps };
        cuLaunchKernel(rt->qc.fn_idx_q_norm_rope, (unsigned)inh, (unsigned)M, 1, 128, 1, 1, 0, rt->qc.stream, aq, NULL);
        int max_blks = rt->opts.ctx_cap / kpool + 1;
        void* at[] = { &rt->d_idx_q, &L->idx_pool_cache, &rt->d_idx_scores, &rt->d_idx_top_blocks,
                       &pos0, &M, &inh, &id, &kpool, &top_k_blocks, &max_blks };
        cuLaunchKernel(rt->qc.fn_idx_score_topk, (unsigned)M, 1, 1, 256, 1, 1, 0, rt->qc.stream, at, NULL);
      }
    }
  }
  if (kv_only) return;
  // 4. Flash-GQA Attention (16:2, head_dim=256, Wave-3 d_pos / Split-K SMEM-GQA / 8-warp zero-barrier!)
  {
    int nh = hp->n_head, nkv = hp->n_head_kv, hd = hp->head_dim, kv_ty = rt->kv_ty;
    float kq_scale = 1.0f / sqrtf((float)hd);
    CUdeviceptr tb = use_sparse ? rt->d_idx_top_blocks : 0;
    int use_splitk = (rt->qc.fn_qsa_flash_splitk && rt->qc.fn_qsa_flash_reduce &&
                      M <= 8 && hd == 256 && (nh / nkv) <= 8 &&
                      (!rt->opts.exact_mode || kv_ty != Q4_TY_F32) &&
                      (pos0 + M) >= 1);
    if (use_splitk) {
      int split_k = 32;
      if (dpos_mode) {
        void* ask[] = { &d_q, &L->kv_k, &L->kv_v, &kv_ty, &tb, &top_k_blocks, &kpool,
                        &rt->d_fa_part_o, &rt->d_fa_part_ml,
                        &rt->d_pos, &M, &nh, &nkv, &hd, &split_k, &kq_scale };
        cuLaunchKernel(rt->qc.fn_qsa_flash_splitk_dpos, (unsigned)nkv, (unsigned)split_k, (unsigned)M,
                       256, 1, 1, 0, rt->qc.stream, ask, NULL);
      } else {
        void* ask[] = { &d_q, &L->kv_k, &L->kv_v, &kv_ty, &tb, &top_k_blocks, &kpool,
                        &rt->d_fa_part_o, &rt->d_fa_part_ml,
                        &pos0, &M, &nh, &nkv, &hd, &split_k, &kq_scale };
        cuLaunchKernel(rt->qc.fn_qsa_flash_splitk, (unsigned)nkv, (unsigned)split_k, (unsigned)M,
                       256, 1, 1, 0, rt->qc.stream, ask, NULL);
      }
      int o_q8_ready = 0;
      if (rt->opts.use_dp4a_q8 && !rt->opts.exact_mode && hd == 256 && rt->qc.fn_qsa_flash_reduce_q8) {
        void* ard[] = { &rt->d_fa_part_o, &rt->d_fa_part_ml, &d_gate, &rt->d_gdn_out, &rt->d_x_q8, &M, &nh, &hd, &split_k };
        cuLaunchKernel(rt->qc.fn_qsa_flash_reduce_q8, (unsigned)nh, (unsigned)M, 1,
                       256, 1, 1, 0, rt->qc.stream, ard, NULL);
        o_q8_ready = 1;
      } else {
        void* ard[] = { &rt->d_fa_part_o, &rt->d_fa_part_ml, &d_gate, &rt->d_gdn_out, &M, &nh, &hd, &split_k };
        cuLaunchKernel(rt->qc.fn_qsa_flash_reduce, (unsigned)nh, (unsigned)M, 1,
                       256, 1, 1, 0, rt->qc.stream, ard, NULL);
      }
      if (rt->opts.dump_trace && q4_trace_layer_match(il)) {
        char tb2[32];
        snprintf(tb2, sizeof tb2, "Qcur-%d", il); q4_trace_tensor(rt, tb2, d_q, M * hp->n_head * hp->head_dim);
        snprintf(tb2, sizeof tb2, "attn_gated-%d", il); q4_trace_tensor(rt, tb2, rt->d_gdn_out, M * hp->n_head * hp->head_dim);
      }
      CUdeviceptr o_q8 = 0;
      if (rt->opts.use_dp4a_q8) {
        if (!o_q8_ready) q4_launch_quant_q8(rt, rt->d_gdn_out, rt->d_x_q8, M, hp->n_head * hp->head_dim);
        o_q8 = rt->d_x_q8;
      }
      q4_launch_linear(rt, &L->wo, rt->d_gdn_out, o_q8, rt->d_block_out, M);
      if (rt->opts.dump_trace && q4_trace_layer_match(il)) {
        char tb2[32];
        snprintf(tb2, sizeof tb2, "attn_out-%d", il); q4_trace_tensor(rt, tb2, rt->d_block_out, M * D);
      }
      return;
    } else if (M >= 16 && !use_sparse && kv_ty == Q4_TY_F16 && hd == 256 && nh == nkv * 8 &&
               !rt->opts.exact_mode && rt->qc.fn_qsa_flash_prefill_hmma) {
      void* afp[] = { &d_q, &d_gate, &L->kv_k, &L->kv_v, &rt->d_gdn_out, &pos0, &M, &nh, &nkv, &kq_scale };
      cuLaunchKernel(rt->qc.fn_qsa_flash_prefill_hmma, (unsigned)nkv, (unsigned)((M + 1) / 2), 1,
                     128, 1, 1, 0, rt->qc.stream, afp, NULL);
    } else if (M >= 16 && use_sparse && kv_ty == Q4_TY_F16 && hd == 256 && nh == nkv * 8 &&
               !rt->opts.exact_mode && rt->qc.fn_qsa_flash_gqa8_sparse_hmma) {
      void* agsh[] = { &d_q, &d_gate, &L->kv_k, &L->kv_v, &tb, &top_k_blocks, &kpool,
                       &rt->d_gdn_out, &pos0, &M, &nh, &nkv, &kq_scale };
      cuLaunchKernel(rt->qc.fn_qsa_flash_gqa8_sparse_hmma, (unsigned)nkv, (unsigned)M, 1,
                     128, 1, 1, 0, rt->qc.stream, agsh, NULL);
    } else if (M >= 16 && use_sparse && hd == 256 && (nh / nkv) <= 8 &&
               !rt->opts.exact_mode && rt->qc.fn_qsa_flash_gqa8_sparse) {
      void* ags[] = { &d_q, &d_gate, &L->kv_k, &L->kv_v, &kv_ty, &tb, &top_k_blocks, &kpool,
                      &rt->d_gdn_out, &pos0, &M, &nh, &nkv, &kq_scale };
      cuLaunchKernel(rt->qc.fn_qsa_flash_gqa8_sparse, (unsigned)nkv, (unsigned)M, 1,
                     256, 1, 1, 0, rt->qc.stream, ags, NULL);
    } else if (dpos_mode) {
      void* af[] = { &d_q, &d_gate, &L->kv_k, &L->kv_v, &kv_ty, &tb, &top_k_blocks, &kpool,
                     &rt->d_gdn_out, &rt->d_pos, &M, &nh, &nkv, &hd, &kq_scale };
      cuLaunchKernel(rt->qc.fn_qsa_flash_attn_dpos, (unsigned)nh, (unsigned)M, 1, 256, 1, 1, 0, rt->qc.stream, af, NULL);
    } else {
      void* af[] = { &d_q, &d_gate, &L->kv_k, &L->kv_v, &kv_ty, &tb, &top_k_blocks, &kpool,
                     &rt->d_gdn_out, &pos0, &M, &nh, &nkv, &hd, &kq_scale };
      cuLaunchKernel(rt->qc.fn_qsa_flash_attn, (unsigned)nh, (unsigned)M, 1, 256, 1, 1, 0, rt->qc.stream, af, NULL);
    }
  }
  if (rt->opts.dump_trace && q4_trace_layer_match(il)) {
    char tb[32];
    snprintf(tb, sizeof tb, "Qcur-%d", il); q4_trace_tensor(rt, tb, d_q, M * hp->n_head * hp->head_dim);
    snprintf(tb, sizeof tb, "attn_gated-%d", il); q4_trace_tensor(rt, tb, rt->d_gdn_out, M * hp->n_head * hp->head_dim);
  }
  // 5. Output projection [4096 -> 2048]
  CUdeviceptr o_q8 = 0;
  if (rt->opts.use_dp4a_q8) {
    q4_launch_quant_q8(rt, rt->d_gdn_out, rt->d_x_q8, M, hp->n_head * hp->head_dim);
    o_q8 = rt->d_x_q8;
  }
  q4_launch_linear(rt, &L->wo, rt->d_gdn_out, o_q8, rt->d_block_out, M);
  if (rt->opts.dump_trace && q4_trace_layer_match(il)) {
    char tb[32];
    snprintf(tb, sizeof tb, "attn_output-%d", il); q4_trace_tensor(rt, tb, rt->d_block_out, M * D);
  }
}
static inline void q4_run_qsa_layer_ex(Q4Runtime* rt, int il, int pos0, int M, int cur_q8_ready) {
  q4_run_qsa_layer_ex2(rt, il, pos0, M, cur_q8_ready, 0);
}
static inline void q4_run_qsa_layer(Q4Runtime* rt, int il, int pos0, int M) {
  q4_run_qsa_layer_ex2(rt, il, pos0, M, 0, 0);
}

// ---- Run Single MoE FFN Block (Resident OR Hybrid GPU LRU + Async Overlap!) ----
static inline void q4_run_moe_layer_ex(Q4Runtime* rt, int il, int M, int cur_q8_ready) {
  const Q4HParams* hp = &rt->meta.hp;
  Q4LayerDev* L = &rt->layers[il];
  int D = hp->n_embd, ne = hp->n_expert, ff = hp->n_ff_exp, sff = hp->n_ff_shexp;
  int ku = (rt->opts.moe_k >= 4 && rt->opts.moe_k < hp->n_expert_used && !rt->opts.exact_mode)
           ? rt->opts.moe_k : hp->n_expert_used;
  float wsc = hp->expert_weights_scale;

  // Quantize d_cur once for routed + shared experts if DP4A enabled (skipped when inline from HC_UP!)
  CUdeviceptr cur_q8 = 0;
  if (rt->opts.use_dp4a_q8) {
    if (!cur_q8_ready) q4_launch_quant_q8(rt, rt->d_cur, rt->d_x_q8, M, D);
    cur_q8 = rt->d_x_q8;
  }

  // Wave-5.5 Resident Mega-Fusion: (Router GEMV + Shexp GU+SiLU) -> (Shexp Down*scale + Router TopK8) = 2 launches!
  int sgty_i = (int)L->shexp_gate.ty, suty_i = (int)L->shexp_up.ty, sdty_i = (int)L->shexp_down.ty;
  int dt_i = (int)L->down_ty;
  int shexp_prescaled = 0;
  int fused_rtr_sh = (L->exps_resident && !rt->router_dump_fp && M <= 7 && !rt->opts.exact_mode && cur_q8 != 0 &&
                      sff == 512 && ne <= 256 && ku <= 8 &&
                      rt->qc.fn_moe_router_shexp_gu && rt->qc.fn_shexp_dn_router_topk8 && rt->qc.fn_moe_dn_reduce_add &&
                      sgty_i == suty_i && (sgty_i == Q4_TY_Q8_SPLIT || sgty_i == Q4_TY_Q4_K || sgty_i == Q4_TY_Q5_K) &&
                      (sdty_i == Q4_TY_Q8_SPLIT || sdty_i == Q4_TY_Q4_K || sdty_i == Q4_TY_Q5_K) &&
                      (dt_i == Q4_TY_Q4_K || dt_i == Q4_TY_Q6_K || dt_i == Q4_TY_Q5_K));
  int have_shexp_scale = 0;
  if (fused_rtr_sh) {
    {
      void* a1[] = { &rt->d_cur, &L->router_w, &L->shexp_gate_inp, &rt->d_moe_act, &rt->d_shexp_scale,
                     &L->shexp_gate.ptr, &sgty_i, &L->shexp_up.ptr, &suty_i, &cur_q8, &rt->d_sh_act,
                     &M, &D, &ne, &sff };
      if (M >= 2 && M <= 7 && rt->qc.fn_moe_router_shexp_gu_m7) {
        unsigned gx = (unsigned)((sff + 1) / 2 + ne + 1);
        cuLaunchKernel(rt->qc.fn_moe_router_shexp_gu_m7, gx, 1, 1, 128, 1, 1, 0, rt->qc.stream, a1, NULL);
      } else if (M >= 2 && M <= 5 && rt->qc.fn_moe_router_shexp_gu_m5) {
        unsigned gx = (unsigned)(ne + 1 + (sff + 3) / 4);
        cuLaunchKernel(rt->qc.fn_moe_router_shexp_gu_m5, gx, 1, 1, 128, 1, 1, 0, rt->qc.stream, a1, NULL);
      } else {
        unsigned gx = (unsigned)((sff + 1) / 2 + ne + 1);
        cuLaunchKernel(rt->qc.fn_moe_router_shexp_gu, gx, (unsigned)M, 1, 128, 1, 1, 0, rt->qc.stream, a1, NULL);
      }
    }
    {
      unsigned gx = (unsigned)((D + 7) / 8 + 1);
      void* a2[] = { &L->shexp_down.ptr, &sdty_i, &rt->d_sh_act, &rt->d_shexp_scale, &rt->d_sh_out,
                     &rt->d_moe_act, &rt->d_top_ids, &rt->d_top_w,
                     &M, &D, &ne, &ku, &wsc };
      cuLaunchKernel(rt->qc.fn_shexp_dn_router_topk8, gx, 1, 1, 256, 1, 1, 0, rt->qc.stream, a2, NULL);
    }
    have_shexp_scale = 1;
    shexp_prescaled = 1;
  } else {
  // 1. Router (Exact IEEE F32: M>=16 SMEM GEMM, M<16 257-CTA Parallel GEMV + Fused shexp_scale!)
  {
    if (M >= 16 && ne <= 512 && (D & 15) == 0 && !rt->opts.exact_mode &&
        rt->qc.fn_router_gemm_tf32 && rt->qc.fn_router_softmax_topk8) {
      void* ag[] = { &rt->d_cur, &L->router_w, &rt->d_moe_act, &M, &D, &ne };
      cuLaunchKernel(rt->qc.fn_router_gemm_tf32, (unsigned)((ne + 31) / 32), (unsigned)((M + 31) / 32), 1,
                     128, 1, 1, 0, rt->qc.stream, ag, NULL);
      void* as[] = { &rt->d_moe_act, &rt->d_top_ids, &rt->d_top_w, &M, &ne, &ku, &wsc };
      cuLaunchKernel(rt->qc.fn_router_softmax_topk8, (unsigned)M, 1, 1, 256, 1, 1, 0, rt->qc.stream, as, NULL);
    } else if (M >= 16 && ne <= 512 && rt->qc.fn_router_gemm_f32 && rt->qc.fn_router_softmax_topk8) {
      void* ag[] = { &rt->d_cur, &L->router_w, &rt->d_moe_act, &M, &D, &ne };
      cuLaunchKernel(rt->qc.fn_router_gemm_f32, (unsigned)((ne + 31) / 32), (unsigned)((M + 15) / 16), 1,
                     256, 1, 1, 0, rt->qc.stream, ag, NULL);
      void* as[] = { &rt->d_moe_act, &rt->d_top_ids, &rt->d_top_w, &M, &ne, &ku, &wsc };
      cuLaunchKernel(rt->qc.fn_router_softmax_topk8, (unsigned)M, 1, 1, 256, 1, 1, 0, rt->qc.stream, as, NULL);
    } else if (ne <= 512 && rt->qc.fn_router_gemv_f32 && rt->qc.fn_router_softmax_topk8) {
      void* ag[] = { &rt->d_cur, &L->router_w, &L->shexp_gate_inp, &rt->d_moe_act, &rt->d_shexp_scale, &M, &D, &ne };
      cuLaunchKernel(rt->qc.fn_router_gemv_f32, (unsigned)(ne + 1), (unsigned)M, 1,
                     128, 1, 1, 0, rt->qc.stream, ag, NULL);
      void* as[] = { &rt->d_moe_act, &rt->d_top_ids, &rt->d_top_w, &M, &ne, &ku, &wsc };
      if (ne <= 256 && ku <= 8 && rt->qc.fn_router_topk8_w32) {
        cuLaunchKernel(rt->qc.fn_router_topk8_w32, (unsigned)M, 1, 1, 32, 1, 1, 0, rt->qc.stream, as, NULL);
      } else {
        cuLaunchKernel(rt->qc.fn_router_softmax_topk8, (unsigned)M, 1, 1, 256, 1, 1, 0, rt->qc.stream, as, NULL);
      }
      have_shexp_scale = 1;
    } else {
      void* ar[] = { &rt->d_cur, &L->router_w, &rt->d_top_ids, &rt->d_top_w, &M, &D, &ne, &ku, &wsc };
      cuLaunchKernel(rt->qc.fn_moe_router_topk8, (unsigned)M, 1, 1, 256, 1, 1, 0, rt->qc.stream, ar, NULL);
    }
  }
  }

  // If OVERFLOW layer: Wave-3 1-warp GPU LRU lookup fills d_active_exp directly on GPU (84% zero-miss fast-path!)
  // while shared expert runs on stream to hide ev_router latency!
  int use_gpu_lru = (!L->exps_resident && rt->qc.fn_lru_gpu_lookup && M * ku <= 64 &&
                     rt->exp_lru.d_layer_slot && rt->exp_lru.h_miss_flag);
  if (!L->exps_resident) {
    if (use_gpu_lru) {
      int layer_off = il * 256, tot_s = M * ku;
      void* al[] = { &rt->d_top_ids, &rt->exp_lru.d_layer_slot, &rt->exp_lru.d_slot_ptrs,
                     &rt->d_active_exp, &rt->exp_lru.d_miss_flag, &layer_off, &tot_s };
      cuLaunchKernel(rt->qc.fn_lru_gpu_lookup, 1, 1, 1, 32, 1, 1, 0, rt->qc.stream, al, NULL);
    }
    cuMemcpyDtoHAsync(rt->h_top_ids, rt->d_top_ids, (size_t)M * ku * 4, rt->qc.stream);
    cuEventRecord(rt->ev_router, rt->qc.stream);
  }

  // Launch shared expert (skipped when already fused into Wave-5.5 Router+Shexp Mega-Fusion!)
  if (!fused_rtr_sh) {
  int can_w5_shexp = (M <= 5 && have_shexp_scale && !rt->opts.exact_mode && cur_q8 && sff == 512 && ku <= 8 &&
                      rt->qc.fn_shexp_gu_silu_m5 && rt->qc.fn_shexp_down_scaled_m5 && rt->qc.fn_moe_dn_reduce_add &&
                      sgty_i == suty_i && (sgty_i == Q4_TY_Q8_SPLIT || sgty_i == Q4_TY_Q4_K) &&
                      (sdty_i == Q4_TY_Q8_SPLIT || sdty_i == Q4_TY_Q4_K) &&
                      (dt_i == Q4_TY_Q4_K || dt_i == Q4_TY_Q6_K));
  if (can_w5_shexp) {
    if (M == 1 && rt->qc.fn_shexp_gu_silu_m1 && rt->qc.fn_shexp_down_scaled_m1) {
      void* agu[] = { &L->shexp_gate.ptr, &sgty_i, &L->shexp_up.ptr, &suty_i, &cur_q8, &rt->d_sh_act, &sff, &D };
      cuLaunchKernel(rt->qc.fn_shexp_gu_silu_m1, (unsigned)((sff + 3) / 4), 1, 1,
                     128, 1, 1, 0, rt->qc.stream, agu, NULL);
      void* adn[] = { &L->shexp_down.ptr, &sdty_i, &rt->d_sh_act, &rt->d_shexp_scale, &rt->d_sh_out, &D };
      cuLaunchKernel(rt->qc.fn_shexp_down_scaled_m1, (unsigned)((D + 3) / 4), 1, 1,
                     128, 1, 1, 0, rt->qc.stream, adn, NULL);
    } else {
      void* agu[] = { &L->shexp_gate.ptr, &sgty_i, &L->shexp_up.ptr, &suty_i, &cur_q8, &rt->d_sh_act, &M, &sff, &D };
      cuLaunchKernel(rt->qc.fn_shexp_gu_silu_m5, (unsigned)((sff + 3) / 4), (unsigned)((M + 4) / 5), 1,
                     128, 1, 1, 0, rt->qc.stream, agu, NULL);
      void* adn[] = { &L->shexp_down.ptr, &sdty_i, &rt->d_sh_act, &rt->d_shexp_scale, &rt->d_sh_out, &M, &D, &sff };
      cuLaunchKernel(rt->qc.fn_shexp_down_scaled_m5, (unsigned)((D + 3) / 4), (unsigned)((M + 4) / 5), 1,
                     128, 1, 1, 0, rt->qc.stream, adn, NULL);
    }
    shexp_prescaled = 1;
  } else {
    q4_launch_linear(rt, &L->shexp_gate, rt->d_cur, cur_q8, rt->d_sh_g, M);
    q4_launch_linear(rt, &L->shexp_up,   rt->d_cur, cur_q8, rt->d_sh_u, M);
    {
      int ns = M * sff;
      void* as[] = { &rt->d_sh_g, &rt->d_sh_u, &rt->d_sh_act, &ns };
      cuLaunchKernel(rt->qc.fn_silu_mul, (unsigned)((ns + 255) / 256), 1, 1, 256, 1, 1, 0, rt->qc.stream, as, NULL);
    }
    {
      CUdeviceptr sh_q8 = 0;
      if (rt->opts.use_dp4a_q8) {
        q4_launch_quant_q8(rt, rt->d_sh_act, rt->d_moe_act_q8, M, sff);
        sh_q8 = rt->d_moe_act_q8;
      }
      q4_launch_linear(rt, &L->shexp_down, rt->d_sh_act, sh_q8, rt->d_sh_out, M);
    }
  }
  }

  CUdeviceptr exp_tab = L->d_exp_tab;
  int direct_active = 0;
  int gpu_hit_fast = 0;
  if (!L->exps_resident) {
    cuEventSynchronize(rt->ev_router);
    if (rt->router_dump_fp && M == 1) {
      int32_t rec[10]; rec[0] = rt->router_dump_step; rec[1] = il;
      memcpy(&rec[2], rt->h_top_ids, 32);
      fwrite(rec, 4, 10, rt->router_dump_fp);
    }
    if (use_gpu_lru && *(volatile int32_t*)rt->exp_lru.h_miss_flag == 0) {
      // 84% ZERO-MISS FAST-PATH: d_active_exp is ALREADY populated in VRAM -> fire routed experts IMMEDIATELY!
      gpu_hit_fast = 1;
    } else {
      int copied = q4_resolve_overflow_experts(rt, il, M);
      if (copied) cuStreamWaitEvent(rt->qc.stream, rt->ev_exp, 0);
    }
    exp_tab = rt->d_active_exp;
    direct_active = 1;
  } else if (rt->router_dump_fp && M == 1) {
    cuMemcpyDtoHAsync(rt->h_top_ids, rt->d_top_ids, 32, rt->qc.stream);
    cuStreamSynchronize(rt->qc.stream);
    int32_t rec[10]; rec[0] = rt->router_dump_step; rec[1] = il;
    memcpy(&rec[2], rt->h_top_ids, 32);
    fwrite(rec, 4, 10, rt->router_dump_fp);
  }

  // Routed experts: Wave-4 Ampere IMMA T=16 Expert-Grouped MoE Prefill (M >= 16, 142 TOPS TensorCore + inline Q8_1!)
  // or Wave-2 Fused Gate+Up+SiLU+Inline-Q8_1 (M < 16 decode/MTP verify) -> Down+Reduce
  CUdeviceptr act_q8 = 0;
  int gt = (int)L->gate_ty, ut = (int)L->up_ty, dt = (int)L->down_ty;
  if (M >= 16 && rt->opts.use_dp4a_q8 && cur_q8 && rt->qc.fn_moe_build_tiles &&
      rt->qc.fn_moe_gu_silu_imma_grouped && rt->qc.fn_moe_dn_imma_grouped &&
      q4_type_supports_dp4a(gt) && q4_type_supports_dp4a(ut) && q4_type_supports_dp4a(dt) &&
      gt != Q4_TY_Q8_0 && gt != Q4_TY_Q8_SPLIT && ut != Q4_TY_Q8_0 && ut != Q4_TY_Q8_SPLIT &&
      dt != Q4_TY_Q8_0 && dt != Q4_TY_Q8_SPLIT) {
    int use_t64 = ((gt == Q4_TY_IQ4_XS_SPLIT || gt == Q4_TY_IQ4_XS) && ut == gt && dt == Q4_TY_Q4_K &&
                   (D & 255) == 0 && (ff & 255) == 0 &&
                   rt->d_moe_dn_slots && !shexp_prescaled &&
                   rt->qc.fn_moe_build_tiles64 && rt->qc.fn_moe_gu_silu_imma_iq4xs_64 &&
                   rt->qc.fn_moe_dn_imma_q4k_64_det && rt->qc.fn_moe_dn_reduce_slots_shexp);
    act_q8 = rt->d_moe_act_q8;
    if (use_t64) {
      {
        void* ab[] = { &rt->d_top_ids, &M, &ku, &ne,
                       &rt->d_moe_tile_eid, &rt->d_moe_tile_meta, &rt->d_moe_tile_items, &rt->d_moe_n_tiles };
        cuLaunchKernel(rt->qc.fn_moe_build_tiles64, 1, 1, 1, 256, 1, 1, 0, rt->qc.stream, ab, NULL);
      }
      int max_tiles64 = (M * ku + 63) / 64 + ne;
      int is_sp = (gt == Q4_TY_IQ4_XS_SPLIT);
      {
        void* agu[] = { &exp_tab, &direct_active, &is_sp,
                        &rt->d_moe_tile_eid, &rt->d_moe_tile_meta, &rt->d_moe_tile_items, &rt->d_moe_n_tiles,
                        &cur_q8, &act_q8, &D, &ff, &ku };
        cuLaunchKernel(rt->qc.fn_moe_gu_silu_imma_iq4xs_64, (unsigned)((ff + 63) / 64), (unsigned)max_tiles64, 1,
                       256, 1, 1, 0, rt->qc.stream, agu, NULL);
      }
      {
        void* adn[] = { &exp_tab, &direct_active,
                        &rt->d_moe_tile_eid, &rt->d_moe_tile_meta, &rt->d_moe_tile_items, &rt->d_moe_n_tiles,
                        &rt->d_top_w, &act_q8, &rt->d_moe_dn_slots, &D, &ff };
        cuLaunchKernel(rt->qc.fn_moe_dn_imma_q4k_64_det, (unsigned)((D + 63) / 64), (unsigned)max_tiles64, 1,
                       256, 1, 1, 0, rt->qc.stream, adn, NULL);
      }
      {
        unsigned rblk = (D == 2048) ? 512u : 256u;
        void* ared[] = { &rt->d_moe_dn_slots, &rt->d_cur, &L->shexp_gate_inp, &rt->d_sh_out,
                         &rt->d_block_out, &M, &D, &ku };
        cuLaunchKernel(rt->qc.fn_moe_dn_reduce_slots_shexp, (unsigned)M, 1, 1,
                       rblk, 1, 1, 0, rt->qc.stream, ared, NULL);
        shexp_prescaled = 1;
      }
    } else {
      {
        void* ab[] = { &rt->d_top_ids, &M, &ku, &ne,
                       &rt->d_moe_tile_eid, &rt->d_moe_tile_meta, &rt->d_moe_tile_items, &rt->d_moe_n_tiles };
        cuLaunchKernel(rt->qc.fn_moe_build_tiles, 1, 1, 1, 256, 1, 1, 0, rt->qc.stream, ab, NULL);
      }
      int max_tiles = (M * ku + 31) / 32 + ne;
      {
        void* agu[] = { &exp_tab, &direct_active, &gt, &ut,
                        &rt->d_moe_tile_eid, &rt->d_moe_tile_meta, &rt->d_moe_tile_items, &rt->d_moe_n_tiles,
                        &cur_q8, &act_q8, &D, &ff, &ku };
        cuLaunchKernel(rt->qc.fn_moe_gu_silu_imma_grouped, (unsigned)((ff + 31) / 32), (unsigned)max_tiles, 1,
                       128, 1, 1, 0, rt->qc.stream, agu, NULL);
      }
      if (rt->d_moe_dn_slots && !shexp_prescaled && (D & 3) == 0 && rt->qc.fn_moe_dn_reduce_slots_shexp) {
        int det_slots = 1;
        void* adn[] = { &exp_tab, &direct_active, &dt,
                        &rt->d_moe_tile_eid, &rt->d_moe_tile_meta, &rt->d_moe_tile_items, &rt->d_moe_n_tiles,
                        &rt->d_top_w, &act_q8, &rt->d_moe_dn_slots, &D, &ff, &ku, &det_slots };
        cuLaunchKernel(rt->qc.fn_moe_dn_imma_grouped, (unsigned)((D + 31) / 32), (unsigned)max_tiles, 1,
                       128, 1, 1, 0, rt->qc.stream, adn, NULL);
        unsigned rblk = (D == 2048) ? 512u : 256u;
        void* ared[] = { &rt->d_moe_dn_slots, &rt->d_cur, &L->shexp_gate_inp, &rt->d_sh_out,
                         &rt->d_block_out, &M, &D, &ku };
        cuLaunchKernel(rt->qc.fn_moe_dn_reduce_slots_shexp, (unsigned)M, 1, 1,
                       rblk, 1, 1, 0, rt->qc.stream, ared, NULL);
        shexp_prescaled = 1;
      } else {
        cuMemsetD32Async(rt->d_block_out, 0, (size_t)M * (size_t)D, rt->qc.stream);
        int det_slots = 0;
        void* adn[] = { &exp_tab, &direct_active, &dt,
                        &rt->d_moe_tile_eid, &rt->d_moe_tile_meta, &rt->d_moe_tile_items, &rt->d_moe_n_tiles,
                        &rt->d_top_w, &act_q8, &rt->d_block_out, &D, &ff, &ku, &det_slots };
        cuLaunchKernel(rt->qc.fn_moe_dn_imma_grouped, (unsigned)((D + 31) / 32), (unsigned)max_tiles, 1,
                       128, 1, 1, 0, rt->qc.stream, adn, NULL);
      }
    }
  } else if (L->exps_resident && M >= 2 && M <= 7 && ku <= 8 && !rt->opts.exact_mode &&
             rt->opts.use_dp4a_q8 && cur_q8 && (D >> 5) <= 64 && ff == 512 &&
             (gt == Q4_TY_IQ4_XS || gt == Q4_TY_IQ4_XS_SPLIT) && ut == gt && dt == Q4_TY_Q4_K &&
             rt->qc.fn_moe_dedup_m7 && rt->qc.fn_moe_gu_silu_q8_iq4xs_dedup_m7 &&
             rt->qc.fn_moe_dn_reduce_add_dedup_m7 && rt->d_dedup_eid) {
    // Wave-8 L1-Direct 6-CTA/SM + 512-CTA Weight-Broadcast Deduplicated MoE for M=2..7 MTP Verify!
    {
      void* ad[] = { &rt->d_top_ids, &M, &ku,
                     &rt->d_dedup_eid, &rt->d_dedup_cnt, &rt->d_dedup_slots, &rt->d_dedup_n };
      cuLaunchKernel(rt->qc.fn_moe_dedup_m7, 1, 1, 1, 32, 1, 1, 0, rt->qc.stream, ad, NULL);
    }
    {
      unsigned smem_dedup = (unsigned)M * (unsigned)((D >> 5) * 36);
      void* agu[] = { &exp_tab, &gt,
                      &rt->d_dedup_eid, &rt->d_dedup_cnt, &rt->d_dedup_slots, &rt->d_dedup_n,
                      &cur_q8, &rt->d_moe_act_q8, &D, &ff, &ku };
      cuLaunchKernel(rt->qc.fn_moe_gu_silu_q8_iq4xs_dedup_m7, (unsigned)((ff + 31) / 32), (unsigned)(M * ku), 1,
                     256, 1, 1, smem_dedup, rt->qc.stream, agu, NULL);
    }
    {
      CUdeviceptr sh_arg = shexp_prescaled ? rt->d_sh_out : 0;
      void* adn[] = { &exp_tab,
                      &rt->d_dedup_eid, &rt->d_dedup_cnt, &rt->d_dedup_slots, &rt->d_dedup_n,
                      &rt->d_top_w, &rt->d_moe_act_q8, &sh_arg, &rt->d_block_out,
                      &M, &D, &ku };
      cuLaunchKernel(rt->qc.fn_moe_dn_reduce_add_dedup_m7, (unsigned)((D + 1) / 2), 1, 1,
                     64, 1, 1, 0, rt->qc.stream, adn, NULL);
    }
  } else if (L->exps_resident && M >= 2 && M <= 5 && ku <= 8 && !rt->opts.exact_mode &&
             rt->opts.use_dp4a_q8 && cur_q8 && (D >> 5) <= 64 && ff == 512 &&
             (gt == Q4_TY_IQ4_XS || gt == Q4_TY_IQ4_XS_SPLIT) && ut == gt && dt == Q4_TY_Q4_K &&
             rt->qc.fn_moe_dedup_m5 && rt->qc.fn_moe_gu_silu_q8_iq4xs_dedup &&
             rt->qc.fn_moe_dn_reduce_add_dedup && rt->d_dedup_eid) {
    // Wave-6A Weight-Broadcast Deduplicated MoE for M=2..5 MTP Verify (cuts expert DRAM traffic 33-45%!)
    {
      void* ad[] = { &rt->d_top_ids, &M, &ku,
                     &rt->d_dedup_eid, &rt->d_dedup_cnt, &rt->d_dedup_slots, &rt->d_dedup_n };
      cuLaunchKernel(rt->qc.fn_moe_dedup_m5, 1, 1, 1, 32, 1, 1, 0, rt->qc.stream, ad, NULL);
    }
    {
      void* agu[] = { &exp_tab, &gt,
                      &rt->d_dedup_eid, &rt->d_dedup_cnt, &rt->d_dedup_slots, &rt->d_dedup_n,
                      &cur_q8, &rt->d_moe_act_q8, &D, &ff, &ku };
      cuLaunchKernel(rt->qc.fn_moe_gu_silu_q8_iq4xs_dedup, (unsigned)((ff + 31) / 32), (unsigned)(M * ku), 1,
                     256, 1, 1, 0, rt->qc.stream, agu, NULL);
    }
    {
      CUdeviceptr sh_arg = shexp_prescaled ? rt->d_sh_out : 0;
      void* adn[] = { &exp_tab,
                      &rt->d_dedup_eid, &rt->d_dedup_cnt, &rt->d_dedup_slots, &rt->d_dedup_n,
                      &rt->d_top_w, &rt->d_moe_act_q8, &sh_arg, &rt->d_block_out,
                      &M, &D, &ku };
      cuLaunchKernel(rt->qc.fn_moe_dn_reduce_add_dedup, (unsigned)((D + 7) / 8), 1, 1,
                     256, 1, 1, 0, rt->qc.stream, adn, NULL);
    }
  } else {
    if (M == 1 && !rt->opts.exact_mode && rt->opts.use_dp4a_q8 && cur_q8 &&
        (gt == Q4_TY_IQ4_XS || gt == Q4_TY_IQ4_XS_SPLIT) && ut == gt && (D >> 5) <= 64 &&
        rt->qc.fn_moe_gu_silu_f32_iq4xs_m1 && q4_type_supports_dp4a(dt) &&
        !(getenv("LLB_Q4_NO_MOE_M1") && atoi(getenv("LLB_Q4_NO_MOE_M1")) != 0)) {
      void* agu[] = { &exp_tab, &direct_active, &gt, &rt->d_top_ids, &cur_q8,
                      &rt->d_moe_act, &D, &ff, &ku };
      cuLaunchKernel(rt->qc.fn_moe_gu_silu_f32_iq4xs_m1, (unsigned)((ff + 3) / 4), (unsigned)ku, 1,
                     128, 1, 1, 0, rt->qc.stream, agu, NULL);
      q4_launch_quant_q8(rt, rt->d_moe_act, rt->d_moe_act_q8, ku, ff);
      act_q8 = rt->d_moe_act_q8;
    } else if (M == 1 && !rt->opts.exact_mode && rt->opts.use_dp4a_q8 && cur_q8 &&
        gt == Q4_TY_Q5_K && ut == Q4_TY_Q5_K && (D & 255) == 0 &&
        rt->qc.fn_moe_gu_silu_f32_q5k_m1 && q4_type_supports_dp4a(dt)) {
      void* agu[] = { &exp_tab, &direct_active, &rt->d_top_ids, &cur_q8,
                      &rt->d_moe_act, &D, &ff, &ku };
      cuLaunchKernel(rt->qc.fn_moe_gu_silu_f32_q5k_m1, (unsigned)((ff + 3) / 4), (unsigned)ku, 1,
                     128, 1, 1, 0, rt->qc.stream, agu, NULL);
      q4_launch_quant_q8(rt, rt->d_moe_act, rt->d_moe_act_q8, ku, ff);
      act_q8 = rt->d_moe_act_q8;
    } else if (rt->opts.use_dp4a_q8 && cur_q8 && (gt == Q4_TY_IQ4_XS || gt == Q4_TY_IQ4_XS_SPLIT) && ut == gt && (D >> 5) <= 64 &&
        rt->qc.fn_moe_gu_silu_q8_iq4xs && q4_type_supports_dp4a(dt)) {
      void* agu[] = { &exp_tab, &direct_active, &gt, &rt->d_top_ids, &cur_q8,
                      &rt->d_moe_act_q8, &M, &D, &ff, &ku };
      cuLaunchKernel(rt->qc.fn_moe_gu_silu_q8_iq4xs, (unsigned)((ff + 31) / 32), (unsigned)(M * ku), 1,
                     256, 1, 1, 0, rt->qc.stream, agu, NULL);
      act_q8 = rt->d_moe_act_q8;
    } else if (rt->opts.use_dp4a_q8 && cur_q8 && rt->qc.fn_moe_gu_silu_q8 &&
        q4_type_supports_dp4a(gt) && q4_type_supports_dp4a(ut) && q4_type_supports_dp4a(dt)) {
      void* agu[] = { &exp_tab, &direct_active, &gt, &ut, &rt->d_top_ids, &cur_q8,
                      &rt->d_moe_act_q8, &M, &D, &ff, &ku };
      cuLaunchKernel(rt->qc.fn_moe_gu_silu_q8, (unsigned)((ff + 31) / 32), (unsigned)(M * ku), 1,
                     256, 1, 1, 0, rt->qc.stream, agu, NULL);
      act_q8 = rt->d_moe_act_q8;
    } else {
      void* agu[] = { &exp_tab, &direct_active, &gt, &ut, &rt->d_top_ids, &rt->d_cur, &cur_q8,
                      &rt->d_moe_act, &M, &D, &ff, &ku };
      cuLaunchKernel(rt->qc.fn_moe_gu_silu, (unsigned)((ff + 3) / 4), (unsigned)(M * ku), 1, 128, 1, 1, 0, rt->qc.stream, agu, NULL);
      if (rt->opts.use_dp4a_q8) {
        q4_launch_quant_q8(rt, rt->d_moe_act, rt->d_moe_act_q8, M * ku, ff);
        act_q8 = rt->d_moe_act_q8;
      }
    }
    if (M == 1 && shexp_prescaled && dt == Q4_TY_Q4_K && ff == 512 && ku == 8 && act_q8 != 0 &&
        !rt->opts.exact_mode && rt->qc.fn_moe_dn_reduce_add_m1_q4k &&
        !(getenv("LLB_Q4_NO_MOE_M1") && atoi(getenv("LLB_Q4_NO_MOE_M1")) != 0)) {
      void* adn[] = { &exp_tab, &direct_active, &rt->d_top_ids, &rt->d_top_w, &act_q8,
                      &rt->d_sh_out, &rt->d_block_out, &D };
      cuLaunchKernel(rt->qc.fn_moe_dn_reduce_add_m1_q4k, (unsigned)((D + 1) / 2), 1, 1, 64, 1, 1, 0, rt->qc.stream, adn, NULL);
    } else if (M == 1 && shexp_prescaled && dt == Q4_TY_Q5_K && ff == 512 && ku <= 8 && act_q8 != 0 &&
        !rt->opts.exact_mode && rt->qc.fn_moe_dn_reduce_add_m1_q5k) {
      void* adn[] = { &exp_tab, &direct_active, &rt->d_top_ids, &rt->d_top_w, &act_q8,
                      &rt->d_sh_out, &rt->d_block_out, &D, &ku };
      cuLaunchKernel(rt->qc.fn_moe_dn_reduce_add_m1_q5k, (unsigned)((D + 1) / 2), 1, 1, 64, 1, 1, 0, rt->qc.stream, adn, NULL);
    } else if (shexp_prescaled && rt->qc.fn_moe_dn_reduce_add) {
      void* adn[] = { &exp_tab, &direct_active, &dt, &rt->d_top_ids, &rt->d_top_w, &rt->d_moe_act, &act_q8,
                      &rt->d_sh_out, &rt->d_block_out, &M, &D, &ff, &ku };
      cuLaunchKernel(rt->qc.fn_moe_dn_reduce_add, (unsigned)((D + 3) / 4), (unsigned)M, 1, 128, 1, 1, 0, rt->qc.stream, adn, NULL);
    } else {
      void* adn[] = { &exp_tab, &direct_active, &dt, &rt->d_top_ids, &rt->d_top_w, &rt->d_moe_act, &act_q8,
                      &rt->d_block_out, &M, &D, &ff, &ku };
      cuLaunchKernel(rt->qc.fn_moe_dn_reduce, (unsigned)((D + 3) / 4), (unsigned)M, 1, 128, 1, 1, 0, rt->qc.stream, adn, NULL);
    }
  }
  // Shared expert sigmoid gate + add into d_block_out (skipped when already fused into moe_dn_reduce_add!)
  if (!shexp_prescaled) {
    void* ash[] = { &rt->d_cur, &L->shexp_gate_inp, &rt->d_sh_out, &rt->d_block_out, &M, &D };
    cuLaunchKernel(rt->qc.fn_shexp_gate_add, (unsigned)M, 1, 1, 256, 1, 1, 0, rt->qc.stream, ash, NULL);
  }
  // Update CPU LFU-Decay metadata IN PARALLEL while GPU executes routed experts (~40 ns, 0 GPU stall!)
  if (gpu_hit_fast) {
    Q4ExpLruCache* c = &rt->exp_lru;
    int total = M * ku;
    c->epoch++;
    if (c->epoch == 0) {
      for (int i = 0; i < c->n_slots; i++) c->meta[i].pin_epoch = 0;
      c->epoch = 1;
    }
    c->touch_count += (uint64_t)M;
    if (c->use_lfu) {
      for (int m_i = 0; m_i < M; m_i++) c->decay_inv *= 1.0050251256f;
      if (c->decay_inv > 1e12f) {
        float inv = 1.0f / c->decay_inv;
        for (int f = 0; f < Q4_MAX_LAYERS * 256; f++) c->score[f] *= inv;
        c->decay_inv = 1.0f;
      }
    }
    for (int i = 0; i < total; i++) {
      int32_t eid = rt->h_top_ids[i];
      int fi = il * 256 + (eid & 0xFF);
      if (c->score) c->score[fi] += c->decay_inv;
      int32_t s = c->h_layer_slot[fi];
      if (s >= 0) {
        if (c->last_use) c->last_use[s] = c->epoch;
        q4_lru_touch(c, s);
      }
      c->hits++;
    }
  }
}
static inline void q4_run_moe_layer(Q4Runtime* rt, int il, int M) {
  q4_run_moe_layer_ex(rt, il, M, 0);
}

// ---- Register position-dependent kernel nodes in captured M=1 CUDA Graph ----
static inline int q4_graph_register_nodes(Q4Runtime* rt) {
  static const uint8_t sz_ple[10]  = {8,8,8,8,8, 4,4,4,4,4};
  static const uint8_t sz_gdn[8]   = {8,4,8,8,4, 8,4,4};
  static const uint8_t sz_qkg[18]  = {8,8,8,8,8, 8,8,8,8, 4,4, 4,4,4,4,4, 4,4};
  static const uint8_t sz_iraw[5]  = {8,8, 4,4,4};
  static const uint8_t sz_ipool[10]= {8,8,8, 4,4, 4,4, 4,4, 4};
  static const uint8_t sz_attn[15] = {8,8,8,8, 4, 8, 4,4, 8, 4, 4,4,4,4, 4};
  static const uint8_t sz_splitk[16]= {8,8,8, 4, 8, 4,4, 8,8, 4,4,4,4,4,4, 4};

  size_t n_nodes = 0;
  if (cuGraphGetNodes(rt->m1_graph, NULL, &n_nodes) != CUDA_SUCCESS || n_nodes == 0) return -1;
  CUgraphNode* nodes = (CUgraphNode*)malloc(n_nodes * sizeof(CUgraphNode));
  if (!nodes) return -1;
  if (cuGraphGetNodes(rt->m1_graph, nodes, &n_nodes) != CUDA_SUCCESS) { free(nodes); return -1; }
  rt->n_m1_pos_nodes = 0;

  for (size_t i = 0; i < n_nodes; i++) {
    CUgraphNodeType ntype = CU_GRAPH_NODE_TYPE_EMPTY;
    if (cuGraphNodeGetType(nodes[i], &ntype) != CUDA_SUCCESS || ntype != CU_GRAPH_NODE_TYPE_KERNEL) continue;
    CUDA_KERNEL_NODE_PARAMS kp;
    memset(&kp, 0, sizeof kp);
    if (cuGraphKernelNodeGetParams(nodes[i], &kp) != CUDA_SUCCESS) continue;

    int kind = 0, nargs = 0;
    const uint8_t* sz = NULL;
    if      (kp.func == rt->qc.fn_ple_conv1d_add)       { kind = 1; nargs = 10; sz = sz_ple; }
    else if (kp.func == rt->qc.fn_gdn_conv_silu)        { kind = 2; nargs = 8;  sz = sz_gdn; }
    else if (kp.func == rt->qc.fn_qsa_qkg_norm_rope_kv) { kind = 3; nargs = 18; sz = sz_qkg; }
    else if (kp.func == rt->qc.fn_idx_store_raw)        { kind = 4; nargs = 5;  sz = sz_iraw; }
    else if (kp.func == rt->qc.fn_idx_pool_blocks)      { kind = 5; nargs = 10; sz = sz_ipool; }
    else if (kp.func == rt->qc.fn_qsa_flash_attn)       { kind = 6; nargs = 15; sz = sz_attn; }
    else if (kp.func == rt->qc.fn_qsa_flash_splitk)     { kind = 7; nargs = 16; sz = sz_splitk; }
    if (!kind) continue;
    if (rt->n_m1_pos_nodes >= 96 || !kp.kernelParams) { free(nodes); return -1; }

    Q4GraphPosNode* pn = &rt->m1_pos_nodes[rt->n_m1_pos_nodes++];
    pn->node = nodes[i];
    pn->kp = kp;
    pn->kind = kind;
    for (int a = 0; a < nargs; a++) {
      memcpy(pn->arg_vals[a], kp.kernelParams[a], sz[a]);
      pn->arg_ptrs[a] = pn->arg_vals[a];
    }
    if      (kind == 1) pn->arg_ptrs[5]  = &rt->g_pos0;
    else if (kind == 2) pn->arg_ptrs[4]  = &rt->g_pos0;
    else if (kind == 3) pn->arg_ptrs[10] = &rt->g_pos0;
    else if (kind == 4) pn->arg_ptrs[2]  = &rt->g_pos0;
    else if (kind == 5) { pn->arg_ptrs[3] = &rt->g_bfirst; pn->arg_ptrs[4] = &rt->g_nblks; }
    else if (kind == 6) pn->arg_ptrs[9]  = &rt->g_pos0;
    else if (kind == 7) pn->arg_ptrs[9]  = &rt->g_pos0;
    pn->kp.kernelParams = pn->arg_ptrs;
  }
  free(nodes);
  return 0;
}

static inline int q4_graph_launch_m1(Q4Runtime* rt, int pos0, int32_t* out_argmax) {
  int kpool = rt->meta.hp.idx_kpool > 0 ? rt->meta.hp.idx_kpool : 4;
  rt->g_pos0   = pos0;
  rt->g_bfirst = pos0 / kpool;
  rt->g_nblks  = ((pos0 + 1) % kpool == 0) ? 1 : 0;
  for (int i = 0; i < rt->n_m1_pos_nodes; i++) {
    Q4GraphPosNode* pn = &rt->m1_pos_nodes[i];
    if (cuGraphExecKernelNodeSetParams(rt->m1_exec, pn->node, &pn->kp) != CUDA_SUCCESS) return -1;
  }
  if (cuGraphLaunch(rt->m1_exec, rt->qc.stream) != CUDA_SUCCESS) return -1;
  cuMemcpyDtoHAsync(out_argmax, rt->d_argmax_id, 4, rt->qc.stream);
  cuStreamSynchronize(rt->qc.stream);
  rt->pos = pos0 + 1;
  return 0;
}

// ---- Forward M tokens (1..Q4_M_MAX) through all 40 trunk layers! ------------
// all_logits == 0: computes LM head ONLY for the last token (m = M-1) -> fast prefill!
// all_logits == 1: computes LM head for all M tokens (M <= Q4_LOGITS_MAX) -> MTP verify / TF-2400!
// save_for_mtp_rb == 1: saves GDN/PLE verify intermediates for exact MTP rollback.
static inline int q4_forward_chunk(Q4Runtime* rt, const int32_t* ids, int M, int all_logits,
                                   int save_for_mtp_rb, int32_t* out_argmax, float* out_logits_h) {
  const Q4HParams* hp = &rt->meta.hp;
  int D = hp->n_embd, hc = hp->hc_count, hc_dim = hc * D, V = hp->n_vocab;
  int pos0 = rt->pos;
  if (M <= 0 || M > rt->m_max || pos0 < 0 || pos0 + M > rt->opts.ctx_cap) return -1;
  if (all_logits && M > Q4_LOGITS_MAX) return -1;

  // Wave-3/5.2/6B Zero-Param-Update d_pos CUDA Graph Fast Path (bucket 1: dense, bucket 2: sparse!)
  // Must align EXACTLY with q4_run_qsa_layer_ex2 (:2817): (pos0 + M) / kpool > top_k_blocks!
  int has_ple = (hp->ple_layer >= 0 && hp->ple_n_heads > 0);
  int sparse_thr = (hp->idx_top_k > 0) ? hp->idx_top_k : 2048;
  int kpool_g = (hp->idx_kpool > 0) ? hp->idx_kpool : 4;
  int sparse_blks = sparse_thr / kpool_g;
  int g_bucket = ((pos0 + 1) / kpool_g > sparse_blks) ? 2 : 1;
  int can_m1_graph = (M == 1 && !all_logits && !save_for_mtp_rb && out_argmax != NULL && out_logits_h == NULL &&
                      rt->n_overflow_layers == 0 && !rt->opts.dump_trace && !rt->router_dump_fp &&
                      !rt->graph_disabled && rt->use_dpos_graph &&
                      (g_bucket < 2 || (rt->qc.fn_idx_q_norm_rope_dpos && rt->qc.fn_idx_score_topk_dpos)));
  int can_ver_graph = (M >= 2 && M <= Q4_MTP_MAX_K + 1 && all_logits && save_for_mtp_rb &&
                       rt->use_gdn_ring && (M - 1) <= rt->gdn_ring_slots &&
                       out_argmax != NULL && out_logits_h == NULL &&
                       rt->n_overflow_layers == 0 && !rt->opts.dump_trace && !rt->router_dump_fp &&
                       !rt->graph_disabled && rt->use_dpos_graph &&
                       ((g_bucket == 1 && (pos0 + M) / kpool_g <= sparse_blks) ||
                        (g_bucket == 2 && (pos0 + 1) / kpool_g > sparse_blks && rt->qc.fn_idx_q_norm_rope_dpos && rt->qc.fn_idx_score_topk_dpos)));
  int can_graph = can_m1_graph || can_ver_graph;
  int g_ready = can_m1_graph ? rt->g_m1_ok[g_bucket] : (can_ver_graph ? rt->g_ver_ok[M][g_bucket] : 0);
  if (can_graph && g_ready) {
    if (has_ple) {
      if (q4_ple_gather_batch(&rt->meta.ple, hp, ids, M, rt->ple_prev_hist, rt->h_ple_emb) != 0) return -1;
      cuMemcpyHtoDAsync(rt->d_ple_emb, rt->h_ple_emb, (size_t)M * D * 4, rt->qc.stream);
    }
    cuMemcpyHtoDAsync(rt->d_pos, &pos0, 4, rt->qc.stream);
    cuMemcpyHtoDAsync(rt->d_ids, ids, (size_t)M * 4, rt->qc.stream);
    CUgraphExec gx = can_m1_graph ? rt->ge_m1[g_bucket] : rt->ge_ver[M][g_bucket];
    if (cuGraphLaunch(gx, rt->qc.stream) == CUDA_SUCCESS) {
      cuMemcpyDtoHAsync(out_argmax, rt->d_argmax_id, (size_t)M * 4, rt->qc.stream);
      CUresult sr = cuStreamSynchronize(rt->qc.stream);
      if (sr != CUDA_SUCCESS) {
        fprintf(stderr, "qwen4: FATAL CUDA error %d in d_pos graph launch (pos=%d M=%d)\n", (int)sr, pos0, M);
        return -1;
      }
      rt->pos = pos0 + M;
      return 0;
    }
    rt->graph_disabled = 1;
  }

  // 0. For CUDA Graph capture, gather & upload PLE upfront (graph cannot sync host I/O mid-capture!).
  //    For eager / hybrid / prefill, DEFER PLE gather to right before Layer 1 so NVMe I/O overlaps 100% with Layer 0 GPU compute!
  int32_t ple_bak_cap[Q4_MAX_PLE_NGRAM];
  memcpy(ple_bak_cap, rt->ple_prev_hist, sizeof ple_bak_cap);
  int ple_uploaded = 0;
  if (has_ple && can_graph) {
    if (q4_ple_gather_batch(&rt->meta.ple, hp, ids, M, rt->ple_prev_hist, rt->h_ple_emb) != 0) return -1;
    cuMemcpyHtoDAsync(rt->d_ple_emb, rt->h_ple_emb, (size_t)M * D * 4, rt->qc.stream);
    ple_uploaded = 1;
  }

  // 1. Embedding lookup + HC 4-branch init
  cuMemcpyHtoDAsync(rt->d_ids, ids, (size_t)M * 4, rt->qc.stream);
  int capturing = 0;
  if (can_graph && !g_ready) {
    cuMemcpyHtoDAsync(rt->d_pos, &pos0, 4, rt->qc.stream);
    if (cuStreamBeginCapture(rt->qc.stream, CU_STREAM_CAPTURE_MODE_RELAXED) == CUDA_SUCCESS) {
      capturing = 1;
      rt->in_graph_capture = 1;
    } else {
      rt->graph_disabled = 1;
    }
  }
  {
    int ty = (int)rt->tok_embd.ty;
    void* ae[] = { &rt->tok_embd.ptr, &ty, &rt->d_ids, &rt->d_res_hc, &M, &D, &hc };
    cuLaunchKernel(rt->qc.fn_embed_hc_init, (unsigned)M, 1, 1, 256, 1, 1, 0, rt->qc.stream, ae, NULL);
  }
  // Wave-8: Capture GDN+PLE conv_hist backup INSIDE ge_ver graph (0 extra host launch before verify!)
  {
    int conv_dim_b = hp->ssm_n_group * hp->ssm_d_state * 2 + hp->ssm_d_inner;
    if (save_for_mtp_rb && rt->use_gdn_ring && (M - 1) <= rt->gdn_ring_slots &&
        rt->d_gdn_rb && rt->n_gdn_layers > 0 && rt->qc.fn_mtp_bak_conv_all && conv_dim_b <= 8192) {
      CUdeviceptr ple_h = (hp->ple_layer >= 0 && hp->ple_layer < hp->n_layer && rt->layers[hp->ple_layer].is_ple)
                          ? rt->layers[hp->ple_layer].ple_conv_hist : 0;
      CUdeviceptr ple_b = ple_h ? rt->d_ple_conv_bak : 0;
      void* ab[] = { &rt->d_gdn_rb, &rt->n_gdn_layers, &conv_dim_b, &ple_h, &ple_b, &hc_dim };
      cuLaunchKernel(rt->qc.fn_mtp_bak_conv_all, (unsigned)(rt->n_gdn_layers + 1), 32u, 1,
                     256, 1, 1, 0, rt->qc.stream, ab, NULL);
    }
  }
  q4_trace_tensor(rt, "hc_init", rt->d_res_hc, D);

  // 2. 40 Trunk Layers
  int next_attn_norm_done = 0;
  for (int il = 0; il < hp->n_layer; il++) {
    Q4LayerDev* L = &rt->layers[il];

    // Layer-1 PLE / Engram injection (overlapped with Layer 0 GPU compute when not capturing!)
    if (L->is_ple) {
      if (!ple_uploaded && !capturing) {
        if (q4_ple_gather_batch_par(rt, ids, M, rt->ple_prev_hist, rt->h_ple_emb) != 0) return -1;
        cuMemcpyHtoDAsync(rt->d_ple_emb, rt->h_ple_emb, (size_t)M * D * 4, rt->qc.copy_stream);
        cuEventRecord(rt->ev_ple, rt->qc.copy_stream);
        cuStreamWaitEvent(rt->qc.stream, rt->ev_ple, 0);
        ple_uploaded = 1;
      }
      if (rt->opts.dump_trace && getenv("LLB_Q4_TRACE_BLK0")) q4_trace_tensor(rt, "ple_emb", rt->d_ple_emb, M * D);
      CUdeviceptr pe_q8 = 0;
      if (rt->opts.use_dp4a_q8) {
        q4_launch_quant_q8(rt, rt->d_ple_emb, rt->d_x_q8, M, D);
        pe_q8 = rt->d_x_q8;
      }
      q4_launch_linear(rt, &L->ple_key,   rt->d_ple_emb, pe_q8, rt->d_ple_key, M);
      q4_launch_linear(rt, &L->ple_value, rt->d_ple_emb, pe_q8, rt->d_ple_val, M);
      {
        float eps = hp->rms_eps;
        void* ag[] = { &rt->d_ple_key, &rt->d_res_hc, &rt->d_ple_val,
                       &L->ple_norm_key, &L->ple_norm_query, &rt->d_ple_gated, &M, &hc, &D, &eps };
        cuLaunchKernel(rt->qc.fn_ple_gate_value, (unsigned)(M * hc), 1, 1, 256, 1, 1, 0, rt->qc.stream, ag, NULL);
      }
      if (rt->opts.dump_trace && getenv("LLB_Q4_TRACE_BLK0")) q4_trace_tensor(rt, "ple_gated", rt->d_ple_gated, M * hc_dim);
      {
        float eps = hp->rms_eps;
        void* an[] = { &rt->d_ple_gated, &L->ple_norm_conv, &rt->d_ple_normed, &M, &hc, &D, &eps };
        cuLaunchKernel(rt->qc.fn_grouped_rmsnorm, (unsigned)(M * hc), 1, 1, 256, 1, 1, 0, rt->qc.stream, an, NULL);
      }
      if (save_for_mtp_rb) {
        cuMemcpyDtoDAsync(rt->d_ple_normed_sav, rt->d_ple_normed, (size_t)M * hc_dim * 4, rt->qc.stream);
      }
      {
        int kern = hp->ple_conv_kernel, dil = hp->ple_ngram_size;
        if (capturing && rt->use_dpos_graph) {
          void* ac[] = { &rt->d_res_hc, &rt->d_ple_gated, &rt->d_ple_normed, &L->ple_conv1d,
                         &L->ple_conv_hist, &rt->d_pos, &M, &hc_dim, &kern, &dil };
          cuLaunchKernel(rt->qc.fn_ple_conv1d_add_dpos, (unsigned)((hc_dim + 255) / 256), 1, 1, 256, 1, 1, 0, rt->qc.stream, ac, NULL);
        } else {
          void* ac[] = { &rt->d_res_hc, &rt->d_ple_gated, &rt->d_ple_normed, &L->ple_conv1d,
                         &L->ple_conv_hist, &pos0, &M, &hc_dim, &kern, &dil };
          cuLaunchKernel(rt->qc.fn_ple_conv1d_add, (unsigned)((hc_dim + 255) / 256), 1, 1, 256, 1, 1, 0, rt->qc.stream, ac, NULL);
        }
      }
      q4_trace_tensor(rt, "after_ple", rt->d_res_hc, M * hc_dim);
    }

    // Pre-Attn HC Mix (+ Wave-6B cooperative 1-launch super-fusion on M=1!)
    int attn_q8_ok = -1;
    if (M == 1 && (next_attn_norm_done == 0 || next_attn_norm_done == 3)) {
      const Q4DevMat* wd_s = q4_hc_super_wd(rt, &L->hc_attn_di, &L->hc_attn_down, &L->hc_attn_inject, &L->hc_attn_up, rt->d_hc_inj);
      if (wd_s) {
        attn_q8_ok = q4_launch_hc_super_m1(rt, rt->d_res_hc, rt->d_block_out, rt->d_hc_inj, L->hc_attn_norm,
                                           wd_s, &L->hc_attn_up, rt->d_cur, rt->d_hc_inj, rt->d_x_q8,
                                           (next_attn_norm_done == 3) ? 1 : 0);
      }
    }
    if (attn_q8_ok < 0) {
      if (next_attn_norm_done == 3) {
        q4_run_hc_combine(rt, rt->d_res_hc, rt->d_block_out, rt->d_hc_inj, M);
        next_attn_norm_done = 0;
      }
      attn_q8_ok = q4_run_hc_mix_ex2(rt, rt->d_res_hc, L->hc_attn_norm,
                                     &L->hc_attn_di, &L->hc_attn_down, &L->hc_attn_inject, &L->hc_attn_up,
                                     rt->d_cur, rt->d_hc_inj, rt->opts.use_dp4a_q8 ? rt->d_x_q8 : 0, M,
                                     next_attn_norm_done);
    }
    next_attn_norm_done = 0;
    if (rt->opts.dump_trace && q4_trace_layer_match(il)) {
      char t1[32], t2[32], t3[32];
      snprintf(t1, sizeof t1, "hc_norm-%d", il); q4_trace_tensor(rt, t1, rt->d_xn, M * hc_dim);
      snprintf(t2, sizeof t2, "hc_mixed-%d", il); q4_trace_tensor(rt, t2, rt->d_cur, M * D);
      snprintf(t3, sizeof t3, "hc_inject-%d", il); q4_trace_tensor(rt, t3, rt->d_hc_inj, M * hc);
    }

    // Token Mixer: GDN or QSA
    if (L->is_recr) {
      int conv_dim = hp->ssm_n_group * hp->ssm_d_state * 2 + hp->ssm_d_inner; // 8192
      int nkh = hp->ssm_n_group, nvh = hp->ssm_dt_rank, hd = hp->ssm_d_state;
      float eps = hp->rms_eps;
      CUdeviceptr cur_q8 = 0;
      if (rt->opts.use_dp4a_q8) {
        if (!attn_q8_ok) q4_launch_quant_q8(rt, rt->d_cur, rt->d_x_q8, M, D);
        cur_q8 = rt->d_x_q8;
      }
      int qkv_stride = 0, z_stride = 0, ba_stride = 0;
      CUdeviceptr z_ptr = 0, alpha_sep = 0;
      int fused_gdn_proj = (M >= 1 && M <= 7 && !rt->opts.exact_mode && cur_q8 != 0 &&
                            L->wqkv_z.ptr && L->ssm_ba.ptr && (rt->qc.fn_gdn_qkvz_ba_proj_m7 || (M <= 3 && rt->qc.fn_gdn_qkvz_ba_proj)) &&
                            (L->wqkv_z.ty == Q4_TY_Q5_K || L->wqkv_z.ty == Q4_TY_Q8_SPLIT || L->wqkv_z.ty == Q4_TY_Q4_K) &&
                            (L->ssm_ba.ty == Q4_TY_Q8_SPLIT || L->ssm_ba.ty == Q4_TY_BF16 || L->ssm_ba.ty == Q4_TY_F32));
      if (fused_gdn_proj) {
        int ty_qkv = (int)L->wqkv_z.ty, ty_ba = (int)L->ssm_ba.ty;
        int N_qkv = (int)L->wqkv_z.N, N_ba = (int)L->ssm_ba.N;
        if (M == 1 && rt->qc.fn_gdn_qkvz_ba_proj_m1) {
          unsigned gx = (unsigned)((N_qkv + 3) / 4 + (N_ba + 3) / 4);
          void* ap[] = { &L->wqkv_z.ptr, &ty_qkv, &L->ssm_ba.ptr, &ty_ba,
                         &rt->d_cur, &cur_q8, &rt->d_qkvz, &rt->d_gdn_ba, &N_qkv, &N_ba, &D };
          cuLaunchKernel(rt->qc.fn_gdn_qkvz_ba_proj_m1, gx, 1, 1, 128, 1, 1, 0, rt->qc.stream, ap, NULL);
        } else if (M >= 2 && M <= 7 && ty_qkv == Q4_TY_Q5_K && ty_ba == Q4_TY_Q8_SPLIT && rt->qc.fn_gdn_qkvz_ba_proj_m7_q5k) {
          unsigned gx = (unsigned)((N_qkv + 3) / 4 + (N_ba + 3) / 4);
          void* ap[] = { &L->wqkv_z.ptr, &L->ssm_ba.ptr, &cur_q8, &rt->d_qkvz, &rt->d_gdn_ba, &M, &N_qkv, &N_ba, &D };
          cuLaunchKernel(rt->qc.fn_gdn_qkvz_ba_proj_m7_q5k, gx, 1, 1, 128, 1, 1, 0, rt->qc.stream, ap, NULL);
        } else if (M >= 2 && M <= 7 && rt->qc.fn_gdn_qkvz_ba_proj_m7) {
          unsigned gx = (unsigned)((N_qkv + 1) / 2 + (N_ba + 1) / 2);
          void* ap[] = { &L->wqkv_z.ptr, &ty_qkv, &L->ssm_ba.ptr, &ty_ba,
                         &rt->d_cur, &cur_q8, &rt->d_qkvz, &rt->d_gdn_ba, &M, &N_qkv, &N_ba, &D };
          cuLaunchKernel(rt->qc.fn_gdn_qkvz_ba_proj_m7, gx, 1, 1, 64, 1, 1, 0, rt->qc.stream, ap, NULL);
        } else {
          unsigned gx = (unsigned)((N_qkv + 3) / 4 + (N_ba + 3) / 4);
          void* ap[] = { &L->wqkv_z.ptr, &ty_qkv, &L->ssm_ba.ptr, &ty_ba,
                         &rt->d_cur, &cur_q8, &rt->d_qkvz, &rt->d_gdn_ba, &M, &N_qkv, &N_ba, &D };
          cuLaunchKernel(rt->qc.fn_gdn_qkvz_ba_proj, gx, 1, 1, 128, 1, 1, 0, rt->qc.stream, ap, NULL);
        }
        qkv_stride = conv_dim + hp->ssm_d_inner; // 12288
        z_stride = qkv_stride;
        z_ptr = rt->d_qkvz + (size_t)conv_dim * 4;
        ba_stride = 2 * nvh;
      } else {
        if (L->wqkv_z.ptr) {
          q4_launch_linear(rt, &L->wqkv_z, rt->d_cur, cur_q8, rt->d_qkvz, M);
          qkv_stride = conv_dim + hp->ssm_d_inner; // 12288
          z_stride = qkv_stride;
          z_ptr = rt->d_qkvz + (size_t)conv_dim * 4;
        } else {
          q4_launch_linear(rt, &L->wqkv,  rt->d_cur, cur_q8, rt->d_qkvz, M);
          q4_launch_linear(rt, &L->wgate, rt->d_cur, cur_q8, rt->d_qkvz + (size_t)M * conv_dim * 4, M);
          qkv_stride = conv_dim;
          z_stride = hp->ssm_d_inner;
          z_ptr = rt->d_qkvz + (size_t)M * conv_dim * 4;
        }
        if (L->ssm_ba.ptr) {
          q4_launch_linear(rt, &L->ssm_ba, rt->d_cur, cur_q8, rt->d_gdn_ba, M);
          ba_stride = 2 * nvh;
        } else {
          q4_launch_linear(rt, &L->ssm_beta,  rt->d_cur, cur_q8, rt->d_gdn_ba, M);
          q4_launch_linear(rt, &L->ssm_alpha, rt->d_cur, cur_q8, rt->d_gdn_ba + (size_t)M * nvh * 4, M);
          ba_stride = nvh;
          alpha_sep = rt->d_gdn_ba + (size_t)M * nvh * 4;
        }
      }
      if (M < 16 && !rt->opts.exact_mode && hd == 128 && (conv_dim % hd) == 0 &&
          rt->qc.fn_gdn_prep_all && rt->qc.fn_gdn_prep_all_dpos) {
        // Wave-8: Fuse d_gdn_qkv_sav directly inside gdn_prep_all (eliminates 150 cuMemcpyDtoDAsync graph nodes!)
        CUdeviceptr qkv_sav_arg = save_for_mtp_rb ? rt->d_gdn_qkv_sav[il] : 0;
        unsigned gx = (unsigned)(conv_dim / hd + 1);
        if (capturing && rt->use_dpos_graph) {
          void* ap[] = { &rt->d_qkvz, &qkv_stride, &L->ssm_conv1d, &L->gdn_conv_hist, &rt->d_pos, &rt->d_gdn_conv,
                         &rt->d_gdn_ba, &ba_stride, &alpha_sep, &L->ssm_dt, &L->ssm_a,
                         &rt->d_gdn_beta, &rt->d_gdn_decay, &qkv_sav_arg, &M, &conv_dim, &nkh, &nvh, &hd, &eps };
          cuLaunchKernel(rt->qc.fn_gdn_prep_all_dpos, gx, 1, 1, 128, 1, 1, 0, rt->qc.stream, ap, NULL);
        } else {
          void* ap[] = { &rt->d_qkvz, &qkv_stride, &L->ssm_conv1d, &L->gdn_conv_hist, &pos0, &rt->d_gdn_conv,
                         &rt->d_gdn_ba, &ba_stride, &alpha_sep, &L->ssm_dt, &L->ssm_a,
                         &rt->d_gdn_beta, &rt->d_gdn_decay, &qkv_sav_arg, &M, &conv_dim, &nkh, &nvh, &hd, &eps };
          cuLaunchKernel(rt->qc.fn_gdn_prep_all, gx, 1, 1, 128, 1, 1, 0, rt->qc.stream, ap, NULL);
        }
      } else {
      if (save_for_mtp_rb) {
        for (int m = 0; m < M; m++) {
          cuMemcpyDtoDAsync(rt->d_gdn_qkv_sav[il] + (size_t)m * conv_dim * 4,
                            rt->d_qkvz + (size_t)m * qkv_stride * 4, (size_t)conv_dim * 4, rt->qc.stream);
        }
      }
      {
        if (capturing && rt->use_dpos_graph) {
          void* ac[] = { &rt->d_qkvz, &qkv_stride, &L->ssm_conv1d, &L->gdn_conv_hist, &rt->d_pos, &rt->d_gdn_conv, &M, &conv_dim };
          cuLaunchKernel(rt->qc.fn_gdn_conv_silu_dpos, (unsigned)((conv_dim + 255) / 256), 1, 1, 256, 1, 1, 0, rt->qc.stream, ac, NULL);
        } else if (M >= 16 && rt->qc.fn_gdn_conv_silu_prefill && rt->qc.fn_gdn_conv_hist_save) {
          void* ac[] = { &rt->d_qkvz, &qkv_stride, &L->ssm_conv1d, &L->gdn_conv_hist, &pos0, &rt->d_gdn_conv, &M, &conv_dim };
          cuLaunchKernel(rt->qc.fn_gdn_conv_silu_prefill, (unsigned)((conv_dim + 255) / 256), (unsigned)((M + 15) / 16), 1, 256, 1, 1, 0, rt->qc.stream, ac, NULL);
          void* ah[] = { &rt->d_qkvz, &qkv_stride, &L->gdn_conv_hist, &pos0, &M, &conv_dim };
          cuLaunchKernel(rt->qc.fn_gdn_conv_hist_save, (unsigned)((conv_dim + 255) / 256), 1, 1, 256, 1, 1, 0, rt->qc.stream, ah, NULL);
        } else {
          void* ac[] = { &rt->d_qkvz, &qkv_stride, &L->ssm_conv1d, &L->gdn_conv_hist, &pos0, &rt->d_gdn_conv, &M, &conv_dim };
          cuLaunchKernel(rt->qc.fn_gdn_conv_silu, (unsigned)((conv_dim + 255) / 256), 1, 1, 256, 1, 1, 0, rt->qc.stream, ac, NULL);
        }
      }
      {
        void* ab[] = { &rt->d_gdn_ba, &ba_stride, &alpha_sep, &L->ssm_dt, &L->ssm_a,
                       &rt->d_gdn_beta, &rt->d_gdn_decay, &M, &nvh };
        cuLaunchKernel(rt->qc.fn_gdn_prep_beta_decay, (unsigned)M, 1, 1, 32, 1, 1, 0, rt->qc.stream, ab, NULL);
      }
      {
        void* al[] = { &rt->d_gdn_conv, &conv_dim, &nkh, &hd, &M, &eps };
        cuLaunchKernel(rt->qc.fn_gdn_l2_norm_qk, (unsigned)(2 * nkh), (unsigned)M, 1, 128, 1, 1, 0, rt->qc.stream, al, NULL);
      }
      }
      int use_ring = (save_for_mtp_rb && rt->use_gdn_ring && (M - 1) <= rt->gdn_ring_slots && rt->qc.fn_gdn_recurrence_ring);
      if (save_for_mtp_rb && !use_ring) {
        cuMemcpyDtoDAsync(rt->d_gdn_cout_sav[il], rt->d_gdn_conv, (size_t)M * conv_dim * 4, rt->qc.stream);
        cuMemcpyDtoDAsync(rt->d_gdn_dec_sav[il],  rt->d_gdn_decay, (size_t)M * nvh * 4, rt->qc.stream);
        cuMemcpyDtoDAsync(rt->d_gdn_bet_sav[il],  rt->d_gdn_beta,  (size_t)M * nvh * 4, rt->qc.stream);
      }
      if (use_ring) {
        void* ar[] = { &L->gdn_S, &rt->d_gdn_S_ring[il], &rt->d_gdn_conv, &conv_dim,
                       &rt->d_gdn_decay, &rt->d_gdn_beta, &rt->d_gdn_out, &M, &nkh, &nvh, &hd };
        cuLaunchKernel(rt->qc.fn_gdn_recurrence_ring, (unsigned)nvh, (unsigned)(hd / 16), 1, 128, 1, 1, 0, rt->qc.stream, ar, NULL);
      } else if (M >= 32 && !save_for_mtp_rb && !rt->opts.exact_mode && hd == 128 &&
                 rt->qc.fn_gdn_chunk_prep_hmma && rt->qc.fn_gdn_chunk_scan_hmma && rt->d_gdn_wy_w != 0 &&
                 !(getenv("LLB_Q4_NO_WY_GDN") && atoi(getenv("LLB_Q4_NO_WY_GDN")) != 0)) {
        unsigned n_chunks = (unsigned)((M + 31) / 32);
        void* ap[] = { &rt->d_gdn_conv, &conv_dim, &rt->d_gdn_decay, &rt->d_gdn_beta,
                       &rt->d_gdn_wy_w, &rt->d_gdn_wy_u0, &rt->d_gdn_wy_qdec, &rt->d_gdn_wy_kend,
                       &rt->d_gdn_wy_p, &rt->d_gdn_wy_gend, &M, &nkh, &nvh };
        cuLaunchKernel(rt->qc.fn_gdn_chunk_prep_hmma, (unsigned)nvh, n_chunks, 1, 128, 1, 1, 0, rt->qc.stream, ap, NULL);
        void* as[] = { &L->gdn_S, &rt->d_gdn_wy_w, &rt->d_gdn_wy_u0, &rt->d_gdn_wy_qdec, &rt->d_gdn_wy_kend,
                       &rt->d_gdn_wy_p, &rt->d_gdn_wy_gend, &rt->d_gdn_out, &M, &nvh };
        cuLaunchKernel(rt->qc.fn_gdn_chunk_scan_hmma, (unsigned)nvh, 4u, 1, 128, 1, 1, 0, rt->qc.stream, as, NULL);
      } else {
        void* ar[] = { &L->gdn_S, &rt->d_gdn_conv, &conv_dim, &rt->d_gdn_decay, &rt->d_gdn_beta,
                       &rt->d_gdn_out, &M, &nkh, &nvh, &hd };
        cuLaunchKernel(rt->qc.fn_gdn_recurrence, (unsigned)nvh, (unsigned)(hd / 16), 1, 128, 1, 1, 0, rt->qc.stream, ar, NULL);
      }
      CUdeviceptr n_q8 = 0;
      if (rt->opts.use_dp4a_q8 && !rt->opts.exact_mode && hd == 128 && rt->qc.fn_gdn_gated_rmsnorm_q8) {
        void* ag[] = { &rt->d_gdn_out, &L->ssm_norm, &z_ptr, &z_stride, &rt->d_gdn_normed, &rt->d_x_q8, &M, &nvh, &hd, &eps };
        cuLaunchKernel(rt->qc.fn_gdn_gated_rmsnorm_q8, (unsigned)nvh, (unsigned)M, 1, 128, 1, 1, 0, rt->qc.stream, ag, NULL);
        n_q8 = rt->d_x_q8;
      } else {
        void* ag[] = { &rt->d_gdn_out, &L->ssm_norm, &z_ptr, &z_stride, &rt->d_gdn_normed, &M, &nvh, &hd, &eps };
        cuLaunchKernel(rt->qc.fn_gdn_gated_rmsnorm, (unsigned)nvh, (unsigned)M, 1, 128, 1, 1, 0, rt->qc.stream, ag, NULL);
        if (rt->opts.use_dp4a_q8) {
          q4_launch_quant_q8(rt, rt->d_gdn_normed, rt->d_x_q8, M, hp->ssm_d_inner);
          n_q8 = rt->d_x_q8;
        }
      }
      q4_launch_linear(rt, &L->ssm_out, rt->d_gdn_normed, n_q8, rt->d_block_out, M);
      if (rt->opts.dump_trace && q4_trace_layer_match(il)) {
        char tb[32];
        snprintf(tb, sizeof tb, "qkvz-%d", il); q4_trace_tensor(rt, tb, rt->d_qkvz, M * qkv_stride);
        snprintf(tb, sizeof tb, "conv_silu-%d", il); q4_trace_tensor(rt, tb, rt->d_gdn_conv, M * conv_dim);
        snprintf(tb, sizeof tb, "gdn_out-%d", il); q4_trace_tensor(rt, tb, rt->d_gdn_out, M * hp->ssm_d_inner);
        snprintf(tb, sizeof tb, "gdn_normed-%d", il); q4_trace_tensor(rt, tb, rt->d_gdn_normed, M * hp->ssm_d_inner);
        snprintf(tb, sizeof tb, "lin_attn_out-%d", il); q4_trace_tensor(rt, tb, rt->d_block_out, M * D);
      }
    } else {
      q4_run_qsa_layer_ex(rt, il, pos0, M, attn_q8_ok);
    }

    // Post-Attn HC Combine + Pre-FFN HC Mix (Wave-6B cooperative 1-launch super-fusion on M=1!)
    int ffn_q8_ok = -1;
    if (M == 1) {
      const Q4DevMat* wd_f = q4_hc_super_wd(rt, &L->hc_ffn_di, &L->hc_ffn_down, &L->hc_ffn_inject, &L->hc_ffn_up, rt->d_hc_inj);
      if (wd_f) {
        ffn_q8_ok = q4_launch_hc_super_m1(rt, rt->d_res_hc, rt->d_block_out, rt->d_hc_inj, L->hc_ffn_norm,
                                          wd_f, &L->hc_ffn_up, rt->d_cur, rt->d_hc_inj, rt->d_x_q8, 1);
      }
    }
    if (ffn_q8_ok < 0) {
      int ffn_norm_done = 0;
      if (!rt->opts.exact_mode && !rt->opts.dump_trace && (D & 3) == 0 && rt->qc.fn_hc_combine_norm) {
        float eps = hp->rms_eps;
        CUdeviceptr xnq_out = (M <= rt->m_max && rt->opts.use_dp4a_q8 && rt->d_xn_q8) ? rt->d_xn_q8 : 0;
        unsigned cblk = (D == 2048) ? 512u : 256u;
        void* acn[] = { &rt->d_res_hc, &rt->d_block_out, &rt->d_hc_inj, &L->hc_ffn_norm, &rt->d_xn, &xnq_out,
                        &M, &hc, &D, &eps };
        cuLaunchKernel(rt->qc.fn_hc_combine_norm, (unsigned)(M * hc), 1, 1, cblk, 1, 1, 0, rt->qc.stream, acn, NULL);
        ffn_norm_done = xnq_out ? 2 : 1;
      } else {
        q4_run_hc_combine(rt, rt->d_res_hc, rt->d_block_out, rt->d_hc_inj, M);
      }
      if (rt->opts.dump_trace && q4_trace_layer_match(il)) {
        char tb[32]; snprintf(tb, sizeof tb, "hc_combine-%d", il);
        q4_trace_tensor(rt, tb, rt->d_res_hc, M * hc_dim);
      }
      ffn_q8_ok = q4_run_hc_mix_ex2(rt, rt->d_res_hc, L->hc_ffn_norm,
                                    &L->hc_ffn_di, &L->hc_ffn_down, &L->hc_ffn_inject, &L->hc_ffn_up,
                                    rt->d_cur, rt->d_hc_inj, rt->opts.use_dp4a_q8 ? rt->d_x_q8 : 0, M,
                                    ffn_norm_done);
    }

    // MoE FFN
    q4_run_moe_layer_ex(rt, il, M, ffn_q8_ok);
    if (rt->opts.dump_trace && q4_trace_layer_match(il)) {
      char tb[32];
      snprintf(tb, sizeof tb, "ffn_out-%d", il); q4_trace_tensor(rt, tb, rt->d_block_out, M * D);
      int32_t tids[8]; float tws[8];
      cuStreamSynchronize(rt->qc.stream);
      cuMemcpyDtoH(tids, rt->d_top_ids, 32);
      cuMemcpyDtoH(tws, rt->d_top_w, 32);
      fprintf(stderr, "  TRACE topk-%d token0: [%d(%.4f) %d(%.4f) %d(%.4f) %d(%.4f) %d(%.4f) %d(%.4f) %d(%.4f) %d(%.4f)]\n",
        il, tids[0], tws[0], tids[1], tws[1], tids[2], tws[2], tids[3], tws[3],
        tids[4], tws[4], tids[5], tws[5], tids[6], tws[6], tids[7], tws[7]);
    }

    // Post-FFN HC Combine (Wave-6B defer into next layer/head cooperative HC super-kernel on M=1!)
    if (M == 1 && il + 1 < hp->n_layer && !rt->layers[il + 1].is_ple &&
        q4_hc_super_wd(rt, &rt->layers[il + 1].hc_attn_di, &rt->layers[il + 1].hc_attn_down,
                       &rt->layers[il + 1].hc_attn_inject, &rt->layers[il + 1].hc_attn_up, rt->d_hc_inj) != NULL) {
      next_attn_norm_done = 3;
    } else if (M == 1 && il + 1 == hp->n_layer &&
               q4_hc_super_wd(rt, NULL, &rt->out_hc_down, NULL, &rt->out_hc_up, 0) != NULL) {
      next_attn_norm_done = 3;
    } else if (!rt->opts.exact_mode && !rt->opts.dump_trace && (D & 3) == 0 && rt->qc.fn_hc_combine_norm &&
        il + 1 < hp->n_layer && !rt->layers[il + 1].is_ple) {
      float eps = hp->rms_eps;
      CUdeviceptr xnq_out = (M <= rt->m_max && rt->opts.use_dp4a_q8 && rt->d_xn_q8) ? rt->d_xn_q8 : 0;
      unsigned cblk = (D == 2048) ? 512u : 256u;
      void* acn[] = { &rt->d_res_hc, &rt->d_block_out, &rt->d_hc_inj, &rt->layers[il + 1].hc_attn_norm,
                      &rt->d_xn, &xnq_out, &M, &hc, &D, &eps };
      cuLaunchKernel(rt->qc.fn_hc_combine_norm, (unsigned)(M * hc), 1, 1, cblk, 1, 1, 0, rt->qc.stream, acn, NULL);
      next_attn_norm_done = xnq_out ? 2 : 1;
    } else {
      q4_run_hc_combine(rt, rt->d_res_hc, rt->d_block_out, rt->d_hc_inj, M);
    }

    if (rt->opts.dump_trace) {
      static int trace_all = -1;
      if (trace_all < 0) trace_all = (getenv("LLB_Q4_TRACE_ALL") && atoi(getenv("LLB_Q4_TRACE_ALL")) != 0);
      if (trace_all || il == 0 || il == 1 || il == 3 || il == hp->n_layer - 1) {
        char tag[32]; snprintf(tag, sizeof tag, "blk.%d.l_last", il);
        q4_trace_tensor(rt, tag, rt->d_res_hc, M * hc_dim);
      }
    }
  }

  rt->pos = pos0 + M;

  // 3. Final Head HC Mix (+ deferred layer-39 Post-FFN combine on M=1!) + Save h_nextn + LM Head
  int m_out = all_logits ? M : 1;
  CUdeviceptr res_head = all_logits ? rt->d_res_hc : (rt->d_res_hc + (size_t)(M - 1) * hc_dim * 4);
  int head_q8_ok = -1;
  if (M == 1) {
    const Q4DevMat* wd_h = q4_hc_super_wd(rt, NULL, &rt->out_hc_down, NULL, &rt->out_hc_up, 0);
    if (wd_h) {
      head_q8_ok = q4_launch_hc_super_m1(rt, res_head, rt->d_block_out, rt->d_hc_inj, rt->out_hc_norm,
                                         wd_h, &rt->out_hc_up, rt->d_cur, 0, rt->d_x_q8,
                                         (next_attn_norm_done == 3) ? 1 : 0);
    }
  }
  if (head_q8_ok < 0) {
    if (next_attn_norm_done == 3) {
      q4_run_hc_combine(rt, rt->d_res_hc, rt->d_block_out, rt->d_hc_inj, M);
      next_attn_norm_done = 0;
    }
    head_q8_ok = q4_run_hc_mix_ex(rt, res_head, rt->out_hc_norm, NULL, &rt->out_hc_down, NULL, &rt->out_hc_up,
                                  rt->d_cur, 0, rt->opts.use_dp4a_q8 ? rt->d_x_q8 : 0, m_out);
  }
  if (rt->mtp_ready) {
    cuMemcpyDtoDAsync(rt->d_h_nextn, rt->d_res_hc, (size_t)M * hc_dim * 4, rt->qc.stream);
  }
  q4_trace_tensor(rt, "result_norm", rt->d_cur, D);

  CUdeviceptr cur_q8 = 0;
  if (rt->opts.use_dp4a_q8) {
    if (!head_q8_ok) q4_launch_quant_q8(rt, rt->d_cur, rt->d_x_q8, m_out, D);
    cur_q8 = rt->d_x_q8;
  }
  int bp3_did_argmax = 0;
  if (rt->output_w.ty == Q4_TY_Q6_K_BP3 && rt->d_lm_bp3_lo && rt->d_lm_bp3_erow && cur_q8 != 0 &&
      out_argmax != NULL && out_logits_h == NULL && !rt->opts.dump_trace && !rt->opts.exact_mode &&
      m_out >= 1 && m_out <= 7 && !(rt->opts.mtp_margin > 0.0f && rt->opts.mtp_margin < 0.9999f) &&
      rt->qc.fn_lm_bp3_screen_m1 && rt->qc.fn_lm_bp3_screen_m && rt->qc.fn_lm_bp3_tau &&
      rt->qc.fn_lm_bp3_refine && rt->qc.fn_argmax_merge) {
    int n_parts = 512;
    if (m_out == 1) {
      void* as1[] = { &rt->output_w.ptr, &rt->d_lm_bp3_erow, &cur_q8, &rt->d_logits,
                      &rt->d_argmax_pv, &rt->d_argmax_pi, &V };
      cuLaunchKernel(rt->qc.fn_lm_bp3_screen_m1, (unsigned)n_parts, 1, 1, 128, 1, 1, 0, rt->qc.stream, as1, NULL);
    } else {
      void* asm_a[] = { &rt->output_w.ptr, &rt->d_lm_bp3_erow, &cur_q8, &rt->d_logits,
                        &rt->d_argmax_pv, &rt->d_argmax_pi, &m_out, &V };
      cuLaunchKernel(rt->qc.fn_lm_bp3_screen_m, (unsigned)n_parts, 1, 1, 128, 1, 1,
                     (unsigned)m_out * 2304u, rt->qc.stream, asm_a, NULL);
    }
    void* at[] = { &rt->output_w.ptr, &rt->d_lm_bp3_lo, &cur_q8, &rt->d_argmax_pv, &rt->d_argmax_pi,
                   &rt->d_lm_tau, &rt->d_lm_tau_val, &rt->d_lm_tau_id, &m_out, &n_parts };
    cuLaunchKernel(rt->qc.fn_lm_bp3_tau, 1, (unsigned)m_out, 1, 256, 1, 1, 0, rt->qc.stream, at, NULL);
    void* ar[] = { &rt->output_w.ptr, &rt->d_lm_bp3_lo, &cur_q8, &rt->d_logits,
                   &rt->d_lm_tau, &rt->d_lm_tau_val, &rt->d_lm_tau_id,
                   &rt->d_argmax_pv, &rt->d_argmax_pi, &m_out, &V };
    cuLaunchKernel(rt->qc.fn_lm_bp3_refine, 256, (unsigned)m_out, 1, 128, 1, 1, 0, rt->qc.stream, ar, NULL);
    void* am[] = { &rt->d_argmax_pv, &rt->d_argmax_pi, &rt->d_argmax_id, &rt->d_argmax_val, &m_out };
    cuLaunchKernel(rt->qc.fn_argmax_merge_256, (unsigned)m_out, 1, 1, 256, 1, 1, 0, rt->qc.stream, am, NULL);
    bp3_did_argmax = 1;
  } else {
    q4_launch_linear(rt, &rt->output_w, rt->d_cur, cur_q8, rt->d_logits, m_out);
  }
  q4_trace_tensor(rt, "result_output", rt->d_logits, 16);

  if (out_argmax) {
    if (!bp3_did_argmax) {
      if (V >= 32768 && rt->qc.fn_argmax_part && rt->qc.fn_argmax_merge && rt->d_argmax_pv) {
        void* ap[] = { &rt->d_logits, &rt->d_argmax_pv, &rt->d_argmax_pi, &m_out, &V };
        cuLaunchKernel(rt->qc.fn_argmax_part, 64, (unsigned)m_out, 1, 256, 1, 1, 0, rt->qc.stream, ap, NULL);
        void* am[] = { &rt->d_argmax_pv, &rt->d_argmax_pi, &rt->d_argmax_id, &rt->d_argmax_val, &m_out };
        cuLaunchKernel(rt->qc.fn_argmax_merge, (unsigned)m_out, 1, 1, 64, 1, 1, 0, rt->qc.stream, am, NULL);
      } else {
        void* aa[] = { &rt->d_logits, &rt->d_argmax_id, &rt->d_argmax_val, &m_out, &V };
        cuLaunchKernel(rt->qc.fn_argmax, (unsigned)m_out, 1, 1, 256, 1, 1, 0, rt->qc.stream, aa, NULL);
      }
    }
    if (!capturing) cuMemcpyDtoHAsync(out_argmax, rt->d_argmax_id, (size_t)m_out * 4, rt->qc.stream);
  }
  if (capturing) {
    rt->in_graph_capture = 0;
    CUgraph* dst_g = can_m1_graph ? &rt->g_m1[g_bucket] : &rt->g_ver[M][g_bucket];
    CUgraphExec* dst_e = can_m1_graph ? &rt->ge_m1[g_bucket] : &rt->ge_ver[M][g_bucket];
    if (cuStreamEndCapture(rt->qc.stream, dst_g) == CUDA_SUCCESS &&
        cuGraphInstantiate(dst_e, *dst_g, 0) == CUDA_SUCCESS) {
      if (can_m1_graph) rt->g_m1_ok[g_bucket] = 1;
      else rt->g_ver_ok[M][g_bucket] = 1;
      fprintf(stderr, "qwen4: captured zero-update d_pos CUDA Graph (M=%d bucket=%d, 0 param updates/step!)\n", M, g_bucket);
      if (cuGraphLaunch(*dst_e, rt->qc.stream) == CUDA_SUCCESS) {
        cuMemcpyDtoHAsync(out_argmax, rt->d_argmax_id, (size_t)M * 4, rt->qc.stream);
        CUresult sr = cuStreamSynchronize(rt->qc.stream);
        if (sr == CUDA_SUCCESS) { rt->pos = pos0 + M; return 0; }
      }
    }
    // Capture failed: disable graph, restore ple_prev_hist, and execute eagerly once for this token
    rt->graph_disabled = 1;
    rt->pos = pos0;
    memcpy(rt->ple_prev_hist, ple_bak_cap, sizeof ple_bak_cap);
    return q4_forward_chunk(rt, ids, M, all_logits, save_for_mtp_rb, out_argmax, out_logits_h);
  }
  if (out_logits_h) {
    cuMemcpyDtoHAsync(out_logits_h, rt->d_logits, (size_t)m_out * (size_t)V * 4, rt->qc.stream);
  }
  CUresult sr = cuStreamSynchronize(rt->qc.stream);
  if (sr != CUDA_SUCCESS) {
    fprintf(stderr, "qwen4: FATAL CUDA error %d after forward_chunk (pos=%d M=%d)\n", (int)sr, pos0, M);
    return -1;
  }
  if (M == 1) rt->router_dump_step++;
  return 0;
}

// ---- MTP 1-Layer Speculative Draft Step (blk.40) ----------------------------
static inline int q4_mtp_draft_step(Q4Runtime* rt, int32_t tok_id, CUdeviceptr d_h_in, int pos_mtp,
                                    int32_t* out_draft_id, CUdeviceptr d_h_out, float* out_margin) {
  const Q4HParams* hp = &rt->meta.hp;
  int il = hp->n_layer;
  Q4LayerDev* L = &rt->layers[il];
  int D = hp->n_embd, hc = hp->hc_count, hc_dim = hc * D, M = 1, one = 1;
  float eps = hp->rms_eps;

  int use_idx = (rt->d_mtp_draft_ids != 0 && rt->mtp_draft_n > 0 &&
                 rt->opts.use_dp4a_q8 && q4_type_supports_dp4a((int)rt->output_w.ty) &&
                 rt->qc.fn_linear_q8_indexed != NULL);
  int V_use = use_idx ? rt->mtp_draft_n : (int)rt->output_w.N;
  int use_conf = (rt->opts.mtp_conf > 0.0f && V_use >= 64 && rt->qc.fn_argmax_part2 &&
                  rt->qc.fn_argmax_merge2 && rt->d_argmax_pv && rt->d_argmax_pv2);

  // Wave-5.2/6B Zero-Param-Update d_pos CUDA Graph Fast Path for MTP Draft (aligned with :2817!)
  int sparse_thr = (hp->idx_top_k > 0) ? hp->idx_top_k : 2048;
  int kpool_g = (hp->idx_kpool > 0) ? hp->idx_kpool : 4;
  int g_bucket = ((pos_mtp + 1) / kpool_g > sparse_thr / kpool_g) ? 2 : 1;
  int can_mtp_graph = (d_h_in == rt->d_mtp_h_cur && d_h_out == rt->d_mtp_h_cur &&
                       L->exps_resident && !rt->opts.dump_trace && !rt->graph_disabled &&
                       rt->use_dpos_graph && pos_mtp >= 0 &&
                       (g_bucket < 2 || (rt->qc.fn_idx_q_norm_rope_dpos && rt->qc.fn_idx_score_topk_dpos)));
  if (can_mtp_graph && rt->g_mtp_ok[g_bucket] && rt->g_mtp_vuse[g_bucket] == V_use) {
    cuMemcpyHtoDAsync(rt->d_pos, &pos_mtp, 4, rt->qc.stream);
    cuMemcpyHtoDAsync(rt->d_ids, &tok_id, 4, rt->qc.stream);
    if (cuGraphLaunch(rt->ge_mtp[g_bucket], rt->qc.stream) == CUDA_SUCCESS) {
      int32_t raw_idx = 0;
      float margin = 1e9f;
      cuMemcpyDtoHAsync(&raw_idx, rt->d_argmax_id, 4, rt->qc.stream);
      if (use_conf) cuMemcpyDtoHAsync(&margin, rt->d_argmax_val, 4, rt->qc.stream);
      CUresult sr = cuStreamSynchronize(rt->qc.stream);
      if (sr != CUDA_SUCCESS) {
        fprintf(stderr, "qwen4: FATAL CUDA error %d in mtp d_pos graph (pos_mtp=%d)\n", (int)sr, pos_mtp);
        return -1;
      }
      *out_draft_id = (use_idx && raw_idx >= 0 && raw_idx < rt->mtp_draft_n)
                      ? rt->h_mtp_draft_ids[raw_idx] : raw_idx;
      if (out_margin) *out_margin = margin;
      return 0;
    }
    rt->g_mtp_ok[g_bucket] = 0;
  }

  // 1. Shared token_embd lookup -> d_mtp_tok_emb [1, D]
  cuMemcpyHtoDAsync(rt->d_ids, &tok_id, 4, rt->qc.stream);
  int capturing = 0;
  if (can_mtp_graph && (!rt->g_mtp_ok[g_bucket] || rt->g_mtp_vuse[g_bucket] != V_use)) {
    if (rt->g_mtp_ok[g_bucket]) {
      cuGraphExecDestroy(rt->ge_mtp[g_bucket]);
      cuGraphDestroy(rt->g_mtp[g_bucket]);
      rt->g_mtp_ok[g_bucket] = 0;
    }
    cuMemcpyHtoDAsync(rt->d_pos, &pos_mtp, 4, rt->qc.stream);
    if (cuStreamBeginCapture(rt->qc.stream, CU_STREAM_CAPTURE_MODE_RELAXED) == CUDA_SUCCESS) {
      capturing = 1;
      rt->in_graph_capture = 1;
    }
  }
  {
    int ty = (int)rt->tok_embd.ty;
    void* ae[] = { &rt->tok_embd.ptr, &ty, &rt->d_ids, &rt->d_mtp_tok_emb, &M, &D, &one };
    cuLaunchKernel(rt->qc.fn_embed_hc_init, 1, 1, 1, 256, 1, 1, 0, rt->qc.stream, ae, NULL);
  }
  // 2. Per-stream [RMSNorm(e, enorm) ; RMSNorm(h_s, hnorm_s)] -> eh_cat [hc, 2*D]
  {
    void* ap[] = { &rt->d_mtp_tok_emb, &d_h_in, &L->nextn_enorm, &L->nextn_hnorm,
                   &rt->d_eh_cat, &M, &hc, &D, &eps };
    cuLaunchKernel(rt->qc.fn_mtp_prep_eh, (unsigned)hc, 1, 1, 256, 1, 1, 0, rt->qc.stream, ap, NULL);
  }
  // 3. Per-stream eh_proj [4096 -> 2048] across M*hc=4 rows -> d_res_hc [4, 2048]
  {
    CUdeviceptr eh_q8 = 0;
    if (rt->opts.use_dp4a_q8) {
      q4_launch_quant_q8(rt, rt->d_eh_cat, rt->d_x_q8, hc, 2 * D);
      eh_q8 = rt->d_x_q8;
    }
    q4_launch_linear(rt, &L->nextn_eh_proj, rt->d_eh_cat, eh_q8, rt->d_res_hc, hc);
  }
  // 4. Full-Attn QSA + MoE FFN on blk.40 (Wave-6B cooperative 1-launch HC super-fusion!)
  int aq_ok = -1;
  {
    const Q4DevMat* wd_a = q4_hc_super_wd(rt, &L->hc_attn_di, &L->hc_attn_down, &L->hc_attn_inject, &L->hc_attn_up, rt->d_hc_inj);
    if (wd_a) {
      aq_ok = q4_launch_hc_super_m1(rt, rt->d_res_hc, 0, 0, L->hc_attn_norm,
                                    wd_a, &L->hc_attn_up, rt->d_cur, rt->d_hc_inj, rt->d_x_q8, 0);
    }
  }
  if (aq_ok < 0) {
    aq_ok = q4_run_hc_mix_ex2(rt, rt->d_res_hc, L->hc_attn_norm,
                              &L->hc_attn_di, &L->hc_attn_down, &L->hc_attn_inject, &L->hc_attn_up,
                              rt->d_cur, rt->d_hc_inj, rt->opts.use_dp4a_q8 ? rt->d_x_q8 : 0, 1, 0);
  }
  q4_run_qsa_layer_ex(rt, il, pos_mtp, 1, aq_ok);
  int fq_ok = -1;
  {
    const Q4DevMat* wd_f = q4_hc_super_wd(rt, &L->hc_ffn_di, &L->hc_ffn_down, &L->hc_ffn_inject, &L->hc_ffn_up, rt->d_hc_inj);
    if (wd_f) {
      fq_ok = q4_launch_hc_super_m1(rt, rt->d_res_hc, rt->d_block_out, rt->d_hc_inj, L->hc_ffn_norm,
                                    wd_f, &L->hc_ffn_up, rt->d_cur, rt->d_hc_inj, rt->d_x_q8, 1);
    }
  }
  if (fq_ok < 0) {
    int m_ffn_skip = 0;
    if (!rt->opts.exact_mode && (D & 3) == 0 && rt->qc.fn_hc_combine_norm) {
      CUdeviceptr xnq_out = (rt->opts.use_dp4a_q8 && rt->d_xn_q8) ? rt->d_xn_q8 : 0;
      unsigned cblk = (D == 2048) ? 512u : 256u;
      void* acn[] = { &rt->d_res_hc, &rt->d_block_out, &rt->d_hc_inj, &L->hc_ffn_norm, &rt->d_xn, &xnq_out,
                      &M, &hc, &D, &eps };
      cuLaunchKernel(rt->qc.fn_hc_combine_norm, (unsigned)hc, 1, 1, cblk, 1, 1, 0, rt->qc.stream, acn, NULL);
      m_ffn_skip = xnq_out ? 2 : 1;
    } else {
      q4_run_hc_combine(rt, rt->d_res_hc, rt->d_block_out, rt->d_hc_inj, 1);
    }
    fq_ok = q4_run_hc_mix_ex2(rt, rt->d_res_hc, L->hc_ffn_norm,
                              &L->hc_ffn_di, &L->hc_ffn_down, &L->hc_ffn_inject, &L->hc_ffn_up,
                              rt->d_cur, rt->d_hc_inj, rt->opts.use_dp4a_q8 ? rt->d_x_q8 : 0, 1, m_ffn_skip);
  }
  q4_run_moe_layer_ex(rt, il, 1, fq_ok);

  // 5. Post-FFN Combine + MTP Head HC Mix + Save d_h_out + Zero-VRAM Indexed Top-41K output.weight + Argmax
  int hq_ok = -1;
  {
    const Q4DevMat* wd_h = q4_hc_super_wd(rt, NULL, &L->nextn_hc_head_down, NULL, &L->nextn_hc_head_up, 0);
    if (wd_h) {
      hq_ok = q4_launch_hc_super_m1(rt, rt->d_res_hc, rt->d_block_out, rt->d_hc_inj, L->nextn_hc_head_norm,
                                    wd_h, &L->nextn_hc_head_up, rt->d_cur, 0, rt->d_x_q8, 1);
    }
  }
  if (hq_ok < 0) {
    int m_hd_skip = 0;
    if (!rt->opts.exact_mode && (D & 3) == 0 && rt->qc.fn_hc_combine_norm) {
      CUdeviceptr xnq_out = (rt->opts.use_dp4a_q8 && rt->d_xn_q8) ? rt->d_xn_q8 : 0;
      unsigned cblk = (D == 2048) ? 512u : 256u;
      void* acn[] = { &rt->d_res_hc, &rt->d_block_out, &rt->d_hc_inj, &L->nextn_hc_head_norm, &rt->d_xn, &xnq_out,
                      &M, &hc, &D, &eps };
      cuLaunchKernel(rt->qc.fn_hc_combine_norm, (unsigned)hc, 1, 1, cblk, 1, 1, 0, rt->qc.stream, acn, NULL);
      m_hd_skip = xnq_out ? 2 : 1;
    } else {
      q4_run_hc_combine(rt, rt->d_res_hc, rt->d_block_out, rt->d_hc_inj, 1);
    }
    hq_ok = q4_run_hc_mix_ex2(rt, rt->d_res_hc, L->nextn_hc_head_norm, NULL,
                              &L->nextn_hc_head_down, NULL, &L->nextn_hc_head_up,
                              rt->d_cur, 0, rt->opts.use_dp4a_q8 ? rt->d_x_q8 : 0, 1, m_hd_skip);
  }
  if (d_h_out) cuMemcpyDtoDAsync(d_h_out, rt->d_res_hc, (size_t)hc_dim * 4, rt->qc.stream);
  {
    CUdeviceptr cur_q8 = 0;
    if (rt->opts.use_dp4a_q8) {
      if (!hq_ok) q4_launch_quant_q8(rt, rt->d_cur, rt->d_x_q8, 1, D);
      cur_q8 = rt->d_x_q8;
    }
    if (use_idx) {
      if (rt->output_w.ty == Q4_TY_Q6_K_BP3 && rt->d_lm_bp3_lo && rt->qc.fn_linear_q8_indexed_bp3) {
        // Plane-H-only speculative draft head (-46% bytes, 81us -> ~44us); target trunk ALWAYS verifies 6-bit exact!
        CUdeviceptr draft_lo = rt->opts.exact_mode ? rt->d_lm_bp3_lo : 0;
        void* ai[] = { &rt->output_w.ptr, &draft_lo, &cur_q8, &rt->d_mtp_draft_ids, &rt->d_logits, &one, &V_use };
        cuLaunchKernel(rt->qc.fn_linear_q8_indexed_bp3, (unsigned)((V_use + 3) / 4), 1, 1, 128, 1, 1, 0, rt->qc.stream, ai, NULL);
      } else {
        int out_ty = (int)rt->output_w.ty;
        void* ai[] = { &rt->output_w.ptr, &out_ty, &cur_q8, &rt->d_mtp_draft_ids, &rt->d_logits, &one, &V_use, &D };
        cuLaunchKernel(rt->qc.fn_linear_q8_indexed, (unsigned)((V_use + 3) / 4), 1, 1, 128, 1, 1, 0, rt->qc.stream, ai, NULL);
      }
    } else {
      q4_launch_linear(rt, &rt->output_w, rt->d_cur, cur_q8, rt->d_logits, 1);
    }
    if (use_conf) {
      void* ap[] = { &rt->d_logits, &rt->d_argmax_pv, &rt->d_argmax_pv2, &rt->d_argmax_pi, &one, &V_use };
      cuLaunchKernel(rt->qc.fn_argmax_part2, 64, 1, 1, 256, 1, 1, 0, rt->qc.stream, ap, NULL);
      void* am[] = { &rt->d_argmax_pv, &rt->d_argmax_pv2, &rt->d_argmax_pi, &rt->d_argmax_id, &rt->d_argmax_val, &one };
      cuLaunchKernel(rt->qc.fn_argmax_merge2, 1, 1, 1, 64, 1, 1, 0, rt->qc.stream, am, NULL);
    } else if (V_use >= 32768 && rt->qc.fn_argmax_part && rt->qc.fn_argmax_merge && rt->d_argmax_pv) {
      void* ap[] = { &rt->d_logits, &rt->d_argmax_pv, &rt->d_argmax_pi, &one, &V_use };
      cuLaunchKernel(rt->qc.fn_argmax_part, 64, 1, 1, 256, 1, 1, 0, rt->qc.stream, ap, NULL);
      void* am[] = { &rt->d_argmax_pv, &rt->d_argmax_pi, &rt->d_argmax_id, &rt->d_argmax_val, &one };
      cuLaunchKernel(rt->qc.fn_argmax_merge, 1, 1, 1, 64, 1, 1, 0, rt->qc.stream, am, NULL);
    } else {
      void* aa[] = { &rt->d_logits, &rt->d_argmax_id, &rt->d_argmax_val, &one, &V_use };
      cuLaunchKernel(rt->qc.fn_argmax, 1, 1, 1, 256, 1, 1, 0, rt->qc.stream, aa, NULL);
    }
    int32_t raw_idx = 0;
    float margin = 1e9f;
    if (capturing) {
      rt->in_graph_capture = 0;
      if (cuStreamEndCapture(rt->qc.stream, &rt->g_mtp[g_bucket]) == CUDA_SUCCESS &&
          cuGraphInstantiate(&rt->ge_mtp[g_bucket], rt->g_mtp[g_bucket], 0) == CUDA_SUCCESS) {
        rt->g_mtp_ok[g_bucket] = 1;
        rt->g_mtp_vuse[g_bucket] = V_use;
        cuGraphLaunch(rt->ge_mtp[g_bucket], rt->qc.stream);
      }
    }
    cuMemcpyDtoHAsync(&raw_idx, rt->d_argmax_id, 4, rt->qc.stream);
    if (use_conf) cuMemcpyDtoHAsync(&margin, rt->d_argmax_val, 4, rt->qc.stream);
    CUresult sr = cuStreamSynchronize(rt->qc.stream);
    if (sr != CUDA_SUCCESS) {
      fprintf(stderr, "qwen4: FATAL CUDA error %d after mtp_draft_step (pos_mtp=%d use_idx=%d)\n", (int)sr, pos_mtp, use_idx);
      return -1;
    }
    *out_draft_id = (use_idx && raw_idx >= 0 && raw_idx < rt->mtp_draft_n)
                    ? rt->h_mtp_draft_ids[raw_idx] : raw_idx;
    if (out_margin) *out_margin = margin;
  }
  return 0;
}

// Populate blk.40 MTP KV cache (kv_only: skips wq 17MB, flash_attn, & wo 8.9MB! + d_pos CUDA Graph for M=1..4!)
static inline void q4_mtp_prefill_kv(Q4Runtime* rt, const int32_t* next_ids, CUdeviceptr d_h_seq, int pos_mtp, int M) {
  if (!rt->mtp_ready || M <= 0) return;
  const Q4HParams* hp = &rt->meta.hp;
  int il = hp->n_layer;
  Q4LayerDev* L = &rt->layers[il];
  int D = hp->n_embd, hc = hp->hc_count, hc_dim = hc * D, one = 1;
  float eps = hp->rms_eps;

  int can_kv_graph = (d_h_seq == rt->d_h_nextn && M >= 1 && M <= Q4_MTP_MAX_K &&
                      !rt->opts.dump_trace && !rt->graph_disabled && rt->use_dpos_graph && pos_mtp >= 0);
  if (can_kv_graph && rt->g_mtp_kv_ok[M]) {
    cuMemcpyHtoDAsync(rt->d_pos, &pos_mtp, 4, rt->qc.stream);
    cuMemcpyHtoDAsync(rt->d_ids, next_ids, (size_t)M * 4, rt->qc.stream);
    if (cuGraphLaunch(rt->ge_mtp_kv[M], rt->qc.stream) == CUDA_SUCCESS) return;
    rt->g_mtp_kv_ok[M] = 0;
  }
  int capturing = 0;
  if (can_kv_graph && !rt->g_mtp_kv_ok[M]) {
    cuMemcpyHtoDAsync(rt->d_pos, &pos_mtp, 4, rt->qc.stream);
    cuMemcpyHtoDAsync(rt->d_ids, next_ids, (size_t)M * 4, rt->qc.stream);
    if (cuStreamBeginCapture(rt->qc.stream, CU_STREAM_CAPTURE_MODE_RELAXED) == CUDA_SUCCESS) {
      capturing = 1;
      rt->in_graph_capture = 1;
    }
  }

  int off = 0;
  while (off < M) {
    int ch = M - off;
    if (ch > 16) ch = 16;
    CUdeviceptr dh = d_h_seq + (size_t)off * (size_t)hc_dim * 4u;
    if (!capturing) cuMemcpyHtoDAsync(rt->d_ids, next_ids + off, (size_t)ch * 4, rt->qc.stream);
    {
      int ty = (int)rt->tok_embd.ty;
      void* ae[] = { &rt->tok_embd.ptr, &ty, &rt->d_ids, &rt->d_mtp_tok_emb, &ch, &D, &one };
      cuLaunchKernel(rt->qc.fn_embed_hc_init, (unsigned)ch, 1, 1, 256, 1, 1, 0, rt->qc.stream, ae, NULL);
    }
    {
      void* ap[] = { &rt->d_mtp_tok_emb, &dh, &L->nextn_enorm, &L->nextn_hnorm,
                     &rt->d_eh_cat, &ch, &hc, &D, &eps };
      cuLaunchKernel(rt->qc.fn_mtp_prep_eh, (unsigned)(ch * hc), 1, 1, 256, 1, 1, 0, rt->qc.stream, ap, NULL);
    }
    {
      int mhc = ch * hc;
      CUdeviceptr eh_q8 = 0;
      if (rt->opts.use_dp4a_q8) {
        q4_launch_quant_q8(rt, rt->d_eh_cat, rt->d_x_q8, mhc, 2 * D);
        eh_q8 = rt->d_x_q8;
      }
      q4_launch_linear(rt, &L->nextn_eh_proj, rt->d_eh_cat, eh_q8, rt->d_res_hc, mhc);
    }
    int aq_ok = q4_run_hc_mix_ex(rt, rt->d_res_hc, L->hc_attn_norm,
                                 &L->hc_attn_di, &L->hc_attn_down, &L->hc_attn_inject, &L->hc_attn_up,
                                 rt->d_cur, rt->d_hc_inj, rt->opts.use_dp4a_q8 ? rt->d_x_q8 : 0, ch);
    q4_run_qsa_layer_ex2(rt, il, pos_mtp + off, ch, aq_ok, 1);
    off += ch;
  }
  if (capturing) {
    rt->in_graph_capture = 0;
    if (cuStreamEndCapture(rt->qc.stream, &rt->g_mtp_kv[M]) == CUDA_SUCCESS &&
        cuGraphInstantiate(&rt->ge_mtp_kv[M], rt->g_mtp_kv[M], 0) == CUDA_SUCCESS) {
      rt->g_mtp_kv_ok[M] = 1;
      cuGraphLaunch(rt->ge_mtp_kv[M], rt->qc.stream);
    }
  }
}

// ---- Exact MTP Speculative Decode Step (Class-1 Target-Exact!) --------------
// Given current target token `cur_tok` (with its trunk hidden state in rt->d_mtp_h_cur),
// drafts 1..K tokens (confidence-gated Auto-K when --mtp-conf > 0), runs 1 batched trunk verify
// of B=k_actual+1 tokens, accepts longest prefix + bonus token, performs 1-kernel exact GDN+PLE
// rollback on partial acceptance, and returns 1..K+1 target-exact tokens!
static inline int q4_mtp_spec_step(Q4Runtime* rt, int32_t cur_tok, int K, int32_t* out_toks) {
  const Q4HParams* hp = &rt->meta.hp;
  if (K > Q4_MTP_MAX_K) K = Q4_MTP_MAX_K;
  int D = hp->n_embd, hc_dim = hp->hc_count * D;
  int pos0 = rt->pos;
  if (pos0 < 0 || pos0 >= rt->opts.ctx_cap) return 0;
  if (pos0 + K + 1 > rt->opts.ctx_cap) K = rt->opts.ctx_cap - pos0 - 1;
  if (K <= 0) {
    int32_t nxt = 0;
    if (q4_forward_chunk(rt, &cur_tok, 1, 0, 0, &nxt, NULL) != 0) return 0;
    if (rt->mtp_ready) cuMemcpyDtoDAsync(rt->d_mtp_h_cur, rt->d_h_nextn, (size_t)hc_dim * 4, rt->qc.stream);
    out_toks[0] = nxt;
    return 1;
  }

  // 1. Draft 1..K tokens using 1-layer MTP head (Zero-Sync GPU chaining on warm graph when mtp_conf == 0!)
  double td0 = q4_now_ms();
  int32_t batch_toks[Q4_MTP_MAX_K + 1];
  batch_toks[0] = cur_tok;
  CUdeviceptr h_cur = rt->d_mtp_h_cur;
  int k_actual = K;
  {
    int sparse_thr = (hp->idx_top_k > 0) ? hp->idx_top_k : 2048;
    int kpool_g = (hp->idx_kpool > 0) ? hp->idx_kpool : 4;
    int sparse_blks = sparse_thr / kpool_g;
    int b0 = (pos0 / kpool_g > sparse_blks) ? 2 : 1;
    int b1 = ((pos0 + K - 1) / kpool_g > sparse_blks) ? 2 : 1;
    int use_idx = (rt->d_mtp_draft_ids != 0 && rt->mtp_draft_n > 0 &&
                   rt->opts.use_dp4a_q8 && q4_type_supports_dp4a((int)rt->output_w.ty) &&
                   rt->qc.fn_linear_q8_indexed != NULL);
    int V_use = use_idx ? rt->mtp_draft_n : (int)rt->output_w.N;
    if (rt->opts.mtp_conf <= 0.0f && K >= 2 && b0 == b1 && rt->g_mtp_ok[b0] &&
        rt->g_mtp_vuse[b0] == V_use && rt->qc.fn_mtp_remap_id && rt->d_mtp_batch && !rt->graph_disabled) {
      CUdeviceptr dids = use_idx ? rt->d_mtp_draft_ids : 0;
      int dn = use_idx ? rt->mtp_draft_n : 0;
      cuMemsetD32Async(rt->d_ids, (uint32_t)cur_tok, 1, rt->qc.stream);
      for (int k = 0; k < K; k++) {
        int slot = k + 1;
        cuMemsetD32Async(rt->d_pos, (uint32_t)(pos0 - 1 + k), 1, rt->qc.stream);
        cuGraphLaunch(rt->ge_mtp[b0], rt->qc.stream);
        void* ar[] = { &rt->d_argmax_id, &dids, &dn, &rt->d_ids, &rt->d_mtp_batch, &slot };
        cuLaunchKernel(rt->qc.fn_mtp_remap_id, 1, 1, 1, 1, 1, 1, 0, rt->qc.stream, ar, NULL);
      }
      cuMemcpyDtoHAsync(batch_toks + 1, rt->d_mtp_batch + 4u, (size_t)K * 4u, rt->qc.stream);
      cuStreamSynchronize(rt->qc.stream);
    } else {
      for (int k = 0; k < K; k++) {
        int32_t dtok = 0;
        float margin = 1e9f;
        q4_mtp_draft_step(rt, batch_toks[k], h_cur, pos0 - 1 + k, &dtok, rt->d_mtp_h_cur, &margin);
        batch_toks[k + 1] = dtok;
        h_cur = rt->d_mtp_h_cur;
        if (rt->opts.mtp_conf > 0.0f && k + 1 < K && margin < rt->opts.mtp_conf) {
          k_actual = k + 1;
          break;
        }
      }
    }
  }
  double tv0 = q4_now_ms();
  rt->mtp_draft_ms += (tv0 - td0);

  // 2. Snapshot GDN + PLE state BEFORE batched verify of B = k_actual + 1 tokens
  int B = k_actual + 1;
  int use_ring = (rt->use_gdn_ring && (B - 1) <= rt->gdn_ring_slots && rt->qc.fn_gdn_recurrence_ring != NULL);
  int conv_dim = hp->ssm_n_group * hp->ssm_d_state * 2 + hp->ssm_d_inner;
  int32_t ple_prev_bak[Q4_MAX_PLE_NGRAM];
  memcpy(ple_prev_bak, rt->ple_prev_hist, sizeof ple_prev_bak);
  // Wave-8: When use_ring && fn_mtp_bak_conv_all, backup runs INSIDE q4_forward_chunk (inside ge_ver graph!)
  if (!(use_ring && rt->d_gdn_rb && rt->n_gdn_layers > 0 && rt->qc.fn_mtp_bak_conv_all && conv_dim <= 8192)) {
    for (int il = 0; il < hp->n_layer; il++) {
      Q4LayerDev* L = &rt->layers[il];
      if (L->is_recr) {
        if (!use_ring) {
          cuMemcpyDtoDAsync(rt->d_gdn_S_bak[il], L->gdn_S, (size_t)hp->ssm_dt_rank * hp->ssm_d_state * hp->ssm_d_state * 4, rt->qc.stream);
        }
        cuMemcpyDtoDAsync(rt->d_gdn_conv_bak[il], L->gdn_conv_hist, 4 * 8192 * 4, rt->qc.stream);
      }
      if (L->is_ple) {
        cuMemcpyDtoDAsync(rt->d_ple_conv_bak, L->ple_conv_hist, 16 * (size_t)hc_dim * 4, rt->qc.stream);
      }
    }
  }

  // 3. Batched verify forward (B = k_actual + 1, all_logits = 1, save_for_mtp_rb = 1)
  int32_t verify_ids[Q4_MTP_MAX_K + 1];
  q4_forward_chunk(rt, batch_toks, B, 1, 1, verify_ids, NULL);

  // 4. Compare verified target argmax vs drafted tokens (exact greedy default; opt-in --mtp-margin soft-margin!)
  int n_accept = 0;
  float max_gap = (rt->opts.mtp_margin > 0.0f && rt->opts.mtp_margin < 0.9999f && !rt->opts.exact_mode)
                  ? -logf(rt->opts.mtp_margin) : -1.0f;
  while (n_accept < k_actual) {
    int32_t d = batch_toks[n_accept + 1];
    int ok = (verify_ids[n_accept] == d);
    if (!ok && max_gap >= 0.0f && d >= 0 && d < hp->n_vocab) {
      float best_l = 0.0f, draft_l = -1e30f;
      cuMemcpyDtoH(&best_l, rt->d_argmax_val + (size_t)n_accept * 4u, 4);
      cuMemcpyDtoH(&draft_l, rt->d_logits + ((size_t)n_accept * (size_t)hp->n_vocab + (size_t)d) * 4u, 4);
      if (best_l - draft_l <= max_gap) ok = 1;
    }
    if (!ok) break;
    out_toks[n_accept] = d;
    n_accept++;
  }
  // Always emit bonus / correction token from target!
  out_toks[n_accept] = verify_ids[n_accept];
  int n_emit = n_accept + 1;
  rt->mtp_drafted  += (uint64_t)k_actual;
  rt->mtp_accepted += (uint64_t)n_accept;
  rt->mtp_steps++;

  // Update d_mtp_h_cur to the trunk hidden state of the last accepted/emitted slot (`n_accept`)
  cuMemcpyDtoDAsync(rt->d_mtp_h_cur, rt->d_h_nextn + (size_t)n_accept * hc_dim * 4, (size_t)hc_dim * 4, rt->qc.stream);

  // 5. Exact rollback if n_accept < k_actual (1-kernel ALL-30-layer GDN rollback + 1 PLE layer!)
  if (n_accept < k_actual) {
    rt->pos = pos0 + n_emit;
    // Rollback PLE predecessor window
    memcpy(rt->ple_prev_hist, ple_prev_bak, sizeof ple_prev_bak);
    int n_prev = hp->ple_ngram_size - 1;
    for (int m = 0; m < n_emit; m++) {
      for (int s = n_prev - 1; s > 0; s--) rt->ple_prev_hist[s] = rt->ple_prev_hist[s - 1];
      if (n_prev > 0) rt->ple_prev_hist[0] = batch_toks[m];
    }
    int nkh = hp->ssm_n_group, nvh = hp->ssm_dt_rank, hd = hp->ssm_d_state;
    if (use_ring && rt->d_gdn_rb && rt->n_gdn_layers > 0 && rt->qc.fn_mtp_rollback_gdn_all) {
      int state_f4 = (nvh * hd * hd) / 4;
      void* arb[] = { &rt->d_gdn_rb, &rt->n_gdn_layers, &state_f4, &conv_dim, &pos0, &n_accept, &n_emit };
      cuLaunchKernel(rt->qc.fn_mtp_rollback_gdn_all, (unsigned)rt->n_gdn_layers, 128u, 1,
                     256, 1, 1, 0, rt->qc.stream, arb, NULL);
      if (hp->ple_layer >= 0 && hp->ple_layer < hp->n_layer && rt->layers[hp->ple_layer].is_ple) {
        Q4LayerDev* L = &rt->layers[hp->ple_layer];
        cuMemcpyDtoDAsync(L->ple_conv_hist, rt->d_ple_conv_bak, 16 * (size_t)hc_dim * 4, rt->qc.stream);
        int kern = hp->ple_conv_kernel, dil = hp->ple_ngram_size;
        void* ac[] = { &rt->d_ple_key, &rt->d_ple_gated, &rt->d_ple_normed_sav, &L->ple_conv1d,
                       &L->ple_conv_hist, &pos0, &n_emit, &hc_dim, &kern, &dil };
        cuLaunchKernel(rt->qc.fn_ple_conv1d_add, (unsigned)((hc_dim + 255) / 256), 1, 1, 256, 1, 1, 0, rt->qc.stream, ac, NULL);
      }
    } else {
      for (int il = 0; il < hp->n_layer; il++) {
        Q4LayerDev* L = &rt->layers[il];
        if (L->is_ple) {
          cuMemcpyDtoDAsync(L->ple_conv_hist, rt->d_ple_conv_bak, 16 * (size_t)hc_dim * 4, rt->qc.stream);
          int kern = hp->ple_conv_kernel, dil = hp->ple_ngram_size;
          void* ac[] = { &rt->d_ple_key, &rt->d_ple_gated, &rt->d_ple_normed_sav, &L->ple_conv1d,
                         &L->ple_conv_hist, &pos0, &n_emit, &hc_dim, &kern, &dil };
          cuLaunchKernel(rt->qc.fn_ple_conv1d_add, (unsigned)((hc_dim + 255) / 256), 1, 1, 256, 1, 1, 0, rt->qc.stream, ac, NULL);
        }
        if (L->is_recr) {
          size_t state_b = (size_t)nvh * hd * hd * 4u;
          cuMemcpyDtoDAsync(L->gdn_conv_hist, rt->d_gdn_conv_bak[il], 4 * (size_t)conv_dim * 4, rt->qc.stream);
          void* ac[] = { &rt->d_gdn_qkv_sav[il], &conv_dim, &L->ssm_conv1d, &L->gdn_conv_hist, &pos0,
                         &rt->d_gdn_conv, &n_emit, &conv_dim };
          cuLaunchKernel(rt->qc.fn_gdn_conv_silu, (unsigned)((conv_dim + 255) / 256), 1, 1, 256, 1, 1, 0, rt->qc.stream, ac, NULL);
          if (use_ring) {
            cuMemcpyDtoDAsync(L->gdn_S, rt->d_gdn_S_ring[il] + (size_t)n_accept * state_b, state_b, rt->qc.stream);
          } else {
            cuMemcpyDtoDAsync(L->gdn_S, rt->d_gdn_S_bak[il], state_b, rt->qc.stream);
            void* ar[] = { &L->gdn_S, &rt->d_gdn_cout_sav[il], &conv_dim, &rt->d_gdn_dec_sav[il],
                           &rt->d_gdn_bet_sav[il], &rt->d_gdn_out, &n_emit, &nkh, &nvh, &hd };
            cuLaunchKernel(rt->qc.fn_gdn_recurrence, (unsigned)nvh, (unsigned)(hd / 16), 1, 128, 1, 1, 0, rt->qc.stream, ar, NULL);
          }
        }
      }
    }
  }
  // Refresh blk.40 MTP KV for accepted tokens with exact trunk h_nextn so draft KV stays 100% clean!
  if (n_accept > 0) {
    q4_mtp_prefill_kv(rt, out_toks, rt->d_h_nextn, pos0, n_accept);
  }
  rt->mtp_verify_ms += (q4_now_ms() - tv0);
  return n_emit;
}

// ---- Prefill arbitrary prompt length in chunks of Q4_M_MAX ------------------
static inline int q4_prefill_ids(Q4Runtime* rt, const int32_t* ids, int n_ids, int32_t* out_next_tok, float* out_last_logits) {
  int32_t nxt = 0;
  int hc_dim = rt->meta.hp.hc_count * rt->meta.hp.n_embd;
  // Dynamically append up to 1024 unseen prompt token IDs into Zero-VRAM Top-41K MTP Draft Index!
  if (rt->mtp_ready && rt->d_mtp_draft_ids && rt->h_mtp_draft_bm) {
    for (int k = rt->mtp_draft_base_n; k < rt->mtp_draft_n; k++) {
      rt->h_mtp_draft_bm[rt->h_mtp_draft_ids[k]] = 0;
    }
    int cur_n = rt->mtp_draft_base_n;
    for (int i = 0; i < n_ids && cur_n < rt->mtp_draft_cap; i++) {
      int32_t id = ids[i];
      if (id >= 0 && id < rt->meta.hp.n_vocab && !rt->h_mtp_draft_bm[id]) {
        rt->h_mtp_draft_bm[id] = 1;
        rt->h_mtp_draft_ids[cur_n++] = id;
      }
    }
    if (cur_n > rt->mtp_draft_base_n) {
      cuMemcpyHtoDAsync(rt->d_mtp_draft_ids + (uint64_t)rt->mtp_draft_base_n * 4u,
                        rt->h_mtp_draft_ids + rt->mtp_draft_base_n,
                        (size_t)(cur_n - rt->mtp_draft_base_n) * 4u, rt->qc.stream);
    }
    rt->mtp_draft_n = cur_n;
  }

  // Upfront NVMe readahead for ALL prompt PLE rows before Chunk 0 launches (hides multi-chunk NVMe I/O!)
  if (n_ids >= 64 && rt->meta.hp.ple_layer >= 0 && rt->meta.hp.ple_n_heads > 0 &&
      !rt->meta.ple.disabled && rt->meta.ple.fd >= 0 && rt->meta.ple.slots) {
    Q4PleTable* ple = &rt->meta.ple;
    const Q4HParams* hp = &rt->meta.hp;
    int n_heads = hp->ple_n_heads, n_prev = hp->ple_ngram_size - 1;
    int32_t tmp_hist[Q4_MAX_PLE_NGRAM];
    memcpy(tmp_hist, rt->ple_prev_hist, sizeof tmp_hist);
    int32_t rows[Q4_MAX_PLE_HEADS];
    for (int i = 0; i < n_ids; i++) {
      int32_t tok = ids[i];
      q4_ple_hash_rows(hp, tok, tmp_hist, rows);
      for (int h = 0; h < n_heads; h++) {
        int32_t rid = rows[h];
        if (rid < 0 || (uint64_t)rid >= ple->n_rows) continue;
        uint32_t hs = ((uint32_t)rid * 2654435761u) & ple->set_mask;
        const Q4PleSlot* set = &ple->slots[hs * 4];
        int hit = 0;
        for (int w = 0; w < 4; w++) if (set[w].row_id == rid) { hit = 1; break; }
#ifdef POSIX_FADV_WILLNEED
        if (!hit) {
          posix_fadvise(ple->fd, (off_t)(ple->base_off + (uint64_t)rid * ple->row_bytes),
                        (off_t)ple->row_bytes, POSIX_FADV_WILLNEED);
        }
#else
        (void)hit;
#endif
      }
      for (int s = n_prev - 1; s > 0; s--) tmp_hist[s] = tmp_hist[s - 1];
      if (n_prev > 0) tmp_hist[0] = tok;
    }
  }

  for (int p = 0; p < n_ids; p += rt->m_max) {
    int ch = n_ids - p;
    if (ch > rt->m_max) ch = rt->m_max;
    int is_last = (p + ch == n_ids);
    if (q4_forward_chunk(rt, ids + p, ch, 0, 0, is_last ? &nxt : NULL, is_last ? out_last_logits : NULL) != 0)
      return -1;
    // Populate blk.40 MTP KV cache with (next_tok = ids[k+1], h_prev = h_trunk[k]) for all prompt positions 0..n_ids-2!
    if (rt->mtp_ready) {
      if (p > 0) {
        // Cross-chunk pair: (ids[p], h_trunk[p-1]) at pos_mtp = p - 1
        q4_mtp_prefill_kv(rt, &ids[p], rt->d_mtp_h_prev_last, p - 1, 1);
      }
      if (ch > 1) {
        q4_mtp_prefill_kv(rt, ids + p + 1, rt->d_h_nextn, p, ch - 1);
      }
      cuMemcpyDtoDAsync(rt->d_mtp_h_prev_last, rt->d_h_nextn + (size_t)(ch - 1) * hc_dim * 4, (size_t)hc_dim * 4, rt->qc.stream);
    }
  }
  if (rt->mtp_ready && n_ids > 0) {
    cuMemcpyDtoDAsync(rt->d_mtp_h_cur, rt->d_mtp_h_prev_last, (size_t)hc_dim * 4, rt->qc.stream);
    cuStreamSynchronize(rt->qc.stream);
  }
  if (out_next_tok) *out_next_tok = nxt;
  return 0;
}

// ---- JSON escape + Top-K logits dump helper ---------------------------------
static inline void q4_json_escape_print(FILE* f, const char* s) {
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

static inline double q4_logits_lse(const float* logits, int V) {
  double mx = -1e300;
  for (int i = 0; i < V; i++) if ((double)logits[i] > mx) mx = (double)logits[i];
  double s = 0.0;
  for (int i = 0; i < V; i++) s += exp((double)logits[i] - mx);
  return mx + log(s > 1e-300 ? s : 1e-300);
}

static inline int q4_dump_topK_logits(FILE* f, const float* logits, int V, int K) {
  int top_i[64]; float top_v[64];
  if (K > 64) K = 64;
  for (int k = 0; k < K; k++) { top_i[k] = -1; top_v[k] = -1e30f; }
  for (int i = 0; i < V; i++) {
    float v = logits[i];
    if (v > top_v[K - 1]) {
      int p = K - 1;
      while (p > 0 && v > top_v[p - 1]) { top_v[p] = top_v[p - 1]; top_i[p] = top_i[p - 1]; p--; }
      top_v[p] = v; top_i[p] = i;
    }
  }
  fputc('[', f);
  for (int k = 0; k < K; k++) fprintf(f, "%s[%d,%.6f]", k ? "," : "", top_i[k], top_v[k]);
  fputc(']', f);
  return top_i[0];
}

// ---- Teacher-Forced TF-2400 Evaluator (--eval-tf BATTERY.json --eval-tf-out OUT.jsonl) ----
static inline int q4_run_eval_tf(Q4Runtime* rt, const char* battery_path, const char* out_path) {
  char* txt = json_read_file(battery_path);
  if (!txt) { fprintf(stderr, "qwen4 --eval-tf: cannot read %s\n", battery_path); return 1; }
  const char* jerr = NULL;
  jv* root = json_parse(txt, &jerr);
  free(txt);
  if (!root || root->type != J_OBJ) {
    fprintf(stderr, "qwen4 --eval-tf: json parse failed (%s)\n", jerr ? jerr : "?");
    json_free(root); return 1;
  }
  const jv* tf = json_get(root, "tf_corpus");
  const jv* docs = tf ? json_get(tf, "docs") : NULL;
  const jv* blocks = tf ? json_get(tf, "blocks") : NULL;
  if (!docs || docs->type != J_OBJ || !blocks || blocks->type != J_ARR) {
    fprintf(stderr, "qwen4 --eval-tf: missing tf_corpus.docs or tf_corpus.blocks\n");
    json_free(root); return 1;
  }
  FILE* out = fopen(out_path, "wb");
  if (!out) { fprintf(stderr, "qwen4 --eval-tf: cannot open %s\n", out_path); json_free(root); return 1; }

  int V = rt->meta.hp.n_vocab;
  float* logits_buf = (float*)malloc((size_t)Q4_LOGITS_MAX * (size_t)V * 4);
  double t0 = q4_now_ms();
  double sum_nll = 0.0;
  int n_eval = 0, n_top1_ok = 0;

  char cur_doc[128] = {0};
  int32_t* doc_ids = NULL;
  int doc_len = 0;

  for (size_t bi = 0; bi < blocks->n; bi++) {
    const jv* blk = blocks->items[bi];
    const jv* jb_id = json_get(blk, "block_id");
    const jv* jdoc  = json_get(blk, "doc");
    const jv* jpos  = json_get(blk, "positions");
    const jv* jnxt  = json_get(blk, "next_token_ids");
    if (!jb_id || !jdoc || !jpos || !jnxt || jpos->type != J_ARR || jnxt->type != J_ARR) continue;
    int block_id = (int)jb_id->num;
    const char* dname = jdoc->str;
    int n_p = (int)jpos->n;
    if (n_p <= 0 || n_p > Q4_LOGITS_MAX) continue;
    int p0 = (int)jpos->items[0]->num;

    if (strcmp(cur_doc, dname) != 0) {
      free(doc_ids); doc_ids = NULL; doc_len = 0;
      const jv* arr = json_get(docs, dname);
      if (!arr || arr->type != J_ARR) { fprintf(stderr, "qwen4 --eval-tf: missing doc %s\n", dname); continue; }
      doc_len = (int)arr->n;
      doc_ids = (int32_t*)malloc((size_t)doc_len * 4);
      if (!doc_ids) { fprintf(stderr, "qwen4 --eval-tf: OOM doc %s\n", dname); continue; }
      for (int i = 0; i < doc_len; i++) doc_ids[i] = (int32_t)arr->items[i]->num;
      snprintf(cur_doc, sizeof cur_doc, "%s", dname);
      q4_rt_reset(rt);
      fprintf(stderr, "qwen4 --eval-tf: doc=%s len=%d\n", cur_doc, doc_len);
    }

    // Fast-forward non-evaluated prefix up to p0 using M <= Q4_M_MAX (all_logits=0)
    if (rt->pos > p0) {
      q4_rt_reset(rt);
    }
    while (rt->pos < p0) {
      int ch = p0 - rt->pos;
      if (ch > rt->m_max) ch = rt->m_max;
      if (q4_forward_chunk(rt, doc_ids + rt->pos, ch, 0, 0, NULL, NULL) != 0) {
        fprintf(stderr, "qwen4 --eval-tf: prefill failed at doc=%s pos=%d\n", cur_doc, rt->pos);
        free(doc_ids); free(logits_buf); fclose(out); json_free(root); return 1;
      }
    }

    // Evaluate contiguous block of n_p <= 8 positions with all_logits=1 in ONE pass!
    if (q4_forward_chunk(rt, doc_ids + p0, n_p, 1, 0, NULL, logits_buf) != 0) {
      fprintf(stderr, "qwen4 --eval-tf: block forward failed at block=%d pos=%d\n", block_id, p0);
      free(doc_ids); free(logits_buf); fclose(out); json_free(root); return 1;
    }

    for (int k = 0; k < n_p; k++) {
      const float* lg = logits_buf + (size_t)k * (size_t)V;
      int pos_k = (int)jpos->items[k]->num;
      int nxt_k = (int)jnxt->items[k]->num;
      double lse = q4_logits_lse(lg, V);
      double nll = (nxt_k >= 0 && nxt_k < V) ? (lse - (double)lg[nxt_k]) : 0.0;
      sum_nll += nll;
      int top1 = 0; float best_v = lg[0];
      for (int v = 1; v < V; v++) if (lg[v] > best_v) { best_v = lg[v]; top1 = v; }
      if (top1 == nxt_k) n_top1_ok++;
      fprintf(out, "{\"block_id\":%d,\"doc\":", block_id);
      q4_json_escape_print(out, cur_doc);
      fprintf(out, ",\"idx\":%d,\"pos\":%d,\"next_token_id\":%d,\"top1_id\":%d,\"logsumexp\":%.6f,\"nll\":%.6f,\"top\":",
        n_eval, pos_k, nxt_k, top1, lse, nll);
      q4_dump_topK_logits(out, lg, V, 64);
      fputs("}\n", out);
      n_eval++;
    }
  }

  double dt_s = (q4_now_ms() - t0) / 1000.0;
  fprintf(stderr, "qwen4 --eval-tf: done %d positions in %.1fs | mean_nll=%.5f ppl=%.3f top1=%.2f%% -> %s\n",
    n_eval, dt_s, n_eval ? sum_nll / n_eval : 0.0, n_eval ? exp(sum_nll / n_eval) : 0.0,
    n_eval ? 100.0 * n_top1_ok / n_eval : 0.0, out_path);
  free(doc_ids); free(logits_buf); fclose(out); json_free(root);
  return 0;
}

// ---- SIGUSR1 mid-generation cancel handler ----------------------------------
static volatile sig_atomic_t q4_gpu_cancelled;
static void q4_gpu_sigusr1(int s) { (void)s; q4_gpu_cancelled = 1; }

// ---- Parse JSON integer array from file (--ids-file) ------------------------
static inline int q4_load_ids_json(const char* path, int32_t** out_ids) {
  FILE* fp = fopen(path, "rb");
  if (!fp) return -1;
  fseek(fp, 0, SEEK_END); long sz = ftell(fp); fseek(fp, 0, SEEK_SET);
  char* buf = (char*)malloc((size_t)sz + 1);
  if (!buf) { fclose(fp); return -1; }
  size_t got = fread(buf, 1, (size_t)sz, fp); buf[got] = 0; fclose(fp);
  const char* jerr = NULL;
  jv* root = json_parse(buf, &jerr);
  free(buf);
  if (!root) return -1;
  const jv* arr = root;
  if (root->type == J_OBJ) {
    arr = json_get(root, "ids");
    if (!arr) arr = json_get(root, "input_ids");
    if (!arr) arr = json_get(root, "tokens");
  }
  if (!arr || arr->type != J_ARR) { json_free(root); return -1; }
  int n = (int)arr->n;
  int32_t* ids = (int32_t*)malloc((size_t)(n > 0 ? n : 1) * 4);
  if (!ids) { json_free(root); return -1; }
  for (int i = 0; i < n; i++) ids[i] = (int32_t)arr->items[i]->num;
  json_free(root);
  *out_ids = ids;
  return n;
}

#include "llb_minsky_reg.h"
#include "llb_minsky_jump.h"
#include "llb_minsky_sys1.h"

// ---- Unified Entry Point (`engine_gpu --qwen4` / auto-detected `qwen4exp` / `qwen4_dev`) ----
static int llb_qwen4_main(int argc, char** argv) {
  const char* model_path = NULL;
  const char* ple_path = getenv("LLB_Q4_PLE");
  const char* mtp_path = getenv("LLB_Q4_MTP");
  const char* prompt = NULL;
  const char* prompt_file = NULL;
  const char* ids_file = NULL;
  const char* dump_logits_path = NULL;
  const char* dump_raw_logits = NULL;
  const char* dump_ids_path = NULL;
  const char* eval_tf_path = NULL;
  const char* eval_tf_out = NULL;
  const char* effort = NULL;
  int do_info = 0, do_bench = 0, do_chat = 0, enable_thinking = 1;
  int do_minsky_test_d1 = 0, do_minsky_smoke_d1 = 0, do_minsky_bench_d1 = 0;
  int do_minsky_test_d2 = 0, do_minsky_smoke_d2 = 0, do_minsky_bench_d2 = 0;
  int do_minsky_bench_combined = 0, do_minsky_real_tasks = 0, do_minsky_kv_sweep = 0;
  int do_minsky_test_compress = 0, do_minsky_smoke_compress = 0, do_minsky_bench_concurrency = 0;
  int minsky_rounds = 5, minsky_kv_target = 16384;
  const char* minsky_repo_root = "/home/omen/worktrees/eureka-minsky-register";
  Q4MinskyTier minsky_tier = Q4_MINSKY_TIER_VRAM;
  Q4MinskySnapFmt minsky_snap_fmt = Q4_MINSKY_SNAP_FP32;
  int max_gen = 64, bench_pp = 128, bench_tg = 64, bench_reps = 1;

  Q4RunOpts opts;
  memset(&opts, 0, sizeof opts);
  opts.ctx_cap = 8192;
  opts.exact_mode = (getenv("LLB_EXACT") && atoi(getenv("LLB_EXACT")) != 0) ? 1 : 0;
  opts.use_dp4a_q8 = !opts.exact_mode;
  opts.fast_hc_q8 = (getenv("LLB_Q4_FAST_HC") && atoi(getenv("LLB_Q4_FAST_HC")) != 0) ? 1 : 0;
  opts.kv_q8 = (getenv("LLB_KV_Q8") && atoi(getenv("LLB_KV_Q8")) != 0) ? 1 : 0;
  opts.resident_layers = getenv("LLB_Q4_RESIDENT_LAYERS") ? atoi(getenv("LLB_Q4_RESIDENT_LAYERS")) : -1;
  opts.lru_mb = getenv("LLB_Q4_LRU_MB") ? atoi(getenv("LLB_Q4_LRU_MB")) : -1;
  opts.ple_cache_mb = getenv("LLB_Q4_PLE_CACHE_MB") ? atoi(getenv("LLB_Q4_PLE_CACHE_MB")) : 64;
  opts.mtp_k = getenv("LLB_Q4_MTP_K") ? atoi(getenv("LLB_Q4_MTP_K")) : (mtp_path ? 3 : 0);
  opts.mtp_conf = getenv("LLB_Q4_MTP_CONF") ? (float)atof(getenv("LLB_Q4_MTP_CONF")) : 0.0f;
  opts.mtp_margin = getenv("LLB_Q4_MTP_MARGIN") ? (float)atof(getenv("LLB_Q4_MTP_MARGIN")) : 1.0f;
  opts.moe_k = getenv("LLB_Q4_MOE_K") ? atoi(getenv("LLB_Q4_MOE_K")) : 0;

  for (int i = 1; i < argc; i++) {
    const char* a = argv[i];
    if (!strcmp(a, "--qwen4")) {
      if (i + 1 < argc && argv[i + 1][0] != '-') model_path = argv[++i];
    } else if (!strcmp(a, "--model") || !strcmp(a, "-m")) { if (i + 1 < argc) model_path = argv[++i]; }
    else if (!strcmp(a, "--ple")) { if (i + 1 < argc) ple_path = argv[++i]; }
    else if (!strcmp(a, "--mtp")) { if (i + 1 < argc) { mtp_path = argv[++i]; if (opts.mtp_k == 0) opts.mtp_k = 3; } }
    else if (!strcmp(a, "--mtp-k")) { if (i + 1 < argc) opts.mtp_k = atoi(argv[++i]); }
    else if (!strcmp(a, "--mtp-conf")) { if (i + 1 < argc) opts.mtp_conf = (float)atof(argv[++i]); }
    else if (!strcmp(a, "--mtp-margin")) { if (i + 1 < argc) opts.mtp_margin = (float)atof(argv[++i]); }
    else if (!strcmp(a, "--moe-k")) { if (i + 1 < argc) opts.moe_k = atoi(argv[++i]); }
    else if (!strcmp(a, "--info")) do_info = 1;
    else if (!strcmp(a, "--bench")) do_bench = 1;
    else if (!strcmp(a, "--minsky-test-d1")) do_minsky_test_d1 = 1;
    else if (!strcmp(a, "--minsky-smoke-d1")) do_minsky_smoke_d1 = 1;
    else if (!strcmp(a, "--minsky-bench-d1")) do_minsky_bench_d1 = 1;
    else if (!strcmp(a, "--minsky-test-d2")) do_minsky_test_d2 = 1;
    else if (!strcmp(a, "--minsky-smoke-d2")) do_minsky_smoke_d2 = 1;
    else if (!strcmp(a, "--minsky-bench-d2")) do_minsky_bench_d2 = 1;
    else if (!strcmp(a, "--minsky-bench-combined")) do_minsky_bench_combined = 1;
    else if (!strcmp(a, "--minsky-real-tasks")) do_minsky_real_tasks = 1;
    else if (!strcmp(a, "--minsky-kv-sweep")) do_minsky_kv_sweep = 1;
    else if (!strcmp(a, "--minsky-test-compress")) do_minsky_test_compress = 1;
    else if (!strcmp(a, "--minsky-smoke-compress")) do_minsky_smoke_compress = 1;
    else if (!strcmp(a, "--minsky-bench-concurrency")) do_minsky_bench_concurrency = 1;
    else if (!strcmp(a, "--minsky-snap-fmt")) {
      if (i + 1 >= argc) {
        fprintf(stderr, "qwen4: ERROR --minsky-snap-fmt requires an argument ('fp32', 'fp16', or 'q8_0')\n");
        return 2;
      }
      const char* fv = argv[++i];
      if (q4_minsky_snap_fmt_parse(fv, &minsky_snap_fmt) != LLB_MR_OK) {
        fprintf(stderr, "qwen4: ERROR invalid --minsky-snap-fmt '%s' (expected 'fp32', 'fp16', or 'q8_0')\n", fv);
        return 2;
      }
    }
    else if (!strcmp(a, "--minsky-kv-target") && i + 1 < argc) {
      minsky_kv_target = atoi(argv[++i]);
      if (minsky_kv_target < 1024) minsky_kv_target = 1024;
    }
    else if (!strcmp(a, "--minsky-repo-root") && i + 1 < argc) {
      minsky_repo_root = argv[++i];
    }
    else if (!strcmp(a, "--minsky-tier") && i + 1 < argc) {
      const char* tv = argv[++i];
      if (!strcmp(tv, "host")) minsky_tier = Q4_MINSKY_TIER_HOST;
      else if (!strcmp(tv, "vram")) minsky_tier = Q4_MINSKY_TIER_VRAM;
      else {
        fprintf(stderr, "qwen4: ERROR invalid --minsky-tier '%s' (expected 'vram' or 'host')\n", tv);
        return 2;
      }
    }
    else if (!strcmp(a, "--minsky-rounds") && i + 1 < argc) {
      minsky_rounds = atoi(argv[++i]);
      if (minsky_rounds < 1) minsky_rounds = 1;
    }
    else if (!strcmp(a, "--exact")) { opts.exact_mode = 1; opts.use_dp4a_q8 = 0; opts.fast_hc_q8 = 0; opts.kv_q8 = 0; }
    else if (!strcmp(a, "--fast")) { opts.exact_mode = 0; opts.use_dp4a_q8 = 1; }
    else if (!strcmp(a, "--fast-hc")) { opts.fast_hc_q8 = 1; }
    else if (!strcmp(a, "--dp4a")) { opts.use_dp4a_q8 = 1; }
    else if (!strcmp(a, "--no-dp4a")) { opts.use_dp4a_q8 = 0; }
    else if (!strcmp(a, "--kv-q8")) { opts.kv_q8 = 1; }
    else if (!strcmp(a, "--no-ple")) { opts.no_ple = 1; }
    else if (!strcmp(a, "--dump-trace")) { opts.dump_trace = 1; }
    else if (!strcmp(a, "--chat")) { do_chat = 1; }
    else if (!strcmp(a, "--thinking") && i + 1 < argc) { enable_thinking = strcmp(argv[++i], "off") != 0; }
    else if (!strcmp(a, "--effort") && i + 1 < argc) { effort = argv[++i]; }
    else if ((!strcmp(a, "--prompt") || !strcmp(a, "-p")) && i + 1 < argc) { prompt = argv[++i]; }
    else if (!strcmp(a, "--prompt-file") && i + 1 < argc) { prompt_file = argv[++i]; }
    else if (!strcmp(a, "--ids-file") && i + 1 < argc) { ids_file = argv[++i]; }
    else if ((!strcmp(a, "--n") || !strcmp(a, "-n") || !strcmp(a, "--max-tokens")) && i + 1 < argc) { max_gen = atoi(argv[++i]); }
    else if ((!strcmp(a, "--ctx") || !strcmp(a, "--steps")) && i + 1 < argc) { opts.ctx_cap = atoi(argv[++i]); }
    else if (!strcmp(a, "--vram-mb") && i + 1 < argc) { opts.vram_mb = atoi(argv[++i]); }
    else if (!strcmp(a, "--resident-layers") && i + 1 < argc) { opts.resident_layers = atoi(argv[++i]); }
    else if (!strcmp(a, "--lru-mb") && i + 1 < argc) { opts.lru_mb = atoi(argv[++i]); }
    else if (!strcmp(a, "--ple-cache-mb") && i + 1 < argc) { opts.ple_cache_mb = atoi(argv[++i]); }
    else if (!strcmp(a, "--pp") && i + 1 < argc) { bench_pp = atoi(argv[++i]); }
    else if (!strcmp(a, "--tg") && i + 1 < argc) { bench_tg = atoi(argv[++i]); }
    else if ((!strcmp(a, "--reps") || !strcmp(a, "--runs")) && i + 1 < argc) { bench_reps = atoi(argv[++i]); if (bench_reps < 1) bench_reps = 1; }
    else if (!strcmp(a, "--dump-logits") && i + 1 < argc) { dump_logits_path = argv[++i]; }
    else if (!strcmp(a, "--dump-raw-logits") && i + 1 < argc) { dump_raw_logits = argv[++i]; }
    else if (!strcmp(a, "--dump-ids") && i + 1 < argc) { dump_ids_path = argv[++i]; }
    else if (!strcmp(a, "--eval-tf") && i + 1 < argc) { eval_tf_path = argv[++i]; }
    else if (!strcmp(a, "--eval-tf-out") && i + 1 < argc) { eval_tf_out = argv[++i]; }
    else if (!strcmp(a, "--no-fast-hc")) { opts.fast_hc_q8 = 0; }
    else if (!strcmp(a, "--threads") || !strcmp(a, "--gpu")) { if (i + 1 < argc) i++; }
    else if (!strcmp(a, "--")) { continue; }
    else if (a[0] != '-' && !model_path && strstr(a, ".gguf")) { model_path = a; }
  }

  if (!model_path) model_path = getenv("LLB_GGUF");
  if (!model_path || !*model_path) {
    fprintf(stderr, "qwen4: usage: qwen4_dev --model MODEL.gguf [--ple PLE.gguf] [--mtp MTP.gguf] [--exact|--fast] [--prompt STR | --ids-file JSON | --bench | --info]\n");
    return 2;
  }

  if (do_info) {
    Q4ModelMeta m; char err[256] = {0};
    if (q4_model_open(&m, model_path, ple_path, mtp_path, 16, err, sizeof err) != 0) {
      fprintf(stderr, "qwen4 --info: %s\n", err); return 1;
    }
    const Q4HParams* h = &m.hp;
    printf("Qwen4-35B-A3B (`%s`, Eureka Native Single-Engine CUDA)\n", h->arch);
    printf("  layers=%d (+%d mtp) | embd=%d | vocab=%d | hc=%d (lr=%d) | moe=%d (top-%d, ff=%d, sh=%d)\n",
      h->n_layer, h->n_layer_nextn, h->n_embd, h->n_vocab, h->hc_count, h->hc_low_rank,
      h->n_expert, h->n_expert_used, h->n_ff_exp, h->n_ff_shexp);
    printf("  qsa: heads=%d/%d hd=%d rot=%d idx=%d×%d kpool=%d top_k=%d | gdn: k=%d v=%d d=%d conv=%d\n",
      h->n_head, h->n_head_kv, h->head_dim, h->n_rot, h->idx_n_head, h->idx_head_dim, h->idx_kpool, h->idx_top_k,
      h->ssm_n_group, h->ssm_dt_rank, h->ssm_d_state, h->ssm_d_conv);
    printf("  ple: layer=%d heads=%d×%d rows=%llu ty=%s (%.2f GB on-disk, 0 VRAM) | tensors=%zu\n",
      h->ple_layer, h->ple_n_heads, h->ple_head_dim, (unsigned long long)m.ple.n_rows,
      q4_ggml_type_name(m.ple.ty), (double)m.ple.n_rows * m.ple.row_bytes / 1e9, m.n_tensors);
    q4_model_close(&m);
    return 0;
  }

  Q4Runtime* rt = (Q4Runtime*)calloc(1, sizeof(Q4Runtime));
  char err[512] = {0};
  if (q4_rt_load(rt, model_path, ple_path, mtp_path, &opts, err, sizeof err) != 0) {
    fprintf(stderr, "qwen4: load failed: %s\n", err);
    free(rt);
    return 1;
  }

  // ---- Minsky Register Runtime Modes (Direction 1, Direction 2, Combined, Real Tasks, KV Sweep) ----
  if (do_minsky_test_d1 || do_minsky_smoke_d1) {
    int rc = q4_minsky_run_test_d1(rt, do_minsky_smoke_d1 && !do_minsky_test_d1);
    free(rt);
    return rc;
  }
  if (do_minsky_bench_d1) {
    int rc = q4_minsky_run_bench_d1_ex(rt, minsky_tier, minsky_snap_fmt, minsky_rounds);
    free(rt);
    return rc;
  }
  if (do_minsky_test_compress || do_minsky_smoke_compress) {
    int rc = q4_minsky_run_test_compress(rt, do_minsky_smoke_compress && !do_minsky_test_compress);
    free(rt);
    return rc;
  }
  if (do_minsky_bench_concurrency) {
    int rc = q4_minsky_run_bench_concurrency(rt, minsky_rounds);
    free(rt);
    return rc;
  }
  if (do_minsky_test_d2 || do_minsky_smoke_d2) {
    int rc = q4_minsky_run_test_d2(rt, do_minsky_smoke_d2 && !do_minsky_test_d2, minsky_repo_root);
    free(rt);
    return rc;
  }
  if (do_minsky_bench_d2) {
    int rc = q4_minsky_run_bench_d2(rt, minsky_rounds, minsky_repo_root);
    free(rt);
    return rc;
  }
  if (do_minsky_bench_combined) {
    int rc = q4_minsky_run_bench_combined(rt, minsky_tier, minsky_rounds, minsky_repo_root);
    free(rt);
    return rc;
  }
  if (do_minsky_real_tasks) {
    int rc = q4_minsky_run_real_tasks(rt, minsky_tier, minsky_repo_root);
    free(rt);
    return rc;
  }
  if (do_minsky_kv_sweep) {
    int rc = q4_minsky_run_kv_sweep(rt, minsky_tier, minsky_rounds, minsky_kv_target, minsky_repo_root);
    free(rt);
    return rc;
  }

  // ---- Teacher-Forced TF-2400 Eval Mode (--eval-tf) -------------------------
  if (eval_tf_path) {
    int rc = q4_run_eval_tf(rt, eval_tf_path, eval_tf_out ? eval_tf_out : "/dev/stdout");
    free(rt);
    return rc;
  }

  // ---- Benchmark Mode (--bench) ---------------------------------------------
  if (do_bench) {
    int32_t* pids = (int32_t*)malloc((size_t)bench_pp * 4);
    for (int i = 0; i < bench_pp; i++) pids[i] = 760 + (i % 1000);
    for (int rep = 0; rep < bench_reps; rep++) {
      q4_rt_reset(rt);
      int32_t tok = 0;
      double pp_ple0 = rt->meta.ple.nvme_read_ms;
      double t0 = q4_now_ms();
      q4_prefill_ids(rt, pids, bench_pp, &tok, NULL);
      double pp_ms = q4_now_ms() - t0;
      double pp_ple_ms = rt->meta.ple.nvme_read_ms - pp_ple0;

      // Reset cache stats before timed TG decode
      uint64_t lru_h0 = rt->exp_lru.hits, lru_m0 = rt->exp_lru.misses, pcie0 = rt->exp_lru.pcie_bytes;
      uint64_t ple_h0 = rt->meta.ple.hits, ple_m0 = rt->meta.ple.misses;
      double ple_ms0 = rt->meta.ple.nvme_read_ms;
      rt->mtp_drafted = rt->mtp_accepted = rt->mtp_steps = 0;
      rt->mtp_draft_ms = rt->mtp_verify_ms = 0.0;

      double tg0 = q4_now_ms();
      int gen = 0;
      while (gen < bench_tg && rt->pos < rt->opts.ctx_cap) {
        if (rt->mtp_ready && rt->opts.mtp_k > 0) {
          int32_t out_t[Q4_MTP_MAX_K + 1];
          int k_use = rt->opts.mtp_k;
          if (gen + k_use + 1 > bench_tg) k_use = bench_tg - gen - 1;
          int got = q4_mtp_spec_step(rt, tok, k_use, out_t);
          if (got <= 0) break;
          tok = out_t[got - 1];
          gen += got;
        } else {
          int32_t nxt = 0;
          if (q4_forward_chunk(rt, &tok, 1, 0, 0, &nxt, NULL) != 0) break;
          tok = nxt;
          gen++;
        }
      }
      double tg_ms = q4_now_ms() - tg0;
      uint64_t lh = rt->exp_lru.hits - lru_h0, lm = rt->exp_lru.misses - lru_m0;
      uint64_t ph = rt->meta.ple.hits - ple_h0, pm = rt->meta.ple.misses - ple_m0;
      printf("qwen4 bench%s: pp%d=%.2f tok/s (%.1f ms, ple_io=%.1f ms) | tg%d=%.2f tok/s (%.1f ms, %.2f ms/tok)\n",
        bench_reps > 1 ? (rep == 0 ? " [cold]" : " [warm]") : "",
        bench_pp, bench_pp * 1000.0 / pp_ms, pp_ms, pp_ple_ms,
        gen, gen * 1000.0 / tg_ms, tg_ms, tg_ms / (gen ? gen : 1));
      if (lh + lm > 0) {
        printf("  gpu_lru: hit=%.1f%% (%llu/%llu) pcie=%.1f MB/tok\n",
          100.0 * lh / (double)(lh + lm), (unsigned long long)lh, (unsigned long long)(lh + lm),
          (double)(rt->exp_lru.pcie_bytes - pcie0) / 1048576.0 / (gen ? gen : 1));
      }
      if (ph + pm > 0) {
        printf("  ple_lru: hit=%.1f%% (%llu/%llu) nvme_io=%.3f ms/tok\n",
          100.0 * ph / (double)(ph + pm), (unsigned long long)ph, (unsigned long long)(ph + pm),
          (rt->meta.ple.nvme_read_ms - ple_ms0) / (gen ? gen : 1));
      }
      if (rt->mtp_steps > 0) {
        printf("  mtp: steps=%llu drafted=%llu accepted=%llu alpha=%.3f tok/step=%.2f draft_ms=%.2f verify_ms=%.2f\n",
          (unsigned long long)rt->mtp_steps, (unsigned long long)rt->mtp_drafted,
          (unsigned long long)rt->mtp_accepted,
          rt->mtp_drafted ? (double)rt->mtp_accepted / rt->mtp_drafted : 0.0,
          (double)gen / rt->mtp_steps,
          rt->mtp_draft_ms / rt->mtp_steps, rt->mtp_verify_ms / rt->mtp_steps);
      }
    }
    free(pids);
    free(rt);
    return 0;
  }

  // ---- One-Shot Prompt / IDs Mode (Parity, Verification, Logit Dump) --------
  if (prompt || prompt_file || ids_file) {
    int32_t* pids = NULL;
    int pn = 0;
    if (ids_file) {
      pn = q4_load_ids_json(ids_file, &pids);
      if (pn <= 0) { fprintf(stderr, "qwen4: failed loading ids from %s\n", ids_file); free(rt); return 1; }
    } else {
      char* pbuf = NULL;
      if (prompt_file) {
        FILE* fp = fopen(prompt_file, "rb");
        if (!fp) { fprintf(stderr, "qwen4: cannot open %s\n", prompt_file); free(rt); return 1; }
        fseek(fp, 0, SEEK_END); long sz = ftell(fp); fseek(fp, 0, SEEK_SET);
        pbuf = (char*)malloc((size_t)sz + 1);
        size_t got = fread(pbuf, 1, (size_t)sz, fp); pbuf[got] = 0; fclose(fp);
        prompt = pbuf;
      }
      int cap = (int)strlen(prompt) + 1024;
      pids = (int32_t*)malloc((size_t)cap * 4);
      if (do_chat) pn = q4_encode_chat_turn(&rt->meta.tok, NULL, prompt, enable_thinking, effort, pids, cap);
      else pn = q4_tok_encode(&rt->meta.tok, prompt, 1, pids, cap);
      free(pbuf);
    }

    q4_rt_reset(rt);
    int V = rt->meta.hp.n_vocab;
    float* logits_h = (dump_logits_path || dump_raw_logits) ? (float*)malloc((size_t)V * 4) : NULL;
    FILE* df = dump_logits_path ? fopen(dump_logits_path, "wb") : NULL;
    if (df) {
      fputs("{\"prompt_ids\":[", df);
      for (int i = 0; i < pn; i++) fprintf(df, i ? ",%d" : "%d", pids[i]);
      fputs("],\"steps\":[", df);
    }

    int32_t tok = 0;
    double t0 = q4_now_ms();
    if (q4_prefill_ids(rt, pids, pn, &tok, logits_h) != 0) {
      fprintf(stderr, "qwen4: prompt (%d tok) exceeds --ctx %d\n", pn, rt->opts.ctx_cap);
      if (df) fclose(df);
      free(logits_h); free(pids); free(rt);
      return 1;
    }
    double pp_ms = q4_now_ms() - t0;
    if (dump_raw_logits && logits_h) {
      FILE* rf = fopen(dump_raw_logits, "wb");
      if (rf) { fwrite(logits_h, 4, (size_t)V, rf); fclose(rf); }
    }

    int32_t* gids = (int32_t*)malloc((size_t)(max_gen + 8) * 4);
    int gn = 0;
    double tg0 = q4_now_ms();
    while (gn < max_gen) {
      if (df) {
        fprintf(df, "%s{\"step\":%d,\"token\":%d,\"logsumexp\":%.6f,\"top\":", gn ? "," : "", gn, tok, q4_logits_lse(logits_h, V));
        q4_dump_topK_logits(df, logits_h, V, 64);
        fputc('}', df);
      }
      gids[gn++] = tok;
      char piece[256];
      q4_tok_piece(&rt->meta.tok, tok, piece, sizeof piece);
      fputs(piece, stdout);
      fflush(stdout);
      if (tok == rt->meta.hp.eos_token_id || tok == rt->meta.hp.pad_token_id) break;
      if (gn >= max_gen || rt->pos >= rt->opts.ctx_cap) break;

      if (rt->mtp_ready && rt->opts.mtp_k > 0 && !df) {
        int32_t out_t[Q4_MTP_MAX_K + 1];
        int k_use = rt->opts.mtp_k, hit_eos = 0;
        if (gn + k_use + 1 > max_gen) k_use = max_gen - gn - 1;
        int got = q4_mtp_spec_step(rt, tok, k_use, out_t);
        if (got <= 0) break;
        for (int j = 0; j < got - 1 && gn < max_gen; j++) {
          gids[gn++] = out_t[j];
          q4_tok_piece(&rt->meta.tok, out_t[j], piece, sizeof piece);
          fputs(piece, stdout);
          if (out_t[j] == rt->meta.hp.eos_token_id || out_t[j] == rt->meta.hp.pad_token_id) { hit_eos = 1; break; }
        }
        fflush(stdout);
        if (hit_eos) break;
        tok = out_t[got - 1];
      } else {
        int32_t nxt = 0;
        if (q4_forward_chunk(rt, &tok, 1, 0, 0, &nxt, logits_h) != 0) break;
        tok = nxt;
      }
    }
    double tg_ms = q4_now_ms() - tg0;
    fputc('\n', stdout);
    if (df) {
      fputs("],\"gen_ids\":[", df);
      for (int i = 0; i < gn; i++) fprintf(df, i ? ",%d" : "%d", gids[i]);
      fprintf(df, "],\"pp_ms\":%.3f,\"tg_ms\":%.3f}\n", pp_ms, tg_ms);
      fclose(df);
    }
    if (dump_ids_path) {
      FILE* idf = fopen(dump_ids_path, "wb");
      if (idf) {
        fputs("{\"prompt_ids\":[", idf);
        for (int i = 0; i < pn; i++) fprintf(idf, i ? ",%d" : "%d", pids[i]);
        fputs("],\"gen_ids\":[", idf);
        for (int i = 0; i < gn; i++) fprintf(idf, i ? ",%d" : "%d", gids[i]);
        fprintf(idf, "],\"pp_ms\":%.3f,\"tg_ms\":%.3f,\"mtp_steps\":%llu,\"mtp_drafted\":%llu,\"mtp_accepted\":%llu}\n",
          pp_ms, tg_ms, (unsigned long long)rt->mtp_steps, (unsigned long long)rt->mtp_drafted, (unsigned long long)rt->mtp_accepted);
        fclose(idf);
      }
    }
    fprintf(stderr, "qwen4: prompt=%d (%.1f ms, %.1f tok/s) | gen=%d (%.1f ms, %.2f tok/s)\n",
      pn, pp_ms, pn * 1000.0 / (pp_ms > 0.001 ? pp_ms : 0.001),
      gn, tg_ms, gn * 1000.0 / (tg_ms > 0.001 ? tg_ms : 0.001));
    free(logits_h); free(pids); free(gids); free(rt);
    return 0;
  }

  // ---- SYS1 JSON-Line Streaming Server (speaks serve.c's exact protocol!) ----
  struct sigaction sa;
  memset(&sa, 0, sizeof sa);
  sa.sa_handler = q4_gpu_sigusr1;
  sa.sa_flags = SA_RESTART;
  sigaction(SIGUSR1, &sa, NULL);
  fprintf(stderr, "tokenizer ready\n");
  fflush(stderr);

  char* line = NULL; size_t cap = 0;
  int32_t* pids = (int32_t*)malloc(131072 * sizeof(int32_t));
  int32_t* gids = (int32_t*)malloc(65536 * sizeof(int32_t));
  Q4MinskySession minsky_sess;
  q4_minsky_session_init(&minsky_sess);
  while (getline(&line, &cap, stdin) > 0) {
    q4_gpu_cancelled = 0;
    const char* jerr = NULL;
    jv* req = json_parse(line, &jerr);
    if (!req || req->type != J_OBJ) { json_free(req); continue; }
    if (json_get(req, "minsky_op")) {
      q4_minsky_sys1_handle(rt, &minsky_sess, req, stdout);
      json_free(req);
      continue;
    }
    const jv* pr = json_get(req, "prompt");
    const jv* nv = json_get(req, "n");
    int max_n = (nv && nv->type == J_NUM && nv->num > 0) ? (int)nv->num : 256;
    if (max_n > 65535) max_n = 65535;
    int pn = (pr && pr->type == J_STR) ? q4_tok_encode(&rt->meta.tok, pr->str, 1, pids, 131071) : 0;
    if (pn <= 0) {
      fputs("{\"error\":\"empty prompt\"}\n", stdout); fflush(stdout);
      json_free(req); continue;
    }
    q4_minsky_session_on_external_reset(&minsky_sess);
    q4_rt_reset(rt);
    int32_t next_tok = 0;
    if (q4_prefill_ids(rt, pids, pn, &next_tok, NULL) != 0) {
      fputs("{\"error\":\"prompt exceeds ctx_cap\"}\n", stdout); fflush(stdout);
      json_free(req); continue;
    }

    int gn = 0;
    const char* finish = "length";
    size_t full_cap = 4096, full_n = 0;
    char* full = (char*)malloc(full_cap); full[0] = 0;
    while (gn < max_n) {
      if (q4_gpu_cancelled) { finish = "stop"; break; }
      gids[gn++] = next_tok;
      char piece[256];
      size_t pl = (size_t)q4_tok_piece(&rt->meta.tok, next_tok, piece, sizeof piece);
      if (next_tok == rt->meta.hp.eos_token_id || next_tok == rt->meta.hp.pad_token_id) {
        fprintf(stdout, "{\"token\":%d,\"text\":\"\"}\n", next_tok); fflush(stdout);
        finish = "stop"; break;
      }
      if (full_n + pl + 1 >= full_cap) {
        while (full_n + pl + 1 >= full_cap) full_cap *= 2;
        char* nfull = (char*)realloc(full, full_cap);
        if (!nfull) { finish = "oom"; break; }
        full = nfull;
      }
      memcpy(full + full_n, piece, pl); full_n += pl; full[full_n] = 0;
      fprintf(stdout, "{\"token\":%d,\"text\":", next_tok);
      q4_json_escape_print(stdout, piece);
      fputs("}\n", stdout); fflush(stdout);
      if (gn >= max_n || rt->pos >= rt->opts.ctx_cap) break;
      if (rt->mtp_ready && rt->opts.mtp_k > 0) {
        int32_t out_t[Q4_MTP_MAX_K + 1];
        int k_use = rt->opts.mtp_k;
        if (gn + k_use + 1 > max_n) k_use = max_n - gn - 1;
        int got = q4_mtp_spec_step(rt, next_tok, k_use, out_t);
        if (got <= 0) break;
        int stopped = 0;
        for (int j = 0; j < got - 1 && gn < max_n; j++) {
          int32_t t = out_t[j];
          gids[gn++] = t;
          pl = (size_t)q4_tok_piece(&rt->meta.tok, t, piece, sizeof piece);
          if (t == rt->meta.hp.eos_token_id || t == rt->meta.hp.pad_token_id) {
            fprintf(stdout, "{\"token\":%d,\"text\":\"\"}\n", t); fflush(stdout);
            finish = "stop"; stopped = 1; break;
          }
          if (full_n + pl + 1 >= full_cap) {
            while (full_n + pl + 1 >= full_cap) full_cap *= 2;
            char* nfull = (char*)realloc(full, full_cap);
            if (!nfull) { finish = "oom"; stopped = 1; break; }
            full = nfull;
          }
          memcpy(full + full_n, piece, pl); full_n += pl; full[full_n] = 0;
          fprintf(stdout, "{\"token\":%d,\"text\":", t);
          q4_json_escape_print(stdout, piece);
          fputs("}\n", stdout); fflush(stdout);
        }
        if (stopped) break;
        next_tok = out_t[got - 1];
      } else {
        if (q4_forward_chunk(rt, &next_tok, 1, 0, 0, &next_tok, NULL) != 0) break;
      }
    }
    fputs("{\"prompt_ids\":[", stdout);
    for (int i = 0; i < pn; i++) fprintf(stdout, i ? ",%d" : "%d", pids[i]);
    fputs("],\"ids\":[", stdout);
    for (int i = 0; i < gn; i++) fprintf(stdout, i ? ",%d" : "%d", gids[i]);
    fputs("],\"text\":", stdout);
    q4_json_escape_print(stdout, full);
    fprintf(stdout, ",\"finish\":\"%s\"}\n", finish);
    fflush(stdout);
    free(full);
    json_free(req);
  }
  q4_minsky_session_free(&minsky_sess);
  free(pids); free(gids); free(line); free(rt);
  return 0;
}

#endif // LLB_QWEN4_H
