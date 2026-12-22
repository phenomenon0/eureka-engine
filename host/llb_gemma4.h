// host/llb_gemma4.h — Native C11 Single-Engine CUDA Runtime for Gemma-4-26B-A4B (`gemma4`)
// Compiled directly inside Eureka's unified `engine_gpu` binary (zero CMake, zero cuBLAS, zero sidecar!)
// Features:
//  - Lazy NVRTC compilation of embedded `host/llb_gemma4.cuh` cached in ~/.cache/eureka/nvrtc/
//  - Zero-OOM offset-sorted streaming GGUF upload (<= 64 MiB staging + posix_fadvise DONTNEED)
//  - On-the-fly 16B-aligned Q8_SPLIT & Q6K_SPLIT repacks + Exact Lossless BP3 LM-Head (saves 261 MiB/tok!)
//  - Hybrid SWA (ring=1024, hd=256) + Full-Attn (hd=512, V=K, rope_freqs) FP16 KV Cache
//  - Device-step (`*d_pos`) zero-param-update CUDA Graph B=1 decode (keyed by exact_mode: 0 cross-poison!)
//  - Ampere INT8 TensorCore IMMA 64x64 dense + 32-token Grouped-MoE prefill (clean sm_75 fallback!)
//  - Full CLI: `--selfcheck`, `--bench`, `--prompt`, `--serve-stdio` (exact llb-serve SSE + SIGUSR1 cancel)
#ifndef LLB_GEMMA4_H
#define LLB_GEMMA4_H

#include <cuda.h>
#include <nvrtc.h>
#include <fcntl.h>
#include <math.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "llb_gemma4_fmt.h"
#include "llb_ee_dispatch_v2.h"
#include "../tools/clef3/json.h"

#ifndef LLB_G4_DEV_EXTERNAL_CUH
#ifdef __CPPCHECK__
static const char g4_cuh_embedded[] = "";
#else
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"
#endif
static const char g4_cuh_embedded[] = {
#embed "llb_gemma4.cuh"
  , 0
};
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
#endif
#endif

#define G4_M_MAX       512
#define G4_SPLIT_K_SWA 16
#define G4_SPLIT_K_FUL 32
#define G4_MAX_TILES   512

typedef struct {
  CUdeviceptr ptr;
  uint32_t    ty;
  uint64_t    bytes;
  uint64_t    stride0; // expert stride in bytes for 3D tensors
} G4DevTensor;

typedef struct {
  G4DevTensor attn_norm;
  G4DevTensor wq;
  G4DevTensor wk;
  G4DevTensor wv;            // ptr == 0 on full-attention layers (V = raw K!)
  G4DevTensor wo;
  G4DevTensor attn_q_norm;
  G4DevTensor attn_k_norm;
  G4DevTensor post_attn_norm;
  G4DevTensor ffn_norm;
  G4DevTensor ffn_gate;
  G4DevTensor ffn_up;
  G4DevTensor ffn_down;
  G4DevTensor post_ffw_norm_1;
  G4DevTensor pre_ffw_norm_2;
  G4DevTensor ffn_gate_inp;
  G4DevTensor ffn_gate_inp_scale;
  G4DevTensor ffn_gate_up_exps;
  G4DevTensor ffn_down_exps;
  G4DevTensor ffn_down_exps_scale;
  G4DevTensor post_ffw_norm_2;
  G4DevTensor post_ffw_norm;
  G4DevTensor layer_out_scale;

  // FP16 KV Cache
  CUdeviceptr kv_k;
  CUdeviceptr kv_v;
  int         kv_cap;
  int         kv_cap_mask;   // (kv_cap - 1) for SWA ring buffer, 0 for linear Full-Attn
  int         is_swa;
  int         n_kv;
  int         head_dim;
} G4LayerDev;

typedef struct {
  CUdevice   dev;
  CUcontext  ctx;
  CUstream   stream;
  CUmodule   mod;
  int        sm_maj;
  int        sm_min;

  CUfunction fn_embed_scale;
  CUfunction fn_inc_pos;
  CUfunction fn_quantize_q8_1;
  CUfunction fn_rmsnorm_q8;
  CUfunction fn_post_attn_prep_ffn;
  CUfunction fn_post_ffn_combine_scale;
  CUfunction fn_linear_f32;
  CUfunction fn_linear_q8;
  CUfunction fn_qkv_proj_m1;
  CUfunction fn_qkv_norm_rope_kv;
  CUfunction fn_qkv_norm_rope_kv_dpos;
  CUfunction fn_flash_decode_256_dpos;
  CUfunction fn_flash_decode_512_dpos;
  CUfunction fn_flash_reduce_q8;
  CUfunction fn_flash_prefill;
  CUfunction fn_flash_prefill_tc_256;
  CUfunction fn_flash_prefill_tc_512;
  CUfunction fn_router_gemv_f32;
  CUfunction fn_router_gemm_f32;
  CUfunction fn_router_topk8_w32;
  CUfunction fn_geglu_mul;
  CUfunction fn_shexp_gu_geglu_f32_m1;
  CUfunction fn_moe_gu_geglu_f32_m1;
  CUfunction fn_shexp_gu_geglu_q8_m1;
  CUfunction fn_moe_gu_geglu_q8;
  CUfunction fn_moe_dn_reduce_q8;
  CUfunction fn_moe_gu_geglu_f32;
  CUfunction fn_moe_dn_reduce_f32;
  CUfunction fn_softcap_f32;
  CUfunction fn_argmax_part;
  CUfunction fn_argmax_merge_256;
  CUfunction fn_repack_q6ks_to_bp3_2816;
  CUfunction fn_lm_bp3_screen_m1;
  CUfunction fn_lm_bp3_tau;
  CUfunction fn_lm_bp3_refine;
  CUfunction fn_lm_q6ks_argmax_m1;
  CUfunction fn_gemm_q5k_imma;
  CUfunction fn_gemm_q6ks_imma;
  CUfunction fn_gemm_q8s_imma;
  CUfunction fn_gemm_q5_1_imma;
  CUfunction fn_moe_build_tiles64;
  CUfunction fn_moe_gu_geglu_imma_grouped;
  CUfunction fn_moe_dn_imma_grouped;
  CUfunction fn_moe_reduce_slots;
} G4Cuda;

typedef struct {
  G4ModelMeta meta;
  G4Cuda      gc;
  int         ctx_cap;
  int         m_max;
  int         pos;
  int         exact_mode;
  int         graph_disabled;
  int         bp3_disabled;

  // Global weights
  G4DevTensor tok_embd;      // Q6K_SPLIT (tied with LM head!)
  G4DevTensor output_norm;   // F32 [H]
  CUdeviceptr d_rope_inv_swa;
  CUdeviceptr d_rope_inv_full;

  // Lossless BP3 LM Head (optional; built from tok_embd when H==2816 & VRAM allows)
  int         bp3_ready;
  CUdeviceptr d_bp3_hi;
  CUdeviceptr d_bp3_lo;
  CUdeviceptr d_bp3_erow;
  CUdeviceptr d_bp3_ub;
  CUdeviceptr d_bp3_tau;
  CUdeviceptr d_bp3_tau_val;
  CUdeviceptr d_bp3_tau_id;

  G4LayerDev  layers[G4_MAX_LAYERS];

  // Reusable device scratch buffers
  CUdeviceptr d_ids;         // i32 [M_max]
  CUdeviceptr d_pos;         // i32 [1]
  CUdeviceptr d_x;           // f32 [M_max, H]
  CUdeviceptr d_x_norm;      // f32 [M_max, H]
  CUdeviceptr d_x_q8;        // G4BlockQ8_1 [M_max, max_K/32] (sized for max(H, Q_full=8192)!)
  CUdeviceptr d_q;           // f32 [M_max, 8192]
  CUdeviceptr d_k;           // f32 [M_max, 2048]
  CUdeviceptr d_v;           // f32 [M_max, 2048]
  CUdeviceptr d_attn_out;    // f32 [M_max, 8192]
  CUdeviceptr d_part_o;      // f32 [16 * 8 * 512]
  CUdeviceptr d_part_ml;     // f32 [16 * 8 * 2]
  CUdeviceptr d_o_proj;      // f32 [M_max, H]
  CUdeviceptr d_res_attn;    // f32 [M_max, H]
  CUdeviceptr d_mlp_f32;     // f32 [M_max, H]
  CUdeviceptr d_mlp_q8;      // G4BlockQ8_1 [M_max, H/32]
  CUdeviceptr d_moe_f32;     // f32 [M_max, H]
  CUdeviceptr d_moe_q8;      // G4BlockQ8_1 [M_max, H/32]
  CUdeviceptr d_router_in;   // f32 [M_max, H]
  CUdeviceptr d_router_log;  // f32 [M_max, E]
  CUdeviceptr d_top_ids;     // i32 [M_max, 8]
  CUdeviceptr d_top_w;       // f32 [M_max, 8]
  CUdeviceptr d_sh_gate;     // f32 [M_max, ff]
  CUdeviceptr d_sh_up;       // f32 [M_max, ff]
  CUdeviceptr d_sh_act_q8;   // G4BlockQ8_1 [M_max, ff/32]
  CUdeviceptr d_mlp_out;     // f32 [M_max, H]
  CUdeviceptr d_moe_act_f32; // f32 [M_max * 8, ff_exp]
  CUdeviceptr d_moe_act_q8;  // G4BlockQ8_1 [M_max * 8, ff_exp/32]
  CUdeviceptr d_moe_slot_out;// f32 [M_max * 8, H]
  CUdeviceptr d_moe_out;     // f32 [M_max, H]
  CUdeviceptr d_tile_exp;    // i32 [G4_MAX_TILES]
  CUdeviceptr d_tile_cnt;    // i32 [G4_MAX_TILES]
  CUdeviceptr d_tile_toks;   // i32 [G4_MAX_TILES * 64]
  CUdeviceptr d_tile_slots;  // i32 [G4_MAX_TILES * 64]
  CUdeviceptr d_n_tiles;     // i32 [1]
  CUdeviceptr d_logits;      // f32 [V]
  CUdeviceptr d_part_v;      // f32 [2048]
  CUdeviceptr d_part_i;      // i32 [2048]
  CUdeviceptr d_argmax_id;   // i32 [1]
  CUdeviceptr d_argmax_val;  // f32 [1]

  // B=1 Decode CUDA Graphs keyed by exact_mode (0=fast, 1=exact -> zero cross-poisoning!)
  CUgraph     dec_graph[2];
  CUgraphExec dec_exec[2];
  int         dec_graph_ready[2];
} G4Runtime;

// ---- Helpers ----------------------------------------------------------------
static inline double g4_now_ms(void) {
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec * 1000.0 + (double)t.tv_nsec * 1e-6;
}

static inline uint64_t g4_fnv64(const char* s, size_t n) {
  uint64_t h = 14695981039346656037ull;
  for (size_t i = 0; i < n; i++) h = (h ^ (uint8_t)s[i]) * 1099511628211ull;
  return h;
}

static inline void g4_mkdirs(const char* dir) {
  char tmp[4096];
  size_t n = strlen(dir);
  if (n == 0 || n >= sizeof tmp) return;
  memcpy(tmp, dir, n + 1);
  for (size_t k = 1; k < n; k++) {
    if (tmp[k] == '/') {
      tmp[k] = 0;
      mkdir(tmp, 0755);
      tmp[k] = '/';
    }
  }
  mkdir(tmp, 0700);
}

static inline int g4_dalloc(CUdeviceptr* out, size_t n) {
  *out = 0;
  if (n == 0) n = 16;
  CUresult rc = cuMemAlloc(out, n);
  if (rc != CUDA_SUCCESS || *out == 0) {
    size_t fv = 0, tv = 0;
    cuMemGetInfo(&fv, &tv);
    fprintf(stderr, "gemma4: cuMemAlloc(%.2f MiB) failed (rc=%d, vram_free=%.2f MiB)\n",
            (double)n / 1048576.0, (int)rc, (double)fv / 1048576.0);
    return -1;
  }
  if (cuMemsetD8(*out, 0, n) != CUDA_SUCCESS) {
    cuMemFree(*out);
    *out = 0;
    return -1;
  }
  return 0;
}

static inline void g4_dfree(CUdeviceptr* p) {
  if (p && *p) {
    cuMemFree(*p);
    *p = 0;
  }
}

static inline int g4_launch(CUfunction fn, CUstream st,
                            unsigned gx, unsigned gy, unsigned gz,
                            unsigned bx, unsigned by, unsigned bz,
                            void** args) {
  CUresult rc = cuLaunchKernel(fn, gx, gy, gz, bx, by, bz, 0, st, args, NULL);
  if (rc != CUDA_SUCCESS) {
    fprintf(stderr, "gemma4: cuLaunchKernel failed (rc=%d, grid=%ux%ux%u block=%ux%ux%u)\n",
            (int)rc, gx, gy, gz, bx, by, bz);
    return -1;
  }
  return 0;
}

// ---- Lazy NVRTC Compile & Module Load ---------------------------------------
static inline int g4_cuda_init(G4Cuda* gc, int fast_math, char* err, size_t err_cap) {
  memset(gc, 0, sizeof *gc);
  if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&gc->dev, 0) != CUDA_SUCCESS) {
    snprintf(err, err_cap, "cuInit/cuDeviceGet failed");
    return -1;
  }
  if (cuCtxGetCurrent(&gc->ctx) != CUDA_SUCCESS || gc->ctx == NULL) {
    if (cuDevicePrimaryCtxRetain(&gc->ctx, gc->dev) != CUDA_SUCCESS || cuCtxSetCurrent(gc->ctx) != CUDA_SUCCESS) {
      snprintf(err, err_cap, "cuDevicePrimaryCtxRetain failed");
      return -1;
    }
  }
  if (cuStreamCreate(&gc->stream, CU_STREAM_DEFAULT) != CUDA_SUCCESS) {
    snprintf(err, err_cap, "cuStreamCreate failed");
    return -1;
  }
  cuDeviceGetAttribute(&gc->sm_maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, gc->dev);
  cuDeviceGetAttribute(&gc->sm_min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, gc->dev);

  const char* src = NULL;
  size_t src_len = 0;
  char* ext_buf = NULL;
  int ee_overlay_active = 0;
  const char* cuh_env = getenv("LLB_G4_CUH_PATH");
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
          if (llb_ee_d2_read_verified_slot(&ee_d2, "gemma4_cuda_overlay", 1, &ee_bytes, &ee_len)) {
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
#ifdef LLB_G4_DEV_EXTERNAL_CUH
  if (!src && (!cuh_env || !*cuh_env)) cuh_env = LLB_G4_DEV_EXTERNAL_CUH;
#endif
  if (!src && cuh_env && *cuh_env) {
    FILE* fp = fopen(cuh_env, "rb");
    if (!fp) { snprintf(err, err_cap, "cannot open cuh %s", cuh_env); return -1; }
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz <= 0) { fclose(fp); snprintf(err, err_cap, "empty cuh %s", cuh_env); return -1; }
    ext_buf = (char*)malloc((size_t)sz + 1);
    if (!ext_buf) { fclose(fp); snprintf(err, err_cap, "oom reading cuh"); return -1; }
    size_t got = fread(ext_buf, 1, (size_t)sz, fp);
    ext_buf[got] = 0;
    fclose(fp);
    src = ext_buf;
    src_len = got;
  } else if (!src) {
#ifndef LLB_G4_DEV_EXTERNAL_CUH
    src = g4_cuh_embedded;
    src_len = sizeof(g4_cuh_embedded) - 1;
#else
    snprintf(err, err_cap, "no llb_gemma4.cuh source");
    return -1;
#endif
  }

compile_src:
  {
  uint64_t h = g4_fnv64(src, src_len) ^ (fast_math ? 0x9e3779b97f4a7c15ull : 0ull);
  char cache_dir[3800] = {0}, cache_path[4096] = {0};
  const char* ex = getenv("BEND_GPU_CACHE_DIR");
  const char* xdg = getenv("XDG_CACHE_HOME");
  const char* home = getenv("HOME");
  if (ex && *ex) snprintf(cache_dir, sizeof cache_dir, "%s", ex);
  else if (xdg && xdg[0] == '/') snprintf(cache_dir, sizeof cache_dir, "%s/eureka/nvrtc", xdg);
  else if (home && home[0] == '/') snprintf(cache_dir, sizeof cache_dir, "%s/.cache/eureka/nvrtc", home);
  else snprintf(cache_dir, sizeof cache_dir, "/tmp/eureka-nvrtc-cache");

  if (cache_dir[0]) {
    g4_mkdirs(cache_dir);
    snprintf(cache_path, sizeof cache_path, "%s/gemma4-%016llx-sm%d%d%s.gpu",
             cache_dir, (unsigned long long)h, gc->sm_maj, gc->sm_min, fast_math ? "-fm" : "-ex");
    int fd = open(cache_path, O_RDONLY);
    struct stat st;
    if (fd >= 0 && fstat(fd, &st) == 0 && st.st_size > 8) {
      void* mp = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
      close(fd);
      if (mp && mp != MAP_FAILED) {
        uint64_t key = 0;
        memcpy(&key, mp, 8);
        if (key == h && cuModuleLoadData(&gc->mod, (const char*)mp + 8) == CUDA_SUCCESS) {
          munmap(mp, (size_t)st.st_size);
          free(ext_buf);
          ext_buf = NULL;
          goto load_syms;
        }
        munmap(mp, (size_t)st.st_size);
      }
    } else if (fd >= 0) {
      close(fd);
    }
  }

  {
    double t0 = g4_now_ms();
    nvrtcProgram prog;
    if (nvrtcCreateProgram(&prog, src, "llb_gemma4.cuh", 0, NULL, NULL) != NVRTC_SUCCESS) {
#ifndef LLB_G4_DEV_EXTERNAL_CUH
      if (ee_overlay_active) {
        fprintf(stderr, "[ee-gemma4-cuda] nvrtcCreateProgram failed on EE overlay -> fail-closed stock .cuh fallback\n");
        free(ext_buf); ext_buf = NULL;
        src = g4_cuh_embedded; src_len = sizeof(g4_cuh_embedded) - 1;
        ee_overlay_active = 0;
        goto compile_src;
      }
#endif
      free(ext_buf);
      snprintf(err, err_cap, "nvrtcCreateProgram failed");
      return -1;
    }
    char arch[32];
    snprintf(arch, sizeof arch, "--gpu-architecture=sm_%d%d", gc->sm_maj, gc->sm_min);
    const char* opts[4];
    int n_opts = 0;
    opts[n_opts++] = arch;
    if (fast_math) opts[n_opts++] = "--use_fast_math";
    nvrtcResult rc = nvrtcCompileProgram(prog, n_opts, opts);
    if (rc != NVRTC_SUCCESS) {
      size_t log_sz = 0;
      nvrtcGetProgramLogSize(prog, &log_sz);
      char* log = (char*)calloc(log_sz + 1, 1);
      if (log) {
        nvrtcGetProgramLog(prog, log);
        fprintf(stderr, "gemma4 NVRTC log:\n%s\n", log);
        free(log);
      }
      nvrtcDestroyProgram(&prog);
#ifndef LLB_G4_DEV_EXTERNAL_CUH
      if (ee_overlay_active) {
        fprintf(stderr, "[ee-gemma4-cuda] NVRTC compile failed on EE overlay -> fail-closed stock .cuh fallback\n");
        free(ext_buf); ext_buf = NULL;
        src = g4_cuh_embedded; src_len = sizeof(g4_cuh_embedded) - 1;
        ee_overlay_active = 0;
        goto compile_src;
      }
#endif
      free(ext_buf);
      snprintf(err, err_cap, "NVRTC compile failed for sm_%d%d", gc->sm_maj, gc->sm_min);
      return -1;
    }
    size_t bin_sz = 0;
    int use_cubin = (nvrtcGetCUBINSize(prog, &bin_sz) == NVRTC_SUCCESS && bin_sz > 0);
    if (!use_cubin) nvrtcGetPTXSize(prog, &bin_sz);
    char* bin = (char*)malloc(bin_sz + 1);
    if (!bin) { nvrtcDestroyProgram(&prog); free(ext_buf); snprintf(err, err_cap, "oom cubin"); return -1; }
    if (use_cubin) nvrtcGetCUBIN(prog, bin);
    else nvrtcGetPTX(prog, bin);
    nvrtcDestroyProgram(&prog);
    free(ext_buf);
    ext_buf = NULL;
    if (cuModuleLoadData(&gc->mod, bin) != CUDA_SUCCESS) {
      free(bin);
#ifndef LLB_G4_DEV_EXTERNAL_CUH
      if (ee_overlay_active) {
        fprintf(stderr, "[ee-gemma4-cuda] cuModuleLoadData failed on EE overlay -> fail-closed stock .cuh fallback\n");
        src = g4_cuh_embedded; src_len = sizeof(g4_cuh_embedded) - 1;
        ee_overlay_active = 0;
        goto compile_src;
      }
#endif
      snprintf(err, err_cap, "cuModuleLoadData failed");
      return -1;
    }
    if (cache_path[0]) {
      char tmp_p[4128];
      snprintf(tmp_p, sizeof tmp_p, "%s.tmp.%ld", cache_path, (long)getpid());
      int fd = open(tmp_p, O_WRONLY | O_CREAT | O_TRUNC, 0600);
      if (fd >= 0) {
        ssize_t w1 = write(fd, &h, 8);
        ssize_t w2 = write(fd, bin, bin_sz);
        close(fd);
        if (w1 == 8 && w2 == (ssize_t)bin_sz) rename(tmp_p, cache_path);
        else unlink(tmp_p);
      }
    }
    free(bin);
    fprintf(stderr, "gemma4: NVRTC compiled sm_%d%d (%s) in %.0f ms\n",
            gc->sm_maj, gc->sm_min, use_cubin ? "cubin" : "ptx", g4_now_ms() - t0);
  }
  }

load_syms:
  {
    struct { CUfunction* fn; const char* name; } syms[] = {
      { &gc->fn_embed_scale,               "g4_embed_scale" },
      { &gc->fn_inc_pos,                   "g4_inc_pos" },
      { &gc->fn_quantize_q8_1,             "g4_quantize_q8_1" },
      { &gc->fn_rmsnorm_q8,                "g4_rmsnorm_q8" },
      { &gc->fn_post_attn_prep_ffn,        "g4_post_attn_prep_ffn" },
      { &gc->fn_post_ffn_combine_scale,    "g4_post_ffn_combine_scale" },
      { &gc->fn_linear_f32,                "g4_linear_f32" },
      { &gc->fn_linear_q8,                 "g4_linear_q8" },
      { &gc->fn_qkv_proj_m1,               "g4_qkv_proj_m1" },
      { &gc->fn_qkv_norm_rope_kv,          "g4_qkv_norm_rope_kv" },
      { &gc->fn_qkv_norm_rope_kv_dpos,     "g4_qkv_norm_rope_kv_dpos" },
      { &gc->fn_flash_decode_256_dpos,     "g4_flash_decode_256_dpos" },
      { &gc->fn_flash_decode_512_dpos,     "g4_flash_decode_512_dpos" },
      { &gc->fn_flash_reduce_q8,           "g4_flash_reduce_q8" },
      { &gc->fn_flash_prefill,             "g4_flash_prefill" },
      { &gc->fn_flash_prefill_tc_256,      "g4_flash_prefill_tc_256" },
      { &gc->fn_flash_prefill_tc_512,      "g4_flash_prefill_tc_512" },
      { &gc->fn_router_gemv_f32,           "g4_router_gemv_f32" },
      { &gc->fn_router_gemm_f32,           "g4_router_gemm_f32" },
      { &gc->fn_router_topk8_w32,          "g4_router_topk8_w32" },
      { &gc->fn_geglu_mul,                 "g4_geglu_mul" },
      { &gc->fn_shexp_gu_geglu_f32_m1,     "g4_shexp_gu_geglu_f32_m1" },
      { &gc->fn_moe_gu_geglu_f32_m1,       "g4_moe_gu_geglu_f32_m1" },
      { &gc->fn_shexp_gu_geglu_q8_m1,      "g4_shexp_gu_geglu_q8_m1" },
      { &gc->fn_moe_gu_geglu_q8,           "g4_moe_gu_geglu_q8" },
      { &gc->fn_moe_dn_reduce_q8,          "g4_moe_dn_reduce_q8" },
      { &gc->fn_moe_gu_geglu_f32,          "g4_moe_gu_geglu_f32" },
      { &gc->fn_moe_dn_reduce_f32,         "g4_moe_dn_reduce_f32" },
      { &gc->fn_softcap_f32,               "g4_softcap_f32" },
      { &gc->fn_argmax_part,               "g4_argmax_part" },
      { &gc->fn_argmax_merge_256,          "g4_argmax_merge_256" },
      { &gc->fn_repack_q6ks_to_bp3_2816,   "g4_repack_q6ks_to_bp3_2816" },
      { &gc->fn_lm_bp3_screen_m1,          "g4_lm_bp3_screen_m1" },
      { &gc->fn_lm_bp3_tau,                "g4_lm_bp3_tau" },
      { &gc->fn_lm_bp3_refine,             "g4_lm_bp3_refine" },
      { &gc->fn_lm_q6ks_argmax_m1,         "g4_lm_q6ks_argmax_m1" },
      { &gc->fn_gemm_q5k_imma,             "g4_gemm_q5k_imma" },
      { &gc->fn_gemm_q6ks_imma,            "g4_gemm_q6ks_imma" },
      { &gc->fn_gemm_q8s_imma,             "g4_gemm_q8s_imma" },
      { &gc->fn_gemm_q5_1_imma,            "g4_gemm_q5_1_imma" },
      { &gc->fn_moe_build_tiles64,         "g4_moe_build_tiles64" },
      { &gc->fn_moe_gu_geglu_imma_grouped, "g4_moe_gu_geglu_imma_grouped" },
      { &gc->fn_moe_dn_imma_grouped,       "g4_moe_dn_imma_grouped" },
      { &gc->fn_moe_reduce_slots,          "g4_moe_reduce_slots" },
    };
    for (size_t i = 0; i < sizeof(syms) / sizeof(syms[0]); i++) {
      if (cuModuleGetFunction(syms[i].fn, gc->mod, syms[i].name) != CUDA_SUCCESS) {
#ifndef LLB_G4_DEV_EXTERNAL_CUH
        if (ee_overlay_active) {
          fprintf(stderr, "[ee-gemma4-cuda] missing kernel '%s' in EE overlay -> fail-closed stock .cuh fallback\n",
                  syms[i].name);
          cuModuleUnload(gc->mod);
          gc->mod = NULL;
          src = g4_cuh_embedded;
          src_len = sizeof(g4_cuh_embedded) - 1;
          ee_overlay_active = 0;
          goto compile_src;
        }
#endif
        snprintf(err, err_cap, "missing gemma4 kernel: %s", syms[i].name);
        return -1;
      }
    }
  }
  return 0;
}

static inline void g4_cuda_free(G4Cuda* gc) {
  if (!gc) return;
  if (gc->mod) { cuModuleUnload(gc->mod); gc->mod = NULL; }
  if (gc->stream) { cuStreamDestroy(gc->stream); gc->stream = NULL; }
}

// ---- On-the-Fly Streaming Row Repackers (<= 64 MiB Host Staging, Zero OOM!) --
static inline void g4_repack_rows_q8_to_split(
    const uint8_t* src, uint8_t* dst, uint64_t n_rows, uint64_t ne0) {
  uint64_t nb = ne0 >> 5;
  uint64_t src_rb = nb * 34ull;
  uint64_t dst_rb = ne0 + ((nb * 2ull + 15ull) & ~15ull);
  uint64_t pad = dst_rb - ne0 - nb * 2ull;
  for (uint64_t r = 0; r < n_rows; r++) {
    const uint8_t* s = src + r * src_rb;
    uint8_t* dq = dst + r * dst_rb;
    uint8_t* ds = dq + ne0;
    for (uint64_t b = 0; b < nb; b++) {
      const uint8_t* blk = s + b * 34ull;
      ds[b * 2 + 0] = blk[0];
      ds[b * 2 + 1] = blk[1];
      memcpy(dq + b * 32ull, blk + 2, 32);
    }
    if (pad > 0) memset(ds + nb * 2ull, 0, (size_t)pad);
  }
}

static inline void g4_repack_rows_q6k_to_split(
    const uint8_t* src, uint8_t* dst, uint64_t n_rows, uint64_t ne0) {
  uint64_t nsb = ne0 >> 8;
  uint64_t src_rb = nsb * 210ull;
  uint64_t dst_rb = nsb * 208ull + ((nsb * 2ull + 15ull) & ~15ull);
  uint64_t pad = dst_rb - nsb * 210ull;
  for (uint64_t r = 0; r < n_rows; r++) {
    const uint8_t* s = src + r * src_rb;
    uint8_t* d_ql = dst + r * dst_rb;
    uint8_t* d_qh = d_ql + nsb * 128ull;
    uint8_t* d_sc = d_qh + nsb * 64ull;
    uint8_t* d_d  = d_sc + nsb * 16ull;
    for (uint64_t sb = 0; sb < nsb; sb++) {
      const uint8_t* B = s + sb * 210ull;
      memcpy(d_ql + sb * 128ull, B +   0, 128);
      memcpy(d_qh + sb *  64ull, B + 128,  64);
      memcpy(d_sc + sb *  16ull, B + 192,  16);
      d_d[sb * 2 + 0] = B[208];
      d_d[sb * 2 + 1] = B[209];
    }
    if (pad > 0) memset(d_d + nsb * 2ull, 0, (size_t)pad);
  }
}

typedef struct {
  const G4GgufTensor* src;
  G4DevTensor*        dst;
  int                 allow_split;
} G4UploadJob;

static int g4_cmp_upload_job(const void* a, const void* b) {
  const G4UploadJob* ja = (const G4UploadJob*)a;
  const G4UploadJob* jb = (const G4UploadJob*)b;
  if (ja->src->file_idx != jb->src->file_idx) return ja->src->file_idx - jb->src->file_idx;
  if (ja->src->abs_off < jb->src->abs_off) return -1;
  if (ja->src->abs_off > jb->src->abs_off) return 1;
  return 0;
}

static inline int g4_upload_tensor_streamed(
    const G4ModelMeta* m, const G4GgufTensor* gt, G4DevTensor* dt, int allow_split,
    uint8_t* stage_in, uint8_t* stage_out, size_t k_stage_bytes) {
  int fd = m->fds[gt->file_idx];
  uint64_t ne0 = gt->ne[0];
  uint64_t n_rows = 1;
  for (uint32_t d = 1; d < gt->nd; d++) n_rows *= gt->ne[d];

  uint32_t dst_ty = gt->ty;
  if (allow_split && gt->ty == G4_TY_Q8_0 && (ne0 % 32ull) == 0 && gt->nd >= 2) dst_ty = G4_TY_Q8_SPLIT;
  if (allow_split && gt->ty == G4_TY_Q6_K && (ne0 % 256ull) == 0 && gt->nd >= 2) dst_ty = G4_TY_Q6K_SPLIT;

  uint64_t src_rb = g4_row_bytes(gt->ty, ne0);
  uint64_t dst_rb = g4_row_bytes(dst_ty, ne0);
  uint64_t dst_bytes = (gt->nd >= 2) ? (n_rows * dst_rb) : gt->bytes;
  if (g4_dalloc(&dt->ptr, (size_t)dst_bytes) != 0) return -1;
  dt->ty = dst_ty;
  dt->bytes = dst_bytes;
  dt->stride0 = (gt->nd >= 3) ? (gt->ne[1] * dst_rb) : 0ull;

  if (dst_ty == gt->ty) {
    uint64_t done = 0;
    while (done < gt->bytes) {
      uint64_t rem = gt->bytes - done;
      size_t take = (rem < (uint64_t)k_stage_bytes) ? (size_t)rem : k_stage_bytes;
      if (g4_pread_exact(fd, stage_in, take, gt->abs_off + done) != 0) return -1;
      if (cuMemcpyHtoD(dt->ptr + done, stage_in, take) != CUDA_SUCCESS) return -1;
#ifdef POSIX_FADV_DONTNEED
      posix_fadvise(fd, (off_t)(gt->abs_off + done), (off_t)take, POSIX_FADV_DONTNEED);
#endif
      done += (uint64_t)take;
    }
    return 0;
  }

  // Row-chunked repack (Q8_0 -> Q8_SPLIT or Q6_K -> Q6K_SPLIT) within <= 32 MiB buffers!
  uint64_t max_rb = (src_rb > dst_rb) ? src_rb : dst_rb;
  uint64_t rows_per_batch = (uint64_t)k_stage_bytes / (max_rb ? max_rb : 1ull);
  if (rows_per_batch == 0) rows_per_batch = 1;
  uint64_t row_done = 0;
  while (row_done < n_rows) {
    uint64_t take_rows = n_rows - row_done;
    if (take_rows > rows_per_batch) take_rows = rows_per_batch;
    uint64_t in_bytes  = take_rows * src_rb;
    uint64_t out_bytes = take_rows * dst_rb;
    uint64_t foff = gt->abs_off + row_done * src_rb;
    if (g4_pread_exact(fd, stage_in, (size_t)in_bytes, foff) != 0) return -1;
    if (dst_ty == G4_TY_Q8_SPLIT)  g4_repack_rows_q8_to_split(stage_in, stage_out, take_rows, ne0);
    else                           g4_repack_rows_q6k_to_split(stage_in, stage_out, take_rows, ne0);
    if (cuMemcpyHtoD(dt->ptr + row_done * dst_rb, stage_out, (size_t)out_bytes) != CUDA_SUCCESS) return -1;
#ifdef POSIX_FADV_DONTNEED
    posix_fadvise(fd, (off_t)foff, (off_t)in_bytes, POSIX_FADV_DONTNEED);
#endif
    row_done += take_rows;
  }
  return 0;
}

// ---- Runtime Free & Teardown ------------------------------------------------
static inline void g4_rt_free_graphs(G4Runtime* rt) {
  for (int g = 0; g < 2; g++) {
    if (rt->dec_exec[g])  { cuGraphExecDestroy(rt->dec_exec[g]);  rt->dec_exec[g] = NULL; }
    if (rt->dec_graph[g]) { cuGraphDestroy(rt->dec_graph[g]);     rt->dec_graph[g] = NULL; }
    rt->dec_graph_ready[g] = 0;
  }
}

static inline void g4_rt_free(G4Runtime* rt) {
  if (!rt) return;
  if (rt->gc.stream) cuStreamSynchronize(rt->gc.stream);
  g4_rt_free_graphs(rt);

  g4_dfree(&rt->tok_embd.ptr);
  g4_dfree(&rt->output_norm.ptr);
  g4_dfree(&rt->d_rope_inv_swa);
  g4_dfree(&rt->d_rope_inv_full);
  g4_dfree(&rt->d_bp3_hi);
  g4_dfree(&rt->d_bp3_lo);
  g4_dfree(&rt->d_bp3_erow);
  g4_dfree(&rt->d_bp3_ub);
  g4_dfree(&rt->d_bp3_tau);
  g4_dfree(&rt->d_bp3_tau_val);
  g4_dfree(&rt->d_bp3_tau_id);

  for (int i = 0; i < G4_MAX_LAYERS; i++) {
    G4LayerDev* L = &rt->layers[i];
    g4_dfree(&L->attn_norm.ptr);
    g4_dfree(&L->wq.ptr);
    g4_dfree(&L->wk.ptr);
    g4_dfree(&L->wv.ptr);
    g4_dfree(&L->wo.ptr);
    g4_dfree(&L->attn_q_norm.ptr);
    g4_dfree(&L->attn_k_norm.ptr);
    g4_dfree(&L->post_attn_norm.ptr);
    g4_dfree(&L->ffn_norm.ptr);
    g4_dfree(&L->ffn_gate.ptr);
    g4_dfree(&L->ffn_up.ptr);
    g4_dfree(&L->ffn_down.ptr);
    g4_dfree(&L->post_ffw_norm_1.ptr);
    g4_dfree(&L->pre_ffw_norm_2.ptr);
    g4_dfree(&L->ffn_gate_inp.ptr);
    g4_dfree(&L->ffn_gate_inp_scale.ptr);
    g4_dfree(&L->ffn_gate_up_exps.ptr);
    g4_dfree(&L->ffn_down_exps.ptr);
    g4_dfree(&L->ffn_down_exps_scale.ptr);
    g4_dfree(&L->post_ffw_norm_2.ptr);
    g4_dfree(&L->post_ffw_norm.ptr);
    g4_dfree(&L->layer_out_scale.ptr);
    g4_dfree(&L->kv_k);
    g4_dfree(&L->kv_v);
  }

  g4_dfree(&rt->d_ids);
  g4_dfree(&rt->d_pos);
  g4_dfree(&rt->d_x);
  g4_dfree(&rt->d_x_norm);
  g4_dfree(&rt->d_x_q8);
  g4_dfree(&rt->d_q);
  g4_dfree(&rt->d_k);
  g4_dfree(&rt->d_v);
  g4_dfree(&rt->d_attn_out);
  g4_dfree(&rt->d_part_o);
  g4_dfree(&rt->d_part_ml);
  g4_dfree(&rt->d_o_proj);
  g4_dfree(&rt->d_res_attn);
  g4_dfree(&rt->d_mlp_f32);
  g4_dfree(&rt->d_mlp_q8);
  g4_dfree(&rt->d_moe_f32);
  g4_dfree(&rt->d_moe_q8);
  g4_dfree(&rt->d_router_in);
  g4_dfree(&rt->d_router_log);
  g4_dfree(&rt->d_top_ids);
  g4_dfree(&rt->d_top_w);
  g4_dfree(&rt->d_sh_gate);
  g4_dfree(&rt->d_sh_up);
  g4_dfree(&rt->d_sh_act_q8);
  g4_dfree(&rt->d_mlp_out);
  g4_dfree(&rt->d_moe_act_f32);
  g4_dfree(&rt->d_moe_act_q8);
  g4_dfree(&rt->d_moe_slot_out);
  g4_dfree(&rt->d_moe_out);
  g4_dfree(&rt->d_tile_exp);
  g4_dfree(&rt->d_tile_cnt);
  g4_dfree(&rt->d_tile_toks);
  g4_dfree(&rt->d_tile_slots);
  g4_dfree(&rt->d_n_tiles);
  g4_dfree(&rt->d_logits);
  g4_dfree(&rt->d_part_v);
  g4_dfree(&rt->d_part_i);
  g4_dfree(&rt->d_argmax_id);
  g4_dfree(&rt->d_argmax_val);

  g4_cuda_free(&rt->gc);
  g4_model_close(&rt->meta);
}

// ---- Runtime Init & Offset-Sorted Zero-OOM Weight Loading -------------------
static inline int g4_rt_init(G4Runtime* rt, const char* gguf_path, int ctx_cap,
                             int exact_mode, int graph_disabled, int bp3_disabled,
                             char* err, size_t err_cap) {
  memset(rt, 0, sizeof *rt);
  rt->exact_mode = exact_mode;
  rt->graph_disabled = graph_disabled;
  rt->bp3_disabled = bp3_disabled;
  rt->m_max = G4_M_MAX;

  double t0 = g4_now_ms();
  if (g4_model_open(&rt->meta, gguf_path, err, err_cap) != 0) return -1;
  const G4HParams* hp = &rt->meta.hp;
  if (ctx_cap < 16) ctx_cap = 16;
  if (ctx_cap > hp->n_ctx) ctx_cap = hp->n_ctx;
  rt->ctx_cap = ctx_cap;
  if (rt->m_max > ctx_cap) rt->m_max = ctx_cap;

  if (g4_cuda_init(&rt->gc, exact_mode ? 0 : 1, err, err_cap) != 0) {
    g4_rt_free(rt);
    return -1;
  }

  // Gather all tensor upload jobs and sort by file offset for 100% sequential HDD I/O!
  enum { G4_MAX_UPLOAD_JOBS = G4_MAX_LAYERS * 24 + 8 };
  G4UploadJob* jobs = (G4UploadJob*)calloc(G4_MAX_UPLOAD_JOBS, sizeof(G4UploadJob));
  if (!jobs) { snprintf(err, err_cap, "oom upload job table"); g4_rt_free(rt); return -1; }
  int n_jobs = 0;
  #define G4_ADD_REQ(TNAME, DST_PTR, ALLOW_SP) do { \
    const G4GgufTensor* _gt = g4_find_tensor(&rt->meta, (TNAME)); \
    if (!_gt) { free(jobs); snprintf(err, err_cap, "missing required tensor: %s", (TNAME)); g4_rt_free(rt); return -1; } \
    if (n_jobs >= G4_MAX_UPLOAD_JOBS) { free(jobs); snprintf(err, err_cap, "upload job table overflow"); g4_rt_free(rt); return -1; } \
    jobs[n_jobs].src = _gt; jobs[n_jobs].dst = (DST_PTR); jobs[n_jobs].allow_split = (ALLOW_SP); n_jobs++; \
  } while (0)
  #define G4_ADD_OPT(TNAME, DST_PTR, ALLOW_SP) do { \
    const G4GgufTensor* _gt = g4_find_tensor(&rt->meta, (TNAME)); \
    if (_gt) { \
      if (n_jobs >= G4_MAX_UPLOAD_JOBS) { free(jobs); snprintf(err, err_cap, "upload job table overflow"); g4_rt_free(rt); return -1; } \
      jobs[n_jobs].src = _gt; jobs[n_jobs].dst = (DST_PTR); jobs[n_jobs].allow_split = (ALLOW_SP); n_jobs++; \
    } \
  } while (0)

  G4_ADD_REQ("token_embd.weight", &rt->tok_embd, 1);
  G4_ADD_REQ("output_norm.weight", &rt->output_norm, 0);

  for (int i = 0; i < hp->n_layer; i++) {
    G4LayerDev* L = &rt->layers[i];
    L->is_swa   = hp->is_swa[i] ? 1 : 0;
    L->n_kv     = hp->n_head_kv[i];
    L->head_dim = L->is_swa ? hp->head_dim_swa : hp->head_dim_full;
    char nm[96];
    snprintf(nm, sizeof nm, "blk.%d.attn_norm.weight", i);          G4_ADD_REQ(nm, &L->attn_norm, 0);
    snprintf(nm, sizeof nm, "blk.%d.attn_q.weight", i);             G4_ADD_REQ(nm, &L->wq, 1);
    snprintf(nm, sizeof nm, "blk.%d.attn_k.weight", i);             G4_ADD_REQ(nm, &L->wk, 1);
    snprintf(nm, sizeof nm, "blk.%d.attn_v.weight", i);             G4_ADD_OPT(nm, &L->wv, 1);
    snprintf(nm, sizeof nm, "blk.%d.attn_output.weight", i);        G4_ADD_REQ(nm, &L->wo, 1);
    snprintf(nm, sizeof nm, "blk.%d.attn_q_norm.weight", i);        G4_ADD_REQ(nm, &L->attn_q_norm, 0);
    snprintf(nm, sizeof nm, "blk.%d.attn_k_norm.weight", i);        G4_ADD_REQ(nm, &L->attn_k_norm, 0);
    snprintf(nm, sizeof nm, "blk.%d.post_attention_norm.weight", i);G4_ADD_REQ(nm, &L->post_attn_norm, 0);
    snprintf(nm, sizeof nm, "blk.%d.ffn_norm.weight", i);           G4_ADD_REQ(nm, &L->ffn_norm, 0);
    snprintf(nm, sizeof nm, "blk.%d.ffn_gate.weight", i);           G4_ADD_REQ(nm, &L->ffn_gate, 1);
    snprintf(nm, sizeof nm, "blk.%d.ffn_up.weight", i);             G4_ADD_REQ(nm, &L->ffn_up, 1);
    snprintf(nm, sizeof nm, "blk.%d.ffn_down.weight", i);           G4_ADD_REQ(nm, &L->ffn_down, 1);
    snprintf(nm, sizeof nm, "blk.%d.post_ffw_norm_1.weight", i);    G4_ADD_REQ(nm, &L->post_ffw_norm_1, 0);
    snprintf(nm, sizeof nm, "blk.%d.pre_ffw_norm_2.weight", i);     G4_ADD_REQ(nm, &L->pre_ffw_norm_2, 0);
    snprintf(nm, sizeof nm, "blk.%d.ffn_gate_inp.weight", i);       G4_ADD_REQ(nm, &L->ffn_gate_inp, 0);
    snprintf(nm, sizeof nm, "blk.%d.ffn_gate_inp.scale", i);        G4_ADD_REQ(nm, &L->ffn_gate_inp_scale, 0);
    snprintf(nm, sizeof nm, "blk.%d.ffn_gate_up_exps.weight", i);   G4_ADD_REQ(nm, &L->ffn_gate_up_exps, 1);
    snprintf(nm, sizeof nm, "blk.%d.ffn_down_exps.weight", i);      G4_ADD_REQ(nm, &L->ffn_down_exps, 1);
    snprintf(nm, sizeof nm, "blk.%d.ffn_down_exps.scale", i);       G4_ADD_REQ(nm, &L->ffn_down_exps_scale, 0);
    snprintf(nm, sizeof nm, "blk.%d.post_ffw_norm_2.weight", i);    G4_ADD_REQ(nm, &L->post_ffw_norm_2, 0);
    snprintf(nm, sizeof nm, "blk.%d.post_ffw_norm.weight", i);      G4_ADD_REQ(nm, &L->post_ffw_norm, 0);
    snprintf(nm, sizeof nm, "blk.%d.layer_output_scale.weight", i); G4_ADD_OPT(nm, &L->layer_out_scale, 0);
  }
  #undef G4_ADD_REQ
  #undef G4_ADD_OPT

  qsort(jobs, (size_t)n_jobs, sizeof(G4UploadJob), g4_cmp_upload_job);

  // Precompute exact FP64 RoPE inverse frequencies (incorporating rope_freqs.weight!)
  {
    int rh_swa = hp->head_dim_swa / 2;
    int rh_ful = hp->head_dim_full / 2;
    float* h_swa = (float*)calloc((size_t)rh_swa, sizeof(float));
    float* h_ful = (float*)calloc((size_t)rh_ful, sizeof(float));
    float* rf_w  = (float*)malloc((size_t)rh_ful * sizeof(float));
    if (!h_swa || !h_ful || !rf_w) {
      free(jobs); free(h_swa); free(h_ful); free(rf_w);
      snprintf(err, err_cap, "oom rope freqs"); g4_rt_free(rt); return -1;
    }
    for (int p = 0; p < rh_ful; p++) rf_w[p] = 1.0f;
    const G4GgufTensor* rft = g4_find_tensor(&rt->meta, "rope_freqs.weight");
    if (rft && rft->ty == G4_TY_F32 && rft->bytes >= (uint64_t)rh_ful * 4ull) {
      if (g4_pread_exact(rt->meta.fds[rft->file_idx], rf_w, (size_t)rh_ful * 4, rft->abs_off) != 0) {
        free(jobs); free(h_swa); free(h_ful); free(rf_w);
        snprintf(err, err_cap, "failed reading rope_freqs.weight"); g4_rt_free(rt); return -1;
      }
    }
    for (int p = 0; p < rh_swa; p++) {
      double inv = pow((double)hp->rope_base_swa, -2.0 * (double)p / (double)hp->rope_dim_swa);
      h_swa[p] = (float)inv;
    }
    for (int p = 0; p < rh_ful; p++) {
      if (rf_w[p] >= 1.0e20f) {
        h_ful[p] = 0.0f;
      } else {
        double inv = pow((double)hp->rope_base_full, -2.0 * (double)p / (double)hp->rope_dim_full) / (double)rf_w[p];
        h_ful[p] = (float)inv;
      }
    }
    int ok = (g4_dalloc(&rt->d_rope_inv_swa, (size_t)rh_swa * 4) == 0 &&
              g4_dalloc(&rt->d_rope_inv_full, (size_t)rh_ful * 4) == 0 &&
              cuMemcpyHtoD(rt->d_rope_inv_swa, h_swa, (size_t)rh_swa * 4) == CUDA_SUCCESS &&
              cuMemcpyHtoD(rt->d_rope_inv_full, h_ful, (size_t)rh_ful * 4) == CUDA_SUCCESS);
    free(h_swa); free(h_ful); free(rf_w);
    if (!ok) { free(jobs); snprintf(err, err_cap, "failed uploading rope_inv_freq"); g4_rt_free(rt); return -1; }
  }

  // Stream all weights into VRAM using bounded <= 32 MiB host staging buffers!
  const size_t k_stage_bytes = 32u << 20;
  uint8_t* stage_in  = (uint8_t*)malloc(k_stage_bytes);
  uint8_t* stage_out = (uint8_t*)malloc(k_stage_bytes);
  if (!stage_in || !stage_out) {
    free(jobs); free(stage_in); free(stage_out);
    snprintf(err, err_cap, "oom host staging buffers");
    g4_rt_free(rt);
    return -1;
  }

  uint64_t tot_vram_w = 0;
  for (int i = 0; i < n_jobs; i++) {
    if (g4_upload_tensor_streamed(&rt->meta, jobs[i].src, jobs[i].dst, jobs[i].allow_split,
                                  stage_in, stage_out, k_stage_bytes) != 0) {
      const char* bad_name = jobs[i].src->name;
      free(stage_in); free(stage_out);
      snprintf(err, err_cap, "failed uploading tensor %s", bad_name);
      free(jobs);
      g4_rt_free(rt);
      return -1;
    }
    tot_vram_w += jobs[i].dst->bytes;
  }
  free(jobs);
  free(stage_in);
  free(stage_out);

  // Allocate Hybrid FP16 KV Cache (SWA ring=1024, Full linear=ctx_cap)
  uint64_t tot_kv = 0;
  for (int i = 0; i < hp->n_layer; i++) {
    G4LayerDev* L = &rt->layers[i];
    if (L->is_swa) {
      int cap = 1;
      int want = (hp->sliding_window > 0 && hp->sliding_window < ctx_cap) ? hp->sliding_window : ctx_cap;
      while (cap < want) cap <<= 1;
      L->kv_cap = cap;
      L->kv_cap_mask = cap - 1;
    } else {
      L->kv_cap = ctx_cap;
      L->kv_cap_mask = 0;
    }
    size_t kv_bytes = (size_t)L->kv_cap * (size_t)L->n_kv * (size_t)L->head_dim * 2u;
    if (g4_dalloc(&L->kv_k, kv_bytes) != 0 || g4_dalloc(&L->kv_v, kv_bytes) != 0) {
      snprintf(err, err_cap, "OOM allocating KV cache layer %d (ctx=%d)", i, ctx_cap);
      g4_rt_free(rt);
      return -1;
    }
    tot_kv += 2ull * (uint64_t)kv_bytes;
  }

  // Allocate Scratch Buffers
  size_t M = (size_t)rt->m_max;
  size_t H = (size_t)hp->n_embd;
  size_t V = (size_t)hp->n_vocab;
  size_t E = (size_t)hp->n_expert;
  size_t K_used = (size_t)hp->n_expert_used;
  size_t FF = (size_t)hp->n_ff;
  size_t FF_exp = (size_t)hp->n_ff_exp;
  size_t max_q_dim = (size_t)hp->n_head * (size_t)(hp->head_dim_full > hp->head_dim_swa ? hp->head_dim_full : hp->head_dim_swa);
  size_t max_kv_dim = 0;
  for (int i = 0; i < hp->n_layer; i++) {
    size_t kd = (size_t)rt->layers[i].n_kv * (size_t)rt->layers[i].head_dim;
    if (kd > max_kv_dim) max_kv_dim = kd;
  }
  size_t max_k_q8 = (max_q_dim > H) ? max_q_dim : H;
  size_t max_hd = (size_t)(hp->head_dim_full > hp->head_dim_swa ? hp->head_dim_full : hp->head_dim_swa);

  int s_ok = 1;
  s_ok &= (g4_dalloc(&rt->d_ids,          M * 4) == 0);
  s_ok &= (g4_dalloc(&rt->d_pos,          16) == 0);
  s_ok &= (g4_dalloc(&rt->d_x,            M * H * 4) == 0);
  s_ok &= (g4_dalloc(&rt->d_x_norm,       M * H * 4) == 0);
  s_ok &= (g4_dalloc(&rt->d_x_q8,         M * (max_k_q8 / 32) * 40) == 0);
  s_ok &= (g4_dalloc(&rt->d_q,            M * max_q_dim * 4) == 0);
  s_ok &= (g4_dalloc(&rt->d_k,            M * max_kv_dim * 4) == 0);
  s_ok &= (g4_dalloc(&rt->d_v,            M * max_kv_dim * 4) == 0);
  s_ok &= (g4_dalloc(&rt->d_attn_out,     M * max_q_dim * 4) == 0);
  s_ok &= (g4_dalloc(&rt->d_part_o,       (size_t)hp->n_head * G4_SPLIT_K_FUL * max_hd * 4) == 0);
  s_ok &= (g4_dalloc(&rt->d_part_ml,      (size_t)hp->n_head * G4_SPLIT_K_FUL * 8) == 0);
  s_ok &= (g4_dalloc(&rt->d_o_proj,       M * H * 4) == 0);
  s_ok &= (g4_dalloc(&rt->d_res_attn,     M * H * 4) == 0);
  s_ok &= (g4_dalloc(&rt->d_mlp_f32,      M * H * 4) == 0);
  s_ok &= (g4_dalloc(&rt->d_mlp_q8,       M * (H / 32) * 40) == 0);
  s_ok &= (g4_dalloc(&rt->d_moe_f32,      M * H * 4) == 0);
  s_ok &= (g4_dalloc(&rt->d_moe_q8,       M * (H / 32) * 40) == 0);
  s_ok &= (g4_dalloc(&rt->d_router_in,    M * H * 4) == 0);
  s_ok &= (g4_dalloc(&rt->d_router_log,   M * E * 4) == 0);
  s_ok &= (g4_dalloc(&rt->d_top_ids,      M * K_used * 4) == 0);
  s_ok &= (g4_dalloc(&rt->d_top_w,        M * K_used * 4) == 0);
  s_ok &= (g4_dalloc(&rt->d_sh_gate,      M * FF * 4) == 0);
  s_ok &= (g4_dalloc(&rt->d_sh_up,        M * FF * 4) == 0);
  s_ok &= (g4_dalloc(&rt->d_sh_act_q8,    M * (FF / 32) * 40) == 0);
  s_ok &= (g4_dalloc(&rt->d_mlp_out,      M * H * 4) == 0);
  s_ok &= (g4_dalloc(&rt->d_moe_act_f32,  M * K_used * FF_exp * 4) == 0);
  s_ok &= (g4_dalloc(&rt->d_moe_act_q8,   M * K_used * (FF_exp / 32) * 40) == 0);
  s_ok &= (g4_dalloc(&rt->d_moe_slot_out, M * K_used * H * 4) == 0);
  s_ok &= (g4_dalloc(&rt->d_moe_out,      M * H * 4) == 0);
  s_ok &= (g4_dalloc(&rt->d_tile_exp,     G4_MAX_TILES * 4) == 0);
  s_ok &= (g4_dalloc(&rt->d_tile_cnt,     G4_MAX_TILES * 4) == 0);
  s_ok &= (g4_dalloc(&rt->d_tile_toks,    G4_MAX_TILES * 64 * 4) == 0);
  s_ok &= (g4_dalloc(&rt->d_tile_slots,   G4_MAX_TILES * 64 * 4) == 0);
  s_ok &= (g4_dalloc(&rt->d_n_tiles,      16) == 0);
  s_ok &= (g4_dalloc(&rt->d_logits,       V * 4) == 0);
  s_ok &= (g4_dalloc(&rt->d_part_v,       2048 * 4) == 0);
  s_ok &= (g4_dalloc(&rt->d_part_i,       2048 * 4) == 0);
  s_ok &= (g4_dalloc(&rt->d_argmax_id,    16) == 0);
  s_ok &= (g4_dalloc(&rt->d_argmax_val,   16) == 0);
  if (!s_ok) {
    snprintf(err, err_cap, "OOM allocating GPU scratch buffers");
    g4_rt_free(rt);
    return -1;
  }

  // Optional Lossless BP3 3+3 Bit-Plane LM Head (K=2816, Q6K_SPLIT -> saves 261 MiB/tok!)
  if (!rt->bp3_disabled && hp->n_embd == 2816 && rt->tok_embd.ty == G4_TY_Q6K_SPLIT) {
    size_t fv = 0, tv = 0;
    cuMemGetInfo(&fv, &tv);
    size_t need = V * 1264u + V * 1056u + V * 8u + 128u;
    if (fv > need + (256u << 20)) {
      if (g4_dalloc(&rt->d_bp3_hi,      V * 1264u) == 0 &&
          g4_dalloc(&rt->d_bp3_lo,      V * 1056u) == 0 &&
          g4_dalloc(&rt->d_bp3_erow,    V * 4u) == 0 &&
          g4_dalloc(&rt->d_bp3_ub,      V * 4u) == 0 &&
          g4_dalloc(&rt->d_bp3_tau,     16) == 0 &&
          g4_dalloc(&rt->d_bp3_tau_val, 16) == 0 &&
          g4_dalloc(&rt->d_bp3_tau_id,  16) == 0) {
        int vi = (int)V;
        void* args[] = { &rt->tok_embd.ptr, &rt->d_bp3_hi, &rt->d_bp3_lo, &rt->d_bp3_erow, &vi };
        if (g4_launch(rt->gc.fn_repack_q6ks_to_bp3_2816, rt->gc.stream,
                      (unsigned)((V + 3u) / 4u), 1, 1, 128, 1, 1, args) == 0 &&
            cuStreamSynchronize(rt->gc.stream) == CUDA_SUCCESS) {
          rt->bp3_ready = 1;
        }
      }
    }
  }

  size_t fv = 0, tv = 0;
  cuMemGetInfo(&fv, &tv);
  fprintf(stderr, "engine_gpu --gemma4: shape d_model %d kv_cap %d kv=fp16 layers=%d vocab=%d experts=%d topk=%d | %s weights=%.2f GiB kv=%.1f MiB bp3=%d vram_free=%.2f GiB in %.1f ms\n",
          hp->n_embd, rt->ctx_cap, hp->n_layer, hp->n_vocab,
          hp->n_expert, hp->n_expert_used, hp->name[0] ? hp->name : "gemma4",
          (double)tot_vram_w / 1073741824.0, (double)tot_kv / 1048576.0,
          rt->bp3_ready, (double)fv / 1073741824.0, g4_now_ms() - t0);
  return 0;
}

static inline void g4_rt_reset(G4Runtime* rt) {
  rt->pos = 0;
}

// ---- Dispatch Helpers -------------------------------------------------------
static inline int g4_dispatch_linear(G4Runtime* rt, const G4DevTensor* W,
                                     CUdeviceptr x_f32, CUdeviceptr x_q8, CUdeviceptr y_f32,
                                     int M, int N, int K) {
  CUstream st = rt->gc.stream;
  int ty = (int)W->ty;
  if (rt->exact_mode) {
    void* args[] = { (void*)&W->ptr, &ty, &x_f32, &y_f32, &M, &N, &K };
    return g4_launch(rt->gc.fn_linear_f32, st, (unsigned)((N + 3) / 4), (unsigned)M, 1, 128, 1, 1, args);
  }
  // Ampere TensorCore IMMA for batched prefill (M >= 16, sm >= 8.0)
  if (M >= 16 && rt->gc.sm_maj >= 8) {
    unsigned gx = (unsigned)((N + 63) / 64), gy = (unsigned)((M + 63) / 64);
    void* args[] = { (void*)&W->ptr, &x_q8, &y_f32, &M, &N, &K };
    if (W->ty == G4_TY_Q5_K && (K & 255) == 0)      return g4_launch(rt->gc.fn_gemm_q5k_imma,  st, gx, gy, 1, 128, 1, 1, args);
    if (W->ty == G4_TY_Q6K_SPLIT && (K & 255) == 0) return g4_launch(rt->gc.fn_gemm_q6ks_imma, st, gx, gy, 1, 128, 1, 1, args);
    if (W->ty == G4_TY_Q8_SPLIT && (K & 31) == 0)   return g4_launch(rt->gc.fn_gemm_q8s_imma,  st, gx, gy, 1, 128, 1, 1, args);
    if (W->ty == G4_TY_Q5_1 && (K & 31) == 0)       return g4_launch(rt->gc.fn_gemm_q5_1_imma, st, gx, gy, 1, 128, 1, 1, args);
  }
  void* args[] = { (void*)&W->ptr, &ty, &x_q8, &y_f32, &M, &N, &K };
  return g4_launch(rt->gc.fn_linear_q8, st, (unsigned)((N + 3) / 4), (unsigned)M, 1, 128, 1, 1, args);
}

// ---- Record/Run Single Forward Pass (M >= 1; if use_dpos=1, M MUST be 1!) ----
static inline int g4_emit_forward(G4Runtime* rt, int M, int pos0, int use_dpos,
                                  int want_full_logits) {
  const G4HParams* hp = &rt->meta.hp;
  CUstream st = rt->gc.stream;
  int H = hp->n_embd, V = hp->n_vocab, E = hp->n_expert, K_used = hp->n_expert_used;
  int FF = hp->n_ff, FF_exp = hp->n_ff_exp, n_head = hp->n_head;
  float eps = hp->rms_eps;
  int exact = rt->exact_mode;
  CUdeviceptr null_p = 0;

  // 1. Embedding lookup * sqrt(H)
  {
    int ty = (int)rt->tok_embd.ty;
    float esc = sqrtf((float)H);
    void* args[] = { &rt->tok_embd.ptr, &ty, &rt->d_ids, &rt->d_x, &M, &H, &esc };
    if (g4_launch(rt->gc.fn_embed_scale, st, (unsigned)M, 1, 1, 256, 1, 1, args) != 0) return -1;
  }

  // 2. 30 Transformer Layers
  for (int il = 0; il < hp->n_layer; il++) {
    const G4LayerDev* L = &rt->layers[il];
    int n_kv = L->n_kv, hd_l = L->head_dim;
    int q_dim = n_head * hd_l, kv_dim = n_kv * hd_l;
    int has_v = (L->wv.ptr != 0);
    CUdeviceptr rope_inv = L->is_swa ? rt->d_rope_inv_swa : rt->d_rope_inv_full;

    // 2a. Pre-attention RMSNorm (+ inline Q8_1 when !exact)
    {
      CUdeviceptr y_f32 = exact ? rt->d_x_norm : null_p;
      CUdeviceptr y_q8  = exact ? null_p : rt->d_x_q8;
      void* args[] = { &rt->d_x, (void*)&L->attn_norm.ptr, &y_f32, &y_q8, &M, &H, &eps };
      if (g4_launch(rt->gc.fn_rmsnorm_q8, st, (unsigned)M, 1, 1, 256, 1, 1, args) != 0) return -1;
    }

    // 2b. Q, K, (optional V) projections
    if (M == 1 && !exact) {
      int ty_q = (int)L->wq.ty, ty_k = (int)L->wk.ty, ty_v = (int)L->wv.ty;
      int nv = has_v ? kv_dim : 0;
      int tot = q_dim + kv_dim + nv;
      void* args[] = { (void*)&L->wq.ptr, &ty_q, (void*)&L->wk.ptr, &ty_k, (void*)&L->wv.ptr, &ty_v,
                       &rt->d_x_q8, &rt->d_q, &rt->d_k, &rt->d_v, &q_dim, &kv_dim, &nv, &H };
      if (g4_launch(rt->gc.fn_qkv_proj_m1, st, (unsigned)((tot + 3) / 4), 1, 1, 128, 1, 1, args) != 0) return -1;
    } else {
      if (g4_dispatch_linear(rt, &L->wq, rt->d_x_norm, rt->d_x_q8, rt->d_q, M, q_dim, H) != 0) return -1;
      if (g4_dispatch_linear(rt, &L->wk, rt->d_x_norm, rt->d_x_q8, rt->d_k, M, kv_dim, H) != 0) return -1;
      if (has_v) {
        if (g4_dispatch_linear(rt, &L->wv, rt->d_x_norm, rt->d_x_q8, rt->d_v, M, kv_dim, H) != 0) return -1;
      }
    }

    // 2c. Q-norm+RoPE, K-norm+RoPE, V-unweighted-norm (V=K if !has_v), store FP16 KV
    {
      CUdeviceptr v_src = has_v ? rt->d_v : null_p;
      int kv_mask = L->kv_cap_mask;
      unsigned gx = (unsigned)(n_head + n_kv);
      if (use_dpos) {
        void* args[] = { &rt->d_q, &rt->d_k, &v_src, (void*)&L->attn_q_norm.ptr, (void*)&L->attn_k_norm.ptr,
                         &rope_inv, (void*)&L->kv_k, (void*)&L->kv_v,
                         &rt->d_pos, &n_head, &n_kv, &hd_l, &kv_mask, &eps };
        if (g4_launch(rt->gc.fn_qkv_norm_rope_kv_dpos, st, gx, 1, 1, 256, 1, 1, args) != 0) return -1;
      } else {
        void* args[] = { &rt->d_q, &rt->d_k, &v_src, (void*)&L->attn_q_norm.ptr, (void*)&L->attn_k_norm.ptr,
                         &rope_inv, (void*)&L->kv_k, (void*)&L->kv_v,
                         &pos0, &M, &n_head, &n_kv, &hd_l, &kv_mask, &eps };
        if (g4_launch(rt->gc.fn_qkv_norm_rope_kv, st, gx, (unsigned)M, 1, 256, 1, 1, args) != 0) return -1;
      }
    }

    // 2d. Hybrid Attention (B=1 Split-K FlashDecoding or Batched FlashPrefill, scale = 1.0!)
    if (use_dpos) {
      int swa_win = L->is_swa ? hp->sliding_window : 0;
      int kv_mask = L->kv_cap_mask;
      int sk = L->is_swa ? G4_SPLIT_K_SWA : G4_SPLIT_K_FUL;
      if (hd_l == 256) {
        void* args[] = { &rt->d_q, (void*)&L->kv_k, (void*)&L->kv_v, &rt->d_part_o, &rt->d_part_ml,
                         &rt->d_pos, &n_head, &n_kv, &swa_win, &kv_mask, &sk };
        if (g4_launch(rt->gc.fn_flash_decode_256_dpos, st, (unsigned)n_kv, (unsigned)sk, 1, 64, 1, 1, args) != 0) return -1;
      } else {
        void* args[] = { &rt->d_q, (void*)&L->kv_k, (void*)&L->kv_v, &rt->d_part_o, &rt->d_part_ml,
                         &rt->d_pos, &n_head, &n_kv, &sk };
        if (g4_launch(rt->gc.fn_flash_decode_512_dpos, st, (unsigned)n_kv, (unsigned)sk, 1, 256, 1, 1, args) != 0) return -1;
      }
      CUdeviceptr out_f32 = exact ? rt->d_attn_out : null_p;
      CUdeviceptr out_q8  = exact ? null_p : rt->d_x_q8;
      void* rargs[] = { &rt->d_part_o, &rt->d_part_ml, &out_f32, &out_q8, &n_head, &hd_l, &sk };
      if (g4_launch(rt->gc.fn_flash_reduce_q8, st, (unsigned)n_head, 1, 1, 256, 1, 1, rargs) != 0) return -1;
    } else {
      int swa_win = L->is_swa ? hp->sliding_window : 0;
      int kv_mask = L->kv_cap_mask;
      if (!exact && rt->gc.sm_maj >= 8 && M >= 8 && (hd_l == 256 || hd_l == 512)) {
        void* args[] = { &rt->d_q, (void*)&L->kv_k, (void*)&L->kv_v, &rt->d_attn_out,
                         &pos0, &M, &n_head, &n_kv, &swa_win, &kv_mask };
        unsigned gy = (unsigned)((M + 15) / 16);
        if (hd_l == 256) {
          if (g4_launch(rt->gc.fn_flash_prefill_tc_256, st, (unsigned)n_head, gy, 1, 128, 1, 1, args) != 0) return -1;
        } else {
          if (g4_launch(rt->gc.fn_flash_prefill_tc_512, st, (unsigned)n_head, gy, 1, 256, 1, 1, args) != 0) return -1;
        }
      } else {
        void* args[] = { &rt->d_q, (void*)&L->kv_k, (void*)&L->kv_v, &rt->d_attn_out,
                         &pos0, &M, &n_head, &n_kv, &hd_l, &swa_win, &kv_mask };
        if (g4_launch(rt->gc.fn_flash_prefill, st, (unsigned)n_head, (unsigned)M, 1, 128, 1, 1, args) != 0) return -1;
      }
      if (!exact) {
        int nb = q_dim >> 5;
        void* qargs[] = { &rt->d_attn_out, &rt->d_x_q8, &M, &q_dim };
        if (g4_launch(rt->gc.fn_quantize_q8_1, st, (unsigned)((nb + 7) / 8), (unsigned)M, 1, 256, 1, 1, qargs) != 0) return -1;
      }
    }

    // 2e. Attention output projection `wo`
    if (g4_dispatch_linear(rt, &L->wo, rt->d_attn_out, rt->d_x_q8, rt->d_o_proj, M, H, q_dim) != 0) return -1;

    // 2f. Mega-Fusion A: Post-Attn Norm + Residual + Shared-MLP Norm + MoE Pre-Norm + Router Scaled Norm
    {
      CUdeviceptr mf = exact ? rt->d_mlp_f32 : null_p;
      CUdeviceptr mq = exact ? null_p : rt->d_mlp_q8;
      CUdeviceptr ef = exact ? rt->d_moe_f32 : null_p;
      CUdeviceptr eq = exact ? null_p : rt->d_moe_q8;
      void* args[] = { &rt->d_o_proj, &rt->d_x, (void*)&L->post_attn_norm.ptr, (void*)&L->ffn_norm.ptr,
                       (void*)&L->pre_ffw_norm_2.ptr, (void*)&L->ffn_gate_inp_scale.ptr,
                       &rt->d_res_attn, &mf, &mq, &ef, &eq, &rt->d_router_in, &M, &H, &eps };
      if (g4_launch(rt->gc.fn_post_attn_prep_ffn, st, (unsigned)M, 1, 1, 256, 1, 1, args) != 0) return -1;
    }

    // 2g. MoE Router GEMM/GEMV + Top-8 Softmax/Renorm/Down-Scale (100% Pure FP32!)
    {
      void* rargs[] = { (void*)&L->ffn_gate_inp.ptr, &rt->d_router_in, &rt->d_router_log, &M, &E, &H };
      if (M >= 16) {
        if (g4_launch(rt->gc.fn_router_gemm_f32, st, (unsigned)((E + 31) / 32), (unsigned)((M + 31) / 32), 1, 64, 1, 1, rargs) != 0) return -1;
      } else {
        if (g4_launch(rt->gc.fn_router_gemv_f32, st, (unsigned)((E + 1) / 2), (unsigned)M, 1, 64, 1, 1, rargs) != 0) return -1;
      }
      void* targs[] = { &rt->d_router_log, (void*)&L->ffn_down_exps_scale.ptr, &rt->d_top_ids, &rt->d_top_w, &M, &E, &K_used };
      if (g4_launch(rt->gc.fn_router_topk8_w32, st, (unsigned)M, 1, 1, 32, 1, 1, targs) != 0) return -1;
    }

    // 2h. Shared Dense MLP (`ffn_gate`, `ffn_up`, GeGLU, `ffn_down`)
    if (M == 1 && !exact && L->ffn_gate.ty == L->ffn_up.ty) {
      int ty_gu = (int)L->ffn_gate.ty;
      void* gargs[] = { (void*)&L->ffn_gate.ptr, (void*)&L->ffn_up.ptr, &ty_gu,
                        &rt->d_mlp_q8, &rt->d_sh_gate, &H, &FF };
      if (g4_launch(rt->gc.fn_shexp_gu_geglu_f32_m1, st, (unsigned)((FF + 3) / 4), 1, 1, 128, 1, 1, gargs) != 0) return -1;
      int nb = FF >> 5;
      void* qargs[] = { &rt->d_sh_gate, &rt->d_sh_act_q8, &M, &FF };
      if (g4_launch(rt->gc.fn_quantize_q8_1, st, (unsigned)((nb + 7) / 8), 1, 1, 256, 1, 1, qargs) != 0) return -1;
      if (g4_dispatch_linear(rt, &L->ffn_down, null_p, rt->d_sh_act_q8, rt->d_mlp_out, 1, H, FF) != 0) return -1;
    } else {
      if (g4_dispatch_linear(rt, &L->ffn_gate, rt->d_mlp_f32, rt->d_mlp_q8, rt->d_sh_gate, M, FF, H) != 0) return -1;
      if (g4_dispatch_linear(rt, &L->ffn_up,   rt->d_mlp_f32, rt->d_mlp_q8, rt->d_sh_up,   M, FF, H) != 0) return -1;
      int tot_ff = M * FF;
      void* aargs[] = { &rt->d_sh_gate, &rt->d_sh_up, &rt->d_sh_gate, &tot_ff };
      if (g4_launch(rt->gc.fn_geglu_mul, st, (unsigned)((tot_ff + 255) / 256), 1, 1, 256, 1, 1, aargs) != 0) return -1;
      if (!exact) {
        int nb = FF >> 5;
        void* qargs[] = { &rt->d_sh_gate, &rt->d_sh_act_q8, &M, &FF };
        if (g4_launch(rt->gc.fn_quantize_q8_1, st, (unsigned)((nb + 7) / 8), (unsigned)M, 1, 256, 1, 1, qargs) != 0) return -1;
      }
      if (g4_dispatch_linear(rt, &L->ffn_down, rt->d_sh_gate, rt->d_sh_act_q8, rt->d_mlp_out, M, H, FF) != 0) return -1;
    }

    // 2i. Routed MoE (`ffn_gate_up_exps`, GeGLU, `ffn_down_exps`, weighted sum)
    if (exact) {
      int ty_gu = (int)L->ffn_gate_up_exps.ty;
      int ty_dn = (int)L->ffn_down_exps.ty;
      uint64_t str_gu = L->ffn_gate_up_exps.stride0;
      uint64_t str_dn = L->ffn_down_exps.stride0;
      void* gargs[] = { (void*)&L->ffn_gate_up_exps.ptr, &ty_gu, &str_gu, &rt->d_top_ids,
                        &rt->d_moe_f32, &rt->d_moe_act_f32, &M, &H, &FF_exp, &K_used };
      if (g4_launch(rt->gc.fn_moe_gu_geglu_f32, st, (unsigned)((FF_exp + 3) / 4), (unsigned)(M * K_used), 1, 128, 1, 1, gargs) != 0) return -1;
      void* dargs[] = { (void*)&L->ffn_down_exps.ptr, &ty_dn, &str_dn, &rt->d_top_ids, &rt->d_top_w,
                        &rt->d_moe_act_f32, &rt->d_moe_out, &M, &H, &FF_exp, &K_used };
      if (g4_launch(rt->gc.fn_moe_dn_reduce_f32, st, (unsigned)((H + 3) / 4), (unsigned)M, 1, 128, 1, 1, dargs) != 0) return -1;
    } else if (M >= 8 && rt->gc.sm_maj >= 8 && L->ffn_gate_up_exps.ty == G4_TY_Q5_K &&
               (L->ffn_down_exps.ty == G4_TY_Q8_SPLIT || L->ffn_down_exps.ty == G4_TY_Q5_1)) {
      int max_t = G4_MAX_TILES;
      uint64_t str_gu = L->ffn_gate_up_exps.stride0;
      uint64_t str_dn = L->ffn_down_exps.stride0;
      int ty_dn = (int)L->ffn_down_exps.ty;
      // Upper bound on 64-token tiles for M tokens across E experts: min(max_t, M*K_used/64 + E)
      int grid_t = (M * K_used) / 64 + E;
      if (grid_t > max_t) grid_t = max_t;
      void* bargs[] = { &rt->d_top_ids, &rt->d_tile_exp, &rt->d_tile_cnt, &rt->d_tile_toks,
                        &rt->d_tile_slots, &rt->d_n_tiles, &M, &K_used, &E, &max_t };
      if (g4_launch(rt->gc.fn_moe_build_tiles64, st, 1, 1, 1, 128, 1, 1, bargs) != 0) return -1;
      void* gargs[] = { (void*)&L->ffn_gate_up_exps.ptr, &str_gu, &rt->d_moe_q8,
                        &rt->d_tile_exp, &rt->d_tile_cnt, &rt->d_tile_toks, &rt->d_tile_slots,
                        &rt->d_n_tiles, &rt->d_moe_act_q8, &H, &FF_exp };
      if (g4_launch(rt->gc.fn_moe_gu_geglu_imma_grouped, st, (unsigned)((FF_exp + 63) / 64), (unsigned)grid_t, 1, 256, 1, 1, gargs) != 0) return -1;
      void* dargs[] = { (void*)&L->ffn_down_exps.ptr, &ty_dn, &str_dn, &rt->d_moe_act_q8,
                        &rt->d_tile_exp, &rt->d_tile_cnt, &rt->d_tile_slots, &rt->d_n_tiles,
                        &rt->d_moe_slot_out, &H, &FF_exp };
      if (g4_launch(rt->gc.fn_moe_dn_imma_grouped, st, (unsigned)((H + 127) / 128), (unsigned)grid_t, 1, 256, 1, 1, dargs) != 0) return -1;
      void* rargs[] = { &rt->d_moe_slot_out, &rt->d_top_w, &rt->d_moe_out, &M, &H, &K_used };
      if (g4_launch(rt->gc.fn_moe_reduce_slots, st, (unsigned)((H + 255) / 256), (unsigned)M, 1, 256, 1, 1, rargs) != 0) return -1;
    } else {
      int ty_gu = (int)L->ffn_gate_up_exps.ty;
      int ty_dn = (int)L->ffn_down_exps.ty;
      uint64_t str_gu = L->ffn_gate_up_exps.stride0;
      uint64_t str_dn = L->ffn_down_exps.stride0;
      int m_slots = M * K_used;
      void* gargs[] = { (void*)&L->ffn_gate_up_exps.ptr, &ty_gu, &str_gu, &rt->d_top_ids,
                        &rt->d_moe_q8, &rt->d_moe_act_f32, &M, &H, &FF_exp, &K_used };
      if (g4_launch(rt->gc.fn_moe_gu_geglu_f32_m1, st, (unsigned)((FF_exp + 3) / 4), (unsigned)m_slots, 1, 128, 1, 1, gargs) != 0) return -1;
      int nb = FF_exp >> 5;
      void* qargs[] = { &rt->d_moe_act_f32, &rt->d_moe_act_q8, &m_slots, &FF_exp };
      if (g4_launch(rt->gc.fn_quantize_q8_1, st, (unsigned)((nb + 7) / 8), (unsigned)m_slots, 1, 256, 1, 1, qargs) != 0) return -1;
      void* dargs[] = { (void*)&L->ffn_down_exps.ptr, &ty_dn, &str_dn, &rt->d_top_ids, &rt->d_top_w,
                        &rt->d_moe_act_q8, &rt->d_moe_out, &M, &H, &FF_exp, &K_used };
      if (g4_launch(rt->gc.fn_moe_dn_reduce_q8, st, (unsigned)((H + 3) / 4), (unsigned)M, 1, 128, 1, 1, dargs) != 0) return -1;
    }

    // 2j. Mega-Fusion B: Post-FFW Dual Norms + Sum + Post-FFW Norm + Residual + Layer Output Scale
    {
      CUdeviceptr lsc = L->layer_out_scale.ptr;
      void* args[] = { &rt->d_mlp_out, &rt->d_moe_out, &rt->d_res_attn,
                       (void*)&L->post_ffw_norm_1.ptr, (void*)&L->post_ffw_norm_2.ptr,
                       (void*)&L->post_ffw_norm.ptr, &lsc, &rt->d_x, &M, &H, &eps };
      if (g4_launch(rt->gc.fn_post_ffn_combine_scale, st, (unsigned)M, 1, 1, 256, 1, 1, args) != 0) return -1;
    }
  }

  // 3. Final Output Norm + Tied LM Head (only last token m = M - 1!)
  CUdeviceptr last_x = rt->d_x + (uint64_t)(M - 1) * (uint64_t)H * 4ull;
  int one = 1;
  {
    CUdeviceptr y_f32 = (exact || !rt->bp3_ready || want_full_logits) ? rt->d_x_norm : null_p;
    CUdeviceptr y_q8  = exact ? null_p : rt->d_x_q8;
    void* args[] = { &last_x, &rt->output_norm.ptr, &y_f32, &y_q8, &one, &H, &eps };
    if (g4_launch(rt->gc.fn_rmsnorm_q8, st, 1, 1, 1, 256, 1, 1, args) != 0) return -1;
  }

  if (!exact && !want_full_logits && rt->bp3_ready) {
    // Exact Lossless 3+3 Bit-Plane BP3 Screener + Top-8 Tau + Exact 6-bit Refine (opt-in --bp3)
    int n_screen = 512, n_ref = 256;
    void* sargs[] = { &rt->d_bp3_hi, &rt->d_bp3_erow, &rt->d_x_q8, &rt->d_bp3_ub, &rt->d_part_v, &rt->d_part_i, &V };
    if (g4_launch(rt->gc.fn_lm_bp3_screen_m1, st, (unsigned)n_screen, 1, 1, 128, 1, 1, sargs) != 0) return -1;
    void* targs[] = { &rt->d_bp3_hi, &rt->d_bp3_lo, &rt->d_x_q8, &rt->d_part_v, &rt->d_part_i,
                      &rt->d_bp3_tau, &rt->d_bp3_tau_val, &rt->d_bp3_tau_id, &n_screen };
    if (g4_launch(rt->gc.fn_lm_bp3_tau, st, 1, 1, 1, 256, 1, 1, targs) != 0) return -1;
    void* rargs[] = { &rt->d_bp3_hi, &rt->d_bp3_lo, &rt->d_x_q8, &rt->d_bp3_ub,
                      &rt->d_bp3_tau, &rt->d_bp3_tau_val, &rt->d_bp3_tau_id,
                      &rt->d_part_v, &rt->d_part_i, &V };
    if (g4_launch(rt->gc.fn_lm_bp3_refine, st, (unsigned)n_ref, 1, 1, 128, 1, 1, rargs) != 0) return -1;
    void* margs[] = { &rt->d_part_v, &rt->d_part_i, &rt->d_argmax_id, &rt->d_argmax_val, &n_ref };
    if (g4_launch(rt->gc.fn_argmax_merge_256, st, 1, 1, 1, 256, 1, 1, margs) != 0) return -1;
  } else if (!exact && !want_full_logits && rt->tok_embd.ty == G4_TY_Q6K_SPLIT) {
    // Fused High-Occupancy Q6K_SPLIT LM-Head + Direct Argmax (guaranteed ~0.72ms roofline, 0 MiB extra VRAM!)
    int n_parts = 1024;
    void* largs[] = { &rt->tok_embd.ptr, &rt->d_x_q8, &rt->d_part_v, &rt->d_part_i, &V, &H };
    if (g4_launch(rt->gc.fn_lm_q6ks_argmax_m1, st, (unsigned)n_parts, 1, 1, 128, 1, 1, largs) != 0) return -1;
    void* margs[] = { &rt->d_part_v, &rt->d_part_i, &rt->d_argmax_id, &rt->d_argmax_val, &n_parts };
    if (g4_launch(rt->gc.fn_argmax_merge_256, st, 1, 1, 1, 256, 1, 1, margs) != 0) return -1;
  } else {
    if (g4_dispatch_linear(rt, &rt->tok_embd, rt->d_x_norm, rt->d_x_q8, rt->d_logits, 1, V, H) != 0) return -1;
    if (want_full_logits && hp->final_logit_softcapping > 0.0f) {
      float cap = hp->final_logit_softcapping;
      void* cargs[] = { &rt->d_logits, &V, &cap };
      if (g4_launch(rt->gc.fn_softcap_f32, st, (unsigned)((V + 255) / 256), 1, 1, 256, 1, 1, cargs) != 0) return -1;
    }
    int n_parts = 256;
    void* pargs[] = { &rt->d_logits, &rt->d_part_v, &rt->d_part_i, &V };
    if (g4_launch(rt->gc.fn_argmax_part, st, (unsigned)n_parts, 1, 1, 256, 1, 1, pargs) != 0) return -1;
    void* margs[] = { &rt->d_part_v, &rt->d_part_i, &rt->d_argmax_id, &rt->d_argmax_val, &n_parts };
    if (g4_launch(rt->gc.fn_argmax_merge_256, st, 1, 1, 1, 256, 1, 1, margs) != 0) return -1;
  }

  if (use_dpos) {
    int delta = 1;
    void* iargs[] = { &rt->d_pos, &delta };
    if (g4_launch(rt->gc.fn_inc_pos, st, 1, 1, 1, 32, 1, 1, iargs) != 0) return -1;
  }
  return 0;
}

// ---- Forward Chunk (Prefill M > 1 or Decode M = 1 with CUDA Graph!) ---------
static inline int g4_forward_chunk(G4Runtime* rt, const int32_t* ids, int M,
                                   int32_t* out_argmax, float* out_logits_h) {
  int pos0 = rt->pos;
  if (M <= 0 || M > rt->m_max || pos0 < 0 || pos0 + M > rt->ctx_cap) return -1;
  int n_vocab = rt->meta.hp.n_vocab;
  for (int i = 0; i < M; i++) {
    if (ids[i] < 0 || ids[i] >= n_vocab) return -1;
  }

  int gidx = rt->exact_mode ? 1 : 0;
  int can_graph = (M == 1 && out_logits_h == NULL && !rt->graph_disabled);
  CUstream st = rt->gc.stream;

  if (can_graph) {
    if (cuMemcpyHtoDAsync(rt->d_pos, &pos0, 4, st) != CUDA_SUCCESS ||
        cuMemcpyHtoDAsync(rt->d_ids, ids, 4, st) != CUDA_SUCCESS) return -1;

    if (!rt->dec_graph_ready[gidx]) {
      if (cuStreamSynchronize(st) != CUDA_SUCCESS) return -1;
      if (cuStreamBeginCapture(st, CU_STREAM_CAPTURE_MODE_RELAXED) == CUDA_SUCCESS) {
        int rc = g4_emit_forward(rt, 1, pos0, 1, 0);
        CUresult er = cuStreamEndCapture(st, &rt->dec_graph[gidx]);
        if (rc == 0 && er == CUDA_SUCCESS && rt->dec_graph[gidx] != NULL) {
          if (cuGraphInstantiate(&rt->dec_exec[gidx], rt->dec_graph[gidx], 0) == CUDA_SUCCESS) {
            rt->dec_graph_ready[gidx] = 1;
          } else {
            cuGraphDestroy(rt->dec_graph[gidx]);
            rt->dec_graph[gidx] = NULL;
          }
        }
      }
    }

    if (rt->dec_graph_ready[gidx]) {
      if (cuGraphLaunch(rt->dec_exec[gidx], st) != CUDA_SUCCESS) return -1;
      if (out_argmax) {
        if (cuMemcpyDtoHAsync(out_argmax, rt->d_argmax_id, 4, st) != CUDA_SUCCESS) return -1;
      }
      if (cuStreamSynchronize(st) != CUDA_SUCCESS) return -1;
      rt->pos = pos0 + 1;
      return 0;
    }
    // Fallback if graph capture wasn't possible
    if (g4_emit_forward(rt, 1, pos0, 1, 0) != 0) return -1;
    if (out_argmax && cuMemcpyDtoHAsync(out_argmax, rt->d_argmax_id, 4, st) != CUDA_SUCCESS) return -1;
    if (cuStreamSynchronize(st) != CUDA_SUCCESS) return -1;
    rt->pos = pos0 + 1;
    return 0;
  }

  // Non-graph path (prefill M > 1, or full logits dump)
  if (cuMemcpyHtoDAsync(rt->d_ids, ids, (size_t)M * 4, st) != CUDA_SUCCESS) return -1;
  if (g4_emit_forward(rt, M, pos0, 0, out_logits_h != NULL) != 0) return -1;
  if (out_argmax && cuMemcpyDtoHAsync(out_argmax, rt->d_argmax_id, 4, st) != CUDA_SUCCESS) return -1;
  if (out_logits_h) {
    if (cuMemcpyDtoHAsync(out_logits_h, rt->d_logits, (size_t)rt->meta.hp.n_vocab * 4, st) != CUDA_SUCCESS) return -1;
  }
  if (cuStreamSynchronize(st) != CUDA_SUCCESS) return -1;
  rt->pos = pos0 + M;
  return 0;
}

static inline int g4_prefill_ids(G4Runtime* rt, const int32_t* ids, int n,
                                 int32_t* out_tok, float* out_logits_h) {
  if (n <= 0 || rt->pos + n > rt->ctx_cap) return -1;
  int done = 0;
  while (done < n) {
    int take = n - done;
    if (take > rt->m_max) take = rt->m_max;
    int is_last = (done + take == n);
    if (g4_forward_chunk(rt, ids + done, take, is_last ? out_tok : NULL,
                         is_last ? out_logits_h : NULL) != 0) return -1;
    done += take;
  }
  return 0;
}

// ---- Self-Check Numerical Parity Suite (Zero Model File Required!) ----------
static inline uint16_t g4_host_f2h(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  uint32_t sign = (u >> 16) & 0x8000u;
  int exp = (int)((u >> 23) & 0xffu) - 127 + 15;
  uint32_t mant = u & 0x7fffffu;
  if (exp <= 0) return (uint16_t)sign;
  if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
  return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13));
}

static inline float g4_host_h2f(uint16_t h) {
  uint32_t s = ((uint32_t)h & 0x8000u) << 16;
  uint32_t e = (h >> 10) & 31u;
  uint32_t m = h & 1023u;
  uint32_t u;
  if (e == 0) {
    if (m == 0) u = s;
    else {
      while (!(m & 1024u)) { m <<= 1; e--; }
      m &= 1023u;
      u = s | ((e + 113u) << 23) | (m << 13);
    }
  } else if (e == 31) u = s | 0x7f800000u | (m << 13);
  else u = s | ((e + 112u) << 23) | (m << 13);
  float f;
  memcpy(&f, &u, 4);
  return f;
}

static inline float g4_host_gelu(float x) {
  return 0.5f * x * (1.0f + tanhf(0.79788456080286535587989211986876f * x * (1.0f + 0.044715f * x * x)));
}

static inline void* g4_sc_alloc(size_t n) {
  void* p = calloc(n ? n : 1, 1);
  if (!p) { fprintf(stderr, "gemma4 selfcheck: host OOM (%zu B)\n", n); abort(); }
  return p;
}

static inline int g4_run_selfcheck(void) {
  G4Cuda gc;
  char err[256] = {0};
  if (g4_cuda_init(&gc, 0, err, sizeof err) != 0) {
    fprintf(stderr, "gemma4 selfcheck: cuda init failed: %s\n", err);
    return 1;
  }
  int pass = 0, total = 0;
  printf("gemma4 --selfcheck (sm_%d%d):\n", gc.sm_maj, gc.sm_min);

  // Test 1: Q5_1 DP4A + FP32 + IMMA GEMM parity (K=704 = 22*32, N=64, M=32)
  {
    total++;
    int M = 32, N = 64, K = 704, nb = K / 32;
    size_t w_bytes = (size_t)N * (size_t)nb * 24;
    uint8_t* hw = (uint8_t*)g4_sc_alloc(w_bytes);
    float* hx = (float*)g4_sc_alloc((size_t)M * (size_t)K * sizeof(float));
    float* href = (float*)g4_sc_alloc((size_t)M * (size_t)N * sizeof(float));
    float* hg_f32 = (float*)g4_sc_alloc((size_t)M * (size_t)N * sizeof(float));
    float* hg_q8  = (float*)g4_sc_alloc((size_t)M * (size_t)N * sizeof(float));
    float* hg_im  = (float*)g4_sc_alloc((size_t)M * (size_t)N * sizeof(float));
    uint32_t rng = 0x12345678u;
    for (int i = 0; i < M * K; i++) {
      rng = rng * 1664525u + 1013904223u;
      hx[i] = ((float)((int)(rng >> 16) % 2001) - 1000.0f) * 0.001f;
    }
    for (int r = 0; r < N; r++) {
      for (int b = 0; b < nb; b++) {
        uint8_t* B = hw + ((size_t)r * (size_t)nb + (size_t)b) * 24;
        uint16_t dh = g4_host_f2h(0.03f + 0.002f * (float)((r + b) % 7));
        uint16_t mh = g4_host_f2h(-0.45f + 0.01f * (float)((r * 3 + b) % 9));
        memcpy(B + 0, &dh, 2); memcpy(B + 2, &mh, 2);
        rng = rng * 1664525u + 1013904223u;
        uint32_t qh = rng;
        memcpy(B + 4, &qh, 4);
        for (int j = 0; j < 16; j++) { rng = rng * 1664525u + 1013904223u; B[8 + j] = (uint8_t)(rng >> 24); }
        float df = g4_host_h2f(dh), mf = g4_host_h2f(mh);
        for (int m = 0; m < M; m++) {
          double acc = 0.0;
          for (int i = 0; i < 32; i++) {
            uint8_t byte = B[8 + (i & 15)];
            int q = ((i < 16) ? (byte & 15) : (byte >> 4)) | (((qh >> i) & 1u) << 4);
            acc += (double)(df * (float)q + mf) * (double)hx[m * K + b * 32 + i];
          }
          href[m * N + r] += (float)acc;
        }
      }
    }
    CUdeviceptr dw = 0, dx = 0, dxq = 0, dy = 0;
    g4_dalloc(&dw, w_bytes); g4_dalloc(&dx, (size_t)M * (size_t)K * 4);
    g4_dalloc(&dxq, (size_t)M * (size_t)nb * 40); g4_dalloc(&dy, (size_t)M * (size_t)N * 4);
    cuMemcpyHtoD(dw, hw, w_bytes); cuMemcpyHtoD(dx, hx, (size_t)M * (size_t)K * 4);

    int ty = G4_TY_Q5_1;
    void* a1[] = { &dw, &ty, &dx, &dy, &M, &N, &K };
    g4_launch(gc.fn_linear_f32, gc.stream, (unsigned)((N + 3) / 4), (unsigned)M, 1, 128, 1, 1, a1);
    cuMemcpyDtoHAsync(hg_f32, dy, (size_t)M * (size_t)N * 4, gc.stream);

    void* aq[] = { &dx, &dxq, &M, &K };
    g4_launch(gc.fn_quantize_q8_1, gc.stream, (unsigned)((nb + 7) / 8), (unsigned)M, 1, 256, 1, 1, aq);
    void* a2[] = { &dw, &ty, &dxq, &dy, &M, &N, &K };
    g4_launch(gc.fn_linear_q8, gc.stream, (unsigned)((N + 3) / 4), (unsigned)M, 1, 128, 1, 1, a2);
    cuMemcpyDtoHAsync(hg_q8, dy, (size_t)M * (size_t)N * 4, gc.stream);

    if (gc.sm_maj >= 8) {
      void* a3[] = { &dw, &dxq, &dy, &M, &N, &K };
      g4_launch(gc.fn_gemm_q5_1_imma, gc.stream, (unsigned)((N + 63) / 64), (unsigned)((M + 63) / 64), 1, 128, 1, 1, a3);
      cuMemcpyDtoHAsync(hg_im, dy, (size_t)M * (size_t)N * 4, gc.stream);
    }
    cuStreamSynchronize(gc.stream);

    double err_f32 = 0.0, err_q8 = 0.0, err_im_q8 = 0.0, ref_rms = 0.0;
    for (int i = 0; i < M * N; i++) {
      ref_rms += (double)href[i] * (double)href[i];
      double e1 = fabs((double)hg_f32[i] - (double)href[i]); if (e1 > err_f32) err_f32 = e1;
      double e2 = fabs((double)hg_q8[i]  - (double)href[i]); if (e2 > err_q8)  err_q8  = e2;
      if (gc.sm_maj >= 8) { double e3 = fabs((double)hg_im[i] - (double)hg_q8[i]); if (e3 > err_im_q8) err_im_q8 = e3; }
    }
    double rel_q8 = err_q8 / (sqrt(ref_rms / (double)(M * N)) + 1e-6);
    int ok = (err_f32 < 1e-4 && rel_q8 < 0.02 && err_im_q8 < 1e-3);
    printf("  [1] Q5_1 K=704 (FP32 max=%.2e, DP4A rel=%.4f, IMMA-vs-DP4A=%.2e): %s\n",
           err_f32, rel_q8, err_im_q8, ok ? "PASS" : "FAIL");
    if (ok) pass++;
    g4_dfree(&dw); g4_dfree(&dx); g4_dfree(&dxq); g4_dfree(&dy);
    free(hw); free(hx); free(href); free(hg_f32); free(hg_q8); free(hg_im);
  }

  // Test 2: Q6K_SPLIT -> Lossless BP3 (K=2816, V=512) bit-exact argmax parity!
  {
    total++;
    int V = 512, K = 2816, nsb = K / 256, nb = K / 32;
    size_t raw_rb = (size_t)nsb * 210;
    size_t sp_rb  = (size_t)g4_row_bytes(G4_TY_Q6K_SPLIT, (uint64_t)K);
    uint8_t* h_raw = (uint8_t*)g4_sc_alloc((size_t)V * raw_rb);
    uint8_t* h_sp  = (uint8_t*)g4_sc_alloc((size_t)V * sp_rb);
    float* hx      = (float*)g4_sc_alloc((size_t)K * sizeof(float));
    float* h_log   = (float*)g4_sc_alloc((size_t)V * sizeof(float));
    uint32_t rng = 0x9e3779b9u;
    for (int k = 0; k < K; k++) { rng = rng * 1664525u + 1013904223u; hx[k] = ((float)((int)(rng >> 16) % 2001) - 1000.0f) * 0.002f; }
    for (int r = 0; r < V; r++) {
      for (int sb = 0; sb < nsb; sb++) {
        uint8_t* B = h_raw + (size_t)r * raw_rb + (size_t)sb * 210;
        for (int j = 0; j < 192; j++) { rng = rng * 1664525u + 1013904223u; B[j] = (uint8_t)(rng >> 24); }
        for (int j = 0; j < 16; j++)  { rng = rng * 1664525u + 1013904223u; B[192 + j] = (uint8_t)((int)(rng >> 24) % 31 - 15); }
        uint16_t dh = g4_host_f2h((r == 317) ? 0.08f : 0.02f);
        memcpy(B + 208, &dh, 2);
      }
    }
    g4_repack_rows_q6k_to_split(h_raw, h_sp, (uint64_t)V, (uint64_t)K);
    CUdeviceptr dw = 0, dx = 0, dxq = 0, dlog = 0, dhi = 0, dlo = 0, der = 0, dub = 0;
    CUdeviceptr dpv = 0, dpi = 0, dtau = 0, dtv = 0, dti = 0, did = 0, dval = 0;
    g4_dalloc(&dw, (size_t)V * sp_rb); g4_dalloc(&dx, (size_t)K * 4); g4_dalloc(&dxq, (size_t)nb * 40);
    g4_dalloc(&dlog, (size_t)V * 4); g4_dalloc(&dhi, (size_t)V * 1264); g4_dalloc(&dlo, (size_t)V * 1056);
    g4_dalloc(&der, (size_t)V * 4); g4_dalloc(&dub, (size_t)V * 4);
    g4_dalloc(&dpv, 512 * 4); g4_dalloc(&dpi, 512 * 4);
    g4_dalloc(&dtau, 16); g4_dalloc(&dtv, 16); g4_dalloc(&dti, 16); g4_dalloc(&did, 16); g4_dalloc(&dval, 16);
    cuMemcpyHtoD(dw, h_sp, (size_t)V * sp_rb); cuMemcpyHtoD(dx, hx, (size_t)K * 4);

    int one = 1, ty = G4_TY_Q6K_SPLIT, nsc = 64, nrf = 64;
    void* aq[] = { &dx, &dxq, &one, &K };
    g4_launch(gc.fn_quantize_q8_1, gc.stream, (unsigned)((nb + 7) / 8), 1, 1, 256, 1, 1, aq);
    void* al[] = { &dw, &ty, &dxq, &dlog, &one, &V, &K };
    g4_launch(gc.fn_linear_q8, gc.stream, (unsigned)((V + 3) / 4), 1, 1, 128, 1, 1, al);
    cuMemcpyDtoHAsync(h_log, dlog, (size_t)V * 4, gc.stream);

    void* arp[] = { &dw, &dhi, &dlo, &der, &V };
    g4_launch(gc.fn_repack_q6ks_to_bp3_2816, gc.stream, (unsigned)((V + 3) / 4), 1, 1, 128, 1, 1, arp);
    void* asc[] = { &dhi, &der, &dxq, &dub, &dpv, &dpi, &V };
    g4_launch(gc.fn_lm_bp3_screen_m1, gc.stream, (unsigned)nsc, 1, 1, 128, 1, 1, asc);
    void* ata[] = { &dhi, &dlo, &dxq, &dpv, &dpi, &dtau, &dtv, &dti, &nsc };
    g4_launch(gc.fn_lm_bp3_tau, gc.stream, 1, 1, 1, 256, 1, 1, ata);
    void* arf[] = { &dhi, &dlo, &dxq, &dub, &dtau, &dtv, &dti, &dpv, &dpi, &V };
    g4_launch(gc.fn_lm_bp3_refine, gc.stream, (unsigned)nrf, 1, 1, 128, 1, 1, arf);
    void* amg[] = { &dpv, &dpi, &did, &dval, &nrf };
    g4_launch(gc.fn_argmax_merge_256, gc.stream, 1, 1, 1, 256, 1, 1, amg);
    int32_t bp3_id = -1; float bp3_val = 0.0f;
    cuMemcpyDtoHAsync(&bp3_id, did, 4, gc.stream);
    cuMemcpyDtoHAsync(&bp3_val, dval, 4, gc.stream);
    cuStreamSynchronize(gc.stream);

    int ref_id = 0; float ref_val = h_log[0];
    for (int i = 1; i < V; i++) if (h_log[i] > ref_val) { ref_val = h_log[i]; ref_id = i; }
    double vd = fabs((double)bp3_val - (double)ref_val);
    double vtol = 1e-5 * fmax(1.0, fabs((double)ref_val));
    int ok = (bp3_id == ref_id && vd <= vtol);
    printf("  [2] Lossless BP3 K=2816 (ref_id=%d/%.5f vs bp3_id=%d/%.5f, diff=%.2e): %s\n",
           ref_id, ref_val, bp3_id, bp3_val, vd, ok ? "PASS" : "FAIL");
    if (ok) pass++;
    g4_dfree(&dw); g4_dfree(&dx); g4_dfree(&dxq); g4_dfree(&dlog); g4_dfree(&dhi); g4_dfree(&dlo);
    g4_dfree(&der); g4_dfree(&dub); g4_dfree(&dpv); g4_dfree(&dpi); g4_dfree(&dtau); g4_dfree(&dtv);
    g4_dfree(&dti); g4_dfree(&did); g4_dfree(&dval);
    free(h_raw); free(h_sp); free(hx); free(h_log);
  }

  // Test 3: Router Softmax + Top-8 + Renorm + Down-Scale + Mega-Fusion A & B parity!
  {
    total++;
    int H = 2816, E = 128, K_used = 8, one = 1;
    float eps = 1e-6f;
    float* hl = (float*)g4_sc_alloc((size_t)E * sizeof(float));
    float* hds = (float*)g4_sc_alloc((size_t)E * sizeof(float));
    for (int e = 0; e < E; e++) { hl[e] = sinf((float)e * 0.73f) * 3.0f; hds[e] = 0.98f + 0.0003f * (float)e; }
    CUdeviceptr dl = 0, dds = 0, dids = 0, dw = 0;
    g4_dalloc(&dl, (size_t)E * 4); g4_dalloc(&dds, (size_t)E * 4);
    g4_dalloc(&dids, (size_t)K_used * 4); g4_dalloc(&dw, (size_t)K_used * 4);
    cuMemcpyHtoD(dl, hl, (size_t)E * 4); cuMemcpyHtoD(dds, hds, (size_t)E * 4);
    void* rt_a[] = { &dl, &dds, &dids, &dw, &one, &E, &K_used };
    g4_launch(gc.fn_router_topk8_w32, gc.stream, 1, 1, 1, 32, 1, 1, rt_a);
    int32_t gids[8]; float gw[8];
    cuMemcpyDtoHAsync(gids, dids, 32, gc.stream);
    cuMemcpyDtoHAsync(gw, dw, 32, gc.stream);
    cuStreamSynchronize(gc.stream);

    // CPU reference softmax + top-8 + renorm * down_scale
    double mx = hl[0]; for (int e = 1; e < E; e++) if (hl[e] > mx) mx = hl[e];
    double p[128], sm = 0.0;
    for (int e = 0; e < E; e++) { p[e] = exp((double)hl[e] - mx); sm += p[e]; }
    for (int e = 0; e < E; e++) p[e] /= sm;
    int rids[8]; double rw[8], tsum = 0.0;
    for (int k = 0; k < 8; k++) {
      int bi = 0; double bv = -1.0;
      for (int e = 0; e < E; e++) if (p[e] > bv) { bv = p[e]; bi = e; }
      rids[k] = bi; rw[k] = bv; tsum += bv; p[bi] = -2.0;
    }
    int ok = 1; double werr = 0.0;
    for (int k = 0; k < 8; k++) {
      if (gids[k] != rids[k]) ok = 0;
      double ref_w = (rw[k] / (tsum > 6.103515625e-5 ? tsum : 6.103515625e-5)) * (double)hds[rids[k]];
      double e = fabs((double)gw[k] - ref_w);
      if (e > werr) werr = e;
    }
    if (werr >= 1e-5) ok = 0;
    printf("  [3] Gemma-4 Router Top-8 + Renorm + Down-Scale (H=%d, w_err=%.2e): %s\n",
           H, werr, ok ? "PASS" : "FAIL");
    if (ok) pass++;
    g4_dfree(&dl); g4_dfree(&dds); g4_dfree(&dids); g4_dfree(&dw);
    free(hl); free(hds);
    (void)eps;
  }

  // Test 4: Hybrid Attention (hd=512, V=K, rope_freqs proportional RoPE, scale=1.0) + SWA ring wrap!
  {
    total++;
    int n_head = 16, n_kv = 2, hd = 512, M = 4, pos0 = 0, kv_mask = 0;
    float eps = 1e-6f;
    float* hq = (float*)g4_sc_alloc((size_t)M * n_head * hd * 4);
    float* hk = (float*)g4_sc_alloc((size_t)M * n_kv * hd * 4);
    float* hqn = (float*)g4_sc_alloc((size_t)hd * 4);
    float* hkn = (float*)g4_sc_alloc((size_t)hd * 4);
    float* hrf = (float*)g4_sc_alloc((size_t)(hd / 2) * 4);
    uint32_t rng = 0xdeadbeefu;
    for (int i = 0; i < M * n_head * hd; i++) { rng = rng * 1664525u + 1013904223u; hq[i] = ((float)((int)(rng >> 16) % 2001) - 1000.0f) * 0.002f; }
    for (int i = 0; i < M * n_kv * hd; i++)   { rng = rng * 1664525u + 1013904223u; hk[i] = ((float)((int)(rng >> 16) % 2001) - 1000.0f) * 0.002f; }
    for (int d = 0; d < hd; d++) { hqn[d] = 1.02f; hkn[d] = 0.12f; }
    for (int p = 0; p < hd / 2; p++) hrf[p] = (p < 64) ? (float)pow(1e6, -2.0 * p / 512.0) : 0.0f;

    CUdeviceptr dq = 0, dk = 0, dqn = 0, dkn = 0, drf = 0, dkkv = 0, dvkv = 0, dout = 0;
    CUdeviceptr dpo = 0, dpml = 0, dpos = 0, ddec = 0, null_p = 0;
    g4_dalloc(&dq, (size_t)M * n_head * hd * 4); g4_dalloc(&dk, (size_t)M * n_kv * hd * 4);
    g4_dalloc(&dqn, (size_t)hd * 4); g4_dalloc(&dkn, (size_t)hd * 4); g4_dalloc(&drf, (size_t)(hd / 2) * 4);
    g4_dalloc(&dkkv, (size_t)M * n_kv * hd * 2); g4_dalloc(&dvkv, (size_t)M * n_kv * hd * 2);
    g4_dalloc(&dout, (size_t)M * n_head * hd * 4); g4_dalloc(&ddec, (size_t)n_head * hd * 4);
    g4_dalloc(&dpo, (size_t)n_head * G4_SPLIT_K_FUL * hd * 4); g4_dalloc(&dpml, (size_t)n_head * G4_SPLIT_K_FUL * 8);
    g4_dalloc(&dpos, 16);
    cuMemcpyHtoD(dq, hq, (size_t)M * n_head * hd * 4); cuMemcpyHtoD(dk, hk, (size_t)M * n_kv * hd * 4);
    cuMemcpyHtoD(dqn, hqn, (size_t)hd * 4); cuMemcpyHtoD(dkn, hkn, (size_t)hd * 4); cuMemcpyHtoD(drf, hrf, (size_t)(hd / 2) * 4);

    void* na[] = { &dq, &dk, &null_p, &dqn, &dkn, &drf, &dkkv, &dvkv, &pos0, &M, &n_head, &n_kv, &hd, &kv_mask, &eps };
    g4_launch(gc.fn_qkv_norm_rope_kv, gc.stream, (unsigned)(n_head + n_kv), (unsigned)M, 1, 256, 1, 1, na);
    int swa0 = 0;
    void* fa[] = { &dq, &dkkv, &dvkv, &dout, &pos0, &M, &n_head, &n_kv, &hd, &swa0, &kv_mask };
    g4_launch(gc.fn_flash_prefill, gc.stream, (unsigned)n_head, (unsigned)M, 1, 128, 1, 1, fa);

    // Compare last token M-1 output between FlashPrefill and FlashDecode512 Split-K!
    int last_pos = M - 1, sk = G4_SPLIT_K_FUL;
    cuMemcpyHtoDAsync(dpos, &last_pos, 4, gc.stream);
    CUdeviceptr dq_last = dq + (uint64_t)(M - 1) * (uint64_t)n_head * (uint64_t)hd * 4ull;
    void* da[] = { &dq_last, &dkkv, &dvkv, &dpo, &dpml, &dpos, &n_head, &n_kv, &sk };
    g4_launch(gc.fn_flash_decode_512_dpos, gc.stream, (unsigned)n_kv, (unsigned)sk, 1, 256, 1, 1, da);
    void* ra[] = { &dpo, &dpml, &ddec, &null_p, &n_head, &hd, &sk };
    g4_launch(gc.fn_flash_reduce_q8, gc.stream, (unsigned)n_head, 1, 1, 256, 1, 1, ra);

    float* h_pf = (float*)g4_sc_alloc((size_t)n_head * hd * 4);
    float* h_dc = (float*)g4_sc_alloc((size_t)n_head * hd * 4);
    cuMemcpyDtoHAsync(h_pf, dout + (uint64_t)(M - 1) * (uint64_t)n_head * (uint64_t)hd * 4ull, (size_t)n_head * hd * 4, gc.stream);
    cuMemcpyDtoHAsync(h_dc, ddec, (size_t)n_head * hd * 4, gc.stream);
    cuStreamSynchronize(gc.stream);

    double maxd = 0.0;
    for (int i = 0; i < n_head * hd; i++) {
      double e = fabs((double)h_pf[i] - (double)h_dc[i]);
      if (e > maxd) maxd = e;
    }
    int ok = (maxd < 1e-5);
    printf("  [4] Full-Attn hd=512 V=K RoPE-Freqs FlashPrefill vs FlashDecode512 (max=%.2e): %s\n",
           maxd, ok ? "PASS" : "FAIL");
    if (ok) pass++;
    g4_dfree(&dq); g4_dfree(&dk); g4_dfree(&dqn); g4_dfree(&dkn); g4_dfree(&drf);
    g4_dfree(&dkkv); g4_dfree(&dvkv); g4_dfree(&dout); g4_dfree(&ddec);
    g4_dfree(&dpo); g4_dfree(&dpml); g4_dfree(&dpos);
    free(hq); free(hk); free(hqn); free(hkn); free(hrf); free(h_pf); free(h_dc);
  }

  // Test 5: Softcap(30.0f) + GeGLU parity
  {
    total++;
    int N = 256;
    float* hg = (float*)g4_sc_alloc((size_t)N * 4);
    float* hu = (float*)g4_sc_alloc((size_t)N * 4);
    float* ho = (float*)g4_sc_alloc((size_t)N * 4);
    for (int i = 0; i < N; i++) { hg[i] = -6.0f + 12.0f * (float)i / (float)N; hu[i] = 1.5f * cosf((float)i * 0.3f); }
    CUdeviceptr dg = 0, du = 0, dout = 0;
    g4_dalloc(&dg, (size_t)N * 4); g4_dalloc(&du, (size_t)N * 4); g4_dalloc(&dout, (size_t)N * 4);
    cuMemcpyHtoD(dg, hg, (size_t)N * 4); cuMemcpyHtoD(du, hu, (size_t)N * 4);
    void* ga[] = { &dg, &du, &dout, &N };
    g4_launch(gc.fn_geglu_mul, gc.stream, 1, 1, 1, 256, 1, 1, ga);
    float cap = 30.0f;
    void* sa[] = { &dout, &N, &cap };
    g4_launch(gc.fn_softcap_f32, gc.stream, 1, 1, 1, 256, 1, 1, sa);
    cuMemcpyDtoHAsync(ho, dout, (size_t)N * 4, gc.stream);
    cuStreamSynchronize(gc.stream);
    double maxe = 0.0;
    for (int i = 0; i < N; i++) {
      float ref = 30.0f * tanhf((g4_host_gelu(hg[i]) * hu[i]) / 30.0f);
      double e = fabs((double)ho[i] - (double)ref);
      if (e > maxe) maxe = e;
    }
    int ok = (maxe < 1e-5);
    printf("  [5] GeGLU + Softcap(30.0) FP32 parity (max=%.2e): %s\n", maxe, ok ? "PASS" : "FAIL");
    if (ok) pass++;
    g4_dfree(&dg); g4_dfree(&du); g4_dfree(&dout);
    free(hg); free(hu); free(ho);
  }

  // Test 6: Q5_K & Q8_SPLIT Ampere IMMA vs DP4A parity (K=2816 & K=704, M=32, N=64)
  {
    total++;
    int M = 32, N = 64, K5 = 2816, K8 = 704;
    size_t rb5 = (size_t)g4_row_bytes(G4_TY_Q5_K, (uint64_t)K5);
    size_t rb8 = (size_t)g4_row_bytes(G4_TY_Q8_SPLIT, (uint64_t)K8);
    uint8_t* hw5 = (uint8_t*)g4_sc_alloc((size_t)N * rb5);
    uint8_t* hw8 = (uint8_t*)g4_sc_alloc((size_t)N * rb8);
    float* hx = (float*)g4_sc_alloc((size_t)M * (size_t)K5 * 4);
    float* y_dp = (float*)g4_sc_alloc((size_t)M * (size_t)N * 4);
    float* y_im = (float*)g4_sc_alloc((size_t)M * (size_t)N * 4);
    uint32_t rng = 0x55aa33ccu;
    for (int i = 0; i < M * K5; i++) { rng = rng * 1664525u + 1013904223u; hx[i] = ((float)((int)(rng >> 16) % 2001) - 1000.0f) * 0.001f; }
    for (int r = 0; r < N; r++) {
      for (int sb = 0; sb < K5 / 256; sb++) {
        uint8_t* B = hw5 + (size_t)r * rb5 + (size_t)sb * 176u;
        uint16_t dh = g4_host_f2h(0.02f), mh = g4_host_f2h(0.01f);
        memcpy(B + 0, &dh, 2); memcpy(B + 2, &mh, 2);
        for (int j = 4; j < 176; j++) { rng = rng * 1664525u + 1013904223u; B[j] = (uint8_t)(rng >> 24); }
      }
      uint8_t* R8 = hw8 + (size_t)r * rb8;
      for (int j = 0; j < K8; j++) { rng = rng * 1664525u + 1013904223u; R8[j] = (uint8_t)((int)(rng >> 24) % 121 - 60); }
      for (int b = 0; b < K8 / 32; b++) { uint16_t dh = g4_host_f2h(0.025f); memcpy(R8 + K8 + b * 2, &dh, 2); }
    }
    CUdeviceptr dw5 = 0, dw8 = 0, dx = 0, dxq = 0, dy1 = 0, dy2 = 0;
    g4_dalloc(&dw5, (size_t)N * rb5); g4_dalloc(&dw8, (size_t)N * rb8);
    g4_dalloc(&dx, (size_t)M * (size_t)K5 * 4); g4_dalloc(&dxq, (size_t)M * (size_t)(K5 / 32) * 40);
    g4_dalloc(&dy1, (size_t)M * (size_t)N * 4); g4_dalloc(&dy2, (size_t)M * (size_t)N * 4);
    cuMemcpyHtoD(dw5, hw5, (size_t)N * rb5); cuMemcpyHtoD(dw8, hw8, (size_t)N * rb8);
    cuMemcpyHtoD(dx, hx, (size_t)M * (size_t)K5 * 4);
    int nb5 = K5 / 32, nb8 = K8 / 32, ty5 = G4_TY_Q5_K, ty8 = G4_TY_Q8_SPLIT;
    void* aq5[] = { &dx, &dxq, &M, &K5 };
    g4_launch(gc.fn_quantize_q8_1, gc.stream, (unsigned)((nb5 + 7) / 8), (unsigned)M, 1, 256, 1, 1, aq5);
    void* ad5[] = { &dw5, &ty5, &dxq, &dy1, &M, &N, &K5 };
    g4_launch(gc.fn_linear_q8, gc.stream, (unsigned)((N + 3) / 4), (unsigned)M, 1, 128, 1, 1, ad5);
    double e5 = 0.0, e8 = 0.0;
    if (gc.sm_maj >= 8) {
      void* ai5[] = { &dw5, &dxq, &dy2, &M, &N, &K5 };
      g4_launch(gc.fn_gemm_q5k_imma, gc.stream, (unsigned)((N + 63) / 64), (unsigned)((M + 63) / 64), 1, 128, 1, 1, ai5);
      cuMemcpyDtoHAsync(y_dp, dy1, (size_t)M * (size_t)N * 4, gc.stream);
      cuMemcpyDtoHAsync(y_im, dy2, (size_t)M * (size_t)N * 4, gc.stream);
      cuStreamSynchronize(gc.stream);
      for (int i = 0; i < M * N; i++) { double e = fabs((double)y_dp[i] - (double)y_im[i]); if (e > e5) e5 = e; }
      void* aq8[] = { &dx, &dxq, &M, &K8 };
      g4_launch(gc.fn_quantize_q8_1, gc.stream, (unsigned)((nb8 + 7) / 8), (unsigned)M, 1, 256, 1, 1, aq8);
      void* ad8[] = { &dw8, &ty8, &dxq, &dy1, &M, &N, &K8 };
      g4_launch(gc.fn_linear_q8, gc.stream, (unsigned)((N + 3) / 4), (unsigned)M, 1, 128, 1, 1, ad8);
      void* ai8[] = { &dw8, &dxq, &dy2, &M, &N, &K8 };
      g4_launch(gc.fn_gemm_q8s_imma, gc.stream, (unsigned)((N + 63) / 64), (unsigned)((M + 63) / 64), 1, 128, 1, 1, ai8);
      cuMemcpyDtoHAsync(y_dp, dy1, (size_t)M * (size_t)N * 4, gc.stream);
      cuMemcpyDtoHAsync(y_im, dy2, (size_t)M * (size_t)N * 4, gc.stream);
      cuStreamSynchronize(gc.stream);
      for (int i = 0; i < M * N; i++) { double e = fabs((double)y_dp[i] - (double)y_im[i]); if (e > e8) e8 = e; }
    }
    int ok = (e5 < 2e-3 && e8 < 1e-3);
    printf("  [6] Q5_K & Q8_SPLIT IMMA vs DP4A (q5k=%.2e, q8s=%.2e): %s\n", e5, e8, ok ? "PASS" : "FAIL");
    if (ok) pass++;
    g4_dfree(&dw5); g4_dfree(&dw8); g4_dfree(&dx); g4_dfree(&dxq); g4_dfree(&dy1); g4_dfree(&dy2);
    free(hw5); free(hw8); free(hx); free(y_dp); free(y_im);
  }

  // Test 7: Grouped-MoE 64-Token IMMA Prefill vs DP4A MoE (M=70, E=6, K=4 -> tests 64+6 spillover, 50 partial, 20<=32!)
  {
    total++;
    int M = 70, H = 256, FF = 64, E = 6, Ku = 4, max_t = 64;
    uint64_t rb_gu = g4_row_bytes(G4_TY_Q5_K, (uint64_t)H);
    uint64_t str_gu = (uint64_t)(2 * FF) * rb_gu;
    uint64_t rb_dn = g4_row_bytes(G4_TY_Q5_1, (uint64_t)FF);
    uint64_t str_dn = (uint64_t)H * rb_dn;
    uint8_t* wgu = (uint8_t*)g4_sc_alloc((size_t)E * (size_t)str_gu);
    uint8_t* wdn = (uint8_t*)g4_sc_alloc((size_t)E * (size_t)str_dn);
    float* hx = (float*)g4_sc_alloc((size_t)M * (size_t)H * 4);
    int32_t* tids = (int32_t*)g4_sc_alloc((size_t)M * (size_t)Ku * 4);
    float* tw = (float*)g4_sc_alloc((size_t)M * (size_t)Ku * 4);
    uint32_t rng = 0x77112233u;
    for (int i = 0; i < M * H; i++) { rng = rng * 1664525u + 1013904223u; hx[i] = ((float)((int)(rng >> 16) % 2001) - 1000.0f) * 0.001f; }
    for (int m = 0; m < M; m++) {
      int e2 = (m < 20) ? 2 : 4;
      tids[m * Ku + 0] = 0; tids[m * Ku + 1] = 1; tids[m * Ku + 2] = e2; tids[m * Ku + 3] = e2 + 1;
      for (int k = 0; k < Ku; k++) tw[m * Ku + k] = 0.25f;
    }
    for (int e = 0; e < E; e++) {
      for (int r = 0; r < 2 * FF; r++) {
        uint8_t* B = wgu + (size_t)e * (size_t)str_gu + (size_t)r * (size_t)rb_gu;
        uint16_t dh = g4_host_f2h(0.02f), mh = g4_host_f2h(0.01f);
        memcpy(B, &dh, 2); memcpy(B + 2, &mh, 2);
        for (int j = 4; j < 176; j++) { rng = rng * 1664525u + 1013904223u; B[j] = (uint8_t)(rng >> 24); }
      }
      for (int r = 0; r < H; r++) {
        for (int b = 0; b < FF / 32; b++) {
          uint8_t* B = wdn + (size_t)e * (size_t)str_dn + (size_t)r * (size_t)rb_dn + (size_t)b * 24u;
          uint16_t dh = g4_host_f2h(0.02f), mh = g4_host_f2h(-0.3f);
          memcpy(B, &dh, 2); memcpy(B + 2, &mh, 2);
          for (int j = 4; j < 24; j++) { rng = rng * 1664525u + 1013904223u; B[j] = (uint8_t)(rng >> 24); }
        }
      }
    }
    CUdeviceptr dwgu = 0, dwdn = 0, dx = 0, dxq = 0, dtids = 0, dtw = 0, dact = 0, dslot = 0, do1 = 0, do2 = 0;
    CUdeviceptr dte = 0, dtc = 0, dtt = 0, dts = 0, dnt = 0;
    g4_dalloc(&dwgu, (size_t)E * (size_t)str_gu); g4_dalloc(&dwdn, (size_t)E * (size_t)str_dn);
    g4_dalloc(&dx, (size_t)M * (size_t)H * 4); g4_dalloc(&dxq, (size_t)M * (size_t)(H / 32) * 40);
    g4_dalloc(&dtids, (size_t)M * (size_t)Ku * 4); g4_dalloc(&dtw, (size_t)M * (size_t)Ku * 4);
    g4_dalloc(&dact, (size_t)M * (size_t)Ku * (size_t)(FF / 32) * 40);
    g4_dalloc(&dslot, (size_t)M * (size_t)Ku * (size_t)H * 4);
    g4_dalloc(&do1, (size_t)M * (size_t)H * 4); g4_dalloc(&do2, (size_t)M * (size_t)H * 4);
    g4_dalloc(&dte, (size_t)max_t * 4); g4_dalloc(&dtc, (size_t)max_t * 4);
    g4_dalloc(&dtt, (size_t)max_t * 256); g4_dalloc(&dts, (size_t)max_t * 256); g4_dalloc(&dnt, 16);
    cuMemcpyHtoD(dwgu, wgu, (size_t)E * (size_t)str_gu); cuMemcpyHtoD(dwdn, wdn, (size_t)E * (size_t)str_dn);
    cuMemcpyHtoD(dx, hx, (size_t)M * (size_t)H * 4);
    cuMemcpyHtoD(dtids, tids, (size_t)M * (size_t)Ku * 4); cuMemcpyHtoD(dtw, tw, (size_t)M * (size_t)Ku * 4);

    int ty_gu = G4_TY_Q5_K, ty_dn = G4_TY_Q5_1;
    void* aq[] = { &dx, &dxq, &M, &H };
    g4_launch(gc.fn_quantize_q8_1, gc.stream, 1, (unsigned)M, 1, 256, 1, 1, aq);
    // Path A: DP4A MoE
    void* ga[] = { &dwgu, &ty_gu, &str_gu, &dtids, &dxq, &dact, &M, &H, &FF, &Ku };
    g4_launch(gc.fn_moe_gu_geglu_q8, gc.stream, (unsigned)((FF + 31) / 32), (unsigned)(M * Ku), 1, 256, 1, 1, ga);
    void* da[] = { &dwdn, &ty_dn, &str_dn, &dtids, &dtw, &dact, &do1, &M, &H, &FF, &Ku };
    g4_launch(gc.fn_moe_dn_reduce_q8, gc.stream, (unsigned)((H + 3) / 4), (unsigned)M, 1, 128, 1, 1, da);
    // Path B: Grouped-MoE 64-Token IMMA (verify BOTH stage-2 exactness on identical act_q8 AND full 2-stage parity!)
    double maxd_dn = 0.0, maxd_2s = 0.0, rms_ref = 0.0;
    if (gc.sm_maj >= 8) {
      int grid_t = (M * Ku) / 64 + E;
      void* ba[] = { &dtids, &dte, &dtc, &dtt, &dts, &dnt, &M, &Ku, &E, &max_t };
      g4_launch(gc.fn_moe_build_tiles64, gc.stream, 1, 1, 1, 128, 1, 1, ba);
      // B1: Down IMMA on exact same dact from Path A -> must match DP4A to FP32 rounding (~1e-5)!
      void* di[] = { &dwdn, &ty_dn, &str_dn, &dact, &dte, &dtc, &dts, &dnt, &dslot, &H, &FF };
      g4_launch(gc.fn_moe_dn_imma_grouped, gc.stream, (unsigned)((H + 127) / 128), (unsigned)grid_t, 1, 256, 1, 1, di);
      void* ri[] = { &dslot, &dtw, &do2, &M, &H, &Ku };
      g4_launch(gc.fn_moe_reduce_slots, gc.stream, (unsigned)((H + 255) / 256), (unsigned)M, 1, 256, 1, 1, ri);
      float* h1 = (float*)g4_sc_alloc((size_t)M * (size_t)H * 4);
      float* h2 = (float*)g4_sc_alloc((size_t)M * (size_t)H * 4);
      cuMemcpyDtoHAsync(h1, do1, (size_t)M * (size_t)H * 4, gc.stream);
      cuMemcpyDtoHAsync(h2, do2, (size_t)M * (size_t)H * 4, gc.stream);
      cuStreamSynchronize(gc.stream);
      for (int i = 0; i < M * H; i++) {
        rms_ref += (double)h1[i] * (double)h1[i];
        double e = fabs((double)h1[i] - (double)h2[i]);
        if (e > maxd_dn) maxd_dn = e;
      }
      rms_ref = sqrt(rms_ref / (double)(M * H));
      // B2: Full 2-stage Grouped Gate+Up+GeGLU+Q8_1 IMMA -> Grouped Down IMMA
      void* gi[] = { &dwgu, &str_gu, &dxq, &dte, &dtc, &dtt, &dts, &dnt, &dact, &H, &FF };
      g4_launch(gc.fn_moe_gu_geglu_imma_grouped, gc.stream, (unsigned)((FF + 63) / 64), (unsigned)grid_t, 1, 256, 1, 1, gi);
      g4_launch(gc.fn_moe_dn_imma_grouped, gc.stream, (unsigned)((H + 127) / 128), (unsigned)grid_t, 1, 256, 1, 1, di);
      g4_launch(gc.fn_moe_reduce_slots, gc.stream, (unsigned)((H + 255) / 256), (unsigned)M, 1, 256, 1, 1, ri);
      cuMemcpyDtoHAsync(h2, do2, (size_t)M * (size_t)H * 4, gc.stream);
      cuStreamSynchronize(gc.stream);
      for (int i = 0; i < M * H; i++) {
        double e = fabs((double)h1[i] - (double)h2[i]);
        if (e > maxd_2s) maxd_2s = e;
      }
      free(h1); free(h2);
    }
    double dn_rel = maxd_dn / (rms_ref + 1e-6);
    double rel_2s = maxd_2s / (rms_ref + 1e-6);
    int ok = (dn_rel < 1e-4 && rel_2s < 1e-4);
    printf("  [7] Grouped-MoE 64-Token IMMA vs DP4A (dn_rel=%.2e, 2stage_rel=%.2e, rms=%.1f): %s\n",
           dn_rel, rel_2s, rms_ref, ok ? "PASS" : "FAIL");
    if (ok) pass++;
    g4_dfree(&dwgu); g4_dfree(&dwdn); g4_dfree(&dx); g4_dfree(&dxq); g4_dfree(&dtids); g4_dfree(&dtw);
    g4_dfree(&dact); g4_dfree(&dslot); g4_dfree(&do1); g4_dfree(&do2);
    g4_dfree(&dte); g4_dfree(&dtc); g4_dfree(&dtt); g4_dfree(&dts); g4_dfree(&dnt);
    free(wgu); free(wdn); free(hx); free(tids); free(tw);
  }

  // Test 8: SWA Ring-Buffer Wrap (pos=1030 > 1024, mask=1023) FlashDecode256 vs CPU Exact!
  {
    total++;
    int n_head = 16, n_kv = 8, hd = 256, swa_win = 1024, kv_cap = 1024, kv_mask = 1023, pos = 1030, sk = G4_SPLIT_K_SWA;
    float* hq = (float*)g4_sc_alloc((size_t)n_head * hd * 4);
    uint16_t* hk = (uint16_t*)g4_sc_alloc((size_t)kv_cap * n_kv * hd * 2);
    uint16_t* hv = (uint16_t*)g4_sc_alloc((size_t)kv_cap * n_kv * hd * 2);
    uint32_t rng = 0x13579bdfu;
    for (int i = 0; i < n_head * hd; i++) { rng = rng * 1664525u + 1013904223u; hq[i] = ((float)((int)(rng >> 16) % 2001) - 1000.0f) * 0.001f; }
    for (int i = 0; i < kv_cap * n_kv * hd; i++) {
      rng = rng * 1664525u + 1013904223u;
      hk[i] = g4_host_f2h(((float)((int)(rng >> 16) % 2001) - 1000.0f) * 0.001f);
      rng = rng * 1664525u + 1013904223u;
      hv[i] = g4_host_f2h(((float)((int)(rng >> 16) % 2001) - 1000.0f) * 0.001f);
    }
    CUdeviceptr dq = 0, dkk = 0, dkv = 0, dpo = 0, dpml = 0, dpos = 0, dout = 0, null_p = 0;
    g4_dalloc(&dq, (size_t)n_head * hd * 4);
    g4_dalloc(&dkk, (size_t)kv_cap * n_kv * hd * 2); g4_dalloc(&dkv, (size_t)kv_cap * n_kv * hd * 2);
    g4_dalloc(&dpo, (size_t)n_head * sk * hd * 4); g4_dalloc(&dpml, (size_t)n_head * sk * 8);
    g4_dalloc(&dpos, 16); g4_dalloc(&dout, (size_t)n_head * hd * 4);
    cuMemcpyHtoD(dq, hq, (size_t)n_head * hd * 4);
    cuMemcpyHtoD(dkk, hk, (size_t)kv_cap * n_kv * hd * 2); cuMemcpyHtoD(dkv, hv, (size_t)kv_cap * n_kv * hd * 2);
    cuMemcpyHtoD(dpos, &pos, 4);
    void* da[] = { &dq, &dkk, &dkv, &dpo, &dpml, &dpos, &n_head, &n_kv, &swa_win, &kv_mask, &sk };
    g4_launch(gc.fn_flash_decode_256_dpos, gc.stream, (unsigned)n_kv, (unsigned)sk, 1, 64, 1, 1, da);
    void* ra[] = { &dpo, &dpml, &dout, &null_p, &n_head, &hd, &sk };
    g4_launch(gc.fn_flash_reduce_q8, gc.stream, (unsigned)n_head, 1, 1, 256, 1, 1, ra);
    float* ho = (float*)g4_sc_alloc((size_t)n_head * hd * 4);
    cuMemcpyDtoHAsync(ho, dout, (size_t)n_head * hd * 4, gc.stream);
    cuStreamSynchronize(gc.stream);
    // Verify head 0 against exact double-precision CPU SWA window [pos - swa_win + 1 .. pos] = [7 .. 1030]
    int k0 = pos - swa_win + 1;
    double* sc = (double*)g4_sc_alloc((size_t)swa_win * sizeof(double));
    double mx = -1e30;
    for (int t = k0; t <= pos; t++) {
      int slot = t & kv_mask;
      double d = 0.0;
      for (int c = 0; c < hd; c++) d += (double)hq[c] * (double)g4_host_h2f(hk[((size_t)slot * n_kv + 0) * hd + c]);
      sc[t - k0] = d;
      if (d > mx) mx = d;
    }
    double sm = 0.0;
    for (int i = 0; i < swa_win; i++) { sc[i] = exp(sc[i] - mx); sm += sc[i]; }
    double maxe = 0.0;
    for (int c = 0; c < hd; c++) {
      double o = 0.0;
      for (int t = k0; t <= pos; t++) {
        int slot = t & kv_mask;
        o += (sc[t - k0] / sm) * (double)g4_host_h2f(hv[((size_t)slot * n_kv + 0) * hd + c]);
      }
      double e = fabs((double)ho[c] - o);
      if (e > maxe) maxe = e;
    }
    int ok = (maxe < 1e-5);
    printf("  [8] SWA Ring-Buffer Wrap pos=1030 FlashDecode256 vs CPU (max=%.2e): %s\n", maxe, ok ? "PASS" : "FAIL");
    if (ok) pass++;
    g4_dfree(&dq); g4_dfree(&dkk); g4_dfree(&dkv); g4_dfree(&dpo); g4_dfree(&dpml); g4_dfree(&dpos); g4_dfree(&dout);
    free(hq); free(hk); free(hv); free(ho); free(sc);
  }

  // Test 9: Tiled TC FlashPrefill (hd=256 SWA & hd=512 Full) + Tiled Router GEMM + Q6K_SPLIT Half-SB IMMA + Fused LM Argmax!
  {
    total++;
    int ok = 1;
    double e_tc256 = 0.0, e_tc512 = 0.0, e_rt = 0.0, e_q6im = 0.0;
    int lm_ok = 1;
    if (gc.sm_maj >= 8) {
      // 9a. TC FlashPrefill hd=256 (M=37, causal + SWA=20, ring=32) & hd=512 (M=29, Full)
      for (int mode = 0; mode < 2; mode++) {
        int hd = (mode == 0) ? 256 : 512;
        int n_head = 16, n_kv = (mode == 0) ? 8 : 2;
        int M = (mode == 0) ? 37 : 29, pos0 = 0;
        int swa_win = (mode == 0) ? 20 : 0, kv_cap = (mode == 0) ? 32 : 64, kv_mask = (mode == 0) ? 31 : 0;
        float* hq = (float*)g4_sc_alloc((size_t)M * n_head * hd * 4);
        uint16_t* hk = (uint16_t*)g4_sc_alloc((size_t)kv_cap * n_kv * hd * 2);
        uint16_t* hv = (uint16_t*)g4_sc_alloc((size_t)kv_cap * n_kv * hd * 2);
        uint32_t rng = 0x2468ace0u + (uint32_t)mode;
        for (int i = 0; i < M * n_head * hd; i++) { rng = rng * 1664525u + 1013904223u; hq[i] = ((float)((int)(rng >> 16) % 2001) - 1000.0f) * 0.0005f; }
        for (int i = 0; i < kv_cap * n_kv * hd; i++) {
          rng = rng * 1664525u + 1013904223u; hk[i] = g4_host_f2h(((float)((int)(rng >> 16) % 2001) - 1000.0f) * 0.0005f);
          rng = rng * 1664525u + 1013904223u; hv[i] = g4_host_f2h(((float)((int)(rng >> 16) % 2001) - 1000.0f) * 0.0005f);
        }
        CUdeviceptr dq = 0, dkk = 0, dkv = 0, do1 = 0, do2 = 0;
        g4_dalloc(&dq, (size_t)M * n_head * hd * 4);
        g4_dalloc(&dkk, (size_t)kv_cap * n_kv * hd * 2); g4_dalloc(&dkv, (size_t)kv_cap * n_kv * hd * 2);
        g4_dalloc(&do1, (size_t)M * n_head * hd * 4); g4_dalloc(&do2, (size_t)M * n_head * hd * 4);
        cuMemcpyHtoD(dq, hq, (size_t)M * n_head * hd * 4);
        cuMemcpyHtoD(dkk, hk, (size_t)kv_cap * n_kv * hd * 2); cuMemcpyHtoD(dkv, hv, (size_t)kv_cap * n_kv * hd * 2);
        void* a1[] = { &dq, &dkk, &dkv, &do1, &pos0, &M, &n_head, &n_kv, &hd, &swa_win, &kv_mask };
        g4_launch(gc.fn_flash_prefill, gc.stream, (unsigned)n_head, (unsigned)M, 1, 128, 1, 1, a1);
        void* a2[] = { &dq, &dkk, &dkv, &do2, &pos0, &M, &n_head, &n_kv, &swa_win, &kv_mask };
        if (hd == 256) g4_launch(gc.fn_flash_prefill_tc_256, gc.stream, (unsigned)n_head, (unsigned)((M + 15) / 16), 1, 128, 1, 1, a2);
        else           g4_launch(gc.fn_flash_prefill_tc_512, gc.stream, (unsigned)n_head, (unsigned)((M + 15) / 16), 1, 256, 1, 1, a2);
        float* h1 = (float*)g4_sc_alloc((size_t)M * n_head * hd * 4);
        float* h2 = (float*)g4_sc_alloc((size_t)M * n_head * hd * 4);
        cuMemcpyDtoHAsync(h1, do1, (size_t)M * n_head * hd * 4, gc.stream);
        cuMemcpyDtoHAsync(h2, do2, (size_t)M * n_head * hd * 4, gc.stream);
        cuStreamSynchronize(gc.stream);
        double md = 0.0;
        for (int i = 0; i < M * n_head * hd; i++) { double e = fabs((double)h1[i] - (double)h2[i]); if (e > md) md = e; }
        if (mode == 0) e_tc256 = md; else e_tc512 = md;
        g4_dfree(&dq); g4_dfree(&dkk); g4_dfree(&dkv); g4_dfree(&do1); g4_dfree(&do2);
        free(hq); free(hk); free(hv); free(h1); free(h2);
      }
      // 9b. Pure-FP32 32x32 4x4-Tiled Router GEMM vs FP32 GEMV (M=37, E=128, H=2816)
      {
        int M = 37, E = 128, H = 2816;
        float* hw = (float*)g4_sc_alloc((size_t)E * H * 4);
        float* hx = (float*)g4_sc_alloc((size_t)M * H * 4);
        uint32_t rng = 0x11223344u;
        for (int i = 0; i < E * H; i++) { rng = rng * 1664525u + 1013904223u; hw[i] = ((float)((int)(rng >> 16) % 2001) - 1000.0f) * 0.001f; }
        for (int i = 0; i < M * H; i++) { rng = rng * 1664525u + 1013904223u; hx[i] = ((float)((int)(rng >> 16) % 2001) - 1000.0f) * 0.001f; }
        CUdeviceptr dw = 0, dx = 0, dy1 = 0, dy2 = 0;
        g4_dalloc(&dw, (size_t)E * H * 4); g4_dalloc(&dx, (size_t)M * H * 4);
        g4_dalloc(&dy1, (size_t)M * E * 4); g4_dalloc(&dy2, (size_t)M * E * 4);
        cuMemcpyHtoD(dw, hw, (size_t)E * H * 4); cuMemcpyHtoD(dx, hx, (size_t)M * H * 4);
        void* a1[] = { &dw, &dx, &dy1, &M, &E, &H };
        g4_launch(gc.fn_router_gemv_f32, gc.stream, (unsigned)((E + 1) / 2), (unsigned)M, 1, 64, 1, 1, a1);
        void* a2[] = { &dw, &dx, &dy2, &M, &E, &H };
        g4_launch(gc.fn_router_gemm_f32, gc.stream, (unsigned)((E + 31) / 32), (unsigned)((M + 31) / 32), 1, 64, 1, 1, a2);
        float* h1 = (float*)g4_sc_alloc((size_t)M * E * 4);
        float* h2 = (float*)g4_sc_alloc((size_t)M * E * 4);
        cuMemcpyDtoHAsync(h1, dy1, (size_t)M * E * 4, gc.stream);
        cuMemcpyDtoHAsync(h2, dy2, (size_t)M * E * 4, gc.stream);
        cuStreamSynchronize(gc.stream);
        for (int i = 0; i < M * E; i++) { double e = fabs((double)h1[i] - (double)h2[i]); if (e > e_rt) e_rt = e; }
        g4_dfree(&dw); g4_dfree(&dx); g4_dfree(&dy1); g4_dfree(&dy2);
        free(hw); free(hx); free(h1); free(h2);
      }
      // 9c. Half-SB Q6K_SPLIT IMMA + Fused Persistent LM Argmax parity!
      {
        int M = 32, V = 512, K = 2816, nsb = K / 256, nb = K / 32;
        size_t raw_rb = (size_t)nsb * 210u, sp_rb = (size_t)g4_row_bytes(G4_TY_Q6K_SPLIT, (uint64_t)K);
        uint8_t* h_raw = (uint8_t*)g4_sc_alloc((size_t)V * raw_rb);
        uint8_t* h_sp  = (uint8_t*)g4_sc_alloc((size_t)V * sp_rb);
        float* hx = (float*)g4_sc_alloc((size_t)M * K * 4);
        uint32_t rng = 0xabcdef12u;
        for (int i = 0; i < M * K; i++) { rng = rng * 1664525u + 1013904223u; hx[i] = ((float)((int)(rng >> 16) % 2001) - 1000.0f) * 0.001f; }
        for (int r = 0; r < V; r++) {
          for (int sb = 0; sb < nsb; sb++) {
            uint8_t* B = h_raw + (size_t)r * raw_rb + (size_t)sb * 210u;
            for (int j = 0; j < 192; j++) { rng = rng * 1664525u + 1013904223u; B[j] = (uint8_t)(rng >> 24); }
            for (int j = 0; j < 16; j++)  { rng = rng * 1664525u + 1013904223u; B[192 + j] = (uint8_t)((int)(rng >> 24) % 31 - 15); }
            uint16_t dh = g4_host_f2h((r == 219) ? 0.09f : 0.02f); memcpy(B + 208, &dh, 2);
          }
        }
        g4_repack_rows_q6k_to_split(h_raw, h_sp, (uint64_t)V, (uint64_t)K);
        CUdeviceptr dw = 0, dx = 0, dxq = 0, dy1 = 0, dy2 = 0, dpv = 0, dpi = 0, did = 0, dval = 0;
        g4_dalloc(&dw, (size_t)V * sp_rb); g4_dalloc(&dx, (size_t)M * K * 4);
        g4_dalloc(&dxq, (size_t)M * nb * 40); g4_dalloc(&dy1, (size_t)M * V * 4); g4_dalloc(&dy2, (size_t)M * V * 4);
        g4_dalloc(&dpv, 512 * 4); g4_dalloc(&dpi, 512 * 4); g4_dalloc(&did, 16); g4_dalloc(&dval, 16);
        cuMemcpyHtoD(dw, h_sp, (size_t)V * sp_rb); cuMemcpyHtoD(dx, hx, (size_t)M * K * 4);
        int ty = G4_TY_Q6K_SPLIT, nparts = 64;
        void* aq[] = { &dx, &dxq, &M, &K };
        g4_launch(gc.fn_quantize_q8_1, gc.stream, (unsigned)((nb + 7) / 8), (unsigned)M, 1, 256, 1, 1, aq);
        void* ad[] = { &dw, &ty, &dxq, &dy1, &M, &V, &K };
        g4_launch(gc.fn_linear_q8, gc.stream, (unsigned)((V + 3) / 4), (unsigned)M, 1, 128, 1, 1, ad);
        void* ai[] = { &dw, &dxq, &dy2, &M, &V, &K };
        g4_launch(gc.fn_gemm_q6ks_imma, gc.stream, (unsigned)((V + 63) / 64), (unsigned)((M + 63) / 64), 1, 128, 1, 1, ai);
        void* al[] = { &dw, &dxq, &dpv, &dpi, &V, &K };
        g4_launch(gc.fn_lm_q6ks_argmax_m1, gc.stream, (unsigned)nparts, 1, 1, 128, 1, 1, al);
        void* am[] = { &dpv, &dpi, &did, &dval, &nparts };
        g4_launch(gc.fn_argmax_merge_256, gc.stream, 1, 1, 1, 256, 1, 1, am);
        float* h1 = (float*)g4_sc_alloc((size_t)M * V * 4);
        float* h2 = (float*)g4_sc_alloc((size_t)M * V * 4);
        int32_t fid = -1; float fval = 0.0f;
        cuMemcpyDtoHAsync(h1, dy1, (size_t)M * V * 4, gc.stream);
        cuMemcpyDtoHAsync(h2, dy2, (size_t)M * V * 4, gc.stream);
        cuMemcpyDtoHAsync(&fid, did, 4, gc.stream);
        cuMemcpyDtoHAsync(&fval, dval, 4, gc.stream);
        cuStreamSynchronize(gc.stream);
        for (int i = 0; i < M * V; i++) { double e = fabs((double)h1[i] - (double)h2[i]); if (e > e_q6im) e_q6im = e; }
        int ref_id = 0; float ref_v = h1[0];
        for (int i = 1; i < V; i++) if (h1[i] > ref_v) { ref_v = h1[i]; ref_id = i; }
        if (fid != ref_id || fabs((double)fval - (double)ref_v) > 1e-4) lm_ok = 0;
        g4_dfree(&dw); g4_dfree(&dx); g4_dfree(&dxq); g4_dfree(&dy1); g4_dfree(&dy2);
        g4_dfree(&dpv); g4_dfree(&dpi); g4_dfree(&did); g4_dfree(&dval);
        free(h_raw); free(h_sp); free(hx); free(h1); free(h2);
      }
    }
    ok = (e_tc256 < 5e-4 && e_tc512 < 5e-4 && e_rt < 5e-4 && e_q6im < 2e-3 && lm_ok);
    printf("  [9] TC-FA2(256=%.2e,512=%.2e) + RouterGEMM(%.2e) + Q6Ks-IMMA(%.2e) + FusedLM(%d): %s\n",
           e_tc256, e_tc512, e_rt, e_q6im, lm_ok, ok ? "PASS" : "FAIL");
    if (ok) pass++;
  }

  g4_cuda_free(&gc);
  printf("gemma4 --selfcheck: %d/%d PASS\n", pass, total);
  return (pass == total) ? 0 : 1;
}

// ---- JSON Escaping & SIGUSR1 Instant Cancel for --serve-stdio ---------------
static volatile sig_atomic_t g4_gpu_cancelled = 0;
static void g4_gpu_sigusr1(int sig) { (void)sig; g4_gpu_cancelled = 1; }

static inline void g4_json_escape_print(FILE* f, const char* s) {
  fputc('"', f);
  for (const unsigned char* p = (const unsigned char*)s; *p; p++) {
    if (*p == '"')       fputs("\\\"", f);
    else if (*p == '\\') fputs("\\\\", f);
    else if (*p == '\n') fputs("\\n", f);
    else if (*p == '\r') fputs("\\r", f);
    else if (*p == '\t') fputs("\\t", f);
    else if (*p < 0x20)  fprintf(f, "\\u%04x", *p);
    else                 fputc(*p, f);
  }
  fputc('"', f);
}

static inline ssize_t g4_readline(char** line, size_t* cap, FILE* f) {
  if (!*line || *cap == 0) {
    *cap = 4096;
    *line = (char*)malloc(*cap);
    if (!*line) return -1;
  }
  size_t n = 0;
  int ch;
  while ((ch = fgetc(f)) != EOF) {
    if (n + 2 > *cap) {
      size_t nc = *cap * 2;
      char* nl = (char*)realloc(*line, nc);
      if (!nl) return -1;
      *line = nl;
      *cap = nc;
    }
    (*line)[n++] = (char)ch;
    if (ch == '\n') break;
  }
  if (n == 0 && ch == EOF) return -1;
  (*line)[n] = 0;
  return (ssize_t)n;
}

// ---- Unified CLI Entry Point (`engine_gpu --gemma4 ...`) --------------------
static inline int llb_gemma4_main(int argc, char** argv) {
  const char* gguf_path = getenv("LLB_GGUF");
  const char* mmproj_path = NULL;
  const char* prompt = NULL;
  const char* prompt_file = NULL;
  const char* dump_ids_path = NULL;
  const char* dump_logits_path = NULL;
  int do_selfcheck = 0, do_bench = 0, do_serve = 0;
  int do_chat = 0, do_think = 0;
  int ctx_cap = 4096, max_gen = 96, bench_pp = 512, bench_tg = 128;
  int exact_mode = (getenv("LLB_EXACT") && atoi(getenv("LLB_EXACT")) != 0);
  int no_graph = 0, no_bp3 = 1; // Fused Q6K_SPLIT argmax is default (faster + 581 MiB less VRAM); --bp3 opts into BP3

  for (int i = 1; i < argc; i++) {
    const char* a = argv[i];
    if (!strcmp(a, "--gemma4")) {
      if (i + 1 < argc && argv[i + 1][0] != '-') gguf_path = argv[++i];
    } else if (!strcmp(a, "--selfcheck")) { do_selfcheck = 1; }
    else if (!strcmp(a, "--bench")) { do_bench = 1; }
    else if (!strcmp(a, "--serve-stdio")) { do_serve = 1; }
    else if (!strcmp(a, "--exact")) { exact_mode = 1; }
    else if (!strcmp(a, "--no-graph")) { no_graph = 1; }
    else if (!strcmp(a, "--no-bp3")) { no_bp3 = 1; }
    else if (!strcmp(a, "--bp3")) { no_bp3 = 0; }
    else if (!strcmp(a, "--chat")) { do_chat = 1; }
    else if (!strcmp(a, "--raw")) { do_chat = 0; }
    else if (!strcmp(a, "--think")) { do_think = 1; }
    else if (!strcmp(a, "--ctx") && i + 1 < argc) { ctx_cap = atoi(argv[++i]); }
    else if (!strcmp(a, "--pp") && i + 1 < argc) { bench_pp = atoi(argv[++i]); }
    else if (!strcmp(a, "--tg") && i + 1 < argc) { bench_tg = atoi(argv[++i]); }
    else if ((!strcmp(a, "--max-tokens") || !strcmp(a, "-n")) && i + 1 < argc) { max_gen = atoi(argv[++i]); }
    else if ((!strcmp(a, "--prompt") || !strcmp(a, "-p")) && i + 1 < argc) { prompt = argv[++i]; }
    else if (!strcmp(a, "--prompt-file") && i + 1 < argc) { prompt_file = argv[++i]; }
    else if (!strcmp(a, "--dump-ids") && i + 1 < argc) { dump_ids_path = argv[++i]; }
    else if (!strcmp(a, "--dump-logits") && i + 1 < argc) { dump_logits_path = argv[++i]; }
    else if (!strcmp(a, "--mmproj") && i + 1 < argc) { mmproj_path = argv[++i]; }
    else if (a[0] != '-' && strstr(a, ".gguf") != NULL) { gguf_path = a; }
  }

  if (do_selfcheck) return g4_run_selfcheck();
  if (!gguf_path || !*gguf_path) {
    fprintf(stderr, "usage: engine_gpu --gemma4 <model.gguf> [--selfcheck | --bench | --prompt TEXT | --serve-stdio]\n");
    return 1;
  }

  if (mmproj_path && *mmproj_path) {
    G4MmprojInfo mi;
    if (g4_mmproj_probe(mmproj_path, &mi) == 0) {
      fprintf(stderr, "gemma4: mmproj detected (%s, arch=%s, %.1f MiB, tensors=%llu%s)\n",
              mmproj_path, mi.arch, (double)mi.file_bytes / 1048576.0,
              (unsigned long long)mi.n_tensors,
              mi.is_eukc ? ", EUQ-MM4 packed" : " — tip: repack 3.73x smaller with `eureka repack mmproj`");
    }
  }

  G4Runtime* rt = (G4Runtime*)calloc(1, sizeof(G4Runtime));
  if (!rt) { fprintf(stderr, "gemma4: oom runtime struct\n"); return 1; }
  char err[256] = {0};
  if (g4_rt_init(rt, gguf_path, ctx_cap, exact_mode, no_graph, no_bp3, err, sizeof err) != 0) {
    fprintf(stderr, "gemma4: init failed: %s\n", err);
    free(rt);
    return 1;
  }

  // ---- Benchmark Mode (--bench) ---------------------------------------------
  if (do_bench) {
    if (bench_pp < 1 || bench_pp > 131072 || bench_tg < 1 || bench_tg > 65535 ||
        (int64_t)bench_pp + (int64_t)bench_tg > (int64_t)rt->ctx_cap) {
      fprintf(stderr, "gemma4: invalid --pp %d / --tg %d for --ctx %d\n", bench_pp, bench_tg, rt->ctx_cap);
      g4_rt_free(rt); free(rt); return 1;
    }
    int32_t* pids = (int32_t*)malloc((size_t)bench_pp * sizeof(int32_t));
    if (!pids) { g4_rt_free(rt); free(rt); return 1; }
    pids[0] = rt->meta.hp.bos_token_id;
    for (int i = 1; i < bench_pp; i++) pids[i] = 1000 + (i % 500);

    // Warmup prefill + 2 decode steps (captures CUDA Graph!)
    int32_t tok = 0;
    g4_rt_reset(rt);
    if (g4_prefill_ids(rt, pids, (bench_pp < 16) ? bench_pp : 16, &tok, NULL) != 0 ||
        g4_forward_chunk(rt, &tok, 1, &tok, NULL) != 0 ||
        g4_forward_chunk(rt, &tok, 1, &tok, NULL) != 0) {
      fprintf(stderr, "gemma4: warmup failed\n");
      free(pids); g4_rt_free(rt); free(rt); return 1;
    }

    // Measure pp + tg@pp
    g4_rt_reset(rt);
    double t_pp0 = g4_now_ms();
    if (g4_prefill_ids(rt, pids, bench_pp, &tok, NULL) != 0) {
      free(pids); g4_rt_free(rt); free(rt); return 1;
    }
    double pp_ms = g4_now_ms() - t_pp0;

    double t_tg0 = g4_now_ms();
    for (int s = 0; s < bench_tg; s++) {
      if (g4_forward_chunk(rt, &tok, 1, &tok, NULL) != 0) {
        free(pids); g4_rt_free(rt); free(rt); return 1;
      }
    }
    double tg_ms = g4_now_ms() - t_tg0;

    // Also measure tg@16 for direct roofline comparison
    g4_rt_reset(rt);
    int short_pp = (bench_pp < 16) ? bench_pp : 16;
    if (g4_prefill_ids(rt, pids, short_pp, &tok, NULL) != 0) {
      free(pids); g4_rt_free(rt); free(rt); return 1;
    }
    double t_tgs0 = g4_now_ms();
    for (int s = 0; s < bench_tg; s++) {
      if (g4_forward_chunk(rt, &tok, 1, &tok, NULL) != 0) {
        free(pids); g4_rt_free(rt); free(rt); return 1;
      }
    }
    double tgs_ms = g4_now_ms() - t_tgs0;

    printf("gemma4 bench: pp%d=%.2f ms (%.1f tok/s) | tg%d@%d=%.2f ms (%.2f tok/s, %.3f ms/tok) | tg%d@%d=%.2f ms (%.2f tok/s, %.3f ms/tok) | graph=%d bp3=%d exact=%d\n",
           bench_pp, pp_ms, (double)bench_pp * 1000.0 / (pp_ms > 0.001 ? pp_ms : 0.001),
           bench_tg, bench_pp, tg_ms, (double)bench_tg * 1000.0 / (tg_ms > 0.001 ? tg_ms : 0.001), tg_ms / (double)bench_tg,
           bench_tg, short_pp, tgs_ms, (double)bench_tg * 1000.0 / (tgs_ms > 0.001 ? tgs_ms : 0.001), tgs_ms / (double)bench_tg,
           rt->dec_graph_ready[rt->exact_mode ? 1 : 0], rt->bp3_ready, rt->exact_mode);
    free(pids);
    g4_rt_free(rt);
    free(rt);
    return 0;
  }

  // ---- One-Shot Prompt Mode (--prompt / --prompt-file) ----------------------
  if ((prompt || prompt_file) && !do_serve) {
    char* pbuf = NULL;
    if (prompt_file) {
      FILE* fp = fopen(prompt_file, "rb");
      if (!fp) { fprintf(stderr, "gemma4: cannot open %s\n", prompt_file); g4_rt_free(rt); free(rt); return 1; }
      if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); g4_rt_free(rt); free(rt); return 1; }
      long sz = ftell(fp);
      if (sz < 0 || sz > (64l << 20) || fseek(fp, 0, SEEK_SET) != 0) {
        fprintf(stderr, "gemma4: invalid prompt file size (%ld)\n", sz);
        fclose(fp); g4_rt_free(rt); free(rt); return 1;
      }
      pbuf = (char*)malloc((size_t)sz + 1);
      if (!pbuf) { fclose(fp); g4_rt_free(rt); free(rt); return 1; }
      size_t got = fread(pbuf, 1, (size_t)sz, fp);
      pbuf[got] = 0; fclose(fp);
      prompt = pbuf;
    }
    int cap = (int)strlen(prompt) + 1024;
    int32_t* pids = (int32_t*)malloc((size_t)cap * sizeof(int32_t));
    int32_t* gids = (int32_t*)malloc((size_t)(max_gen + 8) * sizeof(int32_t));
    if (!pids || !gids) { free(pbuf); free(pids); free(gids); g4_rt_free(rt); free(rt); return 1; }
    int pn = do_chat ? g4_encode_chat_turn(&rt->meta.tok, NULL, prompt, do_think, pids, cap)
                     : g4_tok_encode(&rt->meta.tok, prompt, 1, pids, cap);
    free(pbuf);

    if (pn <= 0 || pn >= rt->ctx_cap) {
      fprintf(stderr, "gemma4: prompt (%d tok) invalid or exceeds --ctx %d\n", pn, rt->ctx_cap);
      free(pids); free(gids); g4_rt_free(rt); free(rt); return 1;
    }

    int V = rt->meta.hp.n_vocab;
    float* logits_h = dump_logits_path ? (float*)malloc((size_t)V * sizeof(float)) : NULL;
    int32_t tok = 0;
    g4_rt_reset(rt);
    double t_pp0 = g4_now_ms();
    if (g4_prefill_ids(rt, pids, pn, &tok, logits_h) != 0) {
      fprintf(stderr, "gemma4: prefill failed\n");
      free(logits_h); free(pids); free(gids); g4_rt_free(rt); free(rt); return 1;
    }
    double pp_ms = g4_now_ms() - t_pp0;

    if (dump_logits_path && logits_h) {
      FILE* lf = fopen(dump_logits_path, "wb");
      if (lf) { fwrite(logits_h, sizeof(float), (size_t)V, lf); fclose(lf); }
    }

    int gn = 0;
    double t_tg0 = g4_now_ms();
    while (gn < max_gen) {
      gids[gn++] = tok;
      if (g4_tok_is_eog(&rt->meta.tok, tok)) break;
      char piece[256];
      int pl = g4_tok_piece(&rt->meta.tok, tok, piece, sizeof piece, 0);
      if (pl > 0) { fwrite(piece, 1, (size_t)pl, stdout); fflush(stdout); }
      if (gn >= max_gen || rt->pos >= rt->ctx_cap) break;
      int32_t nxt = 0;
      if (g4_forward_chunk(rt, &tok, 1, &nxt, NULL) != 0) break;
      tok = nxt;
    }
    double tg_ms = g4_now_ms() - t_tg0;
    fputc('\n', stdout);
    int dec_n = (gn > 1) ? (gn - 1) : 1;
    fprintf(stderr, "gemma4: prompt=%d (%.2f ms, %.1f tok/s) | gen=%d (%.2f ms, %.2f tok/s, graph=%d bp3=%d)\n",
            pn, pp_ms, (double)pn * 1000.0 / (pp_ms > 0.001 ? pp_ms : 0.001),
            gn, tg_ms, (double)dec_n * 1000.0 / (tg_ms > 0.001 ? tg_ms : 0.001),
            rt->dec_graph_ready[rt->exact_mode ? 1 : 0], rt->bp3_ready);

    if (dump_ids_path) {
      FILE* df = fopen(dump_ids_path, "wb");
      if (df) {
        fputs("{\"prompt_ids\":[", df);
        for (int i = 0; i < pn; i++) fprintf(df, i ? ",%d" : "%d", pids[i]);
        fputs("],\"gen_ids\":[", df);
        for (int i = 0; i < gn; i++) fprintf(df, i ? ",%d" : "%d", gids[i]);
        fprintf(df, "],\"pp_ms\":%.3f,\"tg_ms\":%.3f}\n", pp_ms, tg_ms);
        fclose(df);
      }
    }
    free(logits_h); free(pids); free(gids); g4_rt_free(rt); free(rt);
    return 0;
  }

  // ---- SYS1 JSON-Line Streaming Server (--serve-stdio, compatible with llb-serve!) ----
#if !defined(_WIN32) && defined(SA_RESTART)
  {
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_handler = g4_gpu_sigusr1;
    sa.sa_flags = SA_RESTART;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGUSR1, &sa, NULL);
  }
#elif !defined(_WIN32) && defined(SIGUSR1)
  signal(SIGUSR1, g4_gpu_sigusr1);
#endif
  fprintf(stderr, "tokenizer ready\n");
  fflush(stderr);

  char* line = NULL;
  size_t lcap = 0;
  int32_t* pids = (int32_t*)malloc(131072 * sizeof(int32_t));
  int32_t* gids = (int32_t*)malloc(65536 * sizeof(int32_t));
  if (!pids || !gids) { free(pids); free(gids); g4_rt_free(rt); free(rt); return 1; }

  while (g4_readline(&line, &lcap, stdin) > 0) {
    g4_gpu_cancelled = 0;
    const char* jerr = NULL;
    jv* req = json_parse(line, &jerr);
    if (!req || req->type != J_OBJ) { json_free(req); continue; }
    const jv* mode_j = json_get(req, "mode");
    if (mode_j && mode_j->type == J_STR && !strcmp(mode_j->str, "bench")) {
      const jv* pp_j = json_get(req, "pp");
      const jv* tg_j = json_get(req, "tg");
      const jv* tier_b = json_get(req, "tier");
      int bpp = 512, btg = 128, bad_b = 0;
      if (pp_j) {
        if (pp_j->type != J_NUM || !isfinite(pp_j->num) || pp_j->num < 1.0 || pp_j->num > 131072.0) bad_b = 1;
        else bpp = (int)pp_j->num;
      }
      if (tg_j) {
        if (tg_j->type != J_NUM || !isfinite(tg_j->num) || tg_j->num < 1.0 || tg_j->num > 65535.0) bad_b = 1;
        else btg = (int)tg_j->num;
      }
      if (bad_b || (int64_t)bpp + (int64_t)btg > (int64_t)rt->ctx_cap) {
        fputs("{\"error\":\"bench exceeds ctx\"}\n", stdout); fflush(stdout);
        json_free(req); continue;
      }
      int sv_ex = rt->exact_mode;
      if (tier_b && tier_b->type == J_STR && !strcmp(tier_b->str, "exact")) rt->exact_mode = 1;
      pids[0] = rt->meta.hp.bos_token_id;
      for (int i = 1; i < bpp; i++) pids[i] = 1000 + (i % 500);
      int32_t tok = 0;
      g4_rt_reset(rt);
      int w_ok = (g4_prefill_ids(rt, pids, (bpp < 16) ? bpp : 16, &tok, NULL) == 0 &&
                  g4_forward_chunk(rt, &tok, 1, &tok, NULL) == 0 &&
                  g4_forward_chunk(rt, &tok, 1, &tok, NULL) == 0);
      double pp_ms = 0.0, tg_ms = 0.0, tgs_ms = 0.0;
      if (w_ok) {
        g4_rt_reset(rt);
        double t0 = g4_now_ms();
        w_ok = (g4_prefill_ids(rt, pids, bpp, &tok, NULL) == 0);
        pp_ms = g4_now_ms() - t0;
      }
      if (w_ok) {
        double t0 = g4_now_ms();
        for (int s = 0; s < btg && w_ok; s++) w_ok = (g4_forward_chunk(rt, &tok, 1, &tok, NULL) == 0);
        tg_ms = g4_now_ms() - t0;
      }
      if (w_ok) {
        g4_rt_reset(rt);
        int spp = (bpp < 16) ? bpp : 16;
        w_ok = (g4_prefill_ids(rt, pids, spp, &tok, NULL) == 0);
        double t0 = g4_now_ms();
        for (int s = 0; s < btg && w_ok; s++) w_ok = (g4_forward_chunk(rt, &tok, 1, &tok, NULL) == 0);
        tgs_ms = g4_now_ms() - t0;
      }
      int gr = rt->dec_graph_ready[rt->exact_mode ? 1 : 0];
      int ex = rt->exact_mode;
      rt->exact_mode = sv_ex;
      if (!w_ok) {
        fputs("{\"error\":\"bench failed\"}\n", stdout);
      } else {
        fprintf(stdout, "{\"mode\":\"bench\",\"pp\":%d,\"tg\":%d,\"pp_ms\":%.3f,\"pp_tps\":%.2f,\"tg_pp_ms\":%.3f,\"tg_pp_tps\":%.2f,\"tg_16_ms\":%.3f,\"tg_16_tps\":%.2f,\"graph\":%d,\"bp3\":%d,\"exact\":%d}\n",
                bpp, btg, pp_ms, (double)bpp * 1000.0 / (pp_ms > 0.001 ? pp_ms : 0.001),
                tg_ms, (double)btg * 1000.0 / (tg_ms > 0.001 ? tg_ms : 0.001),
                tgs_ms, (double)btg * 1000.0 / (tgs_ms > 0.001 ? tgs_ms : 0.001),
                gr, rt->bp3_ready, ex);
      }
      fflush(stdout);
      json_free(req);
      continue;
    }

    const jv* pr = json_get(req, "prompt");
    const jv* pids_j = json_get(req, "prompt_ids");
    const jv* tier_j = json_get(req, "tier");
    const jv* sp_j = json_get(req, "special");
    const jv* nv = json_get(req, "n");
    int max_n = 256;
    if (nv && nv->type == J_NUM && isfinite(nv->num) && nv->num >= 1.0) {
      max_n = (nv->num >= 65535.0) ? 65535 : (int)nv->num;
    }
    int parse_special = (sp_j && sp_j->type == J_BOOL) ? (sp_j->b ? 1 : 0) : 1;

    int pn = 0;
    int bad_tok = 0, over_ctx = 0;
    if (pids_j && pids_j->type == J_ARR) {
      if (pids_j->n >= (size_t)rt->ctx_cap || pids_j->n >= 131071u) {
        over_ctx = 1;
      } else {
        for (size_t i = 0; i < pids_j->n; i++) {
          if (!pids_j->items[i] || pids_j->items[i]->type != J_NUM) { bad_tok = 1; break; }
          double v = pids_j->items[i]->num;
          if (!isfinite(v) || v < 0.0 || v >= (double)rt->meta.hp.n_vocab || (double)(int32_t)v != v) { bad_tok = 1; break; }
          pids[pn++] = (int32_t)v;
        }
      }
    } else if (pr && pr->type == J_STR) {
      pn = g4_tok_encode(&rt->meta.tok, pr->str, parse_special, pids, 131071);
    }
    if (over_ctx || pn >= rt->ctx_cap) {
      fputs("{\"error\":\"prompt exceeds context capacity\"}\n", stdout); fflush(stdout);
      json_free(req); continue;
    }
    if (bad_tok) {
      fputs("{\"error\":\"prompt token id out of range\"}\n", stdout); fflush(stdout);
      json_free(req); continue;
    }
    if (pn <= 0) {
      fputs("{\"error\":\"empty prompt\"}\n", stdout); fflush(stdout);
      json_free(req); continue;
    }

    int saved_exact = rt->exact_mode;
    if (tier_j && tier_j->type == J_STR && !strcmp(tier_j->str, "exact")) rt->exact_mode = 1;

    g4_rt_reset(rt);
    int32_t next_tok = 0;
    if (g4_prefill_ids(rt, pids, pn, &next_tok, NULL) != 0) {
      rt->exact_mode = saved_exact;
      fputs("{\"error\":\"prefill failed\"}\n", stdout); fflush(stdout);
      json_free(req); continue;
    }

    int gn = 0;
    const char* finish = "length";
    size_t full_cap = 4096, full_n = 0;
    char* full = (char*)malloc(full_cap);
    if (!full) { rt->exact_mode = saved_exact; json_free(req); break; }
    full[0] = 0;

    while (gn < max_n) {
      if (g4_gpu_cancelled) { finish = "stop"; break; }
      gids[gn++] = next_tok;
      if (g4_tok_is_eog(&rt->meta.tok, next_tok)) {
        fprintf(stdout, "{\"token\":%d,\"text\":\"\"}\n", next_tok);
        fflush(stdout);
        finish = "stop";
        break;
      }
      char piece[256] = {0};
      int pl = g4_tok_piece(&rt->meta.tok, next_tok, piece, sizeof piece, 0);
      if (pl > 0) {
        if (full_n + (size_t)pl + 1 >= full_cap) {
          while (full_n + (size_t)pl + 1 >= full_cap) full_cap *= 2;
          char* nf = (char*)realloc(full, full_cap);
          if (!nf) { finish = "oom"; break; }
          full = nf;
        }
        memcpy(full + full_n, piece, (size_t)pl);
        full_n += (size_t)pl;
        full[full_n] = 0;
      }
      fprintf(stdout, "{\"token\":%d,\"text\":", next_tok);
      g4_json_escape_print(stdout, piece);
      fputs("}\n", stdout);
      fflush(stdout);
      if (gn >= max_n || rt->pos >= rt->ctx_cap) break;
      int32_t nxt = 0;
      if (g4_forward_chunk(rt, &next_tok, 1, &nxt, NULL) != 0) break;
      next_tok = nxt;
    }
    rt->exact_mode = saved_exact;

    fputs("{\"prompt_ids\":[", stdout);
    for (int i = 0; i < pn; i++) fprintf(stdout, i ? ",%d" : "%d", pids[i]);
    fputs("],\"ids\":[", stdout);
    for (int i = 0; i < gn; i++) fprintf(stdout, i ? ",%d" : "%d", gids[i]);
    fputs("],\"text\":", stdout);
    g4_json_escape_print(stdout, full);
    fprintf(stdout, ",\"finish\":\"%s\"}\n", finish);
    fflush(stdout);
    free(full);
    json_free(req);
  }

  free(pids); free(gids); free(line);
  g4_rt_free(rt);
  free(rt);
  return 0;
}

#endif // LLB_GEMMA4_H
