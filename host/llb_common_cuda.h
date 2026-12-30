// host/llb_common_cuda.h — Shared Zero-CMake/Zero-cuBLAS C11 CUDA Runtime for Effortless-Eureka Models
// Provides: CUDA Driver init (CUDA 12/13), lazy NVRTC CUBIN cache + LLB_EE_CUH_PATH override,
// 64 MiB offset-sorted streaming VRAM uploader, FP16 KV cache, CUDA Graph B=1 decode, and full CLI.
// Model-specific generated headers (`llb_<model>_gen.h`, ~120 lines emitted by `ee compile-model`)
// simply fill `LlbArchSpec` and call `llb_cc_run_cli(argc, argv, &spec)`.
#ifndef LLB_COMMON_CUDA_H
#define LLB_COMMON_CUDA_H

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

#include "llb_common_gguf.h"

#define LLB_CC_M_MAX    512
#define LLB_CC_SPLIT_K  16
#define LLB_CC_AM_PARTS 64

enum {
  LLB_PROF_EMBED = 0,
  LLB_PROF_QKV,
  LLB_PROF_QK_ROPE,
  LLB_PROF_ATTN,
  LLB_PROF_WO,
  LLB_PROF_FFN_OR_MOE,
  LLB_PROF_NORM_RES,
  LLB_PROF_LM_HEAD,
  LLB_PROF_N_STAGES
};

typedef struct {
  CUdeviceptr ptr;
  uint32_t    ty;
  uint64_t    bytes;
  uint64_t    stride;  // non-zero for 3D expert tensors [K, N, E]
} LlbCcTensor;

typedef struct {
  LlbCcTensor attn_norm;
  LlbCcTensor attn_post_norm;
  LlbCcTensor wq, wk, wv, wo;
  LlbCcTensor bq, bk, bv;
  LlbCcTensor wgate;
  LlbCcTensor attn_q_norm, attn_k_norm;
  LlbCcTensor ffn_norm, ffn_post_norm;
  LlbCcTensor ffn_gate, ffn_up, ffn_down;
  // MoE + optional shared expert weights
  LlbCcTensor ffn_gate_inp;
  LlbCcTensor ffn_gate_exps, ffn_up_exps, ffn_down_exps;
  LlbCcTensor ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;
  LlbCcTensor ffn_gate_inp_shexp;

  CUdeviceptr kv_k, kv_v;
  int         kv_cap;
  int         is_swa;
  int         use_rope;
  int         is_moe;
  int         has_shexp;
  int         is_gdn;
  int         gdn_idx;
  int         attn_needs_f32;
  int         wo_needs_f32;
  int         ffn_gu_needs_f32;
  int         ffn_down_needs_f32;
  int         moe_router_needs_f32;
  int         moe_gu_needs_f32;
  int         moe_down_needs_f32;
  int         shexp_down_needs_f32;
} LlbCcLayer;

// Declarative model recipe descriptor emitted by Effortless Eureka `ee compile-model`
typedef struct {
  const char* name;
  const char* gguf_arch;
  const char* embedded_cuh;
  const char* chat_prefix;
  const char* chat_suffix;
  int         embed_norm;       // 1 = weightless RMSNorm on token embeddings (Muse 1.5)
  int         embed_scale_sqrtd;// 1 = scale embeddings by sqrt(D) (Gemma)
  int         sandwich_norm;    // 1 = post_attention_norm + post_ffw_norm with post_norm_eps
  float       post_norm_eps;    // e.g. 1e-8f for Muse 1.5
  int         qkv_bias;         // 1 = add blk.i.attn_{q,k,v}.bias (Qwen2 / Qwen2.5)
  int         qk_norm;          // 1 = per-head RMSNorm on Q & K
  int         rope_style;       // 0 = NORM (interleaved), 1 = NEOX (split-half), 2 = NONE
  int         rope_swa_only;    // 1 = apply RoPE only on SWA layers, NoPE on global (Muse 1.5)
  int         attn_out_gate;    // 0 = none, 1 = sigmoid(Wgate @ attn_inp) * attn_out before Wo
  int         ffn_act;          // 0 = SiLU (SwiGLU), 1 = GeLU_tanh (GeGLU)
  int         tied_embeddings;  // 1 = reuse token_embd.weight when output.weight is absent
  int         has_logit_scale;  // 1 = multiply logits by hp.logit_scale
  int         has_softcap;      // 1 = tanh softcap with hp.final_logit_softcapping
  // MoE fields (zero-initialized = dense model)
  int         n_experts;
  int         n_experts_used;
  int         expert_ffn_dim;
  int         moe_norm_topk_prob;
  int         moe_gating_func;       // 0 = softmax, 1 = sigmoid
  int         shared_expert_ffn_dim;
  int         shared_expert_gate;
  float       expert_weights_scale;
} LlbArchSpec;

#include "llb_common_cuda_moe_r5.h"
#include "llb_common_cuda_dense_r5.h"
#include "llb_common_cuda_smallm_r7.h"
#include "llb_common_cuda_repack_r7.h"
#include "llb_common_cuda_dflash_r7.h"
#include "llb_common_cuda_r8.h"

typedef struct {
  CUdevice   dev;
  CUcontext  ctx;
  CUstream   stream;
  CUmodule   mod;
  int        sm_maj;
  int        sm_min;
  char       device_name[128];

  // Standard Effortless-Eureka composable CUDA kernels (42 kernels)
  CUfunction fn_inc_pos;
  CUfunction fn_embed_lookup;
  CUfunction fn_rmsnorm_q8;
  CUfunction fn_linear_f32;
  CUfunction fn_linear_q4_0;
  CUfunction fn_linear_q8_0;
  CUfunction fn_linear_q4_k;
  CUfunction fn_linear_q5_k;
  CUfunction fn_linear_q6_k;
  CUfunction fn_qkvg_proj_q4k_m1;
  CUfunction fn_qkvg_proj_q8_0_m1;
  CUfunction fn_add_bias;
  CUfunction fn_qk_norm_rope_kv_dpos;
  CUfunction fn_flash_decode_dpos;
  CUfunction fn_flash_reduce_gate_q8;
  CUfunction fn_flash_prefill;
  CUfunction fn_flash_prefill_tiled;
  CUfunction fn_sigmoid_mul_q8;
  CUfunction fn_post_norm_res_prenorm_q8;
  CUfunction fn_res_prenorm_q8;
  CUfunction fn_ffn_act_q8;
  CUfunction fn_ffn_gu_act_q4k_m1;
  CUfunction fn_ffn_gu_act_q8_0_m1;
  CUfunction fn_gemm_q4k_imma_64x32;
  CUfunction fn_gemm_q4k_imma_128x64;
  CUfunction fn_gemm_q4k_imma_64x128;
  CUfunction fn_gemm_q8_0_imma_128x64;
  CUfunction fn_gemm_q6_k_imma_64x32;
  CUfunction fn_moe_router_topk;
  CUfunction fn_moe_gu_act_q4_k;
  CUfunction fn_moe_gu_act_q6_k;
  CUfunction fn_moe_gu_act_q8_0;
  CUfunction fn_moe_gu_act_f32;
  CUfunction fn_moe_gu_act_any;
  CUfunction fn_moe_down_accum_q4_k;
  CUfunction fn_moe_down_accum_q6_k;
  CUfunction fn_moe_down_accum_q8_0;
  CUfunction fn_moe_down_accum_f32;
  CUfunction fn_moe_down_accum_q45;
  CUfunction fn_shexp_gate_mul;
  CUfunction fn_scale_softcap_argmax_part;
  CUfunction fn_argmax_merge;

  // Optional Release 5 Multi-Graph Leap CUDA kernels (NULL if not emitted in current GraphPlan)
  CUfunction fn_moe_build_tiles;
  CUfunction fn_moe_grouped_gu_act_imma_t32;
  CUfunction fn_moe_grouped_gu_act_imma_t64;
  CUfunction fn_moe_grouped_down_imma_det_t32;
  CUfunction fn_moe_grouped_down_imma_det_t64;
  CUfunction fn_moe_slot_reduce;
  CUfunction fn_moe_gu_f32_m1_q4k;
  CUfunction fn_moe_gu_f32_m1_q6k;
  CUfunction fn_moe_gu_f32_m1_q8_0;
  CUfunction fn_quant_f32_to_q8_1;
  CUfunction fn_moe_down_esb_m1_q4k;
  CUfunction fn_moe_down_esb_m1_q6k;
  CUfunction fn_moe_down_esb_m1_q8_0;
  CUfunction fn_qkvg_proj_mixed_m1;
  CUfunction fn_gemm_q4k_imma_128x64_2s;
  CUfunction fn_gemm_q8_0_imma_128x64_2s;
  CUfunction fn_gemm_q6_k_imma_128x64_2s;
  CUfunction fn_flash_prefill_hmma;
  CUfunction fn_gemm_qkvg_imma_128x64_2s;
  CUfunction fn_qk_norm_rope_kv_dpos_f32;

  LlbArchSpec         spec;
  LlbScheduleSpec     sched;
  LlbGraphPlanSpec    gplan;
  LlbCcMoeR5Scratch   moe_r5;
  LlbCcDenseR5Scratch dense_r5;
  LlbCcSmallMR7State  smallm_r7;
  LlbCcRepackR7State  repack_r7;
  LlbCcDflashR7State  dflash_r7;
  LlbCcR8State        r8;
  LlbCgMeta           meta;
  LlbCcTensor     tok_embd;
  LlbCcTensor     output_norm;
  LlbCcTensor     output;
  LlbCcLayer      layers[LLB_CG_MAX_LAYERS];

  // Device scratch buffers
  CUdeviceptr d_tok, d_pos;
  CUdeviceptr d_emb_tmp, d_res, d_x_f32, d_x_q8;
  CUdeviceptr d_q, d_k, d_v, d_gate;
  CUdeviceptr d_attn_out, d_attn_f32, d_attn_q8;
  CUdeviceptr d_sub_out;
  CUdeviceptr d_ffn_g, d_ffn_u, d_ffn_f32, d_ffn_q8;
  CUdeviceptr d_moe_logits, d_moe_ids, d_moe_wts, d_moe_h_f32, d_moe_h_q8;
  CUdeviceptr d_part_o, d_part_m, d_part_l;
  CUdeviceptr d_logits, d_am_v, d_am_i, d_next_tok, d_next_val;

  // Resolved runtime parameters (MoE + schedule)
  int         is_moe;
  int         eff_n_experts;
  int         eff_topk;
  int         eff_exp_ff;
  int         eff_shexp_ff;
  int         eff_moe_gating;
  int         eff_moe_norm_topk;
  float       eff_ew_scale;
  int         eff_split_k;

  int         ctx_cap;
  int         pos;
  int32_t     h_pos_tmp;
  int         lm_head_needs_f32;
  int         want_full_logits;
  int         exact_mode;
  int         use_graph;
  CUgraph     m1_graph;
  CUgraphExec m1_exec;
  int         m1_graph_valid;
  uint64_t    vram_weights_bytes;
  uint64_t    vram_kv_bytes;

  // Optional CUDA-event stage profiler (0 allocations / 0 overhead when prof_enabled == 0)
  int         prof_enabled;
  int         prof_cap;
  int         prof_n;
  CUevent*    prof_ev_s;
  CUevent*    prof_ev_e;
  int*        prof_st;
  double      prof_prefill_ms[LLB_PROF_N_STAGES];
  double      prof_decode_ms[LLB_PROF_N_STAGES];
} LlbCcRuntime;

static inline double llb_cc_now_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static inline uint64_t llb_cc_fnv1a64(const void* p, size_t n) {
  const uint8_t* s = (const uint8_t*)p;
  uint64_t h = 14695981039346656037ull;
  for (size_t i = 0; i < n; i++) { h ^= s[i]; h *= 1099511628211ull; }
  return h;
}

static inline int llb_cc_next_pow2(int v) {
  int p = 1;
  while (p < v && p < (1 << 24)) p <<= 1;
  return p;
}

static inline int llb_cc_ok(CUresult r, const char* what, char* err, size_t cap) {
  if (r == CUDA_SUCCESS) return 0;
  const char* msg = "unknown";
  cuGetErrorString(r, &msg);
  snprintf(err, cap, "%s failed: %s (%d)", what, msg ? msg : "?", (int)r);
  return -1;
}

static inline int llb_cc_is_float_ty(uint32_t ty) {
  return ty == LLB_TY_F32 || ty == LLB_TY_F16 || ty == LLB_TY_BF16;
}

static inline int llb_cc_is_split_ty(uint32_t ty) {
  return ty == LLB_TY_Q8_SPLIT || ty == LLB_TY_Q6_K_SPLIT || ty == LLB_TY_Q4_K_SPLIT;
}

static inline int llb_cc_is_weight_ty(uint32_t ty) {
  return llb_cc_is_float_ty(ty) || ty == LLB_TY_Q4_0 || ty == LLB_TY_Q8_0 ||
         ty == LLB_TY_Q4_K || ty == LLB_TY_Q5_K || ty == LLB_TY_Q6_K ||
         llb_cc_is_split_ty(ty) || llb_ggml_is_euq(ty);
}

static inline int llb_cc_check_k_align(uint32_t ty, uint64_t k) {
  if (ty == LLB_TY_Q4_K || ty == LLB_TY_Q5_K || ty == LLB_TY_Q6_K ||
      ty == LLB_TY_Q4_K_SPLIT || ty == LLB_TY_Q6_K_SPLIT) return (k % 256ull) == 0;
  if (ty == LLB_TY_Q4_0 || ty == LLB_TY_Q8_0 || ty == LLB_TY_Q8_SPLIT) return (k % 32ull) == 0;
  if (llb_ggml_is_euq(ty)) return (k % 64ull) == 0;
  return llb_cc_is_float_ty(ty);
}

#define LLB_CC_RUNTIME_DEFINED 1
#include "llb_common_cuda_moe_r5.h"
#include "llb_common_cuda_dense_r5.h"
#include "llb_common_cuda_smallm_r7.h"
#include "llb_common_cuda_repack_r7.h"
#include "llb_common_cuda_dflash_r7.h"
#include "llb_common_cuda_r8.h"

static inline void llb_cc_sanitize_name(const char* in, char* out, size_t cap) {
  if (!cap) return;
  size_t w = 0;
  if (in) {
    for (size_t i = 0; in[i] && w + 1 < cap; i++) {
      unsigned char c = (unsigned char)in[i];
      out[w++] = (isalnum(c) || c == '-' || c == '_') ? (char)c : '_';
    }
  }
  if (w == 0 && cap > 5) { memcpy(out, "model", 6); return; }
  out[w] = 0;
}

static inline int llb_cc_nvrtc_compile_src(const LlbCcRuntime* rt, const char* src,
                                           char** out_bin, size_t* out_sz, char* err, size_t err_cap) {
  double t0 = llb_cc_now_ms();
  nvrtcProgram prog;
  if (nvrtcCreateProgram(&prog, src, "ee_arch.cuh", 0, NULL, NULL) != NVRTC_SUCCESS) {
    snprintf(err, err_cap, "nvrtcCreateProgram failed"); return -1;
  }
  char arch_opt[64];
  snprintf(arch_opt, sizeof arch_opt, "--gpu-architecture=sm_%d%d", rt->sm_maj, rt->sm_min);
  const char* opts[3] = {arch_opt, "--std=c++17", "--use_fast_math"};
  int n_opts = rt->exact_mode ? 2 : 3;
  nvrtcResult nr = nvrtcCompileProgram(prog, n_opts, opts);
  if (nr != NVRTC_SUCCESS) {
    size_t lsz = 0; nvrtcGetProgramLogSize(prog, &lsz);
    char* log = (char*)malloc(lsz + 1);
    if (log) { nvrtcGetProgramLog(prog, log); log[lsz] = 0; fprintf(stderr, "NVRTC log:\n%s\n", log); free(log); }
    nvrtcDestroyProgram(&prog);
    snprintf(err, err_cap, "NVRTC compile failed (%d)", (int)nr); return -1;
  }
  size_t bin_sz = 0;
  int use_cubin = (nvrtcGetCUBINSize(prog, &bin_sz) == NVRTC_SUCCESS && bin_sz > 0);
  if (!use_cubin) {
    if (nvrtcGetPTXSize(prog, &bin_sz) != NVRTC_SUCCESS || bin_sz == 0) {
      nvrtcDestroyProgram(&prog); snprintf(err, err_cap, "NVRTC empty output"); return -1;
    }
  }
  char* bin = (char*)malloc(bin_sz + 1);
  if (!bin) { nvrtcDestroyProgram(&prog); snprintf(err, err_cap, "oom NVRTC output"); return -1; }
  nvrtcResult gr = use_cubin ? nvrtcGetCUBIN(prog, bin) : nvrtcGetPTX(prog, bin);
  nvrtcDestroyProgram(&prog);
  if (gr != NVRTC_SUCCESS) { free(bin); snprintf(err, err_cap, "NVRTC get output failed"); return -1; }
  bin[bin_sz] = 0;
  fprintf(stderr, "[ee-%s] NVRTC compiled %s (sm_%d%d) in %.1f ms\n",
          rt->spec.name, use_cubin ? "CUBIN" : "PTX", rt->sm_maj, rt->sm_min, llb_cc_now_ms() - t0);
  *out_bin = bin;
  *out_sz = bin_sz;
  return 0;
}

static inline void llb_cc_cache_write_atomic(const char* cache_path, const char* bin, size_t bin_sz) {
  if (!cache_path || !cache_path[0] || !bin || bin_sz == 0) return;
  char tmp_path[832];
  snprintf(tmp_path, sizeof tmp_path, "%s.%ld.tmp", cache_path, (long)getpid());
  FILE* cf = fopen(tmp_path, "wb");
  if (!cf) return;
  size_t wr = fwrite(bin, 1, bin_sz, cf);
  int fc = fclose(cf);
  if (wr == bin_sz && fc == 0) {
    if (rename(tmp_path, cache_path) != 0) unlink(tmp_path);
  } else {
    unlink(tmp_path);
  }
}

static inline int llb_cc_nvrtc_load(LlbCcRuntime* rt, char* err, size_t err_cap) {
  char* ext_src = NULL;
  const char* src = rt->spec.embedded_cuh;
  const char* env_cuh = getenv("LLB_EE_CUH_PATH");
  if (env_cuh && *env_cuh) {
    FILE* fp = fopen(env_cuh, "rb");
    if (!fp) { snprintf(err, err_cap, "LLB_EE_CUH_PATH open(%s) failed", env_cuh); return -1; }
    if (fseek(fp, 0, SEEK_END) != 0) { fclose(fp); snprintf(err, err_cap, "LLB_EE_CUH_PATH seek failed"); return -1; }
    long sz = ftell(fp);
    if (sz <= 0 || sz > (64l << 20) || fseek(fp, 0, SEEK_SET) != 0) {
      fclose(fp); snprintf(err, err_cap, "LLB_EE_CUH_PATH invalid size (%ld)", sz); return -1;
    }
    ext_src = (char*)malloc((size_t)sz + 1);
    if (!ext_src || fread(ext_src, 1, (size_t)sz, fp) != (size_t)sz) {
      fclose(fp); free(ext_src); snprintf(err, err_cap, "LLB_EE_CUH_PATH read failed"); return -1;
    }
    ext_src[sz] = 0; fclose(fp); src = ext_src;
    fprintf(stderr, "[ee-%s] using LLB_EE_CUH_PATH=%s (%ld bytes)\n", rt->spec.name, env_cuh, sz);
  }
  if (!src || !*src) { free(ext_src); snprintf(err, err_cap, "empty CUDA kernel source"); return -1; }

  uint64_t h = llb_cc_fnv1a64(src, strlen(src));
  int nv_maj = 0, nv_min = 0;
  (void)nvrtcVersion(&nv_maj, &nv_min);
  char safe_name[64];
  llb_cc_sanitize_name(rt->spec.name, safe_name, sizeof safe_name);
  const char* home = getenv("HOME");
  char cache_dir[512] = {0}, cache_path[768] = {0};
  if (home && *home) {
    snprintf(cache_dir, sizeof cache_dir, "%s/.cache", home); mkdir(cache_dir, 0755);
    snprintf(cache_dir, sizeof cache_dir, "%s/.cache/eureka", home); mkdir(cache_dir, 0755);
    snprintf(cache_dir, sizeof cache_dir, "%s/.cache/eureka/nvrtc", home); mkdir(cache_dir, 0755);
    snprintf(cache_path, sizeof cache_path, "%s/ee-%s-%016llx-sm%d%d-nvrtc%d_%d-%s.bin",
             cache_dir, safe_name, (unsigned long long)h, rt->sm_maj, rt->sm_min,
             nv_maj, nv_min, rt->exact_mode ? "exact" : "fast");
  }

  char* bin = NULL;
  size_t bin_sz = 0;
  int from_cache = 0;
  if (cache_path[0]) {
    FILE* cf = fopen(cache_path, "rb");
    if (cf) {
      if (fseek(cf, 0, SEEK_END) == 0) {
        long sz = ftell(cf);
        if (sz > 64 && sz < (64l << 20) && fseek(cf, 0, SEEK_SET) == 0) {
          bin = (char*)malloc((size_t)sz + 1);
          if (bin && fread(bin, 1, (size_t)sz, cf) == (size_t)sz) {
            bin[sz] = 0; bin_sz = (size_t)sz; from_cache = 1;
          } else { free(bin); bin = NULL; }
        }
      }
      fclose(cf);
    }
  }

  CUresult cr = CUDA_ERROR_UNKNOWN;
  if (from_cache && bin) {
    cr = cuModuleLoadData(&rt->mod, bin);
    free(bin); bin = NULL;
    if (cr != CUDA_SUCCESS) {
      unlink(cache_path);
      from_cache = 0;
    }
  }
  if (!from_cache) {
    if (llb_cc_nvrtc_compile_src(rt, src, &bin, &bin_sz, err, err_cap) != 0) {
      free(ext_src); return -1;
    }
    cr = cuModuleLoadData(&rt->mod, bin);
    if (cr == CUDA_SUCCESS) llb_cc_cache_write_atomic(cache_path, bin, bin_sz);
    free(bin);
  }
  free(ext_src);
  if (llb_cc_ok(cr, "cuModuleLoadData", err, err_cap) != 0) return -1;

  #define CC_GETFN(field, sym) do { \
    if (llb_cc_ok(cuModuleGetFunction(&rt->field, rt->mod, sym), "GetFunction(" sym ")", err, err_cap) != 0) return -1; \
  } while (0)
  CC_GETFN(fn_inc_pos,                   "ee_arch_inc_pos");
  CC_GETFN(fn_embed_lookup,              "ee_arch_embed_lookup");
  CC_GETFN(fn_rmsnorm_q8,                "ee_arch_rmsnorm_q8");
  CC_GETFN(fn_linear_f32,                "ee_arch_linear_f32");
  CC_GETFN(fn_linear_q4_0,               "ee_arch_linear_q4_0");
  CC_GETFN(fn_linear_q8_0,               "ee_arch_linear_q8_0");
  CC_GETFN(fn_linear_q4_k,               "ee_arch_linear_q4_k");
  CC_GETFN(fn_linear_q5_k,               "ee_arch_linear_q5_k");
  CC_GETFN(fn_linear_q6_k,               "ee_arch_linear_q6_k");
  CC_GETFN(fn_qkvg_proj_q4k_m1,          "ee_arch_qkvg_proj_q4k_m1");
  CC_GETFN(fn_qkvg_proj_q8_0_m1,         "ee_arch_qkvg_proj_q8_0_m1");
  CC_GETFN(fn_add_bias,                  "ee_arch_add_bias");
  CC_GETFN(fn_qk_norm_rope_kv_dpos,      "ee_arch_qk_norm_rope_kv_dpos");
  CC_GETFN(fn_flash_decode_dpos,         "ee_arch_flash_decode_dpos");
  CC_GETFN(fn_flash_reduce_gate_q8,      "ee_arch_flash_reduce_gate_q8");
  CC_GETFN(fn_flash_prefill,             "ee_arch_flash_prefill");
  CC_GETFN(fn_flash_prefill_tiled,       "ee_arch_flash_prefill_tiled");
  CC_GETFN(fn_sigmoid_mul_q8,            "ee_arch_sigmoid_mul_q8");
  CC_GETFN(fn_post_norm_res_prenorm_q8,  "ee_arch_post_norm_res_prenorm_q8");
  CC_GETFN(fn_res_prenorm_q8,            "ee_arch_res_prenorm_q8");
  CC_GETFN(fn_ffn_act_q8,                "ee_arch_ffn_act_q8");
  CC_GETFN(fn_ffn_gu_act_q4k_m1,         "ee_arch_ffn_gu_act_q4k_m1");
  CC_GETFN(fn_ffn_gu_act_q8_0_m1,        "ee_arch_ffn_gu_act_q8_0_m1");
  CC_GETFN(fn_gemm_q4k_imma_64x32,       "ee_arch_gemm_q4k_imma_64x32");
  CC_GETFN(fn_gemm_q4k_imma_128x64,      "ee_arch_gemm_q4k_imma_128x64");
  CC_GETFN(fn_gemm_q4k_imma_64x128,      "ee_arch_gemm_q4k_imma_64x128");
  CC_GETFN(fn_gemm_q8_0_imma_128x64,     "ee_arch_gemm_q8_0_imma_128x64");
  CC_GETFN(fn_gemm_q6_k_imma_64x32,      "ee_arch_gemm_q6_k_imma_64x32");
  CC_GETFN(fn_moe_router_topk,           "ee_arch_moe_router_topk");
  CC_GETFN(fn_moe_gu_act_q4_k,           "ee_arch_moe_gu_act_q4_k");
  CC_GETFN(fn_moe_gu_act_q6_k,           "ee_arch_moe_gu_act_q6_k");
  CC_GETFN(fn_moe_gu_act_q8_0,           "ee_arch_moe_gu_act_q8_0");
  CC_GETFN(fn_moe_gu_act_f32,            "ee_arch_moe_gu_act_f32");
  CC_GETFN(fn_moe_gu_act_any,            "ee_arch_moe_gu_act_any");
  CC_GETFN(fn_moe_down_accum_q4_k,       "ee_arch_moe_down_accum_q4_k");
  CC_GETFN(fn_moe_down_accum_q6_k,       "ee_arch_moe_down_accum_q6_k");
  CC_GETFN(fn_moe_down_accum_q8_0,       "ee_arch_moe_down_accum_q8_0");
  CC_GETFN(fn_moe_down_accum_f32,        "ee_arch_moe_down_accum_f32");
  CC_GETFN(fn_moe_down_accum_q45,        "ee_arch_moe_down_accum_q45");
  CC_GETFN(fn_shexp_gate_mul,            "ee_arch_shexp_gate_mul");
  CC_GETFN(fn_scale_softcap_argmax_part, "ee_arch_scale_softcap_argmax_part");
  CC_GETFN(fn_argmax_merge,              "ee_arch_argmax_merge");
  #undef CC_GETFN

  #define CC_GETFN_OPT(field, sym) do { \
    CUfunction _opt_fn = NULL; \
    if (cuModuleGetFunction(&_opt_fn, rt->mod, sym) == CUDA_SUCCESS) rt->field = _opt_fn; \
    else rt->field = NULL; \
  } while (0)
  CC_GETFN_OPT(fn_moe_build_tiles,              "ee_arch_moe_build_tiles");
  CC_GETFN_OPT(fn_moe_grouped_gu_act_imma_t32,  "ee_arch_moe_grouped_gu_act_imma_t32");
  CC_GETFN_OPT(fn_moe_grouped_gu_act_imma_t64,  "ee_arch_moe_grouped_gu_act_imma_t64");
  CC_GETFN_OPT(fn_moe_grouped_down_imma_det_t32,"ee_arch_moe_grouped_down_imma_det_t32");
  CC_GETFN_OPT(fn_moe_grouped_down_imma_det_t64,"ee_arch_moe_grouped_down_imma_det_t64");
  CC_GETFN_OPT(fn_moe_slot_reduce,              "ee_arch_moe_slot_reduce");
  CC_GETFN_OPT(fn_moe_gu_f32_m1_q4k,            "ee_arch_moe_gu_f32_m1_q4k");
  CC_GETFN_OPT(fn_moe_gu_f32_m1_q6k,            "ee_arch_moe_gu_f32_m1_q6k");
  CC_GETFN_OPT(fn_moe_gu_f32_m1_q8_0,           "ee_arch_moe_gu_f32_m1_q8_0");
  CC_GETFN_OPT(fn_quant_f32_to_q8_1,            "ee_arch_quant_f32_to_q8_1");
  CC_GETFN_OPT(fn_moe_down_esb_m1_q4k,          "ee_arch_moe_down_esb_m1_q4k");
  CC_GETFN_OPT(fn_moe_down_esb_m1_q6k,          "ee_arch_moe_down_esb_m1_q6k");
  CC_GETFN_OPT(fn_moe_down_esb_m1_q8_0,         "ee_arch_moe_down_esb_m1_q8_0");
  CC_GETFN_OPT(fn_qkvg_proj_mixed_m1,           "ee_arch_qkvg_proj_mixed_m1");
  CC_GETFN_OPT(fn_gemm_q4k_imma_128x64_2s,      "ee_arch_gemm_q4k_imma_128x64_2s");
  CC_GETFN_OPT(fn_gemm_q8_0_imma_128x64_2s,     "ee_arch_gemm_q8_0_imma_128x64_2s");
  CC_GETFN_OPT(fn_gemm_q6_k_imma_128x64_2s,     "ee_arch_gemm_q6_k_imma_128x64_2s");
  CC_GETFN_OPT(fn_flash_prefill_hmma,           "ee_arch_flash_prefill_hmma");
  CC_GETFN_OPT(fn_gemm_qkvg_imma_128x64_2s,     "ee_arch_gemm_qkvg_imma_128x64_2s");
  CC_GETFN_OPT(fn_qk_norm_rope_kv_dpos_f32,     "ee_arch_qk_norm_rope_kv_dpos_f32");
  #undef CC_GETFN_OPT
  if (llb_cc_r8_load_fns(rt, err, err_cap) != 0) return -1;
  return 0;
}

typedef struct { const LlbCgTensor* src; LlbCcTensor* dst; } LlbCcUpload;
static inline int llb_cc_cmp_up(const void* a, const void* b) {
  const LlbCcUpload *x = (const LlbCcUpload*)a, *y = (const LlbCcUpload*)b;
  return (x->src->abs_off < y->src->abs_off) ? -1 : (x->src->abs_off > y->src->abs_off);
}

static inline int llb_cc_init_r5(LlbCcRuntime* rt, const LlbArchSpec* spec, const LlbScheduleSpec* sched_in,
                                 const LlbGraphPlanSpec* gplan_in,
                                 const char* gguf_path, int ctx_cap, int exact_mode, int no_graph,
                                 int prof_enabled, char* err, size_t err_cap) {
  memset(rt, 0, sizeof(*rt));
  rt->spec = *spec;
  if (sched_in) {
    rt->sched = *sched_in;
  } else {
    LlbScheduleSpec def = LLB_SCHEDULE_DEFAULT;
    rt->sched = def;
  }
  if (gplan_in) {
    rt->gplan = *gplan_in;
  } else {
    LlbGraphPlanSpec gdef = LLB_GRAPH_PLAN_DEFAULT;
    rt->gplan = gdef;
  }
  if (rt->sched.q4k_imma_min_m < 1) rt->sched.q4k_imma_min_m = 8;
  if (rt->sched.q4k_imma_128_min_m < rt->sched.q4k_imma_min_m) rt->sched.q4k_imma_128_min_m = rt->sched.q4k_imma_min_m;
  if (rt->sched.q8_imma_min_m < 1) rt->sched.q8_imma_min_m = 8;
  if (rt->sched.q6k_imma_min_m < 1) rt->sched.q6k_imma_min_m = 8;
  if (rt->sched.attn_prefill_tiled_min_m < 1) rt->sched.attn_prefill_tiled_min_m = 16;
  rt->eff_split_k = (rt->sched.flash_decode_split_k >= 1 && rt->sched.flash_decode_split_k <= LLB_CC_SPLIT_K)
                        ? rt->sched.flash_decode_split_k
                        : LLB_CC_SPLIT_K;
  rt->exact_mode = exact_mode;
  rt->prof_enabled = prof_enabled ? 1 : 0;
  // CUDA events cannot time sub-stages inside a captured CUgraph: run eager async events when profiling
  rt->use_graph = (!no_graph && !exact_mode && !rt->prof_enabled);

  if (llb_cg_open(&rt->meta, gguf_path, err, err_cap) != 0) return -1;
  if (spec->post_norm_eps > 0.0f) rt->meta.hp.post_norm_eps = spec->post_norm_eps;
  const LlbCgHParams* hp = &rt->meta.hp;

  // Fail-closed architecture, geometry & unsupported-feature checks BEFORE touching GPU
  if (hp->unsupported_moe_gating_func != 0) {
    snprintf(err, err_cap, "unsupported MoE expert_gating_func enum=%d (supported: 1=softmax, 2=sigmoid)",
             hp->unsupported_moe_gating_func);
    return -1;
  }
  if (hp->expert_group_count > 1) {
    snprintf(err, err_cap, "unsupported grouped-routing MoE (expert_group_count=%d > 1)", hp->expert_group_count);
    return -1;
  }
  if (hp->n_deepstack_layers > 0) {
    snprintf(err, err_cap, "unsupported n_deepstack_layers=%d > 0", hp->n_deepstack_layers);
    return -1;
  }

  int is_gdn_model = llb_cg_is_gdn_model(hp);
  int gguf_has_moe_tensors = 0;
  for (size_t i = 0; i < rt->meta.n_tensors; i++) {
    const char* tn = rt->meta.tensors[i].name;
    if (llb_cc_r8_is_non_trunk_tensor(hp, tn)) continue;
    if (strstr(tn, "exp_probs_b") || strstr(tn, "ffn_gate_up_exps") ||
        strstr(tn, "ffn_gate_inp.bias") || strstr(tn, "_exps.bias") || strstr(tn, "_shexp.bias")) {
      snprintf(err, err_cap, "unsupported MoE auxiliary tensor: %s", tn); return -1;
    }
    if (strstr(tn, "shortconv") || strstr(tn, "rope_freqs") ||
        (!is_gdn_model && (strstr(tn, "ssm_") || strstr(tn, "conv1d")))) {
      snprintf(err, err_cap, "unsupported SSM/Conv/RoPE-freqs tensor: %s", tn); return -1;
    }
    if (strstr(tn, "_exps") || strstr(tn, "ffn_gate_inp")) gguf_has_moe_tensors = 1;
  }

  int gguf_is_moe = (hp->n_experts > 0 || hp->n_experts_used > 0 || gguf_has_moe_tensors);
  int spec_is_moe = (spec->n_experts > 0);
  if (gguf_is_moe && !spec_is_moe) {
    snprintf(err, err_cap, "unsupported MoE model in dense binary (experts=%d/%d; recompile with MoE recipe)",
             hp->n_experts_used, hp->n_experts);
    return -1;
  }
  if (!gguf_is_moe && spec_is_moe) {
    snprintf(err, err_cap, "MoE binary (spec.n_experts=%d) cannot load dense GGUF", spec->n_experts);
    return -1;
  }
  rt->is_moe = gguf_is_moe;
  if (rt->is_moe) {
    rt->eff_n_experts = hp->n_experts > 0 ? hp->n_experts : spec->n_experts;
    rt->eff_topk = hp->n_experts_used > 0 ? hp->n_experts_used : spec->n_experts_used;
    if (hp->n_experts > 0 && spec->n_experts > 0 && hp->n_experts != spec->n_experts) {
      snprintf(err, err_cap, "MoE n_experts mismatch (gguf=%d vs spec=%d)", hp->n_experts, spec->n_experts); return -1;
    }
    if (hp->n_experts_used > 0 && spec->n_experts_used > 0 && hp->n_experts_used != spec->n_experts_used) {
      snprintf(err, err_cap, "MoE n_experts_used mismatch (gguf=%d vs spec=%d)", hp->n_experts_used, spec->n_experts_used); return -1;
    }
    if (rt->eff_n_experts <= 0 || rt->eff_n_experts > 512) {
      snprintf(err, err_cap, "unsupported MoE n_experts=%d (supported: 1..512)", rt->eff_n_experts); return -1;
    }
    if (rt->eff_topk <= 0 || rt->eff_topk > rt->eff_n_experts || rt->eff_topk > 64) {
      snprintf(err, err_cap, "unsupported MoE topk=%d (n_experts=%d, max=64)", rt->eff_topk, rt->eff_n_experts); return -1;
    }
    rt->eff_exp_ff = hp->expert_ffn_dim > 0 ? hp->expert_ffn_dim
                     : (spec->expert_ffn_dim > 0 ? spec->expert_ffn_dim : hp->n_ff);
    if (rt->eff_exp_ff <= 0 || (rt->eff_exp_ff & 31) != 0) {
      snprintf(err, err_cap, "unsupported MoE expert_ffn_dim=%d (must be positive multiple of 32)", rt->eff_exp_ff); return -1;
    }
    if (spec->expert_ffn_dim > 0 && hp->expert_ffn_dim > 0 && spec->expert_ffn_dim != hp->expert_ffn_dim) {
      snprintf(err, err_cap, "MoE expert_ffn_dim mismatch (gguf=%d vs spec=%d)", hp->expert_ffn_dim, spec->expert_ffn_dim); return -1;
    }
    rt->eff_shexp_ff = hp->shared_expert_ffn_dim > 0 ? hp->shared_expert_ffn_dim : spec->shared_expert_ffn_dim;
    if (rt->eff_shexp_ff < 0 || (rt->eff_shexp_ff > 0 && (rt->eff_shexp_ff & 31) != 0)) {
      snprintf(err, err_cap, "unsupported shared_expert_ffn_dim=%d (must be multiple of 32)", rt->eff_shexp_ff); return -1;
    }
    if (spec->shared_expert_gate && rt->eff_shexp_ff <= 0) {
      snprintf(err, err_cap, "spec.shared_expert_gate=1 requires shared_expert_ffn_dim > 0"); return -1;
    }
    rt->eff_moe_gating = hp->has_moe_gating_func ? hp->moe_gating_func : spec->moe_gating_func;
    rt->eff_moe_norm_topk = spec->moe_norm_topk_prob;
    rt->eff_ew_scale = hp->has_expert_weights_scale ? hp->expert_weights_scale
                       : ((spec->expert_weights_scale > 0.0f) ? spec->expert_weights_scale : 1.0f);
  }

  int has_r8_256_cuh = (spec->embedded_cuh && strstr(spec->embedded_cuh, "ee_r8_flash_prefill_256") != NULL);
  int allow_r8_256 = (is_gdn_model || hp->attn_q_interleaved_gate || has_r8_256_cuh);
  int max_hd = allow_r8_256 ? 256 : 128;
  if (hp->head_dim <= 0 || hp->head_dim > max_hd || (hp->head_dim & 31) != 0) {
    snprintf(err, err_cap, "unsupported head_dim=%d (supported: 32..%d, multiple of 32)", hp->head_dim, max_hd); return -1;
  }
  if (hp->value_head_dim != hp->head_dim) {
    snprintf(err, err_cap, "unsupported value_head_dim=%d != key head_dim=%d", hp->value_head_dim, hp->head_dim); return -1;
  }
  if (hp->rope_dim != hp->head_dim && spec->rope_style != 2) {
    if (!allow_r8_256 || hp->rope_dim <= 0 || hp->rope_dim > hp->head_dim || (hp->rope_dim & 1) != 0) {
      snprintf(err, err_cap, "unsupported partial RoPE (rope_dim=%d != head_dim=%d)", hp->rope_dim, hp->head_dim); return -1;
    }
  }
  if (is_gdn_model) {
    if (hp->ssm_conv_kernel != 4 || hp->ssm_state_size <= 0 || (hp->ssm_state_size & 31) != 0 ||
        hp->ssm_group_count <= 0 || hp->ssm_time_step_rank <= 0 || hp->ssm_time_step_rank > 256 ||
        (hp->ssm_time_step_rank % hp->ssm_group_count) != 0) {
      snprintf(err, err_cap, "unsupported GDN dims conv=%d ds=%d nk=%d nv=%d",
               hp->ssm_conv_kernel, hp->ssm_state_size, hp->ssm_group_count, hp->ssm_time_step_rank);
      return -1;
    }
  }
  if (hp->has_rope_scaling) {
    snprintf(err, err_cap, "unsupported RoPE scaling"); return -1;
  }
  if (hp->attn_logit_softcapping > 0.0f) {
    snprintf(err, err_cap, "unsupported attention.logit_softcapping=%.3f", hp->attn_logit_softcapping); return -1;
  }
  if (hp->n_head <= 0 || hp->n_head_kv <= 0 || (hp->n_head % hp->n_head_kv) != 0) {
    snprintf(err, err_cap, "invalid GQA heads H=%d n_kv=%d", hp->n_head, hp->n_head_kv); return -1;
  }
  if (hp->n_embd <= 0 || (hp->n_embd & 31) != 0) {
    snprintf(err, err_cap, "unsupported D=%d (must be positive multiple of 32)", hp->n_embd); return -1;
  }
  if (!rt->is_moe && (hp->n_ff <= 0 || (hp->n_ff & 31) != 0)) {
    snprintf(err, err_cap, "unsupported FF=%d (must be positive multiple of 32)", hp->n_ff); return -1;
  }
  uint64_t D_u = (uint64_t)hp->n_embd, FF_u = (uint64_t)hp->n_ff, V_u = (uint64_t)hp->n_vocab;
  uint64_t NQ_u = (uint64_t)hp->n_head * (uint64_t)hp->head_dim;
  uint64_t NKV_u = (uint64_t)hp->n_head_kv * (uint64_t)hp->head_dim;
  if ((NQ_u & 31ull) != 0) {
    snprintf(err, err_cap, "unsupported NQ=%llu (must be multiple of 32)", (unsigned long long)NQ_u); return -1;
  }

  int skip_kv = (ctx_cap < 0);
  int req_ctx = (ctx_cap == -1) ? 4096 : (ctx_cap < -1 ? -ctx_cap : ctx_cap);
  rt->ctx_cap = req_ctx > 0 ? req_ctx : 4096;
  if (hp->n_ctx > 0 && rt->ctx_cap > hp->n_ctx) rt->ctx_cap = hp->n_ctx;

  if (llb_cc_ok(cuInit(0), "cuInit", err, err_cap) != 0) return -1;
  if (llb_cc_ok(cuDeviceGet(&rt->dev, 0), "cuDeviceGet", err, err_cap) != 0) return -1;
  if (cuDeviceGetName(rt->device_name, (int)sizeof(rt->device_name), rt->dev) != CUDA_SUCCESS) {
    snprintf(rt->device_name, sizeof rt->device_name, "CUDA GPU");
  }
#if defined(CUDA_VERSION) && (CUDA_VERSION >= 13000)
  if (llb_cc_ok(cuCtxCreate(&rt->ctx, NULL, 0, rt->dev), "cuCtxCreate", err, err_cap) != 0) return -1;
#else
  if (llb_cc_ok(cuCtxCreate(&rt->ctx, 0, rt->dev), "cuCtxCreate", err, err_cap) != 0) return -1;
#endif
  if (llb_cc_ok(cuStreamCreate(&rt->stream, CU_STREAM_NON_BLOCKING), "cuStreamCreate", err, err_cap) != 0) return -1;
  cuDeviceGetAttribute(&rt->sm_maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, rt->dev);
  cuDeviceGetAttribute(&rt->sm_min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, rt->dev);
  if (llb_cc_nvrtc_load(rt, err, err_cap) != 0) return -1;
  if (llb_cc_r8_validate_kernels(rt, err, err_cap) != 0) return -1;

  LlbCcR8Upload* jobs = (LlbCcR8Upload*)calloc((size_t)(hp->n_layer * 28 + 16), sizeof(LlbCcR8Upload));
  if (!jobs) { snprintf(err, err_cap, "oom jobs"); return -1; }
  int nj = 0;
  #define CC_BIND_1D_F32(nm, dp, len) do { \
    const LlbCgTensor* _t = llb_cg_find(&rt->meta, nm); \
    if (!_t) { free(jobs); snprintf(err, err_cap, "missing tensor: %s", nm); return -1; } \
    if (_t->ty != LLB_TY_F32 || _t->nd != 1 || _t->ne[0] != (uint64_t)(len)) { \
      free(jobs); snprintf(err, err_cap, "invalid 1D F32 tensor %s (ty=%u nd=%u ne0=%llu expected %llu)", \
                           nm, _t->ty, _t->nd, (unsigned long long)_t->ne[0], (unsigned long long)(len)); return -1; \
    } \
    jobs[nj].src = _t; jobs[nj].dst = (dp); jobs[nj].dst_r8 = NULL; nj++; \
  } while (0)
  #define CC_BIND_OPT_1D_F32(nm, dp, len) do { \
    const LlbCgTensor* _t = llb_cg_find(&rt->meta, nm); \
    if (_t) { \
      if (_t->ty != LLB_TY_F32 || _t->nd != 1 || _t->ne[0] != (uint64_t)(len)) { \
        free(jobs); snprintf(err, err_cap, "invalid 1D F32 bias %s (ty=%u nd=%u ne0=%llu expected %llu)", \
                             nm, _t->ty, _t->nd, (unsigned long long)_t->ne[0], (unsigned long long)(len)); return -1; \
      } \
      jobs[nj].src = _t; jobs[nj].dst = (dp); jobs[nj].dst_r8 = NULL; nj++; \
    } \
  } while (0)
  #define CC_BIND_2D_W(nm, dp, k_exp, n_exp) do { \
    const LlbCgTensor* _t = llb_cg_find(&rt->meta, nm); \
    if (!_t) { free(jobs); snprintf(err, err_cap, "missing tensor: %s", nm); return -1; } \
    if (!llb_cc_is_weight_ty(_t->ty)) { \
      free(jobs); snprintf(err, err_cap, "unsupported weight dtype ty=%u on tensor %s", _t->ty, nm); return -1; \
    } \
    if (_t->nd != 2 || _t->ne[0] != (uint64_t)(k_exp) || _t->ne[1] != (uint64_t)(n_exp)) { \
      free(jobs); snprintf(err, err_cap, "shape mismatch on %s (got [%llu,%llu], expected [%llu,%llu])", \
                           nm, (unsigned long long)_t->ne[0], (unsigned long long)_t->ne[1], \
                           (unsigned long long)(k_exp), (unsigned long long)(n_exp)); return -1; \
    } \
    if (!llb_cc_check_k_align(_t->ty, _t->ne[0])) { \
      free(jobs); snprintf(err, err_cap, "unaligned K=%llu for quant ty=%u on %s", \
                           (unsigned long long)_t->ne[0], _t->ty, nm); return -1; \
    } \
    (dp)->stride = 0; \
    jobs[nj].src = _t; jobs[nj].dst = (dp); jobs[nj].dst_r8 = NULL; nj++; \
  } while (0)
  #define CC_BIND_3D_EXP(nm, dp, k_exp, n_exp, e_exp) do { \
    const LlbCgTensor* _t = llb_cg_find(&rt->meta, nm); \
    if (!_t) { free(jobs); snprintf(err, err_cap, "missing MoE tensor: %s", nm); return -1; } \
    if (!llb_cc_is_weight_ty(_t->ty)) { \
      free(jobs); snprintf(err, err_cap, "unsupported MoE weight dtype ty=%u on tensor %s", _t->ty, nm); return -1; \
    } \
    if (!llb_cc_check_k_align(_t->ty, (uint64_t)(k_exp))) { \
      free(jobs); snprintf(err, err_cap, "unaligned MoE K=%llu for quant ty=%u on %s", \
                           (unsigned long long)(k_exp), _t->ty, nm); return -1; \
    } \
    uint64_t _st = llb_cg_expert_stride(_t, (uint64_t)(k_exp), (uint64_t)(n_exp), (uint64_t)(e_exp)); \
    if (_st == 0) { \
      free(jobs); snprintf(err, err_cap, "invalid 3D MoE tensor %s (nd=%u got [%llu,%llu,%llu], expected [%llu,%llu,%llu])", \
                           nm, _t->nd, (unsigned long long)_t->ne[0], (unsigned long long)_t->ne[1], (unsigned long long)_t->ne[2], \
                           (unsigned long long)(k_exp), (unsigned long long)(n_exp), (unsigned long long)(e_exp)); return -1; \
    } \
    (dp)->stride = _st; \
    jobs[nj].src = _t; jobs[nj].dst = (dp); jobs[nj].dst_r8 = NULL; nj++; \
  } while (0)
  #define CC_BIND_R8_1D_F32(nm, dp, len) do { \
    const LlbCgTensor* _t = llb_cg_find(&rt->meta, nm); \
    if (!_t) { free(jobs); snprintf(err, err_cap, "missing GDN tensor: %s", nm); return -1; } \
    if (_t->ty != LLB_TY_F32 || _t->nd != 1 || _t->ne[0] != (uint64_t)(len)) { \
      free(jobs); snprintf(err, err_cap, "invalid GDN 1D F32 tensor %s", nm); return -1; \
    } \
    jobs[nj].src = _t; jobs[nj].dst = NULL; jobs[nj].dst_r8 = (dp); nj++; \
  } while (0)
  #define CC_BIND_R8_2D_F32(nm, dp, ne0_exp, ne1_exp) do { \
    const LlbCgTensor* _t = llb_cg_find(&rt->meta, nm); \
    if (!_t) { free(jobs); snprintf(err, err_cap, "missing GDN tensor: %s", nm); return -1; } \
    if (_t->ty != LLB_TY_F32 || _t->nd != 2 || _t->ne[0] != (uint64_t)(ne0_exp) || _t->ne[1] != (uint64_t)(ne1_exp)) { \
      free(jobs); snprintf(err, err_cap, "invalid GDN 2D F32 tensor %s", nm); return -1; \
    } \
    jobs[nj].src = _t; jobs[nj].dst = NULL; jobs[nj].dst_r8 = (dp); nj++; \
  } while (0)
  #define CC_BIND_R8_2D_W(nm, dp, k_exp, n_exp) do { \
    const LlbCgTensor* _t = llb_cg_find(&rt->meta, nm); \
    if (!_t) { free(jobs); snprintf(err, err_cap, "missing GDN tensor: %s", nm); return -1; } \
    if (!llb_cc_is_weight_ty(_t->ty)) { \
      free(jobs); snprintf(err, err_cap, "unsupported GDN weight dtype ty=%u on %s", _t->ty, nm); return -1; \
    } \
    if (_t->nd != 2 || _t->ne[0] != (uint64_t)(k_exp) || _t->ne[1] != (uint64_t)(n_exp)) { \
      free(jobs); snprintf(err, err_cap, "shape mismatch on %s (got [%llu,%llu], expected [%llu,%llu])", \
                           nm, (unsigned long long)_t->ne[0], (unsigned long long)_t->ne[1], \
                           (unsigned long long)(k_exp), (unsigned long long)(n_exp)); return -1; \
    } \
    if (!llb_cc_check_k_align(_t->ty, _t->ne[0])) { \
      free(jobs); snprintf(err, err_cap, "unaligned K=%llu for quant ty=%u on %s", \
                           (unsigned long long)_t->ne[0], _t->ty, nm); return -1; \
    } \
    (dp)->stride = 0; \
    jobs[nj].src = _t; jobs[nj].dst = NULL; jobs[nj].dst_r8 = (dp); nj++; \
  } while (0)

  CC_BIND_2D_W("token_embd.weight", &rt->tok_embd, D_u, V_u);
  CC_BIND_1D_F32("output_norm.weight", &rt->output_norm, D_u);
  if (llb_cg_find(&rt->meta, "output.weight")) {
    CC_BIND_2D_W("output.weight", &rt->output, D_u, V_u);
  } else if (spec->tied_embeddings) {
    rt->output.ptr = 0; // aliased to tok_embd after upload
  } else {
    free(jobs); snprintf(err, err_cap, "missing output.weight (and tied_embeddings=0)"); return -1;
  }

  int n_gdn_layers = 0, n_full_attn_layers = 0;
  for (int il = 0; il < hp->n_layer; il++) {
    if (llb_cg_is_gdn_layer(hp, il)) n_gdn_layers++;
    else n_full_attn_layers++;
  }
  rt->r8.n_gdn_layers = n_gdn_layers;
  rt->r8.n_full_attn_layers = n_full_attn_layers;
  if (n_gdn_layers > 0) {
    rt->r8.gdn_layers = (LlbCcR8GdnLayer*)calloc((size_t)n_gdn_layers, sizeof(LlbCcR8GdnLayer));
    if (!rt->r8.gdn_layers) { free(jobs); snprintf(err, err_cap, "oom gdn_layers"); return -1; }
  }
  uint64_t gdn_nk_u = (uint64_t)hp->ssm_group_count;
  uint64_t gdn_nv_u = (uint64_t)hp->ssm_time_step_rank;
  uint64_t gdn_ds_u = (uint64_t)hp->ssm_state_size;
  uint64_t gdn_vdim_u = gdn_nv_u * gdn_ds_u;
  uint64_t gdn_cdim_u = 2ull * gdn_nk_u * gdn_ds_u + gdn_vdim_u;

  int any_shexp_seen = 0, any_no_shexp_seen = 0, gdn_cur = 0;
  for (int il = 0; il < hp->n_layer; il++) {
    char nm[128];
    LlbCcLayer* L = &rt->layers[il];
    L->is_gdn = llb_cg_is_gdn_layer(hp, il);
    L->gdn_idx = L->is_gdn ? gdn_cur++ : -1;
    L->is_swa = (hp->sliding_window > 0) ? (hp->has_swa_pattern ? (int)hp->is_swa[il] : 1) : 0;
    L->use_rope = (spec->rope_style == 2) ? 0 : (spec->rope_swa_only ? L->is_swa : 1);
    L->is_moe = rt->is_moe;
    snprintf(nm, sizeof nm, "blk.%d.attn_norm.weight", il); CC_BIND_1D_F32(nm, &L->attn_norm, D_u);
    if (L->is_gdn) {
      LlbCcR8GdnLayer* G = &rt->r8.gdn_layers[L->gdn_idx];
      snprintf(nm, sizeof nm, "blk.%d.attn_qkv.weight", il);   CC_BIND_R8_2D_W(nm, &G->attn_qkv, D_u, gdn_cdim_u);
      snprintf(nm, sizeof nm, "blk.%d.attn_gate.weight", il);  CC_BIND_R8_2D_W(nm, &G->attn_gate, D_u, gdn_vdim_u);
      snprintf(nm, sizeof nm, "blk.%d.ssm_beta.weight", il);   CC_BIND_R8_2D_W(nm, &G->ssm_beta, D_u, gdn_nv_u);
      snprintf(nm, sizeof nm, "blk.%d.ssm_alpha.weight", il);  CC_BIND_R8_2D_W(nm, &G->ssm_alpha, D_u, gdn_nv_u);
      snprintf(nm, sizeof nm, "blk.%d.ssm_conv1d.weight", il); CC_BIND_R8_2D_F32(nm, &G->ssm_conv1d, (uint64_t)hp->ssm_conv_kernel, gdn_cdim_u);
      snprintf(nm, sizeof nm, "blk.%d.ssm_dt.bias", il);       CC_BIND_R8_1D_F32(nm, &G->ssm_dt_bias, gdn_nv_u);
      snprintf(nm, sizeof nm, "blk.%d.ssm_a", il);             CC_BIND_R8_1D_F32(nm, &G->ssm_a, gdn_nv_u);
      snprintf(nm, sizeof nm, "blk.%d.ssm_norm.weight", il);   CC_BIND_R8_1D_F32(nm, &G->ssm_norm, gdn_ds_u);
      snprintf(nm, sizeof nm, "blk.%d.ssm_out.weight", il);    CC_BIND_R8_2D_W(nm, &G->ssm_out, gdn_vdim_u, D_u);
    } else {
      uint64_t q_rows_u = hp->attn_q_interleaved_gate ? (2ull * NQ_u) : NQ_u;
      snprintf(nm, sizeof nm, "blk.%d.attn_q.weight", il);      CC_BIND_2D_W(nm, &L->wq, D_u, q_rows_u);
      snprintf(nm, sizeof nm, "blk.%d.attn_k.weight", il);      CC_BIND_2D_W(nm, &L->wk, D_u, NKV_u);
      snprintf(nm, sizeof nm, "blk.%d.attn_v.weight", il);      CC_BIND_2D_W(nm, &L->wv, D_u, NKV_u);
      snprintf(nm, sizeof nm, "blk.%d.attn_output.weight", il); CC_BIND_2D_W(nm, &L->wo, NQ_u, D_u);
    }
    if (is_gdn_model && !spec->sandwich_norm) {
      snprintf(nm, sizeof nm, "blk.%d.post_attention_norm.weight", il); CC_BIND_1D_F32(nm, &L->ffn_norm, D_u);
    } else {
      snprintf(nm, sizeof nm, "blk.%d.ffn_norm.weight", il); CC_BIND_1D_F32(nm, &L->ffn_norm, D_u);
    }
    if (L->is_moe) {
      uint64_t E_u = (uint64_t)rt->eff_n_experts, EFF_u = (uint64_t)rt->eff_exp_ff;
      snprintf(nm, sizeof nm, "blk.%d.ffn_gate_inp.weight", il);  CC_BIND_2D_W(nm, &L->ffn_gate_inp, D_u, E_u);
      snprintf(nm, sizeof nm, "blk.%d.ffn_gate_exps.weight", il); CC_BIND_3D_EXP(nm, &L->ffn_gate_exps, D_u, EFF_u, E_u);
      snprintf(nm, sizeof nm, "blk.%d.ffn_up_exps.weight", il);   CC_BIND_3D_EXP(nm, &L->ffn_up_exps,   D_u, EFF_u, E_u);
      snprintf(nm, sizeof nm, "blk.%d.ffn_down_exps.weight", il); CC_BIND_3D_EXP(nm, &L->ffn_down_exps, EFF_u, D_u, E_u);
      snprintf(nm, sizeof nm, "blk.%d.ffn_gate_shexp.weight", il);
      if (llb_cg_find(&rt->meta, nm)) {
        if (rt->eff_shexp_ff <= 0) {
          free(jobs); snprintf(err, err_cap, "found %s but shared_expert_ffn_dim=0", nm); return -1;
        }
        uint64_t SFF_u = (uint64_t)rt->eff_shexp_ff;
        L->has_shexp = 1;
        any_shexp_seen = 1;
        CC_BIND_2D_W(nm, &L->ffn_gate_shexp, D_u, SFF_u);
        snprintf(nm, sizeof nm, "blk.%d.ffn_up_shexp.weight", il);   CC_BIND_2D_W(nm, &L->ffn_up_shexp,   D_u, SFF_u);
        snprintf(nm, sizeof nm, "blk.%d.ffn_down_shexp.weight", il); CC_BIND_2D_W(nm, &L->ffn_down_shexp, SFF_u, D_u);
        snprintf(nm, sizeof nm, "blk.%d.ffn_gate_inp_shexp.weight", il);
        const LlbCgTensor* sgt = llb_cg_find(&rt->meta, nm);
        if (sgt) {
          int ok_sh = (sgt->ty == LLB_TY_F32) &&
                      ((sgt->nd == 1 && sgt->ne[0] == D_u) || (sgt->nd == 2 && sgt->ne[0] == D_u && sgt->ne[1] == 1ull));
          if (!ok_sh) {
            free(jobs); snprintf(err, err_cap, "invalid shared expert gate tensor %s", nm); return -1;
          }
          jobs[nj].src = sgt; jobs[nj].dst = &L->ffn_gate_inp_shexp; nj++;
        } else if (spec->shared_expert_gate) {
          free(jobs); snprintf(err, err_cap, "spec.shared_expert_gate=1 but missing %s", nm); return -1;
        }
      } else {
        any_no_shexp_seen = 1;
        if (spec->shared_expert_ffn_dim > 0 || spec->shared_expert_gate) {
          free(jobs); snprintf(err, err_cap, "spec requires shared expert (ffn_dim=%d gate=%d) but missing %s",
                               spec->shared_expert_ffn_dim, spec->shared_expert_gate, nm); return -1;
        }
      }
    } else {
      snprintf(nm, sizeof nm, "blk.%d.ffn_gate.weight", il); CC_BIND_2D_W(nm, &L->ffn_gate, D_u, FF_u);
      snprintf(nm, sizeof nm, "blk.%d.ffn_up.weight", il);   CC_BIND_2D_W(nm, &L->ffn_up,   D_u, FF_u);
      snprintf(nm, sizeof nm, "blk.%d.ffn_down.weight", il); CC_BIND_2D_W(nm, &L->ffn_down, FF_u, D_u);
    }
    if (spec->sandwich_norm) {
      snprintf(nm, sizeof nm, "blk.%d.post_attention_norm.weight", il); CC_BIND_1D_F32(nm, &L->attn_post_norm, D_u);
      snprintf(nm, sizeof nm, "blk.%d.post_ffw_norm.weight", il);       CC_BIND_1D_F32(nm, &L->ffn_post_norm, D_u);
    }
    if (!L->is_gdn) {
      if (spec->qkv_bias) {
        snprintf(nm, sizeof nm, "blk.%d.attn_q.bias", il); CC_BIND_OPT_1D_F32(nm, &L->bq, NQ_u);
        snprintf(nm, sizeof nm, "blk.%d.attn_k.bias", il); CC_BIND_OPT_1D_F32(nm, &L->bk, NKV_u);
        snprintf(nm, sizeof nm, "blk.%d.attn_v.bias", il); CC_BIND_OPT_1D_F32(nm, &L->bv, NKV_u);
      }
      if (spec->qk_norm) {
        snprintf(nm, sizeof nm, "blk.%d.attn_q_norm.weight", il); CC_BIND_1D_F32(nm, &L->attn_q_norm, (uint64_t)hp->head_dim);
        snprintf(nm, sizeof nm, "blk.%d.attn_k_norm.weight", il); CC_BIND_1D_F32(nm, &L->attn_k_norm, (uint64_t)hp->head_dim);
      }
      if (spec->attn_out_gate && !hp->attn_q_interleaved_gate) {
        snprintf(nm, sizeof nm, "blk.%d.attn_gate.weight", il); CC_BIND_2D_W(nm, &L->wgate, D_u, NQ_u);
      }
    }
  }
  if (any_shexp_seen && any_no_shexp_seen) {
    free(jobs); snprintf(err, err_cap, "inconsistent shared expert presence across layers"); return -1;
  }
  #undef CC_BIND_1D_F32
  #undef CC_BIND_OPT_1D_F32
  #undef CC_BIND_2D_W
  #undef CC_BIND_3D_EXP
  #undef CC_BIND_R8_1D_F32
  #undef CC_BIND_R8_2D_F32
  #undef CC_BIND_R8_2D_W

  qsort(jobs, (size_t)nj, sizeof(LlbCcR8Upload), llb_cc_r8_cmp_up);
  int r8_upload_used = llb_cc_r8_is_active(rt);
  if (r8_upload_used) {
    if (llb_cc_r8_upload_jobs(rt, jobs, nj, err, err_cap) != 0) { free(jobs); return -1; }
    free(jobs);
  } else {
    size_t stage_cap = 64u << 20;
    uint8_t* stage = (uint8_t*)malloc(stage_cap);
    if (!stage) { free(jobs); snprintf(err, err_cap, "oom stage"); return -1; }
    double t_up = llb_cc_now_ms();
    for (int i = 0; i < nj; i++) {
      const LlbCgTensor* src = jobs[i].src;
      LlbCcTensor* dst = jobs[i].dst;
      uint64_t sz = src->bytes;
      dst->ty = src->ty; dst->bytes = sz;
      if (llb_cc_ok(cuMemAlloc(&dst->ptr, sz ? sz : 16), "cuMemAlloc(w)", err, err_cap) != 0) {
        free(stage); free(jobs); return -1;
      }
      rt->vram_weights_bytes += sz;
      uint64_t done = 0;
      while (done < sz) {
        size_t chunk = (sz - done) < stage_cap ? (size_t)(sz - done) : stage_cap;
        if (llb_cg_pread_exact(rt->meta.fds[src->file_idx], stage, chunk, src->abs_off + done) != 0) {
          free(stage); free(jobs); snprintf(err, err_cap, "pread %s failed", src->name); return -1;
        }
        if (llb_cc_ok(cuMemcpyHtoD(dst->ptr + done, stage, chunk), "cuMemcpyHtoD", err, err_cap) != 0) {
          free(stage); free(jobs); return -1;
        }
        done += (uint64_t)chunk;
      }
#if defined(POSIX_FADV_DONTNEED)
      (void)posix_fadvise(rt->meta.fds[src->file_idx], (off_t)src->abs_off, (off_t)sz, POSIX_FADV_DONTNEED);
#endif
    }
    free(stage); free(jobs);
    fprintf(stderr, "[ee-%s] uploaded %d tensors (%.2f GiB) to VRAM in %.1f ms\n",
            spec->name, nj, (double)rt->vram_weights_bytes / (1024.0*1024.0*1024.0), llb_cc_now_ms() - t_up);
  }
  if (rt->output.ptr == 0 && spec->tied_embeddings) rt->output = rt->tok_embd;

  // Compute per-stage float input requirements AFTER tied-embedding aliasing
  int any_moe_down_f32 = 0, any_quant_router = 0;
  for (int il = 0; il < hp->n_layer; il++) {
    LlbCcLayer* L = &rt->layers[il];
    if (!L->is_gdn) {
      L->attn_needs_f32 = llb_cc_is_float_ty(L->wq.ty) || llb_cc_is_float_ty(L->wk.ty) ||
                          llb_cc_is_float_ty(L->wv.ty) || (spec->attn_out_gate && !hp->attn_q_interleaved_gate && llb_cc_is_float_ty(L->wgate.ty));
      L->wo_needs_f32 = llb_cc_is_float_ty(L->wo.ty);
    }
    if (L->is_moe) {
      L->moe_router_needs_f32 = llb_cc_is_float_ty(L->ffn_gate_inp.ty);
      if (!L->moe_router_needs_f32) any_quant_router = 1;
      L->moe_gu_needs_f32 = llb_cc_is_float_ty(L->ffn_gate_exps.ty) || llb_cc_is_float_ty(L->ffn_up_exps.ty);
      L->moe_down_needs_f32 = llb_cc_is_float_ty(L->ffn_down_exps.ty);
      if (L->moe_down_needs_f32) any_moe_down_f32 = 1;
      L->shexp_down_needs_f32 = L->has_shexp && llb_cc_is_float_ty(L->ffn_down_shexp.ty);
      L->ffn_gu_needs_f32 = L->moe_router_needs_f32 || L->moe_gu_needs_f32 ||
                            (L->has_shexp && (llb_cc_is_float_ty(L->ffn_gate_shexp.ty) ||
                                              llb_cc_is_float_ty(L->ffn_up_shexp.ty) ||
                                              L->ffn_gate_inp_shexp.ptr != 0));
      L->ffn_down_needs_f32 = L->shexp_down_needs_f32;
    } else {
      L->ffn_gu_needs_f32 = llb_cc_is_float_ty(L->ffn_gate.ty) || llb_cc_is_float_ty(L->ffn_up.ty);
      L->ffn_down_needs_f32 = llb_cc_is_float_ty(L->ffn_down.ty);
    }
  }
  rt->lm_head_needs_f32 = llb_cc_is_float_ty(rt->output.ty);

  if (!skip_kv) {
    for (int il = 0; il < hp->n_layer; il++) {
      LlbCcLayer* L = &rt->layers[il];
      if (L->is_gdn) { L->kv_cap = 0; continue; }
      int swa_cap = L->is_swa ? llb_cc_next_pow2(hp->sliding_window + LLB_CC_M_MAX) : rt->ctx_cap;
      L->kv_cap = (L->is_swa && swa_cap < rt->ctx_cap) ? swa_cap : rt->ctx_cap;
      size_t kv_b = (size_t)L->kv_cap * (size_t)hp->n_head_kv * (size_t)hp->head_dim * sizeof(uint16_t);
      if (llb_cc_ok(cuMemAlloc(&L->kv_k, kv_b), "cuMemAlloc(kv_k)", err, err_cap) != 0) return -1;
      if (llb_cc_ok(cuMemAlloc(&L->kv_v, kv_b), "cuMemAlloc(kv_v)", err, err_cap) != 0) return -1;
      cuMemsetD8(L->kv_k, 0, kv_b); cuMemsetD8(L->kv_v, 0, kv_b);
      rt->vram_kv_bytes += 2ull * (uint64_t)kv_b;
    }
  }

  size_t D = (size_t)hp->n_embd;
  size_t FF_sc = rt->is_moe ? (size_t)(rt->eff_shexp_ff > 0 ? rt->eff_shexp_ff : 32) : (size_t)hp->n_ff;
  size_t NQ = (size_t)hp->n_head * (size_t)hp->head_dim;
  size_t NKV = (size_t)hp->n_head_kv * (size_t)hp->head_dim;
  size_t V = (size_t)hp->n_vocab;
  #define CC_ALLOC(p, b) do { if (llb_cc_ok(cuMemAlloc(&(p), (b) ? (b) : 16), "cuMemAlloc(sc)", err, err_cap) != 0) return -1; } while (0)
  CC_ALLOC(rt->d_tok,      LLB_CC_M_MAX * sizeof(int32_t));
  CC_ALLOC(rt->d_pos,      sizeof(int32_t));
  CC_ALLOC(rt->d_emb_tmp,  LLB_CC_M_MAX * D * sizeof(float));
  CC_ALLOC(rt->d_res,      LLB_CC_M_MAX * D * sizeof(float));
  CC_ALLOC(rt->d_x_f32,    LLB_CC_M_MAX * D * sizeof(float));
  CC_ALLOC(rt->d_x_q8,     LLB_CC_M_MAX * (D / 32) * 40);
  CC_ALLOC(rt->d_q,        LLB_CC_M_MAX * NQ * sizeof(float));
  CC_ALLOC(rt->d_k,        LLB_CC_M_MAX * NKV * sizeof(float));
  CC_ALLOC(rt->d_v,        LLB_CC_M_MAX * NKV * sizeof(float));
  CC_ALLOC(rt->d_gate,     (spec->attn_out_gate || hp->attn_q_interleaved_gate) ? (LLB_CC_M_MAX * NQ * sizeof(float)) : 16);
  CC_ALLOC(rt->d_attn_out, LLB_CC_M_MAX * NQ * sizeof(float));
  CC_ALLOC(rt->d_attn_f32, LLB_CC_M_MAX * NQ * sizeof(float));
  CC_ALLOC(rt->d_attn_q8,  LLB_CC_M_MAX * (NQ / 32) * 40);
  CC_ALLOC(rt->d_sub_out,  LLB_CC_M_MAX * D * sizeof(float));
  CC_ALLOC(rt->d_ffn_g,    LLB_CC_M_MAX * FF_sc * sizeof(float));
  CC_ALLOC(rt->d_ffn_u,    LLB_CC_M_MAX * FF_sc * sizeof(float));
  CC_ALLOC(rt->d_ffn_f32,  LLB_CC_M_MAX * FF_sc * sizeof(float));
  CC_ALLOC(rt->d_ffn_q8,   LLB_CC_M_MAX * (FF_sc / 32) * 40);
  if (rt->is_moe) {
    size_t E = (size_t)rt->eff_n_experts, K_u = (size_t)rt->eff_topk, EFF = (size_t)rt->eff_exp_ff;
    CC_ALLOC(rt->d_moe_logits, any_quant_router ? (LLB_CC_M_MAX * E * sizeof(float)) : 16);
    CC_ALLOC(rt->d_moe_ids,    LLB_CC_M_MAX * K_u * sizeof(int32_t));
    CC_ALLOC(rt->d_moe_wts,    LLB_CC_M_MAX * K_u * sizeof(float));
    size_t moe_hf32_b = any_moe_down_f32
                            ? (LLB_CC_M_MAX * K_u * EFF * sizeof(float))
                            : (rt->gplan.moe_decode_mode > 0 ? (K_u * EFF * sizeof(float)) : 16);
    CC_ALLOC(rt->d_moe_h_f32,  moe_hf32_b);
    CC_ALLOC(rt->d_moe_h_q8,   LLB_CC_M_MAX * K_u * (EFF / 32) * 40);
  }
  CC_ALLOC(rt->d_part_o,   (size_t)hp->n_head * LLB_CC_SPLIT_K * (size_t)hp->head_dim * sizeof(float));
  CC_ALLOC(rt->d_part_m,   (size_t)hp->n_head * LLB_CC_SPLIT_K * sizeof(float));
  CC_ALLOC(rt->d_part_l,   (size_t)hp->n_head * LLB_CC_SPLIT_K * sizeof(float));
  CC_ALLOC(rt->d_logits,   V * sizeof(float));
  CC_ALLOC(rt->d_am_v,     LLB_CC_AM_PARTS * sizeof(float));
  CC_ALLOC(rt->d_am_i,     LLB_CC_AM_PARTS * sizeof(int32_t));
  CC_ALLOC(rt->d_next_tok, sizeof(int32_t));
  CC_ALLOC(rt->d_next_val, sizeof(float));
  #undef CC_ALLOC
  int32_t zero = 0; cuMemcpyHtoD(rt->d_pos, &zero, sizeof(int32_t));

  if (rt->prof_enabled) {
    rt->prof_cap = hp->n_layer * 8 + 16;
    rt->prof_ev_s = (CUevent*)calloc((size_t)rt->prof_cap, sizeof(CUevent));
    rt->prof_ev_e = (CUevent*)calloc((size_t)rt->prof_cap, sizeof(CUevent));
    rt->prof_st   = (int*)calloc((size_t)rt->prof_cap, sizeof(int));
    if (!rt->prof_ev_s || !rt->prof_ev_e || !rt->prof_st) {
      snprintf(err, err_cap, "oom profiler events"); return -1;
    }
    for (int i = 0; i < rt->prof_cap; i++) {
      if (llb_cc_ok(cuEventCreate(&rt->prof_ev_s[i], CU_EVENT_DEFAULT), "cuEventCreate(s)", err, err_cap) != 0) return -1;
      if (llb_cc_ok(cuEventCreate(&rt->prof_ev_e[i], CU_EVENT_DEFAULT), "cuEventCreate(e)", err, err_cap) != 0) return -1;
    }
  }
  if (llb_cc_r5_moe_init(rt, err, err_cap) != 0) return -1;
  if (llb_cc_r5_dense_init(rt, err, err_cap) != 0) return -1;
  if (llb_cc_r7_repack_init(rt, err, err_cap) != 0) return -1;
  if (llb_cc_r7_smallm_init(rt, err, err_cap) != 0) return -1;
  if (llb_cc_r7_dflash_init(rt, err, err_cap) != 0) return -1;
  if (llb_cc_r8_init(rt, err, err_cap) != 0) return -1;
  llb_cc_r7_apply_l2_persist(rt);
  return 0;
}

static inline int llb_cc_init_ex(LlbCcRuntime* rt, const LlbArchSpec* spec, const LlbScheduleSpec* sched_in,
                                 const char* gguf_path, int ctx_cap, int exact_mode, int no_graph,
                                 int prof_enabled, char* err, size_t err_cap) {
  return llb_cc_init_r5(rt, spec, sched_in, NULL, gguf_path, ctx_cap, exact_mode, no_graph, prof_enabled, err, err_cap);
}

static inline int llb_cc_init(LlbCcRuntime* rt, const LlbArchSpec* spec, const char* gguf_path,
                              int ctx_cap, int exact_mode, int no_graph, char* err, size_t err_cap) {
  return llb_cc_init_ex(rt, spec, NULL, gguf_path, ctx_cap, exact_mode, no_graph, 0, err, err_cap);
}

static inline void llb_cc_free(LlbCcRuntime* rt) {
  if (!rt) return;
  llb_cc_r8_free(rt);
  llb_cc_r7_dflash_free(rt);
  llb_cc_r7_smallm_free(rt);
  llb_cc_r7_repack_free(rt);
  llb_cc_r5_moe_free(rt);
  llb_cc_r5_dense_free(rt);
  if (rt->prof_ev_s) {
    for (int i = 0; i < rt->prof_cap; i++) if (rt->prof_ev_s[i]) cuEventDestroy(rt->prof_ev_s[i]);
    free(rt->prof_ev_s);
  }
  if (rt->prof_ev_e) {
    for (int i = 0; i < rt->prof_cap; i++) if (rt->prof_ev_e[i]) cuEventDestroy(rt->prof_ev_e[i]);
    free(rt->prof_ev_e);
  }
  free(rt->prof_st);
  if (rt->m1_graph_valid) { cuGraphExecDestroy(rt->m1_exec); cuGraphDestroy(rt->m1_graph); }
  if (rt->output.ptr && rt->output.ptr != rt->tok_embd.ptr) cuMemFree(rt->output.ptr);
  if (rt->tok_embd.ptr) cuMemFree(rt->tok_embd.ptr);
  if (rt->output_norm.ptr) cuMemFree(rt->output_norm.ptr);
  for (int il = 0; il < rt->meta.hp.n_layer; il++) {
    LlbCcLayer* L = &rt->layers[il];
    CUdeviceptr* ps[] = {
      &L->attn_norm.ptr, &L->attn_post_norm.ptr, &L->wq.ptr, &L->wk.ptr, &L->wv.ptr, &L->wo.ptr,
      &L->bq.ptr, &L->bk.ptr, &L->bv.ptr, &L->wgate.ptr, &L->attn_q_norm.ptr, &L->attn_k_norm.ptr,
      &L->ffn_norm.ptr, &L->ffn_post_norm.ptr, &L->ffn_gate.ptr, &L->ffn_up.ptr, &L->ffn_down.ptr,
      &L->ffn_gate_inp.ptr, &L->ffn_gate_exps.ptr, &L->ffn_up_exps.ptr, &L->ffn_down_exps.ptr,
      &L->ffn_gate_shexp.ptr, &L->ffn_up_shexp.ptr, &L->ffn_down_shexp.ptr, &L->ffn_gate_inp_shexp.ptr,
      &L->kv_k, &L->kv_v
    };
    for (size_t i = 0; i < sizeof(ps) / sizeof(ps[0]); i++) if (*ps[i]) cuMemFree(*ps[i]);
  }
  CUdeviceptr* sc[] = {
    &rt->d_tok, &rt->d_pos, &rt->d_emb_tmp, &rt->d_res, &rt->d_x_f32, &rt->d_x_q8,
    &rt->d_q, &rt->d_k, &rt->d_v, &rt->d_gate, &rt->d_attn_out, &rt->d_attn_f32, &rt->d_attn_q8,
    &rt->d_sub_out, &rt->d_ffn_g, &rt->d_ffn_u, &rt->d_ffn_f32, &rt->d_ffn_q8,
    &rt->d_moe_logits, &rt->d_moe_ids, &rt->d_moe_wts, &rt->d_moe_h_f32, &rt->d_moe_h_q8,
    &rt->d_part_o, &rt->d_part_m, &rt->d_part_l, &rt->d_logits, &rt->d_am_v, &rt->d_am_i,
    &rt->d_next_tok, &rt->d_next_val
  };
  for (size_t i = 0; i < sizeof(sc) / sizeof(sc[0]); i++) if (*sc[i]) cuMemFree(*sc[i]);
  if (rt->mod) cuModuleUnload(rt->mod);
  if (rt->stream) cuStreamDestroy(rt->stream);
  if (rt->ctx) cuCtxDestroy(rt->ctx);
  llb_cg_free(&rt->meta);
}

static inline void llb_cc_reset(LlbCcRuntime* rt) {
  rt->pos = 0;
  rt->prof_n = 0;
  memset(rt->prof_prefill_ms, 0, sizeof(rt->prof_prefill_ms));
  memset(rt->prof_decode_ms, 0, sizeof(rt->prof_decode_ms));
  cuMemsetD32Async(rt->d_pos, 0u, 1, rt->stream);
  llb_cc_r8_reset(rt);
}

// Dispatches R8 EUQ / R7 Small-M / Repacked / Ampere+ TensorCore IMMA via ScheduleConfig, or DP4A GEMV; fails closed on unknown dtype
static inline CUresult llb_cc_linear(LlbCcRuntime* rt, const LlbCcTensor* W,
                                     CUdeviceptr X_f32, CUdeviceptr X_q8, CUdeviceptr Y,
                                     int M, int N, int K) {
  if (llb_ggml_is_euq(W->ty)) {
    return llb_cc_r8_linear_euq(rt, W, X_q8, Y, M, N, K);
  }
  if (!rt->exact_mode) {
    if (rt->gplan.small_m_gemv_mode > 0 && M >= 2 && M <= 8) {
      CUresult r7_cr = CUDA_SUCCESS;
      int h = llb_cc_r7_linear_smallm(rt, W, X_f32, X_q8, Y, M, N, K, &r7_cr);
      if (h < 0) return r7_cr;
      if (h > 0) return CUDA_SUCCESS;
    }
    if (rt->gplan.weight_repack_mode > 0 || rt->gplan.imma_pipeline_mode >= 2 || llb_cc_is_split_ty(W->ty)) {
      CUresult r7_cr = CUDA_SUCCESS;
      int h = llb_cc_r7_linear_repack(rt, W, X_f32, X_q8, Y, M, N, K, &r7_cr);
      if (h < 0) return r7_cr;
      if (h > 0) return CUDA_SUCCESS;
    }
  }
  if (rt->sm_maj >= 8 && !rt->exact_mode) {
    if (rt->gplan.imma_pipeline_mode > 0 || rt->gplan.q6k_imma_mode > 0) {
      CUresult r5_cr = CUDA_SUCCESS;
      int h = llb_cc_r5_linear_imma_2s(rt, W, X_f32, X_q8, Y, M, N, K, &r5_cr);
      if (h < 0) return r5_cr;
      if (h > 0) return CUDA_SUCCESS;
    }
    if (W->ty == LLB_TY_Q4_K) {
      if (M >= rt->sched.q4k_imma_128_min_m) {
        void* args[] = {(void*)&W->ptr, &X_q8, &Y, &M, &N, &K};
        if (rt->sched.q4k_tile_variant == 1) {
          return cuLaunchKernel(rt->fn_gemm_q4k_imma_64x128,
                                (unsigned)((N + 63) / 64), (unsigned)((M + 127) / 128), 1,
                                256, 1, 1, 0, rt->stream, args, NULL);
        }
        if (rt->sched.q4k_tile_variant == 2) {
          return cuLaunchKernel(rt->fn_gemm_q4k_imma_64x32,
                                (unsigned)((N + 63) / 64), (unsigned)((M + 31) / 32), 1,
                                128, 1, 1, 0, rt->stream, args, NULL);
        }
        return cuLaunchKernel(rt->fn_gemm_q4k_imma_128x64,
                              (unsigned)((N + 127) / 128), (unsigned)((M + 63) / 64), 1,
                              256, 1, 1, 0, rt->stream, args, NULL);
      }
      if (M >= rt->sched.q4k_imma_min_m) {
        void* args[] = {(void*)&W->ptr, &X_q8, &Y, &M, &N, &K};
        return cuLaunchKernel(rt->fn_gemm_q4k_imma_64x32,
                              (unsigned)((N + 63) / 64), (unsigned)((M + 31) / 32), 1,
                              128, 1, 1, 0, rt->stream, args, NULL);
      }
    } else if (W->ty == LLB_TY_Q8_0 && M >= rt->sched.q8_imma_min_m) {
      void* args[] = {(void*)&W->ptr, &X_q8, &Y, &M, &N, &K};
      return cuLaunchKernel(rt->fn_gemm_q8_0_imma_128x64,
                            (unsigned)((N + 127) / 128), (unsigned)((M + 63) / 64), 1,
                            256, 1, 1, 0, rt->stream, args, NULL);
    } else if (W->ty == LLB_TY_Q6_K && M >= rt->sched.q6k_imma_min_m) {
      void* args[] = {(void*)&W->ptr, &X_q8, &Y, &M, &N, &K};
      return cuLaunchKernel(rt->fn_gemm_q6_k_imma_64x32,
                            (unsigned)((N + 63) / 64), (unsigned)((M + 31) / 32), 1,
                            128, 1, 1, 0, rt->stream, args, NULL);
    }
  }
  if (W->ty == LLB_TY_F32 || W->ty == LLB_TY_F16 || W->ty == LLB_TY_BF16) {
    int fmt = (int)W->ty;
    void* args[] = {(void*)&W->ptr, &X_f32, &Y, &M, &N, &K, &fmt};
    return cuLaunchKernel(rt->fn_linear_f32, (unsigned)((N + 3) / 4), (unsigned)M, 1, 128, 1, 1, 0, rt->stream, args, NULL);
  }
  CUfunction fn = NULL;
  switch (W->ty) {
    case LLB_TY_Q4_0: fn = rt->fn_linear_q4_0; break;
    case LLB_TY_Q8_0: fn = rt->fn_linear_q8_0; break;
    case LLB_TY_Q4_K: fn = rt->fn_linear_q4_k; break;
    case LLB_TY_Q5_K: fn = rt->fn_linear_q5_k; break;
    case LLB_TY_Q6_K: fn = rt->fn_linear_q6_k; break;
    default: return CUDA_ERROR_INVALID_VALUE;
  }
  void* args[] = {(void*)&W->ptr, &X_q8, &Y, &M, &N, &K};
  return cuLaunchKernel(fn, (unsigned)((N + 3) / 4), (unsigned)M, 1, 128, 1, 1, 0, rt->stream, args, NULL);
}

#define LLB_CC_PROF_BEGIN(rt_, st_) do { \
  if ((rt_)->prof_enabled && (rt_)->prof_n < (rt_)->prof_cap) { \
    (rt_)->prof_st[(rt_)->prof_n] = (st_); \
    cuEventRecord((rt_)->prof_ev_s[(rt_)->prof_n], (rt_)->stream); \
  } \
} while (0)
#define LLB_CC_PROF_END(rt_) do { \
  if ((rt_)->prof_enabled && (rt_)->prof_n < (rt_)->prof_cap) { \
    cuEventRecord((rt_)->prof_ev_e[(rt_)->prof_n], (rt_)->stream); \
    (rt_)->prof_n++; \
  } \
} while (0)

// Universal Composable Forward Pass (Dense + MoE) driven by LlbArchSpec + LlbScheduleSpec!
static inline CUresult llb_cc_emit_forward(LlbCcRuntime* rt, int M, int pos_fixed, int graph_mode) {
  const LlbArchSpec* sp = &rt->spec;
  const LlbCgHParams* hp = &rt->meta.hp;
  int D = hp->n_embd, FF = hp->n_ff, H = hp->n_head, NKV_H = hp->n_head_kv, HD = hp->head_dim;
  int NQ = H * HD, NKV = NKV_H * HD, V = hp->n_vocab;
  float eps = hp->rms_eps, post_eps = hp->post_norm_eps, rope_theta = hp->rope_theta;
  int rope_style = sp->rope_style, act_kind = sp->ffn_act, has_gate = sp->attn_out_gate;
  CUdeviceptr null_ptr = 0;
  CUdeviceptr dpos_arg = graph_mode ? rt->d_pos : 0;
  CUresult cr = CUDA_SUCCESS;

  // 1. Token embedding lookup (+ optional sqrt(D) scale + optional weightless embd_norm)
  LLB_CC_PROF_BEGIN(rt, LLB_PROF_EMBED);
  {
    int emb_fmt = (int)rt->tok_embd.ty;
    float escale = sp->embed_scale_sqrtd ? sqrtf((float)D) : 1.0f;
    CUdeviceptr emb_dst = sp->embed_norm ? rt->d_emb_tmp : rt->d_res;
    void* args[] = {&rt->tok_embd.ptr, &rt->d_tok, &emb_dst, &M, &D, &V, &emb_fmt, &escale};
    cr = cuLaunchKernel(rt->fn_embed_lookup, (unsigned)((D + 255) / 256), (unsigned)M, 1, 256, 1, 1, 0, rt->stream, args, NULL);
    if (cr != CUDA_SUCCESS) return cr;
  }
  if (sp->embed_norm) {
    void* args[] = {&rt->d_emb_tmp, &null_ptr, &rt->d_res, &null_ptr, &M, &D, &eps};
    cr = cuLaunchKernel(rt->fn_rmsnorm_q8, (unsigned)M, 1, 1, 256, 1, 1, 0, rt->stream, args, NULL);
    if (cr != CUDA_SUCCESS) return cr;
  }
  LLB_CC_PROF_END(rt);

  // 2. Layer 0 pre-attention norm (+ Q8_1 / + FWHT-EUQ Q8_1 / + F32 if needed)
  LLB_CC_PROF_BEGIN(rt, LLB_PROF_NORM_RES);
  {
    CUdeviceptr xf0 = rt->layers[0].attn_needs_f32 ? rt->d_x_f32 : 0;
    if (rt->r8.euq_ready && rt->r8.layer_attn_needs_euq[0]) {
      cr = llb_cc_r8_emit_rmsnorm(rt, rt->d_res, rt->layers[0].attn_norm.ptr, xf0,
                                  (int)rt->r8.layer_attn_needs_q8[0], 1, M, D, eps);
    } else {
      void* args[] = {&rt->d_res, &rt->layers[0].attn_norm.ptr, &xf0, &rt->d_x_q8, &M, &D, &eps};
      cr = cuLaunchKernel(rt->fn_rmsnorm_q8, (unsigned)M, 1, 1, 256, 1, 1, 0, rt->stream, args, NULL);
    }
    if (cr != CUDA_SUCCESS) return cr;
  }
  LLB_CC_PROF_END(rt);

  // 3. Transformer blocks
  for (int il = 0; il < hp->n_layer; il++) {
    LlbCcLayer* L = &rt->layers[il];
    CUdeviceptr af_opt = L->wo_needs_f32 ? rt->d_attn_f32 : 0;
    CUdeviceptr ff_opt = L->ffn_down_needs_f32 ? rt->d_ffn_f32 : 0;

    if (L->is_gdn) {
      LLB_CC_PROF_BEGIN(rt, LLB_PROF_ATTN);
      cr = llb_cc_r8_emit_gdn_sublayer(rt, il, M, pos_fixed, graph_mode);
      if (cr != CUDA_SUCCESS) return cr;
      LLB_CC_PROF_END(rt);
    } else if (HD > 128 || hp->attn_q_interleaved_gate) {
      LLB_CC_PROF_BEGIN(rt, LLB_PROF_ATTN);
      cr = llb_cc_r8_emit_full_attn_256_sublayer(rt, il, M, pos_fixed, graph_mode);
      if (cr != CUDA_SUCCESS) return cr;
      LLB_CC_PROF_END(rt);
    } else {
    // 3a. Q, K, V (+ optional Gate) projections
    LLB_CC_PROF_BEGIN(rt, LLB_PROF_QKV);
    {
      int qkv_done = 0;
      int qkv_bias_fused = 0;
      if (M > 1 && rt->sm_maj >= 8 && !rt->exact_mode && rt->gplan.qkv_prefill_fusion > 0) {
        CUresult r5_cr = CUDA_SUCCESS;
        int h = llb_cc_r5_qkvg_prefill_fused(rt, L, M, NQ, NKV, D, has_gate, sp->qkv_bias, &qkv_bias_fused, &r5_cr);
        if (h < 0) return r5_cr;
        if (h > 0) qkv_done = 1;
      }
      if (!qkv_done && M == 1 && !rt->exact_mode && rt->gplan.qkv_m1_mixed_fusion > 0 && !L->attn_needs_f32) {
        CUresult r5_cr = CUDA_SUCCESS;
        int h = llb_cc_r5_qkvg_mixed_m1(rt, L, NQ, NKV, D, has_gate, &r5_cr);
        if (h < 0) return r5_cr;
        if (h > 0) qkv_done = 1;
      }
      if (!qkv_done) {
        if (M == 1 && rt->sched.use_m1_fused_qkv && !L->attn_needs_f32 &&
            L->wq.ty == LLB_TY_Q4_K && L->wk.ty == LLB_TY_Q4_K && L->wv.ty == LLB_TY_Q4_K &&
            (!has_gate || L->wgate.ty == LLB_TY_Q4_K)) {
          int total_rows = NQ + NKV + NKV + (has_gate ? NQ : 0);
          CUdeviceptr wg_ptr = has_gate ? L->wgate.ptr : 0;
          CUdeviceptr g_out = has_gate ? rt->d_gate : 0;
          void* args[] = {
            &L->wq.ptr, &L->wk.ptr, &L->wv.ptr, &wg_ptr,
            &rt->d_x_q8, &rt->d_q, &rt->d_k, &rt->d_v, &g_out,
            &NQ, &NKV, &D, &has_gate
          };
          cr = cuLaunchKernel(rt->fn_qkvg_proj_q4k_m1, (unsigned)((total_rows + 3) / 4), 1, 1, 128, 1, 1, 0, rt->stream, args, NULL);
          if (cr != CUDA_SUCCESS) return cr;
        } else if (M == 1 && rt->sched.use_m1_fused_qkv && !L->attn_needs_f32 &&
                   L->wq.ty == LLB_TY_Q8_0 && L->wk.ty == LLB_TY_Q8_0 && L->wv.ty == LLB_TY_Q8_0 &&
                   (!has_gate || L->wgate.ty == LLB_TY_Q8_0)) {
          int total_rows = NQ + NKV + NKV + (has_gate ? NQ : 0);
          CUdeviceptr wg_ptr = has_gate ? L->wgate.ptr : 0;
          CUdeviceptr g_out = has_gate ? rt->d_gate : 0;
          void* args[] = {
            &L->wq.ptr, &L->wk.ptr, &L->wv.ptr, &wg_ptr,
            &rt->d_x_q8, &rt->d_q, &rt->d_k, &rt->d_v, &g_out,
            &NQ, &NKV, &D, &has_gate
          };
          cr = cuLaunchKernel(rt->fn_qkvg_proj_q8_0_m1, (unsigned)((total_rows + 3) / 4), 1, 1, 128, 1, 1, 0, rt->stream, args, NULL);
          if (cr != CUDA_SUCCESS) return cr;
        } else {
          cr = llb_cc_linear(rt, &L->wq, rt->d_x_f32, rt->d_x_q8, rt->d_q, M, NQ,  D); if (cr != CUDA_SUCCESS) return cr;
          cr = llb_cc_linear(rt, &L->wk, rt->d_x_f32, rt->d_x_q8, rt->d_k, M, NKV, D); if (cr != CUDA_SUCCESS) return cr;
          cr = llb_cc_linear(rt, &L->wv, rt->d_x_f32, rt->d_x_q8, rt->d_v, M, NKV, D); if (cr != CUDA_SUCCESS) return cr;
          if (has_gate) {
            cr = llb_cc_linear(rt, &L->wgate, rt->d_x_f32, rt->d_x_q8, rt->d_gate, M, NQ, D); if (cr != CUDA_SUCCESS) return cr;
          }
        }
      }
      if (sp->qkv_bias && !qkv_bias_fused) {
        if (L->bq.ptr) { void* a[] = {&rt->d_q, &L->bq.ptr, &M, &NQ};  cr = cuLaunchKernel(rt->fn_add_bias, (unsigned)((NQ+255)/256), (unsigned)M, 1, 256, 1, 1, 0, rt->stream, a, NULL); if (cr != CUDA_SUCCESS) return cr; }
        if (L->bk.ptr) { void* a[] = {&rt->d_k, &L->bk.ptr, &M, &NKV}; cr = cuLaunchKernel(rt->fn_add_bias, (unsigned)((NKV+255)/256), (unsigned)M, 1, 256, 1, 1, 0, rt->stream, a, NULL); if (cr != CUDA_SUCCESS) return cr; }
        if (L->bv.ptr) { void* a[] = {&rt->d_v, &L->bv.ptr, &M, &NKV}; cr = cuLaunchKernel(rt->fn_add_bias, (unsigned)((NKV+255)/256), (unsigned)M, 1, 256, 1, 1, 0, rt->stream, a, NULL); if (cr != CUDA_SUCCESS) return cr; }
      }
    }
    LLB_CC_PROF_END(rt);

    // 3b. Optional QK-norm + RoPE (NORM / NEOX / NoPE) + FP16 KV Cache Write
    LLB_CC_PROF_BEGIN(rt, LLB_PROF_QK_ROPE);
    {
      int kv_cap = L->kv_cap, is_swa = L->is_swa, use_rope = L->use_rope, do_qk = sp->qk_norm;
      float l_rope_theta = (is_swa && hp->rope_theta_swa > 0.0f) ? hp->rope_theta_swa : rope_theta;
      CUdeviceptr qnw = do_qk ? L->attn_q_norm.ptr : 0;
      CUdeviceptr knw = do_qk ? L->attn_k_norm.ptr : 0;
      void* args[] = {
        &rt->d_q, &rt->d_k, &rt->d_v, &qnw, &knw,
        &L->kv_k, &L->kv_v, &dpos_arg, &pos_fixed,
        &M, &H, &NKV_H, &HD, &kv_cap, &is_swa, &use_rope, &rope_style, &do_qk, &l_rope_theta, &eps
      };
      CUfunction fn_rope = (!rt->exact_mode && rt->gplan.rope_fast_f32 > 0 && rt->fn_qk_norm_rope_kv_dpos_f32)
                               ? rt->fn_qk_norm_rope_kv_dpos_f32
                               : rt->fn_qk_norm_rope_kv_dpos;
      cr = cuLaunchKernel(fn_rope, (unsigned)(H + NKV_H), (unsigned)M, 1, 128, 1, 1, 0, rt->stream, args, NULL);
      if (cr != CUDA_SUCCESS) return cr;
    }
    LLB_CC_PROF_END(rt);

    // 3c. Attention + Optional Sigmoid Gate + Inline Q8_1 (or FWHT-EUQ Q8_1 when wo is EUQ!)
    LLB_CC_PROF_BEGIN(rt, LLB_PROF_ATTN);
    int wo_is_euq = llb_ggml_is_euq(L->wo.ty);
    if (M == 1) {
      int swa = hp->sliding_window, kv_cap = L->kv_cap, is_swa = L->is_swa, split_k = rt->eff_split_k;
      void* a1[] = {
        &rt->d_q, &L->kv_k, &L->kv_v, &rt->d_part_o, &rt->d_part_m, &rt->d_part_l,
        &dpos_arg, &pos_fixed, &H, &NKV_H, &HD, &swa, &kv_cap, &is_swa, &split_k
      };
      cr = cuLaunchKernel(rt->fn_flash_decode_dpos, (unsigned)H, (unsigned)split_k, 1, 32, 1, 1, 0, rt->stream, a1, NULL);
      if (cr != CUDA_SUCCESS) return cr;

      CUdeviceptr g_arg  = has_gate ? rt->d_gate : 0;
      CUdeviceptr af_arg = wo_is_euq ? rt->d_attn_f32 : af_opt;
      CUdeviceptr aq_arg = wo_is_euq ? 0 : rt->d_attn_q8;
      void* a2[] = {&rt->d_part_o, &rt->d_part_m, &rt->d_part_l, &g_arg, &af_arg, &aq_arg, &H, &HD, &split_k};
      cr = cuLaunchKernel(rt->fn_flash_reduce_gate_q8, (unsigned)H, 1, 1, 128, 1, 1, 0, rt->stream, a2, NULL);
      if (cr != CUDA_SUCCESS) return cr;
      if (wo_is_euq) {
        cr = llb_cc_r8_emit_fwht_q8(rt, rt->d_attn_f32, (CUdeviceptr)rt->r8.d_attn_euq_q8, 1, NQ);
        if (cr != CUDA_SUCCESS) return cr;
      }
    } else {
      int swa = hp->sliding_window, kv_cap = L->kv_cap, is_swa = L->is_swa;
      int attn_done = 0;
      if (rt->sm_maj >= 8 && !rt->exact_mode && rt->gplan.attn_prefill_mode > 0) {
        CUresult r5_cr = CUDA_SUCCESS;
        int h = llb_cc_r5_flash_prefill_hmma(rt, L, M, pos_fixed, H, NKV_H, HD, swa, kv_cap, is_swa, &r5_cr);
        if (h < 0) return r5_cr;
        if (h > 0) attn_done = 1;
      }
      if (!attn_done) {
        void* a1[] = {&rt->d_q, &L->kv_k, &L->kv_v, &rt->d_attn_out, &M, &pos_fixed, &H, &NKV_H, &HD, &swa, &kv_cap, &is_swa};
        if (M >= rt->sched.attn_prefill_tiled_min_m) {
          cr = cuLaunchKernel(rt->fn_flash_prefill_tiled, (unsigned)((M + 15) / 16), (unsigned)H, 1, 128, 1, 1, 0, rt->stream, a1, NULL);
        } else {
          cr = cuLaunchKernel(rt->fn_flash_prefill, (unsigned)((H + 3) / 4), (unsigned)M, 1, 128, 1, 1, 0, rt->stream, a1, NULL);
        }
        if (cr != CUDA_SUCCESS) return cr;
      }

      CUdeviceptr g_arg  = has_gate ? rt->d_gate : 0;
      CUdeviceptr af_arg = wo_is_euq ? rt->d_attn_f32 : af_opt;
      CUdeviceptr aq_arg = wo_is_euq ? 0 : rt->d_attn_q8;
      int nblk_q = M * (NQ / 32);
      void* a2[] = {&rt->d_attn_out, &g_arg, &af_arg, &aq_arg, &M, &NQ};
      cr = cuLaunchKernel(rt->fn_sigmoid_mul_q8, (unsigned)((nblk_q + 7) / 8), 1, 1, 256, 1, 1, 0, rt->stream, a2, NULL);
      if (cr != CUDA_SUCCESS) return cr;
      if (wo_is_euq) {
        cr = llb_cc_r8_emit_fwht_q8(rt, rt->d_attn_f32, (CUdeviceptr)rt->r8.d_attn_euq_q8, M, NQ);
        if (cr != CUDA_SUCCESS) return cr;
      }
    }
    LLB_CC_PROF_END(rt);

    // 3d. O projection
    LLB_CC_PROF_BEGIN(rt, LLB_PROF_WO);
    cr = llb_cc_linear(rt, &L->wo, rt->d_attn_f32, rt->d_attn_q8, rt->d_sub_out, M, D, NQ);
    if (cr != CUDA_SUCCESS) return cr;
    LLB_CC_PROF_END(rt);
    } // end standard attention sublayer

    // 3e. Residual Add (+ optional post_attn_norm) + Pre-FFN Norm + Q8_1 / FWHT-EUQ Q8_1
    LLB_CC_PROF_BEGIN(rt, LLB_PROF_NORM_RES);
    {
      CUdeviceptr xf_ffn = L->ffn_gu_needs_f32 ? rt->d_x_f32 : 0;
      if (rt->r8.euq_ready && rt->r8.layer_ffn_needs_euq[il]) {
        cr = llb_cc_r8_emit_res_prenorm(rt, rt->d_sub_out,
                                        sp->sandwich_norm ? L->attn_post_norm.ptr : 0,
                                        rt->d_res, L->ffn_norm.ptr, xf_ffn,
                                        (int)rt->r8.layer_ffn_needs_q8[il], 1, M, D, post_eps, eps);
      } else if (sp->sandwich_norm) {
        void* args[] = {&rt->d_sub_out, &L->attn_post_norm.ptr, &rt->d_res, &L->ffn_norm.ptr, &xf_ffn, &rt->d_x_q8, &M, &D, &post_eps, &eps};
        cr = cuLaunchKernel(rt->fn_post_norm_res_prenorm_q8, (unsigned)M, 1, 1, 256, 1, 1, 0, rt->stream, args, NULL);
      } else {
        void* args[] = {&rt->d_sub_out, &rt->d_res, &L->ffn_norm.ptr, &xf_ffn, &rt->d_x_q8, &M, &D, &eps};
        cr = cuLaunchKernel(rt->fn_res_prenorm_q8, (unsigned)M, 1, 1, 256, 1, 1, 0, rt->stream, args, NULL);
      }
      if (cr != CUDA_SUCCESS) return cr;
    }
    LLB_CC_PROF_END(rt);

    // 3f. FFN or MoE (Dense SwiGLU/GeGLU OR Routed MoE + Optional Shared Expert)
    LLB_CC_PROF_BEGIN(rt, LLB_PROF_FFN_OR_MOE);
    if (L->is_moe) {
      // Optional shared expert first into d_sub_out (then MoE down accumulates with add_to_y=1!)
      if (L->has_shexp) {
        int SFF = rt->eff_shexp_ff;
        CUdeviceptr sff_opt = L->shexp_down_needs_f32 ? rt->d_ffn_f32 : 0;
        int sh_gu_f32 = llb_cc_is_float_ty(L->ffn_gate_shexp.ty) || llb_cc_is_float_ty(L->ffn_up_shexp.ty);
        if (M == 1 && rt->sched.use_m1_fused_ffn && !sh_gu_f32 && !L->shexp_down_needs_f32 &&
            L->ffn_gate_shexp.ty == LLB_TY_Q4_K && L->ffn_up_shexp.ty == LLB_TY_Q4_K) {
          void* args[] = {&L->ffn_gate_shexp.ptr, &L->ffn_up_shexp.ptr, &rt->d_x_q8, &rt->d_ffn_q8, &SFF, &D, &act_kind};
          cr = cuLaunchKernel(rt->fn_ffn_gu_act_q4k_m1, (unsigned)((SFF + 31) / 32), 1, 1, 256, 1, 1, 0, rt->stream, args, NULL);
          if (cr != CUDA_SUCCESS) return cr;
        } else if (M == 1 && rt->sched.use_m1_fused_ffn && !sh_gu_f32 && !L->shexp_down_needs_f32 &&
                   L->ffn_gate_shexp.ty == LLB_TY_Q8_0 && L->ffn_up_shexp.ty == LLB_TY_Q8_0) {
          void* args[] = {&L->ffn_gate_shexp.ptr, &L->ffn_up_shexp.ptr, &rt->d_x_q8, &rt->d_ffn_q8, &SFF, &D, &act_kind};
          cr = cuLaunchKernel(rt->fn_ffn_gu_act_q8_0_m1, (unsigned)((SFF + 31) / 32), 1, 1, 256, 1, 1, 0, rt->stream, args, NULL);
          if (cr != CUDA_SUCCESS) return cr;
        } else {
          cr = llb_cc_linear(rt, &L->ffn_gate_shexp, rt->d_x_f32, rt->d_x_q8, rt->d_ffn_g, M, SFF, D); if (cr != CUDA_SUCCESS) return cr;
          cr = llb_cc_linear(rt, &L->ffn_up_shexp,   rt->d_x_f32, rt->d_x_q8, rt->d_ffn_u, M, SFF, D); if (cr != CUDA_SUCCESS) return cr;
          if (rt->r8.euq_ready && llb_ggml_is_euq(L->ffn_down_shexp.ty)) {
            cr = llb_cc_r8_emit_ffn_act(rt, rt->d_ffn_g, rt->d_ffn_u, sff_opt, 0, 1, M, SFF, act_kind);
          } else {
            int nblk_s = M * (SFF / 32);
            void* args[] = {&rt->d_ffn_g, &rt->d_ffn_u, &sff_opt, &rt->d_ffn_q8, &M, &SFF, &act_kind};
            cr = cuLaunchKernel(rt->fn_ffn_act_q8, (unsigned)((nblk_s + 7) / 8), 1, 1, 256, 1, 1, 0, rt->stream, args, NULL);
          }
          if (cr != CUDA_SUCCESS) return cr;
        }
        cr = llb_cc_linear(rt, &L->ffn_down_shexp, rt->d_ffn_f32, rt->d_ffn_q8, rt->d_sub_out, M, D, SFF);
        if (cr != CUDA_SUCCESS) return cr;
        if (L->ffn_gate_inp_shexp.ptr) {
          void* args[] = {&L->ffn_gate_inp_shexp.ptr, &rt->d_x_f32, &rt->d_sub_out, &M, &D};
          cr = cuLaunchKernel(rt->fn_shexp_gate_mul, (unsigned)M, 1, 1, 256, 1, 1, 0, rt->stream, args, NULL);
          if (cr != CUDA_SUCCESS) return cr;
        }
      }

      // MoE Router + Top-K
      int E = rt->eff_n_experts, K_u = rt->eff_topk, EFF = rt->eff_exp_ff;
      int gf = rt->eff_moe_gating, norm_tk = rt->eff_moe_norm_topk;
      float ews = rt->eff_ew_scale;
      if (L->moe_router_needs_f32) {
        int r_fmt = (int)L->ffn_gate_inp.ty;
        void* rargs[] = {
          &rt->d_x_f32, &L->ffn_gate_inp.ptr, &rt->d_moe_ids, &rt->d_moe_wts,
          &M, &D, &E, &K_u, &r_fmt, &gf, &norm_tk, &ews
        };
        cr = cuLaunchKernel(rt->fn_moe_router_topk, (unsigned)M, 1, 1, 256, 1, 1, 0, rt->stream, rargs, NULL);
        if (cr != CUDA_SUCCESS) return cr;
      } else {
        cr = llb_cc_linear(rt, &L->ffn_gate_inp, rt->d_x_f32, rt->d_x_q8, rt->d_moe_logits, M, E, D);
        if (cr != CUDA_SUCCESS) return cr;
        int r_fmt = -1;
        void* rargs[] = {
          &rt->d_moe_logits, &null_ptr, &rt->d_moe_ids, &rt->d_moe_wts,
          &M, &D, &E, &K_u, &r_fmt, &gf, &norm_tk, &ews
        };
        cr = cuLaunchKernel(rt->fn_moe_router_topk, (unsigned)M, 1, 1, 256, 1, 1, 0, rt->stream, rargs, NULL);
        if (cr != CUDA_SUCCESS) return cr;
      }

      // R8 EUQ MoE + R7 Small-M / Repacked MoE + R5 MoE Prefill (Grouped IMMA) or M=1 Decode
      int add_y = L->has_shexp ? 1 : 0;
      int moe_done = 0;
      if (rt->r8.euq_ready && llb_ggml_is_euq(L->ffn_gate_exps.ty)) {
        cr = llb_cc_r8_emit_moe_euq(rt, L, M, E, D, EFF, K_u, act_kind, add_y);
        if (cr != CUDA_SUCCESS) return cr;
        moe_done = 1;
      }
      if (!moe_done && !rt->exact_mode) {
        if (M >= 2 && M <= 8 && rt->gplan.small_m_gemv_mode > 0) {
          CUresult r7_cr = CUDA_SUCCESS;
          int h = llb_cc_r7_moe_smallm(rt, L, M, E, D, EFF, K_u, act_kind, add_y, &r7_cr);
          if (h < 0) return r7_cr;
          if (h > 0) moe_done = 1;
        }
        if (!moe_done && M >= 1 && (rt->gplan.weight_repack_mode > 0 || rt->gplan.moe_prefill_mode > 0)) {
          CUresult r7_cr = CUDA_SUCCESS;
          int h = llb_cc_r7_moe_repack_prefill(rt, L, M, E, D, EFF, K_u, act_kind, add_y, &r7_cr);
          if (h < 0) return r7_cr;
          if (h > 0) moe_done = 1;
        }
        if (!moe_done && M > 1 && rt->sm_maj >= 8 && rt->gplan.moe_prefill_mode > 0) {
          CUresult r5_cr = CUDA_SUCCESS;
          int h = llb_cc_r5_moe_prefill(rt, L, M, E, D, EFF, K_u, act_kind, add_y, &r5_cr);
          if (h < 0) return r5_cr;
          if (h > 0) moe_done = 1;
        } else if (!moe_done && M == 1 && rt->gplan.moe_decode_mode > 0) {
          CUresult r5_cr = CUDA_SUCCESS;
          int h = llb_cc_r5_moe_decode_m1(rt, L, E, D, EFF, K_u, act_kind, add_y, &r5_cr);
          if (h < 0) return r5_cr;
          if (h > 0) moe_done = 1;
        }
      }

      if (!moe_done) {
      // Fused MoE Gate + Up + Act + Inline Q8_1/F32
      CUdeviceptr mh_f32 = L->moe_down_needs_f32 ? rt->d_moe_h_f32 : 0;
      CUdeviceptr mh_q8  = L->moe_down_needs_f32 ? 0 : rt->d_moe_h_q8;
      uint64_t sg = L->ffn_gate_exps.stride, su = L->ffn_up_exps.stride;
      unsigned gx_gu = (unsigned)((EFF + 31) / 32), gy_gu = (unsigned)(M * K_u);
      if (L->ffn_gate_exps.ty == LLB_TY_Q4_K && L->ffn_up_exps.ty == LLB_TY_Q4_K) {
        void* args[] = {
          &L->ffn_gate_exps.ptr, &L->ffn_up_exps.ptr, &rt->d_moe_ids, &rt->d_x_q8,
          &mh_f32, &mh_q8, &sg, &su, &M, &E, &D, &EFF, &K_u, &act_kind
        };
        cr = cuLaunchKernel(rt->fn_moe_gu_act_q4_k, gx_gu, gy_gu, 1, 256, 1, 1, 0, rt->stream, args, NULL);
      } else if (L->ffn_gate_exps.ty == LLB_TY_Q6_K && L->ffn_up_exps.ty == LLB_TY_Q6_K) {
        void* args[] = {
          &L->ffn_gate_exps.ptr, &L->ffn_up_exps.ptr, &rt->d_moe_ids, &rt->d_x_q8,
          &mh_f32, &mh_q8, &sg, &su, &M, &E, &D, &EFF, &K_u, &act_kind
        };
        cr = cuLaunchKernel(rt->fn_moe_gu_act_q6_k, gx_gu, gy_gu, 1, 256, 1, 1, 0, rt->stream, args, NULL);
      } else if (L->ffn_gate_exps.ty == LLB_TY_Q8_0 && L->ffn_up_exps.ty == LLB_TY_Q8_0) {
        void* args[] = {
          &L->ffn_gate_exps.ptr, &L->ffn_up_exps.ptr, &rt->d_moe_ids, &rt->d_x_q8,
          &mh_f32, &mh_q8, &sg, &su, &M, &E, &D, &EFF, &K_u, &act_kind
        };
        cr = cuLaunchKernel(rt->fn_moe_gu_act_q8_0, gx_gu, gy_gu, 1, 256, 1, 1, 0, rt->stream, args, NULL);
      } else if (llb_cc_is_float_ty(L->ffn_gate_exps.ty) && llb_cc_is_float_ty(L->ffn_up_exps.ty)) {
        int fg = (int)L->ffn_gate_exps.ty, fu = (int)L->ffn_up_exps.ty;
        void* args[] = {
          &L->ffn_gate_exps.ptr, &L->ffn_up_exps.ptr, &rt->d_moe_ids, &rt->d_x_f32,
          &mh_f32, &mh_q8, &sg, &su, &M, &E, &D, &EFF, &K_u, &fg, &fu, &act_kind
        };
        cr = cuLaunchKernel(rt->fn_moe_gu_act_f32, gx_gu, gy_gu, 1, 256, 1, 1, 0, rt->stream, args, NULL);
      } else {
        int fg = (int)L->ffn_gate_exps.ty, fu = (int)L->ffn_up_exps.ty;
        void* args[] = {
          &L->ffn_gate_exps.ptr, &L->ffn_up_exps.ptr, &rt->d_moe_ids, &rt->d_x_f32, &rt->d_x_q8,
          &mh_f32, &mh_q8, &sg, &su, &M, &E, &D, &EFF, &K_u, &fg, &fu, &act_kind
        };
        cr = cuLaunchKernel(rt->fn_moe_gu_act_any, gx_gu, gy_gu, 1, 256, 1, 1, 0, rt->stream, args, NULL);
      }
      if (cr != CUDA_SUCCESS) return cr;

      // Deterministic Zero-Atomic MoE Down + Weighted Top-K Accumulate
      uint64_t sd = L->ffn_down_exps.stride;
      unsigned gx_dn = (unsigned)((D + 3) / 4);
      if (L->ffn_down_exps.ty == LLB_TY_Q4_K) {
        void* args[] = {
          &L->ffn_down_exps.ptr, &rt->d_moe_h_q8, &rt->d_moe_ids, &rt->d_moe_wts,
          &rt->d_sub_out, &sd, &M, &E, &D, &EFF, &K_u, &add_y
        };
        cr = cuLaunchKernel(rt->fn_moe_down_accum_q4_k, gx_dn, (unsigned)M, 1, 128, 1, 1, 0, rt->stream, args, NULL);
      } else if (L->ffn_down_exps.ty == LLB_TY_Q6_K) {
        void* args[] = {
          &L->ffn_down_exps.ptr, &rt->d_moe_h_q8, &rt->d_moe_ids, &rt->d_moe_wts,
          &rt->d_sub_out, &sd, &M, &E, &D, &EFF, &K_u, &add_y
        };
        cr = cuLaunchKernel(rt->fn_moe_down_accum_q6_k, gx_dn, (unsigned)M, 1, 128, 1, 1, 0, rt->stream, args, NULL);
      } else if (L->ffn_down_exps.ty == LLB_TY_Q8_0) {
        void* args[] = {
          &L->ffn_down_exps.ptr, &rt->d_moe_h_q8, &rt->d_moe_ids, &rt->d_moe_wts,
          &rt->d_sub_out, &sd, &M, &E, &D, &EFF, &K_u, &add_y
        };
        cr = cuLaunchKernel(rt->fn_moe_down_accum_q8_0, gx_dn, (unsigned)M, 1, 128, 1, 1, 0, rt->stream, args, NULL);
      } else if (llb_cc_is_float_ty(L->ffn_down_exps.ty)) {
        int dfmt = (int)L->ffn_down_exps.ty;
        void* args[] = {
          &L->ffn_down_exps.ptr, &rt->d_moe_h_f32, &rt->d_moe_ids, &rt->d_moe_wts,
          &rt->d_sub_out, &sd, &M, &E, &D, &EFF, &K_u, &dfmt, &add_y
        };
        cr = cuLaunchKernel(rt->fn_moe_down_accum_f32, gx_dn, (unsigned)M, 1, 128, 1, 1, 0, rt->stream, args, NULL);
      } else {
        int dfmt = (int)L->ffn_down_exps.ty;
        void* args[] = {
          &L->ffn_down_exps.ptr, &rt->d_moe_h_q8, &rt->d_moe_ids, &rt->d_moe_wts,
          &rt->d_sub_out, &sd, &M, &E, &D, &EFF, &K_u, &dfmt, &add_y
        };
        cr = cuLaunchKernel(rt->fn_moe_down_accum_q45, gx_dn, (unsigned)M, 1, 128, 1, 1, 0, rt->stream, args, NULL);
      }
      if (cr != CUDA_SUCCESS) return cr;
      }
    } else {
      // Dense FFN (SwiGLU / GeGLU)
      int ffn_gu_done = 0;
      if (!rt->exact_mode && M > 1 && rt->gplan.ffn_gu_prefill_fusion > 0 && !L->ffn_gu_needs_f32) {
        CUresult r7_cr = CUDA_SUCCESS;
        int h = llb_cc_r7_ffn_gu_fused_imma(rt, &L->ffn_gate, &L->ffn_up, rt->d_x_q8,
                                            ff_opt, rt->d_ffn_q8, M, FF, D, act_kind, &r7_cr);
        if (h < 0) return r7_cr;
        if (h > 0) ffn_gu_done = 1;
      }
      if (!ffn_gu_done) {
      if (M == 1 && rt->sched.use_m1_fused_ffn && !L->ffn_gu_needs_f32 && !L->ffn_down_needs_f32 &&
          L->ffn_gate.ty == LLB_TY_Q4_K && L->ffn_up.ty == LLB_TY_Q4_K) {
        void* args[] = {&L->ffn_gate.ptr, &L->ffn_up.ptr, &rt->d_x_q8, &rt->d_ffn_q8, &FF, &D, &act_kind};
        cr = cuLaunchKernel(rt->fn_ffn_gu_act_q4k_m1, (unsigned)((FF + 31) / 32), 1, 1, 256, 1, 1, 0, rt->stream, args, NULL);
        if (cr != CUDA_SUCCESS) return cr;
      } else if (M == 1 && rt->sched.use_m1_fused_ffn && !L->ffn_gu_needs_f32 && !L->ffn_down_needs_f32 &&
                 L->ffn_gate.ty == LLB_TY_Q8_0 && L->ffn_up.ty == LLB_TY_Q8_0) {
        void* args[] = {&L->ffn_gate.ptr, &L->ffn_up.ptr, &rt->d_x_q8, &rt->d_ffn_q8, &FF, &D, &act_kind};
        cr = cuLaunchKernel(rt->fn_ffn_gu_act_q8_0_m1, (unsigned)((FF + 31) / 32), 1, 1, 256, 1, 1, 0, rt->stream, args, NULL);
        if (cr != CUDA_SUCCESS) return cr;
      } else {
        cr = llb_cc_linear(rt, &L->ffn_gate, rt->d_x_f32, rt->d_x_q8, rt->d_ffn_g, M, FF, D); if (cr != CUDA_SUCCESS) return cr;
        cr = llb_cc_linear(rt, &L->ffn_up,   rt->d_x_f32, rt->d_x_q8, rt->d_ffn_u, M, FF, D); if (cr != CUDA_SUCCESS) return cr;
        if (rt->r8.euq_ready && llb_ggml_is_euq(L->ffn_down.ty)) {
          cr = llb_cc_r8_emit_ffn_act(rt, rt->d_ffn_g, rt->d_ffn_u, ff_opt, 0, 1, M, FF, act_kind);
        } else {
          int nblk_f = M * (FF / 32);
          void* args[] = {&rt->d_ffn_g, &rt->d_ffn_u, &ff_opt, &rt->d_ffn_q8, &M, &FF, &act_kind};
          cr = cuLaunchKernel(rt->fn_ffn_act_q8, (unsigned)((nblk_f + 7) / 8), 1, 1, 256, 1, 1, 0, rt->stream, args, NULL);
        }
        if (cr != CUDA_SUCCESS) return cr;
      }
      }
      cr = llb_cc_linear(rt, &L->ffn_down, rt->d_ffn_f32, rt->d_ffn_q8, rt->d_sub_out, M, D, FF);
      if (cr != CUDA_SUCCESS) return cr;
    }
    LLB_CC_PROF_END(rt);

    // 3g. Residual Add (+ optional post_ffw_norm) + Next Layer Pre-Attn Norm (or Final output_norm!) + Q8_1 / FWHT-EUQ Q8_1
    LLB_CC_PROF_BEGIN(rt, LLB_PROF_NORM_RES);
    {
      CUdeviceptr next_w = (il + 1 < hp->n_layer) ? rt->layers[il + 1].attn_norm.ptr : rt->output_norm.ptr;
      int next_needs_f32 = (il + 1 < hp->n_layer) ? rt->layers[il + 1].attn_needs_f32 : rt->lm_head_needs_f32;
      int next_needs_euq = (il + 1 < hp->n_layer) ? (int)rt->r8.layer_attn_needs_euq[il + 1] : (int)rt->r8.lm_head_needs_euq;
      int next_needs_q8  = (il + 1 < hp->n_layer) ? (int)rt->r8.layer_attn_needs_q8[il + 1]  : (int)rt->r8.lm_head_needs_q8;
      CUdeviceptr xf_next = next_needs_f32 ? rt->d_x_f32 : 0;
      if (rt->r8.euq_ready && next_needs_euq) {
        cr = llb_cc_r8_emit_res_prenorm(rt, rt->d_sub_out,
                                        sp->sandwich_norm ? L->ffn_post_norm.ptr : 0,
                                        rt->d_res, next_w, xf_next,
                                        next_needs_q8, 1, M, D, post_eps, eps);
      } else if (sp->sandwich_norm) {
        void* args[] = {&rt->d_sub_out, &L->ffn_post_norm.ptr, &rt->d_res, &next_w, &xf_next, &rt->d_x_q8, &M, &D, &post_eps, &eps};
        cr = cuLaunchKernel(rt->fn_post_norm_res_prenorm_q8, (unsigned)M, 1, 1, 256, 1, 1, 0, rt->stream, args, NULL);
      } else {
        void* args[] = {&rt->d_sub_out, &rt->d_res, &next_w, &xf_next, &rt->d_x_q8, &M, &D, &eps};
        cr = cuLaunchKernel(rt->fn_res_prenorm_q8, (unsigned)M, 1, 1, 256, 1, 1, 0, rt->stream, args, NULL);
      }
      if (cr != CUDA_SUCCESS) return cr;
    }
    LLB_CC_PROF_END(rt);
  }

  // 4. LM Head on last token (M-1) + optional logit_scale + optional tanh softcap + parallel argmax
  LLB_CC_PROF_BEGIN(rt, LLB_PROF_LM_HEAD);
  {
    CUdeviceptr last_xf = rt->d_x_f32 + (CUdeviceptr)((size_t)(M - 1) * (size_t)D * sizeof(float));
    CUdeviceptr last_xq = rt->d_x_q8  + (CUdeviceptr)((size_t)(M - 1) * (size_t)(D / 32) * 40ull);
    float lscale = sp->has_logit_scale ? hp->logit_scale : 1.0f;
    float scap = sp->has_softcap ? hp->final_logit_softcapping : 0.0f;
    int lm_bp3_done = 0;
    if (!rt->exact_mode && !rt->want_full_logits && rt->gplan.lm_head_bp3_mode > 0 &&
        !rt->lm_head_needs_f32 && !llb_ggml_is_euq(rt->output.ty) && rt->output.ptr != rt->tok_embd.ptr && lscale > 0.0f) {
      CUresult bp3_cr = CUDA_SUCCESS;
      int h = llb_cc_r7_lm_head_bp3(rt, last_xq, rt->d_next_tok, rt->d_next_val, 1, V, D, lscale, scap, &bp3_cr);
      if (h < 0) return bp3_cr;
      if (h > 0) lm_bp3_done = 1;
    }
    if (!lm_bp3_done) {
      cr = llb_cc_linear(rt, &rt->output, last_xf, last_xq, rt->d_logits, 1, V, D);
      if (cr != CUDA_SUCCESS) return cr;

      int one = 1, n_parts = LLB_CC_AM_PARTS;
      void* a1[] = {&rt->d_logits, &rt->d_am_v, &rt->d_am_i, &one, &V, &lscale, &scap};
      cr = cuLaunchKernel(rt->fn_scale_softcap_argmax_part, (unsigned)n_parts, 1, 1, 256, 1, 1, 0, rt->stream, a1, NULL);
      if (cr != CUDA_SUCCESS) return cr;

      void* a2[] = {&rt->d_am_v, &rt->d_am_i, &rt->d_next_tok, &rt->d_next_val, &one, &n_parts};
      cr = cuLaunchKernel(rt->fn_argmax_merge, 1, 1, 1, 64, 1, 1, 0, rt->stream, a2, NULL);
      if (cr != CUDA_SUCCESS) return cr;
    }
  }
  LLB_CC_PROF_END(rt);

  if (graph_mode) {
    int delta = 1;
    void* args[] = {&rt->d_pos, &delta};
    cr = cuLaunchKernel(rt->fn_inc_pos, 1, 1, 1, 32, 1, 1, 0, rt->stream, args, NULL);
    if (cr != CUDA_SUCCESS) return cr;
  }
  return CUDA_SUCCESS;
}

#undef LLB_CC_PROF_BEGIN
#undef LLB_CC_PROF_END

static inline int llb_cc_forward_chunk_ex(LlbCcRuntime* rt, const int32_t* toks, int M, int is_prefill,
                                          int32_t* out_tok, float* out_logits, char* err, size_t cap) {
  if (M <= 0 || M > LLB_CC_M_MAX) { snprintf(err, cap, "invalid chunk M=%d", M); return -1; }
  if (rt->pos + M > rt->ctx_cap) { snprintf(err, cap, "ctx overflow pos=%d M=%d cap=%d", rt->pos, M, rt->ctx_cap); return -1; }
  for (int i = 0; i < M; i++) {
    if (toks[i] < 0 || toks[i] >= rt->meta.hp.n_vocab) {
      snprintf(err, cap, "token id out of range: toks[%d]=%d (vocab=%d)", i, toks[i], rt->meta.hp.n_vocab);
      return -1;
    }
  }
  if (llb_cc_ok(cuMemcpyHtoDAsync(rt->d_tok, toks, (size_t)M * sizeof(int32_t), rt->stream), "HtoD(tok)", err, cap) != 0) return -1;

  rt->prof_n = 0;
  rt->want_full_logits = (out_logits != NULL) ? 1 : 0;
  int can_m1_graph = (M == 1 && rt->use_graph && !(out_logits != NULL && rt->gplan.lm_head_bp3_mode > 0));
  if (can_m1_graph) {
    if (!rt->m1_graph_valid) {
      rt->h_pos_tmp = rt->pos;
      if (llb_cc_ok(cuMemcpyHtoDAsync(rt->d_pos, &rt->h_pos_tmp, sizeof(int32_t), rt->stream), "HtoD(pos)", err, cap) != 0) return -1;
      if (llb_cc_ok(cuStreamBeginCapture(rt->stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL), "BeginCapture", err, cap) != 0) return -1;
      CUresult cr = llb_cc_emit_forward(rt, 1, 0, 1);
      CUresult er = cuStreamEndCapture(rt->stream, &rt->m1_graph);
      if (cr != CUDA_SUCCESS || er != CUDA_SUCCESS) {
        if (rt->m1_graph) { cuGraphDestroy(rt->m1_graph); rt->m1_graph = NULL; }
        snprintf(err, cap, "graph capture failed (%d/%d)", (int)cr, (int)er); return -1;
      }
      if (llb_cc_ok(cuGraphInstantiate(&rt->m1_exec, rt->m1_graph, 0), "GraphInstantiate", err, cap) != 0) {
        cuGraphDestroy(rt->m1_graph); rt->m1_graph = NULL;
        return -1;
      }
      rt->m1_graph_valid = 1;
    }
    if (llb_cc_ok(cuGraphLaunch(rt->m1_exec, rt->stream), "GraphLaunch", err, cap) != 0) return -1;
  } else {
    CUresult cr = llb_cc_emit_forward(rt, M, rt->pos, 0);
    if (llb_cc_ok(cr, "emit_forward", err, cap) != 0) return -1;
    rt->h_pos_tmp = rt->pos + M;
    if (llb_cc_ok(cuMemcpyHtoDAsync(rt->d_pos, &rt->h_pos_tmp, sizeof(int32_t), rt->stream), "HtoD(pos)", err, cap) != 0) return -1;
  }
  rt->pos += M;
  if (out_tok && llb_cc_ok(cuMemcpyDtoHAsync(out_tok, rt->d_next_tok, sizeof(int32_t), rt->stream), "DtoH(tok)", err, cap) != 0) return -1;
  if (out_logits && llb_cc_ok(cuMemcpyDtoHAsync(out_logits, rt->d_logits, (size_t)rt->meta.hp.n_vocab * sizeof(float), rt->stream), "DtoH(lg)", err, cap) != 0) return -1;
  if (llb_cc_ok(cuStreamSynchronize(rt->stream), "StreamSync", err, cap) != 0) return -1;

  if (rt->prof_enabled && rt->prof_n > 0) {
    double* dst_arr = is_prefill ? rt->prof_prefill_ms : rt->prof_decode_ms;
    for (int i = 0; i < rt->prof_n; i++) {
      float ems = 0.0f;
      if (cuEventElapsedTime(&ems, rt->prof_ev_s[i], rt->prof_ev_e[i]) == CUDA_SUCCESS && ems > 0.0f) {
        int st = rt->prof_st[i];
        if (st >= 0 && st < LLB_PROF_N_STAGES) dst_arr[st] += (double)ems;
      }
    }
  }
  return 0;
}

static inline int llb_cc_forward_chunk(LlbCcRuntime* rt, const int32_t* toks, int M, int32_t* out_tok, float* out_logits, char* err, size_t cap) {
  return llb_cc_forward_chunk_ex(rt, toks, M, (M > 1) ? 1 : 0, out_tok, out_logits, err, cap);
}

static inline int llb_cc_prefill(LlbCcRuntime* rt, const int32_t* ids, int n, int32_t* out_tok, float* out_logits, char* err, size_t cap) {
  int off = 0;
  while (off < n) {
    int take = (n - off) > LLB_CC_M_MAX ? LLB_CC_M_MAX : (n - off);
    int last = (off + take == n);
    if (llb_cc_forward_chunk_ex(rt, ids + off, take, 1, last ? out_tok : NULL, last ? out_logits : NULL, err, cap) != 0) return -1;
    off += take;
  }
  return 0;
}

static inline void llb_cc_json_fputs(FILE* fp, const char* s) {
  fputc('"', fp);
  if (s) {
    for (; *s; s++) {
      unsigned char c = (unsigned char)*s;
      if (c == '"' || c == '\\') { fputc('\\', fp); fputc((int)c, fp); }
      else if (c == '\n') fputs("\\n", fp);
      else if (c == '\r') fputs("\\r", fp);
      else if (c == '\t') fputs("\\t", fp);
      else if (c >= 0x20) fputc((int)c, fp);
    }
  }
  fputc('"', fp);
}

static inline void llb_cc_write_stages_obj(FILE* fp, const double ms[LLB_PROF_N_STAGES]) {
  fprintf(fp,
          "{\"embed\":%.4f,\"qkv\":%.4f,\"qk_rope\":%.4f,\"attn\":%.4f,"
          "\"wo\":%.4f,\"ffn_or_moe\":%.4f,\"norm_res\":%.4f,\"lm_head\":%.4f}",
          ms[LLB_PROF_EMBED], ms[LLB_PROF_QKV], ms[LLB_PROF_QK_ROPE], ms[LLB_PROF_ATTN],
          ms[LLB_PROF_WO], ms[LLB_PROF_FFN_OR_MOE], ms[LLB_PROF_NORM_RES], ms[LLB_PROF_LM_HEAD]);
}

static inline int llb_cc_write_profile_json(const LlbCcRuntime* rt, const char* path,
                                            int m_prefill, int m_decode, double pp_ms, double tg_ms) {
  if (!path || !*path) return 0;
  char tmp_path[1024];
  int use_atomic = (snprintf(tmp_path, sizeof tmp_path, "%s.%ld.tmp", path, (long)getpid()) < (int)sizeof(tmp_path));
  FILE* fp = fopen(use_atomic ? tmp_path : path, "wb");
  if (!fp) return -1;
  double total_stages[LLB_PROF_N_STAGES];
  for (int i = 0; i < LLB_PROF_N_STAGES; i++) total_stages[i] = rt->prof_prefill_ms[i] + rt->prof_decode_ms[i];
  double pp_tok_s = (m_prefill > 0 && pp_ms > 0.0) ? ((double)m_prefill * 1000.0 / pp_ms) : 0.0;
  double tg_tok_s = (m_decode > 0 && tg_ms > 0.0) ? ((double)m_decode * 1000.0 / tg_ms) : 0.0;
  double total_ms = pp_ms + tg_ms;
  const LlbScheduleSpec* sc = &rt->sched;

  fputs("{\n  \"backend\": \"cuda\",\n  \"device_name\": ", fp);
  llb_cc_json_fputs(fp, rt->device_name);
  fputs(",\n  \"model_name\": ", fp);
  llb_cc_json_fputs(fp, rt->spec.name);
  fprintf(fp,
          ",\n  \"M_prefill\": %d,\n  \"M_decode\": %d,\n  \"pp_tok_s\": %.4f,\n  \"tg_tok_s\": %.4f,"
          "\n  \"pp_ms\": %.4f,\n  \"tg_ms\": %.4f,\n  \"total_ms\": %.4f,\n  \"graph_enabled\": %s,\n  \"stages_ms\": ",
          m_prefill, m_decode, pp_tok_s, tg_tok_s, pp_ms, tg_ms, total_ms, rt->use_graph ? "true" : "false");
  llb_cc_write_stages_obj(fp, total_stages);
  fputs(",\n  \"stages_prefill_ms\": ", fp);
  llb_cc_write_stages_obj(fp, rt->prof_prefill_ms);
  fputs(",\n  \"stages_decode_ms\": ", fp);
  llb_cc_write_stages_obj(fp, rt->prof_decode_ms);
  fprintf(fp,
          ",\n  \"schedule\": {"
          "\"q4k_imma_min_m\":%d,\"q4k_imma_128_min_m\":%d,\"q4k_tile_variant\":\"%s\","
          "\"q8_imma_min_m\":%d,\"q6k_imma_min_m\":%d,\"attn_prefill_tiled_min_m\":%d,"
          "\"flash_decode_split_k\":%d,\"use_m1_fused_qkv\":%s,\"use_m1_fused_ffn\":%s,"
          "\"cpu_tile_n\":%d,\"vk_workgroup_x\":%d,\"vk_subgroup_size\":%d},"
          "\n  \"graph_plan\": {"
          "\"moe_prefill_mode\":%d,\"moe_decode_mode\":%d,\"imma_pipeline_mode\":%d,"
          "\"q6k_imma_mode\":%d,\"attn_prefill_mode\":%d,\"qkv_prefill_fusion\":%d,"
          "\"qkv_m1_mixed_fusion\":%d,\"rope_fast_f32\":%d,\"metal_decode_mode\":%d,"
          "\"metal_prefill_mode\":%d,\"vk_decode_mode\":%d,\"vk_prefill_mode\":%d,"
          "\"vk_desc_mode\":%d,\"small_m_gemv_mode\":%d,\"weight_repack_mode\":%d,"
          "\"ffn_gu_prefill_fusion\":%d,\"epilogue_resnorm_fusion\":%d,"
          "\"graph_bucket_mode\":%d,\"l2_persist_mode\":%d,\"lm_head_bp3_mode\":%d}\n}\n",
          sc->q4k_imma_min_m, sc->q4k_imma_128_min_m, llb_cg_q4k_tile_name(sc->q4k_tile_variant),
          sc->q8_imma_min_m, sc->q6k_imma_min_m, sc->attn_prefill_tiled_min_m,
          sc->flash_decode_split_k, sc->use_m1_fused_qkv ? "true" : "false", sc->use_m1_fused_ffn ? "true" : "false",
          sc->cpu_tile_n, sc->vk_workgroup_x, sc->vk_subgroup_size,
          rt->gplan.moe_prefill_mode, rt->gplan.moe_decode_mode, rt->gplan.imma_pipeline_mode,
          rt->gplan.q6k_imma_mode, rt->gplan.attn_prefill_mode, rt->gplan.qkv_prefill_fusion,
          rt->gplan.qkv_m1_mixed_fusion, rt->gplan.rope_fast_f32, rt->gplan.metal_decode_mode,
          rt->gplan.metal_prefill_mode, rt->gplan.vk_decode_mode, rt->gplan.vk_prefill_mode,
          rt->gplan.vk_desc_mode, rt->gplan.small_m_gemv_mode, rt->gplan.weight_repack_mode,
          rt->gplan.ffn_gu_prefill_fusion, rt->gplan.epilogue_resnorm_fusion,
          rt->gplan.graph_bucket_mode, rt->gplan.l2_persist_mode, rt->gplan.lm_head_bp3_mode);
  int fc = fclose(fp);
  if (fc != 0) { if (use_atomic) unlink(tmp_path); return -1; }
  if (use_atomic && rename(tmp_path, path) != 0) { unlink(tmp_path); return -1; }
  return 0;
}

static inline int llb_cc_run_cli_r5(int argc, char** argv, const LlbArchSpec* spec,
                                    const LlbScheduleSpec* sched_in, const LlbGraphPlanSpec* gplan_in) {
  const char* gguf_path = getenv("LLB_GGUF");
  const char* prompt = NULL;
  const char* raw_tokens = NULL;
  const char* logits_out = NULL;
  const char* decode_logits_out = NULL;
  const char* profile_out = NULL;
  int max_tokens = 64, ctx_cap = 4096, bench_pp = 0, bench_tg = 0;
  int exact_mode = 0, no_graph = 0, raw_prompt = 0, chat_mode = 0;

  LlbGraphPlanSpec gplan_eff;
  if (gplan_in) gplan_eff = *gplan_in;
  else { LlbGraphPlanSpec gdef = LLB_GRAPH_PLAN_DEFAULT; gplan_eff = gdef; }
  if (llb_euq_apply_cli_overrides(argc, argv, &gplan_eff, NULL) != 0) {
    fprintf(stderr, "[ee-%s] error: invalid --euq / --euq-group option\n", spec->name);
    return 2;
  }

  for (int i = 1; i < argc; i++) {
    if ((!strcmp(argv[i], "-m") || !strcmp(argv[i], "--model")) && i + 1 < argc) gguf_path = argv[++i];
    else if ((!strcmp(argv[i], "-p") || !strcmp(argv[i], "--prompt")) && i + 1 < argc) prompt = argv[++i];
    else if (!strcmp(argv[i], "--raw-tokens") && i + 1 < argc) raw_tokens = argv[++i];
    else if (!strcmp(argv[i], "--logits-out") && i + 1 < argc) logits_out = argv[++i];
    else if (!strcmp(argv[i], "--decode-logits-out") && i + 1 < argc) decode_logits_out = argv[++i];
    else if (!strcmp(argv[i], "--profile-out") && i + 1 < argc) profile_out = argv[++i];
    else if ((!strcmp(argv[i], "-n") || !strcmp(argv[i], "--max-tokens")) && i + 1 < argc) max_tokens = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) ctx_cap = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--bench-pp") && i + 1 < argc) bench_pp = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--bench-tg") && i + 1 < argc) bench_tg = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--exact")) exact_mode = 1;
    else if (!strcmp(argv[i], "--no-graph")) no_graph = 1;
    else if (!strcmp(argv[i], "--raw")) raw_prompt = 1;
    else if (!strcmp(argv[i], "--chat")) chat_mode = 1;
    else if ((!strcmp(argv[i], "--euq") || !strcmp(argv[i], "--euq-group") ||
              !strcmp(argv[i], "--euq-save") || !strcmp(argv[i], "--euq-load")) && i + 1 < argc) { i++; }
    else if (!strcmp(argv[i], "--euq-keep-lmhead")) {}
    else if (argv[i][0] != '-' && strstr(argv[i], ".gguf") != NULL) gguf_path = argv[i];
  }
  if (!gguf_path) {
    fprintf(stderr, "usage: llb-%s -m <model.gguf> [-p <prompt> | --raw-tokens 1,2,3] [-n 64] [--chat] [--euq off|h4|lm4|q3h|q25h|mix12g] [--euq-save p.eukc] [--euq-load p.eukc] [--bench-pp 128 --bench-tg 128] [--profile-out p.json] [--logits-out l.f32] [--decode-logits-out d.f32]\n", spec->name);
    return 2;
  }

  LlbCcRuntime* rt = (LlbCcRuntime*)calloc(1, sizeof(LlbCcRuntime));
  char err[512] = {0};
  if (llb_cc_init_r5(rt, spec, sched_in, &gplan_eff, gguf_path, ctx_cap, exact_mode, no_graph, profile_out != NULL, err, sizeof err) != 0) {
    fprintf(stderr, "[ee-%s] init error: %s\n", spec->name, err);
    llb_cc_free(rt); free(rt); return 1;
  }
  const LlbCgHParams* hp = &rt->meta.hp;
  fprintf(stderr, "[ee-%s] loaded '%s' arch=%s L=%d D=%d FF=%d MoE=%d/%d(eff=%d,sh=%d) H=%d KV=%d HD=%d SWA=%d V=%d ctx=%d graph=%d (w=%.2f GiB kv=%.1f MiB)\n",
          spec->name, hp->name[0] ? hp->name : gguf_path, hp->arch,
          hp->n_layer, hp->n_embd, hp->n_ff, rt->eff_topk, rt->eff_n_experts, rt->eff_exp_ff, rt->eff_shexp_ff,
          hp->n_head, hp->n_head_kv, hp->head_dim,
          hp->sliding_window, hp->n_vocab, rt->ctx_cap, rt->use_graph,
          (double)rt->vram_weights_bytes / (1024.0*1024.0*1024.0), (double)rt->vram_kv_bytes / (1024.0*1024.0));

  if (bench_pp > 0 || bench_tg > 0) {
    int pp = bench_pp > 0 ? bench_pp : 128, tg = bench_tg > 0 ? bench_tg : 64;
    int32_t* ptoks = (int32_t*)malloc((size_t)pp * sizeof(int32_t));
    if (!ptoks) { fprintf(stderr, "oom ptoks\n"); llb_cc_free(rt); free(rt); return 1; }
    for (int i = 0; i < pp; i++) {
      int32_t tid = (i == 0 && hp->bos_token_id >= 0 && hp->bos_token_id < hp->n_vocab)
                        ? hp->bos_token_id
                        : ((100 + (i % 1000)) % hp->n_vocab);
      ptoks[i] = tid;
    }
    int32_t tok = 0;
    llb_cc_reset(rt);
    if (llb_cc_prefill(rt, ptoks, 1, &tok, NULL, err, sizeof err) != 0 ||
        llb_cc_forward_chunk_ex(rt, &tok, 1, 0, &tok, NULL, err, sizeof err) != 0) {
      fprintf(stderr, "warmup err: %s\n", err); free(ptoks); llb_cc_free(rt); free(rt); return 1;
    }
    llb_cc_reset(rt);
    double t0 = llb_cc_now_ms();
    if (llb_cc_prefill(rt, ptoks, pp, &tok, NULL, err, sizeof err) != 0) {
      fprintf(stderr, "pp err: %s\n", err); free(ptoks); llb_cc_free(rt); free(rt); return 1;
    }
    double pp_ms = llb_cc_now_ms() - t0;
    double t1 = llb_cc_now_ms();
    for (int i = 0; i < tg; i++) {
      if (llb_cc_forward_chunk_ex(rt, &tok, 1, 0, &tok, NULL, err, sizeof err) != 0) {
        fprintf(stderr, "tg err: %s\n", err); free(ptoks); llb_cc_free(rt); free(rt); return 1;
      }
    }
    double tg_ms = llb_cc_now_ms() - t1;
    if (profile_out && llb_cc_write_profile_json(rt, profile_out, pp, tg, pp_ms, tg_ms) != 0) {
      fprintf(stderr, "[ee-%s] warn: failed writing profile to %s\n", spec->name, profile_out);
    }
    // Optional post-bench logit dumps without polluting timed pp_ms / tg_ms
    if (logits_out || decode_logits_out) {
      float* h_lg = (float*)malloc((size_t)hp->n_vocab * sizeof(float));
      if (h_lg) {
        int32_t t_chk = 0;
        llb_cc_reset(rt);
        if (llb_cc_prefill(rt, ptoks, pp, &t_chk, logits_out ? h_lg : NULL, err, sizeof err) == 0) {
          if (logits_out) { FILE* lf = fopen(logits_out, "wb"); if (lf) { fwrite(h_lg, sizeof(float), (size_t)hp->n_vocab, lf); fclose(lf); } }
          if (decode_logits_out && rt->pos < rt->ctx_cap) {
            // Amendment A1: feed fixed deterministic probe token ptoks[0] (never model-dependent t_chk)
            int32_t t_probe = ptoks[0];
            int32_t t_nxt = 0;
            if (llb_cc_forward_chunk_ex(rt, &t_probe, 1, 0, &t_nxt, h_lg, err, sizeof err) == 0) {
              FILE* df = fopen(decode_logits_out, "wb"); if (df) { fwrite(h_lg, sizeof(float), (size_t)hp->n_vocab, df); fclose(df); }
            }
          }
        }
        free(h_lg);
      }
    }
    printf("{\"model\":\"%s\",\"pp_tokens\":%d,\"pp_ms\":%.2f,\"pp_tok_s\":%.2f,\"tg_tokens\":%d,\"tg_ms\":%.2f,\"tg_tok_s\":%.2f,\"graph\":%d}\n",
           spec->name, pp, pp_ms, (double)pp * 1000.0 / pp_ms, tg, tg_ms, (double)tg * 1000.0 / tg_ms, rt->use_graph);
    free(ptoks); llb_cc_free(rt); free(rt); return 0;
  }

  int32_t* pids = (int32_t*)malloc(65536 * sizeof(int32_t));
  if (!pids) { fprintf(stderr, "oom pids\n"); llb_cc_free(rt); free(rt); return 1; }
  int pn = 0;
  if (raw_tokens) {
    const char* s = raw_tokens;
    while (*s && pn < 65535) {
      while (*s == ',' || *s == ' ') s++;
      if (!*s) break;
      char* end = NULL; long v = strtol(s, &end, 10);
      if (end == s) break;
      pids[pn++] = (int32_t)v; s = end;
    }
  } else {
    const char* ptext = prompt ? prompt : "What is 2 + 2?";
    int enc_rc = 0;
    if (chat_mode && spec->chat_prefix && spec->chat_suffix) {
      size_t sz = strlen(spec->chat_prefix) + strlen(ptext) + strlen(spec->chat_suffix) + 16;
      char* full = (char*)malloc(sz);
      if (!full) { free(pids); llb_cc_free(rt); free(rt); return 1; }
      snprintf(full, sz, "%s%s%s", spec->chat_prefix, ptext, spec->chat_suffix);
      enc_rc = llb_cg_tok_encode(&rt->meta, full, 1, pids, 65535);
      free(full);
      if (enc_rc >= 0) pn = enc_rc;
    } else {
      if (hp->add_bos_token && hp->bos_token_id >= 0 && !raw_prompt) pids[pn++] = hp->bos_token_id;
      enc_rc = llb_cg_tok_encode(&rt->meta, ptext, 1, pids + pn, 65535 - pn);
      if (enc_rc >= 0) pn += enc_rc;
    }
    if (enc_rc == -2) {
      fprintf(stderr, "[ee-%s] error: SentencePiece --prompt encoding is not supported; pass --raw-tokens (e.g. from llama-server /tokenize)\n", spec->name);
      free(pids); llb_cc_free(rt); free(rt); return 1;
    }
    if (enc_rc < 0) {
      fprintf(stderr, "[ee-%s] error: prompt exceeds maximum token buffer (65535)\n", spec->name);
      free(pids); llb_cc_free(rt); free(rt); return 1;
    }
  }
  if (pn <= 0) {
    fprintf(stderr, "[ee-%s] error: empty prompt (0 tokens)\n", spec->name);
    free(pids); llb_cc_free(rt); free(rt); return 1;
  }
  fprintf(stderr, "[ee-%s] prompt_tokens=%d:", spec->name, pn);
  for (int i = 0; i < pn && i < 24; i++) fprintf(stderr, " %d", pids[i]);
  fprintf(stderr, "\n");

  float* h_lg = (logits_out || decode_logits_out) ? (float*)malloc((size_t)hp->n_vocab * sizeof(float)) : NULL;
  int32_t next_tok = 0;
  double t0 = llb_cc_now_ms();
  if (llb_cc_prefill(rt, pids, pn, &next_tok, logits_out ? h_lg : NULL, err, sizeof err) != 0) {
    fprintf(stderr, "[ee-%s] prefill error: %s\n", spec->name, err);
    free(h_lg); free(pids); llb_cc_free(rt); free(rt); return 1;
  }
  double pp_ms = llb_cc_now_ms() - t0;
  if (logits_out && h_lg) { FILE* lf = fopen(logits_out, "wb"); if (lf) { fwrite(h_lg, sizeof(float), (size_t)hp->n_vocab, lf); fclose(lf); } }

  int32_t* gen = (int32_t*)malloc((size_t)(max_tokens + 4) * sizeof(int32_t));
  int gn = 0, dec_steps_run = 0, dec_lg_written = 0;
  double t_dec = llb_cc_now_ms();
  for (int step = 0; step < max_tokens; step++) {
    gen[gn++] = next_tok;
    if (rt->meta.tok.loaded) {
      if (llb_cg_tok_is_eog(&rt->meta.tok, next_tok)) break;
      char piece[512] = {0};
      int pl = llb_cg_tok_piece(&rt->meta.tok, next_tok, piece, sizeof piece);
      if (pl > 0) { fwrite(piece, 1, (size_t)pl, stdout); fflush(stdout); }
    }
    if (step + 1 >= max_tokens || rt->pos >= rt->ctx_cap) break;
    int32_t nxt = 0;
    float* want_dec_lg = (decode_logits_out && !dec_lg_written && h_lg) ? h_lg : NULL;
    if (llb_cc_forward_chunk_ex(rt, &next_tok, 1, 0, &nxt, want_dec_lg, err, sizeof err) != 0) { fprintf(stderr, "\ndecode err: %s\n", err); break; }
    dec_steps_run++;
    if (want_dec_lg) {
      FILE* df = fopen(decode_logits_out, "wb");
      if (df) { fwrite(h_lg, sizeof(float), (size_t)hp->n_vocab, df); fclose(df); }
      dec_lg_written = 1;
    }
    next_tok = nxt;
  }
  // Ensure --decode-logits-out is still emitted even if step 0 hit EOG or max_tokens==1
  if (decode_logits_out && !dec_lg_written && h_lg && rt->pos < rt->ctx_cap) {
    int32_t nxt = 0;
    if (llb_cc_forward_chunk_ex(rt, &next_tok, 1, 0, &nxt, h_lg, err, sizeof err) == 0) {
      FILE* df = fopen(decode_logits_out, "wb");
      if (df) { fwrite(h_lg, sizeof(float), (size_t)hp->n_vocab, df); fclose(df); }
      dec_steps_run++;
    }
  }
  double dec_ms = llb_cc_now_ms() - t_dec;
  if (profile_out && llb_cc_write_profile_json(rt, profile_out, pn, dec_steps_run, pp_ms, dec_ms) != 0) {
    fprintf(stderr, "[ee-%s] warn: failed writing profile to %s\n", spec->name, profile_out);
  }
  fputc('\n', stdout);
  fprintf(stderr, "[ee-%s] gen_ids(%d):", spec->name, gn);
  for (int i = 0; i < gn && i < 32; i++) fprintf(stderr, " %d", gen[i]);
  fprintf(stderr, "\n[ee-%s] timing: prefill=%d tok in %.1f ms (%.1f tok/s), decode=%d tok in %.1f ms (%.1f tok/s)\n",
          spec->name, pn, pp_ms, pp_ms > 0 ? (double)pn * 1000.0 / pp_ms : 0.0,
          gn > 1 ? gn - 1 : 0, dec_ms, (gn > 1 && dec_ms > 0) ? (double)(gn - 1) * 1000.0 / dec_ms : 0.0);

  free(gen); free(h_lg); free(pids);
  llb_cc_free(rt); free(rt);
  return 0;
}

static inline int llb_cc_run_cli_ex(int argc, char** argv, const LlbArchSpec* spec, const LlbScheduleSpec* sched_in) {
  return llb_cc_run_cli_r5(argc, argv, spec, sched_in, NULL);
}

static inline int llb_cc_run_cli(int argc, char** argv, const LlbArchSpec* spec) {
  return llb_cc_run_cli_r5(argc, argv, spec, NULL, NULL);
}

#endif // LLB_COMMON_CUDA_H
