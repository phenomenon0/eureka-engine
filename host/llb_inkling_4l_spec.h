// host/llb_inkling_4l_spec.h — Clean C11/C23 Sub-0.42ms EUQ-H4 DSpark (Mode A) +
// 4-Layer KV-Borrowing Fast Drafter (Mode B: Explicit 4L Assistant OR Zero-Extra-Weights
// 4L Looped Early-Exit Self-Drafter) + Zero-Sync Speculative Orchestrator & Minsky Rollback
// Coordinator for Inkling 2 Mini (`inkling2_loop`).
//
// Strictly file-disjoint from `host/llb_inkling.h` / `host/llb_inkling_dspark.h`:
// pure CUDA Driver API + lazy NVRTC compilation of embedded `host/llb_inkling_dspark_euq.cuh`.
#ifndef LLB_INKLING_4L_SPEC_H
#define LLB_INKLING_4L_SPEC_H

#include <cuda.h>
#include <nvrtc.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <direct.h>
#include <process.h>
#define INK_4L_MKDIR(p) _mkdir(p)
#define INK_4L_GETPID() ((long)_getpid())
#else
#include <sys/stat.h>
#include <unistd.h>
#define INK_4L_MKDIR(p) mkdir((p), 0755)
#define INK_4L_GETPID() ((long)getpid())
#endif

#include "llb_inkling_fmt.h"

#ifdef __CPPCHECK__
static const char ink_dspark_euq_cuh_src[] = "";
#else
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"
#endif
static const char ink_dspark_euq_cuh_src[] = {
#embed "llb_inkling_dspark_euq.cuh"
  , 0
};
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
#endif

// ---- Architecture & Buffer Constants ----------------------------------------
#define INK_DSE_HIDDEN       2304
#define INK_DSE_INTER        9216
#define INK_DSE_HEADS        24
#define INK_DSE_KV_HEADS     8
#define INK_DSE_HEAD_DIM     128
#define INK_DSE_QDIM         3072
#define INK_DSE_KVDIM        1024
#define INK_DSE_MARKOV_RANK  256
#define INK_DSE_JOINT_DIM    5120
#define INK_DSE_BLOCK        8
#define INK_DSE_MAX_BEAM     4
#define INK_DSE_POOL_CAP     64
#define INK_DSE_MAX_TREE     16
#define INK_DSE_MAX_DEPTH    8
#define INK_DSE_Q8_1_BYTES   48
#define INK_DSE_S1_CTAS      410
#define INK_DSE_S1_CANDS     3280
#define INK_DSE_SWA_RING     2048
#define INK_DSE_RHT_SEED     0x51A7F00Du
#define INK_4L_NUM_LAYERS    4
#define INK_4L_MAX_K         8
#define INK_4L_LM_PARTS      512
#define INK_4L_ATTN_SPLIT_K  8

// ---- Shared Binary-Compatible Tree, Commit & Acceptance Descriptors ---------
typedef struct {
  int32_t M;
  int32_t tok[INK_DSE_MAX_TREE];
  int8_t  parent[INK_DSE_MAX_TREE];
  uint8_t depth[INK_DSE_MAX_TREE];
  uint8_t anc[INK_DSE_MAX_TREE * INK_DSE_MAX_DEPTH];
  int8_t  sconv_lag[INK_DSE_MAX_TREE * 3];
} InkDseTree;

typedef struct {
  uint64_t k_ptr[INK_N_VISITS];
  uint64_t v_ptr[INK_N_VISITS];
  int32_t  cap[INK_N_VISITS];
  uint8_t  is_swa[INK_N_VISITS];
} InkDseCommitKvTable;

typedef struct {
  uint64_t ck[INK_N_VISITS];
  uint64_t cv[INK_N_VISITS];
  uint64_t ca[INK_N_VISITS];
  uint64_t cm[INK_N_VISITS];
} InkDseCommitSconvTable;

typedef struct {
  int32_t n_acc;
  int32_t n_draft_matched;
  int32_t next_anchor;
  int32_t rollback_pos;
  int32_t needs_rollback;
  int32_t last_accepted_node;
  int32_t acc_path[INK_DSE_MAX_TREE];
  int32_t emitted[INK_DSE_MAX_TREE];
} InkSpecAcceptResult;

// Exact Minsky Rollback Coordinator Handoff Descriptor (for `host/llb_inkling_minsky.h`)
typedef struct {
  int32_t target_pos;              // exact KV sequence position after accept/rollback
  int32_t needs_rollback;          // 1 if KV/ShortConv rewind/compact needed, 0 if clean full accept
  int32_t n_acc;                   // number of accepted/committed tokens along path
  int32_t last_accepted_node;      // verified node index for anchor hidden / tap continuity
  int32_t acc_path[INK_DSE_MAX_TREE];
} InkSpecMinskyRollback;

typedef struct {
  CUdeviceptr ptr;
  int         fmt;
  int         rows;
  int         cols;
} InkDseTensorDev;

typedef struct {
  CUdeviceptr q4;     // tile-major or linear EUQ-H4 nibbles
  CUdeviceptr sc;     // tile-major u32 (f16x2) or linear f16 scales
  int         rows;
  int         cols;
  size_t      bytes;
} InkDseH4Mat;

// ---- Shared NVRTC Compiled Module (1 module shared by Mode A, Mode B & SpecCtrl)
typedef struct {
  CUcontext  ctx;
  CUstream   stream;
  CUmodule   mod;
  int        sm_maj;
  int        sm_min;
  int        ready;

  // Packers
  CUfunction fn_pack_h4_tile;
  CUfunction fn_pack_h4_pair_gu;
  CUfunction fn_pack_h4_linear;
  CUfunction fn_pack_h4_pair128_linear;
  CUfunction fn_pack_h4_markov_rec;
  CUfunction fn_pack_q2h_screen;
  CUfunction fn_pack_q1h_screen;

  // Mode A: EUQ-H4 DSpark backbone + screening + race-free zero-loop Markov
  CUfunction fn_fwht64_q8_1;
  CUfunction fn_embed_mask_rmsnorm_fwht64_q8;
  CUfunction fn_splitk_res_rmsnorm_fwht64_q8;
  CUfunction fn_splitk_final_norm_fwht64_quant;
  CUfunction fn_mix_taps_fwht64_q8;
  CUfunction fn_ctx_rope_kv_write;
  CUfunction fn_rmsnorm_rope_qk;
  CUfunction fn_block_attn_fwht64_q8;
  CUfunction fn_gemm_h4_imma;
  CUfunction fn_gemm_h4_pair_gu_swiglu_fwht64_q8;
  CUfunction fn_screen_q2h_topk_s1;
  CUfunction fn_screen_q1h_topk_s1;
  CUfunction fn_top_cand_s2;
  CUfunction fn_markov_preproj_h4;
  CUfunction fn_markov_step_gru_h4;
  CUfunction fn_markov_hidden_out_h4_q8;
  CUfunction fn_score_cand_exact;
  CUfunction fn_score_cand_top2_b1;
  CUfunction fn_block8_init;
  CUfunction fn_beam_init;
  CUfunction fn_beam_expand;
  CUfunction fn_beam_finalize_tree;

  // Mode B: 4L KV-Borrowing Fast Drafter (Assistant Pack & 4L-SelfDraft MoE)
  CUfunction fn_4l_embed_norm;
  CUfunction fn_4l_res_rmsnorm_fwht64_q8;
  CUfunction fn_4l_gemv_h4_q8;
  CUfunction fn_4l_pair_gu_act_fwht64_q8;
  CUfunction fn_4l_q_norm_rope_dpos;
  CUfunction fn_4l_borrow_attn_splitk;
  CUfunction fn_4l_borrow_attn_reduce_fwht64_q8;
  CUfunction fn_4l_lm_argmax_h4_part;
  CUfunction fn_4l_argmax_conf_gate;
  CUfunction fn_4l_moe_route_scores;
  CUfunction fn_4l_moe_route_topk8;
  CUfunction fn_4l_moe_gu_situ_h4_q8;
  CUfunction fn_4l_moe_dn_reduce_h4_q8;

  // Zero-Sync Speculative Acceptance + 48-Visit Commit
  CUfunction fn_spec_verify_accept;
  CUfunction fn_compact_taps;
  CUfunction fn_commit_kv_all48;
  CUfunction fn_commit_sconv_all48;
} InkDseCuda;

// ---- Internal Utilities -----------------------------------------------------
static inline uint64_t ink_4l_fnv64(const char* s, size_t n) {
  uint64_t h = 14695981039346656037ull;
  for (size_t i = 0; i < n; i++) h = (h ^ (uint8_t)s[i]) * 1099511628211ull;
  return h;
}

static inline void ink_4l_mkdirs(const char* dir) {
  char tmp[4096];
  size_t n = strlen(dir);
  if (n == 0 || n >= sizeof tmp) return;
  memcpy(tmp, dir, n + 1);
  for (size_t k = 1; k < n; k++) {
    if (tmp[k] == '/' || tmp[k] == '\\') {
      if (k == 2 && tmp[1] == ':') continue;
      char sep = tmp[k];
      tmp[k] = 0;
      (void)INK_4L_MKDIR(tmp);
      tmp[k] = sep;
    }
  }
  (void)INK_4L_MKDIR(tmp);
}

static inline CUdeviceptr ink_4l_dalloc(size_t n) {
  CUdeviceptr p = 0;
  if (n == 0) n = 16;
  if (cuMemAlloc(&p, n) != CUDA_SUCCESS) return 0;
  if (cuMemsetD8(p, 0, n) != CUDA_SUCCESS) {
    (void)cuMemFree(p);
    return 0;
  }
  return p;
}

static inline void ink_4l_dfree(CUdeviceptr* p) {
  if (p && *p) {
    (void)cuMemFree(*p);
    *p = 0;
  }
}

static inline void ink_4l_hfree(void** p) {
  if (p && *p) {
    (void)cuMemFreeHost(*p);
    *p = NULL;
  }
}

static inline void ink_dse_cuda_free(InkDseCuda* dc) {
  if (!dc) return;
  if (dc->mod) {
    (void)cuModuleUnload(dc->mod);
    dc->mod = NULL;
  }
  dc->ready = 0;
}

static inline int ink_dse_cuda_init(InkDseCuda* dc, CUcontext ctx, CUstream stream,
                                    char* err, size_t err_cap) {
  if (!dc) return -1;
  memset(dc, 0, sizeof *dc);
  dc->ctx = ctx;
  dc->stream = stream;

  CUdevice dev = 0;
  if (cuCtxGetDevice(&dev) != CUDA_SUCCESS) {
    if (cuDeviceGet(&dev, 0) != CUDA_SUCCESS) {
      if (err && err_cap) snprintf(err, err_cap, "dse_cuda: cuDeviceGet failed");
      return -1;
    }
  }
  int maj = 0, min = 0;
  (void)cuDeviceGetAttribute(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
  (void)cuDeviceGetAttribute(&min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
  dc->sm_maj = maj;
  dc->sm_min = min;

  const char* src = ink_dspark_euq_cuh_src;
  size_t src_len = sizeof(ink_dspark_euq_cuh_src) - 1u;
  char* ext_buf = NULL;
  const char* env_cuh = getenv("LLB_INK_DSE_CUH_PATH");
  if (env_cuh && *env_cuh) {
    FILE* fp = fopen(env_cuh, "rb");
    if (fp) {
      if (fseek(fp, 0, SEEK_END) == 0) {
        long sz = ftell(fp);
        if (sz > 0 && sz < (32L << 20) && fseek(fp, 0, SEEK_SET) == 0) {
          ext_buf = (char*)malloc((size_t)sz + 1u);
          if (ext_buf && fread(ext_buf, 1, (size_t)sz, fp) == (size_t)sz) {
            ext_buf[sz] = 0;
            src = ext_buf;
            src_len = (size_t)sz;
          } else {
            free(ext_buf);
            ext_buf = NULL;
          }
        }
      }
      fclose(fp);
    }
  }

  uint64_t h = ink_4l_fnv64(src, src_len);
  char cache_dir[3800] = {0}, cache_path[4096] = {0};
  const char* ex = getenv("BEND_GPU_CACHE_DIR");
  const char* xdg = getenv("XDG_CACHE_HOME");
  const char* home = getenv("HOME");
  if (ex && *ex) snprintf(cache_dir, sizeof cache_dir, "%s", ex);
  else if (xdg && xdg[0] == '/') snprintf(cache_dir, sizeof cache_dir, "%s/eureka/nvrtc", xdg);
  else if (home && home[0] == '/') snprintf(cache_dir, sizeof cache_dir, "%s/.cache/eureka/nvrtc", home);
  else snprintf(cache_dir, sizeof cache_dir, "/var/tmp/eureka-nvrtc-cache");

  if (cache_dir[0]) {
    ink_4l_mkdirs(cache_dir);
    snprintf(cache_path, sizeof cache_path, "%s/inkling-dspark-euq-%016llx-sm%d%d.gpu",
             cache_dir, (unsigned long long)h, maj, min);
    FILE* cfp = fopen(cache_path, "rb");
    if (cfp) {
      if (fseek(cfp, 0, SEEK_END) == 0) {
        long csz = ftell(cfp);
        if (csz > 8 && csz < (64L << 20) && fseek(cfp, 0, SEEK_SET) == 0) {
          char* cbuf = (char*)malloc((size_t)csz + 1u);
          if (cbuf && fread(cbuf, 1, (size_t)csz, cfp) == (size_t)csz) {
            cbuf[csz] = 0;
            uint64_t key = 0;
            memcpy(&key, cbuf, 8);
            if (key == h && cuModuleLoadData(&dc->mod, cbuf + 8) == CUDA_SUCCESS) {
              free(cbuf);
              fclose(cfp);
              free(ext_buf);
              goto load_syms;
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
    if (nvrtcCreateProgram(&prog, src, "llb_inkling_dspark_euq.cuh", 0, NULL, NULL) != NVRTC_SUCCESS) {
      free(ext_buf);
      if (err && err_cap) snprintf(err, err_cap, "dse_cuda: nvrtcCreateProgram failed");
      return -1;
    }
    char arch[32];
    snprintf(arch, sizeof arch, "--gpu-architecture=sm_%d%d", maj, min);
    const char* opts[] = { arch, "--use_fast_math" };
    nvrtcResult rc = nvrtcCompileProgram(prog, 2, opts);
    if (rc != NVRTC_SUCCESS) {
      size_t log_sz = 0;
      nvrtcGetProgramLogSize(prog, &log_sz);
      char* log = (char*)calloc(log_sz + 1u, 1);
      if (log) {
        nvrtcGetProgramLog(prog, log);
        fprintf(stderr, "inkling-dspark-euq NVRTC log:\n%s\n", log);
        free(log);
      }
      nvrtcDestroyProgram(&prog);
      free(ext_buf);
      if (err && err_cap) snprintf(err, err_cap, "dse_cuda: NVRTC compile failed for sm_%d%d", maj, min);
      return -1;
    }
    size_t bin_sz = 0;
    int use_cubin = (nvrtcGetCUBINSize(prog, &bin_sz) == NVRTC_SUCCESS && bin_sz > 0);
    if (!use_cubin) nvrtcGetPTXSize(prog, &bin_sz);
    char* bin = (char*)malloc(bin_sz + 1u);
    if (!bin) {
      nvrtcDestroyProgram(&prog);
      free(ext_buf);
      if (err && err_cap) snprintf(err, err_cap, "dse_cuda: OOM for NVRTC binary");
      return -1;
    }
    if (use_cubin) nvrtcGetCUBIN(prog, bin);
    else nvrtcGetPTX(prog, bin);
    bin[bin_sz] = 0;
    nvrtcDestroyProgram(&prog);
    free(ext_buf);

    if (cuModuleLoadData(&dc->mod, bin) != CUDA_SUCCESS) {
      free(bin);
      if (err && err_cap) snprintf(err, err_cap, "dse_cuda: cuModuleLoadData failed");
      return -1;
    }
    if (cache_path[0]) {
      char tmp_p[4128];
      snprintf(tmp_p, sizeof tmp_p, "%s.tmp.%ld", cache_path, INK_4L_GETPID());
      FILE* wfp = fopen(tmp_p, "wb");
      if (wfp) {
        size_t w1 = fwrite(&h, 1, 8, wfp);
        size_t w2 = fwrite(bin, 1, bin_sz, wfp);
        fclose(wfp);
        if (w1 == 8 && w2 == bin_sz) (void)rename(tmp_p, cache_path);
        else (void)remove(tmp_p);
      }
    }
    free(bin);
  }

load_syms:
  {
    struct { CUfunction* fn; const char* name; } syms[] = {
      { &dc->fn_pack_h4_tile,                   "dse_pack_euq_h4_tile" },
      { &dc->fn_pack_h4_pair_gu,                "dse_pack_euq_h4_pair_gu" },
      { &dc->fn_pack_h4_linear,                 "dse_pack_euq_h4_linear" },
      { &dc->fn_pack_h4_pair128_linear,         "dse_pack_euq_h4_pair128_linear" },
      { &dc->fn_pack_h4_markov_rec,             "dse_pack_euq_h4_markov_rec" },
      { &dc->fn_pack_q2h_screen,                "dse_pack_euq_q2h_screen" },
      { &dc->fn_pack_q1h_screen,                "dse_pack_euq_q1h_screen" },
      { &dc->fn_fwht64_q8_1,                    "dse_fwht64_q8_1" },
      { &dc->fn_embed_mask_rmsnorm_fwht64_q8,   "dse_embed_mask_rmsnorm_fwht64_q8" },
      { &dc->fn_splitk_res_rmsnorm_fwht64_q8,   "dse_splitk_res_rmsnorm_fwht64_q8" },
      { &dc->fn_splitk_final_norm_fwht64_quant, "dse_splitk_final_norm_fwht64_quant" },
      { &dc->fn_mix_taps_fwht64_q8,             "dse_mix_taps_fwht64_q8" },
      { &dc->fn_ctx_rope_kv_write,              "dse_ctx_rope_kv_write" },
      { &dc->fn_rmsnorm_rope_qk,                "dse_rmsnorm_rope_qk" },
      { &dc->fn_block_attn_fwht64_q8,           "dse_block_attn_fwht64_q8" },
      { &dc->fn_gemm_h4_imma,                   "dse_gemm_h4_imma" },
      { &dc->fn_gemm_h4_pair_gu_swiglu_fwht64_q8,"dse_gemm_h4_pair_gu_swiglu_fwht64_q8" },
      { &dc->fn_screen_q2h_topk_s1,             "dse_screen_q2h_topk_s1" },
      { &dc->fn_screen_q1h_topk_s1,             "dse_screen_q1h_topk_s1" },
      { &dc->fn_top_cand_s2,                    "dse_top_cand_s2" },
      { &dc->fn_markov_preproj_h4,              "dse_markov_preproj_h4" },
      { &dc->fn_markov_step_gru_h4,             "dse_markov_step_gru_h4" },
      { &dc->fn_markov_hidden_out_h4_q8,        "dse_markov_hidden_out_h4_q8" },
      { &dc->fn_score_cand_exact,               "dse_score_cand_exact" },
      { &dc->fn_score_cand_top2_b1,             "dse_score_cand_top2_b1" },
      { &dc->fn_block8_init,                    "dse_block8_init" },
      { &dc->fn_beam_init,                      "dse_beam_init" },
      { &dc->fn_beam_expand,                    "dse_beam_expand" },
      { &dc->fn_beam_finalize_tree,             "dse_beam_finalize_tree" },
      { &dc->fn_4l_embed_norm,                  "dse_4l_embed_norm" },
      { &dc->fn_4l_res_rmsnorm_fwht64_q8,       "dse_4l_res_rmsnorm_fwht64_q8" },
      { &dc->fn_4l_gemv_h4_q8,                  "dse_4l_gemv_h4_q8" },
      { &dc->fn_4l_pair_gu_act_fwht64_q8,       "dse_4l_pair_gu_act_fwht64_q8" },
      { &dc->fn_4l_q_norm_rope_dpos,            "dse_4l_q_norm_rope_dpos" },
      { &dc->fn_4l_borrow_attn_splitk,          "dse_4l_borrow_attn_splitk" },
      { &dc->fn_4l_borrow_attn_reduce_fwht64_q8,"dse_4l_borrow_attn_reduce_fwht64_q8" },
      { &dc->fn_4l_lm_argmax_h4_part,           "dse_4l_lm_argmax_h4_part" },
      { &dc->fn_4l_argmax_conf_gate,            "dse_4l_argmax_conf_gate" },
      { &dc->fn_4l_moe_route_scores,            "dse_4l_moe_route_scores" },
      { &dc->fn_4l_moe_route_topk8,             "dse_4l_moe_route_topk8" },
      { &dc->fn_4l_moe_gu_situ_h4_q8,           "dse_4l_moe_gu_situ_h4_q8" },
      { &dc->fn_4l_moe_dn_reduce_h4_q8,         "dse_4l_moe_dn_reduce_h4_q8" },
      { &dc->fn_spec_verify_accept,             "ink_spec_verify_accept_kernel" },
      { &dc->fn_compact_taps,                   "dse_compact_taps" },
      { &dc->fn_commit_kv_all48,                "dse_commit_kv_all48" },
      { &dc->fn_commit_sconv_all48,             "dse_commit_sconv_all48" },
    };
    for (size_t i = 0; i < sizeof(syms) / sizeof(syms[0]); i++) {
      if (cuModuleGetFunction(syms[i].fn, dc->mod, syms[i].name) != CUDA_SUCCESS) {
        if (err && err_cap) snprintf(err, err_cap, "dse_cuda: missing kernel %s", syms[i].name);
        ink_dse_cuda_free(dc);
        return -1;
      }
    }
  }
  dc->ready = 1;
  return 0;
}

// ============================================================================
// MODE A: SUB-0.42ms EUQ-H4 DSPARK ENGINE (`InkDsparkEuqState`)
// ============================================================================

typedef struct {
  int      max_ctx;            // default 4096
  int      max_batch;          // default 128
  int      k_cand;             // default 128 for Q2H-G256 (or 256 for Q1H)
  int      screen_bits;        // 2 = EUQ-Q2H-G256 (118.8 MB, cos=0.983), 1 = EUQ-Q1H (58.0 MB, ~70 us!)
  int      beam_w;             // default 4 (1..4)
  int      max_tree_nodes;     // default 16 (2..16)
  float    adaptive_moe_ratio; // 0.0f = fixed max_tree_nodes
  int      use_cuda_graph;     // 1 = single zero-update CUDA Graph per mode
  uint32_t rht_seed;           // default INK_DSE_RHT_SEED (0x51A7F00Du)
} InkDsparkEuqConfig;

typedef struct {
  InkDseCuda      dc;
  int             owns_dc;
  int             ready;

  InkDsparkEuqConfig cfg;
  InkDsparkMeta      meta_cfg;
  int                vocab_unpadded;
  int                vocab_padded;
  float              neg_log2_theta_div_hd;

  // External target tensors (non-owning)
  InkDseTensorDev t_embed;
  CUdeviceptr     d_embed_norm;
  InkDseTensorDev t_unembed;

  // Optional owned raw DSpark weight slab (when loaded directly from .strata)
  CUdeviceptr     d_raw_slab;
  uint64_t        raw_slab_base_off;
  int             owns_raw_slab;

  // DSpark small FP32 vectors & token embedding
  CUdeviceptr     d_fuse_weight;
  CUdeviceptr     d_mask_embed;
  CUdeviceptr     d_norm;
  CUdeviceptr     d_markov_dflare_norm;
  InkDseTensorDev t_markov_w1;
  CUdeviceptr     d_markov_rnn_proj_b;
  CUdeviceptr     d_markov_hidden_out_b;

  // EUQ-H4 Packed Markov Head Projections (~2.40 MiB total — 100% L2-resident!)
  InkDseH4Mat     h4_rp_hs;      // [768, 2304] linear EUQ-H4
  InkDseH4Mat     h4_rp_ctx;     // [768, 2304] linear EUQ-H4
  InkDseH4Mat     h4_rp_rec;     // [3, 16, 256] transposed coalesced EUQ-H4 (204 KB!)
  InkDseH4Mat     h4_hidden_out; // [2304, 256] linear EUQ-H4 (313 KB!)

  // 3-Layer EUQ-H4 Tile-Major Backbone (~131.6 MiB total!)
  struct {
    CUdeviceptr dflare_norm;
    CUdeviceptr in_ln;
    CUdeviceptr pa_ln;
    CUdeviceptr q_norm;
    CUdeviceptr k_norm;
    CUdeviceptr k_norm_ctx;
    InkDseH4Mat h4_qkv;
    InkDseH4Mat h4_o;
    InkDseH4Mat h4_pair_gu;
    InkDseH4Mat h4_down;
    InkDseH4Mat h4_kv_ctx;
  } layers[3];

  // Tile-Major 128B-Swizzled EUQ-Q2H 2-Bit Screening Plane (~117.1 MiB)
  CUdeviceptr     d_scr_q2;
  CUdeviceptr     d_scr_sc;
  size_t          scr_bytes;
  size_t          h4_total_bytes;

  // 3-Layer DSpark Context KV Cache + f_rnn
  CUdeviceptr     d_ctx_k[3];
  CUdeviceptr     d_ctx_v[3];
  int             ctx_cap[3];
  CUdeviceptr     d_f_rnn;
  CUdeviceptr     d_taps[4];
  CUdeviceptr     d_taps_compact[4];

  // Working Buffers
  CUdeviceptr     d_cur, d_h_q8, d_q, d_k, d_v, d_attn_q8;
  CUdeviceptr     d_act_q8, d_splitk_buf;
  CUdeviceptr     d_ctx_q8, d_kc_tmp, d_vc_tmp;
  CUdeviceptr     d_h7_q8, d_h7_sc, d_s1_ids, d_s1_vals, d_cand_ids, d_cand_base;
  CUdeviceptr     d_pre_q8, d_base_proj;
  CUdeviceptr     d_rnn_state, d_rnn_state_next, d_rnn_lat;
  CUdeviceptr     d_corr_f32, d_corr_q8, d_cand_scores, d_score_done;
  CUdeviceptr     d_apos, d_anchor_id, d_draft_ids, d_draft_parents;
  CUdeviceptr     d_top2_ids, d_top2_probs;
  CUdeviceptr     d_beam_prev_tok, d_beam_logp, d_beam_node;
  CUdeviceptr     d_pool_tok, d_pool_parent, d_pool_depth, d_pool_logp, d_pool_cnt;
  CUdeviceptr     d_tree;

  // Pinned Host Staging
  int32_t*        h_meta_pin;
  int32_t*        h_top2_ids;
  float*          h_top2_probs;
  InkDseTree*     h_tree;

  // Zero-Update CUDA Graphs
  CUgraphExec     graph_block8;
  CUgraphExec     graph_tree;
  int             graph_tree_w;
  int             graph_tree_max_n;
  float           graph_tree_ratio;
} InkDsparkEuqState;

static inline void ink_dspark_euq_config_defaults(InkDsparkEuqConfig* c) {
  memset(c, 0, sizeof *c);
  c->max_ctx = 4096;
  c->max_batch = 128;
  c->k_cand = 128;
  c->screen_bits = 2;
  c->beam_w = 4;
  c->max_tree_nodes = 16;
  c->adaptive_moe_ratio = 0.0f;
  c->use_cuda_graph = 1;
  c->rht_seed = INK_DSE_RHT_SEED;
}

static inline void ink_dse_h4_free(InkDseH4Mat* m) {
  if (!m) return;
  ink_4l_dfree(&m->q4);
  ink_4l_dfree(&m->sc);
  m->rows = m->cols = 0;
  m->bytes = 0;
}

static inline int ink_dse_h4_alloc_tile(InkDseH4Mat* m, int rows, int cols, size_t* acc_bytes) {
  int n_tiles = (rows + 15) / 16;
  int n_k128  = cols / 128;
  size_t qb = (size_t)n_tiles * (size_t)n_k128 * 64u * 16u;
  size_t sb = (size_t)n_tiles * (size_t)n_k128 * 16u * 4u;
  m->q4 = ink_4l_dalloc(qb);
  m->sc = ink_4l_dalloc(sb);
  m->rows = rows;
  m->cols = cols;
  m->bytes = qb + sb;
  if (acc_bytes) *acc_bytes += m->bytes;
  return (m->q4 && m->sc) ? 0 : -1;
}

static inline int ink_dse_h4_alloc_pair_gu(InkDseH4Mat* m, int n_inter, int cols, size_t* acc_bytes) {
  int n_tiles = (n_inter + 15) / 16;
  int n_k128  = cols / 128;
  size_t qb = (size_t)n_tiles * (size_t)n_k128 * 2u * 64u * 16u;
  size_t sb = (size_t)n_tiles * (size_t)n_k128 * 2u * 16u * 4u;
  m->q4 = ink_4l_dalloc(qb);
  m->sc = ink_4l_dalloc(sb);
  m->rows = n_inter;
  m->cols = cols;
  m->bytes = qb + sb;
  if (acc_bytes) *acc_bytes += m->bytes;
  return (m->q4 && m->sc) ? 0 : -1;
}

static inline int ink_dse_h4_alloc_linear(InkDseH4Mat* m, int rows, int cols, size_t* acc_bytes) {
  size_t qb = (size_t)rows * (size_t)(cols / 2);
  size_t sb = (size_t)rows * (size_t)(cols / 64) * 2u;
  m->q4 = ink_4l_dalloc(qb);
  m->sc = ink_4l_dalloc(sb);
  m->rows = rows;
  m->cols = cols;
  m->bytes = qb + sb;
  if (acc_bytes) *acc_bytes += m->bytes;
  return (m->q4 && m->sc) ? 0 : -1;
}

static inline int ink_dse_h4_alloc_pair128_linear(InkDseH4Mat* m, int n_inter, int cols, size_t* acc_bytes) {
  size_t qb = (size_t)n_inter * (size_t)(cols / 256) * 256u;
  size_t sb = (size_t)n_inter * (size_t)(cols / 64) * 4u;
  m->q4 = ink_4l_dalloc(qb);
  m->sc = ink_4l_dalloc(sb);
  m->rows = n_inter;
  m->cols = cols;
  m->bytes = qb + sb;
  if (acc_bytes) *acc_bytes += m->bytes;
  return (m->q4 && m->sc) ? 0 : -1;
}

static inline int ink_dse_pack_h4_tile_part(
    const InkDseCuda* dc, const InkDseTensorDev* src, InkDseH4Mat* dst,
    int dst_row_off, uint32_t rht_seed) {
  int N = src->rows, K = src->cols, fmt = src->fmt, ntot = src->rows;
  void* args[] = { (void*)&src->ptr, &fmt, &ntot, &N, &K, &dst->q4, &dst->sc, &dst_row_off, &rht_seed };
  return cuLaunchKernel(dc->fn_pack_h4_tile, (unsigned)((N + 3) / 4), 1, 1,
                        128, 1, 1, 0, dc->stream, args, NULL) == CUDA_SUCCESS ? 0 : -1;
}

static inline int ink_dse_pack_h4_pair_gu_mat(
    const InkDseCuda* dc, const InkDseTensorDev* wg, const InkDseTensorDev* wu,
    InkDseH4Mat* dst, uint32_t rht_seed) {
  int fg = wg->fmt, ng = wg->rows, fu = wu->fmt, nu = wu->rows, N = wg->rows, K = wg->cols;
  void* args[] = { (void*)&wg->ptr, &fg, &ng, (void*)&wu->ptr, &fu, &nu,
                   &N, &K, &dst->q4, &dst->sc, &rht_seed };
  return cuLaunchKernel(dc->fn_pack_h4_pair_gu, (unsigned)((N + 3) / 4), 1, 1,
                        128, 1, 1, 0, dc->stream, args, NULL) == CUDA_SUCCESS ? 0 : -1;
}

static inline int ink_dse_pack_h4_linear_slice(
    const InkDseCuda* dc, const InkDseTensorDev* src, int col_off, int k_out,
    InkDseH4Mat* dst, uint32_t rht_seed) {
  int fmt = src->fmt, N = src->rows, ntot = N, ksrc = src->cols;
  void* args[] = { (void*)&src->ptr, &fmt, &ntot, &N, &ksrc, &col_off, &k_out,
                   &dst->q4, &dst->sc, &rht_seed };
  return cuLaunchKernel(dc->fn_pack_h4_linear, (unsigned)((N + 3) / 4), 1, 1,
                        128, 1, 1, 0, dc->stream, args, NULL) == CUDA_SUCCESS ? 0 : -1;
}

static inline InkDseTensorDev ink_dse_bind_meta_t(
    const InkModelMeta* meta, int idx, CUdeviceptr slab, uint64_t base_off) {
  InkDseTensorDev td = {0, 0, 0, 0};
  if (idx >= 0 && idx < meta->n_dspark) {
    const InkTensor* t = &meta->dspark[idx];
    td.ptr  = slab + (CUdeviceptr)(t->off - base_off);
    td.fmt  = t->fmt;
    td.rows = (int)t->rows;
    td.cols = (int)t->cols;
  }
  return td;
}

static inline void ink_dspark_euq_free(InkDsparkEuqState* ds) {
  if (!ds) return;
  if (ds->dc.stream) (void)cuStreamSynchronize(ds->dc.stream);
  if (ds->graph_block8) { (void)cuGraphExecDestroy(ds->graph_block8); ds->graph_block8 = NULL; }
  if (ds->graph_tree)   { (void)cuGraphExecDestroy(ds->graph_tree);   ds->graph_tree = NULL; }
  if (ds->owns_raw_slab) ink_4l_dfree(&ds->d_raw_slab);

  ink_dse_h4_free(&ds->h4_rp_hs);
  ink_dse_h4_free(&ds->h4_rp_ctx);
  ink_dse_h4_free(&ds->h4_rp_rec);
  ink_dse_h4_free(&ds->h4_hidden_out);
  for (int il = 0; il < 3; il++) {
    ink_dse_h4_free(&ds->layers[il].h4_qkv);
    ink_dse_h4_free(&ds->layers[il].h4_o);
    ink_dse_h4_free(&ds->layers[il].h4_pair_gu);
    ink_dse_h4_free(&ds->layers[il].h4_down);
    ink_dse_h4_free(&ds->layers[il].h4_kv_ctx);
    ink_4l_dfree(&ds->d_ctx_k[il]);
    ink_4l_dfree(&ds->d_ctx_v[il]);
  }
  for (int t = 0; t < 4; t++) {
    ink_4l_dfree(&ds->d_taps[t]);
    ink_4l_dfree(&ds->d_taps_compact[t]);
  }
  CUdeviceptr* ptrs[] = {
    &ds->d_scr_q2, &ds->d_scr_sc, &ds->d_f_rnn,
    &ds->d_cur, &ds->d_h_q8, &ds->d_q, &ds->d_k, &ds->d_v, &ds->d_attn_q8,
    &ds->d_act_q8, &ds->d_splitk_buf, &ds->d_ctx_q8, &ds->d_kc_tmp, &ds->d_vc_tmp,
    &ds->d_h7_q8, &ds->d_h7_sc, &ds->d_s1_ids, &ds->d_s1_vals, &ds->d_cand_ids, &ds->d_cand_base,
    &ds->d_pre_q8, &ds->d_base_proj, &ds->d_rnn_state, &ds->d_rnn_state_next, &ds->d_rnn_lat,
    &ds->d_corr_f32, &ds->d_corr_q8, &ds->d_cand_scores, &ds->d_score_done,
    &ds->d_apos, &ds->d_anchor_id, &ds->d_draft_ids, &ds->d_draft_parents,
    &ds->d_top2_ids, &ds->d_top2_probs,
    &ds->d_beam_prev_tok, &ds->d_beam_logp, &ds->d_beam_node,
    &ds->d_pool_tok, &ds->d_pool_parent, &ds->d_pool_depth, &ds->d_pool_logp, &ds->d_pool_cnt,
    &ds->d_tree
  };
  for (size_t i = 0; i < sizeof(ptrs) / sizeof(ptrs[0]); i++) ink_4l_dfree(ptrs[i]);
  ink_4l_hfree((void**)&ds->h_meta_pin);
  ink_4l_hfree((void**)&ds->h_top2_ids);
  ink_4l_hfree((void**)&ds->h_top2_probs);
  ink_4l_hfree((void**)&ds->h_tree);
  if (ds->owns_dc) ink_dse_cuda_free(&ds->dc);
  ds->ready = 0;
}

// Initialize EUQ-H4 DSpark Engine (Mode A) from InkModelMeta + target embed/unembed pointers.
// Repacks 3-layer backbone + Markov head into EUQ-H4 (4.25 bpw, FWHT-64) & unembed into tile-major EUQ-Q2H!
static inline int ink_dspark_euq_init_ex(
    InkDsparkEuqState* ds, const InkModelMeta* meta,
    const InkDseCuda* shared_dc_opt, CUcontext ctx, CUstream stream,
    CUdeviceptr d_sec1_base,
    CUdeviceptr d_embed, int embed_fmt, int embed_rows, CUdeviceptr d_embed_norm,
    CUdeviceptr d_unembed, int unembed_fmt, int unembed_rows,
    const InkDsparkEuqConfig* cfg_in, char* err, size_t err_cap) {
  memset(ds, 0, sizeof *ds);
  if (!meta || !meta->has_dspark || !meta->dspark_cfg.complete) {
    if (err && err_cap) snprintf(err, err_cap, "dspark_euq: model metadata lacks complete DSpark tensors");
    return -1;
  }
  if (!d_embed || !d_embed_norm || !d_unembed) {
    if (err && err_cap) snprintf(err, err_cap, "dspark_euq: target embed/unembed pointers required");
    return -1;
  }

  if (cfg_in) ds->cfg = *cfg_in;
  else ink_dspark_euq_config_defaults(&ds->cfg);
  if (ds->cfg.max_ctx < 64) ds->cfg.max_ctx = 4096;
  if (ds->cfg.max_batch < 16) ds->cfg.max_batch = 128;
  if (ds->cfg.screen_bits != 1 && ds->cfg.screen_bits != 2) ds->cfg.screen_bits = 2;
  if (ds->cfg.k_cand < 16) ds->cfg.k_cand = (ds->cfg.screen_bits == 1) ? 256 : 128;
  if (ds->cfg.k_cand > INK_DSE_S1_CANDS) ds->cfg.k_cand = INK_DSE_S1_CANDS;
  if (ds->cfg.beam_w < 1) ds->cfg.beam_w = 1;
  if (ds->cfg.beam_w > INK_DSE_MAX_BEAM) ds->cfg.beam_w = INK_DSE_MAX_BEAM;
  if (ds->cfg.max_tree_nodes < 2) ds->cfg.max_tree_nodes = 2;
  if (ds->cfg.max_tree_nodes > INK_DSE_MAX_TREE) ds->cfg.max_tree_nodes = INK_DSE_MAX_TREE;

  if (shared_dc_opt && shared_dc_opt->ready) {
    ds->dc = *shared_dc_opt;
    ds->dc.stream = stream;
    ds->owns_dc = 0;
  } else {
    if (ink_dse_cuda_init(&ds->dc, ctx, stream, err, err_cap) != 0) return -1;
    ds->owns_dc = 1;
  }

  ds->meta_cfg = meta->dspark_cfg;
  ds->vocab_unpadded = meta->cfg.vocab_unpadded;
  ds->vocab_padded   = meta->cfg.vocab_padded;
  if (ds->cfg.k_cand > ds->vocab_unpadded) ds->cfg.k_cand = ds->vocab_unpadded;
  ds->neg_log2_theta_div_hd = -log2f(ds->meta_cfg.rope_theta) / (float)INK_DSE_HEAD_DIM;

  ds->t_embed      = (InkDseTensorDev){ d_embed, embed_fmt, embed_rows, INK_DSE_HIDDEN };
  ds->d_embed_norm = d_embed_norm;
  ds->t_unembed    = (InkDseTensorDev){ d_unembed, unembed_fmt, unembed_rows, INK_DSE_HIDDEN };

  // 1. Bind or read DSpark Section-1 raw slice
  if (d_sec1_base != 0) {
    ds->d_raw_slab = d_sec1_base;
    ds->raw_slab_base_off = 0;
    ds->owns_raw_slab = 0;
  } else {
    uint64_t lo = UINT64_MAX, hi = 0;
    for (int i = 0; i < meta->n_dspark; i++) {
      if (meta->dspark[i].off < lo) lo = meta->dspark[i].off;
      uint64_t end = meta->dspark[i].off + meta->dspark[i].bytes;
      if (end > hi) hi = end;
    }
    if (hi <= lo || hi > meta->sections[1].byte_length) {
      if (err && err_cap) snprintf(err, err_cap, "dspark_euq: invalid DSpark byte span in Section 1");
      ink_dspark_euq_free(ds);
      return -1;
    }
    size_t span = (size_t)(hi - lo);
    ds->d_raw_slab = ink_4l_dalloc(span);
    ds->raw_slab_base_off = lo;
    ds->owns_raw_slab = 1;
    if (!ds->d_raw_slab) {
      if (err && err_cap) snprintf(err, err_cap, "dspark_euq: OOM raw slab (%zu B)", span);
      ink_dspark_euq_free(ds);
      return -1;
    }
    const size_t CH = 32ull << 20;
    uint8_t* hbuf = (uint8_t*)malloc(span < CH ? span : CH);
    if (!hbuf) {
      if (err && err_cap) snprintf(err, err_cap, "dspark_euq: OOM host buffer");
      ink_dspark_euq_free(ds);
      return -1;
    }
    size_t done = 0;
    while (done < span) {
      size_t want = (span - done < CH) ? (span - done) : CH;
      if (ink_read_at(meta, meta->sections[1].file_offset + lo + done, hbuf, want) != 0 ||
          cuMemcpyHtoD(ds->d_raw_slab + (CUdeviceptr)done, hbuf, want) != CUDA_SUCCESS) {
        free(hbuf);
        if (err && err_cap) snprintf(err, err_cap, "dspark_euq: failed reading/uploading DSpark slice");
        ink_dspark_euq_free(ds);
        return -1;
      }
      done += want;
    }
    free(hbuf);
  }

  const InkDsparkMeta* dm = &meta->dspark_cfg;
  CUdeviceptr slab = ds->d_raw_slab;
  uint64_t boff = ds->raw_slab_base_off;
  uint32_t seed = ds->cfg.rht_seed;

  ds->d_fuse_weight        = ink_dse_bind_meta_t(meta, dm->idx_fuse_weight, slab, boff).ptr;
  ds->d_mask_embed         = ink_dse_bind_meta_t(meta, dm->idx_mask_embed, slab, boff).ptr;
  ds->d_norm               = ink_dse_bind_meta_t(meta, dm->idx_norm, slab, boff).ptr;
  ds->d_markov_dflare_norm = ink_dse_bind_meta_t(meta, dm->idx_markov_dflare_norm, slab, boff).ptr;
  ds->t_markov_w1          = ink_dse_bind_meta_t(meta, dm->idx_markov_w1, slab, boff);
  ds->d_markov_rnn_proj_b  = ink_dse_bind_meta_t(meta, dm->idx_markov_rnn_proj_b, slab, boff).ptr;
  ds->d_markov_hidden_out_b= ink_dse_bind_meta_t(meta, dm->idx_markov_hidden_out_b, slab, boff).ptr;
  InkDseTensorDev t_rp_w   = ink_dse_bind_meta_t(meta, dm->idx_markov_rnn_proj_w, slab, boff);
  InkDseTensorDev t_ho_w   = ink_dse_bind_meta_t(meta, dm->idx_markov_hidden_out_w, slab, boff);

  // 2. Pack Tile-Major 128B-Swizzled Hadamard-Rotated Screening Plane (EUQ-Q2H-G256 OR 1-bit EUQ-Q1H!)
  {
    int V = ds->vocab_unpadded;
    int v_tiles = (V + 15) / 16;
    int ufmt = ds->t_unembed.fmt, urows = ds->t_unembed.rows;
    if (ds->cfg.screen_bits == 1) {
      size_t q1_b = (size_t)v_tiles * 9u * 32u * 16u;
      size_t sc_b = (size_t)v_tiles * 16u * 2u;
      ds->d_scr_q2 = ink_4l_dalloc(q1_b);
      ds->d_scr_sc = ink_4l_dalloc(sc_b);
      ds->scr_bytes = q1_b + sc_b;
      if (!ds->d_scr_q2 || !ds->d_scr_sc) {
        if (err && err_cap) snprintf(err, err_cap, "dspark_euq: OOM EUQ-Q1H screen (%zu B)", ds->scr_bytes);
        ink_dspark_euq_free(ds);
        return -1;
      }
      void* ascr[] = { &ds->t_unembed.ptr, &ufmt, &urows, &V, &ds->d_scr_q2, &ds->d_scr_sc, &seed };
      if (cuLaunchKernel(ds->dc.fn_pack_q1h_screen, (unsigned)((V + 3) / 4), 1, 1,
                         128, 1, 1, 0, ds->dc.stream, ascr, NULL) != CUDA_SUCCESS) {
        if (err && err_cap) snprintf(err, err_cap, "dspark_euq: EUQ-Q1H screen pack failed");
        ink_dspark_euq_free(ds);
        return -1;
      }
    } else {
      size_t q2_b = (size_t)v_tiles * 9u * 64u * 16u;
      size_t sc_b = (size_t)v_tiles * 9u * 16u * 2u;
      ds->d_scr_q2 = ink_4l_dalloc(q2_b);
      ds->d_scr_sc = ink_4l_dalloc(sc_b);
      ds->scr_bytes = q2_b + sc_b;
      if (!ds->d_scr_q2 || !ds->d_scr_sc) {
        if (err && err_cap) snprintf(err, err_cap, "dspark_euq: OOM EUQ-Q2H screen (%zu B)", ds->scr_bytes);
        ink_dspark_euq_free(ds);
        return -1;
      }
      void* ascr[] = { &ds->t_unembed.ptr, &ufmt, &urows, &V, &ds->d_scr_q2, &ds->d_scr_sc, &seed };
      if (cuLaunchKernel(ds->dc.fn_pack_q2h_screen, (unsigned)((V + 3) / 4), 1, 1,
                         128, 1, 1, 0, ds->dc.stream, ascr, NULL) != CUDA_SUCCESS) {
        if (err && err_cap) snprintf(err, err_cap, "dspark_euq: EUQ-Q2H screen pack failed");
        ink_dspark_euq_free(ds);
        return -1;
      }
    }
  }

  // 3. Pack Markov Head Projections into L2-Resident EUQ-H4 (~2.40 MiB total!)
  {
    int rp_n = 3 * INK_DSE_MARKOV_RANK;
    if (ink_dse_h4_alloc_linear(&ds->h4_rp_hs, rp_n, INK_DSE_HIDDEN, &ds->h4_total_bytes) != 0 ||
        ink_dse_h4_alloc_linear(&ds->h4_rp_ctx, rp_n, INK_DSE_HIDDEN, &ds->h4_total_bytes) != 0 ||
        ink_dse_h4_alloc_linear(&ds->h4_hidden_out, INK_DSE_HIDDEN, INK_DSE_MARKOV_RANK, &ds->h4_total_bytes) != 0) {
      if (err && err_cap) snprintf(err, err_cap, "dspark_euq: OOM Markov EUQ-H4");
      ink_dspark_euq_free(ds);
      return -1;
    }
    size_t rec_qb = 3u * 16u * 256u * 16u; // 192 KB
    size_t rec_sb = 3u * 8u * 256u * 2u;   // 12 KB
    ds->h4_rp_rec.q4 = ink_4l_dalloc(rec_qb);
    ds->h4_rp_rec.sc = ink_4l_dalloc(rec_sb);
    ds->h4_rp_rec.rows = rp_n;
    ds->h4_rp_rec.cols = 512;
    ds->h4_rp_rec.bytes = rec_qb + rec_sb;
    ds->h4_total_bytes += ds->h4_rp_rec.bytes;
    if (!ds->h4_rp_rec.q4 || !ds->h4_rp_rec.sc) {
      if (err && err_cap) snprintf(err, err_cap, "dspark_euq: OOM Markov rec EUQ-H4");
      ink_dspark_euq_free(ds);
      return -1;
    }

    if (ink_dse_pack_h4_linear_slice(&ds->dc, &t_rp_w, 512, INK_DSE_HIDDEN, &ds->h4_rp_hs, seed) != 0 ||
        ink_dse_pack_h4_linear_slice(&ds->dc, &t_rp_w, 512 + INK_DSE_HIDDEN, INK_DSE_HIDDEN, &ds->h4_rp_ctx, seed) != 0 ||
        ink_dse_pack_h4_linear_slice(&ds->dc, &t_ho_w, 0, INK_DSE_MARKOV_RANK, &ds->h4_hidden_out, seed) != 0) {
      if (err && err_cap) snprintf(err, err_cap, "dspark_euq: failed packing Markov linear EUQ-H4");
      ink_dspark_euq_free(ds);
      return -1;
    }
    int rpf = t_rp_w.fmt, rpn = t_rp_w.rows, rpk = t_rp_w.cols;
    void* arec[] = { &t_rp_w.ptr, &rpf, &rpn, &rpk, &ds->h4_rp_rec.q4, &ds->h4_rp_rec.sc, &seed };
    if (cuLaunchKernel(ds->dc.fn_pack_h4_markov_rec, 192, 1, 1, 128, 1, 1, 0, ds->dc.stream, arec, NULL) != CUDA_SUCCESS) {
      if (err && err_cap) snprintf(err, err_cap, "dspark_euq: failed packing Markov rec EUQ-H4");
      ink_dspark_euq_free(ds);
      return -1;
    }
  }

  // 4. Pack 3-Layer Backbone into Tile-Major 128B-Swizzled EUQ-H4 (~131.6 MiB total!)
  for (int il = 0; il < 3; il++) {
    ds->layers[il].dflare_norm = ink_dse_bind_meta_t(meta, dm->layer[il].dflare_norm, slab, boff).ptr;
    ds->layers[il].in_ln       = ink_dse_bind_meta_t(meta, dm->layer[il].in_ln, slab, boff).ptr;
    ds->layers[il].pa_ln       = ink_dse_bind_meta_t(meta, dm->layer[il].pa_ln, slab, boff).ptr;
    ds->layers[il].q_norm      = ink_dse_bind_meta_t(meta, dm->layer[il].q_norm, slab, boff).ptr;
    ds->layers[il].k_norm      = ink_dse_bind_meta_t(meta, dm->layer[il].k_norm, slab, boff).ptr;
    ds->layers[il].k_norm_ctx  = ink_dse_bind_meta_t(meta, dm->layer[il].k_norm_ctx, slab, boff).ptr;

    InkDseTensorDev tq   = ink_dse_bind_meta_t(meta, dm->layer[il].q_proj, slab, boff);
    InkDseTensorDev tk   = ink_dse_bind_meta_t(meta, dm->layer[il].k_proj, slab, boff);
    InkDseTensorDev tv   = ink_dse_bind_meta_t(meta, dm->layer[il].v_proj, slab, boff);
    InkDseTensorDev to   = ink_dse_bind_meta_t(meta, dm->layer[il].o_proj, slab, boff);
    InkDseTensorDev tkc  = ink_dse_bind_meta_t(meta, dm->layer[il].k_proj_ctx, slab, boff);
    InkDseTensorDev tvc  = ink_dse_bind_meta_t(meta, dm->layer[il].v_proj_ctx, slab, boff);
    InkDseTensorDev tg   = ink_dse_bind_meta_t(meta, dm->layer[il].gate_proj, slab, boff);
    InkDseTensorDev tu   = ink_dse_bind_meta_t(meta, dm->layer[il].up_proj, slab, boff);
    InkDseTensorDev tdn  = ink_dse_bind_meta_t(meta, dm->layer[il].down_proj, slab, boff);

    if (ink_dse_h4_alloc_tile(&ds->layers[il].h4_qkv, INK_DSE_QDIM + 2 * INK_DSE_KVDIM, INK_DSE_HIDDEN, &ds->h4_total_bytes) != 0 ||
        ink_dse_h4_alloc_tile(&ds->layers[il].h4_o, INK_DSE_HIDDEN, INK_DSE_QDIM, &ds->h4_total_bytes) != 0 ||
        ink_dse_h4_alloc_pair_gu(&ds->layers[il].h4_pair_gu, INK_DSE_INTER, INK_DSE_HIDDEN, &ds->h4_total_bytes) != 0 ||
        ink_dse_h4_alloc_tile(&ds->layers[il].h4_down, INK_DSE_HIDDEN, INK_DSE_INTER, &ds->h4_total_bytes) != 0 ||
        ink_dse_h4_alloc_tile(&ds->layers[il].h4_kv_ctx, 2 * INK_DSE_KVDIM, INK_DSE_HIDDEN, &ds->h4_total_bytes) != 0) {
      if (err && err_cap) snprintf(err, err_cap, "dspark_euq: OOM allocating EUQ-H4 layer %d", il);
      ink_dspark_euq_free(ds);
      return -1;
    }

    if (ink_dse_pack_h4_tile_part(&ds->dc, &tq, &ds->layers[il].h4_qkv, 0, seed) != 0 ||
        ink_dse_pack_h4_tile_part(&ds->dc, &tk, &ds->layers[il].h4_qkv, INK_DSE_QDIM, seed) != 0 ||
        ink_dse_pack_h4_tile_part(&ds->dc, &tv, &ds->layers[il].h4_qkv, INK_DSE_QDIM + INK_DSE_KVDIM, seed) != 0 ||
        ink_dse_pack_h4_tile_part(&ds->dc, &to, &ds->layers[il].h4_o, 0, seed) != 0 ||
        ink_dse_pack_h4_pair_gu_mat(&ds->dc, &tg, &tu, &ds->layers[il].h4_pair_gu, seed) != 0 ||
        ink_dse_pack_h4_tile_part(&ds->dc, &tdn, &ds->layers[il].h4_down, 0, seed) != 0 ||
        ink_dse_pack_h4_tile_part(&ds->dc, &tkc, &ds->layers[il].h4_kv_ctx, 0, seed) != 0 ||
        ink_dse_pack_h4_tile_part(&ds->dc, &tvc, &ds->layers[il].h4_kv_ctx, INK_DSE_KVDIM, seed) != 0) {
      if (err && err_cap) snprintf(err, err_cap, "dspark_euq: failed packing EUQ-H4 layer %d", il);
      ink_dspark_euq_free(ds);
      return -1;
    }
  }

  // 5. Allocate Context KV Cache + Working Buffers
  for (int il = 0; il < 3; il++) {
    ds->ctx_cap[il] = ds->meta_cfg.is_swa[il] ? INK_DSE_SWA_RING : ds->cfg.max_ctx;
    ds->d_ctx_k[il] = ink_4l_dalloc((size_t)ds->ctx_cap[il] * INK_DSE_KVDIM * 2u);
    ds->d_ctx_v[il] = ink_4l_dalloc((size_t)ds->ctx_cap[il] * INK_DSE_KVDIM * 2u);
    if (!ds->d_ctx_k[il] || !ds->d_ctx_v[il]) {
      if (err && err_cap) snprintf(err, err_cap, "dspark_euq: OOM context KV layer %d", il);
      ink_dspark_euq_free(ds);
      return -1;
    }
  }
  ds->d_f_rnn = ink_4l_dalloc((size_t)ds->cfg.max_ctx * INK_DSE_HIDDEN * 4u);
  for (int t = 0; t < 4; t++) {
    ds->d_taps[t]         = ink_4l_dalloc((size_t)ds->cfg.max_batch * INK_DSE_HIDDEN * 4u);
    ds->d_taps_compact[t] = ink_4l_dalloc((size_t)INK_DSE_MAX_TREE * INK_DSE_HIDDEN * 4u);
  }

  const int B = INK_DSE_BLOCK;
  const int MB = ds->cfg.max_batch;
  const int KC = ds->cfg.k_cand;
  ds->d_cur           = ink_4l_dalloc((size_t)B * INK_DSE_HIDDEN * 4u);
  ds->d_h_q8          = ink_4l_dalloc((size_t)B * (INK_DSE_HIDDEN / 32) * INK_DSE_Q8_1_BYTES);
  ds->d_q             = ink_4l_dalloc((size_t)B * INK_DSE_QDIM * 4u);
  ds->d_k             = ink_4l_dalloc((size_t)B * INK_DSE_KVDIM * 4u);
  ds->d_v             = ink_4l_dalloc((size_t)B * INK_DSE_KVDIM * 4u);
  ds->d_attn_q8       = ink_4l_dalloc((size_t)B * (INK_DSE_QDIM / 32) * INK_DSE_Q8_1_BYTES);
  ds->d_act_q8        = ink_4l_dalloc((size_t)B * (INK_DSE_INTER / 32) * INK_DSE_Q8_1_BYTES);
  ds->d_splitk_buf    = ink_4l_dalloc(6ull * (size_t)B * INK_DSE_HIDDEN * 4u);
  ds->d_ctx_q8        = ink_4l_dalloc((size_t)MB * (INK_DSE_HIDDEN / 32) * INK_DSE_Q8_1_BYTES);
  ds->d_kc_tmp        = ink_4l_dalloc((size_t)MB * INK_DSE_KVDIM * 4u);
  ds->d_vc_tmp        = ink_4l_dalloc((size_t)MB * INK_DSE_KVDIM * 4u);
  ds->d_h7_q8         = ink_4l_dalloc(9ull * 8u * 8u * 4u * 8u);
  ds->d_h7_sc         = ink_4l_dalloc(8ull * 18u * 4u);
  ds->d_s1_ids        = ink_4l_dalloc(7ull * INK_DSE_S1_CANDS * 4u);
  ds->d_s1_vals       = ink_4l_dalloc(7ull * INK_DSE_S1_CANDS * 4u);
  ds->d_cand_ids      = ink_4l_dalloc(7ull * (size_t)KC * 4u);
  ds->d_cand_base     = ink_4l_dalloc(7ull * (size_t)KC * 4u);
  ds->d_pre_q8        = ink_4l_dalloc(8ull * (INK_DSE_HIDDEN / 32) * INK_DSE_Q8_1_BYTES);
  ds->d_base_proj     = ink_4l_dalloc(7ull * 3u * INK_DSE_MARKOV_RANK * 4u);
  ds->d_rnn_state     = ink_4l_dalloc((size_t)INK_DSE_MAX_BEAM * INK_DSE_MARKOV_RANK * 4u);
  ds->d_rnn_state_next= ink_4l_dalloc((size_t)INK_DSE_MAX_BEAM * INK_DSE_MARKOV_RANK * 4u);
  ds->d_rnn_lat       = ink_4l_dalloc((size_t)INK_DSE_MAX_BEAM * INK_DSE_MARKOV_RANK * 4u);
  ds->d_corr_f32      = ink_4l_dalloc((size_t)INK_DSE_MAX_BEAM * INK_DSE_HIDDEN * 4u);
  ds->d_corr_q8       = ink_4l_dalloc((size_t)INK_DSE_MAX_BEAM * (INK_DSE_HIDDEN / 32) * INK_DSE_Q8_1_BYTES);
  ds->d_cand_scores   = ink_4l_dalloc((size_t)INK_DSE_MAX_BEAM * (size_t)KC * 4u);
  ds->d_score_done    = ink_4l_dalloc(4u);
  ds->d_apos          = ink_4l_dalloc(4u);
  ds->d_anchor_id     = ink_4l_dalloc(4u);
  ds->d_draft_ids     = ink_4l_dalloc(16u * 4u);
  ds->d_draft_parents = ink_4l_dalloc(16u);
  ds->d_top2_ids      = ink_4l_dalloc(14u * 4u);
  ds->d_top2_probs    = ink_4l_dalloc(14u * 4u);
  ds->d_beam_prev_tok = ink_4l_dalloc((size_t)INK_DSE_MAX_BEAM * 4u);
  ds->d_beam_logp     = ink_4l_dalloc((size_t)INK_DSE_MAX_BEAM * 4u);
  ds->d_beam_node     = ink_4l_dalloc((size_t)INK_DSE_MAX_BEAM * 4u);
  ds->d_pool_tok      = ink_4l_dalloc((size_t)INK_DSE_POOL_CAP * 4u);
  ds->d_pool_parent   = ink_4l_dalloc((size_t)INK_DSE_POOL_CAP);
  ds->d_pool_depth    = ink_4l_dalloc((size_t)INK_DSE_POOL_CAP);
  ds->d_pool_logp     = ink_4l_dalloc((size_t)INK_DSE_POOL_CAP * 4u);
  ds->d_pool_cnt      = ink_4l_dalloc(4u);
  ds->d_tree          = ink_4l_dalloc(sizeof(InkDseTree));

  const CUdeviceptr req[] = {
    ds->d_f_rnn, ds->d_taps[0], ds->d_taps[1], ds->d_taps[2], ds->d_taps[3],
    ds->d_taps_compact[0], ds->d_taps_compact[1], ds->d_taps_compact[2], ds->d_taps_compact[3],
    ds->d_cur, ds->d_h_q8, ds->d_q, ds->d_k, ds->d_v, ds->d_attn_q8, ds->d_act_q8, ds->d_splitk_buf,
    ds->d_ctx_q8, ds->d_kc_tmp, ds->d_vc_tmp, ds->d_h7_q8, ds->d_h7_sc,
    ds->d_s1_ids, ds->d_s1_vals, ds->d_cand_ids, ds->d_cand_base,
    ds->d_pre_q8, ds->d_base_proj, ds->d_rnn_state, ds->d_rnn_state_next, ds->d_rnn_lat,
    ds->d_corr_f32, ds->d_corr_q8, ds->d_cand_scores, ds->d_score_done,
    ds->d_apos, ds->d_anchor_id, ds->d_draft_ids, ds->d_draft_parents,
    ds->d_top2_ids, ds->d_top2_probs,
    ds->d_beam_prev_tok, ds->d_beam_logp, ds->d_beam_node,
    ds->d_pool_tok, ds->d_pool_parent, ds->d_pool_depth, ds->d_pool_logp, ds->d_pool_cnt, ds->d_tree
  };
  for (size_t i = 0; i < sizeof(req) / sizeof(req[0]); i++) {
    if (!req[i]) {
      if (err && err_cap) snprintf(err, err_cap, "dspark_euq: OOM device buffer #%zu", i);
      ink_dspark_euq_free(ds);
      return -1;
    }
  }

  if (cuMemHostAlloc((void**)&ds->h_meta_pin, 8 * sizeof(int32_t), CU_MEMHOSTALLOC_PORTABLE) != CUDA_SUCCESS ||
      cuMemHostAlloc((void**)&ds->h_top2_ids, 14 * sizeof(int32_t), CU_MEMHOSTALLOC_PORTABLE) != CUDA_SUCCESS ||
      cuMemHostAlloc((void**)&ds->h_top2_probs, 14 * sizeof(float), CU_MEMHOSTALLOC_PORTABLE) != CUDA_SUCCESS ||
      cuMemHostAlloc((void**)&ds->h_tree, sizeof(InkDseTree), CU_MEMHOSTALLOC_PORTABLE) != CUDA_SUCCESS) {
    if (err && err_cap) snprintf(err, err_cap, "dspark_euq: OOM pinned host staging");
    ink_dspark_euq_free(ds);
    return -1;
  }

  if (cuStreamSynchronize(ds->dc.stream) != CUDA_SUCCESS) {
    if (err && err_cap) snprintf(err, err_cap, "dspark_euq: init sync failed");
    ink_dspark_euq_free(ds);
    return -1;
  }
  ds->ready = 1;
  return 0;
}

static inline int ink_dspark_euq_reset(InkDsparkEuqState* ds) {
  if (!ds || !ds->ready) return -1;
  return cuMemsetD8Async(ds->d_apos, 0, 4, ds->dc.stream) == CUDA_SUCCESS ? 0 : -1;
}

static inline int ink_dspark_euq_capture_tap(InkDsparkEuqState* ds, int tap_idx, CUdeviceptr d_src, int M) {
  if (!ds || !ds->ready || tap_idx < 0 || tap_idx >= 4 || M <= 0 || M > ds->cfg.max_batch) return -1;
  return cuMemcpyDtoDAsync(ds->d_taps[tap_idx], d_src,
                           (size_t)M * INK_DSE_HIDDEN * 4u, ds->dc.stream) == CUDA_SUCCESS ? 0 : -1;
}

static inline int ink_dspark_euq_ingest_taps(InkDsparkEuqState* ds, const CUdeviceptr taps_opt[4], int p0, int M) {
  if (!ds || !ds->ready || M <= 0 || M > ds->cfg.max_batch) return -1;
  CUdeviceptr t0 = taps_opt ? taps_opt[0] : ds->d_taps[0];
  CUdeviceptr t1 = taps_opt ? taps_opt[1] : ds->d_taps[1];
  CUdeviceptr t2 = taps_opt ? taps_opt[2] : ds->d_taps[2];
  CUdeviceptr t3 = taps_opt ? taps_opt[3] : ds->d_taps[3];
  CUdeviceptr nul = 0;
  uint32_t seed = ds->cfg.rht_seed;

  for (int il = 0; il < 3; il++) {
    int row = il, z0 = 0;
    void* am[] = { &t0, &t1, &t2, &t3, &ds->d_fuse_weight, &row, &ds->layers[il].dflare_norm,
                   &nul, &ds->d_ctx_q8, &M, &z0, &seed };
    if (cuLaunchKernel(ds->dc.fn_mix_taps_fwht64_q8, (unsigned)M, 1, 1,
                       256, 1, 1, 0, ds->dc.stream, am, NULL) != CUDA_SUCCESS) return -1;

    int N = 2 * INK_DSE_KVDIM, K = INK_DSE_HIDDEN, mode = 3;
    void* akv[] = { &ds->layers[il].h4_kv_ctx.q4, &ds->layers[il].h4_kv_ctx.sc, &ds->d_ctx_q8,
                    &ds->d_kc_tmp, &ds->d_vc_tmp, &nul, &M, &N, &K, &mode };
    if (cuLaunchKernel(ds->dc.fn_gemm_h4_imma, (unsigned)((N + 15) / 16), (unsigned)((M + 7) / 8), 1,
                       128, 1, 1, 0, ds->dc.stream, akv, NULL) != CUDA_SUCCESS) return -1;

    int is_swa = (int)ds->meta_cfg.is_swa[il];
    int cap = ds->ctx_cap[il];
    void* arw[] = { &ds->d_kc_tmp, &ds->d_vc_tmp, &ds->layers[il].k_norm_ctx, &ds->neg_log2_theta_div_hd,
                    &p0, &M, &is_swa, &cap, &ds->d_ctx_k[il], &ds->d_ctx_v[il] };
    if (cuLaunchKernel(ds->dc.fn_ctx_rope_kv_write, INK_DSE_KV_HEADS, (unsigned)M, 1,
                       128, 1, 1, 0, ds->dc.stream, arw, NULL) != CUDA_SUCCESS) return -1;
  }

  if (p0 >= ds->cfg.max_ctx) return 0;
  int m_fit = M;
  if (p0 + m_fit > ds->cfg.max_ctx) m_fit = ds->cfg.max_ctx - p0;
  int row3 = 3;
  void* af[] = { &t0, &t1, &t2, &t3, &ds->d_fuse_weight, &row3, &ds->d_markov_dflare_norm,
                 &ds->d_f_rnn, &nul, &m_fit, &p0, &seed };
  return cuLaunchKernel(ds->dc.fn_mix_taps_fwht64_q8, (unsigned)m_fit, 1, 1,
                        256, 1, 1, 0, ds->dc.stream, af, NULL) == CUDA_SUCCESS ? 0 : -1;
}

// Internal: emit 3-layer EUQ-H4 Block-8 backbone + EUQ-Q2H screen + EUQ-H4 Markov preproj
static inline int ink_dse_emit_backbone(InkDsparkEuqState* ds) {
  int B = INK_DSE_BLOCK, D = INK_DSE_HIDDEN, Ni = INK_DSE_INTER;
  uint32_t seed = ds->cfg.rht_seed;
  CUdeviceptr nul = 0;

  // 1. FUSED: Slot-0 Embed+Norm / Slots 1..7 Mask + L0 Pre-Attn RMSNorm + Register FWHT-64 + Q8_1
  {
    int efmt = ds->t_embed.fmt, erows = ds->t_embed.rows;
    void* ae[] = { &ds->t_embed.ptr, &efmt, &erows, &ds->d_embed_norm, &ds->d_anchor_id,
                   &ds->d_mask_embed, &ds->layers[0].in_ln, &ds->d_cur, &ds->d_h_q8, &B, &seed };
    if (cuLaunchKernel(ds->dc.fn_embed_mask_rmsnorm_fwht64_q8, (unsigned)B, 1, 1,
                       576, 1, 1, 0, ds->dc.stream, ae, NULL) != CUDA_SUCCESS) return -1;
  }

  // 2. 3 Non-Causal Block-8 EUQ-H4 Layers (ONLY 7 launches/layer, 0 extra FWHT launches!)
  for (int il = 0; il < 3; il++) {
    // 2a. 16-Row Tile-Major QKV IMMA (320 CTAs = 3.90 full waves on RTX 3090!)
    {
      int Nqkv = INK_DSE_QDIM + 2 * INK_DSE_KVDIM, mode2 = 2;
      void* aqkv[] = { &ds->layers[il].h4_qkv.q4, &ds->layers[il].h4_qkv.sc, &ds->d_h_q8,
                       &ds->d_q, &ds->d_k, &ds->d_v, &B, &Nqkv, &D, &mode2 };
      if (cuLaunchKernel(ds->dc.fn_gemm_h4_imma, (unsigned)((Nqkv + 15) / 16), 1, 1,
                         128, 1, 1, 0, ds->dc.stream, aqkv, NULL) != CUDA_SUCCESS) return -1;
    }

    // 2b. Fused Q + K Per-Head RMSNorm + NeoX RoPE
    {
      void* arp[] = { &ds->d_q, &ds->d_k, &ds->layers[il].q_norm, &ds->layers[il].k_norm,
                      &ds->d_apos, &ds->neg_log2_theta_div_hd, &B };
      if (cuLaunchKernel(ds->dc.fn_rmsnorm_rope_qk, INK_DSE_HEADS + INK_DSE_KV_HEADS, (unsigned)B, 1,
                         128, 1, 1, 0, ds->dc.stream, arp, NULL) != CUDA_SUCCESS) return -1;
    }

    // 2c. Non-Causal Block-8 GQA Attention + Inline Register FWHT-64 + Q8_1 (0 FP32 round-trip!)
    {
      int is_swa = (int)ds->meta_cfg.is_swa[il], swa_win = ds->meta_cfg.swa_win, cap = ds->ctx_cap[il];
      void* aat[] = { &ds->d_q, &ds->d_k, &ds->d_v, &ds->d_ctx_k[il], &ds->d_ctx_v[il],
                      &ds->d_apos, &is_swa, &swa_win, &cap, &B, &nul, &ds->d_attn_q8, &seed };
      if (cuLaunchKernel(ds->dc.fn_block_attn_fwht64_q8, INK_DSE_HEADS, (unsigned)B, 1,
                         128, 1, 1, 0, ds->dc.stream, aat, NULL) != CUDA_SUCCESS) return -1;
    }

    // 2d. O-proj (Split-K=2 -> 288 CTAs, 3 tiles/warp exact) + Fused Res+RMSNorm+FWHT64+Q8_1
    {
      int Ko = INK_DSE_QDIM, mode1 = 1, sk_o = 2;
      void* ao[] = { &ds->layers[il].h4_o.q4, &ds->layers[il].h4_o.sc, &ds->d_attn_q8,
                     &ds->d_cur, &ds->d_splitk_buf, &nul, &B, &D, &Ko, &mode1 };
      if (cuLaunchKernel(ds->dc.fn_gemm_h4_imma, (unsigned)((D + 15) / 16), 1, (unsigned)sk_o,
                         128, 1, 1, 0, ds->dc.stream, ao, NULL) != CUDA_SUCCESS) return -1;
      void* afn[] = { &ds->d_splitk_buf, &ds->d_cur, &ds->layers[il].pa_ln, &ds->d_h_q8, &B, &sk_o, &seed };
      if (cuLaunchKernel(ds->dc.fn_splitk_res_rmsnorm_fwht64_q8, (unsigned)B, 1, 1,
                         576, 1, 1, 0, ds->dc.stream, afn, NULL) != CUDA_SUCCESS) return -1;
    }

    // 2e. MEGA-FUSED 64-Row Pair-GU + SwiGLU + Inline Register FWHT-64 + Q8_1 (144 CTAs, 0 FP32 write!)
    {
      void* agu[] = { &ds->layers[il].h4_pair_gu.q4, &ds->layers[il].h4_pair_gu.sc,
                      &ds->d_h_q8, &ds->d_act_q8, &B, &Ni, &D, &seed };
      if (cuLaunchKernel(ds->dc.fn_gemm_h4_pair_gu_swiglu_fwht64_q8, (unsigned)((Ni + 63) / 64), 1, 1,
                         256, 1, 1, 0, ds->dc.stream, agu, NULL) != CUDA_SUCCESS) return -1;
    }

    // 2f. Down-proj (Split-K=3 -> 432 CTAs, 6 tiles/warp exact) + Fused Next-Norm OR Final-Norm+FWHT64
    {
      int mode1 = 1, sk_dn = 3;
      void* adn[] = { &ds->layers[il].h4_down.q4, &ds->layers[il].h4_down.sc, &ds->d_act_q8,
                      &ds->d_cur, &ds->d_splitk_buf, &nul, &B, &D, &Ni, &mode1 };
      if (cuLaunchKernel(ds->dc.fn_gemm_h4_imma, (unsigned)((D + 15) / 16), 1, (unsigned)sk_dn,
                         128, 1, 1, 0, ds->dc.stream, adn, NULL) != CUDA_SUCCESS) return -1;

      if (il < 2) {
        void* afn[] = { &ds->d_splitk_buf, &ds->d_cur, &ds->layers[il + 1].in_ln, &ds->d_h_q8, &B, &sk_dn, &seed };
        if (cuLaunchKernel(ds->dc.fn_splitk_res_rmsnorm_fwht64_q8, (unsigned)B, 1, 1,
                           576, 1, 1, 0, ds->dc.stream, afn, NULL) != CUDA_SUCCESS) return -1;
      } else {
        int f_cap = ds->cfg.max_ctx;
        int smode = (ds->cfg.screen_bits == 1) ? 1 : 0;
        void* afq[] = { &ds->d_splitk_buf, &ds->d_cur, &ds->d_norm,
                        &ds->d_f_rnn, &ds->d_apos, &f_cap,
                        &ds->d_h7_q8, &ds->d_h7_sc, &ds->d_pre_q8, &sk_dn, &smode, &seed };
        if (cuLaunchKernel(ds->dc.fn_splitk_final_norm_fwht64_quant, 8, 1, 1,
                           576, 1, 1, 0, ds->dc.stream, afq, NULL) != CUDA_SUCCESS) return -1;
      }
    }
  }

  // 3. Tile-Major 128B-Swizzled Vocab Screen (EUQ-Q2H-G256 OR 1-bit EUQ-Q1H!) -> Radix Top-K -> Markov Pre-Proj!
  {
    int V = ds->vocab_unpadded;
    void* as1[] = { &ds->d_scr_q2, &ds->d_scr_sc, &ds->d_h7_q8, &ds->d_h7_sc, &V, &ds->d_s1_ids, &ds->d_s1_vals };
    CUfunction fn_scr = (ds->cfg.screen_bits == 1) ? ds->dc.fn_screen_q1h_topk_s1 : ds->dc.fn_screen_q2h_topk_s1;
    if (cuLaunchKernel(fn_scr, INK_DSE_S1_CTAS, 1, 1,
                       128, 1, 1, 0, ds->dc.stream, as1, NULL) != CUDA_SUCCESS) return -1;
    int nin = INK_DSE_S1_CANDS, kc = ds->cfg.k_cand;
    void* as2[] = { &ds->d_s1_ids, &ds->d_s1_vals, &nin, &kc, &ds->d_cand_ids, &ds->d_cand_base };
    if (cuLaunchKernel(ds->dc.fn_top_cand_s2, 7, 1, 1, 256, 1, 1, 0, ds->dc.stream, as2, NULL) != CUDA_SUCCESS) return -1;
    void* app[] = { &ds->h4_rp_hs.q4, &ds->h4_rp_hs.sc, &ds->h4_rp_ctx.q4, &ds->h4_rp_ctx.sc,
                    &ds->d_markov_rnn_proj_b, &ds->d_pre_q8, &ds->d_base_proj };
    if (cuLaunchKernel(ds->dc.fn_markov_preproj_h4, 192, 1, 1,
                       128, 1, 1, 0, ds->dc.stream, app, NULL) != CUDA_SUCCESS) return -1;
  }
  return 0;
}

static inline int ink_dse_emit_block8(InkDsparkEuqState* ds) {
  if (ink_dse_emit_backbone(ds) != 0) return -1;
  {
    void* abi[] = { &ds->d_anchor_id, &ds->d_rnn_state, &ds->d_draft_ids, &ds->d_draft_parents, &ds->d_score_done };
    if (cuLaunchKernel(ds->dc.fn_block8_init, 1, 1, 1, 256, 1, 1, 0, ds->dc.stream, abi, NULL) != CUDA_SUCCESS) return -1;
  }
  int mw1_fmt = ds->t_markov_w1.fmt, mw1_rows = ds->t_markov_w1.rows;
  int u_fmt = ds->t_unembed.fmt, u_rows = ds->t_unembed.rows;
  int kc = ds->cfg.k_cand, nw = 1;
  uint32_t seed = ds->cfg.rht_seed;
  int u_is_euq = (u_fmt == 22 || u_fmt == 20);
  CUdeviceptr corr_q8_ho  = (u_fmt == 6) ? ds->d_corr_q8 : 0;
  CUdeviceptr corr_q8_scr = (u_fmt == 6 || u_is_euq) ? ds->d_corr_q8 : 0;

  CUdeviceptr prev_ptr = ds->d_anchor_id;
  for (int s = 0; s < 7; s++) {
    CUdeviceptr hs     = ds->d_cur + (CUdeviceptr)((size_t)(s + 1) * INK_DSE_HIDDEN * 4u);
    CUdeviceptr bps    = ds->d_base_proj + (CUdeviceptr)((size_t)s * 3u * INK_DSE_MARKOV_RANK * 4u);
    CUdeviceptr cids   = ds->d_cand_ids + (CUdeviceptr)((size_t)s * (size_t)kc * 4u);
    CUdeviceptr t2i    = ds->d_top2_ids + (CUdeviceptr)((size_t)(2 * s) * 4u);
    CUdeviceptr t2p    = ds->d_top2_probs + (CUdeviceptr)((size_t)(2 * s) * 4u);
    CUdeviceptr dslot  = ds->d_draft_ids + (CUdeviceptr)((size_t)(s + 1) * 4u);
    // Strict ping-pong state buffers (100% race-free across all 64 CTAs!)
    CUdeviceptr st_in  = (s & 1) ? ds->d_rnn_state_next : ds->d_rnn_state;
    CUdeviceptr st_out = (s & 1) ? ds->d_rnn_state      : ds->d_rnn_state_next;

    void* agru[] = { &ds->h4_rp_rec.q4, &ds->h4_rp_rec.sc, &bps, &prev_ptr,
                     &ds->t_markov_w1.ptr, &mw1_fmt, &mw1_rows,
                     &st_in, &st_out, &ds->d_rnn_lat, &nw, &seed };
    if (cuLaunchKernel(ds->dc.fn_markov_step_gru_h4, 64, 1, 1,
                       128, 1, 1, 0, ds->dc.stream, agru, NULL) != CUDA_SUCCESS) return -1;

    void* aho[] = { &ds->d_rnn_lat, &ds->h4_hidden_out.q4, &ds->h4_hidden_out.sc,
                    &ds->d_markov_hidden_out_b, &hs,
                    &ds->d_corr_f32, &corr_q8_ho, &nw, &seed };
    if (cuLaunchKernel(ds->dc.fn_markov_hidden_out_h4_q8, 72, 1, 1,
                       256, 1, 1, 0, ds->dc.stream, aho, NULL) != CUDA_SUCCESS) return -1;

    if (u_is_euq) {
      int k_hid = INK_DSE_HIDDEN;
      void* afw[] = { &ds->d_corr_f32, &ds->d_corr_q8, &nw, &k_hid, &seed };
      if (cuLaunchKernel(ds->dc.fn_fwht64_q8_1, 9, (unsigned)nw, 1,
                         128, 1, 1, 0, ds->dc.stream, afw, NULL) != CUDA_SUCCESS) return -1;
    }

    // Fused exact candidate scoring + lock-free last-CTA Top-2 reduction (cuts 7 launches!)
    void* asct[] = { &ds->t_unembed.ptr, &u_fmt, &u_rows, &ds->d_corr_f32, &corr_q8_scr,
                     &cids, &kc, &ds->d_cand_scores, &ds->d_score_done, &t2i, &t2p, &dslot };
    if (cuLaunchKernel(ds->dc.fn_score_cand_top2_b1, (unsigned)((kc + 1) / 2), 1, 1,
                       64, 1, 1, 0, ds->dc.stream, asct, NULL) != CUDA_SUCCESS) return -1;
    prev_ptr = t2i;
  }
  return 0;
}

static inline int ink_dse_emit_tree(InkDsparkEuqState* ds, int beam_w, int max_nodes, float adaptive_moe_ratio) {
  if (ink_dse_emit_backbone(ds) != 0) return -1;
  {
    void* abi[] = { &ds->d_anchor_id, &ds->d_rnn_state, &ds->d_beam_prev_tok, &ds->d_beam_logp, &ds->d_beam_node,
                    &ds->d_pool_tok, &ds->d_pool_parent, &ds->d_pool_depth, &ds->d_pool_logp, &ds->d_pool_cnt };
    if (cuLaunchKernel(ds->dc.fn_beam_init, 1, 1, 1, 256, 1, 1, 0, ds->dc.stream, abi, NULL) != CUDA_SUCCESS) return -1;
  }
  int mw1_fmt = ds->t_markov_w1.fmt, mw1_rows = ds->t_markov_w1.rows;
  int u_fmt = ds->t_unembed.fmt, u_rows = ds->t_unembed.rows;
  int kc = ds->cfg.k_cand;
  uint32_t seed = ds->cfg.rht_seed;
  int u_is_euq = (u_fmt == 22 || u_fmt == 20);
  CUdeviceptr corr_q8_ho  = (u_fmt == 6) ? ds->d_corr_q8 : 0;
  CUdeviceptr corr_q8_scr = (u_fmt == 6 || u_is_euq) ? ds->d_corr_q8 : 0;

  for (int s = 0; s < 7; s++) {
    int nw = (s == 0) ? 1 : beam_w;
    int depth = s + 1;
    CUdeviceptr hs   = ds->d_cur + (CUdeviceptr)((size_t)(s + 1) * INK_DSE_HIDDEN * 4u);
    CUdeviceptr bps  = ds->d_base_proj + (CUdeviceptr)((size_t)s * 3u * INK_DSE_MARKOV_RANK * 4u);
    CUdeviceptr cids = ds->d_cand_ids + (CUdeviceptr)((size_t)s * (size_t)kc * 4u);

    void* agru[] = { &ds->h4_rp_rec.q4, &ds->h4_rp_rec.sc, &bps, &ds->d_beam_prev_tok,
                     &ds->t_markov_w1.ptr, &mw1_fmt, &mw1_rows,
                     &ds->d_rnn_state, &ds->d_rnn_state_next, &ds->d_rnn_lat, &nw, &seed };
    if (cuLaunchKernel(ds->dc.fn_markov_step_gru_h4, 64, 1, 1,
                       128, 1, 1, 0, ds->dc.stream, agru, NULL) != CUDA_SUCCESS) return -1;

    void* aho[] = { &ds->d_rnn_lat, &ds->h4_hidden_out.q4, &ds->h4_hidden_out.sc,
                    &ds->d_markov_hidden_out_b, &hs,
                    &ds->d_corr_f32, &corr_q8_ho, &nw, &seed };
    if (cuLaunchKernel(ds->dc.fn_markov_hidden_out_h4_q8, 72, 1, 1,
                       256, 1, 1, 0, ds->dc.stream, aho, NULL) != CUDA_SUCCESS) return -1;

    if (u_is_euq) {
      int k_hid = INK_DSE_HIDDEN;
      void* afw[] = { &ds->d_corr_f32, &ds->d_corr_q8, &nw, &k_hid, &seed };
      if (cuLaunchKernel(ds->dc.fn_fwht64_q8_1, 9, (unsigned)nw, 1,
                         128, 1, 1, 0, ds->dc.stream, afw, NULL) != CUDA_SUCCESS) return -1;
    }

    void* asc[] = { &ds->t_unembed.ptr, &u_fmt, &u_rows, &ds->d_corr_f32, &corr_q8_scr,
                    &cids, &kc, &nw, &ds->d_cand_scores };
    if (cuLaunchKernel(ds->dc.fn_score_cand_exact, (unsigned)((kc + 3) / 4), 1, 1,
                       128, 1, 1, 0, ds->dc.stream, asc, NULL) != CUDA_SUCCESS) return -1;

    void* abe[] = { &ds->d_cand_scores, &cids, &ds->d_rnn_state_next, &kc, &nw, &beam_w, &depth,
                    &ds->d_rnn_state, &ds->d_beam_prev_tok, &ds->d_beam_logp, &ds->d_beam_node,
                    &ds->d_pool_tok, &ds->d_pool_parent, &ds->d_pool_depth, &ds->d_pool_logp, &ds->d_pool_cnt };
    if (cuLaunchKernel(ds->dc.fn_beam_expand, 1, 1, 1, 128, 1, 1, 0, ds->dc.stream, abe, NULL) != CUDA_SUCCESS) return -1;
  }

  void* aft[] = { &ds->d_pool_tok, &ds->d_pool_parent, &ds->d_pool_depth, &ds->d_pool_logp, &ds->d_pool_cnt,
                  &max_nodes, &adaptive_moe_ratio, &ds->d_tree };
  return cuLaunchKernel(ds->dc.fn_beam_finalize_tree, 1, 1, 1,
                        64, 1, 1, 0, ds->dc.stream, aft, NULL) == CUDA_SUCCESS ? 0 : -1;
}

static inline int ink_dspark_euq_draft_block8(
    InkDsparkEuqState* ds, int32_t anchor_tok, int apos,
    int32_t* out_draft_7, float* out_conf_7) {
  if (!ds || !ds->ready) return -1;
  ds->h_meta_pin[0] = anchor_tok;
  ds->h_meta_pin[1] = apos;
  if (cuMemcpyHtoDAsync(ds->d_anchor_id, ds->h_meta_pin + 0, 4, ds->dc.stream) != CUDA_SUCCESS ||
      cuMemcpyHtoDAsync(ds->d_apos,      ds->h_meta_pin + 1, 4, ds->dc.stream) != CUDA_SUCCESS) return -1;

  if (ds->cfg.use_cuda_graph) {
    if (!ds->graph_block8) {
      CUgraph gr = NULL;
      if (cuStreamBeginCapture(ds->dc.stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) != CUDA_SUCCESS) return -1;
      if (ink_dse_emit_block8(ds) != 0) {
        (void)cuStreamEndCapture(ds->dc.stream, &gr);
        if (gr) (void)cuGraphDestroy(gr);
        return -1;
      }
      if (cuStreamEndCapture(ds->dc.stream, &gr) != CUDA_SUCCESS) return -1;
      CUresult ir = cuGraphInstantiate(&ds->graph_block8, gr, 0);
      (void)cuGraphDestroy(gr);
      if (ir != CUDA_SUCCESS) { ds->graph_block8 = NULL; return -1; }
    }
    if (cuGraphLaunch(ds->graph_block8, ds->dc.stream) != CUDA_SUCCESS) return -1;
  } else {
    if (ink_dse_emit_block8(ds) != 0) return -1;
  }

  if (out_draft_7 || out_conf_7) {
    if (cuMemcpyDtoHAsync(ds->h_top2_ids,   ds->d_top2_ids,   14 * 4, ds->dc.stream) != CUDA_SUCCESS ||
        cuMemcpyDtoHAsync(ds->h_top2_probs, ds->d_top2_probs, 14 * 4, ds->dc.stream) != CUDA_SUCCESS ||
        cuStreamSynchronize(ds->dc.stream) != CUDA_SUCCESS) return -1;
    for (int s = 0; s < 7; s++) {
      if (out_draft_7) out_draft_7[s] = ds->h_top2_ids[2 * s];
      if (out_conf_7)  out_conf_7[s]  = ds->h_top2_probs[2 * s];
    }
  }
  return 0;
}

static inline int ink_dspark_euq_draft_tree(
    InkDsparkEuqState* ds, int32_t anchor_tok, int apos,
    int beam_w, int max_nodes, float adaptive_moe_ratio,
    InkDseTree* out_tree) {
  if (!ds || !ds->ready) return -1;
  if (beam_w < 1) beam_w = 1;
  if (beam_w > INK_DSE_MAX_BEAM) beam_w = INK_DSE_MAX_BEAM;
  if (max_nodes < 2) max_nodes = 2;
  if (max_nodes > INK_DSE_MAX_TREE) max_nodes = INK_DSE_MAX_TREE;

  ds->h_meta_pin[0] = anchor_tok;
  ds->h_meta_pin[1] = apos;
  if (cuMemcpyHtoDAsync(ds->d_anchor_id, ds->h_meta_pin + 0, 4, ds->dc.stream) != CUDA_SUCCESS ||
      cuMemcpyHtoDAsync(ds->d_apos,      ds->h_meta_pin + 1, 4, ds->dc.stream) != CUDA_SUCCESS) return -1;

  if (ds->cfg.use_cuda_graph) {
    if (!ds->graph_tree || ds->graph_tree_w != beam_w || ds->graph_tree_max_n != max_nodes ||
        fabsf(ds->graph_tree_ratio - adaptive_moe_ratio) > 1e-6f) {
      if (ds->graph_tree) { (void)cuGraphExecDestroy(ds->graph_tree); ds->graph_tree = NULL; }
      CUgraph gr = NULL;
      if (cuStreamBeginCapture(ds->dc.stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) != CUDA_SUCCESS) return -1;
      if (ink_dse_emit_tree(ds, beam_w, max_nodes, adaptive_moe_ratio) != 0) {
        (void)cuStreamEndCapture(ds->dc.stream, &gr);
        if (gr) (void)cuGraphDestroy(gr);
        return -1;
      }
      if (cuStreamEndCapture(ds->dc.stream, &gr) != CUDA_SUCCESS) return -1;
      CUresult ir = cuGraphInstantiate(&ds->graph_tree, gr, 0);
      (void)cuGraphDestroy(gr);
      if (ir != CUDA_SUCCESS) { ds->graph_tree = NULL; return -1; }
      ds->graph_tree_w = beam_w;
      ds->graph_tree_max_n = max_nodes;
      ds->graph_tree_ratio = adaptive_moe_ratio;
    }
    if (cuGraphLaunch(ds->graph_tree, ds->dc.stream) != CUDA_SUCCESS) return -1;
  } else {
    if (ink_dse_emit_tree(ds, beam_w, max_nodes, adaptive_moe_ratio) != 0) return -1;
  }

  if (out_tree) {
    if (cuMemcpyDtoHAsync(ds->h_tree, ds->d_tree, sizeof(InkDseTree), ds->dc.stream) != CUDA_SUCCESS ||
        cuStreamSynchronize(ds->dc.stream) != CUDA_SUCCESS) return -1;
    *out_tree = *ds->h_tree;
  }
  return 0;
}

// ============================================================================
// MODE B: 4-LAYER (4L) KV-BORROWING FAST DRAFTER (`Ink4lDrafterState`)
//   - Source 0 (`INK_4L_SRC_ASSISTANT`): Explicit 4L EUQ-H4 Assistant Pack (0 B extra KV!)
//   - Source 1 (`INK_4L_SRC_SELF_DRAFT`): Zero-Extra-Weights 4-Visit Looped Early-Exit
//     Self-Drafter borrowing Inkling's own 4 visits + SWA/Global KV caches + confidence gate!
// ============================================================================

typedef enum {
  INK_4L_SRC_ASSISTANT  = 0,
  INK_4L_SRC_SELF_DRAFT = 1,
} Ink4lWeightSource;

typedef struct {
  Ink4lWeightSource source_mode;
  int               h_target;       // default 2304
  int               h_draft;        // default 1024 (Assistant) or 2304 (Self-Draft)
  int               ff_draft;       // default 4096 (Assistant) or 1152 (Self-Draft MoE expert)
  int               vocab_size;     // default 200058
  int               max_k;          // default 7 (1..8)
  int               visit_ids[4];   // default {5, 17, 29, 47} (1 entry + 2 core + 1 exit)
  float             conf_tau;       // adaptive early-exit confidence gate (0 = off, e.g. 0.45)
  float             softcap;        // default 30.0f
  float             rope_theta;     // default 1e6f (0.0f => L2-clip Inkling native)
  float             q_l2_clip;      // default 0.0f (Assistant) or 22.627417f (Self-Draft)
  float             route_scale;    // default 8.0f (Self-Draft MoE)
  int               act_kind;       // 0 = Inkling SiTU(4,25), 1 = SwiGLU
  int               use_cuda_graph; // 1 = zero-update CUDA Graph per K
  uint32_t          rht_seed;       // default INK_DSE_RHT_SEED
} Ink4lConfig;

// Borrowed Target KV Cache Table (0 B extra KV VRAM!)
typedef struct {
  CUdeviceptr kv_k[INK_4L_NUM_LAYERS];    // FP16 [cap, 8, 128] borrowed from target
  CUdeviceptr kv_v[INK_4L_NUM_LAYERS];    // FP16 [cap, 8, 128] borrowed from target
  int         kv_cap[INK_4L_NUM_LAYERS];
  int         is_swa[INK_4L_NUM_LAYERS];  // e.g. {1, 1, 1, 0} (3 SWA + 1 Global)
  int         swa_win[INK_4L_NUM_LAYERS]; // e.g. 1024
} Ink4lBorrowedKv;

// Explicit 4L Assistant Layer Weights (non-owning EUQ-H4 device pointers)
typedef struct {
  CUdeviceptr in_ln;      // F32 [h_draft] (optional NULL => 1.0)
  CUdeviceptr q_norm;     // F32 [128] (optional NULL => 1.0)
  CUdeviceptr pa_ln;      // F32 [h_draft]
  InkDseH4Mat q_proj;     // linear EUQ-H4 [3072, h_draft]
  InkDseH4Mat o_proj;     // linear EUQ-H4 [h_draft, 3072]
  InkDseH4Mat pair_gu;    // pair128 linear EUQ-H4 [ff_draft, h_draft]
  InkDseH4Mat down_proj;  // linear EUQ-H4 [h_draft, ff_draft]
} Ink4lAssistantLayer;

// Zero-Extra-Weights 4L-SelfDraft Visit Weights (non-owning pointers into target EUQ-H4 weights!)
typedef struct {
  CUdeviceptr in_ln;       // F32 [2304]
  CUdeviceptr q_norm;      // F32 [128]
  CUdeviceptr pa_ln;       // F32 [2304]
  InkDseH4Mat q_proj;      // linear EUQ-H4 [3072, 2304]
  InkDseH4Mat o_proj;      // linear EUQ-H4 [2304, 3072]
  CUdeviceptr router_w;    // F32 [128, 2304]
  CUdeviceptr router_b;    // F32 [128] (optional)
  CUdeviceptr d_gu_q4_tab; // u64[128] device pointer table to target experts' Pair-GU q4
  CUdeviceptr d_gu_sc_tab; // u64[128] device pointer table to target experts' Pair-GU sc_h2
  CUdeviceptr d_dn_q4_tab; // u64[128] device pointer table to target experts' Down q4
  CUdeviceptr d_dn_sc_tab; // u64[128] device pointer table to target experts' Down sc
} Ink4lSelfDraftVisit;

typedef struct {
  InkDseCuda         dc;
  int                owns_dc;
  int                ready;
  Ink4lConfig        cfg;
  float              neg_log2_theta_div_hd;
  uint64_t           extra_kv_bytes; // ALWAYS 0 (KV-borrowing!)

  // Non-owning target embedding & borrowed KV
  InkDseTensorDev    t_embed;
  CUdeviceptr        d_embed_norm;
  Ink4lBorrowedKv    bkv;

  // Source 0 (Assistant Pack) weights
  InkDseH4Mat        pre_proj;     // [h_draft, 2 * h_target]
  InkDseH4Mat        post_proj;    // [h_target, h_draft]
  CUdeviceptr        final_norm;   // F32 [h_draft]
  InkDseH4Mat        lm_head;      // linear EUQ-H4 [V, h_draft] (or shared target unembed for SelfDraft)
  Ink4lAssistantLayer asst[INK_4L_NUM_LAYERS];

  // Source 1 (4L-SelfDraft) 4-visit pointers (0 B extra weights!)
  Ink4lSelfDraftVisit visits[INK_4L_NUM_LAYERS];
  int                weights_bound;
  int                kv_bound;

  // Compact Scratch Buffers
  CUdeviceptr        d_comb;       // F32 [2 * h_target] = [embed, anchor_h]
  CUdeviceptr        d_h;          // F32 [max(h_draft, h_target)]
  CUdeviceptr        d_o;          // F32 [max(h_draft, h_target)]
  CUdeviceptr        d_x_q8;       // DseBlockQ8_1 [max(2*h_target, ff_draft, 3072) / 32]
  CUdeviceptr        d_q;          // F32 [3072]
  CUdeviceptr        d_part_o;     // F32 [24 * 8 * 128]
  CUdeviceptr        d_part_m;     // F32 [24 * 8]
  CUdeviceptr        d_part_l;     // F32 [24 * 8]
  CUdeviceptr        d_route_sc;   // F32 [256] (SelfDraft router scores)
  CUdeviceptr        d_top_ids;    // i32 [8]
  CUdeviceptr        d_top_w;      // F32 [8]
  CUdeviceptr        d_moe_act_q8; // DseBlockQ8_1 [8 * (ff_draft / 32)]
  CUdeviceptr        d_lm_max;     // F32 [512]
  CUdeviceptr        d_lm_id;      // i32 [512]
  CUdeviceptr        d_lm_sum;     // F32 [512]
  CUdeviceptr        d_cur_tok;    // i32 [1]
  CUdeviceptr        d_pos_q;      // i32 [1]
  CUdeviceptr        d_kv_len;     // i32 [1]
  CUdeviceptr        d_draft_ids;  // i32 [16] ([0] = anchor, [1..K] = drafts)
  CUdeviceptr        d_draft_probs;// F32 [16] (p_top1 per draft step)
  CUdeviceptr        d_draft_len;  // i32 [1] (effective draft count after confidence gate)
  CUdeviceptr        d_stopped;    // i32 [1] (early-exit flag)

  // Pinned Host Staging
  int32_t*           h_meta_pin;   // [8]: anchor_tok, pos_q, kv_len, zero, zero
  int32_t*           h_draft_ids;  // [16]
  float*             h_draft_probs;// [16]
  int32_t*           h_draft_len;  // [2]

  // Zero-Update CUDA Graphs indexed by K in 1..INK_4L_MAX_K
  CUgraphExec        draft_exec[INK_4L_MAX_K + 1];
} Ink4lDrafterState;

static inline void ink_4l_config_defaults(Ink4lConfig* c, Ink4lWeightSource src) {
  memset(c, 0, sizeof *c);
  c->source_mode = src;
  c->h_target = INK_DSE_HIDDEN;
  c->vocab_size = 200058;
  c->max_k = 7;
  c->visit_ids[0] = 5;
  c->visit_ids[1] = 17;
  c->visit_ids[2] = 29;
  c->visit_ids[3] = 47;
  c->softcap = 30.0f;
  c->route_scale = 8.0f;
  c->use_cuda_graph = 1;
  c->rht_seed = INK_DSE_RHT_SEED;
  if (src == INK_4L_SRC_ASSISTANT) {
    c->h_draft = 1024;
    c->ff_draft = 4096;
    c->conf_tau = 0.0f;
    c->rope_theta = 1000000.0f;
    c->q_l2_clip = 0.0f;
    c->act_kind = 1; // SwiGLU
  } else {
    c->h_draft = INK_DSE_HIDDEN;
    c->ff_draft = INK_INTER;
    c->conf_tau = 0.45f; // adaptive early-exit confidence gate
    c->rope_theta = 0.0f;
    c->q_l2_clip = 22.627416997969522f;
    c->act_kind = 0; // Inkling SiTU(4,25)
  }
}

static inline void ink_4l_free_graphs(Ink4lDrafterState* d4) {
  if (!d4) return;
  for (int k = 0; k <= INK_4L_MAX_K; k++) {
    if (d4->draft_exec[k]) {
      (void)cuGraphExecDestroy(d4->draft_exec[k]);
      d4->draft_exec[k] = NULL;
    }
  }
}

static inline void ink_4l_free(Ink4lDrafterState* d4) {
  if (!d4) return;
  if (d4->dc.stream) (void)cuStreamSynchronize(d4->dc.stream);
  ink_4l_free_graphs(d4);
  CUdeviceptr* ptrs[] = {
    &d4->d_comb, &d4->d_h, &d4->d_o, &d4->d_x_q8, &d4->d_q,
    &d4->d_part_o, &d4->d_part_m, &d4->d_part_l,
    &d4->d_route_sc, &d4->d_top_ids, &d4->d_top_w, &d4->d_moe_act_q8,
    &d4->d_lm_max, &d4->d_lm_id, &d4->d_lm_sum,
    &d4->d_cur_tok, &d4->d_pos_q, &d4->d_kv_len,
    &d4->d_draft_ids, &d4->d_draft_probs, &d4->d_draft_len, &d4->d_stopped
  };
  for (size_t i = 0; i < sizeof(ptrs) / sizeof(ptrs[0]); i++) ink_4l_dfree(ptrs[i]);
  ink_4l_hfree((void**)&d4->h_meta_pin);
  ink_4l_hfree((void**)&d4->h_draft_ids);
  ink_4l_hfree((void**)&d4->h_draft_probs);
  ink_4l_hfree((void**)&d4->h_draft_len);
  if (d4->owns_dc) ink_dse_cuda_free(&d4->dc);
  d4->ready = 0;
}

static inline int ink_4l_init(
    Ink4lDrafterState* d4, const InkDseCuda* shared_dc_opt,
    CUcontext ctx, CUstream stream,
    const InkDseTensorDev* embed_t, CUdeviceptr d_embed_norm,
    const Ink4lConfig* cfg_in, char* err, size_t err_cap) {
  if (!d4 || !embed_t || !embed_t->ptr) {
    if (err && err_cap) snprintf(err, err_cap, "ink_4l: invalid args");
    return -1;
  }
  memset(d4, 0, sizeof *d4);
  if (cfg_in) d4->cfg = *cfg_in;
  else ink_4l_config_defaults(&d4->cfg, INK_4L_SRC_ASSISTANT);

  if (d4->cfg.h_draft <= 0 || (d4->cfg.h_draft % 64) != 0 ||
      d4->cfg.ff_draft <= 0 || (d4->cfg.ff_draft % 64) != 0) {
    if (err && err_cap) snprintf(err, err_cap, "ink_4l: h_draft/ff_draft must be multiples of 64");
    return -1;
  }
  if (d4->cfg.max_k < 1) d4->cfg.max_k = 1;
  if (d4->cfg.max_k > INK_4L_MAX_K) d4->cfg.max_k = INK_4L_MAX_K;

  if (shared_dc_opt && shared_dc_opt->ready) {
    d4->dc = *shared_dc_opt;
    d4->dc.stream = stream;
    d4->owns_dc = 0;
  } else {
    if (ink_dse_cuda_init(&d4->dc, ctx, stream, err, err_cap) != 0) return -1;
    d4->owns_dc = 1;
  }

  d4->t_embed = *embed_t;
  d4->d_embed_norm = d_embed_norm;
  d4->extra_kv_bytes = 0ull; // Strict KV-borrowing invariant!
  d4->neg_log2_theta_div_hd = (d4->cfg.rope_theta > 1.0f)
    ? (-log2f(d4->cfg.rope_theta) / (float)INK_DSE_HEAD_DIM) : 0.0f;

  int h_max = (d4->cfg.h_draft > d4->cfg.h_target) ? d4->cfg.h_draft : d4->cfg.h_target;
  int q8_max_k = 2 * d4->cfg.h_target;
  if (d4->cfg.ff_draft > q8_max_k) q8_max_k = d4->cfg.ff_draft;
  if (INK_DSE_QDIM > q8_max_k) q8_max_k = INK_DSE_QDIM;

  d4->d_comb        = ink_4l_dalloc((size_t)(2 * d4->cfg.h_target) * 4u);
  d4->d_h           = ink_4l_dalloc((size_t)h_max * 4u);
  d4->d_o           = ink_4l_dalloc((size_t)h_max * 4u);
  d4->d_x_q8        = ink_4l_dalloc((size_t)(q8_max_k / 32) * INK_DSE_Q8_1_BYTES);
  d4->d_q           = ink_4l_dalloc((size_t)INK_DSE_QDIM * 4u);
  d4->d_part_o      = ink_4l_dalloc((size_t)INK_DSE_HEADS * INK_4L_ATTN_SPLIT_K * INK_DSE_HEAD_DIM * 4u);
  d4->d_part_m      = ink_4l_dalloc((size_t)INK_DSE_HEADS * INK_4L_ATTN_SPLIT_K * 4u);
  d4->d_part_l      = ink_4l_dalloc((size_t)INK_DSE_HEADS * INK_4L_ATTN_SPLIT_K * 4u);
  d4->d_route_sc    = ink_4l_dalloc(256u * 4u);
  d4->d_top_ids     = ink_4l_dalloc(8u * 4u);
  d4->d_top_w       = ink_4l_dalloc(8u * 4u);
  d4->d_moe_act_q8  = ink_4l_dalloc(8u * (size_t)(d4->cfg.ff_draft / 32) * INK_DSE_Q8_1_BYTES);
  d4->d_lm_max      = ink_4l_dalloc((size_t)INK_4L_LM_PARTS * 4u);
  d4->d_lm_id       = ink_4l_dalloc((size_t)INK_4L_LM_PARTS * 4u);
  d4->d_lm_sum      = ink_4l_dalloc((size_t)INK_4L_LM_PARTS * 4u);
  d4->d_cur_tok     = ink_4l_dalloc(4u);
  d4->d_pos_q       = ink_4l_dalloc(4u);
  d4->d_kv_len      = ink_4l_dalloc(4u);
  d4->d_draft_ids   = ink_4l_dalloc(16u * 4u);
  d4->d_draft_probs = ink_4l_dalloc(16u * 4u);
  d4->d_draft_len   = ink_4l_dalloc(4u);
  d4->d_stopped     = ink_4l_dalloc(4u);

  const CUdeviceptr req[] = {
    d4->d_comb, d4->d_h, d4->d_o, d4->d_x_q8, d4->d_q,
    d4->d_part_o, d4->d_part_m, d4->d_part_l,
    d4->d_route_sc, d4->d_top_ids, d4->d_top_w, d4->d_moe_act_q8,
    d4->d_lm_max, d4->d_lm_id, d4->d_lm_sum,
    d4->d_cur_tok, d4->d_pos_q, d4->d_kv_len,
    d4->d_draft_ids, d4->d_draft_probs, d4->d_draft_len, d4->d_stopped
  };
  for (size_t i = 0; i < sizeof(req) / sizeof(req[0]); i++) {
    if (!req[i]) {
      if (err && err_cap) snprintf(err, err_cap, "ink_4l: OOM scratch #%zu", i);
      ink_4l_free(d4);
      return -1;
    }
  }

  if (cuMemHostAlloc((void**)&d4->h_meta_pin, 8 * sizeof(int32_t), CU_MEMHOSTALLOC_PORTABLE) != CUDA_SUCCESS ||
      cuMemHostAlloc((void**)&d4->h_draft_ids, 16 * sizeof(int32_t), CU_MEMHOSTALLOC_PORTABLE) != CUDA_SUCCESS ||
      cuMemHostAlloc((void**)&d4->h_draft_probs, 16 * sizeof(float), CU_MEMHOSTALLOC_PORTABLE) != CUDA_SUCCESS ||
      cuMemHostAlloc((void**)&d4->h_draft_len, 2 * sizeof(int32_t), CU_MEMHOSTALLOC_PORTABLE) != CUDA_SUCCESS) {
    if (err && err_cap) snprintf(err, err_cap, "ink_4l: OOM pinned staging");
    ink_4l_free(d4);
    return -1;
  }

  d4->ready = 1;
  return 0;
}

static inline int ink_4l_bind_borrowed_kv(Ink4lDrafterState* d4, const Ink4lBorrowedKv* bkv) {
  if (!d4 || !d4->ready || !bkv) return -1;
  for (int i = 0; i < INK_4L_NUM_LAYERS; i++) {
    if (!bkv->kv_k[i] || !bkv->kv_v[i] || bkv->kv_cap[i] <= 0) return -1;
  }
  ink_4l_free_graphs(d4);
  d4->bkv = *bkv;
  d4->kv_bound = 1;
  d4->extra_kv_bytes = 0ull;
  return 0;
}

static inline int ink_4l_bind_assistant_weights(
    Ink4lDrafterState* d4,
    const InkDseH4Mat* pre_proj, const InkDseH4Mat* post_proj,
    CUdeviceptr final_norm, const InkDseH4Mat* lm_head,
    const Ink4lAssistantLayer layers[INK_4L_NUM_LAYERS]) {
  if (!d4 || !d4->ready || !pre_proj || !post_proj || !lm_head || !layers) return -1;
  ink_4l_free_graphs(d4);
  d4->pre_proj = *pre_proj;
  d4->post_proj = *post_proj;
  d4->final_norm = final_norm;
  d4->lm_head = *lm_head;
  for (int i = 0; i < INK_4L_NUM_LAYERS; i++) d4->asst[i] = layers[i];
  d4->weights_bound = 1;
  return 0;
}

static inline int ink_4l_bind_self_draft_weights(
    Ink4lDrafterState* d4, CUdeviceptr final_norm, const InkDseH4Mat* shared_unembed_h4,
    const Ink4lSelfDraftVisit visits[INK_4L_NUM_LAYERS]) {
  if (!d4 || !d4->ready || !shared_unembed_h4 || !visits) return -1;
  ink_4l_free_graphs(d4);
  d4->final_norm = final_norm;
  d4->lm_head = *shared_unembed_h4;
  for (int i = 0; i < INK_4L_NUM_LAYERS; i++) d4->visits[i] = visits[i];
  d4->weights_bound = 1;
  return 0;
}

// Emit ONE 4-Layer KV-Borrowing Draft Step (100% Graph-Capture Safe!)
static inline int ink_4l_emit_step(Ink4lDrafterState* d4, int step_idx) {
  CUstream st = d4->dc.stream;
  CUdeviceptr nul = 0;
  int H_tgt = d4->cfg.h_target, H_d = d4->cfg.h_draft, FF_d = d4->cfg.ff_draft;
  int Qdim = INK_DSE_QDIM, V = d4->cfg.vocab_size;
  int n_split = INK_4L_ATTN_SPLIT_K;
  int add0 = 0, add1 = 1;
  uint32_t seed = d4->cfg.rht_seed;

  if (d4->cfg.source_mode == INK_4L_SRC_ASSISTANT) {
    // 1. Embed(*d_cur_tok) -> d_comb[0 .. H_tgt-1]
    int efmt = d4->t_embed.fmt, erows = d4->t_embed.rows;
    void* ae[] = { &d4->t_embed.ptr, &efmt, &erows, &d4->d_embed_norm, &d4->d_cur_tok, &d4->d_comb, &H_tgt };
    if (cuLaunchKernel(d4->dc.fn_4l_embed_norm, 1, 1, 1, 256, 1, 1, 0, st, ae, NULL) != CUDA_SUCCESS) return -1;

    // 2. FWHT-64 + Q8_1 on d_comb[2 * H_tgt] -> pre_proj -> d_h[H_d]
    int comb_k = 2 * H_tgt, one = 1;
    void* aq[] = { &d4->d_comb, &d4->d_x_q8, &one, &comb_k, &seed };
    if (cuLaunchKernel(d4->dc.fn_fwht64_q8_1, (unsigned)(((comb_k / 64) + 3) / 4), 1, 1,
                       128, 1, 1, 0, st, aq, NULL) != CUDA_SUCCESS) return -1;
    void* ap[] = { &d4->pre_proj.q4, &d4->pre_proj.sc, &d4->d_x_q8, &d4->d_h, &H_d, &comb_k, &add0 };
    if (cuLaunchKernel(d4->dc.fn_4l_gemv_h4_q8, (unsigned)((H_d + 63) / 64), 1, 1,
                       256, 1, 1, 0, st, ap, NULL) != CUDA_SUCCESS) return -1;

    // 3. 4 KV-Borrowing Layers (0 B extra KV!)
    for (int il = 0; il < INK_4L_NUM_LAYERS; il++) {
      const Ink4lAssistantLayer* L = &d4->asst[il];
      void* an1[] = { &nul, &d4->d_h, (void*)&L->in_ln, &d4->d_x_q8, &H_d, &seed };
      if (cuLaunchKernel(d4->dc.fn_4l_res_rmsnorm_fwht64_q8, 1, 1, 1, 256, 1, 1, 0, st, an1, NULL) != CUDA_SUCCESS) return -1;

      void* aqp[] = { (void*)&L->q_proj.q4, (void*)&L->q_proj.sc, &d4->d_x_q8, &d4->d_q, &Qdim, &H_d, &add0 };
      if (cuLaunchKernel(d4->dc.fn_4l_gemv_h4_q8, (unsigned)((Qdim + 63) / 64), 1, 1,
                         256, 1, 1, 0, st, aqp, NULL) != CUDA_SUCCESS) return -1;

      void* aqr[] = { &d4->d_q, (void*)&L->q_norm, &d4->d_pos_q, &d4->neg_log2_theta_div_hd, &d4->cfg.q_l2_clip };
      if (cuLaunchKernel(d4->dc.fn_4l_q_norm_rope_dpos, INK_DSE_HEADS, 1, 1,
                         128, 1, 1, 0, st, aqr, NULL) != CUDA_SUCCESS) return -1;

      int is_swa = d4->bkv.is_swa[il], swa_win = d4->bkv.swa_win[il], cap = d4->bkv.kv_cap[il];
      void* aat[] = { &d4->d_q, &d4->bkv.kv_k[il], &d4->bkv.kv_v[il], &d4->d_kv_len,
                      &is_swa, &swa_win, &cap, &d4->d_part_o, &d4->d_part_m, &d4->d_part_l, &n_split };
      if (cuLaunchKernel(d4->dc.fn_4l_borrow_attn_splitk, INK_DSE_HEADS, (unsigned)n_split, 1,
                         128, 1, 1, 0, st, aat, NULL) != CUDA_SUCCESS) return -1;

      void* are[] = { &d4->d_part_o, &d4->d_part_m, &d4->d_part_l, &n_split, &nul, &d4->d_x_q8, &seed };
      if (cuLaunchKernel(d4->dc.fn_4l_borrow_attn_reduce_fwht64_q8, INK_DSE_HEADS, 1, 1,
                         128, 1, 1, 0, st, are, NULL) != CUDA_SUCCESS) return -1;

      void* aop[] = { (void*)&L->o_proj.q4, (void*)&L->o_proj.sc, &d4->d_x_q8, &d4->d_o, &H_d, &Qdim, &add0 };
      if (cuLaunchKernel(d4->dc.fn_4l_gemv_h4_q8, (unsigned)((H_d + 63) / 64), 1, 1,
                         256, 1, 1, 0, st, aop, NULL) != CUDA_SUCCESS) return -1;

      void* an2[] = { &d4->d_o, &d4->d_h, (void*)&L->pa_ln, &d4->d_x_q8, &H_d, &seed };
      if (cuLaunchKernel(d4->dc.fn_4l_res_rmsnorm_fwht64_q8, 1, 1, 1, 256, 1, 1, 0, st, an2, NULL) != CUDA_SUCCESS) return -1;

      int act_k = d4->cfg.act_kind;
      void* agu[] = { (void*)&L->pair_gu.q4, (void*)&L->pair_gu.sc, &d4->d_x_q8, &d4->d_x_q8,
                      &FF_d, &H_d, &act_k, &seed };
      // Note: Pair-GU reads d_x_q8 into smem before writing d_moe_act_q8 to avoid alias hazard!
      agu[3] = &d4->d_moe_act_q8;
      if (cuLaunchKernel(d4->dc.fn_4l_pair_gu_act_fwht64_q8, (unsigned)((FF_d + 63) / 64), 1, 1,
                         256, 1, 1, 0, st, agu, NULL) != CUDA_SUCCESS) return -1;

      void* adn[] = { (void*)&L->down_proj.q4, (void*)&L->down_proj.sc, &d4->d_moe_act_q8,
                      &d4->d_h, &H_d, &FF_d, &add1 };
      if (cuLaunchKernel(d4->dc.fn_4l_gemv_h4_q8, (unsigned)((H_d + 63) / 64), 1, 1,
                         256, 1, 1, 0, st, adn, NULL) != CUDA_SUCCESS) return -1;
    }

    // 4. Final RMSNorm + FWHT64 + Q8_1 -> post_proj (updates d_comb[H_tgt..]) + LM-Head Argmax + Conf Gate!
    void* afn[] = { &nul, &d4->d_h, &d4->final_norm, &d4->d_x_q8, &H_d, &seed };
    if (cuLaunchKernel(d4->dc.fn_4l_res_rmsnorm_fwht64_q8, 1, 1, 1, 256, 1, 1, 0, st, afn, NULL) != CUDA_SUCCESS) return -1;

    CUdeviceptr fb_dst = d4->d_comb + (CUdeviceptr)((size_t)H_tgt * 4u);
    void* apost[] = { &d4->post_proj.q4, &d4->post_proj.sc, &d4->d_x_q8, &fb_dst, &H_tgt, &H_d, &add0 };
    if (cuLaunchKernel(d4->dc.fn_4l_gemv_h4_q8, (unsigned)((H_tgt + 63) / 64), 1, 1,
                       256, 1, 1, 0, st, apost, NULL) != CUDA_SUCCESS) return -1;
  } else {
    // Source 1: Zero-Extra-Weights 4-Layer Looped Early-Exit Self-Drafter (4 Inkling visits, MoE Top-8/128!)
    int efmt = d4->t_embed.fmt, erows = d4->t_embed.rows;
    void* ae[] = { &d4->t_embed.ptr, &efmt, &erows, &d4->d_embed_norm, &d4->d_cur_tok, &d4->d_h, &H_d };
    if (cuLaunchKernel(d4->dc.fn_4l_embed_norm, 1, 1, 1, 256, 1, 1, 0, st, ae, NULL) != CUDA_SUCCESS) return -1;

    for (int il = 0; il < INK_4L_NUM_LAYERS; il++) {
      const Ink4lSelfDraftVisit* Vv = &d4->visits[il];
      void* an1[] = { &nul, &d4->d_h, (void*)&Vv->in_ln, &d4->d_x_q8, &H_d, &seed };
      if (cuLaunchKernel(d4->dc.fn_4l_res_rmsnorm_fwht64_q8, 1, 1, 1, 256, 1, 1, 0, st, an1, NULL) != CUDA_SUCCESS) return -1;

      void* aqp[] = { (void*)&Vv->q_proj.q4, (void*)&Vv->q_proj.sc, &d4->d_x_q8, &d4->d_q, &Qdim, &H_d, &add0 };
      if (cuLaunchKernel(d4->dc.fn_4l_gemv_h4_q8, (unsigned)((Qdim + 63) / 64), 1, 1,
                         256, 1, 1, 0, st, aqp, NULL) != CUDA_SUCCESS) return -1;

      void* aqr[] = { &d4->d_q, (void*)&Vv->q_norm, &d4->d_pos_q, &d4->neg_log2_theta_div_hd, &d4->cfg.q_l2_clip };
      if (cuLaunchKernel(d4->dc.fn_4l_q_norm_rope_dpos, INK_DSE_HEADS, 1, 1,
                         128, 1, 1, 0, st, aqr, NULL) != CUDA_SUCCESS) return -1;

      int is_swa = d4->bkv.is_swa[il], swa_win = d4->bkv.swa_win[il], cap = d4->bkv.kv_cap[il];
      void* aat[] = { &d4->d_q, &d4->bkv.kv_k[il], &d4->bkv.kv_v[il], &d4->d_kv_len,
                      &is_swa, &swa_win, &cap, &d4->d_part_o, &d4->d_part_m, &d4->d_part_l, &n_split };
      if (cuLaunchKernel(d4->dc.fn_4l_borrow_attn_splitk, INK_DSE_HEADS, (unsigned)n_split, 1,
                         128, 1, 1, 0, st, aat, NULL) != CUDA_SUCCESS) return -1;

      void* are[] = { &d4->d_part_o, &d4->d_part_m, &d4->d_part_l, &n_split, &nul, &d4->d_x_q8, &seed };
      if (cuLaunchKernel(d4->dc.fn_4l_borrow_attn_reduce_fwht64_q8, INK_DSE_HEADS, 1, 1,
                         128, 1, 1, 0, st, are, NULL) != CUDA_SUCCESS) return -1;

      void* aop[] = { (void*)&Vv->o_proj.q4, (void*)&Vv->o_proj.sc, &d4->d_x_q8, &d4->d_o, &H_d, &Qdim, &add0 };
      if (cuLaunchKernel(d4->dc.fn_4l_gemv_h4_q8, (unsigned)((H_d + 63) / 64), 1, 1,
                         256, 1, 1, 0, st, aop, NULL) != CUDA_SUCCESS) return -1;

      // Residual + Pre-MoE RMSNorm + FWHT64 + Q8_1
      void* an2[] = { &d4->d_o, &d4->d_h, (void*)&Vv->pa_ln, &d4->d_x_q8, &H_d, &seed };
      if (cuLaunchKernel(d4->dc.fn_4l_res_rmsnorm_fwht64_q8, 1, 1, 1, 256, 1, 1, 0, st, an2, NULL) != CUDA_SUCCESS) return -1;

      // Exact Top-8/128 Router + EUQ-H4 SiTU(4,25) Expert GU + Weighted Down Reduce!
      void* ars[] = { &d4->d_h, (void*)&Vv->router_w, (void*)&Vv->router_b, &d4->d_route_sc, &H_d };
      if (cuLaunchKernel(d4->dc.fn_4l_moe_route_scores, 128, 1, 1, 128, 1, 1, 0, st, ars, NULL) != CUDA_SUCCESS) return -1;
      void* art[] = { &d4->d_route_sc, &d4->d_top_ids, &d4->d_top_w, &d4->cfg.route_scale };
      if (cuLaunchKernel(d4->dc.fn_4l_moe_route_topk8, 1, 1, 1, 32, 1, 1, 0, st, art, NULL) != CUDA_SUCCESS) return -1;
      void* agu[] = { (void*)&Vv->d_gu_q4_tab, (void*)&Vv->d_gu_sc_tab, &d4->d_top_ids,
                      &d4->d_x_q8, &d4->d_moe_act_q8, &FF_d, &H_d, &seed };
      if (cuLaunchKernel(d4->dc.fn_4l_moe_gu_situ_h4_q8, (unsigned)((FF_d + 63) / 64), 8, 1,
                         256, 1, 1, 0, st, agu, NULL) != CUDA_SUCCESS) return -1;
      void* adn[] = { (void*)&Vv->d_dn_q4_tab, (void*)&Vv->d_dn_sc_tab, &d4->d_top_ids, &d4->d_top_w,
                      &d4->d_moe_act_q8, &d4->d_h, &H_d, &FF_d, &add1 };
      if (cuLaunchKernel(d4->dc.fn_4l_moe_dn_reduce_h4_q8, (unsigned)((H_d + 31) / 32), 1, 1,
                         256, 1, 1, 0, st, adn, NULL) != CUDA_SUCCESS) return -1;
    }

    void* afn[] = { &nul, &d4->d_h, &d4->final_norm, &d4->d_x_q8, &H_d, &seed };
    if (cuLaunchKernel(d4->dc.fn_4l_res_rmsnorm_fwht64_q8, 1, 1, 1, 256, 1, 1, 0, st, afn, NULL) != CUDA_SUCCESS) return -1;
  }

  // 5. LM-Head EUQ-H4 Argmax + Softmax Partition Sum + Adaptive Confidence Gate!
  {
    int n_parts = INK_4L_LM_PARTS;
    void* alm[] = { &d4->lm_head.q4, &d4->lm_head.sc, &d4->d_x_q8, &V, &H_d, &d4->cfg.softcap,
                    &d4->d_lm_max, &d4->d_lm_id, &d4->d_lm_sum };
    if (cuLaunchKernel(d4->dc.fn_4l_lm_argmax_h4_part, (unsigned)n_parts, 1, 1,
                       128, 1, 1, 0, st, alm, NULL) != CUDA_SUCCESS) return -1;

    void* amg[] = { &d4->d_lm_max, &d4->d_lm_id, &d4->d_lm_sum, &n_parts,
                    &step_idx, &d4->cfg.conf_tau,
                    &d4->d_cur_tok, &d4->d_draft_ids, &d4->d_draft_probs,
                    &d4->d_draft_len, &d4->d_stopped };
    if (cuLaunchKernel(d4->dc.fn_4l_argmax_conf_gate, 1, 1, 1,
                       256, 1, 1, 0, st, amg, NULL) != CUDA_SUCCESS) return -1;
  }
  return 0;
}

// Draft K tokens via 4L KV-Borrowing Engine inside ONE zero-update CUDA Graph!
// If out_draft_ids == NULL && out_probs == NULL && out_active_k == NULL, stays 100% async on GPU!
static inline int ink_4l_draft_k(
    Ink4lDrafterState* d4, int K,
    int32_t anchor_tok, CUdeviceptr d_anchor_hidden_opt,
    int pos_q, int kv_len,
    int32_t* out_draft_ids, float* out_probs, int* out_active_k) {
  if (!d4 || !d4->ready || !d4->weights_bound || !d4->kv_bound) return -1;
  if (K < 1 || K > INK_4L_MAX_K) return -1;
  CUstream st = d4->dc.stream;

  d4->h_meta_pin[0] = anchor_tok;
  d4->h_meta_pin[1] = pos_q;
  d4->h_meta_pin[2] = kv_len;
  d4->h_meta_pin[3] = 0; // initial active draft_len = 0
  d4->h_meta_pin[4] = 0; // initial stopped = 0

  if (cuMemcpyHtoDAsync(d4->d_cur_tok,   d4->h_meta_pin + 0, 4, st) != CUDA_SUCCESS ||
      cuMemcpyHtoDAsync(d4->d_draft_ids, d4->h_meta_pin + 0, 4, st) != CUDA_SUCCESS ||
      cuMemcpyHtoDAsync(d4->d_pos_q,     d4->h_meta_pin + 1, 4, st) != CUDA_SUCCESS ||
      cuMemcpyHtoDAsync(d4->d_kv_len,    d4->h_meta_pin + 2, 4, st) != CUDA_SUCCESS ||
      cuMemcpyHtoDAsync(d4->d_draft_len, d4->h_meta_pin + 3, 4, st) != CUDA_SUCCESS ||
      cuMemcpyHtoDAsync(d4->d_stopped,   d4->h_meta_pin + 4, 4, st) != CUDA_SUCCESS) return -1;

  if (d4->cfg.source_mode == INK_4L_SRC_ASSISTANT && d_anchor_hidden_opt != 0) {
    if (cuMemcpyDtoDAsync(d4->d_comb + (CUdeviceptr)((size_t)d4->cfg.h_target * 4u),
                          d_anchor_hidden_opt, (size_t)d4->cfg.h_target * 4u, st) != CUDA_SUCCESS) return -1;
  }

  if (d4->cfg.use_cuda_graph) {
    if (!d4->draft_exec[K]) {
      CUgraph gr = NULL;
      if (cuStreamBeginCapture(st, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) != CUDA_SUCCESS) return -1;
      int rc = 0;
      for (int s = 0; s < K && rc == 0; s++) rc = ink_4l_emit_step(d4, s);
      CUresult er = cuStreamEndCapture(st, &gr);
      if (rc != 0 || er != CUDA_SUCCESS || !gr) {
        if (gr) (void)cuGraphDestroy(gr);
        return -1;
      }
      CUresult ir = cuGraphInstantiate(&d4->draft_exec[K], gr, 0);
      (void)cuGraphDestroy(gr);
      if (ir != CUDA_SUCCESS) { d4->draft_exec[K] = NULL; return -1; }
    }
    if (cuGraphLaunch(d4->draft_exec[K], st) != CUDA_SUCCESS) return -1;
  } else {
    for (int s = 0; s < K; s++) {
      if (ink_4l_emit_step(d4, s) != 0) return -1;
    }
  }

  if (out_draft_ids || out_probs || out_active_k) {
    if (cuMemcpyDtoHAsync(d4->h_draft_ids,   d4->d_draft_ids + 4ull, (size_t)K * 4u, st) != CUDA_SUCCESS ||
        cuMemcpyDtoHAsync(d4->h_draft_probs, d4->d_draft_probs,      (size_t)K * 4u, st) != CUDA_SUCCESS ||
        cuMemcpyDtoHAsync(d4->h_draft_len,   d4->d_draft_len,        4u,             st) != CUDA_SUCCESS ||
        cuStreamSynchronize(st) != CUDA_SUCCESS) return -1;
    for (int s = 0; s < K; s++) {
      if (out_draft_ids) out_draft_ids[s] = d4->h_draft_ids[s];
      if (out_probs)     out_probs[s]     = d4->h_draft_probs[s];
    }
    if (out_active_k) *out_active_k = d4->h_draft_len[0];
  }
  return 0;
}

// ============================================================================
// ZERO-SYNC SPECULATIVE ORCHESTRATOR & MINSKY ROLLBACK COORDINATOR
// ============================================================================

typedef enum {
  INK_SPEC_MODE_DSPARK_EUQ    = 0,
  INK_SPEC_MODE_4L_ASSISTANT  = 1,
  INK_SPEC_MODE_4L_SELF_DRAFT = 2,
} InkSpecMode;

typedef struct {
  int   use_tree;       // 0 = linear Block-K, 1 = W-beam Tree
  int   draft_depth;    // K = 4..8 for Block-K
  int   beam_w;         // 1..4 for Tree
  int   max_tree_nodes; // 8 or 16 for Tree
} InkSpecShape;

typedef struct {
  int64_t  rounds;
  int64_t  total_drafted;
  int64_t  total_matched;
  int64_t  total_emitted;
  int64_t  total_rollbacks;
  double   ema_accept;
  double   draft_ms_ema;
  double   accept_us_ema;
  uint64_t extra_kv_bytes;
} InkSpecTelemetry;

typedef struct {
  InkDseCuda            dc;
  int                   owns_dc;
  int                   ready;
  InkSpecMode           mode;
  int                   sample_mode;       // 0 = exact greedy, 1 = lossless rejection sampling
  int                   adaptive_enabled;  // 1 = dynamically tune K=4..8 / Tree-8..16
  InkSpecShape          shape;
  InkSpecTelemetry      stats;

  // Device-resident zero-sync accept output & commit tables
  CUdeviceptr           d_accept_out;      // sizeof(InkSpecAcceptResult)
  CUdeviceptr           d_commit_kv_tbl;   // sizeof(InkDseCommitKvTable)
  CUdeviceptr           d_commit_sconv_tbl;// sizeof(InkDseCommitSconvTable)
  InkSpecAcceptResult*  h_accept_pin;      // pinned host readback (<= 160 B!)
} InkSpecController;

static inline void ink_spec_ctrl_free(InkSpecController* sc) {
  if (!sc) return;
  if (sc->dc.stream) (void)cuStreamSynchronize(sc->dc.stream);
  ink_4l_dfree(&sc->d_accept_out);
  ink_4l_dfree(&sc->d_commit_kv_tbl);
  ink_4l_dfree(&sc->d_commit_sconv_tbl);
  ink_4l_hfree((void**)&sc->h_accept_pin);
  if (sc->owns_dc) ink_dse_cuda_free(&sc->dc);
  sc->ready = 0;
}

static inline int ink_spec_ctrl_init(
    InkSpecController* sc, const InkDseCuda* shared_dc_opt,
    CUcontext ctx, CUstream stream, InkSpecMode mode, int sample_mode,
    char* err, size_t err_cap) {
  if (!sc) return -1;
  memset(sc, 0, sizeof *sc);
  sc->mode = mode;
  sc->sample_mode = sample_mode ? 1 : 0;
  sc->adaptive_enabled = 1;
  sc->shape = (InkSpecShape){ 0, 7, 4, 16 };
  sc->stats.ema_accept = 3.5;
  sc->stats.draft_ms_ema = 0.0;
  sc->stats.accept_us_ema = 0.0;
  sc->stats.extra_kv_bytes = 0ull;

  if (shared_dc_opt && shared_dc_opt->ready) {
    sc->dc = *shared_dc_opt;
    sc->dc.stream = stream;
    sc->owns_dc = 0;
  } else {
    if (ink_dse_cuda_init(&sc->dc, ctx, stream, err, err_cap) != 0) return -1;
    sc->owns_dc = 1;
  }

  sc->d_accept_out       = ink_4l_dalloc(sizeof(InkSpecAcceptResult));
  sc->d_commit_kv_tbl    = ink_4l_dalloc(sizeof(InkDseCommitKvTable));
  sc->d_commit_sconv_tbl = ink_4l_dalloc(sizeof(InkDseCommitSconvTable));
  if (!sc->d_accept_out || !sc->d_commit_kv_tbl || !sc->d_commit_sconv_tbl ||
      cuMemHostAlloc((void**)&sc->h_accept_pin, sizeof(InkSpecAcceptResult), CU_MEMHOSTALLOC_PORTABLE) != CUDA_SUCCESS) {
    if (err && err_cap) snprintf(err, err_cap, "spec_ctrl: OOM allocating accept/commit buffers");
    ink_spec_ctrl_free(sc);
    return -1;
  }
  sc->ready = 1;
  return 0;
}

// Launch 1-microsecond Zero-Sync GPU Verification & Acceptance Kernel (0 mid-step CPU stalls!)
// Writes exact acc_path, emitted, n_acc, next_anchor, rollback_pos directly on GPU AND
// optionally updates device *d_target_pos & *d_next_anchor_out immediately on GPU!
static inline int ink_spec_ctrl_verify_accept_async(
    InkSpecController* sc, int M, int base_pos,
    CUdeviceptr d_draft_tok, CUdeviceptr d_parent_opt,
    CUdeviceptr d_target_argmax,
    CUdeviceptr d_p_target_opt, CUdeviceptr d_p_draft_opt,
    CUdeviceptr d_u_rand_opt, CUdeviceptr d_residual_tok_opt,
    CUdeviceptr d_target_pos_opt, CUdeviceptr d_next_anchor_opt) {
  if (!sc || !sc->ready || M < 1 || M > INK_DSE_MAX_TREE || !d_draft_tok) return -1;
  int sm = sc->sample_mode;
  void* args[] = {
    &sm, &M, &base_pos,
    &d_draft_tok, &d_parent_opt, &d_target_argmax,
    &d_p_target_opt, &d_p_draft_opt, &d_u_rand_opt, &d_residual_tok_opt,
    &sc->d_accept_out, &d_target_pos_opt, &d_next_anchor_opt
  };
  return cuLaunchKernel(sc->dc.fn_spec_verify_accept, 1, 1, 1,
                        32, 1, 1, 0, sc->dc.stream, args, NULL) == CUDA_SUCCESS ? 0 : -1;
}

// Optional 1-launch GPU 48-visit KV + ShortConv4 commit + accepted-path tap compaction (0 host sync!)
static inline int ink_spec_ctrl_commit_target_async(
    InkSpecController* sc, int p0, int tree_cap,
    const InkDseCommitKvTable* kv_tbl_opt, CUdeviceptr d_stage_k, CUdeviceptr d_stage_v,
    const InkDseCommitSconvTable* sconv_tbl_opt, CUdeviceptr d_stage_sconv) {
  if (!sc || !sc->ready) return -1;
  CUstream st = sc->dc.stream;
  if (sconv_tbl_opt && d_stage_sconv) {
    if (cuMemcpyHtoDAsync(sc->d_commit_sconv_tbl, sconv_tbl_opt, sizeof(InkDseCommitSconvTable), st) != CUDA_SUCCESS) return -1;
    void* acs[] = { &sc->d_commit_sconv_tbl, &d_stage_sconv, &sc->d_accept_out, &tree_cap };
    if (cuLaunchKernel(sc->dc.fn_commit_sconv_all48, INK_N_VISITS, 4, 1, 256, 1, 1, 0, st, acs, NULL) != CUDA_SUCCESS) return -1;
  }
  if (kv_tbl_opt && d_stage_k && d_stage_v) {
    if (cuMemcpyHtoDAsync(sc->d_commit_kv_tbl, kv_tbl_opt, sizeof(InkDseCommitKvTable), st) != CUDA_SUCCESS) return -1;
    void* ack[] = { &sc->d_commit_kv_tbl, &d_stage_k, &d_stage_v, &sc->d_accept_out, &p0, &tree_cap };
    if (cuLaunchKernel(sc->dc.fn_commit_kv_all48, INK_N_VISITS, INK_DSE_KV_HEADS, 1, 128, 1, 1, 0, st, ack, NULL) != CUDA_SUCCESS) return -1;
  }
  return 0;
}

// Sync tiny 152-byte acceptance header, update telemetry & adaptive shape, and output Minsky rollback info!
static inline int ink_spec_ctrl_finish_round(
    InkSpecController* sc, int drafted_k,
    InkSpecAcceptResult* out_acc, InkSpecMinskyRollback* out_minsky) {
  if (!sc || !sc->ready) return -1;
  if (cuMemcpyDtoHAsync(sc->h_accept_pin, sc->d_accept_out, sizeof(InkSpecAcceptResult), sc->dc.stream) != CUDA_SUCCESS ||
      cuStreamSynchronize(sc->dc.stream) != CUDA_SUCCESS) return -1;

  InkSpecAcceptResult res = *sc->h_accept_pin;
  sc->stats.rounds++;
  sc->stats.total_drafted += (int64_t)drafted_k;
  sc->stats.total_matched += (int64_t)res.n_draft_matched;
  sc->stats.total_emitted += (int64_t)res.n_acc;
  if (res.needs_rollback) sc->stats.total_rollbacks++;
  sc->stats.ema_accept = 0.85 * sc->stats.ema_accept + 0.15 * (double)res.n_draft_matched;

  // Dynamic adaptive tree/block depth policy (K=4..8 Block-8 or W=4 Tree-8/Tree-16)
  if (sc->adaptive_enabled) {
    if (sc->stats.ema_accept >= 4.5) {
      sc->shape.use_tree = 0;
      sc->shape.draft_depth = 7; // High hit rate -> full Block-8 linear (lowest verify cost!)
      sc->shape.max_tree_nodes = 8;
    } else if (sc->stats.ema_accept >= 2.2) {
      sc->shape.use_tree = (sc->mode == INK_SPEC_MODE_DSPARK_EUQ) ? 1 : 0;
      sc->shape.draft_depth = 6;
      sc->shape.beam_w = 4;
      sc->shape.max_tree_nodes = 16; // Mid hit rate -> W=4 Tree-16 rescues branches!
    } else {
      sc->shape.use_tree = (sc->mode == INK_SPEC_MODE_DSPARK_EUQ) ? 1 : 0;
      sc->shape.draft_depth = 4; // Low hit rate -> shorter depth K=4 or Tree-8 saves verify bandwidth!
      sc->shape.beam_w = 4;
      sc->shape.max_tree_nodes = 8;
    }
  }

  if (out_acc) *out_acc = res;
  if (out_minsky) {
    out_minsky->target_pos         = res.rollback_pos;
    out_minsky->needs_rollback     = res.needs_rollback;
    out_minsky->n_acc              = res.n_acc;
    out_minsky->last_accepted_node = res.last_accepted_node;
    memcpy(out_minsky->acc_path, res.acc_path, sizeof(out_minsky->acc_path));
  }
  return 0;
}

#endif // LLB_INKLING_4L_SPEC_H
