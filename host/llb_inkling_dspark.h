// host/llb_inkling_dspark.h — Clean C23 On-GPU DSpark Speculative Decoding Engine
// (Block-8 Linear & W=4 Adaptive Tree-16) for Inkling 2 Mini (`inkling2_loop`).
//
// Zero cuBLAS, zero C++ STL, pure CUDA Driver API + lazy NVRTC compilation of
// embedded `host/llb_inkling_dspark.cuh` (cached at ~/.cache/eureka/nvrtc/).
// Exposes crisp C API: InkDsparkState, ink_dspark_init, ink_dspark_capture_tap,
// ink_dspark_ingest_taps, ink_dspark_draft_block8, ink_dspark_draft_tree16,
// ink_dspark_verify, ink_dspark_free.
#ifndef LLB_INKLING_DSPARK_H
#define LLB_INKLING_DSPARK_H

#include <cuda.h>
#include <nvrtc.h>
#include <math.h>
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
#define INK_DS_MKDIR(p) _mkdir(p)
#define INK_DS_GETPID() ((long)_getpid())
#else
#include <sys/stat.h>
#include <unistd.h>
#define INK_DS_MKDIR(p) mkdir((p), 0755)
#define INK_DS_GETPID() ((long)getpid())
#endif

#include "llb_inkling_fmt.h"

#define INK_DS_HIDDEN       2304
#define INK_DS_INTER        9216
#define INK_DS_HEADS        24
#define INK_DS_KV_HEADS     8
#define INK_DS_HEAD_DIM     128
#define INK_DS_QDIM         3072
#define INK_DS_KVDIM        1024
#define INK_DS_MARKOV_RANK  256
#define INK_DS_JOINT_DIM    5120
#define INK_DS_BLOCK        8
#define INK_DS_MAX_BEAM     4
#define INK_DS_POOL_CAP     64
#define INK_DS_MAX_TREE     16
#define INK_DS_MAX_DEPTH    8
#define INK_DS_Q8_1_BYTES   48
#define INK_DS_S1_CTAS      512
#define INK_DS_S1_CANDS     4096
#define INK_DS_SWA_RING     2048

#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"
#endif
static const char ink_dspark_cuh_src[] = {
#ifdef __CPPCHECK__
  0
#else
#embed "llb_inkling_dspark.cuh"
  , 0
#endif
};
#if defined(__clang__)
#pragma clang diagnostic pop
#endif

typedef struct {
  int   max_ctx;            // default 4096
  int   max_batch;          // default 128 (for tap ingestion during prefill)
  int   k_cand;             // default 256 (or 512)
  int   beam_w;             // default 4 (1..4)
  int   max_tree_nodes;     // default 16 (2..16)
  float adaptive_moe_ratio; // 0.0f = fixed max_tree_nodes; >0 = Sparse-MoE adaptive
  int   use_q4_backbone;    // -1 = auto (native Q8_ROW IMMA on SQ-20, Q4_G64 on S_K), 1 = force Q4_G64, 0 = force native
  int   use_cuda_graph;     // 1 = single zero-update CUDA Graph per mode
} InkDsparkConfig;

typedef struct {
  int32_t M;
  int32_t tok[INK_DS_MAX_TREE];
  int8_t  parent[INK_DS_MAX_TREE];
  uint8_t depth[INK_DS_MAX_TREE];
  uint8_t anc[INK_DS_MAX_TREE * INK_DS_MAX_DEPTH];
  int8_t  sconv_lag[INK_DS_MAX_TREE * 3];
} InkDsparkTree;

typedef struct {
  uint64_t k_ptr[INK_N_VISITS];
  uint64_t v_ptr[INK_N_VISITS];
  int32_t  cap[INK_N_VISITS];
  uint8_t  is_swa[INK_N_VISITS];
} InkDsparkCommitKvTable;

typedef struct {
  uint64_t ck[INK_N_VISITS];
  uint64_t cv[INK_N_VISITS];
  uint64_t ca[INK_N_VISITS];
  uint64_t cm[INK_N_VISITS];
} InkDsparkCommitSconvTable;

typedef struct {
  const InkDsparkCommitKvTable*    kv_tbl;       // optional: if non-NULL, commits KV across 48 visits
  const InkDsparkCommitSconvTable* sconv_tbl;    // optional: if non-NULL, commits ShortConv4 across 48 visits
  CUdeviceptr                      d_stage_k;    // [48, tree_cap, 1024] F32
  CUdeviceptr                      d_stage_v;    // [48, tree_cap, 1024] F32
  CUdeviceptr                      d_stage_sconv;// [48, tree_cap, 6656] F32
  int                              tree_cap;
} InkDsparkCommitTargets;

typedef struct {
  int32_t     n_acc;
  int32_t     next_anchor;
  int32_t     acc_path[INK_DS_MAX_TREE];
  int32_t     emitted[INK_DS_MAX_TREE];
  CUdeviceptr d_acc_path;
  CUdeviceptr d_emitted;
  CUdeviceptr d_n_acc;
  CUdeviceptr d_next_anchor;
} InkDsparkVerifyOut;

typedef struct {
  CUdeviceptr ptr;
  int         fmt;
  int         rows;
  int         cols;
} InkDsparkTensorDev;

typedef struct {
  CUdeviceptr q4;
  CUdeviceptr sc;
  int         rows;
  int         cols;
} InkDsparkQ4Mat;

typedef struct {
  // CUDA context/stream & NVRTC module
  CUcontext  ctx;
  CUstream   stream;
  CUmodule   mod;
  int        sm_maj;
  int        sm_min;
  int        ready;

  // Kernel function handles
  CUfunction fn_pack_q4_g64;
  CUfunction fn_pack_screen_q2_g128;
  CUfunction fn_pack_q8row;
  CUfunction fn_quant_q8_1;
  CUfunction fn_rms_norm_q8;
  CUfunction fn_embed_mask_rmsnorm_q8;
  CUfunction fn_splitk_res_rmsnorm_q8;
  CUfunction fn_splitk_final_norm_quant;
  CUfunction fn_mix_taps_q8;
  CUfunction fn_ctx_rope_kv_write;
  CUfunction fn_rmsnorm_rope_qk;
  CUfunction fn_block_attn;
  CUfunction fn_gemm_q4_imma;
  CUfunction fn_gemm_q4_gu_swiglu_q8_imma;
  CUfunction fn_gemm_q8_qkv_imma;
  CUfunction fn_gemm_q8_imma;
  CUfunction fn_gemm_q8_gu_swiglu_q8_imma;
  CUfunction fn_gemm_native_tc;
  CUfunction fn_swiglu;
  CUfunction fn_screen_q2_topk_s1;
  CUfunction fn_top_cand_s2;
  CUfunction fn_markov_preproj;
  CUfunction fn_markov_step_gru;
  CUfunction fn_markov_hidden_out_q8;
  CUfunction fn_fwht64_q8_1;
  CUfunction fn_score_cand_exact;
  CUfunction fn_top2_reduce;
  CUfunction fn_beam_init;
  CUfunction fn_beam_expand;
  CUfunction fn_beam_finalize_tree;
  CUfunction fn_verify_block8;
  CUfunction fn_verify_tree16;
  CUfunction fn_compact_taps;
  CUfunction fn_commit_kv_all48;
  CUfunction fn_commit_sconv_all48;
  CUfunction fn_snapshot_sconv_all48;
  CUfunction fn_block8_init;

  // Config & dimensions
  InkDsparkConfig cfg;
  InkDsparkMeta   meta_cfg;
  int             vocab_unpadded;
  int             vocab_padded;
  float           neg_log2_theta_div_hd;

  // External target tensors (non-owning device pointers)
  InkDsparkTensorDev t_embed;
  CUdeviceptr        d_embed_norm;
  InkDsparkTensorDev t_unembed;

  // Owned DSpark raw weight slab (when loaded directly from file; 0 if aliasing caller's sec1)
  CUdeviceptr        d_raw_slab;
  uint64_t           raw_slab_base_off;
  int                owns_raw_slab;

  // Resolved DSpark tensor pointers
  CUdeviceptr        d_fuse_weight;
  CUdeviceptr        d_mask_embed;
  CUdeviceptr        d_norm;
  CUdeviceptr        d_markov_dflare_norm;
  InkDsparkTensorDev t_markov_w1;
  InkDsparkTensorDev t_markov_rnn_proj_w;
  InkDsparkTensorDev t_markov_rnn_proj_exec;
  CUdeviceptr        d_rnn_proj_q8;
  CUdeviceptr        d_markov_rnn_proj_b;
  InkDsparkTensorDev t_markov_hidden_out_w;
  CUdeviceptr        d_markov_hidden_out_b;
  struct {
    CUdeviceptr        dflare_norm;
    CUdeviceptr        in_ln;
    CUdeviceptr        pa_ln;
    CUdeviceptr        q_norm;
    CUdeviceptr        k_norm;
    CUdeviceptr        k_norm_ctx;
    InkDsparkTensorDev q_proj, k_proj, v_proj, o_proj;
    InkDsparkTensorDev k_proj_ctx, v_proj_ctx;
    InkDsparkTensorDev gate_proj, up_proj, down_proj;
    // Compact Q4_G64 packed matrices (built once at init when use_q4_backbone != 0)
    InkDsparkQ4Mat     q4_qkv;
    InkDsparkQ4Mat     q4_o;
    InkDsparkQ4Mat     q4_gate;
    InkDsparkQ4Mat     q4_up;
    InkDsparkQ4Mat     q4_down;
    InkDsparkQ4Mat     q4_kv_ctx;
  } layers[3];

  // Compact 4-bit INT4 screening plane (Q4_G256: ~234 MB built once from target unembed)
  CUdeviceptr d_scr_q4;
  CUdeviceptr d_scr_sc;
  size_t      scr_bytes;
  size_t      q4_backbone_bytes;

  // DSpark 3-layer context KV cache (SWA-2048 ring, Global max_ctx, SWA-2048 ring) + f_rnn
  CUdeviceptr d_ctx_k[3];
  CUdeviceptr d_ctx_v[3];
  int         ctx_cap[3];
  CUdeviceptr d_f_rnn;

  // Captured / compacted target taps [4, max_batch, 2304]
  CUdeviceptr d_taps[4];
  CUdeviceptr d_taps_compact[4];

  // Working buffers for Block-8 / Tree-16 forward & Markov RNN
  CUdeviceptr d_cur, d_h, d_h_q8, d_q, d_k, d_v, d_attn_out, d_attn_q8;
  CUdeviceptr d_g, d_u, d_act, d_act_q8, d_splitk_buf;
  CUdeviceptr d_ctx_tmp, d_ctx_q8, d_kc_tmp, d_vc_tmp;
  CUdeviceptr d_h7_q8, d_h7_sc, d_s1_ids, d_s1_vals, d_cand_ids, d_cand_base;
  CUdeviceptr d_pre_i8, d_pre_sc, d_base_proj;
  CUdeviceptr d_rnn_state, d_rnn_state_next, d_rnn_lat;
  CUdeviceptr d_corr_f32, d_corr_q8, d_cand_scores;
  CUdeviceptr d_apos, d_anchor_id, d_draft_ids, d_top2_ids, d_top2_probs;
  CUdeviceptr d_beam_prev_tok, d_beam_logp, d_beam_node;
  CUdeviceptr d_pool_tok, d_pool_parent, d_pool_depth, d_pool_logp, d_pool_cnt;
  CUdeviceptr d_tree;
  CUdeviceptr d_acc_path, d_emitted, d_n_acc, d_next_anchor;
  CUdeviceptr d_commit_kv_tbl, d_commit_sconv_tbl;

  // Pinned host staging buffers (tiny: < 4 KB total!)
  int32_t*       h_meta_pin;    // [8]: anchor_tok, apos
  int32_t*       h_top2_ids;    // [14]
  float*         h_top2_probs;  // [14]
  int32_t*       h_draft_ids;   // [8]
  InkDsparkTree* h_tree;        // [1]
  int32_t*       h_verify_pin;  // [36]: n_acc, next_anchor, acc_path[16], emitted[16]

  // Zero-update CUDA Graphs
  CUgraphExec graph_block8;
  CUgraphExec graph_tree16;
  int         graph_tree_w;
  int         graph_tree_max_n;
  float       graph_tree_ratio;
} InkDsparkState;

static inline void ink_dspark_config_defaults(InkDsparkConfig* c) {
  memset(c, 0, sizeof *c);
  c->max_ctx = 4096;
  c->max_batch = 128;
  c->k_cand = 256;
  c->beam_w = 4;
  c->max_tree_nodes = 16;
  c->adaptive_moe_ratio = 0.0f;
  c->use_q4_backbone = -1;
  c->use_cuda_graph = 1;
}

static inline uint64_t ink_ds_fnv64(const char* s, size_t n) {
  uint64_t h = 14695981039346656037ull;
  for (size_t i = 0; i < n; i++) h = (h ^ (uint8_t)s[i]) * 1099511628211ull;
  return h;
}

static inline void ink_ds_mkdirs(const char* dir) {
  char tmp[4096];
  size_t n = strlen(dir);
  if (n == 0 || n >= sizeof tmp) return;
  memcpy(tmp, dir, n + 1);
  for (size_t k = 1; k < n; k++) {
    if (tmp[k] == '/' || tmp[k] == '\\') {
      if (k == 2 && tmp[1] == ':') continue;
      char sep = tmp[k];
      tmp[k] = 0;
      (void)INK_DS_MKDIR(tmp);
      tmp[k] = sep;
    }
  }
  (void)INK_DS_MKDIR(tmp);
}

static inline CUdeviceptr ink_ds_dalloc(size_t n) {
  CUdeviceptr p = 0;
  if (n == 0) n = 16;
  if (cuMemAlloc(&p, n) != CUDA_SUCCESS) return 0;
  (void)cuMemsetD8(p, 0, n);
  return p;
}

static inline void ink_ds_dfree(CUdeviceptr* p) {
  if (p && *p) {
    (void)cuMemFree(*p);
    *p = 0;
  }
}

static inline void ink_ds_hfree(void** p) {
  if (p && *p) {
    (void)cuMemFreeHost(*p);
    *p = NULL;
  }
}

static inline int ink_ds_compile_module(InkDsparkState* ds, char* err, size_t err_cap) {
  CUdevice dev = 0;
  if (cuCtxGetDevice(&dev) != CUDA_SUCCESS) {
    if (cuDeviceGet(&dev, 0) != CUDA_SUCCESS) {
      snprintf(err, err_cap, "dspark: cuDeviceGet failed");
      return -1;
    }
  }
  int maj = 0, min = 0;
  (void)cuDeviceGetAttribute(&maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
  (void)cuDeviceGetAttribute(&min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
  ds->sm_maj = maj;
  ds->sm_min = min;

  size_t src_len = sizeof(ink_dspark_cuh_src) - 1;
  uint64_t h = ink_ds_fnv64(ink_dspark_cuh_src, src_len);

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
    ink_ds_mkdirs(cache_dir);
    snprintf(cache_path, sizeof cache_path, "%s/inkling-dspark-%016llx-sm%d%d.gpu",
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
            if (key == h && cuModuleLoadData(&ds->mod, cbuf + 8) == CUDA_SUCCESS) {
              free(cbuf);
              fclose(cfp);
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
    if (nvrtcCreateProgram(&prog, ink_dspark_cuh_src, "llb_inkling_dspark.cuh", 0, NULL, NULL) != NVRTC_SUCCESS) {
      snprintf(err, err_cap, "dspark: nvrtcCreateProgram failed");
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
      if (log) {
        nvrtcGetProgramLog(prog, log);
        fprintf(stderr, "inkling-dspark NVRTC log:\n%s\n", log);
        free(log);
      }
      nvrtcDestroyProgram(&prog);
      snprintf(err, err_cap, "dspark: NVRTC compile failed for sm_%d%d", maj, min);
      return -1;
    }
    size_t bin_sz = 0;
    int use_cubin = (nvrtcGetCUBINSize(prog, &bin_sz) == NVRTC_SUCCESS && bin_sz > 0);
    if (!use_cubin) nvrtcGetPTXSize(prog, &bin_sz);
    char* bin = (char*)malloc(bin_sz + 1);
    if (!bin) {
      nvrtcDestroyProgram(&prog);
      snprintf(err, err_cap, "dspark: OOM for NVRTC binary");
      return -1;
    }
    if (use_cubin) nvrtcGetCUBIN(prog, bin);
    else nvrtcGetPTX(prog, bin);
    bin[bin_sz] = 0;
    nvrtcDestroyProgram(&prog);

    if (cuModuleLoadData(&ds->mod, bin) != CUDA_SUCCESS) {
      free(bin);
      snprintf(err, err_cap, "dspark: cuModuleLoadData failed");
      return -1;
    }
    if (cache_path[0]) {
      char tmp_p[4128];
      snprintf(tmp_p, sizeof tmp_p, "%s.tmp.%ld", cache_path, INK_DS_GETPID());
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
      { &ds->fn_pack_q4_g64,             "ds_pack_q4_g64" },
      { &ds->fn_pack_screen_q2_g128,     "ds_pack_screen_q2_g128" },
      { &ds->fn_pack_q8row,              "ds_pack_q8row" },
      { &ds->fn_quant_q8_1,              "ds_quant_q8_1" },
      { &ds->fn_rms_norm_q8,             "ds_rms_norm_q8" },
      { &ds->fn_embed_mask_rmsnorm_q8,   "ds_embed_mask_rmsnorm_q8" },
      { &ds->fn_splitk_res_rmsnorm_q8,   "ds_splitk_res_rmsnorm_q8" },
      { &ds->fn_splitk_final_norm_quant, "ds_splitk_final_norm_quant" },
      { &ds->fn_mix_taps_q8,             "ds_mix_taps_q8" },
      { &ds->fn_ctx_rope_kv_write,       "ds_ctx_rope_kv_write" },
      { &ds->fn_rmsnorm_rope_qk,         "ds_rmsnorm_rope_qk" },
      { &ds->fn_block_attn,              "ds_block_attn" },
      { &ds->fn_gemm_q4_imma,            "ds_gemm_q4_imma" },
      { &ds->fn_gemm_q4_gu_swiglu_q8_imma,"ds_gemm_q4_gu_swiglu_q8_imma" },
      { &ds->fn_gemm_q8_qkv_imma,        "ds_gemm_q8_qkv_imma" },
      { &ds->fn_gemm_q8_imma,            "ds_gemm_q8_imma" },
      { &ds->fn_gemm_q8_gu_swiglu_q8_imma,"ds_gemm_q8_gu_swiglu_q8_imma" },
      { &ds->fn_gemm_native_tc,          "ds_gemm_native_tc" },
      { &ds->fn_swiglu,                  "ds_swiglu" },
      { &ds->fn_screen_q2_topk_s1,       "ds_screen_q2_topk_s1" },
      { &ds->fn_top_cand_s2,             "ds_top_cand_s2" },
      { &ds->fn_markov_preproj,          "ds_markov_preproj" },
      { &ds->fn_markov_step_gru,         "ds_markov_step_gru" },
      { &ds->fn_markov_hidden_out_q8,    "ds_markov_hidden_out_q8" },
      { &ds->fn_fwht64_q8_1,             "ds_fwht64_q8_1" },
      { &ds->fn_score_cand_exact,        "ds_score_cand_exact" },
      { &ds->fn_top2_reduce,             "ds_top2_reduce" },
      { &ds->fn_beam_init,               "ds_beam_init" },
      { &ds->fn_beam_expand,             "ds_beam_expand" },
      { &ds->fn_beam_finalize_tree,      "ds_beam_finalize_tree" },
      { &ds->fn_verify_block8,           "ds_verify_block8" },
      { &ds->fn_verify_tree16,           "ds_verify_tree16" },
      { &ds->fn_compact_taps,            "ds_compact_taps" },
      { &ds->fn_commit_kv_all48,         "ds_commit_kv_all48" },
      { &ds->fn_commit_sconv_all48,      "ds_commit_sconv_all48" },
      { &ds->fn_snapshot_sconv_all48,    "ds_snapshot_sconv_all48" },
      { &ds->fn_block8_init,             "ds_block8_init" },
    };
    for (size_t i = 0; i < sizeof(syms) / sizeof(syms[0]); i++) {
      if (cuModuleGetFunction(syms[i].fn, ds->mod, syms[i].name) != CUDA_SUCCESS) {
        snprintf(err, err_cap, "dspark: missing kernel %s", syms[i].name);
        return -1;
      }
    }
  }
  return 0;
}

static inline void ink_dspark_free(InkDsparkState* ds) {
  if (!ds) return;
  if (ds->stream) (void)cuStreamSynchronize(ds->stream);
  if (ds->graph_block8) { (void)cuGraphExecDestroy(ds->graph_block8); ds->graph_block8 = NULL; }
  if (ds->graph_tree16) { (void)cuGraphExecDestroy(ds->graph_tree16); ds->graph_tree16 = NULL; }
  if (ds->owns_raw_slab) ink_ds_dfree(&ds->d_raw_slab);
  for (int il = 0; il < 3; il++) {
    ink_ds_dfree(&ds->layers[il].q4_qkv.q4);    ink_ds_dfree(&ds->layers[il].q4_qkv.sc);
    ink_ds_dfree(&ds->layers[il].q4_o.q4);      ink_ds_dfree(&ds->layers[il].q4_o.sc);
    ink_ds_dfree(&ds->layers[il].q4_gate.q4);   ink_ds_dfree(&ds->layers[il].q4_gate.sc);
    ink_ds_dfree(&ds->layers[il].q4_up.q4);     ink_ds_dfree(&ds->layers[il].q4_up.sc);
    ink_ds_dfree(&ds->layers[il].q4_down.q4);   ink_ds_dfree(&ds->layers[il].q4_down.sc);
    ink_ds_dfree(&ds->layers[il].q4_kv_ctx.q4); ink_ds_dfree(&ds->layers[il].q4_kv_ctx.sc);
    ink_ds_dfree(&ds->d_ctx_k[il]);
    ink_ds_dfree(&ds->d_ctx_v[il]);
  }
  for (int t = 0; t < 4; t++) {
    ink_ds_dfree(&ds->d_taps[t]);
    ink_ds_dfree(&ds->d_taps_compact[t]);
  }
  CUdeviceptr* ptrs[] = {
    &ds->d_scr_q4, &ds->d_scr_sc, &ds->d_rnn_proj_q8, &ds->d_f_rnn,
    &ds->d_cur, &ds->d_h, &ds->d_h_q8, &ds->d_q, &ds->d_k, &ds->d_v, &ds->d_attn_out, &ds->d_attn_q8,
    &ds->d_g, &ds->d_u, &ds->d_act, &ds->d_act_q8, &ds->d_splitk_buf,
    &ds->d_ctx_tmp, &ds->d_ctx_q8, &ds->d_kc_tmp, &ds->d_vc_tmp,
    &ds->d_h7_q8, &ds->d_h7_sc, &ds->d_s1_ids, &ds->d_s1_vals, &ds->d_cand_ids, &ds->d_cand_base,
    &ds->d_pre_i8, &ds->d_pre_sc, &ds->d_base_proj,
    &ds->d_rnn_state, &ds->d_rnn_state_next, &ds->d_rnn_lat,
    &ds->d_corr_f32, &ds->d_corr_q8, &ds->d_cand_scores,
    &ds->d_apos, &ds->d_anchor_id, &ds->d_draft_ids, &ds->d_top2_ids, &ds->d_top2_probs,
    &ds->d_beam_prev_tok, &ds->d_beam_logp, &ds->d_beam_node,
    &ds->d_pool_tok, &ds->d_pool_parent, &ds->d_pool_depth, &ds->d_pool_logp, &ds->d_pool_cnt,
    &ds->d_tree, &ds->d_acc_path, &ds->d_emitted, &ds->d_n_acc, &ds->d_next_anchor,
    &ds->d_commit_kv_tbl, &ds->d_commit_sconv_tbl
  };
  for (size_t i = 0; i < sizeof(ptrs) / sizeof(ptrs[0]); i++) ink_ds_dfree(ptrs[i]);
  ink_ds_hfree((void**)&ds->h_meta_pin);
  ink_ds_hfree((void**)&ds->h_top2_ids);
  ink_ds_hfree((void**)&ds->h_top2_probs);
  ink_ds_hfree((void**)&ds->h_draft_ids);
  ink_ds_hfree((void**)&ds->h_tree);
  ink_ds_hfree((void**)&ds->h_verify_pin);
  if (ds->mod) { (void)cuModuleUnload(ds->mod); ds->mod = NULL; }
  ds->ready = 0;
}

static inline int ink_ds_pack_q4_part(
    InkDsparkState* ds, const InkDsparkTensorDev* src, InkDsparkQ4Mat* dst, int dst_row_off) {
  int N = src->rows, K = src->cols, fmt = src->fmt, ntot = src->rows;
  void* args[] = { (void*)&src->ptr, &fmt, &ntot, &N, &K, &dst->q4, &dst->sc, &dst_row_off };
  return cuLaunchKernel(ds->fn_pack_q4_g64, (unsigned)((N + 3) / 4), 1, 1, 128, 1, 1, 0, ds->stream, args, NULL) == CUDA_SUCCESS ? 0 : -1;
}

static inline int ink_ds_alloc_q4_mat(InkDsparkState* ds, InkDsparkQ4Mat* mat, int rows, int cols) {
  size_t qb = (size_t)rows * (size_t)(cols / 2);
  size_t sb = (size_t)rows * (size_t)(cols / 64) * 2;
  mat->q4 = ink_ds_dalloc(qb);
  mat->sc = ink_ds_dalloc(sb);
  mat->rows = rows;
  mat->cols = cols;
  ds->q4_backbone_bytes += qb + sb;
  return (mat->q4 && mat->sc) ? 0 : -1;
}

static inline InkDsparkTensorDev ink_ds_bind_t(const InkModelMeta* meta, int idx, CUdeviceptr slab, uint64_t base_off) {
  InkDsparkTensorDev td = {0, 0, 0, 0};
  if (idx >= 0 && idx < meta->n_dspark) {
    const InkTensor* t = &meta->dspark[idx];
    td.ptr  = slab + (CUdeviceptr)(t->off - base_off);
    td.fmt  = t->fmt;
    td.rows = (int)t->rows;
    td.cols = (int)t->cols;
  }
  return td;
}

// Initialize DSpark engine: if d_sec1_base != 0, aliases caller's Section-1 GPU buffer (zero extra disk read!);
// otherwise reads only the ~227 MB DSpark slice directly from meta->fp into VRAM!
static inline int ink_dspark_init_ex(
    InkDsparkState* ds, const InkModelMeta* meta,
    CUcontext ctx, CUstream stream,
    CUdeviceptr d_sec1_base,
    CUdeviceptr d_embed, int embed_fmt, int embed_rows, CUdeviceptr d_embed_norm,
    CUdeviceptr d_unembed, int unembed_fmt, int unembed_rows,
    const InkDsparkConfig* cfg_in, char* err, size_t err_cap) {
  memset(ds, 0, sizeof *ds);
  if (!meta || !meta->has_dspark || !meta->dspark_cfg.complete) {
    snprintf(err, err_cap, "dspark: model metadata lacks complete DSpark tensors");
    return -1;
  }
  if (!d_embed || !d_embed_norm || !d_unembed) {
    snprintf(err, err_cap, "dspark: target embed/unembed pointers required");
    return -1;
  }
  ds->ctx = ctx;
  ds->stream = stream;
  if (cfg_in) ds->cfg = *cfg_in;
  else ink_dspark_config_defaults(&ds->cfg);
  if (ds->cfg.max_ctx < 64) ds->cfg.max_ctx = 4096;
  if (ds->cfg.max_batch < 16) ds->cfg.max_batch = 128;
  if (ds->cfg.k_cand < 16) ds->cfg.k_cand = 256;
  if (ds->cfg.k_cand > INK_DS_S1_CANDS) ds->cfg.k_cand = INK_DS_S1_CANDS;
  if (ds->cfg.beam_w < 1) ds->cfg.beam_w = 1;
  if (ds->cfg.beam_w > INK_DS_MAX_BEAM) ds->cfg.beam_w = INK_DS_MAX_BEAM;
  if (ds->cfg.max_tree_nodes < 2) ds->cfg.max_tree_nodes = 2;
  if (ds->cfg.max_tree_nodes > INK_DS_MAX_TREE) ds->cfg.max_tree_nodes = INK_DS_MAX_TREE;

  ds->meta_cfg = meta->dspark_cfg;
  ds->vocab_unpadded = meta->cfg.vocab_unpadded;
  ds->vocab_padded   = meta->cfg.vocab_padded;
  if (ds->cfg.k_cand > ds->vocab_unpadded) ds->cfg.k_cand = ds->vocab_unpadded;
  ds->neg_log2_theta_div_hd = -log2f(ds->meta_cfg.rope_theta) / (float)INK_DS_HEAD_DIM;

  ds->t_embed = (InkDsparkTensorDev){ d_embed, embed_fmt, embed_rows, INK_DS_HIDDEN };
  ds->d_embed_norm = d_embed_norm;
  ds->t_unembed = (InkDsparkTensorDev){ d_unembed, unembed_fmt, unembed_rows, INK_DS_HIDDEN };

  if (ink_ds_compile_module(ds, err, err_cap) != 0) {
    ink_dspark_free(ds);
    return -1;
  }

  // 1. Bind or load DSpark tensors from Section 1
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
      snprintf(err, err_cap, "dspark: invalid DSpark byte span in Section 1");
      ink_dspark_free(ds);
      return -1;
    }
    size_t span = (size_t)(hi - lo);
    ds->d_raw_slab = ink_ds_dalloc(span);
    ds->raw_slab_base_off = lo;
    ds->owns_raw_slab = 1;
    if (!ds->d_raw_slab) {
      snprintf(err, err_cap, "dspark: OOM allocating raw weight slab (%zu B)", span);
      ink_dspark_free(ds);
      return -1;
    }
    const size_t CH = 32ull << 20;
    uint8_t* hbuf = (uint8_t*)malloc(span < CH ? span : CH);
    if (!hbuf) {
      snprintf(err, err_cap, "dspark: OOM for host read buffer");
      ink_dspark_free(ds);
      return -1;
    }
    size_t done = 0;
    while (done < span) {
      size_t want = (span - done < CH) ? (span - done) : CH;
      if (ink_read_at(meta, meta->sections[1].file_offset + lo + done, hbuf, want) != 0
        || cuMemcpyHtoD(ds->d_raw_slab + (CUdeviceptr)done, hbuf, want) != CUDA_SUCCESS) {
        free(hbuf);
        snprintf(err, err_cap, "dspark: failed reading/uploading DSpark weights");
        ink_dspark_free(ds);
        return -1;
      }
      done += want;
    }
    free(hbuf);
  }

  const InkDsparkMeta* dm = &meta->dspark_cfg;
  CUdeviceptr slab = ds->d_raw_slab;
  uint64_t boff = ds->raw_slab_base_off;
  ds->d_fuse_weight        = ink_ds_bind_t(meta, dm->idx_fuse_weight, slab, boff).ptr;
  ds->d_mask_embed         = ink_ds_bind_t(meta, dm->idx_mask_embed, slab, boff).ptr;
  ds->d_norm               = ink_ds_bind_t(meta, dm->idx_norm, slab, boff).ptr;
  ds->d_markov_dflare_norm = ink_ds_bind_t(meta, dm->idx_markov_dflare_norm, slab, boff).ptr;
  ds->t_markov_w1          = ink_ds_bind_t(meta, dm->idx_markov_w1, slab, boff);
  ds->t_markov_rnn_proj_w  = ink_ds_bind_t(meta, dm->idx_markov_rnn_proj_w, slab, boff);
  ds->d_markov_rnn_proj_b  = ink_ds_bind_t(meta, dm->idx_markov_rnn_proj_b, slab, boff).ptr;
  ds->t_markov_hidden_out_w= ink_ds_bind_t(meta, dm->idx_markov_hidden_out_w, slab, boff);
  ds->d_markov_hidden_out_b= ink_ds_bind_t(meta, dm->idx_markov_hidden_out_b, slab, boff).ptr;
  for (int il = 0; il < 3; il++) {
    ds->layers[il].dflare_norm = ink_ds_bind_t(meta, dm->layer[il].dflare_norm, slab, boff).ptr;
    ds->layers[il].in_ln       = ink_ds_bind_t(meta, dm->layer[il].in_ln, slab, boff).ptr;
    ds->layers[il].pa_ln       = ink_ds_bind_t(meta, dm->layer[il].pa_ln, slab, boff).ptr;
    ds->layers[il].q_norm      = ink_ds_bind_t(meta, dm->layer[il].q_norm, slab, boff).ptr;
    ds->layers[il].k_norm      = ink_ds_bind_t(meta, dm->layer[il].k_norm, slab, boff).ptr;
    ds->layers[il].k_norm_ctx  = ink_ds_bind_t(meta, dm->layer[il].k_norm_ctx, slab, boff).ptr;
    ds->layers[il].q_proj      = ink_ds_bind_t(meta, dm->layer[il].q_proj, slab, boff);
    ds->layers[il].k_proj      = ink_ds_bind_t(meta, dm->layer[il].k_proj, slab, boff);
    ds->layers[il].v_proj      = ink_ds_bind_t(meta, dm->layer[il].v_proj, slab, boff);
    ds->layers[il].o_proj      = ink_ds_bind_t(meta, dm->layer[il].o_proj, slab, boff);
    ds->layers[il].k_proj_ctx  = ink_ds_bind_t(meta, dm->layer[il].k_proj_ctx, slab, boff);
    ds->layers[il].v_proj_ctx  = ink_ds_bind_t(meta, dm->layer[il].v_proj_ctx, slab, boff);
    ds->layers[il].gate_proj   = ink_ds_bind_t(meta, dm->layer[il].gate_proj, slab, boff);
    ds->layers[il].up_proj     = ink_ds_bind_t(meta, dm->layer[il].up_proj, slab, boff);
    ds->layers[il].down_proj   = ink_ds_bind_t(meta, dm->layer[il].down_proj, slab, boff);
  }

  // 2. Build compact RMS Lloyd-Max 2-bit screening plane (Q2_G128: ~117.14 MiB, 2x faster & -106 MiB VRAM!)
  {
    int V = ds->vocab_unpadded;
    size_t q2_b = (size_t)V * (INK_DS_HIDDEN / 4);
    size_t sc_b = (size_t)V * 18 * 2;
    ds->d_scr_q4 = ink_ds_dalloc(q2_b);
    ds->d_scr_sc = ink_ds_dalloc(sc_b);
    ds->scr_bytes = q2_b + sc_b;
    if (!ds->d_scr_q4 || !ds->d_scr_sc) {
      snprintf(err, err_cap, "dspark: OOM allocating 2-bit screening plane (%zu B)", ds->scr_bytes);
      ink_dspark_free(ds);
      return -1;
    }
    int ufmt = ds->t_unembed.fmt, urows = ds->t_unembed.rows;
    void* ascr[] = { (void*)&ds->t_unembed.ptr, &ufmt, &urows, &V, &ds->d_scr_q4, &ds->d_scr_sc };
    if (cuLaunchKernel(ds->fn_pack_screen_q2_g128, (unsigned)((V + 3) / 4), 1, 1, 128, 1, 1, 0, ds->stream, ascr, NULL) != CUDA_SUCCESS) {
      snprintf(err, err_cap, "dspark: failed building 2-bit screening plane");
      ink_dspark_free(ds);
      return -1;
    }
  }

  // 2b. Ensure Markov rnn_proj.weight [768, 5120] is compact Q8_ROW (~3.93 MB) so it stays 100% L2-resident on SQ-20 too!
  ds->t_markov_rnn_proj_exec = ds->t_markov_rnn_proj_w;
  if (ds->t_markov_rnn_proj_w.fmt != INK_F_Q8ROW) {
    int rp_n = 3 * INK_DS_MARKOV_RANK, rp_k = INK_DS_JOINT_DIM, rp_f = ds->t_markov_rnn_proj_w.fmt;
    size_t q8_b = (size_t)rp_n * 4 + (size_t)rp_n * (size_t)rp_k;
    ds->d_rnn_proj_q8 = ink_ds_dalloc(q8_b);
    if (!ds->d_rnn_proj_q8) {
      snprintf(err, err_cap, "dspark: OOM packing Markov rnn_proj Q8_ROW (%zu B)", q8_b);
      ink_dspark_free(ds);
      return -1;
    }
    void* arp[] = { &ds->t_markov_rnn_proj_w.ptr, &rp_f, &rp_n, &rp_k, &ds->d_rnn_proj_q8 };
    if (cuLaunchKernel(ds->fn_pack_q8row, (unsigned)((rp_n + 3) / 4), 1, 1, 128, 1, 1, 0, ds->stream, arp, NULL) != CUDA_SUCCESS) {
      snprintf(err, err_cap, "dspark: failed packing Markov rnn_proj Q8_ROW");
      ink_dspark_free(ds);
      return -1;
    }
    ds->t_markov_rnn_proj_exec = (InkDsparkTensorDev){ ds->d_rnn_proj_q8, INK_F_Q8ROW, rp_n, rp_k };
  }

  // Resolve AUTO backbone mode: native Q8_ROW IMMA (0 MiB extra, peak alpha!) when layers are Q8_ROW, else Q4_G64 IMMA!
  if (ds->cfg.use_q4_backbone < 0) {
    ds->cfg.use_q4_backbone = (ds->layers[0].q_proj.fmt == INK_F_Q8ROW) ? 0 : 1;
  }

  // 3. Optionally pack 3 DSpark layers into compact fused Q4_G64 IMMA weights (~132 MiB total!)
  if (ds->cfg.use_q4_backbone) {
    for (int il = 0; il < 3; il++) {
      if (ink_ds_alloc_q4_mat(ds, &ds->layers[il].q4_qkv, INK_DS_QDIM + 2 * INK_DS_KVDIM, INK_DS_HIDDEN) != 0
        || ink_ds_alloc_q4_mat(ds, &ds->layers[il].q4_o, INK_DS_HIDDEN, INK_DS_QDIM) != 0
        || ink_ds_alloc_q4_mat(ds, &ds->layers[il].q4_gate, INK_DS_INTER, INK_DS_HIDDEN) != 0
        || ink_ds_alloc_q4_mat(ds, &ds->layers[il].q4_up, INK_DS_INTER, INK_DS_HIDDEN) != 0
        || ink_ds_alloc_q4_mat(ds, &ds->layers[il].q4_down, INK_DS_HIDDEN, INK_DS_INTER) != 0
        || ink_ds_alloc_q4_mat(ds, &ds->layers[il].q4_kv_ctx, 2 * INK_DS_KVDIM, INK_DS_HIDDEN) != 0) {
        snprintf(err, err_cap, "dspark: OOM packing Q4_G64 layer %d", il);
        ink_dspark_free(ds);
        return -1;
      }
      if (ink_ds_pack_q4_part(ds, &ds->layers[il].q_proj, &ds->layers[il].q4_qkv, 0) != 0
        || ink_ds_pack_q4_part(ds, &ds->layers[il].k_proj, &ds->layers[il].q4_qkv, INK_DS_QDIM) != 0
        || ink_ds_pack_q4_part(ds, &ds->layers[il].v_proj, &ds->layers[il].q4_qkv, INK_DS_QDIM + INK_DS_KVDIM) != 0
        || ink_ds_pack_q4_part(ds, &ds->layers[il].o_proj, &ds->layers[il].q4_o, 0) != 0
        || ink_ds_pack_q4_part(ds, &ds->layers[il].gate_proj, &ds->layers[il].q4_gate, 0) != 0
        || ink_ds_pack_q4_part(ds, &ds->layers[il].up_proj, &ds->layers[il].q4_up, 0) != 0
        || ink_ds_pack_q4_part(ds, &ds->layers[il].down_proj, &ds->layers[il].q4_down, 0) != 0
        || ink_ds_pack_q4_part(ds, &ds->layers[il].k_proj_ctx, &ds->layers[il].q4_kv_ctx, 0) != 0
        || ink_ds_pack_q4_part(ds, &ds->layers[il].v_proj_ctx, &ds->layers[il].q4_kv_ctx, INK_DS_KVDIM) != 0) {
        snprintf(err, err_cap, "dspark: failed packing Q4_G64 weights for layer %d", il);
        ink_dspark_free(ds);
        return -1;
      }
    }
  }

  // 4. Allocate 3-layer context KV cache (SWA-2048 ring, Global max_ctx, SWA-2048 ring) + f_rnn + workspaces
  for (int il = 0; il < 3; il++) {
    ds->ctx_cap[il] = ds->meta_cfg.is_swa[il] ? INK_DS_SWA_RING : ds->cfg.max_ctx;
    ds->d_ctx_k[il] = ink_ds_dalloc((size_t)ds->ctx_cap[il] * INK_DS_KVDIM * 2);
    ds->d_ctx_v[il] = ink_ds_dalloc((size_t)ds->ctx_cap[il] * INK_DS_KVDIM * 2);
    if (!ds->d_ctx_k[il] || !ds->d_ctx_v[il]) {
      snprintf(err, err_cap, "dspark: OOM allocating context KV layer %d", il);
      ink_dspark_free(ds);
      return -1;
    }
  }
  ds->d_f_rnn = ink_ds_dalloc((size_t)ds->cfg.max_ctx * INK_DS_HIDDEN * 4);
  for (int t = 0; t < 4; t++) {
    ds->d_taps[t]         = ink_ds_dalloc((size_t)ds->cfg.max_batch * INK_DS_HIDDEN * 4);
    ds->d_taps_compact[t] = ink_ds_dalloc((size_t)INK_DS_MAX_TREE * INK_DS_HIDDEN * 4);
  }

  const int B = INK_DS_BLOCK;
  const int MB = ds->cfg.max_batch;
  const int KC = ds->cfg.k_cand;
  ds->d_cur          = ink_ds_dalloc((size_t)B * INK_DS_HIDDEN * 4);
  ds->d_h            = ink_ds_dalloc((size_t)B * INK_DS_HIDDEN * 4);
  ds->d_h_q8         = ink_ds_dalloc((size_t)B * (INK_DS_HIDDEN / 32) * INK_DS_Q8_1_BYTES);
  ds->d_q            = ink_ds_dalloc((size_t)B * INK_DS_QDIM * 4);
  ds->d_k            = ink_ds_dalloc((size_t)B * INK_DS_KVDIM * 4);
  ds->d_v            = ink_ds_dalloc((size_t)B * INK_DS_KVDIM * 4);
  ds->d_attn_out     = ink_ds_dalloc((size_t)B * INK_DS_QDIM * 4);
  ds->d_attn_q8      = ink_ds_dalloc((size_t)B * (INK_DS_QDIM / 32) * INK_DS_Q8_1_BYTES);
  ds->d_g            = ink_ds_dalloc((size_t)B * INK_DS_INTER * 4);
  ds->d_u            = ink_ds_dalloc((size_t)B * INK_DS_INTER * 4);
  ds->d_act          = ink_ds_dalloc((size_t)B * INK_DS_INTER * 4);
  ds->d_act_q8       = ink_ds_dalloc((size_t)B * (INK_DS_INTER / 32) * INK_DS_Q8_1_BYTES);
  ds->d_splitk_buf   = ink_ds_dalloc(6ull * (size_t)B * INK_DS_HIDDEN * 4);
  ds->d_ctx_tmp      = ink_ds_dalloc((size_t)MB * INK_DS_HIDDEN * 4);
  ds->d_ctx_q8       = ink_ds_dalloc((size_t)MB * (INK_DS_HIDDEN / 32) * INK_DS_Q8_1_BYTES);
  ds->d_kc_tmp       = ink_ds_dalloc((size_t)MB * INK_DS_KVDIM * 4);
  ds->d_vc_tmp       = ink_ds_dalloc((size_t)MB * INK_DS_KVDIM * 4);
  ds->d_h7_q8        = ink_ds_dalloc(9ull * 8 * 8 * 4 * 8);
  ds->d_h7_sc        = ink_ds_dalloc(8ull * 18 * 4);
  ds->d_s1_ids       = ink_ds_dalloc(7ull * INK_DS_S1_CANDS * 4);
  ds->d_s1_vals      = ink_ds_dalloc(7ull * INK_DS_S1_CANDS * 4);
  ds->d_cand_ids     = ink_ds_dalloc(7ull * (size_t)KC * 4);
  ds->d_cand_base    = ink_ds_dalloc(7ull * (size_t)KC * 4);
  ds->d_pre_i8       = ink_ds_dalloc(8ull * INK_DS_HIDDEN);
  ds->d_pre_sc       = ink_ds_dalloc(8ull * 4);
  ds->d_base_proj    = ink_ds_dalloc(7ull * 3 * INK_DS_MARKOV_RANK * 4);
  ds->d_rnn_state    = ink_ds_dalloc((size_t)INK_DS_MAX_BEAM * INK_DS_MARKOV_RANK * 4);
  ds->d_rnn_state_next=ink_ds_dalloc((size_t)INK_DS_MAX_BEAM * INK_DS_MARKOV_RANK * 4);
  ds->d_rnn_lat      = ink_ds_dalloc((size_t)INK_DS_MAX_BEAM * INK_DS_MARKOV_RANK * 4);
  ds->d_corr_f32     = ink_ds_dalloc((size_t)INK_DS_MAX_BEAM * INK_DS_HIDDEN * 4);
  ds->d_corr_q8      = ink_ds_dalloc((size_t)INK_DS_MAX_BEAM * (INK_DS_HIDDEN / 32) * INK_DS_Q8_1_BYTES);
  ds->d_cand_scores  = ink_ds_dalloc((size_t)INK_DS_MAX_BEAM * (size_t)KC * 4);
  ds->d_apos         = ink_ds_dalloc(4);
  ds->d_anchor_id    = ink_ds_dalloc(4);
  ds->d_draft_ids    = ink_ds_dalloc(16 * 4);
  ds->d_top2_ids     = ink_ds_dalloc(14 * 4);
  ds->d_top2_probs   = ink_ds_dalloc(14 * 4);
  ds->d_beam_prev_tok= ink_ds_dalloc((size_t)INK_DS_MAX_BEAM * 4);
  ds->d_beam_logp    = ink_ds_dalloc((size_t)INK_DS_MAX_BEAM * 4);
  ds->d_beam_node    = ink_ds_dalloc((size_t)INK_DS_MAX_BEAM * 4);
  ds->d_pool_tok     = ink_ds_dalloc((size_t)INK_DS_POOL_CAP * 4);
  ds->d_pool_parent  = ink_ds_dalloc((size_t)INK_DS_POOL_CAP);
  ds->d_pool_depth   = ink_ds_dalloc((size_t)INK_DS_POOL_CAP);
  ds->d_pool_logp    = ink_ds_dalloc((size_t)INK_DS_POOL_CAP * 4);
  ds->d_pool_cnt     = ink_ds_dalloc(4);
  ds->d_tree         = ink_ds_dalloc(sizeof(InkDsparkTree));
  ds->d_acc_path     = ink_ds_dalloc((size_t)INK_DS_MAX_TREE * 4);
  ds->d_emitted      = ink_ds_dalloc((size_t)INK_DS_MAX_TREE * 4);
  ds->d_n_acc        = ink_ds_dalloc(4);
  ds->d_next_anchor  = ink_ds_dalloc(4);
  ds->d_commit_kv_tbl   = ink_ds_dalloc(sizeof(InkDsparkCommitKvTable));
  ds->d_commit_sconv_tbl= ink_ds_dalloc(sizeof(InkDsparkCommitSconvTable));

  // Airtight OOM teardown (#160 QA advisory): verify EVERY single allocated device pointer cleanly!
  {
    const CUdeviceptr req_ptrs[] = {
      ds->d_f_rnn,
      ds->d_taps[0], ds->d_taps[1], ds->d_taps[2], ds->d_taps[3],
      ds->d_taps_compact[0], ds->d_taps_compact[1], ds->d_taps_compact[2], ds->d_taps_compact[3],
      ds->d_cur, ds->d_h, ds->d_h_q8, ds->d_q, ds->d_k, ds->d_v, ds->d_attn_out, ds->d_attn_q8,
      ds->d_g, ds->d_u, ds->d_act, ds->d_act_q8, ds->d_splitk_buf,
      ds->d_ctx_tmp, ds->d_ctx_q8, ds->d_kc_tmp, ds->d_vc_tmp,
      ds->d_h7_q8, ds->d_h7_sc, ds->d_s1_ids, ds->d_s1_vals, ds->d_cand_ids, ds->d_cand_base,
      ds->d_pre_i8, ds->d_pre_sc, ds->d_base_proj,
      ds->d_rnn_state, ds->d_rnn_state_next, ds->d_rnn_lat,
      ds->d_corr_f32, ds->d_corr_q8, ds->d_cand_scores,
      ds->d_apos, ds->d_anchor_id, ds->d_draft_ids, ds->d_top2_ids, ds->d_top2_probs,
      ds->d_beam_prev_tok, ds->d_beam_logp, ds->d_beam_node,
      ds->d_pool_tok, ds->d_pool_parent, ds->d_pool_depth, ds->d_pool_logp, ds->d_pool_cnt,
      ds->d_tree, ds->d_acc_path, ds->d_emitted, ds->d_n_acc, ds->d_next_anchor,
      ds->d_commit_kv_tbl, ds->d_commit_sconv_tbl
    };
    for (size_t i = 0; i < sizeof(req_ptrs) / sizeof(req_ptrs[0]); i++) {
      if (!req_ptrs[i]) {
        snprintf(err, err_cap, "dspark: OOM allocating device working buffer #%zu", i);
        ink_dspark_free(ds);
        return -1;
      }
    }
  }

  if (cuMemHostAlloc((void**)&ds->h_meta_pin, 8 * sizeof(int32_t), CU_MEMHOSTALLOC_PORTABLE) != CUDA_SUCCESS
    || cuMemHostAlloc((void**)&ds->h_top2_ids, 14 * sizeof(int32_t), CU_MEMHOSTALLOC_PORTABLE) != CUDA_SUCCESS
    || cuMemHostAlloc((void**)&ds->h_top2_probs, 14 * sizeof(float), CU_MEMHOSTALLOC_PORTABLE) != CUDA_SUCCESS
    || cuMemHostAlloc((void**)&ds->h_draft_ids, 8 * sizeof(int32_t), CU_MEMHOSTALLOC_PORTABLE) != CUDA_SUCCESS
    || cuMemHostAlloc((void**)&ds->h_tree, sizeof(InkDsparkTree), CU_MEMHOSTALLOC_PORTABLE) != CUDA_SUCCESS
    || cuMemHostAlloc((void**)&ds->h_verify_pin, 36 * sizeof(int32_t), CU_MEMHOSTALLOC_PORTABLE) != CUDA_SUCCESS) {
    snprintf(err, err_cap, "dspark: OOM allocating pinned host staging buffers");
    ink_dspark_free(ds);
    return -1;
  }

  if (cuStreamSynchronize(ds->stream) != CUDA_SUCCESS) {
    snprintf(err, err_cap, "dspark: init stream synchronize failed");
    ink_dspark_free(ds);
    return -1;
  }
  ds->ready = 1;
  return 0;
}

static inline int ink_dspark_init(
    InkDsparkState* ds, const InkModelMeta* meta,
    CUcontext ctx, CUstream stream,
    CUdeviceptr d_embed, int embed_fmt, int embed_rows, CUdeviceptr d_embed_norm,
    CUdeviceptr d_unembed, int unembed_fmt, int unembed_rows,
    const InkDsparkConfig* cfg_in, char* err, size_t err_cap) {
  return ink_dspark_init_ex(ds, meta, ctx, stream, 0,
    d_embed, embed_fmt, embed_rows, d_embed_norm,
    d_unembed, unembed_fmt, unembed_rows, cfg_in, err, err_cap);
}

static inline int ink_dspark_reset(InkDsparkState* ds) {
  if (!ds || !ds->ready) return -1;
  return cuMemsetD8Async(ds->d_apos, 0, 4, ds->stream) == CUDA_SUCCESS ? 0 : -1;
}

// Capture target hidden tap [M, 2304] at tap_idx in 0..3 (visits [5, 23, 41, 48]) asynchronously on GPU
static inline int ink_dspark_capture_tap(InkDsparkState* ds, int tap_idx, CUdeviceptr d_src, int M) {
  if (!ds || !ds->ready || tap_idx < 0 || tap_idx >= 4 || M <= 0 || M > ds->cfg.max_batch) return -1;
  return cuMemcpyDtoDAsync(ds->d_taps[tap_idx], d_src, (size_t)M * INK_DS_HIDDEN * 4, ds->stream) == CUDA_SUCCESS ? 0 : -1;
}

// Ingest 4 target taps [4, M, 2304] at positions [p0 .. p0 + M - 1] into 3-layer DSpark context KV + f_rnn (0 host sync!)
static inline int ink_dspark_ingest_taps(InkDsparkState* ds, const CUdeviceptr taps_opt[4], int p0, int M) {
  if (!ds || !ds->ready || M <= 0 || M > ds->cfg.max_batch) return -1;
  CUdeviceptr t0 = taps_opt ? taps_opt[0] : ds->d_taps[0];
  CUdeviceptr t1 = taps_opt ? taps_opt[1] : ds->d_taps[1];
  CUdeviceptr t2 = taps_opt ? taps_opt[2] : ds->d_taps[2];
  CUdeviceptr t3 = taps_opt ? taps_opt[3] : ds->d_taps[3];
  CUdeviceptr nul = 0;

  for (int il = 0; il < 3; il++) {
    int row = il, z0 = 0;
    CUdeviceptr q8_dst = ds->d_ctx_q8;
    void* am[] = { &t0, &t1, &t2, &t3, &ds->d_fuse_weight, &row, &ds->layers[il].dflare_norm, &ds->d_ctx_tmp, &q8_dst, &M, &z0 };
    if (cuLaunchKernel(ds->fn_mix_taps_q8, (unsigned)M, 1, 1, 256, 1, 1, 0, ds->stream, am, NULL) != CUDA_SUCCESS) return -1;

    if (ds->cfg.use_q4_backbone) {
      int N = 2 * INK_DS_KVDIM, K = INK_DS_HIDDEN, mode = 3;
      void* akv[] = { &ds->layers[il].q4_kv_ctx.q4, &ds->layers[il].q4_kv_ctx.sc, &ds->d_ctx_q8,
                      &ds->d_kc_tmp, &ds->d_vc_tmp, &nul, &M, &N, &K, &mode };
      if (cuLaunchKernel(ds->fn_gemm_q4_imma, (unsigned)((N + 15) / 16), (unsigned)((M + 7) / 8), 1,
                         128, 1, 1, 0, ds->stream, akv, NULL) != CUDA_SUCCESS) return -1;
    } else if (ds->layers[il].k_proj_ctx.fmt == INK_F_Q8ROW && ds->layers[il].v_proj_ctx.fmt == INK_F_Q8ROW) {
      int N = INK_DS_KVDIM, K = INK_DS_HIDDEN, add0 = 0;
      int nk = ds->layers[il].k_proj_ctx.rows, nv = ds->layers[il].v_proj_ctx.rows;
      void* ak[] = { &ds->layers[il].k_proj_ctx.ptr, &nk, &ds->d_ctx_q8, &ds->d_kc_tmp, &nul, &M, &N, &K, &add0 };
      void* av[] = { &ds->layers[il].v_proj_ctx.ptr, &nv, &ds->d_ctx_q8, &ds->d_vc_tmp, &nul, &M, &N, &K, &add0 };
      if (cuLaunchKernel(ds->fn_gemm_q8_imma, (unsigned)((N + 15) / 16), (unsigned)((M + 7) / 8), 1, 128, 1, 1, 0, ds->stream, ak, NULL) != CUDA_SUCCESS) return -1;
      if (cuLaunchKernel(ds->fn_gemm_q8_imma, (unsigned)((N + 15) / 16), (unsigned)((M + 7) / 8), 1, 128, 1, 1, 0, ds->stream, av, NULL) != CUDA_SUCCESS) return -1;
    } else {
      int N = INK_DS_KVDIM, K = INK_DS_HIDDEN, add0 = 0;
      int fk = ds->layers[il].k_proj_ctx.fmt, nk = ds->layers[il].k_proj_ctx.rows;
      int fv = ds->layers[il].v_proj_ctx.fmt, nv = ds->layers[il].v_proj_ctx.rows;
      void* ak[] = { &ds->layers[il].k_proj_ctx.ptr, &fk, &nk, &ds->d_ctx_tmp, &ds->d_ctx_q8, &ds->d_kc_tmp, &M, &N, &K, &add0 };
      void* av[] = { &ds->layers[il].v_proj_ctx.ptr, &fv, &nv, &ds->d_ctx_tmp, &ds->d_ctx_q8, &ds->d_vc_tmp, &M, &N, &K, &add0 };
      if (cuLaunchKernel(ds->fn_gemm_native_tc, (unsigned)((N + 15) / 16), (unsigned)((M + 7) / 8), 1, 128, 1, 1, 0, ds->stream, ak, NULL) != CUDA_SUCCESS) return -1;
      if (cuLaunchKernel(ds->fn_gemm_native_tc, (unsigned)((N + 15) / 16), (unsigned)((M + 7) / 8), 1, 128, 1, 1, 0, ds->stream, av, NULL) != CUDA_SUCCESS) return -1;
    }

    int is_swa = (int)ds->meta_cfg.is_swa[il];
    int cap = ds->ctx_cap[il];
    void* arw[] = { &ds->d_kc_tmp, &ds->d_vc_tmp, &ds->layers[il].k_norm_ctx, &ds->neg_log2_theta_div_hd,
                    &p0, &M, &is_swa, &cap, &ds->d_ctx_k[il], &ds->d_ctx_v[il] };
    if (cuLaunchKernel(ds->fn_ctx_rope_kv_write, INK_DS_KV_HEADS, (unsigned)M, 1, 128, 1, 1, 0, ds->stream, arw, NULL) != CUDA_SUCCESS) return -1;
  }

  // Row 3: Markov head f_rnn context at [p0 .. p0 + M - 1]
  int m_fit = M;
  if (p0 >= ds->cfg.max_ctx) return 0;
  if (p0 + m_fit > ds->cfg.max_ctx) m_fit = ds->cfg.max_ctx - p0;
  int row3 = 3;
  void* af[] = { &t0, &t1, &t2, &t3, &ds->d_fuse_weight, &row3, &ds->d_markov_dflare_norm, &ds->d_f_rnn, &nul, &m_fit, &p0 };
  return cuLaunchKernel(ds->fn_mix_taps_q8, (unsigned)m_fit, 1, 1, 256, 1, 1, 0, ds->stream, af, NULL) == CUDA_SUCCESS ? 0 : -1;
}

// Internal: emit 3-layer fused Block-8 backbone + 2-bit IMMA screening + parallel radix Top-K + Markov pre-proj
static inline int ink_ds_emit_backbone(InkDsparkState* ds) {
  int B = INK_DS_BLOCK, D = INK_DS_HIDDEN, Ni = INK_DS_INTER;
  CUdeviceptr nul = 0;

  // 1. FUSED: Slot 0 embed+RMSNorm / Slots 1..7 mask + Layer 0 Pre-Attn RMSNorm + Q8_1 (Block(768)!)
  {
    int efmt = ds->t_embed.fmt, erows = ds->t_embed.rows;
    int fast_l0 = (ds->cfg.use_q4_backbone || ds->layers[0].q_proj.fmt == INK_F_Q8ROW);
    CUdeviceptr h_dst = fast_l0 ? nul : ds->d_h;
    void* ae[] = { &ds->t_embed.ptr, &efmt, &erows, &ds->d_embed_norm, &ds->d_anchor_id,
                   &ds->d_mask_embed, &ds->layers[0].in_ln, &ds->d_cur, &h_dst, &ds->d_h_q8, &B };
    if (cuLaunchKernel(ds->fn_embed_mask_rmsnorm_q8, (unsigned)B, 1, 1, 768, 1, 1, 0, ds->stream, ae, NULL) != CUDA_SUCCESS) return -1;
  }

  // 2. 3 Non-Causal Block-8 Transformer Layers (only 8 launches/layer in Q4_G64 & Zero-Copy Q8_ROW!)
  for (int il = 0; il < 3; il++) {
    int is_q4 = ds->cfg.use_q4_backbone;
    int is_q8 = (!is_q4 && ds->layers[il].q_proj.fmt == INK_F_Q8ROW);

    // 2a. QKV projection (1 fused launch in BOTH Q4_G64 AND zero-copy SQ-20 Q8_ROW!)
    if (is_q4) {
      int Nqkv = INK_DS_QDIM + 2 * INK_DS_KVDIM, mode2 = 2;
      void* aqkv[] = { &ds->layers[il].q4_qkv.q4, &ds->layers[il].q4_qkv.sc, &ds->d_h_q8,
                       &ds->d_q, &ds->d_k, &ds->d_v, &B, &Nqkv, &D, &mode2 };
      if (cuLaunchKernel(ds->fn_gemm_q4_imma, (unsigned)((Nqkv + 15) / 16), 1, 1, 128, 1, 1, 0, ds->stream, aqkv, NULL) != CUDA_SUCCESS) return -1;
    } else if (is_q8) {
      int Nqkv = INK_DS_QDIM + 2 * INK_DS_KVDIM;
      void* aqkv[] = { &ds->layers[il].q_proj.ptr, &ds->layers[il].k_proj.ptr, &ds->layers[il].v_proj.ptr,
                       &ds->d_h_q8, &ds->d_q, &ds->d_k, &ds->d_v, &B, &D };
      if (cuLaunchKernel(ds->fn_gemm_q8_qkv_imma, (unsigned)((Nqkv + 15) / 16), 1, 1, 128, 1, 1, 0, ds->stream, aqkv, NULL) != CUDA_SUCCESS) return -1;
    } else {
      int Nq = INK_DS_QDIM, Nkv = INK_DS_KVDIM, add0 = 0;
      int fq = ds->layers[il].q_proj.fmt, rq = ds->layers[il].q_proj.rows;
      int fk = ds->layers[il].k_proj.fmt, rk = ds->layers[il].k_proj.rows;
      int fv = ds->layers[il].v_proj.fmt, rv = ds->layers[il].v_proj.rows;
      void* aq[] = { &ds->layers[il].q_proj.ptr, &fq, &rq, &ds->d_h, &ds->d_h_q8, &ds->d_q, &B, &Nq, &D, &add0 };
      void* ak[] = { &ds->layers[il].k_proj.ptr, &fk, &rk, &ds->d_h, &ds->d_h_q8, &ds->d_k, &B, &Nkv, &D, &add0 };
      void* av[] = { &ds->layers[il].v_proj.ptr, &fv, &rv, &ds->d_h, &ds->d_h_q8, &ds->d_v, &B, &Nkv, &D, &add0 };
      if (cuLaunchKernel(ds->fn_gemm_native_tc, (unsigned)((Nq + 15) / 16), 1, 1, 128, 1, 1, 0, ds->stream, aq, NULL) != CUDA_SUCCESS) return -1;
      if (cuLaunchKernel(ds->fn_gemm_native_tc, (unsigned)((Nkv + 15) / 16), 1, 1, 128, 1, 1, 0, ds->stream, ak, NULL) != CUDA_SUCCESS) return -1;
      if (cuLaunchKernel(ds->fn_gemm_native_tc, (unsigned)((Nkv + 15) / 16), 1, 1, 128, 1, 1, 0, ds->stream, av, NULL) != CUDA_SUCCESS) return -1;
    }

    // 2b. Fused Q + K Per-Head RMSNorm + NeoX Half-Split RoPE
    void* arp[] = { &ds->d_q, &ds->d_k, &ds->layers[il].q_norm, &ds->layers[il].k_norm,
                    &ds->d_apos, &ds->neg_log2_theta_div_hd, &B };
    if (cuLaunchKernel(ds->fn_rmsnorm_rope_qk, INK_DS_HEADS + INK_DS_KV_HEADS, (unsigned)B, 1, 128, 1, 1, 0, ds->stream, arp, NULL) != CUDA_SUCCESS) return -1;

    // 2c. Non-Causal Block-8 GQA Attention (+ inline Q8_1 quantization; skips dead d_attn_out write on IMMA!)
    int is_swa = (int)ds->meta_cfg.is_swa[il], swa_win = ds->meta_cfg.swa_win, cap = ds->ctx_cap[il];
    int fast_o = (is_q4 || (is_q8 && ds->layers[il].o_proj.fmt == INK_F_Q8ROW));
    CUdeviceptr attn_f32_dst = fast_o ? nul : ds->d_attn_out;
    void* aat[] = { &ds->d_q, &ds->d_k, &ds->d_v, &ds->d_ctx_k[il], &ds->d_ctx_v[il],
                    &ds->d_apos, &is_swa, &swa_win, &cap, &B, &attn_f32_dst, &ds->d_attn_q8 };
    if (cuLaunchKernel(ds->fn_block_attn, INK_DS_HEADS, (unsigned)B, 1, 128, 1, 1, 0, ds->stream, aat, NULL) != CUDA_SUCCESS) return -1;

    // 2d. O-proj + FUSED Deterministic Split-K Residual Add + Post-Attn RMSNorm + Q8_1 (Block(768)!)
    {
      int Ko = INK_DS_QDIM, mode1 = 1, sk_o = 2;
      int fast_mlp = (is_q4 || (ds->layers[il].gate_proj.fmt == INK_F_Q8ROW && ds->layers[il].up_proj.fmt == INK_F_Q8ROW));
      CUdeviceptr h_dst = fast_mlp ? nul : ds->d_h;
      if (is_q4) {
        void* ao[] = { &ds->layers[il].q4_o.q4, &ds->layers[il].q4_o.sc, &ds->d_attn_q8,
                       &ds->d_cur, &ds->d_splitk_buf, &nul, &B, &D, &Ko, &mode1 };
        if (cuLaunchKernel(ds->fn_gemm_q4_imma, (unsigned)((D + 15) / 16), 1, (unsigned)sk_o, 128, 1, 1, 0, ds->stream, ao, NULL) != CUDA_SUCCESS) return -1;
        void* afn[] = { &ds->d_splitk_buf, &ds->d_cur, &ds->layers[il].pa_ln, &h_dst, &ds->d_h_q8, &B, &sk_o };
        if (cuLaunchKernel(ds->fn_splitk_res_rmsnorm_q8, (unsigned)B, 1, 1, 768, 1, 1, 0, ds->stream, afn, NULL) != CUDA_SUCCESS) return -1;
      } else if (is_q8 && ds->layers[il].o_proj.fmt == INK_F_Q8ROW) {
        int ro = ds->layers[il].o_proj.rows;
        void* ao[] = { &ds->layers[il].o_proj.ptr, &ro, &ds->d_attn_q8, &ds->d_cur, &ds->d_splitk_buf, &B, &D, &Ko, &mode1 };
        if (cuLaunchKernel(ds->fn_gemm_q8_imma, (unsigned)((D + 15) / 16), 1, (unsigned)sk_o, 128, 1, 1, 0, ds->stream, ao, NULL) != CUDA_SUCCESS) return -1;
        void* afn[] = { &ds->d_splitk_buf, &ds->d_cur, &ds->layers[il].pa_ln, &h_dst, &ds->d_h_q8, &B, &sk_o };
        if (cuLaunchKernel(ds->fn_splitk_res_rmsnorm_q8, (unsigned)B, 1, 1, 768, 1, 1, 0, ds->stream, afn, NULL) != CUDA_SUCCESS) return -1;
      } else {
        int fo = ds->layers[il].o_proj.fmt, ro = ds->layers[il].o_proj.rows;
        void* ao[] = { &ds->layers[il].o_proj.ptr, &fo, &ro, &ds->d_attn_out, &ds->d_attn_q8, &ds->d_cur, &B, &D, &Ko, &mode1 };
        if (cuLaunchKernel(ds->fn_gemm_native_tc, (unsigned)((D + 15) / 16), 1, 1, 128, 1, 1, 0, ds->stream, ao, NULL) != CUDA_SUCCESS) return -1;
        void* an2[] = { &ds->d_cur, &ds->layers[il].pa_ln, &ds->d_h, &ds->d_h_q8, &B, &D };
        if (cuLaunchKernel(ds->fn_rms_norm_q8, (unsigned)B, 1, 1, 256, 1, 1, 0, ds->stream, an2, NULL) != CUDA_SUCCESS) return -1;
      }
    }

    // 2e. FUSED 32-Row Gate + Up + SwiGLU + Inline Q8_1 Quantize (1 launch, ZERO d_act HBM round-trip!)
    if (is_q4) {
      void* agu[] = { &ds->layers[il].q4_gate.q4, &ds->layers[il].q4_gate.sc,
                      &ds->layers[il].q4_up.q4, &ds->layers[il].q4_up.sc,
                      &ds->d_h_q8, &ds->d_act_q8, &B, &Ni, &D };
      if (cuLaunchKernel(ds->fn_gemm_q4_gu_swiglu_q8_imma, (unsigned)((Ni + 31) / 32), 1, 1, 128, 1, 1, 0, ds->stream, agu, NULL) != CUDA_SUCCESS) return -1;
    } else if (ds->layers[il].gate_proj.fmt == INK_F_Q8ROW && ds->layers[il].up_proj.fmt == INK_F_Q8ROW) {
      void* agu[] = { &ds->layers[il].gate_proj.ptr, &ds->layers[il].up_proj.ptr,
                      &ds->d_h_q8, &ds->d_act_q8, &B, &Ni, &D };
      if (cuLaunchKernel(ds->fn_gemm_q8_gu_swiglu_q8_imma, (unsigned)((Ni + 31) / 32), 1, 1, 128, 1, 1, 0, ds->stream, agu, NULL) != CUDA_SUCCESS) return -1;
    } else {
      int add0 = 0;
      int fg = ds->layers[il].gate_proj.fmt, rg = ds->layers[il].gate_proj.rows;
      int fu = ds->layers[il].up_proj.fmt, ru = ds->layers[il].up_proj.rows;
      void* ag[] = { &ds->layers[il].gate_proj.ptr, &fg, &rg, &ds->d_h, &ds->d_h_q8, &ds->d_g, &B, &Ni, &D, &add0 };
      void* au[] = { &ds->layers[il].up_proj.ptr, &fu, &ru, &ds->d_h, &ds->d_h_q8, &ds->d_u, &B, &Ni, &D, &add0 };
      if (cuLaunchKernel(ds->fn_gemm_native_tc, (unsigned)((Ni + 15) / 16), 1, 1, 128, 1, 1, 0, ds->stream, ag, NULL) != CUDA_SUCCESS) return -1;
      if (cuLaunchKernel(ds->fn_gemm_native_tc, (unsigned)((Ni + 15) / 16), 1, 1, 128, 1, 1, 0, ds->stream, au, NULL) != CUDA_SUCCESS) return -1;
      int nsw = B * Ni;
      void* asw[] = { &ds->d_g, &ds->d_u, &ds->d_act, &nsw };
      if (cuLaunchKernel(ds->fn_swiglu, (unsigned)((nsw + 255) / 256), 1, 1, 256, 1, 1, 0, ds->stream, asw, NULL) != CUDA_SUCCESS) return -1;
      int nblk = B * (Ni / 32);
      void* aqa[] = { &ds->d_act, &ds->d_act_q8, &B, &Ni };
      if (cuLaunchKernel(ds->fn_quant_q8_1, (unsigned)((nblk + 7) / 8), 1, 1, 256, 1, 1, 0, ds->stream, aqa, NULL) != CUDA_SUCCESS) return -1;
    }

    // 2f. Down-proj + FUSED Split-K=3 Residual Add + (Next-Layer Pre-Attn RMSNorm OR Final Norm+Quant!)
    {
      int mode1 = 1, sk_dn = 3, sk_used = 0;
      if (is_q4) {
        void* adn[] = { &ds->layers[il].q4_down.q4, &ds->layers[il].q4_down.sc, &ds->d_act_q8,
                        &ds->d_cur, &ds->d_splitk_buf, &nul, &B, &D, &Ni, &mode1 };
        if (cuLaunchKernel(ds->fn_gemm_q4_imma, (unsigned)((D + 15) / 16), 1, (unsigned)sk_dn, 128, 1, 1, 0, ds->stream, adn, NULL) != CUDA_SUCCESS) return -1;
        sk_used = sk_dn;
      } else if (ds->layers[il].down_proj.fmt == INK_F_Q8ROW) {
        int rd = ds->layers[il].down_proj.rows;
        void* adn[] = { &ds->layers[il].down_proj.ptr, &rd, &ds->d_act_q8, &ds->d_cur, &ds->d_splitk_buf, &B, &D, &Ni, &mode1 };
        if (cuLaunchKernel(ds->fn_gemm_q8_imma, (unsigned)((D + 15) / 16), 1, (unsigned)sk_dn, 128, 1, 1, 0, ds->stream, adn, NULL) != CUDA_SUCCESS) return -1;
        sk_used = sk_dn;
      } else {
        int fd = ds->layers[il].down_proj.fmt, rd = ds->layers[il].down_proj.rows;
        void* adn[] = { &ds->layers[il].down_proj.ptr, &fd, &rd, &ds->d_act, &ds->d_act_q8, &ds->d_cur, &B, &D, &Ni, &mode1 };
        if (cuLaunchKernel(ds->fn_gemm_native_tc, (unsigned)((D + 15) / 16), 1, 1, 128, 1, 1, 0, ds->stream, adn, NULL) != CUDA_SUCCESS) return -1;
        sk_used = 0;
      }

      if (il < 2) {
        if (sk_used > 0) {
          int fast_next = (is_q4 || ds->layers[il + 1].q_proj.fmt == INK_F_Q8ROW);
          CUdeviceptr h_dst = fast_next ? nul : ds->d_h;
          void* afn[] = { &ds->d_splitk_buf, &ds->d_cur, &ds->layers[il + 1].in_ln, &h_dst, &ds->d_h_q8, &B, &sk_used };
          if (cuLaunchKernel(ds->fn_splitk_res_rmsnorm_q8, (unsigned)B, 1, 1, 768, 1, 1, 0, ds->stream, afn, NULL) != CUDA_SUCCESS) return -1;
        } else {
          void* an1[] = { &ds->d_cur, &ds->layers[il + 1].in_ln, &ds->d_h, &ds->d_h_q8, &B, &D };
          if (cuLaunchKernel(ds->fn_rms_norm_q8, (unsigned)B, 1, 1, 256, 1, 1, 0, ds->stream, an1, NULL) != CUDA_SUCCESS) return -1;
        }
      } else {
        // SUPER-FUSED: Split-K Add + Final RMSNorm + h7 Q2_G128 IMMA Quant + Markov Pre-Proj Quant (Block(768)!)
        int f_cap = ds->cfg.max_ctx;
        void* afq[] = { &ds->d_splitk_buf, &ds->d_cur, &ds->d_norm,
                        &ds->d_f_rnn, &ds->d_apos, &f_cap,
                        &ds->d_h7_q8, &ds->d_h7_sc, &ds->d_pre_i8, &ds->d_pre_sc, &sk_used };
        if (cuLaunchKernel(ds->fn_splitk_final_norm_quant, 8, 1, 1, 768, 1, 1, 0, ds->stream, afq, NULL) != CUDA_SUCCESS) return -1;
      }
    }
  }

  // 3. Fused 2-Bit Lloyd-Max IMMA Screening (~0.145 ms!) -> Parallel-Scan Radix Top-K -> Markov Pre-Proj ONCE!
  {
    int V = ds->vocab_unpadded;
    void* as1[] = { &ds->d_scr_q4, &ds->d_scr_sc, &ds->d_h7_q8, &ds->d_h7_sc, &V, &ds->d_s1_ids, &ds->d_s1_vals };
    if (cuLaunchKernel(ds->fn_screen_q2_topk_s1, INK_DS_S1_CTAS, 1, 1, 128, 1, 1, 0, ds->stream, as1, NULL) != CUDA_SUCCESS) return -1;
    int nin = INK_DS_S1_CANDS, kc = ds->cfg.k_cand;
    void* as2[] = { &ds->d_s1_ids, &ds->d_s1_vals, &nin, &kc, &ds->d_cand_ids, &ds->d_cand_base };
    if (cuLaunchKernel(ds->fn_top_cand_s2, 7, 1, 1, 256, 1, 1, 0, ds->stream, as2, NULL) != CUDA_SUCCESS) return -1;
    void* app[] = { &ds->t_markov_rnn_proj_exec.ptr, &ds->d_markov_rnn_proj_b, &ds->d_pre_i8, &ds->d_pre_sc, &ds->d_base_proj };
    if (cuLaunchKernel(ds->fn_markov_preproj, 192, 1, 1, 128, 1, 1, 0, ds->stream, app, NULL) != CUDA_SUCCESS) return -1;
  }
  return 0;
}

// Internal: emit 7-step Block-8 linear Markov RNN head into stream
static inline int ink_ds_emit_block8(InkDsparkState* ds) {
  if (ink_ds_emit_backbone(ds) != 0) return -1;
  {
    void* abi[] = { &ds->d_anchor_id, &ds->d_rnn_state, &ds->d_draft_ids };
    if (cuLaunchKernel(ds->fn_block8_init, 1, 1, 1, 256, 1, 1, 0, ds->stream, abi, NULL) != CUDA_SUCCESS) return -1;
  }
  int mw1_fmt = ds->t_markov_w1.fmt, mw1_rows = ds->t_markov_w1.rows;
  int ho_fmt  = ds->t_markov_hidden_out_w.fmt;
  int u_fmt   = ds->t_unembed.fmt, u_rows = ds->t_unembed.rows;
  int kc      = ds->cfg.k_cand;
  int nw      = 1;

  CUdeviceptr prev_ptr = ds->d_anchor_id;
  for (int s = 0; s < 7; s++) {
    CUdeviceptr hs   = ds->d_cur + (CUdeviceptr)((size_t)(s + 1) * INK_DS_HIDDEN * 4);
    CUdeviceptr bps  = ds->d_base_proj + (CUdeviceptr)((size_t)s * 3 * INK_DS_MARKOV_RANK * 4);
    CUdeviceptr cids = ds->d_cand_ids + (CUdeviceptr)((size_t)s * (size_t)kc * 4);
    CUdeviceptr t2i  = ds->d_top2_ids + (CUdeviceptr)((size_t)(2 * s) * 4);
    CUdeviceptr t2p  = ds->d_top2_probs + (CUdeviceptr)((size_t)(2 * s) * 4);
    CUdeviceptr dslot= ds->d_draft_ids + (CUdeviceptr)((size_t)(s + 1) * 4);

    void* ar[] = { &ds->t_markov_rnn_proj_exec.ptr, &bps, &prev_ptr,
                   &ds->t_markov_w1.ptr, &mw1_fmt, &mw1_rows,
                   &ds->d_rnn_state, &ds->d_rnn_state, &ds->d_rnn_lat, &nw };
    if (cuLaunchKernel(ds->fn_markov_step_gru, 64, 1, 1, 128, 1, 1, 0, ds->stream, ar, NULL) != CUDA_SUCCESS) return -1;

    void* ah[] = { &ds->t_markov_hidden_out_w.ptr, &ho_fmt, &ds->d_markov_hidden_out_b,
                   &ds->d_rnn_lat, &hs, &ds->d_corr_f32, &ds->d_corr_q8, &nw };
    if (cuLaunchKernel(ds->fn_markov_hidden_out_q8, 72, 1, 1, 256, 1, 1, 0, ds->stream, ah, NULL) != CUDA_SUCCESS) return -1;

    if (u_fmt == 22 || u_fmt == 20) {
      int k_hid = INK_DS_HIDDEN;
      void* afw[] = { &ds->d_corr_f32, &ds->d_corr_q8, &nw, &k_hid };
      if (cuLaunchKernel(ds->fn_fwht64_q8_1, 9, (unsigned)nw, 1, 128, 1, 1, 0, ds->stream, afw, NULL) != CUDA_SUCCESS) return -1;
    }

    void* asc[] = { &ds->t_unembed.ptr, &u_fmt, &u_rows, &ds->d_corr_f32, &ds->d_corr_q8,
                    &cids, &kc, &nw, &ds->d_cand_scores };
    if (cuLaunchKernel(ds->fn_score_cand_exact, (unsigned)((kc + 1) / 2), 1, 1, 64, 1, 1, 0, ds->stream, asc, NULL) != CUDA_SUCCESS) return -1;

    void* at2[] = { &ds->d_cand_scores, &cids, &kc, &t2i, &t2p, &dslot };
    if (cuLaunchKernel(ds->fn_top2_reduce, 1, 1, 1, 256, 1, 1, 0, ds->stream, at2, NULL) != CUDA_SUCCESS) return -1;
    prev_ptr = t2i;
  }
  return 0;
}

// Internal: emit 7-step W=4 Multi-Branch Markov Beam Tree-16 into stream (100% graph capturable!)
static inline int ink_ds_emit_tree16(InkDsparkState* ds, int beam_w, int max_nodes, float adaptive_moe_ratio) {
  if (ink_ds_emit_backbone(ds) != 0) return -1;
  {
    void* abi[] = { &ds->d_anchor_id, &ds->d_rnn_state, &ds->d_beam_prev_tok, &ds->d_beam_logp, &ds->d_beam_node,
                    &ds->d_pool_tok, &ds->d_pool_parent, &ds->d_pool_depth, &ds->d_pool_logp, &ds->d_pool_cnt };
    if (cuLaunchKernel(ds->fn_beam_init, 1, 1, 1, 256, 1, 1, 0, ds->stream, abi, NULL) != CUDA_SUCCESS) return -1;
  }
  int mw1_fmt = ds->t_markov_w1.fmt, mw1_rows = ds->t_markov_w1.rows;
  int ho_fmt  = ds->t_markov_hidden_out_w.fmt;
  int u_fmt   = ds->t_unembed.fmt, u_rows = ds->t_unembed.rows;
  int kc      = ds->cfg.k_cand;

  for (int s = 0; s < 7; s++) {
    int nw = (s == 0) ? 1 : beam_w;
    int depth = s + 1;
    CUdeviceptr hs   = ds->d_cur + (CUdeviceptr)((size_t)(s + 1) * INK_DS_HIDDEN * 4);
    CUdeviceptr bps  = ds->d_base_proj + (CUdeviceptr)((size_t)s * 3 * INK_DS_MARKOV_RANK * 4);
    CUdeviceptr cids = ds->d_cand_ids + (CUdeviceptr)((size_t)s * (size_t)kc * 4);

    void* ar[] = { &ds->t_markov_rnn_proj_exec.ptr, &bps, &ds->d_beam_prev_tok,
                   &ds->t_markov_w1.ptr, &mw1_fmt, &mw1_rows,
                   &ds->d_rnn_state, &ds->d_rnn_state_next, &ds->d_rnn_lat, &nw };
    if (cuLaunchKernel(ds->fn_markov_step_gru, 64, 1, 1, 128, 1, 1, 0, ds->stream, ar, NULL) != CUDA_SUCCESS) return -1;

    void* ah[] = { &ds->t_markov_hidden_out_w.ptr, &ho_fmt, &ds->d_markov_hidden_out_b,
                   &ds->d_rnn_lat, &hs, &ds->d_corr_f32, &ds->d_corr_q8, &nw };
    if (cuLaunchKernel(ds->fn_markov_hidden_out_q8, 72, 1, 1, 256, 1, 1, 0, ds->stream, ah, NULL) != CUDA_SUCCESS) return -1;

    if (u_fmt == 22 || u_fmt == 20) {
      int k_hid = INK_DS_HIDDEN;
      void* afw[] = { &ds->d_corr_f32, &ds->d_corr_q8, &nw, &k_hid };
      if (cuLaunchKernel(ds->fn_fwht64_q8_1, 9, (unsigned)nw, 1, 128, 1, 1, 0, ds->stream, afw, NULL) != CUDA_SUCCESS) return -1;
    }

    void* asc[] = { &ds->t_unembed.ptr, &u_fmt, &u_rows, &ds->d_corr_f32, &ds->d_corr_q8,
                    &cids, &kc, &nw, &ds->d_cand_scores };
    if (cuLaunchKernel(ds->fn_score_cand_exact, (unsigned)((kc + 1) / 2), 1, 1, 64, 1, 1, 0, ds->stream, asc, NULL) != CUDA_SUCCESS) return -1;

    void* abe[] = { &ds->d_cand_scores, &cids, &ds->d_rnn_state_next, &kc, &nw, &beam_w, &depth,
                    &ds->d_rnn_state, &ds->d_beam_prev_tok, &ds->d_beam_logp, &ds->d_beam_node,
                    &ds->d_pool_tok, &ds->d_pool_parent, &ds->d_pool_depth, &ds->d_pool_logp, &ds->d_pool_cnt };
    if (cuLaunchKernel(ds->fn_beam_expand, 1, 1, 1, 128, 1, 1, 0, ds->stream, abe, NULL) != CUDA_SUCCESS) return -1;
  }

  void* aft[] = { &ds->d_pool_tok, &ds->d_pool_parent, &ds->d_pool_depth, &ds->d_pool_logp, &ds->d_pool_cnt,
                  &max_nodes, &adaptive_moe_ratio, &ds->d_tree };
  return cuLaunchKernel(ds->fn_beam_finalize_tree, 1, 1, 1, 64, 1, 1, 0, ds->stream, aft, NULL) == CUDA_SUCCESS ? 0 : -1;
}

// Draft 7 linear tokens (Block-8) inside ONE zero-update CUDA Graph!
// If out_draft_7 == NULL && out_conf_7 == NULL, stays 100% async on GPU (zero host sync!).
static inline int ink_dspark_draft_block8(
    InkDsparkState* ds, int32_t anchor_tok, int apos,
    int32_t* out_draft_7, float* out_conf_7) {
  if (!ds || !ds->ready) return -1;
  ds->h_meta_pin[0] = anchor_tok;
  ds->h_meta_pin[1] = apos;
  if (cuMemcpyHtoDAsync(ds->d_anchor_id, ds->h_meta_pin + 0, 4, ds->stream) != CUDA_SUCCESS) return -1;
  if (cuMemcpyHtoDAsync(ds->d_apos,      ds->h_meta_pin + 1, 4, ds->stream) != CUDA_SUCCESS) return -1;

  if (ds->cfg.use_cuda_graph) {
    if (!ds->graph_block8) {
      CUgraph gr = NULL;
      if (cuStreamBeginCapture(ds->stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) != CUDA_SUCCESS) return -1;
      if (ink_ds_emit_block8(ds) != 0) {
        (void)cuStreamEndCapture(ds->stream, &gr);
        if (gr) (void)cuGraphDestroy(gr);
        return -1;
      }
      if (cuStreamEndCapture(ds->stream, &gr) != CUDA_SUCCESS) return -1;
      CUresult ir = cuGraphInstantiate(&ds->graph_block8, gr, 0);
      (void)cuGraphDestroy(gr);
      if (ir != CUDA_SUCCESS) { ds->graph_block8 = NULL; return -1; }
    }
    if (cuGraphLaunch(ds->graph_block8, ds->stream) != CUDA_SUCCESS) return -1;
  } else {
    if (ink_ds_emit_block8(ds) != 0) return -1;
  }

  if (out_draft_7 || out_conf_7) {
    if (cuMemcpyDtoHAsync(ds->h_top2_ids,   ds->d_top2_ids,   14 * 4, ds->stream) != CUDA_SUCCESS) return -1;
    if (cuMemcpyDtoHAsync(ds->h_top2_probs, ds->d_top2_probs, 14 * 4, ds->stream) != CUDA_SUCCESS) return -1;
    if (cuStreamSynchronize(ds->stream) != CUDA_SUCCESS) return -1;
    for (int s = 0; s < 7; s++) {
      if (out_draft_7) out_draft_7[s] = ds->h_top2_ids[2 * s];
      if (out_conf_7)  out_conf_7[s]  = ds->h_top2_probs[2 * s];
    }
  }
  return 0;
}

// Draft W=4 Multi-Branch Bayes-Optimal Tree (M <= 16) inside ONE zero-update CUDA Graph!
// If out_tree == NULL, stays 100% async on GPU (result lives in ds->d_tree)!
static inline int ink_dspark_draft_tree16(
    InkDsparkState* ds, int32_t anchor_tok, int apos,
    int beam_w, int max_nodes, float adaptive_moe_ratio,
    InkDsparkTree* out_tree) {
  if (!ds || !ds->ready) return -1;
  if (beam_w < 1) beam_w = 1;
  if (beam_w > INK_DS_MAX_BEAM) beam_w = INK_DS_MAX_BEAM;
  if (max_nodes < 2) max_nodes = 2;
  if (max_nodes > INK_DS_MAX_TREE) max_nodes = INK_DS_MAX_TREE;

  ds->h_meta_pin[0] = anchor_tok;
  ds->h_meta_pin[1] = apos;
  if (cuMemcpyHtoDAsync(ds->d_anchor_id, ds->h_meta_pin + 0, 4, ds->stream) != CUDA_SUCCESS) return -1;
  if (cuMemcpyHtoDAsync(ds->d_apos,      ds->h_meta_pin + 1, 4, ds->stream) != CUDA_SUCCESS) return -1;

  if (ds->cfg.use_cuda_graph) {
    if (!ds->graph_tree16 || ds->graph_tree_w != beam_w || ds->graph_tree_max_n != max_nodes
      || fabsf(ds->graph_tree_ratio - adaptive_moe_ratio) > 1e-6f) {
      if (ds->graph_tree16) { (void)cuGraphExecDestroy(ds->graph_tree16); ds->graph_tree16 = NULL; }
      CUgraph gr = NULL;
      if (cuStreamBeginCapture(ds->stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL) != CUDA_SUCCESS) return -1;
      if (ink_ds_emit_tree16(ds, beam_w, max_nodes, adaptive_moe_ratio) != 0) {
        (void)cuStreamEndCapture(ds->stream, &gr);
        if (gr) (void)cuGraphDestroy(gr);
        return -1;
      }
      if (cuStreamEndCapture(ds->stream, &gr) != CUDA_SUCCESS) return -1;
      CUresult ir = cuGraphInstantiate(&ds->graph_tree16, gr, 0);
      (void)cuGraphDestroy(gr);
      if (ir != CUDA_SUCCESS) { ds->graph_tree16 = NULL; return -1; }
      ds->graph_tree_w = beam_w;
      ds->graph_tree_max_n = max_nodes;
      ds->graph_tree_ratio = adaptive_moe_ratio;
    }
    if (cuGraphLaunch(ds->graph_tree16, ds->stream) != CUDA_SUCCESS) return -1;
  } else {
    if (ink_ds_emit_tree16(ds, beam_w, max_nodes, adaptive_moe_ratio) != 0) return -1;
  }

  if (out_tree) {
    if (cuMemcpyDtoHAsync(ds->h_tree, ds->d_tree, sizeof(InkDsparkTree), ds->stream) != CUDA_SUCCESS) return -1;
    if (cuStreamSynchronize(ds->stream) != CUDA_SUCCESS) return -1;
    *out_tree = *ds->h_tree;
  }
  return 0;
}

// Zero-Logits-D2H Exact Lossless Target Verifier + 1-Launch KV/ShortConv Commit + Tap Compaction & Ingest!
// is_tree == 0 -> verifies Block-8 linear chain (M = 1 + n_draft <= 8) against d_draft_ids
// is_tree != 0 -> verifies Tree-16 against ds->d_tree
static inline int ink_dspark_verify(
    InkDsparkState* ds, int is_tree, int M, CUdeviceptr d_target_argmax,
    int p0, const InkDsparkCommitTargets* commit_opt,
    const CUdeviceptr taps_opt[4], InkDsparkVerifyOut* out) {
  if (!ds || !ds->ready || !d_target_argmax || !out) return -1;
  memset(out, 0, sizeof *out);
  if (!is_tree && (M < 1 || M > INK_DS_BLOCK)) return -1;

  // 1. Exact GPU greedy verification (zero logits D2H!)
  if (!is_tree) {
    void* av[] = { &ds->d_draft_ids, &d_target_argmax, &M,
                   &ds->d_acc_path, &ds->d_emitted, &ds->d_n_acc, &ds->d_next_anchor };
    if (cuLaunchKernel(ds->fn_verify_block8, 1, 1, 1, 32, 1, 1, 0, ds->stream, av, NULL) != CUDA_SUCCESS) return -1;
  } else {
    void* av[] = { &ds->d_tree, &d_target_argmax,
                   &ds->d_acc_path, &ds->d_emitted, &ds->d_n_acc, &ds->d_next_anchor };
    if (cuLaunchKernel(ds->fn_verify_tree16, 1, 1, 1, 32, 1, 1, 0, ds->stream, av, NULL) != CUDA_SUCCESS) return -1;
  }

  // 2. Optional 1-launch exact KV & ShortConv4 commit across all 48 target visits!
  if (commit_opt) {
    if (commit_opt->sconv_tbl && commit_opt->d_stage_sconv) {
      int tcap = commit_opt->tree_cap;
      if (cuMemcpyHtoDAsync(ds->d_commit_sconv_tbl, commit_opt->sconv_tbl, sizeof(InkDsparkCommitSconvTable), ds->stream) != CUDA_SUCCESS) return -1;
      void* acs[] = { &ds->d_commit_sconv_tbl, (void*)&commit_opt->d_stage_sconv, &ds->d_acc_path, &ds->d_n_acc, &tcap };
      if (cuLaunchKernel(ds->fn_commit_sconv_all48, INK_N_VISITS, 4, 1, 256, 1, 1, 0, ds->stream, acs, NULL) != CUDA_SUCCESS) return -1;
    }
    if (commit_opt->kv_tbl && commit_opt->d_stage_k && commit_opt->d_stage_v) {
      int tcap = commit_opt->tree_cap;
      if (cuMemcpyHtoDAsync(ds->d_commit_kv_tbl, commit_opt->kv_tbl, sizeof(InkDsparkCommitKvTable), ds->stream) != CUDA_SUCCESS) return -1;
      void* ack[] = { &ds->d_commit_kv_tbl, (void*)&commit_opt->d_stage_k, (void*)&commit_opt->d_stage_v,
                      &ds->d_acc_path, &ds->d_n_acc, &p0, &tcap };
      if (cuLaunchKernel(ds->fn_commit_kv_all48, INK_N_VISITS, INK_DS_KV_HEADS, 1, 128, 1, 1, 0, ds->stream, ack, NULL) != CUDA_SUCCESS) return -1;
    }
  }

  // 3. Copy ONLY tiny acceptance header (<= 144 B total — ZERO logits!) to pinned host
  if (cuMemcpyDtoHAsync(ds->h_verify_pin + 0, ds->d_n_acc,       4, ds->stream) != CUDA_SUCCESS) return -1;
  if (cuMemcpyDtoHAsync(ds->h_verify_pin + 1, ds->d_next_anchor, 4, ds->stream) != CUDA_SUCCESS) return -1;
  if (cuMemcpyDtoHAsync(ds->h_verify_pin + 2, ds->d_acc_path,    INK_DS_MAX_TREE * 4, ds->stream) != CUDA_SUCCESS) return -1;
  if (cuMemcpyDtoHAsync(ds->h_verify_pin + 18,ds->d_emitted,     INK_DS_MAX_TREE * 4, ds->stream) != CUDA_SUCCESS) return -1;
  if (cuStreamSynchronize(ds->stream) != CUDA_SUCCESS) return -1;

  int n_acc = ds->h_verify_pin[0];
  if (n_acc < 1) n_acc = 1;
  if (n_acc > INK_DS_MAX_TREE) n_acc = INK_DS_MAX_TREE;
  out->n_acc = n_acc;
  out->next_anchor = ds->h_verify_pin[1];
  for (int i = 0; i < n_acc; i++) {
    out->acc_path[i] = ds->h_verify_pin[2 + i];
    out->emitted[i]  = ds->h_verify_pin[18 + i];
  }
  out->d_acc_path    = ds->d_acc_path;
  out->d_emitted     = ds->d_emitted;
  out->d_n_acc       = ds->d_n_acc;
  out->d_next_anchor = ds->d_next_anchor;

  // 4. Compact accepted path's [5, 23, 41, 48] taps on GPU & ingest into DSpark context KV + f_rnn!
  {
    CUdeviceptr ti0 = taps_opt ? taps_opt[0] : ds->d_taps[0];
    CUdeviceptr ti1 = taps_opt ? taps_opt[1] : ds->d_taps[1];
    CUdeviceptr ti2 = taps_opt ? taps_opt[2] : ds->d_taps[2];
    CUdeviceptr ti3 = taps_opt ? taps_opt[3] : ds->d_taps[3];
    if (ti0 && ti1 && ti2 && ti3) {
      void* act[] = { &ti0, &ti1, &ti2, &ti3,
                      &ds->d_taps_compact[0], &ds->d_taps_compact[1], &ds->d_taps_compact[2], &ds->d_taps_compact[3],
                      &ds->d_acc_path, &ds->d_n_acc };
      if (cuLaunchKernel(ds->fn_compact_taps, (unsigned)n_acc, 4, 1, 256, 1, 1, 0, ds->stream, act, NULL) != CUDA_SUCCESS) return -1;
      if (ink_dspark_ingest_taps(ds, ds->d_taps_compact, p0, n_acc) != 0) return -1;
    }
  }
  return 0;
}

#endif // LLB_INKLING_DSPARK_H
