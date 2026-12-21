// host/llb_gemma4_mtp.h — Native CUDA Official 4-Layer KV-Borrowing MTP Drafter
// (`google/gemma-4-26B-A4B-it-assistant`) + Single-Pass Small-M Batched Target Verifier
// + Microsecond Exact Minsky Rollback for Gemma-4-26B-A4B (`host/llb_gemma4.h`).
// Zero modifications required to `host/llb_gemma4.h` or `host/llb_gemma4.cuh`!
#ifndef LLB_GEMMA4_MTP_H
#define LLB_GEMMA4_MTP_H

#include "llb_gemma4.h"

#ifndef LLB_G4_MTP_DEV_EXTERNAL_CUH
#ifdef __CPPCHECK__
static const char g4_mtp_cuh_embedded[] = "";
#else
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"
#endif
static const char g4_mtp_cuh_embedded[] = {
#embed "llb_gemma4_mtp.cuh"
  , 0
};
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
#endif
#endif

#define G4_MTP_N_LAYERS    4
#define G4_MTP_H_BACKBONE  2816
#define G4_MTP_H_DRAFT     1024
#define G4_MTP_FF_DRAFT    8192
#define G4_MTP_N_HEAD      16
#define G4_MTP_VOCAB       262144
#define G4_MTP_MAX_K       7      // M = K + 1 <= 8
#define G4_MTP_LM_PARTS    1024
#define G4_MTP_RMS_EPS     1e-6f

enum {
  G4_MTP_QUANT_BF16   = 0,  // All assistant weights BF16 (839 MB)
  G4_MTP_QUANT_Q8_LM  = 1,  // LM-head Q8_SPLIT (285 MB), 4-layer body BF16 (303 MB)
  G4_MTP_QUANT_Q8_ALL = 2   // All assistant matrices Q8_SPLIT, norms BF16 (446 MB)
};

typedef struct {
  CUdeviceptr ptr;
  int         is_q8s;
  uint64_t    bytes;
} G4MtpWeight;

typedef struct {
  CUdeviceptr in_norm;       // BF16 [1024]
  CUdeviceptr q_norm;        // BF16 [hd]
  CUdeviceptr post_attn_norm;// BF16 [1024]
  CUdeviceptr pre_ffn_norm;  // BF16 [1024]
  CUdeviceptr post_ffn_norm; // BF16 [1024]
  G4MtpWeight q_proj;        // [16*hd, 1024]
  G4MtpWeight o_proj;        // [1024, 16*hd]
  G4MtpWeight gate_proj;     // [8192, 1024]
  G4MtpWeight up_proj;       // [8192, 1024]
  G4MtpWeight down_proj;     // [1024, 8192]
  float       layer_scalar;
  int         is_swa;
  int         head_dim;
  int         n_kv;
} G4MtpLayerDev;

typedef struct {
  CUmodule   mod;
  int        fast_math;

  CUfunction fn_bf16_to_q8_split;
  CUfunction fn_rmsnorm_bf16w;
  CUfunction fn_post_attn_pre_ffn_bf16w;
  CUfunction fn_post_ffn_scale_bf16w;
  CUfunction fn_q_norm_rope_dpos;
  CUfunction fn_gemv_bf16;
  CUfunction fn_gemv_q8s;
  CUfunction fn_mlp_gu_geglu_bf16;
  CUfunction fn_mlp_gu_geglu_q8s;
  CUfunction fn_lm_argmax_bf16;
  CUfunction fn_lm_argmax_q8s;
  CUfunction fn_argmax_merge_store;
  CUfunction fn_linear_q8_smallm;
  CUfunction fn_qkv_proj_q8_smallm;
  CUfunction fn_shexp_gu_geglu_q8_smallm;
  CUfunction fn_moe_gu_geglu_q8_grouped;
  CUfunction fn_moe_dn_q8_grouped;
  CUfunction fn_lm_q8s_argmax_smallm;
  CUfunction fn_lm_q6ks_argmax_smallm;
  CUfunction fn_lm_f32_argmax_smallm;
  CUfunction fn_argmax_merge_batch;
  CUfunction fn_qkv_norm_rope_kv_dpos_m;
  CUfunction fn_qkv_norm_rope_kv_folded_dpos_m;
  CUfunction fn_flash_prefill_dpos;
  CUfunction fn_flash_prefill_folded_512_dpos;
} G4MtpCuda;

typedef struct {
  double   draft_ms;
  double   verify_ms;
  double   rollback_us;
  int      drafted;
  int      accepted;       // 0..K (matched draft tokens; total emitted = accepted + 1)
  int      emitted;        // accepted + 1
  uint64_t extra_kv_bytes; // always 0 (KV-borrowing!)
} G4MtpStepStats;

typedef struct {
  G4MtpCuda     mc;
  int           quant_mode;
  int           graph_disabled;
  int           use_pre_norm_hidden; // 0 = post-output_norm (vLLM ground truth), 1 = pre-output_norm
  int           pos_q_offset;        // 0 = rt->pos - 1 (vLLM advance_draft_positions=False), 1 = rt->pos
  int           swa_target_layer;    // Target layer borrowed by draft L0..L2 (L28)
  int           full_target_layer;   // Target layer borrowed by draft L3 (L29)
  uint64_t      weight_vram_bytes;
  uint64_t      scratch_vram_bytes;
  double        load_ms;

  // Assistant Weights
  G4MtpWeight   pre_proj;     // [1024, 5632]
  G4MtpWeight   post_proj;    // [2816, 1024]
  G4MtpWeight   lm_head;      // [262144, 1024] (model.embed_tokens.weight)
  CUdeviceptr   final_norm;   // BF16 [1024] (model.norm.weight)
  G4MtpLayerDev layers[G4_MTP_N_LAYERS];

  // Assistant & Batched-Verify Scratch Buffers
  CUdeviceptr   d_comb;       // f32 [5632] = [inputs_embeds(2816), hidden_states(2816)]
  CUdeviceptr   d_anchor_h;   // f32 [2816] persistent anchor hidden state across rounds
  CUdeviceptr   d_h;          // f32 [1024]
  CUdeviceptr   d_h_norm;     // f32 [1024]
  CUdeviceptr   d_o;          // f32 [1024]
  CUdeviceptr   d_x_q8;       // G4BlockQ8_1 [256] (fits up to K=8192)
  CUdeviceptr   d_q;          // f32 [8192]
  CUdeviceptr   d_attn_out;   // f32 [8192]
  CUdeviceptr   d_mlp_act;    // f32 [8192]
  CUdeviceptr   d_mlp_out;    // f32 [1024]
  CUdeviceptr   d_part_o;     // f32 [16 * 32 * 512]
  CUdeviceptr   d_part_ml;    // f32 [16 * 32 * 2]
  CUdeviceptr   d_tok_id;     // i32 [1]
  CUdeviceptr   d_pos_pair;   // i32 [2]: [0] = pos_q, [1] = kv_last
  CUdeviceptr   d_verify_ids; // i32 [16]: [0] = anchor, [1..K] = draft tokens
  CUdeviceptr   d_lm_part_v;  // f32 [8 * 1024]
  CUdeviceptr   d_lm_part_i;  // i32 [8 * 1024]
  CUdeviceptr   d_v_out_ids;  // i32 [16]
  CUdeviceptr   d_v_out_vals; // f32 [16]

  // Multi-step Draft CUDA Graphs indexed by K in [1..G4_MTP_MAX_K]
  CUgraph       draft_graph[G4_MTP_MAX_K + 1];
  CUgraphExec   draft_exec[G4_MTP_MAX_K + 1];
  int           draft_graph_ready[G4_MTP_MAX_K + 1];
  // Full 30-layer Target Verify CUDA Graphs indexed by M in [1..G4_MTP_MAX_K+1]
  CUgraph       verify_graph[G4_MTP_MAX_K + 2];
  CUgraphExec   verify_exec[G4_MTP_MAX_K + 2];
  int           verify_graph_ready[G4_MTP_MAX_K + 2];
  int           draft_graph_fold_key;
  int           draft_graph_exact_key;

  // CUDA timing events for zero-stall per-stage breakdown
  CUevent       ev_d0, ev_d1, ev_v1, ev_r0, ev_r1;
  int           events_ready;
  int           anchor_valid;
  int           has_pending_rb_ev;
  double        cum_rb_us;
  int           cum_rb_cnt;
  int32_t       h_stage_tok;
  int32_t       h_stage_pos[2];
} G4MtpRuntime;

// ---- Launch helper with dynamic shared memory -------------------------------
static inline int g4m_launch_smem(CUfunction fn, CUstream st,
                                  unsigned gx, unsigned gy, unsigned gz,
                                  unsigned bx, unsigned by, unsigned bz,
                                  unsigned smem_bytes, void** args) {
  CUresult rc = cuLaunchKernel(fn, gx, gy, gz, bx, by, bz, smem_bytes, st, args, NULL);
  if (rc != CUDA_SUCCESS) {
    fprintf(stderr, "gemma4_mtp: cuLaunchKernel failed (rc=%d, grid=%ux%ux%u block=%ux%ux%u smem=%u)\n",
            (int)rc, gx, gy, gz, bx, by, bz, smem_bytes);
    return -1;
  }
  return 0;
}

// ---- NVRTC Compile & Module Load for llb_gemma4_mtp.cuh ---------------------
static inline int g4m_cuda_load_module(G4MtpCuda* mc, const G4Cuda* base_gc,
                                       int fast_math, char* err, size_t err_cap) {
  int want_fm = fast_math ? 1 : 0;
  const char* src = NULL;
  size_t src_len = 0;
  char* ext_buf = NULL;
  const char* cuh_env = getenv("LLB_G4_MTP_CUH_PATH");
#ifdef LLB_G4_MTP_DEV_EXTERNAL_CUH
  if (!cuh_env || !*cuh_env) cuh_env = LLB_G4_MTP_DEV_EXTERNAL_CUH;
#endif
  if (cuh_env && *cuh_env) {
    FILE* fp = fopen(cuh_env, "rb");
    if (!fp) { snprintf(err, err_cap, "cannot open mtp cuh %s", cuh_env); return -1; }
    fseek(fp, 0, SEEK_END);
    long sz = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    if (sz <= 0) { fclose(fp); snprintf(err, err_cap, "empty mtp cuh %s", cuh_env); return -1; }
    ext_buf = (char*)malloc((size_t)sz + 1u);
    if (!ext_buf) { fclose(fp); snprintf(err, err_cap, "oom reading mtp cuh"); return -1; }
    size_t got = fread(ext_buf, 1, (size_t)sz, fp);
    ext_buf[got] = 0;
    fclose(fp);
    src = ext_buf;
    src_len = got;
  } else {
#ifndef LLB_G4_MTP_DEV_EXTERNAL_CUH
    src = g4_mtp_cuh_embedded;
    src_len = sizeof(g4_mtp_cuh_embedded) - 1u;
#else
    snprintf(err, err_cap, "no llb_gemma4_mtp.cuh source");
    return -1;
#endif
  }

  CUmodule new_mod = NULL;
  uint64_t h = g4_fnv64(src, src_len) ^ (want_fm ? 0x9e3779b97f4a7c15ull : 0x517cc1b727220a95ull);
  char cache_dir[3800] = {0}, cache_path[4096] = {0};
  const char* ex = getenv("BEND_GPU_CACHE_DIR");
  const char* xdg = getenv("XDG_CACHE_HOME");
  const char* home = getenv("HOME");
  if (ex && *ex) snprintf(cache_dir, sizeof cache_dir, "%s", ex);
  else if (xdg && xdg[0] == '/') snprintf(cache_dir, sizeof cache_dir, "%s/eureka/nvrtc", xdg);
  else if (home && home[0] == '/') snprintf(cache_dir, sizeof cache_dir, "%s/.cache/eureka/nvrtc", home);
  else snprintf(cache_dir, sizeof cache_dir, "/var/tmp/eureka-nvrtc-cache");

  if (cache_dir[0]) {
    g4_mkdirs(cache_dir);
    snprintf(cache_path, sizeof cache_path, "%s/gemma4-mtp-%016llx-sm%d%d%s.gpu",
             cache_dir, (unsigned long long)h, base_gc->sm_maj, base_gc->sm_min,
             want_fm ? "-fm" : "-ex");
    int fd = open(cache_path, O_RDONLY);
    struct stat st;
    if (fd >= 0 && fstat(fd, &st) == 0 && st.st_size > 8) {
      void* mp = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
      close(fd);
      if (mp && mp != MAP_FAILED) {
        uint64_t key = 0;
        memcpy(&key, mp, 8);
        if (key == h && cuModuleLoadData(&new_mod, (const char*)mp + 8) == CUDA_SUCCESS) {
          munmap(mp, (size_t)st.st_size);
          free(ext_buf);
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
    if (nvrtcCreateProgram(&prog, src, "llb_gemma4_mtp.cuh", 0, NULL, NULL) != NVRTC_SUCCESS) {
      free(ext_buf);
      snprintf(err, err_cap, "nvrtcCreateProgram(mtp) failed");
      return -1;
    }
    char arch[32];
    snprintf(arch, sizeof arch, "--gpu-architecture=sm_%d%d", base_gc->sm_maj, base_gc->sm_min);
    const char* opts[4];
    int n_opts = 0;
    opts[n_opts++] = arch;
    if (want_fm) opts[n_opts++] = "--use_fast_math";
    nvrtcResult rc = nvrtcCompileProgram(prog, n_opts, opts);
    if (rc != NVRTC_SUCCESS) {
      size_t log_sz = 0;
      nvrtcGetProgramLogSize(prog, &log_sz);
      char* log = (char*)calloc(log_sz + 1u, 1);
      if (log) {
        nvrtcGetProgramLog(prog, log);
        fprintf(stderr, "gemma4_mtp NVRTC log:\n%s\n", log);
        free(log);
      }
      nvrtcDestroyProgram(&prog);
      free(ext_buf);
      snprintf(err, err_cap, "NVRTC compile(mtp) failed for sm_%d%d", base_gc->sm_maj, base_gc->sm_min);
      return -1;
    }
    size_t bin_sz = 0;
    int use_cubin = (nvrtcGetCUBINSize(prog, &bin_sz) == NVRTC_SUCCESS && bin_sz > 0);
    if (!use_cubin) nvrtcGetPTXSize(prog, &bin_sz);
    char* bin = (char*)malloc(bin_sz + 1u);
    if (!bin) { nvrtcDestroyProgram(&prog); free(ext_buf); snprintf(err, err_cap, "oom mtp cubin"); return -1; }
    if (use_cubin) nvrtcGetCUBIN(prog, bin);
    else nvrtcGetPTX(prog, bin);
    nvrtcDestroyProgram(&prog);
    free(ext_buf);
    if (cuModuleLoadData(&new_mod, bin) != CUDA_SUCCESS) {
      free(bin);
      snprintf(err, err_cap, "cuModuleLoadData(mtp) failed");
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
    fprintf(stderr, "gemma4_mtp: NVRTC compiled sm_%d%d (%s, %s) in %.0f ms\n",
            base_gc->sm_maj, base_gc->sm_min, use_cubin ? "cubin" : "ptx",
            want_fm ? "fast-math" : "exact", g4_now_ms() - t0);
  }

load_syms:
  {
    G4MtpCuda tmp = *mc;
    tmp.mod = new_mod;
    tmp.fast_math = want_fm;
    struct { CUfunction* fn; const char* name; } syms[] = {
      { &tmp.fn_bf16_to_q8_split,          "g4m_bf16_to_q8_split" },
      { &tmp.fn_rmsnorm_bf16w,             "g4m_rmsnorm_bf16w" },
      { &tmp.fn_post_attn_pre_ffn_bf16w,   "g4m_post_attn_pre_ffn_bf16w" },
      { &tmp.fn_post_ffn_scale_bf16w,      "g4m_post_ffn_scale_bf16w" },
      { &tmp.fn_q_norm_rope_dpos,          "g4m_q_norm_rope_dpos" },
      { &tmp.fn_gemv_bf16,                 "g4m_gemv_bf16" },
      { &tmp.fn_gemv_q8s,                  "g4m_gemv_q8s" },
      { &tmp.fn_mlp_gu_geglu_bf16,         "g4m_mlp_gu_geglu_bf16" },
      { &tmp.fn_mlp_gu_geglu_q8s,          "g4m_mlp_gu_geglu_q8s" },
      { &tmp.fn_lm_argmax_bf16,                 "g4m_lm_argmax_bf16" },
      { &tmp.fn_lm_argmax_q8s,                  "g4m_lm_argmax_q8s" },
      { &tmp.fn_argmax_merge_store,             "g4m_argmax_merge_store" },
      { &tmp.fn_linear_q8_smallm,               "g4m_linear_q8_smallm" },
      { &tmp.fn_qkv_proj_q8_smallm,             "g4m_qkv_proj_q8_smallm" },
      { &tmp.fn_shexp_gu_geglu_q8_smallm,       "g4m_shexp_gu_geglu_q8_smallm" },
      { &tmp.fn_moe_gu_geglu_q8_grouped,        "g4m_moe_gu_geglu_q8_grouped" },
      { &tmp.fn_moe_dn_q8_grouped,              "g4m_moe_dn_q8_grouped" },
      { &tmp.fn_lm_q8s_argmax_smallm,           "g4m_lm_q8s_argmax_smallm" },
      { &tmp.fn_lm_q6ks_argmax_smallm,          "g4m_lm_q6ks_argmax_smallm" },
      { &tmp.fn_lm_f32_argmax_smallm,           "g4m_lm_f32_argmax_smallm" },
      { &tmp.fn_argmax_merge_batch,             "g4m_argmax_merge_batch" },
      { &tmp.fn_qkv_norm_rope_kv_dpos_m,        "g4m_qkv_norm_rope_kv_dpos_m" },
      { &tmp.fn_qkv_norm_rope_kv_folded_dpos_m, "g4m_qkv_norm_rope_kv_folded_dpos_m" },
      { &tmp.fn_flash_prefill_dpos,             "g4m_flash_prefill_dpos" },
      { &tmp.fn_flash_prefill_folded_512_dpos,  "g4m_flash_prefill_folded_512_dpos" },
    };
    for (size_t i = 0; i < sizeof(syms) / sizeof(syms[0]); i++) {
      if (cuModuleGetFunction(syms[i].fn, new_mod, syms[i].name) != CUDA_SUCCESS) {
        cuModuleUnload(new_mod);
        snprintf(err, err_cap, "missing gemma4_mtp kernel: %s", syms[i].name);
        return -1;
      }
    }
    if (mc->mod) cuModuleUnload(mc->mod);
    *mc = tmp;
  }
  return 0;
}

// ---- Free Draft & Verify Graphs & Runtime -----------------------------------
static inline void g4_mtp_free_graphs(G4MtpRuntime* mtp) {
  if (!mtp) return;
  for (int k = 0; k <= G4_MTP_MAX_K; k++) {
    if (mtp->draft_exec[k])  { cuGraphExecDestroy(mtp->draft_exec[k]);  mtp->draft_exec[k] = NULL; }
    if (mtp->draft_graph[k]) { cuGraphDestroy(mtp->draft_graph[k]);     mtp->draft_graph[k] = NULL; }
    mtp->draft_graph_ready[k] = 0;
  }
  for (int m = 0; m <= G4_MTP_MAX_K + 1; m++) {
    if (mtp->verify_exec[m])  { cuGraphExecDestroy(mtp->verify_exec[m]);  mtp->verify_exec[m] = NULL; }
    if (mtp->verify_graph[m]) { cuGraphDestroy(mtp->verify_graph[m]);     mtp->verify_graph[m] = NULL; }
    mtp->verify_graph_ready[m] = 0;
  }
}

static inline void g4_mtp_free(G4MtpRuntime* mtp, const G4Runtime* rt) {
  if (!mtp) return;
  if (rt && rt->gc.stream) cuStreamSynchronize(rt->gc.stream);
  g4_mtp_free_graphs(mtp);

  if (mtp->events_ready) {
    if (mtp->ev_d0) cuEventDestroy(mtp->ev_d0);
    if (mtp->ev_d1) cuEventDestroy(mtp->ev_d1);
    if (mtp->ev_v1) cuEventDestroy(mtp->ev_v1);
    if (mtp->ev_r0) cuEventDestroy(mtp->ev_r0);
    if (mtp->ev_r1) cuEventDestroy(mtp->ev_r1);
    mtp->ev_d0 = mtp->ev_d1 = mtp->ev_v1 = mtp->ev_r0 = mtp->ev_r1 = NULL;
    mtp->events_ready = 0;
  }

  g4_dfree(&mtp->pre_proj.ptr);
  g4_dfree(&mtp->post_proj.ptr);
  g4_dfree(&mtp->lm_head.ptr);
  g4_dfree(&mtp->final_norm);
  for (int i = 0; i < G4_MTP_N_LAYERS; i++) {
    G4MtpLayerDev* L = &mtp->layers[i];
    g4_dfree(&L->in_norm);
    g4_dfree(&L->q_norm);
    g4_dfree(&L->post_attn_norm);
    g4_dfree(&L->pre_ffn_norm);
    g4_dfree(&L->post_ffn_norm);
    g4_dfree(&L->q_proj.ptr);
    g4_dfree(&L->o_proj.ptr);
    g4_dfree(&L->gate_proj.ptr);
    g4_dfree(&L->up_proj.ptr);
    g4_dfree(&L->down_proj.ptr);
  }

  g4_dfree(&mtp->d_comb);
  g4_dfree(&mtp->d_anchor_h);
  g4_dfree(&mtp->d_h);
  g4_dfree(&mtp->d_h_norm);
  g4_dfree(&mtp->d_o);
  g4_dfree(&mtp->d_x_q8);
  g4_dfree(&mtp->d_q);
  g4_dfree(&mtp->d_attn_out);
  g4_dfree(&mtp->d_mlp_act);
  g4_dfree(&mtp->d_mlp_out);
  g4_dfree(&mtp->d_part_o);
  g4_dfree(&mtp->d_part_ml);
  g4_dfree(&mtp->d_tok_id);
  g4_dfree(&mtp->d_pos_pair);
  g4_dfree(&mtp->d_verify_ids);
  g4_dfree(&mtp->d_lm_part_v);
  g4_dfree(&mtp->d_lm_part_i);
  g4_dfree(&mtp->d_v_out_ids);
  g4_dfree(&mtp->d_v_out_vals);

  if (mtp->mc.mod) { cuModuleUnload(mtp->mc.mod); mtp->mc.mod = NULL; }
}

// ---- Safetensors Streaming Loader (<= 32 MiB Host & GPU Staging!) -----------
static inline int g4m_st_find_entry(
    const jv* root, const char* name, int expect_nd, int64_t d0, int64_t d1,
    uint64_t file_sz, uint64_t data_base, uint64_t* out_off, uint64_t* out_bytes,
    char* err, size_t err_cap) {
  const jv* e = json_get(root, name);
  if (!e || e->type != J_OBJ) {
    snprintf(err, err_cap, "safetensors missing tensor: %s", name);
    return -1;
  }
  const jv* jdt = json_get(e, "dtype");
  const jv* jsh = json_get(e, "shape");
  const jv* jof = json_get(e, "data_offsets");
  if (!jdt || jdt->type != J_STR || strcmp(jdt->str, "BF16") != 0) {
    snprintf(err, err_cap, "safetensors %s: expected BF16 dtype", name);
    return -1;
  }
  if (!jsh || jsh->type != J_ARR || (int)jsh->n != expect_nd) {
    snprintf(err, err_cap, "safetensors %s: unexpected ndim (want %d)", name, expect_nd);
    return -1;
  }
  if (jsh->items[0]->type != J_NUM || (int64_t)jsh->items[0]->num != d0) {
    snprintf(err, err_cap, "safetensors %s: shape[0] mismatch (want %lld)", name, (long long)d0);
    return -1;
  }
  if (expect_nd == 2 && (jsh->items[1]->type != J_NUM || (int64_t)jsh->items[1]->num != d1)) {
    snprintf(err, err_cap, "safetensors %s: shape[1] mismatch (want %lld)", name, (long long)d1);
    return -1;
  }
  if (!jof || jof->type != J_ARR || jof->n != 2 ||
      jof->items[0]->type != J_NUM || jof->items[1]->type != J_NUM ||
      jof->items[0]->num < 0.0 || jof->items[1]->num < jof->items[0]->num) {
    snprintf(err, err_cap, "safetensors %s: malformed data_offsets", name);
    return -1;
  }
  uint64_t off0 = (uint64_t)jof->items[0]->num;
  uint64_t off1 = (uint64_t)jof->items[1]->num;
  uint64_t expect_bytes = (uint64_t)d0 * (uint64_t)(expect_nd == 2 ? d1 : 1) * 2ull;
  if (off1 - off0 != expect_bytes || data_base + off1 > file_sz) {
    snprintf(err, err_cap, "safetensors %s: byte range mismatch", name);
    return -1;
  }
  *out_off = data_base + off0;
  *out_bytes = expect_bytes;
  return 0;
}

static inline int g4m_st_upload_1d_bf16(
    int fd, uint64_t file_sz, uint64_t data_base, const jv* root, const char* name,
    int64_t len, uint8_t* stage_h, size_t stage_bytes, CUdeviceptr* out_ptr,
    uint64_t* tot_bytes, char* err, size_t err_cap) {
  uint64_t foff = 0, nbytes = 0;
  if (g4m_st_find_entry(root, name, 1, len, 1, file_sz, data_base, &foff, &nbytes, err, err_cap) != 0) return -1;
  if (nbytes > stage_bytes) { snprintf(err, err_cap, "1D tensor %s exceeds staging buffer", name); return -1; }
  if (g4_pread_exact(fd, stage_h, (size_t)nbytes, foff) != 0) {
    snprintf(err, err_cap, "pread failed for %s", name);
    return -1;
  }
  if (!g4_bf16_array_all_finite((const uint16_t*)stage_h, (size_t)(nbytes / 2ull))) {
    snprintf(err, err_cap, "non-finite BF16 in %s", name);
    return -1;
  }
  if (g4_dalloc(out_ptr, (size_t)nbytes) != 0 ||
      cuMemcpyHtoD(*out_ptr, stage_h, (size_t)nbytes) != CUDA_SUCCESS) {
    snprintf(err, err_cap, "GPU upload failed for %s", name);
    return -1;
  }
  *tot_bytes += nbytes;
  return 0;
}

static inline int g4m_st_upload_2d_matrix(
    int fd, uint64_t file_sz, uint64_t data_base, const jv* root, const char* name,
    int N, int K, int to_q8s, const G4MtpCuda* mc, CUstream st,
    uint8_t* stage_h, CUdeviceptr stage_d, size_t stage_bytes,
    G4MtpWeight* out_w, uint64_t* tot_bytes, char* err, size_t err_cap) {
  uint64_t foff = 0, src_bytes = 0;
  if (g4m_st_find_entry(root, name, 2, N, K, file_sz, data_base, &foff, &src_bytes, err, err_cap) != 0) return -1;
  uint64_t src_rb = (uint64_t)K * 2ull;
  uint64_t dst_rb = to_q8s ? g4_row_bytes(G4_TY_Q8_SPLIT, (uint64_t)K) : src_rb;
  uint64_t dst_bytes = (uint64_t)N * dst_rb;

  if (g4_dalloc(&out_w->ptr, (size_t)dst_bytes) != 0) {
    snprintf(err, err_cap, "GPU alloc failed for %s (%.1f MiB)", name, (double)dst_bytes / 1048576.0);
    return -1;
  }
  out_w->is_q8s = to_q8s ? 1 : 0;
  out_w->bytes = dst_bytes;

  int rows_per_chunk = (int)(stage_bytes / src_rb);
  if (rows_per_chunk < 1) rows_per_chunk = 1;
  int row_done = 0;
  while (row_done < N) {
    int take = N - row_done;
    if (take > rows_per_chunk) take = rows_per_chunk;
    size_t chunk_in = (size_t)take * (size_t)src_rb;
    uint64_t chunk_off = foff + (uint64_t)row_done * src_rb;
    if (g4_pread_exact(fd, stage_h, chunk_in, chunk_off) != 0) {
      snprintf(err, err_cap, "pread failed for %s at row %d", name, row_done);
      return -1;
    }
    if (!g4_bf16_array_all_finite((const uint16_t*)stage_h, chunk_in / 2u)) {
      snprintf(err, err_cap, "non-finite BF16 in %s", name);
      return -1;
    }
#ifdef POSIX_FADV_DONTNEED
    posix_fadvise(fd, (off_t)chunk_off, (off_t)chunk_in, POSIX_FADV_DONTNEED);
#endif
    if (!to_q8s) {
      if (cuMemcpyHtoD(out_w->ptr + (uint64_t)row_done * dst_rb, stage_h, chunk_in) != CUDA_SUCCESS) {
        snprintf(err, err_cap, "H2D failed for %s", name);
        return -1;
      }
    } else {
      if (cuMemcpyHtoDAsync(stage_d, stage_h, chunk_in, st) != CUDA_SUCCESS) {
        snprintf(err, err_cap, "H2D staging failed for %s", name);
        return -1;
      }
      CUdeviceptr dst_chunk = out_w->ptr + (uint64_t)row_done * dst_rb;
      int nb = K >> 5;
      void* args[] = { &stage_d, &dst_chunk, &take, &K };
      if (g4_launch(mc->fn_bf16_to_q8_split, st,
                    (unsigned)take, (unsigned)((nb + 7) / 8), 1, 256, 1, 1, args) != 0 ||
          cuStreamSynchronize(st) != CUDA_SUCCESS) {
        snprintf(err, err_cap, "BF16->Q8_SPLIT repack failed for %s", name);
        return -1;
      }
    }
    row_done += take;
  }
  *tot_bytes += dst_bytes;
  return 0;
}

// ---- Initialize MTP Drafter Runtime -----------------------------------------
static inline int g4_mtp_init(G4MtpRuntime* mtp, const G4Runtime* rt,
                              const char* safetensors_path, int quant_mode,
                              int graph_disabled, char* err, size_t err_cap) {
  if (!mtp || !rt || !safetensors_path) {
    if (err && err_cap) snprintf(err, err_cap, "invalid arguments to g4_mtp_init");
    return -1;
  }
  memset(mtp, 0, sizeof *mtp);
  mtp->quant_mode = quant_mode;
  mtp->graph_disabled = graph_disabled ? 1 : 0;
  mtp->use_pre_norm_hidden = 0; // Ground truth from vLLM Gemma4Model.forward(): post-output_norm
  mtp->pos_q_offset = 0;        // Ground truth from vLLM advance_draft_positions=False: rt->pos - 1

  double t0 = g4_now_ms();
  const G4HParams* hp = &rt->meta.hp;
  if (hp->n_embd != G4_MTP_H_BACKBONE || hp->n_vocab != G4_MTP_VOCAB) {
    snprintf(err, err_cap, "target shape mismatch (got H=%d V=%d, want H=%d V=%d)",
             hp->n_embd, hp->n_vocab, G4_MTP_H_BACKBONE, G4_MTP_VOCAB);
    return -1;
  }

  // Locate the last SWA and last Global KV-owning target layers (L28 & L29 on Gemma-4 26B-A4B)
  mtp->swa_target_layer = -1;
  mtp->full_target_layer = -1;
  for (int i = hp->n_layer - 1; i >= 0; i--) {
    if (rt->layers[i].is_swa && mtp->swa_target_layer < 0) mtp->swa_target_layer = i;
    if (!rt->layers[i].is_swa && mtp->full_target_layer < 0) mtp->full_target_layer = i;
  }
  if (mtp->swa_target_layer < 0 || mtp->full_target_layer < 0) {
    snprintf(err, err_cap, "target missing SWA or Global KV layer");
    return -1;
  }
  const G4LayerDev* t_swa = &rt->layers[mtp->swa_target_layer];
  const G4LayerDev* t_ful = &rt->layers[mtp->full_target_layer];
  if (t_swa->head_dim != 256 || t_swa->n_kv != 8 || t_ful->head_dim != 512 || t_ful->n_kv != 2) {
    snprintf(err, err_cap, "target KV geometry mismatch (swa hd=%d nkv=%d, full hd=%d nkv=%d)",
             t_swa->head_dim, t_swa->n_kv, t_ful->head_dim, t_ful->n_kv);
    return -1;
  }

  if (g4m_cuda_load_module(&mtp->mc, &rt->gc, rt->exact_mode ? 0 : 1, err, err_cap) != 0) {
    g4_mtp_free(mtp, rt);
    return -1;
  }

  // Open & parse safetensors header
  int fd = open(safetensors_path, O_RDONLY);
  if (fd < 0) {
    snprintf(err, err_cap, "cannot open safetensors %s: %s", safetensors_path, strerror(errno));
    g4_mtp_free(mtp, rt);
    return -1;
  }
  struct stat st;
  if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 16) {
    close(fd);
    snprintf(err, err_cap, "invalid safetensors file %s", safetensors_path);
    g4_mtp_free(mtp, rt);
    return -1;
  }
  uint64_t file_sz = (uint64_t)st.st_size;
  uint64_t hdr_len = 0;
  if (g4_pread_exact(fd, &hdr_len, 8, 0) != 0 || hdr_len < 2 || hdr_len > (16ull << 20) ||
      8ull + hdr_len > file_sz) {
    close(fd);
    snprintf(err, err_cap, "invalid safetensors header length");
    g4_mtp_free(mtp, rt);
    return -1;
  }
  char* hdr_txt = (char*)malloc((size_t)hdr_len + 1u);
  if (!hdr_txt || g4_pread_exact(fd, hdr_txt, (size_t)hdr_len, 8) != 0 ||
      memchr(hdr_txt, 0, (size_t)hdr_len) != NULL) {
    free(hdr_txt);
    close(fd);
    snprintf(err, err_cap, "failed reading safetensors header JSON");
    g4_mtp_free(mtp, rt);
    return -1;
  }
  hdr_txt[hdr_len] = 0;
  const char* jerr = NULL;
  jv* root = json_parse(hdr_txt, &jerr);
  free(hdr_txt);
  if (!root || root->type != J_OBJ) {
    json_free(root);
    close(fd);
    snprintf(err, err_cap, "safetensors header JSON parse failed");
    g4_mtp_free(mtp, rt);
    return -1;
  }

  uint64_t data_base = 8ull + hdr_len;
  const size_t k_stage = 32u << 20;
  uint8_t* stage_h = (uint8_t*)malloc(k_stage);
  CUdeviceptr stage_d = 0;
  if (!stage_h || (quant_mode != G4_MTP_QUANT_BF16 && g4_dalloc(&stage_d, k_stage) != 0)) {
    free(stage_h);
    g4_dfree(&stage_d);
    json_free(root);
    close(fd);
    snprintf(err, err_cap, "oom staging buffers for assistant weights");
    g4_mtp_free(mtp, rt);
    return -1;
  }

  int q8_body = (quant_mode == G4_MTP_QUANT_Q8_ALL) ? 1 : 0;
  int q8_lm   = (quant_mode == G4_MTP_QUANT_Q8_LM || quant_mode == G4_MTP_QUANT_Q8_ALL) ? 1 : 0;
  uint64_t tot_w = 0;
  int ok = 1;

  ok &= (g4m_st_upload_2d_matrix(fd, file_sz, data_base, root, "pre_projection.weight",
                                 G4_MTP_H_DRAFT, 2 * G4_MTP_H_BACKBONE, q8_body, &mtp->mc,
                                 rt->gc.stream, stage_h, stage_d, k_stage,
                                 &mtp->pre_proj, &tot_w, err, err_cap) == 0);
  if (ok) {
    ok &= (g4m_st_upload_2d_matrix(fd, file_sz, data_base, root, "post_projection.weight",
                                   G4_MTP_H_BACKBONE, G4_MTP_H_DRAFT, q8_body, &mtp->mc,
                                   rt->gc.stream, stage_h, stage_d, k_stage,
                                   &mtp->post_proj, &tot_w, err, err_cap) == 0);
  }
  if (ok) {
    ok &= (g4m_st_upload_2d_matrix(fd, file_sz, data_base, root, "model.embed_tokens.weight",
                                   G4_MTP_VOCAB, G4_MTP_H_DRAFT, q8_lm, &mtp->mc,
                                   rt->gc.stream, stage_h, stage_d, k_stage,
                                   &mtp->lm_head, &tot_w, err, err_cap) == 0);
  }
  if (ok) {
    ok &= (g4m_st_upload_1d_bf16(fd, file_sz, data_base, root, "model.norm.weight",
                                 G4_MTP_H_DRAFT, stage_h, k_stage,
                                 &mtp->final_norm, &tot_w, err, err_cap) == 0);
  }

  for (int i = 0; ok && i < G4_MTP_N_LAYERS; i++) {
    G4MtpLayerDev* L = &mtp->layers[i];
    L->is_swa   = (i < 3) ? 1 : 0;
    L->head_dim = L->is_swa ? 256 : 512;
    L->n_kv     = L->is_swa ? 8 : 2;
    int q_dim = G4_MTP_N_HEAD * L->head_dim;
    char nm[128];

    snprintf(nm, sizeof nm, "model.layers.%d.input_layernorm.weight", i);
    ok &= (g4m_st_upload_1d_bf16(fd, file_sz, data_base, root, nm, G4_MTP_H_DRAFT, stage_h, k_stage, &L->in_norm, &tot_w, err, err_cap) == 0);
    if (!ok) break;

    snprintf(nm, sizeof nm, "model.layers.%d.self_attn.q_norm.weight", i);
    ok &= (g4m_st_upload_1d_bf16(fd, file_sz, data_base, root, nm, L->head_dim, stage_h, k_stage, &L->q_norm, &tot_w, err, err_cap) == 0);
    if (!ok) break;

    snprintf(nm, sizeof nm, "model.layers.%d.post_attention_layernorm.weight", i);
    ok &= (g4m_st_upload_1d_bf16(fd, file_sz, data_base, root, nm, G4_MTP_H_DRAFT, stage_h, k_stage, &L->post_attn_norm, &tot_w, err, err_cap) == 0);
    if (!ok) break;

    snprintf(nm, sizeof nm, "model.layers.%d.pre_feedforward_layernorm.weight", i);
    ok &= (g4m_st_upload_1d_bf16(fd, file_sz, data_base, root, nm, G4_MTP_H_DRAFT, stage_h, k_stage, &L->pre_ffn_norm, &tot_w, err, err_cap) == 0);
    if (!ok) break;

    snprintf(nm, sizeof nm, "model.layers.%d.post_feedforward_layernorm.weight", i);
    ok &= (g4m_st_upload_1d_bf16(fd, file_sz, data_base, root, nm, G4_MTP_H_DRAFT, stage_h, k_stage, &L->post_ffn_norm, &tot_w, err, err_cap) == 0);
    if (!ok) break;

    snprintf(nm, sizeof nm, "model.layers.%d.layer_scalar", i);
    {
      uint64_t foff = 0, nbytes = 0;
      uint16_t raw_sc = 0;
      if (g4m_st_find_entry(root, nm, 1, 1, 1, file_sz, data_base, &foff, &nbytes, err, err_cap) != 0 ||
          g4_pread_exact(fd, &raw_sc, 2, foff) != 0 || !g4_bf16_array_all_finite(&raw_sc, 1)) {
        ok = 0;
        break;
      }
      L->layer_scalar = g4_host_bf162f(raw_sc);
    }

    snprintf(nm, sizeof nm, "model.layers.%d.self_attn.q_proj.weight", i);
    ok &= (g4m_st_upload_2d_matrix(fd, file_sz, data_base, root, nm, q_dim, G4_MTP_H_DRAFT, q8_body,
                                   &mtp->mc, rt->gc.stream, stage_h, stage_d, k_stage, &L->q_proj, &tot_w, err, err_cap) == 0);
    if (!ok) break;

    snprintf(nm, sizeof nm, "model.layers.%d.self_attn.o_proj.weight", i);
    ok &= (g4m_st_upload_2d_matrix(fd, file_sz, data_base, root, nm, G4_MTP_H_DRAFT, q_dim, q8_body,
                                   &mtp->mc, rt->gc.stream, stage_h, stage_d, k_stage, &L->o_proj, &tot_w, err, err_cap) == 0);
    if (!ok) break;

    snprintf(nm, sizeof nm, "model.layers.%d.mlp.gate_proj.weight", i);
    ok &= (g4m_st_upload_2d_matrix(fd, file_sz, data_base, root, nm, G4_MTP_FF_DRAFT, G4_MTP_H_DRAFT, q8_body,
                                   &mtp->mc, rt->gc.stream, stage_h, stage_d, k_stage, &L->gate_proj, &tot_w, err, err_cap) == 0);
    if (!ok) break;

    snprintf(nm, sizeof nm, "model.layers.%d.mlp.up_proj.weight", i);
    ok &= (g4m_st_upload_2d_matrix(fd, file_sz, data_base, root, nm, G4_MTP_FF_DRAFT, G4_MTP_H_DRAFT, q8_body,
                                   &mtp->mc, rt->gc.stream, stage_h, stage_d, k_stage, &L->up_proj, &tot_w, err, err_cap) == 0);
    if (!ok) break;

    snprintf(nm, sizeof nm, "model.layers.%d.mlp.down_proj.weight", i);
    ok &= (g4m_st_upload_2d_matrix(fd, file_sz, data_base, root, nm, G4_MTP_H_DRAFT, G4_MTP_FF_DRAFT, q8_body,
                                   &mtp->mc, rt->gc.stream, stage_h, stage_d, k_stage, &L->down_proj, &tot_w, err, err_cap) == 0);
  }

  free(stage_h);
  g4_dfree(&stage_d);
  json_free(root);
  close(fd);
  if (!ok) {
    g4_mtp_free(mtp, rt);
    return -1;
  }

  // Allocate compact drafter + batched-verify scratch buffers
  int s_ok = 1;
  size_t sc_tot = 0;
  #define G4M_SALLOC(FIELD, BYTES) do { \
    size_t _b = (BYTES); \
    s_ok &= (g4_dalloc(&(FIELD), _b) == 0); \
    sc_tot += _b; \
  } while (0)
  G4M_SALLOC(mtp->d_comb,       (size_t)(2 * G4_MTP_H_BACKBONE) * 4u);
  G4M_SALLOC(mtp->d_anchor_h,   (size_t)G4_MTP_H_BACKBONE * 4u);
  G4M_SALLOC(mtp->d_h,          (size_t)G4_MTP_H_DRAFT * 4u);
  G4M_SALLOC(mtp->d_h_norm,     (size_t)G4_MTP_H_DRAFT * 4u);
  G4M_SALLOC(mtp->d_o,          (size_t)G4_MTP_H_DRAFT * 4u);
  G4M_SALLOC(mtp->d_x_q8,       256u * 40u);
  G4M_SALLOC(mtp->d_q,          8192u * 4u);
  G4M_SALLOC(mtp->d_attn_out,   8192u * 4u);
  G4M_SALLOC(mtp->d_mlp_act,    (size_t)G4_MTP_FF_DRAFT * 4u);
  G4M_SALLOC(mtp->d_mlp_out,    (size_t)G4_MTP_H_DRAFT * 4u);
  G4M_SALLOC(mtp->d_part_o,     (size_t)G4_MTP_N_HEAD * G4_SPLIT_K_FUL * 512u * 4u);
  G4M_SALLOC(mtp->d_part_ml,    (size_t)G4_MTP_N_HEAD * G4_SPLIT_K_FUL * 8u);
  G4M_SALLOC(mtp->d_tok_id,     16u);
  G4M_SALLOC(mtp->d_pos_pair,   16u);
  G4M_SALLOC(mtp->d_verify_ids, 16u * 4u);
  G4M_SALLOC(mtp->d_lm_part_v,  8u * G4_MTP_LM_PARTS * 4u);
  G4M_SALLOC(mtp->d_lm_part_i,  8u * G4_MTP_LM_PARTS * 4u);
  G4M_SALLOC(mtp->d_v_out_ids,  16u * 4u);
  G4M_SALLOC(mtp->d_v_out_vals, 16u * 4u);
  #undef G4M_SALLOC

  if (!s_ok ||
      cuEventCreate(&mtp->ev_d0, CU_EVENT_DEFAULT) != CUDA_SUCCESS ||
      cuEventCreate(&mtp->ev_d1, CU_EVENT_DEFAULT) != CUDA_SUCCESS ||
      cuEventCreate(&mtp->ev_v1, CU_EVENT_DEFAULT) != CUDA_SUCCESS ||
      cuEventCreate(&mtp->ev_r0, CU_EVENT_DEFAULT) != CUDA_SUCCESS ||
      cuEventCreate(&mtp->ev_r1, CU_EVENT_DEFAULT) != CUDA_SUCCESS ||
      cuStreamSynchronize(NULL) != CUDA_SUCCESS) {
    snprintf(err, err_cap, "failed allocating MTP scratch or events");
    g4_mtp_free(mtp, rt);
    return -1;
  }
  mtp->events_ready = 1;
  mtp->weight_vram_bytes = tot_w;
  mtp->scratch_vram_bytes = (uint64_t)sc_tot;
  mtp->load_ms = g4_now_ms() - t0;

  size_t fv = 0, tv = 0;
  cuMemGetInfo(&fv, &tv);
  const char* qname = (quant_mode == G4_MTP_QUANT_Q8_ALL) ? "q8_all" :
                      (quant_mode == G4_MTP_QUANT_Q8_LM)  ? "q8_lm"  : "bf16";
  fprintf(stderr, "gemma4_mtp: loaded 4-layer KV-borrowing assistant (quant=%s, L_swa=%d, L_full=%d, fold=%d) weights=%.1f MiB scratch=%.2f MiB extra_kv=0 B vram_free=%.2f GiB in %.1f ms\n",
          qname, mtp->swa_target_layer, mtp->full_target_layer, rt->layers[mtp->full_target_layer].kv_folded,
          (double)tot_w / 1048576.0, (double)sc_tot / 1048576.0, (double)fv / 1073741824.0, mtp->load_ms);
  return 0;
}

static inline int g4_mtp_sync_exact_mode(G4MtpRuntime* mtp, const G4Runtime* rt,
                                         char* err, size_t err_cap) {
  if (!mtp || !rt) return -1;
  int want_fm = rt->exact_mode ? 0 : 1;
  if (mtp->mc.fast_math != want_fm || mtp->mc.mod == NULL) {
    if (rt->gc.stream && cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) return -1;
    g4_mtp_free_graphs(mtp);
    if (g4m_cuda_load_module(&mtp->mc, &rt->gc, want_fm, err, err_cap) != 0) return -1;
  }
  return 0;
}

// ---- Assistant Matrix Multiply Dispatch (B=1, BF16 or Q8_SPLIT) -------------
static inline int g4m_dispatch_gemv(const G4MtpRuntime* mtp, const G4Runtime* rt,
                                    const G4MtpWeight* W, CUdeviceptr x_f32, CUdeviceptr x_q8,
                                    CUdeviceptr y_f32, int N, int K) {
  CUstream st = rt->gc.stream;
  if (W->is_q8s) {
    void* args[] = { (void*)&W->ptr, &x_q8, &y_f32, &N, &K };
    return g4_launch(mtp->mc.fn_gemv_q8s, st, (unsigned)((N + 3) / 4), 1, 1, 128, 1, 1, args);
  }
  void* args[] = { (void*)&W->ptr, &x_f32, &y_f32, &N, &K };
  return g4_launch(mtp->mc.fn_gemv_bf16, st, (unsigned)((N + 3) / 4), 1, 1, 128, 1, 1, args);
}

// ---- Emit ONE 4-Layer KV-Borrowing Draft Step (Graph-Capture Safe!) ---------
static inline int g4_mtp_emit_draft_step(const G4MtpRuntime* mtp, const G4Runtime* rt,
                                         int step_idx) {
  CUstream st = rt->gc.stream;
  const G4LayerDev* tgt_swa = &rt->layers[mtp->swa_target_layer];
  const G4LayerDev* tgt_ful = &rt->layers[mtp->full_target_layer];
  int one = 1;
  int H_bb = G4_MTP_H_BACKBONE, H_d = G4_MTP_H_DRAFT, FF_d = G4_MTP_FF_DRAFT;
  int comb_dim = 2 * H_bb;
  int n_head = G4_MTP_N_HEAD;
  float eps = G4_MTP_RMS_EPS;
  CUdeviceptr null_p = 0;
  CUdeviceptr d_pos_q   = mtp->d_pos_pair;
  CUdeviceptr d_kv_last = mtp->d_pos_pair + 4ull;

  // 1. Target token embedding * sqrt(2816) -> d_comb[0 .. 2815]
  //    (d_comb[2816 .. 5631] already holds target anchor hidden or previous post_projection!)
  {
    int ty = (int)rt->tok_embd.ty;
    float esc = sqrtf((float)H_bb);
    void* args[] = { (void*)&rt->tok_embd.ptr, &ty, (void*)&mtp->d_tok_id,
                     (void*)&mtp->d_comb, &one, &H_bb, &esc };
    if (g4_launch(rt->gc.fn_embed_scale, st, 1, 1, 1, 256, 1, 1, args) != 0) return -1;
  }

  // 2. pre_projection([inputs_embeds, hidden_states]) : [5632] -> [1024]
  if (mtp->pre_proj.is_q8s) {
    int nb = comb_dim >> 5;
    void* qargs[] = { (void*)&mtp->d_comb, (void*)&mtp->d_x_q8, &one, &comb_dim };
    if (g4_launch(rt->gc.fn_quantize_q8_1, st, (unsigned)((nb + 7) / 8), 1, 1, 256, 1, 1, qargs) != 0) return -1;
  }
  if (g4m_dispatch_gemv(mtp, rt, &mtp->pre_proj, mtp->d_comb, mtp->d_x_q8,
                        mtp->d_h, H_d, comb_dim) != 0) return -1;

  // 3. 4 Decoder Layers (L0..L2 SWA borrowing rt->layers[28], L3 Global borrowing rt->layers[29])
  for (int il = 0; il < G4_MTP_N_LAYERS; il++) {
    const G4MtpLayerDev* L = &mtp->layers[il];
    int hd = L->head_dim;
    int q_dim = n_head * hd;
    int n_kv = L->n_kv;

    // 3a. input_layernorm
    {
      CUdeviceptr yf = L->q_proj.is_q8s ? null_p : mtp->d_h_norm;
      CUdeviceptr yq = L->q_proj.is_q8s ? mtp->d_x_q8 : null_p;
      void* args[] = { (void*)&mtp->d_h, (void*)&L->in_norm, &yf, &yq, &H_d, &eps };
      if (g4_launch(mtp->mc.fn_rmsnorm_bf16w, st, 1, 1, 1, 256, 1, 1, args) != 0) return -1;
    }

    // 3b. Q-only projection
    if (g4m_dispatch_gemv(mtp, rt, &L->q_proj, mtp->d_h_norm, mtp->d_x_q8,
                          mtp->d_q, q_dim, H_d) != 0) return -1;

    // 3c. q_norm + NeoX RoPE (*d_pos_q) + optional Global fold_c scalar
    {
      int use_fold = (!L->is_swa && tgt_ful->kv_folded);
      float fold_c = use_fold ? tgt_ful->k_norm_scalar : 1.0f;
      CUdeviceptr rope_inv = L->is_swa ? rt->d_rope_inv_swa : rt->d_rope_inv_full;
      void* args[] = { (void*)&mtp->d_q, (void*)&L->q_norm, &rope_inv, &d_pos_q,
                       &n_head, &hd, &fold_c, &eps };
      if (g4_launch(mtp->mc.fn_q_norm_rope_dpos, st, (unsigned)n_head, 1, 1, 256, 1, 1, args) != 0) return -1;
    }

    // 3d. Q-Only Cross-Attention directly reading target KV (0 extra KV bytes!)
    {
      int sk = L->is_swa ? G4_SPLIT_K_SWA : G4_SPLIT_K_FUL;
      if (L->is_swa) {
        int swa_win = rt->meta.hp.sliding_window;
        int kv_mask = tgt_swa->kv_cap_mask;
        void* args[] = { (void*)&mtp->d_q, (void*)&tgt_swa->kv_k, (void*)&tgt_swa->kv_v,
                         (void*)&mtp->d_part_o, (void*)&mtp->d_part_ml,
                         &d_kv_last, &n_head, &n_kv, &swa_win, &kv_mask, &sk };
        if (g4_launch(rt->gc.fn_flash_decode_256_dpos, st, (unsigned)n_kv, (unsigned)sk, 1, 64, 1, 1, args) != 0) return -1;
      } else if (tgt_ful->kv_folded) {
        void* args[] = { (void*)&mtp->d_q, (void*)&tgt_ful->kv_v, (void*)&rt->d_rope_inv_full,
                         (void*)&mtp->d_part_o, (void*)&mtp->d_part_ml,
                         &d_kv_last, &n_head, &n_kv, &sk };
        if (g4_launch(rt->gc.fn_flash_decode_512_folded_dpos, st, (unsigned)n_kv, (unsigned)sk, 1, 256, 1, 1, args) != 0) return -1;
      } else {
        void* args[] = { (void*)&mtp->d_q, (void*)&tgt_ful->kv_k, (void*)&tgt_ful->kv_v,
                         (void*)&mtp->d_part_o, (void*)&mtp->d_part_ml,
                         &d_kv_last, &n_head, &n_kv, &sk };
        if (g4_launch(rt->gc.fn_flash_decode_512_dpos, st, (unsigned)n_kv, (unsigned)sk, 1, 256, 1, 1, args) != 0) return -1;
      }
      CUdeviceptr of = L->o_proj.is_q8s ? null_p : mtp->d_attn_out;
      CUdeviceptr oq = L->o_proj.is_q8s ? mtp->d_x_q8 : null_p;
      void* rargs[] = { (void*)&mtp->d_part_o, (void*)&mtp->d_part_ml, &of, &oq, &n_head, &hd, &sk };
      if (g4_launch(rt->gc.fn_flash_reduce_q8, st, (unsigned)n_head, 1, 1, 256, 1, 1, rargs) != 0) return -1;
    }

    // 3e. o_proj
    if (g4m_dispatch_gemv(mtp, rt, &L->o_proj, mtp->d_attn_out, mtp->d_x_q8,
                          mtp->d_o, H_d, q_dim) != 0) return -1;

    // 3f. post_attention_layernorm + residual add + pre_feedforward_layernorm
    {
      CUdeviceptr ff = L->gate_proj.is_q8s ? null_p : mtp->d_h_norm;
      CUdeviceptr fq = L->gate_proj.is_q8s ? mtp->d_x_q8 : null_p;
      void* args[] = { (void*)&mtp->d_o, (void*)&mtp->d_h, (void*)&L->post_attn_norm,
                       (void*)&L->pre_ffn_norm, &ff, &fq, &H_d, &eps };
      if (g4_launch(mtp->mc.fn_post_attn_pre_ffn_bf16w, st, 1, 1, 1, 256, 1, 1, args) != 0) return -1;
    }

    // 3g. Fused MLP Gate+Up+GeGLU
    if (L->gate_proj.is_q8s) {
      void* args[] = { (void*)&L->gate_proj.ptr, (void*)&L->up_proj.ptr,
                       (void*)&mtp->d_x_q8, (void*)&mtp->d_mlp_act, &FF_d, &H_d };
      if (g4_launch(mtp->mc.fn_mlp_gu_geglu_q8s, st, (unsigned)((FF_d + 3) / 4), 1, 1, 128, 1, 1, args) != 0) return -1;
    } else {
      void* args[] = { (void*)&L->gate_proj.ptr, (void*)&L->up_proj.ptr,
                       (void*)&mtp->d_h_norm, (void*)&mtp->d_mlp_act, &FF_d, &H_d };
      if (g4_launch(mtp->mc.fn_mlp_gu_geglu_bf16, st, (unsigned)((FF_d + 3) / 4), 1, 1, 128, 1, 1, args) != 0) return -1;
    }

    // 3h. MLP down_proj
    if (L->down_proj.is_q8s) {
      int nb = FF_d >> 5;
      void* qargs[] = { (void*)&mtp->d_mlp_act, (void*)&mtp->d_x_q8, &one, &FF_d };
      if (g4_launch(rt->gc.fn_quantize_q8_1, st, (unsigned)((nb + 7) / 8), 1, 1, 256, 1, 1, qargs) != 0) return -1;
    }
    if (g4m_dispatch_gemv(mtp, rt, &L->down_proj, mtp->d_mlp_act, mtp->d_x_q8,
                          mtp->d_mlp_out, H_d, FF_d) != 0) return -1;

    // 3i. post_feedforward_layernorm + residual add + layer_scalar
    {
      float lsc = L->layer_scalar;
      void* args[] = { (void*)&mtp->d_mlp_out, (void*)&mtp->d_h, (void*)&L->post_ffn_norm,
                       &lsc, &H_d, &eps };
      if (g4_launch(mtp->mc.fn_post_ffn_scale_bf16w, st, 1, 1, 1, 256, 1, 1, args) != 0) return -1;
    }
  }

  // 4. Final RMSNorm (`model.norm`) -> emit F32 and/or Q8_1 for post_projection & lm_head
  {
    int need_f32 = (!mtp->post_proj.is_q8s || !mtp->lm_head.is_q8s);
    int need_q8  = (mtp->post_proj.is_q8s || mtp->lm_head.is_q8s);
    CUdeviceptr yf = need_f32 ? mtp->d_h_norm : null_p;
    CUdeviceptr yq = need_q8  ? mtp->d_x_q8   : null_p;
    void* args[] = { (void*)&mtp->d_h, (void*)&mtp->final_norm, &yf, &yq, &H_d, &eps };
    if (g4_launch(mtp->mc.fn_rmsnorm_bf16w, st, 1, 1, 1, 256, 1, 1, args) != 0) return -1;
  }

  // 5. post_projection -> writes feedback hidden state directly into d_comb[2816 .. 5631]!
  {
    CUdeviceptr dst_fb = mtp->d_comb + (uint64_t)H_bb * 4ull;
    if (g4m_dispatch_gemv(mtp, rt, &mtp->post_proj, mtp->d_h_norm, mtp->d_x_q8,
                          dst_fb, H_bb, H_d) != 0) return -1;
  }

  // 6. Assistant LM-Head ([262144, 1024], no softcap) + Direct Argmax -> d_tok_id & d_verify_ids[step_idx + 1]
  {
    int V = G4_MTP_VOCAB;
    int n_parts = G4_MTP_LM_PARTS;
    if (mtp->lm_head.is_q8s) {
      void* largs[] = { (void*)&mtp->lm_head.ptr, (void*)&mtp->d_x_q8,
                        (void*)&mtp->d_lm_part_v, (void*)&mtp->d_lm_part_i, &V, &H_d };
      if (g4_launch(mtp->mc.fn_lm_argmax_q8s, st, (unsigned)n_parts, 1, 1, 128, 1, 1, largs) != 0) return -1;
    } else {
      void* largs[] = { (void*)&mtp->lm_head.ptr, (void*)&mtp->d_h_norm,
                        (void*)&mtp->d_lm_part_v, (void*)&mtp->d_lm_part_i, &V, &H_d };
      if (g4_launch(mtp->mc.fn_lm_argmax_bf16, st, (unsigned)n_parts, 1, 1, 128, 1, 1, largs) != 0) return -1;
    }
    CUdeviceptr slot_ptr = mtp->d_verify_ids + (uint64_t)(step_idx + 1) * 4ull;
    void* margs[] = { (void*)&mtp->d_lm_part_v, (void*)&mtp->d_lm_part_i,
                      (void*)&mtp->d_tok_id, &slot_ptr, &n_parts };
    if (g4_launch(mtp->mc.fn_argmax_merge_store, st, 1, 1, 1, 256, 1, 1, margs) != 0) return -1;
  }

  return 0;
}

// ---- Launch K Draft Steps (Single CUDA Graph, Zero Host Sync Between Steps!)
static inline int g4_mtp_draft_k_async(G4MtpRuntime* mtp, const G4Runtime* rt,
                                       int32_t anchor_tok, CUdeviceptr d_anchor_hidden, int K) {
  if (!mtp || !rt || K < 1 || K > G4_MTP_MAX_K || rt->pos <= 0) return -1;
  CUstream st = rt->gc.stream;
  int fold_key = rt->layers[mtp->full_target_layer].kv_folded;
  if (mtp->draft_graph_fold_key != fold_key || mtp->draft_graph_exact_key != rt->exact_mode) {
    g4_mtp_free_graphs(mtp);
    mtp->draft_graph_fold_key = fold_key;
    mtp->draft_graph_exact_key = rt->exact_mode;
  }

  // Stage anchor_tok, anchor_hidden, and fixed [pos_q, kv_last] on device
  mtp->h_stage_tok    = anchor_tok;
  mtp->h_stage_pos[0] = (rt->pos - 1) + mtp->pos_q_offset;
  mtp->h_stage_pos[1] = rt->pos - 1;
  if (cuMemcpyHtoDAsync(mtp->d_tok_id, &mtp->h_stage_tok, 4, st) != CUDA_SUCCESS ||
      cuMemcpyHtoDAsync(mtp->d_verify_ids, &mtp->h_stage_tok, 4, st) != CUDA_SUCCESS ||
      cuMemcpyHtoDAsync(mtp->d_pos_pair, mtp->h_stage_pos, 8, st) != CUDA_SUCCESS ||
      cuMemcpyDtoDAsync(mtp->d_comb + (uint64_t)G4_MTP_H_BACKBONE * 4ull,
                        d_anchor_hidden, (size_t)G4_MTP_H_BACKBONE * 4u, st) != CUDA_SUCCESS) {
    return -1;
  }

  if (!mtp->graph_disabled) {
    if (!mtp->draft_graph_ready[K]) {
      if (cuStreamSynchronize(st) != CUDA_SUCCESS) return -1;
      if (cuStreamBeginCapture(st, CU_STREAM_CAPTURE_MODE_RELAXED) == CUDA_SUCCESS) {
        int rc = 0;
        for (int d = 0; d < K && rc == 0; d++) rc = g4_mtp_emit_draft_step(mtp, rt, d);
        CUresult er = cuStreamEndCapture(st, &mtp->draft_graph[K]);
        if (rc == 0 && er == CUDA_SUCCESS && mtp->draft_graph[K] != NULL) {
          if (cuGraphInstantiate(&mtp->draft_exec[K], mtp->draft_graph[K], 0) == CUDA_SUCCESS) {
            mtp->draft_graph_ready[K] = 1;
          } else {
            cuGraphDestroy(mtp->draft_graph[K]);
            mtp->draft_graph[K] = NULL;
          }
        }
      }
    }
    if (mtp->draft_graph_ready[K]) {
      return (cuGraphLaunch(mtp->draft_exec[K], st) == CUDA_SUCCESS) ? 0 : -1;
    }
  }

  for (int d = 0; d < K; d++) {
    if (g4_mtp_emit_draft_step(mtp, rt, d) != 0) return -1;
  }
  return 0;
}

// ---- Single-Pass Small-M Target Batched Verification (1 <= M <= 8) ----------
// Reuses rt's exact weights, scratch, and KV buffers WITHOUT modifying llb_gemma4.h!
// Computes ALL M argmax tokens AND preserves ALL M post-norm (rt->d_x_norm) & pre-norm (rt->d_x) hidden states!
static inline int g4m_verify_linear(const G4MtpRuntime* mtp, G4Runtime* rt, const G4DevTensor* W,
                                    CUdeviceptr x_f32, CUdeviceptr x_q8, CUdeviceptr y_f32,
                                    int M, int N, int K) {
  CUstream st = rt->gc.stream;
  int ty = (int)W->ty;
  if (rt->exact_mode) {
    void* args[] = { (void*)&W->ptr, &ty, &x_f32, &y_f32, &M, &N, &K };
    return g4_launch(rt->gc.fn_linear_f32, st, (unsigned)((N + 3) / 4), (unsigned)M, 1, 128, 1, 1, args);
  }
  if (M >= 2 && M <= 8 &&
      (W->ty == G4_TY_Q8_SPLIT || W->ty == G4_TY_Q5_K || W->ty == G4_TY_Q4_K ||
       W->ty == G4_TY_Q5_1 || W->ty == G4_TY_Q6K_SPLIT || W->ty == G4_TY_Q8_0)) {
    void* args[] = { (void*)&W->ptr, &ty, &x_q8, &y_f32, &M, &N, &K };
    return g4_launch(mtp->mc.fn_linear_q8_smallm, st, (unsigned)((N + 3) / 4), 1, 1, 128, 1, 1, args);
  }
  return g4_dispatch_linear(rt, W, x_f32, x_q8, y_f32, M, N, K);
}

static inline int g4_mtp_emit_verify_batch(G4MtpRuntime* mtp, G4Runtime* rt,
                                           CUdeviceptr d_ids_src, int M) {
  const G4HParams* hp = &rt->meta.hp;
  CUstream st = rt->gc.stream;
  int H = hp->n_embd, V = hp->n_vocab, E = hp->n_expert, K_used = hp->n_expert_used;
  int FF = hp->n_ff, FF_exp = hp->n_ff_exp, n_head = hp->n_head;
  float eps = hp->rms_eps;
  int exact = rt->exact_mode;
  CUdeviceptr null_p = 0;

  // 1. Embedding lookup * sqrt(H) directly from d_ids_src
  {
    int ty = (int)rt->tok_embd.ty;
    float esc = sqrtf((float)H);
    void* args[] = { &rt->tok_embd.ptr, &ty, &d_ids_src, &rt->d_x, &M, &H, &esc };
    if (g4_launch(rt->gc.fn_embed_scale, st, (unsigned)M, 1, 1, 256, 1, 1, args) != 0) return -1;
  }

  // 2. 30 Target Transformer Layers (single-pass weight loads across all M tokens!)
  int use_lora = (rt->lora != NULL && rt->lora->active && rt->lora->rank > 0);
  int use_bias = (rt->lora != NULL && rt->lora->active && rt->lora->d_router_bias != 0);
  for (int il = 0; il < hp->n_layer; il++) {
    const G4LayerDev* L = &rt->layers[il];
    int n_kv = L->n_kv, hd_l = L->head_dim;
    int q_dim = n_head * hd_l, kv_dim = n_kv * hd_l;
    int has_v = (L->wv.ptr != 0);
    int use_fold = (!L->is_swa && hd_l == 512 && !has_v && L->k_norm_is_scalar &&
                    (L->kv_folded || rt->fold_global_kv));
    CUdeviceptr rope_inv = L->is_swa ? rt->d_rope_inv_swa : rt->d_rope_inv_full;

    // 2a. Pre-attention RMSNorm (+ inline Q8_1 when !exact)
    {
      CUdeviceptr y_f32 = (exact || use_lora) ? rt->d_x_norm : null_p;
      CUdeviceptr y_q8  = exact ? null_p : rt->d_x_q8;
      void* args[] = { &rt->d_x, (void*)&L->attn_norm.ptr, &y_f32, &y_q8, &M, &H, &eps };
      if (g4_launch(rt->gc.fn_rmsnorm_q8, st, (unsigned)M, 1, 1, 256, 1, 1, args) != 0) return -1;
    }

    // 2b. Q, K, (optional V) projections (fused 1-launch QKV for small-M fast mode!)
    if (!exact && M >= 2 && M <= 8) {
      int ty_q = (int)L->wq.ty, ty_k = (int)L->wk.ty, ty_v = (int)L->wv.ty;
      int nv = has_v ? kv_dim : 0;
      int tot = q_dim + kv_dim + nv;
      void* args[] = { (void*)&L->wq.ptr, &ty_q, (void*)&L->wk.ptr, &ty_k, (void*)&L->wv.ptr, &ty_v,
                       &rt->d_x_q8, &rt->d_q, &rt->d_k, &rt->d_v, &M, &q_dim, &kv_dim, &nv, &H };
      if (g4_launch(mtp->mc.fn_qkv_proj_q8_smallm, st, (unsigned)((tot + 3) / 4), 1, 1, 128, 1, 1, args) != 0) return -1;
    } else {
      if (g4m_verify_linear(mtp, rt, &L->wq, rt->d_x_norm, rt->d_x_q8, rt->d_q, M, q_dim, H) != 0) return -1;
      if (g4m_verify_linear(mtp, rt, &L->wk, rt->d_x_norm, rt->d_x_q8, rt->d_k, M, kv_dim, H) != 0) return -1;
      if (has_v) {
        if (g4m_verify_linear(mtp, rt, &L->wv, rt->d_x_norm, rt->d_x_q8, rt->d_v, M, kv_dim, H) != 0) return -1;
      }
    }
    if (use_lora) {
      if (g4_apply_lora_pair(rt, &rt->lora->proj[il][0], rt->d_x_norm, rt->d_q, M, 1) != 0) return -1;
      if (g4_apply_lora_pair(rt, &rt->lora->proj[il][1], rt->d_x_norm, rt->d_k, M, 1) != 0) return -1;
      if (has_v) {
        if (g4_apply_lora_pair(rt, &rt->lora->proj[il][2], rt->d_x_norm, rt->d_v, M, 1) != 0) return -1;
      }
    }

    // 2c. QKV Norm + RoPE + KV Cache Store (reads device *rt->d_pos for CUDA Graph!)
    {
      unsigned gx = (unsigned)(n_head + n_kv);
      if (use_fold) {
        float fc = L->k_norm_scalar;
        void* args[] = { &rt->d_q, &rt->d_k, (void*)&L->attn_q_norm.ptr, &rope_inv,
                         (void*)&L->kv_v, &rt->d_pos, &M, &n_head, &n_kv, &hd_l, &fc, &eps };
        if (g4_launch(mtp->mc.fn_qkv_norm_rope_kv_folded_dpos_m, st, gx, (unsigned)M, 1, 256, 1, 1, args) != 0) return -1;
      } else {
        CUdeviceptr v_src = has_v ? rt->d_v : null_p;
        int kv_mask = L->kv_cap_mask;
        void* args[] = { &rt->d_q, &rt->d_k, &v_src, (void*)&L->attn_q_norm.ptr, (void*)&L->attn_k_norm.ptr,
                         &rope_inv, (void*)&L->kv_k, (void*)&L->kv_v,
                         &rt->d_pos, &M, &n_head, &n_kv, &hd_l, &kv_mask, &eps };
        if (g4_launch(mtp->mc.fn_qkv_norm_rope_kv_dpos_m, st, gx, (unsigned)M, 1, 256, 1, 1, args) != 0) return -1;
      }
    }

    // 2d. Causal Hybrid FlashAttention (reads device *rt->d_pos for CUDA Graph!)
    {
      int swa_win = L->is_swa ? hp->sliding_window : 0;
      int kv_mask = L->kv_cap_mask;
      if (use_fold) {
        void* args[] = { &rt->d_q, (void*)&L->kv_v, &rope_inv, &rt->d_attn_out,
                         &rt->d_pos, &M, &n_head, &n_kv };
        if (g4_launch(mtp->mc.fn_flash_prefill_folded_512_dpos, st, (unsigned)n_head, (unsigned)M, 1, 128, 1, 1, args) != 0) return -1;
      } else {
        void* args[] = { &rt->d_q, (void*)&L->kv_k, (void*)&L->kv_v, &rt->d_attn_out,
                         &rt->d_pos, &M, &n_head, &n_kv, &hd_l, &swa_win, &kv_mask };
        if (g4_launch(mtp->mc.fn_flash_prefill_dpos, st, (unsigned)n_head, (unsigned)M, 1, 128, 1, 1, args) != 0) return -1;
      }
      if (!exact) {
        int nb = q_dim >> 5;
        void* qargs[] = { &rt->d_attn_out, &rt->d_x_q8, &M, &q_dim };
        if (g4_launch(rt->gc.fn_quantize_q8_1, st, (unsigned)((nb + 7) / 8), (unsigned)M, 1, 256, 1, 1, qargs) != 0) return -1;
      }
    }

    // 2e. Output projection `wo`
    if (g4m_verify_linear(mtp, rt, &L->wo, rt->d_attn_out, rt->d_x_q8, rt->d_o_proj, M, H, q_dim) != 0) return -1;
    if (use_lora) {
      if (g4_apply_lora_pair(rt, &rt->lora->proj[il][3], rt->d_attn_out, rt->d_o_proj, M, 1) != 0) return -1;
    }

    // 2f. Mega-Fusion A
    {
      CUdeviceptr mf = (exact || use_lora) ? rt->d_mlp_f32 : null_p;
      CUdeviceptr mq = exact ? null_p : rt->d_mlp_q8;
      CUdeviceptr ef = exact ? rt->d_moe_f32 : null_p;
      CUdeviceptr eq = exact ? null_p : rt->d_moe_q8;
      void* args[] = { &rt->d_o_proj, &rt->d_x, (void*)&L->post_attn_norm.ptr, (void*)&L->ffn_norm.ptr,
                       (void*)&L->pre_ffw_norm_2.ptr, (void*)&L->ffn_gate_inp_scale.ptr,
                       &rt->d_res_attn, &mf, &mq, &ef, &eq, &rt->d_router_in, &M, &H, &eps };
      if (g4_launch(rt->gc.fn_post_attn_prep_ffn, st, (unsigned)M, 1, 1, 256, 1, 1, args) != 0) return -1;
    }

    // 2g. Router GEMV + Top-8
    {
      void* rargs[] = { (void*)&L->ffn_gate_inp.ptr, &rt->d_router_in, &rt->d_router_log, &M, &E, &H };
      if (g4_launch(rt->gc.fn_router_gemv_f32, st, (unsigned)((E + 1) / 2), (unsigned)M, 1, 64, 1, 1, rargs) != 0) return -1;
      if (use_bias) {
        CUdeviceptr bp = rt->lora->d_router_bias + (uint64_t)il * (uint64_t)E * 2ull;
        void* targs[] = { &rt->d_router_log, &bp, (void*)&L->ffn_down_exps_scale.ptr,
                          &rt->d_top_ids, &rt->d_top_w, &M, &E, &K_used };
        if (g4_launch(rt->gc.fn_router_topk8_bias_w32, st, (unsigned)M, 1, 1, 32, 1, 1, targs) != 0) return -1;
      } else {
        void* targs[] = { &rt->d_router_log, (void*)&L->ffn_down_exps_scale.ptr,
                          &rt->d_top_ids, &rt->d_top_w, &M, &E, &K_used };
        if (g4_launch(rt->gc.fn_router_topk8_w32, st, (unsigned)M, 1, 1, 32, 1, 1, targs) != 0) return -1;
      }
    }

    // 2h. Shared Dense MLP (single-pass fused small-M when !exact && !use_lora)
    if (!exact && !use_lora && M >= 2 && M <= 8 && L->ffn_gate.ty == L->ffn_up.ty &&
        (L->ffn_gate.ty == G4_TY_Q8_SPLIT || L->ffn_gate.ty == G4_TY_Q5_K ||
         L->ffn_gate.ty == G4_TY_Q4_K || L->ffn_gate.ty == G4_TY_Q6K_SPLIT)) {
      int ty_gu = (int)L->ffn_gate.ty;
      void* gargs[] = { (void*)&L->ffn_gate.ptr, (void*)&L->ffn_up.ptr, &ty_gu,
                        &rt->d_mlp_q8, &rt->d_sh_gate, &M, &H, &FF };
      if (g4_launch(mtp->mc.fn_shexp_gu_geglu_q8_smallm, st, (unsigned)((FF + 3) / 4), 1, 1, 128, 1, 1, gargs) != 0) return -1;
      int nb = FF >> 5;
      void* qargs[] = { &rt->d_sh_gate, &rt->d_sh_act_q8, &M, &FF };
      if (g4_launch(rt->gc.fn_quantize_q8_1, st, (unsigned)((nb + 7) / 8), (unsigned)M, 1, 256, 1, 1, qargs) != 0) return -1;
      if (g4m_verify_linear(mtp, rt, &L->ffn_down, null_p, rt->d_sh_act_q8, rt->d_mlp_out, M, H, FF) != 0) return -1;
    } else {
      if (g4m_verify_linear(mtp, rt, &L->ffn_gate, rt->d_mlp_f32, rt->d_mlp_q8, rt->d_sh_gate, M, FF, H) != 0) return -1;
      if (use_lora && g4_apply_lora_pair(rt, &rt->lora->proj[il][4], rt->d_mlp_f32, rt->d_sh_gate, M, 1) != 0) return -1;
      if (g4m_verify_linear(mtp, rt, &L->ffn_up, rt->d_mlp_f32, rt->d_mlp_q8, rt->d_sh_up, M, FF, H) != 0) return -1;
      if (use_lora && g4_apply_lora_pair(rt, &rt->lora->proj[il][5], rt->d_mlp_f32, rt->d_sh_up, M, 1) != 0) return -1;
      int tot_ff = M * FF;
      void* aargs[] = { &rt->d_sh_gate, &rt->d_sh_up, &tot_ff };
      if (g4_launch(rt->gc.fn_geglu_mul_inplace, st, (unsigned)((tot_ff + 255) / 256), 1, 1, 256, 1, 1, aargs) != 0) return -1;
      if (!exact) {
        int nb = FF >> 5;
        void* qargs[] = { &rt->d_sh_gate, &rt->d_sh_act_q8, &M, &FF };
        if (g4_launch(rt->gc.fn_quantize_q8_1, st, (unsigned)((nb + 7) / 8), (unsigned)M, 1, 256, 1, 1, qargs) != 0) return -1;
      }
      if (g4m_verify_linear(mtp, rt, &L->ffn_down, rt->d_sh_gate, rt->d_sh_act_q8, rt->d_mlp_out, M, H, FF) != 0) return -1;
      if (use_lora && g4_apply_lora_pair(rt, &rt->lora->proj[il][6], rt->d_sh_gate, rt->d_mlp_out, M, 1) != 0) return -1;
    }

    // 2i. Routed MoE (Grouped Small-M deduplicating shared active experts in !exact!)
    if (exact) {
      int ty_gu = (int)L->ffn_gate_up_exps.ty, ty_dn = (int)L->ffn_down_exps.ty;
      uint64_t str_gu = L->ffn_gate_up_exps.stride0, str_dn = L->ffn_down_exps.stride0;
      void* gargs[] = { (void*)&L->ffn_gate_up_exps.ptr, &ty_gu, &str_gu, &rt->d_top_ids,
                        &rt->d_moe_f32, &rt->d_moe_act_f32, &M, &H, &FF_exp, &K_used };
      if (g4_launch(rt->gc.fn_moe_gu_geglu_f32, st, (unsigned)((FF_exp + 3) / 4), (unsigned)(M * K_used), 1, 128, 1, 1, gargs) != 0) return -1;
      void* dargs[] = { (void*)&L->ffn_down_exps.ptr, &ty_dn, &str_dn, &rt->d_top_ids, &rt->d_top_w,
                        &rt->d_moe_act_f32, &rt->d_moe_out, &M, &H, &FF_exp, &K_used };
      if (g4_launch(rt->gc.fn_moe_dn_reduce_f32, st, (unsigned)((H + 3) / 4), (unsigned)M, 1, 128, 1, 1, dargs) != 0) return -1;
    } else if (M >= 2 && M <= 8) {
      int max_t = G4_MAX_TILES;
      int grid_t = M * K_used;
      if (grid_t > max_t) grid_t = max_t;
      int ty_gu = (int)L->ffn_gate_up_exps.ty, ty_dn = (int)L->ffn_down_exps.ty;
      uint64_t str_gu = L->ffn_gate_up_exps.stride0, str_dn = L->ffn_down_exps.stride0;
      void* bargs[] = { &rt->d_top_ids, &rt->d_tile_exp, &rt->d_tile_cnt, &rt->d_tile_toks,
                        &rt->d_tile_slots, &rt->d_n_tiles, &M, &K_used, &E, &max_t };
      if (g4_launch(rt->gc.fn_moe_build_tiles64, st, 1, 1, 1, 128, 1, 1, bargs) != 0) return -1;
      void* gargs[] = { (void*)&L->ffn_gate_up_exps.ptr, &ty_gu, &str_gu, &rt->d_moe_q8,
                        &rt->d_tile_exp, &rt->d_tile_cnt, &rt->d_tile_toks, &rt->d_tile_slots,
                        &rt->d_n_tiles, &rt->d_moe_act_f32, &H, &FF_exp };
      if (g4_launch(mtp->mc.fn_moe_gu_geglu_q8_grouped, st, (unsigned)((FF_exp + 3) / 4), (unsigned)grid_t, 1, 128, 1, 1, gargs) != 0) return -1;
      int m_slots = M * K_used;
      int nb = FF_exp >> 5;
      void* qargs[] = { &rt->d_moe_act_f32, &rt->d_moe_act_q8, &m_slots, &FF_exp };
      if (g4_launch(rt->gc.fn_quantize_q8_1, st, (unsigned)((nb + 7) / 8), (unsigned)m_slots, 1, 256, 1, 1, qargs) != 0) return -1;
      void* dargs[] = { (void*)&L->ffn_down_exps.ptr, &ty_dn, &str_dn, &rt->d_moe_act_q8,
                        &rt->d_tile_exp, &rt->d_tile_cnt, &rt->d_tile_slots, &rt->d_n_tiles,
                        &rt->d_moe_slot_out, &H, &FF_exp };
      if (g4_launch(mtp->mc.fn_moe_dn_q8_grouped, st, (unsigned)((H + 3) / 4), (unsigned)grid_t, 1, 128, 1, 1, dargs) != 0) return -1;
      void* rargs[] = { &rt->d_moe_slot_out, &rt->d_top_w, &rt->d_moe_out, &M, &H, &K_used };
      if (g4_launch(rt->gc.fn_moe_reduce_slots, st, (unsigned)((H + 255) / 256), (unsigned)M, 1, 256, 1, 1, rargs) != 0) return -1;
    } else {
      int ty_gu = (int)L->ffn_gate_up_exps.ty, ty_dn = (int)L->ffn_down_exps.ty;
      uint64_t str_gu = L->ffn_gate_up_exps.stride0, str_dn = L->ffn_down_exps.stride0;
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

    // 2j. Mega-Fusion B
    {
      CUdeviceptr lsc = L->layer_out_scale.ptr;
      void* args[] = { &rt->d_mlp_out, &rt->d_moe_out, &rt->d_res_attn,
                       (void*)&L->post_ffw_norm_1.ptr, (void*)&L->post_ffw_norm_2.ptr,
                       (void*)&L->post_ffw_norm.ptr, &lsc, &rt->d_x, &M, &H, &eps };
      if (g4_launch(rt->gc.fn_post_ffn_combine_scale, st, (unsigned)M, 1, 1, 256, 1, 1, args) != 0) return -1;
    }
  }

  // 3. Final Output Norm on ALL M tokens (preserves BOTH rt->d_x_norm[0..M-1] AND rt->d_x[0..M-1]!)
  {
    CUdeviceptr y_q8 = exact ? null_p : rt->d_x_q8;
    void* args[] = { &rt->d_x, &rt->output_norm.ptr, &rt->d_x_norm, &y_q8, &M, &H, &eps };
    if (g4_launch(rt->gc.fn_rmsnorm_q8, st, (unsigned)M, 1, 1, 256, 1, 1, args) != 0) return -1;
  }

  // 4. Single-Pass Batched Tied LM-Head + Direct Argmax on ALL M tokens!
  {
    int n_parts = G4_MTP_LM_PARTS;
    int ty = (int)rt->tok_embd.ty;
    if (exact && (ty == G4_TY_Q8_SPLIT || ty == G4_TY_Q6K_SPLIT)) {
      void* largs[] = { &rt->tok_embd.ptr, &ty, &rt->d_x_norm,
                        &mtp->d_lm_part_v, &mtp->d_lm_part_i, &M, &V, &H };
      if (g4_launch(mtp->mc.fn_lm_f32_argmax_smallm, st, (unsigned)n_parts, 1, 1, 128, 1, 1, largs) != 0) return -1;
      void* margs[] = { &mtp->d_lm_part_v, &mtp->d_lm_part_i,
                        &mtp->d_v_out_ids, &mtp->d_v_out_vals, &M, &n_parts };
      if (g4_launch(mtp->mc.fn_argmax_merge_batch, st, (unsigned)M, 1, 1, 256, 1, 1, margs) != 0) return -1;
    } else if (!exact && (ty == G4_TY_Q8_SPLIT || ty == G4_TY_Q6K_SPLIT)) {
      unsigned smem = ((H >> 5) <= 88) ? (unsigned)(M * (H >> 5) * 40) : 0u;
      CUfunction fn_lm = (ty == G4_TY_Q8_SPLIT) ? mtp->mc.fn_lm_q8s_argmax_smallm : mtp->mc.fn_lm_q6ks_argmax_smallm;
      void* largs[] = { &rt->tok_embd.ptr, &rt->d_x_q8,
                        &mtp->d_lm_part_v, &mtp->d_lm_part_i, &M, &V, &H };
      if (g4m_launch_smem(fn_lm, st, (unsigned)n_parts, 1, 1, 128, 1, 1, smem, largs) != 0) return -1;
      void* margs[] = { &mtp->d_lm_part_v, &mtp->d_lm_part_i,
                        &mtp->d_v_out_ids, &mtp->d_v_out_vals, &M, &n_parts };
      if (g4_launch(mtp->mc.fn_argmax_merge_batch, st, (unsigned)M, 1, 1, 256, 1, 1, margs) != 0) return -1;
    } else {
      for (int m = 0; m < M; m++) {
        CUdeviceptr xm_f = rt->d_x_norm + (uint64_t)m * (uint64_t)H * 4ull;
        CUdeviceptr xm_q = rt->d_x_q8 + (uint64_t)m * (uint64_t)(H >> 5) * 40ull;
        if (g4_dispatch_linear(rt, &rt->tok_embd, xm_f, xm_q, rt->d_logits, 1, V, H) != 0) return -1;
        int np = 256;
        void* pargs[] = { &rt->d_logits, &rt->d_part_v, &rt->d_part_i, &V };
        if (g4_launch(rt->gc.fn_argmax_part, st, (unsigned)np, 1, 1, 256, 1, 1, pargs) != 0) return -1;
        CUdeviceptr oid = mtp->d_v_out_ids + (uint64_t)m * 4ull;
        CUdeviceptr oval = mtp->d_v_out_vals + (uint64_t)m * 4ull;
        void* margs[] = { &rt->d_part_v, &rt->d_part_i, &oid, &oval, &np };
        if (g4_launch(rt->gc.fn_argmax_merge_256, st, 1, 1, 1, 256, 1, 1, margs) != 0) return -1;
      }
    }
  }

  // 5. Increment device *rt->d_pos += M inside graph!
  {
    int delta = M;
    void* iargs[] = { &rt->d_pos, &delta };
    if (g4_launch(rt->gc.fn_inc_pos, st, 1, 1, 1, 32, 1, 1, iargs) != 0) return -1;
  }
  return 0;
}

static inline int g4_mtp_verify_batch_async(G4MtpRuntime* mtp, G4Runtime* rt,
                                            CUdeviceptr d_ids_src, int M) {
  if (!mtp || !rt || M < 1 || M > 8) return -1;
  int pos0 = rt->pos;
  if (pos0 < 0 || pos0 > rt->ctx_cap || M > rt->ctx_cap - pos0 || M > rt->m_max) return -1;
  if (g4_validate_swa_batch(rt, pos0, M) != 0) return -1;
  if (g4_minsky_on_pre_write(rt, pos0, M) != 0) return -1;

  int fold_key = rt->layers[mtp->full_target_layer].kv_folded;
  if (mtp->draft_graph_fold_key != fold_key || mtp->draft_graph_exact_key != rt->exact_mode) {
    g4_mtp_free_graphs(mtp);
    mtp->draft_graph_fold_key = fold_key;
    mtp->draft_graph_exact_key = rt->exact_mode;
  }

  CUstream st = rt->gc.stream;
  int can_graph = (!mtp->graph_disabled && d_ids_src == mtp->d_verify_ids && rt->lora == NULL);
  if (can_graph) {
    if (!mtp->verify_graph_ready[M]) {
      if (cuStreamSynchronize(st) != CUDA_SUCCESS) return -1;
      if (cuStreamBeginCapture(st, CU_STREAM_CAPTURE_MODE_RELAXED) == CUDA_SUCCESS) {
        int rc = g4_mtp_emit_verify_batch(mtp, rt, d_ids_src, M);
        CUresult er = cuStreamEndCapture(st, &mtp->verify_graph[M]);
        if (rc == 0 && er == CUDA_SUCCESS && mtp->verify_graph[M] != NULL) {
          if (cuGraphInstantiate(&mtp->verify_exec[M], mtp->verify_graph[M], 0) == CUDA_SUCCESS) {
            mtp->verify_graph_ready[M] = 1;
          } else {
            cuGraphDestroy(mtp->verify_graph[M]);
            mtp->verify_graph[M] = NULL;
          }
        }
      }
    }
    if (mtp->verify_graph_ready[M]) {
      if (cuGraphLaunch(mtp->verify_exec[M], st) != CUDA_SUCCESS) return -1;
      rt->pos = pos0 + M;
      return 0;
    }
  }

  if (g4_mtp_emit_verify_batch(mtp, rt, d_ids_src, M) != 0) return -1;
  rt->pos = pos0 + M;
  return 0;
}

// Host-wrapper verify batch (for standalone tests & probes)
static inline int g4_mtp_verify_batch(G4MtpRuntime* mtp, G4Runtime* rt,
                                      const int32_t* ids, int M, int32_t* out_argmax) {
  if (!mtp || !rt || !ids || M < 1 || M > 8) return -1;
  int n_vocab = rt->meta.hp.n_vocab;
  for (int i = 0; i < M; i++) {
    if (ids[i] < 0 || ids[i] >= n_vocab) return -1;
  }
  CUstream st = rt->gc.stream;
  if (cuMemcpyHtoDAsync(rt->d_ids, ids, (size_t)M * 4u, st) != CUDA_SUCCESS) return -1;
  if (g4_mtp_verify_batch_async(mtp, rt, rt->d_ids, M) != 0) return -1;
  if (out_argmax && cuMemcpyDtoHAsync(out_argmax, mtp->d_v_out_ids, (size_t)M * 4u, st) != CUDA_SUCCESS) return -1;
  return (cuStreamSynchronize(st) == CUDA_SUCCESS) ? 0 : -1;
}

// ---- Prefill Prompt & Capture Exact Anchor Hidden State ---------------------
static inline int g4_mtp_prefill(G4MtpRuntime* mtp, G4Runtime* rt,
                                 const int32_t* prompt_ids, int n_prompt,
                                 int32_t* out_anchor_tok) {
  if (!mtp || !rt || !prompt_ids || n_prompt <= 0 || !out_anchor_tok) return -1;
  if (g4_mtp_sync_exact_mode(mtp, rt, NULL, 0) != 0) return -1;

  // Prefill all prompt tokens; record last chunk length so we know the last token's row in rt->d_x
  int done = 0;
  int last_take = 0;
  while (done < n_prompt) {
    int take = n_prompt - done;
    if (take > rt->m_max) take = rt->m_max;
    int is_last = (done + take == n_prompt);
    if (g4_forward_chunk(rt, prompt_ids + done, take, is_last ? out_anchor_tok : NULL, NULL) != 0) return -1;
    last_take = take;
    done += take;
  }

  // Capture anchor hidden state (both pre-norm at rt->d_x[last_take-1] and post-norm!) into mtp->d_anchor_h
  CUstream st = rt->gc.stream;
  int H = rt->meta.hp.n_embd;
  CUdeviceptr last_x = rt->d_x + (uint64_t)(last_take - 1) * (uint64_t)H * 4ull;
  if (mtp->use_pre_norm_hidden) {
    if (cuMemcpyDtoDAsync(mtp->d_anchor_h, last_x, (size_t)H * 4u, st) != CUDA_SUCCESS) return -1;
  } else if (!rt->bp3_ready) {
    // g4_emit_forward already computed output_norm(last_x) into rt->d_x_norm[0 .. H-1]
    if (cuMemcpyDtoDAsync(mtp->d_anchor_h, rt->d_x_norm, (size_t)H * 4u, st) != CUDA_SUCCESS) return -1;
  } else {
    int one = 1;
    float eps = rt->meta.hp.rms_eps;
    CUdeviceptr null_p = 0;
    void* args[] = { &last_x, &rt->output_norm.ptr, &mtp->d_anchor_h, &null_p, &one, &H, &eps };
    if (g4_launch(rt->gc.fn_rmsnorm_q8, st, 1, 1, 1, 256, 1, 1, args) != 0) return -1;
  }
  if (cuStreamSynchronize(st) != CUDA_SUCCESS) return -1;
  mtp->anchor_valid = 1;
  mtp->has_pending_rb_ev = 0;
  mtp->cum_rb_us = 0.0;
  mtp->cum_rb_cnt = 0;
  return 0;
}

static inline void g4_mtp_flush_pending_rb(G4MtpRuntime* mtp, double* out_sum_rb_us, int* out_n_rb) {
  if (!mtp) return;
  if (mtp->has_pending_rb_ev) {
    float rb_ms = 0.0f;
    if (cuEventSynchronize(mtp->ev_r1) == CUDA_SUCCESS &&
        cuEventElapsedTime(&rb_ms, mtp->ev_r0, mtp->ev_r1) == CUDA_SUCCESS) {
      mtp->cum_rb_us += (double)rb_ms * 1000.0;
      mtp->cum_rb_cnt++;
    }
    mtp->has_pending_rb_ev = 0;
  }
  if (out_sum_rb_us) *out_sum_rb_us = mtp->cum_rb_us;
  if (out_n_rb)      *out_n_rb      = mtp->cum_rb_cnt;
}

// ---- Execute ONE Speculative Round (Draft K -> Verify K+1 -> Exact Rollback) -
// Caller passes current `anchor_tok` (already emitted/accepted, not yet in KV).
// On return:
//   - `out_tokens[0 .. stats->emitted - 1]` receives `a` accepted draft tokens + 1 target bonus token
//   - `*io_anchor_tok` is updated to the new bonus token (`out_tokens[a]`)
//   - `rt->pos` & `*rt->d_pos` are rewound to `pos0 + a + 1` with 0 B copied!
//   - `mtp->d_anchor_h` is updated to row `a` of target's hidden state!
static inline int g4_mtp_step(G4MtpRuntime* mtp, G4Runtime* rt, int K,
                              int32_t* io_anchor_tok, int32_t* out_tokens,
                              G4MtpStepStats* out_stats) {
  if (!mtp || !rt || !io_anchor_tok || !out_tokens || !mtp->anchor_valid) return -1;
  if (K < 1) K = 1;
  if (K > G4_MTP_MAX_K) K = G4_MTP_MAX_K;

  int pos0 = rt->pos;
  int rem = rt->ctx_cap - pos0;
  if (rem <= 0) return -1;
  if (K + 1 > rem) K = rem - 1;

  // Fallback to plain 1-token verify if only 1 context slot remains
  if (K == 0) {
    int32_t next_tok = 0;
    if (g4_mtp_verify_batch(mtp, rt, io_anchor_tok, 1, &next_tok) != 0) return -1;
    out_tokens[0] = next_tok;
    *io_anchor_tok = next_tok;
    if (out_stats) {
      memset(out_stats, 0, sizeof *out_stats);
      out_stats->emitted = 1;
    }
    return 0;
  }

  CUstream st = rt->gc.stream;
  int M = K + 1;
  int32_t h_draft[G4_MTP_MAX_K];
  int32_t h_verify[G4_MTP_MAX_K + 1];

  // 1. Draft K tokens on GPU (single CUDA graph, zero host sync)
  if (cuEventRecord(mtp->ev_d0, st) != CUDA_SUCCESS) return -1;
  if (g4_mtp_draft_k_async(mtp, rt, *io_anchor_tok, mtp->d_anchor_h, K) != 0) return -1;
  if (cuEventRecord(mtp->ev_d1, st) != CUDA_SUCCESS) return -1;

  // 2. Batched target verification on [anchor_tok, draft_0..draft_{K-1}] (single CUDA graph!)
  if (g4_mtp_verify_batch_async(mtp, rt, mtp->d_verify_ids, M) != 0) return -1;
  if (cuEventRecord(mtp->ev_v1, st) != CUDA_SUCCESS) return -1;

  // 3. Single DtoH + sync per round for both draft IDs and target verified argmax IDs!
  if (cuMemcpyDtoHAsync(h_draft, mtp->d_verify_ids + 4ull, (size_t)K * 4u, st) != CUDA_SUCCESS ||
      cuMemcpyDtoHAsync(h_verify, mtp->d_v_out_ids, (size_t)M * 4u, st) != CUDA_SUCCESS ||
      cuStreamSynchronize(st) != CUDA_SUCCESS) {
    return -1;
  }

  // Collect previous round's pipelined rollback event (already completed during this sync -> 0 stall!)
  float prev_rb_ms = 0.0f;
  if (mtp->has_pending_rb_ev) {
    if (cuEventElapsedTime(&prev_rb_ms, mtp->ev_r0, mtp->ev_r1) == CUDA_SUCCESS) {
      mtp->cum_rb_us += (double)prev_rb_ms * 1000.0;
      mtp->cum_rb_cnt++;
    }
    mtp->has_pending_rb_ev = 0;
  }

  // 4. Exact greedy prefix acceptance check
  int a = 0;
  while (a < K && h_verify[a] == h_draft[a]) {
    out_tokens[a] = h_draft[a];
    a++;
  }
  int32_t bonus = h_verify[a];
  out_tokens[a] = bonus;

  // 5. Microsecond exact KV rollback from (pos0 + K + 1) back to (pos0 + a + 1)!
  //    Queued asynchronously right before anchor copy & next draft_graph (ZERO extra host sync!).
  int new_pos = pos0 + a + 1;
  if (a < K) {
    if (cuEventRecord(mtp->ev_r0, st) != CUDA_SUCCESS) return -1;
    if (g4_minsky_set_device_state(rt, new_pos, 0) != 0) return -1;
    if (cuEventRecord(mtp->ev_r1, st) != CUDA_SUCCESS) return -1;
    mtp->has_pending_rb_ev = 1;
  }

  // 6. Save exact accepted hidden state (row `a`) for next round's draft step d=0!
  {
    int H = rt->meta.hp.n_embd;
    CUdeviceptr src_base = mtp->use_pre_norm_hidden ? rt->d_x : rt->d_x_norm;
    CUdeviceptr src_row = src_base + (uint64_t)a * (uint64_t)H * 4ull;
    if (cuMemcpyDtoDAsync(mtp->d_anchor_h, src_row, (size_t)H * 4u, st) != CUDA_SUCCESS) return -1;
  }

  *io_anchor_tok = bonus;

  if (out_stats) {
    float d_ms = 0.0f, v_ms = 0.0f;
    cuEventElapsedTime(&d_ms, mtp->ev_d0, mtp->ev_d1);
    cuEventElapsedTime(&v_ms, mtp->ev_d1, mtp->ev_v1);
    out_stats->draft_ms = (double)d_ms;
    out_stats->verify_ms = (double)v_ms;
    out_stats->rollback_us = (double)prev_rb_ms * 1000.0;
    out_stats->drafted = K;
    out_stats->accepted = a;
    out_stats->emitted = a + 1;
    out_stats->extra_kv_bytes = 0;
  }
  return 0;
}

#endif // LLB_GEMMA4_MTP_H
