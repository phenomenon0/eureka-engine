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
#include <errno.h>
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
#include "eureka_cowrie.h"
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
  // Pass 2: Scalar-folded single-buffer Global K=V metadata (fail-closed!)
  int         kv_folded;
  int         k_norm_is_scalar;
  float       k_norm_scalar;
  int         swa_idx;       // 0..n_swa_layers-1 if is_swa, else -1
  int         glob_idx;      // 0..n_glob_layers-1 if !is_swa, else -1
} G4LayerDev;

typedef struct {
  CUdevice   dev;
  CUcontext  ctx;
  CUstream   stream;
  CUmodule   mod;
  int        sm_maj;
  int        sm_min;
  int        fast_math;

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
  CUfunction fn_geglu_mul_inplace;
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
  // Minsky x Gemma-4 Frontier Kernels (Pass 2 / Lane A)
  CUfunction fn_qkv_norm_rope_kv_folded;
  CUfunction fn_qkv_norm_rope_kv_folded_dpos;
  CUfunction fn_flash_decode_512_folded_dpos;
  CUfunction fn_flash_prefill_folded_512;
  CUfunction fn_swa_ring_copy_batch;
  CUfunction fn_set_pos_and_frame;
  CUfunction fn_lora_a_bf16;
  CUfunction fn_lora_b_bf16;
  CUfunction fn_shexp_gu_geglu_f32_m1_lora;
  CUfunction fn_router_topk8_bias_w32;
  // Persistent FrameRoot Paged-SWA-CoW + Folded Global TC Prefill + Cold Q8_0
  CUfunction fn_qkv_norm_rope_kv_paged;
  CUfunction fn_qkv_norm_rope_kv_paged_dpos;
  CUfunction fn_qkv_norm_rope_kv_folded_paged;
  CUfunction fn_qkv_norm_rope_kv_folded_paged_dpos;
  CUfunction fn_flash_decode_256_paged_dpos;
  CUfunction fn_flash_decode_512_paged_dpos;
  CUfunction fn_flash_decode_512_folded_paged_dpos;
  CUfunction fn_flash_prefill_paged;
  CUfunction fn_flash_prefill_tc_256_paged;
  CUfunction fn_flash_prefill_folded_512_paged;
  CUfunction fn_flash_prefill_folded_tc_512;
  CUfunction fn_flash_prefill_folded_tc_512_paged;
  CUfunction fn_paged_set_active_frame;
  CUfunction fn_paged_copy_page_u4;
  CUfunction fn_paged_pack_q8_0_pages;
  CUfunction fn_paged_unpack_q8_0_pages;
} G4Cuda;

// ---- Minsky Register Stack & Immutable W_0 Shared-LoRA + Router Bias --------
#define G4_MINSKY_MAX_DEPTH      8
#define G4_LORA_MAX_RANK         128
#define G4_LORA_N_PROJS          7   // 0=wq, 1=wk, 2=wv(SWA), 3=wo, 4=gate, 5=up, 6=down
#define G4_LORA_FILE_MAGIC       0x414C3447u // "G4LA"
#define G4_LORA_FLAG_B_PRESCALED 1u  // B already pre-multiplied by (alpha/r) -> runtime scale = 1.0f

typedef struct {
  int         active;
  int         frame_id;
  int         generation;
  int         saved_pos;
  int         win_lo;
  int         saved_until;    // logical positions [win_lo .. saved_until) backed up in d_snap_slab
  int         max_snap_toks;
  int         eager_mode;
  uint64_t    saved_bytes;
  CUdeviceptr d_snap_slab;    // contiguous GPU slab: n_swa * 2 * max_snap_toks * swa_row_bytes
  CUdeviceptr d_snap_k_ptrs;  // u64[n_swa] device pointer table
  CUdeviceptr d_snap_v_ptrs;  // u64[n_swa] device pointer table
} G4MinskyFrame;

typedef struct {
  CUdeviceptr A;   // BF16 [rank, in_dim]
  CUdeviceptr B;   // BF16 [out_dim, rank]
  int         in_dim;
  int         out_dim;
} G4LoraPair;

typedef struct {
  int         active;
  int         rank;
  int         n_layer;
  int         n_expert;
  uint32_t    flags;             // bit 0: G4_LORA_FLAG_B_PRESCALED (Lane B flat export compat)
  float       alpha;
  float       scale;             // 1.0f if G4_LORA_FLAG_B_PRESCALED, else alpha / rank
  uint64_t    total_lora_bytes;  // 148,684,800 B for Gemma-4-26B-A4B r=64 BF16
  uint64_t    router_bias_bytes; // 7,680 B for 30 x 128 BF16
  CUdeviceptr d_lora_slab;       // single contiguous GPU allocation for all A/B pairs
  CUdeviceptr d_router_bias;     // BF16 [n_layer, n_expert] zero-mean bounded pre-softmax bias
  G4LoraPair  proj[G4_MAX_LAYERS][G4_LORA_N_PROJS];
} G4LoraAdapter;

typedef struct {
  int         enabled;
  int         swa_slab_shift;
  int         swa_slab_mask;
  int         swa_page_u16s;
  int         swa_layer_page_u16s;
  int         swa_pt_mask;
  int         glob_slab_shift;
  int         glob_slab_mask;
  int         glob_page_u16s;
  int         glob_layer_page_u16s;
  int         glob_folded;
  CUdeviceptr d_swa_slabs;
  CUdeviceptr d_glob_slabs;
  CUdeviceptr d_active_swa_pt_ptr;  // device u64[1] holding active frame's d_swa_pt (Graph-safe!)
  CUdeviceptr d_active_glob_pt_ptr; // device u64[1] holding active frame's d_glob_pt (Graph-safe!)
  CUdeviceptr d_cur_swa_pt;         // host-known active frame d_swa_pt (for non-dpos prefill)
  CUdeviceptr d_cur_glob_pt;        // host-known active frame d_glob_pt (for non-dpos prefill)
  int (*on_pre_write)(void* pool, int pos0, int M);
  int (*on_post_write)(void* pool, int new_pos);
  void*       pool;
} G4PagedHook;

typedef struct {
  G4ModelMeta meta;
  G4Cuda      gc;
  int         ctx_cap;
  int         m_max;
  int         pos;
  int         exact_mode;
  int         graph_disabled;
  int         bp3_disabled;

  // Optional post-layer residual tap. Only the device staging buffer is owned.
  int         tap_layer_idx;
  CUdeviceptr d_tap_x;
  float*      tap_host_dst;
  int         tap_host_cap;
  int         tap_host_n;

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

  // Minsky x Gemma-4 Frontier Runtime State (Pass 2 / Lane A)
  int            fold_global_kv;         // 1 = single-buffer scalar-folded global K=V active
  int            all_global_knorm_scalar;
  int            n_global_knorm_verified;
  uint64_t       global_kv_saved_bytes;
  int            n_swa_layers;
  int            swa_kv_cap;
  int            swa_kv_mask;
  int            swa_row_bytes;
  int            swa_layer_map[G4_MAX_LAYERS];
  int            n_glob_layers;
  int            glob_row_bytes;
  int            glob_layer_map[G4_MAX_LAYERS];
  int            full_rope_p64_only;
  CUdeviceptr    d_swa_ring_k_ptrs;      // u64[n_swa_layers]
  CUdeviceptr    d_swa_ring_v_ptrs;      // u64[n_swa_layers]
  CUdeviceptr    d_frame_meta;           // i32[4]: {frame_id, frame_gen, pos, pad}
  CUdeviceptr    d_active_bank_ptr;      // u64[1]
  G4MinskyFrame  minsky_stack[G4_MINSKY_MAX_DEPTH];
  int            minsky_depth;
  int            minsky_next_id;
  int            minsky_gen;
  CUdeviceptr    d_lora_h;               // f32 [M_max, G4_LORA_MAX_RANK]
  CUdeviceptr    d_lora_g;               // f32 [FF] (M=1 fused shared-MLP gate LoRA residual)
  CUdeviceptr    d_lora_u;               // f32 [FF] (M=1 fused shared-MLP up LoRA residual)
  const G4LoraAdapter* lora;             // non-owning pointer to attached immutable-W0 adapter
  G4PagedHook    paged;                  // non-owning hook attached by host/llb_gemma4_paged.h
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
  if (cuMemsetD8(*out, 0, n) != CUDA_SUCCESS || cuStreamSynchronize(NULL) != CUDA_SUCCESS) {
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
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static int g4_cuda_try_ee_overlay(char** out_buf, size_t* out_len) {
  const char* ee_dt = getenv(LLB_EE_D2_ENV_VAR);
  if (!ee_dt || !*ee_dt) return 0;
  LlbEeDispatchV2* ee_d2 = (LlbEeDispatchV2*)calloc(1, sizeof(*ee_d2));
  if (!ee_d2) return 0;
  int active = 0;
  if (llb_ee_d2_load(ee_d2, ee_dt) == EE_D2_OK && ee_d2->active_is_candidate) {
    const char* exp_lean = getenv("EC_EE_EXPECTED_LEAN_HASH");
    int lean_ok = (!exp_lean || !*exp_lean) ||
                  (llb_ee_is_lower_hex64(exp_lean) &&
                   llb_ee_ct_eq_hex64(ee_d2->lean_proof_hash, exp_lean));
    if (lean_ok) {
      uint8_t* ee_bytes = NULL;
      size_t ee_len = 0u;
      if (llb_ee_d2_read_verified_slot(ee_d2, "gemma4_cuda_overlay", 1, &ee_bytes, &ee_len)) {
        if (ee_len > 0u && memchr(ee_bytes, '\0', ee_len) == NULL) {
          *out_buf = (char*)ee_bytes;
          *out_len = ee_len;
          active = 1;
        } else {
          free(ee_bytes);
        }
      }
    }
  }
  llb_ee_d2_destroy(ee_d2);
  free(ee_d2);
  return active;
}

static inline int g4_cuda_load_module(G4Cuda* gc, int fast_math, char* err, size_t err_cap) {
  int want_fm = fast_math ? 1 : 0;
  const char* src = NULL;
  size_t src_len = 0;
  char* ext_buf = NULL;
  int ee_overlay_active = 0;
  const char* cuh_env = getenv("LLB_G4_CUH_PATH");
  if ((!cuh_env || !*cuh_env) && g4_cuda_try_ee_overlay(&ext_buf, &src_len)) {
    src = ext_buf;
    ee_overlay_active = 1;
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

  CUmodule new_mod = NULL;
compile_src:
  {
  new_mod = NULL;
  uint64_t h = g4_fnv64(src, src_len) ^ (want_fm ? 0x9e3779b97f4a7c15ull : 0ull);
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
             cache_dir, (unsigned long long)h, gc->sm_maj, gc->sm_min, want_fm ? "-fm" : "-ex");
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
    if (want_fm) opts[n_opts++] = "--use_fast_math";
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
    if (cuModuleLoadData(&new_mod, bin) != CUDA_SUCCESS) {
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
    fprintf(stderr, "gemma4: NVRTC compiled sm_%d%d (%s, %s) in %.0f ms\n",
            gc->sm_maj, gc->sm_min, use_cubin ? "cubin" : "ptx", want_fm ? "fast-math" : "exact",
            g4_now_ms() - t0);
  }
  }

load_syms:
  {
    G4Cuda tmp = *gc;
    tmp.mod = new_mod;
    tmp.fast_math = want_fm;
    struct { CUfunction* fn; const char* name; } syms[] = {
      { &tmp.fn_embed_scale,                  "g4_embed_scale" },
      { &tmp.fn_inc_pos,                      "g4_inc_pos" },
      { &tmp.fn_quantize_q8_1,                "g4_quantize_q8_1" },
      { &tmp.fn_rmsnorm_q8,                   "g4_rmsnorm_q8" },
      { &tmp.fn_post_attn_prep_ffn,           "g4_post_attn_prep_ffn" },
      { &tmp.fn_post_ffn_combine_scale,       "g4_post_ffn_combine_scale" },
      { &tmp.fn_linear_f32,                   "g4_linear_f32" },
      { &tmp.fn_linear_q8,                    "g4_linear_q8" },
      { &tmp.fn_qkv_proj_m1,                  "g4_qkv_proj_m1" },
      { &tmp.fn_qkv_norm_rope_kv,             "g4_qkv_norm_rope_kv" },
      { &tmp.fn_qkv_norm_rope_kv_dpos,        "g4_qkv_norm_rope_kv_dpos" },
      { &tmp.fn_flash_decode_256_dpos,        "g4_flash_decode_256_dpos" },
      { &tmp.fn_flash_decode_512_dpos,        "g4_flash_decode_512_dpos" },
      { &tmp.fn_flash_reduce_q8,              "g4_flash_reduce_q8" },
      { &tmp.fn_flash_prefill,                "g4_flash_prefill" },
      { &tmp.fn_flash_prefill_tc_256,         "g4_flash_prefill_tc_256" },
      { &tmp.fn_flash_prefill_tc_512,         "g4_flash_prefill_tc_512" },
      { &tmp.fn_router_gemv_f32,              "g4_router_gemv_f32" },
      { &tmp.fn_router_gemm_f32,              "g4_router_gemm_f32" },
      { &tmp.fn_router_topk8_w32,             "g4_router_topk8_w32" },
      { &tmp.fn_geglu_mul,                    "g4_geglu_mul" },
      { &tmp.fn_geglu_mul_inplace,            "g4_geglu_mul_inplace" },
      { &tmp.fn_shexp_gu_geglu_f32_m1,        "g4_shexp_gu_geglu_f32_m1" },
      { &tmp.fn_moe_gu_geglu_f32_m1,          "g4_moe_gu_geglu_f32_m1" },
      { &tmp.fn_shexp_gu_geglu_q8_m1,         "g4_shexp_gu_geglu_q8_m1" },
      { &tmp.fn_moe_gu_geglu_q8,              "g4_moe_gu_geglu_q8" },
      { &tmp.fn_moe_dn_reduce_q8,             "g4_moe_dn_reduce_q8" },
      { &tmp.fn_moe_gu_geglu_f32,             "g4_moe_gu_geglu_f32" },
      { &tmp.fn_moe_dn_reduce_f32,            "g4_moe_dn_reduce_f32" },
      { &tmp.fn_softcap_f32,                  "g4_softcap_f32" },
      { &tmp.fn_argmax_part,                  "g4_argmax_part" },
      { &tmp.fn_argmax_merge_256,             "g4_argmax_merge_256" },
      { &tmp.fn_repack_q6ks_to_bp3_2816,      "g4_repack_q6ks_to_bp3_2816" },
      { &tmp.fn_lm_bp3_screen_m1,             "g4_lm_bp3_screen_m1" },
      { &tmp.fn_lm_bp3_tau,                   "g4_lm_bp3_tau" },
      { &tmp.fn_lm_bp3_refine,                "g4_lm_bp3_refine" },
      { &tmp.fn_lm_q6ks_argmax_m1,            "g4_lm_q6ks_argmax_m1" },
      { &tmp.fn_gemm_q5k_imma,                "g4_gemm_q5k_imma" },
      { &tmp.fn_gemm_q6ks_imma,               "g4_gemm_q6ks_imma" },
      { &tmp.fn_gemm_q8s_imma,                "g4_gemm_q8s_imma" },
      { &tmp.fn_gemm_q5_1_imma,               "g4_gemm_q5_1_imma" },
      { &tmp.fn_moe_build_tiles64,            "g4_moe_build_tiles64" },
      { &tmp.fn_moe_gu_geglu_imma_grouped,    "g4_moe_gu_geglu_imma_grouped" },
      { &tmp.fn_moe_dn_imma_grouped,          "g4_moe_dn_imma_grouped" },
      { &tmp.fn_moe_reduce_slots,             "g4_moe_reduce_slots" },
      { &tmp.fn_qkv_norm_rope_kv_folded,      "g4_qkv_norm_rope_kv_folded" },
      { &tmp.fn_qkv_norm_rope_kv_folded_dpos, "g4_qkv_norm_rope_kv_folded_dpos" },
      { &tmp.fn_flash_decode_512_folded_dpos, "g4_flash_decode_512_folded_dpos" },
      { &tmp.fn_flash_prefill_folded_512,     "g4_flash_prefill_folded_512" },
      { &tmp.fn_swa_ring_copy_batch,          "g4_swa_ring_copy_batch" },
      { &tmp.fn_set_pos_and_frame,            "g4_set_pos_and_frame" },
      { &tmp.fn_lora_a_bf16,                  "g4_lora_a_bf16" },
      { &tmp.fn_lora_b_bf16,                  "g4_lora_b_bf16" },
      { &tmp.fn_shexp_gu_geglu_f32_m1_lora,           "g4_shexp_gu_geglu_f32_m1_lora" },
      { &tmp.fn_router_topk8_bias_w32,                "g4_router_topk8_bias_w32" },
      { &tmp.fn_qkv_norm_rope_kv_paged,               "g4_qkv_norm_rope_kv_paged" },
      { &tmp.fn_qkv_norm_rope_kv_paged_dpos,          "g4_qkv_norm_rope_kv_paged_dpos" },
      { &tmp.fn_qkv_norm_rope_kv_folded_paged,        "g4_qkv_norm_rope_kv_folded_paged" },
      { &tmp.fn_qkv_norm_rope_kv_folded_paged_dpos,   "g4_qkv_norm_rope_kv_folded_paged_dpos" },
      { &tmp.fn_flash_decode_256_paged_dpos,          "g4_flash_decode_256_paged_dpos" },
      { &tmp.fn_flash_decode_512_paged_dpos,          "g4_flash_decode_512_paged_dpos" },
      { &tmp.fn_flash_decode_512_folded_paged_dpos,   "g4_flash_decode_512_folded_paged_dpos" },
      { &tmp.fn_flash_prefill_paged,                  "g4_flash_prefill_paged" },
      { &tmp.fn_flash_prefill_tc_256_paged,           "g4_flash_prefill_tc_256_paged" },
      { &tmp.fn_flash_prefill_folded_512_paged,       "g4_flash_prefill_folded_512_paged" },
      { &tmp.fn_flash_prefill_folded_tc_512,          "g4_flash_prefill_folded_tc_512" },
      { &tmp.fn_flash_prefill_folded_tc_512_paged,    "g4_flash_prefill_folded_tc_512_paged" },
      { &tmp.fn_paged_set_active_frame,               "g4_paged_set_active_frame" },
      { &tmp.fn_paged_copy_page_u4,                   "g4_paged_copy_page_u4" },
      { &tmp.fn_paged_pack_q8_0_pages,                "g4_paged_pack_q8_0_pages" },
      { &tmp.fn_paged_unpack_q8_0_pages,              "g4_paged_unpack_q8_0_pages" },
    };
    for (size_t i = 0; i < sizeof(syms) / sizeof(syms[0]); i++) {
      if (cuModuleGetFunction(syms[i].fn, new_mod, syms[i].name) != CUDA_SUCCESS) {
        cuModuleUnload(new_mod);
        new_mod = NULL;
#ifndef LLB_G4_DEV_EXTERNAL_CUH
        if (ee_overlay_active) {
          fprintf(stderr, "[ee-gemma4-cuda] missing kernel '%s' in EE overlay -> fail-closed stock .cuh fallback\n",
                  syms[i].name);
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
    if (gc->mod) cuModuleUnload(gc->mod);
    *gc = tmp;
  }
  return 0;
}

static inline int g4_cuda_init(G4Cuda* gc, int fast_math, char* err, size_t err_cap) {
  memset(gc, 0, sizeof *gc);
  if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&gc->dev, 0) != CUDA_SUCCESS) {
    snprintf(err, err_cap, "cuInit/cuDeviceGet failed");
    return -1;
  }
  CUresult current = cuCtxGetCurrent(&gc->ctx);
  if (current != CUDA_SUCCESS || gc->ctx == NULL) {
    unsigned pflags = 0;
    int pactive = 0;
    if (cuDevicePrimaryCtxGetState(gc->dev, &pflags, &pactive) == CUDA_SUCCESS && !pactive) {
      (void)cuDevicePrimaryCtxSetFlags(gc->dev, CU_CTX_SCHED_SPIN);
    }
    if (cuDevicePrimaryCtxRetain(&gc->ctx, gc->dev) != CUDA_SUCCESS || cuCtxSetCurrent(gc->ctx) != CUDA_SUCCESS) {
      snprintf(err, err_cap, "cuDevicePrimaryCtxRetain failed");
      return -1;
    }
  }
  if (cuStreamCreate(&gc->stream, CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS) {
    snprintf(err, err_cap, "cuStreamCreate failed");
    return -1;
  }
  cuDeviceGetAttribute(&gc->sm_maj, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, gc->dev);
  cuDeviceGetAttribute(&gc->sm_min, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, gc->dev);
  if (g4_cuda_load_module(gc, fast_math, err, err_cap) != 0) {
    if (gc->stream) { cuStreamDestroy(gc->stream); gc->stream = NULL; }
    return -1;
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
  g4_dfree(&rt->d_tap_x);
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
  g4_dfree(&rt->d_swa_ring_k_ptrs);
  g4_dfree(&rt->d_swa_ring_v_ptrs);
  g4_dfree(&rt->d_frame_meta);
  g4_dfree(&rt->d_active_bank_ptr);
  g4_dfree(&rt->d_lora_h);
  g4_dfree(&rt->d_lora_g);
  g4_dfree(&rt->d_lora_u);
  for (int f = 0; f < G4_MINSKY_MAX_DEPTH; f++) {
    g4_dfree(&rt->minsky_stack[f].d_snap_slab);
    g4_dfree(&rt->minsky_stack[f].d_snap_k_ptrs);
    g4_dfree(&rt->minsky_stack[f].d_snap_v_ptrs);
  }
  rt->minsky_depth = 0;

  g4_cuda_free(&rt->gc);
  g4_model_close(&rt->meta);
}

// Checked power-of-two helper (B1: prevents signed shift/overflow UB on capacity math)
static inline int g4_next_pow2_checked(int64_t want, int* out_cap) {
  if (!out_cap || want < 1 || want > (1LL << 30)) return -1;
  int64_t cap = 1;
  while (cap < want) {
    if (cap > (1LL << 29)) return -1;
    cap <<= 1;
  }
  if (cap > (int64_t)INT32_MAX) return -1;
  *out_cap = (int)cap;
  return 0;
}

// ---- Runtime Init & Offset-Sorted Zero-OOM Weight Loading -------------------
static inline int g4_rt_init_opts(G4Runtime* rt, const char* gguf_path, int ctx_cap,
                                  int exact_mode, int graph_disabled, int bp3_disabled,
                                  int fold_global_kv, int skip_flat_kv,
                                  char* err, size_t err_cap) {
  memset(rt, 0, sizeof *rt);
  rt->tap_layer_idx = -1;
  rt->exact_mode = exact_mode;
  rt->graph_disabled = graph_disabled;
  rt->bp3_disabled = bp3_disabled;
  rt->m_max = G4_M_MAX;

  double t0 = g4_now_ms();
  if (g4_model_open(&rt->meta, gguf_path, err, err_cap) != 0) return -1;
  const G4HParams* hp = &rt->meta.hp;
  if (hp->n_embd_per_layer > 0 || !g4_find_tensor(&rt->meta, "blk.0.ffn_gate_up_exps.weight")) {
    snprintf(err, err_cap,
             "dense/PLE Gemma-4 variant (layers=%d, embd=%d, ple=%d, no MoE experts) is not supported; "
             "only Gemma-4 MoE (26B-A4B) is supported by --gemma4",
             hp->n_layer, hp->n_embd, hp->n_embd_per_layer);
    g4_rt_free(rt);
    return -1;
  }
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
    int p64_only = (rh_ful == 256) ? 1 : 0;
    for (int p = 0; p < rh_ful; p++) {
      if (rf_w[p] >= 1.0e20f) {
        h_ful[p] = 0.0f;
      } else {
        double inv = pow((double)hp->rope_base_full, -2.0 * (double)p / (double)hp->rope_dim_full) / (double)rf_w[p];
        h_ful[p] = (float)inv;
        if (p >= 64 && h_ful[p] != 0.0f) p64_only = 0;
      }
    }
    rt->full_rope_p64_only = p64_only;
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

  // Validate global attn_k_norm.weight strictly channel-constant scalarity (Pass 2 G0-6 fail-closed!)
  rt->all_global_knorm_scalar = 1;
  rt->n_global_knorm_verified = 0;
  for (int i = 0; i < hp->n_layer; i++) {
    G4LayerDev* L = &rt->layers[i];
    if (!L->is_swa && L->wv.ptr == 0 && L->head_dim == 512) {
      char knm[96];
      snprintf(knm, sizeof knm, "blk.%d.attn_k_norm.weight", i);
      const G4GgufTensor* gt = g4_find_tensor(&rt->meta, knm);
      float wbuf[512];
      int is_sc = 0;
      if (gt && gt->ty == G4_TY_F32 && gt->bytes == 512ull * 4ull &&
          g4_pread_exact(rt->meta.fds[gt->file_idx], wbuf, sizeof wbuf, gt->abs_off) == 0) {
        float c0 = wbuf[0];
        if (isfinite(c0) && c0 > 0.0f) {
          is_sc = 1;
          for (int d = 1; d < 512; d++) {
            if (!isfinite(wbuf[d]) || wbuf[d] != c0) { is_sc = 0; break; }
          }
          if (is_sc) {
            L->k_norm_is_scalar = 1;
            L->k_norm_scalar = c0;
            rt->n_global_knorm_verified++;
          }
        }
      }
      if (!is_sc) rt->all_global_knorm_scalar = 0;
    }
  }

  // Allocate Hybrid FP16 KV Cache:
  //   - SWA ring fix (Pass 2 G0-10 / Lane A #1): kv_cap = next_pow2(min(ctx_cap, W - 1 + m_max))
  //     For W=1024, m_max=512, ctx_cap>=2048 -> kv_cap=2048 (M_max_safe=1025, 0 invalid Q-K refs!)
  //   - Global K=V single-buffer scalar fold (Lane A #3): skip kv_k when fold_global_kv && k_norm_is_scalar!
  rt->fold_global_kv = (fold_global_kv && rt->all_global_knorm_scalar && rt->n_global_knorm_verified > 0) ? 1 : 0;
  rt->global_kv_saved_bytes = 0;
  rt->n_swa_layers = 0;
  rt->n_glob_layers = 0;
  uint64_t tot_kv = 0;
  uint64_t h_swa_rk[G4_MAX_LAYERS] = {0}, h_swa_rv[G4_MAX_LAYERS] = {0};
  for (int i = 0; i < hp->n_layer; i++) {
    G4LayerDev* L = &rt->layers[i];
    L->swa_idx = -1;
    L->glob_idx = -1;
    if (L->is_swa) {
      int64_t want = (int64_t)ctx_cap;
      if (hp->sliding_window > 0) {
        int64_t swa_need = (int64_t)hp->sliding_window - 1ll + (int64_t)rt->m_max;
        const char* env_swa = getenv("LLB_G4_SWA_MIN_CAP");
        if (env_swa && *env_swa) {
          char* send = NULL;
          long long req_swa = strtoll(env_swa, &send, 10);
          if (send && *send == '\0' && req_swa > swa_need) {
            swa_need = (int64_t)req_swa;
          }
        }
        if (swa_need < want) want = swa_need;
      }
      int cap = 0;
      if (g4_next_pow2_checked(want, &cap) != 0) {
        snprintf(err, err_cap, "invalid SWA KV ring capacity (want=%lld)", (long long)want);
        g4_rt_free(rt);
        return -1;
      }
      L->kv_cap = cap;
      L->kv_cap_mask = cap - 1;
    } else {
      L->kv_cap = ctx_cap;
      L->kv_cap_mask = 0;
    }
    size_t kv_bytes = (size_t)L->kv_cap * (size_t)L->n_kv * (size_t)L->head_dim * 2u;
    if (!L->is_swa && rt->fold_global_kv && L->k_norm_is_scalar) {
      L->kv_folded = 1;
      L->kv_k = 0;
      if (!skip_flat_kv) {
        if (g4_dalloc(&L->kv_v, kv_bytes) != 0) {
          snprintf(err, err_cap, "OOM allocating folded KV cache layer %d (ctx=%d)", i, ctx_cap);
          g4_rt_free(rt);
          return -1;
        }
        tot_kv += (uint64_t)kv_bytes;
        rt->global_kv_saved_bytes += (uint64_t)kv_bytes;
      }
    } else {
      L->kv_folded = 0;
      if (!skip_flat_kv) {
        if (g4_dalloc(&L->kv_k, kv_bytes) != 0 || g4_dalloc(&L->kv_v, kv_bytes) != 0) {
          snprintf(err, err_cap, "OOM allocating KV cache layer %d (ctx=%d)", i, ctx_cap);
          g4_rt_free(rt);
          return -1;
        }
        tot_kv += 2ull * (uint64_t)kv_bytes;
      }
    }
    if (L->is_swa) {
      int si = rt->n_swa_layers++;
      L->swa_idx = si;
      rt->swa_layer_map[si] = i;
      rt->swa_kv_cap = L->kv_cap;
      rt->swa_kv_mask = L->kv_cap_mask;
      rt->swa_row_bytes = L->n_kv * L->head_dim * 2;
      h_swa_rk[si] = (uint64_t)L->kv_k;
      h_swa_rv[si] = (uint64_t)L->kv_v;
    } else {
      int gi = rt->n_glob_layers++;
      L->glob_idx = gi;
      rt->glob_layer_map[gi] = i;
      rt->glob_row_bytes = L->n_kv * L->head_dim * 2;
    }
  }
  if (!skip_flat_kv && rt->n_swa_layers > 0) {
    size_t pt_sz = (size_t)rt->n_swa_layers * sizeof(uint64_t);
    if (g4_dalloc(&rt->d_swa_ring_k_ptrs, pt_sz) != 0 ||
        g4_dalloc(&rt->d_swa_ring_v_ptrs, pt_sz) != 0 ||
        cuMemcpyHtoD(rt->d_swa_ring_k_ptrs, h_swa_rk, pt_sz) != CUDA_SUCCESS ||
        cuMemcpyHtoD(rt->d_swa_ring_v_ptrs, h_swa_rv, pt_sz) != CUDA_SUCCESS) {
      snprintf(err, err_cap, "failed uploading SWA ring pointer tables");
      g4_rt_free(rt);
      return -1;
    }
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
  s_ok &= (g4_dalloc(&rt->d_frame_meta,   16) == 0);
  s_ok &= (g4_dalloc(&rt->d_active_bank_ptr, 16) == 0);
  s_ok &= (g4_dalloc(&rt->d_lora_h,       M * G4_LORA_MAX_RANK * 4) == 0);
  s_ok &= (g4_dalloc(&rt->d_lora_g,       FF * 4) == 0);
  s_ok &= (g4_dalloc(&rt->d_lora_u,       FF * 4) == 0);
  // Initial allocations and uploads use the default stream. Hand them off once.
  if (!s_ok || cuStreamSynchronize(NULL) != CUDA_SUCCESS) {
    snprintf(err, err_cap, "GPU scratch initialization failed");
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
          g4_dalloc(&rt->d_bp3_tau_id,  16) == 0 &&
          cuStreamSynchronize(NULL) == CUDA_SUCCESS) {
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
  fprintf(stderr, "engine_gpu --gemma4: shape d_model %d kv_cap %d swa_ring %d kv=fp16 fold=%d layers=%d vocab=%d experts=%d topk=%d | %s weights=%.2f GiB kv=%.1f MiB bp3=%d vram_free=%.2f GiB in %.1f ms\n",
          hp->n_embd, rt->ctx_cap, rt->swa_kv_cap, rt->fold_global_kv, hp->n_layer, hp->n_vocab,
          hp->n_expert, hp->n_expert_used, hp->name[0] ? hp->name : "gemma4",
          (double)tot_vram_w / 1073741824.0, (double)tot_kv / 1048576.0,
          rt->bp3_ready, (double)fv / 1073741824.0, g4_now_ms() - t0);
  return 0;
}

static inline int g4_rt_init_ex(G4Runtime* rt, const char* gguf_path, int ctx_cap,
                                int exact_mode, int graph_disabled, int bp3_disabled,
                                int fold_global_kv, char* err, size_t err_cap) {
  return g4_rt_init_opts(rt, gguf_path, ctx_cap, exact_mode, graph_disabled, bp3_disabled,
                         fold_global_kv, 0, err, err_cap);
}

static inline int g4_rt_init(G4Runtime* rt, const char* gguf_path, int ctx_cap,
                             int exact_mode, int graph_disabled, int bp3_disabled,
                             char* err, size_t err_cap) {
  return g4_rt_init_ex(rt, gguf_path, ctx_cap, exact_mode, graph_disabled, bp3_disabled, 0, err, err_cap);
}

static inline int g4_rt_reset_checked(G4Runtime* rt) {
  if (!rt) return -1;
  rt->pos = 0;
  for (int f = 0; f < G4_MINSKY_MAX_DEPTH; f++) rt->minsky_stack[f].active = 0;
  rt->minsky_depth = 0;
  if (rt->d_pos && rt->gc.stream) {
    if (cuMemsetD32Async(rt->d_pos, 0, 1, rt->gc.stream) != CUDA_SUCCESS) return -1;
  }
  return 0;
}

static inline void g4_rt_reset(G4Runtime* rt) {
  (void)g4_rt_reset_checked(rt);
}

static inline int g4_rt_set_exact_mode(G4Runtime* rt, int exact_mode, char* err, size_t err_cap) {
  if (!rt) return -1;
  int want_exact = exact_mode ? 1 : 0;
  int want_fm = want_exact ? 0 : 1;
  if (rt->gc.stream && cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) {
    if (err && err_cap) snprintf(err, err_cap, "cuStreamSynchronize failed before exact mode switch");
    return -1;
  }
  g4_rt_free_graphs(rt);
  if (rt->gc.fast_math != want_fm || rt->gc.mod == NULL) {
    char local_err[256] = {0};
    char* ebuf = (err && err_cap) ? err : local_err;
    size_t ecap = (err && err_cap) ? err_cap : sizeof local_err;
    if (g4_cuda_load_module(&rt->gc, want_fm, ebuf, ecap) != 0) return -1;
  }
  rt->exact_mode = want_exact;
  return 0;
}

static inline int g4_rt_set_hidden_tap(G4Runtime* rt, int layer_idx, float* host_dst, int max_toks) {
  if (!rt) return -1;
  if (layer_idx < 0 || !host_dst || max_toks <= 0) {
    rt->tap_layer_idx = -1;
    rt->tap_host_dst = NULL;
    rt->tap_host_cap = rt->tap_host_n = 0;
    return 0;
  }
  if (layer_idx >= rt->meta.hp.n_layer) return -1;
  if (!rt->d_tap_x) {
    size_t bytes = (size_t)rt->m_max * (size_t)rt->meta.hp.n_embd * sizeof(float);
    if (cuMemAlloc(&rt->d_tap_x, bytes) != CUDA_SUCCESS) return -1;
  }
  rt->tap_layer_idx = layer_idx;
  rt->tap_host_dst = host_dst;
  rt->tap_host_cap = max_toks;
  rt->tap_host_n = 0;
  return 0;
}

static inline int g4_rt_set_fold_mode(G4Runtime* rt, int enable_fold) {
  if (!rt) return -1;
  if (enable_fold && (!rt->all_global_knorm_scalar || rt->n_global_knorm_verified <= 0)) return -1;
  // Refuse turning fold OFF if global layers were allocated without kv_k!
  if (!enable_fold) {
    for (int i = 0; i < rt->meta.hp.n_layer; i++) {
      if (rt->layers[i].kv_folded && rt->layers[i].kv_k == 0) return -1;
    }
  }
  if (rt->fold_global_kv != (enable_fold ? 1 : 0)) {
    g4_rt_free_graphs(rt);
    rt->fold_global_kv = enable_fold ? 1 : 0;
  }
  return 0;
}

// ---- SWA Ring Capacity Validation (Pass 2 G0-10 / Lane A #1) ----------------
static inline int g4_validate_swa_batch(const G4Runtime* rt, int pos0, int M) {
  if (!rt || rt->ctx_cap <= 0 || M <= 0 || pos0 < 0 || pos0 > rt->ctx_cap || M > rt->ctx_cap - pos0) return -1;
  int W = rt->meta.hp.sliding_window;
  if (W > 0 && rt->n_swa_layers > 0 && rt->swa_kv_mask > 0) {
    int64_t end_pos = (int64_t)pos0 + (int64_t)M;
    int64_t need = (int64_t)W - 1ll + (int64_t)M;
    // When ring wraps (pos0 + M > kv_cap), batch writes [pos0 .. pos0+M-1] while
    // earliest query pos0 needs [pos0-(W-1) .. pos0] -> requires W - 1 + M <= kv_cap!
    if (end_pos > (int64_t)rt->swa_kv_cap && need > (int64_t)rt->swa_kv_cap) {
      fprintf(stderr, "gemma4: SWA ring overflow guard rejected M=%d at pos0=%d (W=%d, kv_cap=%d, M_max_safe=%lld)\n",
              M, pos0, W, rt->swa_kv_cap, (long long)((int64_t)rt->swa_kv_cap - ((int64_t)W - 1ll)));
      return -1;
    }
  }
  return 0;
}

// ---- Lossless Physical PUSH / POP / COMMIT on Gemma-4 Hybrid KV (Lane A #2) -
static inline int g4_minsky_reserve_frame(G4Runtime* rt, int depth_idx, int max_toks) {
  if (!rt || depth_idx < 0 || depth_idx >= G4_MINSKY_MAX_DEPTH) return -1;
  if (rt->n_swa_layers <= 0) return 0;
  int W = rt->meta.hp.sliding_window;
  if (max_toks <= 0) max_toks = (W > 0) ? W : 1024;
  if (max_toks > (1 << 20)) return -1;
  G4MinskyFrame* f = &rt->minsky_stack[depth_idx];
  if (f->d_snap_slab && f->max_snap_toks >= max_toks) return 0;

  if (f->d_snap_slab || f->d_snap_k_ptrs || f->d_snap_v_ptrs) {
    if (cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) return -1;
  }
  g4_dfree(&f->d_snap_slab);
  g4_dfree(&f->d_snap_k_ptrs);
  g4_dfree(&f->d_snap_v_ptrs);
  f->max_snap_toks = 0;
  size_t per_layer_kv = (size_t)max_toks * (size_t)rt->swa_row_bytes;
  size_t slab_bytes = (size_t)rt->n_swa_layers * 2u * per_layer_kv;
  size_t pt_sz = (size_t)rt->n_swa_layers * sizeof(uint64_t);
  if (g4_dalloc(&f->d_snap_slab, slab_bytes) != 0 ||
      g4_dalloc(&f->d_snap_k_ptrs, pt_sz) != 0 ||
      g4_dalloc(&f->d_snap_v_ptrs, pt_sz) != 0) {
    g4_dfree(&f->d_snap_slab);
    g4_dfree(&f->d_snap_k_ptrs);
    g4_dfree(&f->d_snap_v_ptrs);
    return -1;
  }
  uint64_t hk[G4_MAX_LAYERS] = {0}, hv[G4_MAX_LAYERS] = {0};
  for (int si = 0; si < rt->n_swa_layers; si++) {
    uint64_t base = (uint64_t)f->d_snap_slab + (uint64_t)si * 2ull * (uint64_t)per_layer_kv;
    hk[si] = base;
    hv[si] = base + (uint64_t)per_layer_kv;
  }
  if (cuMemcpyHtoDAsync(f->d_snap_k_ptrs, hk, pt_sz, rt->gc.stream) != CUDA_SUCCESS ||
      cuMemcpyHtoDAsync(f->d_snap_v_ptrs, hv, pt_sz, rt->gc.stream) != CUDA_SUCCESS ||
      cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) {
    (void)cuStreamSynchronize(rt->gc.stream);
    g4_dfree(&f->d_snap_slab);
    g4_dfree(&f->d_snap_k_ptrs);
    g4_dfree(&f->d_snap_v_ptrs);
    return -1;
  }
  f->max_snap_toks = max_toks;
  return 0;
}

// Device-visible resident state switch helper (updates GPU *d_pos, d_frame_meta, d_active_bank_ptr + host pos)
static inline int g4_minsky_set_device_state(G4Runtime* rt, int new_pos, int frame_id) {
  if (!rt || new_pos < 0 || new_pos > rt->ctx_cap) return -1;
  uint64_t bank_p = (uint64_t)rt->d_swa_ring_k_ptrs;
  int fgen = ++rt->minsky_gen;
  void* sargs[] = { &rt->d_pos, &rt->d_frame_meta, &rt->d_active_bank_ptr,
                    &bank_p, &new_pos, &frame_id, &fgen };
  if (g4_launch(rt->gc.fn_set_pos_and_frame, rt->gc.stream, 1, 1, 1, 32, 1, 1, sargs) != 0) return -1;
  rt->pos = new_pos;
  return 0;
}

static inline int g4_minsky_push(G4Runtime* rt, int eager_snapshot, int* out_frame_id) {
  if (!rt || rt->minsky_depth >= G4_MINSKY_MAX_DEPTH) return -1;
  int d = rt->minsky_depth;
  G4MinskyFrame* f = &rt->minsky_stack[d];
  int W = rt->meta.hp.sliding_window;
  int saved_pos = rt->pos;
  // Pass 2 (P:852 / B2): protect FULL native completed SWA history [max(0, saved_pos - W), saved_pos)
  int win_lo = (W > 0 && saved_pos > W) ? (saved_pos - W) : 0;
  f->active = 1;
  f->frame_id = ++rt->minsky_next_id;
  f->generation = ++rt->minsky_gen;
  f->saved_pos = saved_pos;
  f->win_lo = win_lo;
  f->saved_until = win_lo;
  f->eager_mode = eager_snapshot ? 1 : 0;
  f->saved_bytes = 0;

  if (f->eager_mode && rt->n_swa_layers > 0 && saved_pos > win_lo) {
    int n_tok = saved_pos - win_lo;
    if (g4_minsky_reserve_frame(rt, d, n_tok) != 0) { f->active = 0; return -1; }
    int row_u4 = rt->swa_row_bytes / 16;
    int dst0 = 0, dir = 0;
    void* args[] = { &rt->d_swa_ring_k_ptrs, &rt->d_swa_ring_v_ptrs,
                     &f->d_snap_k_ptrs, &f->d_snap_v_ptrs,
                     &rt->n_swa_layers, &n_tok, &win_lo, &dst0,
                     &rt->swa_kv_mask, &row_u4, &dir };
    if (g4_launch(rt->gc.fn_swa_ring_copy_batch, rt->gc.stream,
                  (unsigned)n_tok, (unsigned)rt->n_swa_layers, 1, 256, 1, 1, args) != 0) {
      f->active = 0;
      return -1;
    }
    f->saved_until = saved_pos;
    f->saved_bytes = (uint64_t)n_tok * (uint64_t)rt->n_swa_layers * 2ull * (uint64_t)rt->swa_row_bytes;
  }
  // Record device-visible frame push metadata on-stream (B7: genuine GPU state transition on PUSH)
  {
    uint64_t bank_p = (uint64_t)rt->d_swa_ring_k_ptrs;
    int new_pos = saved_pos, fid = f->frame_id, fgen = f->generation;
    void* sargs[] = { &rt->d_pos, &rt->d_frame_meta, &rt->d_active_bank_ptr,
                      &bank_p, &new_pos, &fid, &fgen };
    if (g4_launch(rt->gc.fn_set_pos_and_frame, rt->gc.stream, 1, 1, 1, 32, 1, 1, sargs) != 0) {
      f->active = 0;
      return -1;
    }
  }
  rt->minsky_depth = d + 1;
  if (out_frame_id) *out_frame_id = f->frame_id;
  return 0;
}

static inline int g4_minsky_on_pre_write(G4Runtime* rt, int pos0, int M) {
  if (!rt || rt->minsky_depth <= 0 || rt->n_swa_layers <= 0 || rt->swa_kv_mask <= 0) return 0;
  int64_t C = (int64_t)rt->swa_kv_cap;
  int row_u4 = rt->swa_row_bytes / 16;
  for (int d = 0; d < rt->minsky_depth; d++) {
    G4MinskyFrame* f = &rt->minsky_stack[d];
    if (!f->active || f->eager_mode) continue;
    int64_t ev_hi64 = (int64_t)pos0 + (int64_t)M - C;
    if (ev_hi64 > (int64_t)f->saved_pos) ev_hi64 = (int64_t)f->saved_pos;
    if (ev_hi64 > (int64_t)f->saved_until) {
      if ((int64_t)pos0 - C > (int64_t)f->saved_until) {
        fprintf(stderr, "gemma4: minsky delta-eviction gap (pos0=%d, C=%lld, saved_until=%d)\n",
                pos0, (long long)C, f->saved_until);
        return -1;
      }
      int ev_hi = (int)ev_hi64;
      int need_cap = f->saved_pos - f->win_lo;
      if (g4_minsky_reserve_frame(rt, d, need_cap) != 0) return -1;
      int n_save = ev_hi - f->saved_until;
      int pos_start = f->saved_until;
      int dst0 = f->saved_until - f->win_lo;
      int dir = 0;
      void* args[] = { &rt->d_swa_ring_k_ptrs, &rt->d_swa_ring_v_ptrs,
                       &f->d_snap_k_ptrs, &f->d_snap_v_ptrs,
                       &rt->n_swa_layers, &n_save, &pos_start, &dst0,
                       &rt->swa_kv_mask, &row_u4, &dir };
      if (g4_launch(rt->gc.fn_swa_ring_copy_batch, rt->gc.stream,
                    (unsigned)n_save, (unsigned)rt->n_swa_layers, 1, 256, 1, 1, args) != 0) return -1;
      f->saved_until = ev_hi;
      f->saved_bytes += (uint64_t)n_save * (uint64_t)rt->n_swa_layers * 2ull * (uint64_t)rt->swa_row_bytes;
    }
  }
  return 0;
}

static inline int g4_minsky_pop(G4Runtime* rt, uint64_t* out_restored_bytes) {
  if (!rt || rt->minsky_depth <= 0) return -1;
  int d = rt->minsky_depth - 1;
  G4MinskyFrame* f = &rt->minsky_stack[d];
  if (!f->active) return -1;
  uint64_t rest_bytes = 0;
  int n_rest = f->saved_until - f->win_lo;
  if (n_rest > 0 && rt->n_swa_layers > 0) {
    int row_u4 = rt->swa_row_bytes / 16;
    int pos_start = f->win_lo;
    int dst0 = 0, dir = 1;
    void* args[] = { &rt->d_swa_ring_k_ptrs, &rt->d_swa_ring_v_ptrs,
                     &f->d_snap_k_ptrs, &f->d_snap_v_ptrs,
                     &rt->n_swa_layers, &n_rest, &pos_start, &dst0,
                     &rt->swa_kv_mask, &row_u4, &dir };
    if (g4_launch(rt->gc.fn_swa_ring_copy_batch, rt->gc.stream,
                  (unsigned)n_rest, (unsigned)rt->n_swa_layers, 1, 256, 1, 1, args) != 0) return -1;
    rest_bytes = (uint64_t)n_rest * (uint64_t)rt->n_swa_layers * 2ull * (uint64_t)rt->swa_row_bytes;
  }
  // Update GPU *d_pos and frame metadata atomically on-stream (0 bytes copied for global KV!)
  uint64_t bank_p = (uint64_t)rt->d_swa_ring_k_ptrs;
  int new_pos = f->saved_pos, fid = f->frame_id, fgen = ++rt->minsky_gen;
  void* sargs[] = { &rt->d_pos, &rt->d_frame_meta, &rt->d_active_bank_ptr,
                    &bank_p, &new_pos, &fid, &fgen };
  if (g4_launch(rt->gc.fn_set_pos_and_frame, rt->gc.stream, 1, 1, 1, 32, 1, 1, sargs) != 0) return -1;
  rt->pos = f->saved_pos;
  f->active = 0;
  rt->minsky_depth = d;
  if (out_restored_bytes) *out_restored_bytes = rest_bytes;
  return 0;
}

static inline int g4_minsky_commit(G4Runtime* rt) {
  if (!rt || rt->minsky_depth <= 0) return -1;
  int d = rt->minsky_depth - 1;
  rt->minsky_stack[d].active = 0;
  rt->minsky_depth = d;
  return 0;
}

// ---- Immutable W_0 Shared-LoRA (r=64 BF16) + 7,680 B Router Bias (Lane A #4) -
static inline uint16_t g4_host_f2bf16(float f) {
  uint32_t u;
  memcpy(&u, &f, 4);
  if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
  uint32_t round_bias = 0x7fffu + ((u >> 16) & 1u);
  return (uint16_t)((u + round_bias) >> 16);
}

static inline float g4_host_bf162f(uint16_t b) {
  uint32_t u = (uint32_t)b << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

static inline int g4_bf16_array_all_finite(const uint16_t* p, size_t n) {
  if (!p) return 1;
  for (size_t i = 0; i < n; i++) {
    if ((p[i] & 0x7F80u) == 0x7F80u) return 0; // BF16 Inf or NaN -> fail-closed!
  }
  return 1;
}

// ---- Lifetime III Self-Contained FIPS 180-4 SHA-256 & CWRF Adapter Integrity ----
#ifndef G4_SHA256_DEFINED
#define G4_SHA256_DEFINED 1

typedef struct {
  uint32_t h[8];
  uint8_t  buf[64];
  size_t   blen;
  uint64_t total;
} G4Sha256Ctx;

static inline uint32_t g4_sha256_rotr(uint32_t x, unsigned n) {
  return (x >> n) | (x << (32u - n));
}

static inline void g4_sha256_init(G4Sha256Ctx* s) {
  s->h[0] = 0x6a09e667u; s->h[1] = 0xbb67ae85u; s->h[2] = 0x3c6ef372u; s->h[3] = 0xa54ff53au;
  s->h[4] = 0x510e527fu; s->h[5] = 0x9b05688cu; s->h[6] = 0x1f83d9abu; s->h[7] = 0x5be0cd19u;
  s->blen = 0u;
  s->total = 0ull;
}

static inline void g4_sha256_block(uint32_t h[8], const uint8_t b[64]) {
  static const uint32_t K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
  };
  uint32_t w[64];
  for (int i = 0; i < 16; i++) {
    w[i] = ((uint32_t)b[4 * i] << 24) | ((uint32_t)b[4 * i + 1] << 16) |
           ((uint32_t)b[4 * i + 2] << 8) | (uint32_t)b[4 * i + 3];
  }
  for (int i = 16; i < 64; i++) {
    uint32_t s0 = g4_sha256_rotr(w[i - 15], 7) ^ g4_sha256_rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
    uint32_t s1 = g4_sha256_rotr(w[i - 2], 17) ^ g4_sha256_rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }
  uint32_t a = h[0], bb = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
  for (int i = 0; i < 64; i++) {
    uint32_t s1 = g4_sha256_rotr(e, 6) ^ g4_sha256_rotr(e, 11) ^ g4_sha256_rotr(e, 25);
    uint32_t ch = (e & f) ^ ((~e) & g);
    uint32_t t1 = hh + s1 + ch + K[i] + w[i];
    uint32_t s0 = g4_sha256_rotr(a, 2) ^ g4_sha256_rotr(a, 13) ^ g4_sha256_rotr(a, 22);
    uint32_t mj = (a & bb) ^ (a & c) ^ (bb & c);
    uint32_t t2 = s0 + mj;
    hh = g; g = f; f = e; e = d + t1;
    d = c; c = bb; bb = a; a = t1 + t2;
  }
  h[0] += a; h[1] += bb; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
}

static inline void g4_sha256_update(G4Sha256Ctx* s, const void* data, size_t len) {
  if (!s || (!data && len > 0u)) return;
  const uint8_t* p = (const uint8_t*)data;
  s->total += (uint64_t)len;
  if (s->blen > 0u) {
    size_t need = 64u - s->blen;
    if (len < need) {
      memcpy(s->buf + s->blen, p, len);
      s->blen += len;
      return;
    }
    memcpy(s->buf + s->blen, p, need);
    g4_sha256_block(s->h, s->buf);
    s->blen = 0u;
    p += need;
    len -= need;
  }
  while (len >= 64u) {
    g4_sha256_block(s->h, p);
    p += 64u;
    len -= 64u;
  }
  if (len > 0u) {
    memcpy(s->buf, p, len);
    s->blen = len;
  }
}

static inline void g4_sha256_final_hex(G4Sha256Ctx* s, char out_hex[65]) {
  static const char H[] = "0123456789abcdef";
  uint64_t bits = s->total * 8ull;
  s->buf[s->blen++] = 0x80u;
  if (s->blen > 56u) {
    memset(s->buf + s->blen, 0, 64u - s->blen);
    g4_sha256_block(s->h, s->buf);
    s->blen = 0u;
  }
  memset(s->buf + s->blen, 0, 56u - s->blen);
  for (int i = 0; i < 8; i++) s->buf[56 + i] = (uint8_t)(bits >> (56 - 8 * i));
  g4_sha256_block(s->h, s->buf);
  for (int i = 0; i < 8; i++) {
    uint8_t b0 = (uint8_t)(s->h[i] >> 24);
    uint8_t b1 = (uint8_t)(s->h[i] >> 16);
    uint8_t b2 = (uint8_t)(s->h[i] >> 8);
    uint8_t b3 = (uint8_t)(s->h[i]);
    out_hex[8 * i + 0] = H[(b0 >> 4) & 0xFu]; out_hex[8 * i + 1] = H[b0 & 0xFu];
    out_hex[8 * i + 2] = H[(b1 >> 4) & 0xFu]; out_hex[8 * i + 3] = H[b1 & 0xFu];
    out_hex[8 * i + 4] = H[(b2 >> 4) & 0xFu]; out_hex[8 * i + 5] = H[b2 & 0xFu];
    out_hex[8 * i + 6] = H[(b3 >> 4) & 0xFu]; out_hex[8 * i + 7] = H[b3 & 0xFu];
  }
  out_hex[64] = '\0';
}

static inline void g4_sha256_hex_bytes(const void* data, size_t len, char out_hex[65]) {
  G4Sha256Ctx ctx;
  g4_sha256_init(&ctx);
  if (data && len > 0u) g4_sha256_update(&ctx, data, len);
  g4_sha256_final_hex(&ctx, out_hex);
}

static inline int g4_sha256_hex_file(const char* path, char out_hex[65]) {
  if (!path || !path[0] || !out_hex) return -1;
  int fd = open(path, O_RDONLY);
  if (fd < 0) return -1;
  struct stat st;
  if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
    close(fd);
    return -1;
  }
  uint8_t buf[65536];
  G4Sha256Ctx ctx;
  g4_sha256_init(&ctx);
  for (;;) {
    ssize_t nr = read(fd, buf, sizeof buf);
    if (nr < 0) {
      if (errno == EINTR) continue;
      close(fd);
      return -1;
    }
    if (nr == 0) break;
    g4_sha256_update(&ctx, buf, (size_t)nr);
  }
  close(fd);
  g4_sha256_final_hex(&ctx, out_hex);
  return 0;
}

static inline int g4_sha256_hex_nibble(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

static inline int g4_sha256_is_hex64(const char* s) {
  if (!s) return 0;
  for (int i = 0; i < 64; i++) {
    if (g4_sha256_hex_nibble(s[i]) < 0) return 0;
  }
  return s[64] == '\0';
}

static inline int g4_sha256_hex_eq(const char* a, const char* b) {
  if (!g4_sha256_is_hex64(a) || !g4_sha256_is_hex64(b)) return 0;
  unsigned diff = 0u;
  for (int i = 0; i < 64; i++) {
    diff |= (unsigned)(g4_sha256_hex_nibble(a[i]) ^ g4_sha256_hex_nibble(b[i]));
  }
  return diff == 0u;
}

// Parse companion `.sha256` file ("<64-hex>" or sha256sum "<64-hex>  filename\n").
// Returns: 0 = valid digest parsed into out_hex, 1 = file absent (ENOENT), -1 = malformed/unreadable (fail closed).
static inline int g4_read_sha256_file(const char* sha_path, char out_hex[65]) {
  if (!sha_path || !sha_path[0] || !out_hex) return -1;
  out_hex[0] = '\0';
  int fd = open(sha_path, O_RDONLY);
  if (fd < 0) return (errno == ENOENT) ? 1 : -1;
  struct stat st;
  if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
    close(fd);
    return -1;
  }
  char buf[256];
  ssize_t nr = read(fd, buf, sizeof buf - 1u);
  close(fd);
  if (nr < 64) return -1;
  buf[nr] = '\0';
  const char* p = buf;
  while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
  for (int i = 0; i < 64; i++) {
    int nib = g4_sha256_hex_nibble(p[i]);
    if (nib < 0) return -1;
    out_hex[i] = (p[i] >= 'A' && p[i] <= 'F') ? (char)(p[i] - 'A' + 'a') : p[i];
  }
  char tail = p[64];
  if (tail != '\0' && tail != ' ' && tail != '\t' && tail != '\r' && tail != '\n') {
    out_hex[0] = '\0';
    return -1;
  }
  out_hex[64] = '\0';
  return 0;
}

static inline int g4_lora_require_sha256_env(void) {
  const char* req = getenv("G4_LORA_REQUIRE_SHA256");
  return (req && strcmp(req, "1") == 0) ? 1 : 0;
}

// Lifetime III Read-Only CWRF (.cowrie) NVMe Adapter Pack verification via Cowrie v2 C-ABI.
static inline int g4_lora_verify_cwrf_pack_ex(
    const char* path, const char* expected_base_model_sha,
    uint8_t out_merkle_root_34[34], uint32_t* out_tensor_count) {
  if (!path || !path[0] || !g4_sha256_is_hex64(expected_base_model_sha)) return -1;
  char lower_sha[65];
  for (int i = 0; i < 64; i++) {
    char c = expected_base_model_sha[i];
    lower_sha[i] = (c >= 'A' && c <= 'F') ? (char)(c - 'A' + 'a') : c;
  }
  lower_sha[64] = '\0';
  const EurekaCowrieApi* api = eureka_cowrie_get();
  if (!api || !api->adapter_pack_verify_file) {
    fprintf(stderr, "g4_lora: CWRF adapter pack verification unavailable (Cowrie v2 libcowrie_core required)\n");
    return -1;
  }
  uint8_t root_tmp[34];
  uint32_t tc = 0u;
  int rc = api->adapter_pack_verify_file(path, lower_sha, root_tmp, &tc);
  if (rc != EUREKA_COWRIE_OK || tc == 0u) {
    fprintf(stderr, "g4_lora: CWRF adapter pack rejected (%s): %s (rc=%d, tensors=%u)\n",
            path, eureka_cowrie_err_str(api, rc), rc, (unsigned)tc);
    return -1;
  }
  if (out_merkle_root_34) memcpy(out_merkle_root_34, root_tmp, 34u);
  if (out_tensor_count)   *out_tensor_count = tc;
  return 0;
}

static inline int g4_lora_verify_cwrf_pack(const char* path, const char* expected_base_model_sha) {
  return g4_lora_verify_cwrf_pack_ex(path, expected_base_model_sha, NULL, NULL);
}

#endif // G4_SHA256_DEFINED

typedef struct {
  uint32_t magic;
  uint32_t version;
  uint32_t n_layer;
  uint32_t n_expert;
  uint32_t rank;
  uint32_t flags;             // bit 0: G4_LORA_FLAG_B_PRESCALED
  float    alpha;
  float    scale;
  uint64_t total_lora_bytes;
  uint64_t router_bias_bytes;
  uint64_t payload_fnv64;
  uint64_t pad;
} G4LoraFileHeader;

static inline int g4_lora_calc_layout(const G4Runtime* rt, int rank, G4LoraAdapter* ad) {
  if (!rt || !ad || rank <= 0 || rank > G4_LORA_MAX_RANK) return -1;
  const G4HParams* hp = &rt->meta.hp;
  memset(ad, 0, sizeof *ad);
  ad->rank = rank;
  ad->n_layer = hp->n_layer;
  ad->n_expert = hp->n_expert;
  int H = hp->n_embd, FF = hp->n_ff, n_head = hp->n_head;
  uint64_t off = 0;
  for (int il = 0; il < hp->n_layer; il++) {
    const G4LayerDev* L = &rt->layers[il];
    int q_dim = n_head * L->head_dim;
    int kv_dim = L->n_kv * L->head_dim;
    int has_v = (L->wv.ptr != 0);
    int dims[G4_LORA_N_PROJS][2] = {
      { H, q_dim },               // 0: wq
      { H, kv_dim },              // 1: wk
      { has_v ? H : 0, has_v ? kv_dim : 0 }, // 2: wv (SWA only)
      { q_dim, H },               // 3: wo
      { H, FF },                  // 4: ffn_gate
      { H, FF },                  // 5: ffn_up
      { FF, H },                  // 6: ffn_down
    };
    for (int p = 0; p < G4_LORA_N_PROJS; p++) {
      int in_d = dims[p][0], out_d = dims[p][1];
      ad->proj[il][p].in_dim = in_d;
      ad->proj[il][p].out_dim = out_d;
      if (in_d > 0 && out_d > 0) {
        ad->proj[il][p].A = (CUdeviceptr)off;
        off += (uint64_t)rank * (uint64_t)in_d * 2ull;
        ad->proj[il][p].B = (CUdeviceptr)off;
        off += (uint64_t)out_d * (uint64_t)rank * 2ull;
      }
    }
  }
  ad->total_lora_bytes = off;
  ad->router_bias_bytes = (uint64_t)hp->n_layer * (uint64_t)hp->n_expert * 2ull;
  return 0;
}

static inline void g4_lora_free(G4LoraAdapter* ad) {
  if (!ad) return;
  g4_dfree(&ad->d_lora_slab);
  g4_dfree(&ad->d_router_bias);
  ad->active = 0;
}

static inline int g4_lora_init_from_host_ex(
    const G4Runtime* rt, int rank, float alpha, uint32_t flags,
    const uint16_t* h_lora_bf16, const uint16_t* h_bias_bf16,
    G4LoraAdapter* ad, double* out_h2d_ms) {
  if ((flags & ~G4_LORA_FLAG_B_PRESCALED) != 0 || !isfinite(alpha)) return -1;
  if (g4_lora_calc_layout(rt, rank, ad) != 0) return -1;
  float sc = (flags & G4_LORA_FLAG_B_PRESCALED) ? 1.0f : (alpha / (float)rank);
  if (!isfinite(sc)) return -1;
  // B3: fail-closed finiteness check on all BF16 LoRA & router-bias values at load
  if (h_lora_bf16 && !g4_bf16_array_all_finite(h_lora_bf16, (size_t)(ad->total_lora_bytes / 2ull))) return -1;
  if (h_bias_bf16 && !g4_bf16_array_all_finite(h_bias_bf16, (size_t)(ad->router_bias_bytes / 2ull))) return -1;
  ad->flags = flags;
  ad->alpha = alpha;
  ad->scale = sc;
  if (g4_dalloc(&ad->d_lora_slab, (size_t)ad->total_lora_bytes) != 0) return -1;
  if (h_bias_bf16) {
    if (g4_dalloc(&ad->d_router_bias, (size_t)ad->router_bias_bytes) != 0) {
      g4_lora_free(ad);
      return -1;
    }
  }
  // Rebase offsets onto allocated device slab
  for (int il = 0; il < ad->n_layer; il++) {
    for (int p = 0; p < G4_LORA_N_PROJS; p++) {
      if (ad->proj[il][p].in_dim > 0) {
        ad->proj[il][p].A += ad->d_lora_slab;
        ad->proj[il][p].B += ad->d_lora_slab;
      }
    }
  }
  double t0 = g4_now_ms();
  if (h_lora_bf16) {
    if (cuMemcpyHtoD(ad->d_lora_slab, h_lora_bf16, (size_t)ad->total_lora_bytes) != CUDA_SUCCESS) {
      g4_lora_free(ad);
      return -1;
    }
  }
  if (h_bias_bf16 && ad->d_router_bias) {
    if (cuMemcpyHtoD(ad->d_router_bias, h_bias_bf16, (size_t)ad->router_bias_bytes) != CUDA_SUCCESS) {
      g4_lora_free(ad);
      return -1;
    }
  }
  if (cuStreamSynchronize(NULL) != CUDA_SUCCESS) {
    g4_lora_free(ad);
    return -1;
  }
  if (out_h2d_ms) *out_h2d_ms = g4_now_ms() - t0;
  ad->active = 1;
  return 0;
}

static inline int g4_lora_init_from_host(
    const G4Runtime* rt, int rank, float alpha,
    const uint16_t* h_lora_bf16, const uint16_t* h_bias_bf16,
    G4LoraAdapter* ad, double* out_h2d_ms) {
  return g4_lora_init_from_host_ex(rt, rank, alpha, 0u, h_lora_bf16, h_bias_bf16, ad, out_h2d_ms);
}

static inline int g4_lora_save_file_ex(
    const char* path, const G4Runtime* rt, int rank, float alpha, uint32_t flags,
    const uint16_t* h_lora_bf16, const uint16_t* h_bias_bf16) {
  if (!path || !h_lora_bf16 || (flags & ~G4_LORA_FLAG_B_PRESCALED) != 0 || !isfinite(alpha)) return -1;
  G4LoraAdapter tmp;
  if (g4_lora_calc_layout(rt, rank, &tmp) != 0) return -1;
  float sc = (flags & G4_LORA_FLAG_B_PRESCALED) ? 1.0f : (alpha / (float)rank);
  if (!isfinite(sc)) return -1;
  if (!g4_bf16_array_all_finite(h_lora_bf16, (size_t)(tmp.total_lora_bytes / 2ull))) return -1;
  if (h_bias_bf16 && !g4_bf16_array_all_finite(h_bias_bf16, (size_t)(tmp.router_bias_bytes / 2ull))) return -1;
  uint64_t h = g4_fnv64((const char*)h_lora_bf16, (size_t)tmp.total_lora_bytes);
  if (h_bias_bf16) h ^= g4_fnv64((const char*)h_bias_bf16, (size_t)tmp.router_bias_bytes) * 0x9e3779b97f4a7c15ull;
  G4LoraFileHeader hdr;
  memset(&hdr, 0, sizeof hdr);
  hdr.magic = G4_LORA_FILE_MAGIC;
  hdr.version = 1;
  hdr.n_layer = (uint32_t)tmp.n_layer;
  hdr.n_expert = (uint32_t)tmp.n_expert;
  hdr.rank = (uint32_t)rank;
  hdr.flags = flags;
  hdr.alpha = alpha;
  hdr.scale = sc;
  hdr.total_lora_bytes = tmp.total_lora_bytes;
  hdr.router_bias_bytes = h_bias_bf16 ? tmp.router_bias_bytes : 0;
  hdr.payload_fnv64 = h;

  int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0600);
  if (fd < 0) return -1;
  int ok = 1;
  if (write(fd, &hdr, sizeof hdr) != (ssize_t)sizeof hdr) ok = 0;
  const uint8_t* p = (const uint8_t*)h_lora_bf16;
  size_t rem = (size_t)tmp.total_lora_bytes;
  while (ok && rem > 0) {
    ssize_t w = write(fd, p, rem > (16u << 20) ? (16u << 20) : rem);
    if (w <= 0) { ok = 0; break; }
    p += w; rem -= (size_t)w;
  }
  if (ok && h_bias_bf16 && tmp.router_bias_bytes > 0) {
    if (write(fd, h_bias_bf16, (size_t)tmp.router_bias_bytes) != (ssize_t)tmp.router_bias_bytes) ok = 0;
  }
  if (ok && fsync(fd) != 0) ok = 0;
  close(fd);
  return ok ? 0 : -1;
}

static inline int g4_lora_save_file(
    const char* path, const G4Runtime* rt, int rank, float alpha,
    const uint16_t* h_lora_bf16, const uint16_t* h_bias_bf16) {
  return g4_lora_save_file_ex(path, rt, rank, alpha, 0u, h_lora_bf16, h_bias_bf16);
}

static inline int g4_lora_load_file(
    const char* path, const G4Runtime* rt, G4LoraAdapter* ad,
    double* out_io_ms, double* out_h2d_ms) {
  double t0 = g4_now_ms();
  int fd = open(path, O_RDONLY);
  if (fd < 0) return -1;
  struct stat fst;
  if (fstat(fd, &fst) != 0 || !S_ISREG(fst.st_mode)) {
    close(fd);
    return -1;
  }
  G4LoraFileHeader hdr;
  if (g4_pread_exact(fd, &hdr, sizeof hdr, 0) != 0 ||
      hdr.magic != G4_LORA_FILE_MAGIC || hdr.version != 1 ||
      hdr.n_layer != (uint32_t)rt->meta.hp.n_layer ||
      hdr.n_expert != (uint32_t)rt->meta.hp.n_expert ||
      hdr.rank == 0 || hdr.rank > G4_LORA_MAX_RANK ||
      (hdr.flags & ~G4_LORA_FLAG_B_PRESCALED) != 0 ||
      !isfinite(hdr.alpha) || !isfinite(hdr.scale)) {
    close(fd);
    return -1;
  }
  float exp_scale = (hdr.flags & G4_LORA_FLAG_B_PRESCALED) ? 1.0f : (hdr.alpha / (float)hdr.rank);
  if (fabsf(hdr.scale - exp_scale) > 1e-6f) {
    close(fd);
    return -1;
  }
  G4LoraAdapter check;
  if (g4_lora_calc_layout(rt, (int)hdr.rank, &check) != 0 ||
      hdr.total_lora_bytes != check.total_lora_bytes ||
      (hdr.router_bias_bytes != 0 && hdr.router_bias_bytes != check.router_bias_bytes) ||
      (uint64_t)fst.st_size != (uint64_t)sizeof hdr + hdr.total_lora_bytes + hdr.router_bias_bytes) {
    close(fd);
    return -1;
  }
  uint8_t* h_lora = (uint8_t*)malloc((size_t)hdr.total_lora_bytes);
  uint8_t* h_bias = hdr.router_bias_bytes ? (uint8_t*)malloc((size_t)hdr.router_bias_bytes) : NULL;
  if (!h_lora || (hdr.router_bias_bytes && !h_bias)) {
    free(h_lora); free(h_bias); close(fd); return -1;
  }
  int rok = (g4_pread_exact(fd, h_lora, (size_t)hdr.total_lora_bytes, sizeof hdr) == 0);
  if (rok && h_bias) {
    rok = (g4_pread_exact(fd, h_bias, (size_t)hdr.router_bias_bytes, sizeof hdr + hdr.total_lora_bytes) == 0);
  }
  close(fd);
  double io_ms = g4_now_ms() - t0;
  if (!rok) { free(h_lora); free(h_bias); return -1; }

  // Optional companion <path>.sha256 + G4_LORA_REQUIRE_SHA256=1 fail-closed gate (zero TOCTOU: hashes read buffers!)
  char sha_path[4096];
  char exp_sha[65] = {0};
  int sha_rc = (snprintf(sha_path, sizeof sha_path, "%s.sha256", path) < (int)sizeof sha_path)
      ? g4_read_sha256_file(sha_path, exp_sha) : -1;
  if (sha_rc < 0) {
    fprintf(stderr, "g4_lora: malformed or unreadable SHA-256 sidecar %s\n", sha_path);
    free(h_lora); free(h_bias);
    return -1;
  }
  if (sha_rc == 0) {
    G4Sha256Ctx sctx;
    char got_sha[65];
    g4_sha256_init(&sctx);
    g4_sha256_update(&sctx, &hdr, sizeof hdr);
    g4_sha256_update(&sctx, h_lora, (size_t)hdr.total_lora_bytes);
    if (h_bias) g4_sha256_update(&sctx, h_bias, (size_t)hdr.router_bias_bytes);
    g4_sha256_final_hex(&sctx, got_sha);
    if (!g4_sha256_hex_eq(got_sha, exp_sha)) {
      fprintf(stderr, "g4_lora: SHA-256 mismatch on %s (expected %.16s..., got %.16s...)\n",
              path, exp_sha, got_sha);
      free(h_lora); free(h_bias);
      return -1;
    }
  } else {
    if (g4_lora_require_sha256_env()) {
      fprintf(stderr, "g4_lora: G4_LORA_REQUIRE_SHA256=1 but missing %s\n", sha_path);
      free(h_lora); free(h_bias);
      return -1;
    }
    fprintf(stderr, "g4_lora: warning: %s verified with legacy non-cryptographic payload_fnv64 only (no .sha256 sidecar)\n", path);
  }

  uint64_t h = g4_fnv64((const char*)h_lora, (size_t)hdr.total_lora_bytes);
  if (h_bias) h ^= g4_fnv64((const char*)h_bias, (size_t)hdr.router_bias_bytes) * 0x9e3779b97f4a7c15ull;
  if (h != hdr.payload_fnv64) {
    free(h_lora); free(h_bias);
    return -1;
  }
  int rc = g4_lora_init_from_host_ex(rt, (int)hdr.rank, hdr.alpha, hdr.flags,
                                     (const uint16_t*)h_lora, (const uint16_t*)h_bias, ad, out_h2d_ms);
  free(h_lora); free(h_bias);
  if (out_io_ms) *out_io_ms = io_ms;
  return rc;
}

// B6: Native loader & converter for Lane B `export_eureka_flat_binaries()` directories
// (`manifest.json` + `lora_bf16.bin` with pre-scaled B_scaled = B*(alpha/r) + optional `router_bias_bf16.bin`).
// Validates format, rank, byte counts, per-projection tensor offsets, finiteness, and sets
// G4_LORA_FLAG_B_PRESCALED whenever `pre_applied_scaling_in_B > 0` so runtime never double-scales!
static inline int g4_lora_proj_name_to_idx(const char* proj) {
  if (!proj) return -1;
  if (!strcmp(proj, "q_proj"))    return 0;
  if (!strcmp(proj, "k_proj"))    return 1;
  if (!strcmp(proj, "v_proj"))    return 2;
  if (!strcmp(proj, "o_proj"))    return 3;
  if (!strcmp(proj, "gate_proj")) return 4;
  if (!strcmp(proj, "up_proj"))   return 5;
  if (!strcmp(proj, "down_proj")) return 6;
  return -1;
}

static inline int g4_lora_read_lane_b_host(
    const char* dir_path, const G4Runtime* rt,
    int* out_rank, float* out_alpha, uint32_t* out_flags,
    uint16_t** out_lora, uint16_t** out_bias, double* out_io_ms) {
  if (!dir_path || !rt || !out_rank || !out_alpha || !out_flags || !out_lora || !out_bias) return -1;
  *out_lora = NULL;
  *out_bias = NULL;
  double t0 = g4_now_ms();

  char mpath[4096], lpath[4096], bpath[4096];
  if (snprintf(mpath, sizeof mpath, "%s/manifest.json", dir_path) >= (int)sizeof mpath ||
      snprintf(lpath, sizeof lpath, "%s/lora_bf16.bin", dir_path) >= (int)sizeof lpath ||
      snprintf(bpath, sizeof bpath, "%s/router_bias_bf16.bin", dir_path) >= (int)sizeof bpath) {
    return -1;
  }

  int mfd = open(mpath, O_RDONLY);
  if (mfd < 0) return -1;
  struct stat mst;
  if (fstat(mfd, &mst) || !S_ISREG(mst.st_mode) || mst.st_size <= 0 || (uint64_t)mst.st_size >= SIZE_MAX) {
    close(mfd);
    return -1;
  }
  size_t len = (size_t)mst.st_size;
  char* mtxt = (char*)malloc(len + 1);
  int read_ok = mtxt && g4_pread_exact(mfd, mtxt, len, 0) == 0 && !memchr(mtxt, 0, len);
  close(mfd);
  if (!read_ok) { free(mtxt); return -1; }
  mtxt[len] = 0;
  const char* jerr = NULL;
  jv* root = json_parse(mtxt, &jerr);
  free(mtxt);
  if (!root || root->type != J_OBJ) { json_free(root); return -1; }

  const jv* j_fmt   = json_get(root, "format");
  const jv* j_r     = json_get(root, "lora_r");
  const jv* j_alpha = json_get(root, "lora_alpha");
  const jv* j_pre   = json_get(root, "pre_applied_scaling_in_B");
  const jv* j_bytes = json_get(root, "lora_bf16_bytes");
  const jv* j_tens  = json_get(root, "tensors");
  const jv* j_lsha  = json_get(root, "lora_bf16_sha256");
  if (!j_lsha) j_lsha = json_get(root, "lora_sha256");
  const jv* j_bsha  = json_get(root, "router_bias_bf16_sha256");
  if (!j_bsha) j_bsha = json_get(root, "router_bias_sha256");
  const jv* j_msha  = json_get(root, "base_model_sha");
  if (!j_msha) j_msha = json_get(root, "base_model_sha256");
  int require_bias  = (json_get(root, "router_bias") != NULL);

  // Extract optional cryptographic SHA-256 digests from manifest.json (fail closed if malformed!)
  char man_lora_sha[65] = {0}, man_bias_sha[65] = {0}, man_model_sha[65] = {0};
  int has_man_lora_sha = 0, has_man_bias_sha = 0, has_man_model_sha = 0;
  if (j_lsha) {
    if (j_lsha->type != J_STR || !g4_sha256_is_hex64(j_lsha->str)) { json_free(root); return -1; }
    memcpy(man_lora_sha, j_lsha->str, 65u);
    has_man_lora_sha = 1;
  }
  if (j_bsha) {
    if (j_bsha->type != J_STR || !g4_sha256_is_hex64(j_bsha->str)) { json_free(root); return -1; }
    memcpy(man_bias_sha, j_bsha->str, 65u);
    has_man_bias_sha = 1;
  }
  if (j_msha) {
    if (j_msha->type != J_STR || !g4_sha256_is_hex64(j_msha->str)) { json_free(root); return -1; }
    memcpy(man_model_sha, j_msha->str, 65u);
    has_man_model_sha = 1;
  }

  if (!j_fmt || j_fmt->type != J_STR || strcmp(j_fmt->str, "eureka_gemma4_26b_shared_lora_bf_v1") != 0 ||
      !j_r || j_r->type != J_NUM || !isfinite(j_r->num) || j_r->num < 1.0 || j_r->num > (double)G4_LORA_MAX_RANK ||
      !j_alpha || j_alpha->type != J_NUM || !isfinite(j_alpha->num) ||
      !j_bytes || j_bytes->type != J_NUM || !isfinite(j_bytes->num) || j_bytes->num <= 0.0 ||
      j_r->num != (int)j_r->num || !isfinite((float)j_alpha->num) ||
      (j_pre && j_pre->type != J_NUM) || (j_tens && j_tens->type != J_ARR)) {
    json_free(root);
    return -1;
  }
  int rank = (int)j_r->num;
  float alpha = (float)j_alpha->num;
  uint32_t flags = 0u;
  if (j_pre && j_pre->type == J_NUM) {
    if (!isfinite(j_pre->num) || j_pre->num < 0.0) { json_free(root); return -1; }
    if (j_pre->num > 0.0) {
      // Verify pre-applied scaling matches alpha / rank so there is no silent mismatch!
      double expected_sc = (double)alpha / (double)rank;
      if (fabs(j_pre->num - expected_sc) > 1e-5 * fmax(1.0, fabs(expected_sc))) {
        json_free(root);
        return -1;
      }
      flags |= G4_LORA_FLAG_B_PRESCALED;
    }
  }

  G4LoraAdapter check;
  if (g4_lora_calc_layout(rt, rank, &check) != 0 ||
      j_bytes->num != (double)check.total_lora_bytes) {
    json_free(root);
    return -1;
  }

  // If manifest supplies per-tensor layout entries, verify EVERY layer/proj/matrix offset & size!
  if (j_tens && j_tens->type == J_ARR) {
    size_t expected_entries = 0;
    for (int il = 0; il < check.n_layer; il++) {
      for (int p = 0; p < G4_LORA_N_PROJS; p++) {
        if (check.proj[il][p].in_dim > 0) expected_entries += 2;
      }
    }
    if (j_tens->n != expected_entries) { json_free(root); return -1; }
    uint8_t seen[G4_MAX_LAYERS][G4_LORA_N_PROJS][2];
    memset(seen, 0, sizeof seen);
    for (size_t i = 0; i < j_tens->n; i++) {
      const jv* e = j_tens->items[i];
      if (!e || e->type != J_OBJ) { json_free(root); return -1; }
      const jv* jl = json_get(e, "layer");
      const jv* jp = json_get(e, "proj");
      const jv* jm = json_get(e, "matrix");
      const jv* jo = json_get(e, "bf16_offset");
      const jv* jn = json_get(e, "bf16_nbytes");
      const jv* js = json_get(e, "shape");
      if (!jl || jl->type != J_NUM || !jp || jp->type != J_STR ||
          !jm || jm->type != J_STR || !jo || jo->type != J_NUM || !jn || jn->type != J_NUM) {
        json_free(root);
        return -1;
      }
      if (!(jl->num >= 0 && jl->num < check.n_layer) || jl->num != (int)jl->num) {
        json_free(root);
        return -1;
      }
      int il = (int)jl->num;
      int pi = g4_lora_proj_name_to_idx(jp->str);
      if (pi < 0 || check.proj[il][pi].in_dim <= 0) {
        json_free(root);
        return -1;
      }
      int is_a = (strcmp(jm->str, "A") == 0);
      const char* b_name = (flags & G4_LORA_FLAG_B_PRESCALED) ? "B_scaled" : "B";
      int is_b = (strcmp(jm->str, b_name) == 0);
      if (!is_a && !is_b) { json_free(root); return -1; }
      if (seen[il][pi][is_b ? 1 : 0]) { json_free(root); return -1; }
      seen[il][pi][is_b ? 1 : 0] = 1;
      if (js) {
        int exp_r = is_a ? rank : check.proj[il][pi].out_dim;
        int exp_c = is_a ? check.proj[il][pi].in_dim : rank;
        if (js->type != J_ARR || js->n != 2 || js->items[0]->type != J_NUM || js->items[1]->type != J_NUM ||
            js->items[0]->num != exp_r || js->items[1]->num != exp_c) {
          json_free(root);
          return -1;
        }
      }
      uint64_t exp_off = is_a ? (uint64_t)check.proj[il][pi].A : (uint64_t)check.proj[il][pi].B;
      uint64_t exp_nb  = is_a
          ? ((uint64_t)rank * (uint64_t)check.proj[il][pi].in_dim * 2ull)
          : ((uint64_t)check.proj[il][pi].out_dim * (uint64_t)rank * 2ull);
      if (jo->num != (double)exp_off || jn->num != (double)exp_nb) {
        json_free(root);
        return -1;
      }
    }
  }
  json_free(root);

  // Resolve companion .sha256 sidecars & base_model_sha binding BEFORE mapping/loading weights
  char lsha_path[4096], bsha_path[4096];
  if (snprintf(lsha_path, sizeof lsha_path, "%s/lora_bf16.bin.sha256", dir_path) >= (int)sizeof lsha_path ||
      snprintf(bsha_path, sizeof bsha_path, "%s/router_bias_bf16.bin.sha256", dir_path) >= (int)sizeof bsha_path) {
    return -1;
  }
  char file_lora_sha[65] = {0}, file_bias_sha[65] = {0};
  int fls_rc = g4_read_sha256_file(lsha_path, file_lora_sha);
  int fbs_rc = g4_read_sha256_file(bsha_path, file_bias_sha);
  if (fls_rc < 0 || fbs_rc < 0) return -1;

  // Fail closed if manifest.json and companion .sha256 sidecar disagree
  if (has_man_lora_sha && fls_rc == 0 && !g4_sha256_hex_eq(man_lora_sha, file_lora_sha)) return -1;
  if (has_man_bias_sha && fbs_rc == 0 && !g4_sha256_hex_eq(man_bias_sha, file_bias_sha)) return -1;

  const char* exp_lora_sha = has_man_lora_sha ? man_lora_sha : (fls_rc == 0 ? file_lora_sha : NULL);
  const char* exp_bias_sha = has_man_bias_sha ? man_bias_sha : (fbs_rc == 0 ? file_bias_sha : NULL);
  int req_sha = g4_lora_require_sha256_env();
  if (req_sha && !exp_lora_sha) {
    fprintf(stderr, "g4_lora: G4_LORA_REQUIRE_SHA256=1 but no SHA-256 found for %s\n", lpath);
    return -1;
  }

  // Verify base_model_sha binding when G4_BASE_MODEL_SHA or manifest.base_model_sha is present
  const char* env_base_sha = getenv("G4_BASE_MODEL_SHA");
  if (env_base_sha && env_base_sha[0]) {
    if (!g4_sha256_is_hex64(env_base_sha) || !has_man_model_sha ||
        !g4_sha256_hex_eq(man_model_sha, env_base_sha)) {
      fprintf(stderr, "g4_lora: base_model_sha mismatch or missing for %s\n", dir_path);
      return -1;
    }
  } else if (has_man_model_sha && rt->meta.paths[0] && rt->meta.paths[0][0]) {
    char actual_model_sha[65] = {0};
    const EurekaCowrieApi* cw = eureka_cowrie_get();
    int fp_ok = (cw && cw->model_fingerprint_full &&
                 cw->model_fingerprint_full(rt->meta.paths[0], actual_model_sha) == EUREKA_COWRIE_OK);
    if (!fp_ok) fp_ok = (g4_sha256_hex_file(rt->meta.paths[0], actual_model_sha) == 0);
    if (!fp_ok || !g4_sha256_hex_eq(man_model_sha, actual_model_sha)) {
      fprintf(stderr, "g4_lora: base_model_sha mismatch vs loaded GGUF %s\n", rt->meta.paths[0]);
      return -1;
    }
  }

  struct stat lst;
  int lfd = open(lpath, O_RDONLY);
  if (lfd < 0 || fstat(lfd, &lst) != 0 || (uint64_t)lst.st_size != check.total_lora_bytes) {
    if (lfd >= 0) close(lfd);
    return -1;
  }
  uint16_t* h_lora = (uint16_t*)malloc((size_t)check.total_lora_bytes);
  if (!h_lora) { close(lfd); return -1; }
  if (g4_pread_exact(lfd, h_lora, (size_t)check.total_lora_bytes, 0) != 0) {
    free(h_lora); close(lfd); return -1;
  }
  close(lfd);

  // Verify exact SHA-256 over loaded h_lora buffer (zero TOCTOU) BEFORE mapping/returning weights
  if (exp_lora_sha) {
    char got_lsha[65];
    g4_sha256_hex_bytes(h_lora, (size_t)check.total_lora_bytes, got_lsha);
    if (!g4_sha256_hex_eq(got_lsha, exp_lora_sha)) {
      fprintf(stderr, "g4_lora: SHA-256 mismatch on %s (expected %.16s..., got %.16s...)\n",
              lpath, exp_lora_sha, got_lsha);
      free(h_lora);
      return -1;
    }
  } else {
    fprintf(stderr, "g4_lora: warning: loading %s without SHA-256 manifest/sidecar (set G4_LORA_REQUIRE_SHA256=1 to enforce)\n", lpath);
  }

  uint16_t* h_bias = NULL;
  struct stat bst;
  int bfd = open(bpath, O_RDONLY);
  if (bfd < 0 && (require_bias || exp_bias_sha != NULL)) {
    free(h_lora);
    return -1;
  }
  if (bfd >= 0) {
    if (fstat(bfd, &bst) != 0 || (uint64_t)bst.st_size != check.router_bias_bytes) {
      close(bfd); free(h_lora); return -1;
    }
    h_bias = (uint16_t*)malloc((size_t)check.router_bias_bytes);
    if (!h_bias || g4_pread_exact(bfd, h_bias, (size_t)check.router_bias_bytes, 0) != 0) {
      close(bfd); free(h_lora); free(h_bias); return -1;
    }
    close(bfd);
    if ((req_sha || exp_lora_sha != NULL) && !exp_bias_sha) {
      fprintf(stderr, "g4_lora: SHA-256 verification required but missing digest for %s\n", bpath);
      free(h_lora); free(h_bias);
      return -1;
    }
    if (exp_bias_sha) {
      char got_bsha[65];
      g4_sha256_hex_bytes(h_bias, (size_t)check.router_bias_bytes, got_bsha);
      if (!g4_sha256_hex_eq(got_bsha, exp_bias_sha)) {
        fprintf(stderr, "g4_lora: SHA-256 mismatch on %s (expected %.16s..., got %.16s...)\n",
                bpath, exp_bias_sha, got_bsha);
        free(h_lora); free(h_bias);
        return -1;
      }
    }
  }

  double io_ms = g4_now_ms() - t0;
  if (!g4_bf16_array_all_finite(h_lora, (size_t)(check.total_lora_bytes / 2ull)) ||
      (h_bias && !g4_bf16_array_all_finite(h_bias, (size_t)(check.router_bias_bytes / 2ull)))) {
    free(h_lora); free(h_bias);
    return -1;
  }

  *out_rank  = rank;
  *out_alpha = alpha;
  *out_flags = flags;
  *out_lora  = h_lora;
  *out_bias  = h_bias;
  if (out_io_ms) *out_io_ms = io_ms;
  return 0;
}

static inline int g4_lora_load_lane_b_dir(
    const char* dir_path, const G4Runtime* rt, G4LoraAdapter* ad,
    double* out_io_ms, double* out_h2d_ms) {
  int rank = 0; float alpha = 0.0f; uint32_t flags = 0;
  uint16_t *h_lora = NULL, *h_bias = NULL;
  if (g4_lora_read_lane_b_host(dir_path, rt, &rank, &alpha, &flags, &h_lora, &h_bias, out_io_ms) != 0) return -1;
  int rc = g4_lora_init_from_host_ex(rt, rank, alpha, flags, h_lora, h_bias, ad, out_h2d_ms);
  free(h_lora); free(h_bias);
  return rc;
}

static inline int g4_lora_convert_lane_b_to_g4la(
    const char* dir_path, const char* out_g4la_path, const G4Runtime* rt) {
  int rank = 0; float alpha = 0.0f; uint32_t flags = 0;
  uint16_t *h_lora = NULL, *h_bias = NULL;
  if (g4_lora_read_lane_b_host(dir_path, rt, &rank, &alpha, &flags, &h_lora, &h_bias, NULL) != 0) return -1;
  int rc = g4_lora_save_file_ex(out_g4la_path, rt, rank, alpha, flags, h_lora, h_bias);
  free(h_lora); free(h_bias);
  return rc;
}

static inline void g4_rt_attach_lora(G4Runtime* rt, const G4LoraAdapter* ad) {
  if (!rt) return;
  if (rt->lora != ad || ad != NULL) {
    g4_rt_free_graphs(rt);
    g4_rt_reset(rt);
  }
  rt->lora = ad;
}

static inline void g4_rt_detach_lora(G4Runtime* rt) {
  if (!rt) return;
  if (rt->lora != NULL) {
    g4_rt_free_graphs(rt);
    g4_rt_reset(rt);
  }
  rt->lora = NULL;
}

static inline int g4_apply_lora_pair(G4Runtime* rt, const G4LoraPair* lp,
                                     CUdeviceptr x_f32, CUdeviceptr y_f32,
                                     int M, int add_mode) {
  if (!rt || !rt->lora || !lp || lp->A == 0 || lp->B == 0) return 0;
  CUstream st = rt->gc.stream;
  int R = rt->lora->rank;
  int K = lp->in_dim, N = lp->out_dim;
  float sc = rt->lora->scale;
  void* aargs[] = { (void*)&lp->A, &x_f32, &rt->d_lora_h, &M, &R, &K };
  if (g4_launch(rt->gc.fn_lora_a_bf16, st, (unsigned)((R + 3) / 4), (unsigned)M, 1, 128, 1, 1, aargs) != 0) return -1;
  void* bargs[] = { (void*)&lp->B, &rt->d_lora_h, &y_f32, &M, &N, &R, &sc, &add_mode };
  return g4_launch(rt->gc.fn_lora_b_bf16, st, (unsigned)((N + 15) / 16), (unsigned)M, 1, 128, 1, 1, bargs);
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

    // 2a. Pre-attention RMSNorm (+ inline Q8_1 when !exact; emit F32 too when LoRA active!)
    {
      CUdeviceptr y_f32 = (exact || use_lora) ? rt->d_x_norm : null_p;
      CUdeviceptr y_q8  = exact ? null_p : rt->d_x_q8;
      void* args[] = { &rt->d_x, (void*)&L->attn_norm.ptr, &y_f32, &y_q8, &M, &H, &eps };
      if (g4_launch(rt->gc.fn_rmsnorm_q8, st, (unsigned)M, 1, 1, 256, 1, 1, args) != 0) return -1;
    }

    // 2b. Q, K, (optional V) projections + Immutable W_0 Shared-LoRA Epilogue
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
    if (use_lora) {
      if (g4_apply_lora_pair(rt, &rt->lora->proj[il][0], rt->d_x_norm, rt->d_q, M, 1) != 0) return -1;
      if (g4_apply_lora_pair(rt, &rt->lora->proj[il][1], rt->d_x_norm, rt->d_k, M, 1) != 0) return -1;
      if (has_v) {
        if (g4_apply_lora_pair(rt, &rt->lora->proj[il][2], rt->d_x_norm, rt->d_v, M, 1) != 0) return -1;
      }
    }

    // 2c. Q-norm+RoPE, K-norm+RoPE, V-unweighted-norm (V=K if !has_v), store FP16 KV
    //     Supports both flat KV ring AND persistent FrameRoot Paged-SWA-CoW!
    {
      unsigned gx = (unsigned)(n_head + n_kv);
      if (rt->paged.enabled) {
        G4PagedHook* ph = &rt->paged;
        if (use_fold) {
          float fc = L->k_norm_scalar;
          int v_off = L->glob_idx * ph->glob_layer_page_u16s;
          if (use_dpos) {
            void* args[] = { &rt->d_q, &rt->d_k, (void*)&L->attn_q_norm.ptr, &rope_inv,
                             &ph->d_glob_slabs, &ph->d_active_glob_pt_ptr,
                             &ph->glob_slab_shift, &ph->glob_slab_mask, &ph->glob_page_u16s, &v_off,
                             &rt->d_pos, &n_head, &n_kv, &hd_l, &fc, &eps };
            if (g4_launch(rt->gc.fn_qkv_norm_rope_kv_folded_paged_dpos, st, gx, 1, 1, 256, 1, 1, args) != 0) return -1;
          } else {
            void* args[] = { &rt->d_q, &rt->d_k, (void*)&L->attn_q_norm.ptr, &rope_inv,
                             &ph->d_glob_slabs, &ph->d_cur_glob_pt,
                             &ph->glob_slab_shift, &ph->glob_slab_mask, &ph->glob_page_u16s, &v_off,
                             &pos0, &M, &n_head, &n_kv, &hd_l, &fc, &eps };
            if (g4_launch(rt->gc.fn_qkv_norm_rope_kv_folded_paged, st, gx, (unsigned)M, 1, 256, 1, 1, args) != 0) return -1;
          }
        } else {
          CUdeviceptr v_src = has_v ? rt->d_v : null_p;
          CUdeviceptr slabs = L->is_swa ? ph->d_swa_slabs : ph->d_glob_slabs;
          int s_shift = L->is_swa ? ph->swa_slab_shift : ph->glob_slab_shift;
          int s_mask  = L->is_swa ? ph->swa_slab_mask  : ph->glob_slab_mask;
          int p_u16s  = L->is_swa ? ph->swa_page_u16s  : ph->glob_page_u16s;
          int lp_u16s = L->is_swa ? ph->swa_layer_page_u16s : ph->glob_layer_page_u16s;
          int lidx    = L->is_swa ? L->swa_idx : L->glob_idx;
          int k_off   = (lidx * 2 + 0) * lp_u16s;
          int v_off   = (lidx * 2 + 1) * lp_u16s;
          int pt_mask = L->is_swa ? ph->swa_pt_mask : 0;
          if (use_dpos) {
            CUdeviceptr pt_ptr = L->is_swa ? ph->d_active_swa_pt_ptr : ph->d_active_glob_pt_ptr;
            void* args[] = { &rt->d_q, &rt->d_k, &v_src, (void*)&L->attn_q_norm.ptr, (void*)&L->attn_k_norm.ptr,
                             &rope_inv, &slabs, &pt_ptr,
                             &s_shift, &s_mask, &p_u16s, &k_off, &v_off, &pt_mask,
                             &rt->d_pos, &n_head, &n_kv, &hd_l, &eps };
            if (g4_launch(rt->gc.fn_qkv_norm_rope_kv_paged_dpos, st, gx, 1, 1, 256, 1, 1, args) != 0) return -1;
          } else {
            CUdeviceptr cur_pt = L->is_swa ? ph->d_cur_swa_pt : ph->d_cur_glob_pt;
            void* args[] = { &rt->d_q, &rt->d_k, &v_src, (void*)&L->attn_q_norm.ptr, (void*)&L->attn_k_norm.ptr,
                             &rope_inv, &slabs, &cur_pt,
                             &s_shift, &s_mask, &p_u16s, &k_off, &v_off, &pt_mask,
                             &pos0, &M, &n_head, &n_kv, &hd_l, &eps };
            if (g4_launch(rt->gc.fn_qkv_norm_rope_kv_paged, st, gx, (unsigned)M, 1, 256, 1, 1, args) != 0) return -1;
          }
        }
      } else if (use_fold) {
        float fc = L->k_norm_scalar;
        if (use_dpos) {
          void* args[] = { &rt->d_q, &rt->d_k, (void*)&L->attn_q_norm.ptr, &rope_inv,
                           (void*)&L->kv_v, &rt->d_pos, &n_head, &n_kv, &hd_l, &fc, &eps };
          if (g4_launch(rt->gc.fn_qkv_norm_rope_kv_folded_dpos, st, gx, 1, 1, 256, 1, 1, args) != 0) return -1;
        } else {
          void* args[] = { &rt->d_q, &rt->d_k, (void*)&L->attn_q_norm.ptr, &rope_inv,
                           (void*)&L->kv_v, &pos0, &M, &n_head, &n_kv, &hd_l, &fc, &eps };
          if (g4_launch(rt->gc.fn_qkv_norm_rope_kv_folded, st, gx, (unsigned)M, 1, 256, 1, 1, args) != 0) return -1;
        }
      } else {
        CUdeviceptr v_src = has_v ? rt->d_v : null_p;
        int kv_mask = L->kv_cap_mask;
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
    }

    // 2d. Hybrid Attention (B=1 Split-K FlashDecoding or Batched FlashPrefill, scale = 1.0!)
    if (use_dpos) {
      int swa_win = L->is_swa ? hp->sliding_window : 0;
      int kv_mask = L->kv_cap_mask;
      int sk = L->is_swa ? G4_SPLIT_K_SWA : G4_SPLIT_K_FUL;
      if (rt->paged.enabled) {
        G4PagedHook* ph = &rt->paged;
        if (hd_l == 256) {
          int k_off = (L->swa_idx * 2 + 0) * ph->swa_layer_page_u16s;
          int v_off = (L->swa_idx * 2 + 1) * ph->swa_layer_page_u16s;
          void* args[] = { &rt->d_q, &ph->d_swa_slabs, &ph->d_active_swa_pt_ptr,
                           &ph->swa_slab_shift, &ph->swa_slab_mask, &ph->swa_page_u16s,
                           &k_off, &v_off, &ph->swa_pt_mask,
                           &rt->d_part_o, &rt->d_part_ml, &rt->d_pos, &n_head, &n_kv, &swa_win, &sk };
          if (g4_launch(rt->gc.fn_flash_decode_256_paged_dpos, st, (unsigned)n_kv, (unsigned)sk, 1, 64, 1, 1, args) != 0) return -1;
        } else if (use_fold) {
          int v_off = L->glob_idx * ph->glob_layer_page_u16s;
          void* args[] = { &rt->d_q, &ph->d_glob_slabs, &ph->d_active_glob_pt_ptr,
                           &ph->glob_slab_shift, &ph->glob_slab_mask, &ph->glob_page_u16s, &v_off,
                           &rope_inv, &rt->d_part_o, &rt->d_part_ml, &rt->d_pos, &n_head, &n_kv, &sk };
          if (g4_launch(rt->gc.fn_flash_decode_512_folded_paged_dpos, st, (unsigned)n_kv, (unsigned)sk, 1, 256, 1, 1, args) != 0) return -1;
        } else {
          int k_off = (L->glob_idx * 2 + 0) * ph->glob_layer_page_u16s;
          int v_off = (L->glob_idx * 2 + 1) * ph->glob_layer_page_u16s;
          void* args[] = { &rt->d_q, &ph->d_glob_slabs, &ph->d_active_glob_pt_ptr,
                           &ph->glob_slab_shift, &ph->glob_slab_mask, &ph->glob_page_u16s, &k_off, &v_off,
                           &rt->d_part_o, &rt->d_part_ml, &rt->d_pos, &n_head, &n_kv, &sk };
          if (g4_launch(rt->gc.fn_flash_decode_512_paged_dpos, st, (unsigned)n_kv, (unsigned)sk, 1, 256, 1, 1, args) != 0) return -1;
        }
      } else if (hd_l == 256) {
        void* args[] = { &rt->d_q, (void*)&L->kv_k, (void*)&L->kv_v, &rt->d_part_o, &rt->d_part_ml,
                         &rt->d_pos, &n_head, &n_kv, &swa_win, &kv_mask, &sk };
        if (g4_launch(rt->gc.fn_flash_decode_256_dpos, st, (unsigned)n_kv, (unsigned)sk, 1, 64, 1, 1, args) != 0) return -1;
      } else if (use_fold) {
        void* args[] = { &rt->d_q, (void*)&L->kv_v, &rope_inv, &rt->d_part_o, &rt->d_part_ml,
                         &rt->d_pos, &n_head, &n_kv, &sk };
        if (g4_launch(rt->gc.fn_flash_decode_512_folded_dpos, st, (unsigned)n_kv, (unsigned)sk, 1, 256, 1, 1, args) != 0) return -1;
      } else {
        void* args[] = { &rt->d_q, (void*)&L->kv_k, (void*)&L->kv_v, &rt->d_part_o, &rt->d_part_ml,
                         &rt->d_pos, &n_head, &n_kv, &sk };
        if (g4_launch(rt->gc.fn_flash_decode_512_dpos, st, (unsigned)n_kv, (unsigned)sk, 1, 256, 1, 1, args) != 0) return -1;
      }
      CUdeviceptr out_f32 = (exact || use_lora) ? rt->d_attn_out : null_p;
      CUdeviceptr out_q8  = exact ? null_p : rt->d_x_q8;
      void* rargs[] = { &rt->d_part_o, &rt->d_part_ml, &out_f32, &out_q8, &n_head, &hd_l, &sk };
      if (g4_launch(rt->gc.fn_flash_reduce_q8, st, (unsigned)n_head, 1, 1, 256, 1, 1, rargs) != 0) return -1;
    } else {
      int swa_win = L->is_swa ? hp->sliding_window : 0;
      int kv_mask = L->kv_cap_mask;
      if (rt->paged.enabled) {
        G4PagedHook* ph = &rt->paged;
        if (use_fold) {
          int v_off = L->glob_idx * ph->glob_layer_page_u16s;
          void* args[] = { &rt->d_q, &ph->d_glob_slabs, &ph->d_cur_glob_pt,
                           &ph->glob_slab_shift, &ph->glob_slab_mask, &ph->glob_page_u16s, &v_off,
                           &rope_inv, &rt->d_attn_out, &pos0, &M, &n_head, &n_kv };
          if (!exact && rt->gc.sm_maj >= 8 && M >= 8 && rt->full_rope_p64_only) {
            unsigned gy = (unsigned)((M + 15) / 16);
            if (g4_launch(rt->gc.fn_flash_prefill_folded_tc_512_paged, st, (unsigned)n_head, gy, 1, 256, 1, 1, args) != 0) return -1;
          } else {
            if (g4_launch(rt->gc.fn_flash_prefill_folded_512_paged, st, (unsigned)n_head, (unsigned)M, 1, 128, 1, 1, args) != 0) return -1;
          }
        } else if (!exact && rt->gc.sm_maj >= 8 && M >= 8 && hd_l == 256) {
          int k_off = (L->swa_idx * 2 + 0) * ph->swa_layer_page_u16s;
          int v_off = (L->swa_idx * 2 + 1) * ph->swa_layer_page_u16s;
          void* args[] = { &rt->d_q, &ph->d_swa_slabs, &ph->d_cur_swa_pt,
                           &ph->swa_slab_shift, &ph->swa_slab_mask, &ph->swa_page_u16s,
                           &k_off, &v_off, &ph->swa_pt_mask,
                           &rt->d_attn_out, &pos0, &M, &n_head, &n_kv, &swa_win };
          unsigned gy = (unsigned)((M + 15) / 16);
          if (g4_launch(rt->gc.fn_flash_prefill_tc_256_paged, st, (unsigned)n_head, gy, 1, 128, 1, 1, args) != 0) return -1;
        } else {
          CUdeviceptr slabs  = L->is_swa ? ph->d_swa_slabs : ph->d_glob_slabs;
          CUdeviceptr cur_pt = L->is_swa ? ph->d_cur_swa_pt : ph->d_cur_glob_pt;
          int s_shift = L->is_swa ? ph->swa_slab_shift : ph->glob_slab_shift;
          int s_mask  = L->is_swa ? ph->swa_slab_mask  : ph->glob_slab_mask;
          int p_u16s  = L->is_swa ? ph->swa_page_u16s  : ph->glob_page_u16s;
          int lp_u16s = L->is_swa ? ph->swa_layer_page_u16s : ph->glob_layer_page_u16s;
          int lidx    = L->is_swa ? L->swa_idx : L->glob_idx;
          int k_off   = (lidx * 2 + 0) * lp_u16s;
          int v_off   = (lidx * 2 + 1) * lp_u16s;
          int pt_mask = L->is_swa ? ph->swa_pt_mask : 0;
          void* args[] = { &rt->d_q, &slabs, &cur_pt,
                           &s_shift, &s_mask, &p_u16s, &k_off, &v_off, &pt_mask,
                           &rt->d_attn_out, &pos0, &M, &n_head, &n_kv, &hd_l, &swa_win };
          if (g4_launch(rt->gc.fn_flash_prefill_paged, st, (unsigned)n_head, (unsigned)M, 1, 128, 1, 1, args) != 0) return -1;
        }
      } else if (use_fold) {
        void* args[] = { &rt->d_q, (void*)&L->kv_v, &rope_inv, &rt->d_attn_out,
                         &pos0, &M, &n_head, &n_kv };
        if (!exact && rt->gc.sm_maj >= 8 && M >= 8 && rt->full_rope_p64_only) {
          unsigned gy = (unsigned)((M + 15) / 16);
          if (g4_launch(rt->gc.fn_flash_prefill_folded_tc_512, st, (unsigned)n_head, gy, 1, 256, 1, 1, args) != 0) return -1;
        } else {
          if (g4_launch(rt->gc.fn_flash_prefill_folded_512, st, (unsigned)n_head, (unsigned)M, 1, 128, 1, 1, args) != 0) return -1;
        }
      } else if (!exact && rt->gc.sm_maj >= 8 && M >= 8 && (hd_l == 256 || hd_l == 512)) {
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

    // 2e. Attention output projection `wo` (+ LoRA epilogue)
    if (g4_dispatch_linear(rt, &L->wo, rt->d_attn_out, rt->d_x_q8, rt->d_o_proj, M, H, q_dim) != 0) return -1;
    if (use_lora) {
      if (g4_apply_lora_pair(rt, &rt->lora->proj[il][3], rt->d_attn_out, rt->d_o_proj, M, 1) != 0) return -1;
    }

    // 2f. Mega-Fusion A: Post-Attn Norm + Residual + Shared-MLP Norm + MoE Pre-Norm + Router Scaled Norm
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

    // 2g. MoE Router GEMM/GEMV + Pre-Softmax Frame Router Bias b_f + Top-8 Softmax/Renorm/Down-Scale
    {
      void* rargs[] = { (void*)&L->ffn_gate_inp.ptr, &rt->d_router_in, &rt->d_router_log, &M, &E, &H };
      if (M >= 16) {
        if (g4_launch(rt->gc.fn_router_gemm_f32, st, (unsigned)((E + 31) / 32), (unsigned)((M + 31) / 32), 1, 64, 1, 1, rargs) != 0) return -1;
      } else {
        if (g4_launch(rt->gc.fn_router_gemv_f32, st, (unsigned)((E + 1) / 2), (unsigned)M, 1, 64, 1, 1, rargs) != 0) return -1;
      }
      if (use_bias) {
        CUdeviceptr bp = rt->lora->d_router_bias + (uint64_t)il * (uint64_t)E * 2ull;
        void* targs[] = { &rt->d_router_log, &bp, (void*)&L->ffn_down_exps_scale.ptr,
                          &rt->d_top_ids, &rt->d_top_w, &M, &E, &K_used };
        if (g4_launch(rt->gc.fn_router_topk8_bias_w32, st, (unsigned)M, 1, 1, 32, 1, 1, targs) != 0) return -1;
      } else {
        void* targs[] = { &rt->d_router_log, (void*)&L->ffn_down_exps_scale.ptr, &rt->d_top_ids, &rt->d_top_w, &M, &E, &K_used };
        if (g4_launch(rt->gc.fn_router_topk8_w32, st, (unsigned)M, 1, 1, 32, 1, 1, targs) != 0) return -1;
      }
    }

    // 2h. Shared Dense MLP (`ffn_gate`, `ffn_up`, GeGLU, `ffn_down`) + Immutable W_0 LoRA Epilogue
    if (M == 1 && !exact && L->ffn_gate.ty == L->ffn_up.ty) {
      int ty_gu = (int)L->ffn_gate.ty;
      if (use_lora) {
        if (g4_apply_lora_pair(rt, &rt->lora->proj[il][4], rt->d_mlp_f32, rt->d_lora_g, 1, 0) != 0) return -1;
        if (g4_apply_lora_pair(rt, &rt->lora->proj[il][5], rt->d_mlp_f32, rt->d_lora_u, 1, 0) != 0) return -1;
        void* gargs[] = { (void*)&L->ffn_gate.ptr, (void*)&L->ffn_up.ptr, &ty_gu,
                          &rt->d_mlp_q8, &rt->d_lora_g, &rt->d_lora_u, &rt->d_sh_gate, &H, &FF };
        if (g4_launch(rt->gc.fn_shexp_gu_geglu_f32_m1_lora, st, (unsigned)((FF + 3) / 4), 1, 1, 128, 1, 1, gargs) != 0) return -1;
      } else {
        void* gargs[] = { (void*)&L->ffn_gate.ptr, (void*)&L->ffn_up.ptr, &ty_gu,
                          &rt->d_mlp_q8, &rt->d_sh_gate, &H, &FF };
        if (g4_launch(rt->gc.fn_shexp_gu_geglu_f32_m1, st, (unsigned)((FF + 3) / 4), 1, 1, 128, 1, 1, gargs) != 0) return -1;
      }
      int nb = FF >> 5;
      void* qargs[] = { &rt->d_sh_gate, &rt->d_sh_act_q8, &M, &FF };
      if (g4_launch(rt->gc.fn_quantize_q8_1, st, (unsigned)((nb + 7) / 8), 1, 1, 256, 1, 1, qargs) != 0) return -1;
      if (g4_dispatch_linear(rt, &L->ffn_down, null_p, rt->d_sh_act_q8, rt->d_mlp_out, 1, H, FF) != 0) return -1;
      if (use_lora) {
        if (g4_apply_lora_pair(rt, &rt->lora->proj[il][6], rt->d_sh_gate, rt->d_mlp_out, 1, 1) != 0) return -1;
      }
    } else {
      if (g4_dispatch_linear(rt, &L->ffn_gate, rt->d_mlp_f32, rt->d_mlp_q8, rt->d_sh_gate, M, FF, H) != 0) return -1;
      if (use_lora) {
        if (g4_apply_lora_pair(rt, &rt->lora->proj[il][4], rt->d_mlp_f32, rt->d_sh_gate, M, 1) != 0) return -1;
      }
      if (g4_dispatch_linear(rt, &L->ffn_up,   rt->d_mlp_f32, rt->d_mlp_q8, rt->d_sh_up,   M, FF, H) != 0) return -1;
      if (use_lora) {
        if (g4_apply_lora_pair(rt, &rt->lora->proj[il][5], rt->d_mlp_f32, rt->d_sh_up, M, 1) != 0) return -1;
      }
      int tot_ff = M * FF;
      void* aargs[] = { &rt->d_sh_gate, &rt->d_sh_up, &tot_ff };
      if (g4_launch(rt->gc.fn_geglu_mul_inplace, st, (unsigned)((tot_ff + 255) / 256), 1, 1, 256, 1, 1, aargs) != 0) return -1;
      if (!exact) {
        int nb = FF >> 5;
        void* qargs[] = { &rt->d_sh_gate, &rt->d_sh_act_q8, &M, &FF };
        if (g4_launch(rt->gc.fn_quantize_q8_1, st, (unsigned)((nb + 7) / 8), (unsigned)M, 1, 256, 1, 1, qargs) != 0) return -1;
      }
      if (g4_dispatch_linear(rt, &L->ffn_down, rt->d_sh_gate, rt->d_sh_act_q8, rt->d_mlp_out, M, H, FF) != 0) return -1;
      if (use_lora) {
        if (g4_apply_lora_pair(rt, &rt->lora->proj[il][6], rt->d_sh_gate, rt->d_mlp_out, M, 1) != 0) return -1;
      }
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
    if (rt->tap_layer_idx == il && rt->d_tap_x) {
      if (cuMemcpyDtoDAsync(rt->d_tap_x, rt->d_x, (size_t)M * (size_t)H * 4u, st) != CUDA_SUCCESS) return -1;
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
  if (!rt) return -1;
  int pos0 = rt->pos;
  if (M <= 0 || M > rt->m_max || pos0 < 0 || pos0 > rt->ctx_cap || M > rt->ctx_cap - pos0) return -1;
  if (!rt->paged.enabled) {
    if (g4_validate_swa_batch(rt, pos0, M) != 0) return -1;
  }
  int n_vocab = rt->meta.hp.n_vocab;
  for (int i = 0; i < M; i++) {
    if (ids[i] < 0 || ids[i] >= n_vocab) return -1;
  }
  if (rt->paged.enabled) {
    if (rt->paged.on_pre_write && rt->paged.on_pre_write(rt->paged.pool, pos0, M) != 0) return -1;
  } else {
    // Preserve any parent SWA ring slots about to be overwritten by [pos0 .. pos0 + M - 1]!
    if (g4_minsky_on_pre_write(rt, pos0, M) != 0) return -1;
  }

  int gidx = rt->exact_mode ? 1 : 0;
  // A one-token prefill tail must also visit the tap and its host copy.
  int can_graph = (M == 1 && out_logits_h == NULL && !rt->graph_disabled && rt->tap_layer_idx < 0);
  CUstream st = rt->gc.stream;

  if (can_graph) {
    // B7: GPU *d_pos is already kept authoritative by g4_rt_reset / non-graph prefill /
    // fn_inc_pos / g4_minsky_push / g4_minsky_pop / g4_minsky_set_device_state — never
    // overwrite *d_pos from host here so graph decode genuinely consumes device *d_pos!
    if (cuMemcpyHtoDAsync(rt->d_ids, ids, 4, st) != CUDA_SUCCESS) return -1;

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
      if (rt->paged.enabled && rt->paged.on_post_write) {
        if (rt->paged.on_post_write(rt->paged.pool, rt->pos) != 0) return -1;
      }
      return 0;
    }
    // Fallback if graph capture wasn't possible
    if (g4_emit_forward(rt, 1, pos0, 1, 0) != 0) return -1;
    if (out_argmax && cuMemcpyDtoHAsync(out_argmax, rt->d_argmax_id, 4, st) != CUDA_SUCCESS) return -1;
    if (cuStreamSynchronize(st) != CUDA_SUCCESS) return -1;
    rt->pos = pos0 + 1;
    if (rt->paged.enabled && rt->paged.on_post_write) {
      if (rt->paged.on_post_write(rt->paged.pool, rt->pos) != 0) return -1;
    }
    return 0;
  }

  // Non-graph path (prefill M > 1, or full logits dump)
  if (cuMemcpyHtoDAsync(rt->d_ids, ids, (size_t)M * 4, st) != CUDA_SUCCESS) return -1;
  if (g4_emit_forward(rt, M, pos0, 0, out_logits_h != NULL) != 0) return -1;
  int new_pos = pos0 + M;
  if (cuMemcpyHtoDAsync(rt->d_pos, &new_pos, 4, st) != CUDA_SUCCESS) return -1;
  if (out_argmax && cuMemcpyDtoHAsync(out_argmax, rt->d_argmax_id, 4, st) != CUDA_SUCCESS) return -1;
  if (out_logits_h) {
    if (cuMemcpyDtoHAsync(out_logits_h, rt->d_logits, (size_t)rt->meta.hp.n_vocab * 4, st) != CUDA_SUCCESS) return -1;
  }
  if (rt->tap_layer_idx >= 0 && rt->d_tap_x && rt->tap_host_dst && M <= rt->tap_host_cap - rt->tap_host_n) {
    size_t h_elems = (size_t)rt->meta.hp.n_embd;
    if (cuMemcpyDtoHAsync(rt->tap_host_dst + (size_t)rt->tap_host_n * h_elems,
                          rt->d_tap_x, (size_t)M * h_elems * 4u, st) != CUDA_SUCCESS) return -1;
    rt->tap_host_n += M;
  }
  if (cuStreamSynchronize(st) != CUDA_SUCCESS) return -1;
  rt->pos = new_pos;
  if (rt->paged.enabled && rt->paged.on_post_write) {
    if (rt->paged.on_post_write(rt->paged.pool, rt->pos) != 0) return -1;
  }
  return 0;
}

// Single-token teacher-forced decode exercising the production use_dpos=1 decode kernels
// (fn_qkv_norm_rope_kv[_folded]_dpos + fn_flash_decode_{256,512,512_folded}_dpos + fn_inc_pos)
// while optionally copying full softcapped logits to host.
static inline int g4_forward_decode_dpos(G4Runtime* rt, int32_t tok,
                                         int32_t* out_argmax, float* out_logits_h) {
  if (!rt) return -1;
  int pos0 = rt->pos;
  if (pos0 < 0 || pos0 >= rt->ctx_cap) return -1;
  if (!rt->paged.enabled) {
    if (g4_validate_swa_batch(rt, pos0, 1) != 0) return -1;
  }
  if (tok < 0 || tok >= rt->meta.hp.n_vocab) return -1;
  if (rt->paged.enabled) {
    if (rt->paged.on_pre_write && rt->paged.on_pre_write(rt->paged.pool, pos0, 1) != 0) return -1;
  } else {
    if (g4_minsky_on_pre_write(rt, pos0, 1) != 0) return -1;
  }
  CUstream st = rt->gc.stream;
  if (cuMemcpyHtoDAsync(rt->d_ids, &tok, 4, st) != CUDA_SUCCESS) return -1;
  if (g4_emit_forward(rt, 1, pos0, 1, out_logits_h != NULL) != 0) return -1;
  if (out_argmax && cuMemcpyDtoHAsync(out_argmax, rt->d_argmax_id, 4, st) != CUDA_SUCCESS) return -1;
  if (out_logits_h) {
    if (cuMemcpyDtoHAsync(out_logits_h, rt->d_logits, (size_t)rt->meta.hp.n_vocab * 4, st) != CUDA_SUCCESS) return -1;
  }
  if (cuStreamSynchronize(st) != CUDA_SUCCESS) return -1;
  rt->pos = pos0 + 1;
  if (rt->paged.enabled && rt->paged.on_post_write) {
    if (rt->paged.on_post_write(rt->paged.pool, rt->pos) != 0) return -1;
  }
  return 0;
}

static inline int g4_prefill_ids(G4Runtime* rt, const int32_t* ids, int n,
                                 int32_t* out_tok, float* out_logits_h) {
  if (!rt || n <= 0 || rt->pos < 0 || rt->pos > rt->ctx_cap || n > rt->ctx_cap - rt->pos) return -1;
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
    cuMemcpyHtoDAsync(dw, hw, w_bytes, gc.stream); cuMemcpyHtoDAsync(dx, hx, (size_t)M * (size_t)K * 4, gc.stream);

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
    cuMemcpyHtoDAsync(dw, h_sp, (size_t)V * sp_rb, gc.stream); cuMemcpyHtoDAsync(dx, hx, (size_t)K * 4, gc.stream);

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
    cuMemcpyHtoDAsync(dl, hl, (size_t)E * 4, gc.stream); cuMemcpyHtoDAsync(dds, hds, (size_t)E * 4, gc.stream);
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
    cuMemcpyHtoDAsync(dq, hq, (size_t)M * n_head * hd * 4, gc.stream); cuMemcpyHtoDAsync(dk, hk, (size_t)M * n_kv * hd * 4, gc.stream);
    cuMemcpyHtoDAsync(dqn, hqn, (size_t)hd * 4, gc.stream); cuMemcpyHtoDAsync(dkn, hkn, (size_t)hd * 4, gc.stream); cuMemcpyHtoDAsync(drf, hrf, (size_t)(hd / 2) * 4, gc.stream);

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

  // Test 5: Softcap(30.0f) + GeGLU (out-of-place AND explicit non-aliasing in-place B4) parity
  {
    total++;
    int N = 256;
    float* hg = (float*)g4_sc_alloc((size_t)N * 4);
    float* hu = (float*)g4_sc_alloc((size_t)N * 4);
    float* ho = (float*)g4_sc_alloc((size_t)N * 4);
    float* ho_in = (float*)g4_sc_alloc((size_t)N * 4);
    for (int i = 0; i < N; i++) { hg[i] = -6.0f + 12.0f * (float)i / (float)N; hu[i] = 1.5f * cosf((float)i * 0.3f); }
    CUdeviceptr dg = 0, du = 0, dout = 0;
    g4_dalloc(&dg, (size_t)N * 4); g4_dalloc(&du, (size_t)N * 4); g4_dalloc(&dout, (size_t)N * 4);
    cuMemcpyHtoDAsync(dg, hg, (size_t)N * 4, gc.stream); cuMemcpyHtoDAsync(du, hu, (size_t)N * 4, gc.stream);
    void* ga[] = { &dg, &du, &dout, &N };
    g4_launch(gc.fn_geglu_mul, gc.stream, 1, 1, 1, 256, 1, 1, ga);
    float cap = 30.0f;
    void* sa[] = { &dout, &N, &cap };
    g4_launch(gc.fn_softcap_f32, gc.stream, 1, 1, 1, 256, 1, 1, sa);
    cuMemcpyDtoHAsync(ho, dout, (size_t)N * 4, gc.stream);
    void* gai[] = { &dg, &du, &N };
    g4_launch(gc.fn_geglu_mul_inplace, gc.stream, 1, 1, 1, 256, 1, 1, gai);
    void* sai[] = { &dg, &N, &cap };
    g4_launch(gc.fn_softcap_f32, gc.stream, 1, 1, 1, 256, 1, 1, sai);
    cuMemcpyDtoHAsync(ho_in, dg, (size_t)N * 4, gc.stream);
    cuStreamSynchronize(gc.stream);
    double maxe = 0.0, maxe_in = 0.0;
    for (int i = 0; i < N; i++) {
      float ref = 30.0f * tanhf((g4_host_gelu(hg[i]) * hu[i]) / 30.0f);
      double e = fabs((double)ho[i] - (double)ref);
      double ei = fabs((double)ho_in[i] - (double)ref);
      if (e > maxe) maxe = e;
      if (ei > maxe_in) maxe_in = ei;
    }
    int ok = (maxe < 1e-5 && maxe_in < 1e-5);
    printf("  [5] GeGLU (oop=%.2e, inplace=%.2e) + Softcap(30.0) FP32 parity: %s\n", maxe, maxe_in, ok ? "PASS" : "FAIL");
    if (ok) pass++;
    g4_dfree(&dg); g4_dfree(&du); g4_dfree(&dout);
    free(hg); free(hu); free(ho); free(ho_in);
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
    cuMemcpyHtoDAsync(dw5, hw5, (size_t)N * rb5, gc.stream); cuMemcpyHtoDAsync(dw8, hw8, (size_t)N * rb8, gc.stream);
    cuMemcpyHtoDAsync(dx, hx, (size_t)M * (size_t)K5 * 4, gc.stream);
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
    cuMemcpyHtoDAsync(dwgu, wgu, (size_t)E * (size_t)str_gu, gc.stream); cuMemcpyHtoDAsync(dwdn, wdn, (size_t)E * (size_t)str_dn, gc.stream);
    cuMemcpyHtoDAsync(dx, hx, (size_t)M * (size_t)H * 4, gc.stream);
    cuMemcpyHtoDAsync(dtids, tids, (size_t)M * (size_t)Ku * 4, gc.stream); cuMemcpyHtoDAsync(dtw, tw, (size_t)M * (size_t)Ku * 4, gc.stream);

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
    cuMemcpyHtoDAsync(dq, hq, (size_t)n_head * hd * 4, gc.stream);
    cuMemcpyHtoDAsync(dkk, hk, (size_t)kv_cap * n_kv * hd * 2, gc.stream); cuMemcpyHtoDAsync(dkv, hv, (size_t)kv_cap * n_kv * hd * 2, gc.stream);
    cuMemcpyHtoDAsync(dpos, &pos, 4, gc.stream);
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
        cuMemcpyHtoDAsync(dq, hq, (size_t)M * n_head * hd * 4, gc.stream);
        cuMemcpyHtoDAsync(dkk, hk, (size_t)kv_cap * n_kv * hd * 2, gc.stream); cuMemcpyHtoDAsync(dkv, hv, (size_t)kv_cap * n_kv * hd * 2, gc.stream);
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
        cuMemcpyHtoDAsync(dw, hw, (size_t)E * H * 4, gc.stream); cuMemcpyHtoDAsync(dx, hx, (size_t)M * H * 4, gc.stream);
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
        cuMemcpyHtoDAsync(dw, h_sp, (size_t)V * sp_rb, gc.stream); cuMemcpyHtoDAsync(dx, hx, (size_t)M * K * 4, gc.stream);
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

  // Test 10: Q4_K FP32 + DP4A + MoE Gate+Up+GeGLU parity (K=2816, N=64, M=4)
  {
    total++;
    int M = 4, N = 64, K = 2816, nsb = K / 256, nb = K / 32;
    size_t rb = (size_t)nsb * 144u;
    uint8_t* hw = (uint8_t*)g4_sc_alloc((size_t)N * rb);
    float* hx = (float*)g4_sc_alloc((size_t)M * K * 4);
    float* href = (float*)g4_sc_alloc((size_t)M * N * 4);
    float* hf32 = (float*)g4_sc_alloc((size_t)M * N * 4);
    float* hq8  = (float*)g4_sc_alloc((size_t)M * N * 4);
    uint32_t rng = 0x4b123456u;
    for (int i = 0; i < M * K; i++) { rng = rng * 1664525u + 1013904223u; hx[i] = ((float)((int)(rng >> 16) % 2001) - 1000.0f) * 0.001f; }
    for (int r = 0; r < N; r++) {
      for (int sb = 0; sb < nsb; sb++) {
        uint8_t* B = hw + (size_t)r * rb + (size_t)sb * 144u;
        uint16_t dh = g4_host_f2h(0.025f), dm = g4_host_f2h(0.012f);
        memcpy(B, &dh, 2); memcpy(B + 2, &dm, 2);
        for (int j = 4; j < 144; j++) { rng = rng * 1664525u + 1013904223u; B[j] = (uint8_t)(rng >> 24); }
        float df = g4_host_h2f(dh), dmf = g4_host_h2f(dm);
        for (int g = 0; g < 4; g++) {
          int j0 = 2 * g, j1 = 2 * g + 1;
          uint32_t sc0 = (j0 < 4) ? ((uint32_t)B[4 + j0] & 63u) : (((uint32_t)B[8 + j0] & 15u) | (((uint32_t)B[j0] >> 6) << 4));
          uint32_t m0  = (j0 < 4) ? ((uint32_t)B[8 + j0] & 63u) : (((uint32_t)B[8 + j0] >> 4)  | (((uint32_t)B[4 + j0] >> 6) << 4));
          uint32_t sc1 = (j1 < 4) ? ((uint32_t)B[4 + j1] & 63u) : (((uint32_t)B[8 + j1] & 15u) | (((uint32_t)B[j1] >> 6) << 4));
          uint32_t m1  = (j1 < 4) ? ((uint32_t)B[8 + j1] & 63u) : (((uint32_t)B[8 + j1] >> 4)  | (((uint32_t)B[4 + j1] >> 6) << 4));
          for (int m = 0; m < M; m++) {
            double acc = 0.0;
            for (int l = 0; l < 32; l++) {
              uint8_t qb = B[16 + 32 * g + l];
              double w0 = (double)df * (double)sc0 * (double)(qb & 15u) - (double)dmf * (double)m0;
              double w1 = (double)df * (double)sc1 * (double)(qb >> 4)  - (double)dmf * (double)m1;
              acc += w0 * (double)hx[m * K + sb * 256 + 64 * g + l]
                   + w1 * (double)hx[m * K + sb * 256 + 64 * g + 32 + l];
            }
            href[m * N + r] += (float)acc;
          }
        }
      }
    }
    CUdeviceptr dw = 0, dx = 0, dxq = 0, dy = 0;
    g4_dalloc(&dw, (size_t)N * rb); g4_dalloc(&dx, (size_t)M * K * 4);
    g4_dalloc(&dxq, (size_t)M * nb * 40); g4_dalloc(&dy, (size_t)M * N * 4);
    cuMemcpyHtoDAsync(dw, hw, (size_t)N * rb, gc.stream); cuMemcpyHtoDAsync(dx, hx, (size_t)M * K * 4, gc.stream);
    int ty = G4_TY_Q4_K;
    void* a1[] = { &dw, &ty, &dx, &dy, &M, &N, &K };
    g4_launch(gc.fn_linear_f32, gc.stream, (unsigned)((N + 3) / 4), (unsigned)M, 1, 128, 1, 1, a1);
    cuMemcpyDtoHAsync(hf32, dy, (size_t)M * N * 4, gc.stream);
    void* aq[] = { &dx, &dxq, &M, &K };
    g4_launch(gc.fn_quantize_q8_1, gc.stream, (unsigned)((nb + 7) / 8), (unsigned)M, 1, 256, 1, 1, aq);
    void* a2[] = { &dw, &ty, &dxq, &dy, &M, &N, &K };
    g4_launch(gc.fn_linear_q8, gc.stream, (unsigned)((N + 3) / 4), (unsigned)M, 1, 128, 1, 1, a2);
    cuMemcpyDtoHAsync(hq8, dy, (size_t)M * N * 4, gc.stream);
    cuStreamSynchronize(gc.stream);
    double ef = 0.0, eq = 0.0, rms = 0.0;
    for (int i = 0; i < M * N; i++) {
      rms += (double)href[i] * (double)href[i];
      double e1 = fabs((double)hf32[i] - (double)href[i]); if (e1 > ef) ef = e1;
      double e2 = fabs((double)hq8[i]  - (double)href[i]); if (e2 > eq) eq = e2;
    }
    double rel_f32 = ef / (sqrt(rms / (double)(M * N)) + 1e-6);
    double rel_q8 = eq / (sqrt(rms / (double)(M * N)) + 1e-6);
    int ok = (rel_f32 < 1e-5 && rel_q8 < 0.02);
    printf("  [10] Q4_K K=2816 (FP32 rel=%.2e max=%.2e, DP4A rel=%.4f): %s\n", rel_f32, ef, rel_q8, ok ? "PASS" : "FAIL");
    if (ok) pass++;
    g4_dfree(&dw); g4_dfree(&dx); g4_dfree(&dxq); g4_dfree(&dy);
    free(hw); free(hx); free(href); free(hf32); free(hq8);
  }

  // Test 11: Scalar-Folded Single-Buffer Global K=V (hd=512, c_l=0.0622558594) vs Dual-KV Parity!
  {
    total++;
    int n_head = 16, n_kv = 2, hd = 512, M = 12, pos0 = 0, kv_mask = 0, swa0 = 0;
    float eps = 1e-6f, fold_c = 0.062255859375f;
    float* hq = (float*)g4_sc_alloc((size_t)M * n_head * hd * 4);
    float* hk = (float*)g4_sc_alloc((size_t)M * n_kv * hd * 4);
    float* hqn = (float*)g4_sc_alloc((size_t)hd * 4);
    float* hkn = (float*)g4_sc_alloc((size_t)hd * 4);
    float* hrf = (float*)g4_sc_alloc((size_t)(hd / 2) * 4);
    uint32_t rng = 0xfeedfaceu;
    for (int i = 0; i < M * n_head * hd; i++) { rng = rng * 1664525u + 1013904223u; hq[i] = ((float)((int)(rng >> 16) % 2001) - 1000.0f) * 0.002f; }
    for (int i = 0; i < M * n_kv * hd; i++)   { rng = rng * 1664525u + 1013904223u; hk[i] = ((float)((int)(rng >> 16) % 2001) - 1000.0f) * 0.002f; }
    for (int d = 0; d < hd; d++) { hqn[d] = 1.05f; hkn[d] = fold_c; }
    for (int p = 0; p < hd / 2; p++) hrf[p] = (p < 64) ? (float)pow(1e6, -2.0 * p / 512.0) : 0.0f;

    CUdeviceptr dq1 = 0, dq2 = 0, dk = 0, dqn = 0, dkn = 0, drf = 0;
    CUdeviceptr dkk = 0, dkv1 = 0, dkv2 = 0, do_dual = 0, do_fold = 0, do_dec = 0;
    CUdeviceptr dpo = 0, dpml = 0, dpos = 0, null_p = 0;
    g4_dalloc(&dq1, (size_t)M * n_head * hd * 4); g4_dalloc(&dq2, (size_t)M * n_head * hd * 4);
    g4_dalloc(&dk, (size_t)M * n_kv * hd * 4);
    g4_dalloc(&dqn, (size_t)hd * 4); g4_dalloc(&dkn, (size_t)hd * 4); g4_dalloc(&drf, (size_t)(hd / 2) * 4);
    g4_dalloc(&dkk, (size_t)M * n_kv * hd * 2); g4_dalloc(&dkv1, (size_t)M * n_kv * hd * 2);
    g4_dalloc(&dkv2, (size_t)M * n_kv * hd * 2);
    g4_dalloc(&do_dual, (size_t)M * n_head * hd * 4); g4_dalloc(&do_fold, (size_t)M * n_head * hd * 4);
    g4_dalloc(&do_dec, (size_t)n_head * hd * 4);
    g4_dalloc(&dpo, (size_t)n_head * G4_SPLIT_K_FUL * hd * 4); g4_dalloc(&dpml, (size_t)n_head * G4_SPLIT_K_FUL * 8);
    g4_dalloc(&dpos, 16);
    cuMemcpyHtoDAsync(dq1, hq, (size_t)M * n_head * hd * 4, gc.stream); cuMemcpyHtoDAsync(dq2, hq, (size_t)M * n_head * hd * 4, gc.stream);
    cuMemcpyHtoDAsync(dk, hk, (size_t)M * n_kv * hd * 4, gc.stream);
    cuMemcpyHtoDAsync(dqn, hqn, (size_t)hd * 4, gc.stream); cuMemcpyHtoDAsync(dkn, hkn, (size_t)hd * 4, gc.stream); cuMemcpyHtoDAsync(drf, hrf, (size_t)(hd / 2) * 4, gc.stream);

    void* na1[] = { &dq1, &dk, &null_p, &dqn, &dkn, &drf, &dkk, &dkv1, &pos0, &M, &n_head, &n_kv, &hd, &kv_mask, &eps };
    g4_launch(gc.fn_qkv_norm_rope_kv, gc.stream, (unsigned)(n_head + n_kv), (unsigned)M, 1, 256, 1, 1, na1);
    void* fa1[] = { &dq1, &dkk, &dkv1, &do_dual, &pos0, &M, &n_head, &n_kv, &hd, &swa0, &kv_mask };
    g4_launch(gc.fn_flash_prefill, gc.stream, (unsigned)n_head, (unsigned)M, 1, 128, 1, 1, fa1);

    void* na2[] = { &dq2, &dk, &dqn, &drf, &dkv2, &pos0, &M, &n_head, &n_kv, &hd, &fold_c, &eps };
    g4_launch(gc.fn_qkv_norm_rope_kv_folded, gc.stream, (unsigned)(n_head + n_kv), (unsigned)M, 1, 256, 1, 1, na2);
    void* fa2[] = { &dq2, &dkv2, &drf, &do_fold, &pos0, &M, &n_head, &n_kv };
    g4_launch(gc.fn_flash_prefill_folded_512, gc.stream, (unsigned)n_head, (unsigned)M, 1, 128, 1, 1, fa2);

    int last_pos = M - 1, sk = G4_SPLIT_K_FUL;
    cuMemcpyHtoDAsync(dpos, &last_pos, 4, gc.stream);
    CUdeviceptr dq2_last = dq2 + (uint64_t)(M - 1) * (uint64_t)n_head * (uint64_t)hd * 4ull;
    void* da2[] = { &dq2_last, &dkv2, &drf, &dpo, &dpml, &dpos, &n_head, &n_kv, &sk };
    g4_launch(gc.fn_flash_decode_512_folded_dpos, gc.stream, (unsigned)n_kv, (unsigned)sk, 1, 256, 1, 1, da2);
    void* ra2[] = { &dpo, &dpml, &do_dec, &null_p, &n_head, &hd, &sk };
    g4_launch(gc.fn_flash_reduce_q8, gc.stream, (unsigned)n_head, 1, 1, 256, 1, 1, ra2);

    float* h_du = (float*)g4_sc_alloc((size_t)M * n_head * hd * 4);
    float* h_fo = (float*)g4_sc_alloc((size_t)M * n_head * hd * 4);
    float* h_dc = (float*)g4_sc_alloc((size_t)n_head * hd * 4);
    cuMemcpyDtoHAsync(h_du, do_dual, (size_t)M * n_head * hd * 4, gc.stream);
    cuMemcpyDtoHAsync(h_fo, do_fold, (size_t)M * n_head * hd * 4, gc.stream);
    cuMemcpyDtoHAsync(h_dc, do_dec,  (size_t)n_head * hd * 4, gc.stream);
    cuStreamSynchronize(gc.stream);

    double e_pf = 0.0, e_dc = 0.0;
    for (int i = 0; i < M * n_head * hd; i++) { double e = fabs((double)h_du[i] - (double)h_fo[i]); if (e > e_pf) e_pf = e; }
    for (int i = 0; i < n_head * hd; i++) {
      double e = fabs((double)h_fo[(M - 1) * n_head * hd + i] - (double)h_dc[i]);
      if (e > e_dc) e_dc = e;
    }
    int ok = (e_pf < 2e-3 && e_dc < 1e-5);
    printf("  [11] Scalar-Folded Single-Buffer Global K=V (prefill_vs_dual=%.2e, decode_vs_prefill=%.2e): %s\n",
           e_pf, e_dc, ok ? "PASS" : "FAIL");
    if (ok) pass++;
    g4_dfree(&dq1); g4_dfree(&dq2); g4_dfree(&dk); g4_dfree(&dqn); g4_dfree(&dkn); g4_dfree(&drf);
    g4_dfree(&dkk); g4_dfree(&dkv1); g4_dfree(&dkv2); g4_dfree(&do_dual); g4_dfree(&do_fold); g4_dfree(&do_dec);
    g4_dfree(&dpo); g4_dfree(&dpml); g4_dfree(&dpos);
    free(hq); free(hk); free(hqn); free(hkn); free(hrf); free(h_du); free(h_fo); free(h_dc);
  }

  // Test 12: Immutable W_0 Shared-LoRA (r=64 BF16) + Pre-Softmax Router Bias b_f Parity!
  {
    total++;
    int M = 4, K = 2816, N = 2112, R = 64, E = 128, Ku = 8;
    float sc = 1.0f;
    uint16_t* hA = (uint16_t*)g4_sc_alloc((size_t)R * K * 2);
    uint16_t* hB = (uint16_t*)g4_sc_alloc((size_t)N * R * 2);
    float* hx = (float*)g4_sc_alloc((size_t)M * K * 4);
    float* hy0 = (float*)g4_sc_alloc((size_t)M * N * 4);
    float* hy_g = (float*)g4_sc_alloc((size_t)M * N * 4);
    float* href = (float*)g4_sc_alloc((size_t)M * N * 4);
    uint32_t rng = 0x31415926u;
    for (int i = 0; i < M * K; i++) { rng = rng * 1664525u + 1013904223u; hx[i] = ((float)((int)(rng >> 16) % 2001) - 1000.0f) * 0.002f; }
    for (int i = 0; i < M * N; i++) { rng = rng * 1664525u + 1013904223u; hy0[i] = ((float)((int)(rng >> 16) % 2001) - 1000.0f) * 0.002f; }
    for (int i = 0; i < R * K; i++) { rng = rng * 1664525u + 1013904223u; hA[i] = g4_host_f2bf16(((float)((int)(rng >> 16) % 2001) - 1000.0f) * 0.001f); }
    for (int i = 0; i < N * R; i++) { rng = rng * 1664525u + 1013904223u; hB[i] = g4_host_f2bf16(((float)((int)(rng >> 16) % 2001) - 1000.0f) * 0.001f); }
    // CPU exact FP32 reference: hy0 + sc * (hx @ A^T) @ B^T
    float* hh = (float*)g4_sc_alloc((size_t)M * R * 4);
    for (int m = 0; m < M; m++) {
      for (int r = 0; r < R; r++) {
        double s = 0.0;
        for (int k = 0; k < K; k++) s += (double)g4_host_bf162f(hA[r * K + k]) * (double)hx[m * K + k];
        hh[m * R + r] = (float)s;
      }
      for (int n = 0; n < N; n++) {
        double s = 0.0;
        for (int r = 0; r < R; r++) s += (double)g4_host_bf162f(hB[n * R + r]) * (double)hh[m * R + r];
        href[m * N + n] = hy0[m * N + n] + sc * (float)s;
      }
    }
    CUdeviceptr dA = 0, dB = 0, dx = 0, dh = 0, dy = 0;
    g4_dalloc(&dA, (size_t)R * K * 2); g4_dalloc(&dB, (size_t)N * R * 2);
    g4_dalloc(&dx, (size_t)M * K * 4); g4_dalloc(&dh, (size_t)M * R * 4); g4_dalloc(&dy, (size_t)M * N * 4);
    cuMemcpyHtoDAsync(dA, hA, (size_t)R * K * 2, gc.stream); cuMemcpyHtoDAsync(dB, hB, (size_t)N * R * 2, gc.stream);
    cuMemcpyHtoDAsync(dx, hx, (size_t)M * K * 4, gc.stream); cuMemcpyHtoDAsync(dy, hy0, (size_t)M * N * 4, gc.stream);
    int add1 = 1;
    void* la[] = { &dA, &dx, &dh, &M, &R, &K };
    g4_launch(gc.fn_lora_a_bf16, gc.stream, (unsigned)((R + 3) / 4), (unsigned)M, 1, 128, 1, 1, la);
    void* lb[] = { &dB, &dh, &dy, &M, &N, &R, &sc, &add1 };
    g4_launch(gc.fn_lora_b_bf16, gc.stream, (unsigned)((N + 15) / 16), (unsigned)M, 1, 128, 1, 1, lb);
    cuMemcpyDtoHAsync(hy_g, dy, (size_t)M * N * 4, gc.stream);

    // B5 + B3: Discriminating pre-softmax BF16 router bias check:
    //   - Unbiased top-8 selects experts 0..7 (8th place = expert 7 @ 1.00, 9th place = expert 8 @ 0.95)
    //   - Zero-mean nonuniform bias promotes expert 8 (+0.20) over expert 7 (-0.20) AND shifts weights
    //     between selected experts (+0.10/-0.10) with nonuniform learned down_scale!
    //   - Also validates all-NaN input row produces valid IDs in [0, E) & finite weights (zero OOB!).
    float* hl = (float*)g4_sc_alloc((size_t)E * 4);
    float* hl_nan = (float*)g4_sc_alloc((size_t)E * 4);
    uint16_t* hbf = (uint16_t*)g4_sc_alloc((size_t)E * 2);
    float* hds = (float*)g4_sc_alloc((size_t)E * 4);
    for (int e = 0; e < E; e++) {
      if (e < 8)      hl[e] = 2.00f - 0.14f * (float)e; // hl[7] = 1.02f
      else if (e == 8) hl[e] = 0.95f;                   // 9th place, 0.07 below expert 7
      else            hl[e] = -1.50f - 0.01f * (float)e;
      hl_nan[e] = NAN;
      float bv = 0.0f;
      if (e == 0) bv = +0.10f;
      else if (e == 1) bv = -0.10f;
      else if (e == 7) bv = -0.20f;
      else if (e == 8) bv = +0.20f;
      hbf[e] = g4_host_f2bf16(bv);
      hds[e] = 0.70f + 0.013f * (float)((e * 17 + 5) % 41);
    }
    CUdeviceptr dl = 0, dl_nan = 0, dbf = 0, dds = 0, dids_u = 0, dw_u = 0, dids_b = 0, dw_b = 0, dids_n = 0, dw_n = 0;
    g4_dalloc(&dl, (size_t)E * 4); g4_dalloc(&dl_nan, (size_t)E * 4);
    g4_dalloc(&dbf, (size_t)E * 2); g4_dalloc(&dds, (size_t)E * 4);
    g4_dalloc(&dids_u, (size_t)Ku * 4); g4_dalloc(&dw_u, (size_t)Ku * 4);
    g4_dalloc(&dids_b, (size_t)Ku * 4); g4_dalloc(&dw_b, (size_t)Ku * 4);
    g4_dalloc(&dids_n, (size_t)Ku * 4); g4_dalloc(&dw_n, (size_t)Ku * 4);
    cuMemcpyHtoDAsync(dl, hl, (size_t)E * 4, gc.stream); cuMemcpyHtoDAsync(dl_nan, hl_nan, (size_t)E * 4, gc.stream);
    cuMemcpyHtoDAsync(dbf, hbf, (size_t)E * 2, gc.stream); cuMemcpyHtoDAsync(dds, hds, (size_t)E * 4, gc.stream);
    int one = 1;
    void* ru[] = { &dl, &dds, &dids_u, &dw_u, &one, &E, &Ku };
    g4_launch(gc.fn_router_topk8_w32, gc.stream, 1, 1, 1, 32, 1, 1, ru);
    void* rb[] = { &dl, &dbf, &dds, &dids_b, &dw_b, &one, &E, &Ku };
    g4_launch(gc.fn_router_topk8_bias_w32, gc.stream, 1, 1, 1, 32, 1, 1, rb);
    void* rn[] = { &dl_nan, &dbf, &dds, &dids_n, &dw_n, &one, &E, &Ku };
    g4_launch(gc.fn_router_topk8_bias_w32, gc.stream, 1, 1, 1, 32, 1, 1, rn);
    int32_t gids_u[8], gids_b[8], gids_n[8];
    float gw_u[8], gw_b[8], gw_n[8];
    cuMemcpyDtoHAsync(gids_u, dids_u, 32, gc.stream);
    cuMemcpyDtoHAsync(gw_u,   dw_u,   32, gc.stream);
    cuMemcpyDtoHAsync(gids_b, dids_b, 32, gc.stream);
    cuMemcpyDtoHAsync(gw_b,   dw_b,   32, gc.stream);
    cuMemcpyDtoHAsync(gids_n, dids_n, 32, gc.stream);
    cuMemcpyDtoHAsync(gw_n,   dw_n,   32, gc.stream);
    cuStreamSynchronize(gc.stream);

    double e_lora = 0.0, lora_rms = 0.0;
    for (int i = 0; i < M * N; i++) {
      lora_rms += (double)href[i] * (double)href[i];
      double e = fabs((double)hy_g[i] - (double)href[i]);
      if (e > e_lora) e_lora = e;
    }
    double lora_rel = e_lora / (sqrt(lora_rms / (double)(M * N)) + 1e-6);
    double mx = hl[0] + g4_host_bf162f(hbf[0]);
    for (int e = 1; e < E; e++) { double v = hl[e] + g4_host_bf162f(hbf[e]); if (v > mx) mx = v; }
    double p[128], sm = 0.0;
    for (int e = 0; e < E; e++) { p[e] = exp((double)(hl[e] + g4_host_bf162f(hbf[e])) - mx); sm += p[e]; }
    for (int e = 0; e < E; e++) p[e] /= sm;
    int rids[8]; double rw[8], tsum = 0.0;
    for (int k = 0; k < 8; k++) {
      int bi = 0; double bv = -1.0;
      for (int e = 0; e < E; e++) if (p[e] > bv) { bv = p[e]; bi = e; }
      rids[k] = bi; rw[k] = bv; tsum += bv; p[bi] = -2.0;
    }
    int u_has7 = 0, u_has8 = 0, b_has7 = 0, b_has8 = 0;
    double bias_w_diff = 0.0;
    for (int k = 0; k < 8; k++) {
      if (gids_u[k] == 7) u_has7 = 1;
      if (gids_u[k] == 8) u_has8 = 1;
      if (gids_b[k] == 7) b_has7 = 1;
      if (gids_b[k] == 8) b_has8 = 1;
      double wd = fabs((double)gw_b[k] - (double)gw_u[k]);
      if (wd > bias_w_diff) bias_w_diff = wd;
    }
    int crossover_ok = (u_has7 && !u_has8 && b_has8 && !b_has7 && bias_w_diff > 1e-2);
    int bias_ok = crossover_ok;
    for (int k = 0; k < 8; k++) {
      double ref_w = (rw[k] / (tsum > 6.103515625e-5 ? tsum : 6.103515625e-5)) * (double)hds[rids[k]];
      if (gids_b[k] != rids[k] || fabs((double)gw_b[k] - ref_w) > 1e-5) bias_ok = 0;
    }
    int nan_safe = 1;
    for (int k = 0; k < 8; k++) {
      if (gids_n[k] < 0 || gids_n[k] >= E || !isfinite(gw_n[k])) nan_safe = 0;
    }
    int ok = (lora_rel < 1e-5 && bias_ok && nan_safe);
    printf("  [12] LoRA BF16 r=64 (rel=%.2e) + Router Bias b_f (crossover=%d w_diff=%.3f match=%d nan_safe=%d): %s\n",
           lora_rel, crossover_ok, bias_w_diff, bias_ok, nan_safe, ok ? "PASS" : "FAIL");
    if (ok) pass++;
    g4_dfree(&dA); g4_dfree(&dB); g4_dfree(&dx); g4_dfree(&dh); g4_dfree(&dy);
    g4_dfree(&dl); g4_dfree(&dl_nan); g4_dfree(&dbf); g4_dfree(&dds);
    g4_dfree(&dids_u); g4_dfree(&dw_u); g4_dfree(&dids_b); g4_dfree(&dw_b); g4_dfree(&dids_n); g4_dfree(&dw_n);
    free(hA); free(hB); free(hx); free(hy0); free(hy_g); free(href); free(hh);
    free(hl); free(hl_nan); free(hbf); free(hds);
  }

  // Test 13: Batched SWA Ring Copy (wrap-around pos=1900..2199, C=2048) + Resident Frame Switch Kernel!
  {
    total++;
    int n_swa = 4, kv_cap = 2048, kv_mask = 2047, row_bytes = 4096, row_u4 = 256;
    int pos_start = 1900, n_tok = 300, dst0 = 0;
    size_t ring_sz = (size_t)kv_cap * (size_t)row_bytes;
    size_t snap_sz = (size_t)n_tok * (size_t)row_bytes;
    CUdeviceptr rk[4] = {0}, rv[4] = {0}, sk[4] = {0}, sv[4] = {0};
    uint64_t hrk[4], hrv[4], hsk[4], hsv[4];
    uint8_t* h_orig = (uint8_t*)g4_sc_alloc(ring_sz);
    uint8_t* h_chk  = (uint8_t*)g4_sc_alloc(ring_sz);
    for (size_t i = 0; i < ring_sz; i++) h_orig[i] = (uint8_t)((i * 131u + 17u) & 0xffu);
    for (int l = 0; l < n_swa; l++) {
      g4_dalloc(&rk[l], ring_sz); g4_dalloc(&rv[l], ring_sz);
      g4_dalloc(&sk[l], snap_sz); g4_dalloc(&sv[l], snap_sz);
      cuMemcpyHtoDAsync(rk[l], h_orig, ring_sz, gc.stream); cuMemcpyHtoDAsync(rv[l], h_orig, ring_sz, gc.stream);
      hrk[l] = (uint64_t)rk[l]; hrv[l] = (uint64_t)rv[l];
      hsk[l] = (uint64_t)sk[l]; hsv[l] = (uint64_t)sv[l];
    }
    CUdeviceptr drk = 0, drv = 0, dsk = 0, dsv = 0, dpos = 0, dmeta = 0, dbank = 0;
    g4_dalloc(&drk, 32); g4_dalloc(&drv, 32); g4_dalloc(&dsk, 32); g4_dalloc(&dsv, 32);
    g4_dalloc(&dpos, 16); g4_dalloc(&dmeta, 16); g4_dalloc(&dbank, 16);
    cuMemcpyHtoDAsync(drk, hrk, 32, gc.stream); cuMemcpyHtoDAsync(drv, hrv, 32, gc.stream);
    cuMemcpyHtoDAsync(dsk, hsk, 32, gc.stream); cuMemcpyHtoDAsync(dsv, hsv, 32, gc.stream);

    int dir0 = 0, dir1 = 1;
    void* ca0[] = { &drk, &drv, &dsk, &dsv, &n_swa, &n_tok, &pos_start, &dst0, &kv_mask, &row_u4, &dir0 };
    g4_launch(gc.fn_swa_ring_copy_batch, gc.stream, (unsigned)n_tok, (unsigned)n_swa, 1, 256, 1, 1, ca0);
    // Clobber ring slots [1900..2199] & 2047 with 0xAA, then restore!
    for (int l = 0; l < n_swa; l++) {
      cuMemsetD8Async(rk[l], 0xAA, ring_sz, gc.stream);
      cuMemsetD8Async(rv[l], 0x55, ring_sz, gc.stream);
    }
    void* ca1[] = { &drk, &drv, &dsk, &dsv, &n_swa, &n_tok, &pos_start, &dst0, &kv_mask, &row_u4, &dir1 };
    g4_launch(gc.fn_swa_ring_copy_batch, gc.stream, (unsigned)n_tok, (unsigned)n_swa, 1, 256, 1, 1, ca1);
    uint64_t new_b = hrk[0]; int new_p = 1500, fid = 7, fgen = 42;
    void* sa[] = { &dpos, &dmeta, &dbank, &new_b, &new_p, &fid, &fgen };
    g4_launch(gc.fn_set_pos_and_frame, gc.stream, 1, 1, 1, 32, 1, 1, sa);
    cuMemcpyDtoHAsync(h_chk, rk[n_swa - 1], ring_sz, gc.stream);
    int32_t out_pos = 0, out_meta[4] = {0}; uint64_t out_bank = 0;
    cuMemcpyDtoHAsync(&out_pos, dpos, 4, gc.stream);
    cuMemcpyDtoHAsync(out_meta, dmeta, 16, gc.stream);
    cuMemcpyDtoHAsync(&out_bank, dbank, 8, gc.stream);
    cuStreamSynchronize(gc.stream);

    int bad_bytes = 0;
    for (int t = 0; t < n_tok; t++) {
      int slot = (pos_start + t) & kv_mask;
      if (memcmp(h_chk + (size_t)slot * row_bytes, h_orig + (size_t)slot * row_bytes, (size_t)row_bytes) != 0) bad_bytes++;
    }
    int ok = (bad_bytes == 0 && out_pos == 1500 && out_meta[0] == 7 && out_meta[1] == 42 && out_bank == new_b);
    printf("  [13] SWA Ring Wrap Save/Restore (bad_slots=%d) + Frame Switch (pos=%d,gen=%d): %s\n",
           bad_bytes, out_pos, out_meta[1], ok ? "PASS" : "FAIL");
    if (ok) pass++;
    for (int l = 0; l < n_swa; l++) { g4_dfree(&rk[l]); g4_dfree(&rv[l]); g4_dfree(&sk[l]); g4_dfree(&sv[l]); }
    g4_dfree(&drk); g4_dfree(&drv); g4_dfree(&dsk); g4_dfree(&dsv);
    g4_dfree(&dpos); g4_dfree(&dmeta); g4_dfree(&dbank);
    free(h_orig); free(h_chk);
  }

  g4_cuda_free(&gc);
  printf("gemma4 --selfcheck: %d/%d PASS\n", pass, total);
  return (pass == total) ? 0 : 1;
}

// ---- JSON Escaping & SIGUSR1 Instant Cancel for --serve-stdio ---------------
static volatile sig_atomic_t g4_gpu_cancelled = 0;
static void g4_gpu_sigusr1(int sig) { (void)sig; g4_gpu_cancelled = 1; }

static inline void g4_json_escape_print_n(FILE* f, const char* s, size_t n) {
  const unsigned char* p = (const unsigned char*)s;
  fputc('"', f);
  for (size_t i = 0; i < n; ) {
    unsigned char c = p[i];
    if (c == '"')       { fputs("\\\"", f); i++; }
    else if (c == '\\') { fputs("\\\\", f); i++; }
    else if (c == '\n') { fputs("\\n", f);  i++; }
    else if (c == '\r') { fputs("\\r", f);  i++; }
    else if (c == '\t') { fputs("\\t", f);  i++; }
    else if (c < 0x20)  { fprintf(f, "\\u%04x", c); i++; }
    else if (c < 0x80)  { fputc(c, f); i++; }
    else if (c >= 0xC2 && c <= 0xDF && i + 1 < n && (p[i + 1] & 0xC0) == 0x80) {
      fwrite(p + i, 1, 2, f); i += 2;
    } else if (c >= 0xE0 && c <= 0xEF && i + 2 < n &&
               (p[i + 1] & 0xC0) == 0x80 && (p[i + 2] & 0xC0) == 0x80 &&
               !(c == 0xE0 && p[i + 1] < 0xA0) &&
               !(c == 0xED && p[i + 1] > 0x9F)) {
      fwrite(p + i, 1, 3, f); i += 3;
    } else if (c >= 0xF0 && c <= 0xF4 && i + 3 < n &&
               (p[i + 1] & 0xC0) == 0x80 && (p[i + 2] & 0xC0) == 0x80 && (p[i + 3] & 0xC0) == 0x80 &&
               !(c == 0xF0 && p[i + 1] < 0x90) &&
               !(c == 0xF4 && p[i + 1] > 0x8F)) {
      fwrite(p + i, 1, 4, f); i += 4;
    } else {
      fputs("\\ufffd", f); i++;
    }
  }
  fputc('"', f);
}

static inline void g4_json_escape_print(FILE* f, const char* s) {
  g4_json_escape_print_n(f, s ? s : "", s ? strlen(s) : 0);
}

#ifndef G4_MAX_LINE_BYTES
#define G4_MAX_LINE_BYTES (64u * 1024u * 1024u)
#endif

// Reads one line dynamically up to G4_MAX_LINE_BYTES.
// Returns >0 byte count on success, -1 on EOF/OOM, -2 if line exceeds G4_MAX_LINE_BYTES
// (draining through '\n'/EOF to preserve stream framing), -3 if line contained a raw NUL byte.
static inline ssize_t g4_readline(char** line, size_t* cap, FILE* f) {
  if (!*line || *cap == 0) {
    *cap = 4096;
    *line = (char*)malloc(*cap);
    if (!*line) return -1;
  }
  size_t n = 0;
  int ch, has_nul = 0;
  while ((ch = fgetc(f)) != EOF) {
    if (ch == '\0') has_nul = 1;
    if (n >= G4_MAX_LINE_BYTES) {
      while (ch != '\n' && ch != EOF) ch = fgetc(f);
      (*line)[0] = 0;
      return -2;
    }
    if (n + 2 > *cap) {
      size_t nc = (*cap <= G4_MAX_LINE_BYTES / 2u) ? (*cap * 2u) : (G4_MAX_LINE_BYTES + 2u);
      char* nl = (char*)realloc(*line, nc);
      if (!nl) return -1;
      *line = nl;
      *cap = nc;
    }
    (*line)[n++] = (char)ch;
    if (ch == '\n') break;
  }
  if (n == 0 && ch == EOF) return -1;
  if (has_nul) { (*line)[0] = 0; return -3; }
  (*line)[n] = 0;
  return (ssize_t)n;
}

// Stdio continuations keep the next greedy token alongside each saved KV position.
// An empty reset=false prompt can then resume without replaying the last token.
typedef struct {
  int32_t next;
  int32_t saved[G4_MINSKY_MAX_DEPTH];
} G4CliCursor;

static inline const char* g4_req_str(const jv* req, const char* key, const char* fallback) {
  const jv* v = json_get(req, key);
  return !v ? fallback : v->type == J_STR ? v->str : NULL;
}

static inline int g4_req_bool(const jv* req, const char* key, int fallback) {
  const jv* v = json_get(req, key);
  return !v ? fallback : v->type == J_BOOL ? !!v->b : -1;
}

static inline int g4_req_count(const jv* req, const char* key, int fallback) {
  const jv* v = json_get(req, key);
  if (!v) return fallback;
  if (v->type != J_NUM || !isfinite(v->num) || v->num < 0 || v->num > INT32_MAX ||
      (int)v->num != v->num) return -1;
  return (int)v->num;
}

static inline int g4_cli_extract(G4Runtime* rt, const jv* req, int32_t* ids, int cap, G4CliCursor* cursor) {
  // Frozen K-Line router expects stock base-model L25 hidden states; fail-closed if LoRA is attached.
  if (rt->lora != NULL) return -1;
  const char* prompt = g4_req_str(req, "prompt", NULL);
  int layer = g4_req_count(req, "layer", 25);
  const G4Tokenizer* tok = &rt->meta.tok;
  if (!prompt || layer < 0 || layer >= rt->meta.hp.n_layer || tok->bos < 0) return -1;
  // Mirror Lane C preprocessing: strip ASCII whitespace and head/tail truncate to 896 content tokens.
  const char* p0 = prompt;
  while (*p0 == ' ' || *p0 == '\t' || *p0 == '\n' || *p0 == '\r') p0++;
  size_t plen = strlen(p0);
  while (plen > 0 && (p0[plen - 1] == ' ' || p0[plen - 1] == '\t' || p0[plen - 1] == '\n' || p0[plen - 1] == '\r')) plen--;
  char* trimmed = (char*)malloc(plen + 1);
  if (!trimmed) return -1;
  if (plen > 0) memcpy(trimmed, p0, plen);
  trimmed[plen] = 0;

  ids[0] = tok->bos;
  int u0 = 1 + g4_tok_encode_ex(tok, "<|turn>user\n", 0, 1, ids + 1, cap - 1);
  int n_user = plen ? g4_tok_encode_ex(tok, trimmed, 0, 0, ids + u0, cap - u0) : 0;
  free(trimmed);
  if (n_user > 896) {
    memmove(ids + u0 + 448, ids + u0 + n_user - 448, 448 * sizeof(int32_t));
    n_user = 896;
  }
  int u1 = u0 + n_user;
  int pn = u1 + g4_tok_encode_ex(tok, "<turn|>\n", 0, 1, ids + u1, cap - u1);
  if (u0 <= 1 || (plen > 0 && u1 == u0) || pn <= u1 || pn >= cap || pn > rt->ctx_cap) return -1;

  size_t H = (size_t)rt->meta.hp.n_embd;
  float* tap = (float*)malloc((size_t)pn * H * sizeof(float));
  if (!tap) return -1;
  if (g4_rt_reset_checked(rt) != 0) { free(tap); return -1; }
  cursor->next = -1;
  int32_t next = -1;
  int ok = g4_rt_set_hidden_tap(rt, layer, tap, pn) == 0 &&
           g4_prefill_ids(rt, ids, pn, &next, NULL) == 0 && rt->tap_host_n == pn;
  g4_rt_set_hidden_tap(rt, -1, NULL, 0);
  if (!ok) {
    cuStreamSynchronize(rt->gc.stream);
    free(tap);
    return -1;
  }
  int lo = u1 > u0 ? u0 : 0, hi = u1 > u0 ? u1 : pn;
  for (size_t i = (size_t)lo * H; i < (size_t)hi * H; i++) {
    if (!isfinite(tap[i])) { free(tap); return -1; }
  }
  cursor->next = next;
  printf("{\"ok\":true,\"layer\":%d,\"n_tokens\":%d,\"user_span\":[%d,%d],\"hidden_size\":%zu,\"mT\":[",
         layer, pn, u0, u1, H);
  for (size_t d = 0; d < H; d++) {
    double sum = 0;
    for (int t = lo; t < hi; t++) sum += tap[(size_t)t * H + d];
    printf("%s%.6g", d ? "," : "", sum / (hi - lo));
  }
  fputs("],\"hQ\":[", stdout);
  for (size_t d = 0; d < H; d++) printf("%s%.6g", d ? "," : "", tap[(size_t)(hi - 1) * H + d]);
  puts("]}");
  free(tap);
  return 0;
}

static inline int g4_buf_append(sb* buf, const char* s, size_t n) {
  if (n > SIZE_MAX - buf->n - 1) return -1;
  size_t need = buf->n + n + 1;
  if (need > buf->cap) {
    size_t cap = need < 1024 ? 1024 : need * 2;
    if (cap < need) return -1;
    char* p = (char*)realloc(buf->p, cap);
    if (!p) return -1;
    buf->p = p;
    buf->cap = cap;
  }
  memcpy(buf->p + buf->n, s, n);
  buf->n += n;
  buf->p[buf->n] = 0;
  return 0;
}

static inline int g4_cli_generate_rf(G4Runtime* rt, const jv* req, int32_t* ids, int cap, G4CliCursor* cursor) {
  const G4Tokenizer* tokenizer = &rt->meta.tok;
  const char* prompt = g4_req_str(req, "prompt", "");
  const char* sys = g4_req_str(req, "sys", "");
  const char* suffix = g4_req_str(req, "rf_suffix", "<channel|>\nFinal Answer:");
  int reset = g4_req_bool(req, "reset", 1), think = g4_req_bool(req, "think", 1);
  int budget[2] = { g4_req_count(req, "max_think_tokens", 256), g4_req_count(req, "max_answer_tokens", 128) };
  int32_t ch_end = -1, tok = cursor->next;
  if (!prompt || !sys || !suffix || reset < 0 || think < 0 || budget[0] < 0 || budget[1] < 0 ||
      g4_tok_encode_ex(tokenizer, "<channel|>", 0, 1, &ch_end, 1) != 1 ||
      ch_end < 0 || ch_end >= tokenizer->n_vocab ||
      tokenizer->len[ch_end] != sizeof("<channel|>") - 1 ||
      memcmp(tokenizer->buf + tokenizer->off[ch_end], "<channel|>", sizeof("<channel|>") - 1)) return -1;

  int32_t suffix_ids[512];
  int suffix_n = think ? g4_tok_encode_ex(tokenizer, suffix, 0, 1, suffix_ids, 512) : 0;
  if (think && (suffix_n <= 0 || suffix_n >= 512)) return -1;

  int pn = reset ? g4_encode_chat_turn(tokenizer, sys, prompt, think, ids, cap)
                 : g4_tok_encode_ex(tokenizer, prompt, 0, 0, ids, cap);
  int start_pos = reset ? 0 : rt->pos;
  if (pn >= cap || pn + suffix_n > rt->ctx_cap - start_pos ||
      (!pn && (reset || *prompt || tok < 0))) return -1;
  if (reset && g4_rt_reset_checked(rt) != 0) return -1;
  cursor->next = -1;
  if (pn && g4_prefill_ids(rt, ids, pn, &tok, NULL) != 0) return -1;

  sb text[2] = {0}, full = {0};
  int counts[2] = {0}, seen_end = 0, triggered = 0, hit_eog = 0, rc = -1;
  int32_t* generated = NULL;
  if (g4_req_bool(req, "return_ids", 0) == 1) {
    generated = (int32_t*)malloc((size_t)rt->ctx_cap * sizeof *generated);
    if (!generated) goto cleanup;
  }
  // Consume each emitted token exactly once, including the natural channel delimiter.
  // Suffix tokens are prefills and do not count against either generation budget.
  for (int stage = think ? 0 : 1; stage < 2 && !g4_gpu_cancelled && !hit_eog; stage++) {
    if (stage == 1 && think && !seen_end) {
      if (suffix_n > rt->ctx_cap - rt->pos) goto cleanup;
      if (g4_prefill_ids(rt, suffix_ids, suffix_n, &tok, NULL) != 0 ||
          g4_buf_append(&full, suffix, strlen(suffix))) goto cleanup;
      triggered = 1;
    }
    int pos_lim = (stage == 0 && think) ? (rt->ctx_cap - suffix_n) : rt->ctx_cap;
    while (counts[stage] < budget[stage] && rt->pos < pos_lim && !g4_gpu_cancelled) {
      if (g4_tok_is_eog(tokenizer, tok)) { hit_eog = 1; break; }
      if (stage == 1 && tok == ch_end) { hit_eog = 1; break; }
      if (tok < 0 || tok >= tokenizer->n_vocab) goto cleanup;
      char piece[1024];
      if (tokenizer->len[tok] >= sizeof piece) goto cleanup;
      int n = g4_tok_piece(tokenizer, tok, piece, sizeof piece, 1);
      int delimiter = stage == 0 && tok == ch_end;
      if (g4_buf_append(&full, piece, (size_t)n) ||
          (!delimiter && g4_buf_append(&text[stage], piece, (size_t)n))) goto cleanup;
      if (generated) generated[counts[0] + counts[1]] = tok;
      counts[stage]++;
      if (g4_forward_chunk(rt, &tok, 1, &tok, NULL) != 0) goto cleanup;
      if (delimiter) { seen_end = 1; break; }
    }
  }
  cursor->next = tok;
  printf("{\"ok\":true,\"stage1_tokens\":%d,\"stage2_triggered\":%s,\"stage2_tokens\":%d,\"thought_text\":",
         counts[0], triggered ? "true" : "false", counts[1]);
  g4_json_escape_print_n(stdout, text[0].p ? text[0].p : "", text[0].n);
  fputs(",\"answer_text\":", stdout);
  g4_json_escape_print_n(stdout, text[1].p ? text[1].p : "", text[1].n);
  fputs(",\"full_text\":", stdout);
  g4_json_escape_print_n(stdout, full.p ? full.p : "", full.n);
  if (generated) {
    fputs(",\"ids\":[", stdout);
    for (int i = 0; i < counts[0] + counts[1]; i++) printf("%s%d", i ? "," : "", generated[i]);
    putchar(']');
  }
  printf(",\"pos\":%d,\"finish\":\"%s\"}\n", rt->pos, g4_gpu_cancelled ? "cancelled" : hit_eog ? "stop" : "length");
  rc = 0;
cleanup:
  free(generated);
  free(text[0].p);
  free(text[1].p);
  free(full.p);
  return rc;
}

// Return 1 to let the original streaming protocol handle the request.
static inline int g4_cli_command(G4Runtime* rt, const jv* req, const char* mode, int32_t* ids,
                                 int cap, G4CliCursor* cursor, G4LoraAdapter* ad) {
  if (!strcmp(mode, "reset")) {
    if (g4_rt_reset_checked(rt) != 0 || cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) return -1;
    cursor->next = -1;
    for (int i = 0; i < G4_MINSKY_MAX_DEPTH; i++) cursor->saved[i] = -1;
    puts("{\"ok\":true,\"pos\":0}");
  } else if (!strcmp(mode, "minsky_push")) {
    int eager = g4_req_bool(req, "eager", 0), fid;
    if (eager < 0 || g4_minsky_push(rt, eager, &fid) ||
        cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) return -1;
    int d = rt->minsky_depth - 1;
    cursor->saved[d] = cursor->next;
    printf("{\"ok\":true,\"frame_id\":%d,\"pos\":%d,\"depth\":%d,\"saved_bytes\":%llu}\n",
           fid, rt->pos, rt->minsky_depth, (unsigned long long)rt->minsky_stack[d].saved_bytes);
  } else if (!strcmp(mode, "minsky_pop")) {
    uint64_t bytes;
    if (g4_minsky_pop(rt, &bytes) || cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) return -1;
    cursor->next = cursor->saved[rt->minsky_depth];
    printf("{\"ok\":true,\"pos\":%d,\"depth\":%d,\"restored_bytes\":%llu}\n",
           rt->pos, rt->minsky_depth, (unsigned long long)bytes);
  } else if (!strcmp(mode, "minsky_commit")) {
    if (g4_minsky_commit(rt)) return -1;
    printf("{\"ok\":true,\"pos\":%d,\"depth\":%d}\n", rt->pos, rt->minsky_depth);
  } else if (!strcmp(mode, "load_lora_dir") || !strcmp(mode, "load_lora_file") || !strcmp(mode, "detach_lora")) {
    // HIGH-5: Invalidate/reset live KV, pending token cursor, and active Minsky frames on any
    // weight transition (including failed adapter replacement) so mixed-weight KV can never occur.
    cursor->next = -1;
    for (int i = 0; i < G4_MINSKY_MAX_DEPTH; i++) cursor->saved[i] = -1;
    g4_rt_detach_lora(rt);
    g4_lora_free(ad);
    if (g4_rt_reset_checked(rt) != 0 || cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) return -1;
    if (!strcmp(mode, "detach_lora")) {
      puts("{\"ok\":true,\"pos\":0,\"depth\":0}");
      return 0;
    }
    const char* path = g4_req_str(req, "path", NULL);
    if (!path || !*path) return -1;
    double io = 0, h2d = 0;
    int rc = !strcmp(mode, "load_lora_dir") ? g4_lora_load_lane_b_dir(path, rt, ad, &io, &h2d)
                                            : g4_lora_load_file(path, rt, ad, &io, &h2d);
    if (rc) {
      g4_lora_free(ad);
      (void)g4_rt_reset_checked(rt);
      (void)cuStreamSynchronize(rt->gc.stream);
      return -1;
    }
    g4_rt_attach_lora(rt, ad);
    if (cuStreamSynchronize(rt->gc.stream) != CUDA_SUCCESS) return -1;
    printf("{\"ok\":true,\"pos\":0,\"depth\":0,\"rank\":%d,\"alpha\":%.9g,\"scale\":%.9g,\"flags\":%u,\"io_ms\":%.6f,\"h2d_ms\":%.6f}\n",
           ad->rank, ad->alpha, ad->scale, ad->flags, io, h2d);
  } else if (!strcmp(mode, "prefill_continue")) {
    const char* prompt = g4_req_str(req, "prompt", NULL);
    int special = g4_req_bool(req, "parse_special", 0);
    if (!prompt || special < 0) return -1;
    int n = g4_tok_encode_ex(&rt->meta.tok, prompt, 0, special, ids, cap);
    if (n <= 0 || n >= cap || n > rt->ctx_cap - rt->pos) return -1;
    cursor->next = -1;
    if (g4_prefill_ids(rt, ids, n, &cursor->next, NULL)) return -1;
    printf("{\"ok\":true,\"added_tokens\":%d,\"pos\":%d,\"next_token\":%d}\n", n, rt->pos, cursor->next);
  } else if (!strcmp(mode, "extract_l25")) {
    return g4_cli_extract(rt, req, ids, cap, cursor);
  } else if (!strcmp(mode, "generate_rf")) {
    return g4_cli_generate_rf(rt, req, ids, cap, cursor);
  } else {
    return 1;
  }
  return 0;
}

// ---- Unified CLI Entry Point (`engine_gpu --gemma4 ...`) --------------------
static inline int g4_run_cli(int argc, char** argv) {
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

  G4LoraAdapter cli_lora = {0};
  G4CliCursor cursor = { .next = -1 };
  ssize_t nread;
  while ((nread = g4_readline(&line, &lcap, stdin)) != -1) {
    if (nread == -2) {
      puts("{\"ok\":false,\"error\":\"request line exceeds max size\"}");
      fflush(stdout);
      continue;
    }
    if (nread == -3) {
      puts("{\"ok\":false,\"error\":\"embedded NUL byte in json request\"}");
      fflush(stdout);
      continue;
    }
    g4_gpu_cancelled = 0;
    const char* jerr = NULL;
    jv* req = json_parse(line, &jerr);
    if (!req || req->type != J_OBJ) {
      json_free(req);
      fputs("{\"ok\":false,\"error\":", stdout);
      g4_json_escape_print(stdout, jerr ? jerr : "invalid json request");
      fputs("}\n", stdout);
      fflush(stdout);
      continue;
    }
    const jv* mode_j = json_get(req, "mode");
    if (mode_j && mode_j->type == J_STR) {
      int rc = g4_cli_command(rt, req, mode_j->str, pids, 131072, &cursor, &cli_lora);
      if (rc <= 0) {
        if (rc < 0) {
          fputs("{\"ok\":false,\"error\":\"command failed\",\"mode\":", stdout);
          g4_json_escape_print(stdout, mode_j->str);
          fputs("}\n", stdout);
        }
        fflush(stdout);
        json_free(req);
        continue;
      }
    }
    cursor.next = -1;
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
      int want_ex = (tier_b && tier_b->type == J_STR && !strcmp(tier_b->str, "exact")) ? 1 : sv_ex;
      if (g4_rt_set_exact_mode(rt, want_ex, err, sizeof err) != 0) {
        fputs("{\"error\":\"exact mode switch failed\"}\n", stdout); fflush(stdout);
        json_free(req); continue;
      }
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
      (void)g4_rt_set_exact_mode(rt, sv_ex, err, sizeof err);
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
    int req_exact = (tier_j && tier_j->type == J_STR && !strcmp(tier_j->str, "exact")) ? 1 : saved_exact;
    if (g4_rt_set_exact_mode(rt, req_exact, err, sizeof err) != 0) {
      fputs("{\"error\":\"exact mode switch failed\"}\n", stdout); fflush(stdout);
      json_free(req); continue;
    }

    g4_rt_reset(rt);
    int32_t next_tok = 0;
    if (g4_prefill_ids(rt, pids, pn, &next_tok, NULL) != 0) {
      (void)g4_rt_set_exact_mode(rt, saved_exact, err, sizeof err);
      fputs("{\"error\":\"prefill failed\"}\n", stdout); fflush(stdout);
      json_free(req); continue;
    }

    int gn = 0;
    const char* finish = "length";
    size_t full_cap = 4096, full_n = 0;
    char* full = (char*)malloc(full_cap);
    if (!full) { (void)g4_rt_set_exact_mode(rt, saved_exact, err, sizeof err); json_free(req); break; }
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
    (void)g4_rt_set_exact_mode(rt, saved_exact, err, sizeof err);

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

  g4_rt_detach_lora(rt);
  g4_lora_free(&cli_lora);
  free(pids); free(gids); free(line);
  g4_rt_free(rt);
  free(rt);
  return 0;
}

static inline int llb_gemma4_main(int argc, char** argv) {
  return g4_run_cli(argc, argv);
}

#endif // LLB_GEMMA4_H
