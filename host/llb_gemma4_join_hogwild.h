// host/llb_gemma4_join_hogwild.h — W2-1 / W3-1 Zero-Prefill Parallel JOIN,
// SO(2) SWA RoPE Rebase, Closed-Form APE, Portal 1-Bit Masking & Hogwild!
// Shared-KV Blackboard Runtime for Gemma-4 26B-A4B.
//
// Define `LLB_G4_JOIN_CPU_ONLY` before including to compile pure-C11 reference math
// & CPU oracle with ZERO CUDA headers (Clang-21 / GCC-15 / ASan+UBSan+LSan).
#ifndef LLB_GEMMA4_JOIN_HOGWILD_H
#define LLB_GEMMA4_JOIN_HOGWILD_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "llb_kv_view.h"

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// 1. Pure-C11 Reference IEEE-754 FP16, NeoX SO(2) Rebase, APE & Attention Oracle
// ============================================================================

// Exact IEEE-754 binary16 round-to-nearest-even (matches CUDA cvt.rn.f16.f32 bit-for-bit!)
static inline uint16_t g4j_f32_to_f16_ieee(float x) {
  uint32_t u = 0;
  memcpy(&u, &x, sizeof u);
  uint32_t sign = (u >> 16) & 0x8000u;
  uint32_t exp  = (u >> 23) & 0xFFu;
  uint32_t mant = u & 0x7FFFFFu;

  if (exp == 0xFFu) {
    if (mant == 0u) return (uint16_t)(sign | 0x7C00u); // +/- Inf
    return (uint16_t)(sign | 0x7E00u | (mant >> 13));  // NaN
  }
  int32_t e = (int32_t)exp - 127 + 15;
  if (e >= 31) {
    return (uint16_t)(sign | 0x7C00u); // overflow -> Inf
  }
  if (e <= 0) {
    if (e < -10) return (uint16_t)sign; // underflow -> +/-0
    uint32_t m = mant | 0x800000u;
    uint32_t shift = (uint32_t)(14 - e);
    uint32_t half = 1u << (shift - 1u);
    uint32_t rem = m & ((1u << shift) - 1u);
    uint32_t q = m >> shift;
    if (rem > half || (rem == half && (q & 1u))) q++;
    return (uint16_t)(sign | q);
  }
  uint32_t rem = mant & 0x1FFFu;
  uint32_t q = mant >> 13;
  if (rem > 0x1000u || (rem == 0x1000u && (q & 1u))) {
    q++;
    if (q == 0x400u) {
      q = 0u;
      e++;
      if (e >= 31) return (uint16_t)(sign | 0x7C00u);
    }
  }
  return (uint16_t)(sign | ((uint32_t)e << 10) | q);
}

static inline float g4j_f16_to_f32_ieee(uint16_t h) {
  uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
  uint32_t exp  = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x3FFu;
  uint32_t u = 0;
  if (exp == 0u) {
    if (mant == 0u) {
      u = sign;
    } else {
      int32_t e = -14;
      while ((mant & 0x400u) == 0u) { mant <<= 1; e--; }
      mant &= 0x3FFu;
      u = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
    }
  } else if (exp == 31u) {
    u = sign | 0x7F800000u | (mant << 13);
  } else {
    u = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f = 0.0f;
  memcpy(&f, &u, sizeof f);
  return f;
}

static inline void g4j_rope_neox_f64(
    double x0, double x1, double inv_freq, int32_t pos, double* o0, double* o1) {
  if (inv_freq == 0.0) { *o0 = x0; *o1 = x1; return; }
  double th = (double)pos * inv_freq;
  double si = sin(th), co = cos(th);
  *o0 = x0 * co - x1 * si;
  *o1 = x0 * si + x1 * co;
}

static inline void g4j_rope_neox_f32(
    float x0, float x1, float inv_freq, int32_t pos, float* o0, float* o1) {
  if (inv_freq == 0.0f) { *o0 = x0; *o1 = x1; return; }
  float th = (float)pos * inv_freq;
  float kt = rintf(th * 0.15915494309189533577f);
  float th_red = fmaf(kt, -6.283185482025146484375f, th);
  th_red = fmaf(kt, 1.7484555314695172e-7f, th_red);
  float si = sinf(th_red), co = cosf(th_red);
  *o0 = fmaf(x0, co, -x1 * si);
  *o1 = fmaf(x0, si,  x1 * co);
}

// Pure-C11 reference in-place SO(2) SWA key rotation matching g4j_swa_rope_rebase_k bit-for-bit!
static inline int g4j_swa_rope_rebase_f16_cpu(
    uint16_t* kv_k, const float* rope_inv, int32_t phys_start, int32_t n_toks,
    int32_t delta_pos, int32_t n_kv, int32_t head_dim, int32_t kv_cap_mask) {
  if (!kv_k || !rope_inv || n_toks < 0 || n_kv <= 0 || head_dim <= 0 || (head_dim & 1)) return -1;
  if (delta_pos == 0 || n_toks == 0) return 0;
  int32_t rh = head_dim >> 1;
  for (int32_t t = 0; t < n_toks; t++) {
    int32_t slot = (kv_cap_mask > 0) ? ((phys_start + t) & kv_cap_mask) : (phys_start + t);
    uint16_t* row = kv_k + ((size_t)slot * (size_t)n_kv) * (size_t)head_dim;
    for (int32_t kh = 0; kh < n_kv; kh++) {
      uint16_t* kp = row + (size_t)kh * (size_t)head_dim;
      for (int32_t p = 0; p < rh; p++) {
        float x0 = g4j_f16_to_f32_ieee(kp[p]);
        float x1 = g4j_f16_to_f32_ieee(kp[p + rh]);
        float o0 = 0.0f, o1 = 0.0f;
        g4j_rope_neox_f32(x0, x1, rope_inv[p], delta_pos, &o0, &o1);
        kp[p]      = g4j_f32_to_f16_ieee(o0);
        kp[p + rh] = g4j_f32_to_f16_ieee(o1);
      }
    }
  }
  return 0;
}

static inline double g4j_apply_ape_cpu(
    double dot, int32_t kpos, const LlbKvView* view, int is_par) {
  if ((view->view_flags & LLB_KV_VIEW_APE_ACTIVE) == 0u) return dot;
  if (kpos < view->prefix_end) return dot + (double)view->ape_log_sink;
  if (is_par) return dot * (double)view->ape_temp;
  return dot;
}

typedef struct {
  double sink_mass;    // sum of attention weights on kpos < prefix_end
  double entropy_nats; // Shannon entropy -sum p_i ln(p_i)
  int32_t n_visible;   // count of visible keys attended
} G4JAttnMetrics;

// Pure-C11 reference attention over LlbKvView (supports SWA baked-K, Global folded K=V, Paged, Portal, APE!)
//   - If folded_kv == 1: kv_k is ignored; kv_v holds unrotated FP16 V=K and NeoX RoPE is applied at virtual kpos!
//   - If folded_kv == 0: kv_k holds baked FP16 K and kv_v holds FP16 V!
static inline int g4j_attention_kvview_cpu(
    const float* q_rot, const uint16_t* kv_k, const uint16_t* kv_v,
    const float* rope_inv, const LlbKvView* view, const int32_t* page_table,
    int32_t kh, int32_t n_kv, int32_t head_dim, int32_t swa_win, int folded_kv,
    float* out_vec, G4JAttnMetrics* out_metrics) {
  if (!q_rot || !kv_v || !view || !out_vec || head_dim <= 0 || n_kv <= 0) return -1;
  if (!folded_kv && !kv_k) return -1;
  if (folded_kv && !rope_inv) return -1;
  if (llb_kv_view_validate(view) != 0) return -1;

  int32_t total_len = view->total_len;
  if (total_len <= 0) {
    memset(out_vec, 0, (size_t)head_dim * sizeof(float));
    if (out_metrics) memset(out_metrics, 0, sizeof *out_metrics);
    return 0;
  }
  int32_t qpos = total_len - 1;
  int32_t k_start = (swa_win > 0 && qpos >= swa_win) ? (qpos - swa_win + 1) : 0;
  int32_t max_keys = total_len - k_start;

  double* logits = (double*)malloc((size_t)max_keys * sizeof(double));
  int32_t* slots = (int32_t*)malloc((size_t)max_keys * sizeof(int32_t));
  int32_t* kposs = (int32_t*)malloc((size_t)max_keys * sizeof(int32_t));
  if (!logits || !slots || !kposs) {
    free(logits); free(slots); free(kposs);
    return -1;
  }

  int32_t n_vis = 0;
  int32_t rh = head_dim >> 1;
  double mx = -1e300;
  for (int32_t kpos = k_start; kpos < total_len; kpos++) {
    int is_par = 0, vis = 0;
    int32_t slot = llb_kv_view_resolve(view, kpos, page_table, &is_par, &vis);
    if (!vis || slot < 0) continue;

    double dot = 0.0;
    if (folded_kv) {
      const uint16_t* vp = kv_v + ((size_t)slot * (size_t)n_kv + (size_t)kh) * (size_t)head_dim;
      for (int32_t p = 0; p < rh; p++) {
        float v0 = g4j_f16_to_f32_ieee(vp[p]);
        float v1 = g4j_f16_to_f32_ieee(vp[p + rh]);
        float k0 = v0, k1 = v1;
        if (rope_inv[p] != 0.0f) g4j_rope_neox_f32(v0, v1, rope_inv[p], kpos, &k0, &k1);
        dot += (double)q_rot[p] * (double)k0 + (double)q_rot[p + rh] * (double)k1;
      }
    } else {
      const uint16_t* kp = kv_k + ((size_t)slot * (size_t)n_kv + (size_t)kh) * (size_t)head_dim;
      for (int32_t d = 0; d < head_dim; d++) {
        dot += (double)q_rot[d] * (double)g4j_f16_to_f32_ieee(kp[d]);
      }
    }
    dot = g4j_apply_ape_cpu(dot, kpos, view, is_par);
    logits[n_vis] = dot;
    slots[n_vis]  = slot;
    kposs[n_vis]  = kpos;
    if (dot > mx) mx = dot;
    n_vis++;
  }

  memset(out_vec, 0, (size_t)head_dim * sizeof(float));
  if (n_vis == 0) {
    if (out_metrics) memset(out_metrics, 0, sizeof *out_metrics);
    free(logits); free(slots); free(kposs);
    return 0;
  }

  double sum_w = 0.0;
  for (int32_t i = 0; i < n_vis; i++) {
    logits[i] = exp(logits[i] - mx);
    sum_w += logits[i];
  }
  double inv_sum = (sum_w > 0.0) ? (1.0 / sum_w) : 0.0;
  double sink_mass = 0.0, ent = 0.0;
  double* acc = (double*)calloc((size_t)head_dim, sizeof(double));
  if (!acc) { free(logits); free(slots); free(kposs); return -1; }

  for (int32_t i = 0; i < n_vis; i++) {
    double w = logits[i] * inv_sum;
    if (kposs[i] < view->prefix_end) sink_mass += w;
    if (w > 1e-300) ent -= w * log(w);
    const uint16_t* vp = kv_v + ((size_t)slots[i] * (size_t)n_kv + (size_t)kh) * (size_t)head_dim;
    for (int32_t d = 0; d < head_dim; d++) {
      acc[d] += w * (double)g4j_f16_to_f32_ieee(vp[d]);
    }
  }
  for (int32_t d = 0; d < head_dim; d++) out_vec[d] = (float)acc[d];
  if (out_metrics) {
    out_metrics->sink_mass    = sink_mass;
    out_metrics->entropy_nats = ent;
    out_metrics->n_visible    = n_vis;
  }
  free(acc); free(logits); free(slots); free(kposs);
  return 0;
}

// Ceiling 5.0 Primitive II: Pure-C11 Inverse Query Rotation Reference Oracle (`const uint16_t* kv_k` IMMUTABLE!)
// Rotates ONLY the query vector Q by R_{-seg.rope_delta} once per segment:
//   (R_{-Delta} Q)^T (R_{gen} k) = Q^T (R_{gen + Delta} k)
// Achieves 0 B SWA key writes, 0 FP16 re-quantization degradation, and concurrent multi-view reading!
static inline int g4j_attention_inv_qrot_cpu(
    const float* q_rot, const uint16_t* kv_k, const uint16_t* kv_v,
    const float* rope_inv_swa, const LlbKvView* view, const int32_t* page_table,
    int32_t kh, int32_t n_kv, int32_t head_dim, int32_t swa_win,
    float* out_vec, G4JAttnMetrics* out_metrics) {
  if (!q_rot || !kv_k || !kv_v || !rope_inv_swa || !view || !out_vec || head_dim <= 0 || (head_dim & 1) || n_kv <= 0) {
    return -1;
  }
  if (llb_kv_view_validate(view) != 0) return -1;

  int32_t total_len = view->total_len;
  if (total_len <= 0) {
    memset(out_vec, 0, (size_t)head_dim * sizeof(float));
    if (out_metrics) memset(out_metrics, 0, sizeof *out_metrics);
    return 0;
  }
  int32_t qpos = total_len - 1;
  int32_t k_start = (swa_win > 0 && qpos >= swa_win) ? (qpos - swa_win + 1) : 0;
  int32_t max_keys = total_len - k_start;

  double*  logits = (double*)malloc((size_t)max_keys * sizeof(double));
  int32_t* slots  = (int32_t*)malloc((size_t)max_keys * sizeof(int32_t));
  int32_t* kposs  = (int32_t*)malloc((size_t)max_keys * sizeof(int32_t));
  float*   q_seg  = (float*)malloc((size_t)head_dim * sizeof(float));
  if (!logits || !slots || !kposs || !q_seg) {
    free(logits); free(slots); free(kposs); free(q_seg);
    return -1;
  }

  int32_t n_vis = 0;
  int32_t rh = head_dim >> 1;
  double mx = -1e300;
  for (int s = 0; s < view->n_segs; s++) {
    const LlbKvSeg* seg = &view->segs[s];
    if ((seg->flags & LLB_KV_SEG_MASKED_OFF) != 0u) continue;
    int is_paged = ((seg->flags & LLB_KV_SEG_PAGED) != 0u) ? 1 : 0;
    if (is_paged && page_table == NULL) continue; // fail-closed!

    int32_t seg_lo = (seg->log_start > k_start) ? seg->log_start : k_start;
    int32_t seg_hi = (seg->log_end   < total_len) ? seg->log_end : total_len;
    if (seg_lo >= seg_hi) continue;

    // Rotate ONLY Q by R_{-seg->rope_delta} ONCE per segment! (kv_k is strictly read-only!)
    int32_t delta = (int32_t)seg->rope_delta;
    if (delta == 0) {
      memcpy(q_seg, q_rot, (size_t)head_dim * sizeof(float));
    } else {
      for (int32_t p = 0; p < rh; p++) {
        g4j_rope_neox_f32(q_rot[p], q_rot[p + rh], rope_inv_swa[p], -delta, &q_seg[p], &q_seg[p + rh]);
      }
    }

    int is_par = ((seg->flags & LLB_KV_SEG_PARALLEL) != 0u) ? 1 : 0;
    for (int32_t kpos = seg_lo; kpos < seg_hi; kpos++) {
      if (!llb_kv_view_portal_is_visible(view, kpos)) continue;
      int32_t phys = seg->phys_base + (kpos - seg->log_start);
      int32_t slot = is_paged ? ((page_table[phys >> 4] << 4) | (phys & 15))
                              : ((view->kv_cap_mask > 0) ? (phys & view->kv_cap_mask) : phys);
      const uint16_t* kp = kv_k + ((size_t)slot * (size_t)n_kv + (size_t)kh) * (size_t)head_dim;
      double dot = 0.0;
      for (int32_t d = 0; d < head_dim; d++) {
        dot += (double)q_seg[d] * (double)g4j_f16_to_f32_ieee(kp[d]);
      }
      dot = g4j_apply_ape_cpu(dot, kpos, view, is_par);
      logits[n_vis] = dot;
      slots[n_vis]  = slot;
      kposs[n_vis]  = kpos;
      if (dot > mx) mx = dot;
      n_vis++;
    }
  }

  memset(out_vec, 0, (size_t)head_dim * sizeof(float));
  if (n_vis == 0) {
    if (out_metrics) memset(out_metrics, 0, sizeof *out_metrics);
    free(q_seg); free(logits); free(slots); free(kposs);
    return 0;
  }

  double sum_w = 0.0;
  for (int32_t i = 0; i < n_vis; i++) {
    logits[i] = exp(logits[i] - mx);
    sum_w += logits[i];
  }
  double inv_sum = (sum_w > 0.0) ? (1.0 / sum_w) : 0.0;
  double sink_mass = 0.0, ent = 0.0;
  double* acc = (double*)calloc((size_t)head_dim, sizeof(double));
  if (!acc) { free(q_seg); free(logits); free(slots); free(kposs); return -1; }

  for (int32_t i = 0; i < n_vis; i++) {
    double w = logits[i] * inv_sum;
    if (kposs[i] < view->prefix_end) sink_mass += w;
    if (w > 1e-300) ent -= w * log(w);
    const uint16_t* vp = kv_v + ((size_t)slots[i] * (size_t)n_kv + (size_t)kh) * (size_t)head_dim;
    for (int32_t d = 0; d < head_dim; d++) {
      acc[d] += w * (double)g4j_f16_to_f32_ieee(vp[d]);
    }
  }
  for (int32_t d = 0; d < head_dim; d++) out_vec[d] = (float)acc[d];
  if (out_metrics) {
    out_metrics->sink_mass    = sink_mass;
    out_metrics->entropy_nats = ent;
    out_metrics->n_visible    = n_vis;
  }
  free(acc); free(q_seg); free(logits); free(slots); free(kposs);
  return 0;
}

#ifdef __cplusplus
}
#endif

// ============================================================================
// 2. CUDA Runtime Layered Cleanly on G4Runtime (Zero Modifications to Base!)
// ============================================================================
#ifndef LLB_G4_JOIN_CPU_ONLY

#include "llb_gemma4.h"

#ifndef LLB_G4_JOIN_DEV_EXTERNAL_CUH
#ifdef __CPPCHECK__
static const char g4_join_cuh_embedded[] = "";
#else
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"
#endif
static const char g4_join_cuh_embedded[] = {
#embed "llb_gemma4_join_hogwild.cuh"
  , 0
};
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
#endif
#endif

typedef struct {
  CUmodule   mod;
  int        fast_math;
  CUfunction fn_swa_rope_rebase_k;
  CUfunction fn_swa_rope_rebase_k_batched;
  CUfunction fn_flash_decode_256_kvview_b;
  CUfunction fn_flash_decode_256_inv_qrot_b;
  CUfunction fn_flash_decode_512_folded_kvview_b;
  CUfunction fn_flash_decode_512_kvview_b;
  CUfunction fn_flash_reduce_b;
  CUfunction fn_qkv_norm_rope_kv_splitpos;
  CUfunction fn_qkv_norm_rope_kv_folded_splitpos;
} G4JoinCuda;

typedef struct {
  G4JoinCuda  jc;
  int         n_swa_layers;
  int         swa_n_kv;
  int         swa_head_dim;
  int         swa_cap_mask;

  // Tiny device control buffers (< 16 KiB; 0 B extra KV!)
  CUdeviceptr d_swa_k_ptrs;     // u64[n_swa_layers]
  CUdeviceptr d_views;          // LlbKvView[LLB_KV_HOGWILD_MAX_WORKERS] = 2,560 B
  CUdeviceptr d_job_phys;       // i32[LLB_KV_VIEW_MAX_SEGS]
  CUdeviceptr d_job_ntoks;      // i32[LLB_KV_VIEW_MAX_SEGS]
  CUdeviceptr d_job_deltas;     // i32[LLB_KV_VIEW_MAX_SEGS]
  uint64_t    scratch_bytes;

  CUevent     ev0;
  CUevent     ev1;
  CUevent     ev_publish;       // GPU completion fence before advancing LlbHogwildBoard.ready_epoch!
  uint64_t    total_rebases;
  uint64_t    total_rebased_toks;
  double      sum_rebase_us;
} G4JoinHogwildRuntime;

static inline int g4j_compile_cuda(G4JoinCuda* out, int sm_maj, int sm_min, int want_fm,
                                   char* err, size_t err_cap) {
  if (out->mod) { cuModuleUnload(out->mod); out->mod = NULL; }
  memset(out, 0, sizeof *out);
  nvrtcProgram prog;
  if (nvrtcCreateProgram(&prog, g4_join_cuh_embedded, "llb_gemma4_join_hogwild.cuh", 0, NULL, NULL) != NVRTC_SUCCESS) {
    if (err && err_cap) snprintf(err, err_cap, "nvrtcCreateProgram(join_hogwild) failed");
    return -1;
  }
  char arch[64];
  snprintf(arch, sizeof arch, "--gpu-architecture=sm_%d%d", sm_maj, sm_min);
  const char* opts[4];
  int n_opts = 0;
  opts[n_opts++] = arch;
  opts[n_opts++] = "--std=c++17";
  if (want_fm) opts[n_opts++] = "--use_fast_math";
  nvrtcResult rc = nvrtcCompileProgram(prog, n_opts, opts);
  if (rc != NVRTC_SUCCESS) {
    size_t lsz = 0;
    nvrtcGetProgramLogSize(prog, &lsz);
    if (lsz > 1) {
      char* log = (char*)calloc(lsz + 1u, 1);
      if (log) {
        nvrtcGetProgramLog(prog, log);
        fprintf(stderr, "gemma4_join_hogwild NVRTC log:\n%s\n", log);
        free(log);
      }
    }
    if (err && err_cap) snprintf(err, err_cap, "NVRTC compile(join_hogwild) failed for sm_%d%d", sm_maj, sm_min);
    nvrtcDestroyProgram(&prog);
    return -1;
  }
  size_t bsz = 0;
  int use_cubin = (nvrtcGetCUBINSize(prog, &bsz) == NVRTC_SUCCESS && bsz > 0);
  if (!use_cubin) nvrtcGetPTXSize(prog, &bsz);
  char* bin = (char*)malloc(bsz + 1u);
  if (!bin) { nvrtcDestroyProgram(&prog); return -1; }
  if (use_cubin) nvrtcGetCUBIN(prog, bin);
  else nvrtcGetPTX(prog, bin);
  nvrtcDestroyProgram(&prog);

  if (cuModuleLoadData(&out->mod, bin) != CUDA_SUCCESS) {
    free(bin);
    if (err && err_cap) snprintf(err, err_cap, "cuModuleLoadData(join_hogwild) failed");
    return -1;
  }
  free(bin);
  out->fast_math = want_fm;

  struct { CUfunction* fn; const char* name; } tbl[] = {
    { &out->fn_swa_rope_rebase_k,                 "g4j_swa_rope_rebase_k" },
    { &out->fn_swa_rope_rebase_k_batched,         "g4j_swa_rope_rebase_k_batched" },
    { &out->fn_flash_decode_256_kvview_b,         "g4j_flash_decode_256_kvview_b" },
    { &out->fn_flash_decode_256_inv_qrot_b,       "g4j_flash_decode_256_inv_qrot_b" },
    { &out->fn_flash_decode_512_folded_kvview_b,  "g4j_flash_decode_512_folded_kvview_b" },
    { &out->fn_flash_decode_512_kvview_b,         "g4j_flash_decode_512_kvview_b" },
    { &out->fn_flash_reduce_b,                    "g4j_flash_reduce_b" },
    { &out->fn_qkv_norm_rope_kv_splitpos,         "g4j_qkv_norm_rope_kv_splitpos" },
    { &out->fn_qkv_norm_rope_kv_folded_splitpos,  "g4j_qkv_norm_rope_kv_folded_splitpos" },
  };
  for (size_t i = 0; i < sizeof(tbl) / sizeof(tbl[0]); i++) {
    if (cuModuleGetFunction(tbl[i].fn, out->mod, tbl[i].name) != CUDA_SUCCESS) {
      if (err && err_cap) snprintf(err, err_cap, "missing join_hogwild kernel %s", tbl[i].name);
      cuModuleUnload(out->mod);
      out->mod = NULL;
      return -1;
    }
  }
  return 0;
}

static inline void g4j_free(G4JoinHogwildRuntime* jrt) {
  if (!jrt) return;
  if (jrt->ev0) { cuEventDestroy(jrt->ev0); jrt->ev0 = NULL; }
  if (jrt->ev1) { cuEventDestroy(jrt->ev1); jrt->ev1 = NULL; }
  if (jrt->ev_publish) { cuEventDestroy(jrt->ev_publish); jrt->ev_publish = NULL; }
  g4_dfree(&jrt->d_swa_k_ptrs);
  g4_dfree(&jrt->d_views);
  g4_dfree(&jrt->d_job_phys);
  g4_dfree(&jrt->d_job_ntoks);
  g4_dfree(&jrt->d_job_deltas);
  if (jrt->jc.mod) { cuModuleUnload(jrt->jc.mod); jrt->jc.mod = NULL; }
  memset(jrt, 0, sizeof *jrt);
}

static inline int g4j_init(G4JoinHogwildRuntime* jrt, const G4Runtime* rt,
                           char* err, size_t err_cap) {
  if (!jrt || !rt) return -1;
  memset(jrt, 0, sizeof *jrt);
  if (g4j_compile_cuda(&jrt->jc, rt->gc.sm_maj, rt->gc.sm_min, !rt->exact_mode, err, err_cap) != 0) {
    return -1;
  }

  uint64_t h_ptrs[G4_MAX_LAYERS];
  int ns = 0;
  for (int il = 0; il < rt->meta.hp.n_layer; il++) {
    const G4LayerDev* L = &rt->layers[il];
    if (L->is_swa && L->kv_k != 0) {
      if (ns == 0) {
        jrt->swa_n_kv     = L->n_kv;
        jrt->swa_head_dim = L->head_dim;
        jrt->swa_cap_mask = L->kv_cap_mask;
      }
      h_ptrs[ns++] = (uint64_t)L->kv_k;
    }
  }
  jrt->n_swa_layers = ns;

  int ok = 1;
  size_t sb = 0;
  if (ns > 0) {
    size_t pb = (size_t)ns * sizeof(uint64_t);
    ok &= (g4_dalloc(&jrt->d_swa_k_ptrs, pb) == 0);
    if (ok) ok &= (cuMemcpyHtoD(jrt->d_swa_k_ptrs, h_ptrs, pb) == CUDA_SUCCESS);
    sb += pb;
  }
  size_t vb = (size_t)LLB_KV_HOGWILD_MAX_WORKERS * sizeof(LlbKvView);
  size_t jb = (size_t)LLB_KV_VIEW_MAX_SEGS * sizeof(int32_t);
  ok &= (g4_dalloc(&jrt->d_views, vb) == 0); sb += vb;
  ok &= (g4_dalloc(&jrt->d_job_phys, jb) == 0); sb += jb;
  ok &= (g4_dalloc(&jrt->d_job_ntoks, jb) == 0); sb += jb;
  ok &= (g4_dalloc(&jrt->d_job_deltas, jb) == 0); sb += jb;
  ok &= (cuEventCreate(&jrt->ev0, CU_EVENT_DEFAULT) == CUDA_SUCCESS);
  ok &= (cuEventCreate(&jrt->ev1, CU_EVENT_DEFAULT) == CUDA_SUCCESS);
  ok &= (cuEventCreate(&jrt->ev_publish, CU_EVENT_DEFAULT) == CUDA_SUCCESS);
  jrt->scratch_bytes = (uint64_t)sb;
  if (!ok) { g4j_free(jrt); return -1; }
  return 0;
}

static inline int g4j_sync_exact_mode(G4JoinHogwildRuntime* jrt, const G4Runtime* rt,
                                      char* err, size_t err_cap) {
  if (!jrt || !rt) return -1;
  int want_fm = rt->exact_mode ? 0 : 1;
  if (jrt->jc.mod != NULL && jrt->jc.fast_math == want_fm) return 0;
  return g4j_compile_cuda(&jrt->jc, rt->gc.sm_maj, rt->gc.sm_min, want_fm, err, err_cap);
}

// Execute batched in-place SO(2) SWA key rotation + upload LlbKvView(s) to GPU!
static inline int g4j_rebase_and_upload_views(
    G4JoinHogwildRuntime* jrt, const G4Runtime* rt,
    const LlbKvView* views, int n_views,
    const LlbRebaseJob* jobs, int n_jobs, double* out_rebase_us) {
  if (!jrt || !rt || !views || n_views < 1 || n_views > LLB_KV_HOGWILD_MAX_WORKERS) return -1;
  if (n_jobs < 0 || n_jobs > LLB_KV_VIEW_MAX_SEGS) return -1;
  for (int i = 0; i < n_views; i++) {
    if (llb_kv_view_validate(&views[i]) != 0) return -1;
  }
  CUstream st = rt->gc.stream;
  if (cuMemcpyHtoDAsync(jrt->d_views, views, (size_t)n_views * sizeof(LlbKvView), st) != CUDA_SUCCESS) return -1;

  double us = 0.0;
  if (n_jobs > 0 && jrt->n_swa_layers > 0) {
    int32_t h_phys[LLB_KV_VIEW_MAX_SEGS], h_ntok[LLB_KV_VIEW_MAX_SEGS], h_delt[LLB_KV_VIEW_MAX_SEGS];
    int32_t max_toks = 0;
    int32_t tot_toks = 0;
    for (int j = 0; j < n_jobs; j++) {
      h_phys[j] = jobs[j].phys_start;
      h_ntok[j] = jobs[j].n_toks;
      h_delt[j] = jobs[j].delta_pos;
      if (jobs[j].n_toks > max_toks) max_toks = jobs[j].n_toks;
      if (jobs[j].delta_pos != 0) tot_toks += jobs[j].n_toks;
    }
    if (max_toks > 0 && tot_toks > 0) {
      if (cuMemcpyHtoDAsync(jrt->d_job_phys,   h_phys, (size_t)n_jobs * 4u, st) != CUDA_SUCCESS ||
          cuMemcpyHtoDAsync(jrt->d_job_ntoks,  h_ntok, (size_t)n_jobs * 4u, st) != CUDA_SUCCESS ||
          cuMemcpyHtoDAsync(jrt->d_job_deltas, h_delt, (size_t)n_jobs * 4u, st) != CUDA_SUCCESS) {
        return -1;
      }
      if (cuEventRecord(jrt->ev0, st) != CUDA_SUCCESS) return -1;
      int n_kv = jrt->swa_n_kv, hd = jrt->swa_head_dim, mask = jrt->swa_cap_mask;
      void* args[] = { &jrt->d_swa_k_ptrs, (void*)&rt->d_rope_inv_swa,
                       &jrt->d_job_phys, &jrt->d_job_ntoks, &jrt->d_job_deltas,
                       &n_jobs, &n_kv, &hd, &mask };
      if (g4_launch(jrt->jc.fn_swa_rope_rebase_k_batched, st,
                    (unsigned)max_toks, (unsigned)jrt->n_swa_layers, (unsigned)n_jobs,
                    256, 1, 1, args) != 0) return -1;
      if (cuEventRecord(jrt->ev1, st) != CUDA_SUCCESS ||
          cuEventSynchronize(jrt->ev1) != CUDA_SUCCESS) return -1;
      float ms = 0.0f;
      if (cuEventElapsedTime(&ms, jrt->ev0, jrt->ev1) == CUDA_SUCCESS) us = (double)ms * 1000.0;
      jrt->total_rebases++;
      jrt->total_rebased_toks += (uint64_t)tot_toks;
      jrt->sum_rebase_us += us;
    }
  }
  if (out_rebase_us) *out_rebase_us = us;
  return 0;
}

// Publish all ready 16-tok worker blocks from `board` TRANSACTIONALLY on a staged copy,
// fence GPU completion via `ev_publish` BEFORE advancing `ready_epoch`, and commit `*board`
// atomically ONLY AFTER all GPU work and view uploads succeed!
// When `use_inv_qrot != 0`: 0 B SWA key writes, 0 rebase launches (only GPU producer-write event fence!).
static inline int g4j_hogwild_commit_and_sync_ex(
    G4JoinHogwildRuntime* jrt, const G4Runtime* rt, LlbHogwildBoard* board,
    uint32_t worker_mask, float ape_temp, float ape_log_sink,
    int use_inv_qrot, double* out_rebase_us) {
  if (!jrt || !rt || !board) return -1;
  LlbHogwildBoard staged = *board;
  LlbRebaseJob jobs[LLB_KV_HOGWILD_MAX_WORKERS];
  int n_jobs = 0;
  uint32_t target_epoch = staged.published_epoch;
  if (llb_hogwild_publish_batch(&staged, worker_mask, use_inv_qrot, jobs, &n_jobs, &target_epoch) != 0) {
    return -1; // *board strictly untouched!
  }

  // Run physical rebase (if !use_inv_qrot) OR fence GPU KV writes via CUDA event BEFORE advancing ready_epoch!
  double us = 0.0;
  CUstream st = rt->gc.stream;
  if (!use_inv_qrot && n_jobs > 0) {
    LlbKvView pre_views[LLB_KV_HOGWILD_MAX_WORKERS];
    for (int w = 0; w < staged.n_workers; w++) {
      if (llb_hogwild_build_worker_view_ex(&staged, w, ape_temp, ape_log_sink, 0, &pre_views[w]) != 0) return -1;
    }
    if (g4j_rebase_and_upload_views(jrt, rt, pre_views, staged.n_workers, jobs, n_jobs, &us) != 0) return -1;
  } else {
    if (cuEventRecord(jrt->ev_publish, st) != CUDA_SUCCESS ||
        cuEventSynchronize(jrt->ev_publish) != CUDA_SUCCESS) return -1;
  }

  // Advance ready_epoch to the exact captured target_epoch ONLY AFTER GPU completion!
  if (llb_hogwild_mark_ready(&staged, target_epoch) != 0) return -1;

  LlbKvView views[LLB_KV_HOGWILD_MAX_WORKERS];
  for (int w = 0; w < staged.n_workers; w++) {
    if (llb_hogwild_build_worker_view_ex(&staged, w, ape_temp, ape_log_sink, use_inv_qrot, &views[w]) != 0) return -1;
  }
  if (cuMemcpyHtoDAsync(jrt->d_views, views, (size_t)staged.n_workers * sizeof(LlbKvView), st) != CUDA_SUCCESS) {
    return -1;
  }
  *board = staged; // atomic host commit!
  if (out_rebase_us) *out_rebase_us = us;
  return 0;
}

static inline int g4j_hogwild_commit_and_sync(
    G4JoinHogwildRuntime* jrt, const G4Runtime* rt, LlbHogwildBoard* board,
    uint32_t worker_mask, float ape_temp, float ape_log_sink, double* out_rebase_us) {
  return g4j_hogwild_commit_and_sync_ex(jrt, rt, board, worker_mask, ape_temp, ape_log_sink, 0, out_rebase_us);
}

// Execute ONE full 30-layer Gemma-4 26B-A4B B=1 decode step attending through ANY LlbKvView!
//   - Writes new token's KV at physical slot `write_phys_slot`, RoPE-baked at logical `q_log_pos = view->total_len - 1`
//   - Attends strictly through `view` (Flat, Suffix, Zero-Prefill JOIN + APE, Portal 1-bit Mask, or Hogwild!)
//   - 0 B added KV allocation!
static inline int g4j_forward_decode_view(
    G4JoinHogwildRuntime* jrt, G4Runtime* rt, const LlbKvView* view,
    int32_t tok_id, int32_t write_phys_slot, int32_t* out_next_tok) {
  if (!jrt || !rt || !view || !out_next_tok) return -1;
  if (llb_kv_view_validate(view) != 0 || view->total_len <= 0) return -1;
  const G4HParams* hp = &rt->meta.hp;
  if (tok_id < 0 || tok_id >= hp->n_vocab) return -1;
  if (rt->lora != NULL && rt->lora->active && rt->lora->rank > 0) return -1; // fail-closed if LoRA active
  int use_bias = (rt->lora != NULL && rt->lora->active && rt->lora->d_router_bias != 0);

  CUstream st = rt->gc.stream;
  int one = 1, H = hp->n_embd, V = hp->n_vocab, E = hp->n_expert, K_used = hp->n_expert_used;
  int FF = hp->n_ff, FF_exp = hp->n_ff_exp, n_head = hp->n_head;
  float eps = hp->rms_eps;
  int exact = rt->exact_mode;
  CUdeviceptr null_p = 0;

  if (cuMemcpyHtoDAsync(jrt->d_views, view, sizeof(LlbKvView), st) != CUDA_SUCCESS ||
      cuMemcpyHtoDAsync(rt->d_ids, &tok_id, 4, st) != CUDA_SUCCESS) return -1;

  // 1. Embed
  {
    int ty = (int)rt->tok_embd.ty;
    float esc = sqrtf((float)H);
    void* args[] = { &rt->tok_embd.ptr, &ty, &rt->d_ids, &rt->d_x, &one, &H, &esc };
    if (g4_launch(rt->gc.fn_embed_scale, st, 1, 1, 1, 256, 1, 1, args) != 0) return -1;
  }

  // 2. 30 Transformer Layers attending strictly over `LlbKvView`!
  int32_t q_log_pos = view->total_len - 1;
  for (int il = 0; il < hp->n_layer; il++) {
    const G4LayerDev* L = &rt->layers[il];
    int n_kv = L->n_kv, hd_l = L->head_dim;
    int q_dim = n_head * hd_l, kv_dim = n_kv * hd_l;
    int has_v = (L->wv.ptr != 0);
    int use_fold = (!L->is_swa && hd_l == 512 && !has_v && L->k_norm_is_scalar &&
                    (L->kv_folded || rt->fold_global_kv));
    CUdeviceptr rope_inv = L->is_swa ? rt->d_rope_inv_swa : rt->d_rope_inv_full;

    {
      CUdeviceptr y_f32 = exact ? rt->d_x_norm : null_p;
      CUdeviceptr y_q8  = exact ? null_p : rt->d_x_q8;
      void* args[] = { &rt->d_x, (void*)&L->attn_norm.ptr, &y_f32, &y_q8, &one, &H, &eps };
      if (g4_launch(rt->gc.fn_rmsnorm_q8, st, 1, 1, 1, 256, 1, 1, args) != 0) return -1;
    }

    if (g4_dispatch_linear(rt, &L->wq, rt->d_x_norm, rt->d_x_q8, rt->d_q, 1, q_dim, H) != 0) return -1;
    if (g4_dispatch_linear(rt, &L->wk, rt->d_x_norm, rt->d_x_q8, rt->d_k, 1, kv_dim, H) != 0) return -1;
    if (has_v && g4_dispatch_linear(rt, &L->wv, rt->d_x_norm, rt->d_x_q8, rt->d_v, 1, kv_dim, H) != 0) return -1;

    // Store newly produced K/V at write_phys_slot with exact RoPE at logical q_log_pos (1 launch, 0 double-round!)
    {
      unsigned gx = (unsigned)(n_head + n_kv);
      if (use_fold) {
        float fc = L->k_norm_scalar;
        void* args[] = { &rt->d_q, &rt->d_k, (void*)&L->attn_q_norm.ptr, &rope_inv,
                         (void*)&L->kv_v, &q_log_pos, &write_phys_slot, &n_head, &n_kv, &hd_l, &fc, &eps };
        if (g4_launch(jrt->jc.fn_qkv_norm_rope_kv_folded_splitpos, st, gx, 1, 1, 256, 1, 1, args) != 0) return -1;
      } else {
        CUdeviceptr v_src = has_v ? rt->d_v : null_p;
        int kv_mask = L->kv_cap_mask;
        void* args[] = { &rt->d_q, &rt->d_k, &v_src, (void*)&L->attn_q_norm.ptr, (void*)&L->attn_k_norm.ptr,
                         &rope_inv, (void*)&L->kv_k, (void*)&L->kv_v,
                         &q_log_pos, &write_phys_slot, &n_head, &n_kv, &hd_l, &kv_mask, &eps };
        if (g4_launch(jrt->jc.fn_qkv_norm_rope_kv_splitpos, st, gx, 1, 1, 256, 1, 1, args) != 0) return -1;
      }
    }

    // Universal LlbKvView Split-K FlashDecode (+ Portal + APE!)
    {
      int sk = L->is_swa ? G4_SPLIT_K_SWA : G4_SPLIT_K_FUL;
      if (L->is_swa) {
        int swa_win = hp->sliding_window;
        if ((view->view_flags & LLB_KV_VIEW_INV_QROT) != 0u) {
          void* args[] = { &rt->d_q, (void*)&L->kv_k, (void*)&L->kv_v, &rope_inv, &jrt->d_views, &null_p,
                           &rt->d_part_o, &rt->d_part_ml, &n_head, &n_kv, &swa_win, &sk, &one };
          if (g4_launch(jrt->jc.fn_flash_decode_256_inv_qrot_b, st, (unsigned)n_kv, (unsigned)sk, 1, 64, 1, 1, args) != 0) return -1;
        } else {
          void* args[] = { &rt->d_q, (void*)&L->kv_k, (void*)&L->kv_v, &jrt->d_views, &null_p,
                           &rt->d_part_o, &rt->d_part_ml, &n_head, &n_kv, &swa_win, &sk, &one };
          if (g4_launch(jrt->jc.fn_flash_decode_256_kvview_b, st, (unsigned)n_kv, (unsigned)sk, 1, 64, 1, 1, args) != 0) return -1;
        }
      } else if (use_fold) {
        void* args[] = { &rt->d_q, (void*)&L->kv_v, &rope_inv, &jrt->d_views, &null_p,
                         &rt->d_part_o, &rt->d_part_ml, &n_head, &n_kv, &sk, &one };
        if (g4_launch(jrt->jc.fn_flash_decode_512_folded_kvview_b, st, (unsigned)n_kv, (unsigned)sk, 1, 256, 1, 1, args) != 0) return -1;
      } else {
        void* args[] = { &rt->d_q, (void*)&L->kv_k, (void*)&L->kv_v, &jrt->d_views, &null_p,
                         &rt->d_part_o, &rt->d_part_ml, &n_head, &n_kv, &sk, &one };
        if (g4_launch(jrt->jc.fn_flash_decode_512_kvview_b, st, (unsigned)n_kv, (unsigned)sk, 1, 256, 1, 1, args) != 0) return -1;
      }
      CUdeviceptr of = exact ? rt->d_attn_out : null_p;
      CUdeviceptr oq = exact ? null_p : rt->d_x_q8;
      void* rargs[] = { &rt->d_part_o, &rt->d_part_ml, &of, &oq, &n_head, &hd_l, &sk };
      if (g4_launch(rt->gc.fn_flash_reduce_q8, st, (unsigned)n_head, 1, 1, 256, 1, 1, rargs) != 0) return -1;
    }

    if (g4_dispatch_linear(rt, &L->wo, rt->d_attn_out, rt->d_x_q8, rt->d_o_proj, 1, H, q_dim) != 0) return -1;

    {
      CUdeviceptr mf = exact ? rt->d_mlp_f32 : null_p;
      CUdeviceptr mq = exact ? null_p : rt->d_mlp_q8;
      CUdeviceptr ef = exact ? rt->d_moe_f32 : null_p;
      CUdeviceptr eq = exact ? null_p : rt->d_moe_q8;
      void* args[] = { &rt->d_o_proj, &rt->d_x, (void*)&L->post_attn_norm.ptr, (void*)&L->ffn_norm.ptr,
                       (void*)&L->pre_ffw_norm_2.ptr, (void*)&L->ffn_gate_inp_scale.ptr,
                       &rt->d_res_attn, &mf, &mq, &ef, &eq, &rt->d_router_in, &one, &H, &eps };
      if (g4_launch(rt->gc.fn_post_attn_prep_ffn, st, 1, 1, 1, 256, 1, 1, args) != 0) return -1;
    }
    {
      void* rargs[] = { (void*)&L->ffn_gate_inp.ptr, &rt->d_router_in, &rt->d_router_log, &one, &E, &H };
      if (g4_launch(rt->gc.fn_router_gemv_f32, st, (unsigned)((E + 1) / 2), 1, 1, 64, 1, 1, rargs) != 0) return -1;
      if (use_bias) {
        CUdeviceptr bp = rt->lora->d_router_bias + (uint64_t)il * (uint64_t)E * 2ull;
        void* targs[] = { &rt->d_router_log, &bp, (void*)&L->ffn_down_exps_scale.ptr,
                          &rt->d_top_ids, &rt->d_top_w, &one, &E, &K_used };
        if (g4_launch(rt->gc.fn_router_topk8_bias_w32, st, 1, 1, 1, 32, 1, 1, targs) != 0) return -1;
      } else {
        void* targs[] = { &rt->d_router_log, (void*)&L->ffn_down_exps_scale.ptr,
                          &rt->d_top_ids, &rt->d_top_w, &one, &E, &K_used };
        if (g4_launch(rt->gc.fn_router_topk8_w32, st, 1, 1, 1, 32, 1, 1, targs) != 0) return -1;
      }
    }
    // Shared MLP
    if (g4_dispatch_linear(rt, &L->ffn_gate, rt->d_mlp_f32, rt->d_mlp_q8, rt->d_sh_gate, 1, FF, H) != 0) return -1;
    if (g4_dispatch_linear(rt, &L->ffn_up,   rt->d_mlp_f32, rt->d_mlp_q8, rt->d_sh_up,   1, FF, H) != 0) return -1;
    {
      void* aargs[] = { &rt->d_sh_gate, &rt->d_sh_up, &FF };
      if (g4_launch(rt->gc.fn_geglu_mul_inplace, st, (unsigned)((FF + 255) / 256), 1, 1, 256, 1, 1, aargs) != 0) return -1;
      if (!exact) {
        int nb = FF >> 5;
        void* qargs[] = { &rt->d_sh_gate, &rt->d_sh_act_q8, &one, &FF };
        if (g4_launch(rt->gc.fn_quantize_q8_1, st, (unsigned)((nb + 7) / 8), 1, 1, 256, 1, 1, qargs) != 0) return -1;
      }
      if (g4_dispatch_linear(rt, &L->ffn_down, rt->d_sh_gate, rt->d_sh_act_q8, rt->d_mlp_out, 1, H, FF) != 0) return -1;
    }
    // Routed MoE
    {
      int ty_gu = (int)L->ffn_gate_up_exps.ty, ty_dn = (int)L->ffn_down_exps.ty;
      uint64_t str_gu = L->ffn_gate_up_exps.stride0, str_dn = L->ffn_down_exps.stride0;
      if (exact) {
        void* gargs[] = { (void*)&L->ffn_gate_up_exps.ptr, &ty_gu, &str_gu, &rt->d_top_ids,
                          &rt->d_moe_f32, &rt->d_moe_act_f32, &one, &H, &FF_exp, &K_used };
        if (g4_launch(rt->gc.fn_moe_gu_geglu_f32, st, (unsigned)((FF_exp + 3) / 4), (unsigned)K_used, 1, 128, 1, 1, gargs) != 0) return -1;
        void* dargs[] = { (void*)&L->ffn_down_exps.ptr, &ty_dn, &str_dn, &rt->d_top_ids, &rt->d_top_w,
                          &rt->d_moe_act_f32, &rt->d_moe_out, &one, &H, &FF_exp, &K_used };
        if (g4_launch(rt->gc.fn_moe_dn_reduce_f32, st, (unsigned)((H + 3) / 4), 1, 1, 128, 1, 1, dargs) != 0) return -1;
      } else {
        void* gargs[] = { (void*)&L->ffn_gate_up_exps.ptr, &ty_gu, &str_gu, &rt->d_top_ids,
                          &rt->d_moe_q8, &rt->d_moe_act_f32, &one, &H, &FF_exp, &K_used };
        if (g4_launch(rt->gc.fn_moe_gu_geglu_f32_m1, st, (unsigned)((FF_exp + 3) / 4), (unsigned)K_used, 1, 128, 1, 1, gargs) != 0) return -1;
        int nb = FF_exp >> 5;
        void* qargs[] = { &rt->d_moe_act_f32, &rt->d_moe_act_q8, &K_used, &FF_exp };
        if (g4_launch(rt->gc.fn_quantize_q8_1, st, (unsigned)((nb + 7) / 8), (unsigned)K_used, 1, 256, 1, 1, qargs) != 0) return -1;
        void* dargs[] = { (void*)&L->ffn_down_exps.ptr, &ty_dn, &str_dn, &rt->d_top_ids, &rt->d_top_w,
                          &rt->d_moe_act_q8, &rt->d_moe_out, &one, &H, &FF_exp, &K_used };
        if (g4_launch(rt->gc.fn_moe_dn_reduce_q8, st, (unsigned)((H + 3) / 4), 1, 1, 128, 1, 1, dargs) != 0) return -1;
      }
    }
    {
      CUdeviceptr lsc = L->layer_out_scale.ptr;
      void* args[] = { &rt->d_mlp_out, &rt->d_moe_out, &rt->d_res_attn,
                       (void*)&L->post_ffw_norm_1.ptr, (void*)&L->post_ffw_norm_2.ptr,
                       (void*)&L->post_ffw_norm.ptr, &lsc, &rt->d_x, &one, &H, &eps };
      if (g4_launch(rt->gc.fn_post_ffn_combine_scale, st, 1, 1, 1, 256, 1, 1, args) != 0) return -1;
    }
  }

  // 3. Final Output Norm + Tied LM-Head Argmax
  {
    CUdeviceptr y_q8 = exact ? null_p : rt->d_x_q8;
    void* args[] = { &rt->d_x, &rt->output_norm.ptr, &rt->d_x_norm, &y_q8, &one, &H, &eps };
    if (g4_launch(rt->gc.fn_rmsnorm_q8, st, 1, 1, 1, 256, 1, 1, args) != 0) return -1;
  }
  if (g4_dispatch_linear(rt, &rt->tok_embd, rt->d_x_norm, rt->d_x_q8, rt->d_logits, 1, V, H) != 0) return -1;
  {
    int np = 256;
    void* pargs[] = { &rt->d_logits, &rt->d_part_v, &rt->d_part_i, &V };
    if (g4_launch(rt->gc.fn_argmax_part, st, (unsigned)np, 1, 1, 256, 1, 1, pargs) != 0) return -1;
    void* margs[] = { &rt->d_part_v, &rt->d_part_i, &rt->d_argmax_id, &rt->d_argmax_val, &np };
    if (g4_launch(rt->gc.fn_argmax_merge_256, st, 1, 1, 1, 256, 1, 1, margs) != 0) return -1;
  }
  if (cuMemcpyDtoHAsync(out_next_tok, rt->d_argmax_id, 4, st) != CUDA_SUCCESS ||
      cuStreamSynchronize(st) != CUDA_SUCCESS) return -1;
  return 0;
}

#endif // !LLB_G4_JOIN_CPU_ONLY
#endif // LLB_GEMMA4_JOIN_HOGWILD_H
