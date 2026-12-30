// host/llb_common_cpu.h — Shared Zero-Dependency C11/C23 Multi-Threaded CPU Runtime for Effortless-Eureka Models
// Supports ALL Dense + MoE architectures across Intel AVX2+FMA, ARM NEON, and RISC-V RVV (with exact portable C11 fallback).
// Includes "llb_common_gguf.h" (zero duplicated GGUF/BPE code) and implements all 8 quant/float formats,
// RoPE (norm/neox/none + SWA-only), QK-norm, QKV bias, sandwich norm, sigmoid attn gate, SwiGLU/GeGLU,
// MoE (softmax/sigmoid + deterministic lowest-index top-K + renorm clamp 2^-14 + shared expert),
// persistent pthread worker pool tiled by LlbScheduleSpec.cpu_tile_n, --raw-tokens, --logits-out,
// --decode-logits-out, --bench-pp, --bench-tg, and --profile-out JSON.
#ifndef LLB_COMMON_CPU_H
#define LLB_COMMON_CPU_H

#include <ctype.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#if defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#include <time.h>
#include <unistd.h>

#if defined(__AVX2__)
#include <immintrin.h>
#elif defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__riscv_vector)
#include <riscv_vector.h>
#endif

#include "llb_common_gguf.h"

#define LLB_CPU_M_MAX       512
#define LLB_CPU_MAX_THREADS 32

typedef struct {
  const uint8_t* ptr;
  uint32_t       ty;
  uint64_t       bytes;
  uint64_t       exp_stride;
} LlbCpuTensor;

typedef struct {
  LlbCpuTensor attn_norm;
  LlbCpuTensor attn_post_norm;
  LlbCpuTensor wq, wk, wv, wo;
  LlbCpuTensor bq, bk, bv;
  LlbCpuTensor wgate;
  LlbCpuTensor attn_q_norm, attn_k_norm;
  LlbCpuTensor ffn_norm, ffn_post_norm;
  // Dense FFN
  LlbCpuTensor ffn_gate, ffn_up, ffn_down;
  // MoE FFN
  int          is_moe;
  LlbCpuTensor ffn_gate_inp;
  LlbCpuTensor ffn_gate_exps, ffn_up_exps, ffn_down_exps;
  int          has_shexp;
  LlbCpuTensor shexp_gate, shexp_up, shexp_down;
  LlbCpuTensor shexp_gate_inp;
  // FP16 KV Cache
  uint16_t*    kv_k;
  uint16_t*    kv_v;
  int          kv_cap;
  int          is_swa;
  int          use_rope;
  // Heterogeneous attention + Gemma-4 shared KV / K=V / PLE / layer scale
  int          head_dim;
  int          n_head_kv;
  int          kv_donor_layer;
  int          k_eq_v;
  int          v_unweighted_norm;
  int          use_top_rope_freqs;
  float        attn_scale;
  LlbCpuTensor layer_output_scale;
  int          has_ple;
  LlbCpuTensor ple_inp_gate, ple_proj, ple_post_norm;
} LlbCpuLayer;

typedef struct {
  const char* name;
  const char* gguf_arch;
  const char* backend_name;    // "intel" | "arm" | "rvv"
  const char* chat_prefix;
  const char* chat_suffix;
  int         embed_norm;
  int         embed_scale_sqrtd;
  int         sandwich_norm;
  float       post_norm_eps;
  int         qkv_bias;
  int         qk_norm;
  int         rope_style;      // 0 = NORM, 1 = NEOX, 2 = NONE
  int         rope_swa_only;
  int         attn_out_gate;   // 0 = none, 1 = sigmoid_pre_o
  int         ffn_act;         // 0 = SiLU (SwiGLU), 1 = GeLU_tanh (GeGLU)
  int         tied_embeddings;
  int         has_logit_scale;
  int         has_softcap;
  // MoE additions (exact match to Step 0 #73)
  int         n_experts;
  int         n_experts_used;
  int         expert_ffn_dim;
  int         moe_norm_topk_prob;
  int         moe_gating_func; // 0 = softmax, 1 = sigmoid
  int         shared_expert_ffn_dim;
  int         shared_expert_gate;
  float       expert_weights_scale;
} LlbCpuArchSpec;

typedef struct {
  double embed;
  double qkv;
  double qk_rope;
  double attn;
  double wo;
  double ffn_or_moe;
  double norm_res;
  double lm_head;
} LlbCpuStages;

typedef void (*LlbCpuTaskFn)(void* ctx, int start, int end);

typedef struct {
  int             n_threads;
  pthread_t       threads[LLB_CPU_MAX_THREADS];
  pthread_mutex_t mu;
  pthread_cond_t  cv_go;
  pthread_cond_t  cv_done;
  uint64_t        gen;
  int             remaining;
  int             shutdown;
  LlbCpuTaskFn    job_fn;
  void*           job_ctx;
  int             job_total;
  int             job_tile;
  int             next_item;
  int             initialized;
} LlbCpuPool;

typedef struct {
  LlbCpuArchSpec  spec;
  LlbScheduleSpec sched;
  LlbCgMeta       meta;
  const uint8_t*  map_base;
  size_t          map_size;

  LlbCpuTensor    tok_embd;
  LlbCpuTensor    output_norm;
  LlbCpuTensor    output;
  LlbCpuLayer     layers[LLB_CG_MAX_LAYERS];

  // Heterogeneous / Gemma-4 global tensors & scratch
  int             max_hd;
  int             max_nq;
  int             max_nkv;
  int             has_ple_vram;
  int             ple_dim;
  float*          rope_inv_freq;
  int             rope_inv_freq_n;
  LlbCpuTensor    ple_tok_embd;
  LlbCpuTensor    ple_model_proj;
  LlbCpuTensor    ple_proj_norm;
  float*          ple_inp;
  float*          ple_tok_buf;
  float*          ple_gate;
  float*          ple_out;

  // Resolved runtime MoE dimensions
  int             n_experts;
  int             n_experts_used;
  int             expert_ffn_dim;
  int             shared_expert_ffn_dim;
  int             moe_gating_func;
  float           expert_weights_scale;

  // Host scratch buffers
  float*          emb_tmp;
  float*          res;
  float*          x_buf;
  float*          q_buf;
  float*          k_buf;
  float*          v_buf;
  float*          gate_buf;
  float*          attn_out;
  float*          sub_out;
  float*          ffn_g;
  float*          ffn_u;
  float*          ffn_h;
  float*          router_logits;
  int32_t*        moe_ids;
  float*          moe_wts;
  float*          moe_g;
  float*          moe_u;
  float*          moe_h;
  float*          moe_tmp_d;
  float*          shexp_g;
  float*          shexp_u;
  float*          shexp_h;
  float*          shexp_out;
  float*          logits;
  void*           tile_xq_buf;
  size_t          tile_xq_cap;

  int             ctx_cap;
  int             pos;
  int             profile_enabled;
  LlbCpuStages    prof_prefill;
  LlbCpuStages    prof_decode;
  LlbCpuPool      pool;
  char            device_name[128];
} LlbCpuRuntime;

// ---- Helpers: Timer, Bit-Exact FP16/BF16, Activations -----------------------
static inline double llb_cpu_now_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static inline int llb_cpu_next_pow2(int v) {
  int p = 1;
  while (p < v && p < (1 << 24)) p <<= 1;
  return p;
}

static inline uint16_t llb_cpu_rd_u16(const uint8_t* p) {
  uint16_t v;
  memcpy(&v, p, sizeof v);
  return v;
}

static inline float llb_cpu_f16_to_f32(uint16_t h) {
  uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
  uint32_t exp  = (uint32_t)(h >> 10) & 0x1Fu;
  uint32_t mant = (uint32_t)(h & 0x03FFu);
  uint32_t bits;
  if (exp == 0u) {
    if (mant == 0u) {
      bits = sign;
    } else {
      int e = -14;
      while ((mant & 0x0400u) == 0u) {
        mant <<= 1;
        e--;
      }
      mant &= 0x03FFu;
      bits = sign | ((uint32_t)(e + 127) << 23) | (mant << 13);
    }
  } else if (exp == 31u) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f;
  memcpy(&f, &bits, sizeof f);
  return f;
}

static inline uint16_t llb_cpu_f32_to_f16(float f) {
  uint32_t x;
  memcpy(&x, &f, sizeof x);
  uint32_t sign = (x >> 16) & 0x8000u;
  uint32_t absx = x & 0x7FFFFFFFu;
  if (absx >= 0x7F800000u) {
    uint32_t nan_m = (absx > 0x7F800000u) ? (0x0200u | ((x >> 13) & 0x03FFu)) : 0u;
    return (uint16_t)(sign | 0x7C00u | nan_m);
  }
  if (absx >= 0x47800000u) {
    return (uint16_t)(sign | 0x7C00u);
  }
  if (absx < 0x38800000u) {
    if (absx < 0x33000000u) return (uint16_t)sign;
    uint32_t e = (absx >> 23);
    uint32_t m = (absx & 0x007FFFFFu) | 0x00800000u;
    uint32_t shift = 126u - e;
    uint32_t half_bit = 1u << (shift - 1u);
    uint32_t sticky = (m & ((1u << shift) - 1u));
    uint32_t res = m >> shift;
    if (sticky > half_bit || (sticky == half_bit && (res & 1u))) res++;
    return (uint16_t)(sign | res);
  }
  uint32_t exp = ((absx >> 23) - 112u) << 10;
  uint32_t mant = (absx & 0x007FFFFFu);
  uint32_t round_bias = 0x0FFFu + ((mant >> 13) & 1u);
  uint32_t rounded = (exp | (mant >> 13)) + ((mant + round_bias) >> 13) - (mant >> 13);
  return (uint16_t)(sign | rounded);
}

static inline float llb_cpu_bf16_to_f32(uint16_t h) {
  uint32_t u = (uint32_t)h << 16;
  float f;
  memcpy(&f, &u, sizeof f);
  return f;
}

static inline float llb_cpu_tanh_safe(float x) {
  if (x > 15.0f) return 1.0f;
  if (x < -15.0f) return -1.0f;
  return tanhf(x);
}

static inline float llb_cpu_sigmoid_safe(float x) {
  if (x >= 0.0f) { float e = expf(-x); return 1.0f / (1.0f + e); }
  float e = expf(x);
  return e / (1.0f + e);
}

static inline float llb_cpu_silu_safe(float x) {
  return x * llb_cpu_sigmoid_safe(x);
}

static inline float llb_cpu_gelu_tanh(float x) {
  const float k = 0.7978845608028654f;
  return 0.5f * x * (1.0f + llb_cpu_tanh_safe(k * (x + 0.044715f * x * x * x)));
}

static inline int llb_cpu_is_weight_ty(uint32_t ty) {
  return ty == LLB_TY_F32 || ty == LLB_TY_F16 || ty == LLB_TY_BF16 ||
         ty == LLB_TY_Q4_0 || ty == LLB_TY_Q8_0 || ty == LLB_TY_Q4_K ||
         ty == LLB_TY_Q5_K || ty == LLB_TY_Q6_K;
}

static inline int llb_cpu_check_k_align(uint32_t ty, uint64_t k) {
  if (ty == LLB_TY_Q4_K || ty == LLB_TY_Q5_K || ty == LLB_TY_Q6_K) return (k % 256ull) == 0;
  if (ty == LLB_TY_Q4_0 || ty == LLB_TY_Q8_0) return (k % 32ull) == 0;
  return ty == LLB_TY_F32 || ty == LLB_TY_F16 || ty == LLB_TY_BF16;
}

static inline void llb_cpu_scmin_k4(const uint8_t* sc, int g,
                                    uint32_t* sc0, uint32_t* m0s,
                                    uint32_t* sc1, uint32_t* m1s) {
  int j0 = 2 * g;
  int j1 = j0 + 1;
  if (j0 < 4) {
    *sc0 = sc[j0] & 63u;
    *m0s = sc[j0 + 4] & 63u;
    *sc1 = sc[j1] & 63u;
    *m1s = sc[j1 + 4] & 63u;
  } else {
    *sc0 = (uint32_t)(sc[j0 + 4] & 15u) | ((uint32_t)(sc[j0 - 4] >> 6) << 4);
    *m0s = (uint32_t)(sc[j0 + 4] >> 4)  | ((uint32_t)(sc[j0] >> 6) << 4);
    *sc1 = (uint32_t)(sc[j1 + 4] & 15u) | ((uint32_t)(sc[j1 - 4] >> 6) << 4);
    *m1s = (uint32_t)(sc[j1 + 4] >> 4)  | ((uint32_t)(sc[j1] >> 6) << 4);
  }
}

// ---- Persistent Pthread Worker Pool -----------------------------------------
static void* llb_cpu_worker_main(void* arg) {
  LlbCpuPool* p = (LlbCpuPool*)arg;
  uint64_t seen = 0;
  for (;;) {
    pthread_mutex_lock(&p->mu);
    while (p->gen == seen && !p->shutdown) {
      pthread_cond_wait(&p->cv_go, &p->mu);
    }
    if (p->shutdown) {
      pthread_mutex_unlock(&p->mu);
      return NULL;
    }
    seen = p->gen;
    LlbCpuTaskFn fn = p->job_fn;
    void* ctx = p->job_ctx;
    int total = p->job_total;
    int tile = p->job_tile;
    pthread_mutex_unlock(&p->mu);

    for (;;) {
      int start = __atomic_fetch_add(&p->next_item, tile, __ATOMIC_RELAXED);
      if (start >= total) break;
      int end = start + tile;
      if (end > total) end = total;
      fn(ctx, start, end);
    }

    pthread_mutex_lock(&p->mu);
    if (--p->remaining == 0) {
      pthread_cond_signal(&p->cv_done);
    }
    pthread_mutex_unlock(&p->mu);
  }
}

static inline int llb_cpu_pool_init(LlbCpuPool* p, int req_threads) {
  memset(p, 0, sizeof *p);
  int nt = req_threads;
  if (nt <= 0) {
    const char* env_t = getenv("EE_CPU_THREADS");
    if (env_t && *env_t) nt = atoi(env_t);
  }
  if (nt <= 0) {
#if defined(__APPLE__)
    int pcpu = 0;
    size_t psz = sizeof pcpu;
    if (sysctlbyname("hw.perflevel0.physicalcpu", &pcpu, &psz, NULL, 0) == 0 && pcpu > 0) {
      nt = pcpu;
    } else if (sysctlbyname("hw.logicalcpu", &pcpu, &psz, NULL, 0) == 0 && pcpu > 0) {
      nt = pcpu;
    } else {
      nt = 4;
    }
    if (nt > 20) nt = 20;
#elif defined(_SC_NPROCESSORS_ONLN)
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    nt = (ncpu > 0) ? (int)ncpu : 4;
    if (nt > 8) nt = 8;
#else
    nt = 4;
#endif
  }
  if (nt < 1) nt = 1;
  if (nt > LLB_CPU_MAX_THREADS) nt = LLB_CPU_MAX_THREADS;
  p->n_threads = nt;
  if (nt == 1) {
    p->initialized = 1;
    return 0;
  }
  if (pthread_mutex_init(&p->mu, NULL) != 0) return -1;
  if (pthread_cond_init(&p->cv_go, NULL) != 0) { pthread_mutex_destroy(&p->mu); return -1; }
  if (pthread_cond_init(&p->cv_done, NULL) != 0) {
    pthread_cond_destroy(&p->cv_go); pthread_mutex_destroy(&p->mu); return -1;
  }
  for (int i = 0; i < nt - 1; i++) {
    if (pthread_create(&p->threads[i], NULL, llb_cpu_worker_main, p) != 0) {
      p->n_threads = i + 1;
      break;
    }
  }
  if (p->n_threads <= 1) {
    pthread_cond_destroy(&p->cv_done);
    pthread_cond_destroy(&p->cv_go);
    pthread_mutex_destroy(&p->mu);
  }
  p->initialized = 1;
  return 0;
}

static inline void llb_cpu_pool_destroy(LlbCpuPool* p) {
  if (!p || !p->initialized) return;
  if (p->n_threads > 1) {
    pthread_mutex_lock(&p->mu);
    p->shutdown = 1;
    p->gen++;
    pthread_cond_broadcast(&p->cv_go);
    pthread_mutex_unlock(&p->mu);
    for (int i = 0; i < p->n_threads - 1; i++) {
      pthread_join(p->threads[i], NULL);
    }
    pthread_cond_destroy(&p->cv_done);
    pthread_cond_destroy(&p->cv_go);
    pthread_mutex_destroy(&p->mu);
  }
  memset(p, 0, sizeof *p);
}

static inline void llb_cpu_parallel_for(LlbCpuPool* p, int n_items, int tile,
                                        LlbCpuTaskFn fn, void* ctx) {
  if (n_items <= 0) return;
  if (tile <= 0) tile = 1;
  if (!p || p->n_threads <= 1 || n_items <= tile) {
    fn(ctx, 0, n_items);
    return;
  }
  pthread_mutex_lock(&p->mu);
  p->job_fn = fn;
  p->job_ctx = ctx;
  p->job_total = n_items;
  p->job_tile = tile;
  __atomic_store_n(&p->next_item, 0, __ATOMIC_RELEASE);
  p->remaining = p->n_threads - 1;
  p->gen++;
  pthread_cond_broadcast(&p->cv_go);
  pthread_mutex_unlock(&p->mu);

  for (;;) {
    int start = __atomic_fetch_add(&p->next_item, tile, __ATOMIC_RELAXED);
    if (start >= n_items) break;
    int end = start + tile;
    if (end > n_items) end = n_items;
    fn(ctx, start, end);
  }

  pthread_mutex_lock(&p->mu);
  while (p->remaining > 0) {
    pthread_cond_wait(&p->cv_done, &p->mu);
  }
  pthread_mutex_unlock(&p->mu);
}

// ---- SIMD-Guarded Inner Dot Products (AVX2+FMA / NEON / RVV / Portable C11) -
#if defined(__AVX2__)
static inline float llb_cpu_hsum256(__m256 v) {
  __m128 lo = _mm256_castps256_ps128(v);
  __m128 hi = _mm256_extractf128_ps(v, 1);
  __m128 s = _mm_add_ps(lo, hi);
  __m128 shuf = _mm_movehdup_ps(s);
  __m128 sums = _mm_add_ps(s, shuf);
  shuf = _mm_movehl_ps(shuf, sums);
  sums = _mm_add_ss(sums, shuf);
  return _mm_cvtss_f32(sums);
}

static inline __m256 llb_cpu_fma256(__m256 a, __m256 b, __m256 c) {
#if defined(__FMA__)
  return _mm256_fmadd_ps(a, b, c);
#else
  return _mm256_add_ps(_mm256_mul_ps(a, b), c);
#endif
}
#endif

static inline float llb_cpu_dot_f32(const uint8_t* row, const float* x, int K) {
  const float* w = (const float*)row;
#if defined(__AVX2__)
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();
  int k = 0;
  for (; k + 15 < K; k += 16) {
    acc0 = llb_cpu_fma256(_mm256_loadu_ps(w + k),     _mm256_loadu_ps(x + k),     acc0);
    acc1 = llb_cpu_fma256(_mm256_loadu_ps(w + k + 8), _mm256_loadu_ps(x + k + 8), acc1);
  }
  float acc = llb_cpu_hsum256(_mm256_add_ps(acc0, acc1));
  for (; k < K; k++) acc += w[k] * x[k];
  return acc;
#elif defined(__ARM_NEON)
  float32x4_t acc0 = vdupq_n_f32(0.0f);
  float32x4_t acc1 = vdupq_n_f32(0.0f);
  int k = 0;
  for (; k + 7 < K; k += 8) {
    acc0 = vfmaq_f32(acc0, vld1q_f32(w + k),     vld1q_f32(x + k));
    acc1 = vfmaq_f32(acc1, vld1q_f32(w + k + 4), vld1q_f32(x + k + 4));
  }
  float acc = vaddvq_f32(vaddq_f32(acc0, acc1));
  for (; k < K; k++) acc += w[k] * x[k];
  return acc;
#elif defined(__riscv_vector)
  size_t vlmax = __riscv_vsetvlmax_e32m4();
  vfloat32m4_t vacc = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);
  int k = 0;
  while (k < K) {
    size_t vl = __riscv_vsetvl_e32m4((size_t)(K - k));
    vfloat32m4_t vw = __riscv_vle32_v_f32m4(w + k, vl);
    vfloat32m4_t vx = __riscv_vle32_v_f32m4(x + k, vl);
    vacc = __riscv_vfmacc_vv_f32m4(vacc, vw, vx, vl);
    k += (int)vl;
  }
  vfloat32m1_t vsum = __riscv_vfmv_s_f_f32m1(0.0f, 1);
  vsum = __riscv_vfredusum_vs_f32m4_f32m1(vacc, vsum, vlmax);
  return __riscv_vfmv_f_s_f32m1_f32(vsum);
#else
  float acc = 0.0f;
  for (int k = 0; k < K; k++) acc += w[k] * x[k];
  return acc;
#endif
}

static inline float llb_cpu_dot_f16(const uint8_t* row, const float* x, int K) {
#if defined(__AVX2__) && defined(__F16C__)
  __m256 acc0 = _mm256_setzero_ps();
  int k = 0;
  for (; k + 7 < K; k += 8) {
    __m128i h8 = _mm_loadu_si128((const __m128i*)(row + (size_t)k * 2u));
    __m256 w8 = _mm256_cvtph_ps(h8);
    acc0 = llb_cpu_fma256(w8, _mm256_loadu_ps(x + k), acc0);
  }
  float acc = llb_cpu_hsum256(acc0);
  for (; k < K; k++) acc += llb_cpu_f16_to_f32(llb_cpu_rd_u16(row + (size_t)k * 2u)) * x[k];
  return acc;
#else
  float acc = 0.0f;
  for (int k = 0; k < K; k++) acc += llb_cpu_f16_to_f32(llb_cpu_rd_u16(row + (size_t)k * 2u)) * x[k];
  return acc;
#endif
}

static inline float llb_cpu_dot_bf16(const uint8_t* row, const float* x, int K) {
#if defined(__AVX2__)
  __m256 acc0 = _mm256_setzero_ps();
  int k = 0;
  for (; k + 7 < K; k += 8) {
    __m128i b8 = _mm_loadu_si128((const __m128i*)(row + (size_t)k * 2u));
    __m256 w8 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b8), 16));
    acc0 = llb_cpu_fma256(w8, _mm256_loadu_ps(x + k), acc0);
  }
  float acc = llb_cpu_hsum256(acc0);
  for (; k < K; k++) acc += llb_cpu_bf16_to_f32(llb_cpu_rd_u16(row + (size_t)k * 2u)) * x[k];
  return acc;
#else
  float acc = 0.0f;
  for (int k = 0; k < K; k++) acc += llb_cpu_bf16_to_f32(llb_cpu_rd_u16(row + (size_t)k * 2u)) * x[k];
  return acc;
#endif
}

static inline float llb_cpu_dot_q4_0(const uint8_t* row, const float* x, int K) {
  int nb = K >> 5;
  float acc = 0.0f;
#if defined(__AVX2__)
  const __m128i mask4 = _mm_set1_epi8(0x0F);
  const __m256i v8 = _mm256_set1_epi32(8);
  for (int b = 0; b < nb; b++) {
    const uint8_t* B = row + (size_t)b * 18u;
    float d = llb_cpu_f16_to_f32(llb_cpu_rd_u16(B));
    const float* xp = x + (size_t)b * 32u;
    __m256 vs = _mm256_setzero_ps();
    for (int c = 0; c < 16; c += 8) {
      __m128i bytes = _mm_loadl_epi64((const __m128i*)(B + 2 + c));
      __m128i lo_b = _mm_and_si128(bytes, mask4);
      __m128i hi_b = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask4);
      __m256 q0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(lo_b), v8));
      __m256 q1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(hi_b), v8));
      vs = llb_cpu_fma256(q0, _mm256_loadu_ps(xp + c), vs);
      vs = llb_cpu_fma256(q1, _mm256_loadu_ps(xp + 16 + c), vs);
    }
    acc += d * llb_cpu_hsum256(vs);
  }
#else
  for (int b = 0; b < nb; b++) {
    const uint8_t* B = row + (size_t)b * 18u;
    float d = llb_cpu_f16_to_f32(llb_cpu_rd_u16(B));
    const float* xp = x + (size_t)b * 32u;
    float s = 0.0f;
    for (int j = 0; j < 16; j++) {
      uint8_t qb = B[2 + j];
      s += (float)((int)(qb & 15u) - 8) * xp[j];
      s += (float)((int)(qb >> 4) - 8) * xp[16 + j];
    }
    acc += d * s;
  }
#endif
  return acc;
}

static inline float llb_cpu_dot_q8_0(const uint8_t* row, const float* x, int K) {
  int nb = K >> 5;
  float acc = 0.0f;
#if defined(__AVX2__)
  for (int b = 0; b < nb; b++) {
    const uint8_t* B = row + (size_t)b * 34u;
    float d = llb_cpu_f16_to_f32(llb_cpu_rd_u16(B));
    const float* xp = x + (size_t)b * 32u;
    __m256 vs0 = _mm256_setzero_ps();
    __m256 vs1 = _mm256_setzero_ps();
    for (int c = 0; c < 32; c += 16) {
      __m128i b0 = _mm_loadl_epi64((const __m128i*)(B + 2 + c));
      __m128i b1 = _mm_loadl_epi64((const __m128i*)(B + 2 + c + 8));
      vs0 = llb_cpu_fma256(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b0)), _mm256_loadu_ps(xp + c),     vs0);
      vs1 = llb_cpu_fma256(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b1)), _mm256_loadu_ps(xp + c + 8), vs1);
    }
    acc += d * llb_cpu_hsum256(_mm256_add_ps(vs0, vs1));
  }
#elif defined(__ARM_NEON)
  for (int b = 0; b < nb; b++) {
    const uint8_t* B = row + (size_t)b * 34u;
    float d = llb_cpu_f16_to_f32(llb_cpu_rd_u16(B));
    const int8_t* qs = (const int8_t*)(B + 2);
    const float* xp = x + (size_t)b * 32u;
    float32x4_t vs = vdupq_n_f32(0.0f);
    for (int c = 0; c < 32; c += 4) {
      float32x4_t qv = { (float)qs[c], (float)qs[c + 1], (float)qs[c + 2], (float)qs[c + 3] };
      vs = vfmaq_f32(vs, qv, vld1q_f32(xp + c));
    }
    acc += d * vaddvq_f32(vs);
  }
#else
  for (int b = 0; b < nb; b++) {
    const uint8_t* B = row + (size_t)b * 34u;
    float d = llb_cpu_f16_to_f32(llb_cpu_rd_u16(B));
    const int8_t* qs = (const int8_t*)(B + 2);
    const float* xp = x + (size_t)b * 32u;
    float s = 0.0f;
    for (int j = 0; j < 32; j++) s += (float)qs[j] * xp[j];
    acc += d * s;
  }
#endif
  return acc;
}

static inline float llb_cpu_dot_q4_k(const uint8_t* row, const float* x, int K) {
  int nsb = K >> 8;
  float acc = 0.0f;
#if defined(__AVX2__)
  const __m128i mask4 = _mm_set1_epi8(0x0F);
  for (int sb = 0; sb < nsb; sb++) {
    const uint8_t* B = row + (size_t)sb * 144u;
    float d = llb_cpu_f16_to_f32(llb_cpu_rd_u16(B));
    float dmin = llb_cpu_f16_to_f32(llb_cpu_rd_u16(B + 2));
    const float* xp = x + (size_t)sb * 256u;
    for (int g = 0; g < 4; g++) {
      uint32_t sc0, m0s, sc1, m1s;
      llb_cpu_scmin_k4(B + 4, g, &sc0, &m0s, &sc1, &m1s);
      const uint8_t* qp = B + 16 + g * 32;
      const float* x0 = xp + g * 64;
      const float* x1 = x0 + 32;
      __m256 vq0 = _mm256_setzero_ps(), vx0 = _mm256_setzero_ps();
      __m256 vq1 = _mm256_setzero_ps(), vx1 = _mm256_setzero_ps();
      for (int c = 0; c < 32; c += 8) {
        __m128i bytes = _mm_loadl_epi64((const __m128i*)(qp + c));
        __m128i lo_b = _mm_and_si128(bytes, mask4);
        __m128i hi_b = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask4);
        __m256 qf0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo_b));
        __m256 qf1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi_b));
        __m256 xv0 = _mm256_loadu_ps(x0 + c);
        __m256 xv1 = _mm256_loadu_ps(x1 + c);
        vq0 = llb_cpu_fma256(qf0, xv0, vq0);
        vx0 = _mm256_add_ps(vx0, xv0);
        vq1 = llb_cpu_fma256(qf1, xv1, vq1);
        vx1 = _mm256_add_ps(vx1, xv1);
      }
      acc += d * (float)sc0 * llb_cpu_hsum256(vq0) - dmin * (float)m0s * llb_cpu_hsum256(vx0)
           + d * (float)sc1 * llb_cpu_hsum256(vq1) - dmin * (float)m1s * llb_cpu_hsum256(vx1);
    }
  }
#elif defined(__ARM_NEON)
  for (int sb = 0; sb < nsb; sb++) {
    const uint8_t* B = row + (size_t)sb * 144u;
    float d = llb_cpu_f16_to_f32(llb_cpu_rd_u16(B));
    float dmin = llb_cpu_f16_to_f32(llb_cpu_rd_u16(B + 2));
    const float* xp = x + (size_t)sb * 256u;
    for (int g = 0; g < 4; g++) {
      uint32_t sc0, m0s, sc1, m1s;
      llb_cpu_scmin_k4(B + 4, g, &sc0, &m0s, &sc1, &m1s);
      const uint8_t* qp = B + 16 + g * 32;
      const float* x0 = xp + g * 64;
      const float* x1 = x0 + 32;
      float32x4_t vq0 = vdupq_n_f32(0.0f), vx0 = vdupq_n_f32(0.0f);
      float32x4_t vq1 = vdupq_n_f32(0.0f), vx1 = vdupq_n_f32(0.0f);
      for (int c = 0; c < 32; c += 4) {
        float32x4_t q0 = { (float)(qp[c]&15u), (float)(qp[c+1]&15u), (float)(qp[c+2]&15u), (float)(qp[c+3]&15u) };
        float32x4_t q1 = { (float)(qp[c]>>4),  (float)(qp[c+1]>>4),  (float)(qp[c+2]>>4),  (float)(qp[c+3]>>4)  };
        float32x4_t xv0 = vld1q_f32(x0 + c);
        float32x4_t xv1 = vld1q_f32(x1 + c);
        vq0 = vfmaq_f32(vq0, q0, xv0); vx0 = vaddq_f32(vx0, xv0);
        vq1 = vfmaq_f32(vq1, q1, xv1); vx1 = vaddq_f32(vx1, xv1);
      }
      acc += d * (float)sc0 * vaddvq_f32(vq0) - dmin * (float)m0s * vaddvq_f32(vx0)
           + d * (float)sc1 * vaddvq_f32(vq1) - dmin * (float)m1s * vaddvq_f32(vx1);
    }
  }
#else
  for (int sb = 0; sb < nsb; sb++) {
    const uint8_t* B = row + (size_t)sb * 144u;
    float d = llb_cpu_f16_to_f32(llb_cpu_rd_u16(B));
    float dmin = llb_cpu_f16_to_f32(llb_cpu_rd_u16(B + 2));
    const float* xp = x + (size_t)sb * 256u;
    for (int g = 0; g < 4; g++) {
      uint32_t sc0, m0s, sc1, m1s;
      llb_cpu_scmin_k4(B + 4, g, &sc0, &m0s, &sc1, &m1s);
      const uint8_t* qp = B + 16 + g * 32;
      const float* x0 = xp + g * 64;
      const float* x1 = x0 + 32;
      float dq0 = 0.0f, sx0 = 0.0f, dq1 = 0.0f, sx1 = 0.0f;
      for (int l = 0; l < 32; l++) {
        uint8_t qb = qp[l];
        dq0 += (float)(qb & 15u) * x0[l]; sx0 += x0[l];
        dq1 += (float)(qb >> 4)  * x1[l]; sx1 += x1[l];
      }
      acc += d * (float)sc0 * dq0 - dmin * (float)m0s * sx0
           + d * (float)sc1 * dq1 - dmin * (float)m1s * sx1;
    }
  }
#endif
  return acc;
}

static inline float llb_cpu_dot_q5_k(const uint8_t* row, const float* x, int K) {
  int nsb = K >> 8;
  float acc = 0.0f;
  for (int sb = 0; sb < nsb; sb++) {
    const uint8_t* B = row + (size_t)sb * 176u;
    float d = llb_cpu_f16_to_f32(llb_cpu_rd_u16(B));
    float dmin = llb_cpu_f16_to_f32(llb_cpu_rd_u16(B + 2));
    const uint8_t* qh = B + 16;
    const float* xp = x + (size_t)sb * 256u;
    for (int g = 0; g < 4; g++) {
      uint32_t sc0, m0s, sc1, m1s;
      llb_cpu_scmin_k4(B + 4, g, &sc0, &m0s, &sc1, &m1s);
      const uint8_t* qp = B + 48 + g * 32;
      const float* x0 = xp + g * 64;
      const float* x1 = x0 + 32;
      uint32_t j0 = (uint32_t)(2 * g), j1 = j0 + 1u;
      float dq0 = 0.0f, sx0 = 0.0f, dq1 = 0.0f, sx1 = 0.0f;
      for (int l = 0; l < 32; l++) {
        uint8_t qb = qp[l], hb = qh[l];
        uint32_t q0 = (uint32_t)(qb & 15u) | (((uint32_t)(hb >> j0) & 1u) << 4);
        uint32_t q1 = (uint32_t)(qb >> 4)  | (((uint32_t)(hb >> j1) & 1u) << 4);
        dq0 += (float)q0 * x0[l]; sx0 += x0[l];
        dq1 += (float)q1 * x1[l]; sx1 += x1[l];
      }
      acc += d * (float)sc0 * dq0 - dmin * (float)m0s * sx0
           + d * (float)sc1 * dq1 - dmin * (float)m1s * sx1;
    }
  }
  return acc;
}

static inline float llb_cpu_dot_q6_k(const uint8_t* row, const float* x, int K) {
  int nsb = K >> 8;
  float acc = 0.0f;
#if defined(__AVX2__)
  const __m128i mask4 = _mm_set1_epi8(0x0F);
  const __m128i mask2 = _mm_set1_epi8(0x03);
  const __m256i v32 = _mm256_set1_epi32(32);
  for (int sb = 0; sb < nsb; sb++) {
    const uint8_t* B = row + (size_t)sb * 210u;
    float d = llb_cpu_f16_to_f32(llb_cpu_rd_u16(B + 208));
    const int8_t* sc = (const int8_t*)(B + 192);
    const float* xp = x + (size_t)sb * 256u;
    for (int n = 0; n < 2; n++) {
      const uint8_t* ql_base = B + 64 * n;
      const uint8_t* qh_base = B + 128 + 32 * n;
      const int8_t* sc_base = sc + 8 * n;
      const float* xn = xp + 128 * n;
      for (int qd = 0; qd < 4; qd++) {
        const uint8_t* qlp = ql_base + 32 * (qd & 1);
        const float* xq = xn + 32 * qd;
        for (int is = 0; is < 2; is++) {
          float ds = d * (float)sc_base[2 * qd + is];
          __m256 vs = _mm256_setzero_ps();
          for (int c = 0; c < 16; c += 8) {
            int ll = is * 16 + c;
            __m128i qlb = _mm_loadl_epi64((const __m128i*)(qlp + ll));
            __m128i qhb = _mm_loadl_epi64((const __m128i*)(qh_base + ll));
            __m128i lo = (qd >= 2) ? _mm_and_si128(_mm_srli_epi16(qlb, 4), mask4)
                                   : _mm_and_si128(qlb, mask4);
            __m128i hi = _mm_and_si128(_mm_srli_epi16(qhb, 2 * qd), mask2);
            __m256i q6 = _mm256_sub_epi32(
                _mm256_or_si256(_mm256_cvtepu8_epi32(lo), _mm256_slli_epi32(_mm256_cvtepu8_epi32(hi), 4)),
                v32);
            vs = llb_cpu_fma256(_mm256_cvtepi32_ps(q6), _mm256_loadu_ps(xq + ll), vs);
          }
          acc += ds * llb_cpu_hsum256(vs);
        }
      }
    }
  }
#else
  for (int sb = 0; sb < nsb; sb++) {
    const uint8_t* B = row + (size_t)sb * 210u;
    float d = llb_cpu_f16_to_f32(llb_cpu_rd_u16(B + 208));
    const int8_t* sc = (const int8_t*)(B + 192);
    const float* xp = x + (size_t)sb * 256u;
    for (int n = 0; n < 2; n++) {
      const uint8_t* ql_base = B + 64 * n;
      const uint8_t* qh_base = B + 128 + 32 * n;
      const int8_t* sc_base = sc + 8 * n;
      const float* xn = xp + 128 * n;
      for (int qd = 0; qd < 4; qd++) {
        const uint8_t* qlp = ql_base + 32 * (qd & 1);
        const float* xq = xn + 32 * qd;
        for (int is = 0; is < 2; is++) {
          float ds = d * (float)sc_base[2 * qd + is];
          float s = 0.0f;
          for (int c = 0; c < 16; c++) {
            int ll = is * 16 + c;
            uint8_t ql = qlp[ll], qh = qh_base[ll];
            uint32_t lo = (qd >= 2) ? (uint32_t)(ql >> 4) : (uint32_t)(ql & 15u);
            uint32_t hi = ((uint32_t)(qh >> (2 * qd)) & 3u) << 4;
            int q6 = (int)(lo | hi) - 32;
            s += (float)q6 * xq[ll];
          }
          acc += ds * s;
        }
      }
    }
  }
#endif
  return acc;
}

static inline uint64_t llb_cpu_row_bytes(uint32_t ty, int K) {
  int bb = 0, el = 1;
  if (!llb_cg_type_info(ty, &bb, &el) || el <= 0) return 0;
  return ((uint64_t)K / (uint64_t)el) * (uint64_t)bb;
}

static inline float llb_cpu_dot_row(uint32_t ty, const uint8_t* row, const float* x, int K) {
  switch (ty) {
    case LLB_TY_F32:  return llb_cpu_dot_f32(row, x, K);
    case LLB_TY_F16:  return llb_cpu_dot_f16(row, x, K);
    case LLB_TY_BF16: return llb_cpu_dot_bf16(row, x, K);
    case LLB_TY_Q4_0: return llb_cpu_dot_q4_0(row, x, K);
    case LLB_TY_Q8_0: return llb_cpu_dot_q8_0(row, x, K);
    case LLB_TY_Q4_K: return llb_cpu_dot_q4_k(row, x, K);
    case LLB_TY_Q5_K: return llb_cpu_dot_q5_k(row, x, K);
    case LLB_TY_Q6_K: return llb_cpu_dot_q6_k(row, x, K);
    default: return 0.0f;
  }
}

// ---- Tiled Parallel Linear Projection (tiled by LlbScheduleSpec.cpu_tile_n) -
typedef struct {
  const uint8_t* w;
  uint32_t       ty;
  uint64_t       rb;
  const float*   x;
  float*         y;
  int            M, N, K;
} LlbCpuLinearJob;

static void llb_cpu_linear_chunk(void* vctx, int r0, int r1) {
  const LlbCpuLinearJob* j = (const LlbCpuLinearJob*)vctx;
  for (int m = 0; m < j->M; m++) {
    const float* xm = j->x + (size_t)m * (size_t)j->K;
    float* ym = j->y + (size_t)m * (size_t)j->N;
    for (int r = r0; r < r1; r++) {
      ym[r] = llb_cpu_dot_row(j->ty, j->w + (size_t)r * (size_t)j->rb, xm, j->K);
    }
  }
}

#ifdef EE_CPU_TILE_IR_H
typedef struct {
  const uint8_t* w;
  uint32_t       ty;
  uint64_t       rb;
  const void*    xq;
  size_t         xq_stride;
  float*         y;
  int            M, N, K;
} LlbCpuTileLinearJob;

typedef struct {
  const float* x;
  void*        xq;
  size_t       xq_stride;
  uint32_t     ty;
  int          K;
} LlbCpuTileQuantJob;

static void llb_cpu_tile_quant_chunk(void* vctx, int m0, int m1) {
  const LlbCpuTileQuantJob* q = (const LlbCpuTileQuantJob*)vctx;
  for (int m = m0; m < m1; m++) {
    const float* xm = q->x + (size_t)m * (size_t)q->K;
    if (q->ty == LLB_TY_Q8_0) {
      ee_tile_cpu_quantize_q8_0(xm, ((EeTileQ8_0*)q->xq) + (size_t)m * q->xq_stride, q->K);
    } else {
      ee_tile_cpu_quantize_q8_k(xm, ((EeTileQ8K*)q->xq) + (size_t)m * q->xq_stride, q->K);
    }
  }
}

static void llb_cpu_tile_linear_chunk(void* vctx, int r0, int r1) {
  const LlbCpuTileLinearJob* j = (const LlbCpuTileLinearJob*)vctx;
  float acc[EE_CPU_TILE_BM];
  for (int m0 = 0; m0 < j->M; m0 += EE_CPU_TILE_BM) {
    int bm = j->M - m0;
    if (bm > EE_CPU_TILE_BM) bm = EE_CPU_TILE_BM;
    if (j->ty == LLB_TY_Q4_K) {
      const EeTileQ8K* xqb = ((const EeTileQ8K*)j->xq) + (size_t)m0 * j->xq_stride;
      for (int r = r0; r < r1; r++) {
        ee_tile_cpu_q4k_x_q8k_bm(j->w + (size_t)r * (size_t)j->rb, xqb, j->xq_stride, j->K, bm, acc);
        for (int dm = 0; dm < bm; dm++) j->y[(size_t)(m0 + dm) * (size_t)j->N + (size_t)r] = acc[dm];
      }
    } else if (j->ty == LLB_TY_Q6_K) {
      const EeTileQ8K* xqb = ((const EeTileQ8K*)j->xq) + (size_t)m0 * j->xq_stride;
      for (int r = r0; r < r1; r++) {
        ee_tile_cpu_q6k_x_q8k_bm(j->w + (size_t)r * (size_t)j->rb, xqb, j->xq_stride, j->K, bm, acc);
        for (int dm = 0; dm < bm; dm++) j->y[(size_t)(m0 + dm) * (size_t)j->N + (size_t)r] = acc[dm];
      }
    } else if (j->ty == LLB_TY_Q8_0) {
      const EeTileQ8_0* xqb = ((const EeTileQ8_0*)j->xq) + (size_t)m0 * j->xq_stride;
      for (int r = r0; r < r1; r++) {
        ee_tile_cpu_q80_x_q80_bm(j->w + (size_t)r * (size_t)j->rb, xqb, j->xq_stride, j->K, bm, acc);
        for (int dm = 0; dm < bm; dm++) j->y[(size_t)(m0 + dm) * (size_t)j->N + (size_t)r] = acc[dm];
      }
    }
  }
}
#endif

static inline void llb_cpu_linear_raw(LlbCpuRuntime* rt, const uint8_t* w, uint32_t ty,
                                      const float* x, float* y, int M, int N, int K) {
#ifdef EE_CPU_TILE_IR_H
  int q6k_ok = (ty == LLB_TY_Q6_K) && ((K & 255) == 0);
#if defined(__AVX2__) && !defined(__ARM_NEON)
  if (M == 1) q6k_ok = 0; // AVX2 FMA beats M=1 Q6_K scalar unpack; BM=4 wins for M>=2
#endif
  int can_tile = ee_cpu_tile_ir_enabled() && (
      (ty == LLB_TY_Q4_K && ((K & 255) == 0)) || q6k_ok ||
      (ty == LLB_TY_Q8_0 && ((K & 31) == 0)));
  if (can_tile && M > 0 && N > 0 && K > 0) {
    size_t xq_stride = (ty == LLB_TY_Q8_0) ? (size_t)(K >> 5) : (size_t)(K >> 8);
    size_t elem_sz   = (ty == LLB_TY_Q8_0) ? sizeof(EeTileQ8_0) : sizeof(EeTileQ8K);
    if (xq_stride == 0u || (size_t)M > SIZE_MAX / elem_sz / xq_stride) {
      can_tile = 0;
    } else {
      size_t need = (size_t)M * xq_stride * elem_sz;
      if (need > rt->tile_xq_cap) {
        void* nb = realloc(rt->tile_xq_buf, need);
        if (nb) { rt->tile_xq_buf = nb; rt->tile_xq_cap = need; }
        else { can_tile = 0; }
      }
    }
    if (can_tile) {
      LlbCpuTileQuantJob qj = { x, rt->tile_xq_buf, xq_stride, ty, K };
      if (M >= 4) llb_cpu_parallel_for(&rt->pool, M, 2, llb_cpu_tile_quant_chunk, &qj);
      else        llb_cpu_tile_quant_chunk(&qj, 0, M);
      LlbCpuTileLinearJob tj = { w, ty, llb_cpu_row_bytes(ty, K), rt->tile_xq_buf, xq_stride, y, M, N, K };
      int tile_n = rt->sched.cpu_tile_n > 0 ? rt->sched.cpu_tile_n : EE_CPU_TILE_BN;
      if (tile_n < 16) tile_n = 32;
      llb_cpu_parallel_for(&rt->pool, N, tile_n, llb_cpu_tile_linear_chunk, &tj);
      return;
    }
  }
#endif
  LlbCpuLinearJob job = { w, ty, llb_cpu_row_bytes(ty, K), x, y, M, N, K };
  int tile_n = rt->sched.cpu_tile_n > 0 ? rt->sched.cpu_tile_n : 8;
  llb_cpu_parallel_for(&rt->pool, N, tile_n, llb_cpu_linear_chunk, &job);
}

static inline void llb_cpu_linear(LlbCpuRuntime* rt, const LlbCpuTensor* W,
                                  const float* x, float* y, int M, int N, int K) {
  llb_cpu_linear_raw(rt, W->ptr, W->ty, x, y, M, N, K);
}

// ---- Embedding Lookup (All 8 Formats) ---------------------------------------
static inline void llb_cpu_embed_lookup(const LlbCpuTensor* emb, const int32_t* toks,
                                        float* out, int M, int D, int V, float escale) {
  uint32_t fmt = emb->ty;
  uint64_t rb = llb_cpu_row_bytes(fmt, D);
  for (int m = 0; m < M; m++) {
    int32_t tok = toks[m];
    float* dst = out + (size_t)m * (size_t)D;
    if (tok < 0 || tok >= V) {
      memset(dst, 0, (size_t)D * sizeof(float));
      continue;
    }
    const uint8_t* row = emb->ptr + (size_t)tok * (size_t)rb;
    if (fmt == LLB_TY_F32) {
      const float* f = (const float*)row;
      for (int d = 0; d < D; d++) dst[d] = f[d] * escale;
    } else if (fmt == LLB_TY_F16) {
      for (int d = 0; d < D; d++) dst[d] = llb_cpu_f16_to_f32(llb_cpu_rd_u16(row + (size_t)d * 2u)) * escale;
    } else if (fmt == LLB_TY_BF16) {
      for (int d = 0; d < D; d++) dst[d] = llb_cpu_bf16_to_f32(llb_cpu_rd_u16(row + (size_t)d * 2u)) * escale;
    } else if (fmt == LLB_TY_Q4_0) {
      int nb = D >> 5;
      for (int b = 0; b < nb; b++) {
        const uint8_t* B = row + (size_t)b * 18u;
        float dv = llb_cpu_f16_to_f32(llb_cpu_rd_u16(B)) * escale;
        for (int j = 0; j < 16; j++) {
          uint8_t qb = B[2 + j];
          dst[b * 32 + j]      = dv * (float)((int)(qb & 15u) - 8);
          dst[b * 32 + 16 + j] = dv * (float)((int)(qb >> 4) - 8);
        }
      }
    } else if (fmt == LLB_TY_Q8_0) {
      int nb = D >> 5;
      for (int b = 0; b < nb; b++) {
        const uint8_t* B = row + (size_t)b * 34u;
        float dv = llb_cpu_f16_to_f32(llb_cpu_rd_u16(B)) * escale;
        const int8_t* qs = (const int8_t*)(B + 2);
        for (int j = 0; j < 32; j++) dst[b * 32 + j] = dv * (float)qs[j];
      }
    } else if (fmt == LLB_TY_Q4_K) {
      int nsb = D >> 8;
      for (int sb = 0; sb < nsb; sb++) {
        const uint8_t* B = row + (size_t)sb * 144u;
        float dv = llb_cpu_f16_to_f32(llb_cpu_rd_u16(B));
        float dm = llb_cpu_f16_to_f32(llb_cpu_rd_u16(B + 2));
        for (int g = 0; g < 4; g++) {
          uint32_t sc0, m0s, sc1, m1s;
          llb_cpu_scmin_k4(B + 4, g, &sc0, &m0s, &sc1, &m1s);
          const uint8_t* qp = B + 16 + g * 32;
          for (int l = 0; l < 32; l++) {
            uint8_t qb = qp[l];
            dst[sb * 256 + g * 64 + l]      = (dv * (float)sc0 * (float)(qb & 15u) - dm * (float)m0s) * escale;
            dst[sb * 256 + g * 64 + 32 + l] = (dv * (float)sc1 * (float)(qb >> 4)  - dm * (float)m1s) * escale;
          }
        }
      }
    } else if (fmt == LLB_TY_Q5_K) {
      int nsb = D >> 8;
      for (int sb = 0; sb < nsb; sb++) {
        const uint8_t* B = row + (size_t)sb * 176u;
        float dv = llb_cpu_f16_to_f32(llb_cpu_rd_u16(B));
        float dm = llb_cpu_f16_to_f32(llb_cpu_rd_u16(B + 2));
        const uint8_t* qh = B + 16;
        for (int g = 0; g < 4; g++) {
          uint32_t sc0, m0s, sc1, m1s;
          llb_cpu_scmin_k4(B + 4, g, &sc0, &m0s, &sc1, &m1s);
          const uint8_t* qp = B + 48 + g * 32;
          uint32_t j0 = (uint32_t)(2 * g), j1 = j0 + 1u;
          for (int l = 0; l < 32; l++) {
            uint8_t qb = qp[l], hb = qh[l];
            uint32_t q0 = (uint32_t)(qb & 15u) | (((uint32_t)(hb >> j0) & 1u) << 4);
            uint32_t q1 = (uint32_t)(qb >> 4)  | (((uint32_t)(hb >> j1) & 1u) << 4);
            dst[sb * 256 + g * 64 + l]      = (dv * (float)sc0 * (float)q0 - dm * (float)m0s) * escale;
            dst[sb * 256 + g * 64 + 32 + l] = (dv * (float)sc1 * (float)q1 - dm * (float)m1s) * escale;
          }
        }
      }
    } else if (fmt == LLB_TY_Q6_K) {
      int nsb = D >> 8;
      for (int sb = 0; sb < nsb; sb++) {
        const uint8_t* B = row + (size_t)sb * 210u;
        float dv = llb_cpu_f16_to_f32(llb_cpu_rd_u16(B + 208)) * escale;
        const int8_t* sc = (const int8_t*)(B + 192);
        for (int n = 0; n < 2; n++) {
          const uint8_t* ql_base = B + 64 * n;
          const uint8_t* qh_base = B + 128 + 32 * n;
          const int8_t* sc_base = sc + 8 * n;
          for (int qd = 0; qd < 4; qd++) {
            const uint8_t* qlp = ql_base + 32 * (qd & 1);
            for (int l = 0; l < 32; l++) {
              int is = l >> 4;
              uint8_t ql = qlp[l], qh = qh_base[l];
              uint32_t lo = (qd >= 2) ? (uint32_t)(ql >> 4) : (uint32_t)(ql & 15u);
              uint32_t hi = ((uint32_t)(qh >> (2 * qd)) & 3u) << 4;
              int q6 = (int)(lo | hi) - 32;
              dst[sb * 256 + n * 128 + qd * 32 + l] = dv * (float)sc_base[2 * qd + is] * (float)q6;
            }
          }
        }
      }
    }
  }
}

// ---- RMSNorm, QK-Norm + RoPE + KV Write, Attention, MoE Router --------------
static inline void llb_cpu_rmsnorm(const float* x, const float* w, float* y, int M, int D, float eps) {
  for (int m = 0; m < M; m++) {
    const float* xm = x + (size_t)m * (size_t)D;
    float* ym = y + (size_t)m * (size_t)D;
    float ss = 0.0f;
    for (int d = 0; d < D; d++) ss += xm[d] * xm[d];
    float inv = 1.0f / sqrtf(ss / (float)D + eps);
    if (w) {
      for (int d = 0; d < D; d++) ym[d] = xm[d] * inv * w[d];
    } else {
      for (int d = 0; d < D; d++) ym[d] = xm[d] * inv;
    }
  }
}

static inline void llb_cpu_apply_rope_vec(float* v, int head_dim, int pos, int rope_style,
                                          float rope_theta, const float* inv_freq, int inv_freq_n) {
  int half = head_dim >> 1;
  double log_theta = log((double)rope_theta);
  for (int i = 0; i < half; i++) {
    double freq = (inv_freq && i < inv_freq_n)
                      ? (double)inv_freq[i]
                      : exp(-2.0 * (double)i * log_theta / (double)head_dim);
    double ang = (double)pos * freq;
    float c = (float)cos(ang), s = (float)sin(ang);
    if (rope_style == 0) {
      float x0 = v[2 * i], x1 = v[2 * i + 1];
      v[2 * i]     = x0 * c - x1 * s;
      v[2 * i + 1] = x0 * s + x1 * c;
    } else {
      float x0 = v[i], x1 = v[i + half];
      v[i]        = x0 * c - x1 * s;
      v[i + half] = x0 * s + x1 * c;
    }
  }
}

typedef struct {
  const float*    q;
  const uint16_t* kv_k;
  const uint16_t* kv_v;
  const float*    gate;
  float*          out;
  int             M, pos0, H, n_kv, head_dim, swa, kv_cap, is_swa;
  float           scale;
  float           softcap;
} LlbCpuAttnJob;

static void llb_cpu_attn_chunk(void* vctx, int i0, int i1) {
  const LlbCpuAttnJob* j = (const LlbCpuAttnJob*)vctx;
  int grp = j->H / j->n_kv;
  if (grp < 1) grp = 1;
  float scale = (j->scale > 0.0f) ? j->scale : (1.0f / sqrtf((float)j->head_dim));
  float ov[512];
  for (int idx = i0; idx < i1; idx++) {
    int m = idx / j->H;
    int h = idx % j->H;
    int kh = h / grp;
    int pos = j->pos0 + m;
    int k_lo = (j->is_swa && j->swa > 0 && pos + 1 > j->swa) ? (pos + 1 - j->swa) : 0;
    int k_hi = pos + 1;
    const float* qp = j->q + ((size_t)m * (size_t)j->H + (size_t)h) * (size_t)j->head_dim;
    for (int d = 0; d < j->head_dim; d++) ov[d] = 0.0f;
    float mx = -3.4e38f, lsum = 0.0f;
    for (int t = k_lo; t < k_hi; t++) {
      int slot = j->is_swa ? (t % j->kv_cap) : t;
      size_t kvb = ((size_t)slot * (size_t)j->n_kv + (size_t)kh) * (size_t)j->head_dim;
      const uint16_t* kp = j->kv_k + kvb;
      const uint16_t* vp = j->kv_v + kvb;
      float dot = 0.0f;
      for (int d = 0; d < j->head_dim; d++) dot += qp[d] * llb_cpu_f16_to_f32(kp[d]);
      dot *= scale;
      if (j->softcap > 0.0f) dot = j->softcap * llb_cpu_tanh_safe(dot / j->softcap);
      float nm = dot > mx ? dot : mx;
      float al = (lsum > 0.0f) ? expf(mx - nm) : 0.0f;
      float pv = expf(dot - nm);
      for (int d = 0; d < j->head_dim; d++) ov[d] = ov[d] * al + pv * llb_cpu_f16_to_f32(vp[d]);
      lsum = lsum * al + pv;
      mx = nm;
    }
    float inv_l = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;
    size_t flat = ((size_t)m * (size_t)j->H + (size_t)h) * (size_t)j->head_dim;
    float* op = j->out + flat;
    if (j->gate) {
      const float* gp = j->gate + flat;
      for (int d = 0; d < j->head_dim; d++) op[d] = (ov[d] * inv_l) * llb_cpu_sigmoid_safe(gp[d]);
    } else {
      for (int d = 0; d < j->head_dim; d++) op[d] = ov[d] * inv_l;
    }
  }
}

static inline void llb_cpu_moe_router_topk(const float* router_logits, int32_t* out_ids, float* out_wts,
                                           int M, int E, int K_used, int gating_func,
                                           int norm_topk_prob, float weight_scale) {
  float probs[1024];
  uint8_t picked[1024];
  for (int m = 0; m < M; m++) {
    const float* rl = router_logits + (size_t)m * (size_t)E;
    if (gating_func == 1) {
      for (int e = 0; e < E; e++) probs[e] = llb_cpu_sigmoid_safe(rl[e]);
    } else {
      float mx = rl[0];
      for (int e = 1; e < E; e++) if (rl[e] > mx) mx = rl[e];
      float sum = 0.0f;
      for (int e = 0; e < E; e++) { probs[e] = expf(rl[e] - mx); sum += probs[e]; }
      float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
      for (int e = 0; e < E; e++) probs[e] *= inv;
    }
    memset(picked, 0, (size_t)E);
    int32_t* ids = out_ids + (size_t)m * (size_t)K_used;
    float* wts = out_wts + (size_t)m * (size_t)K_used;
    float wsum = 0.0f;
    for (int k = 0; k < K_used; k++) {
      float best_v = -3.4e38f;
      int best_i = -1;
      for (int e = 0; e < E; e++) {
        if (picked[e]) continue;
        float v = probs[e];
        if (best_i < 0 || v > best_v || (v == best_v && e < best_i)) {
          best_v = v;
          best_i = e;
        }
      }
      picked[best_i] = 1;
      ids[k] = best_i;
      wts[k] = best_v;
      wsum += best_v;
    }
    float inv_renorm = 1.0f;
    if (norm_topk_prob) {
      float denom = wsum > 6.103515625e-5f ? wsum : 6.103515625e-5f; // 2^-14 llama.cpp clamp
      inv_renorm = 1.0f / denom;
    }
    for (int k = 0; k < K_used; k++) wts[k] = wts[k] * inv_renorm * weight_scale;
  }
}

// ---- Runtime Init / Free / Reset --------------------------------------------
static inline void llb_cpu_free(LlbCpuRuntime* rt) {
  if (!rt) return;
  llb_cpu_pool_destroy(&rt->pool);
  for (int il = 0; il < rt->meta.hp.n_layer; il++) {
    free(rt->layers[il].kv_k);
    free(rt->layers[il].kv_v);
  }
  free(rt->emb_tmp); free(rt->res); free(rt->x_buf);
  free(rt->q_buf); free(rt->k_buf); free(rt->v_buf); free(rt->gate_buf);
  free(rt->attn_out); free(rt->sub_out);
  free(rt->ffn_g); free(rt->ffn_u); free(rt->ffn_h);
  free(rt->router_logits); free(rt->moe_ids); free(rt->moe_wts);
  free(rt->moe_g); free(rt->moe_u); free(rt->moe_h); free(rt->moe_tmp_d);
  free(rt->shexp_g); free(rt->shexp_u); free(rt->shexp_h); free(rt->shexp_out);
  free(rt->logits); free(rt->tile_xq_buf);
  free(rt->rope_inv_freq); free(rt->ple_inp); free(rt->ple_tok_buf);
  free(rt->ple_gate); free(rt->ple_out);
  if (rt->map_base && rt->map_base != MAP_FAILED) {
    munmap((void*)rt->map_base, rt->map_size);
  }
  llb_cg_free(&rt->meta);
  memset(rt, 0, sizeof *rt);
}

static inline void llb_cpu_detect_device_name(char* out, size_t cap, const char* backend_name) {
  const char* isa = "portable-c11";
#if defined(__AVX512VNNI__) && defined(__AVX512BW__)
  isa = "x86_64-avx512-vnni";
#elif defined(__AVX2__) && defined(__FMA__)
  isa = "x86_64-avx2-fma";
#elif defined(__AVX2__)
  isa = "x86_64-avx2";
#elif defined(__ARM_NEON) && defined(__ARM_FEATURE_DOTPROD)
  isa = "aarch64-neon-sdot";
#elif defined(__ARM_NEON)
  isa = "aarch64-neon";
#elif defined(__riscv_vector)
  isa = "riscv64-rvv1.0";
#endif
  char cpu_model[96] = {0};
#if defined(__APPLE__)
  size_t mlen = sizeof(cpu_model) - 1u;
  if (sysctlbyname("machdep.cpu.brand_string", cpu_model, &mlen, NULL, 0) == 0) {
    cpu_model[sizeof(cpu_model) - 1u] = 0;
  } else {
    cpu_model[0] = 0;
  }
#else
  FILE* f = fopen("/proc/cpuinfo", "r");
  if (f) {
    char ln[256];
    while (fgets(ln, sizeof ln, f)) {
      if (strncmp(ln, "model name", 10) == 0) {
        const char* c = strchr(ln, ':');
        if (c) {
          c++;
          while (*c == ' ' || *c == '\t') c++;
          size_t n = strcspn(c, "\r\n");
          if (n >= sizeof cpu_model) n = sizeof(cpu_model) - 1;
          memcpy(cpu_model, c, n);
          cpu_model[n] = 0;
          break;
        }
      }
    }
    fclose(f);
  }
#endif
  if (cpu_model[0]) {
    snprintf(out, cap, "%s (%s/%s)", cpu_model, backend_name ? backend_name : "cpu", isa);
  } else {
    snprintf(out, cap, "cpu (%s/%s)", backend_name ? backend_name : "cpu", isa);
  }
}

static inline int llb_cpu_bind_1d(LlbCpuRuntime* rt, const char* nm, LlbCpuTensor* dst,
                                  uint64_t len, int optional, char* err, size_t cap) {
  const LlbCgTensor* t = llb_cg_find(&rt->meta, nm);
  if (!t) {
    if (optional) { memset(dst, 0, sizeof *dst); return 0; }
    snprintf(err, cap, "missing tensor: %s", nm); return -1;
  }
  int shape_ok = (t->nd == 1 && t->ne[0] == len) || (t->nd == 2 && t->ne[0] == len && t->ne[1] == 1);
  if (t->ty != LLB_TY_F32 || !shape_ok) {
    snprintf(err, cap, "invalid 1D F32 tensor %s (ty=%u nd=%u ne0=%llu expected %llu)",
             nm, t->ty, t->nd, (unsigned long long)t->ne[0], (unsigned long long)len);
    return -1;
  }
  dst->ptr = rt->map_base + t->abs_off;
  dst->ty = t->ty; dst->bytes = t->bytes; dst->exp_stride = 0;
  return 0;
}

static inline int llb_cpu_bind_2d(LlbCpuRuntime* rt, const char* nm, LlbCpuTensor* dst,
                                  uint64_t k_exp, uint64_t n_exp, int optional, char* err, size_t cap) {
  const LlbCgTensor* t = llb_cg_find(&rt->meta, nm);
  if (!t) {
    if (optional) { memset(dst, 0, sizeof *dst); return 0; }
    snprintf(err, cap, "missing tensor: %s", nm); return -1;
  }
  if (!llb_cpu_is_weight_ty(t->ty)) {
    snprintf(err, cap, "unsupported weight dtype ty=%u on %s", t->ty, nm); return -1;
  }
  if (t->nd != 2 || t->ne[0] != k_exp || t->ne[1] != n_exp) {
    snprintf(err, cap, "shape mismatch on %s (got [%llu,%llu] expected [%llu,%llu])",
             nm, (unsigned long long)t->ne[0], (unsigned long long)t->ne[1],
             (unsigned long long)k_exp, (unsigned long long)n_exp);
    return -1;
  }
  if (!llb_cpu_check_k_align(t->ty, t->ne[0])) {
    snprintf(err, cap, "unaligned K=%llu for quant ty=%u on %s",
             (unsigned long long)t->ne[0], t->ty, nm);
    return -1;
  }
  dst->ptr = rt->map_base + t->abs_off;
  dst->ty = t->ty; dst->bytes = t->bytes; dst->exp_stride = 0;
  return 0;
}

static inline int llb_cpu_bind_3d_exp(LlbCpuRuntime* rt, const char* nm, LlbCpuTensor* dst,
                                      uint64_t k_exp, uint64_t n_exp, uint64_t e_exp,
                                      char* err, size_t cap) {
  const LlbCgTensor* t = llb_cg_find(&rt->meta, nm);
  if (!t) { snprintf(err, cap, "missing MoE tensor: %s", nm); return -1; }
  if (!llb_cpu_is_weight_ty(t->ty)) {
    snprintf(err, cap, "unsupported MoE weight dtype ty=%u on %s", t->ty, nm); return -1;
  }
  if (!llb_cpu_check_k_align(t->ty, t->ne[0])) {
    snprintf(err, cap, "unaligned K=%llu for MoE quant ty=%u on %s",
             (unsigned long long)t->ne[0], t->ty, nm);
    return -1;
  }
  uint64_t stride = llb_cg_expert_stride(t, k_exp, n_exp, e_exp);
  if (stride == 0) {
    snprintf(err, cap, "invalid 3D MoE tensor %s (nd=%u [%llu,%llu,%llu] expected [%llu,%llu,%llu])",
             nm, t->nd, (unsigned long long)t->ne[0], (unsigned long long)t->ne[1],
             (unsigned long long)t->ne[2], (unsigned long long)k_exp, (unsigned long long)n_exp,
             (unsigned long long)e_exp);
    return -1;
  }
  dst->ptr = rt->map_base + t->abs_off;
  dst->ty = t->ty; dst->bytes = t->bytes; dst->exp_stride = stride;
  return 0;
}

static inline int llb_cpu_init(LlbCpuRuntime* rt, const LlbCpuArchSpec* spec,
                               const LlbScheduleSpec* sched, const char* gguf_path,
                               int ctx_cap, int req_threads, char* err, size_t err_cap) {
  memset(rt, 0, sizeof *rt);
  rt->spec = *spec;
  rt->sched = sched ? *sched : (LlbScheduleSpec)LLB_SCHEDULE_DEFAULT;
  llb_cpu_detect_device_name(rt->device_name, sizeof rt->device_name, spec->backend_name);

  if (llb_cg_open(&rt->meta, gguf_path, err, err_cap) != 0) return -1;
  if (spec->post_norm_eps > 0.0f) rt->meta.hp.post_norm_eps = spec->post_norm_eps;
  const LlbCgHParams* hp = &rt->meta.hp;

  // Fail-closed unsupported topology checks
  int gguf_has_moe_tensors = 0;
  for (size_t i = 0; i < rt->meta.n_tensors; i++) {
    const char* tn = rt->meta.tensors[i].name;
    if (strstr(tn, "ssm_") || strstr(tn, "shortconv") || strstr(tn, "conv1d") ||
        (strstr(tn, "rope_freqs") && strcmp(tn, "rope_freqs.weight") != 0) ||
        strstr(tn, "exp_probs_b") || strstr(tn, "ffn_gate_up_exps")) {
      snprintf(err, err_cap, "unsupported tensor in CPU arch runtime: %s", tn); return -1;
    }
    if (strstr(tn, "ffn_gate_inp.bias") || strstr(tn, "_exps.bias") || strstr(tn, "_shexp.bias")) {
      snprintf(err, err_cap, "unsupported MoE bias tensor: %s", tn); return -1;
    }
    if (strstr(tn, "_exps") || strstr(tn, "ffn_gate_inp")) gguf_has_moe_tensors = 1;
  }
  int gguf_is_moe = (hp->n_experts > 0 || hp->n_experts_used > 0 || gguf_has_moe_tensors);
  int spec_is_moe = (spec->n_experts > 0);
  if (gguf_is_moe && !spec_is_moe) {
    snprintf(err, err_cap, "unsupported MoE model in dense CPU binary (experts=%d/%d)", hp->n_experts_used, hp->n_experts);
    return -1;
  }
  if (!gguf_is_moe && spec_is_moe) {
    snprintf(err, err_cap, "MoE CPU binary (spec.n_experts=%d) cannot load dense GGUF", spec->n_experts);
    return -1;
  }
  if (hp->head_dim <= 0 || hp->head_dim > 512 || (hp->head_dim & 31) != 0) {
    snprintf(err, err_cap, "unsupported head_dim=%d (supported: 32..512, mult 32)", hp->head_dim); return -1;
  }
  if (hp->value_head_dim != hp->head_dim) {
    snprintf(err, err_cap, "unsupported value_head_dim=%d != head_dim=%d", hp->value_head_dim, hp->head_dim); return -1;
  }
  if (hp->rope_dim != hp->head_dim && spec->rope_style != 2) {
    snprintf(err, err_cap, "unsupported partial RoPE (%d != %d)", hp->rope_dim, hp->head_dim); return -1;
  }
  if (hp->has_rope_scaling) { snprintf(err, err_cap, "unsupported RoPE scaling"); return -1; }
  if (hp->unsupported_moe_gating_func) {
    snprintf(err, err_cap, "unsupported MoE expert_gating_func=%d", hp->unsupported_moe_gating_func); return -1;
  }
  if (hp->expert_group_count > 1) {
    snprintf(err, err_cap, "unsupported MoE expert_group_count=%d", hp->expert_group_count); return -1;
  }
  if (hp->n_deepstack_layers > 0) {
    snprintf(err, err_cap, "unsupported n_deepstack_layers=%d", hp->n_deepstack_layers); return -1;
  }
  if (hp->n_head <= 0 || hp->n_head_kv <= 0 || (hp->n_head % hp->n_head_kv) != 0) {
    snprintf(err, err_cap, "invalid GQA heads H=%d n_kv=%d", hp->n_head, hp->n_head_kv); return -1;
  }
  if (hp->n_embd <= 0 || (hp->n_embd & 31) != 0) {
    snprintf(err, err_cap, "unsupported D=%d (must be positive mult 32)", hp->n_embd); return -1;
  }

  // Resolve MoE params (prefer GGUF metadata when present, else recipe)
  rt->n_experts = hp->n_experts > 0 ? hp->n_experts : spec->n_experts;
  rt->n_experts_used = hp->n_experts_used > 0 ? hp->n_experts_used : spec->n_experts_used;
  rt->expert_ffn_dim = hp->expert_ffn_dim > 0 ? hp->expert_ffn_dim : spec->expert_ffn_dim;
  rt->shared_expert_ffn_dim = hp->shared_expert_ffn_dim > 0 ? hp->shared_expert_ffn_dim : spec->shared_expert_ffn_dim;
  rt->moe_gating_func = hp->has_moe_gating_func ? hp->moe_gating_func : spec->moe_gating_func;
  rt->expert_weights_scale = (hp->has_expert_weights_scale && hp->expert_weights_scale > 0.0f)
                                 ? hp->expert_weights_scale
                                 : (spec->expert_weights_scale > 0.0f ? spec->expert_weights_scale : 1.0f);

  if (rt->n_experts > 0) {
    if (rt->n_experts > 1024 || rt->n_experts_used <= 0 || rt->n_experts_used > rt->n_experts) {
      snprintf(err, err_cap, "invalid MoE experts=%d used=%d", rt->n_experts, rt->n_experts_used); return -1;
    }
    if (rt->expert_ffn_dim <= 0) {
      const LlbCgTensor* ge0 = llb_cg_find(&rt->meta, "blk.0.ffn_gate_exps.weight");
      if (ge0 && ge0->nd == 3) rt->expert_ffn_dim = (int)ge0->ne[1];
      else if (hp->n_ff > 0) rt->expert_ffn_dim = hp->n_ff;
    }
    if (rt->expert_ffn_dim <= 0 || (rt->expert_ffn_dim & 31) != 0) {
      snprintf(err, err_cap, "invalid expert_ffn_dim=%d", rt->expert_ffn_dim); return -1;
    }
    if (rt->shared_expert_ffn_dim == 0) {
      const LlbCgTensor* se0 = llb_cg_find(&rt->meta, "blk.0.ffn_gate_shexp.weight");
      if (se0 && se0->nd == 2) rt->shared_expert_ffn_dim = (int)se0->ne[1];
    }
  } else {
    if (hp->n_ff <= 0 || (hp->n_ff & 31) != 0) {
      snprintf(err, err_cap, "unsupported FF=%d (must be positive mult 32)", hp->n_ff); return -1;
    }
  }

  // mmap GGUF read-only for zero-copy weight access
  struct stat st;
  if (fstat(rt->meta.fds[0], &st) != 0 || st.st_size <= 0) {
    snprintf(err, err_cap, "fstat GGUF failed"); return -1;
  }
  rt->map_size = (size_t)st.st_size;
  void* mp = mmap(NULL, rt->map_size, PROT_READ, MAP_PRIVATE, rt->meta.fds[0], 0);
  if (mp == MAP_FAILED) {
    snprintf(err, err_cap, "mmap(%zu) failed: %s", rt->map_size, strerror(errno)); return -1;
  }
  rt->map_base = (const uint8_t*)mp;

  uint64_t D_u = (uint64_t)hp->n_embd;
  uint64_t V_u = (uint64_t)hp->n_vocab;

  if (llb_cpu_bind_2d(rt, "token_embd.weight", &rt->tok_embd, D_u, V_u, 0, err, err_cap) != 0) return -1;
  if (llb_cpu_bind_1d(rt, "output_norm.weight", &rt->output_norm, D_u, 0, err, err_cap) != 0) return -1;
  if (llb_cg_find(&rt->meta, "output.weight")) {
    if (llb_cpu_bind_2d(rt, "output.weight", &rt->output, D_u, V_u, 0, err, err_cap) != 0) return -1;
  } else if (spec->tied_embeddings) {
    rt->output = rt->tok_embd;
  } else {
    snprintf(err, err_cap, "missing output.weight (and tied_embeddings=0)"); return -1;
  }

  // Optional top-level proportional RoPE frequency divisor table (`rope_freqs.weight`, Gemma-4)
  {
    const LlbCgTensor* trf = llb_cg_find(&rt->meta, "rope_freqs.weight");
    if (trf && trf->ne[0] > 0u && trf->ty == LLB_TY_F32) {
      int nf = (int)trf->ne[0];
      rt->rope_inv_freq = (float*)malloc((size_t)nf * sizeof(float));
      if (!rt->rope_inv_freq) { snprintf(err, err_cap, "oom rope_inv_freq"); return -1; }
      const float* rf = (const float*)(rt->map_base + trf->abs_off);
      double theta = (hp->rope_theta > 0.0f) ? (double)hp->rope_theta : 1000000.0;
      double rdim_rf = 2.0 * (double)nf;
      for (int p = 0; p < nf; p++) {
        float div = rf[p];
        rt->rope_inv_freq[p] = (div >= 1e20f || !isfinite(div) || div <= 0.0f)
                                   ? 0.0f
                                   : (float)(pow(theta, -2.0 * (double)p / rdim_rf) / (double)div);
      }
      rt->rope_inv_freq_n = nf;
    }
  }

  // Optional Gemma-4 VRAM Per-Layer Embeddings (PLE)
  if (llb_cg_find(&rt->meta, "per_layer_model_proj.weight") &&
      llb_cg_find(&rt->meta, "per_layer_token_embd.weight")) {
    const LlbCgTensor* tpn = llb_cg_find(&rt->meta, "per_layer_proj_norm.weight");
    const LlbCgTensor* tpe = llb_cg_find(&rt->meta, "per_layer_token_embd.weight");
    int pdim = (hp->ple_dim > 0) ? hp->ple_dim
             : (tpn ? (int)tpn->ne[0] : (hp->n_layer > 0 ? (int)(tpe->ne[0] / (uint64_t)hp->n_layer) : 256));
    uint64_t nlp = (uint64_t)hp->n_layer * (uint64_t)pdim;
    if (llb_cpu_bind_2d(rt, "per_layer_model_proj.weight", &rt->ple_model_proj, D_u, nlp, 0, err, err_cap) != 0) return -1;
    if (llb_cpu_bind_2d(rt, "per_layer_token_embd.weight", &rt->ple_tok_embd, nlp, V_u, 0, err, err_cap) != 0) return -1;
    if (llb_cpu_bind_1d(rt, "per_layer_proj_norm.weight", &rt->ple_proj_norm, (uint64_t)pdim, 1, err, err_cap) != 0) return -1;
    rt->has_ple_vram = 1;
    rt->ple_dim = pdim;
  }

  int skip_kv = (ctx_cap < 0);
  int req_ctx = (ctx_cap == -1) ? 4096 : (ctx_cap < -1 ? -ctx_cap : ctx_cap);
  rt->ctx_cap = req_ctx > 0 ? req_ctx : 4096;
  if (hp->n_ctx > 0 && rt->ctx_cap > hp->n_ctx) rt->ctx_cap = hp->n_ctx;

  int last_swa = -1, last_glob = -1;
  rt->max_hd = 0; rt->max_nq = 0; rt->max_nkv = 0;
  for (int il = 0; il < hp->n_layer; il++) {
    char nm[128];
    LlbCpuLayer* L = &rt->layers[il];
    L->is_swa = (hp->sliding_window > 0) ? (hp->has_swa_pattern ? (int)hp->is_swa[il] : 1) : 0;
    L->use_rope = (spec->rope_style == 2) ? 0 : (spec->rope_swa_only ? L->is_swa : 1);
    L->kv_donor_layer = -1;

    snprintf(nm, sizeof nm, "blk.%d.attn_q_norm.weight", il);
    const LlbCgTensor* t_qn = llb_cg_find(&rt->meta, nm);
    snprintf(nm, sizeof nm, "blk.%d.attn_k.weight", il);
    const LlbCgTensor* t_ak = llb_cg_find(&rt->meta, nm);
    snprintf(nm, sizeof nm, "blk.%d.attn_v.weight", il);
    const LlbCgTensor* t_av = llb_cg_find(&rt->meta, nm);

    int l_hd = (t_qn && t_qn->ne[0] > 0) ? (int)t_qn->ne[0]
             : ((L->is_swa && hp->hd_swa > 0) ? hp->hd_swa : hp->head_dim);
    int l_nkv = (t_ak && t_ak->nd == 2 && l_hd > 0 && (t_ak->ne[1] % (uint64_t)l_hd) == 0u)
                    ? (int)(t_ak->ne[1] / (uint64_t)l_hd)
                    : (hp->n_head_kv_per_layer[il] > 0 ? hp->n_head_kv_per_layer[il] : hp->n_head_kv);
    if (!t_ak) {
      int donor = L->is_swa ? last_swa : last_glob;
      if (donor < 0) { snprintf(err, err_cap, "missing blk.%d.attn_k.weight with no KV donor", il); return -1; }
      L->kv_donor_layer = donor;
      l_hd = rt->layers[donor].head_dim;
      l_nkv = rt->layers[donor].n_head_kv;
    } else {
      if (L->is_swa) last_swa = il; else last_glob = il;
    }
    if (l_hd <= 0 || l_hd > 512 || (l_hd & 31) != 0) {
      snprintf(err, err_cap, "unsupported layer %d head_dim=%d (max 512, mult 32)", il, l_hd); return -1;
    }
    if (l_nkv <= 0 || (hp->n_head % l_nkv) != 0) {
      snprintf(err, err_cap, "invalid layer %d GQA H=%d n_kv=%d", il, hp->n_head, l_nkv); return -1;
    }
    L->head_dim = l_hd;
    L->n_head_kv = l_nkv;
    L->k_eq_v = (L->kv_donor_layer < 0 && !t_av) ? 1 : 0;

    uint64_t NQ_u = (uint64_t)hp->n_head * (uint64_t)l_hd;
    uint64_t NKV_u = (uint64_t)l_nkv * (uint64_t)l_hd;
    if (l_hd > rt->max_hd) rt->max_hd = l_hd;
    if ((int)NQ_u > rt->max_nq) rt->max_nq = (int)NQ_u;
    if ((int)NKV_u > rt->max_nkv) rt->max_nkv = (int)NKV_u;

    snprintf(nm, sizeof nm, "blk.%d.attn_norm.weight", il);   if (llb_cpu_bind_1d(rt, nm, &L->attn_norm, D_u, 0, err, err_cap) != 0) return -1;
    snprintf(nm, sizeof nm, "blk.%d.attn_q.weight", il);      if (llb_cpu_bind_2d(rt, nm, &L->wq, D_u, NQ_u, 0, err, err_cap) != 0) return -1;
    if (L->kv_donor_layer < 0) {
      snprintf(nm, sizeof nm, "blk.%d.attn_k.weight", il);    if (llb_cpu_bind_2d(rt, nm, &L->wk, D_u, NKV_u, 0, err, err_cap) != 0) return -1;
      if (!L->k_eq_v) {
        snprintf(nm, sizeof nm, "blk.%d.attn_v.weight", il);  if (llb_cpu_bind_2d(rt, nm, &L->wv, D_u, NKV_u, 0, err, err_cap) != 0) return -1;
      }
    }
    snprintf(nm, sizeof nm, "blk.%d.attn_output.weight", il); if (llb_cpu_bind_2d(rt, nm, &L->wo, NQ_u, D_u, 0, err, err_cap) != 0) return -1;
    snprintf(nm, sizeof nm, "blk.%d.ffn_norm.weight", il);    if (llb_cpu_bind_1d(rt, nm, &L->ffn_norm, D_u, 0, err, err_cap) != 0) return -1;
    snprintf(nm, sizeof nm, "blk.%d.layer_output_scale.weight", il);
    if (llb_cpu_bind_1d(rt, nm, &L->layer_output_scale, 1u, 1, err, err_cap) != 0) return -1;

    int is_post3 = (L->layer_output_scale.ptr != NULL);
    L->v_unweighted_norm = (is_post3 || L->k_eq_v) ? 1 : 0;
    L->attn_scale = (hp->attn_scale > 0.0f) ? hp->attn_scale
                  : ((is_post3 && spec->qk_norm) ? 1.0f : (1.0f / sqrtf((float)l_hd)));
    L->use_top_rope_freqs = (rt->rope_inv_freq != NULL && (!L->is_swa || rt->rope_inv_freq_n * 2 == l_hd)) ? 1 : 0;

    if (spec->sandwich_norm) {
      snprintf(nm, sizeof nm, "blk.%d.post_attention_norm.weight", il); if (llb_cpu_bind_1d(rt, nm, &L->attn_post_norm, D_u, 0, err, err_cap) != 0) return -1;
      snprintf(nm, sizeof nm, "blk.%d.post_ffw_norm.weight", il);       if (llb_cpu_bind_1d(rt, nm, &L->ffn_post_norm, D_u, 0, err, err_cap) != 0) return -1;
    }
    if (spec->qkv_bias) {
      snprintf(nm, sizeof nm, "blk.%d.attn_q.bias", il); if (llb_cpu_bind_1d(rt, nm, &L->bq, NQ_u, 1, err, err_cap) != 0) return -1;
      snprintf(nm, sizeof nm, "blk.%d.attn_k.bias", il); if (llb_cpu_bind_1d(rt, nm, &L->bk, NKV_u, 1, err, err_cap) != 0) return -1;
      snprintf(nm, sizeof nm, "blk.%d.attn_v.bias", il); if (llb_cpu_bind_1d(rt, nm, &L->bv, NKV_u, 1, err, err_cap) != 0) return -1;
    }
    if (spec->qk_norm) {
      snprintf(nm, sizeof nm, "blk.%d.attn_q_norm.weight", il); if (llb_cpu_bind_1d(rt, nm, &L->attn_q_norm, (uint64_t)l_hd, 0, err, err_cap) != 0) return -1;
      if (L->kv_donor_layer < 0) {
        snprintf(nm, sizeof nm, "blk.%d.attn_k_norm.weight", il); if (llb_cpu_bind_1d(rt, nm, &L->attn_k_norm, (uint64_t)l_hd, 0, err, err_cap) != 0) return -1;
      }
    }
    if (spec->attn_out_gate) {
      snprintf(nm, sizeof nm, "blk.%d.attn_gate.weight", il); if (llb_cpu_bind_2d(rt, nm, &L->wgate, D_u, NQ_u, 0, err, err_cap) != 0) return -1;
    }
    if (rt->has_ple_vram) {
      snprintf(nm, sizeof nm, "blk.%d.inp_gate.weight", il);
      if (llb_cg_find(&rt->meta, nm)) {
        uint64_t P_u = (uint64_t)rt->ple_dim;
        L->has_ple = 1;
        if (llb_cpu_bind_2d(rt, nm, &L->ple_inp_gate, D_u, P_u, 0, err, err_cap) != 0) return -1;
        snprintf(nm, sizeof nm, "blk.%d.proj.weight", il);      if (llb_cpu_bind_2d(rt, nm, &L->ple_proj, P_u, D_u, 0, err, err_cap) != 0) return -1;
        snprintf(nm, sizeof nm, "blk.%d.post_norm.weight", il); if (llb_cpu_bind_1d(rt, nm, &L->ple_post_norm, D_u, 0, err, err_cap) != 0) return -1;
      }
    }

    if (rt->n_experts > 0) {
      L->is_moe = 1;
      uint64_t E_u = (uint64_t)rt->n_experts;
      uint64_t EF_u = (uint64_t)rt->expert_ffn_dim;
      snprintf(nm, sizeof nm, "blk.%d.ffn_gate_inp.weight", il);  if (llb_cpu_bind_2d(rt, nm, &L->ffn_gate_inp, D_u, E_u, 0, err, err_cap) != 0) return -1;
      snprintf(nm, sizeof nm, "blk.%d.ffn_gate_exps.weight", il); if (llb_cpu_bind_3d_exp(rt, nm, &L->ffn_gate_exps, D_u, EF_u, E_u, err, err_cap) != 0) return -1;
      snprintf(nm, sizeof nm, "blk.%d.ffn_up_exps.weight", il);   if (llb_cpu_bind_3d_exp(rt, nm, &L->ffn_up_exps,   D_u, EF_u, E_u, err, err_cap) != 0) return -1;
      snprintf(nm, sizeof nm, "blk.%d.ffn_down_exps.weight", il); if (llb_cpu_bind_3d_exp(rt, nm, &L->ffn_down_exps, EF_u, D_u, E_u, err, err_cap) != 0) return -1;
      if (rt->shared_expert_ffn_dim > 0) {
        uint64_t SF_u = (uint64_t)rt->shared_expert_ffn_dim;
        L->has_shexp = 1;
        snprintf(nm, sizeof nm, "blk.%d.ffn_gate_shexp.weight", il); if (llb_cpu_bind_2d(rt, nm, &L->shexp_gate, D_u, SF_u, 0, err, err_cap) != 0) return -1;
        snprintf(nm, sizeof nm, "blk.%d.ffn_up_shexp.weight", il);   if (llb_cpu_bind_2d(rt, nm, &L->shexp_up,   D_u, SF_u, 0, err, err_cap) != 0) return -1;
        snprintf(nm, sizeof nm, "blk.%d.ffn_down_shexp.weight", il); if (llb_cpu_bind_2d(rt, nm, &L->shexp_down, SF_u, D_u, 0, err, err_cap) != 0) return -1;
        snprintf(nm, sizeof nm, "blk.%d.ffn_gate_inp_shexp.weight", il);
        if (llb_cpu_bind_1d(rt, nm, &L->shexp_gate_inp, D_u, !spec->shared_expert_gate, err, err_cap) != 0) return -1;
      }
    } else {
      uint64_t FF_u = (uint64_t)hp->n_ff;
      snprintf(nm, sizeof nm, "blk.%d.ffn_gate.weight", il); if (llb_cpu_bind_2d(rt, nm, &L->ffn_gate, D_u, FF_u, 0, err, err_cap) != 0) return -1;
      snprintf(nm, sizeof nm, "blk.%d.ffn_up.weight", il);   if (llb_cpu_bind_2d(rt, nm, &L->ffn_up,   D_u, FF_u, 0, err, err_cap) != 0) return -1;
      snprintf(nm, sizeof nm, "blk.%d.ffn_down.weight", il); if (llb_cpu_bind_2d(rt, nm, &L->ffn_down, FF_u, D_u, 0, err, err_cap) != 0) return -1;
    }

    if (!skip_kv && L->kv_donor_layer < 0) {
      int swa_cap = L->is_swa ? llb_cpu_next_pow2(hp->sliding_window + LLB_CPU_M_MAX) : rt->ctx_cap;
      L->kv_cap = (L->is_swa && swa_cap < rt->ctx_cap) ? swa_cap : rt->ctx_cap;
      size_t kv_el = (size_t)L->kv_cap * (size_t)l_nkv * (size_t)l_hd;
      L->kv_k = (uint16_t*)calloc(kv_el, sizeof(uint16_t));
      L->kv_v = (uint16_t*)calloc(kv_el, sizeof(uint16_t));
      if (!L->kv_k || !L->kv_v) { snprintf(err, err_cap, "oom kv cache"); return -1; }
    }
  }

  size_t D = (size_t)hp->n_embd, V = (size_t)hp->n_vocab;
  size_t NQ = (size_t)(rt->max_nq > 0 ? rt->max_nq : hp->n_head * hp->head_dim);
  size_t NKV = (size_t)(rt->max_nkv > 0 ? rt->max_nkv : hp->n_head_kv * hp->head_dim);
  size_t FF = (size_t)(hp->n_ff > 0 ? hp->n_ff : rt->expert_ffn_dim);
  #define CPU_CALLOC(ptr, cnt, sz) do { (ptr) = calloc((cnt) ? (cnt) : 1, (sz)); if (!(ptr)) { snprintf(err, err_cap, "oom scratch"); return -1; } } while (0)
  CPU_CALLOC(rt->emb_tmp,  LLB_CPU_M_MAX * D,   sizeof(float));
  CPU_CALLOC(rt->res,      LLB_CPU_M_MAX * D,   sizeof(float));
  CPU_CALLOC(rt->x_buf,    LLB_CPU_M_MAX * D,   sizeof(float));
  CPU_CALLOC(rt->q_buf,    LLB_CPU_M_MAX * NQ,  sizeof(float));
  CPU_CALLOC(rt->k_buf,    LLB_CPU_M_MAX * NKV, sizeof(float));
  CPU_CALLOC(rt->v_buf,    LLB_CPU_M_MAX * NKV, sizeof(float));
  CPU_CALLOC(rt->gate_buf, spec->attn_out_gate ? (LLB_CPU_M_MAX * NQ) : 1, sizeof(float));
  CPU_CALLOC(rt->attn_out, LLB_CPU_M_MAX * NQ,  sizeof(float));
  CPU_CALLOC(rt->sub_out,  LLB_CPU_M_MAX * D,   sizeof(float));
  if (rt->has_ple_vram) {
    size_t nL_P = (size_t)hp->n_layer * (size_t)rt->ple_dim;
    CPU_CALLOC(rt->ple_inp,     LLB_CPU_M_MAX * nL_P,           sizeof(float));
    CPU_CALLOC(rt->ple_tok_buf, LLB_CPU_M_MAX * nL_P,           sizeof(float));
    CPU_CALLOC(rt->ple_gate,    LLB_CPU_M_MAX * (size_t)rt->ple_dim, sizeof(float));
    CPU_CALLOC(rt->ple_out,     LLB_CPU_M_MAX * D,              sizeof(float));
  }
  if (rt->n_experts > 0) {
    size_t E = (size_t)rt->n_experts, KU = (size_t)rt->n_experts_used, EF = (size_t)rt->expert_ffn_dim;
    CPU_CALLOC(rt->router_logits, LLB_CPU_M_MAX * E,  sizeof(float));
    CPU_CALLOC(rt->moe_ids,       LLB_CPU_M_MAX * KU, sizeof(int32_t));
    CPU_CALLOC(rt->moe_wts,       LLB_CPU_M_MAX * KU, sizeof(float));
    CPU_CALLOC(rt->moe_g,         EF,                 sizeof(float));
    CPU_CALLOC(rt->moe_u,         EF,                 sizeof(float));
    CPU_CALLOC(rt->moe_h,         EF,                 sizeof(float));
    CPU_CALLOC(rt->moe_tmp_d,     D,                  sizeof(float));
    if (rt->shared_expert_ffn_dim > 0) {
      size_t SF = (size_t)rt->shared_expert_ffn_dim;
      CPU_CALLOC(rt->shexp_g,   LLB_CPU_M_MAX * SF, sizeof(float));
      CPU_CALLOC(rt->shexp_u,   LLB_CPU_M_MAX * SF, sizeof(float));
      CPU_CALLOC(rt->shexp_h,   LLB_CPU_M_MAX * SF, sizeof(float));
      CPU_CALLOC(rt->shexp_out, LLB_CPU_M_MAX * D,  sizeof(float));
    }
  } else {
    CPU_CALLOC(rt->ffn_g, LLB_CPU_M_MAX * FF, sizeof(float));
    CPU_CALLOC(rt->ffn_u, LLB_CPU_M_MAX * FF, sizeof(float));
    CPU_CALLOC(rt->ffn_h, LLB_CPU_M_MAX * FF, sizeof(float));
  }
  CPU_CALLOC(rt->logits, V, sizeof(float));
  #undef CPU_CALLOC

  if (llb_cpu_pool_init(&rt->pool, req_threads) != 0) {
    snprintf(err, err_cap, "pthread pool init failed"); return -1;
  }
  return 0;
}

static inline void llb_cpu_reset(LlbCpuRuntime* rt) {
  rt->pos = 0;
}

// ---- Full Dense + MoE Forward Pass ------------------------------------------
static inline int llb_cpu_forward_chunk(LlbCpuRuntime* rt, const int32_t* toks, int M,
                                        int32_t* out_tok, float* out_logits,
                                        int is_decode_prof, char* err, size_t cap) {
  if (M <= 0 || M > LLB_CPU_M_MAX) { snprintf(err, cap, "invalid chunk M=%d", M); return -1; }
  if (rt->pos + M > rt->ctx_cap) { snprintf(err, cap, "ctx overflow pos=%d M=%d cap=%d", rt->pos, M, rt->ctx_cap); return -1; }
  const LlbCpuArchSpec* sp = &rt->spec;
  const LlbCgHParams* hp = &rt->meta.hp;
  int D = hp->n_embd, FF = hp->n_ff, H = hp->n_head, V = hp->n_vocab;
  float eps = hp->rms_eps, post_eps = hp->post_norm_eps;
  int pos0 = rt->pos;
  LlbCpuStages* stg = rt->profile_enabled ? (is_decode_prof ? &rt->prof_decode : &rt->prof_prefill) : NULL;

  for (int i = 0; i < M; i++) {
    if (toks[i] < 0 || toks[i] >= V) {
      snprintf(err, cap, "token id out of range: toks[%d]=%d (vocab=%d)", i, toks[i], V);
      return -1;
    }
  }

  double t0 = stg ? llb_cpu_now_ms() : 0.0;
  float escale = sp->embed_scale_sqrtd ? sqrtf((float)D) : 1.0f;
  llb_cpu_embed_lookup(&rt->tok_embd, toks, sp->embed_norm ? rt->emb_tmp : rt->res, M, D, V, escale);
  if (sp->embed_norm) llb_cpu_rmsnorm(rt->emb_tmp, NULL, rt->res, M, D, eps);
  if (rt->has_ple_vram) {
    int nL = hp->n_layer, P = rt->ple_dim;
    float inv_es = (escale > 0.0f) ? (1.0f / escale) : 1.0f;
    for (size_t i = 0; i < (size_t)M * (size_t)D; i++) rt->emb_tmp[i] = rt->res[i] * inv_es;
    llb_cpu_linear(rt, &rt->ple_model_proj, rt->emb_tmp, rt->ple_inp, M, nL * P, D);
    llb_cpu_embed_lookup(&rt->ple_tok_embd, toks, rt->ple_tok_buf, M, nL * P, V, sqrtf((float)P));
    const float* pnw = (const float*)rt->ple_proj_norm.ptr;
    for (int m = 0; m < M; m++) {
      for (int il = 0; il < nL; il++) {
        size_t off = ((size_t)m * (size_t)nL + (size_t)il) * (size_t)P;
        float* pr = rt->ple_inp + off;
        const float* tk = rt->ple_tok_buf + off;
        llb_cpu_rmsnorm(pr, pnw, pr, 1, P, eps);
        for (int j = 0; j < P; j++) pr[j] = (pr[j] + tk[j]) * 0.7071067811865475f;
      }
    }
  }
  if (stg) stg->embed += llb_cpu_now_ms() - t0;

  t0 = stg ? llb_cpu_now_ms() : 0.0;
  llb_cpu_rmsnorm(rt->res, (const float*)rt->layers[0].attn_norm.ptr, rt->x_buf, M, D, eps);
  if (stg) stg->norm_res += llb_cpu_now_ms() - t0;

  for (int il = 0; il < hp->n_layer; il++) {
    LlbCpuLayer* L = &rt->layers[il];
    int l_hd = L->head_dim, l_nkv = L->n_head_kv;
    int l_nq = H * l_hd, l_nkv_d = l_nkv * l_hd;
    float peps = L->layer_output_scale.ptr ? eps : post_eps;

    // Q, K, V (+ optional Gate + QKV bias; shared-KV layers skip K/V projection)
    t0 = stg ? llb_cpu_now_ms() : 0.0;
    llb_cpu_linear(rt, &L->wq, rt->x_buf, rt->q_buf, M, l_nq, D);
    if (L->kv_donor_layer < 0) {
      llb_cpu_linear(rt, &L->wk, rt->x_buf, rt->k_buf, M, l_nkv_d, D);
      if (L->k_eq_v) {
        memcpy(rt->v_buf, rt->k_buf, (size_t)M * (size_t)l_nkv_d * sizeof(float));
      } else {
        llb_cpu_linear(rt, &L->wv, rt->x_buf, rt->v_buf, M, l_nkv_d, D);
      }
    }
    if (sp->attn_out_gate) llb_cpu_linear(rt, &L->wgate, rt->x_buf, rt->gate_buf, M, l_nq, D);
    if (sp->qkv_bias) {
      if (L->bq.ptr) {
        const float* b = (const float*)L->bq.ptr;
        for (int m = 0; m < M; m++) for (int d = 0; d < l_nq; d++) rt->q_buf[(size_t)m * (size_t)l_nq + (size_t)d] += b[d];
      }
      if (L->kv_donor_layer < 0 && L->bk.ptr) {
        const float* b = (const float*)L->bk.ptr;
        for (int m = 0; m < M; m++) for (int d = 0; d < l_nkv_d; d++) rt->k_buf[(size_t)m * (size_t)l_nkv_d + (size_t)d] += b[d];
      }
      if (L->kv_donor_layer < 0 && !L->k_eq_v && L->bv.ptr) {
        const float* b = (const float*)L->bv.ptr;
        for (int m = 0; m < M; m++) for (int d = 0; d < l_nkv_d; d++) rt->v_buf[(size_t)m * (size_t)l_nkv_d + (size_t)d] += b[d];
      }
    }
    if (stg) stg->qkv += llb_cpu_now_ms() - t0;

    // QK-Norm + optional unweighted V-Norm + RoPE + FP16 KV Cache Write
    t0 = stg ? llb_cpu_now_ms() : 0.0;
    float l_theta = (L->is_swa && hp->rope_theta_swa > 0.0f) ? hp->rope_theta_swa : hp->rope_theta;
    const float* rf_ptr = L->use_top_rope_freqs ? rt->rope_inv_freq : NULL;
    int rf_n = L->use_top_rope_freqs ? rt->rope_inv_freq_n : 0;
    const float* qnw = sp->qk_norm ? (const float*)L->attn_q_norm.ptr : NULL;
    const float* knw = (sp->qk_norm && L->kv_donor_layer < 0) ? (const float*)L->attn_k_norm.ptr : NULL;
    for (int m = 0; m < M; m++) {
      int pos = pos0 + m;
      for (int h = 0; h < H; h++) {
        float* qh = rt->q_buf + ((size_t)m * (size_t)H + (size_t)h) * (size_t)l_hd;
        if (sp->qk_norm) llb_cpu_rmsnorm(qh, qnw, qh, 1, l_hd, eps);
        if (L->use_rope && sp->rope_style != 2 && (rf_ptr || l_theta > 0.0f)) {
          llb_cpu_apply_rope_vec(qh, l_hd, pos, sp->rope_style, l_theta, rf_ptr, rf_n);
        }
      }
      if (L->kv_donor_layer < 0) {
        int slot = L->is_swa ? (pos % L->kv_cap) : pos;
        for (int kh = 0; kh < l_nkv; kh++) {
          float* k_in = rt->k_buf + ((size_t)m * (size_t)l_nkv + (size_t)kh) * (size_t)l_hd;
          float* v_in = rt->v_buf + ((size_t)m * (size_t)l_nkv + (size_t)kh) * (size_t)l_hd;
          if (sp->qk_norm) llb_cpu_rmsnorm(k_in, knw, k_in, 1, l_hd, eps);
          if (L->use_rope && sp->rope_style != 2 && (rf_ptr || l_theta > 0.0f)) {
            llb_cpu_apply_rope_vec(k_in, l_hd, pos, sp->rope_style, l_theta, rf_ptr, rf_n);
          }
          if (L->v_unweighted_norm) llb_cpu_rmsnorm(v_in, NULL, v_in, 1, l_hd, eps);
          size_t dst_b = ((size_t)slot * (size_t)l_nkv + (size_t)kh) * (size_t)l_hd;
          for (int d = 0; d < l_hd; d++) {
            L->kv_k[dst_b + (size_t)d] = llb_cpu_f32_to_f16(k_in[d]);
            L->kv_v[dst_b + (size_t)d] = llb_cpu_f32_to_f16(v_in[d]);
          }
        }
      }
    }
    if (stg) stg->qk_rope += llb_cpu_now_ms() - t0;

    // Causal + Optional SWA GQA Attention + Optional Sigmoid Gate / Softcap
    t0 = stg ? llb_cpu_now_ms() : 0.0;
    {
      const LlbCpuLayer* KV = (L->kv_donor_layer >= 0) ? &rt->layers[L->kv_donor_layer] : L;
      LlbCpuAttnJob aj = {
        rt->q_buf, KV->kv_k, KV->kv_v,
        sp->attn_out_gate ? rt->gate_buf : NULL,
        rt->attn_out, M, pos0, H, l_nkv, l_hd, hp->sliding_window, KV->kv_cap, L->is_swa,
        L->attn_scale, hp->attn_logit_softcapping
      };
      llb_cpu_parallel_for(&rt->pool, M * H, 1, llb_cpu_attn_chunk, &aj);
    }
    if (stg) stg->attn += llb_cpu_now_ms() - t0;

    // O projection
    t0 = stg ? llb_cpu_now_ms() : 0.0;
    llb_cpu_linear(rt, &L->wo, rt->attn_out, rt->sub_out, M, D, l_nq);
    if (stg) stg->wo += llb_cpu_now_ms() - t0;

    // Residual Add (+ optional post_attention_norm) + Pre-FFN Norm
    t0 = stg ? llb_cpu_now_ms() : 0.0;
    if (sp->sandwich_norm) {
      llb_cpu_rmsnorm(rt->sub_out, (const float*)L->attn_post_norm.ptr, rt->emb_tmp, M, D, peps);
      for (size_t i = 0; i < (size_t)M * (size_t)D; i++) rt->res[i] += rt->emb_tmp[i];
    } else {
      for (size_t i = 0; i < (size_t)M * (size_t)D; i++) rt->res[i] += rt->sub_out[i];
    }
    llb_cpu_rmsnorm(rt->res, (const float*)L->ffn_norm.ptr, rt->x_buf, M, D, eps);
    if (stg) stg->norm_res += llb_cpu_now_ms() - t0;

    // Dense FFN or MoE FFN
    t0 = stg ? llb_cpu_now_ms() : 0.0;
    if (L->is_moe) {
      int E = rt->n_experts, KU = rt->n_experts_used, EF = rt->expert_ffn_dim;
      llb_cpu_linear(rt, &L->ffn_gate_inp, rt->x_buf, rt->router_logits, M, E, D);
      llb_cpu_moe_router_topk(rt->router_logits, rt->moe_ids, rt->moe_wts,
                              M, E, KU, rt->moe_gating_func,
                              sp->moe_norm_topk_prob, rt->expert_weights_scale);
      memset(rt->sub_out, 0, (size_t)M * (size_t)D * sizeof(float));
      for (int m = 0; m < M; m++) {
        const float* xm = rt->x_buf + (size_t)m * (size_t)D;
        float* outm = rt->sub_out + (size_t)m * (size_t)D;
        for (int k = 0; k < KU; k++) {
          int32_t eid = rt->moe_ids[(size_t)m * (size_t)KU + (size_t)k];
          float wt = rt->moe_wts[(size_t)m * (size_t)KU + (size_t)k];
          const uint8_t* wg_e = L->ffn_gate_exps.ptr + (size_t)eid * (size_t)L->ffn_gate_exps.exp_stride;
          const uint8_t* wu_e = L->ffn_up_exps.ptr   + (size_t)eid * (size_t)L->ffn_up_exps.exp_stride;
          const uint8_t* wd_e = L->ffn_down_exps.ptr + (size_t)eid * (size_t)L->ffn_down_exps.exp_stride;
          llb_cpu_linear_raw(rt, wg_e, L->ffn_gate_exps.ty, xm, rt->moe_g, 1, EF, D);
          llb_cpu_linear_raw(rt, wu_e, L->ffn_up_exps.ty,   xm, rt->moe_u, 1, EF, D);
          for (int i = 0; i < EF; i++) {
            float gv = rt->moe_g[i];
            rt->moe_h[i] = ((sp->ffn_act == 1) ? llb_cpu_gelu_tanh(gv) : llb_cpu_silu_safe(gv)) * rt->moe_u[i];
          }
          llb_cpu_linear_raw(rt, wd_e, L->ffn_down_exps.ty, rt->moe_h, rt->moe_tmp_d, 1, D, EF);
          for (int d = 0; d < D; d++) outm[d] += wt * rt->moe_tmp_d[d];
        }
      }
      if (L->has_shexp) {
        int SF = rt->shared_expert_ffn_dim;
        llb_cpu_linear(rt, &L->shexp_gate, rt->x_buf, rt->shexp_g, M, SF, D);
        llb_cpu_linear(rt, &L->shexp_up,   rt->x_buf, rt->shexp_u, M, SF, D);
        for (size_t i = 0; i < (size_t)M * (size_t)SF; i++) {
          float gv = rt->shexp_g[i];
          rt->shexp_h[i] = ((sp->ffn_act == 1) ? llb_cpu_gelu_tanh(gv) : llb_cpu_silu_safe(gv)) * rt->shexp_u[i];
        }
        llb_cpu_linear(rt, &L->shexp_down, rt->shexp_h, rt->shexp_out, M, D, SF);
        for (int m = 0; m < M; m++) {
          float sg = 1.0f;
          if (L->shexp_gate_inp.ptr) {
            sg = llb_cpu_sigmoid_safe(llb_cpu_dot_f32(L->shexp_gate_inp.ptr, rt->x_buf + (size_t)m * (size_t)D, D));
          }
          float* outm = rt->sub_out + (size_t)m * (size_t)D;
          const float* sm = rt->shexp_out + (size_t)m * (size_t)D;
          for (int d = 0; d < D; d++) outm[d] += sg * sm[d];
        }
      }
    } else {
      llb_cpu_linear(rt, &L->ffn_gate, rt->x_buf, rt->ffn_g, M, FF, D);
      llb_cpu_linear(rt, &L->ffn_up,   rt->x_buf, rt->ffn_u, M, FF, D);
      for (size_t i = 0; i < (size_t)M * (size_t)FF; i++) {
        float gv = rt->ffn_g[i];
        rt->ffn_h[i] = ((sp->ffn_act == 1) ? llb_cpu_gelu_tanh(gv) : llb_cpu_silu_safe(gv)) * rt->ffn_u[i];
      }
      llb_cpu_linear(rt, &L->ffn_down, rt->ffn_h, rt->sub_out, M, D, FF);
    }
    if (stg) stg->ffn_or_moe += llb_cpu_now_ms() - t0;

    // Residual Add (+ optional post_ffw_norm) + Optional Gemma-4 PLE & layer_output_scale + Next Norm
    t0 = stg ? llb_cpu_now_ms() : 0.0;
    if (sp->sandwich_norm) {
      llb_cpu_rmsnorm(rt->sub_out, (const float*)L->ffn_post_norm.ptr, rt->emb_tmp, M, D, peps);
      for (size_t i = 0; i < (size_t)M * (size_t)D; i++) rt->res[i] += rt->emb_tmp[i];
    } else {
      for (size_t i = 0; i < (size_t)M * (size_t)D; i++) rt->res[i] += rt->sub_out[i];
    }
    if (L->has_ple) {
      int P = rt->ple_dim, nL = hp->n_layer;
      llb_cpu_linear(rt, &L->ple_inp_gate, rt->res, rt->ple_gate, M, P, D);
      for (int m = 0; m < M; m++) {
        float* pg = rt->ple_gate + (size_t)m * (size_t)P;
        const float* pi = rt->ple_inp + ((size_t)m * (size_t)nL + (size_t)il) * (size_t)P;
        for (int j = 0; j < P; j++) pg[j] = llb_cpu_gelu_tanh(pg[j]) * pi[j];
      }
      llb_cpu_linear(rt, &L->ple_proj, rt->ple_gate, rt->ple_out, M, D, P);
      llb_cpu_rmsnorm(rt->ple_out, (const float*)L->ple_post_norm.ptr, rt->emb_tmp, M, D, eps);
      for (size_t i = 0; i < (size_t)M * (size_t)D; i++) rt->res[i] += rt->emb_tmp[i];
    }
    if (L->layer_output_scale.ptr) {
      float ls = ((const float*)L->layer_output_scale.ptr)[0];
      for (size_t i = 0; i < (size_t)M * (size_t)D; i++) rt->res[i] *= ls;
    }
    const float* next_w = (il + 1 < hp->n_layer)
                              ? (const float*)rt->layers[il + 1].attn_norm.ptr
                              : (const float*)rt->output_norm.ptr;
    llb_cpu_rmsnorm(rt->res, next_w, rt->x_buf, M, D, eps);
    if (stg) stg->norm_res += llb_cpu_now_ms() - t0;
  }

  // LM Head on last token (M - 1) + logit_scale + softcap + deterministic argmax
  t0 = stg ? llb_cpu_now_ms() : 0.0;
  const float* last_x = rt->x_buf + (size_t)(M - 1) * (size_t)D;
  llb_cpu_linear(rt, &rt->output, last_x, rt->logits, 1, V, D);
  float lscale = sp->has_logit_scale ? hp->logit_scale : 1.0f;
  float scap = sp->has_softcap ? hp->final_logit_softcapping : 0.0f;
  float best_v = -3.4e38f;
  int32_t best_i = 0;
  for (int v = 0; v < V; v++) {
    float val = rt->logits[v] * lscale;
    if (scap > 0.0f) val = scap * llb_cpu_tanh_safe(val / scap);
    rt->logits[v] = val;
    if (v == 0 || val > best_v) { best_v = val; best_i = v; }
  }
  if (stg) stg->lm_head += llb_cpu_now_ms() - t0;

  rt->pos += M;
  if (out_tok) *out_tok = best_i;
  if (out_logits) memcpy(out_logits, rt->logits, (size_t)V * sizeof(float));
  return 0;
}

static inline int llb_cpu_prefill(LlbCpuRuntime* rt, const int32_t* ids, int n,
                                  int32_t* out_tok, float* out_logits, char* err, size_t cap) {
  int off = 0;
  while (off < n) {
    int take = (n - off) > LLB_CPU_M_MAX ? LLB_CPU_M_MAX : (n - off);
    int last = (off + take == n);
    if (llb_cpu_forward_chunk(rt, ids + off, take, last ? out_tok : NULL, last ? out_logits : NULL, 0, err, cap) != 0)
      return -1;
    off += take;
  }
  return 0;
}

// ---- Profile JSON Writer (matches Step 0 #73 + #76 required schema) ---------
static inline void llb_cpu_json_str(FILE* f, const char* s) {
  fputc('"', f);
  if (s) {
    for (; *s; s++) {
      unsigned char c = (unsigned char)*s;
      if (c == '"' || c == '\\') { fputc('\\', f); fputc((int)c, f); }
      else if (c == '\n') fputs("\\n", f);
      else if (c == '\r') fputs("\\r", f);
      else if (c == '\t') fputs("\\t", f);
      else if (c < 0x20u) fprintf(f, "\\u%04x", (unsigned)c);
      else fputc((int)c, f);
    }
  }
  fputc('"', f);
}

static inline void llb_cpu_write_stages_json(FILE* f, const LlbCpuStages* s) {
  fprintf(f, "{\"embed\":%.4f,\"qkv\":%.4f,\"qk_rope\":%.4f,\"attn\":%.4f,"
             "\"wo\":%.4f,\"ffn_or_moe\":%.4f,\"norm_res\":%.4f,\"lm_head\":%.4f}",
          s->embed, s->qkv, s->qk_rope, s->attn, s->wo, s->ffn_or_moe, s->norm_res, s->lm_head);
}

static inline void llb_cpu_write_profile(const LlbCpuRuntime* rt, const char* path,
                                         int M_prefill, int M_decode,
                                         double pp_ms, double tg_ms) {
  if (!path || !*path) return;
  char tmp_path[1088];
  int use_tmp = (snprintf(tmp_path, sizeof tmp_path, "%s.tmp.%ld", path, (long)getpid()) > 0 &&
                 strlen(tmp_path) < sizeof(tmp_path) - 1u);
  FILE* f = fopen(use_tmp ? tmp_path : path, "wb");
  if (!f && use_tmp) { use_tmp = 0; f = fopen(path, "wb"); }
  if (!f) return;
  LlbCpuStages tot = {
    rt->prof_prefill.embed      + rt->prof_decode.embed,
    rt->prof_prefill.qkv        + rt->prof_decode.qkv,
    rt->prof_prefill.qk_rope    + rt->prof_decode.qk_rope,
    rt->prof_prefill.attn       + rt->prof_decode.attn,
    rt->prof_prefill.wo         + rt->prof_decode.wo,
    rt->prof_prefill.ffn_or_moe + rt->prof_decode.ffn_or_moe,
    rt->prof_prefill.norm_res   + rt->prof_decode.norm_res,
    rt->prof_prefill.lm_head    + rt->prof_decode.lm_head,
  };
  double pp_tps = (pp_ms > 0.0 && M_prefill > 0) ? ((double)M_prefill * 1000.0 / pp_ms) : 0.0;
  double tg_tps = (tg_ms > 0.0 && M_decode > 0)  ? ((double)M_decode  * 1000.0 / tg_ms) : 0.0;
  const char* q4k_var = (rt->sched.q4k_tile_variant == 1) ? "64x128"
                      : (rt->sched.q4k_tile_variant == 2) ? "64x32" : "128x64";

  fputs("{\n  \"backend\": ", f);
  llb_cpu_json_str(f, rt->spec.backend_name ? rt->spec.backend_name : "intel");
  fputs(",\n  \"device_name\": ", f);
  llb_cpu_json_str(f, rt->device_name);
  fputs(",\n  \"model_name\": ", f);
  llb_cpu_json_str(f, rt->spec.name);
  fprintf(f, ",\n  \"M_prefill\": %d,\n  \"M_decode\": %d,\n", M_prefill, M_decode);
  fprintf(f, "  \"pp_ms\": %.4f,\n  \"tg_ms\": %.4f,\n", pp_ms, tg_ms);
  fprintf(f, "  \"pp_tok_s\": %.4f,\n  \"tg_tok_s\": %.4f,\n", pp_tps, tg_tps);
  fprintf(f, "  \"total_ms\": %.4f,\n  \"graph_enabled\": false,\n", pp_ms + tg_ms);
  fputs("  \"stages_ms\": ", f);          llb_cpu_write_stages_json(f, &tot);
  fputs(",\n  \"stages_prefill_ms\": ", f); llb_cpu_write_stages_json(f, &rt->prof_prefill);
  fputs(",\n  \"stages_decode_ms\": ", f);  llb_cpu_write_stages_json(f, &rt->prof_decode);
  fprintf(f, ",\n  \"schedule\": {"
             "\"q4k_imma_min_m\":%d,\"q4k_imma_128_min_m\":%d,\"q4k_tile_variant\":\"%s\","
             "\"q8_imma_min_m\":%d,\"q6k_imma_min_m\":%d,\"attn_prefill_tiled_min_m\":%d,"
             "\"flash_decode_split_k\":%d,\"use_m1_fused_qkv\":%s,\"use_m1_fused_ffn\":%s,"
             "\"cpu_tile_n\":%d,\"vk_workgroup_x\":%d,\"vk_subgroup_size\":%d}\n}\n",
          rt->sched.q4k_imma_min_m, rt->sched.q4k_imma_128_min_m, q4k_var,
          rt->sched.q8_imma_min_m, rt->sched.q6k_imma_min_m, rt->sched.attn_prefill_tiled_min_m,
          rt->sched.flash_decode_split_k,
          rt->sched.use_m1_fused_qkv ? "true" : "false",
          rt->sched.use_m1_fused_ffn ? "true" : "false",
          rt->sched.cpu_tile_n, rt->sched.vk_workgroup_x, rt->sched.vk_subgroup_size);
  fflush(f);
  fclose(f);
  if (use_tmp && rename(tmp_path, path) != 0) unlink(tmp_path);
}

// ---- Universal CLI Entrypoint -----------------------------------------------
static inline int llb_cpu_run_cli_ex(int argc, char** argv, const LlbCpuArchSpec* spec,
                                     const LlbScheduleSpec* sched) {
  const char* gguf_path = getenv("LLB_GGUF");
  const char* prompt = NULL;
  const char* raw_tokens = NULL;
  const char* logits_out = NULL;
  const char* decode_logits_out = NULL;
  const char* profile_out = NULL;
  int max_tokens = 64, ctx_cap = 4096, bench_pp = 0, bench_tg = 0;
  int raw_prompt = 0, chat_mode = 0, req_threads = 0;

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
    else if ((!strcmp(argv[i], "-t") || !strcmp(argv[i], "--threads")) && i + 1 < argc) req_threads = atoi(argv[++i]);
    else if (!strcmp(argv[i], "--exact") || !strcmp(argv[i], "--no-graph")) { /* accepted for CLI parity */ }
    else if (!strcmp(argv[i], "--raw")) raw_prompt = 1;
    else if (!strcmp(argv[i], "--chat")) chat_mode = 1;
    else if (argv[i][0] != '-' && strstr(argv[i], ".gguf") != NULL) gguf_path = argv[i];
  }
  const char* bname = spec->backend_name ? spec->backend_name : "cpu";
  if (!gguf_path) {
    fprintf(stderr, "usage: llb-%s-%s -m <model.gguf> [-p <prompt> | --raw-tokens 1,2,3] [-n 64] [--bench-pp 128 --bench-tg 64] [--profile-out p.json]\n",
            spec->name, bname);
    return 2;
  }

  LlbCpuRuntime* rt = (LlbCpuRuntime*)calloc(1, sizeof(LlbCpuRuntime));
  if (!rt) { fprintf(stderr, "oom runtime\n"); return 1; }
  char err[512] = {0};
  if (llb_cpu_init(rt, spec, sched, gguf_path, ctx_cap, req_threads, err, sizeof err) != 0) {
    fprintf(stderr, "[ee-%s-%s] init error: %s\n", spec->name, bname, err);
    llb_cpu_free(rt); free(rt); return 1;
  }
  const LlbCgHParams* hp = &rt->meta.hp;
  fprintf(stderr, "[ee-%s-%s] loaded '%s' arch=%s L=%d D=%d FF=%d H=%d KV=%d HD=%d E=%d/%d V=%d threads=%d tile_n=%d\n",
          spec->name, bname, hp->name[0] ? hp->name : gguf_path, hp->arch,
          hp->n_layer, hp->n_embd, hp->n_ff, hp->n_head, hp->n_head_kv, hp->head_dim,
          rt->n_experts_used, rt->n_experts, hp->n_vocab, rt->pool.n_threads, rt->sched.cpu_tile_n);

  if (bench_pp > 0 || bench_tg > 0) {
    int pp = bench_pp > 0 ? bench_pp : 128, tg = bench_tg > 0 ? bench_tg : 64;
    int32_t* ptoks = (int32_t*)malloc((size_t)pp * sizeof(int32_t));
    if (!ptoks) { fprintf(stderr, "oom ptoks\n"); llb_cpu_free(rt); free(rt); return 1; }
    for (int i = 0; i < pp; i++) {
      ptoks[i] = (i == 0 && hp->bos_token_id >= 0 && hp->bos_token_id < hp->n_vocab)
                     ? hp->bos_token_id
                     : ((100 + (i % 1000)) % hp->n_vocab);
    }
    int32_t tok = 0;
    rt->profile_enabled = 0;
    llb_cpu_reset(rt);
    if (llb_cpu_prefill(rt, ptoks, 1, &tok, NULL, err, sizeof err) != 0) {
      fprintf(stderr, "warmup err: %s\n", err); free(ptoks); llb_cpu_free(rt); free(rt); return 1;
    }
    llb_cpu_reset(rt);
    memset(&rt->prof_prefill, 0, sizeof rt->prof_prefill);
    memset(&rt->prof_decode, 0, sizeof rt->prof_decode);
    rt->profile_enabled = (profile_out != NULL);
    double t0 = llb_cpu_now_ms();
    if (llb_cpu_prefill(rt, ptoks, pp, &tok, NULL, err, sizeof err) != 0) {
      fprintf(stderr, "pp err: %s\n", err); free(ptoks); llb_cpu_free(rt); free(rt); return 1;
    }
    double pp_ms = llb_cpu_now_ms() - t0;
    double t1 = llb_cpu_now_ms();
    for (int i = 0; i < tg; i++) {
      if (llb_cpu_forward_chunk(rt, &tok, 1, &tok, NULL, 1, err, sizeof err) != 0) {
        fprintf(stderr, "tg err: %s\n", err); free(ptoks); llb_cpu_free(rt); free(rt); return 1;
      }
    }
    double tg_ms = llb_cpu_now_ms() - t1;
    if (profile_out) llb_cpu_write_profile(rt, profile_out, pp, tg, pp_ms, tg_ms);
    printf("{\"backend\":\"%s\",\"model\":\"%s\",\"pp_tokens\":%d,\"pp_ms\":%.2f,\"pp_tok_s\":%.2f,\"tg_tokens\":%d,\"tg_ms\":%.2f,\"tg_tok_s\":%.2f,\"threads\":%d,\"tile_n\":%d}\n",
           bname, spec->name, pp, pp_ms, pp_ms > 0 ? (double)pp * 1000.0 / pp_ms : 0.0,
           tg, tg_ms, tg_ms > 0 ? (double)tg * 1000.0 / tg_ms : 0.0,
           rt->pool.n_threads, rt->sched.cpu_tile_n);
    free(ptoks); llb_cpu_free(rt); free(rt); return 0;
  }

  int32_t* pids = (int32_t*)malloc(65536 * sizeof(int32_t));
  if (!pids) { fprintf(stderr, "oom pids\n"); llb_cpu_free(rt); free(rt); return 1; }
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
      if (!full) { free(pids); llb_cpu_free(rt); free(rt); return 1; }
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
      fprintf(stderr, "[ee-%s-%s] error: SentencePiece --prompt encoding unsupported; pass --raw-tokens\n", spec->name, bname);
      free(pids); llb_cpu_free(rt); free(rt); return 1;
    }
    if (enc_rc < 0) {
      fprintf(stderr, "[ee-%s-%s] error: prompt exceeds max token buffer\n", spec->name, bname);
      free(pids); llb_cpu_free(rt); free(rt); return 1;
    }
  }
  if (pn <= 0) {
    fprintf(stderr, "[ee-%s-%s] error: empty prompt (0 tokens)\n", spec->name, bname);
    free(pids); llb_cpu_free(rt); free(rt); return 1;
  }

  rt->profile_enabled = (profile_out != NULL);
  float* h_lg = logits_out ? (float*)malloc((size_t)hp->n_vocab * sizeof(float)) : NULL;
  float* h_dec_lg = decode_logits_out ? (float*)malloc((size_t)hp->n_vocab * sizeof(float)) : NULL;
  int32_t next_tok = 0;
  double t0 = llb_cpu_now_ms();
  if (llb_cpu_prefill(rt, pids, pn, &next_tok, h_lg, err, sizeof err) != 0) {
    fprintf(stderr, "[ee-%s-%s] prefill error: %s\n", spec->name, bname, err);
    free(h_dec_lg); free(h_lg); free(pids); llb_cpu_free(rt); free(rt); return 1;
  }
  double pp_ms = llb_cpu_now_ms() - t0;
  if (logits_out && h_lg) {
    FILE* lf = fopen(logits_out, "wb");
    if (lf) { fwrite(h_lg, sizeof(float), (size_t)hp->n_vocab, lf); fclose(lf); }
  }

  int32_t* gen = (int32_t*)malloc((size_t)(max_tokens + 4) * sizeof(int32_t));
  int gn = 0;
  int dec_steps = 0;
  int wrote_dec_lg = 0;
  double t_dec = llb_cpu_now_ms();
  for (int step = 0; step < max_tokens; step++) {
    gen[gn++] = next_tok;
    if (rt->meta.tok.loaded) {
      if (llb_cg_tok_is_eog(&rt->meta.tok, next_tok)) break;
      char piece[512] = {0};
      int pl = llb_cg_tok_piece(&rt->meta.tok, next_tok, piece, sizeof piece);
      if (pl > 0) { fwrite(piece, 1, (size_t)pl, stdout); fflush(stdout); }
    }
    if ((step + 1 >= max_tokens && (!decode_logits_out || wrote_dec_lg)) || rt->pos >= rt->ctx_cap) break;
    int32_t nxt = 0;
    float* want_lg = (step == 0 && decode_logits_out && !wrote_dec_lg) ? h_dec_lg : NULL;
    if (llb_cpu_forward_chunk(rt, &next_tok, 1, &nxt, want_lg, 1, err, sizeof err) != 0) {
      fprintf(stderr, "\ndecode err: %s\n", err); break;
    }
    dec_steps++;
    if (want_lg) {
      FILE* df = fopen(decode_logits_out, "wb");
      if (df) { fwrite(h_dec_lg, sizeof(float), (size_t)hp->n_vocab, df); fclose(df); }
      wrote_dec_lg = 1;
    }
    next_tok = nxt;
    if (step + 1 >= max_tokens) break;
  }
  if (decode_logits_out && !wrote_dec_lg && h_dec_lg && rt->pos < rt->ctx_cap) {
    int32_t nxt = 0;
    if (llb_cpu_forward_chunk(rt, &next_tok, 1, &nxt, h_dec_lg, 1, err, sizeof err) == 0) {
      dec_steps++;
      FILE* df = fopen(decode_logits_out, "wb");
      if (df) { fwrite(h_dec_lg, sizeof(float), (size_t)hp->n_vocab, df); fclose(df); }
      wrote_dec_lg = 1;
    }
  }
  double dec_ms = llb_cpu_now_ms() - t_dec;
  if (profile_out) llb_cpu_write_profile(rt, profile_out, pn, dec_steps, pp_ms, dec_ms);
  fputc('\n', stdout);
  fprintf(stderr, "[ee-%s-%s] gen_ids(%d):", spec->name, bname, gn);
  for (int i = 0; i < gn && i < 32; i++) fprintf(stderr, " %d", gen[i]);
  fprintf(stderr, "\n[ee-%s-%s] timing: prefill=%d tok in %.1f ms (%.1f tok/s), decode=%d tok in %.1f ms (%.1f tok/s)\n",
          spec->name, bname, pn, pp_ms, pp_ms > 0 ? (double)pn * 1000.0 / pp_ms : 0.0,
          dec_steps, dec_ms, (dec_steps > 0 && dec_ms > 0) ? (double)dec_steps * 1000.0 / dec_ms : 0.0);

  free(gen); free(h_dec_lg); free(h_lg); free(pids);
  llb_cpu_free(rt); free(rt);
  return 0;
}

static inline int llb_cpu_run_cli(int argc, char** argv, const LlbCpuArchSpec* spec) {
  return llb_cpu_run_cli_ex(argc, argv, spec, NULL);
}

#endif // LLB_COMMON_CPU_H
