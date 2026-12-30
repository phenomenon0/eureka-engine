// host/llb_common_cpu_serve.h — Unified Paged-16 KV Serving Adapter for CPU Backends (intel / arm / rvv)
// Release 6 (W3): Pure C11/C23, zero external dependencies, implements `LlbServeEngine` over `LlbCpuRuntime`.
// Supports:
//   - Unified Paged-16 KV (`LLB_KV_BLOCK_TOK = 16`) in BOTH `LLB_KV_FMT_FP16` (0) and `LLB_KV_FMT_Q8_36` (1)
//   - Hybrid SWA + global layers (`k_lo = max(0, pos + 1 - swa)`, strictly NO `% kv_cap` ring wraparound!)
//   - Ragged multi-slot continuous batching + chunked prefill + speculative verify with strict slot isolation
//   - Selective LM-head striped in `<= LLB_SERVE_LM_STRIPE` (16) row chunks into dedicated `lm_in` +
//     `logits_batch` buffers (A7: 0 LM-head work when `n_ge1 == 0`, zero in-place race!)
//   - Minsky warm-slot `ram_warm_save` / `ram_warm_restore` + aligned `alloc_pinned` / `free_pinned`
//   - Full Dense + MoE (including shared experts, QK-norm, QKV bias, sandwich norm, attn gate, softcap)
#ifndef LLB_COMMON_CPU_SERVE_H
#define LLB_COMMON_CPU_SERVE_H

#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#ifndef LLB_COMMON_CPU_H
#include "llb_common_cpu.h"
#endif

#include "llb_common_serve_abi.h"

// ---- Aligned Host RAM Helpers -----------------------------------------------
static inline void* llb_cpu_serve_alloc_aligned(size_t bytes) {
  size_t sz = bytes ? bytes : 64u;
  if (sz > SIZE_MAX - 63u) return NULL;
  sz = (sz + 63u) & ~(size_t)63u;
#if (defined(_POSIX_C_SOURCE) && _POSIX_C_SOURCE >= 200112L) || defined(_GNU_SOURCE) || defined(__APPLE__)
  void* p = NULL;
  if (posix_memalign(&p, 64u, sz) != 0) return NULL;
  return p;
#else
  return aligned_alloc(64u, sz);
#endif
}

// ---- Q8_36 (4-Byte Aligned: float scale + int8_t q[32]) KV Helpers ----------
static inline void llb_cpu_serve_q8_36_quant(const float* src, uint8_t* dst, int head_dim) {
  int nb = head_dim >> 5;
  for (int b = 0; b < nb; b++) {
    const float* x = src + (size_t)b * 32u;
    uint8_t* blk = dst + (size_t)b * 36u;
    float amax = 0.0f;
    for (int j = 0; j < 32; j++) {
      float a = fabsf(x[j]);
      if (a > amax) amax = a;
    }
    float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    float inv = (scale > 0.0f) ? (1.0f / scale) : 0.0f;
    memcpy(blk, &scale, sizeof(float));
    int8_t* q = (int8_t*)(blk + 4u);
    if (scale > 0.0f) {
      for (int j = 0; j < 32; j++) {
        float vf = roundf(x[j] * inv);
        if (vf > 127.0f) vf = 127.0f;
        else if (vf < -127.0f) vf = -127.0f;
        q[j] = (int8_t)((int)vf);
      }
    } else {
      memset(q, 0, 32u);
    }
  }
}

static inline float llb_cpu_serve_q8_36_dot(const float* qp, const uint8_t* kp, int head_dim) {
  int nb = head_dim >> 5;
  float acc = 0.0f;
#if defined(__AVX2__)
  for (int b = 0; b < nb; b++) {
    const uint8_t* blk = kp + (size_t)b * 36u;
    float scale = 0.0f;
    memcpy(&scale, blk, sizeof(float));
    const float* xp = qp + (size_t)b * 32u;
    __m256 vs0 = _mm256_setzero_ps();
    __m256 vs1 = _mm256_setzero_ps();
    for (int c = 0; c < 32; c += 16) {
      __m128i b0 = _mm_loadl_epi64((const __m128i*)(blk + 4 + c));
      __m128i b1 = _mm_loadl_epi64((const __m128i*)(blk + 4 + c + 8));
      vs0 = llb_cpu_fma256(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b0)), _mm256_loadu_ps(xp + c),     vs0);
      vs1 = llb_cpu_fma256(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b1)), _mm256_loadu_ps(xp + c + 8), vs1);
    }
    acc += scale * llb_cpu_hsum256(_mm256_add_ps(vs0, vs1));
  }
#elif defined(__ARM_NEON)
  for (int b = 0; b < nb; b++) {
    const uint8_t* blk = kp + (size_t)b * 36u;
    float scale = 0.0f;
    memcpy(&scale, blk, sizeof(float));
    const int8_t* qs = (const int8_t*)(blk + 4u);
    const float* xp = qp + (size_t)b * 32u;
    float32x4_t vs = vdupq_n_f32(0.0f);
    for (int c = 0; c < 32; c += 4) {
      float32x4_t qv = { (float)qs[c], (float)qs[c + 1], (float)qs[c + 2], (float)qs[c + 3] };
      vs = vfmaq_f32(vs, qv, vld1q_f32(xp + c));
    }
    acc += scale * vaddvq_f32(vs);
  }
#else
  for (int b = 0; b < nb; b++) {
    const uint8_t* blk = kp + (size_t)b * 36u;
    float scale = 0.0f;
    memcpy(&scale, blk, sizeof(float));
    const int8_t* qs = (const int8_t*)(blk + 4u);
    const float* xp = qp + (size_t)b * 32u;
    float s = 0.0f;
    for (int j = 0; j < 32; j++) s += (float)qs[j] * xp[j];
    acc += scale * s;
  }
#endif
  return acc;
}

static inline void llb_cpu_serve_q8_36_axpy(float* ov, float al, float pv,
                                            const uint8_t* vp, int head_dim) {
  int nb = head_dim >> 5;
  for (int b = 0; b < nb; b++) {
    const uint8_t* blk = vp + (size_t)b * 36u;
    float scale = 0.0f;
    memcpy(&scale, blk, sizeof(float));
    float w = pv * scale;
    const int8_t* qs = (const int8_t*)(blk + 4u);
    float* op = ov + (size_t)b * 32u;
    for (int j = 0; j < 32; j++) op[j] = op[j] * al + w * (float)qs[j];
  }
}

// ---- CPU Paged Serving Context ----------------------------------------------
typedef struct {
  LlbCpuRuntime* rt;
  int            owns_rt;
  LlbServeKvGeom geom;
  int            max_pages;
  size_t         kv_row_bytes;
  size_t         head_bytes;
  size_t         layer_blk_bytes;

  // Flat uniform paged KV pool per layer: [n_phys_blocks * 16 * kv_row_bytes]
  uint8_t*       paged_k[LLB_CG_MAX_LAYERS];
  uint8_t*       paged_v[LLB_CG_MAX_LAYERS];

  // Logical -> physical page map: [max_slots * max_pages], -1 = unmapped
  int32_t*       page_table;
  int32_t        slot_n_pages[LLB_SERVE_MAX_SLOTS];
  int32_t        slot_pos[LLB_SERVE_MAX_SLOTS];

  // Per-step packed token metadata
  int32_t*       tok_slot;
  int32_t*       tok_pos;
  int32_t*       sel_rows;
  uint8_t*       sel_want;

  // Dedicated striped LM-head buffers (A7: <= LLB_SERVE_LM_STRIPE rows, zero in-place race)
  float*         lm_in;
  float*         logits_batch;
  char           model_name[192];
} LlbCpuServeCtx;

// ---- Parallel Ragged Multi-Slot Paged Attention Worker ----------------------
typedef struct {
  const float*   q;
  const uint8_t* paged_k;
  const uint8_t* paged_v;
  const float*   gate;
  float*         out;
  const int32_t* tok_slot;
  const int32_t* tok_pos;
  const int32_t* page_table;
  int            M;
  int            H;
  int            n_kv;
  int            head_dim;
  int            swa;
  int            is_swa;
  int            kv_fmt;
  int            max_pages;
  int            n_phys_blocks;
  size_t         head_bytes;
} LlbCpuServeAttnJob;

static void llb_cpu_serve_attn_chunk(void* vctx, int i0, int i1) {
  const LlbCpuServeAttnJob* j = (const LlbCpuServeAttnJob*)vctx;
  int grp = j->H / j->n_kv;
  if (grp < 1) grp = 1;
  float scale = 1.0f / sqrtf((float)j->head_dim);
  float ov[256];
  size_t tok_stride_bytes = (size_t)j->n_kv * j->head_bytes;

  for (int idx = i0; idx < i1; idx++) {
    int m = idx / j->H;
    int h = idx % j->H;
    int kh = h / grp;
    int32_t slot = j->tok_slot[m];
    int32_t pos = j->tok_pos[m];
    int32_t k_lo = (j->is_swa && j->swa > 0 && pos + 1 > j->swa) ? (pos + 1 - j->swa) : 0;
    int32_t k_hi = pos + 1;
    const int32_t* pt = j->page_table + (size_t)slot * (size_t)j->max_pages;
    const float* qp = j->q + ((size_t)m * (size_t)j->H + (size_t)h) * (size_t)j->head_dim;

    for (int d = 0; d < j->head_dim; d++) ov[d] = 0.0f;
    float mx = -3.4e38f, lsum = 0.0f;

    for (int32_t t = k_lo; t < k_hi; t++) {
      int32_t lp = t >> 4;
      int32_t bo = t & 15;
      int32_t pb = pt[lp];
      if (pb < 0 || pb >= j->n_phys_blocks) continue;
      size_t t_idx = (size_t)pb * (size_t)LLB_KV_BLOCK_TOK + (size_t)bo;
      size_t byte_off = t_idx * tok_stride_bytes + (size_t)kh * j->head_bytes;
      const uint8_t* kp = j->paged_k + byte_off;
      const uint8_t* vp = j->paged_v + byte_off;

      float dot = 0.0f;
      if (j->kv_fmt == LLB_KV_FMT_Q8_36) {
        dot = llb_cpu_serve_q8_36_dot(qp, kp, j->head_dim);
      } else {
        const uint16_t* kp16 = (const uint16_t*)kp;
        for (int d = 0; d < j->head_dim; d++) dot += qp[d] * llb_cpu_f16_to_f32(kp16[d]);
      }
      dot *= scale;
      float nm = dot > mx ? dot : mx;
      float al = (lsum > 0.0f) ? expf(mx - nm) : 0.0f;
      float pv = expf(dot - nm);

      if (j->kv_fmt == LLB_KV_FMT_Q8_36) {
        llb_cpu_serve_q8_36_axpy(ov, al, pv, vp, j->head_dim);
      } else {
        const uint16_t* vp16 = (const uint16_t*)vp;
        for (int d = 0; d < j->head_dim; d++) ov[d] = ov[d] * al + pv * llb_cpu_f16_to_f32(vp16[d]);
      }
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

// ---- LlbServeEngine Vtable Implementations ----------------------------------
static int llb_cpu_serve_query_kv_geom(void* vctx, LlbServeKvGeom* out_geom) {
  LlbCpuServeCtx* sc = (LlbCpuServeCtx*)vctx;
  if (!sc || !out_geom) return -1;
  *out_geom = sc->geom;
  return 0;
}

static int llb_cpu_serve_set_slot_page_table(void* vctx, int slot,
                                             const int32_t* phys_blocks, int n_pages,
                                             char* err, size_t err_cap) {
  LlbCpuServeCtx* sc = (LlbCpuServeCtx*)vctx;
  if (!sc) { snprintf(err, err_cap, "null cpu serve ctx"); return -1; }
  if (slot < 0 || slot >= sc->geom.max_slots) {
    snprintf(err, err_cap, "slot %d out of range [0,%d)", slot, sc->geom.max_slots);
    return -1;
  }
  if (n_pages < 0 || n_pages > sc->max_pages) {
    snprintf(err, err_cap, "n_pages %d out of range [0,%d]", n_pages, sc->max_pages);
    return -1;
  }
  if (n_pages > 0 && !phys_blocks) {
    snprintf(err, err_cap, "null phys_blocks with n_pages=%d", n_pages);
    return -1;
  }
  for (int p = 0; p < n_pages; p++) {
    if (phys_blocks[p] < 0 || phys_blocks[p] >= sc->geom.n_phys_blocks) {
      snprintf(err, err_cap, "phys_blocks[%d]=%d out of range [0,%d)",
               p, phys_blocks[p], sc->geom.n_phys_blocks);
      return -1;
    }
  }
  int32_t* dst = sc->page_table + (size_t)slot * (size_t)sc->max_pages;
  for (int p = 0; p < n_pages; p++) dst[p] = phys_blocks[p];
  for (int p = n_pages; p < sc->max_pages; p++) dst[p] = -1;
  sc->slot_n_pages[slot] = n_pages;
  return 0;
}

static int llb_cpu_serve_slot_rewind(void* vctx, int slot, int32_t new_pos,
                                     char* err, size_t err_cap) {
  LlbCpuServeCtx* sc = (LlbCpuServeCtx*)vctx;
  if (!sc) { snprintf(err, err_cap, "null cpu serve ctx"); return -1; }
  if (slot < 0 || slot >= sc->geom.max_slots) {
    snprintf(err, err_cap, "slot %d out of range [0,%d)", slot, sc->geom.max_slots);
    return -1;
  }
  if (new_pos < 0 || new_pos > sc->geom.max_ctx) {
    snprintf(err, err_cap, "new_pos %d out of range [0,%d]", new_pos, sc->geom.max_ctx);
    return -1;
  }
  sc->slot_pos[slot] = new_pos;
  if (new_pos == 0) {
    int32_t* dst = sc->page_table + (size_t)slot * (size_t)sc->max_pages;
    for (int p = 0; p < sc->max_pages; p++) dst[p] = -1;
    sc->slot_n_pages[slot] = 0;
  }
  return 0;
}

static int llb_cpu_serve_forward_batch(void* vctx, const LlbServeBatchIn* in,
                                       LlbServeOut* out, char* err, size_t err_cap) {
  LlbCpuServeCtx* sc = (LlbCpuServeCtx*)vctx;
  if (!sc || !sc->rt || !in) { snprintf(err, err_cap, "invalid cpu serve forward args"); return -1; }
  LlbCpuRuntime* rt = sc->rt;
  const LlbCpuArchSpec* sp = &rt->spec;
  const LlbCgHParams* hp = &rt->meta.hp;

  if (in->n_items <= 0 || in->n_items > sc->geom.max_slots ||
      !in->slot_ids || !in->pos0 || !in->m_per_slot || !in->toks || !in->want_logits) {
    snprintf(err, err_cap, "invalid LlbServeBatchIn header (n_items=%d max_slots=%d)",
             in->n_items, sc->geom.max_slots);
    return -1;
  }
  if (in->m_total <= 0 || in->m_total > sc->geom.max_batch_tokens) {
    snprintf(err, err_cap, "invalid m_total=%d (max=%d)", in->m_total, sc->geom.max_batch_tokens);
    return -1;
  }

  // Validate strict slot uniqueness, pos/page bounds, and build flat per-token slot/pos tables
  uint8_t seen[LLB_SERVE_MAX_SLOTS];
  memset(seen, 0, sizeof seen);
  int m_cursor = 0;
  for (int i = 0; i < in->n_items; i++) {
    int32_t slot = in->slot_ids[i];
    int32_t p0 = in->pos0[i];
    int32_t mi = in->m_per_slot[i];
    if (slot < 0 || slot >= sc->geom.max_slots) {
      snprintf(err, err_cap, "slot_ids[%d]=%d out of range", i, slot); return -1;
    }
    if (seen[slot]) {
      snprintf(err, err_cap, "duplicate slot_id=%d in forward_batch", slot); return -1;
    }
    seen[slot] = 1u;
    if (p0 < 0 || mi <= 0 || mi > sc->geom.max_batch_tokens - m_cursor ||
        p0 > sc->geom.max_ctx - mi) {
      snprintf(err, err_cap, "slot %d pos/len OOB (pos0=%d m=%d max_ctx=%d)",
               slot, p0, mi, sc->geom.max_ctx);
      return -1;
    }
    int32_t last_page = (p0 + mi - 1) >> 4;
    if (last_page >= sc->slot_n_pages[slot]) {
      snprintf(err, err_cap, "slot %d missing page %d (mapped=%d)",
               slot, last_page, sc->slot_n_pages[slot]);
      return -1;
    }
    const int32_t* pt = sc->page_table + (size_t)slot * (size_t)sc->max_pages;
    for (int32_t lp = 0; lp <= last_page; lp++) {
      if (pt[lp] < 0 || pt[lp] >= sc->geom.n_phys_blocks) {
        snprintf(err, err_cap, "slot %d unmapped page %d (pb=%d)", slot, lp, pt[lp]);
        return -1;
      }
    }
    for (int32_t k = 0; k < mi; k++) {
      sc->tok_slot[m_cursor + k] = slot;
      sc->tok_pos[m_cursor + k] = p0 + k;
    }
    m_cursor += mi;
  }
  if (m_cursor != in->m_total) {
    snprintf(err, err_cap, "m_total mismatch (%d != sum %d)", in->m_total, m_cursor);
    return -1;
  }

  int M = in->m_total;
  int D = hp->n_embd, FF = hp->n_ff, H = hp->n_head, NKV_H = hp->n_head_kv, HD = hp->head_dim;
  int NQ = H * HD, NKV = NKV_H * HD, V = hp->n_vocab;
  float eps = hp->rms_eps, post_eps = hp->post_norm_eps;

  int n_ge1 = 0, n_eq2 = 0;
  for (int m = 0; m < M; m++) {
    if (in->toks[m] < 0 || in->toks[m] >= V) {
      snprintf(err, err_cap, "toks[%d]=%d out of range [0,%d)", m, in->toks[m], V);
      return -1;
    }
    uint8_t wl = in->want_logits[m];
    if (wl > 2u) {
      snprintf(err, err_cap, "want_logits[%d]=%u invalid (must be 0,1,2)", m, (unsigned)wl);
      return -1;
    }
    if (wl >= 1u) {
      sc->sel_rows[n_ge1] = m;
      sc->sel_want[n_ge1] = wl;
      n_ge1++;
      if (wl == 2u) n_eq2++;
    }
  }
  if (n_ge1 > 0 && (!out || !out->out_argmax)) {
    snprintf(err, err_cap, "out_argmax is NULL with n_ge1=%d", n_ge1); return -1;
  }
  if (n_eq2 > 0 && (!out || !out->out_logits)) {
    snprintf(err, err_cap, "out_logits is NULL with n_eq2=%d", n_eq2); return -1;
  }

  // 1. Embedding Lookup (+ optional embed_norm) & Layer 0 Pre-Attention Norm
  float escale = sp->embed_scale_sqrtd ? sqrtf((float)D) : 1.0f;
  llb_cpu_embed_lookup(&rt->tok_embd, in->toks, sp->embed_norm ? rt->emb_tmp : rt->res, M, D, V, escale);
  if (sp->embed_norm) llb_cpu_rmsnorm(rt->emb_tmp, NULL, rt->res, M, D, eps);
  if (hp->n_layer > 0) {
    llb_cpu_rmsnorm(rt->res, (const float*)rt->layers[0].attn_norm.ptr, rt->x_buf, M, D, eps);
  }

  // 2. Transformer Layers on Packed M = M_total
  size_t tok_stride_bytes = (size_t)NKV_H * sc->head_bytes;
  for (int il = 0; il < hp->n_layer; il++) {
    LlbCpuLayer* L = &rt->layers[il];

    // 2a. QKV (+ optional Gate + QKV Bias)
    llb_cpu_linear(rt, &L->wq, rt->x_buf, rt->q_buf, M, NQ, D);
    llb_cpu_linear(rt, &L->wk, rt->x_buf, rt->k_buf, M, NKV, D);
    llb_cpu_linear(rt, &L->wv, rt->x_buf, rt->v_buf, M, NKV, D);
    if (sp->attn_out_gate) llb_cpu_linear(rt, &L->wgate, rt->x_buf, rt->gate_buf, M, NQ, D);
    if (sp->qkv_bias) {
      if (L->bq.ptr) {
        const float* b = (const float*)L->bq.ptr;
        for (int m = 0; m < M; m++) for (int d = 0; d < NQ; d++) rt->q_buf[(size_t)m * (size_t)NQ + (size_t)d] += b[d];
      }
      if (L->bk.ptr) {
        const float* b = (const float*)L->bk.ptr;
        for (int m = 0; m < M; m++) for (int d = 0; d < NKV; d++) rt->k_buf[(size_t)m * (size_t)NKV + (size_t)d] += b[d];
      }
      if (L->bv.ptr) {
        const float* b = (const float*)L->bv.ptr;
        for (int m = 0; m < M; m++) for (int d = 0; d < NKV; d++) rt->v_buf[(size_t)m * (size_t)NKV + (size_t)d] += b[d];
      }
    }

    // 2b. QK-Norm + Per-Token RoPE + Unified Paged-16 KV Write (FP16 or Q8_36, NO % kv_cap!)
    float l_theta = (L->is_swa && hp->rope_theta_swa > 0.0f) ? hp->rope_theta_swa : hp->rope_theta;
    const float* qnw = sp->qk_norm ? (const float*)L->attn_q_norm.ptr : NULL;
    const float* knw = sp->qk_norm ? (const float*)L->attn_k_norm.ptr : NULL;
    uint8_t* pk_base = sc->paged_k[il];
    uint8_t* pv_base = sc->paged_v[il];

    for (int m = 0; m < M; m++) {
      int32_t slot = sc->tok_slot[m];
      int32_t pos = sc->tok_pos[m];
      int32_t pb = sc->page_table[(size_t)slot * (size_t)sc->max_pages + (size_t)(pos >> 4)];
      size_t t_idx = (size_t)pb * (size_t)LLB_KV_BLOCK_TOK + (size_t)(pos & 15);

      for (int h = 0; h < H; h++) {
        float* qh = rt->q_buf + ((size_t)m * (size_t)H + (size_t)h) * (size_t)HD;
        if (sp->qk_norm) llb_cpu_rmsnorm(qh, qnw, qh, 1, HD, eps);
        if (L->use_rope && sp->rope_style != 2 && l_theta > 0.0f) {
          llb_cpu_apply_rope_vec(qh, HD, (int)pos, sp->rope_style, l_theta);
        }
      }
      for (int kh = 0; kh < NKV_H; kh++) {
        float* k_in = rt->k_buf + ((size_t)m * (size_t)NKV_H + (size_t)kh) * (size_t)HD;
        const float* v_in = rt->v_buf + ((size_t)m * (size_t)NKV_H + (size_t)kh) * (size_t)HD;
        if (sp->qk_norm) llb_cpu_rmsnorm(k_in, knw, k_in, 1, HD, eps);
        if (L->use_rope && sp->rope_style != 2 && l_theta > 0.0f) {
          llb_cpu_apply_rope_vec(k_in, HD, (int)pos, sp->rope_style, l_theta);
        }
        size_t byte_off = t_idx * tok_stride_bytes + (size_t)kh * sc->head_bytes;
        if (sc->geom.kv_fmt == LLB_KV_FMT_Q8_36) {
          llb_cpu_serve_q8_36_quant(k_in, pk_base + byte_off, HD);
          llb_cpu_serve_q8_36_quant(v_in, pv_base + byte_off, HD);
        } else {
          uint16_t* dk = (uint16_t*)(pk_base + byte_off);
          uint16_t* dv = (uint16_t*)(pv_base + byte_off);
          for (int d = 0; d < HD; d++) {
            dk[d] = llb_cpu_f32_to_f16(k_in[d]);
            dv[d] = llb_cpu_f32_to_f16(v_in[d]);
          }
        }
      }
    }

    // 2c. Ragged Multi-Slot Paged Attention (Strict Slot Isolation + Causal + SWA k_lo)
    {
      LlbCpuServeAttnJob aj = {
        rt->q_buf, pk_base, pv_base,
        sp->attn_out_gate ? rt->gate_buf : NULL,
        rt->attn_out,
        sc->tok_slot, sc->tok_pos, sc->page_table,
        M, H, NKV_H, HD, hp->sliding_window, L->is_swa,
        sc->geom.kv_fmt, sc->max_pages, sc->geom.n_phys_blocks, sc->head_bytes
      };
      llb_cpu_parallel_for(&rt->pool, M * H, 1, llb_cpu_serve_attn_chunk, &aj);
    }

    // 2d. O Projection
    llb_cpu_linear(rt, &L->wo, rt->attn_out, rt->sub_out, M, D, NQ);

    // 2e. Residual Add (+ optional post_attention_norm) + Pre-FFN Norm
    if (sp->sandwich_norm) {
      llb_cpu_rmsnorm(rt->sub_out, (const float*)L->attn_post_norm.ptr, rt->emb_tmp, M, D, post_eps);
      for (size_t i = 0; i < (size_t)M * (size_t)D; i++) rt->res[i] += rt->emb_tmp[i];
    } else {
      for (size_t i = 0; i < (size_t)M * (size_t)D; i++) rt->res[i] += rt->sub_out[i];
    }
    llb_cpu_rmsnorm(rt->res, (const float*)L->ffn_norm.ptr, rt->x_buf, M, D, eps);

    // 2f. Dense FFN or MoE FFN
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

    // 2g. Residual Add (+ optional post_ffw_norm) + Next Layer Pre-Attn Norm (or output_norm)
    if (sp->sandwich_norm) {
      llb_cpu_rmsnorm(rt->sub_out, (const float*)L->ffn_post_norm.ptr, rt->emb_tmp, M, D, post_eps);
      for (size_t i = 0; i < (size_t)M * (size_t)D; i++) rt->res[i] += rt->emb_tmp[i];
    } else {
      for (size_t i = 0; i < (size_t)M * (size_t)D; i++) rt->res[i] += rt->sub_out[i];
    }
    const float* next_w = (il + 1 < hp->n_layer)
                              ? (const float*)rt->layers[il + 1].attn_norm.ptr
                              : (const float*)rt->output_norm.ptr;
    llb_cpu_rmsnorm(rt->res, next_w, rt->x_buf, M, D, eps);
  }

  // Advance logical cursors for each active slot slice
  for (int i = 0; i < in->n_items; i++) {
    sc->slot_pos[in->slot_ids[i]] = in->pos0[i] + in->m_per_slot[i];
  }

  // 3. Selective Striped LM-Head (A7: 0 work when n_ge1 == 0; <= LLB_SERVE_LM_STRIPE per stripe!)
  if (n_ge1 == 0) return 0;

  float lscale = sp->has_logit_scale ? hp->logit_scale : 1.0f;
  float scap = sp->has_softcap ? hp->final_logit_softcapping : 0.0f;
  int eq2_cursor = 0;

  for (int s0 = 0; s0 < n_ge1; s0 += LLB_SERVE_LM_STRIPE) {
    int stripe_n = n_ge1 - s0;
    if (stripe_n > LLB_SERVE_LM_STRIPE) stripe_n = LLB_SERVE_LM_STRIPE;

    // Gather selected rows into dedicated lm_in (zero in-place race)
    for (int r = 0; r < stripe_n; r++) {
      int src_m = sc->sel_rows[s0 + r];
      memcpy(sc->lm_in + (size_t)r * (size_t)D,
             rt->x_buf + (size_t)src_m * (size_t)D,
             (size_t)D * sizeof(float));
    }

    llb_cpu_linear(rt, &rt->output, sc->lm_in, sc->logits_batch, stripe_n, V, D);

    for (int r = 0; r < stripe_n; r++) {
      float* row_lg = sc->logits_batch + (size_t)r * (size_t)V;
      float best_v = -3.4e38f;
      int32_t best_i = 0;
      for (int v = 0; v < V; v++) {
        float val = row_lg[v] * lscale;
        if (scap > 0.0f) val = scap * llb_cpu_tanh_safe(val / scap);
        row_lg[v] = val;
        if (v == 0 || val > best_v) {
          best_v = val;
          best_i = v;
        }
      }
      out->out_argmax[s0 + r] = best_i;
      if (sc->sel_want[s0 + r] == 2u) {
        memcpy(out->out_logits + (size_t)eq2_cursor * (size_t)V,
               row_lg,
               (size_t)V * sizeof(float));
        eq2_cursor++;
      }
    }
  }
  return 0;
}

static int llb_cpu_serve_ram_warm_save(void* vctx, const int32_t* phys_blocks, int n_blocks,
                                       void* pinned_dst, size_t dst_bytes,
                                       char* err, size_t err_cap) {
  LlbCpuServeCtx* sc = (LlbCpuServeCtx*)vctx;
  if (!sc) { snprintf(err, err_cap, "null cpu serve ctx"); return -1; }
  if (n_blocks < 0) { snprintf(err, err_cap, "negative n_blocks=%d", n_blocks); return -1; }
  if (n_blocks == 0) return 0;
  if (!phys_blocks || !pinned_dst) { snprintf(err, err_cap, "null warm save pointers"); return -1; }
  size_t bpb = sc->geom.bytes_per_block_all_layers;
  if (bpb == 0u || (size_t)n_blocks > SIZE_MAX / bpb) {
    snprintf(err, err_cap, "warm save size overflow"); return -1;
  }
  size_t need = (size_t)n_blocks * bpb;
  if (dst_bytes < need) {
    snprintf(err, err_cap, "warm save dst_bytes=%zu < required=%zu", dst_bytes, need);
    return -1;
  }
  for (int bi = 0; bi < n_blocks; bi++) {
    if (phys_blocks[bi] < 0 || phys_blocks[bi] >= sc->geom.n_phys_blocks) {
      snprintf(err, err_cap, "warm save phys_blocks[%d]=%d OOB", bi, phys_blocks[bi]);
      return -1;
    }
  }
  uint8_t* dst = (uint8_t*)pinned_dst;
  size_t lb = sc->layer_blk_bytes;
  int nL = sc->geom.n_layers;
  for (int bi = 0; bi < n_blocks; bi++) {
    size_t blk_off = (size_t)phys_blocks[bi] * lb;
    for (int il = 0; il < nL; il++) {
      memcpy(dst, sc->paged_k[il] + blk_off, lb); dst += lb;
      memcpy(dst, sc->paged_v[il] + blk_off, lb); dst += lb;
    }
  }
  return 0;
}

static int llb_cpu_serve_ram_warm_restore(void* vctx, const int32_t* phys_blocks, int n_blocks,
                                          const void* pinned_src, size_t src_bytes,
                                          char* err, size_t err_cap) {
  LlbCpuServeCtx* sc = (LlbCpuServeCtx*)vctx;
  if (!sc) { snprintf(err, err_cap, "null cpu serve ctx"); return -1; }
  if (n_blocks < 0) { snprintf(err, err_cap, "negative n_blocks=%d", n_blocks); return -1; }
  if (n_blocks == 0) return 0;
  if (!phys_blocks || !pinned_src) { snprintf(err, err_cap, "null warm restore pointers"); return -1; }
  size_t bpb = sc->geom.bytes_per_block_all_layers;
  if (bpb == 0u || (size_t)n_blocks > SIZE_MAX / bpb) {
    snprintf(err, err_cap, "warm restore size overflow"); return -1;
  }
  size_t need = (size_t)n_blocks * bpb;
  if (src_bytes < need) {
    snprintf(err, err_cap, "warm restore src_bytes=%zu < required=%zu", src_bytes, need);
    return -1;
  }
  for (int bi = 0; bi < n_blocks; bi++) {
    if (phys_blocks[bi] < 0 || phys_blocks[bi] >= sc->geom.n_phys_blocks) {
      snprintf(err, err_cap, "warm restore phys_blocks[%d]=%d OOB", bi, phys_blocks[bi]);
      return -1;
    }
  }
  const uint8_t* src = (const uint8_t*)pinned_src;
  size_t lb = sc->layer_blk_bytes;
  int nL = sc->geom.n_layers;
  for (int bi = 0; bi < n_blocks; bi++) {
    size_t blk_off = (size_t)phys_blocks[bi] * lb;
    for (int il = 0; il < nL; il++) {
      memcpy(sc->paged_k[il] + blk_off, src, lb); src += lb;
      memcpy(sc->paged_v[il] + blk_off, src, lb); src += lb;
    }
  }
  return 0;
}

static void* llb_cpu_serve_alloc_pinned(void* vctx, size_t bytes) {
  (void)vctx;
  return llb_cpu_serve_alloc_aligned(bytes);
}

static void llb_cpu_serve_free_pinned(void* vctx, void* ptr) {
  (void)vctx;
  free(ptr);
}

static void llb_cpu_serve_vram_usage(void* vctx, uint64_t* out_used_bytes, uint64_t* out_total_bytes) {
  LlbCpuServeCtx* sc = (LlbCpuServeCtx*)vctx;
  uint64_t used = sc ? (sc->geom.vram_weights_bytes + sc->geom.vram_kv_bytes) : 0ull;
  uint64_t total = used;
#if defined(_SC_PHYS_PAGES) && defined(_SC_PAGE_SIZE)
  long pages = sysconf(_SC_PHYS_PAGES);
  long psz = sysconf(_SC_PAGE_SIZE);
  if (pages > 0 && psz > 0) total = (uint64_t)pages * (uint64_t)psz;
#endif
  if (out_used_bytes) *out_used_bytes = used;
  if (out_total_bytes) *out_total_bytes = total;
}

static void llb_cpu_serve_destroy(void* vctx) {
  LlbCpuServeCtx* sc = (LlbCpuServeCtx*)vctx;
  if (!sc) return;
  for (int il = 0; il < LLB_CG_MAX_LAYERS; il++) {
    free(sc->paged_k[il]);
    free(sc->paged_v[il]);
  }
  free(sc->page_table);
  free(sc->tok_slot);
  free(sc->tok_pos);
  free(sc->sel_rows);
  free(sc->sel_want);
  free(sc->lm_in);
  free(sc->logits_batch);
  if (sc->owns_rt && sc->rt) {
    llb_cpu_free(sc->rt);
    free(sc->rt);
  }
  free(sc);
}

// ---- Engine Attachment & Standalone GGUF Initialization ---------------------
static inline int llb_cpu_serve_attach(LlbCpuRuntime* rt, int owns_rt,
                                       const LlbServeConfig* cfg_in,
                                       LlbServeEngine* out_engine,
                                       char* err, size_t err_cap) {
  if (!rt || !out_engine) {
    snprintf(err, err_cap, "null rt or out_engine");
    return -1;
  }
  LlbServeConfig cfg = cfg_in ? *cfg_in : llb_serve_config_default();
  const LlbCgHParams* hp = &rt->meta.hp;
  if (hp->n_layer <= 0 || hp->n_layer > LLB_CG_MAX_LAYERS) {
    snprintf(err, err_cap, "invalid n_layer=%d", hp->n_layer);
    return -1;
  }
  int kv_fmt = cfg.kv_fmt;
  if (kv_fmt != LLB_KV_FMT_FP16 && kv_fmt != LLB_KV_FMT_Q8_36) {
    snprintf(err, err_cap, "unsupported kv_fmt=%d", kv_fmt);
    return -1;
  }
  int max_slots = cfg.max_batch > 0 ? cfg.max_batch : 8;
  if (max_slots > LLB_SERVE_MAX_SLOTS) max_slots = LLB_SERVE_MAX_SLOTS;
  int max_ctx = (rt->ctx_cap > 0) ? rt->ctx_cap : 4096;
  if (hp->n_ctx > 0 && max_ctx > hp->n_ctx) max_ctx = hp->n_ctx;
  if (max_ctx < LLB_KV_BLOCK_TOK) max_ctx = LLB_KV_BLOCK_TOK;
  int max_pages = (max_ctx + LLB_KV_BLOCK_TOK - 1) / LLB_KV_BLOCK_TOK;

  size_t row_bytes = llb_serve_kv_row_bytes(kv_fmt, hp->n_head_kv, hp->head_dim);
  size_t bpb = llb_serve_kv_block_bytes(kv_fmt, hp->n_layer, hp->n_head_kv, hp->head_dim);
  if (row_bytes == 0u || bpb == 0u) {
    snprintf(err, err_cap, "invalid KV geometry (n_head_kv=%d head_dim=%d)",
             hp->n_head_kv, hp->head_dim);
    return -1;
  }
  size_t layer_blk_bytes = (size_t)LLB_KV_BLOCK_TOK * row_bytes;
  size_t head_bytes = row_bytes / (size_t)hp->n_head_kv;

  // Release unused contiguous KV arrays when owning runtime to avoid double RAM footprint
  if (owns_rt) {
    for (int il = 0; il < hp->n_layer; il++) {
      free(rt->layers[il].kv_k); rt->layers[il].kv_k = NULL;
      free(rt->layers[il].kv_v); rt->layers[il].kv_v = NULL;
    }
  }

  // Size physical paged KV block pool
  uint64_t cap_bytes = (cfg.kv_mem_mb > 0)
                           ? ((uint64_t)cfg.kv_mem_mb << 20)
                           : (2048ull << 20);
  uint64_t cap_blocks = cap_bytes / (uint64_t)bpb;
  uint64_t want_blocks = (uint64_t)max_slots * (uint64_t)max_pages + (uint64_t)max_pages;
  uint64_t n_blocks_u = (want_blocks < cap_blocks) ? want_blocks : cap_blocks;
  if (n_blocks_u == 0ull || n_blocks_u > (uint64_t)INT_MAX) {
    snprintf(err, err_cap, "KV budget (%llu B) insufficient for even 1 paged block (%zu B)",
             (unsigned long long)cap_bytes, bpb);
    return -1;
  }
  int n_phys_blocks = (int)n_blocks_u;

  LlbCpuServeCtx* sc = (LlbCpuServeCtx*)calloc(1, sizeof(LlbCpuServeCtx));
  if (!sc) { snprintf(err, err_cap, "oom LlbCpuServeCtx"); return -1; }
  sc->rt = rt;
  sc->owns_rt = owns_rt;
  sc->max_pages = max_pages;
  sc->kv_row_bytes = row_bytes;
  sc->head_bytes = head_bytes;
  sc->layer_blk_bytes = layer_blk_bytes;

  size_t per_layer_bytes = (size_t)n_phys_blocks * layer_blk_bytes;
  for (int il = 0; il < hp->n_layer; il++) {
    sc->paged_k[il] = (uint8_t*)llb_cpu_serve_alloc_aligned(per_layer_bytes);
    sc->paged_v[il] = (uint8_t*)llb_cpu_serve_alloc_aligned(per_layer_bytes);
    if (!sc->paged_k[il] || !sc->paged_v[il]) {
      snprintf(err, err_cap, "oom paged CPU KV pool at layer %d (%zu B)", il, per_layer_bytes);
      sc->owns_rt = 0;
      llb_cpu_serve_destroy(sc);
      return -1;
    }
    memset(sc->paged_k[il], 0, per_layer_bytes);
    memset(sc->paged_v[il], 0, per_layer_bytes);
  }

  size_t pt_cnt = (size_t)max_slots * (size_t)max_pages;
  sc->page_table   = (int32_t*)malloc(pt_cnt * sizeof(int32_t));
  sc->tok_slot     = (int32_t*)calloc((size_t)LLB_CPU_M_MAX, sizeof(int32_t));
  sc->tok_pos      = (int32_t*)calloc((size_t)LLB_CPU_M_MAX, sizeof(int32_t));
  sc->sel_rows     = (int32_t*)calloc((size_t)LLB_CPU_M_MAX, sizeof(int32_t));
  sc->sel_want     = (uint8_t*)calloc((size_t)LLB_CPU_M_MAX, sizeof(uint8_t));
  sc->lm_in        = (float*)llb_cpu_serve_alloc_aligned((size_t)LLB_SERVE_LM_STRIPE * (size_t)hp->n_embd * sizeof(float));
  sc->logits_batch = (float*)llb_cpu_serve_alloc_aligned((size_t)LLB_SERVE_LM_STRIPE * (size_t)hp->n_vocab * sizeof(float));
  if (!sc->page_table || !sc->tok_slot || !sc->tok_pos || !sc->sel_rows ||
      !sc->sel_want || !sc->lm_in || !sc->logits_batch) {
    snprintf(err, err_cap, "oom CPU serve scratch buffers");
    sc->owns_rt = 0;
    llb_cpu_serve_destroy(sc);
    return -1;
  }
  for (size_t i = 0; i < pt_cnt; i++) sc->page_table[i] = -1;

  sc->geom.n_layers                   = hp->n_layer;
  sc->geom.n_vocab                    = hp->n_vocab;
  sc->geom.n_head_kv                  = hp->n_head_kv;
  sc->geom.head_dim                   = hp->head_dim;
  sc->geom.value_head_dim             = hp->value_head_dim;
  sc->geom.sliding_window             = hp->sliding_window;
  sc->geom.is_moe                     = (rt->n_experts > 0) ? 1 : 0;
  sc->geom.kv_fmt                     = kv_fmt;
  sc->geom.kv_block_tok               = LLB_KV_BLOCK_TOK;
  sc->geom.n_phys_blocks              = n_phys_blocks;
  sc->geom.max_slots                  = max_slots;
  sc->geom.max_ctx                    = max_ctx;
  sc->geom.max_batch_tokens           = LLB_CPU_M_MAX;
  sc->geom.has_b1_graph               = 0;
  sc->geom.has_dflash                 = 0;
  sc->geom.bytes_per_block_all_layers = bpb;
  sc->geom.vram_weights_bytes         = (uint64_t)rt->map_size;
  sc->geom.vram_kv_bytes              = (uint64_t)n_phys_blocks * (uint64_t)bpb;

  snprintf(sc->model_name, sizeof sc->model_name, "%s",
           hp->name[0] ? hp->name : (rt->spec.name ? rt->spec.name : "cpu-model"));

  memset(out_engine, 0, sizeof *out_engine);
  out_engine->ctx                 = sc;
  out_engine->backend_name        = rt->spec.backend_name ? rt->spec.backend_name : "intel";
  out_engine->device_name         = rt->device_name;
  out_engine->model_name          = sc->model_name;
  out_engine->gguf_arch           = hp->arch[0] ? hp->arch : rt->spec.gguf_arch;
  out_engine->chat_prefix         = rt->spec.chat_prefix;
  out_engine->chat_suffix         = rt->spec.chat_suffix;
  out_engine->gguf_meta           = &rt->meta;
  out_engine->query_kv_geom       = llb_cpu_serve_query_kv_geom;
  out_engine->set_slot_page_table = llb_cpu_serve_set_slot_page_table;
  out_engine->slot_rewind         = llb_cpu_serve_slot_rewind;
  out_engine->forward_batch       = llb_cpu_serve_forward_batch;
  out_engine->decode_b1_graph     = NULL;
  out_engine->ram_warm_save       = llb_cpu_serve_ram_warm_save;
  out_engine->ram_warm_restore    = llb_cpu_serve_ram_warm_restore;
  out_engine->alloc_pinned        = llb_cpu_serve_alloc_pinned;
  out_engine->free_pinned         = llb_cpu_serve_free_pinned;
  out_engine->vram_usage          = llb_cpu_serve_vram_usage;
  out_engine->destroy             = llb_cpu_serve_destroy;
  out_engine->dflash_propose      = NULL;
  return 0;
}

static inline int llb_cpu_serve_init_gguf(const LlbCpuArchSpec* spec,
                                          const LlbScheduleSpec* sched,
                                          const char* gguf_path,
                                          int ctx_cap, int req_threads,
                                          const LlbServeConfig* cfg,
                                          LlbServeEngine* out_engine,
                                          char* err, size_t err_cap) {
  LlbCpuRuntime* rt = (LlbCpuRuntime*)calloc(1, sizeof(LlbCpuRuntime));
  if (!rt) { snprintf(err, err_cap, "oom LlbCpuRuntime"); return -1; }
  if (llb_cpu_init(rt, spec, sched, gguf_path, ctx_cap, req_threads, err, err_cap) != 0) {
    llb_cpu_free(rt);
    free(rt);
    return -1;
  }
  if (llb_cpu_serve_attach(rt, 1, cfg, out_engine, err, err_cap) != 0) {
    llb_cpu_free(rt);
    free(rt);
    return -1;
  }
  return 0;
}

#endif // LLB_COMMON_CPU_SERVE_H
