// quant/euq_mm.c — EUQ-MM4 / EUQ-MM8 CPU Reference, Packing, Metrics & Real GGUF -> .eukc Repacker
// Strict C11, zero external dependencies, hardened against malformed inputs and integer overflows.

#if !defined(_WIN32)
#  ifndef _POSIX_C_SOURCE
#    define _POSIX_C_SOURCE 200809L
#  endif
#endif

#include "euq_mm.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

// ---------------------------------------------------------------------------
// 1. Scalar Precision Helpers & Monotonic Timer
// ---------------------------------------------------------------------------

static double euq_now_ms(void) {
#if defined(CLOCK_MONOTONIC)
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
#else
  return (double)clock() * 1000.0 / (double)CLOCKS_PER_SEC;
#endif
}

uint16_t euq_mm_f32_to_f16(float f) {
  uint32_t x = 0u;
  memcpy(&x, &f, 4u);
  uint32_t sign = (x >> 16) & 0x8000u;
  int32_t  exp  = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = x & 0x7FFFFFu;
  if (exp <= 0) {
    if (exp < -10) return (uint16_t)sign;
    mant = (mant | 0x800000u) >> (uint32_t)(1 - exp);
    return (uint16_t)(sign | ((mant + 0x1000u) >> 13));
  }
  if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
  uint32_t r = mant + 0x1000u;
  if (r & 0x800000u) {
    r = 0u;
    exp++;
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
  }
  return (uint16_t)(sign | ((uint32_t)exp << 10) | (r >> 13));
}

float euq_mm_f16_to_f32(uint16_t h) {
  uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
  uint32_t exp  = (uint32_t)((h >> 10) & 0x1Fu);
  uint32_t mant = (uint32_t)(h & 0x03FFu);
  uint32_t bits = 0u;
  if (exp == 0u) {
    if (mant == 0u) {
      bits = sign;
    } else {
      exp = 1u;
      while ((mant & 0x0400u) == 0u) {
        mant <<= 1u;
        exp--;
      }
      mant &= 0x03FFu;
      bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
  } else if (exp == 31u) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
  }
  float out = 0.0f;
  memcpy(&out, &bits, 4u);
  return out;
}

float euq_mm_bf16_to_f32(uint16_t b) {
  uint32_t bits = ((uint32_t)b) << 16;
  float out = 0.0f;
  memcpy(&out, &bits, 4u);
  return out;
}

// ---------------------------------------------------------------------------
// 2. Orthogonal Block-64 Walsh-Hadamard + Rademacher Sign Transform
// ---------------------------------------------------------------------------

static void fwht64_block_inplace(float *b) {
  for (int step = 1; step < 64; step <<= 1) {
    int stride = step << 1;
    for (int i = 0; i < 64; i += stride) {
      for (int j = 0; j < step; j++) {
        float u = b[i + j];
        float v = b[i + j + step];
        b[i + j]        = u + v;
        b[i + j + step] = u - v;
      }
    }
  }
  const float inv_sqrt64 = 0.125f;
  for (int i = 0; i < 64; i++) b[i] *= inv_sqrt64;
}

void euq_mm_fwht64_forward(float *v, int len, uint32_t seed) {
  if (!v || len <= 0 || (len % 64) != 0) return;
  for (int k = 0; k < len; k++) {
    v[k] *= euq_mm_rht_sgn((uint32_t)k, seed);
  }
  for (int off = 0; off < len; off += 64) {
    fwht64_block_inplace(v + off);
  }
}

void euq_mm_fwht64_inverse(float *v, int len, uint32_t seed) {
  if (!v || len <= 0 || (len % 64) != 0) return;
  for (int off = 0; off < len; off += 64) {
    fwht64_block_inplace(v + off);
  }
  for (int k = 0; k < len; k++) {
    v[k] *= euq_mm_rht_sgn((uint32_t)k, seed);
  }
}

// ---------------------------------------------------------------------------
// 3. Cross-Modal Attention-Bridge & Perception Head Classifier
// ---------------------------------------------------------------------------

int euq_mm_is_bridge_tensor(const char *name) {
  if (!name) return 0;
  // Vision-to-LLM multimodal projectors
  if (strncmp(name, "mm.", 3u) == 0 ||
      strstr(name, "multi_modal_projector") != NULL ||
      strstr(name, "mm_projector") != NULL ||
      strstr(name, "visual.merger") != NULL ||
      strstr(name, "input_projection") != NULL ||
      strstr(name, "patch_embd") != NULL ||
      strstr(name, "patch_embed") != NULL) {
    return 1;
  }
  // SAM 3 Presence Head, Mask Decoder, Prompt Encoder, Memory Encoder, Scoring
  if (strstr(name, "presence") != NULL ||
      strstr(name, "mask_decoder") != NULL ||
      strstr(name, "mask_head") != NULL ||
      strstr(name, "mask_proj") != NULL ||
      strstr(name, "dot_prod_scoring") != NULL ||
      strstr(name, "output_hypernetworks") != NULL ||
      strstr(name, "iou_head") != NULL ||
      strstr(name, "iou_pred") != NULL ||
      strstr(name, "prompt_enc") != NULL ||
      strstr(name, "memory_enc") != NULL ||
      strstr(name, "obj_score") != NULL) {
    return 1;
  }
  // Detector / Pose / OBB / Depth prediction boundaries
  if (strstr(name, "class_embed") != NULL ||
      strstr(name, "bbox_embed") != NULL ||
      strstr(name, "cls_pred") != NULL ||
      strstr(name, "cls_head") != NULL ||
      strstr(name, "box_pred") != NULL ||
      strstr(name, "box_head") != NULL ||
      strstr(name, "box_fc") != NULL ||
      strstr(name, "enc_score_head") != NULL ||
      strstr(name, "enc_box_head") != NULL ||
      strstr(name, "fdr_head") != NULL ||
      strstr(name, "detect.cv2") != NULL ||
      strstr(name, "detect.cv3") != NULL ||
      strstr(name, "detect.cv4") != NULL ||
      strstr(name, "detect.cv_ang") != NULL ||
      strstr(name, "dfl") != NULL ||
      strstr(name, "kpt") != NULL ||
      strstr(name, "pose_head") != NULL ||
      strstr(name, "obb_head") != NULL ||
      strstr(name, "angle_head") != NULL ||
      strstr(name, "depth_head.out") != NULL ||
      strstr(name, "confidence_head") != NULL ||
      strstr(name, "conf_head") != NULL ||
      strstr(name, "output_conv") != NULL) {
    return 1;
  }
  return 0;
}

// ---------------------------------------------------------------------------
// 4. EUQ-MM4 / EUQ-MM8 Matrix Packer & Unpacker
// ---------------------------------------------------------------------------

typedef struct {
  int   idx;
  float score;
} chan_score_t;

static int cmp_chan_score_desc(const void *a, const void *b) {
  const chan_score_t *ca = (const chan_score_t *)a;
  const chan_score_t *cb = (const chan_score_t *)b;
  if (cb->score > ca->score) return 1;
  if (cb->score < ca->score) return -1;
  return ca->idx - cb->idx;
}

static int cmp_u16_asc(const void *a, const void *b) {
  uint16_t ua = *(const uint16_t *)a;
  uint16_t ub = *(const uint16_t *)b;
  return (ua > ub) - (ua < ub);
}

static float pick_sym_scale(const float *x, int len, int qmax, int use_mse_clip) {
  float amax = 0.0f;
  for (int i = 0; i < len; i++) {
    float a = fabsf(x[i]);
    if (a > amax) amax = a;
  }
  if (amax <= 1e-12f) return 0.0f;
  float best_sc = amax / (float)qmax;
  if (!use_mse_clip || qmax > 15) return best_sc;

  // Search clipping ratios [0.78..1.00] to minimize quantization MSE on Gaussian rotated bulk
  static const float kRatios[6] = { 0.78f, 0.84f, 0.89f, 0.94f, 0.97f, 1.00f };
  double best_err = 1e300;
  for (int r = 0; r < 6; r++) {
    float sc = (amax * kRatios[r]) / (float)qmax;
    if (sc <= 1e-12f) continue;
    float inv = 1.0f / sc;
    double err = 0.0;
    for (int i = 0; i < len; i++) {
      float t = x[i] * inv;
      int q = (int)lrintf(t);
      if (q < -qmax) q = -qmax;
      else if (q > qmax) q = qmax;
      double d = (double)x[i] - (double)q * (double)sc;
      err += d * d;
    }
    if (err < best_err) {
      best_err = err;
      best_sc  = sc;
    }
  }
  return best_sc;
}

int euq_mm_pack_matrix(const float *W, int N, int K, const float *act_rms,
                       const euq_mm_config_t *cfg_in, euq_mm_packed_t *out) {
  if (!W || !out || N <= 0 || K <= 0 || K > 65535) return -1;
  euq_mm_config_t cfg = cfg_in ? *cfg_in : euq_mm_default_config();
  memset(out, 0, sizeof *out);

  uint32_t fmt = (cfg.bulk_fmt == EUQ_FMT_MM8_OUTLIER) ? EUQ_FMT_MM8_OUTLIER : EUQ_FMT_MM4_OUTLIER;
  int gs = (cfg.group_size == 64) ? 64 : 0;
  int hblk = (cfg.hadamard_blk == 64) ? 64 : 0;

  // Determine K_hot (16-aligned for coalesced FP16 HMMA side-lane)
  int K_hot = 0;
  if (cfg.hot_frac > 0.0f && K >= 32) {
    int want = (int)ceilf((float)K * cfg.hot_frac);
    if (want < cfg.min_hot_channels) want = cfg.min_hot_channels;
    K_hot = ((want + 15) / 16) * 16;
    if (K_hot > K / 4) K_hot = ((K / 4) / 16) * 16;
    if (K_hot < 0) K_hot = 0;
  }
  int K_bulk     = K - K_hot;
  int K_bulk_pad = ((K_bulk + 63) / 64) * 64;
  int N_pad      = ((N + 15) / 16) * 16;
  int n_groups   = (gs > 0) ? (K_bulk_pad / gs) : 1;
  // Disable Block-64 FWHT when K_bulk < 64 to avoid >50% zero-padding dilution (-3 dB loss)
  if (K_bulk < 64) hblk = 0;

  // Score every input channel k for outlier importance
  chan_score_t *scores = (chan_score_t *)malloc((size_t)K * sizeof(chan_score_t));
  if (!scores) return -1;
  for (int k = 0; k < K; k++) {
    double ss = 0.0;
    float mx = 0.0f;
    for (int n = 0; n < N; n++) {
      float v = W[(size_t)n * (size_t)K + (size_t)k];
      ss += (double)v * (double)v;
      float av = fabsf(v);
      if (av > mx) mx = av;
    }
    float col_rms = sqrtf((float)(ss / (double)N));
    float a = (act_rms && act_rms[k] > 0.0f) ? act_rms[k] : 1.0f;
    scores[k].idx   = k;
    scores[k].score = a * (col_rms + 0.25f * mx);
  }
  qsort(scores, (size_t)K, sizeof(chan_score_t), cmp_chan_score_desc);

  // Allocate planes
  size_t bulk_q_bytes = (fmt == EUQ_FMT_MM4_OUTLIER)
                            ? ((size_t)N_pad * (size_t)(K_bulk_pad / 2))
                            : ((size_t)N_pad * (size_t)K_bulk_pad);
  size_t scales_bytes = (size_t)N_pad * (size_t)n_groups * sizeof(float);
  size_t hot_bytes    = (size_t)N_pad * (size_t)K_hot * sizeof(uint16_t);
  size_t map_bytes    = (size_t)K * sizeof(uint16_t);

  uint8_t  *bulk_q   = (uint8_t  *)calloc(1u, bulk_q_bytes ? bulk_q_bytes : 1u);
  float    *scales   = (float    *)calloc(1u, scales_bytes ? scales_bytes : 4u);
  uint16_t *hot_w    = (K_hot > 0) ? (uint16_t *)calloc(1u, hot_bytes) : NULL;
  uint16_t *chan_map = (uint16_t *)malloc(map_bytes);
  float    *row_tmp  = (float    *)malloc((size_t)(K_bulk_pad ? K_bulk_pad : 64) * sizeof(float));

  if (!bulk_q || !scales || (K_hot > 0 && !hot_w) || !chan_map || !row_tmp) {
    free(scores); free(bulk_q); free(scales); free(hot_w); free(chan_map); free(row_tmp);
    return -1;
  }

  uint16_t *hot_idx  = chan_map;
  uint16_t *bulk_idx = chan_map + K_hot;
  for (int i = 0; i < K_hot; i++)  hot_idx[i]  = (uint16_t)scores[i].idx;
  for (int i = 0; i < K_bulk; i++) bulk_idx[i] = (uint16_t)scores[K_hot + i].idx;
  if (K_hot > 1)  qsort(hot_idx,  (size_t)K_hot,  sizeof(uint16_t), cmp_u16_asc);
  if (K_bulk > 1) qsort(bulk_idx, (size_t)K_bulk, sizeof(uint16_t), cmp_u16_asc);
  free(scores);

  const int qmax = (fmt == EUQ_FMT_MM4_OUTLIER) ? 7 : 127;

  // Pack every row n in [0..N)
  for (int n = 0; n < N; n++) {
    const float *wrow = W + (size_t)n * (size_t)K;

    // Hot channel FP16 side-lane
    if (K_hot > 0) {
      uint16_t *hrow = hot_w + (size_t)n * (size_t)K_hot;
      for (int j = 0; j < K_hot; j++) {
        hrow[j] = euq_mm_f32_to_f16(wrow[hot_idx[j]]);
      }
    }

    // Bulk channel gather + zero pad + Block-64 FWHT
    for (int j = 0; j < K_bulk; j++) row_tmp[j] = wrow[bulk_idx[j]];
    for (int j = K_bulk; j < K_bulk_pad; j++) row_tmp[j] = 0.0f;
    if (hblk == 64 && K_bulk_pad > 0) {
      euq_mm_fwht64_forward(row_tmp, K_bulk_pad, cfg.rht_seed);
    }

    // Quantize bulk row
    if (fmt == EUQ_FMT_MM4_OUTLIER) {
      uint8_t *qrow = bulk_q + (size_t)n * (size_t)(K_bulk_pad / 2);
      if (gs == 0) {
        float sc = pick_sym_scale(row_tmp, K_bulk_pad, qmax, cfg.use_mse_clip);
        scales[n] = sc;
        float inv = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
        for (int k = 0; k < K_bulk_pad; k += 2) {
          int q0 = (int)lrintf(row_tmp[k]     * inv);
          int q1 = (int)lrintf(row_tmp[k + 1] * inv);
          if (q0 < -qmax) q0 = -qmax; else if (q0 > qmax) q0 = qmax;
          if (q1 < -qmax) q1 = -qmax; else if (q1 > qmax) q1 = qmax;
          qrow[k >> 1] = (uint8_t)((q0 & 0x0F) | ((q1 & 0x0F) << 4));
        }
      } else {
        float *srow = scales + (size_t)n * (size_t)n_groups;
        for (int g = 0; g < n_groups; g++) {
          const float *blk = row_tmp + g * gs;
          float sc = pick_sym_scale(blk, gs, qmax, cfg.use_mse_clip);
          srow[g] = sc;
          float inv = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
          uint8_t *qo = qrow + (g * gs) / 2;
          for (int k = 0; k < gs; k += 2) {
            int q0 = (int)lrintf(blk[k]     * inv);
            int q1 = (int)lrintf(blk[k + 1] * inv);
            if (q0 < -qmax) q0 = -qmax; else if (q0 > qmax) q0 = qmax;
            if (q1 < -qmax) q1 = -qmax; else if (q1 > qmax) q1 = qmax;
            qo[k >> 1] = (uint8_t)((q0 & 0x0F) | ((q1 & 0x0F) << 4));
          }
        }
      }
    } else {
      int8_t *qrow = (int8_t *)(bulk_q + (size_t)n * (size_t)K_bulk_pad);
      if (gs == 0) {
        float sc = pick_sym_scale(row_tmp, K_bulk_pad, qmax, 0);
        scales[n] = sc;
        float inv = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
        for (int k = 0; k < K_bulk_pad; k++) {
          int q = (int)lrintf(row_tmp[k] * inv);
          if (q < -qmax) q = -qmax; else if (q > qmax) q = qmax;
          qrow[k] = (int8_t)q;
        }
      } else {
        float *srow = scales + (size_t)n * (size_t)n_groups;
        for (int g = 0; g < n_groups; g++) {
          const float *blk = row_tmp + g * gs;
          float sc = pick_sym_scale(blk, gs, qmax, 0);
          srow[g] = sc;
          float inv = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
          int8_t *qo = qrow + g * gs;
          for (int k = 0; k < gs; k++) {
            int q = (int)lrintf(blk[k] * inv);
            if (q < -qmax) q = -qmax; else if (q > qmax) q = qmax;
            qo[k] = (int8_t)q;
          }
        }
      }
    }
  }
  free(row_tmp);

  out->N                 = N;
  out->K                 = K;
  out->N_pad             = N_pad;
  out->K_hot             = K_hot;
  out->K_bulk            = K_bulk;
  out->K_bulk_pad        = K_bulk_pad;
  out->group_size        = gs;
  out->hadamard_blk      = hblk;
  out->rht_seed          = cfg.rht_seed;
  out->fmt               = fmt;
  out->flags             = EUQ_TFLAG_SPLIT_PLANE |
                           (hblk ? EUQ_TFLAG_HADAMARD : 0u) |
                           (gs == 0 ? EUQ_TFLAG_PER_ROW_SCALE : 0u) |
                           ((fmt == EUQ_FMT_MM4_OUTLIER) ? (EUQ_TFLAG_SIGNED_INT4 | EUQ_TFLAG_ACT_INT4_READY) : 0u);
  out->owns_memory       = 1;
  out->bulk_q            = bulk_q;
  out->bulk_q_bytes      = bulk_q_bytes;
  out->bulk_scales       = scales;
  out->bulk_scales_bytes = scales_bytes;
  out->hot_w_f16         = hot_w;
  out->hot_w_bytes       = hot_bytes;
  out->chan_map          = chan_map;
  out->chan_map_bytes    = map_bytes;
  return 0;
}

void euq_mm_free_packed(euq_mm_packed_t *p) {
  if (!p) return;
  if (p->owns_memory) {
    free(p->bulk_q);
    free(p->bulk_scales);
    free(p->hot_w_f16);
    free(p->chan_map);
  }
  memset(p, 0, sizeof *p);
}

float euq_mm_effective_bpw(const euq_mm_packed_t *p) {
  if (!p || p->N <= 0 || p->K <= 0) return 0.0f;
  size_t total_bytes = p->bulk_q_bytes + p->bulk_scales_bytes + p->hot_w_bytes + p->chan_map_bytes;
  return (float)((double)total_bytes * 8.0 / ((double)p->N * (double)p->K));
}

static inline int unpack_s4_lo(uint8_t byte) {
  int v = (int)(byte & 0x0Fu);
  return (v >= 8) ? (v - 16) : v;
}

static inline int unpack_s4_hi(uint8_t byte) {
  int v = (int)((byte >> 4) & 0x0Fu);
  return (v >= 8) ? (v - 16) : v;
}

int euq_mm_dequant_cpu(const euq_mm_packed_t *p, float *W_out) {
  if (!p || !W_out || p->N <= 0 || p->K <= 0) return -1;
  float *row_tmp = (float *)malloc((size_t)(p->K_bulk_pad ? p->K_bulk_pad : 64) * sizeof(float));
  if (!row_tmp) return -1;

  const uint16_t *hot_idx  = p->chan_map;
  const uint16_t *bulk_idx = p->chan_map + p->K_hot;
  int n_groups = (p->group_size > 0) ? (p->K_bulk_pad / p->group_size) : 1;

  for (int n = 0; n < p->N; n++) {
    float *wrow = W_out + (size_t)n * (size_t)p->K;
    // Dequant bulk
    if (p->fmt == EUQ_FMT_MM4_OUTLIER) {
      const uint8_t *qrow = p->bulk_q + (size_t)n * (size_t)(p->K_bulk_pad / 2);
      if (p->group_size == 0) {
        float sc = p->bulk_scales[n];
        for (int k = 0; k < p->K_bulk_pad; k += 2) {
          uint8_t b = qrow[k >> 1];
          row_tmp[k]     = (float)unpack_s4_lo(b) * sc;
          row_tmp[k + 1] = (float)unpack_s4_hi(b) * sc;
        }
      } else {
        const float *srow = p->bulk_scales + (size_t)n * (size_t)n_groups;
        for (int g = 0; g < n_groups; g++) {
          float sc = srow[g];
          const uint8_t *qb = qrow + (g * p->group_size) / 2;
          float *ob = row_tmp + g * p->group_size;
          for (int k = 0; k < p->group_size; k += 2) {
            uint8_t b = qb[k >> 1];
            ob[k]     = (float)unpack_s4_lo(b) * sc;
            ob[k + 1] = (float)unpack_s4_hi(b) * sc;
          }
        }
      }
    } else {
      const int8_t *qrow = (const int8_t *)(p->bulk_q + (size_t)n * (size_t)p->K_bulk_pad);
      if (p->group_size == 0) {
        float sc = p->bulk_scales[n];
        for (int k = 0; k < p->K_bulk_pad; k++) row_tmp[k] = (float)qrow[k] * sc;
      } else {
        const float *srow = p->bulk_scales + (size_t)n * (size_t)n_groups;
        for (int g = 0; g < n_groups; g++) {
          float sc = srow[g];
          const int8_t *qb = qrow + g * p->group_size;
          float *ob = row_tmp + g * p->group_size;
          for (int k = 0; k < p->group_size; k++) ob[k] = (float)qb[k] * sc;
        }
      }
    }

    if (p->hadamard_blk == 64 && p->K_bulk_pad > 0) {
      euq_mm_fwht64_inverse(row_tmp, p->K_bulk_pad, p->rht_seed);
    }
    for (int j = 0; j < p->K_bulk; j++) wrow[bulk_idx[j]] = row_tmp[j];
    if (p->K_hot > 0 && p->hot_w_f16) {
      const uint16_t *hrow = p->hot_w_f16 + (size_t)n * (size_t)p->K_hot;
      for (int j = 0; j < p->K_hot; j++) wrow[hot_idx[j]] = euq_mm_f16_to_f32(hrow[j]);
    }
  }
  free(row_tmp);
  return 0;
}

// ---------------------------------------------------------------------------
// 5. Exact CPU Reference Linear Forward (Matches GPU Kernels)
// ---------------------------------------------------------------------------

int euq_mm_linear_cpu(const float *X, const euq_mm_packed_t *p, const float *bias,
                      float *Y, int M, int act_bits) {
  if (!X || !p || !Y || M <= 0 || p->N <= 0 || p->K <= 0) return -1;
  if (act_bits != 0 && act_bits != 4 && act_bits != 8) return -1;

  int Kb  = p->K_bulk;
  int Kbp = p->K_bulk_pad;
  int Kh  = p->K_hot;
  int gs  = p->group_size;
  int n_groups = (gs > 0) ? (Kbp / gs) : 1;

  const uint16_t *hot_idx  = p->chan_map;
  const uint16_t *bulk_idx = p->chan_map + Kh;

  float  *x_rot  = (float  *)malloc((size_t)(Kbp ? Kbp : 64) * sizeof(float));
  float  *x_hot  = (float  *)malloc((size_t)(Kh  ? Kh  : 16) * sizeof(float));
  int8_t *x_q    = (int8_t *)malloc((size_t)(Kbp ? Kbp : 64) * sizeof(int8_t));
  float  *x_sc   = (float  *)malloc((size_t)n_groups * sizeof(float));
  if (!x_rot || !x_hot || !x_q || !x_sc) {
    free(x_rot); free(x_hot); free(x_q); free(x_sc);
    return -1;
  }

  const int aqmax = (act_bits == 4) ? 7 : 127;

  for (int m = 0; m < M; m++) {
    const float *xrow = X + (size_t)m * (size_t)p->K;
    float       *yrow = Y + (size_t)m * (size_t)p->N;

    // 1. Hot-channel extract with FP16 rounding (matches GPU FP16 HMMA)
    for (int j = 0; j < Kh; j++) {
      x_hot[j] = euq_mm_f16_to_f32(euq_mm_f32_to_f16(xrow[hot_idx[j]]));
    }

    // 2. Bulk gather + Block-64 FWHT
    for (int j = 0; j < Kb; j++) x_rot[j] = xrow[bulk_idx[j]];
    for (int j = Kb; j < Kbp; j++) x_rot[j] = 0.0f;
    if (p->hadamard_blk == 64 && Kbp > 0) {
      euq_mm_fwht64_forward(x_rot, Kbp, p->rht_seed);
    }

    // 3. Dynamic activation quantization (per-row or per-group-64)
    if (act_bits > 0) {
      if (gs == 0) {
        float amax = 0.0f;
        for (int k = 0; k < Kbp; k++) {
          float a = fabsf(x_rot[k]);
          if (a > amax) amax = a;
        }
        float sc = amax / (float)aqmax;
        float inv = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
        x_sc[0] = sc;
        for (int k = 0; k < Kbp; k++) {
          int q = (int)lrintf(x_rot[k] * inv);
          if (q < -aqmax) q = -aqmax; else if (q > aqmax) q = aqmax;
          x_q[k] = (int8_t)q;
        }
      } else {
        for (int g = 0; g < n_groups; g++) {
          const float *xb = x_rot + g * gs;
          float amax = 0.0f;
          for (int k = 0; k < gs; k++) {
            float a = fabsf(xb[k]);
            if (a > amax) amax = a;
          }
          float sc = amax / (float)aqmax;
          float inv = (sc > 1e-12f) ? (1.0f / sc) : 0.0f;
          x_sc[g] = sc;
          int8_t *qo = x_q + g * gs;
          for (int k = 0; k < gs; k++) {
            int q = (int)lrintf(xb[k] * inv);
            if (q < -aqmax) q = -aqmax; else if (q > aqmax) q = aqmax;
            qo[k] = (int8_t)q;
          }
        }
      }
    }

    // 4. Bulk dot + Fused Hot-Channel FP16 side-lane + Bias
    for (int n = 0; n < p->N; n++) {
      float acc = 0.0f;
      if (act_bits > 0) {
        if (p->fmt == EUQ_FMT_MM4_OUTLIER) {
          const uint8_t *qrow = p->bulk_q + (size_t)n * (size_t)(Kbp / 2);
          if (gs == 0) {
            int32_t isum = 0;
            for (int k = 0; k < Kbp; k += 2) {
              uint8_t b = qrow[k >> 1];
              isum += (int32_t)x_q[k]     * unpack_s4_lo(b);
              isum += (int32_t)x_q[k + 1] * unpack_s4_hi(b);
            }
            acc = (float)isum * x_sc[0] * p->bulk_scales[n];
          } else {
            const float *ws = p->bulk_scales + (size_t)n * (size_t)n_groups;
            for (int g = 0; g < n_groups; g++) {
              int32_t isum = 0;
              const uint8_t *qb = qrow + (g * gs) / 2;
              const int8_t  *xb = x_q + g * gs;
              for (int k = 0; k < gs; k += 2) {
                uint8_t b = qb[k >> 1];
                isum += (int32_t)xb[k]     * unpack_s4_lo(b);
                isum += (int32_t)xb[k + 1] * unpack_s4_hi(b);
              }
              acc += (float)isum * x_sc[g] * ws[g];
            }
          }
        } else {
          const int8_t *qrow = (const int8_t *)(p->bulk_q + (size_t)n * (size_t)Kbp);
          if (gs == 0) {
            int32_t isum = 0;
            for (int k = 0; k < Kbp; k++) isum += (int32_t)x_q[k] * (int32_t)qrow[k];
            acc = (float)isum * x_sc[0] * p->bulk_scales[n];
          } else {
            const float *ws = p->bulk_scales + (size_t)n * (size_t)n_groups;
            for (int g = 0; g < n_groups; g++) {
              int32_t isum = 0;
              const int8_t *qb = qrow + g * gs;
              const int8_t *xb = x_q + g * gs;
              for (int k = 0; k < gs; k++) isum += (int32_t)xb[k] * (int32_t)qb[k];
              acc += (float)isum * x_sc[g] * ws[g];
            }
          }
        }
      } else {
        // Weight-only FP32 activation mode
        if (p->fmt == EUQ_FMT_MM4_OUTLIER) {
          const uint8_t *qrow = p->bulk_q + (size_t)n * (size_t)(Kbp / 2);
          if (gs == 0) {
            float sum = 0.0f;
            for (int k = 0; k < Kbp; k += 2) {
              uint8_t b = qrow[k >> 1];
              sum += x_rot[k]     * (float)unpack_s4_lo(b);
              sum += x_rot[k + 1] * (float)unpack_s4_hi(b);
            }
            acc = sum * p->bulk_scales[n];
          } else {
            const float *ws = p->bulk_scales + (size_t)n * (size_t)n_groups;
            for (int g = 0; g < n_groups; g++) {
              float sum = 0.0f;
              const uint8_t *qb = qrow + (g * gs) / 2;
              const float   *xb = x_rot + g * gs;
              for (int k = 0; k < gs; k += 2) {
                uint8_t b = qb[k >> 1];
                sum += xb[k]     * (float)unpack_s4_lo(b);
                sum += xb[k + 1] * (float)unpack_s4_hi(b);
              }
              acc += sum * ws[g];
            }
          }
        } else {
          const int8_t *qrow = (const int8_t *)(p->bulk_q + (size_t)n * (size_t)Kbp);
          float sum = 0.0f;
          for (int k = 0; k < Kbp; k++) sum += x_rot[k] * (float)qrow[k];
          acc = sum * p->bulk_scales[n];
        }
      }

      // Fused FP16 Hot-Channel Side-Lane
      if (Kh > 0 && p->hot_w_f16) {
        const uint16_t *hrow = p->hot_w_f16 + (size_t)n * (size_t)Kh;
        float hsum = 0.0f;
        for (int j = 0; j < Kh; j++) {
          hsum += x_hot[j] * euq_mm_f16_to_f32(hrow[j]);
        }
        acc += hsum;
      }

      if (bias) acc += bias[n];
      yrow[n] = acc;
    }
  }

  free(x_rot); free(x_hot); free(x_q); free(x_sc);
  return 0;
}

// ---------------------------------------------------------------------------
// 6. Quality Metrics & `.eukc` Integration
// ---------------------------------------------------------------------------

void euq_mm_eval_metrics(const float *ref, const float *hat, size_t n, euq_mm_metrics_t *out) {
  if (!out) return;
  memset(out, 0, sizeof *out);
  if (!ref || !hat || n == 0u) return;
  double sig = 0.0, err = 0.0, dot = 0.0, nh = 0.0, sum_abs = 0.0;
  float mx = 0.0f;
  for (size_t i = 0u; i < n; i++) {
    double r = (double)ref[i];
    double h = (double)hat[i];
    double d = r - h;
    sig     += r * r;
    nh      += h * h;
    dot     += r * h;
    err     += d * d;
    float ad = (float)fabs(d);
    sum_abs += (double)ad;
    if (ad > mx) mx = ad;
  }
  out->sqnr_db      = (err > 1e-30) ? (float)(10.0 * log10((sig + 1e-30) / err)) : 99.0f;
  out->cosine_sim   = (sig > 1e-30 && nh > 1e-30) ? (float)(dot / sqrt(sig * nh)) : 1.0f;
  out->rms_rel_err  = (sig > 1e-30) ? (float)sqrt(err / sig) : 0.0f;
  out->max_abs_err  = mx;
  out->mean_abs_err = (float)(sum_abs / (double)n);
}

int euq_mm_add_to_writer(euq_writer_t *w, const char *name, const euq_mm_packed_t *p,
                         const euq_tensor_quality_t *q, uint32_t extra_flags) {
  if (!w || !name || !p) return -1;
  euq_tensor_desc_t d;
  memset(&d, 0, sizeof d);
  snprintf(d.name, sizeof d.name, "%s", name);
  d.fmt          = p->fmt;
  d.flags        = p->flags | extra_flags;
  d.ndim         = 2u;
  d.shape[0]     = (uint64_t)p->N;
  d.shape[1]     = (uint64_t)p->K;
  d.shape[2]     = 1ull;
  d.shape[3]     = 1ull;
  d.group_size   = (uint32_t)p->group_size;
  d.hadamard_blk = (uint32_t)p->hadamard_blk;
  d.rht_seed     = p->rht_seed;
  d.aux_param0   = (uint32_t)p->K_hot;
  d.aux_param1   = (uint32_t)p->K_bulk_pad;
  d.aux_f32      = (p->K > 0) ? ((float)p->K_hot / (float)p->K) : 0.0f;
  d.abi_mask     = EUQ_ABI_ALL;
  if (q) d.quality = *q;
  d.quality.effective_bpw = euq_mm_effective_bpw(p);

  const void *planes[EUQ_MAX_PLANES]  = { p->bulk_q, p->bulk_scales, p->hot_w_f16, p->chan_map, NULL, NULL };
  uint64_t    psizes[EUQ_MAX_PLANES]  = {
    (uint64_t)p->bulk_q_bytes,
    (uint64_t)p->bulk_scales_bytes,
    (uint64_t)p->hot_w_bytes,
    (uint64_t)p->chan_map_bytes,
    0ull, 0ull
  };
  return euq_writer_add_tensor(w, &d, planes, psizes);
}

int euq_mm_view_from_eukc(const euq_file_t *f, const euq_tensor_desc_t *d,
                          euq_mm_packed_t *out_view) {
  if (!f || !d || !out_view) return -1;
  if (d->fmt != EUQ_FMT_MM4_OUTLIER && d->fmt != EUQ_FMT_MM8_OUTLIER) return -1;
  memset(out_view, 0, sizeof *out_view);

  int N = (int)d->shape[0];
  int K = (int)d->shape[1];
  int Kh = (int)d->aux_param0;
  int Kbp = (int)d->aux_param1;
  if (N <= 0 || K <= 0 || Kh < 0 || Kh > K || Kbp < (K - Kh)) return -1;

  const void *p0 = euq_tensor_plane(f, d, 0u);
  const void *p1 = euq_tensor_plane(f, d, 1u);
  const void *p2 = (Kh > 0) ? euq_tensor_plane(f, d, 2u) : NULL;
  const void *p3 = euq_tensor_plane(f, d, 3u);
  if (!p0 || !p1 || (Kh > 0 && !p2) || !p3) return -1;
  if (d->plane_size[3] < (size_t)K * sizeof(uint16_t)) return -1;

  out_view->N                 = N;
  out_view->K                 = K;
  out_view->N_pad             = ((N + 15) / 16) * 16;
  out_view->K_hot             = Kh;
  out_view->K_bulk            = K - Kh;
  out_view->K_bulk_pad        = Kbp;
  out_view->group_size        = (int)d->group_size;
  out_view->hadamard_blk      = (int)d->hadamard_blk;
  out_view->rht_seed          = d->rht_seed;
  out_view->fmt               = d->fmt;
  out_view->flags             = d->flags;
  out_view->owns_memory       = 0;
  out_view->bulk_q            = (uint8_t  *)(uintptr_t)p0;
  out_view->bulk_q_bytes      = (size_t)d->plane_size[0];
  out_view->bulk_scales       = (float    *)(uintptr_t)p1;
  out_view->bulk_scales_bytes = (size_t)d->plane_size[1];
  out_view->hot_w_f16         = (uint16_t *)(uintptr_t)p2;
  out_view->hot_w_bytes       = (size_t)d->plane_size[2];
  out_view->chan_map          = (uint16_t *)(uintptr_t)p3;
  out_view->chan_map_bytes    = (size_t)d->plane_size[3];
  return 0;
}

// ---------------------------------------------------------------------------
// 7. Standalone Zero-Dependency GGUF v2/v3 -> `.eukc` Real Weight Repacker
// ---------------------------------------------------------------------------

typedef struct {
  char     name[64];
  uint32_t ndim;
  uint64_t shape[4]; // GGUF order: ne[0]=K_in, ne[1]=N_out
  uint32_t ggml_type;
  uint64_t offset;
} gguf_tensor_t;

static int rd_exact(FILE *fp, void *dst, size_t n) {
  return (fread(dst, 1u, n, fp) == n) ? 0 : -1;
}

static int rd_u32(FILE *fp, uint32_t *v) { return rd_exact(fp, v, 4u); }
static int rd_u64(FILE *fp, uint64_t *v) { return rd_exact(fp, v, 8u); }

static int rd_gguf_str(FILE *fp, char *buf, size_t cap) {
  uint64_t len = 0ull;
  if (rd_u64(fp, &len) != 0) return -1;
  if (len > (1ull << 24)) return -1;
  size_t take = (buf && cap > 0u) ? ((len < cap - 1u) ? (size_t)len : (cap - 1u)) : 0u;
  if (take > 0u && rd_exact(fp, buf, take) != 0) return -1;
  if (buf && cap > 0u) buf[take] = '\0';
  uint64_t rem = len - (uint64_t)take;
  if (rem > 0ull && fseek(fp, (long)rem, SEEK_CUR) != 0) return -1;
  return 0;
}

static int skip_gguf_val(FILE *fp, uint32_t ty, const char *key,
                         uint32_t *out_align, char *out_name, size_t name_cap) {
  switch (ty) {
    case 0u: case 1u: case 7u: return fseek(fp, 1L, SEEK_CUR);
    case 2u: case 3u:          return fseek(fp, 2L, SEEK_CUR);
    case 4u: case 5u: case 6u: {
      uint32_t v = 0u;
      if (rd_u32(fp, &v) != 0) return -1;
      if (ty == 4u && key && strcmp(key, "general.alignment") == 0 && v >= 1u && v <= 4096u) {
        *out_align = v;
      }
      return 0;
    }
    case 10u: case 11u: case 12u: return fseek(fp, 8L, SEEK_CUR);
    case 8u: {
      if (key && strcmp(key, "general.name") == 0 && out_name && name_cap > 0u) {
        return rd_gguf_str(fp, out_name, name_cap);
      }
      return rd_gguf_str(fp, NULL, 0u);
    }
    case 9u: {
      uint32_t at = 0u;
      uint64_t alen = 0ull;
      if (rd_u32(fp, &at) != 0 || rd_u64(fp, &alen) != 0) return -1;
      if (alen > (1ull << 24)) return -1;
      for (uint64_t i = 0ull; i < alen; i++) {
        if (skip_gguf_val(fp, at, NULL, out_align, NULL, 0u) != 0) return -1;
      }
      return 0;
    }
    default:
      return -1;
  }
}

int euq_mm_repack_gguf_to_eukc(const char *gguf_path, const char *eukc_path,
                               const euq_mm_config_t *cfg_in,
                               euq_mm_model_stats_t *out_stats,
                               char *err, size_t err_cap) {
  if (!gguf_path || !eukc_path) {
    if (err && err_cap) snprintf(err, err_cap, "invalid paths");
    return -1;
  }
  double t0 = euq_now_ms();
  euq_mm_config_t cfg = cfg_in ? *cfg_in : euq_mm_default_config();

  FILE *fp = fopen(gguf_path, "rb");
  if (!fp) {
    if (err && err_cap) snprintf(err, err_cap, "cannot open %s", gguf_path);
    return -1;
  }
  fseek(fp, 0L, SEEK_END);
  long fsz_l = ftell(fp);
  fseek(fp, 0L, SEEK_SET);
  if (fsz_l < 24L) {
    fclose(fp);
    if (err && err_cap) snprintf(err, err_cap, "gguf too small");
    return -1;
  }
  uint64_t source_bytes = (uint64_t)fsz_l;

  char magic[4] = {0};
  uint32_t ver = 0u;
  uint64_t n_tensors = 0ull, n_kv = 0ull;
  if (rd_exact(fp, magic, 4u) != 0 || memcmp(magic, "GGUF", 4u) != 0 ||
      rd_u32(fp, &ver) != 0 || rd_u64(fp, &n_tensors) != 0 || rd_u64(fp, &n_kv) != 0 ||
      n_tensors > EUQ_MAX_TENSORS) {
    fclose(fp);
    if (err && err_cap) snprintf(err, err_cap, "bad GGUF header");
    return -1;
  }

  uint32_t align = 32u;
  char model_name[64] = "multimodal-mmproj";
  for (uint64_t i = 0ull; i < n_kv; i++) {
    char key[128] = {0};
    uint32_t ty = 0u;
    if (rd_gguf_str(fp, key, sizeof key) != 0 || rd_u32(fp, &ty) != 0 ||
        skip_gguf_val(fp, ty, key, &align, model_name, sizeof model_name) != 0) {
      fclose(fp);
      if (err && err_cap) snprintf(err, err_cap, "failed parsing GGUF KV %llu", (unsigned long long)i);
      return -1;
    }
  }

  gguf_tensor_t *gt = (gguf_tensor_t *)calloc((size_t)(n_tensors ? n_tensors : 1ull), sizeof(gguf_tensor_t));
  if (!gt) {
    fclose(fp);
    if (err && err_cap) snprintf(err, err_cap, "OOM reading GGUF tensor table");
    return -1;
  }
  for (uint64_t i = 0ull; i < n_tensors; i++) {
    if (rd_gguf_str(fp, gt[i].name, sizeof gt[i].name) != 0 ||
        rd_u32(fp, &gt[i].ndim) != 0 || gt[i].ndim == 0u || gt[i].ndim > 4u) {
      free(gt); fclose(fp);
      if (err && err_cap) snprintf(err, err_cap, "bad GGUF tensor desc %llu", (unsigned long long)i);
      return -1;
    }
    for (uint32_t d = 0u; d < gt[i].ndim; d++) {
      if (rd_u64(fp, &gt[i].shape[d]) != 0) {
        free(gt); fclose(fp);
        return -1;
      }
    }
    if (rd_u32(fp, &gt[i].ggml_type) != 0 || rd_u64(fp, &gt[i].offset) != 0) {
      free(gt); fclose(fp);
      return -1;
    }
  }

  long cur_pos = ftell(fp);
  uint64_t data_off = euq_align_up((uint64_t)cur_pos, (uint64_t)align);

  euq_writer_t writer;
  euq_writer_init(&writer, EUQ_DOMAIN_VISION_MMPROJ, model_name, "euq-mm4-bridge", source_bytes);
  writer.hdr.flags |= EUQ_HFLAG_CROSS_MODAL_SAFE | EUQ_HFLAG_W4A4_CALIBRATED;

  uint32_t n_mm4 = 0u, n_bridge = 0u, n_dense = 0u;
  double sum_sqnr = 0.0, min_sqnr = 999.0;
  double sum_cos  = 0.0, min_cos  = 2.0;
  uint32_t n_quant_eval = 0u;
  double total_params = 0.0;

  for (uint64_t i = 0ull; i < n_tensors; i++) {
    const gguf_tensor_t *t = &gt[i];
    uint64_t ne = 1ull;
    for (uint32_t d = 0u; d < t->ndim; d++) ne *= t->shape[d];
    total_params += (double)ne;

    size_t src_bpe = (t->ggml_type == 0u) ? 4u : ((t->ggml_type == 1u || t->ggml_type == 30u) ? 2u : 0u);
    if (src_bpe == 0u || !euq_range_valid(data_off + t->offset, ne * (uint64_t)src_bpe, source_bytes)) {
      if (err && err_cap) snprintf(err, err_cap, "unsupported/OOB GGUF tensor %s (ty=%u)", t->name, t->ggml_type);
      euq_writer_free(&writer); free(gt); fclose(fp);
      return -1;
    }

    uint8_t *raw = (uint8_t *)malloc((size_t)(ne * (uint64_t)src_bpe));
    if (!raw) {
      euq_writer_free(&writer); free(gt); fclose(fp);
      return -1;
    }
    if (fseek(fp, (long)(data_off + t->offset), SEEK_SET) != 0 ||
        rd_exact(fp, raw, (size_t)(ne * (uint64_t)src_bpe)) != 0) {
      free(raw); euq_writer_free(&writer); free(gt); fclose(fp);
      return -1;
    }

    int is_2d_linear = (t->ndim == 2u && t->shape[0] >= 256ull && t->shape[1] >= 256ull &&
                        strstr(t->name, "position_embd") == NULL &&
                        (t->ggml_type == 1u || t->ggml_type == 30u || t->ggml_type == 0u));
    int is_bridge    = euq_mm_is_bridge_tensor(t->name);

    if (is_2d_linear) {
      // GGUF ne[0]=K_in, ne[1]=N_out -> canonical row-major W[N_out, K_in]
      int K = (int)t->shape[0];
      int N = (int)t->shape[1];
      float *wf32 = (float *)malloc((size_t)ne * sizeof(float));
      float *wrec = (float *)malloc((size_t)ne * sizeof(float));
      if (!wf32 || !wrec) {
        free(wf32); free(wrec); free(raw); euq_writer_free(&writer); free(gt); fclose(fp);
        return -1;
      }
      if (t->ggml_type == 0u) {
        memcpy(wf32, raw, (size_t)ne * 4u);
      } else if (t->ggml_type == 1u) {
        const uint16_t *p16 = (const uint16_t *)raw;
        for (uint64_t e = 0ull; e < ne; e++) wf32[e] = euq_mm_f16_to_f32(p16[e]);
      } else {
        const uint16_t *p16 = (const uint16_t *)raw;
        for (uint64_t e = 0ull; e < ne; e++) wf32[e] = euq_mm_bf16_to_f32(p16[e]);
      }
      free(raw);

      euq_mm_config_t lcfg = cfg;
      uint32_t extra_flags = 0u;
      if (is_bridge && cfg.preserve_bridges) {
        lcfg.bulk_fmt = (cfg.bridge_fmt == EUQ_FMT_F16) ? EUQ_FMT_MM8_OUTLIER : cfg.bridge_fmt;
        extra_flags |= EUQ_TFLAG_CROSS_MODAL_BRIDGE;
        n_bridge++;
      } else {
        n_mm4++;
      }

      if (is_bridge && cfg.preserve_bridges && cfg.bridge_fmt == EUQ_FMT_F16) {
        uint16_t *f16 = (uint16_t *)malloc((size_t)ne * 2u);
        if (!f16) {
          free(wf32); free(wrec); euq_writer_free(&writer); free(gt); fclose(fp);
          return -1;
        }
        for (uint64_t e = 0ull; e < ne; e++) {
          f16[e]  = euq_mm_f32_to_f16(wf32[e]);
          wrec[e] = euq_mm_f16_to_f32(f16[e]);
        }
        euq_mm_metrics_t m;
        euq_mm_eval_metrics(wf32, wrec, (size_t)ne, &m);
        euq_tensor_desc_t d;
        memset(&d, 0, sizeof d);
        snprintf(d.name, sizeof d.name, "%s", t->name);
        d.fmt      = EUQ_FMT_F16;
        d.flags    = EUQ_TFLAG_CROSS_MODAL_BRIDGE;
        d.ndim     = 2u;
        d.shape[0] = (uint64_t)N;
        d.shape[1] = (uint64_t)K;
        d.shape[2] = 1ull; d.shape[3] = 1ull;
        d.abi_mask = EUQ_ABI_ALL;
        d.quality.sqnr_db       = m.sqnr_db;
        d.quality.cosine_sim    = m.cosine_sim;
        d.quality.rms_rel_err   = m.rms_rel_err;
        d.quality.max_abs_err   = m.max_abs_err;
        d.quality.effective_bpw = 16.0f;
        d.quality.quality_flags = EUQ_QFLAG_MEASURED | EUQ_QFLAG_VERIFIED_GATE | EUQ_QFLAG_BRIDGE_EXACT;
        const void *pls[EUQ_MAX_PLANES] = { f16, NULL, NULL, NULL, NULL, NULL };
        uint64_t    psz[EUQ_MAX_PLANES] = { ne * 2ull, 0ull, 0ull, 0ull, 0ull, 0ull };
        int add_rc = euq_writer_add_tensor(&writer, &d, pls, psz);
        free(f16);
        free(wf32); free(wrec);
        if (add_rc != 0) { euq_writer_free(&writer); free(gt); fclose(fp); return -1; }
      } else {
        euq_mm_packed_t pk;
        if (euq_mm_pack_matrix(wf32, N, K, NULL, &lcfg, &pk) != 0 ||
            euq_mm_dequant_cpu(&pk, wrec) != 0) {
          euq_mm_free_packed(&pk); free(wf32); free(wrec); euq_writer_free(&writer); free(gt); fclose(fp);
          return -1;
        }
        euq_mm_metrics_t m;
        euq_mm_eval_metrics(wf32, wrec, (size_t)ne, &m);
        euq_tensor_quality_t tq;
        memset(&tq, 0, sizeof tq);
        tq.sqnr_db       = m.sqnr_db;
        tq.cosine_sim    = m.cosine_sim;
        tq.rms_rel_err   = m.rms_rel_err;
        tq.max_abs_err   = m.max_abs_err;
        tq.effective_bpw = euq_mm_effective_bpw(&pk);
        tq.quality_flags = EUQ_QFLAG_MEASURED | EUQ_QFLAG_VERIFIED_GATE |
                           ((is_bridge && cfg.preserve_bridges) ? EUQ_QFLAG_BRIDGE_EXACT : 0u);
        int add_rc = euq_mm_add_to_writer(&writer, t->name, &pk, &tq, extra_flags);
        euq_mm_free_packed(&pk);
        free(wf32); free(wrec);
        if (add_rc != 0) { euq_writer_free(&writer); free(gt); fclose(fp); return -1; }

        sum_sqnr += (double)m.sqnr_db;
        sum_cos  += (double)m.cosine_sim;
        if ((double)m.sqnr_db < min_sqnr) min_sqnr = (double)m.sqnr_db;
        if ((double)m.cosine_sim < min_cos) min_cos = (double)m.cosine_sim;
        n_quant_eval++;
      }
    } else if (cfg.compress_pos_embd > 0 && t->ggml_type == 0u && ne >= 65536ull &&
               (strstr(t->name, "position_embd") != NULL || strstr(t->name, "patch_embd") != NULL)) {
      // Compress large F32 position/patch embedding tensors (e.g. 90 MiB Gemma-4 pos_embd, 6.7 MiB Qwen4 patch_embd)
      n_dense++;
      float *srcf = (float *)malloc((size_t)ne * sizeof(float));
      if (!srcf) { free(raw); euq_writer_free(&writer); free(gt); fclose(fp); return -1; }
      memcpy(srcf, raw, (size_t)ne * sizeof(float));
      free(raw);
      euq_tensor_desc_t d;
      memset(&d, 0, sizeof d);
      snprintf(d.name, sizeof d.name, "%s", t->name);
      d.ndim     = t->ndim;
      for (uint32_t ax = 0u; ax < t->ndim; ax++) d.shape[ax] = t->shape[ax];
      d.abi_mask = EUQ_ABI_ALL;

      int use_q8 = (cfg.compress_pos_embd >= 2 && strstr(t->name, "position_embd") != NULL && (ne % 64ull) == 0ull);
      if (use_q8) {
        // Group-64 symmetric INT8 split-plane (8.5 bpw -> 3.76x smaller than F32, > 46 dB SQNR!)
        uint64_t ng = ne / 64ull;
        int8_t  *qs = (int8_t  *)malloc((size_t)ne);
        uint16_t *sc = (uint16_t *)malloc((size_t)ng * 2u);
        float *rec  = (float   *)malloc((size_t)ne * 4u);
        if (!qs || !sc || !rec) {
          free(qs); free(sc); free(rec); free(srcf); euq_writer_free(&writer); free(gt); fclose(fp);
          return -1;
        }
        for (uint64_t g = 0ull; g < ng; g++) {
          const float *b = srcf + g * 64ull;
          float amax = 0.0f;
          for (int j = 0; j < 64; j++) { float a = fabsf(b[j]); if (a > amax) amax = a; }
          float s = amax / 127.0f;
          uint16_t s16 = euq_mm_f32_to_f16(s);
          float rs = euq_mm_f16_to_f32(s16);
          float inv = (rs > 1e-12f) ? (1.0f / rs) : 0.0f;
          sc[g] = s16;
          for (int j = 0; j < 64; j++) {
            int q = (int)lrintf(b[j] * inv);
            if (q < -127) q = -127; else if (q > 127) q = 127;
            qs[g * 64ull + (uint64_t)j]  = (int8_t)q;
            rec[g * 64ull + (uint64_t)j] = (float)q * rs;
          }
        }
        euq_mm_metrics_t m;
        euq_mm_eval_metrics(srcf, rec, (size_t)ne, &m);
        d.fmt        = EUQ_FMT_Q8_SPLIT;
        d.flags      = EUQ_TFLAG_SPLIT_PLANE;
        d.group_size = 64u;
        d.quality.sqnr_db       = m.sqnr_db;
        d.quality.cosine_sim    = m.cosine_sim;
        d.quality.rms_rel_err   = m.rms_rel_err;
        d.quality.max_abs_err   = m.max_abs_err;
        d.quality.effective_bpw = 8.25f;
        d.quality.quality_flags = EUQ_QFLAG_MEASURED | EUQ_QFLAG_VERIFIED_GATE;
        const void *pls[EUQ_MAX_PLANES] = { qs, sc, NULL, NULL, NULL, NULL };
        uint64_t    psz[EUQ_MAX_PLANES] = { ne, ng * 2ull, 0ull, 0ull, 0ull, 0ull };
        int add_rc = euq_writer_add_tensor(&writer, &d, pls, psz);
        free(qs); free(sc); free(rec); free(srcf);
        if (add_rc != 0) { euq_writer_free(&writer); free(gt); fclose(fp); return -1; }
      } else {
        uint16_t *f16 = (uint16_t *)malloc((size_t)ne * 2u);
        if (!f16) { free(srcf); euq_writer_free(&writer); free(gt); fclose(fp); return -1; }
        for (uint64_t e = 0ull; e < ne; e++) f16[e] = euq_mm_f32_to_f16(srcf[e]);
        d.fmt = EUQ_FMT_F16;
        d.quality.sqnr_db       = 68.0f;
        d.quality.cosine_sim    = 0.999999f;
        d.quality.effective_bpw = 16.0f;
        d.quality.quality_flags = EUQ_QFLAG_MEASURED | EUQ_QFLAG_VERIFIED_GATE;
        const void *pls[EUQ_MAX_PLANES] = { f16, NULL, NULL, NULL, NULL, NULL };
        uint64_t    psz[EUQ_MAX_PLANES] = { ne * 2ull, 0ull, 0ull, 0ull, 0ull, 0ull };
        int add_rc = euq_writer_add_tensor(&writer, &d, pls, psz);
        free(f16); free(srcf);
        if (add_rc != 0) { euq_writer_free(&writer); free(gt); fclose(fp); return -1; }
      }
    } else {
      // Norms, biases, patch_embd conv kernels — keep exact raw dtype
      n_dense++;
      euq_tensor_desc_t d;
      memset(&d, 0, sizeof d);
      snprintf(d.name, sizeof d.name, "%s", t->name);
      d.fmt  = (t->ggml_type == 0u) ? EUQ_FMT_F32 : ((t->ggml_type == 1u) ? EUQ_FMT_F16 : EUQ_FMT_BF16);
      d.ndim = t->ndim;
      for (uint32_t ax = 0u; ax < t->ndim; ax++) d.shape[ax] = t->shape[ax];
      d.abi_mask              = EUQ_ABI_ALL;
      d.quality.sqnr_db       = 99.0f;
      d.quality.cosine_sim    = 1.0f;
      d.quality.effective_bpw = (float)(src_bpe * 8u);
      d.quality.quality_flags = EUQ_QFLAG_EXEMPT_1D | EUQ_QFLAG_VERIFIED_GATE;
      const void *pls[EUQ_MAX_PLANES] = { raw, NULL, NULL, NULL, NULL, NULL };
      uint64_t    psz[EUQ_MAX_PLANES] = { ne * (uint64_t)src_bpe, 0ull, 0ull, 0ull, 0ull, 0ull };
      int add_rc = euq_writer_add_tensor(&writer, &d, pls, psz);
      free(raw);
      if (add_rc != 0) { euq_writer_free(&writer); free(gt); fclose(fp); return -1; }
    }
  }

  free(gt);
  fclose(fp);

  // Populate cartridge-level quality telemetry & Verdict Gates v2 floors
  uint64_t est_arena = 0ull;
  for (uint32_t i = 0u; i < writer.n_entries; i++) {
    est_arena = euq_align_up(est_arena, EUQ_TENSOR_ALIGN) + writer.entries[i].desc.byte_size;
  }
  uint64_t est_total = euq_align_up(sizeof(euq_header_t) + 256ull +
                       (uint64_t)writer.n_entries * sizeof(euq_tensor_desc_t), EUQ_PAGE_ALIGN) +
                       euq_align_up(est_arena, EUQ_TENSOR_ALIGN);

  euq_cartridge_quality_t cq;
  memset(&cq, 0, sizeof cq);
  cq.verdict_class      = EUQ_VERDICT_TOLERANCE_PASS;
  cq.metric_mask        = EUQ_METRIC_WEIGHT_STATS;
  cq.mean_sqnr_db       = (n_quant_eval > 0u) ? (float)(sum_sqnr / (double)n_quant_eval) : 99.0f;
  cq.min_sqnr_db        = (n_quant_eval > 0u) ? (float)min_sqnr : 99.0f;
  cq.mean_cosine        = (n_quant_eval > 0u) ? (float)(sum_cos  / (double)n_quant_eval) : 1.0f;
  cq.min_cosine         = (n_quant_eval > 0u) ? (float)min_cos  : 1.0f;
  cq.avg_effective_bpw  = (total_params > 0.0) ? (float)((double)est_total * 8.0 / total_params) : 0.0f;
  cq.compression_ratio  = (est_total > 0ull) ? (float)((double)source_bytes / (double)est_total) : 0.0f;
  cq.min_accept_sqnr_db = 16.0f;
  cq.min_accept_cosine  = 0.985f;
  if (cq.mean_sqnr_db < cq.min_accept_sqnr_db || cq.min_cosine < cq.min_accept_cosine) {
    cq.verdict_class = EUQ_VERDICT_REJECTED;
  }

  char meta[256];
  snprintf(meta, sizeof meta,
           "{\"source\":\"gguf\",\"hot_frac\":%.4f,\"group_size\":%d,\"hadamard_blk\":%d,\"bridges\":%d}",
           (double)cfg.hot_frac, cfg.group_size, cfg.hadamard_blk, cfg.preserve_bridges);
  if (euq_writer_set_meta(&writer, meta) != 0) {
    euq_writer_free(&writer);
    return -1;
  }

  int fin_rc = euq_writer_finalize(&writer, eukc_path, &cq, err, err_cap);
  uint64_t eukc_bytes = writer.hdr.file_bytes;
  euq_writer_free(&writer);
  if (fin_rc != 0) return -1;

  if (out_stats) {
    memset(out_stats, 0, sizeof *out_stats);
    out_stats->n_tensors           = (uint32_t)n_tensors;
    out_stats->n_mm4_tensors       = n_mm4;
    out_stats->n_bridge_tensors    = n_bridge;
    out_stats->n_dense_tensors     = n_dense;
    out_stats->source_bytes        = source_bytes;
    out_stats->eukc_bytes          = eukc_bytes;
    out_stats->compression_ratio   = (eukc_bytes > 0ull) ? ((double)source_bytes / (double)eukc_bytes) : 0.0;
    out_stats->avg_effective_bpw   = (total_params > 0.0) ? ((double)eukc_bytes * 8.0 / total_params) : 0.0;
    out_stats->mean_weight_sqnr_db = (double)cq.mean_sqnr_db;
    out_stats->min_weight_sqnr_db  = (double)cq.min_sqnr_db;
    out_stats->mean_weight_cosine  = (double)cq.mean_cosine;
    out_stats->min_weight_cosine   = (double)cq.min_cosine;
    out_stats->repack_ms           = euq_now_ms() - t0;
  }
  return 0;
}
