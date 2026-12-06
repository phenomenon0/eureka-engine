// backends/metal/llb_qwen4_phasec_metal.h — Metal 4 Phase C Bridge for Qwen4-35B-A3B
// Exposes Phase C Apple Silicon Metal 4 gains:
//   1. Q6_K_BP3 lossless 3+3 bit-plane 248K LM-Head screener + exact refine (~55% LM bandwidth cut)
//   2. Fused QSA/GDN/HC-4 layer-norm + pre-mix + recurrent delta-rule update
//   3. MTP K=4..6 speculative draft head + parallel greedy/margin verification
#ifndef LLB_QWEN4_PHASEC_METAL_H
#define LLB_QWEN4_PHASEC_METAL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define Q4_MTL_PHASEC_MTP_MIN_K 4
#define Q4_MTL_PHASEC_MTP_MAX_K 6
#define Q4_MTL_PHASEC_KERNELS   5

typedef struct {
  uint32_t u0, u1, u2, u3, u4, u5;
  float    f0, f1;
} Q4MtlPhaseCParamsHost;

typedef struct {
  int32_t  draft_ids[Q4_MTL_PHASEC_MTP_MAX_K];
  float    draft_probs[Q4_MTL_PHASEC_MTP_MAX_K];
  int32_t  accepted_count;
  int32_t  bonus_token;
  uint32_t k_draft;
  float    margin;
} Q4MtlMtpK6StateHost;

static inline const char* q4_mtl_phasec_kernel_name(int idx) {
  static const char* const kNames[Q4_MTL_PHASEC_KERNELS] = {
    "q4m_lm_q6k_bp3_screen",
    "q4m_lm_q6k_bp3_refine",
    "q4m_qsa_gdn_hc_fused",
    "q4m_mtp_draft_k6",
    "q4m_mtp_verify_k6",
  };
  return (idx >= 0 && idx < Q4_MTL_PHASEC_KERNELS) ? kNames[idx] : NULL;
}

#ifdef __cplusplus
}
#endif

#endif // LLB_QWEN4_PHASEC_METAL_H
