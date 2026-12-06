// quant/euq_llm.h — Eureka v2 Novel LLM Repacking & Requantization Formats,
// Deterministic Block-FWHT-64/128, 128B Warp-Swizzled Split-Plane Layouts,
// 0-LDS Register-PRMT Codebooks (NF4 / LM4 / FP4-E2M1 / E3M0 / LM3 / DUAL25),
// and EUQ-LoopMix Depth/Sensitivity-Aware Mixed-Precision Planner.
//
// Aligned 1:1 with `quant/euq_cartridge.h` (`.eukc` v1, 16 KiB mmap arena,
// 256 B plane alignment, Castagnoli CRC32C, Verdict Gates v2 quality headers)
// across CUDA (sm_75..sm_120), Vulkan, Metal, WebGPU, and CPU.
#ifndef EUQ_LLM_H
#define EUQ_LLM_H

#include <stddef.h>
#include <stdint.h>

#if defined(__has_include)
#  if __has_include("euq_cartridge.h")
#    include "euq_cartridge.h"
#  endif
#endif

#ifdef __cplusplus
extern "C" {
#endif

// ---- Alignment & Transform Constants (1:1 with quant/euq_cartridge.h) -------
#define EUQ_LLM_PAGE_ALIGN    16384ull
#define EUQ_LLM_PLANE_ALIGN   256ull
#define EUQ_LLM_STRIPE_BYTES  128ull
#define EUQ_LLM_RHT_SEED      0x51A7F00Du

// ---- Unified `.eukc` v1 Format, Flag & Codebook IDs -------------------------
// Guarded so `quant/euq_cartridge.h` and `quant/euq_llm.h` compose cleanly in any order.
#ifndef EUREKA_EUQ_CARTRIDGE_H
typedef enum {
  EUQ_FMT_F32          = 0,
  EUQ_FMT_F16          = 1,
  EUQ_FMT_BF16         = 2,
  EUQ_FMT_FP8_E4M3     = 3,
  EUQ_FMT_Q8_SPLIT     = 10, // Plane 0: int8[N, K]; Plane 1: f16 group scales
  EUQ_FMT_Q4_SPLIT     = 11,
  EUQ_FMT_H4_SWIZZLE   = 20, // FWHT-64/128 + DP4A-direct 128B warp-swizzled INT4 (+ optional Gate/Up pair)
  EUQ_FMT_Q3H          = 21, // FWHT-64/128 + 1-instr PRMT 8-level LM3 3-bit (3.25 bpw)
  EUQ_FMT_NF4_PRMT     = 22, // FWHT-64/128 + 0-LDS 4-reg PRMT 16-level (NF4 / LM4 / FP4_E2M1 / E3M0)
  EUQ_FMT_Q25H         = 23, // FWHT-64/128 + 1-instr PRMT pair-shared dual-zone 2.5-bit (2.75 bpw)
} euq_fmt_t;

enum {
  EUQ_TFLAG_HADAMARD           = 1u << 0,
  EUQ_TFLAG_WARP_SWIZZLE       = 1u << 1,
  EUQ_TFLAG_PAIR_GATE_UP       = 1u << 2,
  EUQ_TFLAG_CROSS_MODAL_BRIDGE = 1u << 3,
  EUQ_TFLAG_HAS_REFINE_2B      = 1u << 4,
  EUQ_TFLAG_PER_ROW_SCALE      = 1u << 5,
  EUQ_TFLAG_ACT_INT4_READY     = 1u << 6,
  EUQ_TFLAG_LOOP_CORE          = 1u << 7,
  EUQ_TFLAG_SIGNED_INT4        = 1u << 8,
  EUQ_TFLAG_SPLIT_PLANE        = 1u << 9,
  EUQ_TFLAG_VAE3D_BOUNDARY     = 1u << 10,
  EUQ_TFLAG_G128               = 1u << 11,
};

typedef enum {
  EUQ_CB_NONE     = 0,
  EUQ_CB_NF4      = 1, // QLoRA NormalFloat-4 (16-level, norm=127)
  EUQ_CB_LM4      = 2, // Exact Max-Lloyd Gaussian 4-bit (16-level, norm=127)
  EUQ_CB_FP4_E2M1 = 3, // OCP FP4 E2M1 (16-level 2*E2M1 in [-12..+12], norm=12)
  EUQ_CB_E3M0     = 4, // Log-scale FP4 E3M0 (16-level exact powers of 2 in [-64..+64], norm=64)
  EUQ_CB_LM3      = 5, // Exact Max-Lloyd Gaussian 3-bit (8-level, norm=127, Q3H)
  EUQ_CB_DUAL25   = 6, // Pair-shared dual-zone 2.5-bit (inner4+outer4, norm=127, Q25H)
} euq_codebook_id_t;
#endif // EUREKA_EUQ_CARTRIDGE_H

// Activation quantization block (exact 48 B, 16B-aligned for uint4 LDG.128, matches InkBlockQ8_1)
typedef struct EuqBlockQ8_1 {
  int8_t   qs[32];
  float    d;
  float    s;
  uint64_t pad;
} EuqBlockQ8_1;

#ifdef __cplusplus
static_assert(sizeof(EuqBlockQ8_1) == 48, "EuqBlockQ8_1 must be 48 bytes");
#else
_Static_assert(sizeof(EuqBlockQ8_1) == 48, "EuqBlockQ8_1 must be 48 bytes");
#endif

// Quantization / Repacking Descriptor (maps 1:1 to `euq_tensor_desc_t` in `.eukc` v1)
typedef struct EuqLlmSpec {
  uint32_t fmt;            // euq_fmt_t (20=H4_SWIZZLE, 21=Q3H, 22=NF4_PRMT, 23=Q25H, 10=Q8_SPLIT)
  uint32_t flags;          // EUQ_TFLAG_* bitmask
  uint32_t group_size;     // 64 or 128
  uint32_t hadamard_blk;   // 0 (ablation/off), 64, or 128
  uint32_t rht_seed;       // default EUQ_LLM_RHT_SEED (0x51A7F00Du)
  uint32_t codebook_id;    // euq_codebook_id_t (stored in euq_tensor_desc_t.aux_param0)
} EuqLlmSpec;

// Split-Plane Byte Geometry for a 2D matrix [N, K] (or single MoE expert slice)
// Plane convention (1:1 with euq_cartridge.h plane_off[0..2]):
//   - H4_SWIZZLE / NF4_PRMT / Q8_SPLIT: plane 0 = qs, plane 1 = scales
//   - Q3H:  plane 0 = q2 (2b lo), plane 1 = scales, plane 2 = q1 (1b hi)
//   - Q25H: plane 0 = q2 (2b lo), plane 1 = scales, plane 2 = qm (pair-zone bits)
// Keeping plane 1 = scales across ALL LLM formats ensures uniform GPU descriptor binding!
typedef struct EuqLlmLayout {
  uint64_t plane_off[3];   // Relative to tensor base (256B aligned if size > 0)
  uint64_t plane_bytes[3]; // Exact byte length of each plane
  uint32_t n_planes;       // 2 for H4/NF4/Q8, 3 for Q3H/Q25H
  uint32_t reserved;
  uint64_t total_bytes;    // 256B aligned total footprint
  double   effective_bpw;  // Exact bits per weight (excluding alignment padding)
} EuqLlmLayout;

// Quality Telemetry Record (maps directly to euq_tensor_quality_t)
typedef struct EuqLlmQuality {
  double effective_bpw;
  double sqnr_db;          // 10 * log10(E[ref^2] / E[(ref - approx)^2])
  double cosine_sim;       // Global cosine similarity
  double rms_rel_err;      // ||ref - approx||_2 / ||ref||_2
  double max_rel_err;      // max_i |ref_i - approx_i| / (rms(ref) + 1e-12)
  double max_abs_err;      // max_i |ref_i - approx_i|
} EuqLlmQuality;

// Logit-Level End-to-End Quality Telemetry (Top-1 Agreement + KL Divergence)
typedef struct EuqLlmLogitQuality {
  uint32_t n_positions;
  uint32_t top1_matches;
  double   top1_agree_pct;
  double   kl_mean;        // Mean D_KL(P_ref || P_approx) in nats
  double   kl_p99;         // 99th percentile KL
  double   kl_max;         // Worst-case KL
  double   logit_sqnr_db;
  double   logit_cosine;
  double   min_flip_margin;// Smallest top1-top2 margin among flips (-1.0 if 0 flips)
  double   max_flip_margin;// Largest top1-top2 margin among flips (0.0 if 0 flips)
} EuqLlmLogitQuality;

// ---- EUQ-LoopMix Depth & Sensitivity-Aware Mixed-Precision Planner ----------
typedef enum EuqLoopMixTier {
  EUQ_LOOPMIX_QUALITY  = 0, // High-fidelity tier: LM4 core+attn+final, Q3H outer/down
  EUQ_LOOPMIX_BALANCED = 1, // Sweet-spot tier: LM4 core GU + final, Q3H core DN & outer GU, Q25H early DN
  EUQ_LOOPMIX_TURBO    = 2, // Max-speed tier: Q3H core + Q25H outer + LM4 final L20..23 / Qwen4 boundary
} EuqLoopMixTier;

typedef struct EuqLoopMixLayerPlan {
  int        phys_layer;
  int        visits_per_tok; // 3 for Inkling looped core [6..17], 1 for outer; 1 for Qwen4
  int        is_loop_core;
  int        is_boundary;    // Sensitive early/final layers
  double     sensitivity_score;
  EuqLlmSpec attn_spec;      // Dense trunk attention / GDN projections
  EuqLlmSpec moe_gu_spec;    // Routed MoE gate+up (pair-interleaved 128B stripe!)
  EuqLlmSpec moe_dn_spec;    // Routed MoE down
} EuqLoopMixLayerPlan;

typedef struct EuqLoopMixModelSummary {
  char     model_name[64];
  int      n_phys_layers;
  int      n_visits_per_tok;
  int      tier;
  double   total_model_gb;       // Total cartridge disk/VRAM footprint (GB, base 1e9)
  double   trunk_bytes_per_tok;  // Active dense trunk bytes read per B=1 token
  double   moe_bytes_per_tok;    // Active routed MoE bytes read per B=1 token
  double   unembed_bytes_per_tok;// Active unembed bytes per token
  double   misc_kv_bytes_per_tok;// Router + controllers + KV/state R+W
  double   total_gb_per_tok;     // Total active GB/tok (B=1)
  double   avg_active_bpw;       // Weighted active bits-per-weight across visited linear+MoE params
  double   est_toks_s_b1;        // Projected B=1 tok/s at measured sustained GB/s
  double   est_toks_s_spec;      // Projected DSpark/MTP speculative tok/s
  EuqLoopMixLayerPlan layers[48];
} EuqLoopMixModelSummary;

// ---- Exact IEEE-754 Half / BF16 Helpers -------------------------------------
uint16_t euq_f32_to_f16(float f);
float    euq_f16_to_f32(uint16_t h);
float    euq_bf16_to_f32(uint16_t b);

// ---- Codebook Tables (bit-exact with CUDA 0-LDS register-PRMT constants!) ---
extern const int8_t EUQ_TABLE_NF4[16];
extern const int8_t EUQ_TABLE_LM4[16];
extern const int8_t EUQ_TABLE_E2M1[16];
extern const int8_t EUQ_TABLE_E3M0[16];
extern const int8_t EUQ_TABLE_LM3[8];
extern const int8_t EUQ_TABLE_Q25_INNER[4];
extern const int8_t EUQ_TABLE_Q25_OUTER[4];

// ---- Spec Validation & Layout Calculation -----------------------------------
int euq_llm_validate_spec(const EuqLlmSpec* spec, uint64_t N, uint64_t K);
int euq_llm_mat_layout(const EuqLlmSpec* spec, uint64_t N, uint64_t K, EuqLlmLayout* out);

// ---- Deterministic Block-FWHT-64 / FWHT-128 (bit-exact with CUDA!) ----------
float euq_rht_sign(uint32_t k, uint32_t seed);
int   euq_fwht_forward(float* v, uint64_t K, uint32_t block_size, uint32_t seed);
int   euq_fwht_inverse(float* v, uint64_t K, uint32_t block_size, uint32_t seed);

// ---- Activation Q8_1 Quantizer (with optional fused FWHT!) ------------------
int euq_quantize_act_q8_1(const float* x, uint64_t K, uint32_t hadamard_blk,
                          uint32_t seed, EuqBlockQ8_1* out_q8);

// ---- Matrix Packers (FP32 [N, K] -> EUQ Split-Plane Buffer) -----------------
// For Pair-Interleaved Gate+Up (EUQ_TFLAG_PAIR_GATE_UP), input W has shape
// [2*N_out, K] with Gate rows at 2*j and Up rows at 2*j+1 (matching Inkling .strata!).
int euq_llm_pack_matrix(const float* W_f32, uint64_t N, uint64_t K,
                        const EuqLlmSpec* spec, uint8_t* dst, size_t dst_cap);

// ---- Exact CPU Reference Dequantizer (EUQ -> FP32 [N, K] in ORIGINAL space) -
int euq_llm_dequant_matrix(const uint8_t* src, size_t src_bytes, uint64_t N, uint64_t K,
                           const EuqLlmSpec* spec, float* dst_f32);

// ---- Exact CPU Reference GEMV Oracles (Q8_1 x, bit-exact with CUDA kernels) -
int euq_llm_gemv_q8(const uint8_t* W_euq, size_t W_bytes, uint64_t N, uint64_t K,
                    const EuqLlmSpec* spec, const EuqBlockQ8_1* x_q8, float* y_out);

// Fused Gate+Up+Activation CPU Oracle (act_kind: 0=Inkling SiTU(4,25), 1=Qwen4 SwiGLU)
int euq_llm_moe_gu_q8(const uint8_t* W_euq, size_t W_bytes, uint64_t N_inter, uint64_t K,
                      const EuqLlmSpec* spec, const EuqBlockQ8_1* x_q8,
                      int act_kind, float* act_out);

// ---- Quality Evaluation & Verdict Metrics -----------------------------------
void euq_llm_eval_array(const float* ref, const float* approx, size_t n,
                        double effective_bpw, EuqLlmQuality* out);

// Evaluates n_pos vocab logit vectors [n_pos, V] with optional softcap (>0 => cap*tanh(z/cap))
int euq_llm_eval_logits(const float* ref_logits, const float* approx_logits,
                        uint32_t n_pos, uint32_t V, float softcap,
                        EuqLlmLogitQuality* out);

// ---- EUQ-LoopMix Planners (Inkling 2 Mini + Qwen4-35B-A3B) ------------------
int euq_loopmix_plan_inkling(EuqLoopMixTier tier, double sustained_gbs,
                             int use_screened_unembed, const double* layer_sens_24,
                             EuqLoopMixModelSummary* out);

int euq_loopmix_plan_qwen4(EuqLoopMixTier tier, double sustained_gbs,
                           const double* layer_sens_40,
                           EuqLoopMixModelSummary* out);

// Human-readable names
const char* euq_llm_fmt_name(uint32_t fmt);
const char* euq_llm_cb_name(uint32_t cb);

#ifdef __cplusplus
}
#endif

#endif // EUQ_LLM_H
