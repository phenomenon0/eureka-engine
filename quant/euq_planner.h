// include/euq_planner.h — Hardware-Adaptive EUQ Tier Planner & Budget-Constrained
// Knapsack Sensitivity Bit-Allocator (`EUQ-Dynamic`)
//
// Selects optimal quantization codecs per hardware architecture:
//   - Apple Silicon Metal (`EUQ_HW_APPLE_METAL`): M3U-PEAK all-4-bit (LM4/H4,
//     avoiding Apple AGX sub-4b ALU bit-unpack cliffs)
//   - NVIDIA Ampere / Hopper (`EUQ_HW_CUDA_AMPERE_HOPPER`): LoopMix (LM4/H4/Q3H/Q25H)
//   - NVIDIA Blackwell (`EUQ_HW_CUDA_BLACKWELL`): EUQ-NVFP4+ (4.50 bpw OMMA.SF /
//     tcgen05) for prefill/large-batch & EUQ-iMix-LM4 (4.25 bpw) for B=1 decode
//
// And provides a provable Convex-Hull Marginal-Gain Multiple-Choice Knapsack
// allocator (`euq_knapsack_allocate`) minimizing total activation-weighted MSE
// under an exact active-byte (or average-bpw) budget.

#ifndef EUQ_PLANNER_H
#define EUQ_PLANNER_H

#include "euq_imix.h"
#include "euq_llm.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Virtual planner format tag for Blackwell native EUQ-NVFP4+ (4.50 bpw, g=16)
#define EUQ_PLANNER_FMT_NVFP4_PLUS 24u

typedef enum EuqHwProfile {
  EUQ_HW_GENERIC_CPU        = 0,
  EUQ_HW_APPLE_METAL        = 1,
  EUQ_HW_CUDA_AMPERE_HOPPER = 2,
  EUQ_HW_CUDA_BLACKWELL     = 3,
} EuqHwProfile;

typedef enum EuqWorkloadRegime {
  EUQ_REGIME_DECODE_B1     = 0, // Memory-bandwidth-bound B=1 decode
  EUQ_REGIME_PREFILL_BATCH = 1, // Tensor-core-bound prefill / large-batch verify
} EuqWorkloadRegime;

typedef struct EuqHwCodecPrior {
  uint32_t fmt;          // euq_fmt_t or EUQ_PLANNER_FMT_NVFP4_PLUS
  uint32_t codebook_id;  // euq_codebook_id_t
  double   bpw;
  double   eff_bw_frac;  // Effective achieved memory bandwidth fraction on target HW
  int      recommended;  // 1 if hardware-optimal, 0 if ALU-cliff / suboptimal
} EuqHwCodecPrior;

typedef struct EuqHwModelPlan {
  EuqHwProfile           hw;
  EuqWorkloadRegime      regime;
  char                   policy_name[64];
  int                    uses_nvfp4_plus;
  int                    avoids_sub4_alu_cliff;
  int                    n_sub4_layers; // Count of layers assigned Q3H/Q25H
  EuqLoopMixModelSummary summary;
} EuqHwModelPlan;

// ---- Budget-Constrained Knapsack Sensitivity Allocator ----------------------
#define EUQ_KNAPSACK_MAX_CANDS 8u

typedef struct EuqKnapsackCand {
  uint32_t fmt_id;       // Caller-defined format/codec ID
  uint64_t cost_bytes;   // Active bytes (e.g. tensor_bytes * visits_per_tok)
  double   weighted_mse; // Activation-weighted output MSE (lower is better)
  double   bpw;          // Effective bits per weight
  double   est_us;       // Optional hardware latency estimate (us)
} EuqKnapsackCand;

typedef struct EuqKnapsackItem {
  const char*     name;
  uint64_t        n_params; // Active parameter count (params * visits_per_tok)
  uint32_t        n_cands;  // 1..EUQ_KNAPSACK_MAX_CANDS
  EuqKnapsackCand cands[EUQ_KNAPSACK_MAX_CANDS];
} EuqKnapsackItem;

typedef struct EuqKnapsackSolution {
  uint32_t  n_items;
  uint32_t* chosen_cand;       // [n_items] index into items[i].cands[]
  uint64_t  budget_bytes;
  uint64_t  total_bytes;
  uint64_t  total_params;
  double    avg_bpw;
  double    total_weighted_mse;
  double    total_est_us;
} EuqKnapsackSolution;

const char* euq_hw_profile_name(EuqHwProfile hw);
const char* euq_workload_regime_name(EuqWorkloadRegime regime);

int euq_hw_codec_prior(EuqHwProfile hw, EuqWorkloadRegime regime,
                       uint32_t fmt, uint32_t codebook_id,
                       EuqHwCodecPrior* out);

int euq_planner_build_inkling(EuqHwProfile hw, EuqWorkloadRegime regime,
                              EuqLoopMixTier tier, double sustained_gbs,
                              int use_screened_unembed,
                              const double* layer_sens_24,
                              EuqHwModelPlan* out);

int euq_planner_build_qwen4(EuqHwProfile hw, EuqWorkloadRegime regime,
                            EuqLoopMixTier tier, double sustained_gbs,
                            const double* layer_sens_40,
                            EuqHwModelPlan* out);

// Solves the budget-constrained multiple-choice knapsack problem minimizing
// sum_i items[i].cands[c_i].weighted_mse subject to sum_i cost_bytes <= budget_bytes.
// Caller must free `out` via `euq_knapsack_solution_free(out)`.
// Returns 0 on success, -1 on invalid input or infeasible budget (< min sum).
int  euq_knapsack_allocate(const EuqKnapsackItem* items, uint32_t n_items,
                           uint64_t budget_bytes, EuqKnapsackSolution* out);
void euq_knapsack_solution_free(EuqKnapsackSolution* sol);

#ifdef __cplusplus
}
#endif

#endif // EUQ_PLANNER_H
