// host/llb_minsky_omega.h — Minsky-Omega v1 Master Unified Umbrella Header
// (`feat/minsky-omega-v1-unified` — Waves 1, 2, and Ceiling 5.0 Wave 3 Primitives I–III).
//
// Proves zero-collision single-translation-unit co-compilation across ALL 14 verified
// Minsky-Omega C11 / CUDA substrate headers:
//   1. `llb_minsky_reg.h`           — Minsky Register VM & ISA
//   2. `llb_minsky_jump.h`          — Forced-Span Jump Table (transactional `R_taint_mask` rollback)
//   3. `llb_continuation.h`         — 128-B Generation-Checked Continuation Pool, Monotonic Work Meter,
//                                     4-State Belnap/Propagator CvRDT & DDB Nogood Table
//   4. `llb_oecp2.h`                — FIPS 180-4 SHA-256 Merkle-KV, `k_eq_v_scalar_folded` Semantic
//                                     Contract, `OECP-2` Multi-Process `AF_UNIX`/`/dev/shm` Wire Fabric
//   5. `llb_proof_dag.h`            — Ceiling 5.0 Primitive III: Backward Proof Obligation DAG,
//                                     232-B Transferable Proof Witness Envelope & Independent Checkers
//   6. `llb_world_stm.h`            — Full-Stack Linux CoW Workspace STM (`FICLONE`/Hardlink-CoW,
//                                     Anchored `O_NOFOLLOW` Typed Validation, Durable Undo Journal)
//   7. `llb_kv_view.h`              — 320-B `LlbKvView`, 88-B `LlbFrontier`, 408-B `LlbExecPlan`
//   8. `llb_gemma4_join_hogwild.h`  — Ceiling 5.0 Primitive II: Inverse Query Rotation, Zero-Prefill
//                                     `JOIN`, `Portal` 1-Bit Masking & Transactional `Hogwild!` Board
//   9. `llb_qwen_gdn_unroll.h`      — Certified FP64+Gerschgorin+QR GDN Micro-Unroller Comparator
//  10. `llb_qwen_gdn_deferred.h`    — Ceiling 5.0 Primitive I: Deferred GDN State Commitment
//  11. `llb_gemma4_qjl.h`           — `W2-1/W2-2` TurboQuant + 1-Bit QJL Residual Sign Sketch
//  12. `llb_gemma4_retree.h`        — `W2-3` Cost-Aware Asymmetric ReTree + 4-Layer DualGate Censor
//  13. `llb_gemma4_suffix_batch.h`  — `W1-A` Zero-Alloc Ring-Slack `G4SuffixBatch`, `G4AgencyBank`
//                                     (AIM-516 `H_128` + Repulsive Censor) & `LlbMonitor`
//  14. `llb_omega_tx.h`             — Ceiling 6.0 Track 1 (`C6-TX`): Single-Branch Transactional
//                                     Neural Computer (`LlbOmegaTx`, Zero-Pointer 2PC & Recovery)
//
// By default, compiles in zero-CUDA-driver C11 mode (`LLB_G4_JOIN_CPU_ONLY`, `LLB_G4_RETREE_CPU_ONLY`,
// `LLB_G4_SUFFIX_CPU_ONLY`) while still exposing all `#ifdef __CUDACC__` native `sm_86` kernels
// (`llb_qwen_gdn_unroll.h`, `llb_qwen_gdn_deferred.cuh`, `llb_gemma4_qjl.h`) under `nvcc -x cu`.
// Define `LLB_MINSKY_OMEGA_WITH_DRIVER_CUDA` before inclusion to pull in the full Driver/NVRTC
// Gemma-4 runtime layers (`llb_gemma4.h`, `llb_gemma4_mtp.h`, `G4SuffixRuntime`, `G4ReTree`, `G4Join`).
#ifndef LLB_MINSKY_OMEGA_H
#define LLB_MINSKY_OMEGA_H

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#ifndef LLB_MINSKY_OMEGA_WITH_DRIVER_CUDA
#ifndef LLB_G4_JOIN_CPU_ONLY
#define LLB_G4_JOIN_CPU_ONLY 1
#endif
#ifndef LLB_G4_RETREE_CPU_ONLY
#define LLB_G4_RETREE_CPU_ONLY 1
#endif
#ifndef LLB_G4_SUFFIX_CPU_ONLY
#define LLB_G4_SUFFIX_CPU_ONLY 1
#endif
#endif

#include "llb_minsky_reg.h"
#include "llb_minsky_jump.h"
#include "llb_continuation.h"
#include "llb_oecp2.h"
#include "llb_proof_dag.h"
#include "llb_world_stm.h"
#include "llb_kv_view.h"
#include "llb_gemma4_join_hogwild.h"
#include "llb_qwen_gdn_unroll.h"
#include "llb_qwen_gdn_deferred.h"
#include "llb_gemma4_qjl.h"
#include "llb_gemma4_retree.h"
#include "llb_gemma4_suffix_batch.h"
#include "llb_omega_tx.h"

#ifdef __CUDACC__
#include "llb_qwen_gdn_deferred.cuh"
#endif

#if !defined(__cplusplus) && defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(LlbRef)          ==   8, "LlbRef ABI must be 8 bytes");
_Static_assert(sizeof(LlbContinuation) == 128, "LlbContinuation ABI must be 128 bytes");
_Static_assert(sizeof(Oecp2Header)     ==  32, "Oecp2Header ABI must be 32 bytes");
_Static_assert(sizeof(LlbKvSeg)        ==  16, "LlbKvSeg ABI must be 16 bytes");
_Static_assert(sizeof(LlbKvView)       == 320, "LlbKvView ABI must be 320 bytes");
_Static_assert(sizeof(LlbFrontier)     ==  88, "LlbFrontier ABI must be 88 bytes");
_Static_assert(sizeof(LlbExecPlan)     == 408, "LlbExecPlan ABI must be 408 bytes");
_Static_assert(sizeof(LlbMonitor)      ==  72, "LlbMonitor ABI must be 72 bytes");
#endif

#define LLB_MINSKY_OMEGA_VERSION_MAJOR 1u
#define LLB_MINSKY_OMEGA_VERSION_MINOR 1u
#define LLB_MINSKY_OMEGA_HEADERS_COUNT 14u

static inline const char* llb_minsky_omega_version_tag(void) {
  return "minsky-omega-v1.1-c6-tx";
}

#endif // LLB_MINSKY_OMEGA_H
