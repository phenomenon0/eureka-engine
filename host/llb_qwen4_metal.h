// host/llb_qwen4_metal.h — Public C11 API for Eureka Native Metal 4 Qwen4-35B-A3B (`qwen4exp`)
// Supports both:
//   1) Direct GGUF v2/v3 (`--exact` Class-1 parity vs llama.cpp + optional `--fast-hc` Q8_0_M5 + MTP)
//   2) Eureka Metal-Native `.em4c` v1 Cartridge (<50 ms zero-copy mmap, matrix-split Q4_M5/Q3_M5/Q6_M5/Q8_0_M5,
//      Apple M5 Neural Accelerator `mpp::tensor_ops::matmul2d` native uint4b_format & int8_t support!)
#ifndef LLB_QWEN4_METAL_H
#define LLB_QWEN4_METAL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct Q4MetalRuntime Q4MetalRuntime;

typedef struct {
  int ctx_cap;            // default 8192 (up to 131072+ on 48 GB M5 Pro)
  int exact_mode;         // 1 = Class-1 exact (BF16 HC, F16 KV, FP32 act, direct GGUF pass-through)
  int fast_hc_q8;         // 1 = Q8_0_M5 HC weights (x FP32 act; output_hc_* stays exact BF16)
  int kv_q8;              // 1 = Q8_0 QSA KV cache, 0 = F16 KV cache
  int gdn_f16_state;      // 0 = F32 GDN state (default exact), 1 = F16 GDN state (halves 132 -> 66 MB/tok, KL-gated)
  int ple_resident;       // 0 = zero-RAM mmap/pread + LRU (default); 1 = lock PLE in unified RAM
  int ple_cache_mb;       // default 64 MB
  int no_ple;             // 1 = PLE ablation mode
  int mtp_k;              // 0 = off, 1..5 (default 3 when MTP present)
  int mtp_draft_vocab;    // 0 = full 248K, 32768 or 40960 = sliced/indexed draft head
  float mtp_margin;       // 1.0 = exact greedy (default); e.g. 0.40 = accept draft if P_target(d) >= 0.40 * P_max
  int moe_k;              // 0 or 8 = exact top-8 (default); 4..7 = active experts with exact mass renorm
  float moe_top_p;        // 1.0 = keep all moe_k (default); e.g. 0.88 = adaptive per-token routing (min 4 experts)
  int use_mpp;            // 1 = enable Metal 4 mpp::tensor_ops::matmul2d on M5 Neural Accelerators (default 1)
  int dump_trace;         // layer-by-layer L2 norm debug trace
} Q4MetalOpts;

typedef struct {
  double   load_ms;
  double   pp_ms;
  double   tg_ms;
  double   pp_tok_s;
  double   tg_tok_s;
  uint64_t mtp_steps;
  uint64_t mtp_drafted;
  uint64_t mtp_accepted;
  double   mtp_draft_ms;
  double   mtp_verify_ms;
  uint64_t gpu_working_set_bytes;
} Q4MetalStats;

static inline void q4m_opts_default(Q4MetalOpts* o) {
  o->ctx_cap         = 8192;
  o->exact_mode      = 0;
  o->fast_hc_q8      = 1;
  o->kv_q8           = 0;
  o->gdn_f16_state   = 0;
  o->ple_resident    = 0;
  o->ple_cache_mb    = 64;
  o->no_ple          = 0;
  o->mtp_k           = 3;
  o->mtp_draft_vocab = 32768;
  o->mtp_margin      = 1.0f;
  o->moe_k           = 0;
  o->moe_top_p       = 1.0f;
  o->use_mpp         = 1;
  o->dump_trace      = 0;
}

// Loads either a .em4c v1 cartridge (<50 ms zero-copy mmap) OR direct GGUF (+ optional PLE & MTP GGUFs).
Q4MetalRuntime* q4m_load(const char* model_path, const char* ple_path, const char* mtp_path,
                         const Q4MetalOpts* opts, char* err, size_t err_cap);
void q4m_reset(Q4MetalRuntime* rt);
int  q4m_prefill(Q4MetalRuntime* rt, const int32_t* ids, int n_ids,
                 int32_t* out_next_tok, float* out_last_logits);
int  q4m_decode(Q4MetalRuntime* rt, int32_t tok_id, int32_t* out_next_tok, float* out_logits);
int  q4m_generate_mtp(Q4MetalRuntime* rt, int32_t cur_tok, int k_draft, int32_t* out_toks);
void q4m_get_stats(const Q4MetalRuntime* rt, Q4MetalStats* out_stats);
void q4m_free(Q4MetalRuntime* rt);

// Standalone CLI + SYS1 JSON-line server entry point
int llb_qwen4_metal_main(int argc, char** argv);

#ifdef __cplusplus
}
#endif

#endif // LLB_QWEN4_METAL_H
