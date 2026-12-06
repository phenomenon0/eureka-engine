// host/llb_qwen4_abi.h — Shared Host/Device ABI Contract for Eureka Native Qwen4-35B-A3B (`qwen4exp`)
// Owned by arch-runtime; consumed by host/llb_qwen4.h (host) and host/llb_qwen4.cuh (NVRTC device).
// Every equation verified line-by-line against upstream llama.cpp qwen4exp.cpp, delta-net-base.cpp,
// llama-memory-hybrid-idx.cpp, and ggml-cpu/ops.cpp.
#ifndef LLB_QWEN4_ABI_H
#define LLB_QWEN4_ABI_H

#include <stdint.h>

// Upstream GGML tensor type IDs (exact match to GGUF header)
enum Q4GgmlType {
  Q4_TY_F32     = 0,   // 4 B / 1
  Q4_TY_F16     = 1,   // 2 B / 1
  Q4_TY_Q4_0    = 2,   // 18 B / 32
  Q4_TY_Q4_1    = 3,   // 20 B / 32
  Q4_TY_Q5_0    = 6,   // 22 B / 32  (per_layer_token_embd.weight in Q4_K_M: 88 B/row)
  Q4_TY_Q5_1    = 7,   // 24 B / 32
  Q4_TY_Q8_0    = 8,   // 34 B / 32  (runtime Q8_0 HC fast-tier & Q8_0 KV cache)
  Q4_TY_Q2_K    = 10,  // 84 B / 256
  Q4_TY_Q3_K    = 11,  // 110 B / 256
  Q4_TY_Q4_K    = 12,  // 144 B / 256 (routed gate/up, ssm_out, attn_q/k/v/o)
  Q4_TY_Q5_K    = 13,  // 176 B / 256
  Q4_TY_Q6_K    = 14,  // 210 B / 256 (token_embd, output, attn_qkv_gate, ffn_down_exps)
  Q4_TY_IQ2_XXS = 16,  // 66 B / 256
  Q4_TY_IQ2_XS  = 17,  // 74 B / 256
  Q4_TY_IQ3_XXS = 18,  // 98 B / 256
  Q4_TY_IQ1_S   = 19,  // 50 B / 256
  Q4_TY_IQ4_NL  = 20,  // 18 B / 32   (Unsloth split Engram file)
  Q4_TY_IQ3_S   = 21,  // 110 B / 256
  Q4_TY_IQ2_S   = 22,  // 82 B / 256
  Q4_TY_IQ4_XS  = 23,  // 136 B / 256
  Q4_TY_BF16    = 30,  // 2 B / 1     (hc_*, ssm_beta_alpha, ple_*)
  Q4_TY_Q8_SPLIT = 108,// 34 B / 32   (16B-aligned split-plane Q8_0: K i8 + (K/32) f16 scales)
  Q4_TY_IQ4_XS_SPLIT = 109, // 136 B / 256 (16B-aligned split-plane IQ4_XS: nsb*128 qs + nsb*8 hdr, 0B extra VRAM!)
  Q4_TY_Q6_K_SPLIT   = 110, // 210..224 B / 256 (16B-aligned split-plane Q6_K: ql + qh + sc + align16(d))
  Q4_TY_Q6_K_BP3     = 111, // Exact 3+3-bit split bit-plane Q6_K (K=2048: 912B Plane H + 768B Plane L, -27MB VRAM!)
};

// Device-side Q8_1 quantized activation block (40 bytes per 32 floats, 8-byte aligned for int4/dp4a!)
// x_i ~= d * qs[i], s = d * sum(qs[0..31])
typedef struct {
  float  d;
  float  s;
  int8_t qs[32];
} Q4BlockQ8_1; // 40 bytes

// Unified MoE expert descriptor (24 bytes, exact same layout in host & device!)
// - direct_active == 0 (resident layer, CUDA-Graph safe): exp_tab[0..n_expert-1], indexed by top_ids[m*k_used+k]
// - direct_active == 1 (hybrid overflow + GPU LRU cache + async staging): exp_tab[0..M*k_used-1], indexed by m*k_used+k
typedef struct {
  uint64_t gate_ptr;
  uint64_t up_ptr;
  uint64_t down_ptr;
} Q4ExpPtr; // 24 bytes

// Wave-6A Single-Kernel All-Layer GDN Rollback Descriptor (40 bytes, host/device identical!)
typedef struct {
  uint64_t gdn_S;
  uint64_t gdn_S_ring;
  uint64_t gdn_conv_hist;
  uint64_t gdn_conv_bak;
  uint64_t gdn_qkv_sav;
} Q4GdnRbDesc; // 40 bytes

/* ============================================================================
 * EXACT KERNEL ABI CONTRACT (all `extern "C" __global__ void` in host/llb_qwen4.cuh)
 * All activations are row-major FP32 unless noted.
 * Weights are row-major [N_out, K_in] in GGML block layout (GGUF ne[0]=K_in, ne[1]=N_out).
 *
 * CRITICAL NUMERICAL INVARIANTS (verified from qwen4exp.cpp + ops.cpp):
 *  1. HC grouped RMSNorm: independent RMSNorm per stream s in 0..3 over D=2048,
 *     gamma shape [4, 2048] (converter already folded 1+w).
 *     lo_inject = (W_di @ xn) * (1.0f / hc); lo = silu(lo); gate = W_up @ lo;
 *     mixed[d] = (1.0f / hc) * sum_{s=0..3} xn[s, d] * sigmoid(gate[s, d]);
 *     combine: res_hc[s, d] += (2.0f * sigmoid(inject[s])) * block_out[d].
 *     NO separate output_norm: final output_hc_* mixer produces LM-head input!
 *  2. PLE / Engram (layer 1): host gathers 16x128 rows -> FP32 emb[M, 2048].
 *     key = ple_key @ emb [M, 8192]; val = ple_value @ emb [M, 2048].
 *     k_hat = grouped_rmsnorm(key, ple_norm_key); q_hat = grouped_rmsnorm(res_hc, ple_norm_query).
 *     dot_s = sum_d(k_hat[s,d]*q_hat[s,d]) / sqrt(D);
 *     gate_s = sigmoid(sgn(dot_s) * sqrt(max(|dot_s|, 1e-6f)));
 *     gated[s,d] = val[d] * gate_s;
 *     normed = grouped_rmsnorm(gated, ple_norm_conv);
 *     conv_out = silu(dilated_causal_conv1d(normed, ple_conv1d, kern=4, dil=3));
 *       out[c,t] = sum_{k=0..3} w[c*4+k] * normed[c, t - (3-k)*3] (hist_ring size 16).
 *     res_hc += gated + conv_out.
 *  3. GDN (30 layers, (il+1)%4 != 0):
 *     qkvz = W_qkvz @ cur [M, 12288] -> q[2048]|k[2048]|v[4096]|z[4096].
 *     ba = W_ba @ cur [M, 64] -> beta[32]|alpha[32].
 *     beta = sigmoid(beta_raw); decay = exp(softplus(alpha_raw + dt_bias) * ssm_a) (ssm_a < 0).
 *     conv_out = silu(causal_conv1d(qkv, ssm_conv1d, kern=4)) over 8192 ch (ring size 4).
 *     Q[16,128], K[16,128]: L2 norm x / sqrt(sum(x^2) + eps) (eps=1e-6).
 *     Recurrence state S[32, 128(j), 128(i)] (contiguous along i):
 *       HEAD BROADCAST IS MODULO: h_k = h_v % 16 (NOT h_v / 2!!).
 *       sk[j] = sum_i S[h_v,j,i]*k[h_k,i]; delta[j] = (v[h_v,j] - dec*sk[j]) * beta;
 *       S[h_v,j,i] = dec*S[h_v,j,i] + delta[j]*k[h_k,i];
 *       out[h_v,j] = (sum_i S[h_v,j,i]*q[h_k,i]) / sqrt(128).
 *     Gated RMSNorm: RMSNorm(out[h_v], ssm_norm, eps) * SIGMOID(z[h_v])!!
 *       *** CRITICAL: SIGMOID(z), NOT SILU(z) (qwen4exp.cpp:719)!! ***
 *  4. QSA Full Attn (10 layers, (il+1)%4 == 0, plus MTP blk.40):
 *     n_head=16, n_kv=2, head_dim=256, rope_dim=64, rope_theta=1e7, kq_scale=1/16.
 *     Qcur_full [M, 8192]: interleaved per head [q_h(256) | gate_h(256)].
 *     Q/K RMSNorm (256), then partial NeoX IMRoPE on dims 0..63: pair p in 0..31
 *       rotates (x[p], x[p+32]) with angle = pos * pow(rope_theta, -2*p/64); dims 64..255 unchanged.
 *     Indexer (idx_n_head=4, idx_dim=128, kpool=4, top_k=2048 -> 512 blocks):
 *       raw key = index_k_proj @ cur [M, 128] (NO norm, NO RoPE).
 *       block b = {4b, 4b+1, 4b+2, 4b+3}: pool_k[b] = IMRoPE(RMSNorm(mean(raw[4b..4b+3]), index_k_norm), pos=4b).
 *       idx_q = IMRoPE(RMSNorm(index_q_proj @ cur [M,4,128], index_q_norm), pos=t).
 *       score[t,b] = sum_{h=0..3} max(0, dot(idx_q[t,h], pool_k[b])) / sqrt(128) for b < (t+1)/4.
 *       If (t+1)/4 <= 512: dense causal attention over 0..t.
 *       Else: top 512 blocks (2048 tokens) + tail tokens [4*((t+1)/4) .. t] (0..3 tokens).
 *     Output gate: attn_out[h,d] *= sigmoid(gate[h,d]), then attn_output @ attn_out.
 *  5. MoE FFN (every layer):
 *     router = F32 [256, 2048]; probs = softmax(router @ x); top-8; renorm sum >= 6.103515625e-5f;
 *     multiply by expert_weights_scale if > 0.
 *     routed: sum_{k=0..7} w_k * down_e(silu(gate_e(x)) * up_e(x)).
 *     shared: ffn_out = moe_out + sigmoid(dot(ffn_gate_inp_shexp, x)) * down_sh(silu(gate_sh(x)) * up_sh(x)).
 *  6. MTP (blk.40):
 *     eh_cat[m, s] = [RMSNorm(tok_embd[m], enorm) ; RMSNorm(h_prev[m, s], hnorm[s])] (4096 per stream);
 *     res_hc[m, s] = eh_proj @ eh_cat[m, s] (2048 per stream);
 *     then blk.40 QSA + MoE, save h_nextn = res_hc, then blk.40.nextn.hc_head_* + shared output.weight.
 *
 * ============================================================================
 * EXACT KERNEL SIGNATURES (20 kernels):
 *
 *  1. q4_embed_hc_init(const u8* W, int ty, const i32* ids, float* out, int M, int D, int hc)
 *     - Grid: (M, 1, 1), Block: (256, 1, 1)
 *     - Copies embedding row ids[m] into out[(m*hc + s)*D .. +D-1] for all s in 0..hc-1.
 *
 *  2. q4_quantize_q8_1(const float* X, u8* Xq, int M, int K)
 *     - Grid: ((K/32), M, 1), Block: (32, 1, 1)
 *     - Quantizes X[m, k] -> Q4BlockQ8_1[m*(K/32) + blk].
 *
 *  3. q4_linear(const u8* W, int ty, const float* X, float* Y, int M, int N, int K)
 *     - Grid: ((N + 3) / 4, M, 1) (or M handled internally; host queries launch policy — FIXED ABI:
 *       grid.x = (N + 3) / 4, grid.y = 1, block.x = 128, kernel loops m = 0..M-1 OR grid.y = M!
 *       Let's fix: grid = ((N + 3) / 4, M, 1), block = (128, 1, 1) -> each warp computes 1 output row for token blockIdx.y!
 *       AND for M > 1 batched fast path in Wave 2+, optional q4_gemm_tiled(...)!)
 *
 *  4. q4_linear_q8(const u8* W, int ty, const u8* Xq, float* Y, int M, int N, int K)
 *     - Grid: ((N + 3) / 4, M, 1), Block: (128, 1, 1)
 *     - DP4A GEMV for ty in {Q4_K(12), Q6_K(14), Q8_0(8), Q5_K(13), Q4_0(2), Q5_0(6), IQ4_NL(20), IQ4_XS(23)}.
 *
 *  5. q4_bf16_to_q8_0(const u16* W_bf16, u8* W_q8, int N, int K)
 *     - Grid: ((K/32), N, 1), Block: (32, 1, 1)
 *     - Converts BF16 [N, K] weight to standard GGML Q8_0 (34 B per 32 elems) on load.
 *
 *  6. q4_grouped_rmsnorm(const float* x, const float* w, float* y, int M, int hc, int D, float eps)
 *     - Grid: (M * hc, 1, 1), Block: (256, 1, 1)
 *     - Per-(m,s) RMSNorm over D with w[s*D + d] (if w == NULL, gamma = 1).
 *
 *  7. q4_hc_scale_silu_split(const float* lo_in, int lo_stride, float* lo_silu,
 *                            const float* inj_in, int inj_stride, float* inj_out,
 *                            int M, int hc_lr, int hc)
 *     - Grid: (M, 1, 1), Block: (256, 1, 1)
 *     - lo_silu[m*hc_lr + i] = silu(lo_in[m*lo_stride + i] / hc);
 *       if (inj_in && inj_out) inj_out[m*hc + s] = inj_in[m*inj_stride + s] / hc.
 *
 *  8. q4_hc_pre_mix(const float* xn, const float* gate, float* mixed, int M, int hc, int D)
 *     - Grid: ((D + 255) / 256, M, 1), Block: (256, 1, 1)
 *     - mixed[m*D + d] = (1.0f / hc) * sum_s xn[(m*hc+s)*D + d] * sigmoid(gate[(m*hc+s)*D + d]).
 *
 *  9. q4_hc_combine(float* res_hc, const float* block_out, const float* inject, int M, int hc, int D)
 *     - Grid: ((D + 255) / 256, M * hc, 1), Block: (256, 1, 1)
 *     - res_hc[(m*hc+s)*D + d] += (2.0f * sigmoid(inject[m*hc + s])) * block_out[m*D + d].
 *
 * 10. q4_ple_gate_value(const float* key, const float* hidden, const float* val,
 *                       const float* w_nk, const float* w_nq, float* gated_out,
 *                       int M, int hc, int D, float eps)
 *     - Grid: (M * hc, 1, 1), Block: (256, 1, 1)
 *
 * 11. q4_ple_conv1d_add(float* res_hc, const float* gated, const float* normed,
 *                       const float* conv_w, float* conv_hist, int hist_pos,
 *                       int M, int hc_dim, int kern, int dil)
 *     - Grid: ((hc_dim + 255) / 256, 1, 1), Block: (256, 1, 1)
 *     - conv_hist is [16, hc_dim] ring (slot (hist_pos + t) & 15).
 *
 * 12. q4_gdn_conv_silu(const float* qkv_in, int qkv_stride, const float* conv_w,
 *                      float* conv_hist, int hist_pos, float* conv_out, int M, int conv_dim)
 *     - Grid: ((conv_dim + 255) / 256, 1, 1), Block: (256, 1, 1)
 *     - conv_hist is [4, conv_dim] ring (slot (hist_pos + t) & 3), kern=4.
 *
 * 13. q4_gdn_prep_beta_decay(const float* ba, int ba_stride, const float* alpha_sep,
 *                            const float* dt_bias, const float* ssm_a,
 *                            float* beta_out, float* decay_out, int M, int n_v_heads)
 *     - Grid: (M, 1, 1), Block: (32, 1, 1)
 *
 * 14. q4_gdn_l2_norm_qk(float* conv_out, int conv_dim, int n_k_heads, int head_dim, int M, float eps)
 *     - Grid: (2 * n_k_heads, M, 1), Block: (128, 1, 1)
 *
 * 15. q4_gdn_recurrence(float* S, const float* conv_out, int conv_dim,
 *                       const float* decay, const float* beta, float* out,
 *                       int M, int n_k_heads, int n_v_heads, int head_dim)
 *     - Grid: (n_v_heads, head_dim / 16, 1), Block: (128, 1, 1)  [8 lanes/row, 16 rows/block]
 *
 * 16. q4_gdn_gated_rmsnorm(const float* x, const float* w, const float* z, int z_stride,
 *                          float* y, int M, int n_v_heads, int head_dim, float eps)
 *     - Grid: (n_v_heads, M, 1), Block: (128, 1, 1)
 *     - Uses SIGMOID(z), NOT silu(z)!
 *
 * 17. q4_qsa_qkg_norm_rope_kv(const float* q_full, const float* k_raw, const float* v_raw,
 *                             const float* q_norm_w, const float* k_norm_w,
 *                             float* q_out, float* gate_out, u8* kv_k, u8* kv_v, int kv_ty,
 *                             int pos0, int M, int n_head, int n_kv, int head_dim,
 *                             int rope_dim, float rope_theta, float eps)
 *     - Grid: (n_head + n_kv, M, 1), Block: (256, 1, 1)
 *     - kv_ty: 1 (F16) or 8 (Q8_0, 34 B per 32 elems); KV cache layout [max_seq, n_kv, head_dim].
 *
 * 18. q4_idx_store_raw(const float* k_raw, float* idx_raw_cache, int pos0, int M, int idx_dim)
 *     - Grid: (M, 1, 1), Block: (128, 1, 1)
 *
 * 19. q4_idx_pool_blocks(const float* idx_raw_cache, float* idx_pool_cache, const float* k_norm_w,
 *                        int b_start, int n_blocks, int idx_dim, int rope_dim,
 *                        float rope_theta, float eps, int kpool)
 *     - Grid: (n_blocks, 1, 1), Block: (128, 1, 1)
 *
 * 20. q4_idx_q_norm_rope(float* idx_q, const float* q_norm_w, int pos0, int M,
 *                        int n_idx_heads, int idx_dim, int rope_dim, float rope_theta, float eps)
 *     - Grid: (n_idx_heads, M, 1), Block: (128, 1, 1)
 *
 * 21. q4_idx_score_topk(const float* idx_q, const float* idx_pool_cache, float* scores_scratch,
 *                       i32* top_blocks, int pos0, int M, int n_idx_heads, int idx_dim,
 *                       int kpool, int top_k_blocks, int max_blocks_stride)
 *     - Grid: (M, 1, 1), Block: (256, 1, 1)
 *     - Computes all valid block scores into scores_scratch[m*max_blocks_stride + b], selects top_k_blocks.
 *
 * 22. q4_qsa_flash_attn(const float* q, const float* gate, const u8* kv_k, const u8* kv_v, int kv_ty,
 *                       const i32* top_blocks, int top_k_blocks, int kpool, float* out,
 *                       int pos0, int M, int n_head, int n_kv, int head_dim, float kq_scale)
 *     - Grid: (n_head, M, 1), Block: (128, 1, 1) (or 256 — fixed 256 so 1 thread/dim for head_dim=256!)
 *
 * 23. q4_moe_router_topk8(const float* x, const float* router_w, i32* top_ids, float* top_w,
 *                         int M, int D, int n_expert, int k_used, float w_scale)
 *     - Grid: (M, 1, 1), Block: (256, 1, 1)
 *
 * 24. q4_moe_gu_silu(const Q4ExpPtr* exp_tab, int direct_active, int gate_ty, int up_ty,
 *                    const i32* top_ids, const float* x, const u8* x_q8, float* act_out,
 *                    int M, int D, int n_ff_exp, int k_used)
 *     - Grid: ((n_ff_exp + 3) / 4, M * k_used, 1), Block: (128, 1, 1)
 *
 * 25. q4_moe_dn_reduce(const Q4ExpPtr* exp_tab, int direct_active, int down_ty,
 *                      const i32* top_ids, const float* top_w, const float* act, const u8* act_q8,
 *                      float* moe_out, int M, int D, int n_ff_exp, int k_used)
 *     - Grid: ((D + 3) / 4, M, 1), Block: (128, 1, 1)
 *
 * 26. q4_silu_mul(const float* g, const float* u, float* y, int N)
 *     - Grid: ((N + 255) / 256, 1, 1), Block: (256, 1, 1)
 *
 * 27. q4_shexp_gate_add(const float* x, const float* w_gate_shexp, const float* s_out,
 *                       float* moe_out, int M, int D)
 *     - Grid: (M, 1, 1), Block: (256, 1, 1)
 *
 * 28. q4_mtp_prep_eh(const float* tok_embd, const float* h_prev, const float* enorm_w,
 *                    const float* hnorm_w, float* eh_cat, int M, int hc, int D, float eps)
 *     - Grid: (M * hc, 1, 1), Block: (256, 1, 1)
 *
 * 29. q4_argmax(const float* logits, i32* out_id, float* out_val, int M, int V)
 *     - Grid: (M, 1, 1), Block: (256, 1, 1)
 * ============================================================================ */

#endif // LLB_QWEN4_ABI_H
