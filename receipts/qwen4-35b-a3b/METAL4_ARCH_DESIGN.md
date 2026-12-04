# Qwen4-35B-A3B (`qwen4exp`) Native macOS Metal 4 + Eureka Metal-Native Cartridge (`.em4c` v1) — Architecture & Kernel Design Blueprint

**Status:** Wave 0 Architecture Blueprint (Frozen for Wave 1 Parallel Execution)  
**Source Baseline Audited:** `/Users/omen/eureka-engine` @ `6173ad0` (Wave 2 `qwen4exp` 45-kernel CUDA suite: `host/llb_qwen4_abi.h`, `host/llb_qwen4_fmt.h`, `host/llb_qwen4.h`, `host/llb_qwen4.cuh`, `tools/sys1dual/serve.c`, `backends/metal/build.sh`, `backends/metal/server/src/serve.c`, `receipts/qwen4-35b-a3b/{PREREG.md,LEDGER.md}`)  
**Target Silicon (Live-Probed):** Apple M5 Pro (`Mac17,8`) — **18 CPU cores** (`6` P-cores + `12` E-cores), **20 GPU cores** (`MTLGPUFamilyApple10` + `MTLGPUFamilyMetal4`), **48.00 GiB Unified Memory** (`51,539,607,552 B` @ **307 GB/s** peak), **`recommendedMaxWorkingSetSize = 37.44 GiB`** (`40,200,896,512 B`), **`maxBufferLength = 28.08 GiB`** (`30,150,672,384 B`), **`maxThreadgroupMemoryLength = 32 KiB`** (`32,768 B`), macOS SDK **27.2**, Metal 4 (`metalfe-32023.922.4`) + `MetalPerformancePrimitives.framework` (`mpp::tensor_ops::matmul2d`).

> **Verified Metal 4 Build Invocation (SDK 27.2 Cryptex Toolchain Caveat):**  
> Invoke `DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer xcrun metal -std=metal4.0 -O3 -c ...` and `xcrun metallib ...` **WITHOUT `-sdk macosx`** (adding `-sdk macosx` fails on SDK 27.2 because `MetalToolchain-v27.2.47.0` is mounted via cryptex rather than inside `MacOSX.sdk`). Verified live with `<MetalPerformancePrimitives/MetalPerformancePrimitives.h>`.

---

## 1. Exact Layer-by-Layer Forward Pass Graph, Tensor Inventory & Numerical Invariants

### 1.1 Model Hyperparameters (`qwen4exp` Ground Truth)

| Parameter | Symbol | Exact Value | GGUF Key |
|---|---:|---:|---|
| Trunk Layers | `n_layer` | `40` (`30` GDN + `10` QSA) | `qwen4exp.block_count` (note: subtract `nextn` if embedded) |
| MTP NextN Layers | `n_layer_nextn` | `1` (`blk.40`, QSA full-attn) | `qwen4exp.nextn_predict_layers` |
| Hidden Dim / Vocab | `D`, `V` | `2048`, `248320` | `qwen4exp.embedding_length`, `tokenizer.ggml.tokens` |
| Max Context / RMSNorm eps | `n_ctx`, `eps` | `1048576`, `1e-6` | `qwen4exp.context_length`, `qwen4exp.attention.layer_norm_rms_epsilon` |
| Hyper-Connections (HC) | `hc`, `hc_dim`, `hc_lr` | `4`, `8192`, `256` | `qwen4exp.hyper_connection.{count,low_rank}` |
| Layer-1 PLE / Engram | `ple_layer`, `ngram`, `heads`, `hd`, `kern`, `dil` | `1`, `3`, `16` (`2×8`), `128`, `4`, `3` | `qwen4exp.ple.*`, `ple_eos_token_id = 248044` |
| GDN (30L: `(il+1)%4 != 0`) | `n_k`, `n_v`, `d_state`, `d_inner`, `d_conv` | `16`, `32`, `128`, `4096`, `4` | `qwen4exp.ssm.{group_count,time_step_rank,state_size,inner_size,conv_kernel}` |
| QSA (10L: `il%4 == 3` + `blk.40`) | `n_head`, `n_kv`, `hd`, `n_rot`, `theta` | `16`, `2`, `256`, `64`, `1e7` | `qwen4exp.attention.*`, `qwen4exp.rope.*` (`sections=[11,11,10,0]`) |
| QSA Sparse Indexer | `idx_h`, `idx_d`, `kpool`, `top_k` | `4`, `128`, `4`, `2048` (`512` blocks) | `qwen4exp.attention.indexer.*`, `compress_ratios` |
| MoE FFN (All 40L + `blk.40`) | `n_exp`, `k_used`, `ff_exp`, `ff_sh` | `256`, `8`, `512`, `512` | `qwen4exp.expert*` |
| Control Tokens | `bos`, `eos`, `pad` | `248044`, `248046` (`<|im_end|>`), `248044` (`<|endoftext|>`) | `tokenizer.ggml.{bos,eos,padding}_token_id` |

---

### 1.2 Exact Layer-by-Layer Forward Pass Dataflow Graph

```mermaid
flowchart TD
    IN["Input token IDs [M]"] --> EMB["token_embd [248320, 2048] -> broadcast x4 -> res_hc [M, 4, 2048]"]
    EMB --> L0["Layers il = 0..39 (Loop)"]

    subgraph LAYER["Single Trunk Layer il (0..39)"]
        direction TB
        PLE_CHK{"il == 1 (PLE/Engram)?"}
        PLE_CHK -- "Yes" --> PLE["CPU/mmap gather 16x128 -> emb[M,2048] (EOS=248044 resets 3-gram)\nkey=ple_key@emb [M,8192], val=ple_value@emb [M,2048]\ngate_s = sigmoid(sgn(dot(RMS(k),RMS(h))/sqrt(D)) * sqrt(max(|dot|,1e-6)))\ngated = val * gate_s -> normed = GRMSNorm(gated)\nconv = silu(dilated_conv1d(normed, kern=4, dil=3, ring=16))\nres_hc += gated + conv"]
        PLE_CHK -- "No" --> HC1
        PLE --> HC1

        HC1["Pre-Attn HC Mixer (FP32 act!)\nxn = GRMSNorm(res_hc, hc_attn_norm) [M,4,2048]\nlo_inj = (hc_attn_di @ xn) / 4 -> lo = silu(lo[0..255]), inj = lo_inj[256..259]\ngate = hc_attn_up @ lo [M,4,2048]\ncur[d] = (1/4) * sum_s xn[s,d] * sigmoid(gate[s,d]) -> [M,2048]"]

        HC1 --> MIX_CHK{"(il+1) % 4 != 0?"}
        MIX_CHK -- "Yes (30 GDN Layers)" --> GDN["GDN Linear Attention\nqkvz = wqkv_z @ cur [M,12288] -> q[2048]|k[2048]|v[4096]|z[4096]\nba = ssm_ba @ cur [M,64] -> beta=sigmoid(b), decay=exp(softplus(a+dt)*ssm_a)\nconv = silu(causal_conv1d(qkv, kern=4, ring=4)) [M,8192]\nL2Norm(q[16,128], eps=1e-6), L2Norm(k[16,128], eps=1e-6)\nRecurrence S[32,128,128] with MODULO h_k = h_v % 16!\nGated RMSNorm(out, ssm_norm, eps) * SIGMOID(z)  [NOT SiLU!]\nblock_out = ssm_out @ normed [M,2048]"]
        MIX_CHK -- "No (10 QSA Layers: il=3,7,...,39)" --> QSA["QSA Full Sparse Attention\nwq@cur -> [M,16,512] interleaved [q_h(256)|gate_h(256)]\nwk@cur [M,2,256], wv@cur [M,2,256], idx_k_raw = idx_k_proj@cur [M,128]\nQ/K RMSNorm(256) + Partial NeoX IMRoPE(dims 0..63, theta=1e7) -> KV cache\nIndexer: pool complete 4-tok blocks -> RMSNorm + IMRoPE(pos=4b)\nIf (pos+1)/4 > 512: idx_q RMSNorm+IMRoPE -> ReLU-dot -> Top-512 blocks + tail\nGQA 16:2 FlashAttn (kq_scale=1/16) * sigmoid(gate) -> wo @ out [M,2048]"]

        GDN --> HCC1["Post-Attn HC Combine\nres_hc[s,d] += (2 * sigmoid(inj[s])) * block_out[d]"]
        QSA --> HCC1
        HCC1 --> HC2["Pre-FFN HC Mixer (hc_ffn_norm, hc_ffn_di, hc_ffn_up) -> cur [M,2048]"]
        HC2 --> MOE["MoE FFN (256 experts, top-8 + 1 shared)\nrouter_w @ cur [M,256] -> softmax -> top-8 (tie: lower id) -> renorm(>=2^-14)\nrouted = sum_k w_k * down_e(silu(gate_e(cur)) * up_e(cur))\nshared = sigmoid(dot(shexp_gate_inp, cur)) * down_sh(silu(gate_sh(cur))*up_sh(cur))\nblock_out = routed + shared [M,2048]"]
        MOE --> HCC2["Post-FFN HC Combine\nres_hc[s,d] += (2 * sigmoid(inj[s])) * block_out[d]"]
    end

    L0 --> SAVE_H["Save h_nextn = res_hc [M,4,2048] (if MTP enabled)"]
    SAVE_H --> HEAD_HC["Final Head HC Mixer (NO separate output_norm!)\noutput_hc_norm + output_hc_down (BF16) + output_hc_up (BF16) -> [m_out, 2048]"]
    HEAD_HC --> LM["output.weight [248320, 2048] -> logits [m_out, 248320] -> GPU argmax"]

    SAVE_H -. "MTP Draft Loop (K=1..4)" .-> MTP["blk.40 MTP NextN\nShared token_embd -> eh_cat[4,4096]=[RMS(e,enorm); RMS(h_s,hnorm_s)]\nres_hc = nextn.eh_proj @ eh_cat [4,2048]\nblk.40 QSA + MoE -> save h_out\nnextn.hc_head_* -> Top-32K/41K Sliced/Indexed output.weight -> draft_id"]
```

---

### 1.3 Complete Tensor Inventory & Exact Shapes (`ne[0] = K_in, ne[1] = N_out`)

| Scope | GGUF Tensor Name | Shape `[K_in, N_out, ...]` (GGUF order) | Count | `Q4_K_M` Dtype | Notes / Fallbacks |
|---|---|---|---:|---|---|
| Global | `token_embd.weight` | `[2048, 248320]` | 1 | `Q4_K` (`286.06 MB`) | Shared by trunk + MTP `blk.40` |
| Global | `output.weight` | `[2048, 248320]` | 1 | `Q6_K` (`417.18 MB`) | Shared by trunk + MTP draft slice |
| Global | `output_hc_norm.weight` | `[2048, 4]` (`8192`) | 1 | `F32` (`32.8 KB`) | Grouped RMSNorm (NO `output_norm`!) |
| Global | `output_hc_down.weight` | `[8192, 256]` | 1 | `BF16` (`4.19 MB`) | Keep exact `BF16` by default |
| Global | `output_hc_up.weight` | `[256, 8192]` | 1 | `BF16` (`4.19 MB`) | Keep exact `BF16` by default |
| PLE Table | `per_layer_token_embd.weight` | `[128, 160003584]` | 1 | `Q5_0` (`14.08 GB`) | `88 B/row` (`IQ4_NL` `72 B/row` in UD); optional `.scale` (`F32`) |
| Layer 1 PLE | `blk.1.ple_{key,value}.weight` | `[2048, 8192]`, `[2048, 2048]` | 2 | `BF16` (`41.94 MB`) | Gate key & value projections |
| Layer 1 PLE | `blk.1.ple_norm_{key,query,conv}.weight` | `[2048, 4]` (`8192`) | 3 | `F32` (`98.3 KB`) | Per-stream RMSNorm gammas |
| Layer 1 PLE | `blk.1.ple_conv1d.weight` | `[4, 8192]` | 1 | `BF16`→`F32` (`131 KB`) | Upcast to `F32` on load (`kern=4, dil=3`) |
| All 40L + 40 | `blk.{i}.hc_{attn,ffn}_norm.weight` | `[2048, 4]` (`8192`) | 80+2 | `F32` (`2.62 MB`) | Per-stream RMSNorm gammas |
| All 40L + 40 | `blk.{i}.hc_{attn,ffn}_down_inject.weight` | `[8192, 260]` | 80+2 | `BF16` (`340.8 MB`) | Fallback: separate `*_down [8192,256]` + `*_inject [8192,4]` |
| All 40L + 40 | `blk.{i}.hc_{attn,ffn}_up.weight` | `[256, 8192]` | 80+2 | `BF16` (`335.5 MB`) | `40L` HC mats total `676.33 MB` (`+8.39` out + `2.65` norm = `687.37 MB`) |
| 30 GDN | `blk.{i}.attn_qkv_gate.weight` | `[2048, 12288]` | 30 | `14×Q6_K + 16×Q4_K` (`515.51 MB`) | Fallback: `attn_qkv [2048,8192]` + `attn_gate [2048,4096]` |
| 30 GDN | `blk.{i}.ssm_beta_alpha.weight` | `[2048, 64]` | 30 | `BF16` (`7.86 MB`) | Fallback: `ssm_ba` or `ssm_beta [2048,32]` + `ssm_alpha [2048,32]` |
| 30 GDN | `blk.{i}.ssm_conv1d.weight` | `[4, 8192]` | 30 | `F32` (`3.93 MB`) | Causal depthwise `kern=4` |
| 30 GDN | `blk.{i}.ssm_dt.bias`, `blk.{i}.ssm_a` | `[32]`, `[32]` | 60 | `F32` (`7.7 KB`) | `ssm_a < 0` decay exponent |
| 30 GDN | `blk.{i}.ssm_norm.weight` | `[128]` | 30 | `F32` (`15.4 KB`) | Shared across all 32 `v`-heads |
| 30 GDN | `blk.{i}.ssm_out.weight` | `[4096, 2048]` | 30 | `Q4_K` (`141.56 MB`) | Output projection |
| 10 QSA + 40 | `blk.{i}.attn_{q,k,v,output}.weight` | `[2048,8192]`, `[2048,512]`, `[2048,512]`, `[4096,2048]` | 40+4 | `Q4_K` (`6×wv Q6_K`, `155.00 MB`) | `wq` outputs interleaved `[q_h(256)\|gate_h(256)]` |
| 10 QSA + 40 | `blk.{i}.attn_{q,k}_norm.weight` | `[256]`, `[256]` | 20+2 | `F32` (`20.5 KB`) | Applied BEFORE partial NeoX IMRoPE |
| 10 QSA + 40 | `blk.{i}.indexer.{q,k}_proj.weight` | `[2048, 512]`, `[2048, 128]` | 20+2 | `BF16`/`Q8_0` | Indexer projections (`q` only needed at `seq > 2051`) |
| 10 QSA + 40 | `blk.{i}.indexer.{q,k}_norm.weight` | `[128]`, `[128]` | 20+2 | `F32` (`10.2 KB`) | Applied to `idx_q` and mean-pooled 4-token `idx_k` |
| All 40L + 40 | `blk.{i}.ffn_gate_inp.weight` | `[2048, 256]` | 40+1 | `F32` (`83.89 MB`) | MoE router |
| All 40L + 40 | `blk.{i}.ffn_gate_inp_shexp.weight` | `[2048]` | 40+1 | `F32` (`328 KB`) | Scalar sigmoid gate for shared expert |
| All 40L + 40 | `blk.{i}.ffn_{gate,up,down}_shexp.weight` | `[2048,512]`, `[2048,512]`, `[512,2048]` | 120+3 | `Q4_K`/`Q6_K` (`76.51 MB`) | Always active (`1` shared expert) |
| All 40L + 40 | `blk.{i}.ffn_{gate,up,down}_exps.weight` | `[2048,512,256]`, `[2048,512,256]`, `[512,2048,256]` | 120+3 | `gate/up Q4_K`; `down 20×Q6_K + 20×Q4_K` (`19,503.51 MB`) | Fallback: merged `ffn_gate_up_exps [2048,1024,256]` |
| MTP `blk.40` | `blk.40.nextn.{eh_proj,enorm,hnorm,hc_head_*}` | `[4096,2048]`, `[2048]`, `[8192]`, `[8192]`, `[8192,256]`, `[256,8192]` | 6 | `Q6_K`/`F32`/`BF16` | Total unique `blk.40` = `574.72 MB` (`52.53` trunk + `522.19` exps) |

---

### 1.4 The 11 Critical Numerical Invariants (Non-Negotiable Bit-Accuracy Rules)

Every Wave 1 Metal 4 kernel MUST enforce these exact invariants verified line-by-line against `llb_qwen4_abi.h`, `llb_qwen4_fmt.h`, `llb_qwen4.h`, and `llb_qwen4.cuh`:

1. **GDN Modulo Head Broadcast (`h_k = h_v % 16`, NOT `h_v / 2`!):**  
   `n_k_heads = 16`, `n_v_heads = 32`. Value head `h_v ∈ [0..31]` pairs with `Q`/`K` head `h_k = h_v % 16` (`llb_qwen4.cuh:1388`). Using `h_v / 2` silently corrupts every GDN layer!
2. **GDN Output Gate is `SIGMOID(z)`, NOT `SiLU(z)`:**  
   `y[h_v, d] = RMSNorm(out[h_v], ssm_norm, 1e-6) * sigmoid(z[h_v, d])` (`llb_qwen4.cuh:1458`). Also `Q` and `K` use **pure L2 norm** (`x / sqrt(sum(x^2) + 1e-6)`, NO `/D` divisor), and `out` is scaled by `1 / sqrt(128)`.
3. **GDN Decay Equation (`ssm_a < 0`):**  
   `beta = sigmoid(beta_raw)`; `decay = exp(softplus(alpha_raw + dt_bias) * ssm_a)` where `softplus(x) = (x > 20.0f) ? x : log1p(exp(x))`. `ssm_beta_alpha` ALWAYS uses FP32 activations (`cur`), never quantized activations.
4. **No Separate `output_norm` — Final `output_hc_*` Mixer Produces LM-Head Input:**  
   After layer 39 (and after MTP `blk.40`), there is **no** final RMSNorm. Instead, `output_hc_norm` + `output_hc_down` + `output_hc_up` (with `out_inj = NULL`) mixes the 4 streams directly into `[m_out, 2048]` for `output.weight`.
5. **HC Mixer Scaling & FP32 Activation Rule (`DROP-02` Proof):**  
   - `lo_silu = silu((W_down @ xn) * (1.0f / hc))`; `inj = (W_inject @ xn) * (1.0f / hc)`.
   - `mixed[d] = (1.0f / hc) * sum_{s=0..3} xn[s, d] * sigmoid(gate[s, d])`.
   - `combine: res_hc[s, d] += (2.0f * sigmoid(inj[s])) * block_out[d]`.
   - **NEVER quantize HC activations to `Q8_1`** (`DROP-02`: `2.1×` worse L2 error on SiLU-skewed `lo[256]` with 0% speedup because `AI = 1.0`). Even when `hc_*` weights are `Q8_0_M5`, multiply **`Q8_0_M5 × FP32`** (`cos = 0.999990`). Keep final `output_hc_down`/`output_hc_up` (`8.39 MB`) in exact **`BF16`**.
6. **Layer-1 PLE / Engram Exact Hash, EOS Reset & Dilated Conv1D:**  
   - `ctx[0] = cur_tok`; for `s = 1..2`, if `prev[s-1] < 0` or `prev[s-1] == 248044` (`ple_eos_token_id`), cut and set `ctx[s..2] = 248044`.
   - For `n ∈ {2, 3}`: `mixed = XOR_{j=0..n-1} ((uint64_t)ctx[j] * ple_multipliers[j])`; `row[h] = (mixed % head_vocab_sizes[h]) + head_offsets[h]`.
   - Signed-sqrt gate: `dot_s = sum_d(RMS(key[s]) * RMS(res_hc[s])) / sqrt(2048)`; `sgn = (dot_s > 0) ? 1 : (dot_s < 0 ? -1 : 0)`; `gate_s = sigmoid(sgn * sqrt(max(|dot_s|, 1e-6f)))`; `gated[s, d] = val[d] * gate_s`.
   - Dilated causal conv1d (`kern = 4`, `dil = 3`, ring buffer `[16, 8192]` indexed `(pos & 15)`): `conv[c, t] = sum_{k=0..3} w[c*4 + k] * normed[c, t - (3 - k)*3]` (zero if `ptap < 0`).
   - Residual add includes **BOTH** terms: `res_hc += gated + silu(conv)` (`llb_qwen4.cuh:1330`).
7. **Partial NeoX IMRoPE (`dims 0..63`, `theta = 1e7`):**  
   Rotate **only** `p ∈ 0..31` pairing `(x[p], x[p + 32])` (`dims 64..255` untouched!). Use double-single Cody-Waite range reduction with the exact 32-entry `kQ4RopeInvFreq64` + `kQ4RopeInvFreq64Lo` tables (`llb_qwen4.cuh:58-78`) so angle accuracy stays `< 1e-6` up to `pos = 131,072` with zero FP64 hardware dependency (Apple GPU has no fast FP64!).
8. **QSA Interleaved `[q_h | gate_h]` & Exact Sparse Indexer Threshold (`seq > 2051`):**  
   - `wq @ cur` emits `[M, 16, 512]` where head `h` is `[q_h(0..255) | gate_h(256..511)]`.
   - `idx_k_raw = index_k_proj @ cur` (`FP32` act) is stored raw (NO norm, NO RoPE) into `idx_raw_cache[pos, 128]`.
   - Complete block `b` (`{4b..4b+3}`) is mean-pooled, RMSNorm'd with `idx_k_norm`, and IMRoPE'd at **`pos = 4 * b`**.
   - Dense causal attention whenever `n_blocks = (pos + 1) / 4 <= 512` (exact threshold `seq_len <= 2051`). Sparse engages strictly for `n_blocks > 512`: `score[t, b] = (1/sqrt(128)) * sum_{h=0..3} max(0, dot(idx_q[t, h], pool_k[b]))`; top-512 blocks (`2048` tokens) + incomplete tail `[4*n_blocks .. t]` (`0..3` tokens).
   - Attention output is multiplied by **`sigmoid(gate)`** BEFORE `wo`.
9. **MoE Router Softmax, Tie-Break, Renorm Floor & Shared Expert Gate:**  
   - `probs = softmax(router_w @ cur)` over `256` experts; top-8 selection breaks ties strictly in favor of **lower expert index** (`v > bv || (v == bv && e < bi)`).
   - Renormalize weights by `max(sum_top8, 6.103515625e-5f)` (`2^-14`) and multiply by `expert_weights_scale` if `> 0`.
   - Shared expert adds `sigmoid(dot(ffn_gate_inp_shexp, cur)) * down_sh(silu(gate_sh(cur)) * up_sh(cur))`.
10. **MTP `blk.40` Pairing & Clean Draft KV:**  
    - `eh_cat[m, s] = [RMSNorm(token_embd[m], nextn.enorm) ; RMSNorm(h_prev[m, s], nextn.hnorm[s])]` (`4096` per stream), then `nextn.eh_proj` projects `[M*4, 4096] -> [M*4, 2048]`.
    - During prompt prefill, populate `blk.40` KV cache with `(next_tok = ids[k+1], h_prev = h_trunk[k])` at `pos_mtp = k` for `k = 0..n_ids-2`. After each verify cycle accepting `n_accept > 0` tokens, refresh `blk.40` KV cache with `(out_toks[0..n_accept-1], h_trunk[0..n_accept-1])`.
    - Top-32K/41K MTP draft head slice dynamically appends up to `1024` unseen prompt token IDs per prompt and remaps `draft_ids[argmax]` — **100% Class-1 target-exact** because the 40-layer verifier always runs the full `248,320` LM head!
11. **Chat Template & Thinking Delimiters (`encoding_qwen4.py` / `llb_qwen4_fmt.h:1390`):**  
    - Mandatory first turn: `<|im_start|>system\nReasoning effort is set to <off|low|medium|high>.<|im_end|>\n`.
    - Tight `<think>` / `<think></think>` tags with **no** extra newlines (unlike Qwen3.5!).

---

### 1.5 Complete 45-Kernel CUDA Audit (`llb_qwen4.cuh`) → Metal 4 MSL Mapping

Every single one of the 45 `extern "C" __global__ void` kernels in `host/llb_qwen4.cuh` (29 Wave-1 ABI + 16 Wave-2 Turbo) is accounted for below, mapped to Apple M5 Pro (`Apple10` SIMD32 + Metal 4 `mpp::tensor_ops::matmul2d` Neural Accelerators, respecting `maxThreadgroupMemoryLength = 32 KiB`):

| # | CUDA Kernel (`llb_qwen4.cuh`) | Wave | Metal 4 MSL Kernel (`llb_qwen4_metal.metal`) | Apple10 / Metal 4 Strategy & TG Mem Budget |
|---:|---|---|---|---|
| 1 | `q4_embed_hc_init` | W1 | `q4m_embed_hc_init` | 1 TG/tok (`256` thr), supports all GGUF + `.em4c` dtypes, broadcasts to `hc=4` streams (`0 B` TG) |
| 2 | `q4_quantize_q8_1` | W1 | `q4m_quantize_q8_1` (optional) | Not needed for `.em4c` FP16/BF16-act MPP or SIMD32 FP32-act GEMV; kept for exact GGUF `Q8_1` parity mode |
| 3 | `q4_linear` | W1 | `q4m_gemv_f32` | AGX SIMD32 GEMV (`4` simdgroups/TG = `128` thr, `1` row/SG, `uint4`/`ushort4` 128b coalesced loads, `simd_sum`) |
| 4 | `q4_linear_q8` | W1 | `q4m_gemv_q4m5` / `q4m_gemv_gguf` | Native split-plane `Q4_M5`/`Q3_M5`/`Q6_M5`/`Q8_0_M5` + direct GGUF `Q4_K`/`Q6_K`/`IQ*` SIMD32 GEMV (Apple10 has native FP16/FP32 FMA; FP32 accum beats software DP4A!) |
| 5 | `q4_bf16_to_q8_0` | W1 | *(subsumed by #30)* | Offline in `.em4c` repacker or on-load `q4m_bf16_to_q8_m5` for direct GGUF `--fast-hc` |
| 6 | `q4_grouped_rmsnorm` | W1 | `q4m_grouped_rmsnorm` | `float4` vectorized, `256` thr/stream, `simd_sum` + `32 B` TG reduction |
| 7 | `q4_hc_scale_silu_split` | W1 | *(fused into #31/#32)* | Kept as standalone fallback for `--exact` unit testing |
| 8 | `q4_hc_pre_mix` | W1 | *(fused into #33)* | Kept as standalone fallback for `--exact` unit testing |
| 9 | `q4_hc_combine` | W1 | `q4m_hc_combine` | `float4` vectorized `res_hc += (2*sigmoid(inj)) * block_out`, `0 B` TG |
| 10 | `q4_ple_gate_value` | W1 | `q4m_ple_gate_value` | Dual RMSNorm + `dot/sqrt(D)` + signed-sqrt sigmoid gate (`64 B` TG) |
| 11 | `q4_ple_conv1d_add` | W1 | `q4m_ple_conv1d_add` | `256` thr/TG over `hc_dim=8192`, ring `[16, 8192]`, `kern=4, dil=3`, `res_hc += gated + silu(conv)` |
| 12 | `q4_gdn_conv_silu` | W1 | `q4m_gdn_conv_silu` | `float4` conv weight load, ring `[4, 8192]`, `kern=4` + SiLU |
| 13 | `q4_gdn_prep_beta_decay` | W1 | `q4m_gdn_prep_beta_decay` | `1` simdgroup (`32` thr) per token, exact `softplus` threshold `> 20.0f` |
| 14 | `q4_gdn_l2_norm_qk` | W1 | `q4m_gdn_l2_norm_qk` | `128` thr per head (`2*16` TGs × `M`), pure L2 norm (`32 B` TG) |
| 15 | `q4_gdn_recurrence` | W1 | `q4m_gdn_recurrence` | Register-resident `float4 s4[4]` (`8` lanes/row, `16` rows/TG = `128` thr), `simd_shuffle_xor` sub-warp 8-lane sum, **MODULO `h_k = h_v % 16`**, fused `sq + delta*kq`! |
| 16 | `q4_gdn_gated_rmsnorm` | W1 | `q4m_gdn_gated_rmsnorm` | `128` thr/head (`32` TGs × `M`), **`SIGMOID(z)`** (`32 B` TG) |
| 17 | `q4_qsa_qkg_norm_rope_kv` | W1 | `q4m_qsa_qkg_norm_rope_kv` | `256` thr/head, double-single Cody-Waite partial NeoX IMRoPE (`0..63`), writes `F16` or `Q8_0` KV (`1.1 KiB` TG) |
| 18 | `q4_idx_store_raw` | W1 | `q4m_idx_store_raw` | `128` thr/tok raw un-normed/un-RoPEd store (`0 B` TG) |
| 19 | `q4_idx_pool_blocks` | W1 | `q4m_idx_pool_blocks` | `128` thr/block, 4-tok mean + RMSNorm + IMRoPE at `pos = 4*b` (`1.1 KiB` TG) |
| 20 | `q4_idx_q_norm_rope` | W1 | `q4m_idx_q_norm_rope` | `128` thr/head, RMSNorm + IMRoPE at `pos = pos0 + m` (`1.1 KiB` TG) |
| 21 | `q4_idx_score_topk` | W1 | `q4m_idx_score_topk` | `256` thr/tok, `float4` ReLU-dot over 4 heads + 4-pass 8-bit radix histogram (`5.1 KiB` TG `<< 32 KiB`) |
| 22 | `q4_qsa_flash_attn` | W1/2 | `q4m_qsa_flash_attn` | Zero-barrier 8-SG KV-split (`256` thr, `head_dim=256`, `ushort4` F16 KV loads, `8.1 KiB` TG) + `sigmoid(gate)` |
| 23 | `q4_moe_router_topk8` | W1 | `q4m_moe_router_topk8` | `256` thr/tok, `sx[2048]` + `logits[256]` (`10.3 KiB` TG), exact softmax + lower-ID tie-break + `2^-14` renorm |
| 24 | `q4_moe_gu_silu` | W1 | `q4m_moe_gu_silu` | Fused gate+up+SiLU, `x` cached in TG (`8 KiB` for FP32 `[2048]`), reads `x` ONCE per expert pair! |
| 25 | `q4_moe_dn_reduce` | W1 | `q4m_moe_dn_reduce` | Fused 8-expert weighted down-projection + accumulate (`top_w[k] * down_k`), zero intermediate `[8, 2048]` DRAM write! |
| 26 | `q4_silu_mul` | W1 | `q4m_silu_mul` | Elementwise `silu(g)*u` for shared expert (`0 B` TG) |
| 27 | `q4_shexp_gate_add` | W1 | `q4m_shexp_gate_add` | `256` thr/tok dot + sigmoid gate + FMA into `moe_out` (`32 B` TG) |
| 28 | `q4_mtp_prep_eh` | W1 | `q4m_mtp_prep_eh` | `M*4` TGs × `256` thr: dual RMSNorm `[RMS(e,enorm); RMS(h_s,hnorm_s)]` (`64 B` TG) |
| 29 | `q4_argmax` | W1 | `q4m_argmax` + `q4m_mtp_accept` | 2-stage parallel argmax (`256` thr/tok) + GPU-resident MTP accept/reject kernel (avoids mid-loop CPU stalls!) |
| 30 | `q4_bf16_to_q8_split` | W2 | `q4m_bf16_to_q8_m5` | Exact 16B-aligned split-plane `Q8_0_M5` (`K` i8 + `K/32` fp16 scales) |
| 31 | `q4_hc_down_fused` | W2 | `q4m_hc_down_fused` | Multi-SG (`256` thr/row × `260` TGs = saturates all 20 M5 GPU cores!) HC down + `/4` + SiLU + inject split (`64 B` TG) |
| 32 | `q4_hc_down_fused_m4` | W2 | `q4m_hc_down_fused_m4` | Weight-broadcast `M_TILE=4..5` HC down for MTP verify (reads HC down weights ONCE!) |
| 33 | `q4_hc_up_pre_mix` | W2 | `q4m_hc_up_pre_mix` | Fused HC up + `sigmoid(gate)*xn` + 4-stream mean (`lo[256]` in `1 KiB` TG, eliminates `gate[8192]` DRAM write!) |
| 34 | `q4_linear_tallk` | W2 | `q4m_gemv_tallk` | 8-SG-per-row GEMV (`256` thr) for skinny-`N` projections (`ssm_ba`, `idx_k_proj`, `wk`, `wv`) |
| 35 | `q4_linear_m4` | W2 | `q4m_gemm_smallm` | Weight-broadcast `M=2..8` GEMV for MTP verify (`Q8_0_M5`/`BF16`/`F32`, 4–5× fewer weight reads!) |
| 36 | `q4_linear_q8_m4` | W2 | `q4m_gemm_smallm_q4m5` | Weight-broadcast `M=2..8` (`Q4_M5`/`Q3_M5`/`Q6_M5`/`Q4_K`/`Q6_K`) OR `mpp::tensor_ops::matmul2d` (`m=8, n=32`) |
| 37 | `q4_qsa_flash_splitk` | W2 | `q4m_qsa_flash_splitk` | Split-K TG-GQA FlashDecoding (`8` SGs = 8 Q-heads sharing 1 KV head staged in `8 KiB` TG F16 buffer -> 8× less KV DRAM!) |
| 38 | `q4_qsa_flash_reduce` | W2 | `q4m_qsa_flash_reduce` | Split-K log-sum-exp merge + `sigmoid(gate)` (`0 B` TG) |
| 39 | `q4_moe_gu_silu_q8` | W2 | `q4m_moe_gu_silu_batched` | Grouped MoE for prefill/verify: sorts `(tok, exp)` by `expert_id` so experts shared across tokens load weights ONCE! |
| 40 | `q4_gemm_bf16_hmma` | W2 | `q4m_mpp_gemm_bf16` | **Metal 4 `mpp::tensor_ops::matmul2d`** (`bfloat × bfloat -> float`, `64×32` tile, `execution_simdgroups<4>`, M5 Neural Accelerators!) |
| 41 | `q4_gemm_bf16_hmma32` | W2 | `q4m_mpp_gemm_bf16_32` | **Metal 4 `mpp::tensor_ops::matmul2d`** (`32×32` tile for skinny-`N` `hc_down` `[M, 260]` prefill!) |
| 42 | `q4_gemm_q4k_imma` | W2 | `q4m_mpp_gemm_q4m5` | **Metal 4 `mpp::tensor_ops::matmul2d`** (`half × uint4b_format -> float` or block-scaled `half × half -> float` on M5 Neural Accelerators! `<= 16 KiB` TG!) |
| 43 | `q4_gemm_q6k_imma` | W2 | `q4m_mpp_gemm_q6` | **Metal 4 `mpp::tensor_ops::matmul2d`** (block-dequantized `half × half -> float` in `16 KiB` TG — fixes CUDA's 40 KiB SMEM overflow vs Apple's 32 KiB cap!) |
| 44 | `q4_gdn_recurrence_ring` | W2 | `q4m_gdn_recurrence_ring` | **Zero-Copy GDN State Ring** (`S_ring[B, 32, 128, 128] = 252–315 MB` in 48 GB unified RAM -> pointer-swap MTP rollback, 0 DtoD replay!) |
| 45 | `q4_linear_q8_indexed` | W2 | `q4m_gemv_indexed` | Zero-extra-RAM indexed Top-32K/41K MTP Draft Head reading `row_ids[0..N_sub-1]` (`160 KB`) directly from `output.weight` (or pre-packed `.em4c` `mtp_draft_lm` slice!) |

> **Apple M5 Pro 32 KiB Threadgroup Memory Invariant:** Every single Metal 4 kernel in the table above is strictly bounded to **`<= 16 KiB`** threadgroup memory (`<= 50%` of M5 Pro's `32,768 B` limit), guaranteeing `>= 2` concurrent threadgroups per GPU core across all 20 cores for latency hiding.

---

## 2. Exact Bandwidth & Unified Memory Budget on 48 GB Apple M5 Pro (307 GB/s)

### 2.1 M5 Pro Unified Memory Envelope — ZERO PCIe / ZERO LRU Overflow!

Unlike the 24 GiB RTX 3090 (~17.3 GiB co-resident budget) where `Q4_K_M` required 16 overflow layers, `LFU_Decay` expert caching, and a 64 MB pinned staging ring, Apple M5 Pro gives **`48.00 GiB` unified memory** with **`37.44 GiB` Metal `recommendedMaxWorkingSetSize`** and **`28.08 GiB` `maxBufferLength`**:

- **Every single one of the 40 trunk layers + MTP `blk.40` stays 100% GPU-resident** (`16.5 – 21.0 GiB`).
- **Zero expert cache misses, zero host-to-device copies, zero `q4_resolve_overflow_experts` sync stalls!**
- **Zero CPU↔GPU synchronization overhead** for `PLE` (`1,408 B/tok` written directly into a `MTLResourceStorageModeShared` buffer visible to the GPU with zero copy!) and router `top_ids` (stays 100% GPU-resident — the CPU NEVER reads `top_ids`!).

#### Resident Memory Breakdown (All Configurations on 48 GB M5 Pro)

| Memory Component | Direct GGUF `Q4_K_M` (`--exact`) | `.em4c` v1 Balanced (`Q4_M5_G64`) | `.em4c` v1 Compact (`Q4_M5_G128` + Q8KV) | `.em4c` v1 Mixed `Q3/Q4-Sens` |
|---|---:|---:|---:|---:|
| 40L Non-Expert Trunk + `tok_embd` + `output` | `2.247 GiB` (`2,413.1 MB`) | `1.853 GiB` (`1,989.8 MB`) | `1.814 GiB` (`1,947.9 MB`) | `1.814 GiB` (`1,947.9 MB`) |
| 40L Routed MoE (`256 exp × 40L`) | `18.164 GiB` (`19,503.5 MB`) | `16.875 GiB` (`18,119.4 MB`) | `15.937 GiB` (`17,112.8 MB`) | `14.875 GiB` (`15,971.9 MB`) |
| **40L Trunk Subtotal** | **`20.411 GiB`** | **`18.728 GiB`** | **`17.752 GiB`** | **`16.689 GiB`** |
| MTP `blk.40` Unique (shares `tok_embd`+`output`) | `+0.535 GiB` (`574.7 MB`) | `+0.462 GiB` (`495.8 MB`) | `+0.437 GiB` (`469.6 MB`) | `+0.402 GiB` (`431.7 MB`) |
| MTP Draft Head Slice (`Top-32K/41K`, optional pre-pack) | `+0.000 GiB` (indexed `164 KB`) | `+0.035 GiB` (`37.8 MB` contiguous) | `+0.035 GiB` (`37.8 MB`) | `+0.035 GiB` (`37.8 MB`) |
| GDN State + Conv Hist (`30L` F32) | `+0.062 GiB` (`66.8 MB`) | `+0.062 GiB` (`66.8 MB`) | `+0.062 GiB` (`66.8 MB`) | `+0.062 GiB` (`66.8 MB`) |
| Zero-Copy MTP GDN Ring (`B=5` max) | `+0.293 GiB` (`314.6 MB`) | `+0.293 GiB` (`314.6 MB`) | `+0.293 GiB` (`314.6 MB`) | `+0.293 GiB` (`314.6 MB`) |
| QSA KV + Indexer (`11L` @ `ctx=8192` / `32768`) | `0.226` / `0.903 GiB` | `0.226` / `0.903 GiB` | `0.145` / `0.580 GiB` | `0.145` / `0.580 GiB` |
| Activation Scratch (`M_MAX=64`, logits `[8, 248320]`) | `+0.110 GiB` (`118 MB`) | `+0.110 GiB` (`118 MB`) | `+0.110 GiB` (`118 MB`) | `+0.110 GiB` (`118 MB`) |
| **Total GPU Working Set (Default NVMe/mmap PLE)** | **`21.64 GiB`** (`@8K`) / `22.31 GiB` (`@32K`) | **`19.92 GiB`** (`@8K`) / `20.59 GiB` (`@32K`) | **`18.83 GiB`** (`@8K`) / `19.27 GiB` (`@32K`) | **`17.74 GiB`** (`@8K`) / `18.17 GiB` (`@32K`) |
| **Headroom under `37.44 GiB` Metal Limit** | **`+15.80 GiB`** | **`+17.52 GiB`** | **`+18.61 GiB`** | **`+19.70 GiB`** |
| **Optional `--ple-resident` (`+13.11 GiB` Q5_0 PLE)** | `34.75 GiB` (`< 37.44 GiB` — fits!) | `33.03 GiB` (fits w/ `+4.4 GiB`!) | `31.95 GiB` (fits w/ `+5.5 GiB`!) | `30.85 GiB` (fits w/ `+6.6 GiB`!) |

> **PLE/Engram Zero-RAM Default vs Optional Resident:** Because Layer-1 PLE reads only **`16 rows × 88 B = 1,408 B/tok`** (`0.00005%` of DRAM traffic!), default `mmap`/`pread` + `64 MB` 4-way RAM LRU cache hits `>90%` in L3/RAM with `<0.02 ms/tok` latency while keeping `15.8–19.7 GiB` free for macOS and `131K` context (`ctx=131072` adds only `2.45 GiB` Q8_0 KV+Indexer!). Users wanting 100% zero-disk-I/O can opt into `--ple-resident` (`30.9–34.8 GiB < 37.44 GiB`). Note: because `20.41 + 13.11 = 33.52 GiB > maxBufferLength (28.08 GiB)`, PLE MUST ALWAYS live in its own separate `mmap`/file arena, NEVER concatenated inside the primary GPU weight `MTLBuffer`!

---

### 2.2 Per-Tensor Quantization Assignment Table (`.em4c` v1 vs Direct GGUF `Q4_K_M`)

| Tensor Group | Direct GGUF `Q4_K_M` (`--exact`) | `.em4c` v1 Balanced (`Q4_M5_G64`) | `.em4c` v1 Compact (`Q4_M5_G128`) | `.em4c` v1 Mixed `Q3/Q4-Sens` | Rationale & Verified Quality Anchor |
|---|---|---|---|---|---|
| `hc_{attn,ffn}_{di,up}` (`40L`) | `BF16` (`676.33 MB`) | **`Q8_0_M5`** (`359.30 MB`) | **`Q8_0_M5`** (`359.30 MB`) | **`Q8_0_M5`** (`359.30 MB`) | Proven `cos = 0.999990` with FP32 act (`DROP-02`); **saves `317.03 MB/tok` (`-10.9%`!)** |
| `output_hc_{down,up}` + 81 HC norms | `BF16` (`8.39 MB`) + `F32` (`2.65 MB`) | **Exact `BF16`** + `F32` (`11.04 MB`) | **Exact `BF16`** + `F32` (`11.04 MB`) | **Exact `BF16`** + `F32` (`11.04 MB`) | Final head mixer is only `8.39 MB`; keeping `BF16` eliminates logit tail drift! |
| Routed MoE `gate`, `up` (`40L × 256`) | `Q4_K` (`4.50 bpw`, `12,079.6 MB`) | **`Q4_M5_G64`** (`4.50 bpw`, `12,079.6 MB`) | **`Q4_M5_G128`** (`4.25 bpw`, `11,408.5 MB`) | **`Q3_M5_G64`** (`3.50 bpw`, `9,395.2 MB`) | Split-plane nibbles -> zero-branch `uint4` SIMD32 & Metal 4 `uint4b_format` MPP! |
| Routed MoE `down` (`40L × 256`) | `20×Q6_K + 20×Q4_K` (`7,423.9 MB`) | **`Q4_M5_G64`** (`4.50 bpw`, `6,039.8 MB`) | **`Q4_M5_G128`** (`4.25 bpw`, `5,704.3 MB`) | `32L Q4_M5_G64` + `8L Q6_M5_G64` (`6,576.7 MB`) | Sensitive layers (`0,1,2,3,36,37,38,39`) retain 6.5 bpw `down` in Mixed-Sens! |
| `gdn_qkv_gate` (`30L`, `[2048,12288]`) | `14×Q6_K + 16×Q4_K` (`515.51 MB`) | **`Q4_M5_G64`** (`424.67 MB`) | **`Q4_M5_G64`** (`424.67 MB`) | **`Q4_M5_G64`** (`424.67 MB`) | Saves `90.84 MB/tok` (`-3.1%`); optional `Q6_M5` on layers `0,1` if needed |
| `ssm_out` (`30L`, `[4096,2048]`) | `Q4_K` (`141.56 MB`) | **`Q4_M5_G64`** (`141.56 MB`) | **`Q4_M5_G64`** (`141.56 MB`) | **`Q4_M5_G64`** (`141.56 MB`) | Identical `4.50 bpw`, faster split-plane decode + MPP prefill |
| `qsa_attn` `wq,wk,wv,wo` (`10L`) | `Q4_K` + `6×wv Q6_K` (`155.00 MB`) | **`Q4_M5_G64`** (`153.35 MB`) | **`Q4_M5_G64`** (`153.35 MB`) | **`Q4_M5_G64`** (`153.35 MB`) | Full-attention Q/K/V/O; `wk,wv` tiny (`11.8 MB` total) |
| `shared_exps` (`40L`, `gate/up/down`) | `Q4_K`/`Q6_K` (`76.51 MB`) | **`Q4_M5_G64`** (`70.78 MB`) | **`Q4_M5_G64`** (`70.78 MB`) | **`Q4_M5_G64`** (`70.78 MB`) | Always-active shared expert |
| `router` `ffn_gate_inp` (`40L`) | `F32` (`83.89 MB`) | **`F32`** (`83.89 MB`) | **`BF16`/`F16`** (`41.94 MB`) | **`BF16`/`F16`** (`41.94 MB`) | `F32` in Balanced; `F16` (`-41.9 MB/tok`) gated by router flip audit |
| `output.weight` (Target LM Head) | `Q6_K` (`417.18 MB`) | **`Q6_M5_G64`** (`413.25 MB`) | **`Q6_M5_G64`** (`413.25 MB`) | **`Q6_M5_G64`** (`413.25 MB`) | Always 6-bit for target quality (optional `Q4_M5` `286.1 MB` Turbo arm disclosed separately) |
| `token_embd.weight` | `Q4_K` (`286.06 MB`) | **`Q4_M5_G64`** (`286.06 MB`) | **`Q4_M5_G64`** (`286.06 MB`) | **`Q4_M5_G64`** (`286.06 MB`) | Only 1 row (`~1.15 KB`) read per token! |
| Misc (`ple_key/val`, `ssm_ba`, `idx_q/k`, norms) | `BF16`/`F32` (`50.01 MB`) | `Q8_0_M5` (`ple`, `idx`) + `BF16` (`ssm_ba`) + `F32` norms (`48.57 MB`) | Same (`48.57 MB`) | Same (`48.57 MB`) | Keeps `ssm_ba` (`7.86 MB`) exact `BF16` for GDN decay stability |
| **MTP Draft Head Slice** (`blk.40` only) | Full `417.18 MB` (or Top-41K `68.81 MB`) | **Top-32K `Q4_M5_G64` (`37.75 MB`)** or **Top-41K (`47.19 MB`)** | **Top-32K `Q4_M5_G64` (`37.75 MB`)** | **Top-32K `Q4_M5_G64` (`37.75 MB`)** | **11× smaller than full `output.weight`! 0% target quality impact (Class-1 target-exact!)** |
| **Layer-1 PLE Table** (`160M × 128`) | `Q5_0` `13.11 GiB` (`1,408 B/tok`) | 16KB-aligned `mmap`/`pread` (`1,408 B/tok`) | Same (`1,408 B/tok`) | Same (`1,408 B/tok`) | Zero-RAM `mmap` + `64 MB` 4-way LRU (or optional `--ple-resident`) |

---

### 2.3 Exact Active Traffic, FLOPs & Speed-of-Light Projections (Apple M5 Pro @ 307 GB/s)

**Compute & Arithmetic Intensity (`B=1`, `seq=2048`):**
- Active FLOPs/tok: **`6.65 GFLOP/tok`** (linear trunk + MoE + LM head @ `seq->0`), **`7.05 GFLOP/tok`** (full dense @ `seq=2048`: `HC 0.68`, `GDN 2.12`, `QSA 0.89`, `MoE 2.31`, `PLE 0.04`, `LM 1.02` GFLOP).
- Arithmetic Intensity: **`AI = 2.42 – 3.05 FLOP/B`** (`<<` M5 Pro's FP16/Neural Accelerator ridge point) → **`B=1` decode is 100% DRAM-bandwidth-bound**!
- Prefill compute: **`pp512` = `3.10 TFLOP`**, **`pp2048` = `12.06 TFLOP`** → **compute-bound**, accelerated directly by Metal 4 **`mpp::tensor_ops::matmul2d`** on Apple10 Neural Accelerators!
- **MTP Batched Verify (`B = K + 1`) Weight Amortization:** All non-MoE trunk weights (`HC`, `GDN`, `QSA`, `shared_exps`, `router`, `LM head`), GDN recurrent state `S` (register-resident across `t = 0..B-1`), and QSA KV cache (GQA batch reuse) are read **ONCE** for all `B` tokens! Only routed MoE scales with unique experts touched across the batch: empirical Zipf routing touches **`u ≈ 24` unique experts** at `B=4` (`K=3`) and **`u ≈ 28`** at `B=5` (`K=4`); uniform coupon-collector worst-case upper bound is `u = 30.5` (`B=4`) and `u = 37.6` (`B=5`). Expected accepted tokens/cycle = `(1 - α^(K+1)) / (1 - α)` (`α = 0.75 → 2.73 / 3.05`, `α = 0.80 → 2.95 / 3.36`, `α = 0.85 → 3.19 / 3.71`).

| Engine Profile | Resident (`40L` / `+MTP`) | Active `B=1` (`MB/tok`) | `B=1` SoL `307 GB/s` (`tok/s`) | `B=1` 88% Sus `270 GB/s` (`tok/s`) | `MTP K=3` (`MB/cyc`, `u=24`) | `MTP K=3` SoL (`α=0.75–0.85`) | `MTP K=3` Sus (`α=0.80`) | `MTP K=4` SoL (`α=0.75–0.85`) | `MTP K=4` Sus (`α=0.80`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1a. Direct GGUF `Q4_K_M`** (`--exact`, BF16 HC, Full 248K MTP) | `20.41` / `20.95 GiB` | `2,910.37` | `105.5` (`9.48 ms`) | `92.8` (`10.78 ms`) | `5,600` | `149.9 – 174.8` | `142.3` | `146.5 – 178.1` | `141.9` |
| **1b. Direct GGUF `Q4_K_M`** (`+Q8_0_M5 HC + Top-41K MTP`) | `20.12` / `20.64 GiB` | `2,593.34` | `118.4` (`8.44 ms`) | `104.1` (`9.60 ms`) | `4,214` | `199.2 – 232.3` | `189.2` | `201.3 – 244.8` | `195.1` |
| **2a. `.em4c` v1 Balanced** (`Q4_M5_G64`, `4.50 bpw`, F32 Router, F16 KV, Top-32K MTP) | `18.73` / `19.19 GiB` | `2,446.46` | **`125.5`** (`7.96 ms`) | **`110.4`** (`9.05 ms`) | `3,876` | **`216.6 – 252.5`** | **`205.7`** | **`220.0 – 267.5`** | **`213.2`** |
| **2b. `.em4c` v1 Compact** (`Q4_M5_G128`, `4.25 bpw`, F16 Router, Q8_0 KV, Top-32K MTP) | `17.75` / `18.19 GiB` | `2,353.40` | **`130.4`** (`7.66 ms`) | **`114.7`** (`8.71 ms`) | `3,714` | **`226.0 – 263.5`** | **`214.6`** | **`229.6 – 279.2`** | **`222.5`** |
| **2c. `.em4c` v1 Mixed `Q3/Q4-Sens`** (`gate/up 3.5 bpw`, `32L dn 4.5 + 8L dn 6.5 bpw`) | `16.69` / `17.09 GiB` | `2,317.75` | **`132.5`** (`7.54 ms`) | **`116.5`** (`8.57 ms`) | `3,603` | **`233.0 – 271.6`** | **`221.2`** | **`237.2 – 288.4`** | **`229.9`** |
| **2d. `.em4c` v1 Mixed `Q3/Q4-Turbo`** *(optional `Q4_M5` LM head, Class-3 disclosed)* | `16.07` / `16.47 GiB` | `2,173.83` | **`141.2`** (`7.07 ms`) | **`124.2`** (`8.04 ms`) | `3,426` | **`245.0 – 285.7`** | **`232.7`** | **`248.9 – 302.7`** | **`241.2`** |

*(Uniform coupon-collector worst-case `u=30.5/37.6` reduces MTP SoL by `~10–13%`: e.g., `.em4c` Compact `K=3` uniform SoL = `202–236 tok/s`, `K=4` = `198–241 tok/s`; `.em4c` Mixed `Q3/Q4-Sens` `K=3` uniform SoL = `209–244 tok/s`, `K=4` = `206–250 tok/s`.)*

---

## 3. Eureka Metal-Native Cartridge (`.em4c` v1) Binary Format Specification

Designed for **instant `< 50 ms` cold start** via a **single `mmap(PROT_READ, MAP_PRIVATE)` + single `[device newBufferWithBytesNoCopy:length:options:MTLResourceStorageModeShared deallocator:nil]`**, zero heap copies, and full cryptographic provenance compatibility with **Cowrie v1.3.1** (`host/eureka_cowrie.h`) & **W-SHARD v2** (`creative/ec_wshard.h`, Castagnoli CRC32C `0x82F63B78` + SHA-256).

### 3.1 File Layout (16 KiB Apple Silicon VM Page-Aligned)

```text
Offset 0x00000000 ┌──────────────────────────────────────────────────────────────┐
                  │ Em4cHeader (4,096 B fixed, little-endian, zero-padded)       │
                  │  - magic = "EM4C" (0x43344D45), ver = 1.0, profile_id        │
                  │  - source_sha256[32], cartridge_sha256[32], toc_crc32c       │
                  │  - offsets/sizes: hparams, tok, draft_ids, toc, gpu_arena,   │
                  │    ple_arena (all major arenas 16,384 B page-aligned!)       │
Offset 0x00001000 ├──────────────────────────────────────────────────────────────┤
                  │ Embedded Q4HParams (canonical C struct) + BPE Tokenizer Blob │
                  │ + Embedded Top-32K/41K MTP draft_ids[N] (uint32_t[])         │
                  │ + Em4cTensorDesc[n_tensors] (128 B each, sorted + CRC32C)    │
                  │ [zero-padded to next 16,384 B VM page boundary]              │
gpu_arena_offset  ├══════════════════════════════════════════════════════════════┤
(16 KiB aligned!) │ GPU WEIGHT ARENA (single mmap -> ONE MTLBuffer <= 28.08 GiB) │
                  │  - All 40 trunk layers + global weights + optional MTP blk.40│
                  │  - Every tensor 256 B aligned (huge tensors 16 KiB aligned)  │
                  │  - Pre-swizzled M5 split-plane dtypes + pre-packed MoE blocks│
                  │  - Optional contiguous Top-32K/41K MTP draft LM head slice   │
                  │ [zero-padded to next 16,384 B VM page boundary]              │
ple_arena_offset  ├══════════════════════════════════════════════════════════════┤
(16 KiB aligned,  │ OPTIONAL PLE/ENGRAM ARENA (separate mmap / pread region!)    │
 or 0 if external)│  - per_layer_token_embd.weight (13.11 GiB Q5_0 or IQ4_NL)    │
                  │  - NEVER merged into primary MTLBuffer (>28.08 GiB cap!)     │
                  └──────────────────────────────────────────────────────────────┘
```

### 3.2 Exact C11 Wire Structs (`host/llb_qwen4_cartridge.h`)

```c
#define EM4C_MAGIC          0x43344D45u  // "EM4C" LE
#define EM4C_VERSION_MAJOR  1u
#define EM4C_VERSION_MINOR  0u
#define EM4C_PAGE_ALIGN     16384u       // Apple Silicon 16 KiB VM page size
#define EM4C_TENSOR_ALIGN   256u         // AGX L2 cacheline & uint4 alignment

enum Em4cDtype {
  EM4C_F32        = 0,    // 4 B / 1
  EM4C_F16        = 1,    // 2 B / 1
  EM4C_BF16       = 30,   // 2 B / 1
  // GGML pass-through IDs (exact parity with llb_qwen4_abi.h: Q4_K=12, Q6_K=14, Q5_0=6, Q8_0=8, ...)
  // M5-Native Split-Plane Block Formats (IDs 100+):
  EM4C_Q8_0_M5    = 108,  // Split-plane: [K int8 (16B al)] + [(K/32) fp16 scale] = 34 B / 32 (8.50 bpw)
  EM4C_Q4_M5_G64  = 112,  // Split-plane: [K/2 uint4 (16B al)] + [(K/64) half2(scale,bias)] = 36 B / 64 (4.50 bpw)
  EM4C_Q4_M5_G128 = 113,  // Split-plane: [K/2 uint4 (16B al)] + [(K/128) half2(scale,bias)] = 68 B / 128 (4.25 bpw)
  EM4C_Q3_M5_G64  = 114,  // Split-plane: [3K/8 uint32 packed] + [(K/64) half2(scale,bias)] = 28 B / 64 (3.50 bpw)
  EM4C_Q6_M5_G64  = 116,  // Split-plane: [K/2 lo4] + [K/4 hi2] + [(K/64) half2(scale,bias)] = 52 B / 64 (6.50 bpw)
};

enum Em4cLayoutFlags {
  EM4C_LAY_ROW_MAJOR   = 1u << 0,  // [N_out, K_in] row-major
  EM4C_LAY_SPLIT_PLANE = 1u << 1,  // quants contiguous first, scales/biases trailing per row (or per expert)
  EM4C_LAY_MOE_INTERL  = 1u << 2,  // MoE expert `e` stores contiguous [gate_e | up_e | down_e] for TLB locality
  EM4C_LAY_MPP_READY   = 1u << 3,  // K % 64 == 0, 16B-aligned nibble plane directly usable by mpp::matmul2d
};

typedef struct __attribute__((packed)) {
  uint32_t magic;                  // EM4C_MAGIC (offset 0)
  uint16_t version_major;          // 1
  uint16_t version_minor;          // 0
  uint32_t header_bytes;           // 4096
  uint32_t flags;                  // bit0=has_mtp, bit1=has_ple_embedded, bit2=has_draft_slice, bit3=mlx_lossless
  uint32_t profile_id;             // 1=Q4_M5_Bal, 2=Q4_M5_Cmp, 3=Q34_Sens, 4=Q34_Turbo, 0=GGUF_PassThru
  uint32_t n_tensors;
  uint64_t file_bytes;
  uint64_t hparams_offset,   hparams_bytes;
  uint64_t tokenizer_offset, tokenizer_bytes;
  uint64_t draft_ids_offset, draft_ids_bytes;
  uint64_t toc_offset,       toc_bytes;
  uint64_t gpu_arena_offset, gpu_arena_bytes; // BOTH multiples of 16384; gpu_arena_bytes <= 28.08 GiB!
  uint64_t ple_arena_offset, ple_arena_bytes; // 0 if external GGUF path stored in ext_ple_hint
  uint8_t  source_sha256[32];      // Cowrie v1.3.1 model_sha fingerprint of source GGUF / MLX manifest
  uint8_t  cartridge_sha256[32];   // Canonical SHA-256 of header(zeroed hash)+hparams+tok+TOC (W-SHARD compatible)
  uint32_t toc_crc32c;             // Castagnoli CRC32C of Em4cTensorDesc[0..n_tensors-1]
  char     arch[32];               // "qwen4exp"
  char     ext_ple_hint[256];      // optional relative filename of external PLE GGUF
  uint8_t  reserved[3608];         // zero-padded (verified zero on open!)
  uint32_t header_crc32c;          // offset 4092: Castagnoli CRC32C of header bytes [0..4092)
} Em4cHeader;                      // _Static_assert(sizeof(Em4cHeader) == 4096, "Em4cHeader")

typedef struct __attribute__((packed)) {
  char     name[56];               // canonical GGUF tensor name (max Qwen4 len = 33 chars, NUL-terminated)
  uint64_t name_hash;              // FNV-1a 64-bit for O(1) lookup
  uint64_t byte_offset;            // relative to gpu_arena_offset (or ple_arena_offset if flags&PLE)
  uint64_t byte_size;
  uint32_t dtype;                  // Em4cDtype
  uint32_t layout_flags;           // Em4cLayoutFlags
  uint32_t ndim;                   // 1..4
  uint32_t crc32c;                 // Castagnoli CRC32C of tensor payload
  uint64_t shape[4];               // [K_in, N_out, n_expert, 1]
} Em4cTensorDesc;                  // _Static_assert(sizeof(Em4cTensorDesc) == 128, "Em4cTensorDesc")
```

### 3.3 Why `.em4c` Split-Plane Formats Are Uniquely Fast on Apple M5 Pro

1. **Zero-Branch `Q4_M5_G64`/`G128` Decode + Metal 4 `uint4b_format` Synergy:**
   - Every row of width `K` packs `K/2` unsigned 4-bit nibbles contiguously (`uint4` = 16 bytes = 32 weights loaded in **1 instruction**), followed by `(K/G)` `half2(scale, bias)` pairs (`w = q * scale + bias`).
   - Eliminates GGML `Q4_K`'s 6-bit packed scale/min bit-twiddling (`q4_scmin_k4`) AND matches **MLX-4bit safetensors quantization equations identically** (`w = q * s + b` with `G=64` or `128`), so **MLX-4bit → `.em4c` repacking is 100% mathematically lossless**!
   - During `pp512`/`pp2048` prefill and `B=4..5` verify, the contiguous 4-bit nibble plane maps directly onto Metal 4's hardware-accelerated `mpp::tensor_ops::matmul2d` (`half × uint4b_format → float` in `MPPTensorOpsMatMul2d.h:55`) or group-scaled `half × half → float` tiles!
2. **18-Core Multithreaded Offline / First-Run Repacker (`< 10 s` for 21 GB):**
   - Uses `pthread` work-stealing across all **18 M5 Pro cores** (`6` P-cores + `12` E-cores) with ARM64 NEON (`arm_neon.h`) vectorized dequant+requant and hardware CRC32C (`__crc32cd`), writing sequentially to a temp file and atomically `rename()`-ing.
   - At `~3–5 GB/s` Apple M5 SSD write + 18-core NEON throughput, repacking `21 GB` GGUF `Q4_K_M` → `.em4c` finishes in **`~5–9 seconds`** (and MLX-4bit safetensors → `.em4c` finishes in **`~3–5 seconds`** since no requantization is needed!).
3. **Instant `< 50 ms` Cold Start:**
   - `open()` → `fstat()` → `mmap(PROT_READ, MAP_PRIVATE)` → verify `Em4cHeader` + `toc_crc32c` (`< 1 ms`) → **ONE** `[device newBufferWithBytesNoCopy:gpu_ptr length:gpu_arena_bytes options:MTLResourceStorageModeShared deallocator:nil]` (`< 5 ms`) → attach to a persistent `MTLResidencySet` + load pre-compiled `llb_qwen4_metal.metallib` (`< 25 ms`) → ready for first token in **`< 50 ms`**!

---

## 4. Clean Modular Code Layout & Wave 1 File Ownership Plan

**Hard Invariant:** ZERO modifications to Linux CUDA files (`host/llb_qwen4.h`, `host/llb_qwen4.cuh`, `host/llb_qwen4_abi.h`). Shared parser/tokenizer/PLE logic (`host/llb_qwen4_fmt.h`) is **reused directly** (read-only) by the macOS Metal 4 build!

### 4.1 Modular File Architecture & Wave 1 Parallel Ownership

| Owner Role (Wave 1) | Owned File(s) | Responsibility & Clean Interface |
|---|---|---|
| **`metal4-cartridge`** | `host/llb_qwen4_cartridge.h` | `.em4c` v1 binary header/TOC structs, Castagnoli CRC32C (`__crc32cd`) + SHA-256, 18-core NEON GGUF → `.em4c` & MLX-Safetensors → `.em4c` repacker (`em4c_repack_gguf`, `em4c_repack_mlx`), zero-copy `mmap` loader (`em4c_open`, `em4c_find_tensor`, `em4c_close`), standalone CLI tool `eureka-qwen4-repack`. |
| **`metal4-kernels`** | `host/llb_qwen4_metal.metal` | All Metal 4 MSL kernels (`-std=metal4.0`, `<MetalPerformancePrimitives/MetalPerformancePrimitives.h>`): AGX SIMD32 GEMV (`Q4_M5_G64/128`, `Q3_M5_G64`, `Q6_M5_G64`, `Q8_0_M5`, `BF16`, `F32`, plus direct GGUF `Q4_K`/`Q6_K`/`Q8_0`/`Q5_0`/`IQ4_NL`/`IQ4_XS`/`IQ2_S`/`IQ3_XXS`/`IQ3_S`), Metal 4 `mpp::tensor_ops::matmul2d` prefill & `B=4..5` verify GEMMs, fused HC mixers (`q4m_hc_down_fused`, `q4m_hc_up_pre_mix`), fused MoE (`q4m_moe_router_topk8`, `q4m_moe_gu_silu`, `q4m_moe_dn_reduce`), register-resident GDN + zero-copy ring (`h_k = h_v % 16`, `SIGMOID(z)`), QSA Flash + Split-K GQA sparse attention + Cody-Waite IMRoPE, Layer-1 PLE dilated conv1d, GPU argmax + GPU MTP accept-reject. Strict `<= 16 KiB` TG memory per kernel! |
| **`metal4-runtime`** | `host/llb_qwen4_metal.h`, `host/llb_qwen4_metal.mm`, `backends/metal/build_qwen4_metal.sh` | Objective-C++ Metal 4 runtime using `MTL4CommandQueue`, `MTL4CommandAllocator`, `MTL4CommandBuffer`, `MTL4ComputeCommandEncoder`, `MTL4ArgumentTable` (64-bit `gpuAddress + offset` binding — zero per-tensor `MTLBuffer` sprawl!), `MTLResidencySet`. Exposes clean C11 API matching `llb_qwen4.h` semantics (`q4m_load`, `q4m_reset`, `q4m_prefill`, `q4m_decode`, `q4m_generate_mtp`, `q4m_eval_tf`, `q4m_free`) + standalone binary `eureka-qwen4-metal` (supporting CLI `--bench`, `--prompt`, `--ids-file`, `--dump-logits`, `--eval-tf`, `--exact`, `--fast`, `--mtp`, `--ple-resident`, AND SYS1 JSON-line streaming + `SIGUSR1` cancel!). |
| **`metal4-serve`** | `tools/sys1dual/serve.c` *(minimal Darwin Qwen4 engine path hook)*, `backends/metal/server/build.sh` | Wire `eureka-qwen4-metal` seamlessly into `llb-serve` on macOS (note: `tools/sys1dual/serve.c` ALREADY has `gg_is_qwen4exp()`, `qwen4_mode`, Qwen4 chat formatting, `--qwen4` auto-detect, and `shape d_model ... kv_cap ...` `SIGUSR1` handshake! Add `.em4c` magic detection `em4c_is_qwen4exp()` alongside `gg_is_qwen4exp()` so `LLB_GGUF=model.em4c` works out of the box in `llb-serve`!). |
| **`metal4-verify`** | `receipts/qwen4-35b-a3b/METAL4_LEDGER.md` *(Wave 1/2)* + scratch harnesses in `/tmp/eureka-qwen4-metal-verify/` | Automated FP64 CPU kernel unit test suite (all Metal 4 kernels), `llama.cpp` Metal & `MLX` baseline harness, `S01..S03` / `P01..P08c` / `TF-2400` parity & `PREREG-METAL` statistical judge (`v2core`), 5-round OLS benchmark suite. |

### 4.2 Exact C11 Public API (`host/llb_qwen4_metal.h`)

```c
#ifdef __cplusplus
extern "C" {
#endif

typedef struct Q4MetalRuntime Q4MetalRuntime;

typedef struct {
  int ctx_cap;            // default 8192 (up to 131072+ in 48 GB!)
  int exact_mode;         // 1 = Class-1 exact (BF16 HC, F16 KV, FP32 act, GGUF pass-through)
  int fast_hc_q8;         // 1 = Q8_0_M5 HC weights (x FP32 act; output_hc_* stays BF16)
  int kv_q8;              // 1 = Q8_0 QSA KV cache, 0 = F16 KV cache
  int ple_resident;       // 0 = zero-RAM mmap/pread + 64 MB LRU (default); 1 = lock PLE in unified RAM
  int ple_cache_mb;       // default 64 MB
  int no_ple;             // 1 = PLE ablation mode
  int mtp_k;              // 0 = off, 1..4 (default 3 when MTP present)
  int mtp_draft_vocab;    // 0 = full 248K, 32768 or 40960 = sliced/indexed draft head
  int dump_trace;         // layer-by-layer L2 norm debug trace
} Q4MetalOpts;

typedef struct {
  double load_ms, pp_ms, tg_ms;
  double pp_tok_s, tg_tok_s;
  uint64_t mtp_steps, mtp_drafted, mtp_accepted;
  double mtp_draft_ms, mtp_verify_ms;
  uint64_t gpu_working_set_bytes;
} Q4MetalStats;

// Loads either a .em4c v1 cartridge (instant <50 ms mmap) OR direct GGUF (+ optional PLE & MTP GGUFs).
Q4MetalRuntime* q4m_load(const char* model_path, const char* ple_path, const char* mtp_path,
                         const Q4MetalOpts* opts, char* err, size_t err_cap);
void q4m_reset(Q4MetalRuntime* rt);
int  q4m_prefill(Q4MetalRuntime* rt, const int32_t* ids, int n_ids,
                 int32_t* out_next_tok, float* out_last_logits);
int  q4m_decode(Q4MetalRuntime* rt, int32_t tok_id, int32_t* out_next_tok, float* out_logits);
int  q4m_generate_mtp(Q4MetalRuntime* rt, int32_t cur_tok, int k_draft, int32_t* out_toks);
void q4m_get_stats(const Q4MetalRuntime* rt, Q4MetalStats* out_stats);
void q4m_free(Q4MetalRuntime* rt);

#ifdef __cplusplus
}
#endif
```

### 4.3 Metal 4 Zero-Overhead Command Submission Architecture (`host/llb_qwen4_metal.mm`)

1. **Single Persistent `MTLResidencySet`:** On `q4m_load()`, register the single `mmap` weight `MTLBuffer`, state buffers (`gdn_S`, `gdn_S_ring`, `kv_k/v`, `idx_cache`), and scratch buffers into one `MTLResidencySet`, call `[residencySet commit]`, and attach to `MTL4CommandQueue` (`[queue addResidencySet:residencySet]`). Eliminates per-dispatch Metal resource tracking overhead (`~450` dispatches/token)!
2. **Single `MTL4ComputeCommandEncoder` per Forward Pass + Reusable `MTL4CommandAllocator`:**
   - Reset `MTL4CommandAllocator` per step (zero heap allocation in decode loop!).
   - Encode ALL 40 trunk layers (`~420` dispatches) into **ONE** `MTL4CommandBuffer` + **ONE** `MTL4ComputeCommandEncoder`, using `MTL4ArgumentTable` (`setAddress:atIndex:`) and explicit lightweight `barrierAfterEncoderStages:MTLStageDispatch beforeEncoderStages:MTLStageDispatch` only where true RAW data hazards exist (letting independent projections like `wq`/`wk`/`wv`/`idx_k`, or `shexp` + `routed_moe`, execute **concurrently across all 20 M5 Pro GPU cores**!).
   - Double-buffer `MTL4CommandAllocator` (`alloc[0]`, `alloc[1]`) so CPU encodes step `t+1` (or PLE n-gram hash) while GPU finishes step `t`!
3. **Metal 4 `mpp::tensor_ops::matmul2d` Dispatch Policy:**
   - `M == 1` (single-token decode): Custom AGX SIMD32 GEMV (`q4m_gemv_*`, `q4m_hc_down_fused`, `q4m_hc_up_pre_mix`).
   - `M ∈ [2..8]` (MTP `B=4..5` verify & `TF-2400` 8-token eval): Weight-broadcast `q4m_gemm_smallm*` (for `M <= 4`) or `mpp::tensor_ops::matmul2d` (`m=8, n=32`, `execution_simdgroups<4>`) — benchmark both on M5 Pro and pick empirically per shape!
   - `M >= 16` (`pp128`/`pp512`/`pp2048`/`pp4096` prefill): **Metal 4 `mpp::tensor_ops::matmul2d`** (`64×32` and `32×32` tiles) on M5 Neural Accelerators (`bfloat × bfloat -> float` for BF16 HC/PLE, `half × uint4b_format -> float` or block-scaled `half × half -> float` for `Q4_M5`/`Q4_K`/`Q6_K`, `int8_t × half -> float` for `Q8_0_M5`)!

---

## 5. Exact Wave 1 Acceptance Gates (`PREREG-METAL`)

All verdicts follow the frozen statistical discipline of [`PREREG.md`](./PREREG.md) (`VERDICT-RULES-V2` paired block bootstrap `B = 4000`, `seed = 20261016`, `CI90`, 5 paired interleaved rounds with OLS step-time regression, gains `<= +1.0%` rejected for stability).

### Gate 1 — Kernel Unit Verification (0/N Failures vs FP64 CPU Oracle)
- Standalone unit harness tests EVERY Metal 4 kernel in `host/llb_qwen4_metal.metal` against an independent **FP64 CPU reference** on realistic Qwen4 shapes (`D=2048`, `hc=4`, `head_dim=256`, `n_k=16/n_v=32`, `seq=2500` sparse QSA, `n_exp=256`, all dtypes `BF16`, `F32`, `Q4_K`, `Q6_K`, `Q5_0`, `Q8_0`, `Q8_0_M5`, `Q4_M5_G64/128`, `Q3_M5_G64`, `Q6_M5_G64`, `IQ4_NL`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`).
- **PASS:** **`0` failures** across all `N` kernels; `max_abs_err <= 5e-6` (`<= 1e-4` for quantized GEMM/attention), `cosine_sim >= 0.999999` vs FP64 oracle, `0` Metal validation layer errors (`MTL_DEBUG_LAYER=1`).

### Gate 2 — Class-1 Direct GGUF `Q4_K_M` Parity vs `llama.cpp` Metal Oracle
- Compare `eureka-qwen4-metal --exact` (Direct GGUF `Q4_K_M`, BF16 HC, F16 KV, FP32 act) vs `llama.cpp` Metal `Q4_K_M` oracle on the frozen [`PREREG.md`](./PREREG.md) §3 battery:
  - **Raw Logit Probes (`S01` `"The capital of France is"`, `S02` `"The sky is"`, `S03` `"1 + 1 ="`):** `mean KL < 1e-4` (precision-matched), `cos_sim >= 0.99999`, **`100%` greedy next-16 token exact match**.
  - **Functional Battery (`P01` factual, `P02` Python `ast.parse`+unit tests, `P03` `<think>` CRT=`ANSWER: 346`, `P04` tool-call JSON, `P05` multi-turn `1000`):** `100%` pass + greedy match.
  - **QSA Sparse Indexer (`> 2048`):** `P06a/b/c` (`~3K` tokens, `"ALPHA-7391-OMEGA"`) and `P07a/b/c` (`~6K` tokens, `"ZETA-4829-SIGMA"`) at 15%/50%/85% depths — **`6/6` (100%) exact needle retrieval** + `mean KL < 1e-4`.
  - **Layer-1 PLE / Engram (`P08a/b/c`):** `100%` bit-exact n-gram hash indices including `P08c` EOS (`248044`) reset; `KL < 1e-6` LRU vs uncached; measurable logit shift under `--no-ple` ablation.
  - **MTP Draft-Invariance (`K = 1, 2, 3, 4` + Top-32K/41K Slice):** **`0` greedy token ID differences** vs non-MTP `--exact` across all prompts (`S01..P08c`), including forced-mismatch stress test (proving zero-copy GDN ring + PLE rollback is bit-exact!).
  - **Determinism (`REPEAT` arm):** `100%` identical token IDs across repeated runs (`0` drift).

### Gate 3 — Class-3 `.em4c` v1 Cartridge Quality Gate (`KL <= 0.015` vs `Q4_K_M` Oracle)
- Evaluated on frozen **`TF-2400`** (`300` blocks × `8` tokens = `2,400` matched positions across prose, Python, math `<think>`, JSON/tools, and `>2,500`-tok long context) + `P01..P08`:
  - **`.em4c` v1 Balanced (`Q4_M5_G64` + `Q8_0_M5` HC) & Compact (`Q4_M5_G128`):**
    - **`mean KL(Q4_K_M_oracle || em4c) <= 0.015`** (`p99 KL <= 0.12`), **`|mean dNLL| <= 0.02 nat`**.
    - Pass all 4 `VERDICT-RULES-V2` statistical gates (`V-T1` paired top-1 diff `CI90_lo >= -2.0 pt`, `V-KL` ratio `CI90_hi <= 1.25`, `V-NLL` `CI90_hi <= 0.05 nat`, `V-FLIP` Bonferroni McNemar `p >= 0.0125`).
    - **`P01..P08` task recovery `>= 99%`** (`6/6` QSA NIAH needle hits, `P02` valid Python, `P03` `ANSWER: 346`, `P05` `1000`).
  - **`.em4c` v1 Mixed `Q3_M5/Q4_M5-Sens` (and optional `Turbo`):** Explicitly labeled as Mixed-3.5/4.5-bit profile; must report full `TF-2400` `KL`, `dNLL`, `P01..P08` score, and McNemar flip ledger in `METAL4_LEDGER.md` (never conflated with lossless `Q4_K_M`!).

### Gate 4 — Apple M5 Pro Performance, Startup & System Gates (Beat BOTH `llama.cpp` AND `MLX`!)
- Measured across **5 paired interleaved rounds** (OLS step-time regression ± `90% CI`, thermal/steady-state disclosed, zero swap):
  1. **Decode (`tg128`, `B=1`):** Beat BOTH `llama.cpp` Metal (`Q4_K_M`) and `MLX` (`4-bit`) — target **`>= 105 tok/s`** (`>= 85%` of `307 GB/s` peak -> `>= 260 GB/s` effective!) on `.em4c` Balanced `Q4_M5_G64` and **`>= 112 tok/s`** on Compact / Mixed `Q3/Q4`.
  2. **MTP Speculative Decode (`tg256`, `K=3..4` + Top-32K/41K Slice):** Beat BOTH `llama.cpp` and `MLX` decisively — target **`>= 190–225 tok/s`** sustained on `.em4c` Balanced/Compact (`~2.0×` over `B=1`!).
  3. **Prefill (`pp512` & `pp2048`):** Beat BOTH `llama.cpp` Metal and `MLX` using Metal 4 `mpp::tensor_ops::matmul2d` on Apple10 Neural Accelerators!
  4. **Cold Start & Repack Speed:** `.em4c` cold load to first ready prompt **`< 50 ms`**; 18-core GGUF → `.em4c` repacker **`< 10 seconds`** for 21 GB.
  5. **Memory & HTTP/SSE (`S-E2E`):** Peak GPU working set strictly **`<= 24 GiB`** default (`<= 35.5 GiB` with `--ple-resident`, strictly `< 37.44 GiB` `recommendedMaxWorkingSetSize`), `0 B` swap; `llb-serve` `/health`, `/v1/chat/completions` (SSE `[DONE]` & JSON), `<think>` extraction, `tool_calls`, and `<20 ms` `SIGUSR1` client-disconnect cancellation **100% PASS**.
