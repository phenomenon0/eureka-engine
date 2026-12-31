# The Minsky Register Runtime: Call-Stack Memory, Compressed Recurrent Snapshots, and Counter-Guarded Jump-Forward Decoding for Hybrid LLM Agents

**Femi Adeniran**  
*OmenWorks · Eureka Engine — `feat/minsky-register-runtime` (Base `be9e4c9`)*  
*December 2026 · Pre-Registered Silicon & Cloud Verification Suite (`PREREG.sha256`: `1e62ad0c890acb9f`)*  
*Companion Artifacts:* [minsky_register_runtime.tex](minsky_register_runtime.tex) · [minsky_register_runtime.pdf](minsky_register_runtime.pdf)

---

## Abstract

Multi-turn LLM agents suffer from three coupled systems pathologies: append-only KV caches that grow linearly across tool traces and collapse decode throughput; irreversible recurrent state mixing in hybrid Transformer–SSM architectures (such as Gated DeltaNet) that prevents naive prompt editing without full re-prefill; and memory-bandwidth-bound single-token ($M=1$) decoding wasted on deterministic scaffolding or terminated mid-reasoning by hard token limits. We present the **Minsky Register Runtime**, an inference-time architecture integrated directly into a native CUDA hybrid engine (*Eureka*, targeting Qwen4-35B-A3B and Qwen3.5 4B–35B) with zero model retraining. Inspired by Marvin Minsky's register-machine abstraction, the runtime decouples neural generation from deterministic control by pairing a 32-register C11 CPU virtual machine (`INC`, `DECJZ`, `ADD`, `SUB`, `SET`, `CMP`) with two GPU mechanisms: (1) LIFO call-stack frames combining $O(1)$ zero-copy KV suffix truncation with warp-batched `FP16`/`Q8_0` recurrent-state snapshots and an integer-addressed host-RAM spill arena; and (2) counter-guarded jump-forward decoding that coalesces deterministic spans into single batched GPU passes and triggers clean `DECJZ` budget wrap-ups before truncation. Across pre-registered experiments on five GPUs (T4, RTX 3090, L4, A100-40GB, A100-80GB), four CPUs, and five models: long-horizon 128K trajectories cut peak KV memory **29.75×** (−94.7% VRAM), lift late-turn decode **6.93×** (29.7 → 205.9 tok/s), and reduce wall time **2.41×**; `Q8_0` snapshots shrink frames **3.51×–3.61×** while switching **1.83×–2.25× faster** than FP32 copies (0.20–0.31 ms), fitting **973–1,093** warm 9B branches on one RTX 3090 and **2,993–4,096+** on an A100-80GB; and on the official 30-problem **AIME 2025** exam over live HTTP, the runtime raises 4-bit 35B accuracy from **33.3% to 53.3%** (+20.0 pp, exact McNemar $p=0.03125$), eliminates truncation deaths (60% → 0%), and beats a compute-matched flat baseline in peak KV (**2.82×**) and wall time (**−17.8%**).

---

## 1. Introduction

Long-horizon agentic workloads—repository-wide code auditing, multi-document technical synthesis, competition-math reasoning, and stateful multi-agent simulation—expose a structural mismatch between how modern LLM inference engines manage memory and how programs execute. In standard serving runtimes, every prompt, tool invocation, intermediate scratchpad, and failed hypothesis is appended monotonically to a single flat sequence. Across 32 to 64 agent turns, active context length reaches 64K–128K tokens. Even when attention layers use top-$k$ block sparsity or grouped-query attention, storing and indexing tens of thousands of obsolete scratchpad tokens exhausts GPU memory capacity and degrades late-turn decode throughput by an order of magnitude.

A natural remedy—excising obsolete intermediate traces from the middle of a conversation—breaks under two properties of modern neural architectures. First, Rotary Position Embeddings (RoPE) [Su et al., 2021] encode absolute sequence positions into cached key vectors; removing an interior span invalidates the relative offsets of every subsequent token, forcing expensive KV recomputation. Second, frontier efficiency models increasingly adopt *hybrid Transformer–SSM* designs—such as Qwen3.5 (4B, 9B, 27B, 35B-A3B) and Qwen4-35B-A3B—in which 75% of layers are recurrent linear-attention blocks (Gated DeltaNet [Yang et al., 2025]) interleaved with 25% attention layers. Because each recurrent layer contracts prior tokens into fixed-size matrix and convolutional hidden states via non-invertible decay updates, deleting tokens from an active sequence cannot recover the pre-scratchpad recurrent state without explicit checkpointing.

At the same time, agentic decoding suffers from two complementary inefficiencies in the control path. First, structured outputs (JSON tool calls, fixed-count extraction schemas, stack return envelopes) devote 30%–45% of emitted tokens to deterministic boilerplate and exact integer counters. Decoding these predictable tokens serially at batch size $M=1$ repeatedly streams billions of model weights across GPU DRAM for one token per forward pass. Second, reasoning models operating under finite token budgets routinely exhaust their generation ceiling mid-derivation inside `<think>` blocks, producing zero extractable answers despite having nearly completed the solution.

**Architectural thesis.** Attempting to encode exact counters, stack pointers, or loop budgets inside neural weights or activations is fundamentally brittle under low-precision arithmetic (BF16/FP8/INT4). Conversely, decoupling execution along classical register-machine lines [Minsky, 1967]—retaining neural weights solely for language understanding and reasoning, while placing deterministic control, call-stack scoping, and exact integer arithmetic inside a minimal C11 CPU register machine tightly coupled to the CUDA runtime—requires *zero model retraining* and eliminates both memory bloat and control-flow drift.

We realize this architecture in the **Minsky Register Runtime**, implemented inside the native CUDA *Eureka* inference engine across `host/llb_minsky_reg.h`, `host/llb_minsky_jump.h`, `host/llb_minsky_sys1.h`, `host/llb_qwen4.cuh`, and `tools/sys1dual/serve.c`. Specifically, this paper makes four concrete contributions:

1. **Formal hybrid rollback & LIFO call-stack memory (Sections 2–3).** We formalize the complete execution state $\Sigma_t$ of hybrid Transformer–SSM models, prove positional validity under LIFO suffix truncation versus interior deletion (Proposition 1) and non-invertibility of Gated DeltaNet updates without checkpointing (Proposition 2), and implement exact `PUSH`/`POP` frames combining $O(1)$ zero-copy KV truncation, bit-exact `FP32` or warp-batched `FP16`/`Q8_0` recurrent snapshots, and an integer-addressed host-RAM spill arena (`LOAD(handle)`). Demanding bit-exact (0.0 max diff) rollback exposed and resolved two real baseline CUDA bugs in Qwen4's sparse indexer and CUDA Graph bucket dispatch.
2. **Counter-guarded jump-forward decoding & `DECJZ` budget wrap-up (Section 3.2).** We pair a 32-register `int64_t` Minsky VM (`INC`, `DECJZ`, `ADD`, `SUB`, `SET`, `CMP`, `EMIT_INT`) with a UTF-8-coalescing jump-forward automaton that synchronizes deterministic spans in single batched `q4_forward_chunk` GPU passes, enforces atomic escape-span boundaries, and triggers clean `DECJZ` hard-budget closures (`</think>\nFinal Answer: \boxed{`) at exact budget exhaustion.
3. **Closed-form concurrency laws & compressed multi-tier residency (Sections 3.3 and 5.4).** Because DRAM-bound GPU snapshot transfers scale with moved bytes, block-32 split-plane `Q8_0` compression shrinks frames 3.51×–3.61× *and* switches 1.83×–2.25× faster than raw `FP32` copies (0.20–0.31 ms in VRAM). Across four live GPUs probed with real `cuMemAlloc` allocations (zero OOM, $\ge 256\text{ MiB}$ safety reserve), VRAM-resident instant-switch capacity reaches **584–789** branches on a 16 GB Tesla T4, **973–1,093** (9B) and **85–99** (4-bit 35B) on a 24 GB RTX 3090, **2,334–2,540** (9B/4B) and **958–1,045** (4-bit 35B) on an A100-40GB, and **2,993–4,096+** on an A100-80GB—compared with 1–22 flat 128K trajectories—while explicitly distinguishing memory residency from per-step decode batching.
4. **Pre-registered empirical proof from 128K scaling to AIME 2025 (Sections 4–5).** Under SHA-256 frozen pre-registration gates, independent sanitizer/memcheck audits, and independent transcript re-grading: (a) 48-turn 128K trajectories achieve **29.75×** peak KV reduction (−94.7% VRAM), **6.93×** late-turn decode (29.7 → 205.9 tok/s), **2.41×** wall speedup (129.05 → 53.65 s), and −41.6% GPU calls; (b) on the official 30-problem **AIME 2025** exam over our production `/v1/minsky/*` HTTP API (4-bit Qwen4-35B-A3B), Minsky `Q8_0` branching + `DECJZ` lifts accuracy from **10/30 (33.3%) to 16/30 (53.3%)** (+20.0 pp, exact McNemar $p=0.03125$), cuts truncation deaths from 60.0%/62.4% to **0/79 (0%)**, and outperforms a compute-matched flat 3-attempt baseline on peak KV (**2.82×**) and wall time (**−17.8%**) with 25.03 ms total snapshot overhead (0.0034%); and (c) on 12 cross-file codebase recall questions, spill-on-pop maintains **12/12** accuracy parity at **47.06×** lower resting KV while candidly exposing the reload wall-time tradeoff on small corpora.

---

## 2. Background and Formal State Model for Hybrid Inference

Modern efficiency-oriented LLMs combine sparse or dense Transformer self-attention layers with sub-quadratic recurrent layers. Our primary experimental target, **Qwen4-35B-A3B**, is a 40-layer trunk Mixture-of-Experts model (256 experts, top-8 routing, 3B active parameters per token, $d_{\text{model}}=2048$, native context 1,048,576) partitioned into three architectural subsystems:

- **Query-Sparse Attention (QSA) layers ($\mathcal{A}, |\mathcal{A}|=10$):** Each layer maintains a RoPE-encoded key–value cache $K^{(\ell)}_{1:t}, V^{(\ell)}_{1:t} \in \mathbb{R}^{t \times H_{\text{kv}} \times d_h}$ ($H_{\text{kv}}=2, d_h=256$) plus a lightweight sparse block indexer storing raw indexer keys $I^{(\ell)}_{1:t} \in \mathbb{R}^{t \times d_{\text{idx}}}$ ($d_{\text{idx}}=128$) pooled every $k_{\text{pool}}=4$ tokens into block descriptors $B^{(\ell)}_{0:\lfloor t/4 \rfloor - 1}$. Beyond 2,048 tokens, each decode step scores all $\lfloor (t+1)/4 \rfloor$ blocks and attends to the top 512 blocks (2,048 tokens). Total F16 KV + F32 indexer footprint is $B_{\text{kv}} = 26{,}880\text{ B/tok}$ (20,480 B KV + 6,400 B indexer).
- **Gated DeltaNet (GDN) recurrent layers ($\mathcal{R}, |\mathcal{R}|=30$):** Each layer evolves a fixed-size matrix state $S^{(\ell)}_t \in \mathbb{R}^{H_r \times d_s \times d_s}$ ($32 \times 128 \times 128$, 2.0 MiB in FP32) and a short depthwise causal 1D convolution buffer $C^{(\ell)}_t \in \mathbb{R}^{4 \times d_{\text{conv}}}$ ($4 \times 8{,}192$, 128 KiB in FP32).
- **Per-Layer Embedding / Engram (PLE) layer (Layer 1):** Maintains an additional causal convolution ring $P^{\text{conv}}_t \in \mathbb{R}^{16 \times 8{,}192}$ (512 KiB in FP32) and a 3-token n-gram history tuple $P^{\text{hist}}_t \in \mathbb{Z}^3$.

Dense hybrid siblings in the **Qwen3.5** family share the identical 3:1 GDN-to-attention ratio without PLE or sparse indexers: Qwen3.5-4B and Qwen3.5-9B have $|\mathcal{R}|=24$ GDN layers and $|\mathcal{A}|=8$ full-attention layers ($H_{\text{kv}}=4, d_h=256$, $B_{\text{kv}}=32{,}768\text{ B/tok}$ in F16); Qwen3.5-27B doubles depth to $|\mathcal{R}|=48, |\mathcal{A}|=16$ ($B_{\text{kv}}=65{,}536\text{ B/tok}$); Qwen3.5-35B-A3B uses $|\mathcal{R}|=30, |\mathcal{A}|=10$ ($H_{\text{kv}}=2$, $B_{\text{kv}}=20{,}480\text{ B/tok}$).

**Definition 1 (Complete Hybrid Inference State).** For a token prefix $x_{1:t} = (x_1, \dots, x_t)$ of length $t$, the exact autoregressive execution state $\Sigma_t$ sufficient to compute the next-token logit distribution $z_{t+1} = f_\theta(x_{t+1} \mid \Sigma_t)$ is the tuple

$$\Sigma_t = \Bigl(t,\; \bigl\{K^{(\ell)}_{1:t},\, V^{(\ell)}_{1:t},\, I^{(\ell)}_{1:t}\bigr\}_{\ell \in \mathcal{A}},\; \bigl\{S^{(\ell)}_t,\, C^{(\ell)}_t\bigr\}_{\ell \in \mathcal{R}},\; P_t\Bigr), \tag{1}$$

where $P_t = (P^{\text{conv}}_t, P^{\text{hist}}_t)$ for PLE-equipped models (empty otherwise). Notice the structural asymmetry: the attention component grows as $\Theta(t \cdot B_{\text{kv}})$, whereas the recurrent component $\Omega_t \triangleq (\{S^{(\ell)}_t, C^{(\ell)}_t\}_{\ell \in \mathcal{R}}, P_t)$ has strictly *constant* size $S_{\text{frame}} = O(1)$ independent of $t$.

**Proposition 1 (RoPE Positional Validity Under Suffix Truncation vs. Interior Deletion).** Let $q_i = R_{\Theta, i} \tilde{q}_i$ and $k_j = R_{\Theta, j} \tilde{k}_j$ denote RoPE-rotated query and key projections at absolute indices $i, j \ge 1$, where $R_{\Theta, m} \in \mathrm{SO}(d_h)$ satisfies $R_{\Theta, i}^\top R_{\Theta, j} = R_{\Theta, j - i}$ [Su et al., 2021].
- **(a) Suffix truncation:** Rewinding sequence length $t \mapsto t_0 \le t$ by updating only the scalar cursor $t \leftarrow t_0$ preserves exact dot-product attention scores $q_i^\top k_j = \tilde{q}_i^\top R_{\Theta, j-i} \tilde{k}_j$ for all $1 \le j \le i \le t_0$ and all subsequent continuations $i > t_0$ indexed at $t_0+1, t_0+2, \dots$, in $O(1)$ time with zero KV bytes moved.
- **(b) Interior deletion:** Deleting an interior span $(a, b]$ with $1 \le a < b < t$ and compacting tokens $j > b$ to indices $j' = j - (b - a)$ introduces a rotational phase mismatch $R_{\Theta, +(b-a)} \neq I$ in the inner product between unadjusted cached keys $k_j = R_{\Theta, j}\tilde{k}_j$ and compacted queries $q_{i'} = R_{\Theta, i'}\tilde{q}_{i'}$ (requiring corrective re-rotation by $R_{\Theta, -(b-a)}$) and misaligns all pooled indexer blocks $B^{(\ell)}_m$ for $m \ge \lfloor a / k_{\text{pool}} \rfloor$, forcing $O(t - b)$ recomputation plus downstream attention re-evaluation.

*Proof.* For (a), every cached key $k_j$ with $j \le t_0$ is written once during the prefix pass $1 \dots t_0$ using $R_{\Theta, j}$ and is never mutated during suffix processing $t_0+1 \dots t$. Setting the active cursor to $t_0$ masks all slots $j > t_0$ from subsequent attention and indexer scoring. Any new token appended at position $t_0+r$ ($r \ge 1$) receives rotation $R_{\Theta, t_0+r}$, yielding exact relative angle $(t_0+r) - j$ against every retained prefix key $k_j$ ($j \le t_0$). For (b), because RoPE is applied prior to KV storage, a retained post-deletion key from original position $j > b$ retains angle $j$ rather than compacted position $j' = j - \Delta$ ($\Delta = b - a > 0$). Against a query at compacted position $i' > j'$, the unadjusted inner product evaluates $\tilde{q}_{i'}^\top R_{\Theta, (j' - i') + \Delta} \tilde{k}_j$, distorting relative distance by $+\Delta$; furthermore, because layer $\ell+1$ keys at $j > b$ already depend nonlinearly on layer $\ell$ attention over $(a, b]$, re-rotating cached keys does not recover the true causal continuation without re-prefilling $(b, t]$. $\square$

**Proposition 2 (Non-Invertibility of Decayed Gated DeltaNet Updates Without Checkpointing).** In each Gated DeltaNet layer $\ell \in \mathcal{R}$ [Yang et al., 2025], the recurrent state matrix evolves per head according to

$$S^{(\ell)}_t = \alpha^{(\ell)}_t \, S^{(\ell)}_{t-1} \Bigl(I - \beta^{(\ell)}_t k^{(\ell)}_t (k^{(\ell)}_t)^\top\Bigr) + \beta^{(\ell)}_t \, v^{(\ell)}_t (k^{(\ell)}_t)^\top, \tag{2}$$

with scalar decay gate $\alpha^{(\ell)}_t \in (0, 1]$, step size $\beta^{(\ell)}_t \in (0, 1]$ (via sigmoid gating in Qwen4/Qwen3.5, attaining $1$ under FP32 saturation; or $\beta^{(\ell)}_t \in (0, 2)$ in general Gated DeltaNet), and $\ell_2$-normalized key $k^{(\ell)}_t \in \mathbb{R}^{d_s}$ ($\|k^{(\ell)}_t\|_2 = 1$), while the causal convolution buffer $C^{(\ell)}_t$ shifts out its oldest column $c^{(\ell)}_{t-4}$ at every step. Consequently, the transition $\Omega_{t_0} \mapsto \Omega_t$ for $t > t_0$ is non-invertible in general: $\Omega_{t_0}$ cannot be reconstructed from $(\Omega_t, x_{t_0+1:t})$ without an explicit checkpoint at $t_0$.

*Proof.* Two independent mechanisms destroy information irreversibly even when all intermediate projections $(\alpha^{(\ell)}_u, \beta^{(\ell)}_u, k^{(\ell)}_u, v^{(\ell)}_u)$ are known exactly. First, the shift register $C^{(\ell)}_t$ evicts $c^{(\ell)}_{t_0-3}$ on the very first step ($t = t_0 + 1$) and overwrites all four columns of $C^{(\ell)}_{t_0}$ for $t - t_0 \ge 4$. Second, in Eq. (2), the linear operator $M_t = \alpha^{(\ell)}_t (I - \beta^{(\ell)}_t k^{(\ell)}_t (k^{(\ell)}_t)^\top)$ has eigenvalue $\lambda_1 = \alpha^{(\ell)}_t (1 - \beta^{(\ell)}_t)$ along $k^{(\ell)}_t$ and $\alpha^{(\ell)}_t$ on $(k^{(\ell)}_t)^\perp$. Whenever $\beta^{(\ell)}_t = 1$, $M_t$ is singular ($\ker M_t = \operatorname{span}\{k^{(\ell)}_t\}$), annihilating $S^{(\ell)}_{t-1} k^{(\ell)}_t$ identically. Even when $\beta^{(\ell)}_t \neq 1$, across a scratchpad of length $W \gg 1$, repeated contractions $\prod_{u=t_0+1}^t \alpha^{(\ell)}_u$ attenuate components exponentially below FP32 machine epsilon ($\approx 1.19 \times 10^{-7}$), rendering inversion numerically ill-conditioned. Hence exact or bounded-error rollback from $t$ to $t_0$ requires snapshotting $\Omega_{t_0}$ before advancing past $t_0$. $\square$

Propositions 1 and 2 yield the core design rule of the Minsky Register Runtime: *scope transient agent work inside strict LIFO frames so the large $O(t)$ KV cache rewinds in $O(1)$ with zero copying, while checkpointing only the constant-size $O(1)$ recurrent state $\Omega_{t_0}$ in compressed form.*

---

## 3. The Minsky Register Runtime

### 3.1 LIFO Call-Stack Frames, Compressed Snapshots, and Spill Arena

**Call-stack `PUSH`/`POP` mechanics.** An active stack instance `Q4MinskyStack` supports up to `max_depth` nested frames (up to 64 in C11, configurable per HTTP session) across either a `VRAM` or pinned `HOST` tier. Executing `PUSH(tag, callee_mask)` at sequence position $t_0 = \texttt{rt->pos}$ records host metadata ($t_0$, `saved_mtp_pos`, $P^{\text{hist}}_{t_0}$, callee-saved registers), copies or packs $\Omega_{t_0}$ into frame slot `depth`, and saves the single partial sparse-indexer pool block $B^{(\ell)}_{\lfloor t_0 / 4 \rfloor}$ ($10 \times 128$ FP32 = 5 KiB) when $t_0 \bmod 4 \neq 0$ (proven strictly redundant under non-RMW `q4_idx_pool_blocks`, retained at 0.007% overhead for defensive stale-state hygiene).

Executing `POP(trace, dst_reg)` atomically: (1) archives the raw evicted token IDs $x_{t_0+1:t}$ into the host-RAM spill arena and writes the newly minted positive integer handle $h$ into register `R[dst_reg]`; (2) restores $\Omega_{t_0}$ and any callee-saved registers; and (3) rewinds `rt->pos` $\leftarrow t_0$ in $O(1)$. Stack initialization fails closed (`LLB_MR_ERR_ARG`) whenever `rt->mtp_ready != 0` so unsnapshotted multi-token prediction state (`blk.40`) cannot silently corrupt rollback.

**Split-plane block-32 `Q8_0` and `FP16` recurrent snapshot compression.** Uncompressed `FP32` snapshots occupy 64.25 MiB (67,376,128 B) per frame on Qwen4-35B-A3B and 51.00 MiB (53,477,376 B) on Qwen3.5-9B. Four warp-batched CUDA kernels (`q4_gdn_snap_{pack,unpack}_{f16,q8_0}` in `host/llb_qwen4.cuh`) implement two compressed formats:

- **`FP16` format (1.98×–2.00× smaller):** Packs both $S^{(\ell)}_t$ and $C^{(\ell)}_t$ via vectorized `float4`/`uint2` loads and stores with finite FP16 clamping ($[-65504, 65504]$), shrinking Qwen4-35B-A3B frames to 32.38 MiB (33,952,768 B) and Qwen3.5-9B frames to 25.50 MiB (26,738,688 B).
- **`Q8_0` split-plane format (3.51×–3.61× smaller):** Quantizes $S^{(\ell)}_t$ in warp-aligned blocks $b$ of 32 contiguous FP32 elements using symmetric INT8 mantissas with an FP16 block scale, while keeping $C^{(\ell)}_t$ in FP16 and PLE/indexer buffers in FP32. Every warp sanitizes non-finite inputs ($\text{NaN} \mapsto 0$, $\pm\infty \mapsto \pm 8{,}319{,}008$), reduces $a_b = \max_{i \in b} |x_i|$ via warp shuffles (`q4_wmax`), and computes

$$d_b = \operatorname{fl}_{16}\!\left(\min\!\left(65504,\; \frac{a_b}{127}\right)\right), \qquad q_i = \begin{cases} \operatorname{round}\!\bigl(\operatorname{clip}(x_i / d_b, -127, 127)\bigr) & \text{if } d_b > 0, \\ 0 & \text{if } d_b = 0, \end{cases} \qquad \hat{x}_i = d_b \cdot q_i. \tag{3}$$

Computing $q_i$ with the *re-dequantized* FP16 scale $d_b$ eliminates subnormal division-by-zero traps and guarantees bit-exact agreement between our CUDA kernels and C11 CPU reference oracle across all finite and edge inputs. Storing quantized bytes and scales in *split planes*—`int8_t qs[32*nblk]` followed by `uint16_t scales[nblk]`, 256-byte aligned per layer (34 B per 32 floats = 3.76× on $S^{(\ell)}_t$)—enables coalesced 32-bit `__shfl_down_sync` byte-packed stores with zero unaligned accesses. On `HOST` tier, a single-layer 557,056 B (0.53 MiB) VRAM staging buffer streams packed layers across PCIe so host slots incur 0 MiB incremental VRAM per frame.

**Why compression switches faster than raw `FP32` copy.** Snapshot `PUSH`+`POP` on GPUs is strictly DRAM-bandwidth-bound. An uncompressed `FP32` round-trip transfers $4 S_{\text{FP32}}$ bytes across 30 separate per-layer `cuMemcpyDtoDAsync` calls, whereas a `Q8_0` round-trip transfers $2(S_{\text{FP32}} + S_{\text{Q8\_0}})$ bytes in one 2D batched kernel launch:

$$\frac{\text{Bytes}_{\text{FP32}}}{\text{Bytes}_{\text{Q8\_0}}} = \frac{4}{2(1 + S_{\text{Q8\_0}}/S_{\text{FP32}})} = \frac{2}{1 + 1/3.51} \approx 1.56\times, \tag{4}$$

and eliminating 29 redundant driver launches lifts measured wall-clock `PUSH`+`POP` speedup to **1.83×–2.25×** across RTX 3090 and A100 GPUs (0.57 → 0.31 ms on RTX 3090; 0.57 → 0.25 ms on A100-40GB).

### 3.2 32-Register Control Plane and Counter-Guarded Jump-Forward Decoding

Static finite-state machines and context-free grammars [Willard & Louf, 2023; Dong et al., 2024] constrain syntax but cannot hold dynamic runtime integers (remaining item counts, exact per-slot token budgets, retry tallies, or spill handles). Our standalone C11 automaton (`host/llb_minsky_jump.h`) couples `LlbMinskyVM` (32 signed `int64_t` registers with overflow-checked `INC`, `DECJZ`, `ADD`, `SUB`, `SET`, `CMP`) to seven graph opcodes: `MJ_OP_LITERAL`, register arithmetic ops, `MJ_OP_DECJZ(r, nz, z)`, `MJ_OP_EMIT_INT(r)`, `MJ_OP_GEN_UNTIL(stop, r_bud)`, and `MJ_OP_HALT`.

Whenever execution traverses consecutive deterministic nodes, the CPU coalesces all forced UTF-8 output before canonical BPE tokenization and synchronizes the resulting $k$-token span in *one* batched `q4_forward_chunk(M=k)` pass; when `HALT` fires with `sync_on_halt=0` (prior to `POP`), trailing closing tokens cost *zero* GPU passes. Two safety invariants were hardened and verified across 1,200 assertions: (1) **transactional VM rollback and atomic escape-span guard** (`llb_mj_atomic_tok_span_fits`), preventing budget boundaries from slicing multi-byte escapes (`\\` or `\"`); and (2) **`DECJZ` hard-budget wrap-up**, reserving $B_{\text{wrap}}$ tokens so hitting zero deterministically halts free reasoning, batch-syncs `\n</think>\nFinal Answer: \boxed{`, and extracts a complete answer rather than truncating mid-thought.

#### Algorithm 1: LIFO Call-Stack Frame Execution with Compressed Checkpointing and Spill Recall
```text
Input:  Hybrid state Σ_{t0}, Minsky VM R[0..31], frame task T,
        snapshot format F ∈ {FP32, FP16, Q8_0}, tier τ ∈ {VRAM, HOST}, reg r_spill
Output: Compact committed state Σ_{t0 + |commit|}, archived spill handle h = R[r_spill]

 1: assert rt->mtp_ready == 0                                  // fail-closed MTP guard
 2: slot ← stack.slots[stack.depth]; save (t0, P^hist_{t0}, R_callee) in slot
 3: pack_snapshot(Ω_{t0} → slot.buf, F, τ)                     // batched CUDA kernel; 0.20–0.31 ms VRAM
 4: stack.depth ← stack.depth + 1
 5: Execute scratchpad prefill + generation for task T: Σ_{t0} ↦ Σ_t (t = t0 + W_scratch)
 6: Emit compact structured summary y_commit via Algorithm 2 (sync_on_halt = 0)
 7: h ← spill_arena.append(x_{t0+1:t});  R[r_spill] ← h        // exact integer handle in VM
 8: stack.depth ← stack.depth - 1
 9: unpack_snapshot(slot.buf → Ω_{t0}, F, τ)                   // restores GDN S, C + PLE + partial pool block
10: rt->pos ← t0                                               // O(1) zero-copy KV truncation; zero RoPE drift
11: Prefill compact (y_commit, ΔR) from t0 into Σ_{t0 + |commit|}
12: if subsequent turn requests evicted detail h' = R[r_k] then
13:     x_raw ← spill_arena.copy_out(h'); run nested PUSH → prefill x_raw → answer → POP
14: end if
```

#### Algorithm 2: Counter-Guarded Jump-Forward Decoding and `DECJZ` Hard-Budget Wrap-Up
```text
Input:  Automaton graph G, Minsky VM R[0..31], hybrid runtime Σ_t, flag sync_on_halt
Output: Emitted token sequence Y satisfying exact register and budget invariants

 1: s ← G.start;  u ← "" (UTF-8 jump buffer);  pending ← ∅
 2: while s ≠ HALT do
 3:   if s is deterministic (LITERAL, INC, ADD, SUB, SET, DECJZ, EMIT_INT) then
 4:     Snapshot R_save ← R; execute transition s → s' transactionally; append UTF-8 text to u
 5:   else if s is GEN_UNTIL(stop, r_bud, s_stop, s_bud) then
 6:     if u ≠ "" or pending ≠ ∅ then
 7:       τ_{1:k} ← pending ‖ BPE_encode(u);  u ← "";  pending ← ∅
 8:       tok ← q4_forward_chunk(Σ_t, τ_{1:k})                 // 1 batched GPU pass for all k tokens
 9:     end if
10:     loop
11:       if tok matches stop (incl. BPE merged closing quote) then
12:         s ← s_stop;  break
13:       end if
14:       if DECJZ(R[r_bud]) == 0 or ¬atomic_escape_fits(tok, R[r_bud]) then
15:         s ← s_bud;  break                                  // clean hard-budget wrap-up
16:       end if
17:       Emit tok;  tok ← q4_forward_m1(Σ_t, tok)             // CUDA-Graph M=1 step
18:     end loop
19:   end if
20: end while
21: if u ≠ "" and sync_on_halt then
22:   q4_forward_chunk(Σ_t, BPE_encode(u))                     // skipped (0 GPU calls) when sync_on_halt = 0
23: end if
```

### 3.3 Closed-Form Capacity, Crossover Laws, and the 3-Tier Memory Hierarchy

Let $V_{\text{free}}$ denote free GPU VRAM after loading model weights, active working KV buffer, live recurrent state, and engine workspace; $V_{\text{res}} = 256\text{ MiB}$ a fixed safety reserve; $S_{\text{frame}}$ the packed snapshot size; and $B_{\text{kv}}$ the KV + indexer bytes per token. Four closed-form laws govern single-GPU capacity and crossover:

$$N_{\text{slab}} = \left\lfloor \frac{V_{\text{free}} - V_{\text{res}}}{S_{\text{frame}}} \right\rfloor, \qquad N_{\text{slot}} = \left\lfloor \frac{V_{\text{free}} - V_{\text{res}}}{\lceil S_{\text{frame}} / 2\text{ MiB}\rceil \cdot 2\text{ MiB}} \right\rfloor, \tag{5}$$

$$N_{\text{active}} = \left\lfloor \frac{V_{\text{free}} - V_{\text{res}}}{W_{\text{active}} B_{\text{kv}} + S_{\text{frame}}} \right\rfloor, \qquad L_{\text{crossover}} = \frac{S_{\text{frame}}}{B_{\text{kv}}}. \tag{6}$$

Three physical effects follow directly:
1. **CUDA 2 MiB VMM page tax ($N_{\text{slot}}$ vs. $N_{\text{slab}}$):** Individual `cuMemAlloc` calls round up to 2 MiB pages (14.25 → 16.0 MiB on Qwen3.5-9B, +12.3%; 18.32 → 20.0 MiB on Qwen4-35B-A3B, +9.2%). A contiguous slab pool recovers every lost slot (+120 frames on RTX 3090 9B; +87 on A100-40GB 35B).
2. **Saved-token crossover ($L_{\text{crossover}}$):** A VRAM snapshot saves net GPU memory whenever folded-away tokens satisfy $L_{\text{flat}} - L_{\text{folded}} > L_{\text{crossover}}$ (or per extra branch). On Qwen4-35B-A3B ($B_{\text{kv}}=26{,}880$ B), $L_{\text{crossover}}$ drops from **2,507 tokens** (FP32) to **715 tokens** (`Q8_0`). On Qwen3.5-9B ($B_{\text{kv}}=32{,}768$ B, $S_{\text{Q8\_0}}=14.25\text{ MiB}$), $L_{\text{crossover}}$ is just **456 tokens**.
3. **Multiplicative leverage on medium dense hybrids:** On 24–40 GB GPUs, Qwen3.5-9B (5.46 GiB Q4 weights) improves both numerator ($V_{\text{free}}=15.63\text{ GiB}$ on RTX 3090 vs. 2.02 GiB for 4-bit 35B) and denominator ($14.25\text{ MiB}$ vs. $18.32\text{ MiB}$ on 35B and $42.00\text{ MiB}$ on 27B), multiplying live VRAM concurrency by 11× relative to 35B-A3B.

**Three-tier memory hierarchy and residency vs. batching.** The runtime spans **Tier-0 VRAM** (0.20–0.73 ms instant switch), **Tier-1 Pinned Host RAM** (0 MiB/slot incremental VRAM via a shared 0.53 MiB staging buffer, 2.64–4.90 ms PCIe switch, cutting Host RAM 71.5%–72.3% vs. FP32 to fit 1,341–8,048 trajectories in 24–112 GiB RAM), and **Tier-2 NVMe Cold Hibernation** (0 MiB VRAM and RAM, analytical 57,244–73,584 checkpoints/TiB waking in ~2.5–6.4 ms on Gen4 SSDs). Crucially, *memory residency is not per-step compute batching*: holding $N_{\text{slab}}=1{,}093$ warm 9B trajectories in RTX 3090 VRAM (or 2,334–4,096+ on A100) means any trajectory resumes in 0.20–0.31 ms with zero re-prefill (analogous to OS processes resident in RAM sharing finite CPU cores), whereas simultaneous per-step decode batching remains bounded by memory bandwidth and compute ($B \approx 8\text{--}64$, as in vLLM and SGLang). Where zero-swap parallel batching is required, $N_{\text{active}}$ gives the exact dedicated active-KV + `Q8_0` ceiling (109–189 on RTX 3090; 233–404 on A100-40GB).

### 3.4 Production Stateful `/v1/minsky/*` HTTP Runtime and Portability

We expose eight stateful REST routes inside `tools/sys1dual/serve.c` and `host/llb_minsky_sys1.h`: `GET /v1/minsky/status` and `POST /v1/minsky/{reset, prefill, frames/push, frames/pop, spill/load, registers, generate}`. Four production guards harden the boundary: (1) `--api-key` bearer authentication, deterministic FIFO slot pinning, and AST-based single-line JSON re-serialization tagged with `minsky_op` (blocking raw `\n` pipe injection); (2) fail-closed **HTTP 409 Conflict** invalidation if a stateless `/v1/chat/completions` or `/v1/completions` request overwrites KV mid-session; (3) `<20 ms` `SIGUSR1` cancel recovery plus copy-out boundary safety on `/v1/minsky/spill/load`; and (4) a Turing `sm_7.5` PTX portability guard (`#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800` falling back from `cvt.rn.f16x2.f32` to scalar `cvt.rn.f16.f32` in `host/llb_qwen4.cuh`, lines 465–475 and 4607–4616), caught and verified green on cloud Tesla T4.

---

## 4. Experimental Methodology and Pre-Registration

Every phase was governed by a frozen SHA-256 pre-registration specification (`receipts/minsky-register/PREREG.md`) hashed prior to GPU execution:
- **Foundation (§1–§3, `eb0edd836d9b9abc`):** D1 bit-exact rollback, D2 jump-forward equivalence, and standalone/combined 8-turn benchmarks.
- **Amendment 1 (§1–§5, `c12ac8ceab04d3da`):** Real repository tasks A–D and the 4K → 128K long-KV sweep.
- **Amendment 2 (§6–§8, `1e62ad0c890acb9f`):** Leg 1 `FP16`/`Q8_0` compression & real `cuMemAlloc` concurrency, Medium-9B silicon probe, Leg 2 official 30-problem AIME 2025 & 12-problem Code Recall exams, and Leg 3 `/v1/minsky/*` HTTP verification.

Local runs executed on a single RTX 3090 (`sm_86`, 24.5 GiB VRAM, co-resident desktop, dual GPU locks, scratch builds strictly in `/tmp`) paired with an AMD Ryzen 7 7700X host (30.45 GiB RAM). Cloud portability was verified across Tesla T4 (`sm_7.5`), NVIDIA L4 (`sm_8.9`), A100-SXM4-40GB, A100-SXM4-80GB (`sm_8.0`), Intel Xeon (AVX2 & AVX-512), and AMD EPYC 7B12. All timing benchmarks discard 1 warmup round and run **5 interleaved paired AB/BA (or ABC/CBA) rounds**, reporting medians and **exact exhaustive $5^5 = 3{,}125$ bootstrap 90% CIs** (`CI90`); gains $\le +1.0\%$ are rejected for noise stability. Exam accuracy uses **exact two-sided McNemar tests** plus paired 95% bootstrap CIs. All CPU suites (`test_minsky_reg.c`: 3,203 checks; `test_minsky_jump.c`: 1,200 checks) passed Clang ASan+UBSan (`-Wall -Wextra -Wshadow -Wshorten-64-to-32 -Werror`), Clang UBSan+IntSan, GCC `-Werror`, and Valgrind (0 leaks); all CUDA kernels passed `compute-sanitizer --tool memcheck` (0 errors); and all 194 AIME 2025 + 24 Code Recall transcripts were independently re-graded (0 discrepancies, 30/30 verbatim `A2.attempt1 == A1` canary across 1,720 live HTTP requests).

---

## 5. Empirical Results

### 5.1 Bit-Exact Rollback, Jump-Forward Equivalence, and Two Baseline CUDA Bugs

| Experiment / Gate | Regime | Key Metric | Gain / Cut | Exact CI90 / Parity |
|---|---|---|---|---|
| D1 Parity (`dense_127`, `sparse_2113`) | VRAM & HOST, `exact`/`fast` | 8/8 cases, 32/32 tok | 0.0 max diff | $\cos = 1.000000000000$ |
| D1+D2 Depth-2 Cross-2048 | `127 → 2046 → 2080` | 32/32 outer & root | 0.0 max diff | `callee_save` L1/L2 OK |
| D1 Standalone (8-turn 16K, VRAM) | 0.92 ms `push+pop` | KV 14,848 → 3,136 | **4.73× KV** | Late `tg` +34.08% [+33.3, +34.3] |
| D1 Standalone (8-turn 16K, HOST) | 5.40 ms, 0 MiB VRAM | 13.84 → 12.15 s | +14.67% wall | Late `tg` +34.30% [+30.5, +34.9] |
| D2 Parity (`--exact`, 12/12) | $k=4\dots 32$ + `d2_n8` | 423/423 exact match | $\text{KL}=4.91\times 10^{-9}$ | $\cos \ge 0.999999998$ |
| D2 Standalone (8-item, 33.6% forced) | `slot_budget=38` | Calls 376 → 263 | **−30.05% calls** | Eff. tok/s +30.12% [+29.1, +31.0] |
| Combined D1+D2 (8-turn 16K, VRAM) | `--fast`, 8/8 valid | KV 14,172 → 3,504 | **4.04× KV** | Wall +28.09% [+27.2, +29.5] |

**Two baseline CUDA engine bugs discovered via bit-exactness:**
1. **Nondeterministic sparse top-$k$ block compaction (`host/llb_qwen4.cuh`):** `q4_impl_idx_score_topk` packed top-512 block indices via `atomicAdd(&s_gt_cnt, 1u)`, causing clean-vs-clean baseline repeats at $t_0=2{,}113$ to drift by $6.998\times 10^{-5}$ (`--exact`) and $0.798$ (`--fast`), with before-fix rollback diffs up to $1.32$. Replacing `atomicAdd` with a deterministic warp-ballot (`__ballot_sync`/`__popc`) + 8-warp prefix scan emitting strictly ascending block indices drove drift to **0.0** in both modes while cutting shared-memory barriers from 3 to 2 per chunk and adding Pass-1 early exit.
2. **Off-by-3 CUDA Graph sparse bucket threshold (`host/llb_qwen4.h`):** At $t_0 \in \{2048, 2049, 2050\}$, `ge_m1[2]` misclassified sparse steps and captured dense $O(L)$ attention up to 128K. Aligning all three bucket predicates (`q4_forward_chunk`, `q4_mtp_draft_step`, `q4_mtp_spec_step`) to `((pos + 1)/kpool > sparse_blks)` and accounting for `d_idx_scores` (128 MiB at 128K) restored fair baseline scaling.

In standalone Direction 2 benchmarks (`d2_n8`, 33.6% forced tokens), batched jump-forward cuts GPU forward calls **−30.05%** (376 → 263), lifts effective throughput **+30.12%** (161.76 → 210.05 tok/s, CI90 `[+29.06%, +31.01%]`), and cuts wall time **+24.49%** (2.32 → 1.87 s), conservative because `--fast` MoE routing generated +17 extra tokens (393 vs. 376). Under `--exact`, 423/423 tokens match serial $M=1$ identically ($\text{KL}=4.91\times 10^{-9}$).

### 5.2 Long-Horizon Scaling (4K → 128K) and Real Varied Agent Tasks

| Target (Turns) | Tier | Flat Peak KV (tok, MiB) | Comb. Peak KV (tok, MiB\*) | KV Cut | Late tok/s (Flat → D1 → Comb) | D1 Wall Gain | Comb. Wall Gain (CI90) | Calls Cut |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 4,096 (4) | VRAM | 3,864 (99.1) | 1,437 (101.1\*) | 2.69× | 132.7 → 160.5 → 245.1 | +5.76% | +33.72% [+32.6, +34.5] | −41.18% |
| 4,096 (4) | HOST | 3,864 (99.1) | 1,437 (36.8) | 2.69× | 133.2 → 159.9 → 243.7 | +4.98% | +31.35% [+31.0, +32.1] | −41.18% |
| 16,384 (8) | VRAM | 15,920 (408.1) | 2,638 (131.9\*) | 6.03× | 98.3 → 137.6 → 225.6 | +14.01% | +38.63% [+37.8, +39.3] | −46.69% |
| 32,768 (16) | VRAM | 31,845 (816.3) | 2,942 (139.7\*) | 10.82× | 74.1 → 135.9 → 214.7 | +28.02% | +54.44% [+54.2, +54.7] | −42.45% |
| 65,536 (32) | VRAM | 64,228 (1,646.5) | 3,486 (153.6\*) | 18.42× | 49.2 → 133.4 → 211.6 | +62.17% | +95.28% [+94.8, +95.3] | −45.52% |
| **131,072 (48)** | **VRAM** | **126,775 (3,249.9)** | **4,262 (173.5\*)** | **29.75×** | **29.7 → 130.0 → 205.9 (6.93×)** | **+104.63%** | **+140.57% [+139.7, +141.8]** | **−41.59%** |

*\*VRAM column includes the 64.25 MiB FP32 VRAM stack snapshot (0 MiB extra VRAM for HOST tier).*

Even with top-2,048 sparse attention, Qwen4's block indexer scores every pooled block per step, collapsing flat late decode from 132.7 to 29.7 tok/s (129.05 s total wall time). Call-stack folding holds late decode flat at 130.0–160.5 tok/s (2.05× wall speedup, 63.00 s); Combined D1+D2 sustains **205.9 tok/s (6.93×)**, finishes 48 turns in **53.65 s (2.41×)**, cuts peak KV **29.75×** (−94.7% VRAM, leaving 3,730.6 MiB free), and trims GPU calls −41.59% (3,287 → 1,920). At 4K, the FP32 VRAM crossover appears candidly (99.05 → 101.09 MiB, +2.0%, since 2,427 saved tokens < 2,507 FP32 $L_{\text{crossover}}$), immediately eliminated by `HOST` tier (36.84 MiB, −62.8%) or `Q8_0` ($L_{\text{crossover}}=715$ tokens).

**Real varied repository tasks (Tasks A–D, `real_tasks_receipt.json`, 100% valid JSON):** Task A (6-header C/CUDA code audit) achieved +40.88% wall speedup, 3.92× KV cut, −47.22% calls; Task B (6-chunk doc synthesis) achieved +41.16% wall, 4.69× KV cut, −39.80% calls (exposing 2-bit greedy repetition on chunks 1–3, motivating 4-bit `UD-IQ4_XS` for exams); Task C achieved +41.93% (multi-tool), +47.44% (exact-6 extraction), and −69.23% calls (budget wrap-up); Task D proved end-to-end spill causality (`UNKNOWN` without `LOAD` → `CANARY-EUREKA-7F4B-9471` verbatim via `LOAD(R[5])`).

### 5.3 Held-Out Reasoning and Retrieval: Official AIME 2025 and Codebase Recall

#### Official 30-Problem AIME 2025 3-Arm Controlled Study (`Qwen4-35B-A3B-UD-IQ4_XS`, live `/v1/minsky/*` HTTP)

| Arm | Exact Acc. | Trunc. Rate | Early Exit | Med. Peak KV | Total Wall | Gen. Tokens | McNemar vs. A1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **A1** (Single-Shot, $B=2048$) | 10/30 (33.3%) | 18/30 (60.0%) | — | 2,206 | 246.56 s | 49,750 | Baseline |
| **B1** (`DECJZ` Ablation, $B=2048$) | 15/30 (50.0%) | **0/30 (0.0%)** | — | 2,187.5 | — | — | +5/−0, $p=0.0625$ |
| **A2** (Flat 3-Attempt, $3B=6144$) | 15/30 (50.0%) | 53/85 (62.4%) | 5/30 (16.7%) | 6,357 | 883.57 s | 154,852 | +5/−0, $p=0.0625$ |
| **B (Minsky `Q8_0` + `DECJZ`)** | **16/30 (53.3%)** | **0/79 (0.0%)** | **11/30 (36.7%)** | **2,256 (2.82×)** | **726.21 s (−17.8%)** | **148,793** | **+6/−0, $p=0.03125$** |

- **Causal factorization & statistical rigor:** Arm B solves **16/30 (53.3%)** vs. **10/30 (33.3%)** for A1 (+20.0 pp, +6/−0, exact two-sided McNemar **$p=0.03125$**, 95% bootstrap CI `[+6.7, +33.3]` pp) and **15/30 (50.0%)** for A2 (+3.3 pp, +2/−1, $p=1.0$, 95% CI `[-6.7, +13.3]` pp). The 2×2 ablation attributes **+5/−0** to `DECJZ` wrap-up (`B1` vs. `A1`, $p=0.0625$, **0/12 early-cutoff harms**) and **+1/−0** to isolated multi-branch voting (`B` vs. `B1`).
- **Zero truncations & resource dominance vs. A2:** Truncation deaths fell from 18/30 (60.0%) in A1 and 53/85 (62.4%) in A2 to **0/79 (0.0%)** in B (68/79 clean `DECJZ` wrap-ups; 0/18 A1 truncations were penalized by post-`</think>` extraction—`AIME2025-14` diagnostic matched only *"the answer is 850"* vs. gold 510, 0/18 had `\boxed{}`). Relative to compute-matched A2, Arm B cut median peak KV **2.82×** (6,357 → 2,256 tok; max 6,598 → 2,418), cut wall time **−17.81%** (883.57 → 726.21 s, +21.67% throughput, paired saving 5.25 s/prob 95% CI `[+3.42, +7.10]` s), doubled early exits (16.7% → 36.7%), generated 6,059 fewer tokens, and spent just **25.03 ms** total on all 79 `Q8_0` `PUSH`+`POP` ops (13.00 ms push + 12.03 ms pop = 0.0034%).
- **Complete 30-problem error taxonomy:**
  1. *10 solved by all arms:* `01, 02, 03, 04, 05, 10, 11, 15, 17, 20`.
  2. *4 `DECJZ` truncation rescues:* `08, 22, 24, 26` (e.g., `AIME2025-26` gold 104: A2 truncated 3/3, B solved `[104, 168, 104]`; `AIME2025-22` gold 907: B exited early `[907, 907]` at 2,213 KV vs. A2 5,217 KV).
  3. *1 post-`</think>` budget wrap-up rescue:* `AIME2025-25` (gold 19: A1 closed `</think>` then hit 2,048 tokens before `\boxed{19}`; B1 wrapped cleanly).
  4. *1 multi-branch rescue:* `AIME2025-19` (gold 82: A1/A2 failed 3/3; B branches `[50, 113, 82]` solved 82).
  5. *1 honest flat-continuation loss:* `AIME2025-06` (gold 279: A2 accumulated a continuous 6,035-token flat derivation across 3 attempts at 6,308 KV / 35.16 s, whereas B's isolated 2,048-token branches reset to root each time and returned `[None, None, 0]`).
  6. *13 hard capability-ceiling problems unsolved by both A2 and B:* `07, 09, 12, 13, 14, 16, 18, 21, 23, 27, 28, 29, 30` (on `AIME2025-16` gold 237, B branch 2 found 237 in `[149, 237, 671]`, but 3-way tie-breaking selected 671).

#### 12-Problem Multi-File Codebase Recall (`code_recall_receipt.json`)
Across 8 Eureka C/CUDA headers (`UD-IQ4_XS`, `ctx=24576`), Arm B matched flat Arm A at **12/12 vs. 12/12** (100% valid JSON, McNemar $p=1.0$), cutting resting post-fold KV **47.06×** (17,364 → 369 tok), peak KV **2.37×** (17,364 → 7,336), and GPU decode calls **−32.43%** (111 → 75). On `Q05` (`host/llb_grammar.h`), querying without `LOAD` hallucinated `llb_grammar_token_allowed`, while `LOAD(handle=3)` recovered the exact gold symbol `llb_gm_allows`. Candidly, because the 8-file corpus (17,253 tokens) fit flatly inside `ctx=24576` (after overflowing `ctx=16384`) and all 12 queries forced spill reloads (41,635 total prefill tokens), Arm B took +55.4% longer wall time (10.82 vs. 6.97 s, −35.63% wall speedup).

### 5.4 Compression Fidelity, Multi-GPU Live Concurrency, and Cloud Portability

#### Compressed Snapshot Fidelity (`leg1_compress_receipt.json`, `Qwen4-35B-A3B`)

| Format (MiB) | Test Case | Mode | Push+Pop | AR | TF | Step-0 KL | TF Max KL | Notes |
|---|---|---|---:|---:|---:|---:|---:|---|
| `FP32` (64.25) | `dense_127` / `seq4_hop` | `exact` | 0.60 ms | 32/32 | 32/32 | 0.0 | 0.0 | Bit-exact ($\cos=1.0$) |
| `FP16` (32.38) | `dense_127` / `sparse_2113` | `exact` | 0.32 ms | 32/32 | 32/32 | $9.8\times 10^{-9}$ / $3.2\times 10^{-12}$ | $3.7\times 10^{-7}$ | 1.98× smaller |
| `FP16` (32.38) | `seq4_hop_cross2048` | `exact` | 0.32 ms | 32/32 | 32/32 | $1.96\times 10^{-5}$ | $7.69\times 10^{-4}$ | 0 flips |
| `Q8_0` (18.32) | `sparse_2113` | `exact` | 0.35 ms | 32/32 | 32/32 | $1.41\times 10^{-6}$ | $7.79\times 10^{-5}$ | 3.51× smaller |
| `Q8_0` (18.32) | `dense_127` | `exact` | 0.34 ms | 32/32 | 32/32 | $2.59\times 10^{-3}$ | $1.82\times 10^{-2}$ | MoE cliff; 0 flips |
| `Q8_0` (18.32) | `cycles4_sparse_2113` | `exact` | 0.35 ms | 32/32 | 32/32 | $2.23\times 10^{-6}$ ($\times 4$) | $3.59\times 10^{-4}$ | Stationary idempotent |
| `Q8_0` (18.32) | `seq4_hop_cross2048` | `exact` | 0.35 ms | 32/32 | 32/32 | $1.24\times 10^{-5}$ | $7.58\times 10^{-5}$ | 0 flips |
| `Q8_0` (18.32) | `seq4_hop_cross2048` | `fast` | 0.31 ms | 3/32 | 31/32 | $2.94\times 10^{-5}$ | $7.10\times 10^{-4}$ | Step-3 tie ($\text{margin}_a=0.095$) |

Paired 5-round RTX 3090 `UD-IQ4_XS` switch speedups vs. `FP32` (0.575 ms): `FP16` 0.302 ms (+89.98%, CI90 `[+87.17%, +91.84%]`), `Q8_0` 0.310 ms (+85.08%, CI90 `[+82.06%, +85.71%]`).

#### Live Measured Single-GPU Capacity Across 4 GPUs (Real `cuMemAlloc`, $\ge 256\text{ MiB}$ Reserve, 0 OOM)

| GPU (Arch) | Real GGUF Model | Free VRAM Post-Load | Flat 128K (F16) | VRAM-FP32 (Slot/Slab) | VRAM-Q8_0 (Slot/Slab) | vs. Flat 128K | Ded. 4K+Q8_0 (F16 / Q8 KV) | Q8_0 Switch (ms, /s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Tesla T4 (16G, `sm_75`) | Qwen3.5-4B-Q4_K_M | 11.24 GiB | 2 | 216 / 220 | **703 / 789** | 394.5× | 78–79 / 134–136 | 0.728 ms (1,374/s) |
| Tesla T4 (16G, `sm_75`) | Qwen3.5-9B-Q4_K_M | 8.38 GiB | 2 | 160 / 163 | **520 / 584** | 292.0× | 57–58 / 99–101 | 0.733 ms (1,365/s) |
| RTX 3090 (24G, `sm_86`) | Qwen3.5-9B-Q4_K_M | 15.63 GiB | 3 | 299 / 305 | **973 / 1,093** | 364.3× | 108–109 / 185–189 | 0.225 ms (4,446/s) |
| RTX 3090 (24G, `sm_86`) | Qwen4-35B-UD-IQ4_XS | 2.02 GiB | 0 (1@64K) | 25 / 28 | **85 / 99** | 99×@64K | 14 / — | 0.310 ms (3,221/s) |
| RTX 3090 (24G, `sm_86`) | Qwen4-35B-UD-IQ2_M | 7.10 GiB | 2 | 104 / 109 | **345 / 382** | 191.0× | 56 / — | 0.313 ms (3,198/s) |
| A100-40GB (`sm_80`) | Qwen3.5-4B-Q4_K_M | 35.61 GiB | 8 | 696 / 709 | **2,262 / 2,540** | 317.5× | 251–254 / 431–440 | 0.206 ms (4,851/s) |
| A100-40GB (`sm_80`) | Qwen3.5-9B-Q4_K_M | 32.74 GiB | 8 | 639 / 652 | **2,079 / 2,334** | 291.8× | 231–233 / 396–404 | 0.206 ms (4,845/s) |
| A100-40GB (`sm_80`) | Qwen3.5-27B-Q4_K_M | 21.67 GiB | 2 | 144 / 144 | **522 / 522** | 261.0× | 73 / 123 | 0.556 ms (1,800/s) |
| A100-40GB (`sm_80`) | Qwen3.5-35B-Q4_K_M | 17.46 GiB | 6 | 275 / 276 | **978 / 989** | 164.8× | 179–180 / 284–292 | 0.252 ms (3,976/s) |
| **A100-40GB (`sm_80`)** | **Qwen4-35B-UD-IQ4_XS** | **18.96 GiB‡** | **5** | **290 / 298** | **958 / 1,045** | **209.0×** | **154–155 / 222–223** | **0.252 ms (3,977/s)** |
| A100-80GB (`sm_80`) | Qwen3.5-4B / 9B | ~73 GiB | 18 | — | **4,096+†** (slot) | 227×+ | — | 0.200 ms (4,989/s) |
| A100-80GB (`sm_80`) | 27B / 35B / Qwen4-IQ4 | 58–62 GiB | 7 / 22 / 17\* | — | **1,491 / 3,240 / 2,993** | 147–213× | — | 0.245–0.539 ms |

*†Hit probe's pre-set 4,096-slot array ceiling on A100-80GB (analytical Eq. (5) slab: 4,607–5,173 on 9B, 4,794–5,382 on 4B). ‡Raw probe `vram_free_after_load_mib = 19,415.44 MiB` (18.96 GiB); live `--bench` printed 19.30 GiB free. \*Analytical Flat-128K on 59.05 GiB free VRAM (`a100_80gb.log` measured 2,993 live `Q8_0` slots directly).*

#### 3-Tier Memory Hierarchy & Analytical Cross-Scale Projections

*Only `T1 Host Switch` latencies are **MEASURED** (RTX 3090 / A100-40GB); Tier-1 RAM capacities (24 / 112 GiB usable RAM) and Tier-2 NVMe ceilings are **ANALYTICAL** from exact GGUF byte geometry.*

| Model | Q8_0 Frame | $L_{\text{cross}}$ (F16) | T1 Host Switch (Measured) | T1 32 GiB (24 GiB usable) | T1 128 GiB (112 GiB usable) | T2 NVMe / TiB (Decimal TB) |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3.5-4B / 9B | 14.25 MiB | 456 tok | 2.64 ms (9B meas.) | 1,724 (−72.1%) | 8,048 | 73,584 (66,924) |
| Qwen3.5-27B | 42.00 MiB | 672 tok | 10.07 ms (A100 meas.) | 585 (−72.3%) | 2,730 | 24,966 (22,706) |
| Qwen4-35B-A3B | 18.32 MiB | 715 tok | 3.30 ms (3090 meas.) | 1,341 (−71.5%) | 6,261 | 57,244 (52,063) |

Analytical Eq. (5) slab projections on **H100-80GB**: 5,382 (4B), 5,173 (9B), 1,493 (27B), 3,266 (4-bit 35B-A3B); on **128 GiB Unified Memory**: 7,682 (4B), 7,473 (9B), 2,274 (27B), 4,455 (35B-A3B).

#### 5-GPU / 4-CPU / 5-Model Portability Matrix
- **CPUs (Ryzen 7 7700X, Intel Xeon AVX2 & AVX-512, AMD EPYC 7B12):** 3,203 register checks, 1,200 jump checks, and `llb-serve --mock` PASS under GCC 13.3 `-Werror` (`cpu_xeon.json`: 199–599 ms CPU Q8_0 round-trip; `cpu_epyc.json`: 170–507 ms).
- **A100-SXM4-40GB (`cloud_matrix/a100_40gb_full.json`):** `compute-sanitizer` 0 errors; 0 diff bytes across all 5 models; live `Qwen4-UD-IQ4_XS` `--bench` (1,720.7 tok/s `pp128`, 193.1 tok/s `tg64`), D1 `--exact` **4/4 `0.0` bit-exact**, and **9/9 HTTP `T1–T9` PASS** (6.68 s). Candidly, top-level `all_pass: false` solely because `minsky_test_d2` ran in `--fast` rounding (`d2_n2` & `nested_cross2048` 100% pass) and `minsky_test_compress` (`--exact`) tripped strict `tf_min_cos >= 0.999` on MoE `Q8_0` despite **32/32 AR and 32/32 TF match with 0 flips**.
- **A100-SXM4-80GB (`cloud_matrix/a100_80gb.log`):** 0 memcheck errors, 0 diff bytes across all 5 models, live `Qwen4-UD-IQ4_XS` `--bench` (59.05 GiB free, 40/40 VRAM, 2,993 live slots), and D1 `--exact` (`rc=0`), before D2 `--exact` hit the 300 s cold-NVRTC subprocess timeout.
- **NVIDIA L4 (`sm_8.9`, `cloud_matrix/l4_ada_24gb.log`):** 0 memcheck errors, 0 diff bytes on 4B/9B/27B, live `Qwen4-UD-IQ2_M` `--bench` (40/40 VRAM, 7.14 GiB free, CUDA Graph), before D1 `--exact` hit the 300 s cold-NVRTC timeout.
- **Tesla T4 (`sm_7.5`, `t4_pre_fix.json` → `t4_pass.json`):** Caught `cvt.rn.f16x2.f32`, verified the 2-line `sm_7.5` fallback with 0 diff bytes and 0 memcheck errors (789 4B / 584 9B slab frames); full Stage-3 `Qwen4-35B` skipped due to `sm_80+` `cp.async` and $\ge 22\text{ GiB}$ requirement.

---

## 6. Related Work and Single-GPU Concurrency Taxonomy

- **KV-cache virtual memory & prefix trees:** vLLM / PagedAttention [Kwon et al., 2023] and SGLang / RadixAttention [Zheng et al., 2024] share read-only prefixes across stateless requests and accelerate regex FSMs, but provide neither a single-agent LIFO mutable call stack with compressed hybrid GDN rollback nor runtime `int64_t` `DECJZ` hard-budget wrap-ups.
- **Constrained grammar engines:** Outlines [Willard & Louf, 2023] and XGrammar [Dong et al., 2024] mask logits rapidly from CFGs/regexes, but lack runtime integer registers, hard-budget closures, and batched chunk synchronization.
- **Prompt-level OS memory & hybrid SSM cachers:** MemGPT [Packer et al., 2023] edits prompt strings above the engine (invalidating RoPE and forcing re-prefill, Proposition 1). Hybrid SSM cachers—SGLang `MambaRadixCache`, Marconi [Pan et al., 2024], HiState [Pan et al., 2026], and FlashStates [Li et al., 2026]—cache or tier recurrent checkpoints (up to 2× via BF16) alongside flat append-only KV caches. Our runtime complements them by folding transient KV scopes in $O(1)$ with spill handles, compressing GDN states 3.51×–3.61× via `Q8_0` (faster than FP32 copy), and integrating a 32-register `DECJZ` control plane.

| Regime / System | Hardware & Model | Single-GPU Metric | What Is Actually Being Counted |
|---|---|---|---|
| Flat Long-Context (vLLM / SGLang) | 1× 24 GB (9B / 35B) | 3–7 (9B) · 0–2 (35B) | Append-only 64K–128K KV per unique trajectory. |
| Flat Long-Context (vLLM / SGLang) | 1× 80 GB (8B / 70B) | 4–18 (8B) · 1–5 (70B) | Identical flat-KV memory ceiling (4–60 GiB per 128K trajectory). |
| Short-Prompt Burst Queues | 1× 80 GB (8B) | 64–256 active (~1K queued) | Tight `max_model_len` (512–2K tok) + chunked prefill; collapses at 32K–128K. |
| Hybrid SSM Cachers (MambaRadix / HiState / FlashStates) | 1× 80 GB Hybrid | ~2× SSM density (BF16) + SSD | Compresses/tiers recurrent states, but retains flat append-only KV per trajectory. |
| Multi-Agent Sims (Generative Agents / Project Sid / AgentSociety) | APIs / 24× A800 | 25 (API) · 1K (cloud) · ~416/A800 | Stateless short prompts time-sliced with external Redis/DB memory; no live VRAM states. |
| **Minsky: Dedicated Active-KV (Measured)** | 1× 3090 / A100-40G (9B) | **109–189** (3090) · **233–404** (40G) | Dedicated 4K working KV (F16/Q8) + `Q8_0` state per trajectory in VRAM (0 ms swap). |
| **Minsky: VRAM Instant-Switch (Measured)** | T4 / 3090 / A100-40/80G | **584–789** (T4) · **1,093** (3090) · **2,334–2,540** (40G) · **2,993–4,096+†** (80G) | Warm `Q8_0` checkpoints sharing an active KV window; 0.20–0.73 ms zero-re-prefill resume (OS-process residency; active decode batching remains $B \approx 8\text{--}64$). |

---

## 7. Limitations, Failure Modes, and Threats to Validity

1. **Short-context FP32 VRAM crossover:** Below $L_{\text{crossover}} = 2{,}507$ saved tokens (~4.1K total trajectory), one 64.25 MiB FP32 VRAM frame exceeds KV saved (99.05 → 101.09 MiB at 4K). Use `Q8_0` ($L_{\text{crossover}}=715$ on 35B, 456 on 9B) or `HOST` tier (0 MiB VRAM) below 8K tokens.
2. **Strict LIFO scoping:** Zero-copy $O(1)$ KV truncation requires nested `PUSH`/work/`POP` scopes (Proposition 1); as `AIME2025-06` showed, problems requiring $>B$ tokens of unbroken reasoning lose when forced into isolated $B$-token branches.
3. **Reload-heavy small corpora & retrieval routing:** When a small corpus fits flatly in VRAM and every query forces a cache miss (Code Recall: 41,635 vs. 17,253 prefill tokens), folding costs +55.4% wall time; across million-token virtual trajectories, spill retrieval routing becomes the primary bottleneck (learned neural spill routing remains future work).
4. **MoE `Q8_0` routing sensitivity, `--fast` variance, and 9B end-to-end KL:** On 256-expert top-8 MoE, `Q8_0`'s 0.7%–0.9% $S_t$ perturbation can flip marginal router boundaries (`dense_127` $\text{step0\_kl}=2.59\times 10^{-3}$ despite 32/32 greedy; `--fast` 4-hop step-3 tie $\text{margin}_a=0.095$). Retain `FP32` when literal 0.0 drift is required. Wiring `Q8_0` directly into the 9B engine loop for end-to-end logit-KL evaluation remains future work.
5. **Fail-closed MTP (`blk.40`) exclusion:** `Q4MinskyStack` snapshots trunk layers 0–39 only and rejects `rt->mtp_ready != 0` (`LLB_MR_ERR_ARG`).
6. **Hardware, OS, and cloud capacity boundaries:** Full `Qwen4-35B-A3B` inference kernels require `sm_80+` (`cp.async`), restricting `sm_7.5` to the guarded snapshot kernels. Eureka's separate `engine_cpu` binary expects Fedora's `<openblas/cblas.h>` (`tools/clef3/head.c:3`) rather than Ubuntu's `<cblas.h>` (while Minsky C11 and `llb-serve` build cleanly with `-Werror` on Ubuntu GCC 13.3). Cloud H100 and G4 Blackwell tests were blocked by Colab HTTP 503 unavailability, so H100/Unified numbers remain explicitly **analytical**.

---

## 8. Conclusion and Broader Impact

The Minsky Register Runtime shows that classical call-stack scoping, exact CPU integer registers, and `DECJZ` zero-branch control resolve core inference walls in frontier hybrid Transformer–SSM agents with zero retraining. By uniting $O(1)$ RoPE suffix truncation, warp-batched `Q8_0` recurrent compression (3.51×–3.61× smaller and up to 2.25× faster than FP32 copy), and counter-guarded jump-forward decoding, a single GPU sustains 205.9 tok/s at 128K context (6.93× over flat), holds 584–4,096+ warm stateful agent trajectories resident across T4 through A100-80GB, eliminates AIME 2025 truncation deaths (60% → 0%, lifting accuracy +20.0 pp at $p=0.03125$), and exposes fail-closed stateful primitives over a production HTTP API—enabling straggler-free RLVR/GRPO rollouts, sub-millisecond backtracking search, and always-on hibernated agent fleets on commodity hardware.

---

## References

- Altera.AL, A. Ahn, N. Becker, S. Carroll, et al. (2024). *Project Sid: Many-agent simulations toward AI civilization.* arXiv preprint, October 2024.
- Y. Dong, C. F. Ruan, Y. Cai, R. Lai, Z. Xu, Y. Zhao, and T. Chen (2024). *XGrammar: Flexible and efficient structured generation engine for large language models.* arXiv preprint, 2024.
- W. Kwon, Z. Li, S. Zhuang, Y. Sheng, L. Zheng, C. H. Yu, J. E. Gonzalez, H. Zhang, and I. Stoica (2023). *Efficient memory management for large language model serving with PagedAttention.* SOSP 2023.
- C. Li, W. Xu, T. Zhang, J. Wang, Z. Zhou, and C. Xu (2026). *FlashStates: Unlocking flexible hybrid state management for agentic LLM inference.* Preprint, November 2026.
- M. L. Minsky (1967). *Computation: Finite and Infinite Machines.* Prentice-Hall, Englewood Cliffs, NJ.
- C. Packer, S. Wooders, K. Lin, V. Fang, S. G. Patil, I. Stoica, and J. E. Gonzalez (2023). *MemGPT: Towards LLMs as operating systems.* arXiv preprint, 2023.
- R. Pan, Z. Wang, Z. Jia, C. Karakus, L. Zancato, T. Dao, Y. Wang, and R. Netravali (2024). *Marconi: Prefix caching for the era of hybrid LLMs.* arXiv:2411.19379, November 2024.
- Z. Pan, L. Wang, X. Qiang, Y. Zhou, C. Chen, Z. Hu, Y. Guan, and Y. Ding (2026). *HiState: Hierarchical prefix cache management for hybrid LLM serving in agentic workloads.* arXiv:2610.41508, October 2026.
- J. S. Park, J. C. O'Brien, C. J. Cai, M. R. Morris, P. Liang, and M. S. Bernstein (2023). *Generative agents: Interactive simulacra of human behavior.* UIST 2023.
- J. Piao, Y. Yan, J. Zhang, N. Li, J. Yan, X. Lan, Z. Lu, Z. Zheng, J.-Y. Wang, D. Zhou, C. Gao, F. Xu, F. Zhang, K. Rong, J. Su, and Y. Li (2025). *AgentSociety: Large-scale simulation of LLM-driven generative agents advances understanding of human behaviors and society.* arXiv preprint, February 2025.
- J. Su, Y. Lu, S. Pan, A. Murtadha, B. Wen, and Y. Liu (2021). *RoFormer: Enhanced transformer with rotary position embedding.* arXiv preprint (Neurocomputing, 2024).
- B. T. Willard and R. Louf (2023). *Efficient guided generation for large language models (Outlines).* arXiv preprint, 2023.
- S. Yang, J. Kautz, and A. Hatamizadeh (2025). *Gated Delta Networks: Improving Mamba2 with delta rule.* ICLR 2025.
- L. Zheng, L. Yin, Z. Xie, C. Sun, J. Huang, C. H. Yu, S. Cao, C. Kozyrakis, I. Stoica, J. E. Gonzalez, C. Barrett, and Y. Sheng (2024). *SGLang: Efficient execution of structured language model programs.* NeurIPS 2024.

---

## Appendix A. Exact Snapshot Frame Byte Layouts Across All Five Models

| Model (Quant) | Layers (GDN/Attn) | KV B/tok (F16 / Q8) | FP32 Frame (B / MiB) | FP16 Frame (B / MiB) | Q8_0 Frame (B / MiB) | Ratio | $L_{\text{cross}}$ (F16) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3.5-4B (Q4_K_M) | 32 (24/8) | 32,768 / 17,408 | 53,477,376 (51.00) | 26,738,688 (25.50) | 14,942,208 (14.25) | 3.58× | 456 tok |
| Qwen3.5-9B (Q4_K_M) | 32 (24/8) | 32,768 / 17,408 | 53,477,376 (51.00) | 26,738,688 (25.50) | 14,942,208 (14.25) | 3.58× | 456 tok |
| Qwen3.5-27B (Q4_K_M) | 64 (48/16) | 65,536 / 34,816 | 158,859,264 (151.50) | 79,429,632 (75.75) | 44,040,192 (42.00) | 3.61× | 672 tok |
| Qwen3.5-35B (Q4_K_M) | 40 (30/10) | 20,480 / 10,880 | 66,846,720 (63.75) | 33,423,360 (31.88) | 18,677,760 (17.81) | 3.58× | 912 tok |
| Qwen4-35B (IQ4/IQ2) | 40 (30/10+1 PLE) | 26,880 / 17,280 | 67,376,128 (64.25) | 33,952,768 (32.38) | 19,207,168 (18.32) | 3.51× | 715 tok |

On `Qwen4-35B-A3B`, one `Q8_0` frame (19,207,168 B = 18.3174 MiB, 256-byte aligned per plane) comprises: 30 GDN $S^{(\ell)}_t$ matrices (557,056 B/layer × 30 = 16,711,680 B = 15.9375 MiB), 30 GDN conv histories in FP16 (65,536 B/layer × 30 = 1,966,080 B = 1.875 MiB), 1 PLE Layer-1 conv history in FP32 (524,288 B = 0.50 MiB), and 10 QSA partial indexer pool blocks in FP32 (5,120 B = 5 KiB). `HOST` tier reuses one 557,056 B (0.5312 MiB) VRAM staging buffer (2.0 MiB VMM page total across 64 pinned frames).

## Appendix B. Complete Verification, Sanitizer, and Forensic Audit Matrix

| Verification Gate | Verified Outcome | Raw Receipt |
|---|---|---|
| CPU Unit Tests (`test_minsky_reg.c`) | **3,203 / 3,203 PASS**: Clang ASan+UBSan (`-Wshadow -Wshorten-64-to-32 -Werror`), Clang UBSan+IntSan, GCC `-Werror`, Valgrind (206 allocs / 206 frees, 0 leaks) | `leg1_compress_receipt.json` |
| CPU Unit Tests (`test_minsky_jump.c`) | **1,200 / 1,200 PASS**: identical 4 toolchains + Valgrind (28 allocs / 28 frees, 0 leaks), transactional rollback & atomic escape guards | `d2_receipt.json` |
| CUDA `compute-sanitizer --tool memcheck` | **0 errors** across dense/sparse rollback, `q4_idx_score_topk`, D2 jump-forward, `FP16`/`Q8_0` pack/unpack, 9B probe, T4, L4, A100-40GB, A100-80GB | `d2`, `leg1`, `medium_9b`, `cloud_matrix/` |
| Live `/v1/minsky/*` HTTP (`T1–T9`) | **9/9 PASS** on RTX 3090 (`UD-IQ4_XS`, builder + QA re-run, 6.45–6.49 s) and A100-40GB (6.68 s); Clang ASan+UBSan `--mock` 0 leaks; 0 orphans | `leg3_http_receipt.json`, `a100_40gb_full.json` |
| AIME 2025 Forensic Re-Grading | **30/30** source-verified problems (`source_sha256: 0ce07eb0...`; `dataset_sha256: 9d3360ed5cde`), **194/194** transcripts re-graded (0 bugs), **30/30** `A2[0]==A1` canary over 1,720 HTTP calls, 0/18 A1 truncations penalized | `aime2025_receipt.json` |
| Code Recall Forensic Re-Grading | **24/24** transcripts re-graded (`json.loads`): 12/12 vs. 12/12, real C headers verified, `Q05` causality verified | `code_recall_receipt.json` |

## Appendix C. Reproducibility, Source Code Map, and Pre-Registration Hashes

- **Branch & Base:** `feat/minsky-register-runtime` (base commit `be9e4c920b04722d7753c90700281749b740594a`).
- **Core Runtime & Server:** `host/llb_minsky_reg.h`, `host/llb_minsky_jump.h`, `host/llb_minsky_sys1.h`, `tools/sys1dual/serve.c`, `host/llb_qwen4.h`, and `host/llb_qwen4.cuh`.
- **Tests & Evaluators:** `tests/test_minsky_reg.c`, `tests/test_minsky_jump.c`, `tests/test_minsky_http.py`, `tests/probe_qwen35_9b.py`, `tests/eval_aime2025.py`, and `tests/eval_code_recall.py`.
- **Pre-Registration SHA-256 Chain (`receipts/minsky-register/PREREG.sha256`, `sha256sum -c`: OK):**
  - Foundation (§1–§3): `eb0edd836d9b9abcd16493feb3a01dd3e8f916490c9dc8875b3e8ef59fca6502`
  - Amendment 1 (§1–§5): `c12ac8ceab04d3da516f1017097d05c2bdc8b103ba2d6194a013129150649721`
  - Amendment 2 (§6–§8): `1e62ad0c890acb9ffc5dc7ef1d17cfc7b92b18cbe6ef24bf57f19a96eb9532aa`
