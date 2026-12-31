# The Omen Runtime

**Unified Minsky Register Memory + Omega V2.2 Parallel & Crash-Proof Transactional Execution inside `eureka-engine`**

- **Author:** Femi Adeniran (`phenomenon0`) · OmenWorks
- **Research Papers, Benchmarks & Frozen Receipts:** [`phenomenon0/minsky-register-research`](https://github.com/phenomenon0/minsky-register-research) (`README.md`, `omega/README.md`, `omega/receipts/c7-code/full-24task-v22/REPORT.md`)

---

## Plain-English Overview

**The Omen Runtime** unites two complementary C11/CUDA runtime subsystems for running unmodified open-weight models (`Gemma-4 26B-A4B`, `Qwen4-35B-A3B`, `Qwen3.5`) on consumer and datacenter GPUs with zero retraining:

1. **Minsky Register Layer ([`docs/MINSKY_REGISTER_RUNTIME.md`](MINSKY_REGISTER_RUNTIME.md)):**
   - Call-stack `PUSH`/`POP` rollback clears dead-end scratchpads and bloated file reads from GPU VRAM in microseconds (`47×` less resting KV on multi-file codebase recall; `0/79` truncations and `+20.0 pp` on AIME 2025).
   - Compact paged/`Q8_0` warm hibernation parks **`420` lossless / `781` Q8 warm branches** (`Gemma-4 26B`) or **`1,093` warm branches** (`Qwen3.5`) on a single 24 GiB RTX 3090 (`2,993–4,096+` on A100-80GB) with sub-millisecond wake latency (`0.20–0.31 ms`).
2. **Omega Execution Layer ([`docs/MINSKY_OMEGA_V22.md`](MINSKY_OMEGA_V22.md)):**
   - **Unbounded `O(B × W)` Per-Lane Circular SWA Rings (`host/llb_gemma4_mtp.cuh`, `host/llb_gemma4_suffix_batch.h`):** Runs `4` parallel branches at **`187.5 tok/s`** in fixed **`800 MiB`** SWA memory (solving the `6.25 GiB` shared-ring OOM wall for long edits) with **`0` CUDA graph resets**.
   - **512-Step Resumable Streaming & Loop Retirement (`tests/gemma4_minsky_session.c`):** Streams long batches in `512`-token checkpoints (`GENERATE_BATCH` / `CONTINUE_BATCH`), promotes verified winners immediately while sibling lanes remain active (`32/32` bit-exact continuation parity), and automatically retires lanes trapped in infinite repetition loops.
   - **Crash-Proof Deadline-Aware 6-Seal 2PC (`host/llb_omega_tx.h`, `host/llb_oecp2.h`):** Binds multi-file workspace commits (`LlbWorldStm`), `232 B` cryptographic `OECP-2` evidence witnesses, and GPU KV promotion into one atomic transaction (`335/335` kill-signal crash tests, `296/296` ASan/UBSan/LSan tests, `4/4` NVIDIA `compute-sanitizer` tools clean, `46/46` live CAS-verified commits across `144` RTX 3090 coding trials).

---

## Core Headers & Verification Suites

| Layer | Headers & Harnesses | Verified Checks |
|---|---|---|
| **Minsky Register & Jump-Forward** | `host/llb_minsky_reg.h`, `host/llb_minsky_jump.h`, `host/llb_minsky_sys1.h`, `host/llb_gemma4_paged.h` | `tests/test_minsky_reg.c`, `tests/test_minsky_jump.c` (`Clang` ASan/UBSan + `GCC -Werror`) |
| **Omega Parallel Suffix & Unbounded SWA** | `host/llb_gemma4_suffix_batch.h`, `host/llb_gemma4_mtp.cuh`, `host/llb_kv_view.h`, `host/llb_minsky_omega.h` | `tests/test_v21_unb_kernels.cu` (`4/4` CUDA sanitizers clean, `48/48` FP64 oracle), `tests/test_minsky_omega_umbrella.c` (`62/62`) |
| **Omega Transactional 2PC & Witnesses** | `host/llb_omega_tx.h`, `host/llb_oecp2.h`, `host/llb_continuation.h`, `tests/gemma4_minsky_session.c` | `tests/test_omega_tx_e2e.c` (`335/335` Btrfs `SIGKILL` + deadline recovery, `296/296` ASan/UBSan/LSan, Valgrind `0` leaks) |

## SUMMARY

**The Omen Runtime** is now unified on `main`, combining the Minsky Register memory/hibernation layer with the certified Omega V2.2 parallel branching, 512-step resumable streaming, loop-retirement, and crash-proof 6-seal 2PC execution layer.
