# Minsky-Omega V2.2 Engine — Unbounded Per-Lane SWA, 512-Step Resumable Streaming, and Deadline-Aware 2PC

- **Branch:** `feat/minsky-omega-v2-unified` (certified C11/CUDA runtime code @ `2b579a3`; base `feat/gemma4-26b-minsky` untouched @ `cafba10`)
- **Benchmark & Receipt Archive:** `phenomenon0/minsky-register-research` → branch `feat/minsky-omega-autoresearch` (`omega/README.md` and `omega/receipts/c7-code/full-24task-v22/REPORT.md`)

---

## Plain-English Overview

Standard local LLM servers hit three hard walls when running parallel coding agents on a single 24 GiB GPU:

1. **Memory wall on long parallel branches:** Storing `B` long branches inside one shared sliding-window ring quickly blows past VRAM (`~6.25 GiB` at `B = 4, D = 4,096`), causing out-of-memory crashes.
2. **Straggler & loop stalls:** Generating a full `3,072`-token batch in one monolithic call forces a fast winning branch to wait for slow or endlessly looping siblings before tests can run or the batch can stop.
3. **Unsafe workspace commits:** Promoting a branch's KV cache without crash-safe, deadline-checked filesystem sealing risks corrupted repositories or late writes sneaking past wall-clock budgets.

**Minsky-Omega V2.2** removes all three bottlenecks directly in C11 and CUDA while keeping exact bit-for-bit decode parity and zero CUDA graph resets:

- **Unbounded `O(B × W)` Per-Lane Circular SWA Rings (`V2.1` → `V2.2`):** Gives each branch its own fixed-size circular sliding-window ring (`800 MiB` total at `B_max = 4` regardless of output length `D`), eliminating VRAM blowups for arbitrary edit horizons (`D = 3,072`, `4,096`, and beyond).
- **512-Step Resumable `GENERATE_BATCH` / `CONTINUE_BATCH` Streaming (`V2.2`):** Yields clean JSON checkpoints every `chunk_steps` tokens (default `512`), validates strict monotonic cursor/token accounting, supports instant zero-copy `ABORT_BATCH`, and allows early `PROMOTE_LANE` of a verified completed branch while sibling lanes are still active.
- **Deterministic Loop-Retirement Brake (`V2.2`):** Detects stuck branches (`6` consecutive non-blank protocol-marker lines or `4 × 32`-token exact cycle) and retires them immediately without disturbing healthy sibling lanes.
- **Deadline-Aware 6-Seal 2PC (`host/llb_omega_tx.h`, `V2.2`):** Adds `llb_omega_tx_publish_with_deadline()` with monotonic timestamps (`publish_mono_ns`, `dir_fsync_mono_ns`, `committed_after_deadline`), zero inode mutation on pre-apply deadline expiry, centralized cleanup of temporary commit files, and `PROMOTE_LANE` verification of `1,360 B` `OMCM0002` artifacts plus `232 B` `OECP-2` witnesses.

---

## Key Engine Files

| File | Responsibility |
|---|---|
| `host/llb_omega_tx.h` | 6-seal crash-safe `LlbOmegaTx` + `LlbWorldStm` 2PC coordinator, `16k`/`64k` heap token tapes, `llb_omega_tx_publish_with_deadline()`, CAS redo manifests (`OMRD0001`), and fault-injection hooks |
| `host/llb_oecp2.h` | `232 B` authenticated `OECP-2` evidence witnesses and domain-separated SHA-256 content IDs (`LLB-OECP2-CID-v1`) |
| `tests/gemma4_minsky_session.c` | Multi-lane `G4SuffixBatch` RPC server (`--unbounded-swa`, `--fold`, `--transactional`), `ActiveBatchState`, `CONTINUE_BATCH`, `loop_retire`, early-exit transactional `PROMOTE_LANE`, and `--cpu-self-test` |
| `tests/test_omega_tx_e2e.c` | 22-boundary Btrfs `SIGKILL` crash-recovery suite + Suite 6A–E deadline-publish verification (`335/335` release, `296/296` ASan/UBSan/LSan) |
| `tests/test_v21_unb_kernels.cu` | Standalone `< 180 MiB` RAM CUDA kernel harness for all 4 NVIDIA `compute-sanitizer` tools + FP64 oracle |

---

## Verified Build, Sanitizer & RTX 3090 Silicon Receipts (`2b579a3`)

- **Strict Dual-Compiler Build (`Clang-21` & `GCC-15`, `-O2 -std=c11 -Wall -Wextra -Werror -Wframe-larger-than=16384 -ffp-contract=off`):** `0` warnings; certified `session_v22_unified` SHA-256 `d72b786d4351b293b6b53081dd06e6471f173ec3494fceb61007b90eeafbdefc`.
- **Host Crash-Recovery & Memory Safety:**
  - `test_omega_tx_e2e` (release, 22-boundary `SIGKILL` + Suite 6A–E deadline checks): **`335/335 PASS`**
  - `test_omega_tx_e2e` (`Clang-21 -fsanitize=address,undefined`, `detect_leaks=1`): **`296/296 PASS`**
  - `valgrind --leak-check=full`: **`0` errors, `0 B` lost**
  - `test_minsky_omega_umbrella`: **`62/62 PASS`**
- **CUDA Sanitizer & Numerical Oracle (`test_v21_unb_kernels.cu`):**
  - `compute-sanitizer --tool memcheck`, `initcheck`, `synccheck`, `racecheck`: **4/4 clean (`0` errors, `0` warnings, `0` hazards)**
  - FP64 oracle: **`48/48 PASS`** (`max_fp64_abs_diff = 7.450581e-09`)
- **Live RTX 3090 Silicon Certification (`Gemma-4 26B-A4B-it-UD-Q4_K_XL.gguf`, `--ctx 24576 --unbounded-swa 4 --fold`):**
  - Split 512-step `CONTINUE_BATCH` vs uninterrupted across SWA wrap (`D = 1,040 > W = 1,024`) at `B = 4`, `B = 2`, and `B = 1`: **100% lane-ID & `32/32` continuation bit-exact**, **`0` CUDA graph resets**.
  - Early-exit `PROMOTE_LANE` while siblings remain active (both normal and `--transactional` with real `1,360 B` `OMCM0002` commit, `1.35 ms` fsync): **`32/32` bit-exact continuation parity**, **`0` graph resets**.
  - Non-arena sustained throughput (`root_pos = 1,583`, 3 × 512 bursts): **`B = 1: 96.86 tok/s`** (`5.286 s`), **`B = 2: 133.14 tok/s`** (`7.691 s`), **`B = 4: 187.48 tok/s`** (`10.924 s`).
  - Downstream endurance proof: **144 live 24-task C7-CODE trials (`4h 06m 45s`)** with `0` crashes, `0` meter mismatches, `0` late commits, and `46/46` end-to-end CAS-verified cryptographic commits.

---

## Quick Verification Commands (Scratch Build in `/var/tmp`)

```bash
mkdir -p /var/tmp/minsky-omega-verify

# 1. Host 2PC crash-recovery + Suite 6A-E deadline-publish tests (zero GPU required)
clang -O2 -std=c11 -Wall -Wextra -Werror -Wframe-larger-than=16384 -ffp-contract=off \
  -Ihost tests/test_omega_tx_e2e.c -lpthread -lm -o /var/tmp/minsky-omega-verify/test_omega_tx_e2e
/var/tmp/minsky-omega-verify/test_omega_tx_e2e --tmp-root /var/tmp/minsky-omega-verify

# 2. ASan + UBSan + LSan host check (zero GPU required)
clang -O1 -g -std=c11 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all \
  -Ihost tests/test_omega_tx_e2e.c -lpthread -lm -o /var/tmp/minsky-omega-verify/test_omega_tx_e2e_asan
ASAN_OPTIONS=detect_leaks=1 /var/tmp/minsky-omega-verify/test_omega_tx_e2e_asan --tmp-root /var/tmp/minsky-omega-verify --no-fork
```

## SUMMARY

`feat/minsky-omega-v2-unified` implements and certifies the complete Minsky-Omega V2.2 C11/CUDA runtime (`O(B × W)` per-lane circular SWA rings, 512-step resumable `CONTINUE_BATCH`, deterministic loop retirement, early-exit transactional `PROMOTE_LANE`, and deadline-aware 6-seal `LlbOmegaTx` 2PC) with `0` compiler warnings, `335/335` crash-recovery tests, `296/296` sanitizer tests, `4/4` NVIDIA `compute-sanitizer` tools clean, `0` CUDA graph resets, and `32/32` transactional early-promote parity on RTX 3090.
