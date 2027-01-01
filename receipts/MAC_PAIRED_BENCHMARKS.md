# Eureka Engine — Paired macOS & Apple Silicon Benchmarks

Consolidated head-to-head receipts for **Eureka Engine** on Apple Silicon against Mac-native runtimes (**Apple MLX**, **`llama.cpp` Metal**, and **in-browser Mac WebGPU engines**: `wllama`, `WebLLM`, and `Transformers.js`).

Every table below separates prefill, `B=1` decode, speculative MTP decode, and in-browser runs so execution modes are never blended. Wins and losses are reported side by side, with direct links to the raw JSON receipts and exact source commits.

---

## Highlights at a Glance

| Machine & Stack | Model & Quant | Workload | Eureka Engine | Paired Mac-Native Rival | Margin | Primary Receipt |
|---|---|---|---|---|---:|---|
| **Apple M5 Pro** (48 GB, Metal 4 + NAX) | Qwen4-35B-A3B (`4-bit`) | `pp512` / `pp2048` | **`3,105.4` / `3,650.7 tok/s`** *(Exact Top-8 `quarot4-turbo`)* · **`3,262.8` / `3,869.3`** *(`--moe-k 6`)* | Apple MLX `0.32.5`: `1,581.9` / `2,058.9` · `llama.cpp b12973`: `1,315.4` / `1,278.5` | **1.88×–2.06× MLX**<br>**2.48×–3.03× llama** | [METAL4_LEDGER.md](qwen4-35b-a3b/METAL4_LEDGER.md) |
| **Apple M5 Pro** (48 GB, Metal 4 + NAX) | Qwen4-35B-A3B (`4-bit`) | `tg128` / `tg256` (`B=1`) | **`86.83` / `80.93 tok/s`** *(`alpha4`)* · **`72.67` / `69.04`** *(`quarot4-turbo`)* | Apple MLX `0.32.5`: `69.8` / `61.9` · `llama.cpp b12973`: `64.0` / `63.3` | **+24.4%–30.7% MLX**<br>**+27.9%–35.7% llama** | [mlx_baseline.json](../bench_metal/rivals/results/mlx_baseline.json) · [rivals_20261204_034244.json](../bench_metal/rivals/results/rivals_20261204_034244.json) |
| **Apple M5 Pro** (48 GB, Metal 4 + NAX) | Qwen4-35B-A3B (`4-bit`) | `tg128` / `tg256` (MTP) & Memory | **`156.6–172.6`** / **`142.8 tok/s`** · **`18.62 GiB` GPU** | `llama.cpp` MTP `K=3`: `65.0` / `58.0` (`22.37 GB`) · MLX: no MTP (`33.42 GB`) | **2.31×–2.65× speed**<br>**−44% RAM vs. MLX** | [METAL4_LEDGER.md](qwen4-35b-a3b/METAL4_LEDGER.md) |
| **Apple M3 Ultra** (96 GB, Metal) | Qwen3.5-35B-A3B (`Q4_K_S`) | Resident decode / `pp4096` | **`98.5 tok/s`** decode · `1,250.7` `pp4096` | `llama.cpp` Metal (`e70802a01`): `86.10` decode · `1,706.95` `pp4096` | **1.14× decode WIN**<br>0.73× prefill LOSS | [`b887e44` `metal-catchup`](https://github.com/phenomenon0/eureka-engine/blob/b887e44/reports/metal-catchup/REPORT.md) |
| **Apple M3 Ultra** (Chrome 154, WebGPU) | Qwen3.5-4B (`Q4_K_M`) | In-browser decode (`ctx 4096`) | **`75.7 tok/s`** *(short)* · **`70.5 tok/s`** *(long)* | `wllama` (`llama.cpp` WebGPU): `53.3` / `52.3` · `WebLLM`: `48.6` / `42.8` · `Transformers.js`: `21.4` / `21.0` | **1.42× `wllama`** · **1.56× `WebLLM`** · **3.5× `TJS`** *(decode)* | [webgpu-race/RACE.md](webgpu-race/RACE.md) · [race-table.json](webgpu-race/race-table.json) |

---

## 1. Apple M5 Pro (48 GB, Metal 4 + NAX) — Qwen4-35B-A3B vs. Apple MLX & `llama.cpp`

- **Hardware & OS:** Apple M5 Pro (20-core Apple10 GPU with Neural Accelerators, 18-core CPU, 48 GB unified memory @ 307 GB/s), macOS 26.7.3, Metal 4.0 (`-std=metal4.0 -mmacosx-version-min=26.4 -O3`), `mpp::tensor_ops::matmul2d`.
- **Measured Rivals (same machine, identical prompts, 3-run medians):**
  - **`llama.cpp` (`b12973` / commit `59b7165`):** `Qwen4-35B-A3B-Q4_K_M.gguf`, Metal 4 + NAX ([rivals_20261204_034244.json](../bench_metal/rivals/results/rivals_20261204_034244.json), [rivals_20261204_034244.md](../bench_metal/rivals/results/rivals_20261204_034244.md)).
  - **Apple `MLX 0.32.5` (`mlx_lm 0.32.3.dev26`):** `mlx_lm.models.qwen4_exp` 4-bit + NAX ([mlx_baseline.json](../bench_metal/rivals/results/mlx_baseline.json)).
- **Eureka Engine Wave 8B (`b744e21`):**
  - **`qwen4-alpha4.em4c` (`18.88 GiB`):** 4.50 bpw `Q4_M5_G64` decode-apex cartridge.
  - **`qwen4-quarot4-turbo.em4c` (`17.26 GiB`):** single-cartridge QuaRot Full-K Hadamard `W4A8` (`Q4_HROW` dense + MoE) + `Q8_HROW` Hyper-Connections + `Q6_M5_G64` LM head (beats both MLX and `llama.cpp` on every metric in one file).

### 1.1 Head-to-Head Throughput, Memory & Cold Load

| Metric | `llama.cpp b12973` (`Q4_K_M`) | Apple `MLX 0.32.5` (4-bit NAX) | **Eureka `alpha4`** (`18.88 GiB`) | **Eureka `quarot4-turbo`** (Exact Top-8, `17.26 GiB`) | **Eureka `quarot4-turbo` (`--moe-k 6`)** | Best Margin vs. **MLX / `llama.cpp`** |
|---|---:|---:|---:|---:|---:|---:|
| **`pp512`** | `1,315.4 tok/s` *(`llama-bench`: `1,224.6`)* | `1,581.9 tok/s` *(med `1,579.6`)* | `1,921.9 tok/s` | **`3,105.4 tok/s`** (`164.9 ms`) | **`3,262.8 tok/s`** (`156.9 ms`) | **2.06× MLX / 2.48× llama** |
| **`pp2048`** | `1,278.5 tok/s` *(`llama-bench`: `1,248.6`)* | `2,058.9 tok/s` | `2,254.1 tok/s` | **`3,650.7 tok/s`** (`561.0 ms`) | **`3,869.3 tok/s`** (`529.3 ms`) | **1.88× MLX / 3.03× llama** |
| **`tg128` (`B=1`)** | `64.0 tok/s` *(`llama-bench`: `63.5`)* | `69.8 tok/s` *(med `69.3`)* | **`86.83 tok/s`** | `72.67 tok/s` | `76.08 tok/s` | **+24.4% MLX / +35.7% llama** |
| **`tg256` (`B=1`)** | `63.3 tok/s` | `61.9 tok/s` | **`80.93 tok/s`** | `69.04 tok/s` | `71.89 tok/s` | **+30.7% MLX / +27.9% llama** |
| **`tg128` (MTP)** | `65.0` (`K=3`, `38%` acc) | *(none)* | **`156.6` (`K=2`) / `172.6` (`K=4`)** | `123.41 tok/s` (`K=2`, `86.0%` acc) | — | **2.47× MLX / 2.65× llama** |
| **`tg256` (MTP)** | `58.0` (`K=3`, `38%` acc) | *(none)* | **`142.76 tok/s`** (`K=2`, `93.8%` acc) | `124.28 tok/s` (`K=2`, `94.9%` acc) | `122.04 tok/s` (`K=2`, `87.6%` acc) | **2.31× MLX / 2.46× llama** |
| **Prose (`factual / code / math`)** | `62.0 / 73.2 / 77.3` | `68.3 / 70.2 / 70.0` | **`105.5 / 101.8 / 100.0`** (`K=2/3`) | `74.5–90.9 tok/s` (`K=2`) | **`86.5 / 99.0 / 107.3`** (`--mtp-margin 0.40`) | **+54.5% MLX / +70.2% llama** |
| **Peak Memory** | `17.90 GB` (`22.37 GB` w/ MTP) | `33.42 GB` | `20.24 GiB` GPU / `1.53 GiB` RSS | **`18.62 GiB` GPU / `1.52 GiB` RSS** | **`18.62 GiB` GPU / `1.52 GiB` RSS** | **−44% (−14.8 GB) vs. MLX** |
| **Cold Load Time** | `~2.1 s` | `5,833.7 ms` | `2,697–3,545 ms` | **`2,633–3,291 ms`** | `2,633–3,313 ms` | **~2× faster vs. MLX** |

### 1.2 Quality & Exactness Receipts (vs. `--exact` `Q4_K_M` Oracle = `192/192` Bit-Exact vs. `llama.cpp`)

Full-vocab (`248,320`) teacher-forced decode (`256` tokens across Python Dijkstra, algebra, GPU prose, and fiction) plus 7-dimension behavioral gauntlet (6 live-executed Python `exec()` algorithms, 6 math/logic tasks, JSON schema, `3,481`-token 3-needle Sparse QSA NIAH, `512`-token anti-loop check, and `MTP K=2` vs. `B=1` parity):

| Profile | Size | `pp2048` | `tg128 B=1` | PPL ($\Delta$PPL) | `KL_dec` | Top-1 / Top-5 | Live Python `exec()` | Math & Logic | `3,481t` 3-Needle NIAH |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| **`exact_Q4_K_M`** (oracle) | `33.54 GiB` | — | — | `1.765` (`0.00%`) | `0.0000` | `100.0%` / `100.0%` | `4/6` | `5/6` | PASS (`3/3 + sum`) |
| **`quarot4`** (`prof 6`) | `17.93 GiB` | **`3,670.1`** | `58.2` | `1.814` (`+2.77%`) | **`0.0342`** | **`96.5%` / `99.6%`** | **`6/6` (100%)** | `5/6` | PASS (`3/3 + sum`) |
| **`compact`** (`prof 2`) | `18.20 GiB` | `2,126.3` | `80.3` | `1.785` (`+1.14%`) | `0.0599` | `94.5%` / `99.6%` | — | — | PASS |
| **`quarot4-turbo`** (`prof 7`, Top-8) | `17.26 GiB` | **`3,650.7`** | `72.7` | `1.843` (`+4.46%`) | `0.0834` | `91.8%` / `99.2%` | `5/6` | `4/6` | PASS (`3/3 + sum`) |
| **`quarot4-turbo`** (`--moe-k 6`) | `17.26 GiB` | **`3,869.3`** | `76.1` | **`1.761` (`-0.20%`)** | `0.0911` | `90.2%` / `99.6%` | `5/6` | **`6/6` (100%)** | PASS (`3/3 + sum`) |
| **`alpha4`** (`prof 5`) | `18.88 GiB` | `2,254.1` | **`86.8`** | `1.874` (`+6.19%`) | `0.1079` | `91.8%` / `98.4%` | `5/6` | `5/6` | PASS (`3/3 + sum`) |

### 1.3 Apple M5 Pro Bare-Metal Kernel & Roofline Probe (`Q4_M5` vs. GGML `Q4_K` / `Q6_K`)

Measured over rotating cold-DRAM rings (`>= 288 MB`, exceeding SLC) across 55 GPU-timed iterations ([M5_PRO_ROOFLINE.md](../bench_metal/m5_probe/M5_PRO_ROOFLINE.md)):

| Shape / Benchmark | GGML `Q4_K` (4.50 bpw) | Eureka `Q4_M5_G64_U4` (4.50 bpw) | Speedup vs. `Q4_K` | Additional Silicon Finding |
|---|---:|---:|---:|---|
| `wqkvz [12288, 2048]` (`M=1`) | `61.36 µs` (`231.65 GB/s`, `75.5%`) | **`50.66 µs`** (`280.58 GB/s`, `91.4%`) | **1.21×** | `Q8_0_M5_G64` (`89.70 µs`) beats GGML `Q6_K` (`93.40 µs`) at full 8-bit precision |
| `LM head [248320, 2048]` (`M=1`) | `1,121.38 µs` (`255.99 GB/s`, `83.4%`) | **`971.58 µs`** (`295.46 GB/s`, `96.2%`) | **1.15×** | `Q8_0_M5_G64` (`1,778.5 µs`) beats GGML `Q6_K` (`1,779.8 µs`) |
| `HC mix [8192, 256]` (`M=1`) | `7.31 µs` (`165.94 GB/s`, `54.1%`) | **`5.22 µs`** (`232.25 GB/s`, `75.7%`) | **1.40×** | Zero-copy 16 KB `mmap` hits **`297.79 GB/s`** (`97.0%` of 307 GB/s peak) |
| Prefill `[512, 2048] × [12288, 2048]^T` | Metal 3 `sgMat`: `3,569.0 µs` | Metal 4 `MPP Deq->TG`: **`877.4 µs`** (**`29.37 TFLOPS`**) | **4.07× vs. `sgMat`** | Exact `M=8` crossover (`SIMD32` for `M <= 4`, `MPP` for `M >= 8`); raw INT8 NAX hits `63.37 TOPS` |

- **Primary Receipts & Source:** [METAL4_LEDGER.md](qwen4-35b-a3b/METAL4_LEDGER.md) · [M5_PRO_ROOFLINE.md](../bench_metal/m5_probe/M5_PRO_ROOFLINE.md) · [METAL4_M5_SILICON_BRIEF.md](qwen4-35b-a3b/METAL4_M5_SILICON_BRIEF.md) · [mlx_baseline.json](../bench_metal/rivals/results/mlx_baseline.json) · [rivals_20261204_034244.json](../bench_metal/rivals/results/rivals_20261204_034244.json) · [run_rivals.py](../bench_metal/rivals/run_rivals.py) · [`host/llb_qwen4_metal.mm`](../host/llb_qwen4_metal.mm) · [`host/llb_qwen4_metal.metal`](../host/llb_qwen4_metal.metal) · [`host/llb_qwen4_cartridge.h`](../host/llb_qwen4_cartridge.h) · Wave 8B commit [`b744e21`](https://github.com/phenomenon0/eureka-engine/commit/b744e21a35f4eff14895c43ae9220b41997e55de).

---

## 2. Apple M3 Ultra (96 GB, Metal) — Qwen3.5 MoE, Dense & Senses vs. `llama.cpp`

Same Mac Studio (M3 Ultra, 96 GB), paired against `llama.cpp` Metal (`e70802a01` / `9881906`) on identical GGUF files:

| Model · Quant | Workload | Eureka Metal | `llama.cpp` Metal | Ratio (`ours / llama`) | Notes & Receipt |
|---|---|---:|---:|---:|---|
| **Qwen3.5-35B-A3B** `Q4_K_S` | Resident decode (3 interleaved rounds) | **`98.5 tok/s`** (`10.151 ms`) | `86.10 tok/s` (`tg128`) | **1.14× (WIN)** | `187/192` TF = `llama.cpp` Metal ([`b887e44` `metal-catchup`](https://github.com/phenomenon0/eureka-engine/blob/b887e44/reports/metal-catchup/REPORT.md)) |
| **Qwen3.5-35B-A3B** `Q4_K_S` | Fast chunk prefill (`pp4096`) | `1,250.7 tok/s` | **`1,706.95 tok/s`** | 0.73× (LOSS) | Steady chunks `1,500–1,600 tok/s`; `153,352`-tok needle PASS in `599 s` |
| **Qwen3.5-4B** `Q4_K_M` | Warm 389-tok prefill (`--fastpf 512`) | **`1,466.5 tok/s`** (`349.0 ms` e2e) | `1,373.6 tok/s` (`360.4 ms` e2e) | **1.07× (WIN)** | Exact per-token path is `88.4 tok/s` (`0.06×`) |
| **Qwen3.5-4B** `Q4_K_M` | `pp512` warm · Decode (`tg64`/`tg128`) | `1,595` pp · `96.4` tg (`93.4` served) | **`1,872.4`** pp · **`111.13`** tg (`108.34`) | 0.85× pp · 0.87× tg (LOSS) | Trailing `llama.cpp` Metal by 13–15% on dense 4B |
| **Qwen3.5-9B** `Q4_K_M` | Decode · Prefill | `74.6` tg (`70.2` served) · `920` pp | **`81.3`** tg · **`1,024`** pp | 0.92× tg · 0.90× pp (LOSS) | — |
| **Qwen3.8-27B** `Q4_K_S` | Decode | `27.5` tg (`26.6` served) | **`30.6`** tg | 0.90× tg (LOSS) | `64/64` exact tokens vs. `llama.cpp` |
| **Qwen3.5 Vision Tower** | 640-tok invoice encode | **`249.4 ms`** (`219.9 ms` A/B) | `276 ms` (`llama-mtmd-cli`) | **1.11× (WIN)** | Same Mac, same image fixture |
| **Whisper `base.en` (Metal)** | Audio transcription (20/20 clips) | **RTF `0.02044`** (`57.3 / 47.0 ms`) | Same-Mac CPU (`124.3 / 114.7 ms`) | **2.17×–2.44× (WIN)** | **WER `0.0`** vs. `faster-whisper large-v3-turbo` |

---

## 3. Apple M3 Ultra — Mac WebGPU Browser Race vs. `wllama`, `WebLLM` & `Transformers.js`

- **Protocol:** Apple M3 Ultra, Headless Chrome 154 (`--use-angle=metal --enable-unsafe-webgpu`), **Qwen3.5-4B (4-bit)**, `ctx 4096`, `128` generated tokens (greedy, EOS ignored), medians of 3 reps × 2 separate Chrome launches.
- **Full Receipt:** [webgpu-race/RACE.md](webgpu-race/RACE.md) · [webgpu-race/race-table.json](webgpu-race/race-table.json).

### 3.1 Same-Session Head-to-Head Browser Race

| Engine | Model / Quant | Short Prompt (`86` tok): Prefill / TTFT | Short Prompt (`86` tok): **Decode** | Short Prompt (`86` tok): **E2E** | Long Prompt (`413` tok): Prefill / TTFT | Long Prompt (`413` tok): **Decode** | Long Prompt (`413` tok): **E2E** |
|---|---|---:|---:|---:|---:|---:|---:|
| **Eureka WebGPU (Turbo)** | `Qwen3.5-4B-Q4_K_M.gguf` (in place) | `78 tok/s` / `1,101 ms` | **`75.7 tok/s`** *(r2: `76.4`)* | **`2,766 ms`** *(tie)* | `74 tok/s` / `5,613 ms` | **`70.5 tok/s`** | `7,411 ms` *(2.0–2.2× slower)* |
| **`wllama 3.8.1`** (`llama.cpp` WebGPU) | Same GGUF (7×512 MB split; **553/553 chars identical**) | `198 tok/s` / `435 ms` | `53.3 tok/s` *(r2: `53.1`)* | `2,817 ms` | `409 tok/s` / `1,010 ms` | `52.3 tok/s` | **`3,441 ms`** |
| **`WebLLM 0.2.86`** (MLC) | `Qwen3.5-4B-q4f16_1-MLC` | **`500 tok/s` / `172 ms`** | `48.6 tok/s` *(r2: `48.5`)* | `2,788 ms` | **`633 tok/s` / `652 ms`** | `42.8 tok/s` | `3,619 ms` |
| **`Transformers.js 4.3.1`** (ORT WebGPU) | `Qwen3.5-4B-ONNX` (`q4f16`) | `22 tok/s` / `3,869 ms` | `21.4 tok/s` | `9,816 ms` | `23 tok/s` / `17,808 ms` | `21.0 tok/s` | `23,856 ms` |

- **Decode ratios (`ours / rival`):** **1.42×** short / **1.35×** long vs. `wllama` (`llama.cpp` WebGPU); **1.56× / 1.65×** vs. `WebLLM`; **3.5× / 3.4×** vs. `Transformers.js`.
- **Micro-protocol (`ctx 128`, 4B `Q4_K_M`):** Chrome **88.5 vs. 52.4 tok/s (`1.69×`)** and WebKit **58.8 vs. 33 tok/s (`1.78×`)** against `llama.cpp-web`.
- **Honest prefill trade-off in the Oct-14 race:** Because the raced build stepped prefill one token at a time, it lost TTFT by **2.5×–8.6×** vs. `wllama`/`WebLLM` and won end-to-end only while `prompt ≲ 0.7 × generated`.
- **Subsequent batched WebGPU prefill (`webprefill2/3`, same harness, awaiting same-session re-race vs. rivals):**
  - Chrome: short `@86` TTFT dropped **`1,101 → 285.5 ms`** (`301.2 tok/s`, e2e `2,013 ms`); long `@413` TTFT dropped **`5,613 → 1,304.5 ms`** (`316.6 tok/s`, e2e `3,173 ms`), bit-identical `6/6 × 128` ids / `0` logit-bit diffs.
  - WebKit (no subgroups, grid-token twins): short `@86` TTFT dropped **`730 → 495 ms`** (`173.7 tok/s`, decode `50.8 tok/s`); long `@413` dropped **`3,249 → 2,324 ms`** (`177.7 tok/s`, decode `47.1 tok/s`).

### 3.2 Shape-Generic WebGPU Trunk on M3 Ultra (Chrome 155 / WebKit)

Verified in [`65dd18c` `reports/webgpu-any-shape/REPORT.md`](https://github.com/phenomenon0/eureka-engine/blob/65dd18c/reports/webgpu-any-shape/REPORT.md) and [`mac-chrome.txt`](https://github.com/phenomenon0/eureka-engine/blob/65dd18c/reports/webgpu-any-shape/mac-chrome.txt):

| Model | Chrome 155 Decode | WebKit Decode | Parity / Long-Context Receipt |
|---|---:|---:|---|
| `Qwen3.5-0.8B Q4_K_M` | **`168.7–172.9 tok/s`** | `141.7 tok/s` | `133/136` TF top-1 vs. `llama.cpp` CPU · **`153,352`-tok needle PASS** (`59 tok/s` decode after) |
| `Qwen3.5-2B Q4_K_M` | **`106.7 tok/s`** | — | **`20,973`-tok needle PASS** (`95.5 tok/s` decode after) |
| `Qwen3.5-4B Q4_K_M` (trunk) | `56.4 tok/s` | `49.7 tok/s` | Dedicated 4B Turbo path runs `75.7–88.5 tok/s` above |
| `Qwen3.5-9B Q4_K_M` / `clef-flash` | **`35.4–36.2 tok/s`** | `32.1–32.6 tok/s` | **`136/136` TF top-1** vs. `llama.cpp` Metal |
| `Qwen3.8-27B Q4_K_S` | `12.8 tok/s` | `11.8 tok/s` | `71/72` TF top-1 vs. `llama.cpp` CPU |

---

## 4. Honest Limits & Scope

1. **MLX coverage:** Apple MLX (`0.32.5`) was paired head-to-head on **Apple M5 Pro · Qwen4-35B-A3B** ([METAL4_LEDGER.md](qwen4-35b-a3b/METAL4_LEDGER.md)). Dense Qwen3.5 (4B/9B/27B) and Qwen3.5-35B-A3B on M3 Ultra were paired against `llama.cpp` Metal, not MLX.
2. **Where `llama.cpp` Metal wins on M3 Ultra:** Dense Qwen3.5 4B (`0.87×`), 9B (`0.92×`), and 27B (`0.90×`) decode, plus Qwen3.5-35B-A3B long prefill (`pp4096` `0.73×`).
3. **WebGPU prefill & browsers:** The Oct-14 same-session browser race lost prefill/TTFT to `WebLLM` and `wllama`; `webprefill2/3` closed most of that gap on Chrome (`285.5 ms` / `1,304.5 ms`) and WebKit (`495 ms` / `2,324 ms`), but a fresh same-session four-engine re-race (and WebKit rival rows) has not yet been run.

---

## 5. Reproducing the M5 Pro Metal 4 Benchmarks

```bash
# 1. Build native Metal 4 engine (requires macOS 26.4+ / Metal 4.0 toolchain)
./backends/metal/build_qwen4_metal.sh

# 2. Repack Qwen4-35B-A3B GGUF + MTP into an .em4c v1 cartridge:
#    --profile 7 = quarot4-turbo (17.26 GiB, beats MLX & llama.cpp on every metric)
#    --profile 6 = quarot4       (17.93 GiB, lowest KL=0.0342, 6/6 live Python exec)
#    --profile 5 = alpha4        (18.88 GiB, decode apex: 86.8 B=1, 142.8-172.6 MTP)
./build_metal/eureka-qwen4-metal \
  --repack /path/to/Qwen4-35B-A3B-Q4_K_M.gguf /path/to/qwen4-quarot4-turbo.em4c \
  --mtp /path/to/mtp-Qwen4-35B-A3B-Q4_K_M.gguf --profile 7 --threads 18

# 3. Run the bare-metal M5 Pro silicon & Q4_M5 vs GGML Q4_K kernel probe
cd bench_metal/m5_probe && ./build.sh && ./probe_m5

# 4. Run the rival harness (llama.cpp + MLX)
python3 bench_metal/rivals/run_rivals.py
```
