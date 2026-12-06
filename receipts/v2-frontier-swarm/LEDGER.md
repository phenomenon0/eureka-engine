# Eureka Engine v2 Frontier Swarm — Phase A Engineering Campaign Ledger

- **Branch**: `feat/eureka-v2-frontier-swarm`
- **Base SHA**: `3b3e0e7ca87780a7b7dd1285cf173e6d93ef1583`
- **Integrated Phase A SHA**: `a8aad558e7055a696dd0b4fbc75f1ce85d9fe4ec` (15 atomic, QA-approved, signed-off commits)
- **Hardware**: NVIDIA GeForce RTX 3090 (`sm_86`, 24 GiB, CUDA 13.1, Vulkan 1.3 `VK_KHR_cooperative_matrix`), AMD Ryzen 7 7700X, Mesa Lavapipe (`llvmpipe LLVM 21.1.5`), Chromium Dawn/Tint WebGPU
- **Final Integrated QA Verdict**: **FINAL PHASE A APPROVE** (`/var/tmp/eureka-swarm-build/qa-security/receipts/phaseA_final_integrated_gate.md`)

---

## 1. Commit Chain (`3b3e0e7..a8aad55`)

| # | SHA | Lane / Wave | Summary |
|---:|---|---|---|
| 1 | `0f198b3` | `diet-refactor` W1 | Creative diet (-286 net LOC), 0-spill SageAttn-I8 (91.6 TF), shared DiT/PTX blocks & security fixes |
| 2 | `99ad8fa` | `creative-img-vid` W1 | 6 new image/video architectures (12/12 HF models) & A/V DiT turbo (`ec_av_turbo`) |
| 3 | `bd3ea83` | `vision-sam3-det` W1 | Native zero-dep C11+CUDA SAM 3 (Presence Head + Video Tracker) & unified detectors |
| 4 | `d828799` | `vision-sam3-det` W1 | Error-path zero-init fix in SAM 3 tracker + portable auto-mkdir |
| 5 | `8936101` | `inkling-turbo` W1 | Inkling 2 Mini `sm_86` turbo (37 kernels 0 B spills, 7–10× decode, 15× prefill, security fixes) |
| 6 | `50d3eda` | `vision-sam3-det` W2 | HMMA/IMMA TensorCore + CUDA Graph (490 FPS ViT-B) + `/v1/vision/*` HTTP & `eureka vision` Rust CLI |
| 7 | `7c62a08` | `creative-img-vid` W2 | Cross-platform Vulkan SPIR-V 1.3 & Metal MSL A/V kernels, DPM++ 2M / UniPC samplers, W8A8/FP8 DiT |
| 8 | `8876250` | `diet-refactor` W2 | Fatbin diet (-1,080 net LOC, -50 duplicate CUDA kernels, -3.87 MiB ELF / -21.4% fatbin) & Win32/8B padding |
| 9 | `614c095` | `creative-img-vid` W3 | GPU Audio Vocoder (Conv1D+Snake + iSTFT OLA), 3D Causal Video VAE, TeaCache loop, 4 models (16/16) |
| 10 | `bddbe4d` | `vision-sam3-det` W3 | Zero-dep Vulkan 1.2/SPIR-V 1.3 + Metal 4 MSL perception backends & real-image PPM/PGM/PNG decode |
| 11 | `5f2c315` | `inkling-turbo` W2 | 42/42 CUDA kernels 0 B spills (`sm_75..sm_120`), 171 tok/s SQ-10, MT SIMD CPU, Vulkan 1.3 BDA & Metal 4 |
| 12 | `1ad846f` | `vision-sam3-det` W4 | Vulkan `VK_KHR_cooperative_matrix` (366 FPS ViT-B), YOLO11-Pose/OBB, SAM 3 multi-object tracking, WGSL (-2,959 net LOC) |
| 13 | `70dd08c` | `inkling-turbo` W3 | Barrier-uniform Vulkan (odd-N Lavapipe/RTX), E2E 48-visit VkGraph (80.8 tok/s), ISO C11 timers, Dawn-verified WGSL |
| 14 | `557922a` | `creative-img-vid` W4 | Declarative 20-model spine (-36 LOC), 45 recipes, Vulkan hazard-tracked batching (7.44× BidirAV), 12-kernel WGSL |
| 15 | `a8aad55` | `diet-refactor` W3 | Diet Pass #3 (-624 net LOC, -764 KiB fatbin), `ec_media`/`ec_nvenc`/`ec_safetensors` hardening & `backends/linux/build.sh` `ec-perception-cli` wiring |

---

## 2. Headline Verified RTX 3090 & Cross-Platform Receipts

### A. Inkling 2 Mini ("infling", `inkling2_loop`, 48 visits, `V=200,058`)
- **CUDA `sm_86` Zero-Update `d_pos` Graph Decode**:
  - **SQ-10** (`S5_K + SF4`): `72.09 -> 5.84 ms/tok` (**`13.87 -> 171.33 tok/s`**, **`12.35×`**, `489.3 GB/s`; QA re-verify: `170.85 tok/s`); `pp512`: `51.3 -> 1,600.1 tok/s` (**`31.2×`**); `pp2048`: `1,356.8 tok/s`.
  - **SQ-15** (`Q8_ROW + S6_K`): `61.96 -> 7.77 ms/tok` (**`16.14 -> 128.70 tok/s`**, **`7.97×`**, `530.3 GB/s`); `pp512`: `1,365.6 tok/s`.
  - **SQ-20** (`BF16 + MX8 + Screened BF16`): `72.44 -> 9.53 ms/tok` (**`13.80 -> 104.95 tok/s`**, **`7.60×`**, `652.2 GB/s`); `pp512`: `1,237.3 tok/s`.
- **Cross-Platform Parity**:
  - **Vulkan 1.3 BDA (`VkCommandBuffer` Graph)**: **`80.80 tok/s`** (`12.38 ms/tok`, `1.68×` faster than baseline CUDA), `Q8_ROW 633.9 GB/s`, `S5_K 455.2 GB/s`, `SF4 MoE 406.1 GB/s`; 9/9 PASS on RTX 3090 + Mesa Lavapipe (`subgroup=8`, odd `N={13,1002,3074}`) + Lavapipe ASan+UBSan.
  - **Multi-Core SIMD CPU (`InkCpuPool`, POSIX/Win32 + AVX2/FMA/NEON)**: 6/6 PASS (`cos=1.000000`), `MoE-Top8 5.58×`, `S5_K 4.91×`, `Q8_ROW 4.33×`.
  - **Metal 4 MSL**: 10/10 Apple Silicon SIMD kernels + `InkHalHooks` ABI verified.
  - **WebGPU WGSL (`backends/webgpu/llb_inkling.wgsl`)**: 9/9 kernels verified via Chromium Dawn/Tint (`TINT_PASS warns=0 entries=9`) + live odd-N dispatches.
- **Spills**: `42/42` kernels × `6` arches (`sm_75, sm_80, sm_86, sm_89, sm_90, sm_120`, `252/252`) = **`0 B` stack / `0 B` STL / `0 B` LDL**.

### B. Creative Studio (20 Architectures, 45 Recipes, Image / Video / Audio)
- **20/20 HF Safetensors Fixtures Auto-Detected & Forward-Probed on BOTH CUDA & Vulkan**: FLUX.1, FLUX.1-Schnell, FLUX.2, Chroma/FLUX-Krea, SD3.5 MMDiT-X, Qwen-Image, Sana Linear-DiT, HiDream-I1, Z-Image, HunyuanVideo, CogVideoX, Wan 2.2, Wan 2.2 VACE, LTX-2.3/2.5 Dual A/V, Mochi-1 AsymmDiT, Cosmos-Predict2, SeedVR2 Video SR, ACE-Step 1.5 XL FP8, Stable Audio Open, plus 45 curated recipes (`ec_recipes.c`).
- **Audio Inference Breakthroughs (100% GPU-Resident)**:
  - Fused `Conv1D + Snake`: `17.9 -> 0.05 ms` (**`352×`** CUDA / **`280×`** Vulkan, `cos=1.000000`).
  - Zero-atomic gather `iSTFT OLA`: `41.3 -> 0.02 ms` (**`1,929×`** CUDA / **`1,627×`** Vulkan, `cos=1.000000`).
  - `ACE-Step` 1D RoPE: **`22.9×`** (`0.418 -> 0.018 ms`).
- **Video & DiT Inference Breakthroughs**:
  - Tiled 3D Causal Video VAE Conv: `27.0 -> 0.06 ms` (**`429×`** CUDA / **`322×`** Vulkan, `cos=1.000000`).
  - Wan 2.2 3D RoPE + QK-Norm: **`15.1×`**; Sana Linear Attn vs FA2: **`5.89×`** CUDA / **`4.02×`** Vulkan (`32.7×` vs Wave 1 CPU); Bidirectional A/V Cross-Attn (`V<->A`): **`0.02 ms`** CUDA / **`0.19 ms`** Vulkan (`7.44×` W4 speedup).
  - Exponential-integrator **DPM-Solver++ 2M** & **UniPC** RF ODE samplers + Dynamic Shift & Logit-Normal: beat 20-step Euler by **+1.9 to +14.1 dB in 2× fewer steps** (`<= 1.8e-7` GPU/CPU diff).
  - **W8A8 / FP8 DiT**: **`1.99×`** CUDA (`0.60 -> 0.30 ms`) / **`1.80×`** Vulkan CoopMat (`cos=1.00000`).
  - **TeaCache/MagCache Video Loop (16-step 3D UniPC+W8A8)**: **`1.51×`** CUDA (`3.55 -> 2.34 ms`, `PSNR=63.2 dB`) / **`1.46×`** Vulkan (`PSNR=63.0 dB`).
- **4-Backend Shader Parity**: CUDA + Vulkan SPIR-V 1.3 (12 shaders) + Metal MSL + WebGPU WGSL (`creative/backends/shaders/ec_av_ops.wgsl`, 12/12 entrypoints).

### C. Native From-Scratch SAM 3 & 13-Architecture Unified Perception (`vision/`)
- **Zero Python / Zero PyTorch / Zero ONNX / Zero cuBLAS / Zero cuDNN**, unified across **5 Backends** (CUDA HMMA/IMMA + Vulkan 1.3 CoopMat/Tier-0 + Metal 4 MSL + WebGPU WGSL + CPU).
- **Architectures**: **SAM 3** (PE-Core ViT + SimpleFPN + Text/Point/Box/Exemplar/Mask prompts + DETR concept detector + decoupled **Presence Head** hallucination gate [`0.9965` present vs `0.0060` absent] + Mask Decoder + Multi-Object Simultaneous Video Memory Tracker with occlusion re-ID), **RT-DETR**, **RF-DETR**, **D-FINE**, **Grounding-DINO**, **OWL-v2**, **YOLOv11**, **YOLOv12**, **YOLOv11-Pose (17-kpt)**, **YOLOv11-OBB (Sutherland-Hodgman polygon IoU + rotated NMS)**, **Depth Anything V2**, **Depth Anything V3**.
- **RTX 3090 Throughput (`0.00e+00` Bit-Exact Graph Replay)**:
  - **ViT-Base (12 blk)**: CUDA **`2.04 ms` (`490.2 FPS`, `10.3×` vs W1)** INT8-IMMA / **`2.50 ms` (`400.1 FPS`, `8.4×`)** FP16-TC; Vulkan `[CoopMat]` **`2.73 ms` (`365.9 FPS`, `2.99×`)** INT8 / **`3.37 ms` (`296.4 FPS`)** FP16.
  - **ViT-Large (24 blk)**: CUDA **`5.24 ms` (`190.9 FPS`)** INT8-IMMA / **`7.09 ms` (`141.0 FPS`)** BF16-TC; Vulkan `[CoopMat]` **`6.83 ms` (`146.4 FPS`, `3.64×`)** INT8 / **`8.96 ms` (`111.6 FPS`)** FP16.
  - **E2E Models (CUDA)**: SAM 3 Image **`0.825 ms` (1,212 FPS)**, SAM 3 Video Step **`1.247 ms` (802 FPS)**, RT-DETR **`0.593 ms` (1,687 FPS)**, YOLOv11 **`1.448 ms` (691 FPS)**, Depth-V3 **`0.806 ms` (1,241 FPS)**.
- **Full HTTP & CLI Wiring**: `/v1/vision/{health,models,segment,track,detect,depth}` in `creative/ec_serve.c` (realpath containment + constant-time auth + 8-slot LRU tracker sessions) + `eureka vision` Rust CLI (`12/12` tests PASS) + `ec-perception-cli` staged by `backends/linux/build.sh` (CUDA/CPU/Vulkan) + real Netpbm/PNG decode.

### D. Anti-Bloat Diet & Security Hardening (3 Dedicated Prune Passes)
- **Net Binary Shrink AFTER All 15 Feature Commits (`3b3e0e7 -> a8aad55`)**:
  - `ec-bench` (CUDA): `18,510,552 -> 16,831,440 B` (**`-1.60 MiB` ELF**, **`-1.76 MiB` `.nv_fatbin`**).
  - `eureka-creative-serve` (CUDA): `18,608,280 -> 16,772,200 B` (**`-1.75 MiB` ELF**, **`-2.29 MiB` `.nv_fatbin`**).
- **LOC Pruned**: `-1,990` net LOC across 3 Diet Passes (`-286` W1, `-1,080` W2 deleting 50 duplicate CUDA kernels, `-624` W3) + `-2,959` net LOC in `vision/` W4 + `-36` net LOC in `ec_models.cu` W4.
- **Zero-Defect Verification**: `make verify` PASS (578 files); `ptxas -v` **0 B STL/LDL** across all modified/new kernels (`sm_75..sm_120`); `compute-sanitizer --tool memcheck` & `initcheck` **0 errors**; Clang 21 ASan+UBSan+LSan + Valgrind `--leak-check=full` **0 errors / 0 leaks** (including TRUE Vulkan ASan+UBSan on Mesa Lavapipe); `cppcheck` & `semgrep` **0 findings**; strict `-Wall -Wextra -Werror` **0 warnings**.
- **Security Fixes Landed**: path-traversal `realpath()` containment (`ec_safetensors.c`, `ec_vision_http.h`), constant-time auth + bounded threads + Content-Length overflow + ring UAF/race (`ec_serve.c`), `ffmpeg`/`ffprobe` leading-`-` arg injection & codec allowlist (`ec_media.c`, `ec_nvenc.c`), PPM P6 heap OOB + PNG PLTE uninit stack + DEFLATE `~nlen` + SHM ring `mmap` checks (`ec_media.c`), `ec_recipes_to_json` `cap<1024` unsigned underflow (`ec_recipes.c`), `ec_studio_import_comfy_ex` unsigned underflow, `.strata` div-by-0 / BPE leak / cached `libzstd` (`llb_inkling_fmt.h`), binary P6 `maxv < 255` clamp (`ec_perception.c`).

---

## 3. Phase B — Design & Visual/Functional Presentation Swarm (`ddea0b7..ef8e4e8`)

- **Direction Locked (Stage 1 Concept Sprint — 3 Concepts Critiqued)**: **Direction A — "Swiss Hardware Spec Sheet"** (`IBM Plex Sans 300/400/500` + `IBM Plex Mono`, `--r: 2px` sharp engineering corners, Warm Paper `#F7F6F2` + Dark Obsidian `#101211`, Oxide Teal surgical accent `#0B6654` / `#39C6A4`, earned dark verification chapter with `1px` dashed index spine and inline SVG mechanical plates).
- **Commits (`ddea0b7..ef8e4e8`, 6 atomic signed-off commits)**:
  - `0856e96` `web(design): Direction A Swiss spec sheet, shared tokens & v2 README`
  - `7311826` `web(vision): build interactive SAM 3 & 13-arch perception workbench`
  - `709ef5f` `web(catalog,docs,studio): align v2 spec matrix, 45 recipes & bridge`
  - `5a3498e` `web(design): Round 2 SVG topology, dark plates & mobile code wrap`
  - `8c8c468` `web(catalog,docs,studio): resolve R2 P0/P1 mobile, bridge & polish`
  - `ef8e4e8` `web(vision): remap live depth colormap and polish mobile & pose UX`
- **Deliverables**:
  - `web/index.html`, `web/site.css`, `web/site.js`, `README.md`: Flagship Swiss spec sheet (`3,788px` vs baseline `7,239px`), pure-SVG 5-backend execution topology (`FIG 01`), separated honest RTX 3090 comparator (`B=1` / `pp2048` / Lossless MTP / Relaxed MTP / Inkling / Creative A/V / SAM 3), earned dark Verification & Security Membrane chapter (`PLATE 01..03`), unified 6-destination nav + Light/Dark toggle.
  - `web/vision.html`, `web/vision.css`, `web/vision.js`: Interactive HiDPI **SAM 3 & 13-Architecture Perception Workbench** (point/box/text prompting, decoupled Presence Head hallucination gate `"red ball" 0.9965` vs `"unicorn" 0.0060`, 4-frame occlusion video tracker, 10 unified detectors incl. `YOLOv11-Pose` 17-kpt skeleton & `YOLOv11-OBB` rotated boxes with exact Sutherland-Hodgman polygon IoU, `Depth Anything V2/V3` Teal-Ochre/Slate-Ivory curtain slider, live copyable CLI/cURL/JSON inspector, and real `/v1/vision/*` server bridge).
  - `web/models.html`, `web/docs.html`, `web/studio.html`, `web/style.css`, `web/app.js`: Flat `1px`-ruled `47`-model + `45`-recipe spec matrix with Escape-closable Side-Peek Drawer; sticky desktop + collapsible mobile `<details>` API/CLI reference; unified Studio WebGPU Chat + GGUF Inspector + live 4-route `/v1/{creative,vision}/*` Local Bridge.
- **Final Round 2 Automated & Visual Sign-Off (`ef8e4e8`, `/var/tmp/eureka-swarm-build/phaseB/qa/r2_full_audit.json`)**:
  - **Static Matrix (`5` pages × `1440×900` & `390×844` × Light & Dark)**: **20/20 PASS** — `0` console/page/HTTP errors, `0` horizontal overflows, `0` protruding elements, `0` clickable `<div>`/`<span>`/`<tr>`, **`5,560/5,560` WCAG AA contrast PASS**, strict `300/400/500` font weights, strict `2px` border-radii, `1` primary CTA per page.
  - **Interactive & Live Vulkan `eureka-creative-serve` E2E**: **6/6 PASS** — `25/25` live `/v1/vision/*` HTTP 200 calls (`0` magenta pixels across `119,583` Depth-V3 pixels), `4/4` live Studio bridge routes (`0` HTTP 404s).
  - **Adversarial Visual Critique (`@ux-critic`, all 22 `r2_*.png` screenshots inspected)**: **10/10 Anti-Slop Pre-Ship Gate PASS — FINAL PHASE B VISUAL APPROVE (10/10)**.

## SUMMARY
Phase A (`3b3e0e7 -> ddea0b7`, 16 commits) and Phase B (`ddea0b7 -> ef8e4e8`, 6 commits) delivered a leaner (`-1.75 MiB` ELF / `-2.29 MiB` `.nv_fatbin`), faster, cross-platform 5-backend (CUDA, Vulkan 1.3 CoopMat/BDA, Metal 4, WebGPU WGSL, Multi-Core SIMD CPU) Eureka Engine powering 20 Creative Image/Video/Audio architectures + 45 recipes, 12.3× faster Inkling 2 Mini (`171 tok/s` CUDA / `80.8 tok/s` Vulkan), and from-scratch SAM 3 + 13-architecture unified perception (`490 FPS` CUDA / `366 FPS` Vulkan CoopMat) — presented through a unified, 10/10 anti-slop, live-API-verified Swiss hardware web suite (`web/{index,models,vision,studio,docs}.html` + `README.md`) passing every security, sanitizer, memcheck, spill, hardware, accessibility, contrast, and visual gate with zero failures.
