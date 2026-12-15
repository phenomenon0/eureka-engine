# Giving AI Agents a Call Stack — 8-Chapter Standalone Video Guide

> **Status:** Pilot complete (`2m 09s`, QA PASS) · Chapters 1–8 queued for production later
> **Style Reference:** 2D hand-inked architectural editorial minimalism inspired by *Interface Studies* ("We and Our Browser Tabs", `https://www.youtube.com/watch?v=Y0sXV1JyU_A`)
> **Engine Stack:** Video Cortex (`video-cortex` / `vello-motion` Vulkan + `h264_nvenc`) + Pure-CUDA Fish Audio S2 Pro (`/home/omen/models/fish-s2-pro`) + Local `faster-whisper-base` millisecond word alignment
> **Source Truth:** All numbers strictly verified against `receipts/minsky-register/` and `docs/MINSKY_REGISTER_PAPER_PLAIN_ENGLISH.md` (zero unverified claims)

---

## 1. Completed Pilot Episode (Reference Template)

- **Deliverable MP4 (local):** `/home/omen/Videos/Minsky - Keeping Warm vs Decode.mp4` (`1920×1080 @ 30fps`, `129.53s`, `11 MB`, H.264 NVENC `--cq 16 --aa area`, AAC 48 kHz)
- **Archived Reusable Source Recipe:** `docs/video_series/pilot_warm_vs_decode/`
  - `film.jsx` — 7-scene declarative Video Cortex film (`3,886` frames, `0` drift overlap sync)
  - `rough_svg.mjs` — deterministic architectural hand-inked SVG wireframe generator (`roughRectPath`, `roughLinePath`, `roughCirclePath`, `roughTabPath`, `roughXPaths`, `roughCurvedArrowPath`)
  - `cast_script.json` & `timeline.json` — Fish S2 Pro cast script + real Whisper word frame cues
- **Broadcast QA Receipt (`qa_frames.py`):** `pass: true`, `decode_ok: true`, `0` blank frames, `0` issues, mastered audio `mean = -18.0 dB`, `peak = -1.0 dB`, `100%` verbatim Whisper transcript parity across all 7 clips.

---

## 2. Production Style Bible (Reuse Across All 8 Chapters)

### 2.1 Visual DNA (*Interface Studies* 2D Editorial Minimalism)
- **Canvas:** `1920×1080`, `30 fps`, matte obsidian `#0E1216`, flat architectural 2D (zero 3D bevels, zero heavy drop shadows, zero rainbow KPI walls, zero nested cluttered cards).
- **Exact 4-Accent Color Grammar (consistent across every chapter):**
  - **Butter Yellow (`#E8C55A` / `#2A2414`):** Simultaneous decode batch `B`, active compute, CPU cores, speaking bursts, swap pulse.
  - **Soft Periwinkle (`#8B9CF4` / `#191E34`):** Active 4K KV-cache slots, `Q8_0` Minsky snapshots (`14.25–18.32 MiB`), registers.
  - **Mint Seafoam (`#4ED8A8` / `#122922`):** Warm VRAM residency (`1,093`, `2,334`, `4,096+`), speed wins (`0.225 ms`, `205.9 tok/s`), top-right context tags.
  - **Warm Coral (`#E56B6F` / `#2A1619`):** Flat 128K VRAM wall (`4.0 GiB`), eviction `X`, `37,000 ms` re-prefill stall, truncation deaths, honest limitations.
  - **Chalk Ink (`#DCE5EE`, `#EDF2F7`, `#8E9BA8`, `#141B22`):** Wireframe outlines (`rough = 0.85–1.15`), clean surfaces, muted labels.
- **Typography:** `Inter` (`Regular`, `Medium`, `SemiBold`, `Bold`), `Inter Display` (`Medium`, `SemiBold`, `Bold`), `DejaVu Sans Mono` (`Regular`, `Bold`).
- **Strict 3-Zone Grid:**
  1. **Top Header (`y = 54..108`):** Quiet top-left beat title (`27px Inter Medium`) + top-right surgical tag (`19px Mono`, mint or coral).
  2. **Center Hero Stage (`x = 120..1800, y = 165..865`):** ONE unmistakable visual concept per scene with `trimEnd` draw-on strokes synced to Whisper word timestamps.
  3. **Bottom Footer (`y = 946`):** ONE centered 5–9 word takeaway (`31px Inter Medium`) + whisper-quiet bottom reading bar (`y = 1044`).

### 2.2 Audio, Voice & Render Pipeline (Mandatory Gate Order)
1. **Target Length:** `~3:00` per standalone chapter (`~390–430` spoken words at calm ~138 wpm documentary cadence + `0.75–1.40s` natural thinking pauses, `7–9` scenes, `14f` smooth `Transition.crossfade`).
2. **Voice Cast (Pure-CUDA Fish Audio S2 Pro):**
   - Default verified narrator: `/var/tmp/fish-s2-cuda-build/ref_enceladus_44k.wav` (Enceladus calm ~139 wpm documentary cadence; optional alternative: user's cloned voice `/var/tmp/fish-s2-cuda-build/user_clone_work/ref_take1_clean44.wav`).
   - Run `python3 /home/omen/video-cortex/plugin/tools/voice_cast.py --temp 0.68 --top-p 0.72 --top-k 30 --rep-penalty 1.08` wrapped in dual house GPU locks (`flock -w 30 /tmp/bend-bench.lock flock -w 30 /tmp/llb-gpu-bench.lock`).
   - Immediately run local `faster-whisper-base` (`/home/omen/stt-models/faster-whisper-base`) to confirm **100% verbatim pronunciation** and stamp exact millisecond word cues into `timeline.json`.
3. **Audio Mix:** `minimal_pulse` procedural underscore (`bpm: 76`, `root_hz: 73.42`, `gain: 0.11`, sidechain `duck_floor: 0.22`) + sparse tasteful editorial Foley (`paper_swish`, `chime`, `stamp_thud`, `bit_cascade`, `sfx_gain: 0.28`).
4. **Mandatory Visual Storyboard Gate (BEFORE full render):**
   - Compile JSX → JSON (`tsx_to_ir.mjs`) → `video-cortex validate --ir film.json` → `video-cortex storyboard --frames-per-scene 3 --preview-width 960`.
   - Visually inspect `storyboard_sheet.png` and individual `hero`/`exit` PNGs to catch stray ticks, wraps, or cue mismatches before rendering.
5. **Final Render & Broadcast QA:**
   - `video-cortex compile` → `.cowrie` → `video-cortex render --encoder nvenc --cq 16 --aa area` (under dual GPU locks; scratch caches in `/tmp`).
   - Run `qa_frames.py --sheet final_qa_sheet.png --json` and visually inspect `final_qa_sheet.png`; assert `pass: true`, `0` blank frames, `mean_volume` in `[-24, -14] dB`, `max_volume <= -0.3 dB`.

---

## 3. Proposed 8-Chapter Standalone Curriculum (~3 min / chapter · ~24 min total)

Every chapter works as a **standalone ~3-minute clip** (self-contained hook → analogy → verified numbers & meaning → clean closing card) while building a complete masterclass from first principles to production deployment.

| Ch | Status | Title & Subtitle | Core Analogy / Mental Model | Key Verified Numbers & Meaning | Signature 2D Visual |
|---:|---|---|---|---|---|
| **1** | `QUEUED` | **The Endless Scroll** *(Why Agents Slow Down & Hit OOM)* | An engineer auditing 48 files forbidden from ever closing a tab, erasing a whiteboard, or discarding scratchwork. | Flat 128K KV = `3,250 MiB` VRAM, decode collapses `132.7 → 29.7 tok/s`, 48 turns = `129.1 s` — vs. Minsky `173.5 MiB` (`29.75×` KV cut, `-94.7%` VRAM), `205.9 tok/s` (`6.93×`), `53.6 s` (`2.41×`). | Hand-inked endless scroll filling VRAM beside a live decode speedometer dropping from `133` to `30 tok/s`. |
| **2** | `QUEUED` | **The Binder & the Chalkboard** *(Why You Can't Just Delete Old Messages)* | **Attention = numbered binder** (RoPE page numbers break if you rip middle pages; suffix rewind is `O(1)`). **GDN/SSM = chalkboard** (you can't un-mix chalk dust without a snapshot). | Hybrid splits (`Qwen4-35B`: `10` QSA + `30` GDN + `1` PLE; `Qwen3.5-9B`: `8` Attn + `24` GDN); why prompt-string surgery forces re-prefill, while LIFO rollback gives literal `0.0` bit-exact logit diff. | Split binder-page bookmark rewind + chalk-dust blending animation explaining hybrid checkpointing. |
| **3** | `QUEUED` | **Three Primitives in Lockstep** *(Call Stack, Filing Cabinet & Delivery Truck)* | **Call stack** (`PUSH`/`POP`), **filing cabinet** (Host-RAM spill arena + integer handles `R[5]`), **delivery truck** (streaming 3B weights 15 times for 15 JSON brackets → batched `DECJZ` jump-forward). | `DECJZ` cuts GPU forward calls `30%–47%`, boosts JSON speed `+30.1%` (`161.8 → 210.1 tok/s`), stops truncated `</think>` / broken JSON, recovers popped secrets verbatim (`LOAD(R[5])`). | Animated LIFO stack archiving frames into Host RAM + 15 single-envelope trips collapsing into 1 batched pass. |
| **4** | `QUEUED` | **Compression Faster Than Copying** *(How `Q8_0` Beats Raw `memcpy`)* | Carrying a heavy crate through a narrow hallway: packing it `3.5×` smaller takes micro-effort and gets it through the door nearly twice as fast. | `Qwen4-35B`: FP32 `64.25 MiB` (`0.572 ms`) → FP16 `32.38 MiB` (`0.302 ms`) → `Q8_0` `18.32 MiB` (`0.313 ms`, `3.51×` smaller, `1.83×` faster). `Qwen3.5-9B`: `51.0 → 14.25 MiB` (`0.225 ms`, `4,446/s`). Honest MoE `Q8_0` vs `FP32` nuance (`39.2 dB` SNR). | Wireframe VRAM bandwidth pipe racing 64 MiB raw `memcpy` vs. 18 MiB on-the-fly `Q8_0` pack/unpack + crossover ruler (`456–715 tok`). |
| **5** | `PILOT DONE` *(expand to 3:00)* | **1,000 Tabs, 8 Cores** *(Warm Residency vs. Decode & The 3-Tier Pyramid)* | Laptop browser tabs vs. CPU cores, extended to the **OS 3-tier memory pyramid** (Hot VRAM → Warm Host RAM → Cold NVMe) across 5 live GPUs. | Decode batch `B = 8–64` · Active 4K KV `109–189` · Warm VRAM `Q8_0`: `584–789` (T4), `1,093` (3090), `2,334–2,540` (A100-40G), `2,993–4,096+` (A100-80G) · Host RAM `8,048` (`2.64 ms`) · NVMe `73,584/TiB`. | Upgraded 3-minute edition of pilot clip adding the 3-tier latency pyramid + 5-GPU live silicon ladder. |
| **6** | `QUEUED` | **Proof on Real Exams** *(AIME 2025, Code Recall & Honest Failures)* | Two ways reasoning models die: rambling past the clock (`60%` truncation death) or letting a wrong Attempt 1 poison retries — plus where flat continuation wins. | **Official AIME 2025 (30 problems):** `33.3% → 53.3%` (`+20 pp`, `p=0.03125`), truncation `60% → 0%`, `2.82×` less KV, `17.8%` faster than flat 3-attempt, `25.03 ms` total switch. **Code Recall:** `12/12`, `47.06×` resting KV cut, `Q05` spill causality proof (`+55%` wall cost on 12 forced reloads). | Live trajectory anatomy of `AIME2025-26` (rescued), `AIME2025-19` (clean-slate win), and `AIME2025-06` (honest flat win). |
| **7** | `QUEUED` | **What 1,000 Warm Minds Unlock** *(Obvious, Non-Obvious & "Unbounded Context")* | Turning an LLM from a stateless chat window into a **backtracking search engine and living multi-agent OS** — clearly separating *virtual context* from *attention window*. | 4 obvious wins + **6 non-obvious unlocks**: 1,000-NPC living worlds on 1 GPU, zero-re-prefill RLVR/GRPO rollout farms, MCTS theorem proving / red-teaming (`0.3 ms` backtrack), Git-style chat undo, NVMe zero-idle daemon fleets, auditable finance/legal/clinical agents. | Clean 6-panel architectural showcase + hierarchical depth-2+ folding diagram (`1M–100M` token virtual trajectory vs. 4K–16K active glance). |
| **8** | `QUEUED` | **How to Use It — And When Not To** *(API Playbook, 3 Sizing Laws & Honest Limits)* | Sizing LLM memory tiers like an OS engineer: 3 one-line laws + plain decision tree so you never deploy folding where flat KV wins. | Step-by-step `/v1/minsky/*` workflow (`reset → prefill → push → generate(DECJZ) → pop → spill/load`); 3 closed-form laws (`N_slab`, `N_active`, `L_crossover`); side-by-side vs. vLLM, SGLang, MemGPT, MambaRadixCache; the 6 real boundaries. | Clean API call-flow sequence + practical tier decision tree (`FP32` vs `Q8_0` vs `HOST` vs `Flat KV`). |

---

## 4. Open Preferences to Confirm When Resuming

1. **Voice:** Keep Enceladus calm documentary narrator (`ref_enceladus_44k.wav`) or switch to owner's cloned voice (`ref_take1_clean44.wav`)?
2. **Chapter 5 handling:** Keep the existing 2m 09s pilot (`Minsky - Keeping Warm vs Decode.mp4`) as-is, or expand it into the full 3:00 Chapter 5 with the 3-tier pyramid + 5-GPU silicon ladder?
3. **Order:** Build sequentially Chapter 1 → Chapter 8 (one chapter per review cycle with storyboard QA gate) or prioritize a specific chapter first?
