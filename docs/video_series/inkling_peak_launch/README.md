# Breaking the 24 GB Ceiling on Inkling-2-Mini — 4-Minute Launch Video Pack

- **Target Runtime:** ~4:10 (`9` scenes, `~7,500` frames @ `1920x1080`, `30 fps`, calm ~140 wpm documentary narration)
- **Editorial Register:** Clean technical paper voice matching [`docs/inkling_peak_explainer.html`](../../inkling_peak_explainer.html) — baseline comparisons first, zero baby analogies, zero jargon walls, honest negative results (`Tree-16` fanout drop, untrained `4L` self-draft `56.11–70.25 tok/s`, `1`-ULP `--verify-exact` determinism flag, disjoint CoW boundary).
- **Visual System:** Video Cortex 2D *Interface Studies* hand-inked architectural minimalism (`#0E1216` matte obsidian, strict 3-zone grid, 4-accent semantic ink: `#4ED8A8` Mint wins/headroom, `#E8C55A` Yellow compute/active path, `#8B9CF4` Periwinkle CoW/Q8/registers, `#E56B6F` Coral failures/KL cliff/4L loss/OOM).
- **Source Truth:** 100% locked to [`receipts/inkling-peak/peak_results.json`](../../../receipts/inkling-peak/peak_results.json), [`receipts/quant-research/llm_euq_report.md`](../../../receipts/quant-research/llm_euq_report.md), [`receipts/CAMPAIGN_CHRONICLE.md`](../../../receipts/CAMPAIGN_CHRONICLE.md), and [`docs/inkling_peak_claims.json`](../../inkling_peak_claims.json).

## Scene-by-Scene Storyboard & Provenance Map

| # | Scene ID | Beat Title | Core Visual Mechanism | Grounded Receipts |
|---:|---|---|---|---|
| 1 | `s01_baselines` | Starting from measured baselines | RTX 3090 baseline bars (`MIT Strata 81.4 / 65.8`, `Eureka SQ-20 103.05 / 91.5 loss`) + `18.02 GiB` VRAM squeeze (`2.69 GiB` free) | `C1`, `C2`, `peak_results.json` |
| 2 | `s02_looped_cliff` | Why uniform quantization fails a looped core | 24 physical layers -> 48 visits (`L06..L17` 3x loop = 75% traffic) + `6.59x` KL blowup bar (`0.028` vs `0.186`) | `C5`, `llm_euq_report.md` |
| 3 | `s03_euq_loopmix` | Sensitivity-tiered EUQ-LoopMix | Online `0.0000 ms` overhead `Block-FWHT-64` + 3-tier bit map (`LM4/H4` core `835.5 GB/s`, `Q3H`/`Q2.5H` outer) + in-flight SSE4.2 CRC32C (`6.63 s`) | `C6`, `C16`, `quant/euq_llm.c` |
| 4 | `s04_plain_vram_jump` | Plain decode, prefill, and headroom | Plain `B=1` jump (`81.4 -> 103.05 -> 158.32 -> 162.71 tok/s`), `pp44-52` `3.2x-3.6x` jump, and VRAM headroom bars (`2.69 -> 8.48 -> 10.20 GiB`) | `C3`, `C4`, `C11` |
| 5 | `s05_moe_fanout` | The sparse MoE fanout inversion | 128-expert coupon-collector fanout (`8 -> 35 -> 52 -> 82`) + verify curve (`6.32 -> 20.31 ms`) + `Tree-16` math inversion (`228.09 -> 189.67 tok/s`) | `C10`, `peak_results.json` |
| 6 | `s06_dspark_flip` | DSpark-EUQ and flipping prose to a win | `0.620 ms` DSpark-EUQ vs `1.89-2.00 ms` Strata + `alpha* = 2.15` break-even line showing Prose flip (`91.47 -> 163.51`), Code `224.70`, Math `228.09` | `C7`, `C8`, `C9`, `C14` |
| 7 | `s07_honest_boundaries` | Two honest limits: 4L self-draft and 1-ULP ties | Split negative-result plate: `draft_4l_k4` (`alpha=1.02-1.22`, `56.11-70.25 tok/s`) beside `3.7e-9` IMMA-vs-DP4A tie fixed to `128/128` via `--verify-exact` | `C12`, `C18` |
| 8 | `s08_minsky_cow` | 48-visit Minsky Paged-SWA-CoW rollback | 64 sessions -> `40 SWA + 8 Global` shared pool (`6,144 -> 96.00 MiB`, `98.44%` savings) + `3.66 MiB` ShortConv4 + `3.80 us` O(1) rollback (`0.00e+00` err) | `C13`, `peak_results.json` |
| 9 | `s09_summary_gates` | Verified receipts and engineering gates | Full 3090 baseline-to-peak scorecard + `702/702` 6-arch zero-spill + `0` `compute-sanitizer memcheck` / ASan / `cppcheck` errors | `C15`, `commit 6d24aa0` |

## Voice Selection & Full Broadcast Render Pipeline

Default voice in `cast_script.json` is the verified **Enceladus** calm documentary narrator (`/var/tmp/fish-s2-cuda-build/ref_enceladus_44k.wav`). To switch to the owner's cloned voice before synthesis, swap `ref_audio` to `/var/tmp/fish-s2-cuda-build/user_clone_work/ref_take1_clean44.wav`.

```bash
WORK=/tmp/inkling-peak-launch
DIR=/home/omen/worktrees/eureka-inkling-peak/docs/video_series/inkling_peak_launch
mkdir -p "$WORK/audio" "$WORK/storyboard"

# 1. Pure-CUDA Fish Audio S2 Pro voice synthesis + faster-whisper-base word alignment (dual GPU lock)
flock -w 60 /tmp/bend-bench.lock flock -w 60 /tmp/llb-gpu-bench.lock \
  python3 /home/omen/video-cortex/plugin/tools/voice_cast.py \
    --script "$DIR/cast_script.json" \
    --out-dir "$WORK/audio" \
    --temp 0.68 --top-p 0.72 --top-k 30 --rep-penalty 1.08

# 2. Compile JSX -> FilmIr JSON & validate (reads $WORK/audio/{timeline,voice_tracks}.json if present)
INK_VIDEO_AUDIO_DIR="$WORK/audio" \
  node /home/omen/video-cortex/crates/vello-motion/bridge/tsx_to_ir.mjs \
    --in "$DIR/film.jsx" --out "$WORK/film.json"
video-cortex validate --ir "$WORK/film.json"

# 3. Mandatory GPU visual storyboard check (inspect $WORK/storyboard/storyboard_sheet.png)
flock -w 60 /tmp/bend-bench.lock flock -w 60 /tmp/llb-gpu-bench.lock \
  video-cortex storyboard --ir "$WORK/film.json" --out-dir "$WORK/storyboard" \
    --frames-per-scene 3 --preview-width 960

# 4. Final NVENC render + broadcast QA gate
flock -w 60 /tmp/bend-bench.lock flock -w 60 /tmp/llb-gpu-bench.lock bash -lc "
  video-cortex compile --ir '$WORK/film.json' --out '$WORK/film.cowrie' &&
  video-cortex render --ir '$WORK/film.cowrie' --out '/home/omen/Videos/Inkling-2-Mini - Breaking the 24 GB Ceiling.mp4' \
    --encoder nvenc --cq 16 --aa area
"
python3 /home/omen/video-cortex/plugin/tools/qa_frames.py \
  --video "/home/omen/Videos/Inkling-2-Mini - Breaking the 24 GB Ceiling.mp4" \
  --sheet "$WORK/final_qa_sheet.png" --json
```
