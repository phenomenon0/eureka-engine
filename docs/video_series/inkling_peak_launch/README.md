# Inkling-2-Mini — Breaking the 24 GB Ceiling

Nine scenes for a single RTX 3090. The opening die becomes four glass throughput columns. The same socket returns under the shared-prefix crystal, then carries the three closing numbers.

## Render

Run this from the film directory on the production host.

```bash
./render.sh
```

The script writes the finished H.264 MP4 to `/home/omen/Videos/Inkling-2-Mini - Breaking the 24 GB Ceiling.mp4`. The IR, compiled bundle, previews, temporary audio, encoder launcher and QA files stay under `/tmp/inkling-peak-launch/`. A full run replaces the output there and in Videos.

For a separate visual review, run `./render.sh storyboard`, inspect `/tmp/inkling-peak-launch/storyboard/index.html` and the three PNGs for each scene, then run `./render.sh render`. The second command regenerates the IR and checks it against the reviewed storyboard hashes. Use `./render.sh qa` to repeat the delivery checks on the existing export.

The host needs the Video Cortex executable and checkout at `/home/omen/video-cortex`, Node, Python with Pillow and NumPy, FFmpeg with NVENC, FFprobe, Bubblewrap, util-linux flock, the Inter Display, Inter and Iosevka Term fonts configured in [film.jsx](film.jsx), and Vulkan on the RTX 3090. This Video Cortex release uses `compile --in` and `validate --ir`. The script takes `/tmp/bend-bench.lock` then `/tmp/llb-gpu-bench.lock` with a 60-second wait per lock and releases both between GPU stages.

## Timing and sound

[direction.mjs](direction.mjs) loads the original Enceladus tracks from `$INK_VIDEO_AUDIO_DIR/voice_tracks.json`. The directory defaults to `/tmp/inkling-peak-launch/audio` and must also contain the matching `timeline.json`. The WAV paths in the manifest must resolve on this host. The render uses those files directly. Keep the voice directory with the source when archiving the project, since scratch storage is temporary.

The [approved timeline](timeline.json) and [cast](cast_script.json) determine the entire edit. At 30 fps the 274.922-second timeline occupies 8,248 frames, or 274.933 seconds. Each phrase must match a single contiguous run of Whisper tokens, including any split decimal or recognition error. Screen text uses the actual names and receipt values. The first animation key is the ceiling of the absolute word time times 30, with no accumulated scene rounding. Intentional holds and interpolation follow those keys. The eight scene overlaps occupy speech gaps. Outgoing type clears before the optical transition and incoming type waits for the new voice.

`cues.json` records the matched words, indices, times, local frames, global frames and display values. The mixer retains every track's gain, pan, profile and absolute start. The 48 kHz stereo mix uses the 76 BPM minimal pulse at 73.42 Hz with sidechain ducking. The five Foley sounds have individual word anchors. Automatic transition sounds are disabled. [direction.mjs](direction.mjs) defines all mix levels and cue assignments.

## Picture and evidence

[film.jsx](film.jsx) composes the optical layer and live text with Video Cortex. [optics.wgsl](shaders/optics.wgsl), [silicon.wgsl](shaders/silicon.wgsl) and [glass.wgsl](shaders/glass.wgsl) share projected geometry, material shading, floor reflections, laser planes and PCB traces. The scene shaders use four animated channels per shot. The closing luma dissolve shares the same memory and die clocks on both sides. The grade is AgX Clean with 0.34 halation and 0.10 grain. The encoder converts RGBA to limited-range BT.709 in the NVENC CQ16 pass with area antialiasing.

Performance and memory values load from [peak_results.json](../../../receipts/inkling-peak/peak_results.json) and [inkling_peak_claims.json](../../inkling_peak_claims.json). The table uses the claim IDs from the latter. The displayed decimals use half-up rounding. Ratios use the original values before rounding.

| Shot and shader | What to look for | Evidence and scope |
| --- | --- | --- |
| 01 · [baselines](shaders/baselines.wgsl) | The luminous part of each sourced column spans the reported interval. | C1, C2, C17. The 10–12 GiB target is context. Community llama.cpp and vLLM reports vary in quantization, prompts and sampling. MIT Strata and Eureka SQ-20 ran locally. |
| 02 · [recurrence](shaders/recurrence.wgsl) | Three passes around the middle bank explain the heat column. | C5 compares the looped core and L00 at equal precision. The KL ratio uses the receipt directly. |
| 03 · [loopmix](shaders/loopmix.wgsl) | A 64-point lattice redistributes outliers before the tier and CRC reveals. | C5, C6, C16. The bandwidth is the EUQ-H4 kernel result. The load time is for BALANCED. |
| 04 · [headroom](shaders/headroom.wgsl) | The laser marks the reported plain high. File size and free VRAM move independently. | C1, C3, C4, C17 and each tier's `micro.m1_graph_tok_s`, `file_gib`, `vram_free_gib` and `logit_quality_vs_sq20`. Top-1 compares 64 positions. |
| 05 · [fanout](shaders/fanout.wgsl) | The grid lights 8, 35, 52 and 82 of 128 positions. | C10 and `model_checks.moe_coupon_collector_m8_uniform`. The grid shows a rounded uniform-routing estimate. The milliseconds come from BALANCED `micro`. The throughput and accepted-token changes come from live `math_128`. |
| 06 · [dspark](shaders/dspark.wgsl) | The comparison pedestals become math, code and prose peaks. | C2, C7–C9, C14, C17. Math uses BALANCED EUQ T8. Code uses TURBO Q8 T5 with a near-tie at token 147 on the 256-token prompt. The exact labels apply to math and prose. |
| 07 · [limits](shaders/limits.wgsl) | The bypass loses speed. The twin beams converge with `--verify-exact`. | C12 and C18. The parity result is BALANCED `prose_128` with per-token DP4A verification. |
| 08 · [memory](shaders/memory.wgsl) | Cloned rings collapse into a shared page and the rollback pulse. | C4, C13 and `minsky_balanced_live`. The 96 MiB and 98.44% refer to shared-prefix KV. The 3.66 MiB ShortConv4 state is separate. Disjoint prefixes have no deduplication benefit. |
| 09 · [resolve](shaders/resolve.wgsl) | The original die seats into its socket as the build results arrive. | C3, C7, C13, C15. The build count spans six architectures. Dynamic compute-sanitizer ran on sm_86. |

The supplied direction and [companion explainer](../../inkling_peak_explainer.md) provide architecture labels omitted from the two measurement JSONs, including the approximate GGUF size, 4.25 and 3.25 bits per weight, and the 40 sliding-window plus 8 global visits. The hybrid CoW comparison follows the supplied narration and applies specifically to this model and serving path.

## Delivery checks

All paths below are relative to `/tmp/inkling-peak-launch/`.

- `render.log` contains input fingerprints, validation, bundle CID, device, render speed and delivery results. `storyboard/storyboard_sheet.png` shows the middle views. `storyboard/frames/` contains all 27 source previews.
- The stock `qa_frames.py` produces `qa_report.json` and `final_qa_sheet.png` from the exported file. It decodes both streams and reports FFmpeg volume levels and sampled image measurements.
- [verify.py](verify.py) writes `probe.json` and `verification.json`. It scans decoded full-resolution luma on every frame, checks the audio clock against three windows in each WAV, tests the rendered expert pattern, and verifies timing, format, color and the owner's level limits. The blank rule requires both a mean below 3 and standard deviation below 2. Mean volume must be between −24 and −14 dB and the peak at most −0.3 dB.
- `highlights.png` collects twelve actual MP4 frames across the nine scenes. `sha256sum --check delivery.sha256` from the scratch directory verifies the movie and primary receipts.

## SUMMARY

The master is 1920×1080 at 30 fps with stereo AAC. Run `./render.sh` to reproduce the full build and QA from the existing aligned narration.
