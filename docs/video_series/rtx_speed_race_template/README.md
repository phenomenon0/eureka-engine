# Silicon race · Video Cortex
Run `./render.sh` for `build/rtx3090_gemma4_race.mp4` at 1080 × 1080 and 30 fps.
Use `RACE_DATA=race_data.json ./render.sh out.mp4` to name the movie.
Use `RACE_DATA=next.json BUILD_DIR=build-next ./render.sh next.mp4` to keep both sets of receipts.

## Swap the race
1. Copy `race_data.json` and retain `presentation` when replacing it in place.
2. Set `grid.cols × grid.rows = grid.total_tokens` and both lanes’ `n_tokens` to that total.
3. Give `ours` and `baseline` one sorted `timestamps_ms` entry per token, including ties.
4. Enter each wall time in `total_ms`. Update `decode_tok_s`, labels, optional `mode` and RGB colors.
5. Recompute or omit `baseline.tokens_at_ours_finish`. Set both ratios in `speedup`.
6. Edit `meta` for the title, headline, model, GPU, price, evidence and URL.
7. Set `all_prompts` and `presentation.copy.prompt_rate_key` for the end card.
8. Customize `presentation.copy`, `palette`, `grade`, `audio` and frame holds as needed.
   The replay samples arrivals at each frame and pauses both clocks for comparison. New traces change duration.

## Render and check
Use local Video Cortex, Vulkan/NVENC, Node, FFmpeg, Python with Pillow and NumPy, Inter and Iosevka Term.
The script locks GPU stages, builds in `/tmp` and copies results after validation, audio and grid checks.
Inspect `build/highlights.png`, `qa_sheet.png`, `qa_report.json`, `verification.json` and `render.log`.
