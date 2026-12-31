#!/usr/bin/env bash
# Build only in /tmp. Copy checked deliverables to the requested paths at the end.
set -euo pipefail
if (( $# > 1 )); then echo 'Usage: RACE_DATA=race_data.json ./render.sh [out.mp4]' >&2; exit 2; fi
root=$(cd -- "$(dirname -- "$0")" && pwd -P)
vc="${VIDEO_CORTEX_DIR:-$HOME/video-cortex}"
bridge="$vc/crates/vello-motion/bridge/tsx_to_ir.mjs"
qa="$vc/plugin/tools/qa_frames.py"
dest=$(realpath -m -- "${BUILD_DIR:-$root/build}")
movie=$(realpath -m -- "${1:-$dest/rtx3090_gemma4_race.mp4}")
export RACE_DATA
RACE_DATA=$(realpath -e -- "${RACE_DATA:-$root/race_data.json}")
[[ $movie == *.mp4 && $movie != "$RACE_DATA" ]] || { echo 'Expected an MP4 output path' >&2; exit 2; }
scratch=$(mktemp -d /tmp/vc-race.XXXXXXXX)
trap 'rm -rf -- "$scratch"' EXIT
mkdir "$scratch/build" "$scratch/encoder"
name=$(basename -- "$movie")
media="build/$name"
if [[ $(dirname -- "$movie") != "$dest" ]]; then media="./$name"; fi

# Video Cortex pipes RGBA directly to ffmpeg. Specify the HD conversion
# matrix *and* the stream tags in this one NVENC pass. Only the render below
# sees this temporary launcher. The system ffmpeg and Cortex stay untouched.
VC_FFMPEG=$(command -v ffmpeg)
export VC_FFMPEG
cat > "$scratch/encoder/ffmpeg" <<'FFMPEG'
#!/usr/bin/env bash
set -euo pipefail
if [[ " $* " != *" -c:v h264_nvenc "* ]]; then exec "$VC_FFMPEG" "$@"; fi
vf='scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setparams=range=limited:color_primaries=bt709:color_trc=bt709:colorspace=bt709'
exec "$VC_FFMPEG" "${@:1:$#-1}" -vf "$vf" -profile:v high -rc vbr -b:v 0 "${@: -1}"
FFMPEG
chmod +x "$scratch/encoder/ffmpeg"

# Each command has bounded waits, in the house lock order. Leave the queue
# between stages. No device work runs if either lock cannot be acquired.
locked() {
    flock -w 30 /tmp/bend-bench.lock flock -w 30 /tmp/llb-gpu-bench.lock "$@"
}
timed() {
    local label=$1 begin
    shift
    begin=$(date +%s%N)
    "$@"
    echo "$label wall time $(( ($(date +%s%N) - begin) / 1000000 )) ms"
}

cd "$root"
title=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["meta"]["title"])' "$RACE_DATA")
{
    date -u
    sha256sum -- "$RACE_DATA" film.jsx silicon.wgsl die.wgsl render.sh verify.py
    timed bridge node "$bridge" --in film.jsx --out "$scratch/build/film.json" --compact
    cd "$scratch"
    echo "GPU stages use bend-bench then llb-gpu-bench, 30 s per lock"
    video-cortex validate --ir build/film.json
    timed storyboard locked video-cortex storyboard --ir build/film.json --out-dir build/storyboard \
        --title "$title" --preview-width 600 --aa area
    timed compile locked video-cortex compile --in build/film.json --out build/film.cowrie
    video-cortex validate --ir build/film.cowrie
    wc -c build/film.json build/film.cowrie
    echo "Vulkan area AA + H.264 NVENC p6 CQ16, BT.709 limited, AAC stereo"
    timed render locked env PATH="$scratch/encoder:$PATH" video-cortex render \
        --ir build/film.cowrie --out "$media" --encoder nvenc --cq 16 --aa area --preset p6
    locked python3 "$qa" "$media" --sheet build/qa_sheet.png --json > build/qa_report.json || {
        cat build/qa_report.json >&2
        exit 1
    }
    python3 "$root/verify.py" "$RACE_DATA" build "$media" > build/verification.json
    cat build/verification.json
    sha256sum build/film.json build/film.cowrie "$media" build/storyboard/storyboard_sheet.png \
        build/qa_sheet.png build/qa_report.json build/verification.json build/highlights.png build/comparison.png
} 2>&1 | tee "$scratch/build/render.log"

mkdir -p -- "$dest" "$(dirname -- "$movie")"
cp -R -- "$scratch/build/storyboard" "$dest/"
for item in film.json film.cowrie qa_sheet.png qa_report.json verification.json render.log highlights.png comparison.png; do
    cp -- "$scratch/build/$item" "$dest/$item"
done
cp -- "$scratch/$media" "$movie"
printf 'Verified film %s\nBuild and receipts %s\n' "$movie" "$dest"
