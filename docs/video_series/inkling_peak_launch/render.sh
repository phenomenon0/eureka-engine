#!/usr/bin/env bash
# Build from any directory. Use ./render.sh for the whole film.
set -euo pipefail

src=$(cd -- "$(dirname -- "$0")" && pwd -P)
vc=/home/omen/video-cortex
work=/tmp/inkling-peak-launch
name='Inkling-2-Mini - Breaking the 24 GB Ceiling.mp4'
movie="/home/omen/Videos/$name"
stage=${1:-all}
if (( $# > 1 )) || [[ ! $stage =~ ^(all|storyboard|render|qa)$ ]]; then
    echo 'Usage: ./render.sh [all|storyboard|render|qa]' >&2
    exit 2
fi
INK_VIDEO_AUDIO_DIR=$(realpath -e -- "${INK_VIDEO_AUDIO_DIR:-$work/audio}")
export INK_VIDEO_AUDIO_DIR TMPDIR="$work" PYTHONDONTWRITEBYTECODE=1
mkdir -p -- "$work"/{encoder,export,qa_temp,gpu-cache} "$(dirname -- "$movie")"
cd "$work"
export __GL_SHADER_DISK_CACHE_PATH="$work/gpu-cache"
# Avoid mixing two builds' IR, WAVs or reports in this fixed scratch directory.
exec 9>"$work/build.lock"
flock -w 60 9
locked() {
    flock -w 60 /tmp/bend-bench.lock flock -w 60 /tmp/llb-gpu-bench.lock "$@"
}

prepare() {
    node "$vc/crates/vello-motion/bridge/tsx_to_ir.mjs" --in "$src/film.jsx" --out "$work/film.json"
    video-cortex validate --ir "$work/film.json"
    node --input-type=module -e '
        import { pathToFileURL } from "node:url";
        const { shots, D } = await import(pathToFileURL(process.argv[1]));
        console.log(JSON.stringify({ shots, D }, null, 2))
    ' "$src/direction.mjs" > cues.json
    sha256sum "$src"/{film.jsx,direction.mjs,render.sh,verify.py,cast_script.json,timeline.json} \
        "$src"/shaders/*.wgsl "$src"/../../inkling_peak_claims.json \
        "$src"/../../../receipts/inkling-peak/peak_results.json \
        "$INK_VIDEO_AUDIO_DIR"/{voice_tracks.json,timeline.json} film.json cues.json
}

board() {
    locked video-cortex storyboard --ir "$work/film.json" --out-dir "$work/storyboard" \
        --frames-per-scene 3 --preview-width 960 --aa area \
        --title 'Inkling-2-Mini / Breaking the 24 GB Ceiling'
    sha256sum film.json storyboard/storyboard.json storyboard/storyboard_sheet.png \
        storyboard/frames/*.png > storyboard.sha256
}

encode() {
    # This release calls the compile input --in. Other commands take --ir.
    locked video-cortex compile --in "$work/film.json" --out "$work/film.cowrie"
    video-cortex validate --ir "$work/film.cowrie"
    sha256sum film.cowrie

    # Cortex pipes untagged RGBA to FFmpeg. Convert with the HD matrix and
    # declare the transfer, primaries and range in the same NVENC pass.
    VC_FFMPEG=$(command -v ffmpeg)
    export VC_FFMPEG
    cat > encoder/ffmpeg <<'LAUNCHER'
#!/usr/bin/env bash
set -euo pipefail
if [[ " $* " != *" -c:v h264_nvenc "* ]]; then exec "$VC_FFMPEG" "$@"; fi
vf='scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setparams=range=limited:color_primaries=bt709:color_trc=bt709:colorspace=bt709'
exec "$VC_FFMPEG" "${@:1:$#-1}" -vf "$vf" -profile:v high -rc vbr -b:v 0 \
    -metadata title='Inkling-2-Mini - Breaking the 24 GB Ceiling' "${@: -1}"
LAUNCHER
    chmod +x encoder/ffmpeg

    # Cortex creates a temporary mixed WAV next to --out. Give this process
    # a private Videos directory so even that transient lives in scratch.
    echo 'Vulkan area AA / NVENC p6 CQ16 / BT.709 limited / AAC stereo'
    locked env PATH="$work/encoder:$PATH" bwrap --bind / / --dev-bind /dev /dev \
        --bind "$work/export" /home/omen/Videos \
        video-cortex render --ir "$work/film.cowrie" --out "$movie" \
        --encoder nvenc --cq 16 --aa area --preset p6
    cp -- "$work/export/$name" "$movie"
    cmp -- "$work/export/$name" "$movie"
}

broadcast() {
    # qa_frames.py chooses /var/tmp explicitly. Redirect those scratch
    # stills while verifying the actual MP4 in the owner's Videos directory.
    bwrap --ro-bind / / --dev /dev --proc /proc --bind "$work" "$work" \
        --bind "$work/qa_temp" /var/tmp \
        python3 "$vc/plugin/tools/qa_frames.py" "$movie" \
        --sheet "$work/final_qa_sheet.png" --json > "$work/qa_report.json" || {
            cat qa_report.json >&2
            return 1
        }
    python3 -B "$src/verify.py" "$movie" "$work"
    sha256sum -- "$movie" film.json film.cowrie cues.json storyboard/storyboard_sheet.png \
        final_qa_sheet.png highlights.png qa_report.json verification.json > delivery.sha256
    cat delivery.sha256
}

case $stage in
    all) log=render.log ;;
    *)   log="$stage.log" ;;
esac
{
    date -u
    video-cortex --version
    if [[ $stage != qa ]]; then
        prepare
        if [[ $stage == render ]]; then
            sha256sum --check --quiet storyboard.sha256
        else
            board
        fi
    fi
    if [[ $stage == all || $stage == render ]]; then encode; fi
    if [[ $stage != storyboard ]]; then broadcast; fi
    date -u
} 2>&1 | tee "$work/$log"
