"""Additional delivery checks for the Inkling launch film. See render.sh."""

import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def decode(path, *args, seek=0):
    return subprocess.check_output([
        "ffmpeg", "-v", "error", "-xerror", "-ss", str(seek), "-i", path, *args,
    ])


def sync(movie, tracks):
    """Measure actual sync at three points per clip, independent of AAC metadata."""
    rate = 8000

    def samples(path):
        raw = decode(path, "-vn", "-ac", "1", "-ar", str(rate), "-f", "f32le", "-")
        return np.frombuffer(raw, "<f4")

    mix = samples(movie)
    radius = rate // 4
    results = []
    for track in tracks:
        source = samples(track["wav"])
        start = round(track["start_sec"] * rate)
        windows = []
        for at in (0.1, 0.5, 0.9):
            pos = round(len(source) * at) - rate // 2
            window = source[pos:pos+rate]
            ref = mix[start+pos-radius:start+pos+rate+radius]
            corr = np.correlate(ref, window, "valid")
            peak = int(corr.argmax())
            den = np.linalg.norm(window) * np.linalg.norm(ref[peak:peak+rate])
            require(den > 0, "Silent window in " + track["wav"])
            windows.append({"fraction": at, "lag_ms": (peak-radius)*1000/rate,
                            "correlation": round(float(corr[peak]/den), 5)})
        results.append({"scene": Path(track["wav"]).stem, "start_sec": track["start_sec"],
                        "sha256": hashlib.sha256(Path(track["wav"]).read_bytes()).hexdigest(),
                        "windows": windows})
    return results


def sweep(movie, width, height):
    """Stream full-size luma. Compute standard deviation only if the mean is low."""
    cmd = ["ffmpeg", "-v", "error", "-xerror", "-i", movie, "-an", "-vf", "format=gray",
           "-f", "rawvideo", "-"]
    means, blanks, duplicates = [], [], []
    prev = None
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as child:
        while raw := child.stdout.read(width*height):
            require(len(raw) == width*height, "Short video frame")
            luma = np.frombuffer(raw, np.uint8)
            mean = float(luma.mean())
            if mean < 3 and luma.std() < 2:
                blanks.append(len(means))
            if raw == prev:
                duplicates.append(len(means))
            means.append(mean)
            prev = raw
        require(child.wait() == 0 and means, "Frame decode failed")
    return {"frames": len(means), "blank_frames": len(blanks), "blank_indices": blanks,
            "minimum_mean_luma": round(min(means), 3), "darkest_frame": int(np.argmin(means)),
            "identical_adjacent_luma": duplicates, "maximum_mean_luma": round(max(means), 3)}


def check_matrix(movie, shot, fps):
    """Project each expert centre into the encoded image at six settled cues."""
    q = shot["q"]
    points = [(q["experts"]+40, 8), (q["verify"]+48, 35), (q["weights"]+40, 52),
              (q["fanout"]+84, 82), (q["wide"]+50, 52), (q["loss"]+30, 82)]
    checks = []
    for local, count in points:
        frame = shot["start"] + local
        raw = decode(movie, "-frames:v", "1", "-pix_fmt", "rgb24", "-f", "rawvideo",
                     "-", seek=(frame-0.1)/fps)
        rgb = np.frombuffer(raw, np.uint8).reshape(1080, 1920, 3)
        t = local / fps
        yaw = 0.342 + 0.077*math.sin(0.324*t)
        tilt = 0.682 + 0.043*math.cos(0.37*t)
        active, idle = [], []
        for i in range(128):
            u, v = ((i % 16)-7.5)*49, ((i // 16)-3.5)*49
            x = math.cos(yaw)*u - math.sin(yaw)*v
            y = (math.sin(yaw)*u + math.cos(yaw)*v)*tilt - 10
            px = round(516 + 0.914*x/(1-y/1690))
            py = round(485 + 0.914*y/(1-y/1690))
            level = rgb[py-2:py+3, px-2:px+3].mean(axis=(0, 1)).max()
            n = (i*53) & 127
            rank = ((n ^ (n >> 3))*17 + 19) & 127
            (active if rank < count else idle).append(float(level))
        checks.append({"frame": frame, "lit": len(active), "idle": len(idle),
                       "min_lit": round(min(active), 2), "max_idle": round(max(idle), 2),
                       "separated": len(active) == count and min(active) > max(idle)})
    return checks


def check_cues(film, shots, timeline, tracks, board):
    audio = film["audio_map"]
    require(audio["voice_tracks"] == tracks, "Voice map changed")
    require(len(shots) == len(film["scenes"]) == len(board["scenes"]) == len(tracks) == 9,
            "Unexpected scene count")
    times = []
    for s, clip, ir, panel in zip(shots, timeline["scenes"], film["scenes"], board["scenes"],
                                  strict=True):
        require(clip["id"] == s["id"] == ir["id"] == panel["id"], "Scene order changed")
        require((s["start"], s["end"]) == (panel["start_frame"], panel["end_frame"]),
                "Storyboard timing differs")
        require(len(panel["frames"]) == 3, "Expected three storyboard frames per scene")
        require(len(ir["scene"]["shader"]["mouse"]) == 4, "Missing WGSL controls")
        for cue in s["log"].values():
            w = clip["words"][cue["index"]]
            ts = round(clip["startSec"] + w["t"], 4)
            require(ts == cue["sec"] and 0 <= round(cue["global"]-ts*film["fps"], 6) < 1,
                    "Off-clock cue " + cue["phrase"])
            times.append(ts)
    for hit in audio["sfx"]:
        require(hit["time_sec"] in times, "Foley off cue")
    return {"scenes": len(shots), "word_anchors": len(times), "foley_events": len(audio["sfx"]),
            "storyboard_frames": sum(len(s["frames"]) for s in board["scenes"])}


def highlights(movie, work, board):
    # Select encoded frames by index. Include both physical states of the three transformations.
    picks = [(1, 0), (1, 2), (2, 1), (2, 2), (3, 2), (4, 2),
             (5, 2), (6, 2), (7, 2), (8, 1), (8, 2), (9, 2)]
    frames = [board["scenes"][i-1]["frames"][j]["global_frame"] for i, j in picks]
    choose = "+".join(f"eq(n,{f})" for f in frames)
    filters = f"select='{choose}',scale=640:360:flags=lanczos,tile=3x4:padding=8:margin=8:color=0x121821"
    subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-y", "-i", movie, "-an",
                    "-vf", filters, "-frames:v", "1", work/"highlights.png"], check=True)
    return frames


def main(movie, work):
    film = read(work/"film.json")
    board = read(work/"storyboard"/"storyboard.json")
    shots = read(work/"cues.json")["shots"]
    qa = read(work/"qa_report.json")
    audio_dir = Path(os.environ.get("INK_VIDEO_AUDIO_DIR") or work/"audio")
    timeline = read(audio_dir/"timeline.json")
    tracks = read(audio_dir/"voice_tracks.json")
    media = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", movie,
    ]))
    (work/"probe.json").write_text(json.dumps(media, indent=2)+"\n")
    streams = {s["codec_type"]: s for s in media["streams"]}
    video, audio = streams["video"], streams["audio"]
    fps = timeline["fps"]
    duration = float(media["format"]["duration"])
    with movie.open("rb") as f:
        header = f.read(1024*1024)
    moov, mdat = header.find(b"moov"), header.find(b"mdat")
    fast_start = moov > 0 and (mdat < 0 or moov < mdat)
    cues = check_cues(film, shots, timeline, tracks, board)
    voices = sync(movie, tracks)
    lag = max(abs(w["lag_ms"]) for v in voices for w in v["windows"])
    grid = check_matrix(movie, shots[4], fps)
    print("Checking every decoded frame at full resolution...", flush=True)
    levels = sweep(movie, video["width"], video["height"])
    gates = {
        "official_qa": qa["file"] == str(movie) and qa["pass"] and qa["decode_ok"]
                       and qa["visual"]["blank_frames"] == 0,
        "picture": (video["width"], video["height"], video["codec_name"], video["pix_fmt"])
                   == (1920, 1080, "h264", "yuv420p") and fast_start,
        "color": all(video[k] == "bt709" for k in ("color_space", "color_transfer", "color_primaries"))
                 and video["color_range"] == "tv",
        "clock": video["avg_frame_rate"] == video["r_frame_rate"] == "30/1" and fps == 30
                 and levels["frames"] == int(video["nb_frames"]) == timeline["totalFrames"] == 8248
                 and abs(timeline["totalSec"]-duration) <= 1/fps,
        "audio": (audio["codec_name"], int(audio["sample_rate"]), audio["channels"]) == ("aac", 48000, 2)
                 and abs(float(audio["duration"])-duration) <= 1/fps,
        "levels": -24 <= qa["audio"]["mean_volume_db"] <= -14 and qa["audio"]["max_volume_db"] <= -0.3,
        "waveforms": lag < 1000/fps,
        "no_blanks": levels["blank_frames"] == 0,
        "expert_matrix": all(row["separated"] for row in grid),
    }
    summary = {"pass": all(gates.values()), "file": str(movie), "gates": gates, "duration_sec": duration,
               "timing": cues, "video": qa["video"], "picture_scan": levels, "audio": qa["audio"],
               "max_abs_voice_lag_ms": lag, "sync_method": "1 s x 3 per source at 8 kHz, +/-250 ms",
               "sync": voices, "matrix": grid, "highlight_frames": highlights(movie, work, board)}
    (work/"verification.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps({k: v for k, v in summary.items() if k not in ("sync", "matrix")}, indent=2))
    require(summary["pass"], "One or more delivery checks failed")


if __name__ == "__main__":
    main(*(Path(x).resolve() for x in sys.argv[1:]))
