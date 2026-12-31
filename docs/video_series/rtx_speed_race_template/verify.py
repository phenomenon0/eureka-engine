#!/usr/bin/env python3
"""Extra race checks after stock Video Cortex QA. No OCR or GPU inference."""
import hashlib
import json
import math
import re
import subprocess
import sys
from bisect import bisect_right
from pathlib import Path

import numpy as np


def require(condition, message):
    if not condition:
        raise SystemExit("Race QA failed — " + message)


def walk(nodes):
    for node in nodes:
        yield node
        yield from walk(node.get("children", []))


def at(track, frame):
    """Read step tracks, taking each new value at its keyframe."""
    if not isinstance(track, dict):
        return track
    require(track["easing"] == "step", "a discrete track is being interpolated")
    return track["output"][max(0, bisect_right(track["input"], frame) - 1)]


def export_stills(video, directory, frames, background):
    """Stock QA samples uniformly. Save the actual comparison and both finishes too."""
    picks = "+".join(f"eq(n,{n})" for n in frames)
    graph = (f"[0:v]split[tiles][still];[tiles]select='{picks}',scale=720:-2:flags=lanczos,"
             f"tile=2x2:padding=16:margin=16:color={background}[sheet];"
             f"[still]select='eq(n,{frames[1]})'[cover]")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-filter_complex", graph,
                    "-map", "[sheet]", "-frames:v", "1", str(directory / "highlights.png"),
                    "-map", "[cover]", "-frames:v", "1", str(directory / "comparison.png")],
                   check=True)


def verify(source, directory, video):
    load = lambda path: json.loads(path.read_text())
    data = load(source)
    config = data.get("presentation") or load(Path(__file__).with_name("race_data.json"))["presentation"]
    film = load(directory / "film.json")
    qa = load(directory / "qa_report.json")
    a, v = qa["audio"], qa["video"]
    require(qa["pass"] and qa["decode_ok"] and qa["visual"]["blank_frames"] == 0,
            "qa_frames.py reported a defect")
    require(a["present"] and a["sample_rate"] == "48000" and a["codec"] == "aac",
            "expected 48 kHz AAC")
    require(-22 <= a["mean_volume_db"] <= -15 and a["max_volume_db"] <= -0.5,
            f"mean or peak outside the mastering window — {a}")
    require(v["width"] == v["height"] == 1080 and v["fps"] == "30/1" and
            v["pix_fmt"] == "yuv420p" and v["codec"] == "h264", "delivery format")
    probe = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-of", "json", "-show_entries",
        "stream=codec_type,nb_frames,duration,channels,avg_frame_rate,profile,"
        "color_range,color_space,color_transfer,color_primaries", str(video)]))["streams"]
    aud = next(s for s in probe if s["codec_type"] == "audio")
    vid = next(s for s in probe if s["codec_type"] == "video")
    require(aud["channels"] == 2 and vid["avg_frame_rate"] == v["fps"], "stream metadata")
    require(vid.get("color_range") == "tv" and all(vid.get(k) == "bt709" for k in
            ("color_space", "color_primaries", "color_transfer")), "BT.709 limited range")
    require(not film["audio_map"].get("voice_tracks") and not film["audio_map"].get("voice_wav"),
            "unexpected narration")
    meter = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(video), "-vn",
                            "-af", "ebur128=peak=true:framelog=verbose", "-f", "null", "-"],
                           check=True, stderr=subprocess.PIPE, text=True).stderr
    peak = float(re.search(r"Peak:\s+([-\d.]+) dBFS", meter)[1])
    loudness = float(re.search(r"I:\s+([-\d.]+) LUFS", meter)[1])
    require(peak <= -0.5, "true peak exceeds the mastering limit")

    fps = config["fps"]
    spec = config["frames"]
    names = ("ours", "baseline")
    wall = [data[name]["total_ms"] for name in names]
    first, last = sorted(wall)
    start = spec["hook"]
    split = start + math.ceil(first * fps / 1000)
    resume = split + spec["comparison"]
    finish = resume + math.ceil((last - first) * fps / 1000)
    card = finish + spec["finish"]
    end = card + spec["card"]
    require(int(vid["nb_frames"]) == end and
            all(abs(float(s["duration"]) - end / fps) < 1 / fps for s in (vid, aud)),
            "mismatched trace length, audio or frame count")

    # Derive truth independently from the traces, never from the animated fills.
    clock = [max(0, min(first, (f - start)*1000/fps)) if f < resume
             else min(last, first + (f - resume)*1000/fps) for f in range(card)]
    counts = np.array([[bisect_right(data[k]["timestamps_ms"], t) if f >= start else 0
                        for k in names] for f, t in enumerate(clock)])
    rows, cols = data["grid"]["rows"], data["grid"]["cols"]
    box = config["grid_bounds"]
    require(len(film["scenes"]) == 4, "expected four scenes")
    offset = 0
    sizes = []
    for index, entry in enumerate(film["scenes"]):
        if index:
            require(entry["transition"] == "crossfade" and entry["overlap_prev_frames"] == spec["overlap"],
                    "incorrect scene overlap")
        offset -= entry["overlap_prev_frames"]
        scene = entry["scene"]
        length = scene["canvas"]["duration_frames"]
        nodes = list(walk(scene["nodes"]))
        sizes.extend(n["font_size"] for n in nodes if n["type"] == "text")
        ids = {n["id"]: n for n in nodes if "id" in n}
        for f in range(offset, min(offset + length, card)):
            local = f - offset
            for i, k in enumerate(names):
                n = int(counts[f, i])
                counter = ids[k+"-count"]["counter"]
                timer = ids[k+"-timer"]["counter"]
                require(at(counter["value"], local) == n and counter["decimals"] == 0 and
                        at(scene["shader"]["mouse"][i], local) == n, f"{k} count at frame {f}")
                require(timer["decimals"] == 2 and
                        abs(at(timer["value"], local)*1000 - min(clock[f], wall[i])) <= 5.00001,
                        f"{k} timer at frame {f}")
                for row in range(rows):
                    band = ids.get(f"{k}-band-{row}")
                    width = at(band["transform"]["scale_x"], local) if band else 0
                    require(abs(width*cols - min(cols, max(0, n - row*cols))) < 0.001,
                            f"{k} row {row} at frame {f}")
        offset += length
    require(offset == end and min(sizes) >= 22, "scene duration or text size")

    # Decode every frame. FFmpeg's Y plane retains limited-range code values.
    # Measure each cell at its own center, bottom row first, left to right.
    xs = np.array([cx + box["width"]*((np.arange(cols)+0.5)/cols-0.5)
                   for cx in box["centers"]]).astype(int)
    ys = (box["top"] + box["height"]*(1-(np.arange(rows)+0.5)/rows)).astype(int)
    centers = np.empty((card, 2, rows*cols), np.int16)
    blank = []
    cmd = ["ffmpeg", "-v", "error", "-xerror", "-i", str(video), "-an", "-vf",
           "extractplanes=y", "-pix_fmt", "gray", "-fps_mode", "passthrough", "-f", "rawvideo", "-"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as decoder:
        for f in range(end):
            plane = np.frombuffer(decoder.stdout.read(v["height"] * v["width"]), dtype=np.uint8)
            require(plane.size == v["height"]*v["width"], f"short decode at frame {f}")
            if plane.mean() < 16 + 3*219/255 and plane.std() < 2*219/255:
                blank.append(f)
            if f < card:
                y = plane.reshape(v["height"], v["width"])
                centers[f] = y[ys[:, None], xs[:, None, :]].reshape(2, -1)
        require(not decoder.stdout.read(1) and decoder.wait() == 0, "trailing frames or decode error")

    # Independent controls for each cell come from the empty and full plates.
    # Compare the complete boolean mask, not just its population.
    dark = centers[:start].max(axis=0)
    bright = centers[finish:card].min(axis=0)
    require((bright > dark).all(), "some full cells are indistinguishable from empty cells")
    actual = 2 * centers > (dark + bright)
    expected = np.arange(rows * cols) < counts[:, :, None]
    wrong = np.argwhere(actual != expected)
    require(not blank, f"blank frames {blank}")
    if len(wrong):
        f, lane, token = wrong[0]
        require(False, f"{len(wrong)} cell errors, first at frame {f}, {names[lane]}, token {token+1}")

    picks = [start//2, split + min(6, (resume-split)//2), (finish+card)//2, (card+end)//2]
    export_stills(video, directory, picks, config["palette"]["obsidian"])
    return {
        "pass": True, "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "video": {**v, **{k: val for k, val in vid.items() if k.startswith("color_") or k == "profile"}},
        "frames_decoded": end, "blank_frames": len(blank), "min_font_px": min(sizes),
        "grid_frames": card, "cell_centers_checked": int(actual.size), "cell_mismatches": len(wrong),
        "method": "FFmpeg Y-plane centers vs per-cell midpoint of max empty and min full. "
                  "Expected masks from bisect_right on arrivals. IR timers, counts, rows and both overlap slices checked.",
        "timer_precision_s": 0.01, "audio_channels": aud["channels"], "audio": a,
        "ffmpeg_ebur128": {"integrated_lufs": loudness, "true_peak_dbtp": peak},
        "events": [{"event": label, "frame": f, "recording_ms": round(clock[f], 4),
                    "cells": dict(zip(names, actual[f].sum(axis=1).tolist()))}
                   for label, f in [("start", start), ("first_finish", split), ("resume", resume),
                                    ("before_last_finish", finish-1), ("last_finish", finish)]],
        "end_card_frame": card, "duration_sec": end / fps,
        "highlights_frames": picks, "comparison_frame": picks[1],
    }


if __name__ == "__main__":
    print(json.dumps(verify(*map(Path, sys.argv[1:])), indent=2))
