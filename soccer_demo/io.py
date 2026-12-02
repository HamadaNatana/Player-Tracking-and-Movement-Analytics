"""Streaming timestamps and JSON output for the video pipeline."""

from fractions import Fraction
import json
from os.path import relpath
from pathlib import Path
import shlex
import math
import subprocess


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def timestamps(video):
    """Yield presentation times in seconds, in decoded frame order."""
    with subprocess.Popen([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "frame=best_effort_timestamp_time", "-of", "csv=p=0", str(video)
    ], stdout=subprocess.PIPE, text=True) as process:
        previous = None
        try:
            for line in process.stdout:
                value = line.strip().split(",")[0]
                if not value:
                    continue
                try:
                    timestamp = float(value)
                except ValueError as exc:
                    raise ValueError("video has a missing frame timestamp") from exc
                if not math.isfinite(timestamp) or (previous is not None and timestamp <= previous):
                    raise ValueError("video timestamps must be finite and strictly increasing")
                yield timestamp
                previous = timestamp
            if process.wait():
                raise RuntimeError("ffprobe failed while reading timestamps")
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait()


def command(args):
    result = subprocess.run(args, capture_output=True, text=True, check=False)
    if result.returncode:
        raise RuntimeError(f"{args[0]} failed: {result.stderr.strip()}")
    return result.stdout

def probe_video(path):
    """Read stream metadata and scan presentation times with constant memory."""
    path = Path(relpath(path))
    raw = json.loads(command([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,avg_frame_rate,r_frame_rate,time_base,start_time,duration,nb_frames:stream_tags=rotate:stream_side_data=rotation",
        "-of", "json", str(path)]))
    if not raw.get("streams"):
        raise ValueError("input has no video stream")
    stream = raw["streams"][0]
    try:
        fps = float(Fraction(stream["avg_frame_rate"]))
        tick = float(Fraction(stream["time_base"]))
        width, height = int(stream["width"]), int(stream["height"])
        duration = float(stream["duration"])
    except (KeyError, ValueError, ZeroDivisionError) as exc:
        raise ValueError("video needs valid dimensions, duration, frame rate, and time base") from exc
    if min(width, height, fps, tick, duration) <= 0 or not all(
            math.isfinite(n) for n in (fps, tick, duration)):
        raise ValueError("video metadata contains invalid dimensions or timing")
    rotations = [float(s.get("rotation", 0)) for s in stream.get("side_data_list", [])]
    rotations.append(float(stream.get("tags", {}).get("rotate", 0)))
    if any(r % 360 for r in rotations):
        raise ValueError("rotated video is unsupported; normalize its orientation with FFmpeg first")
    count, first, previous, min_delta, max_delta = 0, None, None, None, None
    for timestamp in timestamps(path):
        if previous is not None:
            delta = timestamp - previous
            min_delta = delta if min_delta is None else min(min_delta, delta)
            max_delta = delta if max_delta is None else max(max_delta, delta)
        if first is None:
            first = timestamp
        previous = timestamp
        count += 1
    if not count:
        raise ValueError("video contains no timestamped frames")
    variable = count > 1 and max_delta - min_delta > tick * 1.1
    normalization = None
    if variable:
        normalization = shlex.join([
            "ffmpeg", "-n", "-i", str(path), "-map", "0:v:0", "-vf", "fps=30",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(path.with_name(path.stem + "-cfr.mp4"))])
    return {
        "path": str(path), "width": width, "height": height,
        "duration_seconds": duration, "frame_count": count,
        "declared_frame_count": stream.get("nb_frames"),
        "average_fps": fps, "average_frame_rate": stream["avg_frame_rate"],
        "nominal_frame_rate": stream["r_frame_rate"], "time_base": stream["time_base"],
        "first_timestamp_seconds": first, "last_timestamp_seconds": previous,
        "min_frame_interval_seconds": min_delta, "max_frame_interval_seconds": max_delta,
        "variable_frame_timing": variable, "normalization_command": normalization,
    }
