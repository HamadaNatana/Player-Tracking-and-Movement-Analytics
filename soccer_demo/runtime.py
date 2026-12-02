"""Small runtime preflight; no tracking or full-video model inference."""

from fractions import Fraction
from importlib.metadata import version
import json
import math
import os
import platform
import shlex
import shutil
import subprocess
import time


def command(args):
    result = subprocess.run(args, capture_output=True, text=True, check=False)
    if result.returncode:
        raise RuntimeError(f"{args[0]} failed: {result.stderr.strip()}")
    return result.stdout


def probe_video(path):
    """Read stream metadata and scan presentation times with constant memory."""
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
    # Consume only timestamp lines, never retain decoded frames or all timestamps.
    with subprocess.Popen([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "frame=best_effort_timestamp_time", "-of", "csv=p=0", str(path)
    ], stdout=subprocess.PIPE, text=True) as process:
        for line in process.stdout:
            value = line.strip().split(",")[0]
            if not value:
                continue
            try:
                timestamp = float(value)
            except ValueError as exc:
                process.kill()
                raise ValueError("video has a missing frame timestamp") from exc
            if not math.isfinite(timestamp) or (previous is not None and timestamp <= previous):
                process.kill()
                raise ValueError("video timestamps must be finite and strictly increasing")
            if previous is not None:
                delta = timestamp - previous
                min_delta = delta if min_delta is None else min(min_delta, delta)
                max_delta = delta if max_delta is None else max(max_delta, delta)
            if first is None:
                first = timestamp
            previous = timestamp
            count += 1
        if process.wait():
            raise RuntimeError("ffprobe failed while scanning frame timestamps")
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
        "path": str(path.resolve()), "width": width, "height": height,
        "duration_seconds": duration, "frame_count": count,
        "declared_frame_count": stream.get("nb_frames"),
        "average_fps": fps, "average_frame_rate": stream["avg_frame_rate"],
        "nominal_frame_rate": stream["r_frame_rate"], "time_base": stream["time_base"],
        "first_timestamp_seconds": first, "last_timestamp_seconds": previous,
        "min_frame_interval_seconds": min_delta, "max_frame_interval_seconds": max_delta,
        "variable_frame_timing": variable, "normalization_command": normalization,
    }


def check_runtime(video, checkpoint, device="mps"):
    started = time.perf_counter()
    if device != "mps":
        raise ValueError("this runtime check requires device=mps")
    for executable in ("ffmpeg", "ffprobe"):
        if not shutil.which(executable):
            raise RuntimeError(f"{executable} is required; install FFmpeg (brew install ffmpeg on macOS)")
    metadata = probe_video(video)
    if metadata["variable_frame_timing"]:
        print("Variable frame timing detected. Before tracking, normalize with:\n"
              + metadata["normalization_command"], flush=True)
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
        raise RuntimeError("unset PYTORCH_ENABLE_MPS_FALLBACK to verify MPS without CPU fallback")
    import cv2
    import torch
    from ultralytics import YOLO

    if not torch.backends.mps.is_available():
        raise RuntimeError(f"MPS is unavailable (PyTorch MPS built={torch.backends.mps.is_built()}). "
                           "Check Apple Silicon/macOS and the PyTorch installation; no CPU fallback was run.")
    capture = cv2.VideoCapture(str(video))
    try:
        ok, frame = capture.read()
    finally:
        capture.release()
    if not ok or frame is None:
        raise ValueError("cannot decode the first video frame")
    if frame.shape[:2] != (metadata["height"], metadata["width"]):
        raise ValueError("decoded frame dimensions differ from input metadata")
    try:
        model = YOLO(str(checkpoint), task="detect")
        if model.task != "detect":
            raise ValueError("checkpoint must be an object detection model")
        names = {int(key): name for key, name in model.names.items()}
        missing = {"player", "goalkeeper", "referee"} - set(names.values())
        if missing:
            raise ValueError(f"checkpoint missing required classes: {', '.join(sorted(missing))}")
        classes = [key for key, name in names.items() if name in {"player", "goalkeeper", "referee"}]
        model.to(device)
        inference_start = time.perf_counter()
        result = model.predict(frame, device=device, batch=1, imgsz=640,
                               classes=classes, save=False, verbose=False)[0]
        torch.mps.synchronize()
        inference_seconds = time.perf_counter() - inference_start
        actual_device = str(next(model.model.parameters()).device)
        if not actual_device.startswith("mps"):
            raise RuntimeError(f"model unexpectedly ran on {actual_device}")
    except (RuntimeError, NotImplementedError) as exc:
        raise RuntimeError(f"checkpoint inference on MPS failed: {exc}; no CPU fallback was run") from exc
    return {
        "schema_version": 1, "stage": "runtime_check", "input": metadata,
        "model": {"path": str(checkpoint.resolve()), "class_names": names,
                  "selected_class_ids": classes, "device": actual_device, "imgsz": 640, "batch": 1},
        "checks": {"frames_inferred": 1, "detections": len(result.boxes),
                   "inference_seconds": inference_seconds},
        "versions": {"python": platform.python_version(), "platform": platform.platform(),
                     **{name: version(name) for name in (
                         "torch", "torchvision", "ultralytics", "opencv-python", "numpy", "PyYAML")},
                     **{name: command([name, "-version"]).splitlines()[0]
                        for name in ("ffmpeg", "ffprobe")}},
        "runtime_seconds": time.perf_counter() - started,
    }
