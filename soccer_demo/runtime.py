"""Small runtime preflight; no tracking or full-video model inference."""

from importlib.metadata import version
import os
import platform
import shutil
import time

from .io import command, probe_video
from .pitch import estimate_homography, load_landmarks, predict_landmarks


def check_runtime(video, checkpoint, device="mps", pitch_checkpoint=None):
    started = time.perf_counter()
    if device not in ("mps", "cpu"):
        raise ValueError("device must be 'mps' or 'cpu'")
    for executable in ("ffmpeg", "ffprobe"):
        if not shutil.which(executable):
            raise RuntimeError(f"{executable} is required; install FFmpeg (brew install ffmpeg on macOS)")
    metadata = probe_video(video)
    if metadata["variable_frame_timing"]:
        print("Variable frame timing detected. Before tracking, normalize with:\n"
              + metadata["normalization_command"], flush=True)
    if device == "mps" and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
        raise RuntimeError("unset PYTORCH_ENABLE_MPS_FALLBACK to verify MPS without CPU fallback")
    import cv2
    import torch
    from ultralytics import YOLO

    if device == "mps" and not torch.backends.mps.is_available():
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
        if device == "mps":
            torch.mps.synchronize()
        inference_seconds = time.perf_counter() - inference_start
        actual_device = str(next(model.model.parameters()).device)
        if not actual_device.startswith(device):
            raise RuntimeError(f"model unexpectedly ran on {actual_device}, requested {device}")
        pitch_report = None
        if pitch_checkpoint is not None:
            landmarks = load_landmarks()
            pitch_model = YOLO(str(pitch_checkpoint), task="pose")
            if pitch_model.task != "pose":
                raise ValueError("pitch checkpoint must be a pose model")
            pitch_model.to(device)
            pitch_start = time.perf_counter()
            predictions = predict_landmarks(pitch_model, frame, landmarks, device=device)
            _, calibration = estimate_homography(predictions, landmarks)
            torch.mps.synchronize()
            pitch_device = str(next(pitch_model.model.parameters()).device)
            if not pitch_device.startswith(device):
                raise RuntimeError(f"pitch model unexpectedly ran on {pitch_device}, requested {device}")
            pitch_report = {
                "path": os.path.relpath(pitch_checkpoint), "device": pitch_device,
                "task": pitch_model.task, "landmark_count": len(landmarks),
                "checks": {"frames_inferred": 1, **calibration},
                "inference_seconds": time.perf_counter() - pitch_start,
            }
    except (RuntimeError, NotImplementedError) as exc:
        fallback_note = "; no CPU fallback was run" if device == "mps" else ""
        raise RuntimeError(f"checkpoint inference on {device.upper()} failed: {exc}{fallback_note}") from exc
    return {
        "schema_version": 1, "stage": "runtime_check", "input": metadata,
        "model": {"path": os.path.relpath(checkpoint), "class_names": names,
                  "selected_class_ids": classes, "device": actual_device, "imgsz": 640, "batch": 1},
        "pitch_model": pitch_report,
        "checks": {"frames_inferred": 1, "detections": len(result.boxes),
                   "inference_seconds": inference_seconds},
        "versions": {"python": platform.python_version(), "platform": platform.platform(),
                     **{name: version(name) for name in (
                         "torch", "torchvision", "ultralytics", "opencv-python", "numpy", "PyYAML")},
                     **{name: command([name, "-version"]).splitlines()[0]
                        for name in ("ffmpeg", "ffprobe")}},
        "runtime_seconds": time.perf_counter() - started,
    }
