"""Single-frame MPS detection with a persistent CPU BoT-SORT tracker."""

from collections import Counter
from importlib.metadata import version
import json
import math
import time
from types import SimpleNamespace
from uuid import uuid4

from .identity import IdentityAssociator
from .io import timestamps, write_json
from .movement import MovementTracker
from .pitch import estimate_homography, load_landmarks, predict_landmarks, project_point
from .smoothing import smooth_observations


TRACKER_CONFIG = {
    "tracker_type": "botsort", "track_high_thresh": 0.25, "track_low_thresh": 0.1,
    "new_track_thresh": 0.25, "track_buffer": 30, "match_thresh": 0.8,
    "fuse_score": True, "gmc_method": "sparseOptFlow", "with_reid": False,
    "proximity_thresh": 0.5, "appearance_thresh": 0.8, "model": "auto",
}


def frame_record(frame_index, timestamp, boxes, tracks, names, width, height,
                 homography=None, calibration=None):
    """Keep every raw detection; BoT-SORT's last column maps to its input index."""
    ids = {int(track[-1]): int(track[4]) for track in tracks}
    detections = []
    for index, (box, confidence, class_id) in enumerate(zip(boxes.xyxy, boxes.conf, boxes.cls)):
        class_id = int(class_id)
        if names[class_id] not in {"player", "goalkeeper", "referee"}:
            raise ValueError("unexpected class in tracked detections")
        x1, y1, x2, y2 = map(float, box)
        confidence = float(confidence)
        if not all(math.isfinite(n) for n in (x1, y1, x2, y2, confidence)) or not 0 <= confidence <= 1:
            raise ValueError("detector returned invalid coordinates or confidence")
        x1, x2 = max(0.0, min(width, x1)), max(0.0, min(width, x2))
        y1, y2 = max(0.0, min(height, y1)), max(0.0, min(height, y2))
        if x2 <= x1 or y2 <= y1:
            raise ValueError("detector returned a degenerate box")
        detection = {
            "tracker_id": ids.get(index), "track_id": ids.get(index),
            "class_id": class_id, "class_name": names[class_id],
            "confidence": confidence, "bbox_xyxy": [x1, y1, x2, y2], "jersey_color_lab": None,
        }
        if calibration is not None:
            detection["pitch_xy_m"] = project_point(((x1 + x2) / 2, y2), homography)
        detections.append(detection)
    record = {"frame_index": frame_index, "timestamp_seconds": timestamp, "detections": detections}
    if calibration is not None:
        record["pitch_calibration"] = calibration
    return record


def export_tracks(video, checkpoint, output, report, max_frames=None, grass_filter=True,
                  pitch_checkpoint=None, device="mps"):
    import cv2
    import torch
    from ultralytics import YOLO
    from ultralytics.trackers.bot_sort import BOTSORT
    from .teams import assign_teams, sample_jerseys

    started = time.perf_counter()
    metadata = report["input"]
    if metadata["variable_frame_timing"]:
        raise ValueError("tracking requires constant frame timing")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS became unavailable; no CPU fallback was run")
    model = YOLO(str(checkpoint), task="detect").to(device)
    names = {int(key): value for key, value in model.names.items()}
    classes = [key for key, value in names.items() if value in {"player", "goalkeeper", "referee"}]
    pitch_model = None
    landmarks = None
    movement = None
    identity_associator = IdentityAssociator()
    if pitch_checkpoint is not None:
        pitch_model = YOLO(str(pitch_checkpoint), task="pose").to(device)
        if pitch_model.task != "pose":
            raise ValueError("pitch checkpoint must be a pose model")
        landmarks = load_landmarks()
        movement = MovementTracker()
    tracker = BOTSORT(SimpleNamespace(**TRACKER_CONFIG))
    capture = cv2.VideoCapture(str(video))
    times = timestamps(video)
    target = min(max_frames, metadata["frame_count"]) if max_frames else metadata["frame_count"]
    device_label = device.upper() if device in {"cpu", "mps"} else f"CUDA:{device}"
    counts = Counter(frames=0, detections=0, empty_frames=0, detections_without_id=0,
                     calibrated_frames=0, uncalibrated_frames=0)
    classes_seen, tracks_seen = Counter(), Counter()
    last_sample = {}
    partial = output / "observations.jsonl.partial"
    try:
        with partial.open("x") as stream:
            for frame_index in range(target):
                ok, frame = capture.read()
                if not ok or frame is None:
                    raise RuntimeError(f"video decode failed at frame {frame_index}; output remains partial")
                if frame.shape[:2] != (metadata["height"], metadata["width"]):
                    raise ValueError("video dimensions changed during decoding")
                timestamp = next(times, None)
                if timestamp is None:
                    raise RuntimeError("video has fewer timestamps than decoded frames")
                result = model.predict(
                    frame, device=device, batch=1, imgsz=640, conf=0.1, iou=0.7,
                    classes=classes, save=False, verbose=False)[0]
                if next(model.model.parameters()).device.type != device:
                    raise RuntimeError(f"model left {device}; stopping")
                boxes = result.boxes.cpu().numpy()
                # Update even on empty frames so lost tracks age and camera motion stays current.
                tracks = tracker.update(boxes, frame)
                homography = None
                calibration = None
                if pitch_model is not None:
                    predictions = predict_landmarks(pitch_model, frame, landmarks, device=device)
                    if next(pitch_model.model.parameters()).device.type != device:
                        raise RuntimeError(f"pitch model left {device}; stopping")
                    homography, calibration = estimate_homography(predictions, landmarks)
                    counts["calibrated_frames" if calibration["valid"] else "uncalibrated_frames"] += 1
                record = frame_record(frame_index, timestamp, boxes, tracks, names,
                                      metadata["width"], metadata["height"],
                                      homography=homography, calibration=calibration)
                identity_summary = identity_associator.associate(
                    record["detections"], frame, timestamp
                )
                if movement is not None:
                    for detection in record["detections"]:
                        detection.update(movement.update(detection, timestamp))
                sample_jerseys(frame, record, last_sample, grass_filter)
                stream.write(json.dumps(record, allow_nan=False) + "\n")
                counts["frames"] += 1
                counts["detections"] += len(record["detections"])
                counts["empty_frames"] += not record["detections"]
                for detection in record["detections"]:
                    classes_seen[detection["class_name"]] += 1
                    track_id = detection["track_id"]
                    if track_id is None:
                        counts["detections_without_id"] += 1
                    else:
                        tracks_seen[track_id] += 1
                if (frame_index + 1) % 30 == 0:
                    print(f"Tracked {frame_index + 1}/{target} frames on {device_label}", flush=True)
            if target == metadata["frame_count"]:
                ok, _ = capture.read()
                if ok or next(times, None) is not None:
                    raise RuntimeError("decoded frame count differs from preflight metadata")
        if device == "mps":
            torch.mps.synchronize()
    finally:
        capture.release()
        times.close()
    partial.replace(output / "observations.jsonl")
    smoothing = smooth_observations(output / "observations.jsonl")
    run_id = str(uuid4())
    teams = assign_teams(output / "observations.jsonl", run_id, grass_filter)
    write_json(output / "teams.json", teams)
    print(f"Team assignment: {teams['status']}; coverage={teams['metrics']['assignment_coverage']}", flush=True)
    summary = {
        "schema_version": 1, "stage": "team_assigned_observations", "run_id": run_id,
        "input": metadata, "model": {**report["model"], "confidence_threshold": 0.1, "iou_threshold": 0.7},
        "pitch_model": report.get("pitch_model"),
        "tracker": TRACKER_CONFIG,
        "identity_association": identity_summary,
        "conventions": {
            "frame_index": "zero-based decoded frame index",
            "timestamp_seconds": "source presentation timestamp in seconds (not wall time)",
            "bbox_xyxy": "float pixels: left, top, right, bottom; origin top-left; clipped to image bounds",
            "track_id": "stable run-local identity; null means no tracker ID was assigned",
            "tracker_id": "raw BoT-SORT ID before video-only identity association",
            "jersey_color_lab": "sampled OpenCV 8-bit Lab (L,a,b); null means unsampled or unusable",
            "pitch_xy_m": "player foot-point in pitch meters, or null when frame calibration is unavailable",
            "speed_mps": "distance between accepted pitch positions divided by source timestamp interval",
            "cumulative_distance_m": "accepted per-track pitch distance; gaps and implausible jumps are not counted",
            "observations": "one JSON line per frame, including frames with an empty detections list",
        },
        "movement_configuration": ({"max_gap_seconds": movement.max_gap_seconds,
                                    "max_speed_mps": movement.max_speed_mps}
                                   if movement is not None else None),
        "smoothing": smoothing,
        "processing": {**counts, "unique_tracks": len(tracks_seen),
                       "tracks_seen_multiple_frames": sum(n > 1 for n in tracks_seen.values()),
                       "detections_by_class": dict(classes_seen),
                       "complete_clip": target == metadata["frame_count"], "max_frames": max_frames},
        "team_assignment": {"status": teams["status"], **teams["metrics"], **teams["configuration"]},
        "versions": {**report["versions"], "scikit-learn": version("scikit-learn")},
        "preflight_runtime_seconds": report["runtime_seconds"],
        "runtime_seconds": time.perf_counter() - started,
    }
    write_json(output / "summary.json", summary)
    return summary
