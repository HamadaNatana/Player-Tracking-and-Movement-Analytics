#!/usr/bin/env python3
"""Check pitch-pose predictions on evenly spaced frames from a video."""

import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from soccer_demo.pitch import decode_landmarks, estimate_homography, load_landmarks


def _sample_indices(frame_count, sample_count):
    if sample_count == 1:
        return [frame_count // 2]
    return [round(index * (frame_count - 1) / (sample_count - 1))
            for index in range(sample_count)]


def _as_numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return value


def _raw_keypoints(result, landmarks):
    keypoints = getattr(result, "keypoints", None)
    if keypoints is None or keypoints.conf is None:
        return None, None, [], None
    coordinates = _as_numpy(keypoints.xy)
    confidences = _as_numpy(keypoints.conf)
    if coordinates.shape[1:] != (len(landmarks), 2):
        raise ValueError("pitch checkpoint returned an unexpected keypoint shape")
    if confidences.shape != coordinates.shape[:2]:
        raise ValueError("pitch checkpoint returned mismatched keypoint confidences")
    if coordinates.shape[0] == 0:
        return None, None, [], None

    boxes = getattr(result, "boxes", None)
    box_confidences = getattr(boxes, "conf", None) if boxes is not None else None
    box_coordinates = getattr(boxes, "xyxy", None) if boxes is not None else None
    if box_confidences is not None:
        box_confidences = _as_numpy(box_confidences).reshape(-1)
        if len(box_confidences) != coordinates.shape[0]:
            raise ValueError("pitch checkpoint returned mismatched box and keypoint counts")
        best_index = int(box_confidences.argmax())
        object_confidence = float(box_confidences[best_index])
    elif coordinates.shape[0] == 1:
        best_index = 0
        object_confidence = None
    else:
        raise ValueError("cannot select a pitch box without box confidence scores")

    box = None
    if box_coordinates is not None:
        box = [float(value) for value in _as_numpy(box_coordinates)[best_index]]

    raw = []
    for index, (landmark, point, confidence) in enumerate(
            zip(landmarks, coordinates[best_index], confidences[best_index])):
        x, y, confidence = float(point[0]), float(point[1]), float(confidence)
        finite = all(math.isfinite(value) for value in (x, y, confidence))
        raw.append({
            "index": index,
            "name": landmark["name"],
            "x_px": x if finite else None,
            "y_px": y if finite else None,
            "confidence": confidence if finite else None,
        })
    return best_index, object_confidence, raw, box


def _write_overlay(frame, frame_index, raw_landmarks, box, object_confidence,
                   landmark_confidence, output_path, cv2, np):
    height, width = frame.shape[:2]
    if box is not None:
        left, top, right, bottom = map(round, box)
        cv2.rectangle(frame, (left, top), (right, bottom), (255, 220, 0), 2)
        label = f"pitch box {object_confidence:.3f}" if object_confidence is not None else "pitch box"
        cv2.putText(frame, label, (max(0, left), max(20, top - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 220, 0), 2, cv2.LINE_AA)

    for point in raw_landmarks:
        x, y, confidence = point["x_px"], point["y_px"], point["confidence"]
        if (x is None or y is None or confidence is None
                or not (0 <= x < width and 0 <= y < height)):
            continue
        color = (40, 220, 40) if confidence >= landmark_confidence else (0, 150, 255)
        center = (round(x), round(y))
        cv2.circle(frame, center, 5, color, -1)
        cv2.putText(frame, str(point["index"]), (center[0] + 5, center[1] - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

    panel_width = 530
    canvas = np.zeros((height, width + panel_width, 3), dtype=np.uint8)
    canvas[:, :width] = frame
    canvas[:, width:] = (28, 31, 35)
    cv2.putText(canvas, f"Frame {frame_index}: raw keypoints", (width + 14, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.57, (245, 245, 245), 1, cv2.LINE_AA)
    cv2.putText(canvas, "green = above landmark threshold; orange = below", (width + 14, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1, cv2.LINE_AA)
    for point in raw_landmarks:
        y = 73 + point["index"] * 25
        color = ((40, 220, 40) if point["confidence"] is not None
                 and point["confidence"] >= landmark_confidence else (0, 150, 255))
        if point["confidence"] is None:
            text = f"{point['index']:02d} {point['name']}: non-finite"
        else:
            text = (f"{point['index']:02d} {point['name']}: "
                    f"({point['x_px']:.1f}, {point['y_px']:.1f}) "
                    f"conf={point['confidence']:.3f}")
        cv2.putText(canvas, text, (width + 14, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.37, color, 1, cv2.LINE_AA)
    if not raw_landmarks:
        cv2.putText(canvas, "No pitch pose detected", (width + 14, 82),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (245, 245, 245), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(output_path), canvas):
        raise RuntimeError(f"could not write overlay image: {output_path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=Path("soccer_demo/sample-normalized.mp4"))
    parser.add_argument("--model", type=Path, default=Path("best.pt"), help="pitch-pose .pt checkpoint")
    parser.add_argument("--frames", type=int, default=4, help="number of evenly spaced frames to inspect")
    parser.add_argument("--confidence", type=float, default=0.01,
                        help="minimum pitch-object confidence (default: 0.01)")
    parser.add_argument("--landmark-confidence", type=float, default=0.25,
                        help="minimum keypoint confidence to report")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/pitch-frame-inspection"),
                        help="new directory for annotated frame images")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="cpu", help="Ultralytics device (cpu, mps, or CUDA index)")
    args = parser.parse_args(argv)

    if not args.video.is_file():
        parser.error(f"video file missing: {args.video}")
    if not args.model.is_file() or args.model.stat().st_size == 0:
        parser.error(f"pitch checkpoint missing or empty: {args.model}")
    if args.model.suffix.lower() != ".pt":
        parser.error("pitch checkpoint must be a local .pt file")
    if args.frames < 1 or args.imgsz < 1:
        parser.error("frames and imgsz must be positive")
    if not 0 <= args.confidence <= 1 or not 0 <= args.landmark_confidence <= 1:
        parser.error("confidence thresholds must be between zero and one")
    if args.output_dir.exists():
        parser.error(f"output directory already exists: {args.output_dir}; choose a new path")

    import cv2
    import numpy as np
    from ultralytics import YOLO

    try:
        capture = cv2.VideoCapture(str(args.video))
        if not capture.isOpened():
            raise ValueError(f"cannot open video: {args.video}")
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count < 1:
            raise ValueError(f"video has no readable frames: {args.video}")
        if args.frames > frame_count:
            raise ValueError(f"requested {args.frames} frames, but video has only {frame_count}")
        args.output_dir.mkdir(parents=True)

        model = YOLO(str(args.model), task="pose")
        if model.task != "pose":
            raise ValueError("checkpoint must be a pose model")
        landmarks = load_landmarks()
        reports = []

        for frame_index in _sample_indices(frame_count, args.frames):
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = capture.read()
            if not ok or frame is None:
                raise ValueError(f"cannot decode video frame {frame_index}")
            result = model.predict(
                frame,
                device=args.device,
                imgsz=args.imgsz,
                conf=args.confidence,
                verbose=False,
                save=False,
            )[0]
            top_box_index, object_confidence, raw_landmarks, top_box = _raw_keypoints(result, landmarks)
            predictions = decode_landmarks(
                result, landmarks, min_confidence=args.landmark_confidence,
            )
            homography, calibration = estimate_homography(predictions, landmarks)
            overlay_path = args.output_dir / f"frame-{frame_index:06d}.jpg"
            _write_overlay(frame.copy(), frame_index, raw_landmarks, top_box,
                           object_confidence, args.landmark_confidence, overlay_path, cv2, np)
            reports.append({
                "frame_index": frame_index,
                "pitch_detections": len(result.boxes) if result.boxes is not None else 0,
                "top_pitch_box_index": top_box_index,
                "best_pitch_confidence": object_confidence,
                "raw_keypoints": raw_landmarks,
                "landmarks_above_threshold": len(predictions),
                "predictions": predictions,
                "calibration": calibration,
                "homography_image_to_pitch": homography.tolist() if homography is not None else None,
                "overlay": str(overlay_path),
            })

        report = {
            "video": str(args.video),
            "model": str(args.model),
            "device": args.device,
            "confidence": args.confidence,
            "landmark_confidence": args.landmark_confidence,
            "overlay_directory": str(args.output_dir),
            "sampled_frame_indices": [item["frame_index"] for item in reports],
            "frames": reports,
        }
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0 if any(item["calibration"]["valid"] for item in reports) else 2
    except (OSError, ValueError, RuntimeError, ImportError, KeyError, TypeError) as exc:
        print(f"validate_pitch_video: {exc}", file=sys.stderr)
        return 1
    finally:
        if "capture" in locals():
            capture.release()


if __name__ == "__main__":
    raise SystemExit(main())