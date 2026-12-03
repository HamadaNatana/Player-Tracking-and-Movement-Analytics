#!/usr/bin/env python3
"""Check pitch-pose predictions on evenly spaced frames from a video."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from soccer_demo.pitch import decode_landmarks, estimate_homography, load_landmarks


def _sample_indices(frame_count, sample_count):
    if sample_count == 1:
        return [frame_count // 2]
    return [round(index * (frame_count - 1) / (sample_count - 1))
            for index in range(sample_count)]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=Path("soccer_demo/sample-normalized.mp4"))
    parser.add_argument("--model", type=Path, default=Path("best.pt"), help="pitch-pose .pt checkpoint")
    parser.add_argument("--frames", type=int, default=4, help="number of evenly spaced frames to inspect")
    parser.add_argument("--confidence", type=float, default=0.01,
                        help="minimum pitch-object confidence (default: 0.01)")
    parser.add_argument("--landmark-confidence", type=float, default=0.25,
                        help="minimum keypoint confidence to report")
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

    import cv2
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
            box_scores = result.boxes.conf if result.boxes is not None else None
            object_confidence = (
                float(box_scores.max().item()) if box_scores is not None and len(box_scores) else None
            )
            predictions = decode_landmarks(
                result, landmarks, min_confidence=args.landmark_confidence,
            )
            homography, calibration = estimate_homography(predictions, landmarks)
            reports.append({
                "frame_index": frame_index,
                "pitch_detections": len(result.boxes) if result.boxes is not None else 0,
                "best_pitch_confidence": object_confidence,
                "landmarks_above_threshold": len(predictions),
                "predictions": predictions,
                "calibration": calibration,
                "homography_image_to_pitch": homography.tolist() if homography is not None else None,
            })

        report = {
            "video": str(args.video),
            "model": str(args.model),
            "device": args.device,
            "confidence": args.confidence,
            "landmark_confidence": args.landmark_confidence,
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