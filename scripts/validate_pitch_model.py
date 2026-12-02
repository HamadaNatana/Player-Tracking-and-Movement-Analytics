#!/usr/bin/env python3
"""Run one pitch-pose checkpoint inference and report calibration quality."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from soccer_demo.pitch import estimate_homography, load_landmarks, predict_landmarks


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True, help="representative soccer frame")
    parser.add_argument("--model", type=Path, default=Path("best.pt"), help="pitch-pose .pt checkpoint")
    parser.add_argument("--device", default="cpu", help="Ultralytics device (cpu, mps, or CUDA index)")
    args = parser.parse_args(argv)
    if not args.image.is_file():
        parser.error(f"image file missing: {args.image}")
    if not args.model.is_file() or args.model.stat().st_size == 0:
        parser.error(f"pitch checkpoint missing or empty: {args.model}")
    if args.model.suffix.lower() != ".pt":
        parser.error("pitch checkpoint must be a local .pt file")

    import cv2
    from ultralytics import YOLO

    try:
        frame = cv2.imread(str(args.image))
        if frame is None:
            raise ValueError(f"cannot decode image: {args.image}")
        model = YOLO(str(args.model), task="pose")
        if model.task != "pose":
            raise ValueError("checkpoint must be a pose model")
        landmarks = load_landmarks()
        predictions = predict_landmarks(model, frame, landmarks, device=args.device)
        homography, calibration = estimate_homography(predictions, landmarks)
        report = {
            "image": str(args.image),
            "model": str(args.model),
            "device": args.device,
            "landmark_order": [landmark["name"] for landmark in landmarks],
            "predictions": predictions,
            "calibration": calibration,
            "homography_image_to_pitch": homography.tolist() if homography is not None else None,
        }
        print(json.dumps(report, indent=2, allow_nan=False))
        return 0 if calibration["valid"] else 2
    except (OSError, ValueError, RuntimeError, ImportError, KeyError, TypeError) as exc:
        print(f"validate_pitch_model: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
