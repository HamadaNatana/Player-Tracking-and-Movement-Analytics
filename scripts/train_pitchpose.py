#!/usr/bin/env python3
"""Train a pitch-pose model and report validation performance per landmark."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
import yaml


IMAGE_SUFFIXES = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
CSV_FIELDS = (
    "index",
    "landmark",
    "visible_ground_truth",
    "predicted",
    "coverage",
    "mean_error_px",
    "median_error_px",
    "pck",
)


def _read_validation_data(data_yaml):
    """Return validation image/label pairs, landmark names, and dataset metadata."""
    data_yaml = data_yaml.resolve()
    config = yaml.safe_load(data_yaml.read_text())
    if not isinstance(config, dict):
        raise ValueError(f"dataset YAML must contain a mapping: {data_yaml}")

    landmarks_path = data_yaml.parent / "landmarks.json"
    landmarks = json.loads(landmarks_path.read_text())
    landmarks = sorted(landmarks, key=lambda item: item["index"])
    names = [item["name"] for item in landmarks]
    if [item["index"] for item in landmarks] != list(range(len(names))):
        raise ValueError(f"landmark indices must be consecutive in {landmarks_path}")

    keypoint_shape = config.get("kpt_shape")
    if not keypoint_shape or int(keypoint_shape[0]) != len(names):
        raise ValueError("dataset kpt_shape does not match landmarks.json")

    dataset_root = Path(config.get("path", data_yaml.parent))
    if not dataset_root.is_absolute():
        dataset_root = data_yaml.parent / dataset_root
    val_entry = config.get("val")
    if not isinstance(val_entry, str):
        raise ValueError("dataset YAML must define val as one image directory")
    val_dir = Path(val_entry)
    if not val_dir.is_absolute():
        val_dir = dataset_root / val_dir
    if not val_dir.is_dir():
        raise ValueError(f"validation image directory is missing: {val_dir}")

    image_paths = sorted(
        path
        for path in val_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not image_paths:
        raise ValueError(f"no validation images found in {val_dir}")

    pairs = []
    for image_path in image_paths:
        parts = list(image_path.parts)
        image_dir_index = next(
            (index for index in range(len(parts) - 1, -1, -1) if parts[index] == "images"),
            None,
        )
        if image_dir_index is None:
            raise ValueError(f"expected validation image path to include 'images': {image_path}")
        parts[image_dir_index] = "labels"
        label_path = Path(*parts).with_suffix(".txt")
        if not label_path.is_file():
            raise ValueError(f"validation label is missing: {label_path}")
        pairs.append((image_path, label_path))

    return pairs, names, config


def _read_label(label_path, keypoint_count):
    """Read one full-image YOLO-pose row as normalized x/y/visibility values."""
    rows = label_path.read_text().splitlines()
    if len(rows) != 1:
        raise ValueError(f"expected one pitch object in {label_path}")
    try:
        values = np.asarray([float(value) for value in rows[0].split()], dtype=float)
    except ValueError as exc:
        raise ValueError(f"non-numeric label value in {label_path}") from exc
    if values.size != 5 + 3 * keypoint_count or not np.all(np.isfinite(values)):
        raise ValueError(f"malformed pose label in {label_path}")
    return values[5:].reshape(keypoint_count, 3)


def _new_keypoint_stats(names):
    return [
        {"name": name, "visible": 0, "predicted": 0, "correct": 0, "errors_px": []}
        for name in names
    ]


def _record_image(stats, ground_truth, predicted_xy, image_shape, pck_threshold):
    """Accumulate visible-point errors; missing predictions count as PCK failures."""
    height, width = image_shape
    diagonal = math.hypot(width, height)
    for index, (x, y, visibility) in enumerate(ground_truth):
        if visibility <= 0:
            continue
        metric = stats[index]
        metric["visible"] += 1
        if predicted_xy is None or index >= len(predicted_xy):
            continue
        point = predicted_xy[index]
        if not np.all(np.isfinite(point)):
            continue
        error_px = float(
            np.hypot(point[0] - x * width, point[1] - y * height)
        )
        metric["predicted"] += 1
        metric["errors_px"].append(error_px)
        if error_px <= pck_threshold * diagonal:
            metric["correct"] += 1


def _summarize_keypoints(stats):
    summaries = []
    for index, metric in enumerate(stats):
        visible = metric["visible"]
        errors = metric["errors_px"]
        summaries.append({
            "index": index,
            "landmark": metric["name"],
            "visible_ground_truth": visible,
            "predicted": metric["predicted"],
            "coverage": metric["predicted"] / visible if visible else None,
            "mean_error_px": float(np.mean(errors)) if errors else None,
            "median_error_px": float(np.median(errors)) if errors else None,
            "pck": metric["correct"] / visible if visible else None,
        })
    return summaries


def _best_pose_points(result):
    """Return keypoint coordinates for the highest-confidence detected pitch."""
    if result.boxes is None or result.keypoints is None or len(result.boxes) == 0:
        return None
    confidences = result.boxes.conf
    best_index = int(confidences.argmax().item()) if confidences is not None else 0
    coordinates = result.keypoints.xy
    if coordinates is None or best_index >= len(coordinates):
        return None
    return coordinates[best_index].detach().cpu().numpy()


def evaluate_per_keypoint(model, image_label_pairs, names, imgsz, batch, device, conf, pck_threshold):
    """Run inference and return per-landmark validation metrics."""
    stats = _new_keypoint_stats(names)
    pitch_detections = 0
    for start in range(0, len(image_label_pairs), batch):
        current_pairs = image_label_pairs[start:start + batch]
        results = model.predict(
            source=[str(image) for image, _ in current_pairs],
            imgsz=imgsz,
            batch=batch,
            device=device,
            conf=conf,
            verbose=False,
        )
        if len(results) != len(current_pairs):
            raise RuntimeError("model returned a different number of predictions than validation images")
        for (image_path, label_path), result in zip(current_pairs, results):
            ground_truth = _read_label(label_path, len(names))
            predicted_xy = _best_pose_points(result)
            if predicted_xy is not None:
                pitch_detections += 1
            _record_image(stats, ground_truth, predicted_xy, result.orig_shape, pck_threshold)

    summaries = _summarize_keypoints(stats)
    visible_total = sum(item["visible_ground_truth"] for item in summaries)
    correct_total = sum(item["pck"] * item["visible_ground_truth"]
                        for item in summaries if item["pck"] is not None)
    return {
        "validation_images": len(image_label_pairs),
        "pitch_detections": pitch_detections,
        "pck_threshold_fraction_of_image_diagonal": pck_threshold,
        "overall_pck": correct_total / visible_total if visible_total else None,
        "per_keypoint": summaries,
    }


def _write_metrics(run_dir, report):
    json_path = run_dir / "per_keypoint_metrics.json"
    json_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    csv_path = run_dir / "per_keypoint_metrics.csv"
    with csv_path.open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(report["per_keypoint"])
    return json_path, csv_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/pitchpose/dataset.yaml"))
    parser.add_argument("--model", default="best.pt", help="initial pitch-pose .pt checkpoint")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu", help="cpu, mps, or a CUDA device such as 0")
    parser.add_argument("--conf", type=float, default=0.001, help="minimum pitch-box confidence at evaluation")
    parser.add_argument("--pck-threshold", type=float, default=0.05,
                        help="PCK radius as a fraction of the image diagonal")
    parser.add_argument("--name", default="pitchpose-per-keypoint")
    args = parser.parse_args(argv)

    if min(args.epochs, args.imgsz, args.batch) <= 0:
        parser.error("epochs, imgsz, and batch must be positive")
    if not 0 <= args.conf <= 1 or not 0 < args.pck_threshold <= 1:
        parser.error("conf must be in [0, 1] and pck-threshold must be in (0, 1]")
    if not args.name or Path(args.name).name != args.name or args.name in (".", ".."):
        parser.error("name must be one directory name")
    if not args.data.is_file():
        parser.error(f"dataset YAML missing: {args.data}")
    if Path(args.model).suffix.lower() != ".pt":
        parser.error("model must be a YOLO pose .pt checkpoint")
    try:
        pairs, names, config = _read_validation_data(args.data)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))

    keypoint_shape = config.get("kpt_shape")
    if not keypoint_shape or int(keypoint_shape[0]) != len(names):
        parser.error("dataset kpt_shape does not match landmarks.json")
    run_dir = Path("runs/pose") / args.name
    if run_dir.exists():
        parser.error(f"run already exists: {run_dir}; choose another --name")

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(f"ultralytics is required: {exc}") from exc

    model = YOLO(args.model, task="pose")
    if model.task != "pose":
        parser.error(f"initial checkpoint is not a pose model: {args.model}")
    model_keypoint_shape = model.model.yaml.get("kpt_shape")
    if model_keypoint_shape and int(model_keypoint_shape[0]) != len(names):
        parser.error(
            f"checkpoint has {model_keypoint_shape[0]} keypoints; dataset has {len(names)}"
        )

    run_dir.mkdir(parents=True)
    model.train(
        data=str(args.data.resolve()),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=str(run_dir.parent.resolve()),
        name=run_dir.name,
        exist_ok=True,
        workers=0,
        plots=False,
        seed=42,
        deterministic=True,
        fliplr=0.0,
        flipud=0.0,
        mosaic=0.0,
    )

    best_checkpoint = run_dir / "weights" / "best.pt"
    if not best_checkpoint.is_file() or best_checkpoint.stat().st_size == 0:
        raise SystemExit(f"training did not create best.pt: {best_checkpoint.resolve()}")
    trained_model = YOLO(str(best_checkpoint), task="pose")
    report = evaluate_per_keypoint(
        trained_model,
        pairs,
        names,
        args.imgsz,
        args.batch,
        args.device,
        args.conf,
        args.pck_threshold,
    )
    report.update({
        "checkpoint": str(best_checkpoint.resolve()),
        "dataset": str(args.data.resolve()),
        "epochs_requested": args.epochs,
        "image_size": args.imgsz,
        "batch_size": args.batch,
        "device": args.device,
    })
    json_path, csv_path = _write_metrics(run_dir, report)

    print(f"checkpoint: {best_checkpoint.resolve()}")
    print(f"validation images: {report['validation_images']}; pitch detections: {report['pitch_detections']}")
    print(f"overall PCK@{args.pck_threshold:g} image diagonal: {report['overall_pck']:.4f}")
    print(f"{'idx':>3}  {'landmark':<38} {'visible':>7} {'coverage':>9} {'mean px':>9} {'median px':>10} {'PCK':>7}")
    for metric in report["per_keypoint"]:
        format_value = lambda value: f"{value:.4f}" if value is not None else "n/a"
        print(
            f"{metric['index']:>3}  {metric['landmark']:<38} "
            f"{metric['visible_ground_truth']:>7} "
            f"{format_value(metric['coverage']):>9} "
            f"{format_value(metric['mean_error_px']):>9} "
            f"{format_value(metric['median_error_px']):>10} "
            f"{format_value(metric['pck']):>7}"
        )
    print(f"metrics: {json_path.resolve()} and {csv_path.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
