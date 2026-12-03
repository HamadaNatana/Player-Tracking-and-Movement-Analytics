"""Pitch-landmark inference and image-to-pitch homography helpers."""

import json
import math
from pathlib import Path

import numpy as np


DEFAULT_LANDMARKS = Path(__file__).resolve().parents[1] / "data/pitchpose/landmarks.json"
MIN_LANDMARK_CONFIDENCE = 0.25
PITCH_OBJECT_CONFIDENCE = 0.001
RANSAC_THRESHOLD_METERS = 1.5
MIN_RANSAC_INLIERS = 4  # edited
MIN_PITCH_SPREAD_METERS = 3.0


def load_landmarks(path=DEFAULT_LANDMARKS):
    """Load the ordered keypoint names and pitch coordinates used to train the model."""
    data = json.loads(Path(path).read_text())
    if not isinstance(data, list) or not data:
        raise ValueError(f"landmark file must contain a non-empty list: {path}")
    landmarks = []
    for index, item in enumerate(data):
        if not isinstance(item, dict) or item.get("index") != index:
            raise ValueError("landmark indices must be consecutive and ordered from zero")
        name, x, y = item.get("name"), item.get("x_m"), item.get("y_m")
        if (not isinstance(name, str) or not name
                or not isinstance(x, (int, float)) or not isinstance(y, (int, float))
                or not math.isfinite(x) or not math.isfinite(y)):
            raise ValueError(f"invalid landmark definition at index {index}")
        landmarks.append({"index": index, "name": name, "x_m": float(x), "y_m": float(y)})
    if len({landmark["name"] for landmark in landmarks}) != len(landmarks):
        raise ValueError("landmark names must be unique")
    return landmarks


def _to_numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def decode_landmarks(result, landmarks, min_confidence=MIN_LANDMARK_CONFIDENCE):
    """Decode one Ultralytics pose result into named, confident image-space points."""
    if not 0 <= min_confidence <= 1:
        raise ValueError("min_confidence must be between zero and one")
    keypoints = getattr(result, "keypoints", None)
    if keypoints is None:
        return []
    coordinates = _to_numpy(keypoints.xy)
    confidence = getattr(keypoints, "conf", None)
    if confidence is None:
        raise ValueError("pitch checkpoint did not return keypoint confidence scores")
    confidence = _to_numpy(confidence)
    if coordinates.ndim != 3 or coordinates.shape[2] != 2:
        raise ValueError("pitch checkpoint returned invalid keypoint coordinates")
    if coordinates.shape[1] != len(landmarks):
        raise ValueError(
            f"pitch checkpoint returned {coordinates.shape[1]} landmarks; "
            f"{len(landmarks)} are defined"
        )
    if confidence.shape != coordinates.shape[:2]:
        raise ValueError("pitch checkpoint returned mismatched keypoint confidence scores")
    if coordinates.shape[0] == 0:
        return []

    boxes = getattr(result, "boxes", None)
    box_confidence = getattr(boxes, "conf", None) if boxes is not None else None
    if box_confidence is not None:
        scores = _to_numpy(box_confidence).reshape(-1)

        if len(scores) != coordinates.shape[0]:
            raise ValueError("pitch checkpoint returned mismatched object and pose counts")

        object_index = max(
            range(len(scores)),
            key=lambda i: (
                np.count_nonzero(confidence[i] >= min_confidence),
                float(confidence[i].sum())
            )
        )
    elif coordinates.shape[0] == 1:  # edited
        object_index = 0  # edited
    else:  # edited
        raise ValueError("cannot select a pitch pose when multiple poses have no box scores")  # edited

    decoded = []
    for landmark, point, score in zip(
            landmarks, coordinates[object_index], confidence[object_index]):
        x, y, score = float(point[0]), float(point[1]), float(score)
        if not all(math.isfinite(value) for value in (x, y, score)):
            continue
        if score >= min_confidence:
            decoded.append({
                "name": landmark["name"], "x_px": x, "y_px": y,
                "confidence": score,
            })
    return decoded


def predict_landmarks(model, frame, landmarks, device="mps", imgsz=640):
    """Run pitch-pose inference for a frame and decode its highest-scoring pitch."""
    results = model.predict(
        frame, device=device, batch=1, imgsz=imgsz, conf=PITCH_OBJECT_CONFIDENCE,
        save=False, verbose=False,
    )
    if not results:
        return []
    return decode_landmarks(results[0], landmarks)


def estimate_homography(predictions, landmarks, threshold_m=RANSAC_THRESHOLD_METERS,
                        min_inliers=MIN_RANSAC_INLIERS,
                        min_confidence=MIN_LANDMARK_CONFIDENCE,
                        min_pitch_spread_m=MIN_PITCH_SPREAD_METERS):
    """Estimate image-pixel to pitch-meter homography; return diagnostics if unusable."""
    if (threshold_m <= 0 or min_inliers < 4 or not 0 <= min_confidence <= 1  # edited
            or min_pitch_spread_m <= 0):
        raise ValueError("invalid homography estimation settings")
    coordinates = {landmark["name"]: (landmark["x_m"], landmark["y_m"])
                   for landmark in landmarks}
    pairs = [(point, coordinates[point["name"]]) for point in predictions
             if point["name"] in coordinates
             and point["confidence"] >= min_confidence]
    diagnostics = {
        "predicted_landmarks": len(predictions),
        "correspondences": len(pairs),
        "inliers": 0,
        "inlier_ratio": 0.0,
        "median_reprojection_error_m": None,
        "valid": False,
    }
    if len(pairs) < min_inliers:
        diagnostics["reason"] = "fewer_than_required_confident_landmarks"
        return None, diagnostics

    source = np.asarray([pair[0][key] for pair in pairs for key in ("x_px", "y_px")],
                        dtype=np.float64).reshape(-1, 2)
    target = np.asarray([pair[1] for pair in pairs], dtype=np.float64)
    if (np.linalg.matrix_rank(source - source.mean(axis=0)) < 2
            or np.linalg.matrix_rank(target - target.mean(axis=0)) < 2):
        diagnostics["reason"] = "landmarks_do_not_span_a_plane"
        return None, diagnostics

    import cv2

    try:
        matrix, mask = cv2.findHomography(
            source, target, cv2.RANSAC, threshold_m,
        )
    except cv2.error as exc:
        diagnostics["reason"] = "homography_estimation_error"
        diagnostics["error"] = str(exc).splitlines()[0]
        return None, diagnostics
    if matrix is None or mask is None or not np.isfinite(matrix).all():
        diagnostics["reason"] = "homography_estimation_failed"
        return None, diagnostics
    inliers = mask.reshape(-1).astype(bool)
    projected = _project_points(source[inliers], matrix)
    errors = np.linalg.norm(projected - target[inliers], axis=1)
    diagnostics.update(
        inliers=int(inliers.sum()),
        inlier_ratio=float(inliers.mean()),
        median_reprojection_error_m=float(np.median(errors)) if len(errors) else None,
    )
    if diagnostics["inliers"] < min_inliers:
        diagnostics["reason"] = "fewer_than_required_ransac_inliers"
        return None, diagnostics
    pitch_spread = np.ptp(target[inliers], axis=0)
    diagnostics["inlier_pitch_spread_m"] = pitch_spread.tolist()
    if np.min(pitch_spread) < min_pitch_spread_m:
        diagnostics["reason"] = "ransac_inliers_have_insufficient_pitch_spread"
        return None, diagnostics
    diagnostics["valid"] = True
    return matrix, diagnostics


def _project_points(points, homography):
    homogeneous = np.column_stack((points, np.ones(len(points)))) @ homography.T
    denominator = homogeneous[:, 2]
    if np.any(np.abs(denominator) < 1e-12):
        raise ValueError("homography maps a point to infinity")
    return homogeneous[:, :2] / denominator[:, None]


def project_point(point_px, homography):
    """Project one image-space point to meters, or return None without calibration."""
    if homography is None:
        return None
    point = np.asarray(point_px, dtype=np.float64)
    matrix = np.asarray(homography, dtype=np.float64)
    if point.shape != (2,) or matrix.shape != (3, 3):
        raise ValueError("point and homography must have shapes (2,) and (3, 3)")
    if not np.isfinite(point).all() or not np.isfinite(matrix).all():
        raise ValueError("point and homography must contain finite values")
    projected = _project_points(point.reshape(1, 2), matrix)[0]
    return [float(projected[0]), float(projected[1])]