#!/usr/bin/env python3
"""Evaluate exported tracker IDs against SoccerNetGS ground-truth track IDs."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment


GROUND_TRUTH_CLASSES = {1: "player", 2: "goalkeeper", 3: "referee"}
EVALUATED_CLASSES = set(GROUND_TRUTH_CLASSES.values())


def _read_ground_truth(path):
    data = json.loads(path.read_text())
    image_frames = {}
    for image in data.get("images", []):
        image_id = image.get("image_id")
        filename = image.get("file_name")
        if image_id is None or not isinstance(filename, str):
            raise ValueError(f"invalid image record in {path}")
        stem = Path(filename).stem
        if not stem.isdigit():
            raise ValueError(f"image filename has no numeric frame number: {filename}")
        frame = int(stem)
        if frame in image_frames.values():
            raise ValueError(f"duplicate ground-truth frame number: {frame}")
        image_frames[image_id] = frame

    ground_truth = defaultdict(list)
    for annotation in data.get("annotations", []):
        if annotation.get("supercategory") != "object":
            continue
        class_name = GROUND_TRUTH_CLASSES.get(annotation.get("category_id"))
        track_id = annotation.get("track_id")
        if class_name is None or track_id is None:
            continue
        frame = image_frames.get(annotation.get("image_id"))
        box = annotation.get("bbox_image")
        if frame is None or not isinstance(box, dict):
            raise ValueError(f"invalid tracked object annotation in {path}")
        try:
            x, y = float(box["x"]), float(box["y"])
            width, height = float(box["w"]), float(box["h"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid ground-truth box in frame {frame}") from exc
        if (not all(math.isfinite(value) for value in (x, y, width, height))
                or width <= 0 or height <= 0):
            raise ValueError(f"invalid ground-truth box in frame {frame}")
        ground_truth[frame].append({
            "track_id": str(track_id),
            "class_name": class_name,
            "box": (x, y, x + width, y + height),
        })
    if not image_frames:
        raise ValueError(f"no image records found in {path}")
    return ground_truth, set(image_frames.values())


def _read_observations(path):
    records = []
    with path.open() as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                raise ValueError(f"blank observation line at {line_number}")
            record = json.loads(line)
            if record.get("frame_index") != len(records):
                raise ValueError(f"expected frame_index {len(records)} on line {line_number}")
            detections = record.get("detections")
            if not isinstance(detections, list):
                raise ValueError(f"detections must be a list on line {line_number}")
            frame_detections = []
            for detection in detections:
                if not isinstance(detection, dict):
                    raise ValueError(f"invalid detection on line {line_number}")
                class_name = detection.get("class_name")
                if class_name not in EVALUATED_CLASSES:
                    continue
                box = detection.get("bbox_xyxy")
                if (not isinstance(box, list) or len(box) != 4
                        or any(not isinstance(value, (int, float))
                               or not math.isfinite(value) for value in box)
                        or box[2] <= box[0] or box[3] <= box[1]):
                    raise ValueError(f"invalid predicted box on line {line_number}")
                track_id = detection.get("track_id")
                if track_id is not None and (type(track_id) is not int or track_id <= 0):
                    raise ValueError(f"invalid predicted track ID on line {line_number}")
                frame_detections.append({
                    "track_id": str(track_id) if track_id is not None else None,
                    "class_name": class_name,
                    "box": tuple(float(value) for value in box),
                })
            records.append({
                "frame_index": record["frame_index"],
                "detections": frame_detections,
            })
    if not records:
        raise ValueError(f"no observation records found in {path}")
    return records


def _iou_matrix(ground_truth, predictions):
    ious = np.zeros((len(ground_truth), len(predictions)), dtype=float)
    for gt_index, gt in enumerate(ground_truth):
        gx1, gy1, gx2, gy2 = gt["box"]
        for pred_index, prediction in enumerate(predictions):
            if prediction["class_name"] != gt["class_name"]:
                continue
            px1, py1, px2, py2 = prediction["box"]
            intersection_width = max(0.0, min(gx2, px2) - max(gx1, px1))
            intersection_height = max(0.0, min(gy2, py2) - max(gy1, py1))
            intersection = intersection_width * intersection_height
            union = ((gx2 - gx1) * (gy2 - gy1)
                     + (px2 - px1) * (py2 - py1) - intersection)
            if union > 0:
                ious[gt_index, pred_index] = intersection / union
    return ious


def _match_frame(ground_truth, predictions, iou_threshold):
    if not ground_truth or not predictions:
        return {}, set(range(len(ground_truth))), set(range(len(predictions)))
    ious = _iou_matrix(ground_truth, predictions)
    costs = np.where(ious >= iou_threshold, 1.0 - ious, 1e6)
    gt_indices, prediction_indices = linear_sum_assignment(costs)
    matches = {
        int(gt_index): int(prediction_index)
        for gt_index, prediction_index in zip(gt_indices, prediction_indices)
        if ious[gt_index, prediction_index] >= iou_threshold
    }
    return (
        matches,
        set(range(len(ground_truth))) - matches.keys(),
        set(range(len(predictions))) - set(matches.values()),
    )


def evaluate_tracking(ground_truth_path, observations_path, frame_offset=1, iou_threshold=0.5):
    """Return ID-switch and fragmentation counts using class-consistent IoU matches.

    Export frame ``i`` is compared with ground-truth filename frame ``i + frame_offset``.
    A fragmentation is a matched ground-truth trajectory that becomes unmatched and
    is matched again while the ground-truth ID remains present in consecutive frames.
    An ID switch is a change in matched predicted ID during one contiguous visible
    ground-truth trajectory; unmatched frames do not erase the previous matched ID.
    """
    if type(frame_offset) is not int:
        raise ValueError("frame_offset must be an integer")
    if not math.isfinite(iou_threshold) or not 0 < iou_threshold <= 1:
        raise ValueError("iou_threshold must be in (0, 1]")
    ground_truth, available_frames = _read_ground_truth(Path(ground_truth_path))
    records = _read_observations(Path(observations_path))

    per_track = {}
    totals = Counter()
    class_totals = defaultdict(Counter)
    predicted_ids = set()
    matched_predicted_ids = set()
    gt_ids = set()
    previous_frame_by_track = {}
    previous_id_by_track = {}
    matched_before_by_track = set()
    missed_since_match = set()

    for record in records:
        frame = record["frame_index"] + frame_offset
        if frame not in available_frames:
            raise ValueError(
                f"observation frame {record['frame_index']} maps to missing "
                f"ground-truth frame {frame}; adjust --frame-offset"
            )
        gt_frame = ground_truth.get(frame, [])
        gt_ids.update(item["track_id"] for item in gt_frame)
        predictions = record["detections"]
        predicted_ids.update(
            item["track_id"] for item in predictions if item["track_id"] is not None
        )
        matches, unmatched_gt, unmatched_predictions = _match_frame(
            gt_frame, predictions, iou_threshold
        )
        totals["ground_truth_detections"] += len(gt_frame)
        totals["predictions"] += len(predictions)
        totals["geometric_matches"] += len(matches)

        for index in unmatched_gt:
            gt = gt_frame[index]
            totals["unmatched_ground_truth"] += 1
            class_totals[gt["class_name"]]["unmatched_ground_truth"] += 1
        for index in unmatched_predictions:
            prediction = predictions[index]
            if prediction["track_id"] is None:
                totals["untracked_detections"] += 1
                class_totals[prediction["class_name"]]["untracked_detections"] += 1
            else:
                totals["false_positives"] += 1
                class_totals[prediction["class_name"]]["false_positives"] += 1

        for gt_index, prediction_index in matches.items():
            gt = gt_frame[gt_index]
            prediction = predictions[prediction_index]
            gt_id = gt["track_id"]
            pred_id = prediction["track_id"]
            gt_ids.add(gt_id)
            if pred_id is None:
                totals["untracked_detections"] += 1
                totals["unmatched_ground_truth"] += 1
                class_totals[gt["class_name"]]["untracked_detections"] += 1
                class_totals[gt["class_name"]]["unmatched_ground_truth"] += 1
                state = per_track.setdefault(gt_id, {
                    "class_name": gt["class_name"],
                    "ground_truth_detections": 0,
                    "matched_detections": 0,
                    "unmatched_detections": 0,
                    "id_switches": 0,
                    "fragmentations": 0,
                    "predicted_ids": set(),
                })
                state["ground_truth_detections"] += 1
                state["unmatched_detections"] += 1
                if gt_id in matched_before_by_track:
                    missed_since_match.add(gt_id)
                previous_frame_by_track[gt_id] = frame
                continue

            matched_predicted_ids.add(pred_id)
            state = per_track.setdefault(gt_id, {
                "class_name": gt["class_name"],
                "ground_truth_detections": 0,
                "matched_detections": 0,
                "unmatched_detections": 0,
                "id_switches": 0,
                "fragmentations": 0,
                "predicted_ids": set(),
            })
            state["ground_truth_detections"] += 1
            state["matched_detections"] += 1
            state["predicted_ids"].add(pred_id)
            totals["identity_matches"] += 1
            class_totals[gt["class_name"]]["identity_matches"] += 1

            previous_frame = previous_frame_by_track.get(gt_id)
            if previous_frame is not None and frame != previous_frame + 1:
                matched_before_by_track.discard(gt_id)
                missed_since_match.discard(gt_id)
                previous_id_by_track.pop(gt_id, None)
            previous_pred_id = previous_id_by_track.get(gt_id)
            if previous_pred_id is not None and pred_id != previous_pred_id:
                state["id_switches"] += 1
                totals["id_switches"] += 1
                class_totals[gt["class_name"]]["id_switches"] += 1
            if gt_id in missed_since_match and gt_id in matched_before_by_track:
                state["fragmentations"] += 1
                totals["fragmentations"] += 1
                class_totals[gt["class_name"]]["fragmentations"] += 1
            matched_before_by_track.add(gt_id)
            missed_since_match.discard(gt_id)
            previous_id_by_track[gt_id] = pred_id
            previous_frame_by_track[gt_id] = frame

        for gt_index in unmatched_gt:
            gt = gt_frame[gt_index]
            gt_id = gt["track_id"]
            state = per_track.setdefault(gt_id, {
                "class_name": gt["class_name"],
                "ground_truth_detections": 0,
                "matched_detections": 0,
                "unmatched_detections": 0,
                "id_switches": 0,
                "fragmentations": 0,
                "predicted_ids": set(),
            })
            state["ground_truth_detections"] += 1
            state["unmatched_detections"] += 1
            if gt_id in matched_before_by_track:
                missed_since_match.add(gt_id)
            previous_frame_by_track[gt_id] = frame

    serialized_tracks = {
        gt_id: {
            **state,
            "predicted_ids": sorted(state["predicted_ids"], key=lambda value: (not value.isdigit(), value)),
        }
        for gt_id, state in sorted(per_track.items(), key=lambda item: (not item[0].isdigit(), item[0]))
    }
    return {
        "ground_truth": str(Path(ground_truth_path)),
        "observations": str(Path(observations_path)),
        "frame_offset": frame_offset,
        "iou_threshold": iou_threshold,
        "frames_evaluated": len(records),
        "ground_truth_frame_start": records[0]["frame_index"] + frame_offset,
        "ground_truth_frame_end": records[-1]["frame_index"] + frame_offset,
        "unique_ground_truth_tracks": len(gt_ids),
        "unique_predicted_track_ids": len(predicted_ids),
        "predicted_track_ids_in_identity_matches": len(matched_predicted_ids),
        "totals": dict(totals),
        "per_class": {name: dict(values) for name, values in sorted(class_totals.items())},
        "per_ground_truth_track": serialized_tracks,
        "definitions": {
            "matching": "class-consistent Hungarian assignment with minimum bbox IoU",
            "id_switch": "matched predicted ID changes within a contiguous visible ground-truth trajectory",
            "fragmentation": "a ground-truth trajectory becomes unmatched then matched again while visible in consecutive frames",
            "untracked_detections": "geometrically matched or unmatched prediction with null tracker ID",
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True,
                        help="SoccerNetGS Labels-GameState.json")
    parser.add_argument("--observations", type=Path, required=True,
                        help="exported observations.jsonl")
    parser.add_argument("--frame-offset", type=int, default=1,
                        help="GT filename frame = observation frame_index + offset (default: 1)")
    parser.add_argument("--iou-threshold", type=float, default=0.5)
    parser.add_argument("--output", type=Path, help="optional JSON report destination")
    args = parser.parse_args(argv)
    for label, path in (("labels", args.labels), ("observations", args.observations)):
        if not path.is_file():
            parser.error(f"{label} file does not exist: {path}")
    try:
        report = evaluate_tracking(
            args.labels, args.observations, args.frame_offset, args.iou_threshold
        )
        serialized = json.dumps(report, indent=2, allow_nan=False)
        if args.output:
            args.output.write_text(serialized + "\n")
        totals = report["totals"]
        print(
            f"Frames {report['ground_truth_frame_start']}-"
            f"{report['ground_truth_frame_end']}: "
            f"{report['frames_evaluated']} frames"
        )
        print(
            f"GT tracks={report['unique_ground_truth_tracks']}, "
            f"predicted IDs={report['unique_predicted_track_ids']}, "
            f"ID switches={totals.get('id_switches', 0)}, "
            f"fragmentations={totals.get('fragmentations', 0)}"
        )
        print(
            f"identity matches={totals.get('identity_matches', 0)}, "
            f"unmatched GT={totals.get('unmatched_ground_truth', 0)}, "
            f"false positives={totals.get('false_positives', 0)}, "
            f"untracked detections={totals.get('untracked_detections', 0)}"
        )
        if args.output:
            print(f"JSON report: {args.output}")
        else:
            print(serialized)
        return 0
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
