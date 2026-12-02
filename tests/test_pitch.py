"""Pitch calibration and movement tests; no GPU or checkpoint loading required."""

from types import SimpleNamespace
import unittest

import numpy as np

from soccer_demo.movement import MovementTracker
from soccer_demo.pitch import (
    decode_landmarks,
    estimate_homography,
    load_landmarks,
    project_point,
)
from soccer_demo.tracking import frame_record


class PitchTests(unittest.TestCase):
    def test_landmark_file_is_ordered_and_matches_keypoint_count(self):
        landmarks = load_landmarks()
        self.assertEqual(len(landmarks), 22)
        self.assertEqual([landmark["index"] for landmark in landmarks], list(range(22)))
        self.assertEqual(landmarks[0]["name"], "corner left top")

    def test_decode_uses_highest_scoring_pose_and_confidence_threshold(self):
        landmarks = [
            {"index": 0, "name": "a", "x_m": 0.0, "y_m": 0.0},
            {"index": 1, "name": "b", "x_m": 1.0, "y_m": 0.0},
        ]
        result = SimpleNamespace(
            keypoints=SimpleNamespace(
                xy=np.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], dtype=float),
                conf=np.array([[0.9, 0.1], [0.2, 0.8]], dtype=float),
            ),
            boxes=SimpleNamespace(conf=np.array([0.4, 0.8])),
        )
        self.assertEqual(
            decode_landmarks(result, landmarks),
            [{"name": "b", "x_px": 7.0, "y_px": 8.0, "confidence": 0.8}],
        )

    def test_homography_maps_pixels_to_pitch_meters(self):
        landmarks = [
            {"index": index, "name": str(index), "x_m": target[0], "y_m": target[1]}
            for index, target in enumerate(
                ((-4, -4), (4, -4), (4, 4), (-4, 4), (0, -4), (0, 4)))
        ]
        pixels = ((10, 20), (110, 20), (110, 120), (10, 120), (60, 20), (60, 120))
        predictions = [
            {"name": str(index), "x_px": point[0], "y_px": point[1], "confidence": 0.9}
            for index, point in enumerate(pixels)
        ]
        homography, diagnostics = estimate_homography(predictions, landmarks)
        self.assertTrue(diagnostics["valid"])
        self.assertEqual(diagnostics["inliers"], 6)
        np.testing.assert_allclose(project_point((60, 70), homography), [0, 0], atol=1e-5)

    def test_homography_rejects_collinear_landmarks(self):
        landmarks = [
            {"index": i, "name": str(i), "x_m": float(i), "y_m": 0.0}
            for i in range(4)
        ]
        predictions = [
            {"name": str(i), "x_px": float(i * 10), "y_px": 5.0, "confidence": 0.9}
            for i in range(4)
        ]
        homography, diagnostics = estimate_homography(predictions, landmarks, min_inliers=4)
        self.assertIsNone(homography)
        self.assertEqual(diagnostics["reason"], "landmarks_do_not_span_a_plane")

    def test_shortages_return_uncalibrated_diagnostics(self):
        landmarks = [{"index": 0, "name": "a", "x_m": 0.0, "y_m": 0.0}]
        homography, diagnostics = estimate_homography([], landmarks)
        self.assertIsNone(homography)
        self.assertFalse(diagnostics["valid"])
        self.assertEqual(diagnostics["reason"], "fewer_than_required_confident_landmarks")

    def test_frame_record_projects_player_foot_point_only_when_calibration_present(self):
        boxes = SimpleNamespace(xyxy=[[2, 3, 10, 15]], conf=[0.9], cls=[0])
        tracks = [[0, 3, 10, 15, 7, 0.9, 0, 0]]
        record = frame_record(
            0, 0.0, boxes, tracks, {0: "player"}, 20, 20,
            homography=np.eye(3), calibration={"valid": True},
        )
        self.assertEqual(record["detections"][0]["pitch_xy_m"], [6.0, 15.0])
        self.assertEqual(record["pitch_calibration"], {"valid": True})


class MovementTests(unittest.TestCase):
    def setUp(self):
        self.tracker = MovementTracker()

    @staticmethod
    def detection(timestamp, x, track=1, role="player"):
        return {"timestamp_seconds": timestamp, "track_id": track, "class_name": role,
                "pitch_xy_m": [x, 0.0]}

    def test_speed_distance_and_cumulative_distance_use_timestamps(self):
        first = self.tracker.update(self.detection(1.0, 0.0), 1.0)
        second = self.tracker.update(self.detection(1.1, 1.0), 1.1)
        self.assertEqual(first["movement_status"], "track_started")
        self.assertAlmostEqual(second["speed_mps"], 10.0)
        self.assertAlmostEqual(second["speed_kmh"], 36.0)
        self.assertAlmostEqual(second["step_distance_m"], 1.0)
        self.assertAlmostEqual(second["cumulative_distance_m"], 1.0)

    def test_long_gaps_and_implausible_jumps_are_not_counted(self):
        self.tracker.update(self.detection(0.0, 0.0), 0.0)
        self.tracker.update(self.detection(0.1, 1.0), 0.1)
        gap = self.tracker.update(self.detection(1.0, 2.0), 1.0)
        self.assertEqual(gap["movement_status"], "gap_reset")
        self.assertAlmostEqual(gap["cumulative_distance_m"], 1.0)
        jump = self.tracker.update(self.detection(1.1, 10.0), 1.1)
        self.assertEqual(jump["movement_status"], "jump_rejected")
        self.assertAlmostEqual(jump["cumulative_distance_m"], 1.0)

    def test_untracked_referee_does_not_get_movement_metrics(self):
        result = self.tracker.update(self.detection(0.0, 5.0, track=None, role="referee"), 0.0)
        self.assertEqual(result["movement_status"], "unavailable")
        self.assertIsNone(result["speed_mps"])

    def test_timestamps_must_increase_per_track(self):
        self.tracker.update(self.detection(1.0, 0.0), 1.0)
        with self.assertRaisesRegex(ValueError, "timestamps must increase"):
            self.tracker.update(self.detection(0.9, 1.0), 0.9)


if __name__ == "__main__":
    unittest.main()
