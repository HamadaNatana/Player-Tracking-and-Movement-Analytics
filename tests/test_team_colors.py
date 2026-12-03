"""Fixed synthetic checks for the shared jersey-color algorithms."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

from soccer_demo.team_colors import crop_color, fit_teams, nearest_team, torso_crop
from soccer_demo.teams import assign_teams, sample_jerseys, track_vote


class ColorTests(unittest.TestCase):
    def test_sample_cadence_excludes_roles_and_missing_ids(self):
        image = np.full((100, 100, 3), [0, 0, 180], dtype=np.uint8)
        last_sample = {}
        sampled = []
        for timestamp in (0., .2, .499, .5, 1.):
            detections = [{"track_id": identity, "class_name": role, "bbox_xyxy": box,
                           "jersey_color_lab": None} for identity, role, box in (
                (1, "player", [10, 10, 60, 90]), (2, "referee", [10, 10, 60, 90]),
                (3, "goalkeeper", [10, 10, 60, 90]), (None, "player", [10, 10, 60, 90]),
                (4, "player", [10, 10, 12, 12]))]
            record = {"timestamp_seconds": timestamp, "detections": detections}
            sample_jerseys(image, record, last_sample, grass_filter=False)
            if detections[0]["jersey_color_lab"] is not None:
                sampled.append(timestamp)
            self.assertTrue(all(d["jersey_color_lab"] is None for d in detections[1:]))
        self.assertEqual(sampled, [0., .5, 1.])

    def test_vote_thresholds(self):
        self.assertEqual(track_vote([0, 0])["team"], "unknown")
        self.assertEqual(track_vote([0, 0, 0])["team"], "Team A")
        self.assertEqual(track_vote([0] * 7 + [1] * 3)["team"], "Team A")
        self.assertEqual(track_vote([0] * 6 + [1] * 4)["reason"], "low_agreement")
        self.assertEqual(track_vote([1, 1, 1])["team"], "Team B")
        self.assertIsNone(track_vote([])["agreement"])

    def test_clip_assignment_coverage_and_uniform_or_insufficient_data(self):
        dark, light = [40., 140., 150.], [210., 120., 110.]
        rows = [(1, dark)] * 20 + [(2, light)] * 20 + [(3, dark), (3, light)] * 2 + [(4, dark)] * 2
        detections = [{"class_name": "player", "track_id": track, "jersey_color_lab": color}
                      for track, color in rows]
        detections += [{"class_name": "player", "track_id": track, "jersey_color_lab": None}
                       for track in (5, None)]
        detections += [{"class_name": role, "track_id": 20, "jersey_color_lab": light}
                       for role in ("goalkeeper", "referee")]
        with tempfile.TemporaryDirectory() as directory:
            observations = Path(directory) / "observations.jsonl"
            observations.write_text(json.dumps({"detections": detections}) + "\n")
            teams = assign_teams(observations, "test-run", grass_filter=False)
            assignments = teams["assignments"]
            self.assertEqual(assignments["1"]["team"], "Team A")
            self.assertEqual(assignments["2"]["team"], "Team B")
            self.assertEqual(assignments["3"]["reason"], "low_agreement")
            self.assertEqual(assignments["4"]["reason"], "insufficient_samples")
            self.assertEqual(assignments["5"]["usable_samples"], 0)
            self.assertNotIn("20", assignments)
            self.assertAlmostEqual(teams["metrics"]["assignment_coverage"], 40 / 48)
            self.assertIsNone(teams["metrics"]["team_accuracy"])
            self.assertFalse(teams["configuration"]["grass_filter"])
            for count in (0, 3, 40):
                observations.write_text(json.dumps({"detections": [
                    {"class_name": "player", "track_id": 1, "jersey_color_lab": dark}
                    for _ in range(count)]}) + "\n")
                unknown = assign_teams(observations, "test-run")
                self.assertEqual(unknown["status"], "insufficient_or_uniform_samples")
                self.assertIsNone(unknown["centers"])
                self.assertTrue(all(a["team"] == "unknown" for a in unknown["assignments"].values()))

    def test_render_uses_whole_clip_team_and_preserves_role_colors(self):
        from soccer_demo.render import ROLE_COLORS, TEAM_COLORS, draw_detections

        frame = np.zeros((200, 400, 3), dtype=np.uint8)
        detections = [{"class_name": role, "track_id": identity, "bbox_xyxy": [left, 60, left + 40, 160]}
                      for role, identity, left in (("player", 1, 30), ("referee", 2, 120),
                                                   ("goalkeeper", 3, 220), ("player", None, 320))]
        assignments = {str(i): {"team": "Team A"} for i in (1, 2, 3)}
        draw_detections(frame, detections, assignments)
        for left, color in ((30, TEAM_COLORS["Team A"]), (120, ROLE_COLORS["referee"]),
                            (220, ROLE_COLORS["goalkeeper"]), (320, ROLE_COLORS["player"])):
            np.testing.assert_array_equal(frame[100, left], color)

    def test_torso_bounds_and_small_boxes(self):
        image = np.arange(100 * 80 * 3, dtype=np.uint8).reshape(100, 80, 3)
        np.testing.assert_array_equal(torso_crop(image, (10, 10, 60, 90)), image[22:54, 20:50])
        np.testing.assert_array_equal(torso_crop(image, (-30, -20, 100, 140)), image[4:68, 0:74])
        self.assertIsNone(torso_crop(image, (10, 10, 14, 14)))

    def test_lab_color_grass_filter_and_fallback(self):
        red = np.array([[[0, 0, 255]]], dtype=np.uint8)
        green = np.array([[[0, 180, 0]]], dtype=np.uint8)
        red_lab = cv2.cvtColor(red, cv2.COLOR_BGR2LAB)[0, 0]
        green_lab = cv2.cvtColor(green, cv2.COLOR_BGR2LAB)[0, 0]
        crop = np.tile(green, (10, 10, 1))
        crop[:3] = red
        np.testing.assert_array_equal(crop_color(crop), red_lab)
        np.testing.assert_array_equal(crop_color(crop, grass_filter=False), green_lab)
        crop[:3] = green
        crop[0, 0] = red  # fewer than 20 non-grass pixels: original whole-crop fallback
        np.testing.assert_array_equal(crop_color(crop), green_lab)

    def test_two_cluster_fit_dark_first_and_insufficient_data(self):
        dark, light = [40., 140., 150.], [210., 120., 110.]
        colors = np.array([light] * 30 + [dark] * 30)
        for trim in (0, 0.05):
            fit = fit_teams(colors, trim)
            np.testing.assert_allclose(fit["centers"], [dark, light])
            np.testing.assert_array_equal(fit["labels"], [1] * 30 + [0] * 30)
            np.testing.assert_array_equal(nearest_team(colors, fit["centers"]), fit["labels"])
            self.assertAlmostEqual(fit["silhouette"], 1.)
        self.assertIsNone(fit_teams(colors[:39], 0.05))
        self.assertIsNone(fit_teams(np.array([dark] * 40), 0.05))
        self.assertIsNone(fit_teams(np.empty((0, 3)), 0.05))

    def test_original_script_imports_shared_functions_and_keeps_cli(self):
        script = Path(__file__).resolve().parents[1] / "k-means" / "k-means.py"
        spec = importlib.util.spec_from_file_location("kazi_colors", script)
        original = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(original)
        for function in (torso_crop, crop_color, fit_teams, nearest_team):
            self.assertIs(getattr(original, function.__name__), function)
        # Direct invocation must also work when the working directory is elsewhere.
        result = subprocess.run([sys.executable, str(script), "--help"], cwd=script.parent,
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        for flag in ("--data", "--trim", "--scan-k", "--no-grass-filter", "--preview-dir"):
            self.assertIn(flag, result.stdout)


if __name__ == "__main__":
    unittest.main()
