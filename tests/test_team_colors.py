"""Fixed synthetic checks for the shared jersey-color algorithms."""

import importlib.util
from pathlib import Path
import subprocess
import sys
import unittest

import cv2
import numpy as np

from soccer_demo.team_colors import crop_color, fit_teams, nearest_team, torso_crop


class ColorTests(unittest.TestCase):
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
