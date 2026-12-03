import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.train_pitchpose import (
    _new_keypoint_stats,
    _read_validation_data,
    _record_image,
    _summarize_keypoints,
)


class PerKeypointMetricTests(unittest.TestCase):
    def test_validation_labels_are_resolved_from_symlinked_dataset_paths(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            image_dir = root / "images" / "val"
            label_dir = root / "labels" / "val"
            image_dir.mkdir(parents=True)
            label_dir.mkdir(parents=True)
            source_image = root / "source.jpg"
            source_image.write_bytes(b"image")
            image_link = image_dir / "sample.jpg"
            image_link.symlink_to(source_image)
            label_path = label_dir / "sample.txt"
            label_path.write_text("0 0.5 0.5 1 1 0.5 0.5 2\n")
            data_yaml = root / "dataset.yaml"
            data_yaml.write_text("val: images/val\nkpt_shape: [1, 3]\n")
            (root / "landmarks.json").write_text(json.dumps([
                {"index": 0, "name": "corner left top"},
            ]))

            pairs, names, _ = _read_validation_data(data_yaml)

            self.assertEqual(pairs, [(image_link, label_path)])
            self.assertEqual(names, ["corner left top"])

    def test_pck_uses_image_diagonal_and_visible_ground_truth(self):
        stats = _new_keypoint_stats(["corner", "box"])
        ground_truth = np.array([
            [0.5, 0.5, 2],
            [0.25, 0.25, 2],
        ])
        predictions = np.array([
            [100.0, 50.0],
            [70.0, 25.0],
        ])

        _record_image(stats, ground_truth, predictions, (100, 200), 0.05)

        result = _summarize_keypoints(stats)
        self.assertEqual(result[0]["visible_ground_truth"], 1)
        self.assertAlmostEqual(result[0]["coverage"], 1.0)
        self.assertAlmostEqual(result[0]["pck"], 1.0)
        self.assertEqual(result[1]["visible_ground_truth"], 1)
        self.assertAlmostEqual(result[1]["mean_error_px"], 20.0)
        self.assertAlmostEqual(result[1]["pck"], 0.0)

    def test_missing_prediction_counts_as_failure_not_as_zero_error(self):
        stats = _new_keypoint_stats(["corner"])
        ground_truth = np.array([[0.5, 0.5, 2]])

        _record_image(stats, ground_truth, None, (100, 200), 0.05)

        result = _summarize_keypoints(stats)[0]
        self.assertEqual(result["visible_ground_truth"], 1)
        self.assertEqual(result["predicted"], 0)
        self.assertEqual(result["coverage"], 0.0)
        self.assertIsNone(result["mean_error_px"])
        self.assertEqual(result["pck"], 0.0)

    def test_invisible_ground_truth_is_excluded(self):
        stats = _new_keypoint_stats(["corner"])
        ground_truth = np.array([[0.0, 0.0, 0]])
        predictions = np.array([[0.0, 0.0]])

        _record_image(stats, ground_truth, predictions, (100, 200), 0.05)

        result = _summarize_keypoints(stats)[0]
        self.assertEqual(result["visible_ground_truth"], 0)
        self.assertIsNone(result["pck"])


if __name__ == "__main__":
    unittest.main()
