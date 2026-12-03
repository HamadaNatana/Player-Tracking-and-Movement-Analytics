import unittest
import warnings

import numpy as np

from scripts.pitch_template import polyline_intersection


class PolylineIntersectionTests(unittest.TestCase):
    def test_zero_length_segments_are_skipped_without_warnings(self):
        first = np.array([[0.0, 0.0], [0.0, 0.0]])
        second = np.array([[0.0, 0.0], [1.0, 0.0]])

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            point = polyline_intersection(first, second)

        self.assertIsNone(point)
        self.assertEqual(caught, [])

    def test_degenerate_segment_does_not_hide_later_crossing(self):
        first = np.array([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0]])
        second = np.array([[0.5, -1.0], [0.5, 1.0]])

        np.testing.assert_allclose(polyline_intersection(first, second), [0.5, 0.0])

    def test_nonfinite_segments_are_skipped(self):
        first = np.array([[np.nan, 0.0], [1.0, 0.0], [1.0, 1.0]])
        second = np.array([[0.0, 0.5], [2.0, 0.5]])

        np.testing.assert_allclose(polyline_intersection(first, second), [1.0, 0.5])


if __name__ == "__main__":
    unittest.main()
