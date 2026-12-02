"""Run with python -m unittest discover -s tests -v; no GPU needed."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from soccer_demo.cli import main
from soccer_demo.runtime import check_runtime, probe_video
from soccer_demo.io import timestamps
from soccer_demo.tracking import frame_record


class RuntimeTests(unittest.TestCase):
    def test_help_and_missing_inputs(self):
        with redirect_stdout(io.StringIO()) as output, self.assertRaises(SystemExit) as exit:
            main(["--help"])
        self.assertEqual(exit.exception.code, 0)
        self.assertIn("one frame", output.getvalue())
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "output"
            with redirect_stderr(io.StringIO()) as error, self.assertRaises(SystemExit):
                main(["--video", str(Path(directory) / "missing.mov"), "--output", str(target)])
            self.assertIn("video file missing or empty", error.getvalue())
            self.assertFalse(target.exists())

    def test_output_safety_and_failed_runtime(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video, model, output = root / "input.mov", root / "model.pt", root / "output"
            video.write_bytes(b"video")
            model.write_bytes(b"model")
            args = ["--video", str(video), "--model", str(model), "--output", str(output), "--check-only"]
            with patch("soccer_demo.cli.check_runtime", side_effect=RuntimeError("MPS unavailable")), \
                    redirect_stderr(io.StringIO()) as error:
                self.assertEqual(main(args), 1)
            self.assertIn("MPS unavailable", error.getvalue())
            self.assertFalse(output.exists())
            with patch("soccer_demo.cli.check_runtime", return_value={"stage": "runtime_check"}), \
                    redirect_stdout(io.StringIO()):
                self.assertEqual(main(args), 0)
            original = (output / "runtime.json").read_text()
            with patch("soccer_demo.cli.check_runtime") as check, \
                    redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(args)
            check.assert_not_called()
            self.assertEqual(json.loads(original), {"stage": "runtime_check"})
            self.assertEqual((output / "runtime.json").read_text(), original)
            model.unlink()
            with redirect_stderr(io.StringIO()) as error, self.assertRaises(SystemExit):
                main(args)
            self.assertIn("model file missing or empty", error.getvalue())

    def test_tracking_refuses_variable_timing_and_invalid_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video, model, output = root / "input.mov", root / "model.pt", root / "output"
            video.write_bytes(b"video")
            model.write_bytes(b"model")
            args = ["--video", str(video), "--model", str(model), "--output", str(output)]
            with patch("soccer_demo.cli.check_runtime", return_value={"input": {"variable_frame_timing": True}}), \
                    patch("soccer_demo.cli.export_tracks") as export, redirect_stderr(io.StringIO()) as error:
                self.assertEqual(main(args), 1)
            self.assertIn("constant frame timing", error.getvalue())
            export.assert_not_called()
            self.assertFalse(output.exists())
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(args + ["--max-frames", "0"])

    def test_observations_keep_empty_frames_and_unassigned_detections(self):
        names = {0: "player", 1: "goalkeeper", 2: "referee", 3: "ball"}
        empty = SimpleNamespace(xyxy=[], conf=[], cls=[])
        self.assertEqual(frame_record(2, 0.2, empty, [], names, 64, 48),
                         {"frame_index": 2, "timestamp_seconds": 0.2, "detections": []})
        boxes = SimpleNamespace(xyxy=[[-1, 2, 70, 50], [3, 4, 12, 24]], conf=[0.9, 0.2], cls=[0, 2])
        tracks = [[0, 2, 64, 48, 7, 0.9, 0, 0]]
        record = frame_record(0, 0.0, boxes, tracks, names, 64, 48)
        first, second = record["detections"]
        self.assertEqual(first["bbox_xyxy"], [0, 2, 64, 48])
        self.assertEqual(first["track_id"], 7)
        self.assertEqual(second["class_name"], "referee")
        self.assertIsNone(second["track_id"])
        self.assertIsNone(first["jersey_color_lab"])
        boxes.xyxy[0][0] = float("nan")
        with self.assertRaisesRegex(ValueError, "invalid coordinates"):
            frame_record(0, 0.0, boxes, tracks, names, 64, 48)

    def test_botsort_persists_across_empty_frame_and_keeps_new_detection(self):
        import numpy as np
        import torch
        from ultralytics.engine.results import Boxes
        from ultralytics.trackers.bot_sort import BOTSORT
        from soccer_demo.tracking import TRACKER_CONFIG

        tracker = BOTSORT(SimpleNamespace(**TRACKER_CONFIG))
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        records = []
        for index, rows in enumerate((
            [[10, 10, 20, 40, .9, 0]], [[11, 10, 21, 40, .9, 0]], [],
            [[12, 10, 22, 40, .9, 0], [40, 10, 50, 40, .9, 0]],
        )):
            boxes = Boxes(torch.tensor(rows, dtype=torch.float32).reshape(-1, 6), (64, 64)).numpy()
            tracks = tracker.update(boxes, image)
            records.append(frame_record(index, index / 30, boxes, tracks, {0: "player"}, 64, 64))
        original_id = records[0]["detections"][0]["track_id"]
        self.assertIsNotNone(original_id)
        self.assertEqual(records[1]["detections"][0]["track_id"], original_id)
        self.assertEqual(records[2]["detections"], [])
        self.assertEqual(records[3]["detections"][0]["track_id"], original_id)
        self.assertIsNone(records[3]["detections"][1]["track_id"])
        self.assertEqual(tracker.frame_id, 4)

    def test_missing_ffmpeg(self):
        with patch("soccer_demo.runtime.shutil.which", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "ffmpeg is required"):
                check_runtime(Path("video.mov"), Path("model.pt"))

    def test_unavailable_mps_never_runs_inference(self):
        yolo = unittest.mock.Mock()
        torch = SimpleNamespace(backends=SimpleNamespace(mps=SimpleNamespace(
            is_available=lambda: False, is_built=lambda: True)))
        with patch.dict("sys.modules", {"torch": torch, "cv2": SimpleNamespace(),
                                       "ultralytics": SimpleNamespace(YOLO=yolo)}), \
                patch.dict("os.environ", {"PYTORCH_ENABLE_MPS_FALLBACK": "0"}), \
                patch("soccer_demo.runtime.shutil.which", return_value="installed"), \
                patch("soccer_demo.runtime.probe_video", return_value={"variable_frame_timing": False}):
            with self.assertRaisesRegex(RuntimeError, "MPS is unavailable"):
                check_runtime(Path("video.mov"), Path("model.pt"))
        yolo.assert_not_called()

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg")
    def test_real_video_timing(self):
        with tempfile.TemporaryDirectory() as directory:
            video = Path(directory) / "constant.mp4"
            subprocess.run([
                "ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                "color=size=64x48:rate=10:duration=1", "-c:v", "libx264", str(video)
            ], check=True)
            metadata = probe_video(video)
            self.assertEqual((metadata["width"], metadata["height"]), (64, 48))
            self.assertEqual(metadata["frame_count"], 10)
            self.assertAlmostEqual(metadata["duration_seconds"], 1)
            self.assertFalse(metadata["variable_frame_timing"])
            self.assertEqual(list(timestamps(video)), [n / 10 for n in range(10)])
            variable = Path(directory) / "variable.mp4"
            subprocess.run([
                "ffmpeg", "-v", "error", "-i", str(video), "-vf",
                "select='eq(n,0)+eq(n,1)+eq(n,3)+eq(n,6)'",
                "-fps_mode", "vfr", "-c:v", "libx264", str(variable)
            ], check=True)
            metadata = probe_video(variable)
            self.assertEqual(metadata["frame_count"], 4)
            self.assertTrue(metadata["variable_frame_timing"])
            self.assertIn("fps=30", metadata["normalization_command"])
            invalid = Path(directory) / "invalid.mov"
            invalid.write_text("not a video")
            with self.assertRaisesRegex(RuntimeError, "ffprobe failed"):
                probe_video(invalid)


if __name__ == "__main__":
    unittest.main()
