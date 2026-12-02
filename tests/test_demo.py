"""Run with python -m unittest discover -s tests -v; no GPU needed."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from soccer_demo.cli import main
from soccer_demo.runtime import check_runtime, probe_video
from soccer_demo.io import timestamps
from soccer_demo.tracking import frame_record
from soccer_demo.render import render_cached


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

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg")
    def test_cached_render_without_model_and_incomplete_cache_safety(self):
        import cv2
        import numpy as np

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video, cache = root / "source.mp4", root / "cache"
            cache.mkdir()
            subprocess.run([
                "ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                "color=size=320x180:rate=10:duration=0.5", "-c:v", "libx264", str(video)
            ], check=True)
            metadata = probe_video(video)
            (cache / "summary.json").write_text(json.dumps({
                "schema_version": 1, "run_id": "fixture", "input": metadata, "processing": {"frames": 5}}))
            records = []
            for index in range(5):
                detections = [] if index == 1 else [{
                    "class_name": ("player", "player", "referee", "goalkeeper", "player")[index],
                    "track_id": None if index == 0 else 7, "bbox_xyxy": [30, 40, 70, 120]}]
                records.append({"frame_index": index, "timestamp_seconds": index / 10,
                                "detections": detections})
            observations = cache / "observations.jsonl"
            observations.write_text("".join(json.dumps(row) + "\n" for row in records))
            # A fresh process forbids even importing inference libraries, and has no checkpoint.
            script = '''
import sys
class NoInference:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[0] in {'torch', 'ultralytics'}:
            raise AssertionError('renderer attempted to import ' + fullname)
sys.meta_path.insert(0, NoInference())
from soccer_demo.cli import main
raise SystemExit(main(sys.argv[1:]))
'''
            output = root / "rendered"
            result = subprocess.run([sys.executable, "-c", script, "--render-only", str(cache),
                                     "--model", str(root / "missing.pt"), "--output", str(output)],
                                    capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            annotated = output / "annotated.mp4"
            rendered = probe_video(annotated)
            self.assertEqual((rendered["width"], rendered["height"], rendered["frame_count"]), (320, 180, 5))
            self.assertAlmostEqual(rendered["duration_seconds"], 0.5)
            self.assertFalse((output / "annotated.mp4.partial").exists())
            codec = json.loads(subprocess.check_output([
                "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                "stream=codec_name,pix_fmt", "-of", "json", str(annotated)]))["streams"][0]
            self.assertEqual(codec, {"codec_name": "h264", "pix_fmt": "yuv420p"})
            container = annotated.read_bytes()
            self.assertLess(container.index(b"moov"), container.index(b"mdat"))
            capture = cv2.VideoCapture(str(annotated))
            decoded = []
            try:
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    decoded.append(frame)
            finally:
                capture.release()
            self.assertEqual(len(decoded), 5)
            self.assertGreater(np.mean(decoded[0][45:115, 30]), 150)
            self.assertLess(np.mean(decoded[1]), 2)  # empty frame remains unannotated
            with self.assertRaisesRegex(ValueError, "already exists"):
                render_cached(cache, output)
            before = observations.read_bytes()
            second = render_cached(cache, root / "rerendered")
            self.assertEqual(second.read_bytes(), container)
            self.assertEqual(observations.read_bytes(), before)
            checkpoint = root / "unused.pt"
            checkpoint.write_bytes(b"unused")
            grass_options = []
            def cached_export(video, model, output, report, limit, grass_filter):
                grass_options.append(grass_filter)
                shutil.copy(cache / "summary.json", output / "summary.json")
                shutil.copy(observations, output / "observations.jsonl")
                return {"processing": {"frames": 5}}
            with patch("soccer_demo.cli.check_runtime", return_value={"input": metadata}), \
                    patch("soccer_demo.cli.export_tracks", side_effect=cached_export), redirect_stdout(io.StringIO()):
                self.assertEqual(main(["--video", str(video), "--model", str(checkpoint),
                                       "--output", str(root / "combined")]), 0)
                self.assertEqual(main(["--video", str(video), "--model", str(checkpoint),
                                       "--output", str(root / "green-kits"), "--no-grass-filter"]), 0)
            self.assertEqual(grass_options, [True, False])
            self.assertEqual((root / "combined" / "annotated.mp4").read_bytes(), container)
            team_report = {"schema_version": 1, "run_id": "fixture",
                           "assignments": {"7": {"team": "Team B"}}}
            (cache / "teams.json").write_text(json.dumps(team_report))
            result = subprocess.run([sys.executable, "-c", script, "--render-only", str(cache),
                                     "--output", str(root / "team-rendered")],
                                    capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertNotEqual((root / "team-rendered" / "annotated.mp4").read_bytes(), container)
            team_report["run_id"] = "wrong-run"
            (cache / "teams.json").write_text(json.dumps(team_report))
            with self.assertRaisesRegex(ValueError, "do not match"):
                render_cached(cache, root / "wrong-run")
            team_report["run_id"] = "fixture"
            (cache / "teams.json").write_text(json.dumps(team_report))
            original_popen = subprocess.Popen
            def failing_encoder(args, **kwargs):
                if "rawvideo" in args:
                    args = ["missing_encoder" if arg == "libx264" else arg for arg in args]
                return original_popen(args, **kwargs)
            with patch("soccer_demo.render.subprocess.Popen", side_effect=failing_encoder):
                with self.assertRaisesRegex(RuntimeError, "FFmpeg encoding failed"):
                    render_cached(cache, root / "encoding-failed")
            self.assertFalse((root / "encoding-failed" / "annotated.mp4").exists())
            observations.write_text("".join(json.dumps(row) + "\n" for row in records[:-1]))
            failed = root / "failed"
            with self.assertRaisesRegex(ValueError, "end before frame"):
                render_cached(cache, failed)
            self.assertFalse((failed / "annotated.mp4").exists())
            records[0]["timestamp_seconds"] = 0.2
            observations.write_text("".join(json.dumps(row) + "\n" for row in records))
            with self.assertRaisesRegex(ValueError, "out of sync"):
                render_cached(cache, root / "out-of-sync")
            self.assertFalse((root / "out-of-sync" / "annotated.mp4").exists())


if __name__ == "__main__":
    unittest.main()
