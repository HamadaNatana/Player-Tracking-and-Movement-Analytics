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
            args = ["--video", str(video), "--model", str(model), "--output", str(output)]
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
